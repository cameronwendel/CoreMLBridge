import CoreML
import Foundation

public enum ComputePolicy: String, Codable, CaseIterable, Sendable {
    case requireANEPlan, cpuAndNeuralEngine, all, cpuOnly, cpuAndGPU

    var permitsCPURetry: Bool { self != .requireANEPlan && self != .cpuOnly }

    func checkPlan(neuralOperations: Int?) throws {
        guard self == .requireANEPlan else { return }
        guard let count = neuralOperations else {
            throw BridgeError("Core ML could not report an ANE plan. This check requires macOS 14.4 or later.")
        }
        guard count > 0 else {
            throw BridgeError("Core ML assigned no operations to the Neural Engine. Inference stopped. Try a different export format or context, or select CPU only.")
        }
    }

    var computeUnits: MLComputeUnits {
        switch self {
        case .requireANEPlan, .cpuAndNeuralEngine: return .cpuAndNeuralEngine
        case .all: return .all
        case .cpuOnly: return .cpuOnly
        case .cpuAndGPU: return .cpuAndGPU
        }
    }
}

public struct Prediction: Sendable {
    public let values: [Float]
    /// Wall time for Core ML prediction alone, excluding compilation and model loading.
    public let elapsedMilliseconds: Double
    /// Core ML's device preferences. Actual hardware utilization requires profiling.
    public let plan: String
}

/// Only device-dependent failures merit a retry with a different compute policy.
struct ComputeFailure: LocalizedError {
    let message: String
    var errorDescription: String? { message }
    init(_ message: String) { self.message = message }
}

/// Avoid materializing a second full cache on the common contiguous path.
/// Strided Core ML arrays still need logical-value iteration, excluding padding.
func cacheValuesAreFinite(_ array: MLMultiArray) -> Bool {
    guard array.dataType == .float32 else { return false }
    var expected = 1
    var contiguous = true
    for axis in array.shape.indices.reversed() {
        let size = array.shape[axis].intValue
        if size > 1 && array.strides[axis].intValue != expected { contiguous = false }
        let (next, overflow) = expected.multipliedReportingOverflow(by: size)
        if overflow { contiguous = false; break }
        expected = next
    }
    if contiguous {
        return array.withUnsafeBytes { bytes in
            let values = bytes.bindMemory(to: Float.self)
            guard values.count >= array.count else { return false }
            return values.prefix(array.count).allSatisfy(\.isFinite)
        }
    }
    return MLShapedArray<Float>(converting: array).scalars.allSatisfy(\.isFinite)
}

protocol TokenDecoder: Actor {
    func append(_ token: Int32) async throws -> Prediction
}

public actor InferenceEngine {
    private var compilation: CompiledPackage?
    private var cached: Session?

    private var worker: TextPolicyWorker?
    private let isolatedPolicy: ComputePolicy?
    private let helper: URL?

    public init() { isolatedPolicy = .all; helper = nil }

    // The child borrows a parent-owned compiled directory and must not recurse.
    // Tests can also exercise the entire transport with a deterministic CPU model.
    init(isolating policy: ComputePolicy?, helper: URL? = nil) {
        isolatedPolicy = policy
        self.helper = helper
    }

    public func predict(
        package: URL, inputIDs: [Int32], attentionMask: [Int32],
        output: String, policy: ComputePolicy
    ) async throws -> Prediction {
        try Task.checkCancellation()
        guard !inputIDs.isEmpty, inputIDs.count == attentionMask.count, inputIDs.allSatisfy({ $0 >= 0 }) else {
            throw BridgeError("Provide nonnegative token IDs and an attention mask of the same nonzero length.")
        }
        guard attentionMask.contains(1), attentionMask.allSatisfy({ $0 == 0 || $0 == 1 }) else {
            throw BridgeError("The attention mask must contain only zeros and ones, with at least one active token.")
        }
        guard output == "logits" || output == "embedding" else {
            throw BridgeError("Choose logits or embedding as the output.")
        }

        if policy == isolatedPolicy {
            cached = nil
            let compiled = try await prepare(package)
            // Check out the idle process exclusively. A concurrent request
            // cannot be cancelled by a different caller's timeout.
            let active: TextPolicyWorker
            if let idle = worker, idle.compiled === compiled, idle.running {
                active = idle
            } else {
                active = try TextPolicyWorker(compiled: compiled, policy: policy, executable: helper)
            }
            worker = nil
            let result = try await active.predict(ids: inputIDs, mask: attentionMask, output: output)
            if compilation === compiled, cached == nil, worker == nil { worker = active }
            return result
        }
        let session = try await load(package, policy: policy)
        let description = session.model.modelDescription
        let shape = [1, inputIDs.count]
        for name in ["input_ids", "attention_mask"] {
            guard let constraint = description.inputDescriptionsByName[name]?.multiArrayConstraint,
                  constraint.dataType == .int32, constraint.shape.map(\.intValue) == shape else {
                throw BridgeError("Expected \(name) to be an Int32 array of shape \(shape). Check the model and tokenizer.")
            }
        }
        guard description.outputDescriptionsByName[output]?.type == .multiArray else {
            throw BridgeError("This model has no array output named \(output). Check the selected task.")
        }
        let input = try MLDictionaryFeatureProvider(dictionary: [
            "input_ids": MLMultiArray(MLShapedArray(scalars: inputIDs, shape: shape)),
            "attention_mask": MLMultiArray(MLShapedArray(scalars: attentionMask, shape: shape))
        ])
        try Task.checkCancellation()
        let start = ContinuousClock.now
        let response: MLFeatureProvider
        do {
            response = try await session.model.prediction(from: input)
        } catch {
            try Task.checkCancellation()
            throw ComputeFailure(error.localizedDescription)
        }
        let elapsed = start.duration(to: .now).components
        try Task.checkCancellation()
        guard let array = response.featureValue(for: output)?.multiArrayValue,
              array.shape.count == 2, array.shape[0] == 1, array.count > 0,
              [.float16, .float32, .double].contains(array.dataType) else {
            throw BridgeError("Expected \(output) to be a floating-point array of shape [1, n].")
        }
        let values = MLShapedArray<Float>(converting: array).scalars
        guard values.allSatisfy(\.isFinite) else {
            throw ComputeFailure("The model returned non-finite values. Check the conversion.")
        }
        return Prediction(
            values: values,
            elapsedMilliseconds: Double(elapsed.seconds) * 1_000 + Double(elapsed.attoseconds) / 1e15,
            plan: session.plan
        )
    }

    /// A compiled model may be shared. Mutable K/V tensors belong to one
    /// generation and are discarded on completion, failure or cancellation.
    func beginGeneration(package: URL, policy: ComputePolicy, context: Int) async throws -> any TokenDecoder {
        try Task.checkCancellation()
        if policy == isolatedPolicy {
            // A generation owns its child. Dropping it releases the entire KV cache.
            worker = nil
            cached = nil
            let compiled = try await prepare(package)
            return IsolatedDecoder(worker: try TextPolicyWorker(compiled: compiled, policy: policy, executable: helper), context: context)
        }
        let session = try await load(package, policy: policy)
        let description = session.model.modelDescription
        guard let cache = description.inputDescriptionsByName["cache"]?.multiArrayConstraint,
              cache.dataType == .float32, cache.shape.count == 4, cache.shape[2].intValue == context,
              cache.shape.allSatisfy({ (1...131072).contains($0.intValue) }),
              cache.shape.reduce(1.0, { $0 * $1.doubleValue }) <= 134217728,
              description.outputDescriptionsByName["cache_out"]?.multiArrayConstraint?.dataType == .float32,
              description.inputDescriptionsByName["input_ids"]?.multiArrayConstraint?.shape == [1, 1],
              description.inputDescriptionsByName["position"]?.multiArrayConstraint?.shape == [1] else {
            throw BridgeError("The selected decoder has an incompatible cache interface.")
        }
        let empty = try MLMultiArray(shape: cache.shape, dataType: .float32)
        _ = empty.withUnsafeMutableBytes { bytes, _ in
            bytes.initializeMemory(as: UInt8.self, repeating: 0)
        }
        return Decoder(session: session, context: context, cache: empty)
    }

    actor Decoder: TokenDecoder {
        private let session: Session
        private var cache: MLMultiArray
        private let context: Int
        private var nextPosition = 0
        private var ready = true

        fileprivate init(session: Session, context: Int, cache: MLMultiArray) {
            self.session = session
            self.cache = cache
            self.context = context
        }

        func append(_ token: Int32) async throws -> Prediction {
            try Task.checkCancellation()
            guard ready, token >= 0, nextPosition < context else {
                throw BridgeError("Reset the decoder before starting another generation.")
            }
            ready = false
            let input = try MLDictionaryFeatureProvider(dictionary: [
                "input_ids": MLMultiArray(MLShapedArray(scalars: [token], shape: [1, 1])),
                "cache": cache,
                "position": MLMultiArray(MLShapedArray(scalars: [Int32(nextPosition)], shape: [1]))
            ])
            let start = ContinuousClock.now
            let response: MLFeatureProvider
            do {
                response = try await session.model.prediction(from: input)
            } catch {
                try Task.checkCancellation()
                throw ComputeFailure(error.localizedDescription)
            }
            let elapsed = start.duration(to: .now).components
            try Task.checkCancellation()
            guard let array = response.featureValue(for: "logits")?.multiArrayValue,
                  array.shape.count == 2, array.shape[0] == 1, array.count > 0,
                  [.float16, .float32].contains(array.dataType) else {
                throw BridgeError("Invalid stateful decoder logits.")
            }
            let values = MLShapedArray<Float>(converting: array).scalars
            guard values.allSatisfy(\.isFinite) else { throw ComputeFailure("Non-finite decoder logits.") }
            guard let updated = response.featureValue(for: "cache_out")?.multiArrayValue,
                  updated.shape == cache.shape, updated.dataType == .float32 else {
                throw BridgeError("Invalid cache returned by the decoder.")
            }
            // Validate logical values, excluding padding in a strided buffer.
            guard cacheValuesAreFinite(updated) else {
                throw ComputeFailure("Non-finite decoder cache.")
            }
            cache = updated
            nextPosition += 1
            ready = true
            return Prediction(values: values, elapsedMilliseconds: Double(elapsed.seconds) * 1000 +
                              Double(elapsed.attoseconds) / 1e15, plan: session.plan)
        }
    }

    private func prepare(_ package: URL) async throws -> CompiledPackage {
        let borrowed = isolatedPolicy == nil
        guard package.isFileURL, package.pathExtension.lowercased() == (borrowed ? "mlmodelc" : "mlpackage") else {
            throw BridgeError("Choose a local .mlpackage directory.")
        }
        let url = package.resolvingSymlinksInPath()
        let stamp = try PackageStamp(url)
        if let compilation, compilation.stamp == stamp { return compilation }
        worker = nil
        cached = nil
        compilation = nil
        let location = borrowed ? url : try await MLModel.compileModel(at: url)
        let compiled = CompiledPackage(location, stamp: stamp, owned: !borrowed)
        try Task.checkCancellation()
        guard try PackageStamp(url) == stamp else {
            throw BridgeError("The model changed during compilation. Run inference again.")
        }
        compilation = compiled
        return compiled
    }

    private func load(_ package: URL, policy: ComputePolicy) async throws -> Session {
        worker = nil
        let compiled = try await prepare(package)
        if let cached, cached.compiled === compiled, cached.policy == policy { return cached }
        cached = nil
        let configuration = MLModelConfiguration()
        configuration.computeUnits = policy.computeUnits
        let model: MLModel
        do {
            model = try await MLModel.load(contentsOf: compiled.url, configuration: configuration)
        } catch {
            try Task.checkCancellation()
            throw ComputeFailure(error.localizedDescription)
        }
        try Task.checkCancellation()
        let (summary, neuralOperations) = await Self.describePlan(at: compiled.url, configuration: configuration)
        try Task.checkCancellation()
        try policy.checkPlan(neuralOperations: neuralOperations)
        let session = Session(policy: policy, compiled: compiled, model: model, plan: summary)
        cached = session
        return session
    }

    fileprivate struct Session {
        let policy: ComputePolicy
        let compiled: CompiledPackage
        let model: MLModel
        let plan: String
    }

    /// Keep the temporary compiled directory alive for any in-flight predictions.
    final class CompiledPackage: Sendable {
        let url: URL
        fileprivate let stamp: PackageStamp
        private let owned: Bool
        fileprivate init(_ url: URL, stamp: PackageStamp, owned: Bool) {
            self.owned = owned
            self.url = url
            self.stamp = stamp
        }
        deinit { if owned { try? FileManager.default.removeItem(at: url) } }
    }

    /// A package can change in place without changing the top-level directory's timestamp.
    /// Compare metadata for all members, including nested weights, without reading large files.
    fileprivate struct PackageStamp: Equatable {
        struct Member: Equatable {
            let modified: Date?
            let attributesChanged: Date?
            let size: Int?
        }

        let members: [URL: Member]

        init(_ package: URL) throws {
            var files: [URL: Member] = [:]
            for path in try FileManager.default.subpathsOfDirectory(atPath: package.path) {
                let file = package.appendingPathComponent(path)
                let info = try file.resourceValues(forKeys: [
                    .contentModificationDateKey, .attributeModificationDateKey, .fileSizeKey
                ])
                files[file] = Member(modified: info.contentModificationDate,
                                     attributesChanged: info.attributeModificationDate, size: info.fileSize)
            }
            guard !files.isEmpty else { throw BridgeError("The Core ML package is empty.") }
            members = files
        }
    }

    private static func describePlan(at url: URL, configuration: MLModelConfiguration) async -> (String, Int?) {
        guard #available(macOS 14.4, *) else { return ("Compute plans require macOS 14.4 or later.", nil) }
        guard let plan = try? await MLComputePlan.load(contentsOf: url, configuration: configuration) else {
            return ("Core ML could not provide a compute plan.", nil)
        }
        return summarize(plan)
    }

    // Keep synchronous collection traversal out of the async function. Swift
    // 6.3.3 crashes in SwiftArrayPropertyOpt when optimizing the combined body.
    @available(macOS 14.4, *)
    @inline(never)
    private static func summarize(_ plan: MLComputePlan) -> (String, Int?) {
        var counts = DeviceCounts()
        switch plan.modelStructure {
        case .program(let program):
            if let main = program.functions["main"] { counts.visit(main.block, in: plan) }
        case .neuralNetwork(let network):
            counts.visit(network, in: plan)
        default:
            break
        }
        return counts.summary
    }

    @available(macOS 14.4, *)
    private struct DeviceCounts {
        private var cpu = 0
        private var gpu = 0
        private var neuralEngine = 0

        mutating func add(_ usage: MLComputePlan.DeviceUsage?) {
            guard let usage else { return }
            switch usage.preferred {
            case .cpu: cpu += 1
            case .gpu: gpu += 1
            case .neuralEngine: neuralEngine += 1
            @unknown default: break
            }
        }

        @inline(never)
        mutating func visit(_ block: MLModelStructure.Program.Block, in plan: MLComputePlan) {
            for operation in block.operations {
                add(plan.deviceUsage(for: operation))
                for child in operation.blocks { visit(child, in: plan) }
            }
        }

        @inline(never)
        mutating func visit(_ network: MLModelStructure.NeuralNetwork, in plan: MLComputePlan) {
            for layer in network.layers { add(plan.deviceUsage(for: layer)) }
        }

        var summary: (String, Int?) {
            guard cpu + gpu + neuralEngine > 0 else { return ("Core ML reported no device preferences.", nil) }
            return ("Preferred operations by device · Neural Engine \(neuralEngine) · GPU \(gpu) · CPU \(cpu)", neuralEngine)
        }
    }
}
