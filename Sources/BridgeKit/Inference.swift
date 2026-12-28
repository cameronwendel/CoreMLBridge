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

public actor InferenceEngine {
    private var compilation: CompiledPackage?
    private var cached: Session?

    public init() {}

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

    private func load(_ package: URL, policy: ComputePolicy) async throws -> Session {
        guard package.isFileURL, package.pathExtension.lowercased() == "mlpackage" else {
            throw BridgeError("Choose a local .mlpackage directory.")
        }
        let url = package.resolvingSymlinksInPath()
        let stamp = try PackageStamp(url)
        if let cached, cached.compiled.stamp == stamp, cached.policy == policy {
            return cached
        }

        // Keep only one model resident, especially when switching between large models.
        cached = nil
        // Compilation is independent of the compute policy. Reuse the result even
        // when the first load fails and the caller needs to retry on the CPU.
        let compiled: CompiledPackage
        if let compilation, compilation.stamp == stamp {
            compiled = compilation
        } else {
            compilation = nil
            compiled = CompiledPackage(try await MLModel.compileModel(at: url), stamp: stamp)
            try Task.checkCancellation()
            guard try PackageStamp(url) == stamp else {
                throw BridgeError("The model changed during compilation. Run inference again.")
            }
            compilation = compiled
        }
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

    private struct Session {
        let policy: ComputePolicy
        let compiled: CompiledPackage
        let model: MLModel
        let plan: String
    }

    /// Keep the temporary compiled directory alive for any in-flight predictions.
    private final class CompiledPackage {
        let url: URL
        let stamp: PackageStamp
        init(_ url: URL, stamp: PackageStamp) {
            self.url = url
            self.stamp = stamp
        }
        deinit { try? FileManager.default.removeItem(at: url) }
    }

    /// A package can change in place without changing the top-level directory's timestamp.
    /// Compare metadata for all members, including nested weights, without reading large files.
    private struct PackageStamp: Equatable {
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
        var cpu = 0, gpu = 0, neuralEngine = 0
        func count(_ usage: MLComputePlan.DeviceUsage?) {
            guard let usage else { return }
            switch usage.preferred {
            case .cpu: cpu += 1
            case .gpu: gpu += 1
            case .neuralEngine: neuralEngine += 1
            @unknown default: break
            }
        }
        func visit(_ block: MLModelStructure.Program.Block) {
            for operation in block.operations {
                count(plan.deviceUsage(for: operation))
                operation.blocks.forEach(visit)
            }
        }
        switch plan.modelStructure {
        case .program(let program):
            if let main = program.functions["main"] { visit(main.block) }
        case .neuralNetwork(let network):
            for layer in network.layers { count(plan.deviceUsage(for: layer)) }
        default:
            break
        }
        guard cpu + gpu + neuralEngine > 0 else { return ("Core ML reported no device preferences.", nil) }
        return ("Preferred operations by device · Neural Engine \(neuralEngine) · GPU \(gpu) · CPU \(cpu)", neuralEngine)
    }
}
