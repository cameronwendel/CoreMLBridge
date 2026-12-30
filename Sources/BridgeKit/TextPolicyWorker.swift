import Foundation

/// The All policy can abort inside Espresso, even during input copying.
/// Run the actual native predictions in a child, leaving compilation and
/// fallback ownership in the app. Each exchange has exactly one reply.
public final class TextPolicyWorker: @unchecked Sendable {
    private static let flag = "--isolated-text"
    private final class Location: NSObject {}
    private let process = Process()
    private let stopLock = NSLock()
    private var stopping = false
    private let input = Pipe(), output = Pipe()
    private let queue = DispatchQueue(label: "CoreMLBridge.text-prediction")
    let compiled: InferenceEngine.CompiledPackage
    var running: Bool { process.isRunning }

    private enum Request: Codable, Sendable {
        case predict([Int32], [Int32], String)
        case token(Int32, position: Int, context: Int)
    }

    private enum Reply: Codable {
        case prediction(Data, Double, String)
        case invalid(String)
        case failed(String)
    }

    // Bounded binary frames avoid newline ambiguity and decimal conversion of
    // every logit. Never allocate the claimed length until checking the limit.
    private static let limit = 64 * 1024 * 1024

    private static func send<T: Encodable>(_ value: T, to stream: FileHandle) throws {
        let encoder = PropertyListEncoder()
        encoder.outputFormat = .binary
        let data = try encoder.encode(value)
        guard data.count <= limit else { throw ComputeFailure("Text worker frame too large.") }
        var length = UInt32(data.count).bigEndian
        try stream.write(contentsOf: withUnsafeBytes(of: &length) { Data($0) })
        try stream.write(contentsOf: data)
    }

    private static func receive<T: Decodable>(_ type: T.Type, from stream: FileHandle) throws -> T {
        func read(_ length: Int) throws -> Data {
            var result = Data()
            while result.count < length {
                guard let bytes = try stream.read(upToCount: length - result.count), !bytes.isEmpty else {
                    throw ComputeFailure("Text worker closed its pipe.")
                }
                result.append(bytes)
            }
            return result
        }
        let length = try read(4).withUnsafeBytes { Int($0.loadUnaligned(as: UInt32.self).bigEndian) }
        guard (1...limit).contains(length) else { throw ComputeFailure("Invalid text worker frame.") }
        return try PropertyListDecoder().decode(type, from: read(length))
    }

    /// Entered before SwiftUI initializes. Only the compiled model path and
    /// compute policy appear on the command line. Token data stays in pipes.
    public static func runIfRequested() async -> Int32? {
        let args = CommandLine.arguments
        guard args.dropFirst().first == flag else { return nil }
        guard args.count == 4, args[2].hasPrefix("/"), args[2].hasSuffix(".mlmodelc"),
              let policy = ComputePolicy(rawValue: args[3]), policy == .all || policy == .cpuOnly else { return 2 }
        let url = URL(fileURLWithPath: args[2])
        let engine = InferenceEngine(isolating: nil)
        var decoder: (any TokenDecoder)?
        var position = 0
        while let request = try? receive(Request.self, from: .standardInput) {
            let reply: Reply
            do {
                let result: Prediction
                switch request {
                case .predict(let ids, let mask, let output):
                    result = try await engine.predict(package: url, inputIDs: ids, attentionMask: mask,
                                                      output: output, policy: policy)
                case .token(let id, let index, let context):
                    guard index == position else { return 3 }
                    if index == 0 {
                        decoder = try await engine.beginGeneration(package: url, policy: policy, context: context)
                    }
                    guard let decoder else { return 3 }
                    result = try await decoder.append(id)
                    position += 1
                }
                reply = .prediction(result.values.withUnsafeBytes { Data($0) }, result.elapsedMilliseconds, result.plan)
            } catch let error as BridgeError {
                reply = .invalid(error.localizedDescription)
            } catch {
                reply = .failed(error.localizedDescription)
            }
            do { try send(reply, to: .standardOutput) } catch { return 4 }
        }
        return 0
    }

    private static func executable() throws -> URL {
        if let app = Bundle.main.executableURL, app.lastPathComponent == "CoreMLBridge" { return app }
        let bundle = Bundle(for: Location.self).bundleURL
        guard bundle.pathExtension == "xctest" else {
            throw ComputeFailure("All policy requires the CoreMLBridge executable.")
        }
        return bundle.deletingLastPathComponent().appendingPathComponent("CoreMLBridge")
    }

    init(compiled: InferenceEngine.CompiledPackage, policy: ComputePolicy, executable: URL? = nil) throws {
        self.compiled = compiled
        process.executableURL = try executable ?? Self.executable()
        process.arguments = [Self.flag, compiled.url.path, policy.rawValue]
        process.standardInput = input
        process.standardOutput = output
        process.standardError = FileHandle.nullDevice
        guard fcntl(input.fileHandleForWriting.fileDescriptor, F_SETNOSIGPIPE, 1) != -1 else {
            throw ComputeFailure("Cannot protect the text worker pipe against early exit.")
        }
        // Core ML may still be mapping weights while termination is pending.
        process.terminationHandler = { [compiled] _ in withExtendedLifetime(compiled) {} }
        do { try process.run() } catch {
            throw ComputeFailure("Cannot start isolated text worker: " + error.localizedDescription)
        }
    }

    private func stop() {
        stopLock.lock()
        defer { stopLock.unlock() }
        guard !stopping else { return }
        stopping = true
        Worker.stop(process)
    }

    deinit {
        try? input.fileHandleForWriting.close()
        stop()
    }

    func predict(ids: [Int32], mask: [Int32], output: String) async throws -> Prediction {
        try await run(.predict(ids, mask, output))
    }

    fileprivate func token(_ id: Int32, position: Int, context: Int) async throws -> Prediction {
        try await run(.token(id, position: position, context: context))
    }

    private func run(_ request: Request) async throws -> Prediction {
        try Task.checkCancellation()
        let reply: Reply
        do {
            reply = try await OperationDeadline.before(.now.advanced(by: .seconds(60)),
                message: "Isolated text prediction timed out.") { [self] in
                try await withTaskCancellationHandler {
                    try Task.checkCancellation()
                    return try await withCheckedThrowingContinuation { continuation in
                        // Only this serial queue touches the pipes. On any transport
                        // error retire the child before another request can run.
                        queue.async { [self] in
                            do {
                                try Self.send(request, to: input.fileHandleForWriting)
                                continuation.resume(returning: try Self.receive(Reply.self, from: output.fileHandleForReading))
                            } catch {
                                stop()
                                continuation.resume(throwing: error)
                            }
                        }
                    }
                } onCancel: { self.stop() }
            }
        } catch {
            stop()
            try Task.checkCancellation()
            var reason = error.localizedDescription
            if !process.isRunning {
                let kind = process.terminationReason == .uncaughtSignal ? "signal" : "status"
                reason += " (\(kind) \(process.terminationStatus))"
            }
            throw ComputeFailure("Isolated text prediction failed. " + reason)
        }
        try Task.checkCancellation()
        switch reply {
        case .failed(let message): throw ComputeFailure(message)
        case .invalid(let message): throw BridgeError(message)
        case .prediction(let data, let milliseconds, let plan):
            let stride = MemoryLayout<Float>.stride
            guard !data.isEmpty, data.count % stride == 0, milliseconds.isFinite, milliseconds >= 0 else {
                throw ComputeFailure("Invalid isolated prediction.")
            }
            var values = [Float](repeating: 0, count: data.count / stride)
            _ = values.withUnsafeMutableBytes { data.copyBytes(to: $0) }
            guard values.allSatisfy(\.isFinite) else { throw ComputeFailure("Non-finite isolated prediction.") }
            return Prediction(values: values, elapsedMilliseconds: milliseconds, plan: plan)
        }
    }
}

actor IsolatedDecoder: TokenDecoder {
    private let worker: TextPolicyWorker
    private let context: Int
    private var next = 0
    private var ready = true

    init(worker: TextPolicyWorker, context: Int) {
        self.worker = worker
        self.context = context
    }

    func append(_ token: Int32) async throws -> Prediction {
        try Task.checkCancellation()
        guard ready, token >= 0, next < context else { throw BridgeError("Reset the isolated decoder.") }
        ready = false
        let result = try await worker.token(token, position: next, context: context)
        next += 1
        ready = true
        return result
    }
}
