import Darwin
import Foundation

public struct MediaPrediction: Decodable, Sendable {
    public let text: String
    public let elapsedMilliseconds: Double
    public let plan: String
    public let outputTokens: Int
    public let vector: [Float]?
    public let logits: [Float]?
}

public struct OptimizationResult: Decodable, Sendable {
    public let path: String
    public let quality: String
}

public struct ModelSource: Encodable, Equatable, Sendable {
    public var source: String
    public var local: Bool
    public var revision: String
    public var authenticated: Bool
    public var task: String
    public var exporter = "auto"
    public var approvedFiles: [String]? = nil
    public var length: Int

    public init(source: String, local: Bool = false, revision: String = "main",
                authenticated: Bool = false, task: String = "auto", length: Int = 128) {
        self.source = source
        self.local = local
        self.revision = revision
        self.authenticated = authenticated
        self.task = task
        self.length = length
    }
}

public typealias ProgressUpdate = @Sendable (String) async -> Void

/// JSON on pipes keeps prompts, paths, and model IDs out of shell commands.
public struct Worker: Sendable {
    public let interpreter: URL
    public let script: URL

    public init(interpreter: URL, script: URL) {
        self.interpreter = interpreter
        self.script = script
    }

    public func inspect(_ source: ModelSource, progress: @escaping ProgressUpdate) async throws -> ModelDetails {
        try await request(Job(op: "inspect", source: source), progress: progress)
    }

    public func convert(_ source: ModelSource, library: URL,
                        progress: @escaping ProgressUpdate) async throws -> LocalModel {
        struct Export: Decodable { let path: String }
        let export: Export = try await request(Job(op: "convert", source: source, library: library.path),
                                               progress: progress)
        return try LocalModel(folder: URL(fileURLWithPath: export.path))
    }

    func encode(_ text: String, model: LocalModel) async throws -> [Int32] {
        struct Tokens: Decodable { let ids: [Int32] }
        let reply: Tokens = try await OperationDeadline.before(.now.advanced(by: .seconds(30)),
            message: "Tokenizer did not finish within 30 seconds.") {
            try await request(Job(op: "encode", folder: model.folder.path, text: text))
        }
        return reply.ids
    }

    func decode(_ ids: [Int32], model: LocalModel) async throws -> String {
        struct Text: Decodable { let text: String }
        let reply: Text = try await OperationDeadline.before(.now.advanced(by: .seconds(30)),
            message: "Token decoding did not finish within 30 seconds.") {
            try await request(Job(op: "decode", folder: model.folder.path, ids: ids))
        }
        return reply.text
    }

    public func run(model: LocalModel, text: String, media: URL?, limit: Int,
                    policy: ComputePolicy, engine: String,
                    progress: @escaping ProgressUpdate) async throws -> MediaPrediction {
        try await request(Job(op: "run", folder: model.folder.path, text: text, media: media?.path,
                              limit: limit, policy: policy.rawValue, engine: engine), progress: progress)
    }

    public func optimize(model: LocalModel, library: URL, precision: String,
                         progress: @escaping ProgressUpdate) async throws -> OptimizationResult {
        try await request(Job(op: "optimize", library: library.path, folder: model.folder.path,
                              precision: precision), progress: progress)
    }

    private struct Job: Encodable {
        let op: String
        var source: ModelSource?
        var library: String?
        var folder: String?
        var text: String?
        var ids: [Int32]?
        var media: String?
        var limit: Int?
        var policy: String?
        var engine: String?
        var precision: String?

        private enum CodingKeys: String, CodingKey { case op, library, folder, text, ids, media, limit, policy, engine, precision }

        func encode(to encoder: Encoder) throws {
            try source?.encode(to: encoder)
            var values = encoder.container(keyedBy: CodingKeys.self)
            try values.encode(op, forKey: .op)
            try values.encodeIfPresent(library, forKey: .library)
            try values.encodeIfPresent(folder, forKey: .folder)
            try values.encodeIfPresent(text, forKey: .text)
            try values.encodeIfPresent(ids, forKey: .ids)
            try values.encodeIfPresent(media, forKey: .media)
            try values.encodeIfPresent(limit, forKey: .limit)
            try values.encodeIfPresent(policy, forKey: .policy)
            try values.encodeIfPresent(engine, forKey: .engine)
            try values.encodeIfPresent(precision, forKey: .precision)
        }
    }

    private struct Event<Result: Decodable>: Decodable {
        let progress: String?
        let error: String?
        let result: Result?
    }

    private func request<T: Decodable>(_ job: Job,
                                        progress: @escaping ProgressUpdate = { _ in }) async throws -> T {
        try Task.checkCancellation()
        guard FileManager.default.isExecutableFile(atPath: interpreter.path),
              FileManager.default.isReadableFile(atPath: script.path) else {
            throw BridgeError("Converter unavailable. Run scripts/setup.sh from the project or choose Python in Settings.")
        }
        let process = Process()
        process.executableURL = interpreter
        if job.source?.local != false {
            var env = ProcessInfo.processInfo.environment
            env["HF_HUB_OFFLINE"] = "1"
            env["TRANSFORMERS_OFFLINE"] = "1"
            process.environment = env
        }
        process.arguments = ["-I", "-B", script.path]
        process.currentDirectoryURL = script.deletingLastPathComponent()
        let input = Pipe(), output = Pipe()
        // A cancelled worker can exit while a large prompt is being written.
        // Deliver EPIPE as a write error instead of terminating the Mac app.
        guard fcntl(input.fileHandleForWriting.fileDescriptor, F_SETNOSIGPIPE, 1) == 0 else {
            throw BridgeError("Unable to prepare the converter input pipe.")
        }
        process.standardInput = input
        process.standardOutput = output
        process.standardError = FileHandle.nullDevice
        let data = try JSONEncoder().encode(job)
        try process.run()
        return try await withTaskCancellationHandler {
            defer {
                try? input.fileHandleForWriting.close()
                try? output.fileHandleForReading.close()
            }
            var result: T?
            var failure: String?
            let decoder = JSONDecoder()
            do {
                try Task.checkCancellation()
                try input.fileHandleForWriting.write(contentsOf: data)
                try input.fileHandleForWriting.close()
                for try await line in Self.lines(from: output.fileHandleForReading) {
                    try Task.checkCancellation()
                    // Some native libraries also write notices directly to stdout.
                    guard let event = try? decoder.decode(Event<T>.self, from: line) else { continue }
                    if let message = event.progress { await progress(message) }
                    if let message = event.error { failure = message }
                    if let payload = event.result { result = payload }
                }
            } catch {
                // The cancellation handler has already sent SIGTERM. Sending it
                // again can interrupt Python while it removes a partial export.
                if !Task.isCancelled && process.isRunning { process.terminate() }
                await Self.waitForExit(process)
                try Task.checkCancellation()
                throw error
            }
            await Self.waitForExit(process)
            try Task.checkCancellation()
            if let failure { throw BridgeError(failure) }
            guard let result, process.terminationStatus == 0 else {
                throw BridgeError("Converter exited with status \(process.terminationStatus). Check the Python environment and available memory.")
            }
            return result
        } onCancel: {
            if process.isRunning { process.terminate() }
        }
    }

    // Drain each worker pipe independently, including workers started while
    // another task is being cancelled. Keep blocking reads off the Swift pool.
    private static func lines(from handle: FileHandle) -> AsyncThrowingStream<Data, Error> {
        AsyncThrowingStream { stream in
            DispatchQueue.global(qos: .utility).async {
                var pending = Data()
                do {
                    var buffer = [UInt8](repeating: 0, count: 16384)
                    while true {
                        let count = buffer.withUnsafeMutableBytes {
                            Darwin.read(handle.fileDescriptor, $0.baseAddress, $0.count)
                        }
                        if count == 0 { break }
                        if count < 0 {
                            if errno == EINTR { continue }
                            throw BridgeError("The converter output stream was interrupted.")
                        }
                        pending.append(contentsOf: buffer.prefix(count))
                        while let end = pending.firstIndex(of: 10) {
                            stream.yield(Data(pending[..<end]))
                            pending.removeSubrange(...end)
                        }
                    }
                    if !pending.isEmpty { stream.yield(pending) }
                    stream.finish()
                } catch { stream.finish(throwing: error) }
            }
        }
    }

    /// An async pipe reader can stop before its child exits. Wait for cleanup
    /// without blocking Swift's cooperative executor, including on cancellation.
    private static func waitForExit(_ process: Process) async {
        guard process.isRunning else { return }
        await withCheckedContinuation { continuation in
            DispatchQueue.global(qos: .utility).async {
                process.waitUntilExit()
                continuation.resume()
            }
        }
    }
}
