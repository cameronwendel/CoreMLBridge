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
    public var buildVariants = true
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
        let persistentText = engine == "source" && media == nil && model.status != "blocked"
            && [ModelTask.embedding, .classification, .generation].contains(model.details.task)
        guard persistentText else {
            return try await request(Job(op: "run", folder: model.folder.path, text: text, media: media?.path,
                                          limit: limit, policy: policy.rawValue, engine: engine), progress: progress)
        }
        do {
            await progress("Running locally in the persistent worker")
            return try await PersistentWorkerRegistry.session(interpreter: interpreter, script: script)
                .run(folder: model.folder.path, text: text, limit: limit,
                     engine: engine, policy: policy.rawValue)
        } catch is CancellationError {
            throw CancellationError()
        } catch PersistentWorkerFailure.undelivered {
            // The daemon request never reached Python (unavailable process,
            // or spawn/setup failure): the unchanged one-shot worker is the
            // safe fallback. Post-delivery transport failures and
            // classified runtime failures never fall through, because
            // inference may already have run.
            return try await request(Job(op: "run", folder: model.folder.path, text: text, media: media?.path,
                                          limit: limit, policy: policy.rawValue, engine: engine), progress: progress)
        } catch PersistentWorkerFailure.transport(let message) {
            throw BridgeError(message)
        } catch PersistentWorkerFailure.classified(let message) {
            throw BridgeError(message)
        }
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
        let cancellation = PipeCancellation()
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
                let inputFD = dup(input.fileHandleForWriting.fileDescriptor)
                guard inputFD >= 0 else { throw BridgeError("Unable to duplicate the converter input pipe.") }
                try await Self.writeInput(data, descriptor: inputFD, process: process, cancellation: cancellation)
                try input.fileHandleForWriting.close()
                for try await line in Self.lines(from: output.fileHandleForReading, process: process) {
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
                if !Task.isCancelled { Self.stop(process) }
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
            cancellation.cancel()
            Self.stop(process)
        }
    }

    // Poll instead of waiting forever for EOF: subprocesses may inherit stdout.
    // The duplicate belongs to the reader until it exits, avoiding descriptor reuse
    // when the caller closes its FileHandle during cancellation.
    fileprivate static func lines(from handle: FileHandle, process: Process) -> AsyncThrowingStream<Data, Error> {
        AsyncThrowingStream { stream in
            let descriptor = dup(handle.fileDescriptor)
            guard descriptor >= 0 else {
                stream.finish(throwing: BridgeError("Unable to read the converter output pipe."))
                return
            }
            let cancelled = PipeCancellation()
            stream.onTermination = { _ in cancelled.cancel() }
            DispatchQueue.global(qos: .utility).async {
                defer { Darwin.close(descriptor) }
                var pending = Data()
                var exitedAt: TimeInterval?
                do {
                    var buffer = [UInt8](repeating: 0, count: 16384)
                    while !cancelled.isCancelled {
                        // A descendant may keep writing forever after the worker
                        // exits. Drain for a bounded period, including buffered
                        // result lines, even when the pipe remains readable.
                        if !process.isRunning {
                            let now = ProcessInfo.processInfo.systemUptime
                            if exitedAt == nil { exitedAt = now }
                            if now - exitedAt! >= 0.5 { break }
                        }
                        var event = pollfd(fd: descriptor, events: Int16(POLLIN), revents: 0)
                        let ready = Darwin.poll(&event, 1, 100)
                        if ready < 0 {
                            if errno == EINTR { continue }
                            throw BridgeError("The converter output stream was interrupted.")
                        }
                        if ready == 0 {
                            if !process.isRunning { break }
                            continue
                        }
                        let count = buffer.withUnsafeMutableBytes {
                            Darwin.read(descriptor, $0.baseAddress, $0.count)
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
                    if !cancelled.isCancelled && !pending.isEmpty { stream.yield(pending) }
                    stream.finish()
                } catch { stream.finish(throwing: error) }
            }
        }
    }

    fileprivate static func writeInput(_ data: Data, descriptor fd: Int32, process: Process,
                                   cancellation: PipeCancellation) async throws {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            DispatchQueue.global(qos: .utility).async {
                defer { Darwin.close(fd) }
                let flags = fcntl(fd, F_GETFL)
                guard flags >= 0, fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0 else {
                    continuation.resume(throwing: BridgeError("Unable to prepare the converter input pipe."))
                    return
                }
                do {
                    try data.withUnsafeBytes { bytes in
                        var offset = 0
                        while offset < bytes.count {
                            if cancellation.isCancelled { throw CancellationError() }
                            var event = pollfd(fd: fd, events: Int16(POLLOUT), revents: 0)
                            let ready = Darwin.poll(&event, 1, 100)
                            if ready < 0 && errno == EINTR { continue }
                            if ready < 0 || (ready == 0 && !process.isRunning) {
                                throw BridgeError("The converter input stream was interrupted.")
                            }
                            if ready == 0 { continue }
                            let count = Darwin.write(fd, bytes.baseAddress!.advanced(by: offset), bytes.count - offset)
                            if count < 0 && (errno == EINTR || errno == EAGAIN) { continue }
                            guard count > 0 else { throw BridgeError("The converter input stream was interrupted.") }
                            offset += count
                        }
                    }
                    continuation.resume()
                } catch { continuation.resume(throwing: error) }
            }
        }
    }

    fileprivate static func stop(_ process: Process) {
        guard process.isRunning else { return }
        process.terminate()
        DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + 1) {
            if process.isRunning { kill(process.processIdentifier, SIGKILL) }
        }
    }

    /// Wait for cleanup without blocking Swift's cooperative executor, including on cancellation.
    fileprivate static func waitForExit(_ process: Process) async {
        guard process.isRunning else { return }
        await withCheckedContinuation { continuation in
            DispatchQueue.global(qos: .utility).async {
                process.waitUntilExit()
                continuation.resume()
            }
        }
    }
}

enum PersistentWorkerFailure: Error {
    /// The request was never delivered to Python, so a one-shot retry
    /// cannot double-execute inference.
    case undelivered(String)
    /// Delivery may have happened but no correlated reply arrived; the
    /// outcome is indeterminate and must not fall back.
    case transport(String)
    case classified(String)
}

enum PersistentWorkerRegistry {
    private static let lock = NSLock()
    private static var sessions: [String: PersistentWorkerSession] = [:]

    static func session(interpreter: URL, script: URL) -> PersistentWorkerSession {
        let key = interpreter.path + "\u{0}" + script.path
        lock.lock()
        defer { lock.unlock() }
        if let existing = sessions[key] { return existing }
        let created = PersistentWorkerSession(interpreter: interpreter, script: script)
        sessions[key] = created
        return created
    }

    static func shutdownAll() async {
        let all = lock.withLock { () -> [PersistentWorkerSession] in
            defer { sessions.removeAll() }
            return Array(sessions.values)
        }
        for session in all { await session.shutdown() }
    }
}

actor PersistentWorkerSession {
    private let interpreter: URL
    private let script: URL
    private var process: Process?
    private var input: Pipe?
    private var output: Pipe?
    private var reader: Task<Void, Never>?
    private var pending: [String: CheckedContinuation<SessionReply, Error>] = [:]
    private var deadlines: [String: Task<Void, Never>] = [:]
    private let requestTimeoutNanoseconds: UInt64
    private var writeTail: Task<Void, Never>?
    private var writeTokens: [String: PipeCancellation] = [:]
    private var writingID: String?
    private var generation = 0
    private var nextID = 0
    private var shuttingDown = false

    init(interpreter: URL, script: URL, requestTimeoutNanoseconds: UInt64 = 600_000_000_000) {
        self.interpreter = interpreter
        self.script = script
        self.requestTimeoutNanoseconds = requestTimeoutNanoseconds
    }

    deinit {
        for deadline in deadlines.values { deadline.cancel() }
        reader?.cancel()
        if let process, process.isRunning { process.terminate() }
    }

    func run(folder: String, text: String, limit: Int, engine: String, policy: String) async throws -> MediaPrediction {
        try Task.checkCancellation()
        let id = makeID("run")
        let request = SessionRequest(
            op: "session_run", requestId: id, folder: folder, text: text, limit: limit,
            engine: engine, policy: policy,
            manualLock: SessionManualLock(engine: engine, policy: policy))
        let reply = try await submit(request)
        if let error = reply.error, !error.isEmpty {
            throw PersistentWorkerFailure.classified(error)
        }
        guard let payload = reply.result else {
            throw PersistentWorkerFailure.transport("Persistent worker returned no result for \(id).")
        }
        if payload.status == "cancelled" { throw CancellationError() }
        guard payload.status == "ok" else {
            throw PersistentWorkerFailure.classified(payload.error ?? "Persistent worker failed (\(payload.status ?? "unknown")).")
        }
        guard let raw = payload.output, let text = raw.text,
              let elapsed = raw.elapsedMilliseconds ?? payload.elapsedMilliseconds,
              let plan = raw.plan, let tokens = raw.outputTokens else {
            throw PersistentWorkerFailure.classified("Persistent worker returned an incomplete prediction.")
        }
        return MediaPrediction(text: text, elapsedMilliseconds: elapsed, plan: plan,
                                outputTokens: tokens, vector: raw.vector, logits: raw.logits)
    }

    func unload(folder: String?) async throws -> Int {
        let request = SessionRequest(op: "session_unload", requestId: makeID("unload"), folder: folder)
        let reply = try await submit(request)
        if let error = reply.error, !error.isEmpty {
            throw PersistentWorkerFailure.classified(error)
        }
        return reply.result?.unloaded ?? 0
    }

    func shutdown() async {
        guard !shuttingDown else { return }
        shuttingDown = true
        let waiting = pending
        pending.removeAll()
        cancelDeadlines()
        for continuation in waiting.values { continuation.resume(throwing: CancellationError()) }
        guard let process, process.isRunning else {
            cleanup()
            return
        }
        let gen = generation
        try? enqueue(SessionRequest(op: "session_shutdown", requestId: makeID("shutdown")), requestID: nil)
        var deadline = Date().addingTimeInterval(2)
        while process.isRunning && Date() < deadline {
            try? await Task.sleep(nanoseconds: 100_000_000)
        }
        if process.isRunning { process.terminate() }
        deadline = Date().addingTimeInterval(1)
        while process.isRunning && Date() < deadline {
            try? await Task.sleep(nanoseconds: 100_000_000)
        }
        if process.isRunning { kill(process.processIdentifier, SIGKILL) }
        await Worker.waitForExit(process)
        if gen == generation { cleanup() }
    }

    private func makeID(_ prefix: String) -> String {
        nextID += 1
        return "\(prefix)-\(generation)-\(nextID)"
    }

    private func submit(_ request: SessionRequest) async throws -> SessionReply {
        try Task.checkCancellation()
        try ensureProcess()
        let reply = try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<SessionReply, Error>) in
                pending[request.requestId] = continuation
                let id = request.requestId
                let gen = generation
                deadlines[id] = Task { [weak self, requestTimeoutNanoseconds] in
                    do { try await Task.sleep(nanoseconds: requestTimeoutNanoseconds) }
                    catch { return }
                    await self?.expire(requestId: id, generation: gen)
                }
                do {
                    try enqueue(request, requestID: request.requestId)
                } catch PersistentWorkerFailure.undelivered(let message) {
                    pending[request.requestId] = nil
                    deadlines.removeValue(forKey: request.requestId)?.cancel()
                    continuation.resume(throwing: PersistentWorkerFailure.undelivered(message))
                } catch PersistentWorkerFailure.transport(let message) {
                    // A failed/partial stdin write may still have been
                    // accepted by Python, so this is indeterminate: never
                    // remap it to undelivered or fall back to one-shot.
                    pending[request.requestId] = nil
                    deadlines.removeValue(forKey: request.requestId)?.cancel()
                    continuation.resume(throwing: PersistentWorkerFailure.transport(message))
                } catch PersistentWorkerFailure.classified(let message) {
                    pending[request.requestId] = nil
                    deadlines.removeValue(forKey: request.requestId)?.cancel()
                    continuation.resume(throwing: PersistentWorkerFailure.classified(message))
                } catch {
                    pending[request.requestId] = nil
                    deadlines.removeValue(forKey: request.requestId)?.cancel()
                    continuation.resume(throwing: PersistentWorkerFailure.transport(error.localizedDescription))
                }
            }
        } onCancel: {
            Task { await self.cancel(requestId: request.requestId) }
        }
        guard reply.requestId == request.requestId else {
            throw PersistentWorkerFailure.transport("Persistent worker reply correlation failed.")
        }
        return reply
    }

    private func cancel(requestId: String) {
        guard let continuation = pending.removeValue(forKey: requestId) else { return }
        deadlines.removeValue(forKey: requestId)?.cancel()
        continuation.resume(throwing: CancellationError())
        if let token = writeTokens.removeValue(forKey: requestId) {
            token.cancel()
            if writingID == requestId {
                // A partial JSON line cannot safely share the daemon stream.
                handleTermination(generation: generation)
            }
        } else {
            try? enqueue(SessionRequest(op: "session_cancel", requestId: requestId), requestID: nil)
        }
    }

    private func expire(requestId: String, generation gen: Int) {
        guard gen == generation, let continuation = pending.removeValue(forKey: requestId) else { return }
        deadlines.removeValue(forKey: requestId)?.cancel()
        // Delivery may already have occurred. Do not retry, and discard this
        // daemon so a late reply or an incomplete write cannot corrupt reuse.
        continuation.resume(throwing: PersistentWorkerFailure.transport("Persistent worker request timed out; its outcome is unknown."))
        handleTermination(generation: gen)
    }

    private func cancelDeadlines() {
        for task in deadlines.values { task.cancel() }
        deadlines.removeAll()
    }

    private func ensureProcess() throws {
        guard !shuttingDown else { throw CancellationError() }
        if let process {
            if process.isRunning, input != nil, output != nil { return }
            // A submit may beat both the EOF and Process termination tasks.
            // Resolve pending continuations before changing generations.
            handleTermination(generation: generation)
        }
        guard FileManager.default.isExecutableFile(atPath: interpreter.path),
              FileManager.default.isReadableFile(atPath: script.path) else {
            throw PersistentWorkerFailure.undelivered("Converter unavailable. Run scripts/setup.sh from the project or choose Python in Settings.")
        }
        generation += 1
        let gen = generation
        let proc = Process()
        proc.executableURL = interpreter
        var env = ProcessInfo.processInfo.environment
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc.environment = env
        proc.arguments = ["-I", "-B", script.path, "--daemon"]
        proc.currentDirectoryURL = script.deletingLastPathComponent()
        let inputPipe = Pipe()
        let outputPipe = Pipe()
        guard fcntl(inputPipe.fileHandleForWriting.fileDescriptor, F_SETNOSIGPIPE, 1) == 0 else {
            throw PersistentWorkerFailure.undelivered("Unable to prepare the persistent worker input pipe.")
        }
        proc.standardInput = inputPipe
        proc.standardOutput = outputPipe
        proc.standardError = FileHandle.nullDevice
        proc.terminationHandler = { [weak self] _ in
            Task { await self?.handleTermination(generation: gen) }
        }
        do {
            try proc.run()
        } catch {
            throw PersistentWorkerFailure.undelivered("Persistent worker failed to start: \(error.localizedDescription)")
        }
        process = proc
        input = inputPipe
        output = outputPipe
        reader = Task { [weak self] in
            await self?.readLoop(generation: gen, handle: outputPipe.fileHandleForReading, process: proc)
        }
    }

    private func readLoop(generation gen: Int, handle: FileHandle, process: Process) async {
        let decoder = JSONDecoder()
        do {
            for try await line in Worker.lines(from: handle, process: process) {
                guard gen == generation else { return }
                guard let reply = try? decoder.decode(SessionReply.self, from: line),
                      let id = reply.requestId,
                      let continuation = pending.removeValue(forKey: id) else { continue }
                deadlines.removeValue(forKey: id)?.cancel()
                continuation.resume(returning: reply)
            }
        } catch {
            // EOF or read failure: fall through to the shared cleanup below.
        }
        if gen == generation { handleTermination(generation: gen) }
    }

    private func handleTermination(generation gen: Int) {
        guard gen == generation else { return }
        generation += 1
        let waiting = pending
        pending.removeAll()
        cancelDeadlines()
        for continuation in waiting.values {
            continuation.resume(throwing: PersistentWorkerFailure.transport("Persistent worker exited unexpectedly."))
        }
        if let process { Worker.stop(process) }
        cleanup()
    }

    private func cleanup() {
        for token in writeTokens.values { token.cancel() }
        writeTokens.removeAll()
        writingID = nil
        writeTail = nil
        reader?.cancel()
        reader = nil
        if let input { try? input.fileHandleForWriting.close() }
        if let output { try? output.fileHandleForReading.close() }
        process = nil
        input = nil
        output = nil
    }

    /// Serialize writes without blocking the session actor. Partial delivery
    /// is always indeterminate and invalidates the daemon stream.
    private func enqueue<T: Encodable>(_ value: T, requestID: String?) throws {
        guard input != nil, process != nil else {
            throw PersistentWorkerFailure.undelivered("Persistent worker is not running.")
        }
        var data = try JSONEncoder().encode(value)
        data.append(10)
        let token = PipeCancellation()
        if let requestID { writeTokens[requestID] = token }
        let previous = writeTail
        let gen = generation
        writeTail = Task { [weak self] in
            await previous?.value
            await self?.writeQueued(data, generation: gen, requestID: requestID, token: token)
        }
    }

    private func writeQueued(_ data: Data, generation gen: Int, requestID: String?,
                             token: PipeCancellation) async {
        guard gen == generation, !token.isCancelled, let input, let process else { return }
        let fd = dup(input.fileHandleForWriting.fileDescriptor)
        guard fd >= 0 else {
            handleTermination(generation: gen)
            return
        }
        writingID = requestID
        do {
            try await Worker.writeInput(data, descriptor: fd, process: process, cancellation: token)
            guard gen == generation else { return }
            if let requestID { writeTokens.removeValue(forKey: requestID) }
            writingID = nil
        } catch {
            guard gen == generation else { return }
            if let requestID, let continuation = pending.removeValue(forKey: requestID) {
                deadlines.removeValue(forKey: requestID)?.cancel()
                continuation.resume(throwing: PersistentWorkerFailure.transport("Persistent worker write failed: \(error.localizedDescription)"))
            }
            handleTermination(generation: gen)
        }
    }

    private struct SessionManualLock: Encodable {
        let engine: String
        let policy: String?
    }

    private struct SessionRequest: Encodable {
        let op: String
        let requestId: String
        var folder: String? = nil
        var text: String? = nil
        var limit: Int? = nil
        var engine: String? = nil
        var policy: String? = nil
        var manualLock: SessionManualLock? = nil
    }

    private struct SessionReply: Decodable {
        let requestId: String?
        let result: Payload?
        let error: String?

        struct Payload: Decodable {
            let status: String?
            let output: RawOutput?
            let error: String?
            let elapsedMilliseconds: Double?
            let unloaded: Int?

            struct RawOutput: Decodable {
                let text: String?
                let elapsedMilliseconds: Double?
                let plan: String?
                let outputTokens: Int?
                let vector: [Float]?
                let logits: [Float]?
            }
        }
    }
}

fileprivate final class PipeCancellation: @unchecked Sendable {
    private let lock = NSLock()
    private var cancelled = false
    var isCancelled: Bool { lock.withLock { cancelled } }
    func cancel() { lock.withLock { cancelled = true } }
}
