import Foundation

enum OperationDeadline {
    /// Optional loads can be inside a non-interruptible Core ML call. A task
    /// group would wait for that child even after the deadline. Stop waiting,
    /// discard late output and cancel the pipeline at its next safe boundary.
    static func before<T: Sendable>(_ deadline: ContinuousClock.Instant?,
                                    message: String = "Quick comparison timed out. Deferred to idle testing.",
                                    operation: @Sendable @escaping () async throws -> T) async throws -> T {
        guard let deadline else { return try await operation() }
        try Task.checkCancellation()
        let (stream, continuation) = AsyncThrowingStream<T, Error>.makeStream()
        let work = Task {
            do {
                let value = try await operation()
                continuation.yield(value)
                continuation.finish()
            } catch { continuation.finish(throwing: error) }
        }
        let timer = Task {
            do {
                try await Task.sleep(until: deadline, clock: .continuous)
                continuation.finish(throwing: BridgeError(message))
            } catch { /* The work finished before its deadline. */ }
        }
        defer {
            work.cancel()
            timer.cancel()
            continuation.finish()
        }
        var iterator = stream.makeAsyncIterator()
        guard let value = try await iterator.next() else { throw CancellationError() }
        try Task.checkCancellation()
        return value
    }
}
