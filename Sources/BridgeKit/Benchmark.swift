import Foundation

/// Timings cover the entire pipeline call, including preprocessing and decoding.
/// They do not establish which processor executed a Core ML operation.
public struct BenchmarkResult: Codable, Sendable {
    public let engine: String
    public let policy: ComputePolicy
    public let coldMilliseconds: Double
    public let warmMilliseconds: [Double]
    public let medianMilliseconds: Double
    public let plan: String
    public let quality: String
    /// Absent on reports saved before hardware evidence was recorded.
    public private(set) var hardwareEvidence: HardwareEvidence? = nil
    /// Timestamp of this row, retained when an abbreviated report is refreshed.
    public private(set) var measuredAt: Date? = nil

    func recordingEvidence() -> Self {
        var row = self
        row.hardwareEvidence = HardwareEvidence(engine: engine, policy: policy, plan: plan)
        row.measuredAt = Date()
        return row
    }
    public var failedValidation: Bool {
        !qualified && (quality == "Failed repeatability" || quality == "Differs from reference")
    }

    static func assessment(repeats: Int, required: Int, consistent: Bool,
                           referenceValidated: Bool, matches: Bool) -> String {
        if repeats < required { return "Provisional: only \(repeats) of \(required) repeats completed" }
        if !consistent { return "Failed repeatability" }
        if !referenceValidated { return "Provisional: reference not validated against source" }
        return matches ? "Matches validated reference" : "Differs from reference"
    }
    public let qualified: Bool
    /// First decoded prefix ready for UI delivery; not measured on screen.
    public let firstReadyMilliseconds: Double?
    public let outputItems: Int
    public let firstVisibleMilliseconds: Double? // No UI is present during a benchmark.
}

public struct BenchmarkFailure: Codable, Sendable {
    public let engine: String
    public let policy: ComputePolicy
    public let message: String
}

public struct BenchmarkReport: Codable, Sendable {
    public let results: [BenchmarkResult]
    public let failures: [BenchmarkFailure]
    /// Provisional fastest qualifying result for this exact short workload.
    public let recommended: BenchmarkResult?
    public let workload: String
    public let createdAt: Date
}

public actor BenchmarkRunner {
    public init() {}

    /// Runs sequentially with fallback disabled, so a failed policy cannot be
    /// credited for a CPU retry. Call only when it is safe to use resources.
    public func run(model: LocalModel, text: String, media: URL? = nil, limit: Int = 8,
                    worker: Worker, background: Bool = false,
                    rotation: Int = 0,
                    shortlist: [EngineChoice]? = nil, initialChallenger: EngineChoice? = nil,
                    progress: @escaping ProgressUpdate = { _ in }) async throws -> BenchmarkReport {
        let policies: [ComputePolicy] = [.cpuOnly, .cpuAndGPU, .cpuAndNeuralEngine, .all]
        var candidates = model.components.isEmpty ? [] : policies.map { ("coreml", $0) }
        // Keep the validated baseline first. Compare optional packages as
        // distinct engines so a timing never leaks into the original policy.
        for engine in model.extraEngines {
            candidates.append(contentsOf: policies.map { (engine, $0) })
        }
        if model.hasSource { candidates.append(("source", .cpuOnly)) }
        var quickPolicy: ComputePolicy?
        if !background, model.validated, !model.components.isEmpty, let challenger = initialChallenger,
           challenger.engine == "coreml", challenger.policy != .cpuOnly, policies.contains(challenger.policy) {
            quickPolicy = challenger.policy
            candidates.removeAll { $0.0 == "coreml" && $0.1 == challenger.policy }
            candidates.insert(("coreml", challenger.policy), at: 1)
        }
        if background {
            candidates = Self.backgroundCandidates(candidates, shortlist: shortlist, rotation: rotation)
        }
        var results: [BenchmarkResult] = []
        var failures: [BenchmarkFailure] = []
        var reference: TextOutput?
        var referenceValidated = false
        var firstSuccess: ContinuousClock.Instant?
        for (name, policy) in candidates {
            try Task.checkCancellation()
            // A failed prediction must not eliminate the other policies.
            // Preserve the original time budget when expanding the search.
            if name == "coreml", policy != .cpuOnly, let quickPolicy, policy != quickPolicy,
               results.contains(where: { $0.engine == "coreml" && $0.policy == quickPolicy && $0.qualified }) {
                continue
            }
            // The first source invocation can include worker and weight loading.
            // Defer it when a validated Core ML comparison already exists.
            if !background && name == "source" && results.contains(where: { $0.engine == "coreml" && $0.qualified }) {
                await progress("Source comparison queued for idle time")
                continue
            }
            if !background, let firstSuccess, firstSuccess.duration(to: .now) > .seconds(10) {
                break
            }
            await progress("Testing \(name) · \(policy.rawValue)")
            let pipeline = TextPipeline()
            do {
                func timed() async throws -> (RunReport, Double, Double?) {
                    let deadline = background ? nil : firstSuccess?.advanced(by: .seconds(10))
                    return try await OperationDeadline.before(deadline) {
                        let start = ContinuousClock.now
                        let ready = ReadyTime()
                        let report = try await pipeline.run(model: model, text: text, limit: limit,
                            policy: policy, worker: worker, media: media, engine: name,
                            allowFallback: false, onText: { _ in await ready.mark() })
                        let d = start.duration(to: .now).components
                        let first = await ready.value()
                        let readyMilliseconds = first.map { instant in
                            let duration = start.duration(to: instant).components
                            return Double(duration.seconds) * 1000 + Double(duration.attoseconds) / 1e15
                        }
                        return (report, Double(d.seconds) * 1000 + Double(d.attoseconds) / 1e15, readyMilliseconds)
                    }
                }
                let (cold, coldTime, firstReady) = try await timed()
                if firstSuccess == nil { firstSuccess = .now }
                if reference == nil && (model.components.isEmpty || (name == "coreml" && policy == .cpuOnly)) {
                    reference = cold.output
                    referenceValidated = model.validated
                }
                var times: [Double] = []
                var consistent = true
                for _ in 0..<(background ? 5 : 3) {
                    try Task.checkCancellation()
                    // Do not launch another slow load after the budget is used.
                    // An in-flight model call can still exceed this limit.
                    if !background && (coldTime >= 10_000 || firstSuccess!.duration(to: .now) >= .seconds(10)) { break }
                    let (run, milliseconds, _) = try await timed()
                    times.append(milliseconds)
                    consistent = consistent && Self.sameOutput(cold.output, run.output)
                }
                let matches = reference.map { Self.sameOutput($0, cold.output) } ?? false
                let requiredRuns = background ? 5 : 3
                let qualified = times.count == requiredRuns && consistent && matches && referenceValidated
                let quality = BenchmarkResult.assessment(repeats: times.count, required: requiredRuns,
                    consistent: consistent, referenceValidated: referenceValidated, matches: matches)
                let sorted = times.sorted()
                let outputItems: Int
                if case .generation(_, let tokens, _) = cold.output { outputItems = tokens }
                else { outputItems = 1 }
                results.append(BenchmarkResult(engine: name, policy: policy,
                    coldMilliseconds: coldTime, warmMilliseconds: times,
                    medianMilliseconds: sorted.isEmpty ? coldTime : sorted[sorted.count / 2], plan: cold.plan,
                    quality: quality, qualified: qualified, firstReadyMilliseconds: firstReady,
                    outputItems: outputItems, firstVisibleMilliseconds: nil).recordingEvidence())
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                failures.append(BenchmarkFailure(engine: name, policy: policy, message: error.localizedDescription))
            }
        }
        let winner = results.filter(\.qualified)
            .min { $0.medianMilliseconds < $1.medianMilliseconds }
        let method = model.details.task.requiresMedia ? "media worker reloads each run" : "Core ML repeated session, eligible text source sessions may be reused"
        return BenchmarkReport(results: results, failures: failures, recommended: winner,
                               workload: "\(model.details.task.rawValue), limit \(limit) · \(method)",
                               createdAt: Date())
    }

    /// The first full pass compares the source promptly after the CPU baseline.
    /// Subsequent passes rotate the remaining choices so interrupted work does
    /// not repeatedly favor the same challenger.
    static func backgroundCandidates(_ candidates: [(String, ComputePolicy)],
                                     shortlist: [EngineChoice]?, rotation: Int) -> [(String, ComputePolicy)] {
        var ordered = candidates
        if let shortlist {
            let requested = Set(shortlist)
            let reference = EngineChoice(engine: "coreml", policy: .cpuOnly)
            ordered = ordered.filter { name, policy in
                let choice = EngineChoice(engine: name, policy: policy)
                return choice == reference || requested.contains(choice)
            }
            if let index = ordered.firstIndex(where: { $0.0 == "coreml" && $0.1 == .cpuOnly }) {
                let reference = ordered.remove(at: index)
                ordered.insert(reference, at: 0)
            }
        } else if !ordered.isEmpty {
            var others = Array(ordered.dropFirst())
            if !others.isEmpty {
                let offset = ((rotation % others.count) + others.count) % others.count
                others = Array(others[offset...]) + Array(others[..<offset])
                if rotation == 0, let index = others.firstIndex(where: { $0.0 == "source" && $0.1 == .cpuOnly }) {
                    let source = others.remove(at: index)
                    others.insert(source, at: 0)
                }
                ordered = [ordered[0]] + others
            }
        }
        return ordered
    }

    private static func sameOutput(_ a: TextOutput, _ b: TextOutput) -> Bool {
        switch (a, b) {
        case let (.generation(x, n, _), .generation(y, m, _)):
            if x.hasPrefix("Image–text cosine similarity: "), y.hasPrefix("Image–text cosine similarity: "),
               let a = Double(x.split(separator: " ").last ?? ""), let b = Double(y.split(separator: " ").last ?? "") {
                return abs(a - b) <= 0.01
            }
            return x == y && n == m
        case let (.classification(x), .classification(y)):
            return x.count == y.count && zip(x, y).allSatisfy {
                $0.label == $1.label && abs($0.probability - $1.probability) <= 0.01
            }
        case let (.embedding(x, _), .embedding(y, _)):
            return x.count == y.count && zip(x, y).allSatisfy { abs($0 - $1) <= 0.01 }
        default:
            return false
        }
    }
}

private actor ReadyTime {
    private var instant: ContinuousClock.Instant?
    func mark() { if instant == nil { instant = .now } }
    func value() -> ContinuousClock.Instant? { instant }
}

extension BenchmarkReport {
    /// Preserve untested alternatives only within the same fixture. A failed
    /// retry must evict the old successful row, including a previous winner.
    public func refreshing(_ previous: BenchmarkReport?) -> BenchmarkReport {
        guard let previous, previous.workload == workload else { return self }
        let tested = Set(results.map { EngineChoice(engine: $0.engine, policy: $0.policy) } +
                         failures.map { EngineChoice(engine: $0.engine, policy: $0.policy) })
        let rows = results + previous.results.filter {
            !tested.contains(EngineChoice(engine: $0.engine, policy: $0.policy))
        }
        let errors = failures + previous.failures.filter {
            !tested.contains(EngineChoice(engine: $0.engine, policy: $0.policy))
        }
        return BenchmarkReport(results: rows, failures: errors,
            recommended: rows.filter(\.qualified).min { $0.medianMilliseconds < $1.medianMilliseconds },
            workload: workload, createdAt: createdAt)
    }
}
