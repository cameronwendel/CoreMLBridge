import BridgeKit
import Foundation

/// Why `route(state:report:key:features:generation:)` returned its choice.
/// Kept separate from the choice itself so the UI never presents a
/// prediction as a measurement, or a measurement as a prediction.
enum RoutingBasis: String {
    case manualLock
    case measured
    case predicted
    case unavailable
}

/// Shared across models on this installation. Treat interactive and synthetic
/// latencies separately: e.g. the fixture has a much smaller generation limit.
struct RoutingMemory: Codable {
    var environment: String
    var live = AdaptivePredictor()
    var fixture = AdaptivePredictor()

    static let storageKey = "adaptive.routing.v1"

    static func load(_ defaults: UserDefaults, environment: String) -> Self {
        if let data = defaults.data(forKey: storageKey),
           let saved = try? JSONDecoder().decode(Self.self, from: data),
           saved.environment == environment { return saved }
        return Self(environment: environment)
    }

    func save(_ defaults: UserDefaults) {
        if let data = try? JSONEncoder().encode(self) { defaults.set(data, forKey: Self.storageKey) }
    }

    mutating func learn(_ report: BenchmarkReport, features: [Double]) {
        for row in report.results {
            if row.qualified {
                fixture.record(features: features, choice: row.choice,
                               milliseconds: row.medianMilliseconds, succeeded: true)
            } else if row.failedValidation {
                // Incomplete runs and unvalidated references are provisional,
                // not evidence that this configuration failed validation.
                fixture.record(features: features, choice: row.choice,
                               milliseconds: 0, succeeded: false)
            }
        }
        for row in report.failures {
            fixture.record(features: features, choice: EngineChoice(engine: row.engine, policy: row.policy),
                           milliseconds: 0, succeeded: false)
        }
    }

    /// A high-confidence prediction can reduce the initial comparison to CPU
    /// and one challenger. Both still have to pass this model's quality checks.
    func initialChallenger(features: [Double]) -> EngineChoice? {
        let policies: [ComputePolicy] = [.cpuOnly, .cpuAndGPU, .cpuAndNeuralEngine, .all]
        var candidates: [(EngineChoice, Double)] = []
        for policy in policies {
            let choice = EngineChoice(engine: "coreml", policy: policy)
            guard let forecast = fixture.estimate(features: features, choice: choice),
                  forecast.confidence >= 0.65 else {
                if policy == .cpuOnly { return nil }
                continue
            }
            if policy != .cpuOnly { candidates.append((choice, forecast.milliseconds)) }
        }
        return candidates.min { $0.1 < $1.1 }?.0
    }

    /// Local evidence and manual controls always override a transferred latency
    /// estimate. Require support for both sides and a meaningful predicted gain.
    func route(state: ModelPerformance, report: BenchmarkReport?, key: String,
               features: [Double], generation: Bool) -> (choice: EngineChoice?, reason: String, basis: RoutingBasis) {
        if let lock = state.profile.manualLock { return (lock, "Manual selection", .manualLock) }
        guard let report, let base = state.choice(workload: key, generation: generation, report: report)
        else { return (nil, "Awaiting a validated comparison", .unavailable) }
        let eligible = Set(state.eligibleRows(workload: key, report: report).map(\.choice))
        guard eligible.contains(base) else { return (nil, "No qualified configuration", .unavailable) }
        let history = state.profile.observations.filter { $0.workload == key && eligible.contains($0.choice) && state.observationIsCurrent($0) }
        let valid = history.filter { $0.qualified && $0.succeeded }
        if Dictionary(grouping: valid, by: \.choice).values.filter({ $0.count >= 3 }).count >= 2 {
            return (base, "Measured on similar requests for this model", .measured)
        }
        let fallback: (EngineChoice?, String, RoutingBasis) = (base, "Validated benchmark for this model", .measured)
        guard !generation || state.goal == .fastestCompletion,
              let current = live.estimate(features: features, choice: base),
              current.confidence >= 0.6 else { return fallback }
        var best = base
        var estimate = current
        for choice in eligible where choice != base {
            guard history.last(where: { $0.choice == choice })?.succeeded != false,
                  let candidate = live.estimate(features: features, choice: choice),
                  candidate.confidence >= 0.6, candidate.milliseconds < estimate.milliseconds,
                  report.results.contains(where: { row in
                      row.choice == choice && row.qualified &&
                      row.medianMilliseconds <= (report.results.first { $0.choice == base }?.medianMilliseconds ?? 0) * 1.1
                  }) else { continue }
            best = choice
            estimate = candidate
        }
        guard estimate.milliseconds < current.milliseconds * 0.9 else { return fallback }
        return (best, String(format: "Similar workloads · estimated %.2f ms · confidence %.0f%%",
                             estimate.milliseconds, estimate.confidence * 100), .predicted)
    }
}
