import Foundation

public enum PerformanceGoal: String, Codable, Sendable {
    case balanced, fastestCompletion, fastestStart, highestThroughput
}

public struct EngineChoice: Codable, Hashable, Sendable {
    public let engine: String
    public let policy: ComputePolicy
    public init(engine: String, policy: ComputePolicy) {
        self.engine = engine
        self.policy = policy
    }
}

/// A local performance summary. Never store prompts or generated content here.
public struct PerformanceObservation: Codable, Sendable {
    public let choice: EngineChoice
    public let workload: String
    public let completionMilliseconds: Double
    public let firstVisibleMilliseconds: Double?
    public let outputItems: Int
    public let succeeded: Bool
    public let qualified: Bool
    public let recordedAt: Date
    public init(choice: EngineChoice, workload: String, completionMilliseconds: Double,
                firstVisibleMilliseconds: Double? = nil, outputItems: Int = 1,
                succeeded: Bool = true, qualified: Bool, recordedAt: Date = Date()) {
        self.choice = choice
        self.workload = workload
        self.completionMilliseconds = completionMilliseconds
        self.firstVisibleMilliseconds = firstVisibleMilliseconds
        self.outputItems = outputItems
        self.succeeded = succeeded
        self.qualified = qualified
        self.recordedAt = recordedAt
    }
}

public struct PerformanceProfile: Codable, Sendable {
    /// Caller must scope this to the same model revision, task, configuration,
    /// software versions and cold/warm workload before adding observations.
    public var observations: [PerformanceObservation]
    public var manualLock: EngineChoice?
    public init(observations: [PerformanceObservation] = [], manualLock: EngineChoice? = nil) {
        self.observations = observations
        self.manualLock = manualLock
    }
}

public enum PerformanceSelection {
    /// A lock wins even when it has no measurements; failure must not silently
    /// unlock or switch. Start-sensitive goals require actual visible timings.
    public static func recommend(profile: PerformanceProfile, workload: String,
                                 goal: PerformanceGoal = .balanced,
                                 firstVisibleLimitMilliseconds: Double = 1000) -> EngineChoice? {
        if let lock = profile.manualLock { return lock }
        let valid = profile.observations.filter {
            $0.workload == workload && $0.succeeded && $0.qualified &&
            $0.completionMilliseconds.isFinite && $0.completionMilliseconds > 0 && $0.outputItems > 0
        }
        let grouped = Dictionary(grouping: valid, by: \.choice)
        struct Row {
            let choice: EngineChoice
            let completion: Double
            let start: Double?
            let rate: Double
        }
        func median(_ values: [Double]) -> Double? {
            let s = values.sorted()
            guard !s.isEmpty else { return nil }
            let i = s.count / 2
            return s.count % 2 == 0 ? (s[i - 1] + s[i]) / 2 : s[i]
        }
        let rows = grouped.compactMap { choice, observations -> Row? in
            guard let completion = median(observations.map(\.completionMilliseconds)),
                  let rate = median(observations.map { Double($0.outputItems) / $0.completionMilliseconds }) else { return nil }
            let starts = observations.compactMap(\.firstVisibleMilliseconds).filter { $0.isFinite && $0 >= 0 }
            return Row(choice: choice, completion: completion, start: median(starts), rate: rate)
        }
        switch goal {
        case .fastestCompletion:
            return rows.min { $0.completion < $1.completion }?.choice
        case .highestThroughput:
            return rows.max { $0.rate < $1.rate }?.choice
        case .fastestStart:
            return rows.filter { $0.start != nil }.min { $0.start! < $1.start! }?.choice
        case .balanced:
            let measured = rows.filter { $0.start != nil }
            let within = measured.filter { $0.start! <= firstVisibleLimitMilliseconds }
            if !within.isEmpty { return within.min { $0.completion < $1.completion }?.choice }
            return measured.min { $0.start! < $1.start! }?.choice
        }
    }
}
