import Foundation

/// Chooses a bounded set for an idle-time comparison. Estimates must describe
/// the same model, workload, and measurement conditions as the comparison.
public enum Exploration {
    public static func shortlist(
        eligible: [EngineChoice], incumbent: EngineChoice,
        estimates: [EngineChoice: (milliseconds: Double, confidence: Double, samples: Int)],
        rotation: Int
    ) -> [EngineChoice] {
        var seen = Set<EngineChoice>()
        let unique = eligible.filter { seen.insert($0).inserted }
        guard seen.contains(incumbent) else { return [] }
        let challengers = unique.filter { $0 != incumbent }
        guard !challengers.isEmpty else { return [incumbent] }

        // Every fourth pass visits the next candidate regardless of its score.
        // The other passes favor low predicted latency and uncertain estimates.
        let index: Int
        if rotation % 4 == 0 {
            let cycle = rotation / 4
            let remainder = cycle % challengers.count
            index = remainder < 0 ? remainder + challengers.count : remainder
        } else {
            func score(_ choice: EngineChoice) -> Double {
                // A missing estimate is genuinely unexplored; a malformed one
                // must not be mistaken for evidence of a promising candidate.
                guard let e = estimates[choice] else { return -.infinity }
                guard e.milliseconds.isFinite, e.milliseconds > 0,
                      e.confidence.isFinite, (0...1).contains(e.confidence), e.samples > 0 else {
                    return .infinity
                }
                // Optimistic latency gives under-sampled choices a chance without
                // allowing a confidence value to produce negative timings.
                let uncertainty = max(1 - e.confidence, 1 / sqrt(Double(e.samples)))
                return e.milliseconds * (1 - min(0.9, uncertainty * 0.5))
            }
            index = challengers.indices.min { score(challengers[$0]) < score(challengers[$1]) }!
        }
        return [incumbent, challengers[index]]
    }
}
