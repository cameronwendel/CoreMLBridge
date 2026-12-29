import Foundation

/// A bounded, local predictor over normalized numeric workload features.
/// Callers must use a consistent feature order and normalization across records.
/// Only numeric features, engine choices, timings, and outcomes are retained.
public struct AdaptivePredictor: Codable, Sendable {
    private struct Sample: Codable, Sendable {
        let features: [Double]
        let choice: EngineChoice
        let milliseconds: Double
        let succeeded: Bool
    }

    private static let capacity = 256
    private static let maxDimensions = 64
    private var samples: [Sample] = []

    public init() {}

    /// Invalid features or successful timings are ignored. Failures affect
    /// confidence, but their elapsed time does not enter the timing estimate.
    public mutating func record(features: [Double], choice: EngineChoice,
                                milliseconds: Double, succeeded: Bool) {
        guard Self.valid(features), !succeeded || (milliseconds.isFinite && milliseconds > 0) else { return }
        samples.append(Sample(features: features, choice: choice,
                              milliseconds: succeeded ? milliseconds : 0, succeeded: succeeded))
        if samples.count > Self.capacity { samples.removeFirst(samples.count - Self.capacity) }
    }

    /// Estimates only from successful measurements of the same choice and
    /// feature dimension. Confidence incorporates proximity, recency, sample
    /// support, timing variability, and nearby failures; it is not a probability.
    public func estimate(features: [Double], choice: EngineChoice) -> (milliseconds: Double, confidence: Double, samples: Int)? {
        guard Self.valid(features) else { return nil }
        var successful: [(weight: Double, value: Double)] = []
        var failureWeight = 0.0
        // A comparison adds one row per policy. Other policies in the
        // same comparison must not age this choice multiple times.
        var age = 0
        for sample in samples.reversed() {
            guard sample.choice == choice, sample.features.count == features.count,
                  Self.valid(sample.features) else { continue }
            let distances = zip(features, sample.features).map { pow($0.0 - $0.1, 2) }
            let meanDistance = distances.reduce(0, +) / Double(features.count)
            // A categorical one-hot change must remain significant even with
            // many other dimensions; the maximum catches that difference.
            let distance = meanDistance + (distances.max() ?? 0)
            let recency = pow(0.98, Double(age))
            age += 1
            let weight = recency * exp(-4 * distance)
            if sample.succeeded, sample.milliseconds.isFinite, sample.milliseconds > 0 {
                successful.append((weight, sample.milliseconds))
            } else if !sample.succeeded {
                failureWeight += weight
            }
        }
        let weight = successful.reduce(0.0) { $0 + $1.weight }
        guard weight > 0 else { return nil }
        // Scale the mean to avoid overflowing when timings are very large.
        let scale = successful.map(\.value).max()!
        let mean = successful.reduce(0.0) { $0 + $1.weight * ($1.value / scale) } / weight
        let estimate = mean * scale
        let variance = successful.reduce(0.0) { $0 + $1.weight * pow($1.value / scale - mean, 2) } / weight
        let relativeDeviation = sqrt(variance) / mean
        let support = 1 - exp(-weight / 4)
        let reliability = weight / (weight + failureWeight)
        let confidence = support * reliability / (1 + relativeDeviation)
        guard estimate.isFinite, confidence.isFinite else { return nil }
        return (estimate, min(1, max(0, confidence)), successful.count)
    }

    private static func valid(_ features: [Double]) -> Bool {
        !features.isEmpty && features.count <= maxDimensions &&
        features.allSatisfy { $0.isFinite && $0 >= 0 && $0 <= 1 }
    }

    private enum CodingKeys: String, CodingKey { case samples }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let decoded = try container.decode([Sample].self, forKey: .samples)
        samples = Array(decoded.suffix(Self.capacity)).filter {
            Self.valid($0.features) && (!$0.succeeded || ($0.milliseconds.isFinite && $0.milliseconds > 0))
        }
    }
}
