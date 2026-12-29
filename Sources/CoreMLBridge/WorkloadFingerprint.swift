import Foundation
import BridgeKit
import IOKit.ps

/// A coarse, content-free description for sharing performance evidence across models.
/// Features are normalized to 0...1 and deliberately bucketed. In order they represent:
/// schema version, task one-hot (ModelTask order below), architecture one-hot, precision
/// one-hot, log-scaled weight bytes, context length, vocabulary, component count,
/// input bytes, paired input, requested output tokens, media presence, batch known,
/// batch size, CPU count, physical memory, AC source known, AC power, low-power mode, and thermal state.
/// Model metadata is a proxy for shape and work, not a measured parameter count.
/// No file contents, names, paths, repository identifiers, or prompts are retained.
struct WorkloadFingerprint {
    let key: String
    let features: [Double]

    // Inference.swift constructs [1, sequence] and text_source.py wraps
    // one token list. Paired embeddings make two sequential calls.
    static func requestBatch(for task: ModelTask) -> Int? {
        switch task {
        case .generation, .embedding, .classification: return 1
        default: return nil
        }
    }

    init(model: LocalModel, textBytes: Int, paired: Bool, tokenLimit: Int, media: URL?, precision: String, batchSize: Int? = nil) {
        let tasks: [ModelTask] = [.embedding, .classification, .generation, .imageClassification,
                                  .audioClassification, .speechRecognition, .imageText]
        let family = model.details.family.lowercased()
        // Fixed categories avoid persisting arbitrary metadata and allow unseen families.
        let architectures = ["bert", "roberta", "distilbert", "gpt", "llama", "t5", "clip", "whisper", "vit", "wav2vec"]
        let architecture = architectures.firstIndex(where: { family == $0 || family.hasPrefix($0 + "-") })
        let precisions = ["original", "mixed", "fp32", "fp16", "float32", "float16", "int8", "int4"]
        let normalizedPrecision = precision.lowercased()
        let precisionIndex = precisions.firstIndex(of: normalizedPrecision)
        func oneHot(_ index: Int?, count: Int) -> [Double] {
            (0...count).map { $0 == (index ?? count) ? 1 : 0 }
        }
        // Powers-of-two bins keep individual input lengths from being recorded exactly.
        func logBucket(_ value: UInt64, maxExponent: Int) -> Double {
            guard value > 0 else { return 0 }
            let exponent = min(maxExponent, 64 - value.leadingZeroBitCount)
            return Double(exponent) / Double(maxExponent)
        }
        func positive(_ value: Int) -> UInt64 { UInt64(max(0, value)) }
        let batch = positive(batchSize ?? 0)
        let info = ProcessInfo.processInfo
        let power = IOPSCopyPowerSourcesInfo()?.takeRetainedValue()
        let powerSource = power.flatMap { IOPSGetProvidingPowerSourceType($0)?.takeUnretainedValue() as String? }
        let knownPower = powerSource == (kIOPSACPowerValue as String) || powerSource == (kIOPSBatteryPowerValue as String)
        let thermal: Double
        switch info.thermalState {
        case .nominal: thermal = 0
        case .fair: thermal = 1.0 / 3
        case .serious: thermal = 2.0 / 3
        case .critical: thermal = 1
        @unknown default: thermal = 1
        }
        features = [1] + oneHot(tasks.firstIndex(of: model.details.task), count: tasks.count)
            + oneHot(architecture, count: architectures.count)
            + oneHot(precisionIndex, count: precisions.count)
            + [logBucket(UInt64(max(0, model.details.weightBytes ?? 0)), maxExponent: 44),
               logBucket(positive(model.details.length), maxExponent: 20),
               logBucket(positive(model.details.vocabSize), maxExponent: 24),
               logBucket(positive(model.components.count), maxExponent: 8),
               logBucket(positive(textBytes), maxExponent: 24), paired ? 1 : 0,
               logBucket(positive(tokenLimit), maxExponent: 20), media == nil ? 0 : 1,
               batch == 0 ? 0 : 1, logBucket(batch, maxExponent: 16),
               logBucket(positive(info.activeProcessorCount), maxExponent: 10),
               logBucket(info.physicalMemory, maxExponent: 48),
               knownPower ? 1 : 0, powerSource == (kIOPSACPowerValue as String) ? 1 : 0,
               info.isLowPowerModeEnabled ? 1 : 0, thermal]
        // Encode the buckets themselves, avoiding Swift's randomly seeded Hasher.
        key = "wf1:" + features.map { String(Int(($0 * 10_000).rounded()), radix: 36) }.joined(separator: ".")
    }
}
