import AppKit
import BridgeKit
import CryptoKit

extension PerformanceGoal {
    static var options: [PerformanceGoal] { [.balanced, .fastestStart, .fastestCompletion, .highestThroughput] }
    var title: String {
        switch self {
        case .balanced: return "Balanced"
        case .fastestStart: return "Fastest start"
        case .fastestCompletion: return "Fastest completion"
        case .highestThroughput: return "Maximum throughput"
        }
    }
}

extension EngineChoice {
    var title: String {
        switch engine {
        case "source": return "PyTorch · CPU"
        case "coreml-kv": return "Core ML KV cache · " + policy.title
        case "coreml-layout": return "Core ML optimized layout · " + policy.title
        default: return "Core ML · " + policy.title
        }
    }
}

extension BenchmarkResult {
    var choice: EngineChoice { EngineChoice(engine: engine, policy: policy) }
}

extension LocalModel {
    // Imported directories are unique. Include package and processor stamps so
    // replacing an artifact in place cannot reuse its previous timing profile.
    var performanceKey: String {
        let fm = FileManager.default
        var parts = [folder.path, details.repository, details.revision, details.task.rawValue,
                     details.format, String(details.length)]
        let optionalPackages = extraEngines.compactMap { try? package(for: $0).lastPathComponent }
        for file in ["bridge.json","tokenizer.json"] + components + optionalPackages + ["source"] {
            let base = folder.appendingPathComponent(file)
            let paths = (try? fm.subpathsOfDirectory(atPath: base.path))?.sorted() ?? [""]
            for path in paths {
                let url = path.isEmpty ? base : base.appendingPathComponent(path)
                if let info = try? url.resourceValues(forKeys: [.fileSizeKey, .contentModificationDateKey]) {
                    parts += [file, path, String(info.fileSize ?? 0), String(info.contentModificationDate?.timeIntervalSince1970 ?? 0)]
                }
            }
        }
        return "model." + SHA256.hash(data: Data(parts.joined(separator: "\u{0}").utf8)).map { String(format: "%02x", $0) }.joined()
    }
}

struct RoutingFailure: Codable {
    let choice: EngineChoice
    let workload: String
    let recordedAt: Date
}

struct ModelPerformance: Codable {
    var profile = PerformanceProfile()
    // Optional for compatibility with profiles saved before failure suppression.
    var routingFailures: [RoutingFailure]?
    var goal: PerformanceGoal = .balanced
    var target = 1.0
    var benchmark: BenchmarkReport?
    var lastFull: Date?
    var rotation: Int?
    var variants: [String: URL] = [:]
    var variantBenchmarks: [String: BenchmarkReport] = [:]
    var selectedPrecision: String?
    // Optional so profiles from earlier releases still decode.
    var precisionPinned: Bool?
    var attempted: [String: String] = [:]
    var environment = ""

    mutating func recordRoutingFailure(_ choice: EngineChoice, workload: String, at date: Date = Date()) {
        var failures = routingFailures ?? []
        failures.removeAll { $0.choice == choice && $0.workload == workload }
        failures.append(RoutingFailure(choice: choice, workload: workload, recordedAt: date))
        routingFailures = failures
        lastFull = nil
    }

    func isSuppressed(_ choice: EngineChoice, workload: String, report: BenchmarkReport?) -> Bool {
        guard let failure = routingFailures?.last(where: { $0.choice == choice && $0.workload == workload }) else { return false }
        // A report refresh can carry older rows forward; only a newly measured
        // qualified row can clear a failure, never the report timestamp.
        return !((report?.results.contains { row in
            row.choice == choice && row.qualified && (row.measuredAt.map { $0 > failure.recordedAt } ?? false)
        }) ?? false)
    }

    func observationIsCurrent(_ observation: PerformanceObservation) -> Bool {
        guard let failure = routingFailures?.last(where: { $0.choice == observation.choice && $0.workload == observation.workload }) else { return true }
        return observation.recordedAt > failure.recordedAt
    }

    func eligibleRows(workload: String, report: BenchmarkReport) -> [BenchmarkResult] {
        report.results.filter { $0.qualified && !isSuppressed($0.choice, workload: workload, report: report) }
    }

    func choice(workload: String, generation: Bool, report: BenchmarkReport?) -> EngineChoice? {
        if let lock = profile.manualLock { return lock }
        guard let report else { return nil }
        let qualified = eligibleRows(workload: workload, report: report)
        let active = generation ? goal : .fastestCompletion
        let eligible = Set(qualified.map(\.choice))
        let real = profile.observations.filter { $0.workload == workload && $0.succeeded && $0.qualified && eligible.contains($0.choice) && observationIsCurrent($0) }
        let history = Dictionary(grouping: real, by: \.choice)
        // Do not let a single measurement of one engine displace all challengers.
        let matched = history.values.filter { $0.count >= 3 }.flatMap { $0 }
        if Set(matched.map(\.choice)).count >= 2,
           let result = PerformanceSelection.recommend(profile: PerformanceProfile(observations: matched),
                workload: workload, goal: active, firstVisibleLimitMilliseconds: target * 1000) {
            return result
        }
        // Background measurements are proxies. Keep them separate from UI timings.
        let samples = qualified.map { row in
            PerformanceObservation(choice: row.choice, workload: "fixture", completionMilliseconds: row.medianMilliseconds,
                                   firstVisibleMilliseconds: row.firstReadyMilliseconds,
                                   outputItems: max(1, row.outputItems), qualified: true)
        }
        return PerformanceSelection.recommend(profile: PerformanceProfile(observations: samples),
            workload: "fixture", goal: active, firstVisibleLimitMilliseconds: target * 1000)
            ?? qualified.first(where: { $0.choice == report.recommended?.choice })?.choice
    }
}

/// Benchmark inputs are constructed locally, never sampled from a conversation.
enum BenchmarkInput {
    static func text(for model: LocalModel) -> String {
        if model.details.family == "clip" { return "blue" }
        if !model.details.task.requiresMedia,
           let data = try? Data(contentsOf: model.tokenizer, options: .mappedIfSafe),
           data.count < 2_000_000,
           let description = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let tokenizer = description["model"] as? [String: Any], tokenizer["type"] as? String == "WordLevel",
           let vocab = tokenizer["vocab"] as? [String: Int],
           let word = vocab.keys.sorted().first(where: { $0.allSatisfy(\.isLetter) || $0.allSatisfy { $0.isLetter || $0.isNumber } }) {
            return word
        }
        if model.details.length <= 16 { return "A" }
        return "A small bird flew across the sky."
    }

    static func media(for model: LocalModel) throws -> URL? {
        guard model.details.task.requiresMedia else { return nil }
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        if model.details.task.isAudio {
            var bytes = Data()
            func append<T: FixedWidthInteger>(_ value: T) {
                var n = value.littleEndian
                withUnsafeBytes(of: &n) { bytes.append(contentsOf: $0) }
            }
            bytes.append(Data("RIFF".utf8)); append(UInt32(32_036)); bytes.append(Data("WAVEfmt ".utf8))
            append(UInt32(16)); append(UInt16(1)); append(UInt16(1)); append(UInt32(16_000))
            append(UInt32(32_000)); append(UInt16(2)); append(UInt16(16)); bytes.append(Data("data".utf8))
            append(UInt32(32_000))
            for i in 0..<16_000 { append(Int16((i &* 1237) % 3901 - 1950)) }
            let wav = url.appendingPathExtension("wav")
            try bytes.write(to: wav, options: .atomic)
            return wav
        }
        guard let image = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: 224, pixelsHigh: 224,
            bitsPerSample: 8, samplesPerPixel: 3, hasAlpha: false, isPlanar: false,
            colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 24), let data = image.bitmapData else {
            throw BridgeError("Could not allocate the benchmark image.")
        }
        for y in 0..<224 {
            for x in 0..<224 {
                let offset = y * image.bytesPerRow + 3 * x
                data[offset] = UInt8(x); data[offset+1] = UInt8(y); data[offset+2] = 240
            }
        }
        guard let png = image.representation(using: .png, properties: [:]) else {
            throw BridgeError("Could not prepare the benchmark image.")
        }
        let file = url.appendingPathExtension("png")
        try png.write(to: file, options: .atomic)
        return file
    }
}

extension ModelPerformance {
    /// A quick pass can replace an older full report and omit its source row.
    /// Do not let a persisted rotation restrict the next idle pass to those rows.
    /// A failed trial counts as attempted, but never as a qualified measurement.
    func needsSourceTrial(hasSource: Bool) -> Bool {
        guard hasSource else { return false }
        guard let benchmark else { return true }
        return !benchmark.results.contains { $0.engine == "source" && $0.policy == .cpuOnly }
            && !benchmark.failures.contains { $0.engine == "source" && $0.policy == .cpuOnly }
    }

    mutating func clearTimings() {
        profile.observations = []
        routingFailures = nil
        benchmark = nil
        lastFull = nil
        rotation = nil
        variantBenchmarks = [:]
        attempted = [:]
        if profile.manualLock == nil && precisionPinned != true { selectedPrecision = nil }
    }

    func hasSlowdown(_ values: [PerformanceObservation]) -> Bool {
        let times = values.filter { $0.succeeded && $0.qualified }.map(\.completionMilliseconds)
        guard times.count >= 6 else { return false }
        let baseline = times.dropLast(3).suffix(5).sorted()
        return times.suffix(3).allSatisfy { $0 > 1.25 * baseline[baseline.count / 2] }
    }

    // Only compare like-for-like encoder workloads. Require non-overlapping
    // central ranges in addition to a 5% gain before replacing the reference.
    mutating func selectPrecision() {
        guard precisionPinned != true, profile.manualLock == nil, let base = benchmark?.recommended else { return }
        let original = base.warmMilliseconds.sorted()
        guard original.count >= 5 else { return }
        var best = base.medianMilliseconds
        var winner: String?
        for (name, comparison) in variantBenchmarks {
            guard comparison.workload == benchmark?.workload, let row = comparison.recommended,
                  row.qualified, row.medianMilliseconds < best, row.medianMilliseconds < base.medianMilliseconds * 0.95 else { continue }
            let times = row.warmMilliseconds.sorted()
            guard times.count >= 5, times[times.count - 2] < original[1] else { continue }
            best = row.medianMilliseconds
            winner = name
        }
        selectedPrecision = winner
    }
}
