import Foundation

public struct BridgeError: LocalizedError, Sendable {
    public let message: String
    public init(_ message: String) { self.message = message }
    public var errorDescription: String? { message }
}

public enum ModelTask: String, Codable, CaseIterable, Sendable {
    case embedding, classification, generation
    case imageClassification, audioClassification, speechRecognition, imageText

    public var requiresMedia: Bool {
        switch self {
        case .embedding, .classification, .generation: return false
        default: return true
        }
    }

    public var isAudio: Bool { self == .audioClassification || self == .speechRecognition }
    public var generates: Bool { self == .generation || self == .imageText || self == .speechRecognition }

    public var title: String {
        switch self {
        case .embedding: return "Text embeddings"
        case .classification: return "Classification"
        case .generation: return "Text generation"
        case .imageClassification: return "Image classification"
        case .audioClassification: return "Audio classification"
        case .speechRecognition: return "Speech recognition"
        case .imageText: return "Image and text"
        }
    }
}

public struct ModelDetails: Decodable, Sendable {
    public let repository: String
    public let revision: String
    public let family: String
    public let task: ModelTask
    public let length: Int
    public let format: String
    public let weightBytes: Int64?
    public let vocabSize: Int
    public let padID: Int32
    public var files: [String]? = nil
    public var precision: String? = nil

    public var displayName: String { repository.split(separator: "/").last.map(String.init) ?? repository }
    public var sizeText: String {
        weightBytes.map { ByteCountFormatter.string(fromByteCount: $0, countStyle: .file) } ?? "Unknown size"
    }
}

/// A model folder that contains `bridge.json` but fails strict `LocalModel`
/// decoding. Surfaced by `LocalModel.scanLibrary(in:)` instead of being
/// silently dropped, per INTERFACES.md R4: the message names the schema
/// constraint that failed (e.g. null `family`/`task`, missing
/// `labels`/`eosIDs`) and the record is listed for diagnostics only — it is
/// never presented as a runnable model.
public struct LibraryDiagnostic: Identifiable, Sendable, Equatable {
    public let folder: URL
    public let message: String
    public var id: URL { folder }

    public init(folder: URL, message: String) {
        self.folder = folder
        self.message = message
    }
}

/// Result of scanning a library directory: strictly decodable records plus
/// diagnostics for undecodable `bridge.json` folders.
public struct LibraryScan: Sendable {
    public let models: [LocalModel]
    public let diagnostics: [LibraryDiagnostic]

    public init(models: [LocalModel], diagnostics: [LibraryDiagnostic]) {
        self.models = models
        self.diagnostics = diagnostics
    }
}

public struct LocalModel: Identifiable, Sendable {
    public let folder: URL
    public let details: ModelDetails
    public let labels: [String]
    public let eosIDs: Set<Int32>
    public let status: String
    public let diagnostic: String?
    public let validated: Bool
    public let hasSource: Bool
    public let components: [String]
    public let extraEngines: [String]
    public var id: URL { folder }
    public func package(for engine: String) throws -> URL {
        if engine == "coreml" { return package }
        guard extraEngines.contains(engine), let name = Self.extraPackages(for: details.task)[engine] else {
            throw BridgeError("This model has no validated package for the selected configuration.")
        }
        return folder.appendingPathComponent(name)
    }
    private static func extraPackages(for task: ModelTask) -> [String: String] {
        switch task {
        case .generation: return ["coreml-kv": "StatefulDecoder.mlpackage", "coreml-layout": "Layout.mlpackage"]
        case .speechRecognition: return ["coreml-kv": "DecoderCache.mlpackage"]
        case .imageText: return [:]
        default: return ["coreml-layout": "Layout.mlpackage"]
        }
    }
    public var package: URL { folder.appendingPathComponent("Model.mlpackage") }
    public var tokenizer: URL { folder.appendingPathComponent("tokenizer.json") }

    private struct Manifest: Decodable {
        let schema: Int
        let labels: [String]
        let eosIDs: [Int32]
        let status: String?
        let diagnostic: String?
        let validated: Bool?
        let hasSource: Bool?
        let components: [String]?
        let validatedVariants: [String: String]?
    }

    public init(folder: URL) throws {
        self.folder = folder.standardizedFileURL
        let data = try Data(contentsOf: folder.appendingPathComponent("bridge.json"))
        let decoder = JSONDecoder()
        let manifest = try decoder.decode(Manifest.self, from: data)
        details = try decoder.decode(ModelDetails.self, from: data)
        labels = manifest.labels
        eosIDs = Set(manifest.eosIDs)
        let fm = FileManager.default
        guard [1, 2].contains(manifest.schema) else { throw BridgeError("Unsupported model schema.") }
        let legacy = manifest.schema == 1
        guard legacy || manifest.status != nil else {
            throw BridgeError("Schema 2 requires an explicit model status.")
        }
        let state = manifest.status ?? "legacy"
        guard ["full", "legacy", "hybrid", "alternative", "blocked"].contains(state) else {
            throw BridgeError("Unrecognized model status.")
        }
        if !legacy && ["full", "legacy", "hybrid"].contains(state) && manifest.validated != true {
            throw BridgeError("Schema 2 Core ML models require validated=true.")
        }
        status = state
        diagnostic = manifest.diagnostic
        validated = manifest.validated ?? false
        hasSource = manifest.hasSource ?? false
        components = manifest.components ?? (["alternative", "blocked"].contains(state) ? [] : ["Model.mlpackage"])
        var extras: [String] = []
        if validated, state == "full" {
            for (engine, name) in Self.extraPackages(for: details.task) {
                guard manifest.validatedVariants?[engine] == name else { continue }
                let path = folder.appendingPathComponent(name).resolvingSymlinksInPath()
                guard path.path.hasPrefix(folder.resolvingSymlinksInPath().path + "/"),
                      fm.isReadableFile(atPath: path.appendingPathComponent("Manifest.json").path) else { continue }
                extras.append(engine)
            }
        }
        extraEngines = extras.sorted()
        guard state != "blocked" else { return }
        if !details.task.requiresMedia {
            guard (2...512).contains(details.length), (2...Int(Int32.max)).contains(details.vocabSize),
                  details.padID >= 0, details.padID < details.vocabSize,
                  eosIDs.allSatisfy({ $0 >= 0 && $0 < details.vocabSize }),
                  details.task != .classification || labels.count >= 2 else {
                throw BridgeError("Unsupported or incomplete bridge.json.")
            }
            if state != "alternative", !fm.isReadableFile(atPath: tokenizer.path) {
                throw BridgeError("Keep tokenizer.json beside bridge.json.")
            }
        }
        if state == "alternative" && !hasSource { throw BridgeError("Missing alternative runtime.") }
        if components.isEmpty && state != "alternative" { throw BridgeError("Missing Core ML components.") }
        let root = self.folder.resolvingSymlinksInPath().path + "/"
        for name in components {
            let url = self.folder.appendingPathComponent(name).resolvingSymlinksInPath()
            guard !name.hasPrefix("/"), !name.split(separator: "/").contains(".."),
                  url.path.hasPrefix(root), url.pathExtension == "mlpackage",
                  fm.isReadableFile(atPath: url.appendingPathComponent("Manifest.json").path) else {
                throw BridgeError("Missing or unsafe Core ML component. Keep model files together.")
            }
        }
    }

    /// Compatibility wrapper returning only strictly decodable records.
    /// Prefer `scanLibrary(in:)`, which also surfaces undecodable
    /// `bridge.json` folders as diagnostics instead of dropping them.
    public static func library(in directory: URL) throws -> [LocalModel] {
        try scanLibrary(in: directory).models
    }

    /// Scan a library directory newest-first (same order as `library(in:)`).
    /// Folders containing `bridge.json` that fail strict decoding — e.g. a
    /// blocked record with null `family`/`task` or missing
    /// `labels`/`eosIDs`, which fail `Manifest`/`ModelDetails` decode before
    /// the blocked early-return in `init(folder:)` can apply — are returned
    /// as `LibraryDiagnostic`s naming the failed schema constraint.
    /// Non-record folders and plain files are ignored.
    public static func scanLibrary(in directory: URL) throws -> LibraryScan {
        let fm = FileManager.default
        if !fm.fileExists(atPath: directory.path) {
            return LibraryScan(models: [], diagnostics: [])
        }
        let urls = try fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: [.creationDateKey],
                                              options: .skipsHiddenFiles)
        let sorted = urls.sorted {
            let a = try? $0.resourceValues(forKeys: [.creationDateKey]).creationDate
            let b = try? $1.resourceValues(forKeys: [.creationDateKey]).creationDate
            return (a ?? .distantPast) > (b ?? .distantPast)
        }
        var models: [LocalModel] = []
        var diagnostics: [LibraryDiagnostic] = []
        for url in sorted {
            do {
                models.append(try LocalModel(folder: url))
            } catch {
                let bridge = url.appendingPathComponent("bridge.json")
                guard (try? url.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true,
                      fm.fileExists(atPath: bridge.path) else { continue }
                diagnostics.append(LibraryDiagnostic(folder: url,
                                                     message: unreadableMessage(folder: url, error: error)))
            }
        }
        return LibraryScan(models: models, diagnostics: diagnostics)
    }

    /// Name the schema constraint(s) an undecodable record violates, based on
    /// a lenient read of `bridge.json`. Falls back to the strict error when
    /// every required field is present (e.g. missing tokenizer/components,
    /// which strict `init` rejects after decoding).
    private static func unreadableMessage(folder: URL, error: Error) -> String {
        var problems: [String] = []
        let bridge = folder.appendingPathComponent("bridge.json")
        if let data = try? Data(contentsOf: bridge),
           let object = try? JSONSerialization.jsonObject(with: data),
           let raw = object as? [String: Any] {
            func isMissing(_ key: String) -> Bool { raw[key] == nil || raw[key] is NSNull }
            func number(_ key: String) -> Int? { (raw[key] as? NSNumber)?.intValue }
            if !(number("schema").map { [1, 2].contains($0) } ?? false) {
                problems.append("schema must be 1 or 2")
            }
            for key in ["repository", "revision", "family", "format"] where isMissing(key) || !(raw[key] is String) {
                problems.append("\(key) must be a non-null string")
            }
            let tasks = Set(ModelTask.allCases.map(\.rawValue))
            if isMissing("task") || !((raw["task"] as? String).map(tasks.contains) ?? false) {
                problems.append("task must be a non-null known task (\(tasks.sorted().joined(separator: ", ")))")
            }
            for key in ["length", "vocabSize", "padID"] where number(key) == nil {
                problems.append("\(key) must be a non-null integer")
            }
            if isMissing("labels") || !(raw["labels"] is [Any]) {
                problems.append("labels must be an array of strings (required by schema-1/2 Manifest)")
            }
            if isMissing("eosIDs") || !(raw["eosIDs"] is [Any]) {
                problems.append("eosIDs must be an array of integers (required by schema-1/2 Manifest)")
            }
            if !isMissing("status"),
               let value = raw["status"] as? String,
               !["full", "legacy", "hybrid", "alternative", "blocked"].contains(value) {
                problems.append("status \"\(value)\" is not recognized (expected full, legacy, hybrid, alternative, or blocked)")
            }
        } else {
            problems.append("bridge.json is not a JSON object")
        }
        let detail = problems.isEmpty ? error.localizedDescription : problems.joined(separator: "; ")
        let suffix = problems.isEmpty ? "" : " Original error: \(error.localizedDescription)"
        return "Blocked record — bridge.json does not satisfy the model schema: \(detail). "
            + "Listed for diagnostics; it cannot run.\(suffix)"
    }
}

extension LocalModel {
    /// Blocked records stay listed (explicit `status == "blocked"` returns
    /// early in `init(folder:)`, before tokenizer/component checks) but are
    /// never runnable, benchmarkable, or exportable as a Core ML conversion.
    public var isBlocked: Bool { status == "blocked" }

    /// Strict `init` already enforces the runnable invariants for every
    /// non-blocked status (schema-2 Core ML validation, readable tokenizer,
    /// present components, retained source for `alternative`), so `blocked`
    /// is the sole refused status among successfully loaded records.
    /// `alternative` is runnable only through its retained source runtime;
    /// running it never counts as a Core ML conversion.
    public var isRunnable: Bool { !isBlocked }

    /// Human-readable status, distinct for every published status so the
    /// library surface never merges full / hybrid / alternative / blocked.
    public var statusLabel: String {
        switch status {
        case "full": return "Full Core ML"
        case "legacy": return "Legacy Core ML"
        case "hybrid": return "Hybrid · partial Core ML"
        case "alternative": return "Alternative only · not a Core ML conversion"
        case "blocked": return "Blocked · not runnable"
        default: return status
        }
    }
}
