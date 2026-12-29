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
    public var id: URL { folder }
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
        let state = manifest.status ?? (legacy ? "legacy" : "full")
        guard ["full", "legacy", "hybrid", "alternative", "blocked"].contains(state) else {
            throw BridgeError("Unrecognized model status.")
        }
        status = state
        diagnostic = manifest.diagnostic
        validated = manifest.validated ?? false
        hasSource = manifest.hasSource ?? false
        components = manifest.components ?? (["alternative", "blocked"].contains(state) ? [] : ["Model.mlpackage"])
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

    public static func library(in directory: URL) throws -> [LocalModel] {
        let fm = FileManager.default
        if !fm.fileExists(atPath: directory.path) { return [] }
        let urls = try fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: [.creationDateKey],
                                              options: .skipsHiddenFiles)
        return urls.sorted {
            let a = try? $0.resourceValues(forKeys: [.creationDateKey]).creationDate
            let b = try? $1.resourceValues(forKeys: [.creationDateKey]).creationDate
            return (a ?? .distantPast) > (b ?? .distantPast)
        }.compactMap { try? LocalModel(folder: $0) }
    }
}
