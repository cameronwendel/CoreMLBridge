import Foundation

public struct BridgeError: LocalizedError, Sendable {
    public let message: String
    public init(_ message: String) { self.message = message }
    public var errorDescription: String? { message }
}

public enum ModelTask: String, Codable, CaseIterable, Sendable {
    case embedding, classification, generation

    public var title: String {
        switch self {
        case .embedding: return "Text embeddings"
        case .classification: return "Classification"
        case .generation: return "Text generation"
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
    public var id: URL { folder }
    public var package: URL { folder.appendingPathComponent("Model.mlpackage") }
    public var tokenizer: URL { folder.appendingPathComponent("tokenizer.json") }

    private struct Manifest: Decodable {
        let schema: Int
        let labels: [String]
        let eosIDs: [Int32]
    }

    public init(folder: URL) throws {
        self.folder = folder.standardizedFileURL
        let data = try Data(contentsOf: folder.appendingPathComponent("bridge.json"))
        let decoder = JSONDecoder()
        let manifest = try decoder.decode(Manifest.self, from: data)
        details = try decoder.decode(ModelDetails.self, from: data)
        labels = manifest.labels
        eosIDs = Set(manifest.eosIDs)
        guard manifest.schema == 1, (2...512).contains(details.length),
              (2...Int(Int32.max)).contains(details.vocabSize),
              details.padID >= 0, details.padID < details.vocabSize,
              eosIDs.allSatisfy({ $0 >= 0 && $0 < details.vocabSize }),
              details.task != .classification || labels.count >= 2 else {
            throw BridgeError("Unsupported or incomplete bridge.json.")
        }
        let fm = FileManager.default
        guard fm.isReadableFile(atPath: package.appendingPathComponent("Manifest.json").path),
              fm.isReadableFile(atPath: tokenizer.path) else {
            throw BridgeError("Keep Model.mlpackage, tokenizer.json and bridge.json together in one folder.")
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
