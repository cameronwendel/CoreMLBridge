import XCTest
import BridgeKit
@testable import CoreMLBridge

final class WorkloadFingerprintTests: XCTestCase {
    private func model(repository: String, family: String = "bert", weightBytes: Int64 = 100_000_000) throws -> LocalModel {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: folder) }
        let json: [String: Any] = ["repository": repository, "revision": "private-revision", "schema": 2,
            "task": "embedding", "length": 128, "format": "coreml", "weightBytes": weightBytes,
            "vocabSize": 30000, "padID": 0, "family": family, "status": "blocked", "labels": [], "eosIDs": []]
        try JSONSerialization.data(withJSONObject: json).write(to: folder.appendingPathComponent("bridge.json"))
        return try LocalModel(folder: folder)
    }

    func testFingerprintExcludesIdentifiersAndMediaPath() throws {
        let a = try model(repository: "private/repository-one")
        let b = try model(repository: "private/repository-two")
        let first = WorkloadFingerprint(model: a, textBytes: 50, paired: false, tokenLimit: 16,
                                        media: URL(fileURLWithPath: "/private/one.jpg"), precision: "fp16")
        let second = WorkloadFingerprint(model: b, textBytes: 50, paired: false, tokenLimit: 16,
                                         media: URL(fileURLWithPath: "/another/two.jpg"), precision: "fp16")
        XCTAssertEqual(first.key, second.key)
        XCTAssertEqual(first.features, second.features)
        XCTAssertFalse(first.key.contains("private"))
        XCTAssertTrue(first.features.allSatisfy { $0.isFinite && (0...1).contains($0) })
    }

    func testFeatureBucketsSeparateWorkloadsAndHandleInvalidNumbers() throws {
        let item = try model(repository: "example")
        let baseline = WorkloadFingerprint(model: item, textBytes: 20, paired: false, tokenLimit: 8, media: nil, precision: "fp16")
        let changed = WorkloadFingerprint(model: item, textBytes: 20_000, paired: true, tokenLimit: 512, media: nil, precision: "int8")
        XCTAssertNotEqual(baseline.key, changed.key)
        let original = WorkloadFingerprint(model: item, textBytes: 20, paired: false, tokenLimit: 8, media: nil, precision: "original")
        let mixed = WorkloadFingerprint(model: item, textBytes: 20, paired: false, tokenLimit: 8, media: nil, precision: "mixed")
        XCTAssertNotEqual(original.key, mixed.key)
        let negative = WorkloadFingerprint(model: item, textBytes: -1, paired: false, tokenLimit: -1, media: nil, precision: "unknown")
        XCTAssertTrue(negative.features.allSatisfy { $0.isFinite && (0...1).contains($0) })
        XCTAssertTrue(negative.key.hasPrefix("wf1:"))
    }

    func testBatchEvidenceAndUnknowns() throws {
        let item = try model(repository: "fixture")
        func fingerprint(_ size: Int?) -> WorkloadFingerprint {
            WorkloadFingerprint(model: item, textBytes: 10, paired: true, tokenLimit: 1,
                                media: nil, precision: "original", batchSize: size)
        }
        XCTAssertEqual(WorkloadFingerprint.requestBatch(for: .embedding), 1)
        XCTAssertNil(WorkloadFingerprint.requestBatch(for: .imageText))
        XCTAssertEqual(fingerprint(nil).key, fingerprint(-1).key)
        XCTAssertEqual(fingerprint(nil).key, fingerprint(0).key)
        XCTAssertEqual(Set([nil, 1, 4, 16].map { fingerprint($0).key }).count, 4)
        XCTAssertEqual(fingerprint(1).features.count, fingerprint(nil).features.count)
    }
}
