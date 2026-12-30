import XCTest
import BridgeKit

/// Agent 11 slice: blocked-record visibility (INTERFACES.md R4 / R2.3).
/// The explicit-blocked schema-1 test is the Swift pairing test for the
/// lead-owned P-03a publisher fix (explicit `status="blocked"`,
/// `components=[]` for an unvalidated text package); P-03a itself is NOT
/// landed by this slice. Written for a serialized Hermes test run — not
/// executed by Agent 11.
final class ModelLibraryTests: XCTestCase {
    private var root: URL!

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("ModelLibraryTests \(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        addTeardownBlock {
            if let root = self.root { try? FileManager.default.removeItem(at: root) }
        }
    }

    private func baseJSON(schema: Int = 1, status: String? = nil, validated: Bool = false,
                          hasSource: Bool = true, components: [String] = [],
                          diagnostic: String? = nil) -> [String: Any] {
        var json: [String: Any] = [
            "schema": schema,
            "repository": "example/model",
            "revision": String(repeating: "a", count: 40),
            "family": "bert",
            "task": "embedding",
            "length": 128,
            "format": "mlprogram",
            "vocabSize": 1000,
            "padID": 0,
            "labels": [String](),
            "eosIDs": [1],
            "validated": validated,
            "hasSource": hasSource,
            "components": components,
        ]
        if let status { json["status"] = status }
        if let diagnostic { json["diagnostic"] = diagnostic }
        return json
    }

    @discardableResult
    private func writeRecord(name: String, json: [String: Any], package: Bool = false,
                             tokenizer: Bool = false) throws -> URL {
        let folder = root.appendingPathComponent(name)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try JSONSerialization.data(withJSONObject: json)
            .write(to: folder.appendingPathComponent("bridge.json"))
        if package {
            let pkg = folder.appendingPathComponent("Model.mlpackage")
            try FileManager.default.createDirectory(at: pkg, withIntermediateDirectories: true)
            try Data("{}".utf8).write(to: pkg.appendingPathComponent("Manifest.json"))
        }
        if tokenizer {
            try Data("{}".utf8).write(to: folder.appendingPathComponent("tokenizer.json"))
        }
        return folder
    }

    func testSchemaTwoRequiresExplicitStatusEvenWhenValidated() throws {
        for validated in [false, true] {
            var json = baseJSON(schema: 2, validated: validated, components: ["Model.mlpackage"])
            let folder = try writeRecord(name: "missing-status-\(validated)", json: json,
                                         package: true, tokenizer: true)
            XCTAssertThrowsError(try LocalModel(folder: folder)) {
                XCTAssertTrue($0.localizedDescription.contains("explicit model status"))
            }
            json["status"] = NSNull()
            let nullFolder = try writeRecord(name: "null-status-\(validated)", json: json,
                                             package: true, tokenizer: true)
            XCTAssertThrowsError(try LocalModel(folder: nullFolder))
        }
        let scan = try LocalModel.scanLibrary(in: root)
        XCTAssertTrue(scan.models.isEmpty)
        XCTAssertEqual(scan.diagnostics.count, 4)
        XCTAssertTrue(scan.diagnostics.allSatisfy { $0.message.contains("explicit model status") })
    }

    func testSchemaTwoCoreMLStatusesRequireValidation() throws {
        for status in ["full", "hybrid", "legacy"] {
            for missing in [false, true] {
                var json = baseJSON(schema: 2, status: status, validated: false,
                                    components: ["Model.mlpackage"])
                if missing { json.removeValue(forKey: "validated") }
                let folder = try writeRecord(name: "\(status)-\(missing)", json: json,
                                             package: true, tokenizer: true)
                XCTAssertThrowsError(try LocalModel(folder: folder)) {
                    XCTAssertTrue($0.localizedDescription.contains("validated=true"))
                }
            }
        }
        let scan = try LocalModel.scanLibrary(in: root)
        XCTAssertTrue(scan.models.isEmpty)
        XCTAssertEqual(scan.diagnostics.count, 6)
        XCTAssertTrue(scan.diagnostics.allSatisfy { $0.message.contains("validated=true") })
    }

    func testLegacyMigrationAndSourceAlternativeRemainAvailable() throws {
        let old = try writeRecord(name: "schema-one-legacy",
                                  json: baseJSON(schema: 1, validated: false,
                                                 components: ["Model.mlpackage"]),
                                  package: true, tokenizer: true)
        XCTAssertEqual(try LocalModel(folder: old).status, "legacy")
        let migrated = try writeRecord(name: "migrated-legacy",
                                       json: baseJSON(schema: 2, status: "legacy", validated: true,
                                                      components: ["Model.mlpackage"]),
                                       package: true, tokenizer: true)
        XCTAssertTrue(try LocalModel(folder: migrated).isRunnable)
        let source = try writeRecord(name: "source-alternative",
                                     json: baseJSON(schema: 2, status: "alternative", validated: false,
                                                    hasSource: true))
        XCTAssertTrue(try LocalModel(folder: source).isRunnable)
        let noSource = try writeRecord(name: "missing-source",
                                       json: baseJSON(schema: 2, status: "alternative", validated: false,
                                                      hasSource: false))
        XCTAssertThrowsError(try LocalModel(folder: noSource))
    }

    /// (a) P-03a pairing test: an explicit blocked schema-1 record with
    /// `components=[]` and no tokenizer/package decodes (blocked returns
    /// before the tokenizer/component checks), lists in the library scan,
    /// keeps its diagnostic, and is non-runnable.
    func testExplicitBlockedSchema1DecodesListsAndIsNonRunnable() throws {
        let folder = try writeRecord(
            name: "blocked-model",
            json: baseJSON(status: "blocked", validated: false, components: [],
                           diagnostic: "Saved package failed validation against the source."))

        let model = try LocalModel(folder: folder)
        XCTAssertEqual(model.status, "blocked")
        XCTAssertTrue(model.isBlocked)
        XCTAssertFalse(model.isRunnable)
        XCTAssertEqual(model.statusLabel, "Blocked · not runnable")
        XCTAssertEqual(model.components, [])
        XCTAssertFalse(model.validated)
        XCTAssertEqual(model.diagnostic, "Saved package failed validation against the source.")

        let scan = try LocalModel.scanLibrary(in: root)
        XCTAssertEqual(scan.models.map(\.id), [model.id])
        XCTAssertTrue(scan.diagnostics.isEmpty)
        XCTAssertEqual(try LocalModel.library(in: root).map(\.id), [model.id])
    }

    /// (b) R4 null-metadata case: `family`/`task` null and
    /// `labels`/`eosIDs` missing fail strict decode before status handling.
    /// The record must not vanish silently: the scan returns it as a
    /// diagnostic naming the schema constraints, and it is not fabricated
    /// into a runnable model.
    func testNullMetadataRecordIsDiagnosedNotSilentlyDropped() throws {
        var json = baseJSON(status: "blocked", validated: false, components: [],
                            diagnostic: "Inspection was blocked.")
        json["family"] = NSNull()
        json["task"] = NSNull()
        json.removeValue(forKey: "labels")
        json.removeValue(forKey: "eosIDs")
        let folder = try writeRecord(name: "unreadable-model", json: json)

        XCTAssertThrowsError(try LocalModel(folder: folder))

        let scan = try LocalModel.scanLibrary(in: root)
        XCTAssertTrue(scan.models.isEmpty)
        XCTAssertEqual(scan.diagnostics.count, 1)
        let diagnostic = try XCTUnwrap(scan.diagnostics.first)
        XCTAssertEqual(diagnostic.folder.standardizedFileURL.resolvingSymlinksInPath(),
                       folder.standardizedFileURL.resolvingSymlinksInPath())
        XCTAssertEqual(diagnostic.id.standardizedFileURL.resolvingSymlinksInPath(),
                       folder.standardizedFileURL.resolvingSymlinksInPath())
        XCTAssertTrue(diagnostic.message.contains("Blocked record"), diagnostic.message)
        XCTAssertTrue(diagnostic.message.contains("family must be a non-null string"), diagnostic.message)
        XCTAssertTrue(diagnostic.message.contains("task must be a non-null known task"), diagnostic.message)
        XCTAssertTrue(diagnostic.message.contains("labels must be an array"), diagnostic.message)
        XCTAssertTrue(diagnostic.message.contains("eosIDs must be an array"), diagnostic.message)
        XCTAssertTrue(diagnostic.message.contains("cannot run"), diagnostic.message)
    }

    /// A decodable-shape record that fails strict runnable checks (missing
    /// tokenizer) is likewise surfaced as a diagnostic naming the failure,
    /// rather than dropped by the old `compactMap`.
    func testMissingTokenizerRecordIsDiagnosedNotSilentlyDropped() throws {
        let folder = try writeRecord(
            name: "tokenizerless-model",
            json: baseJSON(schema: 2, status: "full", validated: true,
                           components: ["Model.mlpackage"]),
            package: true, tokenizer: false)

        XCTAssertThrowsError(try LocalModel(folder: folder)) { error in
            XCTAssertTrue(error.localizedDescription.contains("tokenizer"), error.localizedDescription)
        }

        let scan = try LocalModel.scanLibrary(in: root)
        XCTAssertTrue(scan.models.isEmpty)
        XCTAssertEqual(scan.diagnostics.count, 1)
        XCTAssertEqual(scan.diagnostics.first?.folder.standardizedFileURL.resolvingSymlinksInPath(),
                       folder.standardizedFileURL.resolvingSymlinksInPath())
        XCTAssertTrue(scan.diagnostics.first?.message.contains("tokenizer.json") == true,
                      scan.diagnostics.first?.message ?? "nil")
    }

    /// Full / legacy / hybrid / alternative / blocked each carry a distinct
    /// status label (`alternative`/`blocked` are runnable only as source /
    /// not at all, and never count as a Core ML conversion).
    func testStatusLabelsAreDistinctForEveryPublishedStatus() throws {
        let full = try writeRecord(
            name: "full-model",
            json: baseJSON(schema: 2, status: "full", validated: true,
                           components: ["Model.mlpackage"]),
            package: true, tokenizer: true)
        let legacy = try writeRecord(
            name: "legacy-model",
            json: baseJSON(schema: 1, status: nil, validated: true,
                           components: ["Model.mlpackage"]),
            package: true, tokenizer: true)
        let hybrid = try writeRecord(
            name: "hybrid-model",
            json: baseJSON(schema: 2, status: "hybrid", validated: true,
                           components: ["Model.mlpackage"]),
            package: true, tokenizer: true)
        let alternative = try writeRecord(
            name: "alternative-model",
            json: baseJSON(schema: 2, status: "alternative", validated: false,
                           hasSource: true, components: []))
        let blocked = try writeRecord(
            name: "blocked-model",
            json: baseJSON(schema: 1, status: "blocked", validated: false, components: []))

        let models = [full, legacy, hybrid, alternative, blocked].map { try? LocalModel(folder: $0) }
        XCTAssertTrue(models.allSatisfy { $0 != nil }, "every fixture must decode strictly")

        let labels = models.compactMap { $0?.statusLabel }
        XCTAssertEqual(Set(labels).count, 5, "status labels must be visually distinct: \(labels)")
        XCTAssertEqual(models[0]?.statusLabel, "Full Core ML")
        XCTAssertEqual(models[1]?.statusLabel, "Legacy Core ML")
        XCTAssertEqual(models[2]?.statusLabel, "Hybrid · partial Core ML")
        XCTAssertEqual(models[3]?.statusLabel, "Alternative only · not a Core ML conversion")
        XCTAssertEqual(models[4]?.statusLabel, "Blocked · not runnable")

        XCTAssertTrue(models[0]?.isRunnable == true)
        XCTAssertTrue(models[2]?.isRunnable == true)
        XCTAssertTrue(models[3]?.isRunnable == true, "alternative runs via retained source only")
        XCTAssertFalse(models[3]?.validated ?? true)
        XCTAssertTrue(models[4]?.isRunnable == false)
    }

    /// Non-record folders/files in the library directory are ignored: only
    /// folders containing `bridge.json` can produce models or diagnostics.
    func testScanIgnoresNonRecordFoldersAndFiles() throws {
        try Data("notes".utf8).write(to: root.appendingPathComponent("README.txt"))
        let random = root.appendingPathComponent("unrelated-folder")
        try FileManager.default.createDirectory(at: random, withIntermediateDirectories: true)
        try writeRecord(name: "blocked-model",
                        json: baseJSON(status: "blocked", components: []))

        let scan = try LocalModel.scanLibrary(in: root)
        XCTAssertEqual(scan.models.count, 1)
        XCTAssertTrue(scan.diagnostics.isEmpty)
    }
}
