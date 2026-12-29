import XCTest
import BridgeKit
@testable import CoreMLBridge

/// Agent 11 slice: Workspace-level blocked-record refusal and library
/// diagnostics visibility. Written for a serialized Hermes test run; not
/// executed by Agent 11 (no swift build/test in this slice).
final class BlockedModelWorkspaceTests: XCTestCase {
    private func json(status: String?, validated: Bool = false, diagnostic: String? = nil) -> [String: Any] {
        var value: [String: Any] = [
            "schema": 1,
            "repository": "example/model",
            "revision": String(repeating: "b", count: 40),
            "family": "bert",
            "task": "embedding",
            "length": 128,
            "format": "mlprogram",
            "vocabSize": 1000,
            "padID": 0,
            "labels": [String](),
            "eosIDs": [1],
            "validated": validated,
            "hasSource": true,
            "components": [String](),
        ]
        if let status { value["status"] = status }
        if let diagnostic { value["diagnostic"] = diagnostic }
        return value
    }

    @discardableResult
    private func writeRecord(in library: URL, name: String, json: [String: Any]) throws -> URL {
        let folder = library.appendingPathComponent(name)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try JSONSerialization.data(withJSONObject: json)
            .write(to: folder.appendingPathComponent("bridge.json"))
        return folder
    }

    @MainActor
    private func makeWorkspace(library: URL) throws -> Workspace {
        let project = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let suite = "CoreMLBridgeTests.blocked.\(UUID())"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        let paths = Locations(script: project.appending(path: "Python/worker.py"),
                              python: project.appending(path: ".venv/bin/python"),
                              models: library)
        addTeardownBlock { defaults.removePersistentDomain(forName: suite) }
        return Workspace(locations: paths, defaults: defaults)
    }

    private func makeLibrary() throws -> URL {
        let library = FileManager.default.temporaryDirectory
            .appendingPathComponent("BlockedModelTests \(UUID())")
        try FileManager.default.createDirectory(at: library, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: library) }
        return library
    }

    /// A decodable blocked record stays listed and selected, but every
    /// Workspace execution entry point refuses it synchronously with the
    /// diagnostic, and a manual lock remains authoritative throughout.
    @MainActor
    func testBlockedModelListedAndRefusedByPredictBenchmarkAndExport() throws {
        let library = try makeLibrary()
        try writeRecord(in: library, name: "blocked-model",
                        json: json(status: "blocked",
                                   diagnostic: "Unvalidated package withheld from execution."))
        let workspace = try makeWorkspace(library: library)

        XCTAssertEqual(workspace.models.count, 1)
        XCTAssertTrue(workspace.libraryDiagnostics.isEmpty)
        let model = try XCTUnwrap(workspace.selectedModel)
        XCTAssertTrue(model.isBlocked)
        XCTAssertFalse(model.isRunnable)

        let lock = EngineChoice(engine: "coreml", policy: .all)
        workspace.setLock(lock)
        workspace.text = "hello"

        // Isolate each refusal: changing the source string clears status.
        workspace.predict()
        XCTAssertFalse(workspace.busy)
        XCTAssertNil(workspace.report)
        XCTAssertTrue(workspace.error?.contains("Blocked model cannot run") == true, workspace.error ?? "nil")
        XCTAssertTrue(workspace.error?.contains("Unvalidated package withheld") == true, workspace.error ?? "nil")

        workspace.source.source = "isolated-benchmark"
        XCTAssertNil(workspace.error)
        workspace.quickBenchmark()
        XCTAssertFalse(workspace.busy)
        XCTAssertNil(workspace.performance.benchmark)
        XCTAssertTrue(workspace.error?.contains("Blocked model cannot run") == true, workspace.error ?? "nil")

        workspace.source.source = "isolated-export"
        XCTAssertNil(workspace.error)
        let destination = FileManager.default.temporaryDirectory
            .appendingPathComponent("BlockedExport \(UUID())")
        workspace.export(to: destination)
        XCTAssertFalse(workspace.busy)
        XCTAssertFalse(FileManager.default.fileExists(atPath: destination.path))
        XCTAssertTrue(workspace.error?.contains("Blocked model cannot run") == true, workspace.error ?? "nil")

        // Manual lock untouched by every refusal and still authoritative.
        XCTAssertEqual(workspace.performance.profile.manualLock, lock)
        XCTAssertEqual(workspace.recommendation, lock)
        XCTAssertEqual(workspace.recommendationBasis, .manualLock)
    }

    /// An undecodable (null-metadata) record is visible to the Workspace as
    /// a named diagnostic while the decodable blocked record remains the
    /// selectable model.
    @MainActor
    func testUnreadableRecordVisibleAsWorkspaceDiagnostic() throws {
        let library = try makeLibrary()
        var unreadable = json(status: "blocked", diagnostic: "Inspection was blocked.")
        unreadable["family"] = NSNull()
        unreadable["task"] = NSNull()
        unreadable.removeValue(forKey: "labels")
        unreadable.removeValue(forKey: "eosIDs")
        try writeRecord(in: library, name: "unreadable-model", json: unreadable)
        try writeRecord(in: library, name: "blocked-model",
                        json: json(status: "blocked", diagnostic: "Withheld."))

        let workspace = try makeWorkspace(library: library)
        XCTAssertEqual(workspace.models.count, 1)
        XCTAssertEqual(workspace.models.first?.status, "blocked")
        XCTAssertEqual(workspace.libraryDiagnostics.count, 1)
        let diagnostic = try XCTUnwrap(workspace.libraryDiagnostics.first)
        XCTAssertEqual(diagnostic.folder.lastPathComponent, "unreadable-model")
        XCTAssertTrue(diagnostic.message.contains("family must be a non-null string"), diagnostic.message)
        XCTAssertTrue(diagnostic.message.contains("task must be a non-null known task"), diagnostic.message)
        XCTAssertTrue(diagnostic.message.contains("labels must be an array"), diagnostic.message)
    }

    /// Measured vs predicted routing stays typed: a validated benchmark is
    /// `.measured`, a similar-workload override is `.predicted`, and a
    /// manual lock overrides both as `.manualLock`.
    func testRoutingBasisSeparatesMeasuredPredictedAndLocked() throws {
        let cpu = EngineChoice(engine: "coreml", policy: .cpuOnly)
        let all = EngineChoice(engine: "coreml", policy: .all)
        let reportJSON = """
        {"results":[
         {"engine":"coreml","policy":"cpuOnly","coldMilliseconds":22,"warmMilliseconds":[9,10,11],
          "medianMilliseconds":10,"plan":"","quality":"checked","qualified":true,"outputItems":1},
         {"engine":"coreml","policy":"all","coldMilliseconds":22,"warmMilliseconds":[10,10.5,11],
          "medianMilliseconds":10.5,"plan":"","quality":"checked","qualified":true,"outputItems":1}],
         "failures":[],"workload":"embedding","createdAt":0}
        """
        let report = try JSONDecoder().decode(BenchmarkReport.self, from: Data(reportJSON.utf8))

        var memory = RoutingMemory(environment: "a")
        var state = ModelPerformance()
        func routed() -> (choice: EngineChoice?, basis: RoutingBasis) {
            let result = memory.route(state: state, report: report, key: "k", features: [0.4], generation: false)
            return (result.choice, result.basis)
        }

        XCTAssertEqual(routed().basis, .measured, "validated benchmark for this model")
        for _ in 0..<10 {
            memory.live.record(features: [0.41], choice: cpu, milliseconds: 10, succeeded: true)
            memory.live.record(features: [0.41], choice: all, milliseconds: 5, succeeded: true)
        }
        XCTAssertEqual(routed().choice, all)
        XCTAssertEqual(routed().basis, .predicted, "similar-workload estimate, not a measurement")

        state.profile.manualLock = cpu
        XCTAssertEqual(routed().choice, cpu, "manual lock remains authoritative over both")
        XCTAssertEqual(routed().basis, .manualLock)
    }
}
