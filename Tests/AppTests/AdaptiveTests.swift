import XCTest
import BridgeKit
@testable import CoreMLBridge

final class AdaptiveTests: XCTestCase {
    @MainActor
    func testProfileSeparationLocksAndReset() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let suite = "Profiles." + UUID().uuidString
        let storage = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { storage.removePersistentDomain(forName: suite) }
        let locations = Locations(script: root, python: root, models: root)
        for name in ["first", "second"] {
            let folder = root.appendingPathComponent(name)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            let description = """
            {"repository":"fixture","revision":"v1","schema":2,"task":"imageText","length":8,"format":"alternative",
            "vocabSize":0,"padID":0,"family":"clip","status":"alternative","hasSource":true,"labels":[],"eosIDs":[]}
            """
            try Data(description.utf8).write(to: folder.appendingPathComponent("bridge.json"))
        }
        let app = Workspace(locations: locations, defaults: storage)
        let first = try XCTUnwrap(app.selectedModel)
        let second = try XCTUnwrap(app.models.first { $0.id != first.id })
        XCTAssertTrue(app.automatic)
        XCTAssertEqual(app.performance.goal, .balanced)
        app.performance.goal = .fastestStart
        let lock = EngineChoice(engine: "source", policy: .cpuOnly)
        app.setLock(lock)
        app.select(.model(second.id))
        XCTAssertTrue(app.automatic)
        XCTAssertEqual(app.performance.goal, .balanced)
        let restored = Workspace(locations: locations, defaults: storage)
        restored.select(.model(first.id))
        XCTAssertEqual(restored.recommendation, lock)
        XCTAssertEqual(restored.performance.goal, .fastestStart)
        restored.resetMeasurements()
        XCTAssertEqual(restored.recommendation, lock)
        restored.automatic = true
        XCTAssertNil(restored.recommendation)
    }

    func testDeferredSourceGetsFullComparisonEvenWithStoredRotation() throws {
        var state = ModelPerformance()
        state.rotation = 3
        XCTAssertFalse(state.needsSourceTrial(hasSource: false))
        XCTAssertTrue(state.needsSourceTrial(hasSource: true))
        func report(_ results: String, _ failures: String) throws -> BenchmarkReport {
            let payload = """
            {"results":[\(results)],"failures":[\(failures)],"workload":"embedding","createdAt":0}
            """
            return try JSONDecoder().decode(BenchmarkReport.self, from: Data(payload.utf8))
        }
        state.benchmark = try report("", "")
        XCTAssertTrue(state.needsSourceTrial(hasSource: true))
        state.benchmark = try report("", #"{"engine":"source","policy":"cpuOnly","message":"failed"}"#)
        XCTAssertFalse(state.needsSourceTrial(hasSource: true))
        XCTAssertNil(state.choice(workload: "embedding", generation: false, report: state.benchmark))
        state.benchmark = try report("""
            {"engine":"source","policy":"cpuOnly","coldMilliseconds":10,"warmMilliseconds":[1,2,3,4,5],
             "medianMilliseconds":3,"plan":"","quality":"checked","qualified":true,"outputItems":1}
            """, "")
        XCTAssertFalse(state.needsSourceTrial(hasSource: true))
        state.clearTimings()
        XCTAssertNil(state.rotation)
        XCTAssertTrue(state.needsSourceTrial(hasSource: true))
    }

    func testPrecisionPinSurvivesTimingResetAndProfileReload() throws {
        var state = ModelPerformance()
        state.selectedPrecision = "int8"
        state.precisionPinned = true
        state.clearTimings()
        let restored = try JSONDecoder().decode(ModelPerformance.self, from: JSONEncoder().encode(state))
        XCTAssertEqual(restored.selectedPrecision, "int8")
        XCTAssertEqual(restored.precisionPinned, true)
        XCTAssertNil(restored.profile.manualLock)
        state.precisionPinned = nil
        state.clearTimings()
        XCTAssertNil(state.selectedPrecision)
    }

    @MainActor
    func testExistingOfflinePackage() async throws {
        guard let path = ProcessInfo.processInfo.environment["BRIDGE_OFFLINE_MODEL"] else {
            throw XCTSkip("Optional existing offline model")
        }
        let model = try LocalModel(folder: URL(fileURLWithPath: path))
        let locations = Locations.current
        let interpreter = ProcessInfo.processInfo.environment["BRIDGE_TEST_RUNTIME"].map {
            URL(fileURLWithPath: $0).appending(path: ".venv/bin/python")
        } ?? locations.python
        let script = ProcessInfo.processInfo.environment["BRIDGE_TEST_APP"].map {
            URL(fileURLWithPath: $0).appending(path: "Contents/Resources/Python/worker.py")
        } ?? locations.script
        let worker = Worker(interpreter: interpreter, script: script)
        let comparison = try await BenchmarkRunner().run(model: model, text: "A small bird flew across the sky.", worker: worker, background: true, progress: { message in
            FileHandle.standardError.write(Data((message + "\n").utf8))
        })
        for row in comparison.results {
            print("Offline \(row.engine) \(row.policy.rawValue) cold \(row.coldMilliseconds) ms, repeats \(row.warmMilliseconds), plan \(row.plan)")
        }
        for failure in comparison.failures { print(failure.message) }
        XCTAssertTrue(comparison.results.contains { $0.policy == .cpuOnly })
        if !model.validated { XCTAssertNil(comparison.recommended) }
        for failure in comparison.failures where failure.policy == .all {
            XCTAssertFalse(failure.message.contains("Cannot start isolated text worker"))
            XCTAssertFalse(failure.message.contains("requires the CoreMLBridge executable"))
            XCTAssertFalse(comparison.results.contains { $0.engine == failure.engine && $0.policy == failure.policy })
        }
        if model.validated, model.details.task == .embedding,
           comparison.failures.contains(where: { $0.policy == .all && $0.engine == "coreml" &&
               $0.message.contains("Isolated text prediction failed") }) {
            let pipeline = TextPipeline()
            let prompt = "A small bird flew across the sky."
            let reference = try await pipeline.run(model: model, text: prompt, policy: .cpuOnly, worker: worker)
            let recovered = try await pipeline.run(model: model, text: prompt, policy: .all, worker: worker)
            guard case .embedding(let expected, _) = reference.output,
                  case .embedding(let actual, _) = recovered.output else { return XCTFail("Missing embedding") }
            XCTAssertEqual(actual.count, expected.count)
            if let reason = recovered.fallback {
                XCTAssertEqual(recovered.policy, .cpuOnly)
                XCTAssertEqual(actual, expected)
                print("Recovered \(actual.count) CPU values after \(reason)")
            } else {
                XCTAssertEqual(recovered.policy, .all)
                XCTAssertTrue(zip(actual, expected).allSatisfy { abs($0 - $1) <= 0.01 })
            }
        }
        if model.validated && model.hasSource && !model.components.isEmpty {
            XCTAssertEqual(comparison.results.prefix(2).map(\.engine), ["coreml", "source"])
            XCTAssertEqual(comparison.results.first?.policy, .cpuOnly)
            let source = try XCTUnwrap(comparison.results.first { $0.engine == "source" })
            XCTAssertTrue(source.qualified, source.quality)
            XCTAssertEqual(source.warmMilliseconds.count, 5)
        }
        let result = try await TextPipeline().run(model: model, text: "The dog chased a ball.",
            comparison: "The dog chased a ball.", policy: .cpuOnly, worker: worker)
        guard case .embedding(let vector, let similarity) = result.output else { return XCTFail("Expected embedding") }
        XCTAssertFalse(vector.isEmpty)
        XCTAssertEqual(try XCTUnwrap(similarity), 1.0, accuracy: 1e-5)
    }

    @MainActor
    func testAutomaticSelectionUsesQualifiedEvidence() throws {
        // A lock outlives a failed result. Removing the lock cannot promote a
        // faster candidate whose repeatability check was incomplete.
        let json = """
        {"results":[
        {"engine":"coreml","policy":"cpuOnly","coldMilliseconds":41,"warmMilliseconds":[7,8,9],
         "medianMilliseconds":8,"plan":"CPU","quality":"passed","qualified":true,"outputItems":1},
        {"engine":"coreml","policy":"all","coldMilliseconds":72,"warmMilliseconds":[2],
         "medianMilliseconds":2,"plan":"unverified","quality":"incomplete","qualified":false,"outputItems":1}],
         "failures":[],"workload":"classification","createdAt":0}
        """
        let report = try JSONDecoder().decode(BenchmarkReport.self, from: Data(json.utf8))
        var state = ModelPerformance()
        let cpu = EngineChoice(engine: "coreml", policy: .cpuOnly)
        let all = EngineChoice(engine: "coreml", policy: .all)
        state.profile.manualLock = all
        XCTAssertEqual(state.choice(workload: "short", generation: false, report: report), all)
        state.profile.manualLock = nil
        XCTAssertEqual(state.choice(workload: "short", generation: false, report: report), cpu)
    }
}
