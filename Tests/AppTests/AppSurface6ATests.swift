import XCTest
import BridgeKit
@testable import CoreMLBridge

/// Wave 6A Agent C slice: app-surface gate coverage. Written for a serialized
/// Hermes run; NOT executed by Agent C (no swift build/test in this slice).
/// Every test here is UNRUN pending Hermes running the AppTests bundle.
final class AppSurface6ATests: XCTestCase {
    private func json(status: String, validated: Bool = false, hasSource: Bool = false,
                      components: [String] = []) -> [String: Any] {
        [
            "schema": 1,
            "repository": "example/model",
            "revision": String(repeating: "c", count: 40),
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
            "status": status,
        ]
    }

    /// Write a decodable record satisfying LocalModel's per-status invariants:
    /// tokenizer plus a package Manifest for Core ML statuses, retained
    /// source and no components for `alternative`, nothing for `blocked`.
    @discardableResult
    private func writeRecord(in library: URL, name: String, status: String,
                             validated: Bool = false, hasSource: Bool = false,
                             components: [String] = []) throws -> URL {
        let folder = library.appendingPathComponent(name)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try JSONSerialization.data(withJSONObject: json(status: status, validated: validated,
                                                         hasSource: hasSource, components: components))
            .write(to: folder.appendingPathComponent("bridge.json"))
        try "{}".write(to: folder.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        for component in components {
            let package = folder.appendingPathComponent(component)
            try FileManager.default.createDirectory(at: package, withIntermediateDirectories: true)
            try "{}".write(to: package.appendingPathComponent("Manifest.json"), atomically: true, encoding: .utf8)
        }
        return folder
    }

    private func makeLibrary() throws -> URL {
        let library = FileManager.default.temporaryDirectory
            .appendingPathComponent("AppSurface6ATests \(UUID())")
        try FileManager.default.createDirectory(at: library, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: library) }
        return library
    }

    @MainActor
    private func makeWorkspace(library: URL, script: URL? = nil) throws -> Workspace {
        let project = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let suite = "CoreMLBridgeTests.appSurface6A.\(UUID())"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        let paths = Locations(script: script ?? project.appending(path: "Python/worker.py"),
                              python: project.appending(path: ".venv/bin/python"),
                              models: library)
        addTeardownBlock { defaults.removePersistentDomain(forName: suite) }
        return Workspace(locations: paths, defaults: defaults)
    }

    @MainActor
    func testProgressIsBoundedAndRepeatedMessagesCoalesce() throws {
        let workspace = try makeWorkspace(library: makeLibrary())
        for index in 0..<250 { workspace.record("step \(index)") }
        workspace.record("step 249")
        XCTAssertEqual(workspace.messages.count, 100)
        XCTAssertEqual(workspace.messages.first, "step 150")
        XCTAssertEqual(workspace.messages.last, "step 249")
    }

    @MainActor
    func testManualModeRequiresExplicitChoiceAndOriginalDoesNotLock() throws {
        let library = try makeLibrary()
        try writeRecord(in: library, name: "source", status: "alternative", hasSource: true)
        let workspace = try makeWorkspace(library: library)
        workspace.setPrecision(nil)
        XCTAssertTrue(workspace.automatic)
        XCTAssertNil(workspace.performance.profile.manualLock)
        workspace.automatic = false
        XCTAssertFalse(workspace.automatic)
        XCTAssertTrue(workspace.manualSelectionPending)
        XCTAssertNil(workspace.performance.profile.manualLock)
        workspace.predict()
        XCTAssertNotNil(workspace.error)
        workspace.setLock(EngineChoice(engine: "source", policy: .cpuOnly))
        XCTAssertFalse(workspace.manualSelectionPending)
        XCTAssertEqual(workspace.performance.profile.manualLock?.engine, "source")
    }

    @MainActor
    func testBrowsingDuringFailedOperationReturnsToOriginalContext() async throws {
        let library = try makeLibrary()
        let model = try writeRecord(in: library, name: "source", status: "alternative", hasSource: true)
        let script = library.appendingPathComponent("worker.py")
        try """
        import json, sys
        json.load(sys.stdin)
        print(json.dumps({'error':'fixture inspection failed'}), flush=True)
        """.write(to: script, atomically: true, encoding: .utf8)
        let workspace = try makeWorkspace(library: library, script: script)
        workspace.select(.convert)
        workspace.inspect()
        XCTAssertTrue(workspace.busy)
        workspace.select(.model(model))
        XCTAssertEqual(workspace.selection, .convert)
        XCTAssertEqual(workspace.browsingSelection, .model(model))
        await workspace.work?.value
        XCTAssertEqual(workspace.selection, .convert)
        XCTAssertNil(workspace.browsingSelection)
        XCTAssertEqual(workspace.error, "fixture inspection failed")
    }

    @MainActor
    func testBrowsingDuringCancellationPreservesCancellationNotice() async throws {
        let library = try makeLibrary()
        let model = try writeRecord(in: library, name: "source", status: "alternative", hasSource: true)
        let workspace = try makeWorkspace(library: library)
        workspace.select(.convert)
        workspace.inspect()
        workspace.select(.model(model))
        workspace.cancel()
        await workspace.work?.value
        XCTAssertEqual(workspace.selection, .convert)
        XCTAssertNil(workspace.browsingSelection)
        XCTAssertEqual(workspace.messages.last, "Cancelled")
    }

    @MainActor
    func testBrowsingDuringPredictionPreservesOriginalModelAndResult() async throws {
        let library = try makeLibrary()
        let model = try writeRecord(in: library, name: "source", status: "alternative", hasSource: true)
        let script = library.appendingPathComponent("worker.py")
        try """
        import json, sys, time
        for line in sys.stdin:
            request = json.loads(line)
            reply = {'text':'', 'elapsedMilliseconds':1, 'plan':'source', 'outputTokens':0, 'vector':[1, 2]}
            print(json.dumps({'requestId':request['requestId'], 'result':{'status':'ok', 'output':reply}}), flush=True)
            time.sleep(0.5)
            break
        """.write(to: script, atomically: true, encoding: .utf8)
        let workspace = try makeWorkspace(library: library, script: script)
        let selected = try XCTUnwrap(workspace.models.first { $0.folder.path == model.path }).id
        workspace.select(.model(selected))
        workspace.setLock(EngineChoice(engine: "source", policy: .cpuOnly))
        workspace.text = "original prompt"
        workspace.predict()
        XCTAssertTrue(workspace.busy)
        workspace.select(.convert)
        XCTAssertEqual(workspace.selection, .model(selected))
        XCTAssertEqual(workspace.browsingSelection, .convert)
        await workspace.work?.value
        XCTAssertEqual(workspace.selection, .model(selected))
        XCTAssertNil(workspace.browsingSelection)
        XCTAssertEqual(workspace.text, "original prompt")
        XCTAssertNil(workspace.error, workspace.error ?? "")
        let report = try XCTUnwrap(workspace.report)
        guard case .embedding(let vector, _) = report.output else { return XCTFail("Expected embedding") }
        XCTAssertEqual(vector, [1, 2])
    }

    func testHardwareEvidenceLabelKeepsRecordedLevelAndOldReportsHonest() throws {
        XCTAssertEqual(hardwareEvidenceLabel(nil), "Hardware evidence unavailable for this saved benchmark.")
        let json = #"{"schemaVersion":"0.1","component":"coreml","policy":"cpuOnly","level":"requested","reason":"Device placement is unknown."}"#
        let evidence = try JSONDecoder().decode(HardwareEvidence.self, from: Data(json.utf8))
        XCTAssertEqual(hardwareEvidenceLabel(evidence), "Hardware evidence · Requested · Device placement is unknown.")
    }

    /// The library surface must reuse one distinct label per published
    /// status; alternative execution is never worded as a conversion.
    func testStatusLabelsStayDistinctForEveryPublishedStatus() throws {
        let library = try makeLibrary()
        let cases: [(status: String, label: String, components: [String], hasSource: Bool)] = [
            ("full", "Full Core ML", ["Model.mlpackage"], false),
            ("legacy", "Legacy Core ML", ["Model.mlpackage"], false),
            ("hybrid", "Hybrid · partial Core ML", ["Model.mlpackage"], false),
            ("alternative", "Alternative only · not a Core ML conversion", [], true),
            ("blocked", "Blocked · not runnable", [], false),
        ]
        var labels: [String] = []
        for item in cases {
            let folder = try writeRecord(in: library, name: "model-\(item.status)", status: item.status,
                                         hasSource: item.hasSource, components: item.components)
            let model = try LocalModel(folder: folder)
            XCTAssertEqual(model.statusLabel, item.label, item.status)
            labels.append(model.statusLabel)
        }
        XCTAssertEqual(Set(labels).count, cases.count, "no two statuses may share a label")
    }

    /// A compute plan is Planned evidence at most: the shared view helper
    /// must qualify every non-empty plan and never present one as verified.
    func testPlannedPlanLabelNeverUpgradesToVerified() {
        let plan = "Preferred operations by device · Neural Engine 3 · GPU 1 · CPU 2"
        let labelled = plannedPlanLabel(plan)
        XCTAssertTrue(labelled.hasPrefix("Planned preferred devices (not verified Neural Engine execution): "))
        XCTAssertTrue(labelled.hasSuffix(plan))
        XCTAssertTrue(plannedPlanLabel("").hasPrefix("No compute plan reported"))
    }

    /// Manual engine lock and the background pause survive a Workspace
    /// restart against the same defaults, and the lock stays authoritative.
    @MainActor
    func testManualLockAndPausePersistAcrossWorkspaceInstances() throws {
        let library = try makeLibrary()
        try writeRecord(in: library, name: "alternative-model", status: "alternative", hasSource: true)
        let project = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let suite = "CoreMLBridgeTests.appSurface6A.lock.\(UUID())"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        addTeardownBlock { defaults.removePersistentDomain(forName: suite) }
        let paths = Locations(script: project.appending(path: "Python/worker.py"),
                              python: project.appending(path: ".venv/bin/python"),
                              models: library)

        let workspace = Workspace(locations: paths, defaults: defaults)
        XCTAssertNotNil(workspace.selectedModel)
        let lock = EngineChoice(engine: "source", policy: .cpuOnly)
        workspace.setLock(lock)
        workspace.optimizationSettings.paused = true

        let restored = Workspace(locations: paths, defaults: defaults)
        XCTAssertEqual(restored.performance.profile.manualLock, lock)
        XCTAssertFalse(restored.automatic)
        XCTAssertEqual(restored.recommendation, lock)
        XCTAssertEqual(restored.recommendationBasis, .manualLock)
        XCTAssertTrue(restored.optimizationSettings.paused)
    }

    /// Pausing wins over schedule/idle eligibility, and a schedule with no
    /// weekdays selected never matches (the view warns about this case).
    func testPauseAndEmptyWeekdaysBlockBackgroundEligibility() {
        let context = OptimizationContext(pluggedIn: true, idleSeconds: 600, busy: false,
                                          sleeping: false, memoryPressure: false,
                                          thermalPressure: false, lowPowerMode: false)
        var settings = OptimizationSettings()
        settings.paused = true
        XCTAssertEqual(OptimizationEligibility.reason(settings: settings, context: context),
                       "Optimization is paused.")
        settings.paused = false
        settings.useSchedule = true
        settings.weekdays = []
        XCTAssertEqual(OptimizationEligibility.reason(settings: settings, context: context),
                       "Outside the scheduled hours.")
    }

    /// A failed inspection surfaces an error with no preview, and editing
    /// the source clears both — the state the conversion recovery hint and
    /// the re-enabled "Check model" action rely on.
    @MainActor
    func testFailedInspectionErrorClearsWhenSourceChanges() async throws {
        let library = try makeLibrary()
        let workspace = try makeWorkspace(library: library)
        workspace.useFolder(library.appendingPathComponent("missing-\(UUID())"))
        workspace.inspect()
        await workspace.work?.value
        XCTAssertFalse(workspace.busy)
        XCTAssertNil(workspace.preview)
        XCTAssertNotNil(workspace.error)
        workspace.source.source = "changed-source"
        XCTAssertNil(workspace.error)
        XCTAssertNil(workspace.preview)
    }

    /// R-C1 (UNRUN): the next-run line labels SELECTION, and a nil
    /// recommendation with Workspace's "Model unavailable" routing
    /// reason (its `activeModel == nil` branch) can never read as an
    /// engine name in either the nil or the locked-choice case.
    func testNextRunSelectionLabelSeparatesSelectionFromExecuted() {
        let choice = EngineChoice(engine: "coreml", policy: .cpuAndNeuralEngine)
        XCTAssertEqual(nextRunSelectionLabel(choice: choice, routingReason: "Manual selection"),
                       "Next-run selection · Core ML · CPU + Neural Engine · Manual selection")
        XCTAssertEqual(nextRunSelectionLabel(choice: nil, routingReason: "Model unavailable"),
                       "Next-run selection · No engine selected · routing reason unavailable")
        XCTAssertEqual(nextRunSelectionLabel(choice: nil, routingReason: "Awaiting a validated comparison"),
                       "Next-run selection · No engine selected · Awaiting a validated comparison")
        let lockedWithoutModel = nextRunSelectionLabel(choice: EngineChoice(engine: "source", policy: .cpuOnly),
                                                       routingReason: "Model unavailable")
        XCTAssertEqual(lockedWithoutModel, "Next-run selection · PyTorch · CPU · routing reason unavailable")
        for label in [lockedWithoutModel,
                      nextRunSelectionLabel(choice: nil, routingReason: "Model unavailable")] {
            XCTAssertFalse(label.contains("Engine for next run"), label)
            XCTAssertFalse(label.contains("Model unavailable"), label)
            XCTAssertFalse(label.contains("Last executed"), label)
        }
    }

    /// R-C1 (UNRUN): last-executed comes from the finished run's
    /// recorded choice, including Workspace's fallback to source after
    /// a Core ML failure (the choice actually attempted, paired with
    /// the result policy), never from the next-run recommendation.
    /// Without a matching succeeded choice, a worker-branch report
    /// (predictions == 0) claims only its executed policy.
    func testLastExecutedLabelUsesRecordedChoiceAndFallsBackHonestly() {
        let source = EngineChoice(engine: "source", policy: .cpuOnly)
        XCTAssertEqual(lastExecutedLabel(predictions: 0, policy: .cpuOnly,
                                         lastChoice: source, lastSucceeded: true),
                       "Last executed · PyTorch · CPU")
        XCTAssertEqual(lastExecutedLabel(predictions: 0, policy: .cpuOnly,
                                         lastChoice: source, lastSucceeded: false),
                       "Last executed policy · CPU only · executed engine not recorded in run report")
        XCTAssertEqual(lastExecutedLabel(predictions: 0, policy: .cpuOnly,
                                         lastChoice: EngineChoice(engine: "coreml", policy: .all), lastSucceeded: true),
                       "Last executed policy · CPU only · executed engine not recorded in run report")
        XCTAssertEqual(lastExecutedLabel(predictions: 0, policy: .cpuAndGPU,
                                         lastChoice: nil, lastSucceeded: false),
                       "Last executed policy · CPU + GPU · executed engine not recorded in run report")
        XCTAssertEqual(lastExecutedLabel(predictions: 3, policy: .cpuOnly,
                                         lastChoice: nil, lastSucceeded: false),
                       "Last executed · Core ML · CPU only")
        XCTAssertEqual(lastExecutedLabel(predictions: 2, policy: .cpuOnly,
                                         lastChoice: EngineChoice(engine: "coreml", policy: .cpuOnly), lastSucceeded: true),
                       "Last executed · Core ML · CPU only")
    }

    /// R-C1 (UNRUN): the recorded last run is labeled executed only
    /// when it succeeded; a failed attempt stays attempted.
    func testLastMeasuredLabelDistinguishesExecutedFromAttempted() {
        let executed = PerformanceObservation(choice: EngineChoice(engine: "coreml", policy: .all),
                                              workload: "k", completionMilliseconds: 123.9,
                                              firstVisibleMilliseconds: 4.2, succeeded: true, qualified: false)
        XCTAssertEqual(lastMeasuredLabel(executed),
                       "Last executed · Core ML · All devices · 123 ms · first UI update 4 ms")
        let failed = PerformanceObservation(choice: EngineChoice(engine: "source", policy: .cpuOnly),
                                            workload: "k", completionMilliseconds: 5.9,
                                            succeeded: false, qualified: false)
        XCTAssertEqual(lastMeasuredLabel(failed), "Last attempted · PyTorch · CPU · failed · 5 ms")
    }

    /// R-C1 (UNRUN): the unvalidated-package warning covers legacy as
    /// well as full, reuses statusLabel, and leaves other statuses to
    /// their own view lines (nil from the helper).
    func testUnvalidatedPackageWarningCoversLegacyAndFullOnly() throws {
        let library = try makeLibrary()
        let cases: [(status: String, label: String)] = [
            ("full", "Full Core ML"),
            ("legacy", "Legacy Core ML"),
        ]
        for item in cases {
            let folder = try writeRecord(in: library, name: "unvalidated-\(item.status)", status: item.status,
                                         validated: false, components: ["Model.mlpackage"])
            let model = try LocalModel(folder: folder)
            XCTAssertEqual(unvalidatedPackageWarning(status: model.status, statusLabel: model.statusLabel,
                                                     validated: model.validated),
                           "\(item.label) package, but it has not passed validation against the source runtime.")
            XCTAssertNil(unvalidatedPackageWarning(status: model.status, statusLabel: model.statusLabel,
                                                   validated: true), item.status)
        }
        for status in ["hybrid", "alternative", "blocked"] {
            XCTAssertNil(unvalidatedPackageWarning(status: status, statusLabel: status, validated: false), status)
        }
    }
}
