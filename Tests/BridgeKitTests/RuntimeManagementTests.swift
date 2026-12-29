import XCTest
@testable import BridgeKit

final class RuntimeManagementTests: XCTestCase {
    func testOvernightScheduleAndSafeguards() {
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = TimeZone(secondsFromGMT: 0)!
        let monday = calendar.date(from: DateComponents(year: 2024, month: 1, day: 1, hour: 23))!
        let tuesday = calendar.date(from: DateComponents(year: 2024, month: 1, day: 2, hour: 5))!
        var settings = OptimizationSettings()
        settings.useSchedule = true
        settings.weekdays = [2]
        let ok = OptimizationContext(pluggedIn: true, idleSeconds: 600, busy: false, sleeping: false, memoryPressure: false, thermalPressure: false, lowPowerMode: false)
        XCTAssertNil(OptimizationEligibility.reason(settings: settings, context: ok, now: monday, calendar: calendar))
        XCTAssertNil(OptimizationEligibility.reason(settings: settings, context: ok, now: tuesday, calendar: calendar))
        XCTAssertNotNil(OptimizationEligibility.reason(settings: settings, context: ok, now: tuesday.addingTimeInterval(7200), calendar: calendar))
        let busy = OptimizationContext(pluggedIn: true, idleSeconds: 0, busy: true, sleeping: false, memoryPressure: false, thermalPressure: false, lowPowerMode: false)
        XCTAssertNotNil(OptimizationEligibility.reason(settings: settings, context: busy, optimizeNow: true))
    }
    func testCleanupOnlyDeletesOwnedUnprotectedExperiment() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? fm.removeItem(at: root) }
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        let old = root.appendingPathComponent("old")
        let pinned = root.appendingPathComponent("pinned")
        let foreign = root.appendingPathComponent("foreign")
        for folder in [old, pinned, foreign] {
            try fm.createDirectory(at: folder, withIntermediateDirectories: false)
            try Data(repeating: 1, count: 1024).write(to: folder.appendingPathComponent("data"))
        }
        for folder in [old, pinned] { try Data().write(to: folder.appendingPathComponent(ExperimentStorage.marker)) }
        let report = try ExperimentStorage.reclaim(root: root, budgetBytes: 0, requiredBytes: 0, protected: [pinned])
        XCTAssertEqual(report.removed.map(\.lastPathComponent), ["old"])
        XCTAssertFalse(fm.fileExists(atPath: old.path))
        XCTAssertTrue(fm.fileExists(atPath: pinned.path))
        XCTAssertTrue(fm.fileExists(atPath: foreign.path))
        XCTAssertFalse(report.sufficient)
    }
    func testExportPredictsSameAsOriginalOffline() async throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? fm.removeItem(at: root) }
        let modelRoot = root.appendingPathComponent("model")
        let package = modelRoot.appendingPathComponent("Model.mlpackage")
        let spec = package.appendingPathComponent("Data/com.apple.CoreML/model.mlmodel")
        try fm.createDirectory(at: spec.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(base64Encoded: "CAQSTQoXCglpbnB1dF9pZHMaCioICgIBBBCggAgKHAoOYXR0ZW50aW9uX21hc2saCioICgIBBBCggAhSFAoGbG9naXRzGgoqCAoCAQQQoIAEoh8vCisKA211bBIJaW5wdXRfaWRzEg5hdHRlbnRpb25fbWFzaxoGbG9naXRzug4AKAE=")!.write(to: spec)
        let id = UUID().uuidString
        let packageManifest = """
        {"fileFormatVersion":"1.0.0","itemInfoEntries":{"\(id)":{"author":"com.apple.CoreML","description":"CoreML Model Specification","name":"model.mlmodel","path":"com.apple.CoreML/model.mlmodel"}},"rootModelIdentifier":"\(id)"}
        """
        try packageManifest.write(to: package.appendingPathComponent("Manifest.json"), atomically: true, encoding: .utf8)
        let manifest = """
        {"schema":2,"repository":"test","revision":"local","family":"distilbert","task":"classification","length":4,"format":"mlprogram","vocabSize":8,"padID":0,"labels":["a","b","c","d"],"eosIDs":[],"status":"full","validated":true,"components":["Model.mlpackage"]}
        """
        try manifest.write(to: modelRoot.appendingPathComponent("bridge.json"), atomically: true, encoding: .utf8)
        try "{}".write(to: modelRoot.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        let baseline = try await InferenceEngine().predict(package: package, inputIDs: [4,3,2,1], attentionMask: [1,1,0,0], output: "logits", policy: .cpuOnly)
        let export = root.appendingPathComponent("export")
        try DeveloperExport.export(model: LocalModel(folder: modelRoot), to: export)
        let fixture: [String: Any] = ["component":"Model.mlpackage", "inputs":["input_ids":["shape":[1,4],"values":[4,3,2,1]], "attention_mask":["shape":[1,4],"values":[1,1,0,0]]], "outputs":["logits": baseline.values], "tolerance":0.00001]
        let fixtureURL = root.appendingPathComponent("fixture.json")
        try JSONSerialization.data(withJSONObject: fixture).write(to: fixtureURL)
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/xcrun")
        process.arguments = ["swift", export.appendingPathComponent("verify.swift").path, export.path, fixtureURL.path]
        let out = Pipe(); process.standardOutput = out; process.standardError = out
        try process.run()
        let output = String(data: out.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
        process.waitUntilExit()
        XCTAssertEqual(process.terminationStatus, 0, output)
        XCTAssertTrue(output.contains("PASS"), output)
    }

}
