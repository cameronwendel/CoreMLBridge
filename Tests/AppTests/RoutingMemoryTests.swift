import XCTest
import BridgeKit
@testable import CoreMLBridge

final class RoutingMemoryTests: XCTestCase {
    let cpu = EngineChoice(engine: "coreml", policy: .cpuOnly)
    let all = EngineChoice(engine: "coreml", policy: .all)

    func report(_ qualified: Bool = true) throws -> BenchmarkReport {
        let json = """
        {"results":[
         {"engine":"coreml","policy":"cpuOnly","coldMilliseconds":22,"warmMilliseconds":[9,10,11],
          "medianMilliseconds":10,"plan":"","quality":"checked","qualified":true,"outputItems":1},
         {"engine":"coreml","policy":"all","coldMilliseconds":22,"warmMilliseconds":[10,10.5,11],
          "medianMilliseconds":10.5,"plan":"","quality":"checked","qualified":\(qualified),"outputItems":1}],
          "failures":[],"workload":"embedding","createdAt":0}
        """
        return try JSONDecoder().decode(BenchmarkReport.self, from: Data(json.utf8))
    }

    func testTransferRequiresQualificationAndRespectsLocalEvidence() throws {
        var memory = RoutingMemory(environment: "a")
        var state = ModelPerformance()
        func choice(_ report: BenchmarkReport) -> EngineChoice? {
            memory.route(state: state, report: report, key: "k", features: [0.4], generation: false).choice
        }
        let qualified = try report()
        XCTAssertEqual(choice(qualified), cpu)
        for _ in 0..<10 {
            memory.live.record(features: [0.41], choice: cpu, milliseconds: 10, succeeded: true)
            memory.live.record(features: [0.41], choice: all, milliseconds: 5, succeeded: true)
        }
        XCTAssertEqual(choice(qualified), all)
        XCTAssertEqual(try choice(report(false)), cpu)
        state.profile.manualLock = cpu
        XCTAssertEqual(choice(qualified), cpu)
        state.profile.manualLock = nil
        for _ in 0..<3 {
            for item in [cpu, all] {
                state.profile.observations.append(PerformanceObservation(choice: item, workload: "k",
                    completionMilliseconds: item == cpu ? 5 : 15, qualified: true))
            }
        }
        XCTAssertEqual(choice(qualified), cpu)
    }

    func testStorageAndIsolation() throws {
        let suite = UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        var memory = RoutingMemory(environment: "a")
        memory.learn(try report(false), features: [0.4])
        memory.save(defaults)
        let restored = RoutingMemory.load(defaults, environment: "a")
        XCTAssertNil(restored.live.estimate(features: [0.4], choice: cpu))
        XCTAssertNil(restored.fixture.estimate(features: [0.4], choice: all))
        XCTAssertNotNil(restored.fixture.estimate(features: [0.4], choice: cpu))
        XCTAssertNil(RoutingMemory.load(defaults, environment: "b").fixture.estimate(features: [0.4], choice: cpu))
    }

    func testLearningDistinguishesFailedValidationFromProvisionalResults() throws {
        func unqualified(_ quality: String) throws -> BenchmarkReport {
            let json = """
            {"results":[{"engine":"coreml","policy":"all","coldMilliseconds":1,
              "warmMilliseconds":[1],"medianMilliseconds":1,"plan":"",
              "quality":"\(quality)","qualified":false,"outputItems":1}],
              "failures":[],"workload":"embedding","createdAt":0}
            """
            return try JSONDecoder().decode(BenchmarkReport.self, from: Data(json.utf8))
        }

        var baseline = RoutingMemory(environment: "a")
        for _ in 0..<8 { baseline.learn(try report(), features: [0.4]) }
        let original = try XCTUnwrap(baseline.fixture.estimate(features: [0.4], choice: all))
        for quality in ["Failed repeatability", "Differs from reference"] {
            var memory = baseline
            memory.learn(try unqualified(quality), features: [0.4])
            let estimate = try XCTUnwrap(memory.fixture.estimate(features: [0.4], choice: all))
            XCTAssertLessThan(estimate.confidence, original.confidence)
            XCTAssertEqual(estimate.milliseconds, original.milliseconds, accuracy: 0.0001)
            XCTAssertEqual(estimate.samples, original.samples)
        }
        for quality in ["Provisional: only 1 of 3 repeats completed", "Provisional: reference not validated against source", "unknown"] {
            var memory = baseline
            memory.learn(try unqualified(quality), features: [0.4])
            let estimate = try XCTUnwrap(memory.fixture.estimate(features: [0.4], choice: all))
            XCTAssertEqual(estimate.confidence, original.confidence, accuracy: 0.0001)
        }
        var invalid = baseline
        invalid.learn(try unqualified("Differs from reference"), features: [.nan])
        XCTAssertEqual(try XCTUnwrap(invalid.fixture.estimate(features: [0.4], choice: all)).confidence,
                       original.confidence, accuracy: 0.0001)
    }

    func testWeakThirdPolicyCannotVetoAConfidentComparison() {
        var memory = RoutingMemory(environment: "a")
        let ane = EngineChoice(engine: "coreml", policy: .cpuAndNeuralEngine)
        let cpu = EngineChoice(engine: "coreml", policy: .cpuOnly)
        for _ in 0..<12 { memory.fixture.record(features: [1], choice: ane, milliseconds: 3, succeeded: true) }
        XCTAssertNil(memory.initialChallenger(features: [1]))
        for _ in 0..<12 { memory.fixture.record(features: [1], choice: cpu, milliseconds: 6, succeeded: true) }
        for _ in 0..<100 { memory.fixture.record(features: [1], choice: all, milliseconds: 0, succeeded: false) }
        XCTAssertEqual(memory.initialChallenger(features: [1]), ane)
    }

    func testColdStartRequiresConfidenceAcrossPolicies() {
        var memory = RoutingMemory(environment: "a")
        XCTAssertNil(memory.initialChallenger(features: [1]))
        for _ in 0..<12 {
            for policy in [ComputePolicy.cpuOnly, .cpuAndGPU, .cpuAndNeuralEngine, .all] {
                memory.fixture.record(features: [1], choice: EngineChoice(engine: "coreml", policy: policy),
                                      milliseconds: policy == .cpuAndNeuralEngine ? 6 : 10, succeeded: true)
            }
        }
        XCTAssertEqual(memory.initialChallenger(features: [1])?.policy, .cpuAndNeuralEngine)
        XCTAssertNil(memory.initialChallenger(features: [0]))
    }

    func testFailedRefreshEvictsOldWinner() throws {
        let json = """
        {"results":[],"failures":[{"engine":"coreml","policy":"cpuOnly","message":"failed"}],
         "workload":"embedding","createdAt":1}
        """
        let update = try JSONDecoder().decode(BenchmarkReport.self, from: Data(json.utf8))
        let combined = try update.refreshing(report())
        XCTAssertEqual(combined.results.count, 1)
        XCTAssertEqual(combined.recommended?.choice, all)
    }

    func testFailureSuppressionRequiresFreshRowAndPreservesManualLock() throws {
        func measuredReport(_ timestamp: Int?) throws -> BenchmarkReport {
            let measuredAt = timestamp.map { ",\"measuredAt\":\($0)" } ?? ""
            let json = """
            {"results":[
             {"engine":"coreml","policy":"cpuOnly","coldMilliseconds":10,"warmMilliseconds":[10],
              "medianMilliseconds":10,"plan":"","quality":"checked","qualified":true,"outputItems":1},
             {"engine":"coreml","policy":"all","coldMilliseconds":5,"warmMilliseconds":[5],
              "medianMilliseconds":5,"plan":"","quality":"checked","qualified":true,"outputItems":1\(measuredAt)}],
             "failures":[],"workload":"embedding","createdAt":100}
            """
            return try JSONDecoder().decode(BenchmarkReport.self, from: Data(json.utf8))
        }
        var state = ModelPerformance()
        state.recordRoutingFailure(all, workload: "k", at: Date(timeIntervalSinceReferenceDate: 10))
        let memory = RoutingMemory(environment: "a")
        func choice(_ report: BenchmarkReport, key: String = "k") -> EngineChoice? {
            memory.route(state: state, report: report, key: key, features: [0.4], generation: false).choice
        }
        XCTAssertEqual(try choice(measuredReport(nil)), cpu)
        XCTAssertEqual(try choice(measuredReport(5)), cpu)
        XCTAssertEqual(try choice(measuredReport(20)), all)
        XCTAssertEqual(try choice(measuredReport(5), key: "different"), all)
        state.profile.manualLock = all
        XCTAssertEqual(try choice(measuredReport(5)), all)
        state.profile.manualLock = nil
        let restored = try JSONDecoder().decode(ModelPerformance.self, from: JSONEncoder().encode(state))
        XCTAssertTrue(restored.isSuppressed(all, workload: "k", report: try measuredReport(5)))
    }

    func testCarriedForwardRowDoesNotBecomeFreshOnReportRefresh() throws {
        let previous = try report()
        let json = """
        {"results":[],"failures":[],"workload":"embedding","createdAt":100}
        """
        let update = try JSONDecoder().decode(BenchmarkReport.self, from: Data(json.utf8))
        let combined = update.refreshing(previous)
        var state = ModelPerformance()
        state.recordRoutingFailure(all, workload: "k", at: Date(timeIntervalSinceReferenceDate: 10))
        XCTAssertTrue(state.isSuppressed(all, workload: "k", report: combined))
        XCTAssertEqual(state.choice(workload: "k", generation: false, report: combined), cpu)
    }

}
