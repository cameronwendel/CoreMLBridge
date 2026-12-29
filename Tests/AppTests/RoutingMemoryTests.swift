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
}
