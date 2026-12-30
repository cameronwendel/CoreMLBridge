import XCTest
@testable import BridgeKit

final class BenchmarkProfileTests: XCTestCase {
    func testFirstFullBackgroundPassComparesSourceAfterCPUAndRotatesLater() {
        let cpu = EngineChoice(engine: "coreml", policy: .cpuOnly)
        let gpu = EngineChoice(engine: "coreml", policy: .cpuAndGPU)
        let ane = EngineChoice(engine: "coreml", policy: .cpuAndNeuralEngine)
        let extra = EngineChoice(engine: "coreml-kv", policy: .all)
        let source = EngineChoice(engine: "source", policy: .cpuOnly)
        let all = [cpu, gpu, ane, extra, source]
        func order(_ rotation: Int, shortlist: [EngineChoice]? = nil) -> [EngineChoice] {
            BenchmarkRunner.backgroundCandidates(all.map { ($0.engine, $0.policy) },
                                                 shortlist: shortlist, rotation: rotation)
                .map { EngineChoice(engine: $0.0, policy: $0.1) }
        }
        XCTAssertEqual(order(0), [cpu, source, gpu, ane, extra])
        XCTAssertEqual(order(1), [cpu, ane, extra, source, gpu])
        XCTAssertEqual(order(2), [cpu, extra, source, gpu, ane])
        XCTAssertEqual(order(0, shortlist: [gpu, extra]), [cpu, gpu, extra])
        XCTAssertEqual(order(0, shortlist: [source, gpu]), [cpu, gpu, source])
        XCTAssertEqual(Set(order(Int.min)), Set(all))

        let withoutSource = all.dropLast().map { ($0.engine, $0.policy) }
        XCTAssertEqual(BenchmarkRunner.backgroundCandidates(withoutSource, shortlist: nil, rotation: 0)
            .map { EngineChoice(engine: $0.0, policy: $0.1) }, Array(all.dropLast()))
    }

    func testMissingReferenceCannotEstablishMismatch() {
        for validated in [false, true] {
            let result = BenchmarkResult.assessment(repeats: 3, required: 3, consistent: true,
                                                    referenceValidated: validated, matches: false)
            XCTAssertEqual(result, validated ? "Differs from reference" : "Provisional: reference not validated against source")
        }
    }

    func testExpiredComparisonNeverRanksLateOutput() async throws {
        let start = ContinuousClock.now
        do {
            _ = try await OperationDeadline.before(start.advanced(by: .milliseconds(25))) {
                // Simulate an operation which cannot release immediately.
                await withCheckedContinuation { continuation in
                    DispatchQueue.global().asyncAfter(deadline: .now() + 1) {
                        continuation.resume(returning: 17)
                    }
                }
            }
            XCTFail("Accepted a late sample")
        } catch let error as BridgeError {
            XCTAssertTrue(error.message.contains("timed out"))
        }
        XCTAssertLessThan(start.duration(to: .now), .milliseconds(800))
    }

    func testBalancedRespectsVisibleStartAndLock() {
        let slow = EngineChoice(engine: "coreml", policy: .all)
        let quick = EngineChoice(engine: "coreml", policy: .cpuOnly)
        let samples = [
            PerformanceObservation(choice: slow, workload: "chat", completionMilliseconds: 6000,
                                   firstVisibleMilliseconds: 1250, qualified: true),
            PerformanceObservation(choice: quick, workload: "chat", completionMilliseconds: 10000,
                                   firstVisibleMilliseconds: 250, qualified: true)
        ]
        let profile = PerformanceProfile(observations: samples)
        XCTAssertEqual(PerformanceSelection.recommend(profile: profile, workload: "chat"), quick)
        XCTAssertEqual(PerformanceSelection.recommend(profile: profile, workload: "chat", goal: .fastestCompletion), slow)
        XCTAssertEqual(PerformanceSelection.recommend(profile: PerformanceProfile(observations: samples, manualLock: slow), workload: "chat"), slow)
    }

    func testMissingVisibleTimingAndUnqualifiedDataDoNotWin() {
        let choice = EngineChoice(engine: "coreml", policy: .all)
        let missing = PerformanceObservation(choice: choice, workload: "chat", completionMilliseconds: 10, qualified: true)
        let bad = PerformanceObservation(choice: choice, workload: "other", completionMilliseconds: 10, firstVisibleMilliseconds: 5, qualified: false)
        let profile = PerformanceProfile(observations: [missing, bad])
        XCTAssertNil(PerformanceSelection.recommend(profile: profile, workload: "chat"))
        XCTAssertNil(PerformanceSelection.recommend(profile: profile, workload: "other", goal: .fastestCompletion))
    }
}
