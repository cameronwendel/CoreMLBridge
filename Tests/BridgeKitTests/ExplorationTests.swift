import XCTest
@testable import BridgeKit

final class ExplorationTests: XCTestCase {
    let incumbent = EngineChoice(engine: "coreml", policy: .cpuOnly)
    let fast = EngineChoice(engine: "coreml", policy: .all)
    let slow = EngineChoice(engine: "coreml", policy: .cpuAndGPU)
    let unknown = EngineChoice(engine: "source", policy: .cpuOnly)

    func testBoundedAndPrioritizesUnknownThenFast() {
        let all = [incumbent, fast, slow, unknown, fast]
        let estimates: [EngineChoice: (milliseconds: Double, confidence: Double, samples: Int)] = [
            fast: (100, 0.9, 20), slow: (1000, 0.9, 20)
        ]
        XCTAssertEqual(Exploration.shortlist(eligible: all, incumbent: incumbent, estimates: estimates, rotation: 1), [incumbent, unknown])
        XCTAssertEqual(Exploration.shortlist(eligible: [incumbent, fast, slow], incumbent: incumbent, estimates: estimates, rotation: 1), [incumbent, fast])
    }

    func testCoverageAndInvalidInputs() {
        let all = [incumbent, fast, slow, unknown]
        let chosen = (0..<3).map { Exploration.shortlist(eligible: all, incumbent: incumbent, estimates: [:], rotation: $0 * 4)[1] }
        XCTAssertEqual(Set(chosen), Set([fast, slow, unknown]))
        XCTAssertEqual(Exploration.shortlist(eligible: [fast], incumbent: incumbent, estimates: [:], rotation: 0), [])
        XCTAssertEqual(Exploration.shortlist(eligible: [incumbent], incumbent: incumbent, estimates: [:], rotation: Int.min), [incumbent])
        let bad: [EngineChoice: (milliseconds: Double, confidence: Double, samples: Int)] = [fast: (.nan, 1, 1), slow: (100, 1, 10)]
        XCTAssertEqual(Exploration.shortlist(eligible: [incumbent, fast, slow], incumbent: incumbent, estimates: bad, rotation: -1), [incumbent, slow])
    }

    func testMalformedEstimatesDoNotOutrankValidOrMissingEstimates() {
        let malformed: [(Double, Double, Int)] = [
            (.nan, 1, 1), (.infinity, 1, 1), (0, 1, 1), (-1, 1, 1),
            (100, .nan, 1), (100, .infinity, 1), (100, -0.1, 1),
            (100, 1.1, 1), (100, 1, 0), (100, 1, -1)
        ]
        for estimate in malformed {
            let estimates: [EngineChoice: (milliseconds: Double, confidence: Double, samples: Int)] = [
                fast: estimate, slow: (100, 1, 10)
            ]
            XCTAssertEqual(Exploration.shortlist(eligible: [incumbent, fast, slow], incumbent: incumbent, estimates: estimates, rotation: 1), [incumbent, slow])
            XCTAssertEqual(Exploration.shortlist(eligible: [incumbent, fast, slow, unknown], incumbent: incumbent, estimates: estimates, rotation: 1), [incumbent, unknown])
            // The scheduled rotation still visits every eligible challenger.
            XCTAssertEqual(Exploration.shortlist(eligible: [incumbent, fast, slow], incumbent: incumbent, estimates: estimates, rotation: 0), [incumbent, fast])
        }
    }
}
