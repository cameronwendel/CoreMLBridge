import XCTest
@testable import BridgeKit

final class HardwareEvidenceTests: XCTestCase {
    func testRequestedPolicyIsNotProofOfExecution() throws {
        let row = BenchmarkResult(engine: "coreml", policy: .cpuAndNeuralEngine,
            coldMilliseconds: 1, warmMilliseconds: [0.1], medianMilliseconds: 0.1,
            plan: "Core ML could not provide a compute plan.", quality: "Matches validated reference",
            qualified: true, firstReadyMilliseconds: nil, outputItems: 1, firstVisibleMilliseconds: nil)
        let encoder = JSONEncoder()
        let decoder = JSONDecoder()
        let legacy = try decoder.decode(BenchmarkResult.self, from: encoder.encode(row))
        XCTAssertNil(legacy.hardwareEvidence)
        let data = try encoder.encode(row.recordingEvidence())
        let decoded = try decoder.decode(BenchmarkResult.self, from: data)
        let evidence = try XCTUnwrap(decoded.hardwareEvidence)
        XCTAssertEqual(evidence.policy, row.policy)
        XCTAssertEqual(evidence.level, .requested)
        XCTAssertEqual(evidence.schemaVersion, "0.1")
        let plan = "Preferred operations by device · Neural Engine 10 · GPU 0 · CPU 1"
        XCTAssertEqual(HardwareEvidence(engine: "coreml", policy: .all, plan: plan).level, .planned)
        XCTAssertEqual(HardwareEvidence(engine: "source", policy: .cpuOnly, plan: plan).level, .unverified)
    }
}
