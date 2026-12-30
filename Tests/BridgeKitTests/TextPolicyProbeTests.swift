import Foundation
import XCTest
@testable import BridgeKit

final class TextPolicyProbeTests: XCTestCase {
    private let compiled = URL(fileURLWithPath: "/missing/probe.mlmodelc")

    func testNonzeroStatusNeverQualifies() async throws {
        do {
            try await TextPolicyProbe.launch(URL(fileURLWithPath: "/usr/bin/false"), compiled: compiled, length: 8)
            XCTFail("An unsuccessful safety probe was accepted")
        } catch let failure as ComputeFailure {
            XCTAssertTrue(failure.message.contains("status 1"))
        }
    }

    func testMissingHelperFailsClosed() async throws {
        do {
            try await TextPolicyProbe.launch(compiled, compiled: compiled, length: 8)
            XCTFail("Missing safety probe was accepted")
        } catch let failure as ComputeFailure {
            XCTAssertTrue(failure.message.contains("Cannot start"))
        }
    }

    func testSuccessAndCancellation() async throws {
        let executable = URL(fileURLWithPath: "/usr/bin/true")
        try await TextPolicyProbe.launch(executable, compiled: compiled, length: 8)
        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            try await TextPolicyProbe.launch(executable, compiled: compiled, length: 8)
        }
        do {
            try await task.value
            XCTFail("A cancelled request launched a probe")
        } catch is CancellationError { }
    }
}
