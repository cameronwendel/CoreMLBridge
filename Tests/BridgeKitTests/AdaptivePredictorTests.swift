import XCTest
@testable import BridgeKit

final class AdaptivePredictorTests: XCTestCase {
    private let a = EngineChoice(engine: "coreml", policy: .all)
    private let b = EngineChoice(engine: "coreml", policy: .cpuOnly)

    func testContextChoiceAndFailures() throws {
        var predictor = AdaptivePredictor()
        for _ in 0..<12 {
            predictor.record(features: [0], choice: a, milliseconds: 100, succeeded: true)
            predictor.record(features: [1], choice: a, milliseconds: 1000, succeeded: true)
        }
        let near = try XCTUnwrap(predictor.estimate(features: [0], choice: a))
        let far = try XCTUnwrap(predictor.estimate(features: [1], choice: a))
        XCTAssertLessThan(near.milliseconds, far.milliseconds)
        XCTAssertNil(predictor.estimate(features: [0], choice: b))
        XCTAssertNil(predictor.estimate(features: [0, 0], choice: a))
        for _ in 0..<10 { predictor.record(features: [0], choice: a, milliseconds: .nan, succeeded: false) }
        let failed = try XCTUnwrap(predictor.estimate(features: [0], choice: a))
        XCTAssertLessThan(failed.confidence, near.confidence)
        XCTAssertGreaterThan(failed.milliseconds, 0)
    }

    func testInvalidInputsBoundsAndRoundTrip() throws {
        var predictor = AdaptivePredictor()
        for value in [Double.nan, .infinity, -0.1, 1.1] {
            predictor.record(features: [value], choice: a, milliseconds: 5, succeeded: true)
            XCTAssertNil(predictor.estimate(features: [value], choice: a))
        }
        predictor.record(features: [], choice: a, milliseconds: 5, succeeded: true)
        predictor.record(features: [0], choice: a, milliseconds: .infinity, succeeded: true)
        XCTAssertNil(predictor.estimate(features: [0], choice: a))
        for _ in 0..<300 { predictor.record(features: [0], choice: a, milliseconds: 10, succeeded: true) }
        let copy = try JSONDecoder().decode(AdaptivePredictor.self, from: JSONEncoder().encode(predictor))
        let result = try XCTUnwrap(copy.estimate(features: [0], choice: a))
        XCTAssertEqual(result.samples, 256)
        XCTAssertEqual(result.milliseconds, 10, accuracy: 0.0001)
        XCTAssertTrue((0...1).contains(result.confidence))
    }

    func testSingleDimensionChangeReducesConfidence() throws {
        var predictor = AdaptivePredictor()
        let original = Array(repeating: 0.0, count: 32)
        var changed = original
        changed[0] = 1
        for _ in 0..<10 { predictor.record(features: original, choice: a, milliseconds: 100, succeeded: true) }
        let near = try XCTUnwrap(predictor.estimate(features: original, choice: a))
        let far = try XCTUnwrap(predictor.estimate(features: changed, choice: a))
        XCTAssertLessThan(far.confidence, near.confidence * 0.1)
    }

    func testRecentMeasurementsDominate() throws {
        var predictor = AdaptivePredictor()
        for _ in 0..<100 { predictor.record(features: [0.5], choice: a, milliseconds: 100, succeeded: true) }
        for _ in 0..<100 { predictor.record(features: [0.5], choice: a, milliseconds: 200, succeeded: true) }
        XCTAssertGreaterThan(try XCTUnwrap(predictor.estimate(features: [0.5], choice: a)).milliseconds, 175)
    }
}
