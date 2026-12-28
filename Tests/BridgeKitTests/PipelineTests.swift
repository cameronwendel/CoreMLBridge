import XCTest
@testable import BridgeKit

final class PipelineTests: XCTestCase {
    private let root = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()

    private var worker: Worker {
        Worker(interpreter: root.appendingPathComponent(".venv/bin/python"),
               script: root.appendingPathComponent("Python/worker.py"))
    }

    func testStableProbabilities() throws {
        let scores = try rankedScores(logits: [10_000, 10_001], labels: ["left", "right"])
        XCTAssertEqual(scores[0].label, "right")
        XCTAssertEqual(scores[0].probability, 0.73105858, accuracy: 1e-7)
        XCTAssertEqual(scores[0].probability + scores[1].probability, 1, accuracy: 1e-7)
        XCTAssertThrowsError(try rankedScores(logits: [1], labels: ["x", "y"]))
        XCTAssertThrowsError(try rankedScores(logits: [.nan], labels: ["x"]))
    }

    func testSimilarity() throws {
        XCTAssertEqual(try cosine([1, 1], [-2, -2]), -1, accuracy: 1e-7)
        XCTAssertEqual(try cosine([1, -1], [1, 1]), 0, accuracy: 1e-7)
        XCTAssertThrowsError(try cosine([1, 2], [3]))
        XCTAssertThrowsError(try cosine([0, 0], [1, 2]))
    }

    func testRightPadding() throws {
        let info = ModelDetails(repository: "model", revision: "local", family: "gpt2", task: .generation,
                                length: 4, format: "mlprogram", weightBytes: nil, vocabSize: 10, padID: 9)
        let (ids, mask) = try info.padded([1, 0])
        XCTAssertEqual(ids, [1, 0, 9, 9])
        XCTAssertEqual(mask, [1, 1, 0, 0])
        XCTAssertThrowsError(try info.padded([]))
        XCTAssertThrowsError(try info.padded([10]))
        XCTAssertThrowsError(try info.padded([0, 1, 2, 3, 4]))
    }

    func testWorkerRejectsBadFolder() async throws {
        try XCTSkipUnless(FileManager.default.isExecutableFile(atPath: worker.interpreter.path), "Set up .venv first")
        do {
            _ = try await worker.inspect(ModelSource(source: "/missing snapshot \(UUID())", local: true)) { _ in }
            XCTFail("Expected a missing folder error")
        } catch {
            XCTAssertTrue(error.localizedDescription.contains("missing snapshot"), error.localizedDescription)
        }
    }

    func testCancellingRunningWorkerStopsItsProcess() async throws {
        try XCTSkipUnless(FileManager.default.isExecutableFile(atPath: worker.interpreter.path), "Set up .venv first")
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let script = dir.appendingPathComponent("wait.py")
        let stub = """
        import json, signal, sys, time
        from pathlib import Path
        def stop(*_):
            time.sleep(0.05)  # Simulate cleanup after a partial export.
            Path("cancelled").touch()
            sys.exit(130)
        signal.signal(signal.SIGTERM, stop)
        json.load(sys.stdin)
        print(json.dumps({"progress": "ready"}), flush=True)
        time.sleep(3)
        """
        try stub.write(to: script, atomically: true, encoding: .utf8)
        let probe = Worker(interpreter: worker.interpreter, script: script)
        let task = Task {
            try await probe.inspect(ModelSource(source: "unused")) { message in
                if message == "ready" { withUnsafeCurrentTask { $0?.cancel() } }
            }
        }
        do {
            _ = try await task.value
            XCTFail("Worker ignored cancellation")
        } catch is CancellationError {
            XCTAssertTrue(FileManager.default.fileExists(atPath: dir.appendingPathComponent("cancelled").path))
        }
    }

    /// Point BRIDGE_TEST_SNAPSHOT at a cached sentence-transformers/all-MiniLM-L6-v2.
    func testRealMiniLM() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let snapshot = env["BRIDGE_TEST_SNAPSHOT"] else { throw XCTSkip("Set BRIDGE_TEST_SNAPSHOT for a real export") }
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("Bridge test \(UUID())")
        defer { try? FileManager.default.removeItem(at: tmp) }
        let source = ModelSource(source: snapshot, local: true, length: 128)
        let info = try await worker.inspect(source) { print($0) }
        XCTAssertEqual(info.task, .embedding)
        XCTAssertEqual(info.family, "bert")
        let model = try await worker.convert(source, library: tmp) { print($0) }
        XCTAssertEqual(try LocalModel.library(in: tmp).map(\.id), [model.id])
        let sample = "Good morning."
        let native = try XCTUnwrap(WordPiece(url: model.tokenizer))
        for text in [sample, "Héllo-world ⛄️\t中文, [MASK] café", "Try[CLS]GPU[SEP] [MASK] [UNK][PAD]B",
                     "áß\u{200B}ing! ZÉRO\u{0000}controls", "a" + String(repeating: "b", count: 100)] {
            let ids = try await worker.encode(text, model: model)
            XCTAssertEqual(native.encode(text), ids)
        }
        let engine = TextPipeline()
        let noPython = Worker(interpreter: tmp, script: tmp)
        do {
            let strict = try await engine.run(model: model, text: sample, policy: .requireANEPlan, worker: noPython)
            XCTAssertEqual(strict.policy, .requireANEPlan)
            XCTAssertNil(strict.fallback)
            print("Strict ANE plan accepted", strict.plan)
        } catch let error as ComputeFailure {
            print("Strict ANE load or prediction failed without retry", error.localizedDescription)
        } catch let error as BridgeError {
            XCTAssertTrue(error.message.contains("Neural Engine") || error.message.contains("ANE plan"))
            print("Strict ANE plan rejected", error.message)
        }
        for policy in [ComputePolicy.cpuOnly, .cpuAndNeuralEngine] {
            let report = try await engine.run(model: model, text: sample,
                                              comparison: "What did neural networks do before attention?",
                                              policy: policy, worker: noPython)
            print(policy.rawValue, report.plan, report.fallback ?? "No fallback", report.elapsedMilliseconds, "ms")
            guard case .embedding(let vector, let similarity) = report.output else { return XCTFail() }
            XCTAssertEqual(vector.count, 384)
            XCTAssertEqual(vector.map { $0 * $0 }.reduce(0, +), 1, accuracy: 0.005)
            // Cosine from the source PyTorch checkpoint, with masked mean pooling.
            XCTAssertEqual(try XCTUnwrap(similarity), 0.044976, accuracy: 0.005)
            XCTAssertEqual(report.inputTokens, 15)
            XCTAssertEqual(report.predictions, 2)
            if let fallback = report.fallback {
                XCTAssertNotEqual(policy, .cpuOnly)
                XCTAssertEqual(report.policy, .cpuOnly)
                XCTAssertFalse(fallback.isEmpty)
            } else {
                XCTAssertEqual(report.policy, policy)
            }
        }
    }
}
