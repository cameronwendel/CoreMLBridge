import CoreML
import XCTest
@testable import BridgeKit

final class InferenceTests: XCTestCase {
    func testCacheFiniteValidationHandlesContiguousAndPaddedArrays() throws {
        let contiguous = try MLMultiArray(shape: [2, 2], dataType: .float32)
        for index in 0..<4 { contiguous[index] = NSNumber(value: index) }
        XCTAssertTrue(cacheValuesAreFinite(contiguous))
        contiguous[3] = NSNumber(value: Float.infinity)
        XCTAssertFalse(cacheValuesAreFinite(contiguous))

        let storage = UnsafeMutablePointer<Float>.allocate(capacity: 6)
        storage.initialize(from: [1, 2, .nan, 3, 4, .nan], count: 6)
        let padded = try MLMultiArray(dataPointer: storage, shape: [2, 2], dataType: .float32,
                                      strides: [3, 1], deallocator: { $0.deallocate() })
        XCTAssertTrue(cacheValuesAreFinite(padded), "Padding is not a logical cache value")
        storage[4] = .nan
        XCTAssertFalse(cacheValuesAreFinite(padded))
    }

    func testRealCacheMatchesBaselineAndResets() async throws {
        try await verifyCache(engine: InferenceEngine())
    }

    func testIsolatedCacheMatchesBaselineAndResets() async throws {
        try await verifyCache(engine: InferenceEngine(isolating: .cpuOnly))
    }

    private func verifyCache(engine cachedEngine: InferenceEngine) async throws {
        guard let path = ProcessInfo.processInfo.environment["BRIDGE_TEST_GPT_DIR"] else {
            throw XCTSkip("Set BRIDGE_TEST_GPT_DIR to a validated local GPT import")
        }
        let folder = URL(fileURLWithPath: path, isDirectory: true)
        let baseline = InferenceEngine()
        // Returning to the first sequence checks that session state does not leak.
        for sequence: [Int32] in [[464, 3139, 286], [40, 1842], [464, 3139, 286]] {
            let decoder = try await cachedEngine.beginGeneration(
                package: folder.appending(path: "StatefulDecoder.mlpackage"), policy: .cpuOnly, context: 16)
            for end in 1...sequence.count {
                let cached = try await decoder.append(sequence[end - 1])
                let ids = Array(sequence.prefix(end)) + Array(repeating: 0, count: 16 - end)
                let mask = Array(repeating: Int32(1), count: end) + Array(repeating: Int32(0), count: 16 - end)
                let direct = try await baseline.predict(package: folder.appending(path: "Model.mlpackage"),
                                                        inputIDs: ids, attentionMask: mask, output: "logits", policy: .cpuOnly)
                XCTAssertEqual(cached.values.indices.max(by: { cached.values[$0] < cached.values[$1] }),
                               direct.values.indices.max(by: { direct.values[$0] < direct.values[$1] }))
            }
        }
    }

    func testStrictANEPlan() {
        let strict = ComputePolicy.requireANEPlan
        XCTAssertEqual(strict.computeUnits, .cpuAndNeuralEngine)
        XCTAssertFalse(strict.permitsCPURetry)
        XCTAssertThrowsError(try strict.checkPlan(neuralOperations: nil))
        XCTAssertThrowsError(try strict.checkPlan(neuralOperations: 0))
        XCTAssertNoThrow(try strict.checkPlan(neuralOperations: 1))
        XCTAssertTrue(ComputePolicy.cpuAndNeuralEngine.permitsCPURetry)
    }

    func testPolicyMapping() {
        XCTAssertEqual(ComputePolicy.cpuAndNeuralEngine.computeUnits, .cpuAndNeuralEngine)
        XCTAssertEqual(ComputePolicy.all.computeUnits, .all)
        XCTAssertEqual(ComputePolicy.cpuOnly.computeUnits, .cpuOnly)
        XCTAssertEqual(ComputePolicy.cpuAndGPU.computeUnits, .cpuAndGPU)
    }

    func testIsolatedInputsAndInvalidOutput() async throws {
        let package = try makeFixture().package
        let engine = InferenceEngine(isolating: .cpuOnly)
        for ids: [Int32] in [[4,3,2,1], [10,9,8,7]] {
            let result = try await engine.predict(package: package, inputIDs: ids, attentionMask: [1,1,0,0],
                                                  output: "logits", policy: .cpuOnly)
            XCTAssertEqual(result.values, [Float(ids[0]), Float(ids[1]), 0, 0])
            XCTAssertFalse(result.plan.isEmpty)
        }
        do {
            _ = try await engine.predict(package: package, inputIDs: [1,2,3,4], attentionMask: [1,1,0,0],
                                         output: "embedding", policy: .cpuOnly)
            XCTFail("Missing output was accepted")
        } catch is BridgeError { }
    }

    func testIsolatedWorkerCannotQualifyWithoutPrediction() async throws {
        let package = try makeFixture().package
        for helper in ["/usr/bin/true", "/usr/bin/false", "/missing/worker"] {
            let engine = InferenceEngine(isolating: .all, helper: URL(fileURLWithPath: helper))
            do {
                _ = try await engine.predict(package: package, inputIDs: [1,2,3,4], attentionMask: [1,1,0,0],
                                             output: "logits", policy: .all)
                XCTFail("Accepted an exit without a prediction")
            } catch is ComputeFailure { }
            let recovery = try await engine.predict(package: package, inputIDs: [1,2,3,4], attentionMask: [1,1,0,0],
                                                    output: "logits", policy: .cpuOnly)
            XCTAssertEqual(recovery.values, [1,2,0,0])
        }
    }

    func testCancellationStopsUnresponsiveWorker() async throws {
        let package = try makeFixture().package
        let helper = package.deletingLastPathComponent().appendingPathComponent("blocked")
        try "#!/bin/sh\nexec /bin/sleep 60\n".write(to: helper, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: helper.path)
        let engine = InferenceEngine(isolating: .all, helper: helper)
        let task = Task {
            try await engine.predict(package: package, inputIDs: [1,2,3,4], attentionMask: [1,1,0,0],
                                     output: "logits", policy: .all)
        }
        try await Task.sleep(for: .milliseconds(300))
        task.cancel()
        do {
            _ = try await task.value
            XCTFail("Accepted a cancelled request")
        } catch is CancellationError { }
    }

    func testNativeInferenceAndPackageReplacement() async throws {
        let fixture = try makeFixture()
        let engine = InferenceEngine()
        func run(_ policy: ComputePolicy, ids: [Int32] = [4, 3, 2, 1]) async throws -> Prediction {
            try await engine.predict(package: fixture.package, inputIDs: ids, attentionMask: [1, 1, 0, 0],
                                     output: "logits", policy: policy)
        }

        let result = try await run(.cpuAndNeuralEngine)
        XCTAssertEqual(result.values, [4, 3, 0, 0])
        XCTAssertGreaterThanOrEqual(result.elapsedMilliseconds, 0)
        XCTAssertFalse(result.plan.isEmpty)

        let second = try await run(.cpuAndNeuralEngine, ids: [7, 8, 9, 10])
        XCTAssertEqual(second.values, [7, 8, 0, 0])
        let cpu = try await run(.cpuOnly)
        XCTAssertEqual(cpu.values, result.values)

        // Change a nested file without replacing the package or changing the file size.
        try add.write(to: fixture.model)
        let updated = try await run(.cpuOnly)
        XCTAssertEqual(updated.values, [5, 4, 2, 1])
    }

    func testRejectsMalformedInputs() async throws {
        let fixture = try makeFixture()
        let engine = InferenceEngine()
        for (ids, mask, output, expected) in [
            ([], [], "logits", "nonnegative token IDs"),
            ([1, -2], [1, 1], "logits", "nonnegative token IDs"),
            ([1], [1, 1], "logits", "same nonzero length"),
            ([1, 2], [0, 0], "logits", "active token"),
            ([1, 2], [1, 2], "logits", "zeros and ones"),
            ([1, 2], [1, 1], "surprise", "logits or embedding"),
            ([1, 2], [1, 1], "logits", "shape [1, 2]"),
            ([1, 2, 3, 4], [1, 1, 1, 1], "embedding", "no array output named embedding")
        ] {
            do {
                _ = try await engine.predict(package: fixture.package, inputIDs: ids.map(Int32.init),
                                             attentionMask: mask.map(Int32.init), output: output, policy: .cpuOnly)
                XCTFail("Expected a validation error containing \(expected)")
            } catch {
                XCTAssertFalse(error is ComputeFailure, "Invalid inputs must not trigger a CPU retry")
                XCTAssertTrue(error.localizedDescription.contains(expected), error.localizedDescription)
            }
        }
    }

    private let wordPiece = """
    {
      "version":"1.0",
      "added_tokens":[{"id":3,"content":"[MASK]","single_word":false,"lstrip":false,
                       "rstrip":false,"normalized":false,"special":true}],
      "normalizer":{"type":"BertNormalizer","clean_text":true,"handle_chinese_chars":true,
                    "strip_accents":null,"lowercase":true},
      "pre_tokenizer":{"type":"BertPreTokenizer"},
      "post_processor":{"type":"TemplateProcessing",
        "single":[{"SpecialToken":{"id":"[CLS]","type_id":0}},{"Sequence":{"id":"A","type_id":0}},
                  {"SpecialToken":{"id":"[SEP]","type_id":0}}],
        "special_tokens":{"[CLS]":{"id":"[CLS]","ids":[1],"tokens":["[CLS]"]},
                          "[SEP]":{"id":"[SEP]","ids":[2],"tokens":["[SEP]"]}}},
      "model":{"type":"WordPiece","unk_token":"[UNK]","continuing_subword_prefix":"##",
               "max_input_chars_per_word":100,
               "vocab":{"[UNK]":0,"[CLS]":1,"[SEP]":2,"[MASK]":3,"cafe":4,"##s":5,"中":6,"!":7}}
    }
    """

    func testWordPieceNormalizationAndUnknownSuffix() throws {
        let tokenizer = try XCTUnwrap(WordPiece(data: Data(wordPiece.utf8)))
        XCTAssertEqual(tokenizer.encode("CAFÉS[MASK]中cafe\u{0301}!"), [1, 4, 5, 3, 6, 4, 7, 2])
        XCTAssertEqual(tokenizer.encode("cafesx"), [1, 0, 2])
        XCTAssertEqual(tokenizer.encode("cafe" + String(repeating: "s", count: 97)), [1, 0, 2])
        let cased = wordPiece.replacingOccurrences(of: "\"lowercase\":true", with: "\"lowercase\":false")
        XCTAssertNil(WordPiece(data: Data(cased.utf8)))
    }

    func testClassificationUsesNativeTokenizerAndReloadsChangedVocabulary() async throws {
        let dir = try makeFixture().package.deletingLastPathComponent()
        let manifest = """
        {"schema":1,"repository":"test","revision":"local","family":"distilbert","task":"classification",
         "length":4,"format":"mlprogram","vocabSize":8,"padID":0,"labels":["a","b","c","d"],"eosIDs":[]}
        """
        try manifest.write(to: dir.appendingPathComponent("bridge.json"), atomically: true, encoding: .utf8)
        let pipeline = TextPipeline()
        let noPython = Worker(interpreter: dir, script: dir)
        for (token, expected) in [("cafe", "b"), ("cake", "c")] {
            let json = wordPiece.replacingOccurrences(of: "cafe", with: token)
            try json.write(to: dir.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
            let result = try await pipeline.run(model: LocalModel(folder: dir), text: "Café",
                                                policy: .cpuOnly, worker: noPython)
            guard case .classification(let scores) = result.output else { return XCTFail() }
            XCTAssertEqual(scores.first?.label, expected)
            XCTAssertEqual(result.inputTokens, 3)
            XCTAssertEqual(result.predictions, 1)
        }
    }

    func testGreedyGenerationStopsAtTokenLimitContextOrEOS() async throws {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let worker = Worker(interpreter: root.appendingPathComponent(".venv/bin/python"),
                            script: root.appendingPathComponent("Python/worker.py"))
        try XCTSkipUnless(FileManager.default.isExecutableFile(atPath: worker.interpreter.path), "Set up .venv first")
        let dir = try makeFixture().package.deletingLastPathComponent()
        // The fixture masks its IDs, so "two three" has logits [2, 3, 0, 0].
        // The greedy token at index 1 remains the winner on the following step.
        let tokenizer = """
        {"version":"1.0","pre_tokenizer":{"type":"Whitespace"},"model":{"type":"WordLevel",
         "vocab":{"[UNK]":0,"one":1,"two":2,"three":3},"unk_token":"[UNK]"}}
        """
        try tokenizer.write(to: dir.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        let pipeline = TextPipeline()
        for (limit, eos, text, reason, steps) in [(1, 0, "one", "Token limit", 1),
                                                  (8, 0, "one one", "Context full", 2),
                                                  (8, 1, "", "End token", 1)] {
            let manifest = """
            {"schema":1,"repository":"test","revision":"local","family":"gpt2","task":"generation",
             "length":4,"format":"mlprogram","vocabSize":4,"padID":0,"labels":[],"eosIDs":[\(eos)]}
            """
            try manifest.write(to: dir.appendingPathComponent("bridge.json"), atomically: true, encoding: .utf8)
            let result = try await pipeline.run(model: LocalModel(folder: dir), text: "two three", limit: limit,
                                                policy: .cpuOnly, worker: worker)
            guard case .generation(let completion, let count, let stop) = result.output else { return XCTFail() }
            XCTAssertEqual(completion, text)
            XCTAssertEqual(stop, reason)
            XCTAssertEqual(count, text.split(separator: " ").count)
            XCTAssertEqual(result.predictions, steps)
        }
    }

    // Original 131-byte Core ML v4 protobuf fixtures. A single layer multiplies or adds
    // input_ids and attention_mask (Int32 [1, 4]) to produce logits (Float32 [1, 4]).
    // No Python environment, weights, or network access required for native tests.
    private let multiply = Data(base64Encoded:
        "CAQSTQoXCglpbnB1dF9pZHMaCioICgIBBBCggAgKHAoOYXR0ZW50aW9uX21hc2saCioICgIBBBCggAhSFAoGbG9naXRzGgoqCAoCAQQQoIAEoh8vCisKA211bBIJaW5wdXRfaWRzEg5hdHRlbnRpb25fbWFzaxoGbG9naXRzug4AKAE=")!
    private let add = Data(base64Encoded:
        "CAQSTQoXCglpbnB1dF9pZHMaCioICgIBBBCggAgKHAoOYXR0ZW50aW9uX21hc2saCioICgIBBBCggAhSFAoGbG9naXRzGgoqCAoCAQQQoIAEoh8vCisKA2FkZBIJaW5wdXRfaWRzEg5hdHRlbnRpb25fbWFzaxoGbG9naXRzsg4AKAE=")!

    private func makeFixture() throws -> (package: URL, model: URL) {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("Sample \(UUID())")
        let package = root.appendingPathComponent("Model.mlpackage")
        let model = package.appendingPathComponent("Data/com.apple.CoreML/model.mlmodel")
        try FileManager.default.createDirectory(at: model.deletingLastPathComponent(), withIntermediateDirectories: true)
        addTeardownBlock { try FileManager.default.removeItem(at: root) }
        try multiply.write(to: model)
        let id = UUID().uuidString
        let manifest = """
        {
            "fileFormatVersion": "1.0.0",
            "itemInfoEntries": {
                "\(id)": {
                    "author": "com.apple.CoreML",
                    "description": "CoreML Model Specification",
                    "name": "model.mlmodel",
                    "path": "com.apple.CoreML/model.mlmodel"
                }
            },
            "rootModelIdentifier": "\(id)"
        }
        """
        try manifest.write(to: package.appendingPathComponent("Manifest.json"), atomically: true, encoding: .utf8)
        return (package, model)
    }
}
