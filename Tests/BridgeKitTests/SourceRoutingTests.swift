import Foundation
import XCTest
@testable import BridgeKit

final class SourceRoutingTests: XCTestCase {
    func testSourceReturnsTypedTextOutputs() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try "{}".write(to: root.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        let script = root.appendingPathComponent("worker.py")
        let python = """
        import json, sys
        q = json.load(sys.stdin)
        task = json.load(open(q['folder'] + '/bridge.json'))['task']
        r = {'text':'hello', 'elapsedMilliseconds':1, 'plan':'source', 'outputTokens':1}
        if task == 'classification': r['logits'] = [0.0, 2.0]
        if task == 'embedding': r['vector'] = [1.0, 0.0] if q['text'] == 'first' else [0.0, 1.0]
        print(json.dumps({'result':r}))
        """
        try python.write(to: script, atomically: true, encoding: .utf8)
        let worker = Worker(interpreter: URL(fileURLWithPath: "/usr/bin/python3"), script: script)
        let pipeline = TextPipeline()
        for task in ["classification", "embedding", "generation"] {
            let manifest = """
            {"schema":2,"repository":"test","revision":"local","family":"bert","task":"\(task)",
             "length":8,"format":"source","vocabSize":8,"padID":0,"labels":["a","b"],"eosIDs":[],
             "status":"alternative","hasSource":true,"components":[]}
            """
            try manifest.write(to: root.appendingPathComponent("bridge.json"), atomically: true, encoding: .utf8)
            let result = try await pipeline.run(model: LocalModel(folder: root), text: "first", comparison: "second",
                                                policy: .cpuOnly, worker: worker, engine: "source")
            switch result.output {
            case .classification(let scores): XCTAssertEqual(scores.first?.label, "b")
            case .embedding(let vector, let similarity):
                XCTAssertEqual(vector, [1, 0]); XCTAssertEqual(try XCTUnwrap(similarity), 0, accuracy: 1e-8)
            case .generation(let text, _, _): XCTAssertEqual(text, "hello")
            }
        }
    }
}
