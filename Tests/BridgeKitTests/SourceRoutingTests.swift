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
        import json, os, sys
        if '--daemon' in sys.argv:
            for line in sys.stdin:
                q = json.loads(line)
                rid = q.get('requestId')
                if q.get('op') == 'session_run':
                    task = json.load(open(q['folder'] + '/bridge.json'))['task']
                    r = {'text':'hello', 'elapsedMilliseconds':1, 'plan':'source', 'outputTokens':1, 'pid':os.getpid()}
                    if task == 'classification': r['logits'] = [0.0, 2.0]
                    if task == 'embedding': r['vector'] = [1.0, 0.0] if q.get('text') == 'first' else [0.0, 1.0]
                    with open(q['folder'] + '/daemon-pids.txt', 'a') as fh: fh.write(str(os.getpid()) + '\\n')
                    print(json.dumps({'requestId':rid, 'result':{'status':'ok', 'output':r, 'elapsedMilliseconds':1}}), flush=True)
                elif q.get('op') == 'session_shutdown':
                    print(json.dumps({'requestId':rid, 'result':{'status':'ok', 'unloaded':0}}), flush=True)
                    break
                else:
                    print(json.dumps({'requestId':rid, 'result':{'cancelled':True}}), flush=True)
        else:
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
        let pidText = try String(contentsOf: root.appendingPathComponent("daemon-pids.txt"), encoding: .utf8)
        let pids = pidText.split(separator: "\n").map(String.init)
        XCTAssertEqual(pids.count, 4)
        XCTAssertEqual(Set(pids).count, 1)
        await PersistentWorkerRegistry.shutdownAll()
    }

    func testPersistentSessionClassifiesMissingInterpreterAsUndelivered() async {
        let session = PersistentWorkerSession(
            interpreter: URL(fileURLWithPath: "/definitely/missing/python"),
            script: URL(fileURLWithPath: "/definitely/missing/worker.py"))
        do {
            _ = try await session.run(folder: "/definitely/missing/model", text: "hello",
                                      limit: 1, engine: "source", policy: "cpuOnly")
            XCTFail("Expected an undelivered persistent-worker failure")
        } catch PersistentWorkerFailure.undelivered(_) {
            // Expected: no request was delivered, so the one-shot fallback is safe.
        } catch {
            XCTFail("Expected undelivered, got \(error)")
        }
    }

    func testDeliveredDaemonCrashDoesNotFallBackToOneShot() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try "{}".write(to: root.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        try """
        {"schema":2,"repository":"test","revision":"local","family":"bert","task":"generation",
         "length":8,"format":"source","vocabSize":8,"padID":0,"labels":[],"eosIDs":[],
         "status":"alternative","hasSource":true,"components":[]}
        """.write(to: root.appendingPathComponent("bridge.json"), atomically: true, encoding: .utf8)
        let script = root.appendingPathComponent("worker.py")
        try """
        import json, sys
        if '--daemon' in sys.argv:
            for line in sys.stdin:
                q = json.loads(line)
                if q.get('op') == 'session_run':
                    with open(q['folder'] + '/fallback-marker.txt', 'a') as fh: fh.write('daemon\\n')
                    sys.exit(3)
        else:
            q = json.load(sys.stdin)
            with open(q['folder'] + '/fallback-marker.txt', 'a') as fh: fh.write('oneshot\\n')
            print(json.dumps({'result':{'text':'hello','elapsedMilliseconds':1,'plan':'source','outputTokens':1}}))
        """.write(to: script, atomically: true, encoding: .utf8)
        let worker = Worker(interpreter: URL(fileURLWithPath: "/usr/bin/python3"), script: script)
        do {
            _ = try await TextPipeline().run(
                model: LocalModel(folder: root), text: "hello", policy: .cpuOnly,
                worker: worker, engine: "source")
            XCTFail("Expected BridgeError after delivered daemon crash")
        } catch let error as BridgeError {
            _ = error
        } catch {
            XCTFail("Expected BridgeError, got \(error)")
        }
        let marker = try String(contentsOf: root.appendingPathComponent("fallback-marker.txt"), encoding: .utf8)
        XCTAssertEqual(marker, "daemon\n")
    }

    func testRetiredSessionRejectsNewSubmissions() async {
        let session = PersistentWorkerSession(interpreter: URL(fileURLWithPath: "/missing/python"),
                                              script: URL(fileURLWithPath: "/missing/worker.py"))
        await session.shutdown()
        do {
            _ = try await session.unload(folder: nil)
            XCTFail("Shutdown must prevent restarting a retired session")
        } catch is CancellationError {
        } catch {
            XCTFail("Expected cancellation before process launch, got \(error)")
        }
    }
}
