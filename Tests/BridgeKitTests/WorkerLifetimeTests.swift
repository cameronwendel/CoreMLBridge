import Darwin
import Foundation
import XCTest
@testable import BridgeKit

final class WorkerLifetimeTests: XCTestCase {
    private func fixture(_ source: String) throws -> (URL, URL) {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let script = root.appendingPathComponent("worker.py")
        try source.write(to: script, atomically: true, encoding: .utf8)
        return (root, script)
    }

    func testPersistentTimeoutStopsDaemonWithoutRetryAndAllowsFreshSession() async throws {
        let (root, script) = try fixture("""
        import json, os, sys, time
        request = json.loads(sys.stdin.readline())
        if not os.path.exists('received'):
            open('received', 'w').write(request['requestId'])
            time.sleep(30)
        else:
            print(json.dumps({'requestId': request['requestId'], 'result': {'unloaded': 7}}), flush=True)
            time.sleep(30)
        """)
        defer { try? FileManager.default.removeItem(at: root) }
        let session = PersistentWorkerSession(interpreter: URL(fileURLWithPath: "/usr/bin/python3"), script: script,
                                              requestTimeoutNanoseconds: 500_000_000)
        let start = Date()
        do {
            _ = try await session.unload(folder: nil)
            XCTFail("Expected an indeterminate transport timeout")
        } catch PersistentWorkerFailure.transport(let message) {
            XCTAssertTrue(message.contains("timed out"))
        } catch { XCTFail("Unexpected error: \(error)") }
        XCTAssertTrue(FileManager.default.fileExists(atPath: root.appendingPathComponent("received").path))
        XCTAssertLessThan(Date().timeIntervalSince(start), 4)
        let value = try await session.unload(folder: nil)
        XCTAssertEqual(value, 7)
        await session.shutdown()
    }

    func testShutdownCancelsPendingPersistentRequest() async throws {
        let (root, script) = try fixture("""
        import sys, time
        sys.stdin.readline()
        open('ready', 'w').close()
        time.sleep(30)
        """)
        defer { try? FileManager.default.removeItem(at: root) }
        let session = PersistentWorkerSession(interpreter: URL(fileURLWithPath: "/usr/bin/python3"), script: script,
                                              requestTimeoutNanoseconds: 5_000_000_000)
        let pending = Task { try await session.unload(folder: nil) }
        let deadline = Date().addingTimeInterval(3)
        while !FileManager.default.fileExists(atPath: root.appendingPathComponent("ready").path), Date() < deadline {
            try await Task.sleep(nanoseconds: 20_000_000)
        }
        XCTAssertTrue(FileManager.default.fileExists(atPath: root.appendingPathComponent("ready").path))
        await session.shutdown()
        do { _ = try await pending.value; XCTFail("Expected cancellation") }
        catch is CancellationError { } catch { XCTFail("Unexpected error: \(error)") }
    }

    func testOneShotDoesNotWaitForInheritedStdoutAfterWorkerExit() async throws {
        let (root, script) = try fixture("""
        import json, os, sys, time
        json.load(sys.stdin)
        pid = os.fork()
        if pid == 0:
            time.sleep(10)
            os._exit(0)
        open('child.pid', 'w').write(str(pid))
        print(json.dumps({'error': 'expected error'}), flush=True)
        """)
        defer {
            if let text = try? String(contentsOf: root.appendingPathComponent("child.pid"), encoding: .utf8),
               let pid = Int32(text) { kill(pid, SIGKILL) }
            try? FileManager.default.removeItem(at: root)
        }
        let worker = Worker(interpreter: URL(fileURLWithPath: "/usr/bin/python3"), script: script)
        let start = Date()
        do {
            _ = try await worker.inspect(ModelSource(source: "fixture"), progress: { _ in })
            XCTFail("Expected the worker error")
        } catch is BridgeError { } catch { XCTFail("Unexpected error: \(error)") }
        XCTAssertLessThan(Date().timeIntervalSince(start), 4)
    }

    func testNoisyDescendantDoesNotPreventResultDrain() async throws {
        let (root, script) = try fixture("""
        import json, os, sys, time
        json.load(sys.stdin)
        print(json.dumps({'error': 'result before exit'}), flush=True)
        if os.fork() == 0:
            until = time.monotonic() + 5
            try:
                while time.monotonic() < until:
                    os.write(1, b'noise\\n' * 512)
            except BrokenPipeError:
                pass
            os._exit(0)
        """)
        defer { try? FileManager.default.removeItem(at: root) }
        let worker = Worker(interpreter: URL(fileURLWithPath: "/usr/bin/python3"), script: script)
        let start = Date()
        do {
            _ = try await worker.inspect(ModelSource(source: "fixture"), progress: { _ in })
            XCTFail("Expected the worker error")
        } catch let error as BridgeError {
            XCTAssertTrue(error.localizedDescription.contains("result before exit"))
        } catch { XCTFail("Unexpected error: \(error)") }
        XCTAssertLessThan(Date().timeIntervalSince(start), 4)
    }

    func testPersistentBlockedWriteDoesNotBlockCancellation() async throws {
        let (root, script) = try fixture("""
        import sys, time
        sys.stdin.readline()
        open('ready', 'w').close()
        time.sleep(10)
        """)
        defer { try? FileManager.default.removeItem(at: root) }
        let session = PersistentWorkerSession(interpreter: URL(fileURLWithPath: "/usr/bin/python3"), script: script)
        let first = Task { try await session.unload(folder: nil) }
        let deadline = Date().addingTimeInterval(5)
        while !FileManager.default.fileExists(atPath: root.appendingPathComponent("ready").path), Date() < deadline {
            try await Task.sleep(nanoseconds: 20_000_000)
        }
        XCTAssertTrue(FileManager.default.fileExists(atPath: root.appendingPathComponent("ready").path))
        let blocked = Task {
            try await session.run(folder: "/unused", text: String(repeating: "x", count: 2_000_000),
                                  limit: 1, engine: "source", policy: "cpuOnly")
        }
        try await Task.sleep(nanoseconds: 200_000_000)
        let start = Date()
        blocked.cancel()
        do {
            _ = try await blocked.value
            XCTFail("Expected cancellation")
        } catch is CancellationError { } catch { XCTFail("Unexpected error: \(error)") }
        XCTAssertLessThan(Date().timeIntervalSince(start), 4)
        _ = try? await first.value
        await session.shutdown()
    }

    func testCancellationInterruptsBlockedInputAndEscalatesTermination() async throws {
        let (root, script) = try fixture("""
        import signal, time
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        open('ready', 'w').close()
        time.sleep(30)
        """)
        defer { try? FileManager.default.removeItem(at: root) }
        let worker = Worker(interpreter: URL(fileURLWithPath: "/usr/bin/python3"), script: script)
        let task = Task {
            try await worker.inspect(ModelSource(source: String(repeating: "x", count: 2_000_000)), progress: { _ in })
        }
        let deadline = Date().addingTimeInterval(5)
        while !FileManager.default.fileExists(atPath: root.appendingPathComponent("ready").path), Date() < deadline {
            try await Task.sleep(nanoseconds: 20_000_000)
        }
        XCTAssertTrue(FileManager.default.fileExists(atPath: root.appendingPathComponent("ready").path))
        let start = Date()
        task.cancel()
        do {
            _ = try await task.value
            XCTFail("Expected cancellation")
        } catch is CancellationError { } catch { XCTFail("Unexpected error: \(error)") }
        XCTAssertLessThan(Date().timeIntervalSince(start), 4)
    }

    func testDaemonExitDoesNotWaitForInheritedStdout() async throws {
        let (root, script) = try fixture("""
        import os, sys, time
        sys.stdin.readline()
        pid = os.fork()
        if pid == 0:
            time.sleep(10)
            os._exit(0)
        open('child.pid', 'w').write(str(pid))
        """)
        defer {
            if let text = try? String(contentsOf: root.appendingPathComponent("child.pid"), encoding: .utf8),
               let pid = Int32(text) { kill(pid, SIGKILL) }
            try? FileManager.default.removeItem(at: root)
        }
        let session = PersistentWorkerSession(interpreter: URL(fileURLWithPath: "/usr/bin/python3"), script: script)
        let start = Date()
        do {
            _ = try await session.unload(folder: nil)
            XCTFail("Expected transport failure")
        } catch PersistentWorkerFailure.transport(_) { } catch { XCTFail("Unexpected error: \(error)") }
        XCTAssertLessThan(Date().timeIntervalSince(start), 4)
        await session.shutdown()
    }
}
