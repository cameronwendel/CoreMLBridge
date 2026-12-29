import XCTest
import BridgeKit
@testable import CoreMLBridge

final class WorkspaceTests: XCTestCase {
    @MainActor
    private func makeWorkspace() throws -> Workspace {
        let project = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let directory = FileManager.default.temporaryDirectory.appending(path: "Test Library \(UUID())")
        let suite = "CoreMLBridgeTests.\(UUID())"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        var script = project.appending(path: "Python/worker.py")
        let python = project.appending(path: ".venv/bin/python")
        if let path = ProcessInfo.processInfo.environment["BRIDGE_TEST_APP"] {
            let packaged = Locations.resolve(try XCTUnwrap(Bundle(path: path)))
            XCTAssertEqual(packaged.python.standardizedFileURL, python.standardizedFileURL)
            XCTAssertEqual(packaged.models.standardizedFileURL.path, project.appending(path: "Models").path)
            XCTAssertTrue(packaged.script.path.hasSuffix(".app/Contents/Resources/Python/worker.py"))
            script = packaged.script
        }
        let paths = Locations(script: script, python: python, models: directory)
        addTeardownBlock {
            UserDefaults.standard.removePersistentDomain(forName: suite)
            try? FileManager.default.removeItem(at: directory)
        }
        return Workspace(locations: paths, defaults: defaults)
    }

    @MainActor
    func testFailedInspectionAndCancellation() async throws {
        let workspace = try makeWorkspace()
        XCTAssertEqual(workspace.policy, .requireANEPlan)
        XCTAssertEqual(workspace.selection, .convert)
        workspace.useFolder(workspace.library)
        workspace.inspect()
        XCTAssertTrue(workspace.busy)
        workspace.cancel()
        await workspace.work?.value
        XCTAssertFalse(workspace.busy)
        XCTAssertNil(workspace.preview)
        XCTAssertNil(workspace.error)
        workspace.inspect()
        await workspace.work?.value
        XCTAssertNotNil(workspace.error)
        workspace.source.source = "different"
        XCTAssertNil(workspace.error)
    }

    private struct Example: Decodable {
        let family: String
        let prompt: String
        let label: String?
        let score: Double?
        let completion: String?
    }

    @MainActor
    func testConversionAndInferenceThroughApp() async throws {
        guard let path = ProcessInfo.processInfo.environment["BRIDGE_TEST_FIXTURES"] else {
            throw XCTSkip("Use scripts/test.sh with PyTorch installed to generate test models.")
        }
        let root = URL(fileURLWithPath: path)
        let data = try Data(contentsOf: root.appending(path: "expected.json"))
        let cases = try JSONDecoder().decode([Example].self, from: data)
        let workspace = try makeWorkspace()
        workspace.policy = .cpuOnly
        for item in cases {
            FileHandle.standardError.write(Data("Testing app import and inference for \(item.family)\n".utf8))
            workspace.useFolder(root.appending(path: item.family))
            workspace.source.length = 8
            workspace.source.exporter = "direct"
            workspace.inspect()
            await workspace.work?.value
            XCTAssertNil(workspace.error, workspace.error ?? "")
            XCTAssertEqual(workspace.preview?.family, item.family)
            let monitor = Task { @MainActor in
                while !Task.isCancelled {
                    try? await Task.sleep(for: .seconds(15))
                    if !Task.isCancelled, let status = workspace.messages.last {
                        FileHandle.standardError.write(Data("In progress: \(item.family) · \(status)\n".utf8))
                    }
                }
            }
            defer { monitor.cancel() }
            workspace.convert()
            await workspace.work?.value
            XCTAssertNil(workspace.error, workspace.error ?? "")
            let model = try XCTUnwrap(workspace.selectedModel)
            XCTAssertEqual(model.details.family, item.family)
            let benchmark = try XCTUnwrap(workspace.performance.benchmark)
            XCTAssertTrue(benchmark.results.contains { $0.policy == .cpuOnly }, "\(benchmark.failures)")
            if model.validated && benchmark.recommended != nil { XCTAssertNotNil(workspace.recommendation) }
            // Pin the CPU as the reference for the strict original output tolerance.
            workspace.setLock(EngineChoice(engine: "coreml", policy: .cpuOnly))
            workspace.text = item.prompt
            workspace.tokenLimit = 4
            workspace.predict()
            await workspace.work?.value
            XCTAssertNil(workspace.error, workspace.error ?? "")
            let report = try XCTUnwrap(workspace.report)
            switch report.output {
            case .classification(let results):
                XCTAssertEqual(results.first?.label, item.label)
                XCTAssertEqual(try XCTUnwrap(results.first).probability, try XCTUnwrap(item.score), accuracy: 1e-5)
            case .generation(let text, _, _):
                XCTAssertEqual(text, item.completion)
            default:
                XCTFail("Unexpected task for \(item.family)")
            }
            workspace.text = "changed"
            XCTAssertNil(workspace.report)
        }
        workspace.refresh()
        XCTAssertEqual(workspace.models.count, cases.count)
        workspace.select(.convert)
        workspace.source.length = 16
        XCTAssertNil(workspace.preview)
    }
}
