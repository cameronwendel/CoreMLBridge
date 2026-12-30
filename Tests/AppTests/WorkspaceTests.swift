import XCTest
import BridgeKit
@testable import CoreMLBridge

final class WorkspaceTests: XCTestCase {
    @MainActor
    private func makeWorkspace(scriptOverride: URL? = nil) throws -> Workspace {
        let project = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let directory = FileManager.default.temporaryDirectory.appending(path: "Test Library \(UUID())")
        let suite = "CoreMLBridgeTests.\(UUID())"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        var script = project.appending(path: "Python/worker.py")
        let python = ProcessInfo.processInfo.environment["BRIDGE_TEST_RUNTIME"].map {
            URL(fileURLWithPath: $0).appending(path: ".venv/bin/python")
        } ?? project.appending(path: ".venv/bin/python")
        if let path = ProcessInfo.processInfo.environment["BRIDGE_TEST_APP"] {
            let packaged = Locations.resolve(try XCTUnwrap(Bundle(path: path)))
            let support = URL.applicationSupportDirectory.appending(path: "CoreMLBridge")
            XCTAssertEqual(packaged.python.standardizedFileURL, support.appending(path: ".venv/bin/python").standardizedFileURL)
            XCTAssertEqual(packaged.models.standardizedFileURL.path, support.appending(path: "Models").path)
            XCTAssertTrue(packaged.script.path.hasSuffix(".app/Contents/Resources/Python/worker.py"))
            script = packaged.script
        }
        let paths = Locations(script: scriptOverride ?? script, python: python, models: directory)
        addTeardownBlock {
            defaults.removePersistentDomain(forName: suite)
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

    @MainActor
    func testFailedConversionRunsValidatedSourceAlternative() async throws {
        guard let path = ProcessInfo.processInfo.environment["BRIDGE_TEST_FIXTURES"] else {
            throw XCTSkip("Local generated PyTorch fixtures are required.")
        }
        let project = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let temp = FileManager.default.temporaryDirectory.appending(path: "FallbackTest-\(UUID())")
        try FileManager.default.createDirectory(at: temp, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: temp) }
        let pythonDirectory = project.appending(path: "Python").path
        let encoded = try JSONSerialization.data(withJSONObject: [pythonDirectory], options: .withoutEscapingSlashes)
        let pythonList = try XCTUnwrap(String(data: encoded, encoding: .utf8))
        let script = temp.appending(path: "worker_failure.py")
        // The real worker and registry run unchanged except for a controlled
        // exporter failure. The local source model remains available to validate.
        let wrapper = """
        import sys
        sys.path.insert(0, \(pythonList)[0])
        import worker
        def fail(*args, **kwargs):
            raise RuntimeError("fixture forced exporter failure")
        worker.pipeline.bert_native.convert = fail
        sys.exit(worker.main())
        """
        try wrapper.write(to: script, atomically: true, encoding: .utf8)
        let workspace = try makeWorkspace(scriptOverride: script)
        workspace.useFolder(URL(fileURLWithPath: path).appending(path: "bert"))
        workspace.source.length = 8
        workspace.source.exporter = "direct"
        workspace.inspect()
        await workspace.work?.value
        XCTAssertNil(workspace.error, workspace.error ?? "")
        workspace.convert()
        await workspace.work?.value
        XCTAssertNil(workspace.error, workspace.error ?? "")
        let model = try XCTUnwrap(workspace.selectedModel)
        XCTAssertEqual(model.status, "alternative")
        XCTAssertFalse(model.validated)
        XCTAssertTrue(model.hasSource)
        XCTAssertTrue(model.components.isEmpty)
        let data = try Data(contentsOf: model.folder.appending(path: "conversion-record.json"))
        let record = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertEqual(record["manifestStatus"] as? String, "alternative")
        XCTAssertEqual(record["outcome"] as? String, "failed")
        let fallback = try XCTUnwrap(record["fallback"] as? [String: Any])
        XCTAssertEqual(fallback["status"] as? String, "alternative")
        XCTAssertTrue((fallback["diagnostic"] as? String)?.contains("fixture forced exporter failure") == true)
        let attempts = try XCTUnwrap(record["attempts"] as? [[String: Any]])
        XCTAssertEqual(attempts.count, 1)
        XCTAssertEqual(attempts.first?["strategyId"] as? String, "bert-direct")
        let examples = try JSONDecoder().decode([Example].self, from: Data(contentsOf: URL(fileURLWithPath: path).appending(path: "expected.json")))
        let example = try XCTUnwrap(examples.first { $0.family == "bert" })
        workspace.text = example.prompt
        workspace.predict()
        await workspace.work?.value
        XCTAssertNil(workspace.error, workspace.error ?? "")
        let report = try XCTUnwrap(workspace.report)
        if case .classification(let results) = report.output {
            XCTAssertEqual(results.first?.label, example.label)
            XCTAssertEqual(try XCTUnwrap(results.first).probability, try XCTUnwrap(example.score), accuracy: 1e-5)
        } else {
            XCTFail("Expected source classification")
        }
    }

    private struct Example: Decodable {
        let family: String
        let prompt: String
        let label: String?
        let score: Double?
        let completion: String?
    }

    @MainActor
    func testLayoutCandidateThroughApp() async throws {
        guard let path = ProcessInfo.processInfo.environment["BRIDGE_TEST_FIXTURES"] else {
            throw XCTSkip("Generated classifier required")
        }
        let workspace = try makeWorkspace()
        workspace.useFolder(URL(fileURLWithPath: path).appending(path: "bert"))
        workspace.source.exporter = "mlprogram"
        workspace.source.length = 8
        workspace.inspect()
        await workspace.work?.value
        workspace.convert()
        await workspace.work?.value
        XCTAssertNil(workspace.error, workspace.error ?? "")
        let model = try XCTUnwrap(workspace.selectedModel)
        XCTAssertTrue(model.extraEngines.contains("coreml-layout"), workspace.messages.joined(separator: " "))
        let rows = try XCTUnwrap(workspace.performance.benchmark).results
        XCTAssertTrue(rows.contains { $0.engine == "coreml-layout" && $0.qualified })
        workspace.text = "word11 word13 word12"
        var labels: [String] = []
        for engine in ["coreml", "coreml-layout"] {
            workspace.setLock(EngineChoice(engine: engine, policy: .cpuOnly))
            workspace.predict()
            await workspace.work?.value
            let report = try XCTUnwrap(workspace.report, workspace.error ?? "")
            XCTAssertNil(report.fallback)
            guard case .classification(let results) = report.output else { return XCTFail("Expected scores") }
            labels.append(try XCTUnwrap(results.first).label)
        }
        XCTAssertEqual(labels.first, labels.last)
        let exported = model.folder.appending(path: "DeveloperCopy")
        try DeveloperExport.export(model: model, to: exported)
        XCTAssertTrue(FileManager.default.fileExists(atPath: exported.appending(path: "Layout.mlpackage/Manifest.json").path))
        try FileManager.default.removeItem(at: model.package(for: "coreml-layout"))
        let reopened = try LocalModel(folder: model.folder)
        XCTAssertTrue(reopened.extraEngines.isEmpty)
        XCTAssertTrue(reopened.isRunnable)
    }

    @MainActor
    func testPretrainedRetrievalThroughApp() async throws {
        guard let path = ProcessInfo.processInfo.environment["BRIDGE_TEST_RETRIEVAL"] else {
            throw XCTSkip("Optional managed embedding import with retained source required")
        }
        let folder = URL(fileURLWithPath: path, isDirectory: true)
        let workspace = try makeWorkspace()
        workspace.setLibrary(folder.deletingLastPathComponent())
        let model = try XCTUnwrap(workspace.models.first {
            $0.folder.lastPathComponent == folder.lastPathComponent && $0.details.task == .embedding
                && $0.validated && $0.status == "full" && $0.hasSource
        })
        workspace.select(.model(model.id))
        workspace.text = "What causes tides?"
        let passages = ["The Moon's gravity pulls on Earth's oceans and causes tides.",
                        "Bakers use yeast to make bread rise."]
        var scores: [[Double]] = []
        for engine in ["coreml", "source"] {
            var similarities: [Double] = []
            workspace.setLock(EngineChoice(engine: engine, policy: .cpuOnly))
            for passage in passages {
                workspace.comparison = passage
                workspace.predict()
                await workspace.work?.value
                XCTAssertNil(workspace.error, workspace.error ?? "")
                let report = try XCTUnwrap(workspace.report)
                XCTAssertNil(report.fallback)
                guard case .embedding(let vector, let similarity) = report.output else {
                    return XCTFail("Expected a paired embedding")
                }
                XCTAssertFalse(vector.isEmpty)
                XCTAssertTrue(vector.allSatisfy { $0.isFinite })
                similarities.append(try XCTUnwrap(similarity))
            }
            XCTAssertGreaterThan(similarities[0], similarities[1], engine)
            scores.append(similarities)
        }
        for i in passages.indices {
            XCTAssertEqual(scores[0][i], scores[1][i], accuracy: 0.005)
        }
    }

    @MainActor
    func testQwenInstructThroughApp() async throws {
        guard let path = ProcessInfo.processInfo.environment["BRIDGE_TEST_QWEN_INSTRUCT"] else {
            throw XCTSkip("Optional Qwen2.5 Instruct import with retained source required")
        }
        let folder = URL(fileURLWithPath: path, isDirectory: true)
        let workspace = try makeWorkspace()
        workspace.setLibrary(folder.deletingLastPathComponent())
        let model = try XCTUnwrap(workspace.models.first {
            $0.folder.lastPathComponent == folder.lastPathComponent && $0.details.family == "qwen2"
                && $0.details.task == .generation && $0.validated && $0.status == "full" && $0.hasSource
        })
        workspace.select(.model(model.id))
        workspace.text = """
        <|im_start|>system
        You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
        <|im_start|>user
        What is the capital of France? Reply with only the city name.<|im_end|>
        <|im_start|>assistant

        """
        workspace.tokenLimit = 8
        for engine in ["source", "coreml"] + model.extraEngines {
            workspace.setLock(EngineChoice(engine: engine, policy: .cpuOnly))
            workspace.predict()
            await workspace.work?.value
            XCTAssertNil(workspace.error, workspace.error ?? "")
            let report = try XCTUnwrap(workspace.report)
            XCTAssertNil(report.fallback)
            guard case .generation(let text, _, _) = report.output else {
                return XCTFail("Expected generated text")
            }
            let answer = text.trimmingCharacters(in: .whitespacesAndNewlines.union(.punctuationCharacters))
            XCTAssertEqual(answer.lowercased(), "paris", engine)
        }
    }

    @MainActor
    func testPretrainedHybridAndMoEThroughApp() async throws {
        guard let path = ProcessInfo.processInfo.environment["BRIDGE_TEST_DECODERS"] else {
            throw XCTSkip("Optional local Granite hybrid and Qwen2-MoE imports required")
        }
        let workspace = try makeWorkspace()
        workspace.setLibrary(URL(fileURLWithPath: path))
        for family in ["granitemoehybrid", "qwen2_moe"] {
            let model = try XCTUnwrap(workspace.models.first {
                $0.details.family == family && $0.validated && $0.status == "full" && $0.hasSource
            })
            workspace.select(.model(model.id))
            workspace.text = "Today is"
            workspace.tokenLimit = 3
            var completions: [String] = []
            for engine in ["coreml", "source"] {
                workspace.setLock(EngineChoice(engine: engine, policy: .cpuOnly))
                workspace.predict()
                await workspace.work?.value
                let report = try XCTUnwrap(workspace.report, workspace.error ?? "No report")
                XCTAssertNil(report.fallback)
                guard case .generation(let text, let count, _) = report.output else {
                    return XCTFail("Expected greedy decoder output")
                }
                XCTAssertGreaterThan(count, 0)
                completions.append(text)
            }
            XCTAssertEqual(completions[0], completions[1], family)
        }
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
            let advanced = ["mamba", "jamba", "qwen2_moe", "granitemoehybrid", "falcon_h1"].contains(item.family)
            workspace.source.exporter = advanced ? "auto" : "direct"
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
            if item.family == "distilbert" {
                let native = try XCTUnwrap(WordPiece(url: model.tokenizer))
                XCTAssertEqual(native.encode(item.prompt), [2, 11, 13, 12, 3])
                XCTAssertFalse(FileManager.default.fileExists(atPath: root.appending(path: "distilbert/tokenizer.json").path))
            }
            // The app import must publish the same registry outcome and recipe
            // as the manifest it subsequently executes.
            let recordData = try Data(contentsOf: model.folder.appending(path: "conversion-record.json"))
            let record = try XCTUnwrap(JSONSerialization.jsonObject(with: recordData) as? [String: Any])
            let attempts = try XCTUnwrap(record["attempts"] as? [[String: Any]])
            XCTAssertFalse(attempts.isEmpty)
            let signatures = try attempts.map { try XCTUnwrap($0["signature"] as? String) }
            XCTAssertEqual(Set(signatures).count, signatures.count, "Identical plans must not be retried")
            XCTAssertTrue(signatures.allSatisfy { $0.hasPrefix("cps1:") })
            XCTAssertEqual(record["planSignature"] as? String, signatures.last)
            XCTAssertEqual(record["strategyId"] as? String, attempts.last?["strategyId"] as? String)
            XCTAssertEqual(record["manifestStatus"] as? String, model.status)
            XCTAssertEqual(record["outcome"] as? String, "full")
            XCTAssertEqual(record["validationStatus"] as? String, "validated")
            XCTAssertTrue(model.validated)
            let graphURL = model.folder.appending(path: "graph.json")
            if FileManager.default.fileExists(atPath: graphURL.path) {
                let graph = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: graphURL)) as? [String: Any])
                let fingerprint = try XCTUnwrap(graph["fingerprint"] as? String)
                XCTAssertTrue(fingerprint.hasPrefix("cgf1:"))
                XCTAssertEqual(record["graphFingerprint"] as? String, fingerprint)
            } else {
                XCTAssertTrue(record["graphFingerprint"] is NSNull)
            }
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
            if ["gpt2", "llama", "mistral", "qwen2"].contains(item.family) {
                XCTAssertTrue(model.extraEngines.contains("coreml-kv"), workspace.messages.joined(separator: " "))
                XCTAssertTrue(benchmark.results.contains { $0.engine == "coreml-kv" && $0.qualified },
                              "Cache must pass a measured comparison before recommendation")
                workspace.setLock(EngineChoice(engine: "coreml-kv", policy: .cpuOnly))
                for _ in 0..<2 {
                    workspace.predict()
                    await workspace.work?.value
                    XCTAssertNil(workspace.error, workspace.error ?? "")
                    let cached = try XCTUnwrap(workspace.report)
                    XCTAssertEqual(cached.output.text, item.completion)
                    if case .generation(_, let tokens, let stop) = cached.output {
                        XCTAssertEqual(cached.predictions, cached.inputTokens + tokens - (stop == "End token" ? 0 : 1))
                    } else { XCTFail("Expected cached generation") }
                    XCTAssertNil(cached.fallback)
                }
                let exported = root.appending(path: "export-\(UUID())")
                defer { try? FileManager.default.removeItem(at: exported) }
                try DeveloperExport.export(model: model, to: exported)
                XCTAssertTrue(FileManager.default.fileExists(atPath: exported.appending(path: "StatefulDecoder.mlpackage/Manifest.json").path))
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
