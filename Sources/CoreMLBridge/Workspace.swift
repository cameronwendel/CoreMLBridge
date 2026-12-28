import BridgeKit
import Foundation
import Observation

enum Selection: Hashable {
    case convert
    case model(URL)
}

/// A checkout can be run via SwiftPM or its dist/ bundle. A relocated app uses
/// its own copy of the worker and user-selected Python, never the shell's PATH.
struct Locations {
    let script: URL
    let python: URL
    let models: URL

    static var current: Locations { resolve(.main) }

    static func resolve(_ bundle: Bundle) -> Locations {
        let support = URL.applicationSupportDirectory.appending(path: "CoreMLBridge")
        var base = bundle.bundleURL
        var checkout: URL?
        for _ in 0..<8 {
            if FileManager.default.fileExists(atPath: base.appending(path: "Package.swift").path),
               FileManager.default.fileExists(atPath: base.appending(path: "Python/worker.py").path) {
                checkout = base
                break
            }
            base.deleteLastPathComponent()
        }
        let resources = bundle.bundleURL.pathExtension == "app" ? bundle.resourceURL : nil
        let project = checkout ?? support
        return Locations(script: (resources ?? project).appending(path: "Python/worker.py"),
                         python: project.appending(path: ".venv/bin/python"),
                         models: project.appending(path: "Models", directoryHint: .isDirectory))
    }
}

@MainActor @Observable
final class Workspace {
    enum Operation: String {
        case inspect = "Checking model"
        case convert = "Converting model"
        case predict = "Running inference"
    }

    @ObservationIgnored private let locations: Locations
    @ObservationIgnored private let defaults: UserDefaults
    @ObservationIgnored private let pipeline = TextPipeline()
    private(set) var models: [LocalModel] = []
    private(set) var selection: Selection = .convert
    private(set) var preview: ModelDetails?
    private(set) var report: RunReport?
    private(set) var operation: Operation?
    private(set) var messages: [String] = []
    private(set) var error: String?
    private(set) var cancelling = false
    private(set) var work: Task<Void, Never>?
    var source = ModelSource(source: "sentence-transformers/all-MiniLM-L6-v2") {
        didSet {
            guard source != oldValue else { return }
            preview = nil
            clearStatus()
        }
    }
    var text = "" { didSet { report = nil } }
    var comparison = "" { didSet { report = nil } }
    var tokenLimit = 32 { didSet { report = nil } }
    var policy: ComputePolicy {
        didSet {
            report = nil
            defaults.set(policy.rawValue, forKey: "computePolicy")
        }
    }
    private(set) var python: URL
    private(set) var library: URL

    init(locations: Locations = .current, defaults: UserDefaults = .standard) {
        self.locations = locations
        self.defaults = defaults
        python = defaults.url(forKey: "python") ?? locations.python
        library = defaults.url(forKey: "library") ?? locations.models
        policy = defaults.string(forKey: "computePolicy").flatMap(ComputePolicy.init) ?? .cpuAndNeuralEngine
        refresh()
        if let newest = models.first { select(.model(newest.id)) }
    }

    var busy: Bool { operation != nil }
    var configured: Bool {
        FileManager.default.isExecutableFile(atPath: python.path)
            && FileManager.default.isReadableFile(atPath: locations.script.path)
    }
    var selectedModel: LocalModel? {
        guard case .model(let url) = selection else { return nil }
        return models.first { $0.id == url }
    }
    private var worker: Worker { Worker(interpreter: python, script: locations.script) }

    func select(_ item: Selection) {
        guard !busy, item != selection else { return }
        selection = item
        text = ""
        comparison = ""
        report = nil
        clearStatus()
    }

    func refresh() {
        guard !busy else { return }
        clearStatus()
        do {
            models = try LocalModel.library(in: library)
            if selectedModel == nil { select(.convert) }
        } catch {
            models = []
            select(.convert)
            self.error = error.localizedDescription
        }
    }

    func setPython(_ url: URL?) {
        guard !busy else { return }
        python = url ?? locations.python
        defaults.set(url, forKey: "python")
        preview = nil
        clearStatus()
    }

    func setLibrary(_ url: URL?) {
        guard !busy else { return }
        library = url ?? locations.models
        defaults.set(url, forKey: "library")
        select(.convert)
        refresh()
    }

    func useFolder(_ folder: URL) {
        guard !busy else { return }
        select(.convert)
        source = ModelSource(source: folder.path, local: true, length: source.length)
    }

    func inspect() {
        let request = source
        perform(.inspect) { progress in
            self.preview = nil
            self.preview = try await self.worker.inspect(request, progress: progress)
        }
    }

    func convert() {
        guard let preview, preview.format != "needs-tools" else { return }
        var request = source
        // A branch or tag may have moved between inspection and conversion.
        if !request.local { request.revision = preview.revision }
        request.task = preview.task.rawValue
        request.exporter = preview.format == "mlprogram" ? "mlprogram" : "direct"
        perform(.convert) { progress in
            let model = try await self.worker.convert(request, library: self.library, progress: progress)
            self.models.insert(model, at: 0)
            self.selection = .model(model.id)
            self.text = ""
            self.comparison = ""
        }
    }

    func predict() {
        guard let model = selectedModel else { return }
        perform(.predict) { progress in
            self.report = nil
            self.report = try await self.pipeline.run(
                model: model, text: self.text, comparison: self.comparison, limit: self.tokenLimit,
                policy: self.policy, worker: self.worker, progress: progress
            )
        }
    }

    func cancel() {
        guard busy else { return }
        cancelling = true
        work?.cancel()
    }

    private func clearStatus() {
        messages = []
        error = nil
    }

    private func record(_ message: String) {
        messages.append(message)
    }

    private func perform(_ action: Operation, body: @escaping (@escaping ProgressUpdate) async throws -> Void) {
        guard !busy else { return }
        clearStatus()
        operation = action
        work = Task { [self] in
            defer {
                operation = nil
                cancelling = false
                work = nil
            }
            do {
                try Task.checkCancellation()
                try await body { [weak self] message in await self?.record(message) }
            } catch {
                if Task.isCancelled || error is CancellationError {
                    record("Cancelled")
                } else {
                    self.error = error.localizedDescription
                }
            }
        }
    }
}
