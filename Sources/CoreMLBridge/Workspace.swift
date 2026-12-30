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
        let project = resources == nil ? (checkout ?? support) : support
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
        case benchmark = "Comparing engines"
        case export = "Exporting validated packages"
    }

    @ObservationIgnored private let locations: Locations
    @ObservationIgnored private let defaults: UserDefaults
    @ObservationIgnored private let pipeline = TextPipeline()
    private(set) var models: [LocalModel] = []
    /// Undecodable `bridge.json` folders in the library, listed with the
    /// schema constraint each one violates (R4). Never selectable/runnable.
    private(set) var libraryDiagnostics: [LibraryDiagnostic] = []
    private(set) var selection: Selection = .convert
    private(set) var browsingSelection: Selection?
    private(set) var manualSelectionPending = false
    private(set) var preview: ModelDetails?
    private(set) var report: RunReport?
    private(set) var operation: Operation?
    private(set) var messages: [String] = []
    private(set) var error: String?
    private(set) var cancelling = false
    private(set) var work: Task<Void, Never>?
    @ObservationIgnored private var profileKey: String?
    @ObservationIgnored private var scheduler: OptimizationScheduler?
    @ObservationIgnored private var background: Task<Void, Never>?
    @ObservationIgnored private var runningNow = false
    private(set) var backgroundStatus = "Waiting for a model."
    private(set) var partialText = ""
    private(set) var lastTiming: PerformanceObservation?
    private var memory = RoutingMemory(environment: "")
    private var firstText: Double?
    var media: URL? { didSet { report = nil } }
    var performance = ModelPerformance() {
        didSet {
            if let key = profileKey, let data = try? JSONEncoder().encode(performance) {
                defaults.set(data, forKey: key)
            }
        }
    }
    var optimizationSettings = OptimizationSettings() {
        didSet {
            defaults.set(try? JSONEncoder().encode(optimizationSettings), forKey: "optimization")
            scheduler?.settings = optimizationSettings
        }
    }
    var budgetGB = 4 {
        didSet {
            defaults.set(budgetGB, forKey: "experimentBudget")
            stopBackground()
        }
    }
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
    private(set) var installingRuntime = false
    private(set) var installationMessage: String?

    func installRuntime() {
        guard !busy, !installingRuntime, let resources = Bundle.main.resourceURL,
              Bundle.main.bundleURL.pathExtension == "app" else { return }
        installingRuntime = true
        installationMessage = "Downloading and installing the converter. This may take several minutes."
        let support = URL.applicationSupportDirectory.appending(path: "CoreMLBridge")
        Task {
            let result = await Task.detached(priority: .userInitiated) { () -> String? in
                let process = Process()
                process.executableURL = URL(fileURLWithPath: "/bin/bash")
                process.arguments = [resources.appending(path: "install-runtime.sh").path, resources.path, support.path]
                let log = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
                guard FileManager.default.createFile(atPath: log.path, contents: nil),
                      let handle = try? FileHandle(forWritingTo: log) else { return "Could not create the installation log." }
                defer { try? handle.close(); try? FileManager.default.removeItem(at: log) }
                process.standardOutput = handle
                process.standardError = handle
                do {
                    try process.run()
                    process.waitUntilExit()
                    if process.terminationStatus == 0 { return nil }
                    let output = (try? String(contentsOf: log, encoding: .utf8)) ?? ""
                    return "Installation failed. Check your internet connection and free disk space, then retry.\n" + String(output.suffix(6000))
                } catch { return "Could not start installer: " + error.localizedDescription }
            }.value
            installingRuntime = false
            if let result { installationMessage = result }
            else {
                setPython(nil)
                installationMessage = "Converter installed and verified."
            }
        }
    }

    init(locations: Locations = .current, defaults: UserDefaults = .standard) {
        self.locations = locations
        self.defaults = defaults
        python = defaults.url(forKey: "python") ?? locations.python
        library = defaults.url(forKey: "library") ?? locations.models
        policy = defaults.string(forKey: "computePolicy").flatMap(ComputePolicy.init) ?? .requireANEPlan
        if let data = defaults.data(forKey: "optimization"),
           let settings = try? JSONDecoder().decode(OptimizationSettings.self, from: data) {
            optimizationSettings = settings
        }
        budgetGB = max(1, defaults.object(forKey: "experimentBudget") as? Int ?? 4)
        refresh()
        if let newest = models.first { select(.model(newest.id)) }
    }

    var busy: Bool { operation != nil || installingRuntime }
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
        if busy {
            browsingSelection = item == selection ? nil : item
            return
        }
        guard item != selection else { return }
        activate(item)
    }

    private func activate(_ item: Selection) {
        stopBackground()
        browsingSelection = nil
        manualSelectionPending = false
        selection = item
        media = nil
        lastTiming = nil
        partialText = ""
        loadProfile()
        text = ""
        comparison = ""
        report = nil
        clearStatus()
    }

    func refresh() {
        guard !busy else { return }
        clearStatus()
        do {
            let scan = try LocalModel.scanLibrary(in: library)
            models = scan.models
            libraryDiagnostics = scan.diagnostics
            if selectedModel == nil { select(.convert) }
            else { stopBackground(); loadProfile() }
        } catch {
            models = []
            libraryDiagnostics = []
            select(.convert)
            self.error = error.localizedDescription
        }
    }

    func setPython(_ url: URL?) {
        guard !busy else { return }
        python = url ?? locations.python
        defaults.set(url, forKey: "python")
        stopBackground()
        loadProfile()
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
        if !request.local {
            guard preview.files?.isEmpty == false else { error = "Review the list of files before importing."; return }
            request.revision = preview.revision
        }
        request.task = preview.task.rawValue
        request.approvedFiles = preview.files
        perform(.convert) { progress in
            let model = try await self.worker.convert(request, library: self.library, progress: progress)
            self.models.insert(model, at: 0)
            let browsed = self.browsingSelection
            self.activate(.model(model.id))
            self.browsingSelection = browsed
            if model.isBlocked {
                self.record(model.diagnostic.map { "Blocked record saved. \($0)" }
                    ?? "Blocked record saved without a runnable conversion.")
            } else if !model.components.isEmpty {
                try await self.measureInitial(model, progress: progress)
            } else if model.hasSource {
                self.record("Local source available. Repeated comparisons will run during idle time.")
            }
        }
    }

    private func loadProfile() {
        profileKey = selectedModel?.performanceKey
        var state = ModelPerformance()
        if let key = profileKey, let data = defaults.data(forKey: key),
           let saved = try? JSONDecoder().decode(ModelPerformance.self, from: data) { state = saved }
        let env = [ProcessInfo.processInfo.operatingSystemVersionString,
                   String(ProcessInfo.processInfo.physicalMemory), python.path,
                   Bundle.main.infoDictionary?["CFBundleVersion"] as? String ?? "dev"] +
            [python, locations.script, locations.script.deletingLastPathComponent().appending(path: "bridge"),
             python.deletingLastPathComponent().deletingLastPathComponent().appending(path: "lib/python3.11/site-packages")]
                .map { String((try? $0.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate?.timeIntervalSince1970) ?? 0) }
        let version = env.joined(separator: "|")
        memory = RoutingMemory.load(defaults, environment: version)
        if version != state.environment {
            state.clearTimings()
            state.environment = version
        }
        performance = state
    }

    var activeModel: LocalModel? {
        guard let name = performance.selectedPrecision else { return selectedModel }
        guard let url = performance.variants[name], let candidate = try? LocalModel(folder: url),
              candidate.validated else { return nil }
        return candidate
    }

    var automatic: Bool {
        get { performance.profile.manualLock == nil && !manualSelectionPending }
        set {
            guard !busy else { return }
            if newValue {
                manualSelectionPending = false
                performance.profile.manualLock = nil
                if performance.precisionPinned != true { performance.selectedPrecision = nil }
            } else { manualSelectionPending = performance.profile.manualLock == nil }
        }
    }

    private var defaultChoice: EngineChoice {
        let sourceOnly = activeModel?.components.isEmpty == true
        return EngineChoice(engine: sourceOnly ? "source" : "coreml", policy: sourceOnly || automatic ? .cpuOnly : policy)
    }

    func setLock(_ choice: EngineChoice) {
        guard !busy else { return }
        manualSelectionPending = false
        if choice.engine == "source" {
            performance.selectedPrecision = nil
            performance.precisionPinned = nil
        }
        performance.profile.manualLock = choice
        report = nil
    }

    func useAutomaticPrecision() {
        guard !busy else { return }
        performance.precisionPinned = nil
        performance.selectedPrecision = nil
        performance.selectPrecision()
        report = nil
    }

    func setPrecision(_ name: String?) {
        guard !busy, name == nil || performance.variants[name!] != nil else { return }
        performance.precisionPinned = true
        performance.selectedPrecision = name
        if name != nil && performance.profile.manualLock?.engine == "source" {
            performance.profile.manualLock = nil
            manualSelectionPending = true
        }
        report = nil
    }

    private func fingerprint(_ model: LocalModel) -> WorkloadFingerprint {
        WorkloadFingerprint(model: model, textBytes: text.utf8.count + comparison.utf8.count,
            paired: !comparison.isEmpty, tokenLimit: model.details.task.generates ? tokenLimit : 1,
            media: media, precision: performance.selectedPrecision ?? "original",
            batchSize: WorkloadFingerprint.requestBatch(for: model.details.task))
    }

    var currentBenchmark: BenchmarkReport? {
        if let precision = performance.selectedPrecision { return performance.variantBenchmarks[precision] }
        return performance.benchmark
    }

    private func decision(_ context: WorkloadFingerprint) -> (choice: EngineChoice?, reason: String, basis: RoutingBasis) {
        memory.route(state: performance, report: currentBenchmark, key: context.key,
                     features: context.features, generation: selectedModel?.details.task.generates == true)
    }

    var recommendation: EngineChoice? {
        guard let model = activeModel else { return performance.profile.manualLock }
        return decision(fingerprint(model)).choice
    }

    /// Whether `recommendation` rests on a measurement or a prediction, so
    /// the UI labels them distinctly. A manual lock stays authoritative
    /// here exactly as in `RoutingMemory.route`.
    var recommendationBasis: RoutingBasis {
        guard let model = activeModel else {
            return performance.profile.manualLock == nil ? .unavailable : .manualLock
        }
        return decision(fingerprint(model)).basis
    }

    /// Canonical refusal for blocked records, enforced at every Workspace
    /// execution entry point (predict, benchmark, export) in addition to
    /// the disabled controls in the views.
    private func refusalMessage(for model: LocalModel) -> String {
        "Blocked model cannot run, be benchmarked, or be exported. "
            + (model.diagnostic ?? "See the model diagnostic in the library.")
    }

    var routingReason: String {
        guard let model = activeModel else { return "Model unavailable" }
        return decision(fingerprint(model)).reason
    }

    func resetSharedLearning() {
        guard !busy else { return }
        stopBackground()
        memory = RoutingMemory(environment: performance.environment)
        defaults.removeObject(forKey: RoutingMemory.storageKey)
    }

    func resetMeasurements() {
        guard !busy else { return }
        stopBackground()
        performance.clearTimings()
        lastTiming = nil
    }

    func retryImport() {
        guard let model = selectedModel else { return }
        let details = model.details
        select(.convert)
        let local = model.folder.appending(path: "source")
        if model.hasSource && FileManager.default.fileExists(atPath: local.appending(path: "config.json").path) {
            source = ModelSource(source: local.path, local: true, task: details.task.rawValue, length: details.length)
        } else {
            source = ModelSource(source: details.repository, local: details.repository.hasPrefix("/"),
                                 revision: details.revision, task: details.task.rawValue, length: details.length)
        }
        preview = nil
    }

    func export(to url: URL) {
        guard let model = activeModel else { return }
        guard model.isRunnable else { error = refusalMessage(for: model); return }
        perform(.export) { _ in
            try await Task.detached(priority: .userInitiated) { try DeveloperExport.export(model: model, to: url) }.value
            self.record("Exported to " + url.path)
        }
    }

    private func benchmark(_ model: LocalModel, full: Bool, progress: @escaping ProgressUpdate) async throws -> BenchmarkReport {
        guard model.isRunnable else { throw BridgeError(refusalMessage(for: model)) }
        let fixture = try BenchmarkInput.media(for: model)
        defer { if let fixture { try? FileManager.default.removeItem(at: fixture) } }
        let prompt = BenchmarkInput.text(for: model)
        let limit = min(model.details.length / 2, full ? 8 : 2)
        let original = model.folder == selectedModel?.folder
        let features = WorkloadFingerprint(model: model, textBytes: prompt.utf8.count, paired: false,
            tokenLimit: model.details.task.generates ? limit : 1, media: fixture,
            precision: original ? "original" : model.details.format,
            batchSize: WorkloadFingerprint.requestBatch(for: model.details.task)).features
        let deferredSource = full && original && performance.needsSourceTrial(hasSource: model.hasSource)
        let rotation = deferredSource ? 0 : (performance.rotation ?? 0)
        var shortlist: [EngineChoice]?
        if full, original, !runningNow, automatic, rotation % 5 != 0,
           let prior = performance.benchmark, let winner = prior.recommended, winner.qualified,
           winner.warmMilliseconds.count >= 5 {
            let eligible = prior.results.filter(\.qualified).map(\.choice)
            var estimates: [EngineChoice: (milliseconds: Double, confidence: Double, samples: Int)] = [:]
            for choice in eligible { estimates[choice] = memory.fixture.estimate(features: features, choice: choice) }
            if eligible.count > 2 {
                shortlist = Exploration.shortlist(eligible: eligible, incumbent: winner.choice,
                                                   estimates: estimates, rotation: rotation)
            }
        }
        let challenger = !full && automatic && currentBenchmark == nil && model.validated
            ? memory.initialChallenger(features: features) : nil
        if let challenger { await progress("Checking CPU and predicted challenger · " + challenger.title) }
        let result = try await BenchmarkRunner().run(model: model, text: prompt, media: fixture,
            limit: limit, worker: worker, background: full, rotation: rotation,
            shortlist: shortlist, initialChallenger: challenger, progress: progress)
        try Task.checkCancellation()
        memory.learn(result, features: features)
        memory.save(defaults)
        return shortlist == nil ? result : result.refreshing(performance.benchmark)
    }

    private func measureInitial(_ model: LocalModel, progress: @escaping ProgressUpdate) async throws {
        let result = try await benchmark(model, full: false, progress: progress)
        if let precision = performance.selectedPrecision { performance.variantBenchmarks[precision] = result }
        else {
            performance.benchmark = result
            if performance.needsSourceTrial(hasSource: model.hasSource) {
                performance.lastFull = nil
            }
        }
        if result.recommended == nil { record("No validated winner. See the comparison details.") }
    }

    func quickBenchmark() {
        guard let model = activeModel else { return }
        guard model.isRunnable else { error = refusalMessage(for: model); return }
        perform(.benchmark) { progress in try await self.measureInitial(model, progress: progress) }
    }

    private func display(_ value: String, start: TimeInterval) {
        guard !Task.isCancelled, !value.isEmpty else { return }
        partialText = value
        if firstText == nil { firstText = (ProcessInfo.processInfo.systemUptime - start) * 1000 }
    }

    func predict() {
        guard !manualSelectionPending else { error = "Choose a manual engine configuration before running."; return }
        guard let model = activeModel else { error = "Selected copy unavailable. Choose the original model."; return }
        guard model.isRunnable else { error = refusalMessage(for: model); return }
        perform(.predict) { [self] progress in
            self.report = nil
            self.lastTiming = nil
            self.firstText = nil
            if self.automatic && self.currentBenchmark == nil && !model.components.isEmpty {
                try await self.measureInitial(model, progress: progress)
            }
            let context = self.fingerprint(model)
            let measured = self.decision(context).choice
            var choice = measured ?? self.defaultChoice
            if measured == nil && !model.components.isEmpty && model.validated &&
                self.currentBenchmark?.results.contains(where: { $0.choice == choice && $0.quality.hasPrefix("Provisional") }) != true {
                guard model.hasSource else {
                    throw BridgeError("No configuration qualified. Review failed tests or select a manual configuration.")
                }
                choice = EngineChoice(engine: "source", policy: .cpuOnly)
            }
            if self.automatic && self.performance.isSuppressed(choice, workload: context.key, report: self.currentBenchmark) {
                let source = EngineChoice(engine: "source", policy: .cpuOnly)
                guard model.hasSource, !self.performance.isSuppressed(source, workload: context.key, report: self.currentBenchmark) else {
                    throw BridgeError("The available configuration failed for this workload. Run a fresh comparison or select a manual configuration.")
                }
                choice = source
            }
            if measured == nil { self.record("Running without a validated comparison. No engine has been ranked.") }
            let start = ProcessInfo.processInfo.systemUptime
            let eligible = self.currentBenchmark?.results.contains { $0.choice == choice && $0.qualified } == true
            do {
                var attemptModel = model
                let result: RunReport
                while true {
                    do {
                        result = try await self.pipeline.run(model: attemptModel, text: self.text, comparison: self.comparison,
                            limit: self.tokenLimit, policy: choice.policy, worker: self.worker, media: self.media,
                            engine: choice.engine, allowFallback: self.automatic && !self.performance.isSuppressed(
                                EngineChoice(engine: choice.engine, policy: .cpuOnly),
                                workload: context.key, report: self.currentBenchmark),
                            onText: { [weak self] value in await self?.display(value, start: start) }, progress: progress)
                        break
                    } catch {
                        try Task.checkCancellation()
                        guard self.automatic, self.partialText.isEmpty, choice.engine != "source" else { throw error }
                        let next: EngineChoice
                        let cpu = EngineChoice(engine: "coreml", policy: .cpuOnly)
                        let source = EngineChoice(engine: "source", policy: .cpuOnly)
                        if choice.engine != "coreml" && model.validated &&
                            !self.performance.isSuppressed(cpu, workload: context.key, report: self.currentBenchmark) {
                            next = cpu
                        } else if let original = self.selectedModel, original.hasSource &&
                            !self.performance.isSuppressed(source, workload: context.key, report: self.currentBenchmark) {
                            attemptModel = original
                            next = source
                        } else { throw error }
                        self.record("\(choice.title) failed. Retrying with \(next.title). " + error.localizedDescription)
                        self.observe(choice, context: context, start: start, count: 0, success: false, eligible: false)
                        choice = next
                    }
                }
                try Task.checkCancellation()
                if result.fallback != nil {
                    self.observe(choice, context: context, start: start, count: 0, success: false, eligible: false, suppress: true)
                }
                self.report = result
                let count: Int
                if case .generation(_, let tokens, _) = result.output { count = max(1, tokens) } else { count = 1 }
                let actual = EngineChoice(engine: choice.engine, policy: result.policy)
                self.observe(actual, context: context, start: start, count: count, success: true,
                             eligible: eligible && result.fallback == nil && choice == measured && actual == choice)
            } catch {
                if !Task.isCancelled { self.observe(choice, context: context, start: start, count: 0, success: false, eligible: false) }
                throw error
            }
        }
    }

    private func observe(_ choice: EngineChoice, context: WorkloadFingerprint, start: TimeInterval, count: Int, success: Bool, eligible: Bool, suppress: Bool = false) {
        let key = context.key
        let value = PerformanceObservation(choice: choice, workload: key,
            completionMilliseconds: (ProcessInfo.processInfo.systemUptime - start) * 1000,
            firstVisibleMilliseconds: firstText, outputItems: count, succeeded: success, qualified: eligible)
        if suppress { performance.recordRoutingFailure(choice, workload: key, at: value.recordedAt) }
        if eligible || !success {
            memory.live.record(features: context.features, choice: choice,
                               milliseconds: value.completionMilliseconds, succeeded: success)
            memory.save(defaults)
        }
        lastTiming = value
        performance.profile.observations = Array((performance.profile.observations + [value]).suffix(96))
        let recent = performance.profile.observations.filter { $0.workload == key && $0.choice == choice }
        if !success || recent.count == 1 || performance.hasSlowdown(recent) { performance.lastFull = nil }
    }

    func startScheduler() {
        guard scheduler == nil else { return }
        scheduler = OptimizationScheduler(settings: optimizationSettings,
            isBusy: { [weak self] in self?.busy ?? true },
            onChange: { [weak self] reason in self?.schedule(reason) })
    }

    func stopScheduler() {
        scheduler?.stop()
        scheduler = nil
        stopBackground()
    }

    private func stopBackground() {
        runningNow = false
        scheduler?.manualSession = false
        background?.cancel()
    }

    func optimizeNow() {
        guard !busy, background == nil else { return }
        startScheduler()
        runningNow = true
        scheduler?.manualSession = true
        scheduler?.evaluate(optimizeNow: true)
    }

    private func schedule(_ reason: String?) {
        if let reason {
            stopBackground()
            backgroundStatus = reason
            return
        }
        guard !busy, background == nil, let model = selectedModel, model.isRunnable else { return }
        if !runningNow, let date = performance.lastFull, Date().timeIntervalSince(date) < 86_400 { return }
        background = Task(priority: .utility) { [weak self] in
            guard let self else { return }
            defer {
                self.background = nil
                self.runningNow = false
                self.scheduler?.manualSession = false
            }
            let progress: ProgressUpdate = { [weak self] message in
                if !Task.isCancelled { await self?.updateStatus(message) }
            }
            do {
                try Task.checkCancellation()
                let result = try await self.benchmark(model, full: true, progress: progress)
                self.performance.benchmark = result
                if model.validated && model.hasSource && model.details.format == "mlprogram" &&
                    [.classification, .embedding].contains(model.details.task) {
                    try await self.comparePrecisions(model, progress: progress)
                }
                try Task.checkCancellation()
                self.performance.lastFull = Date()
                self.performance.rotation = ((self.performance.rotation ?? 0) + 1) % 20
                self.backgroundStatus = "Comparison finished. Results are saved locally."
            } catch {
                if !Task.isCancelled {
                    self.performance.lastFull = Date()
                    self.backgroundStatus = error.localizedDescription
                }
            }
        }
    }

    private func updateStatus(_ message: String) {
        if !Task.isCancelled { backgroundStatus = message }
    }

    private func comparePrecisions(_ model: LocalModel, progress: @escaping ProgressUpdate) async throws {
        let root = model.folder.appendingPathComponent(".experiments")
        for precision in ["int8", "mixed", "int4"] {
            try Task.checkCancellation()
            do {
                let candidate: LocalModel
                if let url = performance.variants[precision] {
                    candidate = try LocalModel(folder: url)
                } else {
                    if performance.attempted[precision] != nil && !runningNow { continue }
                    let reserve = max(64_000_000, model.details.weightBytes ?? 0)
                    let budget = Int64(budgetGB) * 1_000_000_000
                    guard reserve <= budget / 2,
                          try ExperimentStorage.reclaim(root: root, budgetBytes: budget, requiredBytes: reserve * 2,
                              protected: Set(performance.variants.values)).sufficient else {
                        throw BridgeError("Insufficient experimental space. Raise the budget and retry.")
                    }
                    let output = try await worker.optimize(model: model, library: root, precision: precision, progress: progress)
                    try Task.checkCancellation()
                    candidate = try LocalModel(folder: URL(fileURLWithPath: output.path))
                    guard candidate.validated, candidate.details.format == precision else {
                        throw BridgeError("Candidate did not pass its independent quality checks.")
                    }
                    performance.variants[precision] = candidate.folder
                    performance.attempted[precision] = output.quality
                }
                guard candidate.validated else { throw BridgeError("Variant needs revalidation.") }
                performance.variantBenchmarks[precision] = try await benchmark(candidate, full: true, progress: progress)
            } catch {
                try Task.checkCancellation()
                performance.attempted[precision] = error.localizedDescription
            }
        }
        if automatic { performance.selectPrecision() }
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

    func record(_ message: String) {
        // Keep recent status bounded even when a worker reports every token.
        if messages.last == message { return }
        messages.append(message)
        if messages.count > 100 { messages.removeFirst(messages.count - 100) }
    }

    private func perform(_ action: Operation, body: @escaping (@escaping ProgressUpdate) async throws -> Void) {
        guard !busy else { return }
        clearStatus()
        let pending = background
        stopBackground()
        operation = action
        work = Task { [self] in
            defer {
                operation = nil
                browsingSelection = nil
                cancelling = false
                work = nil
                partialText = ""
                scheduler?.evaluate()
            }
            do {
                try Task.checkCancellation()
                await pending?.value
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
