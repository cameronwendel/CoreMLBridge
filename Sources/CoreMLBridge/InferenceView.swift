import AppKit
import BridgeKit
import CoreML
import SwiftUI
import UniformTypeIdentifiers

extension ComputePolicy {
    var title: String {
        switch self {
        case .requireANEPlan: return "Require ANE plan"
        case .cpuAndNeuralEngine: return "CPU + Neural Engine"
        case .all: return "All devices"
        case .cpuOnly: return "CPU only"
        case .cpuAndGPU: return "CPU + GPU"
        }
    }
}

/// Next-run SELECTION label. This describes the routing recommendation
/// for a future run, never the engine that last executed:
/// `Workspace.predict` recomputes its choice at run time and may fall
/// back to the source runtime on failure, so a selection can differ
/// from what actually ran. A nil choice together with Workspace's
/// "Model unavailable" routing reason (`activeModel == nil`) must not
/// be phrased as if it named an engine.
func nextRunSelectionLabel(choice: EngineChoice?, routingReason: String) -> String {
    if let choice {
        if routingReason == "Model unavailable" {
            return "Next-run selection · \(choice.title) · routing reason unavailable"
        }
        return "Next-run selection · \(choice.title) · \(routingReason)"
    }
    if routingReason == "Model unavailable" {
        return "Next-run selection · No engine selected · routing reason unavailable"
    }
    return "Next-run selection · No engine selected · \(routingReason)"
}

/// Last-EXECUTED label from a finished run only — never from the
/// next-run recommendation. `lastChoice`/`lastSucceeded` are the
/// observation Workspace recorded for that run (`lastTiming`, built
/// from the choice actually attempted after any source fallback,
/// paired with the finished run's policy, so an internal CPU retry
/// shows its final policy). It is used only when it succeeded and its
/// policy matches this report. `RunReport` alone carries no engine:
/// its worker branch (`predictions == 0`) serves source, hybrid, and
/// other tasks alike, so without a matching recorded choice only the
/// executed policy is claimed. `predictions > 0` can only come from
/// the native Core ML branch.
func lastExecutedLabel(predictions: Int, policy: ComputePolicy,
                       lastChoice: EngineChoice?, lastSucceeded: Bool) -> String {
    if let lastChoice, lastSucceeded, lastChoice.policy == policy {
        return "Last executed · \(lastChoice.title)"
    }
    if predictions > 0 {
        return "Last executed · Core ML · \(policy.title)"
    }
    return "Last executed policy · \(policy.title) · executed engine not recorded in run report"
}

/// Warning for a Core ML package that has not passed validation, for
/// both the `full` and `legacy` statuses. Other statuses return nil
/// and keep their own distinct lines in the view; the wording reuses
/// `LocalModel.statusLabel` rather than inventing a parallel label.
func unvalidatedPackageWarning(status: String, statusLabel: String, validated: Bool) -> String? {
    guard (status == "full" || status == "legacy"), !validated else { return nil }
    return "\(statusLabel) package, but it has not passed validation against the source runtime."
}

struct InferenceView: View {
    @Bindable var workspace: Workspace
    let model: LocalModel

    private static let hardware: String = {
        let devices = MLModel.availableComputeDevices.map { device in
            switch device {
            case .cpu: return "CPU"
            case .gpu: return "GPU"
            case .neuralEngine(let engine): return "\(engine.totalCoreCount)-core Neural Engine"
            @unknown default: return "Other"
            }
        }
        return devices.joined(separator: " · ")
    }()

    var body: some View {
        let details = model.details
        VStack(alignment: .leading, spacing: 6) {
            Text(details.displayName).font(.largeTitle.bold()).lineLimit(2).truncationMode(.middle)
                .help(details.repository)
            Label([details.task.title, details.task.requiresMedia ? nil : "\(details.length) tokens", details.formatName].compactMap { $0 }.joined(separator: "   ·   "),
                  systemImage: details.task.symbol).foregroundStyle(.secondary)
        }

        Text(model.validated ? "Saved package passed limited CPU source checks" : "No validated Core ML conversion")
            .font(.callout).foregroundStyle(.secondary)
        Label(model.statusLabel, systemImage: model.statusSymbol)
            .font(.callout).foregroundStyle(model.statusTint)
        if model.isBlocked {
            Text("Blocked records stay in the library for diagnostics and cannot run, benchmark, or export as Core ML.\(model.diagnostic.map { " \($0)" } ?? "")")
                .foregroundStyle(.orange).fixedSize(horizontal: false, vertical: true).textSelection(.enabled)
        } else if model.status == "alternative" {
            Text("Alternative runtime only. Running the retained source is not a Core ML conversion.")
                .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true).textSelection(.enabled)
        }
        if let diagnostic = model.diagnostic, !model.isBlocked {
            Label(diagnostic, systemImage: model.validated ? "info.circle" : "exclamationmark.triangle").foregroundStyle(.secondary).textSelection(.enabled)
        }
        if model.status == "hybrid" { Text("Partial Core ML conversion; additional local computation is required.").foregroundStyle(.secondary) }
        if let warning = unvalidatedPackageWarning(status: model.status, statusLabel: model.statusLabel, validated: model.validated) {
            Label(warning, systemImage: "exclamationmark.triangle")
                .foregroundStyle(.orange).fixedSize(horizontal: false, vertical: true).textSelection(.enabled)
        }
        if model.status == "blocked" || model.status == "alternative" || !model.hasSource {
            Button("Retry import") { workspace.retryImport() }.disabled(workspace.busy)
        }
        VStack(alignment: .leading, spacing: 14) {
            if details.task.requiresMedia {
                HStack {
                    Button(details.task.isAudio ? "Choose audio…" : "Choose image…") { chooseMedia() }
                    Text(workspace.media?.lastPathComponent ?? "No file selected").foregroundStyle(.secondary)
                    if workspace.media != nil { Button("Remove") { workspace.media = nil }.buttonStyle(.link) }
                }
            }
            if !details.task.requiresMedia || details.task == .imageText {
            HStack {
                Text(details.task == .generation ? "Prompt" : "Input text").font(.headline)
                Spacer()
                Button("Try an example") { fillExample() }.buttonStyle(.link)
            }
            TextField("Enter text to run locally", text: $workspace.text, axis: .vertical)
                .lineLimit(3...8).textFieldStyle(.roundedBorder).controlSize(.large)
            if details.task == .embedding {
                TextField("Optional second text for cosine similarity", text: $workspace.comparison, axis: .vertical)
                    .lineLimit(2...6).textFieldStyle(.roundedBorder).controlSize(.large)
            }
            }
            if details.task.generates && details.family != "clip" {
                Stepper("Max new tokens  \(workspace.tokenLimit)", value: $workspace.tokenLimit, in: 1...512)
                    .fixedSize()
            }
            if !Self.hardware.isEmpty {
                Label("Available to Core ML (availability only; not necessarily used by the next run)    \(Self.hardware)", systemImage: "cpu")
                    .font(.callout).foregroundStyle(.secondary)
            }
            if !model.isBlocked {
                Text(nextRunSelectionLabel(choice: workspace.recommendation, routingReason: workspace.routingReason))
                    .font(.callout).foregroundStyle(.secondary)
            }
        }
        .disabled(workspace.busy)

        ActionRow(workspace: workspace, title: "Run inference", icon: "play.fill",
                  enabled: model.isRunnable && (!details.task.requiresMedia || workspace.media != nil) && (details.task.requiresMedia && details.task != .imageText || !workspace.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty),
                  action: workspace.predict)
        if !workspace.partialText.isEmpty && workspace.report == nil {
            VStack(alignment: .leading) { Text("Output").font(.title2.bold()); Text(workspace.partialText).textSelection(.enabled) }
        }
        if let report = workspace.report {
            ResultView(report: report,
                       lastExecutedChoice: workspace.lastTiming?.choice,
                       lastExecutedSucceeded: workspace.lastTiming?.succeeded ?? false)
        }
        PerformanceView(workspace: workspace, model: model).disabled(workspace.busy || model.isBlocked)
    }

    private func chooseMedia() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = false
        panel.allowedContentTypes = model.details.task.isAudio ? [.audio] : [.image]
        if panel.runModal() == .OK { workspace.media = panel.url }
    }

    private func fillExample() {
        switch model.details.task {
        case .imageClassification, .audioClassification, .speechRecognition: workspace.text = ""
        case .imageText: workspace.text = "Describe the image."
        case .embedding:
            workspace.text = "The dog chased a ball."
            workspace.comparison = "A puppy ran after a toy."
        case .classification:
            workspace.text = "The movie was delightful."
        case .generation:
            workspace.text = "Once upon a time"
        }
    }
}

struct ResultView: View {
    let report: RunReport
    /// The choice Workspace recorded for the last finished run (its
    /// `lastTiming` observation). Used only when that run succeeded and
    /// its policy matches this report; see `lastExecutedLabel`.
    var lastExecutedChoice: EngineChoice? = nil
    var lastExecutedSucceeded: Bool = false
    @State private var showVector = false

    var body: some View {
        Divider()
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Output").font(.title2.bold())
                Spacer()
                Button {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(report.output.text, forType: .string)
                } label: { Label("Copy output", systemImage: "doc.on.doc") }
            }
            switch report.output {
            case .embedding(let vector, let similarity):
                if let similarity {
                    HStack(alignment: .firstTextBaseline) {
                        Text(similarity, format: .number.precision(.fractionLength(4))).font(.title.monospacedDigit())
                        Text("Cosine similarity").foregroundStyle(.secondary)
                    }
                }
                DisclosureGroup("\(vector.count)-dimensional embedding", isExpanded: $showVector) {
                    ScrollView {
                        Text(report.output.text).font(.system(.caption, design: .monospaced))
                            .textSelection(.enabled)
                    }.frame(maxHeight: 160)
                }
            case .classification(let scores):
                ForEach(Array(scores.prefix(10).enumerated()), id: \.offset) { _, score in
                    VStack(alignment: .leading, spacing: 3) {
                        HStack {
                            Text(score.label).textSelection(.enabled)
                            Spacer()
                            Text(score.probability, format: .percent.precision(.fractionLength(2))).monospacedDigit()
                        }
                        ProgressView(value: score.probability)
                    }
                }
                if scores.count > 10 { Text("Showing 10 of \(scores.count) labels. Copy output for all scores.") }
            case .generation(let text, let count, let stop):
                Text(text.isEmpty ? "No text generated." : text).textSelection(.enabled)
                if count > 0 { Text("\(count) new tokens · \(stop)").foregroundStyle(.secondary) }
            }
            Divider()
            VStack(alignment: .leading, spacing: 5) {
                let ms = report.elapsedMilliseconds.formatted(.number.precision(.fractionLength(2)))
                Text(lastExecutedLabel(predictions: report.predictions, policy: report.policy,
                                       lastChoice: lastExecutedChoice, lastSucceeded: lastExecutedSucceeded))
                    .fontWeight(.medium)
                Text(report.predictions == 0 ? "\(ms) ms in worker" : "\(ms) ms in Core ML   ·   \(report.inputTokens) input tokens")
                Text(plannedPlanLabel(report.plan)).foregroundStyle(.secondary)
                if let fallback = report.fallback {
                    Label(fallback, systemImage: "exclamationmark.triangle")
                        .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                }
            }
            .font(.callout).textSelection(.enabled)
        }
    }
}
