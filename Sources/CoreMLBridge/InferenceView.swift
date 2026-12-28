import AppKit
import BridgeKit
import CoreML
import SwiftUI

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
            Label("\(details.task.title)   ·   \(details.length) tokens   ·   \(details.formatName)",
                  systemImage: details.task.symbol).foregroundStyle(.secondary)
        }

        VStack(alignment: .leading, spacing: 14) {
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
            HStack {
                Picker("Compute", selection: $workspace.policy) {
                    ForEach(ComputePolicy.allCases, id: \.self) { choice in Text(choice.title).tag(choice) }
                }
                .fixedSize()
                .help("Core ML chooses where each operation runs within the allowed devices.")
                Spacer()
                if details.task == .generation {
                    Stepper("Max new tokens  \(workspace.tokenLimit)", value: $workspace.tokenLimit, in: 1...512)
                        .fixedSize()
                }
            }
            if workspace.policy == .requireANEPlan {
                Text("Requires at least one planned Neural Engine operation. CPU-only retries are disabled.")
                    .font(.callout).foregroundStyle(.secondary)
            }
            if !Self.hardware.isEmpty {
                Label("Available to Core ML    \(Self.hardware)", systemImage: "cpu")
                    .font(.callout).foregroundStyle(.secondary)
            }
        }
        .disabled(workspace.busy)

        ActionRow(workspace: workspace, title: "Run inference", icon: "play.fill",
                  enabled: !workspace.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                  action: workspace.predict)
        if let report = workspace.report {
            ResultView(report: report)
        }
    }

    private func fillExample() {
        switch model.details.task {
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
                Text("\(count) new tokens · \(stop)").foregroundStyle(.secondary)
            }
            Divider()
            VStack(alignment: .leading, spacing: 5) {
                let ms = report.elapsedMilliseconds.formatted(.number.precision(.fractionLength(2)))
                Text("\(ms) ms in Core ML   ·   \(report.inputTokens) input tokens   ·   \(report.policy.title)")
                    .fontWeight(.medium)
                Text(report.plan).foregroundStyle(.secondary)
                if let fallback = report.fallback {
                    Label(fallback, systemImage: "exclamationmark.triangle")
                        .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                }
            }
            .font(.callout).textSelection(.enabled)
        }
    }
}
