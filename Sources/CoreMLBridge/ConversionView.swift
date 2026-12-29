import AppKit
import BridgeKit
import SwiftUI

struct ConversionView: View {
    @Bindable var workspace: Workspace

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Convert a model").font(.largeTitle.bold())
            Text("Check compatibility before downloading weights. Exports stay on this Mac.")
                .foregroundStyle(.secondary)
        }

        VStack(alignment: .leading, spacing: 16) {
            Picker("Source", selection: Binding(
                get: { workspace.source.local },
                set: { local in
                    workspace.source = ModelSource(source: "", local: local, length: workspace.source.length)
                }
            )) {
                Text("Hugging Face").tag(false)
                Text("Local folder").tag(true)
            }
            .labelsHidden().pickerStyle(.segmented).frame(width: 270)

            if workspace.source.local {
                HStack {
                    TextField("Folder containing config.json", text: $workspace.source.source)
                        .textFieldStyle(.roundedBorder).controlSize(.large)
                    Button("Choose…") {
                        if let folder = chooseLocation("Choose a Transformers model folder") {
                            workspace.useFolder(folder)
                        }
                    }
                }
            } else {
                HStack {
                    TextField("owner/model or huggingface.co URL", text: $workspace.source.source)
                        .textFieldStyle(.roundedBorder).controlSize(.large)
                    Menu("Examples") {
                        example("MiniLM · Embeddings", "sentence-transformers/all-MiniLM-L6-v2")
                        example("DistilBERT · Sentiment", "distilbert/distilbert-base-uncased-finetuned-sst-2-english")
                        example("GPT-2 · Generation", "openai-community/gpt2")
                    }
                    .fixedSize()
                }
                HStack(spacing: 20) {
                    TextField("Revision", text: $workspace.source.revision, prompt: Text("main"))
                        .textFieldStyle(.roundedBorder).frame(maxWidth: 228)
                    Toggle("Use saved Hugging Face login", isOn: $workspace.source.authenticated)
                        .help("Enable for a private or gated model accessible to your signed-in Hugging Face account.")
                }
            }
            Divider()
            HStack(spacing: 24) {
                Picker("Task", selection: $workspace.source.task) {
                    Text("Auto-detect").tag("auto")
                    ForEach(ModelTask.allCases, id: \.self) { task in Text(task.title).tag(task.rawValue) }
                }
                Picker("Context", selection: $workspace.source.length) {
                    ForEach([8, 16, 32, 64, 128, 256, 512], id: \.self) { n in Text("\(n) tokens").tag(n) }
                }
                .frame(width: 182)
            }
            Picker("Export format", selection: $workspace.source.exporter) {
                Text("Automatic").tag("auto")
                Text("ML Program").tag("mlprogram")
                Text("Neural network · FP32").tag("direct")
            }
            .fixedSize()
            .help("Automatic uses ML Program when the full converter is installed. Smaller models can also use the lightweight exporter.")
            Toggle("Build and test compatible KV cache and optimized layout packages",
                   isOn: $workspace.source.buildVariants)
                .help("Uses additional conversion time and disk space. The original remains available for comparison.")
            Text("Remote inspection contacts Hugging Face and may fetch configuration and shard index files. Review the required model files before conversion.")
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
        .disabled(workspace.busy)

        if let details = workspace.preview {
            GroupBox {
                Grid(alignment: .leading, horizontalSpacing: 22, verticalSpacing: 10) {
                    GridRow {
                        Text("Model").foregroundStyle(.secondary)
                        Text(details.repository).fontWeight(.medium)
                        Spacer(minLength: 0)
                        Text(details.shortRevision).font(.system(.callout, design: .monospaced))
                            .help(details.revision)
                    }
                    GridRow {
                        Text("Architecture").foregroundStyle(.secondary)
                        Text("\(details.family.uppercased()) · \(details.task.title)").gridCellColumns(3)
                    }
                    GridRow {
                        Text("Source weights").foregroundStyle(.secondary)
                        Text(details.sizeText).gridCellColumns(3)
                    }
                    GridRow {
                        Text("Core ML export").foregroundStyle(.secondary)
                        Text(details.formatName).gridCellColumns(3)
                    }
                }
                .padding(10).textSelection(.enabled)
                if let files = details.files, !files.isEmpty {
                    DisclosureGroup("Required files (\(files.count))") {
                        ForEach(files, id: \.self) { file in Text(file).font(.caption.monospaced()).textSelection(.enabled) }
                    }.padding(.horizontal, 10)
                }
            }
        }

        if !workspace.configured || workspace.preview?.format == "needs-tools" {
            HStack {
                Label("Install the full converter or choose a configured Python interpreter in Settings.",
                      systemImage: "wrench.and.screwdriver")
                    .fixedSize(horizontal: false, vertical: true)
                Spacer()
                SettingsLink { Text("Settings…") }
            }
        }

        if let details = workspace.preview, !workspace.source.local, (details.files ?? []).isEmpty {
            Text("The required file list is unavailable. Check the model again before approving a download.")
                .font(.callout).foregroundStyle(.orange)
        }

        if workspace.error != nil && workspace.operation == nil {
            Label("This attempt failed; the diagnostic is shown above. Fix the cause — for example edit the source, or choose a configured Python interpreter in Settings — then check the model again. Changing the source clears the previous preview and error.", systemImage: "wrench.and.screwdriver")
                .font(.callout).foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true).textSelection(.enabled)
        }

        let checked = workspace.preview != nil
        ActionRow(workspace: workspace, title: checked ? "Convert to Core ML" : "Check model",
                  icon: checked ? "arrow.down.doc" : "magnifyingglass",
                  enabled: workspace.configured && workspace.preview?.format != "needs-tools"
                      && !workspace.source.source.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                      && (!checked || workspace.source.local || !(workspace.preview?.files ?? []).isEmpty)) {
            if checked { approveConversion() } else { workspace.inspect() }
        }
    }

    private func approveConversion() {
        guard let details = workspace.preview else { return }
        guard !workspace.source.local else { workspace.convert(); return }
        let files = details.files ?? []
        let alert = NSAlert()
        alert.messageText = "Approve model files?"
        alert.informativeText = "Repository: \(details.repository)\nRevision: \(details.revision)\nSource weights: \(details.sizeText)\n\nFiles required for conversion (cached files will be reused):\n\(files.joined(separator: "\n"))"
        alert.addButton(withTitle: "Approve and convert")
        alert.addButton(withTitle: "Cancel")
        if alert.runModal() == .alertFirstButtonReturn { workspace.convert() }
    }

    private func example(_ name: String, _ repository: String) -> some View {
        Button(name) {
            workspace.source = ModelSource(source: repository, length: workspace.source.length)
        }
    }
}
