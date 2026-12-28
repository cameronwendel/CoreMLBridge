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
                Text("ML Program · FP16").tag("mlprogram")
                Text("Neural network · FP32").tag("direct")
            }
            .fixedSize()
            .help("Automatic uses ML Program when the full converter is installed. Smaller models can also use the lightweight exporter.")
            Text("Use unquantized safetensors and a fast tokenizer. The full converter checks installed Transformers implementations for compatible text models.")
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
            }
        }

        if !workspace.configured || workspace.preview?.format == "needs-tools" {
            HStack {
                Label("Run scripts/setup.sh in the project or choose a configured Python interpreter.",
                      systemImage: "wrench.and.screwdriver")
                    .fixedSize(horizontal: false, vertical: true)
                Spacer()
                SettingsLink { Text("Settings…") }
            }
        }

        let checked = workspace.preview != nil
        ActionRow(workspace: workspace, title: checked ? "Convert to Core ML" : "Check model",
                  icon: checked ? "arrow.down.doc" : "magnifyingglass",
                  enabled: workspace.configured && workspace.preview?.format != "needs-tools"
                      && !workspace.source.source.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty) {
            if checked { workspace.convert() } else { workspace.inspect() }
        }
    }

    private func example(_ name: String, _ repository: String) -> some View {
        Button(name) {
            workspace.source = ModelSource(source: repository, length: workspace.source.length)
        }
    }
}
