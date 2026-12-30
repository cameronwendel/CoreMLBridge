import AppKit
import BridgeKit
import SwiftUI

@main
enum BridgeEntry {
    @MainActor static func main() async {
        if let status = await TextPolicyWorker.runIfRequested() { exit(status) }
        BridgeApp.main()
    }
}

@MainActor
struct BridgeApp: App {
    @State private var workspace = Workspace()
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate

    var body: some Scene {
        Window("CoreMLBridge", id: "main") {
            Workbench(workspace: workspace)
                .frame(minWidth: 850, minHeight: 570)
                .onAppear { workspace.startScheduler() }
                .onDisappear { workspace.stopScheduler(); workspace.cancel() }
        }
        .defaultSize(width: 1040, height: 740)
        .commands {
            CommandGroup(after: .newItem) {
                Button("New Conversion") { workspace.select(.convert) }
                    .keyboardShortcut("n")
                Button("Open Transformers Folder…") {
                    if let folder = chooseLocation("Open Transformers folder") { workspace.useFolder(folder) }
                }
                .keyboardShortcut("o")
                .disabled(workspace.busy)
            }
        }

        Settings {
            SettingsView(workspace: workspace)
        }
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        // Give the SwiftPM executable the same foreground behavior as the .app.
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}

@MainActor
func chooseLocation(_ title: String, directory: Bool = true) -> URL? {
    let panel = NSOpenPanel()
    panel.title = title
    panel.prompt = "Choose"
    panel.canChooseFiles = !directory
    panel.canChooseDirectories = directory
    panel.canCreateDirectories = directory
    panel.resolvesAliases = false
    panel.showsHiddenFiles = !directory
    return panel.runModal() == .OK ? panel.url : nil
}

extension ModelTask {
    var symbol: String {
        switch self {
        case .imageClassification: return "photo"
        case .audioClassification, .speechRecognition: return "waveform"
        case .imageText: return "photo.on.rectangle"
        case .embedding: return "point.3.connected.trianglepath.dotted"
        case .classification: return "tag"
        case .generation: return "text.alignleft"
        }
    }
}

extension LocalModel {
    var statusSymbol: String {
        switch status {
        case "full": return "checkmark.seal.fill"
        case "legacy": return "clock.arrow.circlepath"
        case "hybrid": return "puzzlepiece.extension.fill"
        case "alternative": return "arrow.triangle.2.circlepath"
        case "blocked": return "exclamationmark.octagon.fill"
        default: return "questionmark.circle"
        }
    }

    var statusTint: Color {
        switch status {
        case "full": return .green
        case "blocked": return .orange
        default: return .secondary
        }
    }
}

extension ModelDetails {
    var formatName: String {
        switch format {
        case "mlprogram": return precision.map { $0 == "float32" ? "ML Program · FP32" : "ML Program · FP16" } ?? "ML Program"
        case "needs-tools": return "Full converter required"
        case "alternative": return "Local source"
        case "blocked": return "Conversion blocked"
        default: return format.hasSuffix("-direct") ? "Neural network · FP32" : format
        }
    }

    var shortRevision: String { String(revision.prefix(10)) }
}

struct Workbench: View {
    @Bindable var workspace: Workspace

    var body: some View {
        NavigationSplitView {
            List(selection: Binding<Selection?>(
                get: { workspace.browsingSelection ?? workspace.selection },
                set: { if let item = $0 { workspace.select(item) } }
            )) {
                Label("New conversion", systemImage: "plus.circle")
                    .tag(Selection.convert)
                    .padding(.vertical, 4)
                Section("Local models") {
                    if workspace.models.isEmpty && workspace.libraryDiagnostics.isEmpty {
                        Text("Converted models will appear here.")
                            .font(.callout).foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    ForEach(workspace.models) { model in
                        Label {
                            VStack(alignment: .leading, spacing: 3) {
                                Text(model.details.displayName).lineLimit(1).truncationMode(.middle)
                                Text("\(model.details.task.title) · \(model.details.length)")
                                    .font(.caption).foregroundStyle(.secondary)
                                Label(model.statusLabel, systemImage: model.statusSymbol)
                                    .font(.caption2).foregroundStyle(model.statusTint).lineLimit(1)
                            }
                        } icon: {
                            Image(systemName: model.details.task.symbol)
                        }
                        .padding(.vertical, 3)
                        .tag(Selection.model(model.id))
                        .help("\(model.details.repository)\n\(model.folder.lastPathComponent)")
                        .contextMenu {
                            Button("Show in Finder") { reveal(model) }
                        }
                    }
                }
                if !workspace.libraryDiagnostics.isEmpty {
                    Section("Blocked / unreadable records") {
                        ForEach(workspace.libraryDiagnostics) { diagnostic in
                            VStack(alignment: .leading, spacing: 3) {
                                Label(diagnostic.folder.lastPathComponent, systemImage: "exclamationmark.octagon.fill")
                                    .font(.callout).foregroundStyle(.orange)
                                    .lineLimit(1).truncationMode(.middle)
                                Text(diagnostic.message)
                                    .font(.caption2).foregroundStyle(.secondary)
                                    .fixedSize(horizontal: false, vertical: true)
                                    .help(diagnostic.message)
                            }
                            .padding(.vertical, 3)
                            .contextMenu {
                                Button("Show in Finder") { reveal(diagnostic.folder) }
                            }
                        }
                    }
                }
            }
            .navigationSplitViewColumnWidth(min: 196, ideal: 236, max: 330)
            .safeAreaInset(edge: .bottom, spacing: 0) {
                VStack(spacing: 0) {
                    Divider()
                    HStack {
                        SettingsLink { Label("Settings", systemImage: "gearshape") }
                        Spacer()
                        Button { workspace.refresh() } label: {
                            Label("Refresh models", systemImage: "arrow.clockwise").labelStyle(.iconOnly)
                        }
                        .keyboardShortcut("r").disabled(workspace.busy)
                        .help("Refresh local models")
                    }
                    .buttonStyle(.borderless).padding(14)
                }
            }
        } detail: {
            ScrollView {
                VStack(alignment: .leading, spacing: 22) {
                    // Diagnostics first: a failed conversion's recovery actions
                    // must be visible without scrolling past the form.
                    ActivityView(workspace: workspace)
                    if let browsed = workspace.browsingSelection {
                        BrowsePreview(selection: browsed, models: workspace.models)
                    } else if let model = workspace.selectedModel {
                        InferenceView(workspace: workspace, model: model)
                    } else {
                        ConversionView(workspace: workspace)
                    }
                }
                .padding(30)
                .frame(maxWidth: 880, alignment: .leading)
                .frame(maxWidth: .infinity)
            }
            .id(workspace.browsingSelection ?? workspace.selection)
            .background(Color(nsColor: .windowBackgroundColor))
            .navigationTitle(workspace.browsingSelection == nil ? (workspace.selectedModel == nil ? "Convert" : "Run model") : "Browse")
            .toolbar {
                if workspace.browsingSelection == nil, let model = workspace.selectedModel {
                    Button { export(model) } label: { Label("Export Core ML", systemImage: "square.and.arrow.up") }
                        .disabled(workspace.busy || !model.validated || model.components.isEmpty || model.isBlocked)
                    Button { reveal(model) } label: { Label("Show in Finder", systemImage: "folder") }
                        .help("Show the exported Core ML package in Finder")
                }
            }
        }
    }

    private func export(_ model: LocalModel) {
        let panel = NSSavePanel()
        panel.title = "Export Core ML"
        panel.nameFieldStringValue = model.details.displayName + "-export"
        panel.canCreateDirectories = true
        if panel.runModal() == .OK, let url = panel.url { workspace.export(to: url) }
    }

    private func reveal(_ model: LocalModel) {
        NSWorkspace.shared.activateFileViewerSelecting([model.components.first.map { model.folder.appendingPathComponent($0) } ?? model.folder])
    }

    private func reveal(_ folder: URL) {
        NSWorkspace.shared.activateFileViewerSelecting([folder])
    }
}

struct ActivityView: View {
    let workspace: Workspace
    @State private var showLog = false

    var body: some View {
        if let error = workspace.error {
            Label {
                Text(error).textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
            } icon: {
                Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange)
            }
            HStack(spacing: 16) {
                Button("Copy diagnostic") {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(error, forType: .string)
                }
                SettingsLink { Text("Settings…") }
            }
        }
        if !workspace.messages.isEmpty {
            DisclosureGroup(isExpanded: $showLog) {
                Text(workspace.messages.joined(separator: "\n"))
                    .font(.system(.caption, design: .monospaced))
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .textSelection(.enabled)
                    .padding(.top, 6)
            } label: {
                Text("Activity").fontWeight(.medium)
            }
            .foregroundStyle(.secondary)
        }
    }
}

struct ActionRow: View {
    let workspace: Workspace
    let title: String
    let icon: String
    let enabled: Bool
    let action: () -> Void

    var body: some View {
        HStack(spacing: 10) {
            if let operation = workspace.operation {
                ProgressView().controlSize(.small)
                Text(workspace.cancelling ? "Cancelling…" : workspace.messages.last ?? operation.rawValue)
                    .lineLimit(2).truncationMode(.middle)
                Spacer()
                Button("Cancel") { workspace.cancel() }
                    .keyboardShortcut(.cancelAction).disabled(workspace.cancelling)
            } else {
                Spacer()
                Button(action: action) { Label(title, systemImage: icon) }
                    .buttonStyle(.borderedProminent).controlSize(.large)
                    .keyboardShortcut(.return, modifiers: .command)
                    .disabled(!enabled)
            }
        }
    }
}

struct SettingsView: View {
    @Bindable var workspace: Workspace
    @State private var confirmInstall = false

    var body: some View {
        Form {
            Section {
                if Bundle.main.bundleURL.pathExtension == "app" {
                    Button("Install full converter…") { confirmInstall = true }
                        .disabled(workspace.installingRuntime)
                    if workspace.installingRuntime { ProgressView().controlSize(.small) }
                    if let message = workspace.installationMessage {
                        Text(message).font(.callout).textSelection(.enabled)
                    }
                }
                location(workspace.python, "Python interpreter", directory: false, apply: workspace.setPython)
            } header: {
                Text("Converter")
            } footer: {
                Text("Install the full converter or choose an existing Python interpreter. The app stores its managed environment in Application Support.")
            }
            Section("Optimization") {
                OptimizationSettingsView(settings: $workspace.optimizationSettings)
                Stepper("Experiment budget: \(workspace.budgetGB) GB", value: $workspace.budgetGB, in: 1...1024)
                Text(workspace.backgroundStatus).foregroundStyle(.secondary)
            }
            Section {
                location(workspace.library, "Models folder", directory: true, apply: workspace.setLibrary)
            } footer: {
                Text("Changing folders switches the library. Existing models stay in their original folder.")
            }
        }
        .formStyle(.grouped)
        .frame(width: 680, height: 700)
        .disabled(workspace.busy || workspace.installingRuntime)
        .confirmationDialog("Install the full converter?", isPresented: $confirmInstall) {
            Button("Download and install") { workspace.installRuntime() }
            Button("Cancel", role: .cancel) { }
        } message: {
            Text("Downloads Python and the locked converter packages over the internet. This can require several GB of disk space. No model weights are downloaded. The installation is stored in your Application Support folder.")
        }
    }

    private func location(_ url: URL, _ title: String, directory: Bool, apply: @escaping (URL?) -> Void) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(title).fontWeight(.medium)
                Spacer()
                Button("Reset") { apply(nil) }
                Button("Choose…") {
                    if let choice = chooseLocation(title, directory: directory) { apply(choice) }
                }
            }
            Text(url.path).font(.callout).foregroundStyle(.secondary).textSelection(.enabled)
        }
    }
}

/// Read-only browsing keeps the running operation's model and profile intact.
private struct BrowsePreview: View {
    let selection: Selection
    let models: [LocalModel]

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            if case .model(let url) = selection, let model = models.first(where: { $0.id == url }) {
                Text(model.details.displayName).font(.title)
                Text(model.details.repository)
                Text("\(model.details.task.title) · \(model.details.length) · \(model.statusLabel)")
            } else {
                Text("New conversion").font(.title)
            }
            Text("Browsing while the current operation continues. The operation view returns when it finishes.")
                .foregroundStyle(.secondary)
        }
    }
}
