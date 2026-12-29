import BridgeKit
import SwiftUI

struct PerformanceView: View {
    @Bindable var workspace: Workspace
    let model: LocalModel

    var body: some View {
        GroupBox("Performance and optimization") {
            VStack(alignment: .leading, spacing: 12) {
                HStack {
                    Picker("Goal", selection: $workspace.performance.goal) {
                        ForEach(PerformanceGoal.options, id: \.self) { goal in Text(goal.title).tag(goal) }
                    }.fixedSize()
                    if workspace.performance.goal == .balanced && model.details.task.generates {
                        Stepper("First text target: \(workspace.performance.target, specifier: "%.1f") s", value: $workspace.performance.target, in: 0.1...30, step: 0.1).fixedSize()
                    }
                    Spacer()
                }
                Toggle("Choose engine automatically", isOn: $workspace.automatic)
                if !workspace.automatic {
                    HStack {
                        Text("Locked engine")
                        Menu(workspace.performance.profile.manualLock?.title ?? "Choose configuration") {
                            if !model.components.isEmpty {
                                ForEach(ComputePolicy.allCases, id: \.self) { policy in
                                    Button("Core ML · \(policy.title)") { workspace.setLock(EngineChoice(engine: "coreml", policy: policy)) }
                                }
                            }
                            if model.hasSource {
                                Button("PyTorch · CPU") { workspace.setLock(EngineChoice(engine: "source", policy: .cpuOnly)) }
                            }
                        }
                    }
                    Text("A locked configuration stays selected if it fails.").font(.caption).foregroundStyle(.secondary)
                }
                HStack {
                    Picker("Precision", selection: Binding<String?>(get: { workspace.performance.selectedPrecision }, set: { workspace.setPrecision($0) })) {
                        Text("Original").tag(Optional<String>.none)
                        ForEach(workspace.performance.variants.keys.sorted(), id: \.self) { key in Text(key).tag(Optional(key)) }
                    }.fixedSize()
                    if let recommendation = workspace.recommendation { Text((workspace.automatic ? "Recommended · " : "Locked · ") + recommendation.title).foregroundStyle(.secondary) }
                    Spacer()
                }
                HStack {
                    Button("Quick benchmark") { workspace.quickBenchmark() }.disabled(workspace.busy)
                    Button("Optimize now") { workspace.optimizeNow() }.disabled(workspace.busy)
                    Button("Reset measurements") { workspace.resetMeasurements() }.disabled(workspace.busy)
                }
                Text(workspace.routingReason).font(.caption).foregroundStyle(.secondary)
                Button("Forget shared learning") { workspace.resetSharedLearning() }
                    .disabled(workspace.busy)
                    .help("Clear cross-model estimates while keeping per-model measurements and manual locks.")
                Text(workspace.backgroundStatus).font(.callout).foregroundStyle(.secondary)
                if let latest = workspace.lastTiming {
                    Text("Last request · \(latest.choice.title) · \(Int(latest.completionMilliseconds)) ms" + (latest.firstVisibleMilliseconds.map { " · first UI update \(Int($0)) ms" } ?? ""))
                        .font(.callout)
                }
                if let report = workspace.currentBenchmark {
                    Divider()
                    Text("Benchmark · \(report.workload)").font(.headline)
                    if report.results.filter(\.qualified).count == 1 {
                        Text("Only one configuration qualified. The comparison is provisional.")
                    } else if !report.results.contains(where: \.qualified) {
                        Text("No validated winner for this comparison.").foregroundStyle(.secondary)
                    }
                    Text("Last update · \(report.createdAt, style: .date) · Idle checks can retain earlier rows.").font(.caption).foregroundStyle(.secondary)
                    ForEach(Array(report.results.enumerated()), id: \.offset) { _, row in
                        VStack(alignment: .leading, spacing: 3) {
                            BenchmarkTiming(row: row)
                            if let first = row.firstReadyMilliseconds { Text("First text ready · \(first, specifier: "%.0f") ms (not visible latency)").font(.caption) }
                            Text(row.quality + " · " + row.plan).font(.caption).foregroundStyle(.secondary)
                        }
                    }
                    ForEach(Array(report.failures.enumerated()), id: \.offset) { _, failure in
                        Label("\(failure.engine) · \(failure.policy.title): \(failure.message)", systemImage: "exclamationmark.triangle")
                            .font(.caption).foregroundStyle(.orange).textSelection(.enabled)
                    }
                } else {
                    Text("No benchmark results yet.").foregroundStyle(.secondary)
                }
                if !workspace.performance.attempted.isEmpty {
                    DisclosureGroup("Optimization attempts") {
                        ForEach(workspace.performance.attempted.keys.sorted(), id: \.self) { key in
                            Text("\(key): \(workspace.performance.attempted[key] ?? "")").font(.caption).textSelection(.enabled)
                        }
                    }
                }
                Text("Neural Engine activity is unverified unless a runtime trace confirms it. Compute plans do not prove execution.")
                    .font(.caption).foregroundStyle(.secondary)
            }.frame(maxWidth: .infinity, alignment: .leading).padding(6)
        }
    }
}


private struct BenchmarkTiming: View {
    let row: BenchmarkResult
    var body: some View {
        Text("\(row.choice.title) · initial \(row.coldMilliseconds, specifier: "%.1f") ms").fontWeight(.medium)
        if let low = row.warmMilliseconds.min(), let high = row.warmMilliseconds.max() {
            Text("Median \(row.medianMilliseconds, specifier: "%.1f") ms · range \(low, specifier: "%.1f")–\(high, specifier: "%.1f") ms · \(row.warmMilliseconds.count) repeats")
                .font(.caption.monospacedDigit())
            if row.outputItems > 1 && row.medianMilliseconds > 0 {
                Text("\(1000 * Double(row.outputItems) / row.medianMilliseconds, specifier: "%.1f") tokens/s including preparation")
                    .font(.caption.monospacedDigit())
            }
        }
    }
}
