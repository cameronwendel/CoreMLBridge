import BridgeKit
import SwiftUI

private enum PrecisionSelection: Hashable {
    case automatic
    case pinned(String?)
}

/// Label a compute-plan summary at the Planned evidence level. A plan reports
/// preferred devices only; it never proves Neural Engine execution, so the
/// text must say so wherever the raw plan string is shown.
func plannedPlanLabel(_ plan: String) -> String {
    plan.isEmpty
        ? "No compute plan reported; Planned evidence is unavailable."
        : "Planned preferred devices (not verified Neural Engine execution): \(plan)"
}

/// Hardware evidence describes placement claims, independently of benchmark timing.
func hardwareEvidenceLabel(_ evidence: HardwareEvidence?) -> String {
    guard let evidence else { return "Hardware evidence unavailable for this saved benchmark." }
    return "Hardware evidence · \(evidence.level.rawValue.capitalized) · \(evidence.reason)"
}

/// Last-run label from the observation Workspace recorded for the most
/// recent finished attempt (`lastTiming`, set by `Workspace.observe`
/// from the choice attempted and, on success, the finished run's
/// policy). A succeeded run is labeled executed; a failed attempt is
/// labeled attempted and failed, never executed. This is deliberately
/// distinct from the next-run selection shown above it.
func lastMeasuredLabel(_ latest: PerformanceObservation) -> String {
    let timing = "· \(Int(latest.completionMilliseconds)) ms"
        + (latest.firstVisibleMilliseconds.map { " · first UI update \(Int($0)) ms" } ?? "")
    return latest.succeeded
        ? "Last executed · \(latest.choice.title) \(timing)"
        : "Last attempted · \(latest.choice.title) · failed \(timing)"
}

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
                            ForEach(workspace.activeModel?.extraEngines ?? [], id: \.self) { engine in
                                ForEach(ComputePolicy.allCases, id: \.self) { policy in
                                    let choice = EngineChoice(engine: engine, policy: policy)
                                    Button(choice.title) { workspace.setLock(choice) }
                                }
                            }
                            if model.hasSource {
                                Button("PyTorch · CPU") { workspace.setLock(EngineChoice(engine: "source", policy: .cpuOnly)) }
                            }
                        }
                    }
                    if workspace.manualSelectionPending {
                        Text("Choose a configuration before running.").foregroundStyle(.orange)
                    }
                    Text("A locked configuration stays selected if it fails.").font(.caption).foregroundStyle(.secondary)
                }
                HStack {
                    Picker("Precision", selection: Binding<PrecisionSelection>(
                        get: {
                            workspace.performance.precisionPinned == true
                                ? .pinned(workspace.performance.selectedPrecision) : .automatic
                        },
                        set: { selection in
                            switch selection {
                            case .automatic: workspace.useAutomaticPrecision()
                            case .pinned(let name): workspace.setPrecision(name)
                            }
                        })) {
                        Text("Automatic").tag(PrecisionSelection.automatic)
                        Text("Original").tag(PrecisionSelection.pinned(nil))
                        ForEach(workspace.performance.variants.keys.sorted(), id: \.self) { key in
                            Text(key).tag(PrecisionSelection.pinned(key))
                        }
                    }.fixedSize()
                    if workspace.performance.precisionPinned != true {
                        Text(workspace.performance.selectedPrecision ?? "Original").foregroundStyle(.secondary)
                    }
                    if let recommendation = workspace.recommendation { Text(recommendationText(recommendation)).foregroundStyle(.secondary) }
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
                Toggle("Pause background optimization", isOn: $workspace.optimizationSettings.paused)
                if let latest = workspace.lastTiming {
                    Text(lastMeasuredLabel(latest))
                        .font(.callout)
                }
                if let report = workspace.currentBenchmark {
                    Divider()
                    Text("Measured benchmark · \(report.workload)").font(.headline)
                    Text("Timings in this section are measured on this Mac for this fixture. Estimated values elsewhere are labeled predicted; targets are labeled target.")
                        .font(.caption).foregroundStyle(.secondary)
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
                            Text(row.quality).font(.caption).foregroundStyle(.secondary)
                            Text(hardwareEvidenceLabel(row.hardwareEvidence)).font(.caption).foregroundStyle(.secondary)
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
                Text("Hardware evidence does not establish Neural Engine execution; a runtime trace is needed to confirm it.")
                    .font(.caption).foregroundStyle(.secondary)
            }.frame(maxWidth: .infinity, alignment: .leading).padding(6)
        }
    }

    /// Label a next-run selection by where it came from: a manual lock,
    /// a measurement on this (or a similar) workload, or a prediction
    /// from similar workloads. Predictions are never presented as
    /// measurements, and none of these labels claim anything executed.
    private func recommendationText(_ choice: EngineChoice) -> String {
        switch workspace.recommendationBasis {
        case .manualLock: return "Next-run selection · Locked · " + choice.title
        case .measured: return "Next-run selection · Measured recommendation · " + choice.title
        case .predicted: return "Next-run selection · Predicted recommendation · " + choice.title
        case .unavailable: return "Next-run selection · Recommendation (evidence basis unavailable) · " + choice.title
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
