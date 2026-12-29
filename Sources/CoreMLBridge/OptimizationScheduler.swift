import AppKit
import BridgeKit
import CoreGraphics
import IOKit.ps

/// Calls the owner when eligibility changes; the owner starts/stops and checkpoints jobs.
@MainActor
final class OptimizationScheduler {
    var settings: OptimizationSettings { didSet { evaluate() } }
    var isBusy: () -> Bool
    var onChange: (String?) -> Void
    private var sleeping = false
    private var memoryPressure = false
    private var timer: Timer?
    private var observers: [NSObjectProtocol] = []
    private var pressureSource: DispatchSourceMemoryPressure?
    var manualSession = false

    init(settings: OptimizationSettings, isBusy: @escaping () -> Bool, onChange: @escaping (String?) -> Void) {
        self.settings = settings; self.isBusy = isBusy; self.onChange = onChange
        let center = NSWorkspace.shared.notificationCenter
        observers.append(center.addObserver(forName: NSWorkspace.willSleepNotification, object: nil, queue: .main) { [weak self] _ in
            Task { @MainActor in self?.sleeping = true; self?.evaluate() }
        })
        observers.append(center.addObserver(forName: NSWorkspace.didWakeNotification, object: nil, queue: .main) { [weak self] _ in
            Task { @MainActor in self?.sleeping = false; self?.evaluate() }
        })
        let source = DispatchSource.makeMemoryPressureSource(eventMask: [.normal, .warning, .critical], queue: .main)
        source.setEventHandler { [weak self, weak source] in
            guard let source else { return }
            Task { @MainActor in self?.memoryPressure = !source.data.contains(.normal); self?.evaluate() }
        }
        source.resume(); pressureSource = source
        timer = Timer.scheduledTimer(withTimeInterval: 10, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.evaluate() }
        }
        evaluate()
    }
    func evaluate(optimizeNow: Bool = false) {
        let power = IOPSCopyPowerSourcesInfo()?.takeRetainedValue()
        let source = power.flatMap { IOPSGetProvidingPowerSourceType($0)?.takeUnretainedValue() as String? }
        // Unknown power source fails closed.
        let plugged = source == (kIOPSACPowerValue as String)
        let thermal = ProcessInfo.processInfo.thermalState
        let context = OptimizationContext(pluggedIn: plugged,
            idleSeconds: CGEventSource.secondsSinceLastEventType(.combinedSessionState, eventType: CGEventType(rawValue: UInt32.max)!),
            busy: isBusy(), sleeping: sleeping, memoryPressure: memoryPressure,
            thermalPressure: thermal == .serious || thermal == .critical,
            lowPowerMode: ProcessInfo.processInfo.isLowPowerModeEnabled)
        let reason = OptimizationEligibility.reason(settings: settings, context: context, optimizeNow: optimizeNow || manualSession)
        onChange(reason)
    }
    func stop() {
        timer?.invalidate(); timer = nil
        pressureSource?.cancel(); pressureSource = nil
        observers.forEach { NSWorkspace.shared.notificationCenter.removeObserver($0) }; observers.removeAll()
    }
}
