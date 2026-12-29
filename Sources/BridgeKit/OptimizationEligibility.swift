import Foundation

public struct OptimizationSettings: Codable, Equatable, Sendable {
    public var paused = false
    public var requirePower = true
    public var idleMinutes = 5
    public var useSchedule = false
    public var weekdays: Set<Int> = Set(1...7)
    public var startMinute = 1320
    public var endMinute = 360
    public init() {}
}
public struct OptimizationContext: Sendable {
    public var pluggedIn: Bool
    public var idleSeconds: TimeInterval
    public var busy: Bool
    public var sleeping: Bool
    public var memoryPressure: Bool
    public var thermalPressure: Bool
    public var lowPowerMode: Bool
    public init(pluggedIn: Bool, idleSeconds: TimeInterval, busy: Bool, sleeping: Bool, memoryPressure: Bool, thermalPressure: Bool, lowPowerMode: Bool) {
        self.pluggedIn = pluggedIn; self.idleSeconds = idleSeconds; self.busy = busy
        self.sleeping = sleeping; self.memoryPressure = memoryPressure; self.thermalPressure = thermalPressure; self.lowPowerMode = lowPowerMode
    }
}
public enum OptimizationEligibility {
    /// Nil means work may start; Optimize Now bypasses schedule and idle, not safeguards.
    public static func reason(settings: OptimizationSettings, context: OptimizationContext, now: Date = Date(), calendar: Calendar = .current, optimizeNow: Bool = false) -> String? {
        if settings.paused { return "Optimization is paused." }
        if context.sleeping { return "The Mac is sleeping." }
        if context.busy { return "An active request has priority." }
        if context.memoryPressure { return "Waiting for memory pressure to ease." }
        if context.thermalPressure { return "Waiting for the Mac to cool down." }
        if context.lowPowerMode { return "Waiting for Low Power Mode to turn off." }
        if settings.requirePower && !context.pluggedIn { return "Waiting for external power." }
        if !optimizeNow && context.idleSeconds < TimeInterval(max(0, settings.idleMinutes) * 60) { return "Waiting for the Mac to become idle." }
        if !optimizeNow && settings.useSchedule && !inWindow(settings, now, calendar) { return "Outside the scheduled hours." }
        return nil
    }
    private static func inWindow(_ s: OptimizationSettings, _ now: Date, _ calendar: Calendar) -> Bool {
        guard (0..<1440).contains(s.startMinute), (0..<1440).contains(s.endMinute) else { return false }
        let parts = calendar.dateComponents([.weekday, .hour, .minute], from: now)
        guard let day = parts.weekday, let hour = parts.hour, let minute = parts.minute else { return false }
        let current = hour * 60 + minute
        if s.startMinute == s.endMinute { return s.weekdays.contains(day) }
        if s.startMinute < s.endMinute { return s.weekdays.contains(day) && current >= s.startMinute && current < s.endMinute }
        if current >= s.startMinute { return s.weekdays.contains(day) }
        return current < s.endMinute && s.weekdays.contains(day == 1 ? 7 : day - 1)
    }
}
