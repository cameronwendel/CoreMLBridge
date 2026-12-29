import SwiftUI
import BridgeKit

struct OptimizationSettingsView: View {
    @Binding var settings: OptimizationSettings
    var body: some View {
        Form {
            Toggle("Pause optimization", isOn: $settings.paused)
            Toggle("Require external power", isOn: $settings.requirePower)
            Stepper("Idle for \(settings.idleMinutes) minutes", value: $settings.idleMinutes, in: 1...120)
            Toggle("Use a schedule", isOn: $settings.useSchedule)
            if settings.useSchedule {
                HStack {
                    Text("Days")
                    ForEach(1...7, id: \.self) { day in
                        Toggle(Calendar.current.shortWeekdaySymbols[day - 1], isOn: Binding(
                            get: { settings.weekdays.contains(day) },
                            set: { if $0 { settings.weekdays.insert(day) } else { settings.weekdays.remove(day) } }))
                        .toggleStyle(.checkbox)
                    }
                }
                Stepper("Start: \(time(settings.startMinute))", value: $settings.startMinute, in: 0...1439, step: 15)
                Stepper("End: \(time(settings.endMinute))", value: $settings.endMinute, in: 0...1439, step: 15)
                Text("Overnight windows use the selected start day. Equal times mean all day.")
                    .font(.caption).foregroundStyle(.secondary)
                if settings.weekdays.isEmpty {
                    Text("No days selected: the schedule never matches, so background optimization will not start on schedule.")
                        .font(.caption).foregroundStyle(.orange)
                }
            }
        }
    }
    private func time(_ value: Int) -> String { String(format: "%02d:%02d", value / 60, value % 60) }
}
