import Foundation

/// Evidence emitted by the app's benchmark runner. Runtime attribution requires
/// a separate trace review. This producer cannot issue verified claims.
public struct HardwareEvidence: Codable, Sendable {
    public enum Level: String, Codable, Sendable {
        case unverified, requested, planned
    }

    public let schemaVersion: String
    public let component: String
    public let policy: ComputePolicy
    public let level: Level
    public let reason: String

    init(engine: String, policy: ComputePolicy, plan: String) {
        schemaVersion = "0.1"
        component = engine == "source" ? "source" : "coreml"
        self.policy = policy
        if engine == "source" {
            level = .unverified
            reason = "Source inference has no attributed hardware trace."
        } else if plan.hasPrefix("Preferred operations by device · ") {
            level = .planned
            reason = plan
        } else {
            level = .requested
            reason = "Core ML received the compute policy. Device placement is unknown."
        }
    }
}
