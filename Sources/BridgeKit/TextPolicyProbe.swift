import CoreML
import Foundation

/// Some ML Programs abort in Espresso while copying inputs under .all.
/// Exercise this path once per new session in a disposable process. No prompt,
/// tokenizer, user data or model weights are sent through the command line.
public enum TextPolicyProbe {
    private static let flag = "--probe-all-text"
    private final class Location: NSObject {}

    /// Called by the app before SwiftUI creates any windows or persistence.
    public static func runIfRequested() -> Int32? {
        let args = CommandLine.arguments
        guard args.dropFirst().first == flag else { return nil }
        guard args.count == 4, let length = Int(args[3]), (1...131072).contains(length),
              args[2].hasPrefix("/"), args[2].hasSuffix(".mlmodelc") else { return 2 }
        do {
            let config = MLModelConfiguration()
            config.computeUnits = .all
            let model = try MLModel(contentsOf: URL(fileURLWithPath: args[2]), configuration: config)
            for key in ["input_ids", "attention_mask"] {
                guard let constraint = model.modelDescription.inputDescriptionsByName[key]?.multiArrayConstraint,
                      constraint.dataType == .int32,
                      constraint.shape.map(\.intValue) == [1, length] else { return 2 }
            }
            let sample = [Int32](repeating: 1, count: length)
            let input = try MLDictionaryFeatureProvider(dictionary: [
                "input_ids": MLMultiArray(MLShapedArray(scalars: sample, shape: [1, length])),
                "attention_mask": MLMultiArray(MLShapedArray(scalars: sample, shape: [1, length]))
            ])
            let output = try model.prediction(from: input)
            return output.featureNames.isEmpty ? 3 : 0
        } catch {
            return 3
        }
    }

    static func check(compiled: URL, length: Int) async throws {
        let executable: URL
        if let app = Bundle.main.executableURL, app.lastPathComponent == "CoreMLBridge" {
            executable = app
        } else {
            // SwiftPM builds the app alongside the test bundle.
            let bundle = Bundle(for: Location.self).bundleURL
            guard bundle.pathExtension == "xctest" else {
                throw ComputeFailure("All policy requires the CoreMLBridge safety probe.")
            }
            executable = bundle.deletingLastPathComponent().appendingPathComponent("CoreMLBridge")
        }
        do {
            try await OperationDeadline.before(.now.advanced(by: .seconds(60)),
                                               message: "All policy safety probe timed out.") {
                try await launch(executable, compiled: compiled, length: length)
            }
        } catch let error as BridgeError {
            throw ComputeFailure(error.localizedDescription)
        }
    }

    static func launch(_ executable: URL, compiled: URL, length: Int) async throws {
        try Task.checkCancellation()
        let process = Process()
        process.executableURL = executable
        process.arguments = [flag, compiled.path, String(length)]
        process.standardInput = FileHandle.nullDevice
        process.standardOutput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        do { try process.run() } catch {
            throw ComputeFailure("Cannot start All policy safety probe: " + error.localizedDescription)
        }
        try await withTaskCancellationHandler {
            if Task.isCancelled { Worker.stop(process) }
            await Worker.waitForExit(process)
            try Task.checkCancellation()
            guard process.terminationReason == .exit, process.terminationStatus == 0 else {
                let kind = process.terminationReason == .uncaughtSignal ? "signal" : "status"
                throw ComputeFailure("Core ML failed the isolated All policy check (\(kind) \(process.terminationStatus)).")
            }
        } onCancel: {
            Worker.stop(process)
        }
    }
}
