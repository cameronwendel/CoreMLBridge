import CoreML
import Foundation
import XCTest
@testable import BridgeKit

/// Opt in with BRIDGE_EXPORT_FIXTURES pointing at the retained model library.
final class DeveloperRoundTripTests: XCTestCase {
    func testRetainedModelsExportAndVerifyOffline() throws {
        guard let path = ProcessInfo.processInfo.environment["BRIDGE_EXPORT_FIXTURES"], !path.isEmpty else {
            throw XCTSkip("Set BRIDGE_EXPORT_FIXTURES to the retained model library")
        }
        let fm = FileManager.default
        let library = URL(fileURLWithPath: path, isDirectory: true)
        let root = fm.temporaryDirectory.appendingPathComponent("bridge-roundtrip-\(UUID().uuidString)")
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }
        let entries = try fm.contentsOfDirectory(at: library, includingPropertiesForKeys: nil)
        let families = ["bert", "clip", "vit", "whisper"]
        for family in families {
            let candidates = entries.filter { folder in
                guard let data = try? Data(contentsOf: folder.appendingPathComponent("bridge.json")),
                      let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return false }
                return json["family"] as? String == family && json["validated"] as? Bool == true
            }
            XCTAssertEqual(candidates.count, 1, "Expected exactly one validated \(family) model in \(path)")
            guard candidates.count == 1, let source = candidates.first else { continue }
            let local = try LocalModel(folder: source)
            let destination = root.appendingPathComponent(family)
            try DeveloperExport.export(model: local, to: destination)
            let components = family == "clip" ? ["Model.mlpackage", "Text.mlpackage"] :
                family == "whisper" ? ["Model.mlpackage", "Decoder.mlpackage"] : ["Model.mlpackage"]
            for component in components {
                // Capture a CPU reference before launching the standalone verifier. The child receives
                // only the exported folder and a fixture with plain input/output arrays.
                let fixture = try makeFixture(package: source.appendingPathComponent(component), component: component)
                let fixtureURL = root.appendingPathComponent("\(family)-\(component).json")
                try JSONSerialization.data(withJSONObject: fixture).write(to: fixtureURL)
                let process = Process()
                process.executableURL = URL(fileURLWithPath: "/usr/bin/xcrun")
                process.arguments = ["swift", destination.appendingPathComponent("verify.swift").path, destination.path, fixtureURL.path]
                process.currentDirectoryURL = root
                let outputPipe = Pipe()
                process.standardOutput = outputPipe
                process.standardError = outputPipe
                try process.run()
                let output = String(data: outputPipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
                process.waitUntilExit()
                XCTAssertEqual(process.terminationStatus, 0, "\(family)/\(component): \(output)")
                XCTAssertTrue(output.contains("PASS: CPU prediction matches fixture"), "\(family)/\(component): \(output)")
            }
        }
    }

    private func makeFixture(package: URL, component: String) throws -> [String: Any] {
        let compiled = try MLModel.compileModel(at: package)
        defer { try? FileManager.default.removeItem(at: compiled) }
        let config = MLModelConfiguration()
        config.computeUnits = .cpuOnly
        let model = try MLModel(contentsOf: compiled, configuration: config)
        var inputs: [String: MLFeatureValue] = [:]
        var tensors: [String: Any] = [:]
        for (name, description) in model.modelDescription.inputDescriptionsByName {
            guard let constraint = description.multiArrayConstraint else {
                throw NSError(domain: "DeveloperRoundTripTests", code: 1, userInfo: [NSLocalizedDescriptionKey: "Unsupported input \(name)"])
            }
            let shape = constraint.shape.map(\.intValue)
            let array = try MLMultiArray(shape: constraint.shape, dataType: constraint.dataType)
            var values = [Double](repeating: 0, count: array.count)
            if name == "attention_mask" { values = [Double](repeating: 1, count: array.count) }
            if name == "select", !values.isEmpty { values[0] = 1 }
            for (index, value) in values.enumerated() { array[index] = NSNumber(value: value) }
            inputs[name] = MLFeatureValue(multiArray: array)
            tensors[name] = ["shape": shape, "values": values]
        }
        let prediction = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: inputs))
        var outputs: [String: [Double]] = [:]
        for name in model.modelDescription.outputDescriptionsByName.keys {
            guard let array = prediction.featureValue(for: name)?.multiArrayValue else {
                throw NSError(domain: "DeveloperRoundTripTests", code: 2, userInfo: [NSLocalizedDescriptionKey: "Unsupported output \(name)"])
            }
            outputs[name] = (0..<array.count).map { array[$0].doubleValue }
        }
        return ["component": component, "inputs": tensors, "outputs": outputs, "tolerance": 0.00001]
    }
}
