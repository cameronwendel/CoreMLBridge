import Foundation

/// Copies validated Core ML components and explicitly supported, non-private assets.
public enum DeveloperExport {
    public static func export(model: LocalModel, to destination: URL) throws {
        guard model.validated, ["legacy", "full", "hybrid"].contains(model.status) else {
            throw BridgeError("A validated Core ML component is required for export.")
        }
        let fm = FileManager.default
        guard !fm.fileExists(atPath: destination.path) else { throw BridgeError("Choose a new export folder.") }
        let variants = try model.extraEngines.map { try model.package(for: $0).lastPathComponent }
        let componentNames = (model.components.isEmpty ? ["Model.mlpackage"] : model.components) + variants
        guard !componentNames.isEmpty else { throw BridgeError("No Core ML components are available.") }
        let parent = destination.deletingLastPathComponent()
        let staging = parent.appendingPathComponent(".bridge-export-\(UUID().uuidString)")
        try fm.createDirectory(at: staging, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: staging) }
        var copied: [String] = []
        for name in componentNames {
            guard !name.isEmpty, !name.hasPrefix("/"), !name.split(separator: "/").contains(".."), name.hasSuffix(".mlpackage") else {
                throw BridgeError("Invalid component path in model manifest.")
            }
            let source = model.folder.appendingPathComponent(name).standardizedFileURL
            let resolved = source.resolvingSymlinksInPath()
            let root = model.folder.standardizedFileURL.resolvingSymlinksInPath().path + "/"
            guard resolved.path.hasPrefix(root), fm.fileExists(atPath: resolved.appendingPathComponent("Manifest.json").path) else {
                throw BridgeError("A component is missing or outside the model folder.")
            }
            if let items = fm.enumerator(at: resolved, includingPropertiesForKeys: [.isSymbolicLinkKey]) {
                for case let item as URL in items {
                    if try item.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink == true {
                        throw BridgeError("Export components cannot contain symbolic links.")
                    }
                }
            }
            let target = staging.appendingPathComponent(name)
            try fm.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
            try fm.copyItem(at: resolved, to: target)
            copied.append(name)
        }
        var assets: [String] = []
        for name in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "preprocessor_config.json", "processor_config.json", "vocab.json", "merges.txt", "labels.json", "LICENSE", "LICENSE.txt"] {
            let top = model.folder.appendingPathComponent(name)
            let source = fm.fileExists(atPath: top.path) ? top : model.folder.appendingPathComponent("source").appendingPathComponent(name)
            guard fm.fileExists(atPath: source.path), source.resolvingSymlinksInPath().path.hasPrefix(model.folder.resolvingSymlinksInPath().path + "/") else { continue }
            let file = source.resolvingSymlinksInPath()
            guard try file.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true else { continue }
            let target = staging.appendingPathComponent(name)
            if name.hasSuffix("_config.json") {
                guard var config = try JSONSerialization.jsonObject(with: Data(contentsOf: file)) as? [String: Any] else { continue }
                for key in ["name_or_path", "_name_or_path", "tokenizer_file", "cache_dir", "auto_map", "auth_token", "token"] {
                    config.removeValue(forKey: key)
                }
                try JSONSerialization.data(withJSONObject: config, options: [.sortedKeys]).write(to: target)
            } else {
                try fm.copyItem(at: file, to: target)
            }
            assets.append(name)
        }
        let details = model.details
        let raw = try JSONSerialization.jsonObject(with: Data(contentsOf: model.folder.appendingPathComponent("bridge.json"))) as? [String: Any]
        var info: [String: String] = [:]
        let instructions: String
        switch details.task {
        case .imageText:
            info = ["Model.mlpackage": "pixel_values → image_features", "Text.mlpackage": "input_ids, attention_mask → text_features"]
            instructions = "Normalize the two projected vectors and compute their cosine similarity. A missing projection requires the source implementation."
        case .imageClassification:
            info = ["Model.mlpackage": "pixel_values → logits"]
            instructions = "Apply the saved image processor, then rank the output labels by logit."
        case .audioClassification:
            let input = (raw?["audioInput"] as? [String: Any])?["input"] as? String ?? "input_values"
            info = ["Model.mlpackage": input + " → logits"]
            instructions = "Prepare one second of mono audio at the declared sample rate using the saved feature extractor, then rank the output labels."
        case .speechRecognition:
            info = ["Model.mlpackage": "input_features → hidden_states", "Decoder.mlpackage": "input_ids, memory, select → logits"]
            instructions = "Use the encoder output as memory. Right-pad the prompt and prefix. Set select to a one-hot vector at the last active position. Suppress excluded tokens and greedily append until EOS or the length limit."
        default:
            info = ["Model.mlpackage": "input_ids, attention_mask → " + (details.task == .embedding ? "embedding" : "logits")]
            instructions = "Use right-padded Int32 inputs with batch size 1. Mark real tokens with 1. For generation, append the highest-scoring token and repeat until EOS or the context limit."
        }
        if variants.contains("DecoderCache.mlpackage") {
            info["DecoderCache.mlpackage"] = "input_ids, position, memory, cache → logits, cache_out. Use the encoder memory and pass one token per step starting at position zero with a fresh zero cache. See whisper.cache."
        }
        if variants.contains("Layout.mlpackage") { info["Layout.mlpackage"] = info["Model.mlpackage"] }
        if variants.contains("StatefulDecoder.mlpackage") {
            info["StatefulDecoder.mlpackage"] = "input_ids [1,1], position [1], cache → logits, cache_out. Start with an empty Float32 cache of zeros. Feed one token per step from position zero. Replace cache with cache_out after each step. Reset between prompts."
        }
        var manifest: [String: Any] = ["schema": 1, "repository": details.repository.hasPrefix("/") ? details.displayName : details.repository,
            "revision": details.revision, "task": details.task.rawValue, "family": details.family,
            "format": details.format, "contextLength": details.length, "paddingID": details.padID,
            "eosIDs": model.eosIDs.sorted(), "minimumAppMacOS": details.format == "int4" ? "15" : "14",
            "coverage": model.status == "hybrid" ? "partial" : "full",
            "components": copied, "assets": assets, "labels": model.labels, "interfaces": info,
            "missingComponents": info.keys.filter { !copied.contains($0) }.sorted(),
            "taskInstructions": instructions, "license": "Consult the original model license before redistribution."]
        for key in ["audioInput", "whisper", "precision"] { manifest[key] = raw?[key] }
        if variants.contains("StatefulDecoder.mlpackage") { manifest["stateful_decoder"] = raw?["stateful_decoder"] }
        if !variants.isEmpty { manifest["optionalVariants"] = variants }
        let json = try JSONSerialization.data(withJSONObject: manifest, options: [.prettyPrinted, .sortedKeys])
        try json.write(to: staging.appendingPathComponent("export.json"), options: .atomic)
        let verifier = #"""
import Foundation
import CoreML

struct Tensor: Decodable { let shape: [Int]; let values: [Double] }
struct Fixture: Decodable { let component: String; let inputs: [String: Tensor]; let outputs: [String: [Double]]; let tolerance: Double }
enum VerificationError: Error { case invalid(String) }
guard CommandLine.arguments.count == 3 else {
    throw VerificationError.invalid("Usage: swift verify.swift EXPORT_FOLDER FIXTURE.json")
}
let root = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
let manifest = try JSONSerialization.jsonObject(with: Data(contentsOf: root.appendingPathComponent("export.json"))) as! [String: Any]
let fixture = try JSONDecoder().decode(Fixture.self, from: Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[2])))
guard let components = manifest["components"] as? [String], components.contains(fixture.component), !fixture.outputs.isEmpty, fixture.tolerance >= 0 else { throw VerificationError.invalid("Invalid fixture") }
let config = MLModelConfiguration(); config.computeUnits = .cpuOnly
let compiled = try MLModel.compileModel(at: root.appendingPathComponent(fixture.component))
let model = try MLModel(contentsOf: compiled, configuration: config)
var inputs: [String: MLFeatureValue] = [:]
for (name, tensor) in fixture.inputs {
    guard let constraint = model.modelDescription.inputDescriptionsByName[name]?.multiArrayConstraint,
          !tensor.shape.isEmpty, tensor.shape.allSatisfy({ $0 > 0 }), tensor.shape.reduce(1, *) == tensor.values.count else { throw VerificationError.invalid("Invalid input: \(name)") }
    let array = try MLMultiArray(shape: tensor.shape.map { NSNumber(value: $0) }, dataType: constraint.dataType)
    for (i, value) in tensor.values.enumerated() { array[i] = NSNumber(value: value) }
    inputs[name] = MLFeatureValue(multiArray: array)
}
let prediction = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: inputs))
for (name, expected) in fixture.outputs {
    guard let actual = prediction.featureValue(for: name)?.multiArrayValue, actual.count == expected.count else { throw VerificationError.invalid("Missing or differently sized output: \(name)") }
    for (i, value) in expected.enumerated() {
        let got = actual[i].doubleValue
        guard got.isFinite, value.isFinite, abs(got - value) <= fixture.tolerance else { throw VerificationError.invalid("Output mismatch: \(name)[\(i)] expected \(value), got \(got)") }
    }
}
print("PASS: CPU prediction matches fixture for \(fixture.component)")
"""#
        try verifier.write(to: staging.appendingPathComponent("verify.swift"), atomically: true, encoding: .utf8)
        try fm.moveItem(at: staging, to: destination)
    }
}
