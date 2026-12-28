import json
import os
import subprocess
import tempfile


def coreml_predictions(jobs):
    """Run the native macOS runtime over a batch of local test cases."""
    probe = r"""
import Foundation
import CoreML

struct Job: Decodable {
    let package: String
    let output: String
    let ids: [Int32]
    let masks: [[Int32]]
}

let data = FileHandle.standardInput.readDataToEndOfFile()
let jobs = try JSONDecoder().decode([Job].self, from: data)
let config = MLModelConfiguration()
config.computeUnits = .cpuOnly
let results = try jobs.map { job in
    let compiled = try MLModel.compileModel(at: URL(fileURLWithPath: job.package))
    defer { try? FileManager.default.removeItem(at: compiled) }
    let model = try MLModel(contentsOf: compiled, configuration: config)
    func array(_ values: [Int32]) -> MLMultiArray {
        MLMultiArray(MLShapedArray(scalars: values, shape: [1, values.count]))
    }
    return try job.masks.map { mask in
        let features = try MLDictionaryFeatureProvider(dictionary: [
            "input_ids": array(job.ids), "attention_mask": array(mask)
        ])
        let result = try model.prediction(from: features)
        let output = result.featureValue(for: job.output)!.multiArrayValue!
        return MLShapedArray<Float>(converting: output).scalars
    }
}
FileHandle.standardOutput.write(try JSONEncoder().encode(results))
"""
    with tempfile.TemporaryDirectory() as scratch:
        env = os.environ.copy()
        env.setdefault("CLANG_MODULE_CACHE_PATH", scratch)
        env["TMPDIR"] = scratch + os.sep
        result = subprocess.run(
            ["swift", "-e", probe], input=json.dumps(jobs), text=True, env=env,
            capture_output=True, timeout=120,
        )
    if result.returncode:
        raise AssertionError(f"Core ML prediction failed ({result.returncode}): {result.stderr}")
    return json.loads(result.stdout)
