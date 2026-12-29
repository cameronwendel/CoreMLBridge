"""Compare warmed Core ML policies on the local ViT fixture. No hardware attribution."""
import argparse
import json
import platform
import runpy
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import coremltools as ct
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Python"))
from bridge import component, modalities

probe = runpy.run_path(str(ROOT / "scripts/ane-probe.py"))
digest = probe["digest"]


class Logits(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        return self.model(pixel_values=pixel_values, return_dict=False)[0]


def measure(package, inputs, expected):
    policies = [ct.ComputeUnit.CPU_ONLY, ct.ComputeUnit.CPU_AND_NE,
                ct.ComputeUnit.CPU_AND_GPU, ct.ComputeUnit.ALL]
    models = {p.name: ct.models.MLModel(str(package), compute_units=p) for p in policies}
    try:
        from coremltools.models.compute_plan import MLComputePlan
        plan = MLComputePlan.load_from_path(models["CPU_AND_NE"].get_compiled_model_path(),
                                            compute_units=ct.ComputeUnit.CPU_AND_NE)
        placement = []
        for op in plan.model_structure.program.functions["main"].block.operations:
            if op.operator_name == "const":
                continue
            usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
            placement.append([op.operator_name, type(usage.preferred_compute_device).__name__
                              if usage else "unknown"])
    except Exception as exc:
        placement = {"unavailable": str(exc)}
    times = {name: [] for name in models}
    errors = dict.fromkeys(models, 0.)
    labels = dict.fromkeys(models, True)
    names = list(models)
    for i in range(8):
        for name in names[i % 4:] + names[:i % 4]:
            predict = models[name].predict
            for _ in range(5):
                predict(inputs)
            for _ in range(25):
                start = time.perf_counter_ns()
                result = predict(inputs)
                elapsed = time.perf_counter_ns() - start
                actual = result["logits"]
                if actual.shape != expected.shape or not np.allclose(actual, expected, atol=.05, rtol=.05):
                    raise ValueError(f"{name} failed reference check")
                labels[name] &= bool(np.array_equal(actual.argmax(-1), expected.argmax(-1)))
                errors[name] = max(errors[name], float(np.abs(actual - expected).max()))
                times[name].append(elapsed / 1e6)
    return placement, {k: dict(median_ms=float(np.median(v)), p95_ms=float(np.percentile(v, 95)),
                    per_image_ms=float(np.median(v)/len(expected)), max_error=errors[k],
                    labels_match=labels[k], samples_ms=v) for k, v in times.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("traces", type=Path)
    args = parser.parse_args()
    fixture = args.fixture.resolve()
    package, = (fixture / "library").glob("*/Model.mlpackage")
    record = json.loads((args.traces / "cpu-ane.json").read_text())
    for key, path in [("package", package), ("inputs", fixture/"inputs.npz"),
                      ("expected", fixture/"expected.npz")]:
        if digest(path) != record[key + "_sha256"]:
            raise ValueError(f"Trace mismatch for {key}")
    out = Path(tempfile.mkdtemp(prefix="vit-check-", dir=args.traces))
    print(out.resolve(), flush=True)
    report = dict(hardware=probe["system_value"]("machdep.cpu.brand_string"),
                  macos=platform.mac_ver()[0], coremltools=ct.__version__,
                  ane_evidence="unverified", batches={})
    torch.set_num_threads(2)
    _, source = modalities.load(fixture/"vit", "imageClassification")
    model = Logits(source).eval()
    pixels = np.load(fixture/"inputs.npz")["pixel_values"]
    for batch in (1, 4, 16):
        inputs = {"pixel_values": np.repeat(pixels, batch, axis=0)}
        expected = component.reference(model, inputs)
        if batch == 1:
            np.testing.assert_allclose(expected, np.load(fixture/"expected.npz")["logits"],
                                       rtol=1e-3, atol=1e-4)
        else:
            package = out / f"batch-{batch}.mlpackage"
            component.export(model, [inputs, {"pixel_values": inputs["pixel_values"] * .5}],
                             package, "logits")
        placement, results = measure(package, inputs, expected)
        report["batches"][batch] = dict(package_sha256=digest(package), results=results,
                                      cpu_and_ne_plan=placement)
        (out/"results.json").write_text(json.dumps(report, indent=2))
        for name, stats in results.items():
            print(batch, name, {k: v for k, v in stats.items() if k != "samples_ms"}, flush=True)
    for policy in ("cpu", "cpu-ane"):
        trace = args.traces / (policy + ".trace")
        if trace.is_dir():
            subprocess.run(["xcrun", "xctrace", "export", "--input", str(trace), "--toc",
                            "--output", str(out / (policy + "-toc.xml"))], timeout=90)


if __name__ == "__main__":
    main()
