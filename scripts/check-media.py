"""Offline comparison of an imported media checkpoint and its source on a generated input."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

from PIL import Image

WORKER = Path(__file__).resolve().parents[1] / "Python/worker.py"


def call(worker, **request):
    result = subprocess.run([sys.executable, "-I", "-B", str(worker)], input=json.dumps(request),
                            stdout=subprocess.PIPE, text=True, timeout=600,
                            env={**os.environ, "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
    events = [json.loads(line) for line in result.stdout.splitlines()]
    if not events or result.returncode or "result" not in events[-1]:
        raise RuntimeError(events[-1].get("error", "worker failed") if events else "worker exited without a reply")
    return events[-1]["result"]


def compare(worker, snapshot, root, required=None):
    task = call(worker, op="inspect", source=str(snapshot), local=True, task="auto", length=32)["task"]
    if task not in ("imageText", "speechRecognition", "imageClassification", "audioClassification"):
        raise ValueError("Expected an image, audio, speech or image-text checkpoint")
    folder = Path(call(worker, op="convert", local=True, source=str(snapshot), library=str(root),
                       length=32, task=task, buildVariants=True)["path"])
    manifest = json.loads((folder / "bridge.json").read_text())
    print(json.dumps({k: manifest.get(k) for k in ("family", "status", "validated", "components", "validatedVariants", "diagnostic")}),
          flush=True)
    if task in ("speechRecognition", "audioClassification"):
        media = root / "silence.wav"
        with wave.open(str(media), "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", ""))
            f.writeframes(bytes(32000))
    else:
        media = root / "test.png"
        image = Image.new("RGB", (224, 224), (52, 110, 190))
        image.paste((220, 70, 40), (47, 51, 177, 179))
        image.save(media)
    request = dict(op="run", folder=str(folder), text="a red square on a blue background",
                   media=str(media), limit=8, policy="cpuOnly")
    source = call(worker, engine="source", **request)
    print("Source", source["text"][:100], flush=True)
    if not manifest.get("validated") or not manifest.get("components"):
        raise RuntimeError("No validated component available for comparison")
    variants = manifest.get("validatedVariants", {})
    if required and required not in variants:
        raise RuntimeError(f"Requested variant {required} was not published")
    for engine in ["coreml", *variants]:
        candidate = call(worker, engine=engine, **request)
        print(engine, candidate["text"][:100], candidate["plan"], flush=True)
        if task == "imageText":
            same = math.isclose(float(candidate["text"].split()[-1]), float(source["text"].split()[-1]), abs_tol=0.01)
        else:
            same = candidate["text"] == source["text"] and candidate["outputTokens"] == source["outputTokens"]
        if not same:
            raise RuntimeError(f"{engine} prediction disagrees with the source")
        if engine == "coreml-kv" and candidate.get("cacheExecution") != "used":
            raise RuntimeError("The decoder did not use its cache")
    print("PASS", task, "graphs", sorted(f.name for f in folder.glob("*.graph.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--worker", type=Path, default=WORKER)
    parser.add_argument("--require", choices=["coreml-layout", "coreml-kv"])
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        compare(args.worker.resolve(), args.snapshot.resolve(strict=True), Path(temp), args.require)
