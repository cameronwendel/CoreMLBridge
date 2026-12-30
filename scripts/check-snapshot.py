"""Run the packaged converter on one local snapshot, without retaining its output."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def check(snapshot, worker):
    with tempfile.TemporaryDirectory() as library:
        request = dict(local=True, source=str(snapshot), task="auto", length=8,
                       exporter="auto", library=library, buildVariants=False)
        for op in ("inspect", "convert"):
            proc = subprocess.run(
                [sys.executable, "-I", "-B", str(worker)], input=json.dumps(dict(request, op=op)),
                text=True, stdout=subprocess.PIPE, timeout=480,
                env={**os.environ, "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
            if proc.returncode or not proc.stdout.strip():
                raise SystemExit(proc.stdout or "Worker exited without a result")
            event = json.loads(proc.stdout.splitlines()[-1])
            if "result" not in event:
                raise SystemExit(event.get("error", "Missing worker result"))
        folder = Path(event["result"]["path"])
        manifest = json.loads((folder / "bridge.json").read_text())
        print({k: manifest.get(k) for k in ("task", "status", "validated", "diagnostic")})
        if manifest.get("status") != "full" or manifest.get("validated") is not True:
            raise SystemExit("No validated Core ML package")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--worker", type=Path, default=Path(__file__).resolve().parents[1] /
                        "dist/CoreMLBridge.app/Contents/Resources/Python/worker.py")
    args = parser.parse_args()
    check(args.snapshot.resolve(strict=True), args.worker.resolve(strict=True))
