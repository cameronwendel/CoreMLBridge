"""Offline end-to-end soak for a generated BERT classifier or a local embedding checkpoint."""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
import threading

ROOT = Path(__file__).resolve().parents[1]
WORKER = [sys.executable, "-I", "-B", str(ROOT / "Python/worker.py")]


def soak(root, library, embedding):
    if embedding:
        case = {"prompt": "A small bird flew across the sky."}
        snapshot = root
    else:
        case = next(c for c in json.loads((root / "expected.json").read_text()) if c["family"] == "bert")
        snapshot = root / "bert"
        labels = json.loads((snapshot / "config.json").read_text())["id2label"]
    job = dict(op="convert", local=True, source=str(snapshot), library=library,
               length=128 if embedding else 8, task="embedding" if embedding else "classification")
    converted = subprocess.run(WORKER, text=True, input=json.dumps(job), stdout=subprocess.PIPE,
                               timeout=120, check=True)
    folder = json.loads(converted.stdout.splitlines()[-1])["result"]["path"]
    request = dict(op="session_run", folder=folder, engine="source", policy="cpuOnly",
                   text=case["prompt"], limit=1, manualLock=dict(engine="source", policy="cpuOnly"))
    if embedding:
        one_shot = subprocess.run(WORKER, text=True, input=json.dumps(dict(request, op="run")),
                                  stdout=subprocess.PIPE, timeout=120, check=True)
        reference = json.loads(one_shot.stdout.splitlines()[-1])["result"]["vector"]
        if not reference or not math.isclose(math.hypot(*reference), 1.0, abs_tol=1e-5):
            raise RuntimeError("Invalid one-shot reference")
    worker = subprocess.Popen(WORKER + ["--daemon"], text=True, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE)
    watchdog = threading.Timer(120, worker.kill)
    watchdog.start()
    times = []
    overhead = []

    def exchange(message):
        worker.stdin.write(json.dumps(message) + "\n")
        worker.stdin.flush()
        reply = json.loads(worker.stdout.readline())
        if reply.get("requestId") != message["requestId"] or "result" not in reply:
            raise RuntimeError("Uncorrelated or failed worker reply")
        return reply["result"]

    try:
        for i in range(100):
            start = time.perf_counter()
            result = exchange(dict(request, requestId=str(i)))
            times.append((time.perf_counter() - start) * 1000)
            if result["status"] != "ok" or result["sessionLoads"] != 1 or result["reusedModel"] != (i > 0):
                raise RuntimeError(f"Unexpected session state at request {i}")
            if embedding:
                vector = result["output"]["vector"]
                if len(vector) != len(reference) or not all(
                        math.isclose(a, b, abs_tol=1e-5) for a, b in zip(vector, reference)):
                    raise RuntimeError(f"Embedding mismatch at request {i}")
            else:
                scores = result["output"]["logits"]
                winner = max(range(len(scores)), key=scores.__getitem__)
                confidence = 1 / sum(math.exp(x - scores[winner]) for x in scores)
                if labels[str(winner)] != case["label"] or not math.isclose(confidence, case["score"], abs_tol=1e-5):
                    raise RuntimeError(f"Prediction mismatch at request {i}")
            overhead.append(times[-1] - result["elapsedMilliseconds"])
        if exchange(dict(op="session_unload", requestId="u"))["unloaded"] != 1:
            raise RuntimeError("Failed to unload the resident session")
        if exchange(dict(op="session_shutdown", requestId="s"))["status"] != "ok" or worker.wait(10):
            raise RuntimeError("Failed to shut down")
    finally:
        watchdog.cancel()
        if worker.poll() is None:
            worker.kill()
        worker.wait()
    print(json.dumps(dict(fixture="local-embedding" if embedding else "generated-bert", requests=len(times), loads=1,
                          first_ms=times[0], warm_median_ms=statistics.median(times[1:]),
                          warm_p95_ms=sorted(times[1:])[94],
                          warm_non_session_median_ms=statistics.median(overhead[1:]))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("--embedding", action="store_true", help="Supply a local embedding snapshot instead of fixtures")
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    with tempfile.TemporaryDirectory() as target:
        soak(args.fixtures.resolve(), target, args.embedding)
