"""One JSON request on stdin. Progress and exactly one result or error on stdout."""

import contextlib
import json
import os
import re
import signal
import sys
from pathlib import Path

# Invoked with -I. Load only the bundled adapter code, never a model's directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.update(HF_HUB_DISABLE_PROGRESS_BARS="1", HF_HUB_DISABLE_TELEMETRY="1",
                  TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")
from bridge import pipeline


def send(**event):
    print(json.dumps(event, allow_nan=False), flush=True, file=sys.__stdout__)


def progress(message):
    send(progress=message)


def handle(request):
    op = request["op"]
    if op == "inspect":
        progress("Reading model details")
        metadata, _, files = pipeline.inspect(request)
        return {**metadata, "files": files}
    if op == "convert":
        return pipeline.convert(request, progress)
    if op == "run":
        folder = Path(request["folder"])
        manifest = json.loads((folder / "bridge.json").read_text())
        if manifest.get("task") in ("embedding", "classification", "generation"):
            from bridge.text_source import run
        else:
            from bridge.modalities import run
        return run(request)
    if op == "optimize":
        from bridge.optimization import optimize
        return optimize(request, progress)
    if op == "encode":
        return pipeline.encode(Path(request["folder"]), request["text"])
    if op == "decode":
        return pipeline.decode(Path(request["folder"]), request["ids"])
    raise ValueError("Unknown worker operation.")


def interrupted(*_):
    raise KeyboardInterrupt


def main():
    signal.signal(signal.SIGTERM, interrupted)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            result = handle(json.load(sys.stdin))
        send(result=result)
    except KeyboardInterrupt:
        send(error="Cancelled.")
        return 130
    except Exception as exc:
        message = str(exc) or type(exc).__name__
        if isinstance(exc, ModuleNotFoundError):
            message = f"Missing Python package {exc.name}. Run scripts/setup.sh or select a configured Python interpreter."
        # Hub exceptions can include bearer tokens or temporary signed download URLs.
        message = re.sub(r"hf_[A-Za-z0-9]{8,}", "[redacted]", message)
        message = re.sub(r"(https?://[^?\s]+)\?\S+", r"\1", message)
        send(error=message[:1000])
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
