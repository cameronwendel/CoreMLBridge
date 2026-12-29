#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

usage() {
    cat <<'EOF'
Usage: scripts/setup.sh [--direct | --check]
  (default)  Sync the full ML Program converter with uv.
  --direct   Sync only the lightweight NumPy converter and tokenizer.
  --check    Check the current worker without installing or downloading anything.
EOF
}

mode=${1:-full}
if [[ $# -gt 1 ]]; then usage >&2; exit 2; fi
case "$mode" in
    full|--direct|--check) ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac

export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$PWD/.venv}"
python="$UV_PROJECT_ENVIRONMENT/bin/python"
if [[ "$mode" != --check ]]; then
    if [[ $(uname -s) != Darwin || $(uname -m) != arm64 ]]; then
        echo "Run setup in a native Apple Silicon macOS terminal." >&2
        exit 1
    fi
    if ! command -v uv >/dev/null; then
        echo "Install uv first with 'brew install uv' or see https://docs.astral.sh/uv/" >&2
        exit 1
    fi
    set -- sync --python 3.11
    if [[ -f uv.lock ]]; then set -- "$@" --locked; fi
    if [[ "$mode" == --direct ]]; then set -- "$@" --no-group converter; fi
    uv "$@"
fi

if [[ ! -x "$python" ]]; then
    echo "No worker interpreter at $python. Run scripts/setup.sh first." >&2
    exit 1
fi

# Match the isolated interpreter invocation in BridgeKit.Worker.
"$python" -I -B - "$mode" <<'PY'
import sys
from importlib.util import find_spec

from huggingface_hub import HfApi, hf_hub_download
import ml_dtypes
import numpy
from safetensors import safe_open
from tokenizers import Tokenizer

print(f"Worker Python {sys.version.split()[0]} at {sys.executable}")
if find_spec("coremltools") is None:
    if sys.argv[1] in ("full", "--check"):
        raise SystemExit("Full setup requires coremltools. Check the uv sync output.")
    print("Direct NumPy conversion and tokenization available. ML Program export requires full setup.")
else:
    import torch
    import coremltools
    from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification

    print(f"ML Program converter available (coremltools {coremltools.__version__}, torch {torch.__version__}).")
PY
