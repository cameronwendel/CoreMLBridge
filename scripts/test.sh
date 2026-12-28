#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .build/tmp .build/clang
export TMPDIR="$PWD/.build/tmp/" CLANG_MODULE_CACHE_PATH="$PWD/.build/clang"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD/Python:$PWD/Python/tests"
python=.venv/bin/python
if [[ ! -x "$python" ]]; then echo "Run scripts/setup.sh first." >&2; exit 1; fi
"$python" -m unittest discover -s Python/tests -v
if "$python" -c "import torch, transformers" 2>/dev/null; then
    export BRIDGE_TEST_FIXTURES
    BRIDGE_TEST_FIXTURES=$(mktemp -d "$PWD/.build/fixtures.XXXXXX")
    trap 'rm -rf "$BRIDGE_TEST_FIXTURES"' EXIT
    "$python" Python/tests/fixtures.py "$BRIDGE_TEST_FIXTURES"
fi
scripts/dev-swift test "$@"
