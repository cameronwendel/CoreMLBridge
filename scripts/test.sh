#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .build/tmp .build/clang
export TMPDIR="$PWD/.build/tmp/" CLANG_MODULE_CACHE_PATH="$PWD/.build/clang"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD/Python:$PWD/Python/tests"
python="${BRIDGE_TEST_RUNTIME:-$PWD}/.venv/bin/python"
if [[ ! -x "$python" ]]; then echo "Run scripts/setup.sh first." >&2; exit 1; fi
# Discovering graph tests imports PyTorch. In a sandbox this can prevent
# the isolated worker's OpenMP runtime opening shared memory. Run that
# subprocess suite before importing any of those modules in the test host.
"$python" -m unittest discover -s Python/tests -p test_00_worker.py -v
"$python" - <<'PYTHON'
import sys
import unittest


class RemainingTests(unittest.TestLoader):
    def loadTestsFromModule(self, module, *args, **kwargs):
        if module.__name__ == "test_00_worker":
            return self.suiteClass()
        return super().loadTestsFromModule(module, *args, **kwargs)


suite = RemainingTests().discover("Python/tests")
sys.exit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
PYTHON
if "$python" -c "import torch, transformers" 2>/dev/null; then
    export BRIDGE_TEST_FIXTURES
    BRIDGE_TEST_FIXTURES=$(mktemp -d "$PWD/.build/fixtures.XXXXXX")
    trap 'rm -rf "$BRIDGE_TEST_FIXTURES"' EXIT
    "$python" Python/tests/fixtures.py "$BRIDGE_TEST_FIXTURES"
fi
scripts/dev-swift test "$@"
