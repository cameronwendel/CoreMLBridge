#!/bin/bash
# Invoked only after the user chooses Install. All state stays in the app support folder.
set -euo pipefail
resources=${1:?Missing bundled resources}
support=${2:?Missing application support directory}
uv="$resources/uv"
runtime="$support/.venv"
lock="$support/install.lock"
[[ $(uname -s) == Darwin && $(uname -m) == arm64 ]] || { echo 'The converter requires native Apple Silicon macOS.' >&2; exit 1; }
[[ -x "$uv" && -f "$resources/uv.lock" && -f "$resources/pyproject.toml" ]] || { echo 'Installer files are missing from the app. Reinstall the complete app bundle.' >&2; exit 1; }
mkdir -p "$support"
mkdir "$lock" 2>/dev/null || { echo "Another installation may be running. If no installation is running, remove $lock and retry." >&2; exit 1; }
created=0
cleanup() {
    status=$?
    if [[ $status -ne 0 && $created -eq 1 ]]; then rm -rf "$runtime"; fi
    rmdir "$lock" 2>/dev/null || true
    exit "$status"
}
trap cleanup EXIT
[[ ! -e "$runtime" && ! -L "$runtime" ]] || { echo "An environment already exists at $runtime. Choose its interpreter in Settings or move it aside before installing." >&2; exit 1; }
created=1
# Keep system proxy routing while isolating package indexes and uv configuration.
# uv verifies the locked package hashes.
env -i HOME="$HOME" PATH=/usr/bin:/bin LANG=en_US.UTF-8 \
    HTTPS_PROXY="${HTTPS_PROXY:-${https_proxy:-}}" HTTP_PROXY="${HTTP_PROXY:-${http_proxy:-}}" \
    NO_PROXY="${NO_PROXY:-${no_proxy:-}}" UV_NATIVE_TLS=true \
    UV_PROJECT_ENVIRONMENT="$runtime" UV_CACHE_DIR="$support/cache" \
    UV_PYTHON_INSTALL_DIR="$support/python" UV_NO_PROGRESS=1 UV_NO_CONFIG=1 \
    "$uv" sync --project "$resources" --locked --managed-python --python 3.11 --group converter
UV_PROJECT_ENVIRONMENT="$runtime" /bin/bash "$resources/setup.sh" --check
"$runtime/bin/python" -I -B - "$resources/Python/worker.py" <<'PYWORKER'
import json
import subprocess
import sys

result = subprocess.run([sys.executable, "-I", "-B", sys.argv[1]],
                        input='{"op":"unknown"}', text=True, capture_output=True, timeout=60)
try:
    valid = result.returncode == 1 and json.loads(result.stdout).get("error") == "Unknown worker operation."
except (ValueError, AttributeError):
    valid = False
if not valid:
    raise SystemExit("Worker startup check failed: " + result.stderr[-2000:])
print("Worker startup verified.")
PYWORKER
printf '%s\n' 'Converter installation complete.'
