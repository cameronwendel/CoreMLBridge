#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p .build/tmp dist
export TMPDIR="$PWD/.build/tmp/" CLANG_MODULE_CACHE_PATH="$PWD/.build/clang"
scripts/dev-swift build -c release --product CoreMLBridge "$@"
bin=$(scripts/dev-swift build -c release --show-bin-path "$@")
stage=$(mktemp -d "$PWD/.build/packaging.XXXXXX")
trap 'rm -rf "$stage"' EXIT
app="$stage/CoreMLBridge.app"
resources="$app/Contents/Resources"

mkdir -p "$app/Contents/MacOS" "$resources/Python/bridge"
install -m 755 "$bin/CoreMLBridge" "$app/Contents/MacOS/"
cp scripts/Info.plist "$app/Contents/"
cp LICENSE "$resources/"
# Bundle uv so a clean Mac does not need Homebrew or a terminal. The build
# machine must provide a native arm64 uv executable.
uv_bin=${UV_BIN:-$(command -v uv || true)}
if [[ -z "$uv_bin" || ! -x "$uv_bin" ]]; then
    echo "uv is required to build the installable app; set UV_BIN to its executable." >&2
    exit 1
fi
uv_version=$("$uv_bin" --version)
if [[ "$uv_version" != "uv 0.9.16" && "$uv_version" != "uv 0.9.16 ("*")" ]]; then
    echo "Build requires uv 0.9.16 so the bundled binary and license match." >&2
    exit 1
fi
if ! /usr/bin/lipo -verify_arch arm64 "$uv_bin"; then
    echo "The bundled uv must support arm64: $uv_bin" >&2
    exit 1
fi
install -m 755 "$uv_bin" "$resources/uv"
cp scripts/licenses/uv-MIT.txt "$resources/uv-LICENSE-MIT.txt"
cp pyproject.toml uv.lock "$resources/"
cp scripts/setup.sh scripts/install-runtime.sh "$resources/"
cp Python/worker.py "$resources/Python/"
cp Python/bridge/*.py "$resources/Python/bridge/"
swift scripts/icon.swift "$resources/Bridge.icns"
plutil -lint "$app/Contents/Info.plist"
codesign --force --sign - "$app"
codesign --verify --strict "$app"

# Replace only a previous build of this app, after the new bundle verifies.
target="$PWD/dist/CoreMLBridge.app"
if [[ -e "$target" ]]; then
    if [[ -L "$target" || ! -x "$target/Contents/MacOS/CoreMLBridge" ]]; then
        echo "Unexpected file at $target. Left it untouched." >&2
        exit 1
    fi
    mv "$target" "$stage/previous.app"
fi
if ! mv "$app" "$target"; then
    if [[ -d "$stage/previous.app" ]]; then mv "$stage/previous.app" "$target"; fi
    exit 1
fi
echo "Built $target"
