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
