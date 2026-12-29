"""Build and round-trip an ad hoc local ZIP from a clean checkout, without publication."""
import hashlib
import json
from pathlib import Path
import plistlib
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def run(*args):
    subprocess.run(args, cwd=ROOT, check=True)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def check_clean(commit):
    if git("status", "--porcelain") or git("rev-parse", "HEAD") != commit:
        raise SystemExit("Build requires a clean, unchanged checkout.")


def package():
    commit = git("rev-parse", "HEAD")
    check_clean(commit)
    run("./scripts/build-app.sh", *sys.argv[1:])
    app = ROOT / "dist/CoreMLBridge.app"
    info = plistlib.loads((app / "Contents/Info.plist").read_bytes())
    version = info["CFBundleShortVersionString"]
    name = f"CoreMLBridge-{version}-{commit[:10]}-arm64-adhoc"
    archive = app.parent / (name + ".zip")
    record = app.parent / (name + ".json")
    if archive.exists() or record.exists():
        raise SystemExit("This local build has already been packaged.")
    for path in app.rglob("*"):
        if path.is_symlink() or path.suffix.lower() in {
            ".mlpackage", ".mlmodel", ".mlmodelc", ".safetensors", ".trace", ".npz", ".gguf"
        }:
            raise SystemExit(f"Unexpected bundled artifact: {path.name}")
    with tempfile.TemporaryDirectory(dir=app.parent) as stage:
        temp = Path(stage) / archive.name
        run("ditto", "-c", "-k", "--keepParent", "--norsrc", str(app), str(temp))
        extracted = Path(stage) / "Extracted"
        run("ditto", "-x", "-k", str(temp), str(extracted))
        copy = extracted / app.name
        run("codesign", "--verify", "--strict", str(copy))
        run("diff", "-qr", str(app), str(copy))
        run("lipo", "-verify_arch", "arm64", str(copy / "Contents/MacOS/CoreMLBridge"))
        with temp.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest = {
            "schemaVersion": "0.1", "version": version, "commit": commit, "buildType": "adhoc",
            "checksums": [{"path": str(archive.relative_to(ROOT)), "sha256": digest, "bytes": temp.stat().st_size}],
            "provenance": {"repository": "https://github.com/cameronwendel/CoreMLBridge.git",
                           "ref": git("rev-parse", "--abbrev-ref", "HEAD"), "workflow": "scripts/ci/package-local.py"},
            "minimumMacOS": info["LSMinimumSystemVersion"],
            "signing": {"developerID": False, "notarized": False, "identity": "-"},
        }
        check_clean(commit)
        temp.rename(archive)
        record.write_text(json.dumps(manifest, indent=2) + "\n")
        print(archive.name, digest)


if __name__ == "__main__":
    package()
