#!/usr/bin/env python3
"""Validate Agent 12 distribution definitions locally (no network, no weights).

Justification: CI workflow files are only definitions until Hermes/owner
pushes and GitHub runs them. This stdlib-only checker gives a repeatable
local signal for: YAML syntax (PyYAML if present, else system Ruby YAML,
else BLOCKED/exit 2), portable-vs-hardware trigger separation, forbidden
patterns (credentials, weight downloads, publishing), GitHub template
completeness, the ReleaseManifest example against its schema (full
JSON-Schema validation is used only when the optional `jsonschema`
package happens to be installed; otherwise the documented subset checks
below run), the license inventory seed, Python syntax, and shell syntax
of the documented scripts. It never executes any of those scripts.
"""
import ast
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FAILURES = []
BLOCKED = []


def check(ok, label, detail=""):
    print(("PASS " if ok else "FAIL ") + label + (f" -- {detail}" if detail and not ok else ""))
    if not ok:
        FAILURES.append(label)


def yaml_parse(path):
    """Return (ok, how). ok=None means no parser was available (BLOCKED)."""
    if importlib.util.find_spec("yaml") is not None:
        import yaml  # noqa: PLC0415 - optional local parser
        try:
            yaml.safe_load(path.read_text(encoding="utf-8"))
            return True, "pyyaml"
        except Exception as exc:  # noqa: BLE001 - report any parse error
            return False, f"pyyaml: {exc}"
    ruby = shutil.which("ruby")
    if ruby:
        proc = subprocess.run(
            [ruby, "-ryaml", "-e", "YAML.load_file(ARGV[0])", str(path)],
            capture_output=True, text=True, timeout=60,
        )
        return proc.returncode == 0, f"ruby-yaml: {proc.stderr.strip()}"
    return None, "no YAML parser available"


def main():
    workflows = ROOT / ".github" / "workflows"
    names = sorted(p.name for p in workflows.glob("*.yml")) if workflows.is_dir() else []
    check(names == ["ci.yml", "hardware.yml"], "workflow set is exactly ci.yml + hardware.yml", str(names))

    texts = {}
    for name in names:
        path = workflows / name
        texts[name] = path.read_text(encoding="utf-8")
        ok, how = yaml_parse(path)
        if ok is None:
            BLOCKED.append(f"YAML parse BLOCKED for {name} ({how})")
            print(f"BLOCKED YAML syntax for {name} -- {how}")
        else:
            check(ok, f"YAML syntax valid: {name}", how)

    forbidden = [
        "secrets.", "HF_TOKEN", "snapshot_download", "hf_hub_download",
        "huggingface-cli download", "notariz", "gh release",
        "action-gh-release", "APPLE_ID", "p12",
    ]
    for name, text in texts.items():
        actions = re.findall(r"^\s*(?:-\s*)?uses:\s*(\S+)", text, re.MULTILINE)
        check(bool(actions) and all(re.fullmatch(r"actions/[\w-]+@[0-9a-f]{40}", ref)
                                    for ref in actions),
              f"{name} pins GitHub actions to full commit IDs")
        for pattern in forbidden:
            check(pattern not in text, f"{name} contains no forbidden pattern {pattern!r}")

    ci = texts.get("ci.yml", "")
    for needle in ["pull_request:", "push:", "macos-26", "install-runtime.sh", "./scripts/setup.sh",
                   "./scripts/test.sh", "HF_HUB_OFFLINE", "contents: read"]:
        check(needle in ci, f"ci.yml includes {needle!r}")
    check("actions/upload-artifact" not in ci,
          "ci.yml uploads no artifact (bundle-smoke discards its runner copy)")
    check("hardware" not in ci.lower().split("jobs:")[0] or "separate manually-dispatched" in ci,
          "ci.yml header points hardware checks at the separate workflow")

    hw = texts.get("hardware.yml", "")
    for needle in ["workflow_dispatch:", "MANUAL DISPATCH ONLY", "does not block PRs",
                   "acknowledge_runner_not_owner_hardware", "scripts/ane-probe.py",
                   "never downloaded"]:
        check(needle in hw, f"hardware.yml includes {needle!r}")
    check("pull_request:" not in hw and "pull_request_target" not in hw,
          "hardware.yml has no automatic pull-request trigger")
    check("path: hardware-record.json" in hw,
          "hardware.yml uploads only the JSON evidence record")

    template_expectations = {
        ".github/ISSUE_TEMPLATE/bug_report.md": [
            "mac chip", "macos version", "exact revision", "compute policy",
            "verified", "weights",
        ],
        ".github/ISSUE_TEMPLATE/model_compatibility.md": [
            "exact revision", "weight format", "fallback", "hardware", "license",
        ],
        ".github/pull_request_template.md": [
            "exact commands", "observed", "fallback", "third-party-licenses",
            "trust_remote_code", "known limitations",
        ],
    }
    for rel, needles in template_expectations.items():
        path = ROOT / rel
        check(path.is_file(), f"template exists: {rel}")
        body = path.read_text(encoding="utf-8").lower() if path.is_file() else ""
        for needle in needles:
            check(needle in body, f"{rel} mentions {needle!r}")

    schema_path = ROOT / "docs" / "agents" / "release-manifest.schema.json"
    example_path = ROOT / "docs" / "agents" / "release-manifest.example.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    example = json.loads(example_path.read_text(encoding="utf-8"))
    check(True, "ReleaseManifest schema and example are valid JSON")
    for field in schema.get("required", []):
        check(field in example, f"example has required field {field!r}")
    check(set(example) <= set(schema.get("properties", {})),
          "example uses only schema properties (additionalProperties: false)")
    enum = schema["properties"]["buildType"]["enum"]
    check(example.get("buildType") in enum, "example buildType is in the schema enum", str(enum))
    check(example.get("buildType") == "adhoc", "example buildType is adhoc")
    signing = example.get("signing", {})
    check(signing.get("developerID") is False and signing.get("notarized") is False,
          "example claims neither Developer ID nor notarization")
    check(example.get("extensions", {}).get("example") is True,
          "example is explicitly marked extensions.example=true")

    def pattern_ok(field, value):
        pat = schema["properties"].get(field, {}).get("pattern")
        return pat is None or (isinstance(value, str) and re.match(pat, value) is not None)

    for field in ["version", "commit", "minimumMacOS"]:
        check(pattern_ok(field, example.get(field)), f"example {field} matches schema pattern")
    sha_pat = schema["properties"]["checksums"]["items"]["properties"]["sha256"]["pattern"]
    weight_suffixes = (".safetensors", ".gguf", ".mlpackage", ".mlmodelc", ".pt", ".pth", ".bin")
    for entry in example.get("checksums", []):
        path = entry.get("path", "")
        check(re.match(sha_pat, entry.get("sha256", "")) is not None,
              f"checksum sha256 pattern for {path!r}")
        check(isinstance(entry.get("bytes"), int) and not isinstance(entry.get("bytes"), bool)
              and entry["bytes"] >= 0, f"checksum bytes sane for {path!r}")
        check(not path.startswith(("/", "~")) and not path.lower().endswith(weight_suffixes),
              f"checksum path is a plain artifact path for {path!r}")

    try:
        if importlib.util.find_spec("jsonschema") is not None:
            import jsonschema  # noqa: PLC0415 - optional, only when already installed
            errors = sorted(jsonschema.Draft202012Validator(schema).iter_errors(example), key=lambda e: e.path)
            check(not errors, "example validates against schema (jsonschema)",
                  "; ".join(e.message for e in errors))
        else:
            print("SKIP full JSON-Schema validation (jsonschema not installed; subset checks above ran)")
    except Exception:  # noqa: BLE001 - a broken optional install must not mask the subset checks
        print("SKIP full JSON-Schema validation (jsonschema import failed; subset checks above ran)")

    licenses = ROOT / "docs" / "THIRD-PARTY-LICENSES.md"
    check(licenses.is_file(), "license inventory exists")
    lic = licenses.read_text(encoding="utf-8").lower() if licenses.is_file() else ""
    for needle in ["huggingface-hub", "ml-dtypes", "numpy", "safetensors", "tokenizers",
                   "coremltools", "torch", "transformers", "pillow", "soundfile",
                   "unverified", "package.swift", "verified-in-repo"]:
        check(needle in lic, f"license inventory mentions {needle!r}")

    py_files = sorted((ROOT / "Python").rglob("*.py")) + [Path(__file__)]
    bad = []
    for path in py_files:
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError as exc:
            bad.append(f"{path.relative_to(ROOT)}: {exc}")
    check(not bad, f"Python syntax parses for {len(py_files)} files", "; ".join(bad[:3]))

    bash = shutil.which("bash")
    if bash:
        for rel in ["scripts/setup.sh", "scripts/build-app.sh", "scripts/test.sh", "scripts/dev-swift"]:
            proc = subprocess.run([bash, "-n", str(ROOT / rel)], capture_output=True, text=True, timeout=60)
            check(proc.returncode == 0, f"bash -n {rel}", proc.stderr.strip())
    else:
        print("SKIP bash -n (bash not found)")

    for line in BLOCKED:
        print(line)
    if FAILURES:
        print(f"RESULT: FAIL ({len(FAILURES)} failing checks)")
        return 1
    if BLOCKED:
        print(f"RESULT: BLOCKED ({len(BLOCKED)} parser-blocked checks; all other checks passed)")
        return 2
    print("RESULT: PASS (all distribution-definition checks passed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
