"""Compare the active full runtime to uv.lock and report installed license evidence.

Read-only and offline. Package declarations and RECORD checks are not legal review.
"""
import argparse
from base64 import urlsafe_b64encode
from hashlib import sha256
from importlib import metadata
from pathlib import Path
import re
import tomllib

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs/THIRD-PARTY-LICENSES.md"


def canonical(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def declaration(info):
    expression = info.get("License-Expression")
    if expression:
        return expression
    legacy = info.get("License", "").strip()
    if legacy and len(legacy) <= 100 and "\n" not in legacy and legacy != "UNKNOWN":
        return legacy
    classifiers = [v.split(" :: ")[-1] for v in info.get_all("Classifier", [])
                   if v.startswith("License :: ")]
    return ", ".join(classifiers) or "Unverified"


def notice_count(package):
    count = 0
    for member in package.files or ():
        if not re.match(r"^(license|licence|copying|notice)(?:$|[._-])", member.name, re.I):
            continue
        data = member.read_binary()
        if not data or not member.hash or member.hash.mode != "sha256":
            raise ValueError(f"Missing notice or RECORD digest for {package.name}/{member.name}")
        digest = urlsafe_b64encode(sha256(data).digest()).decode("ascii").rstrip("=")
        if digest != member.hash.value:
            raise ValueError(f"Notice differs from RECORD for {package.name}/{member.name}")
        count += 1
    return count


def table():
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    direct = {canonical(re.match(r"[a-zA-Z0-9._-]+", entry).group())
              for entry in project["project"]["dependencies"] + project["dependency-groups"]["converter"]}
    expected = {canonical(p["name"]): p["version"] for p in lock["package"]
                if p["name"] != project["project"]["name"]}
    installed = {}
    for package in metadata.distributions():
        key = canonical(package.name)
        if key in installed:
            raise ValueError(f"Duplicate installed distribution: {key}")
        installed[key] = package
    if set(installed) != set(expected):
        raise ValueError(f"Wrong full runtime. Missing {sorted(expected.keys() - installed.keys())}, "
                         f"extra {sorted(installed.keys() - expected.keys())}")
    rows = ["| Distribution | Version | Dependency | Declared license | Notice files checked |",
            "| --- | --- | --- | --- | ---: |"]
    for key, version in sorted(expected.items()):
        package = installed[key]
        if version != package.version:
            raise ValueError(f"Version mismatch for {key}: {package.version} vs {version}")
        label = declaration(package.metadata).replace("|", "&#124;")
        kind = "Direct" if key in direct else "Transitive"
        rows.append(f"| {key} | {version} | {kind} | {label} | {notice_count(package)} |")
    return "\n".join(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare with the committed inventory")
    args = parser.parse_args()
    inventory = table()
    if args.check:
        if inventory not in DOC.read_text():
            raise SystemExit("Runtime inventory differs from docs/THIRD-PARTY-LICENSES.md")
        print("PASS installed versions, notice digests and inventory table")
    else:
        print(inventory)
