"""Read public Hub metadata for the draft corpus. No weights, tokens or repository code."""
import concurrent.futures
import csv
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def inventory(row):
    repo = row["repo_id"]
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo) or ".." in repo:
        raise ValueError("Invalid Hub ID")
    result = dict(corpus_id=row["corpus_id"], repo_id=repo, revision="", access="unresolved",
                  safetensors_bytes="", license_metadata="", model_type="", tokenizer_json="")
    response = subprocess.run(
        ["curl", "-q", "--proto", "=https", "-fsSL", "--max-time", "35",
         "--max-filesize", "8388608", f"https://huggingface.co/api/models/{repo}?blobs=true"],
        capture_output=True)
    if response.returncode:
        return result
    info = json.loads(response.stdout)
    if info.get("private") is not False or not re.fullmatch("[0-9a-f]{40}", info.get("sha", "")):
        return result
    if info.get("id", "").lower() != repo.lower():
        return result
    files = {s["rfilename"]: s.get("size") for s in info.get("siblings", [])}
    sizes = [size for name, size in files.items() if re.fullmatch(r"model(-[0-9]+-of-[0-9]+)?\.safetensors", name)]
    license_id = (info.get("cardData") or {}).get("license", "")
    model_type = (info.get("config") or {}).get("model_type", "")
    result.update(revision=info["sha"], access="public" if info.get("gated") is False else "restricted",
                  safetensors_bytes=sum(sizes) if sizes and all(type(x) is int for x in sizes) else "",
                  license_metadata=license_id if re.fullmatch(r"[a-z0-9][a-z0-9.+_-]*", str(license_id)) else "",
                  model_type=model_type if re.fullmatch(r"[a-zA-Z0-9_]+", str(model_type)) else "",
                  tokenizer_json="yes" if "tokenizer.json" in files else "no")
    return result


if __name__ == "__main__":
    with (ROOT / "docs/agents/CORPUS-10.csv").open() as f:
        rows = list(csv.DictReader(f))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(inventory, rows))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(results[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
