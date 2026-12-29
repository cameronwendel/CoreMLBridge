# CoreMLBridge — Third-Party License Inventory

Seeded by Agent 12 from `LICENSE`, `pyproject.toml`, `uv.lock`, and
`Package.swift` at commit `ba09952d4b6604fcad6c42687cb288ed437138a8`.
Hermes/owner must verify every "candidate" license below against the
package's own license text/metadata before any release ships; publishing
or redistributing anything on the strength of an unverified entry is a
release blocker, not a paperwork shortcut.

## Status legend

- **VERIFIED-IN-REPO** — license text was read from a file in this repository in this slice.
- **CANDIDATE-UNVERIFIED** — an SPDX-style guess recorded to focus the verification pass. It was **not** checked against package metadata in this slice (no downloads were permitted), so treat it as unconfirmed.
- **UNVERIFIED** — no license asserted at all yet.

## This project

| Component | Version / source | License | Status |
|---|---|---|---|
| CoreMLBridge app and worker source | `LICENSE` (repo root) | MIT — Copyright (c) 2026 Cameron Wendel | **VERIFIED-IN-REPO** (text read in this slice) |

Model weights, tokenizers, and datasets are **not** covered by the MIT
license above and are not redistributed by this project: the repository
gitignores `Models/`, `*.safetensors`, `*.mlpackage/`, and similar
artifacts, and `README.md` states that weights have their own licenses.
Anyone exporting or sharing a converted model must review the source
checkpoint's license separately.

## Direct Python dependencies (`pyproject.toml`)

Base group (installed by every `scripts/setup.sh` mode):

| Package | Pinned in `pyproject.toml` | Locked in `uv.lock` | Candidate license | Status |
|---|---|---|---|---|
| huggingface-hub | `==0.36.0` | 0.36.0 | Apache-2.0 | CANDIDATE-UNVERIFIED |
| ml-dtypes | `==0.5.4` | 0.5.4 | BSD-3-Clause | CANDIDATE-UNVERIFIED |
| numpy | `==1.26.4` | 1.26.4 | BSD-3-Clause | CANDIDATE-UNVERIFIED |
| safetensors | `==0.7.0` | 0.7.0 | Apache-2.0 | CANDIDATE-UNVERIFIED |
| tokenizers | `==0.22.2` | 0.22.2 | Apache-2.0 | CANDIDATE-UNVERIFIED |

Converter group (`--no-group converter` in `scripts/setup.sh --direct` omits this group):

| Package | Constraint in `pyproject.toml` | Locked in `uv.lock` | Candidate license | Status |
|---|---|---|---|---|
| coremltools | `==9.0` | 9.0 | BSD-3-Clause | CANDIDATE-UNVERIFIED |
| torch | `==2.5.1` | 2.5.1 | BSD-3-Clause | CANDIDATE-UNVERIFIED |
| transformers | `==4.57.3` | 4.57.3 | Apache-2.0 | CANDIDATE-UNVERIFIED |
| Pillow | `>=10,<12` | 11.3.0 | MIT-CMU (HPND-style) | CANDIDATE-UNVERIFIED |
| soundfile | `>=0.12,<1` | 0.14.0 | BSD-3-Clause | CANDIDATE-UNVERIFIED — also confirm any bundled native library terms for the locked wheel |

Packaging note (observed in `scripts/build-app.sh`): the `.app` bundle
copies the project's own `Python/bridge/*.py`, `Python/worker.py`, and
`LICENSE`. It does **not** bundle the `.venv` third-party packages,
which stay outside the application (see `README.md`). Re-check this if
packaging ever changes to embed dependencies.

## Transitive Python dependencies (`uv.lock` only)

Licenses are **UNVERIFIED** for every row below; only name/version were
seeded. Verify from package metadata before release — several of these
reach far beyond the direct list.

| Package | Locked version | License status |
|---|---|---|
| attrs | 26.1.0 | UNVERIFIED |
| cattrs | 26.2.1 | UNVERIFIED |
| certifi | 2026.11.20 | UNVERIFIED |
| cffi | 2.1.1 | UNVERIFIED |
| charset-normalizer | 3.5.3 | UNVERIFIED |
| filelock | 4.7.0 | UNVERIFIED |
| fsspec | 2026.9.0 | UNVERIFIED |
| hf-xet | 1.8.2 | UNVERIFIED |
| idna | 3.22 | UNVERIFIED |
| jinja2 | 3.1.6 | UNVERIFIED |
| markupsafe | 3.0.4 | UNVERIFIED |
| mpmath | 1.3.0 | UNVERIFIED |
| networkx | 3.6.1 | UNVERIFIED |
| packaging | 26.4 | UNVERIFIED |
| protobuf | 7.37.1 | UNVERIFIED |
| pyaml | 26.7.0 | UNVERIFIED |
| pycparser | 3.12 | UNVERIFIED |
| pyyaml | 6.0.5 | UNVERIFIED |
| regex | 2026.12.31 | UNVERIFIED |
| requests | 2.34.2 | UNVERIFIED |
| sympy | 1.13.1 | UNVERIFIED |
| tqdm | 4.70.2 | UNVERIFIED |
| typing-extensions | 4.16.0 | UNVERIFIED |
| urllib3 | 2.8.1 | UNVERIFIED |

Count check: 35 `[[package]]` entries in `uv.lock` = 1 virtual project
package (`coremlbridge-worker` 0.1.0, not third-party) + 10 direct
dependencies above + 24 transitive entries above.

## Swift dependencies

**None.** `Package.swift` at the seed commit declares no
`.package(...)` dependencies and no external targets; `BridgeKit`,
`CoreMLBridge`, and both test targets depend only on each other and on
Apple SDK frameworks. Apple platform frameworks are governed by Apple's
terms, not inventoried here — mark as UNVERIFIED/not-in-scope rather
than assuming redistribution rights beyond normal SDK use.

## Update procedure (same change, every dependency change)

1. Add the new pin to `pyproject.toml` and regenerate `uv.lock`.
2. Add a row above with the exact locked version.
3. Verify the license from the package's own metadata/license text in a
   Hermes/owner-approved window (this slice was forbidden downloads, so
   no entry above claims that verification).
4. Check compatibility with distributing the app under MIT, including
   whether the package (or any native library inside its wheel) is
   bundled into `dist/CoreMLBridge.app` or remains an external
   environment dependency.
5. Never add a dependency that requires executing downloaded repository
   code implicitly; `trust_remote_code=False` remains mandatory.
