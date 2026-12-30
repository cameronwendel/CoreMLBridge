# CoreMLBridge third-party inventory

## Scope and evidence

The December 30, 2026 check compared the managed arm64 macOS runtime
with `uv.lock`. Its 10 direct and 24 transitive Python distributions
matched the exact locked versions, with no extra distributions. The
virtual project entry is excluded. The check also matched 45 installed
license, copyright or notice files against their local wheel RECORD
digests. This is an offline consistency check. RECORD is supplied by the
same installation, so this check does not independently authenticate it.

The table gives the package's declared license expression, short legacy
license field or license classifier, in that order. Generic labels are
preserved. The counts cover filenames beginning with LICENSE, LICENCE,
COPYING or NOTICE, followed by a separator or the end of the name.
A count of zero means no matching file was found in this installation.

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

## What ships

The application contains the Swift executable, the Python worker sources,
the lock and project files, installation scripts, and the arm64 `uv`
executable. The build checks for `uv` 0.9.16 and copies
[its MIT notice](../scripts/licenses/uv-MIT.txt) to `uv-LICENSE-MIT.txt`
alongside the project's own LICENSE. The Python environment is installed
separately. `Package.swift` declares no external Swift package dependencies.

## Managed Python environment

| Distribution | Version | Dependency | Declared license | Notice files checked |
| --- | --- | --- | --- | ---: |
| attrs | 26.1.0 | Transitive | MIT | 1 |
| cattrs | 26.2.1 | Transitive | MIT | 1 |
| certifi | 2026.11.20 | Transitive | MPL-2.0 | 1 |
| cffi | 2.1.1 | Transitive | MIT-0 | 1 |
| charset-normalizer | 3.5.3 | Transitive | MIT | 1 |
| coremltools | 9.0 | Direct | BSD | 2 |
| filelock | 4.7.0 | Transitive | MIT | 1 |
| fsspec | 2026.9.0 | Transitive | BSD-3-Clause | 1 |
| hf-xet | 1.8.2 | Transitive | Apache-2.0 | 1 |
| huggingface-hub | 0.36.0 | Direct | Apache | 1 |
| idna | 3.22 | Transitive | BSD-3-Clause | 1 |
| jinja2 | 3.1.6 | Transitive | BSD License | 1 |
| markupsafe | 3.0.4 | Transitive | BSD-3-Clause | 1 |
| ml-dtypes | 0.5.4 | Direct | Apache-2.0 | 2 |
| mpmath | 1.3.0 | Transitive | BSD | 1 |
| networkx | 3.6.1 | Transitive | BSD-3-Clause | 1 |
| numpy | 1.26.4 | Direct | BSD License | 4 |
| packaging | 26.4 | Transitive | Apache-2.0 OR BSD-2-Clause | 3 |
| pillow | 11.3.0 | Direct | MIT-CMU | 1 |
| protobuf | 7.37.1 | Transitive | BSD-3-Clause | 1 |
| pyaml | 26.7.0 | Transitive | WTFPL | 1 |
| pycparser | 3.12 | Transitive | BSD-3-Clause | 1 |
| pyyaml | 6.0.5 | Transitive | MIT | 1 |
| regex | 2026.12.31 | Transitive | Apache-2.0 AND CNRI-Python | 1 |
| requests | 2.34.2 | Transitive | Apache-2.0 | 2 |
| safetensors | 0.7.0 | Direct | Apache Software License | 1 |
| soundfile | 0.14.0 | Direct | BSD 3-Clause License | 3 |
| sympy | 1.13.1 | Transitive | BSD | 2 |
| tokenizers | 0.22.2 | Direct | Apache Software License | 0 |
| torch | 2.5.1 | Direct | BSD-3-Clause | 2 |
| tqdm | 4.70.2 | Transitive | MPL-2.0 AND MIT | 1 |
| transformers | 4.57.3 | Direct | Apache 2.0 License | 1 |
| typing-extensions | 4.16.0 | Transitive | PSF-2.0 | 1 |
| urllib3 | 2.8.1 | Transitive | MIT | 1 |

## Remaining release review

Redistribution review remains **UNVERIFIED**. In particular, the previous
inventory guessed BSD for ml-dtypes. The installed distribution declares
Apache-2.0 and includes an Eigen MPL 2.0 notice. The soundfile wheel
includes an LGPL 2.1 COPYING file alongside the Python license.
NumPy and PyTorch include additional native component notices.
The tokenizers wheel reports an Apache Software License classifier but
provided no matching notice file. Review the corresponding upstream
license and bundled native dependencies before a public binary release.
The table does not establish that every component shares its package's
license.

## Reproduce

Use the Python 3.11 interpreter in the managed full converter environment
on Apple silicon, without downloading packages.

```bash
python -I scripts/ci/runtime-inventory.py --check
```

After updating `pyproject.toml` and `uv.lock`, run the command without
`--check` to print the new table. Review changes to distribution files,
native components and notices before updating this record.
