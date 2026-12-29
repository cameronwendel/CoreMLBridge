# Agent 11 — Fresh-user workflow audit (UX-AUDIT-11)

Scope: paste HF URL → check → approve download → convert → run, audited
against the Phase-4 gate ("ordinary user installs, imports, runs without
Terminal", `docs/MASTER-STATUS.md`) and the README app workflow. The
verbatim 13-item handoff list is referenced by the briefs but is not
checked into this repo, so rows below are labeled by workflow step.
Line anchors are at this slice's tip (`feature/11-macos-app`); only the
slice in the brief §2 was implemented — everything else is named
remaining work, and no Terminal-required step was introduced.

| # | Fresh-user step | State | Evidence / anchor |
|---|---|---|---|
| 1 | Install and open the app without Terminal | **BLOCKED (remaining)** | README build is `./scripts/setup.sh` + `./scripts/build-app.sh` from a checkout (README.md:16-22); Settings instructs running `scripts/setup.sh` (App.swift SettingsView footer). Ad-hoc unsigned build; signing/notarization/installer is Agent 12 + owner approval territory. Not worsened by this slice. |
| 2 | Paste a Hugging Face URL (or pick a local folder) | Pre-existing | `ConversionView` source picker + URL/local field and Examples menu (`Sources/CoreMLBridge/ConversionView.swift:27-54`). |
| 3 | Check the model before any download | Pre-existing | `Workspace.inspect()` (`Workspace.swift:197`) → preview grid with repository, pinned revision, family/task, size, export format, required-files disclosure (`ConversionView.swift:78-108`). Remote inspection fetches config/index only, disclosed in-view (`ConversionView.swift:73`). |
| 4 | Approve the pinned revision + file list | Pre-existing | Alert listing repository, revision, size, required files (`ConversionView.swift:135-145`); `Workspace.convert()` re-pins revision from preview and refuses empty file lists (`Workspace.swift:205-215`); worker enforces the same approval (`Python/bridge/pipeline.py:60-63`, read-only here). |
| 5 | Convert to Core ML in-app | Pre-existing; hardened here | `Workspace.convert()` (`Workspace.swift:205`). This slice: a blocked conversion result is recorded with its diagnostic instead of being auto-benchmarked (`Workspace.swift` `isBlocked` branch in `convert()`). |
| 6 | Run inference from the GUI with an example | Pre-existing; hardened here | Example fill + Run in `InferenceView`; Run now gated on `model.isRunnable` (`InferenceView.swift:95`), and `Workspace.predict()` refuses blocked models itself (`Workspace.swift:425`). |
| 7 | See *why* a model cannot run | **Implemented this slice** | Decodable blocked: diagnostic text in the detail view (`InferenceView.swift` blocked branch). Undecodable/null-metadata: `LocalModel.scanLibrary(in:)` returns a `LibraryDiagnostic` naming the failed schema constraint (`Sources/BridgeKit/Model.swift:168,237`) and the sidebar lists it under "Blocked / unreadable records" (`App.swift:146-165`). Refusals name the diagnostic (`Workspace.refusalMessage`, `Workspace.swift:322`). |
| 8 | Tell full / hybrid / alternative / blocked apart at a glance | **Implemented this slice** | `LocalModel.statusLabel` (distinct per status incl. legacy) in sidebar rows and detail header (`Model.swift:257`, `App.swift:132`, `InferenceView.swift:46`), with per-status icon/tint. `alternative` is labeled "not a Core ML conversion"; `blocked` is labeled "not runnable". |
| 9 | Know measured vs predicted vs target performance | **Implemented this slice (routing label)** | `RoutingMemory.route` now also returns a typed `RoutingBasis` (`RoutingMemory.swift`); the recommendation reads "Measured recommendation ·", "Predicted recommendation ·", or "Locked ·" (`PerformanceView.swift:101`, `Workspace.swift:312`). Benchmark section is headed "Measured benchmark" with a separation caption; the balanced-goal stepper was already labeled "target". ANE physical execution remains unverified and the view still says so. |
| 10 | Lock an engine/precision manually; lock survives failures | Pre-existing, untouched | Lock menu + "stays selected if it fails" (`PerformanceView.swift`); lock-first precedence in `RoutingMemory.route`. This slice does not modify lock semantics; a written test asserts the lock survives blocked refusals. |
| 11 | Export a validated Core ML package | Pre-existing; hardened here | Toolbar export disabled unless validated with components (`App.swift` toolbar), `DeveloperExport` guard (`Sources/BridgeKit/DeveloperExport.swift:6`, untouched). This slice adds `isBlocked` to the disabled condition and a `Workspace.export` refusal (`Workspace.swift:362`). |
| 12 | Recover / retry a failed or blocked import | Pre-existing for decodable records; partial for diagnostics | "Retry import" button + `Workspace.retryImport()` (`InferenceView.swift`, `Workspace.swift:346`). Remaining: undecodable diagnostic rows offer only "Show in Finder" — a re-inspect/retry action from the diagnostic row is named remaining work. |
| 13 | Understand errors without Terminal or log files | Partial (pre-existing) | Errors/messages surface in `ActivityView` (`App.swift`) and model diagnostics in-view. Remaining: the row-1 setup instruction is still a Terminal step (no in-app installer or log export exists); named remaining work for Agent 12/Hermes, not introduced here. |

## Named remaining work (not implemented by this slice)

- **R-11-A (install without Terminal):** one-click installer / signed build so
  `scripts/setup.sh` (App.swift Settings footer, ConversionView warning) is no
  longer a fresh-user prerequisite. Owner: Agent 12 + Hermes/owner approvals
  (signing, notarization spend).
- **R-11-B (diagnostic-row recovery):** "Re-inspect" action on
  "Blocked / unreadable records" sidebar rows, reusing
  `Workspace.retryImport()` semantics where a repository/revision can be
  leniently parsed from `bridge.json`.
- **R-11-C (X1 publisher fix):** lead-owned P-03a (explicit
  `status="blocked"`, `components=[]` for unvalidated schema-1 text
  packages in `Python/bridge/pipeline.py:132-135`). This slice supplies the
  Swift pairing test only; until Hermes lands P-03a, already-published
  missing-status records still decode as legacy by design.
- **R-11-D (direct library-callers):** `TextPipeline.run` /
  `BenchmarkRunner.run` are `BridgeKit` files outside this slice's owned
  `Model.swift`-additive scope; blocked refusal is enforced at every
  `Workspace` entry point (the app path). A future BridgeKit-owned guard
  inside those types would close the non-app callers.
