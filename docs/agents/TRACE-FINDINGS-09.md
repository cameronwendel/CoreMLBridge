# Agent 09 — TRACE-FINDINGS (read-only ANE trace investigation)

Local evidence only. The traces and probe JSON under
`CoreMLBridge/.build/ane-trace.9mERKH/` are gitignored and read-only for
this investigation: nothing from them is committed to git. This file
records aggregate counts, timings and verdicts only — no exported rows,
labels, process lists or device identifiers are reproduced here.
Temporary XML exports made during the investigation were written to a
local scratch directory outside the repository (deletion of that scratch
copy was approval-blocked in the agent terminal; it is outside git and
in Hermes scratch storage, which prunes idle entries);
`scripts/ane-trace-export.sh` reproduces the same export shapes in an
authorized terminal. No trace content was copied into git.

## Method (no recording, no privilege, no benchmarks)

Tools: `xcrun xctrace` version 27.3 (27C47), export of pre-existing
traces only. Each command ran with a 90 s timeout and exited 0:

```sh
xcrun xctrace export --input "$TRACE/cpu.trace"     --toc --output <scratch>/cpu-toc.xml
xcrun xctrace export --input "$TRACE/cpu-ane.trace" --toc --output <scratch>/cpu-ane-toc.xml
for p in cpu cpu-ane; do
  for t in ane-hw-intervals CoreAIProfile; do
    xcrun xctrace export --input "$TRACE/$p.trace" \
      --xpath "/trace-toc/run[@number='1']/data/table[@schema='$t']" \
      --output <scratch>/"$p-$t.xml"
  done
done
```

Extractable in this environment:

- Both TOCs exported successfully (26,354 and 26,360 bytes). Each TOC
  lists 64 tables; the schema-name sets are identical between the two
  traces and include both `ane-hw-intervals` and `CoreAIProfile`
  (consistent with `ANE-VERIFICATION.md`). A TOC alone establishes no
  event counts.
- Both per-table exports below exited 0 and produced schema+row XML in
  scratch (1.7–2.4 KB each). This differs from the earlier session note
  in `ANE-VERIFICATION.md` ("Trace export returned `Missing features`"):
  that failure is **not** reproduced for TOC/table exports here, and no
  claim is made about full-bundle export, which was not attempted.
- Both TOCs' target python process PID matches the corresponding probe
  JSON PID (98874 cpu, 98900 cpu-ane).

Not attempted: any Instruments/`xctrace` recording, privileged export,
benchmark, download or Swift build. `scripts/ane-trace-export.sh` was
syntax-checked (`sh -n`) but not executed; the manual commands above are
its equivalent.

## Prediction intervals vs trace clocks

Probe JSON (`cpu.json`, `cpu-ane.json`; intervals also tabulated in
`ANE-VERIFICATION.md`) and TOC trace start dates (millisecond
precision, so relative boundaries carry ~±1 ms):

| Policy | PID | Prediction interval (UTC) | Trace start (UTC) | Prediction rel. to trace start | Duration |
|---|---|---|---|---|---|
| cpu | 98874 | 23:31:13.102038–13.201216 | 23:31:05.802 | 7.300038–7.399216 s | 99.178 ms |
| cpu-ane | 98900 | 23:31:40.808060–40.967038 | 23:31:33.765 | 7.043060–7.202038 s | 158.978 ms |

Both JSON records: component `vision`, 300 repeats, atol/rtol 0.05,
outcome `correctness_check_passed_ane_unverified`,
`ane_evidence="unverified"`, `trace_reference=null`. Correctness is not
in dispute; hardware attribution is the open question. By itself,
`trace_reference=null` means the new schema validator must reject any
`verified` claim built from these JSON records alone.

## ANE table results (aggregate counts only)

`ane-hw-intervals` exported schema columns are start, duration,
channel name, event depth, event label, state and colour — there is
**no process/PID column**: this table is device/channel-wide. Row
timings below are trace-relative; durations are as exported
(gaps are seconds, far above the ±1 ms trace-start precision).

| Trace | Rows total | Row (start s, duration ms) | Row end (s) | Overlaps prediction interval? |
|---|---:|---|---|---|
| cpu | 1 | 2.642961, 22.44 | 2.665402 | No — ends 4.635 s before prediction start |
| cpu-ane | 2 | 3.415231, 590.62 | 4.005846 | No — ends 3.037 s before prediction start |
| cpu-ane | (2nd) | 4.017029, 20.27 | 4.037295 | No — ends 3.006 s before prediction start |

Row kinds (paraphrased; label strings are not reproduced): the cpu row
is an AneInference-load event whose label names a different, non-ViT
model; the cpu-ane rows are a Neural Engine compile event and an
AneInference-load event for an order-3 operation. All exported rows
report state Active. In both traces the rows sit in the model
load/compile phase (the probe loads the model, waits, then predicts;
prediction starts ~6.1 s after each JSON `started_utc`), seconds
before the prediction interval — none is a prediction-interval event
for the 300-prediction loop. The presence of an ANE row in the *cpu*
trace confirms this channel also carries other/unrelated device
activity, so row presence alone cannot attribute execution.

`CoreAIProfile`: schema present in both TOCs (its columns include
process/thread/model fields that could attribute activity), but the
exported table contains **0 rows in both traces**. There is therefore
no per-process, per-model Core AI event to correlate with either
prediction interval.

Overlap counts (also encoded as unit tests in `test_bench_schema.py`):
cpu 0/1 rows overlap; cpu-ane 0/2 rows overlap. No exported ANE event
correlates with a prediction interval.

## Verdict per component/configuration

Component: `vision` (the synthetic 2-block ViT fixture, M1, macOS 27.4,
coremltools 9.0). Taxonomy per `ANE-VERIFICATION.md`:

- **cpu policy — Unverified.** Correct prediction recorded, ANE
  attribution absent (0 overlapping `ane-hw-intervals` rows,
  0 `CoreAIProfile` rows). Not upgraded to "No ANE activity observed":
  that verdict requires a complete *attributable* trace, and the
  device-wide channel plus empty CoreAIProfile table do not establish
  attribution completeness.
- **cpu-ane policy — Planned, unverified.** A compute plan prefers the
  Neural Engine (54/56 nonconstant operations in the authorized plan
  recorded in `ANE-VERIFICATION.md`) and correctness passed, i.e.
  Planned at most. Runtime attribution is absent: the only exported
  ANE rows are compile/load events ending ≈3.0 s before the prediction
  interval, and `CoreAIProfile` is empty.

Overall: **Planned/Unverified** — unchanged from `docs/PERFORMANCE.md`
("Current best ANE evidence anywhere in project: Planned"). Nothing
here is BLOCKED: TOC and table export both worked; the blocker to
Verified is attribution (device-wide rows outside the interval, empty
per-process table, `trace_reference=null`), not export permission.

What Verified would require (future Hermes window, not this slice): a
recording in which per-process/per-model rows (e.g. a non-empty
CoreAIProfile-style table naming this component/PID) overlap the
prediction interval of a correct prediction, with the CPU control
inspected for comparable unrelated activity and no other model
workloads in the window. Device-wide `ane-hw-intervals` rows that
merely exist somewhere in the trace — especially in the cpu control
or during load/compile — will not meet that bar.
