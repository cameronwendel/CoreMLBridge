# CoreMLBridge — Performance (observed vs predicted vs target are separate)

## December 30 M1 checks

The first full idle pass runs the validated Core ML CPU reference first
and tries the local source next when present. A quick benchmark that
defers source clears the previous daily completion time. A retained
rotation cannot hide an untried source behind the previous shortlist.
An attempted failure stays ineligible and does not force constant retries.
Manual selections and power settings still apply.

On the 128-token MiniLM ML Program import, the **All** compute policy
repeatedly triggered a native signal 11 in Espresso during input copying.
A standalone Swift program reproduced it. Under All, the app now compiles
the package once and sends real token IDs to a child through local pipes.
A stateless session reuses an idle worker. Each explicit KV generation
owns one worker for the whole prefix and continuation. The KV cache stays
inside that process. A transport failure, crash or 60-second prediction
timeout retires the child. Cancellation does not request a CPU retry.
Each binary message is limited to 64 MiB. End-to-end comparisons include
process startup and transport where applicable. Prediction-only time
measures the Core ML call inside the worker.

On the M1, the benchmark excluded the crashing All trial and completed
CPU, source, CPU + GPU and CPU + Neural Engine. All three successful Core ML
plans preferred CPU for all 167 operations. A separate real All request
crashed the worker and automatic CPU recovery reproduced all 384 MiniLM
embedding elements exactly. The release executable also matched two
CPU references over a single pipe session and exited cleanly at EOF.
An isolated GPT test used CPU for deterministic comparison, replayed
three sequences and matched the uncached top token at every position.
These results do not verify physical Neural Engine activity.

When a compute retry succeeds, the app records a failure for the requested
route and excludes the combined timing from the speed comparison. Automatic
selection suppresses that route for the affected model and workload until
a later qualified measurement. Each result carries its own measurement
time so copying an earlier result into a refreshed report cannot erase
the failure. An explicit manual selection still takes precedence.

### Compression checks

We measured the original 128-token MiniLM package and separate candidates.
Sizes include all files in each Model.mlpackage. These are storage results.

| Format | Bytes | Local quality result |
| --- | ---: | --- |
| Original | 89,938,813 | Validated reference |
| INT8 | 22,881,188 | Passed, maximum synthetic error 0.0183247 |
| Mixed | 58,036,847 | Passed, maximum synthetic error 0.015431 |
| INT4 | — | Rejected on synthetic numerical tolerance |

Both accepted copies preserved all eight fixed-text nearest neighbors
and met the 0.99 vector cosine threshold. After each trial the SHA-256
hashes of all ten original import files were unchanged. INT4 left no
published candidate. This does not measure performance, energy or
quality on user data.

## December 29 measurements and simulation

On M1, the persistent MiniLM PyTorch CPU worker matched a fresh one-shot
embedding on all 100 requests with one model load. The first request took
4,193 ms. The next 99 had median 23.14 ms and p95 24.71 ms. Median
round-trip time outside the session was 0.90 ms, including routing, JSON,
pipes and client overhead. This is a single repeated input and does not
isolate backend switching cost. See [reproduction](wave6/VALIDATION.md).

The updated Python mirror ages observations per choice. A confident CPU
reference and one confident challenger suffice for the initial comparison.
Failure of the challenger expands the search within the existing time
budget. On the default synthetic table, 48/60 received a challenger,
work fell 42%, median regret was zero, p95 regret was 4.32% and no failed
configurations won. Across seeds 2000 through 2019, workload reductions
ranged from 22% to 52% (median 39%). Median table p95 was 8.30%, with
a worst table of 44.14%. No failed configurations won. The 50% workload
and 25% p95 targets are not consistently met. The simulation charges five
configurations for expanded searches and does not measure device latency.

## Earlier observations

- MiniLM (128-token, legacy package, no source parity): CPU median
  ~15.9 ms, CPU+GPU ~17.4 ms (n=5); CPU+ANE/All plans failed code -7.
- M1 ViT probe (synthetic 2-block ViT, 300-prediction loops, atol/rtol
  0.05): CPU 99.2 ms loop vs CPU+ANE 159.0 ms. Batch medians: b1
  0.124/0.232 ms, b4 0.374/0.396 ms, b16 1.080/0.943 ms (CPU / CPU+ANE).
- Quantization probe (small BERT): int8 + mixed passed 8+8 checks;
  int4 rejected (held-out label flip); accepted copies NOT shown faster.

**ANE / M1 ViT (Agent 09 read-only trace analysis, 2026-12-28).**
Documented earlier probe: b1 CPU 0.124 vs CPU+ANE 0.232 ms; b4 0.374/0.396;
b16 1.080/0.943 (~12.7% at b16, no variance published); compute plan
preferred ANE for 54/56 ops (Planned only). Trace re-analysis:
`ane-hw-intervals` cpu 1 row / cpu-ane 2 rows, all compile/load events
ending 3.0–4.6s before the prediction intervals (0 overlap, device-wide,
no PID); `CoreAIProfile` 0 rows in both traces; the cpu control trace
carries an unrelated-model ANE row. Verdicts: cpu policy **Unverified**,
cpu-ane **Planned-unverified**. The b16 figure must not be cited as verified
ANE benefit. No Verified/Beneficial claim exists in this repo.

Baseline (serialized `./scripts/test.sh`): `00b887d` Python 177 OK, Swift 45
executed / 0 failures / 2 skipped; latest `477ff36` Python 307 OK, Swift 45
executed / 0 failures / 2 skipped. Synthetic slice results are labeled
synthetic and are not product measurements.

## Earlier synthetic evaluation before per-choice aging

Targets (proposed, reported even where missed): −50% benchmarking workload
vs exhaustive; median selected latency within 10% of best eligible; p95
overhead within 25% of best; zero promotions of correctness-failed configs.
Synthetic actuals (60 held-out rows): ungated predictor −60% workload
(2.0 vs 5.0 configs), median regret 0.0%, p95 overhead proxy 42.7%
(**misses** the 25% target), 0 promotions across 22 trap workloads.
Python mirror of the Swift-gated arm (0.65 gate): coverage 0/60 → 0% workload
reduction. These numbers come from a generated latency table, not device
measurement. Rerunning the updated mirror after the routing fixes reproduced
these aggregate results. Agent 09's schema is merged. The synthetic harness
still needs a separate adapter for measured benchmark records.

## Hardware evidence levels

Available < Compatible < Requested < Planned < Verified < Beneficial.
Current best ANE evidence anywhere in project: Planned. Verified
requires attributable trace activity during a correct prediction,
correlated against a CPU-only control (ANE-VERIFICATION.md procedure).

### Initial benchmark replay with partial training data

Run `python scripts/initial_routing.py` for the fixed seed or add
`--seed 30000 --tables 100` for 100 independent synthetic tables.
Unlike the historical exhaustive-training experiment, each training workload
contributes only the configurations the initial benchmark would try. A
qualified Core ML CPU reference defers source. Each held-out workload compares
the fastest-completion recommendation with the best qualified initial choice.
The predictor is frozen for the held-out split.

The fixed seed tried 168 of 240 configurations (30% fewer). Median latency
regret was zero and p95 was 42.55%. Across 6,000 held-out workloads the replay
tried 15,212 of 24,000 configurations (36.62% fewer). No failed or untried
configuration was selected and no workload lacked a recommendation.
69 of 100 tables met the 25% p95 target. None met the 50% work target.
With four baseline policies, testing the CPU reference and a challenger
already consumes half the exhaustive budget. Every expansion lowers savings.

These counts assume complete attempts, preclassified outcomes and a qualified
CPU reference. They exclude time limits, background trials and manual locks.
The generated tables contain no optional packages. The replay retains optional
engines when supplied. This measures simulated attempts and latency regret,
not elapsed benchmark time, power or hardware placement.
