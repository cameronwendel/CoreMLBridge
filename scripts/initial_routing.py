"""Replay initial benchmark selection on synthetic, preclassified workloads.

Requires a qualified CPU reference and complete initial candidate lists in Swift
order. Source is deferred. Counts attempts, not elapsed time, hardware placement
or timed partial runs. No manual locks or background learning in the test split.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Python"))
from bridge.adaptive_eval import (
    AdaptivePredictorMirror, CPU_ONLY, Observation, TARGETS, _percentile,
    generate_table, initial_challenger, recommend,
)


def initial_rows(workload, challenger=None):
    configs = workload.configs
    baseline = [c for c in configs if c.choice[0] == "coreml"]
    if not baseline or baseline[0].choice != CPU_ONLY or not baseline[0].qualified:
        raise ValueError("Expected a qualified CPU reference first")
    if len({c.choice for c in configs}) != len(configs):
        raise ValueError("Duplicate configuration")
    extras = [c for c in configs if c.choice[0] not in ("coreml", "source")]
    quick = next((c for c in baseline[1:] if c.choice == challenger), None)
    if quick is None:
        return baseline + extras
    attempted = [baseline[0], quick]
    if not quick.qualified:
        attempted.extend(c for c in baseline[1:] if c is not quick)
    return attempted + extras


def replay(table, *, selector=recommend):
    predictor = AdaptivePredictorMirror()
    table = list(table)
    for w in table:
        if w.split != "train":
            continue
        rows = initial_rows(w, initial_challenger(predictor, w.features))
        # RoutingMemory records completed rows before failures. Order matters
        # because the predictor evicts older records at capacity.
        for c in rows:
            if c.kind in ("qualified", "correctness_failed"):
                predictor.record(w.features, c.choice, c.median_ms, c.qualified)
        for c in rows:
            if c.kind == "crashed":
                predictor.record(w.features, c.choice, 0., False)

    attempted = exhaustive = unsafe = missing = count = 0
    regrets = []
    for w in table:
        if w.split != "test":
            continue
        full = initial_rows(w)
        rows = initial_rows(w, initial_challenger(predictor, w.features))
        count += 1
        attempted += len(rows)
        exhaustive += len(full)
        observations = [Observation(c.choice, w.workload_id, c.median_ms,
                                    succeeded=c.kind != "crashed", qualified=c.qualified)
                        for c in rows]
        choice = selector(observations, w.workload_id, goal="fastestCompletion")
        if choice is None:
            missing += 1
            continue
        selected = next((c for c in rows if c.choice == choice), None)
        if selected is None or not selected.qualified:
            unsafe += 1
            continue
        best = min(c.median_ms for c in full if c.qualified)
        regrets.append((selected.median_ms - best) / best)
    if not count:
        raise ValueError("Expected held-out workloads")
    regrets.sort()
    return dict(test_workloads=count, attempted_configs=attempted,
                exhaustive_initial_configs=exhaustive, work_reduction=1-attempted/exhaustive,
                median_regret=_percentile(regrets, 50), p95_regret=_percentile(regrets, 95),
                unsafe_choices=unsafe, no_choice=missing)


def summarize(seed, tables):
    if tables < 1:
        raise ValueError("Expected at least one table")
    runs = [replay(generate_table(seed=seed+i)) for i in range(tables)]
    totals = {k: sum(r[k] for r in runs) for k in (
        "test_workloads", "attempted_configs", "exhaustive_initial_configs",
        "unsafe_choices", "no_choice")}
    if tables == 1:
        return runs[0]
    safe = [r for r in runs if not r["unsafe_choices"] and not r["no_choice"]]
    return dict(totals,
                work_reduction=1-totals["attempted_configs"]/totals["exhaustive_initial_configs"],
                tables_meeting_work_target=sum(
                    r["work_reduction"] >= TARGETS["workload_reduction_vs_exhaustive"] for r in safe),
                tables_meeting_p95_target=sum(
                    r["p95_regret"] <= TARGETS["p95_overhead_proxy_vs_best_eligible"] for r in safe))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--tables", type=int, default=1)
    args = parser.parse_args()
    if args.tables < 1:
        parser.error("--tables must be positive")
    result = summarize(args.seed, args.tables)
    print(json.dumps(dict(seed=args.seed, tables=args.tables, synthetic_initial=result), indent=2))
    sys.exit(int(bool(result["unsafe_choices"] or result["no_choice"])))
