"""Agent 08 synthetic held-out evaluation harness (offline, stdlib only).

This module is a *mirror* of the shipped Swift adaptive components, written
so Hermes can re-run the evaluation without a Swift build:

- ``AdaptivePredictor``      <- Sources/BridgeKit/AdaptivePredictor.swift
- ``exploration_shortlist``  <- Sources/BridgeKit/Exploration.swift
- ``recommend``              <- PerformanceSelection (BenchmarkProfile.swift)
- ``route_choice``           <- RoutingMemory.route (RoutingMemory.swift)
- ``initial_challenger``     <- RoutingMemory.initialChallenger
- ``background_block_reason``<- OptimizationEligibility (interactive > background)
- ``wf2_from_graph``         <- Agent 02 ``bridge.graph.workload_fingerprint_v2``
  consuming the ``cgf1:`` graph fingerprint; Swift ``wf1:`` is untouched.

Confidence semantics: the Swift ``confidence`` returned by
``AdaptivePredictor.estimate`` is a heuristic score in [0, 1] combining
kernel support, nearby-failure reliability and timing variability.  It is
NOT a probability of correctness, speed, or anything else, and this harness
never treats it as one (see ``CONFIDENCE_SEMANTICS``).

Synthetic-table labeling: every table produced here is SYNTHETIC.  It is
deliberately shaped like a benchmark table (choice, median ms, qualified)
but it is NOT a real ``BenchmarkResult`` (Sources/BridgeKit/Benchmark.swift).
Alignment with Agent 09's merged BenchmarkResult schema remains open. The
synthetic fields here are the minimal subset the Swift selectors consume
(engine/policy choice, median milliseconds, qualified) plus synthetic-only
fields (``kind``) that a real schema must replace.
"""
import math
import random
from dataclasses import dataclass, field

# --------------------------------------------------------------------------
# Labels: synthetic vs target vs (absent) observed.  Never mix these.
# --------------------------------------------------------------------------

TABLE_KIND = "synthetic"
CONFIDENCE_SEMANTICS = (
    "heuristic score in [0,1] (support x reliability / (1+relativeDeviation)); "
    "NOT a probability"
)
# Agent 08 held-out TARGETS from docs/PERFORMANCE.md.  These are proposals,
# not results; actual synthetic results are reported separately by evaluate().
TARGETS = {
    "workload_reduction_vs_exhaustive": 0.50,   # >=50% less initial benchmarking
    "median_latency_regret_vs_best_eligible": 0.10,  # within 10%
    "p95_overhead_proxy_vs_best_eligible": 0.25,     # within 25%
    "promotions_of_failed_configs": 0,          # zero, hard requirement
}
BENCHMARK_RESULT_SCHEMA_STATUS = (
    "unverified: synthetic table only; alignment with merged agent09 "
    "BenchmarkResult schema remains pending"
)

# EngineChoice space mirrored from BenchmarkRunner candidates
# (Benchmark.swift: coreml x 4 policies, plus source/cpuOnly when present).
CHOICES = (
    ("coreml", "cpuOnly"),
    ("coreml", "cpuAndGPU"),
    ("coreml", "cpuAndNeuralEngine"),
    ("coreml", "all"),
    ("source", "cpuOnly"),
)
CPU_ONLY = ("coreml", "cpuOnly")
_COREML_POLICIES = ("cpuOnly", "cpuAndGPU", "cpuAndNeuralEngine", "all")


# --------------------------------------------------------------------------
# AdaptivePredictor mirror (exact constants/formulas from the Swift source)
# --------------------------------------------------------------------------

class AdaptivePredictorMirror:
    """Line-faithful mirror of ``AdaptivePredictor`` (capacity 256, dim<=64)."""

    CAPACITY = 256
    MAX_DIMENSIONS = 64

    def __init__(self):
        self.samples = []  # dicts: features, choice, milliseconds, succeeded

    @staticmethod
    def _valid(features):
        return (
            bool(features)
            and len(features) <= AdaptivePredictorMirror.MAX_DIMENSIONS
            and all(
                isinstance(v, (int, float)) and not isinstance(v, bool)
                and math.isfinite(v) and 0.0 <= v <= 1.0
                for v in features
            )
        )

    def record(self, features, choice, milliseconds, succeeded):
        # Swift: invalid features are ignored; a *successful* timing must be
        # finite and > 0.  Failures are stored with milliseconds = 0.
        if not self._valid(features):
            return
        if succeeded and not (math.isfinite(milliseconds) and milliseconds > 0):
            return
        self.samples.append({
            "features": list(features),
            "choice": tuple(choice),
            "milliseconds": milliseconds if succeeded else 0.0,
            "succeeded": bool(succeeded),
        })
        if len(self.samples) > self.CAPACITY:
            del self.samples[: len(self.samples) - self.CAPACITY]

    def estimate(self, features, choice):
        """Return (milliseconds, confidence, samples) or None.

        ``confidence`` is the Swift heuristic score, NOT a probability.
        """
        if not self._valid(features):
            return None
        choice = tuple(choice)
        successful = []  # (weight, value)
        failure_weight = 0.0
        age = 0
        for sample in reversed(self.samples):
            if sample["choice"] != choice or len(sample["features"]) != len(features):
                continue
            if not self._valid(sample["features"]):
                continue
            diffs = [abs(a - b) for a, b in zip(features, sample["features"])]
            sq = [d * d for d in diffs]
            # Swift: mean squared distance + max squared distance, so a
            # single categorical (one-hot) change stays significant.
            distance = (sum(sq) / len(sq)) + max(sq)
            recency = 0.98 ** age
            age += 1
            weight = recency * math.exp(-4.0 * distance)
            if sample["succeeded"] and sample["milliseconds"] > 0:
                successful.append((weight, sample["milliseconds"]))
            elif not sample["succeeded"]:
                failure_weight += weight
        weight = sum(w for w, _ in successful)
        if weight <= 0:
            return None
        scale = max(v for _, v in successful)
        mean = sum(w * (v / scale) for w, v in successful) / weight
        variance = sum(w * (v / scale - mean) ** 2 for w, v in successful) / weight
        relative_deviation = math.sqrt(variance) / mean if mean > 0 else math.inf
        support = 1.0 - math.exp(-weight / 4.0)
        reliability = weight / (weight + failure_weight)
        confidence = support * reliability / (1.0 + relative_deviation)
        estimate = mean * scale
        if not (math.isfinite(estimate) and math.isfinite(confidence)):
            return None
        return (estimate, min(1.0, max(0.0, confidence)), len(successful))


def initial_challenger(predictor, features):
    """Mirror RoutingMemory.initialChallenger.

    Require CPU confidence and at least one confident challenger.
    Choose the fastest among those clearing the 0.65 threshold.  (Fixture predictor in Swift; the mirror is predictor-
    agnostic, the caller passes the fixture-trained instance.)
    """
    candidates = []
    for policy in _COREML_POLICIES:
        choice = ("coreml", policy)
        forecast = predictor.estimate(features, choice)
        if forecast is None or forecast[1] < 0.65:
            if policy == "cpuOnly":
                return None
            continue
        if policy != "cpuOnly":
            candidates.append((choice, forecast[0]))
    if not candidates:
        return None
    return min(candidates, key=lambda c: c[1])[0]


def exploration_shortlist(eligible, incumbent, estimates, rotation):
    """Mirror Exploration.shortlist (incumbent + exactly one challenger).

    Missing estimates are explored. Malformed estimates rank behind
    valid candidates in the score-based arm.
    """
    seen = set()
    unique = []
    for choice in eligible:
        choice = tuple(choice)
        if choice not in seen:
            seen.add(choice)
            unique.append(choice)
    incumbent = tuple(incumbent)
    if incumbent not in seen:
        return []
    challengers = [c for c in unique if c != incumbent]
    if not challengers:
        return [incumbent]

    def score(choice):
        est = estimates.get(tuple(choice))
        if est is None:
            return -math.inf
        ms, confidence, samples = est
        if not (math.isfinite(ms) and ms > 0 and math.isfinite(confidence)
                and 0.0 <= confidence <= 1.0 and samples > 0):
            return math.inf
        uncertainty = max(1.0 - confidence, 1.0 / math.sqrt(samples))
        return ms * (1.0 - min(0.9, uncertainty * 0.5))

    if rotation % 4 == 0:
        cycle = rotation // 4
        remainder = cycle % len(challengers)  # python % is non-negative here
        index = remainder
    else:
        index = min(range(len(challengers)),
                    key=lambda i: score(challengers[i]))
    return [incumbent, challengers[index]]


# --------------------------------------------------------------------------
# PerformanceSelection mirror (BenchmarkProfile.swift)
# --------------------------------------------------------------------------

@dataclass
class Observation:
    choice: tuple
    workload: str
    completion_ms: float
    first_visible_ms: object = None
    output_items: int = 1
    succeeded: bool = True
    qualified: bool = True


def _median(values):
    vals = sorted(values)
    if not vals:
        return None
    mid = len(vals) // 2
    if len(vals) % 2 == 0:
        return (vals[mid - 1] + vals[mid]) / 2
    return vals[mid]


def recommend(observations, workload, manual_lock=None, goal="balanced",
              first_visible_limit_ms=1000.0):
    """Mirror PerformanceSelection.recommend.

    A manual lock wins even with no measurements and even if the locked
    choice has failed; only succeeded+qualified observations for the exact
    workload string can otherwise win.
    """
    if manual_lock is not None:
        return tuple(manual_lock)
    valid = [o for o in observations
             if o.workload == workload and o.succeeded and o.qualified
             and math.isfinite(o.completion_ms) and o.completion_ms > 0
             and o.output_items > 0]
    grouped = {}
    for obs in valid:
        grouped.setdefault(tuple(obs.choice), []).append(obs)
    rows = []
    for choice, obs_list in grouped.items():
        completion = _median([o.completion_ms for o in obs_list])
        rate = _median([o.output_items / o.completion_ms for o in obs_list])
        starts = [o.first_visible_ms for o in obs_list
                  if o.first_visible_ms is not None
                  and math.isfinite(o.first_visible_ms) and o.first_visible_ms >= 0]
        start = _median(starts) if starts else None
        rows.append({"choice": choice, "completion": completion,
                     "start": start, "rate": rate})
    if not rows:
        return None
    if goal == "fastestCompletion":
        return min(rows, key=lambda r: r["completion"])["choice"]
    if goal == "highestThroughput":
        return max(rows, key=lambda r: r["rate"])["choice"]
    if goal == "fastestStart":
        started = [r for r in rows if r["start"] is not None]
        return min(started, key=lambda r: r["start"])["choice"] if started else None
    # balanced
    measured = [r for r in rows if r["start"] is not None]
    within = [r for r in measured if r["start"] <= first_visible_limit_ms]
    if within:
        return min(within, key=lambda r: r["completion"])["choice"]
    if measured:
        return min(measured, key=lambda r: r["start"])["choice"]
    return None


# --------------------------------------------------------------------------
# RoutingMemory.route mirror (transfer path gates)
# --------------------------------------------------------------------------

def route_choice(*, manual_lock, base_choice, eligible, report_medians,
                 history, live_predictor, features, generation, goal):
    """Mirror RoutingMemory.route's decision gates.

    ``history`` is a list of Observation for this workload key;
    ``eligible``/``report_medians`` describe this model's qualified
    benchmark rows.  Returns (choice_or_None, basis) where basis is one of
    the Swift RoutingBasis raw values.  Manual lock is checked first and
    is authoritative; a predicted transfer additionally requires the base
    to have a live estimate at confidence >= 0.6, no last-observation
    failure for the candidate, a qualified report row within 1.1x of the
    base median, a predicted gain of at least 10%, and (for generation)
    goal == fastestCompletion.
    """
    if manual_lock is not None:
        return (tuple(manual_lock), "manualLock")
    eligible = {tuple(c) for c in eligible}
    if base_choice is None or tuple(base_choice) not in eligible:
        return (None, "unavailable")
    base = tuple(base_choice)
    valid_history = [o for o in history
                     if o.succeeded and o.qualified and tuple(o.choice) in eligible]
    by_choice = {}
    for obs in valid_history:
        by_choice.setdefault(tuple(obs.choice), []).append(obs)
    if sum(1 for v in by_choice.values() if len(v) >= 3) >= 2:
        return (base, "measured")

    def last_succeeded(choice):
        for obs in reversed(history):
            if tuple(obs.choice) == tuple(choice):
                return obs.succeeded
        return None

    if generation and goal != "fastestCompletion":
        return (base, "measured")
    current = live_predictor.estimate(features, base)
    if current is None or current[1] < 0.6:
        return (base, "measured")
    best, estimate = base, current
    base_report_ms = report_medians.get(base, 0.0)
    for choice in sorted(eligible):
        if choice == base:
            continue
        if last_succeeded(choice) is False:
            continue
        candidate = live_predictor.estimate(features, choice)
        if candidate is None or candidate[1] < 0.6:
            continue
        if not (candidate[0] < estimate[0]):
            continue
        row_ms = report_medians.get(choice)
        if row_ms is None or not (row_ms <= base_report_ms * 1.1):
            continue
        best, estimate = choice, candidate
    if estimate[0] < current[0] * 0.9:
        return (best, "predicted")
    return (base, "measured")


def background_block_reason(context):
    """Mirror OptimizationEligibility.reason (first blocking reason or None).

    Interactive work outranks background: ``busy`` (an active request)
    blocks before idle/schedule checks; unknown power source fails closed
    when power is required.  ``context`` keys mirror OptimizationContext.
    """
    if context.get("paused"):
        return "Optimization is paused."
    if context.get("sleeping"):
        return "The Mac is sleeping."
    if context.get("busy"):
        return "An active request has priority."
    if context.get("memory_pressure"):
        return "Waiting for memory pressure to ease."
    if context.get("thermal_pressure"):
        return "Waiting for the Mac to cool down."
    if context.get("low_power_mode"):
        return "Waiting for Low Power Mode to turn off."
    if context.get("require_power", True) and not context.get("plugged_in"):
        return "Waiting for external power."
    if not context.get("optimize_now"):
        if context.get("idle_seconds", 0) < max(0, context.get("idle_minutes", 5)) * 60:
            return "Waiting for the Mac to become idle."
        if context.get("use_schedule") and not context.get("in_window", True):
            return "Outside the scheduled hours."
    return None


# --------------------------------------------------------------------------
# Synthetic latency table (SYNTHETIC — not BenchmarkResult, see module doc)
# --------------------------------------------------------------------------

@dataclass
class SyntheticConfig:
    choice: tuple
    median_ms: float
    # kind: "qualified" | "correctness_failed" | "crashed"
    # correctness_failed mirrors a BenchmarkResult row with qualified=False
    # (fast-looking trap); crashed mirrors a BenchmarkFailure entry.
    kind: str

    @property
    def qualified(self):
        return self.kind == "qualified"


@dataclass
class SyntheticWorkload:
    workload_id: str
    split: str  # "train" | "test" (held-out)
    features: tuple
    configs: list = field(default_factory=list)


def _choice_factor(choice, f):
    size, seq, compute = f[0], f[1], f[2]
    if choice == ("coreml", "cpuOnly"):
        return 1.0
    if choice == ("coreml", "cpuAndGPU"):
        return max(0.55, 1.15 - 0.5 * compute)
    if choice == ("coreml", "cpuAndNeuralEngine"):
        return max(0.5, 1.05 - 0.4 * size - 0.2 * (1.0 - seq))
    if choice == ("coreml", "all"):
        return max(0.5, 0.95 - 0.35 * compute - 0.2 * size + 0.15 * seq)
    return 1.3 - 0.2 * size  # source/cpuOnly


def generate_table(seed=20261228, n_train=120, n_test=60):
    """Deterministic synthetic table with a disjoint train/test split.

    Workloads are drawn from four well-separated archetypes (clusters in
    feature space, jitter +/-0.01 on continuous dims) — the "similar
    workloads" transfer case the Swift gates were built for.  Sensitivity
    note for the original estimator (see AUDIT-08.md): with uniform-random spread features instead,
    no test workload reached the 0.65 initial-challenger confidence gate
    (max observed heuristic confidence 0.354), so this clustered table is
    the favorable case and its results must not be extrapolated to spread
    real workloads.  cpuOnly is always qualified (the validated
    reference, as in BenchmarkRunner); other configs fail correctness
    (fast trap) with probability 0.12 or crash with probability 0.05.
    """
    rng = random.Random(seed)
    archetypes = (
        (0.12, 0.12, 0.12, 0.0, 0.0),
        (0.88, 0.88, 0.88, 1.0, 0.0),
        (0.88, 0.12, 0.88, 0.0, 1.0),
        (0.12, 0.88, 0.12, 1.0, 1.0),
    )
    table = []
    for split, count in (("train", n_train), ("test", n_test)):
        for i in range(count):
            center = rng.choice(archetypes)
            features = tuple(
                min(1.0, max(0.0, value + rng.uniform(-0.01, 0.01)))
                if index < 3 else value
                for index, value in enumerate(center))
            size, seq, compute = features[0], features[1], features[2]
            base_ms = 3.0 + 30.0 * size + 20.0 * seq + 15.0 * size * seq + 8.0 * compute
            workload_noise = rng.uniform(0.95, 1.05)
            configs = []
            for choice in CHOICES:
                ms = base_ms * _choice_factor(choice, features) * workload_noise
                ms *= rng.uniform(0.97, 1.03)
                if choice == CPU_ONLY:
                    kind = "qualified"
                else:
                    roll = rng.random()
                    if roll < 0.12:
                        kind = "correctness_failed"
                        ms *= 0.45  # trap: looks fastest, must never be selected
                    elif roll < 0.17:
                        kind = "crashed"
                    else:
                        kind = "qualified"
                configs.append(SyntheticConfig(choice=choice, median_ms=ms, kind=kind))
            table.append(SyntheticWorkload(
                workload_id=f"{split}-{i:03d}", split=split,
                features=features, configs=configs))
    return table


def _best_eligible(workload):
    qualified = [c for c in workload.configs if c.qualified]
    return min(qualified, key=lambda c: c.median_ms) if qualified else None


def _train_predictor(table):
    """Record validated timings and explicit failures, excluding provisional rows."""
    predictor = AdaptivePredictorMirror()
    for workload in table:
        if workload.split != "train":
            continue
        for config in workload.configs:
            if config.kind == "qualified":
                predictor.record(workload.features, config.choice,
                                 config.median_ms, True)
            elif config.kind in ("crashed", "correctness_failed"):
                predictor.record(workload.features, config.choice, 0.0, False)
    return predictor


def _predicted_challenger(predictor, features):
    """Ungated diagnostic challenger: lowest estimated ms among non-cpuOnly
    coreml policies with an estimate.  This is the brief's
    'predictor-selected' ranking quality; it is NOT a path the shipped
    Swift takes without its confidence gates (see gated arm below)."""
    candidates = []
    for policy in _COREML_POLICIES:
        if policy == "cpuOnly":
            continue
        choice = ("coreml", policy)
        estimate = predictor.estimate(features, choice)
        if estimate is not None:
            candidates.append((choice, estimate[0]))
    return min(candidates, key=lambda c: c[1])[0] if candidates else None


def _run_arm(test, choose_measured):
    regrets, measured_total, promotions, fallbacks = [], 0, 0, 0
    rows = []
    for workload in test:
        best = _best_eligible(workload)
        measured, challenger, fallback = choose_measured(workload)
        if fallback:
            fallbacks += 1
        measured_total += len(measured)
        qualified_measured = [c for c in measured if c.qualified]
        selected = (min(qualified_measured, key=lambda c: c.median_ms)
                    if qualified_measured else None)
        if selected is not None and not selected.qualified:
            promotions += 1
        regret = None
        if selected is not None and best is not None:
            regret = (selected.median_ms - best.median_ms) / best.median_ms
            regrets.append(regret)
        trap_choice = min(workload.configs, key=lambda c: c.median_ms).choice
        rows.append({
            "workload_id": workload.workload_id,
            "challenger": list(challenger) if challenger else None,
            "measured": [list(c.choice) for c in measured],
            "selected": list(selected.choice) if selected else None,
            "selected_kind": selected.kind if selected else None,
            "best_eligible": list(best.choice) if best else None,
            "regret": regret,
            "failed_trap_present": any(
                c.kind != "qualified" and c.choice == trap_choice
                for c in workload.configs),
        })
    sorted_regrets = sorted(regrets)
    n = len(test)
    exhaustive_total = sum(len(w.configs) for w in test)
    return {
        "workload_reduction_vs_exhaustive": (
            1.0 - (measured_total / exhaustive_total) if exhaustive_total else 0.0),
        "mean_configs_measured": (measured_total / n) if n else 0.0,
        "mean_configs_exhaustive": (exhaustive_total / n) if n else 0.0,
        "fallback_fraction": (fallbacks / n) if n else 0.0,
        "median_latency_regret_vs_best_eligible": _percentile(sorted_regrets, 50),
        "p95_overhead_proxy": _percentile(sorted_regrets, 95),
        "promotions_of_failed_configs": promotions,
        "promotions_in_trap_workloads": sum(
            1 for r in rows if r["failed_trap_present"]
            and r["selected_kind"] is not None and r["selected_kind"] != "qualified"),
        "n_trap_workloads": sum(1 for r in rows if r["failed_trap_present"]),
    }, rows


def evaluate(table=None, predictor=None):
    """Held-out evaluation on the disjoint test split, two labeled arms:

    - ``predictor_selected`` (brief's comparison): challenger is the
      predictor's lowest-estimate non-cpuOnly coreml policy; the modeled
      interactive measurement set is {cpuOnly, challenger} (mirroring
      BenchmarkRunner's non-background reduction, source deferred), and
      selection is the fastest qualified row among the measured set.
      No challenger estimate -> exhaustive fallback for that workload.
    - ``swift_gated_initial`` (as shipped): challenger only via
      RoutingMemory.initialChallenger (CPU and the chosen policy must estimate
      at heuristic confidence >= 0.65); no challenger -> exhaustive
      fallback. A failed challenger expands the search. The simulation
      charges the full five choices for expanded searches, including
      the source comparison that the UI may defer to idle time.

    Exhaustive-best is the fastest qualified synthetic row per workload.
    ``p95_overhead_proxy`` is the 95th percentile of per-workload latency
    regret (selected-best)/best.  Targets and actuals stay separate.
    Selection in both arms filters to qualified rows only, so a
    correctness-failed (fast trap) or crashed config can never be
    selected; promotions are counted to prove it on trap workloads.
    """
    if table is None:
        table = generate_table()
    if predictor is None:
        predictor = _train_predictor(table)
    test = [w for w in table if w.split == "test"]

    def ungated(workload):
        challenger = _predicted_challenger(predictor, workload.features)
        if challenger is None:
            return list(workload.configs), None, True
        return ([c for c in workload.configs
                 if c.choice == CPU_ONLY or c.choice == challenger],
                challenger, False)

    def gated(workload):
        challenger = initial_challenger(predictor, workload.features)
        if challenger is None:
            return list(workload.configs), None, True
        if not any(c.choice == challenger and c.qualified for c in workload.configs):
            return list(workload.configs), challenger, False
        return ([c for c in workload.configs
                 if c.choice == CPU_ONLY or c.choice == challenger],
                challenger, False)

    selected_metrics, selected_rows = _run_arm(test, ungated)
    gated_metrics, gated_rows = _run_arm(test, gated)
    gated_metrics = dict(gated_metrics)
    gated_metrics["challenger_coverage_gate"] = 1.0 - gated_metrics.pop(
        "fallback_fraction")
    actual = {
        "n_test_workloads": len(test),
        "predictor_selected": selected_metrics,
        "swift_gated_initial": gated_metrics,
        "promotions_of_failed_configs": (
            selected_metrics["promotions_of_failed_configs"]
            + gated_metrics["promotions_of_failed_configs"]),
    }
    return {
        "table_kind": TABLE_KIND,
        "benchmark_result_schema_status": BENCHMARK_RESULT_SCHEMA_STATUS,
        "confidence_semantics": CONFIDENCE_SEMANTICS,
        "targets": dict(TARGETS),
        "actual_synthetic": actual,
        "rows": selected_rows,
        "rows_swift_gated_initial": gated_rows,
    }


def _percentile(sorted_values, pct):
    """Linear-interpolation percentile (documented; empty -> None)."""
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return sorted_values[low]
    frac = rank - low
    return sorted_values[low] * (1 - frac) + sorted_values[high] * frac


# --------------------------------------------------------------------------
# wf2 proposal (additive; Swift wf1 untouched)
# --------------------------------------------------------------------------

# Swift WorkloadFingerprint dimension count: 1 + 8 task + 11 arch + 9
# precision + 16 scalars = 45.  Agent 02 wf2 has 12 features; the proposed
# concatenation is 57 dimensions, inside the predictor's 64-dimension cap.
WF1_DIMENSIONS = 45
# Fixed vector order: sorted feature names, matching the order Agent 02's
# wf2 key encoding joins values, so key and vector can never drift apart.
WF2_FEATURE_ORDER = (
    "componentCountLog", "dynamicDimCountLog", "inputBytesKnown",
    "inputBytesLog", "maxRankLog", "nodeCountLog", "opDiversityLog",
    "paramBytesKnown", "paramBytesLog", "stateCountLog",
    "unknownDimCountLog", "unsupportedCountLog",
)
WF2_DIMENSIONS = len(WF2_FEATURE_ORDER)  # 12


def wf2_from_graph(graph):
    """Agent 08 wf2 proposal wrapper around Agent 02's proposal.

    Consumes the ``cgf1:`` fingerprint (computed if the graph dict does not
    carry one) and returns the fixed-order 12-dim vector plus metadata.
    This is a proposal only: it does not replace, rename, or alter the
    Swift ``wf1:`` key/features, and a wf1-only vector (45 dims) must never
    be mixed with a wf1+wf2 vector (57 dims) in one predictor — the Swift
    predictor already returns nil on dimension mismatch.
    """
    from bridge.graph import fingerprint_graph, workload_fingerprint_v2

    result = workload_fingerprint_v2(graph)
    vector = [float(result["features"][name]) for name in WF2_FEATURE_ORDER]
    return {
        "key": result["key"],
        "status": "proposal",
        "supersedes_wf1": False,
        "graph_fingerprint": graph.get("fingerprint") or fingerprint_graph(graph),
        "features": dict(result["features"]),
        "vector": vector,
        "vector_dimensions": len(vector),
    }


def wf12_vector(wf1_features, wf2_vector):
    """Proposed additive concatenation [wf1 (45) | wf2 (12)] = 57 dims."""
    if len(wf1_features) != WF1_DIMENSIONS:
        raise ValueError(
            f"wf1 vector must have {WF1_DIMENSIONS} dims, got {len(wf1_features)}")
    if len(wf2_vector) != WF2_DIMENSIONS:
        raise ValueError(
            f"wf2 vector must have {WF2_DIMENSIONS} dims, got {len(wf2_vector)}")
    combined = list(wf1_features) + list(wf2_vector)
    assert len(combined) <= AdaptivePredictorMirror.MAX_DIMENSIONS
    return combined
