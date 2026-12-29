"""Agent 10 validation-harness skeleton: synthetic positive + negative tests.

This module is a *test-side skeleton*, not product conversion code. It encodes
the pre-registration rules from docs/agents/briefs/AGENT-10.md and
docs/INTERFACES.md (ValidationResult / CompatibilityReport) so a later real
runner can be plugged in only after owner approval of pinned corpus rows:

- exact pinned revision required (40-hex Hub sha or ``sha256-`` local digest);
  branch names such as ``main`` are blocked, never silently resolved;
- tolerance must be pre-registered (registered before the run starts, with a
  rationale); post-hoc tolerance changes are blocked;
- expected outputs must come from an independent source process, never from
  the candidate package itself;
- corrupt checkpoint / corrupt golden / cancellation / offline violations are
  ``blocked`` (kept in the denominator), distinct from numeric ``fail``;
- failed and blocked rows stay in every denominator, and synthetic results
  are reported separately from real-checkpoint results.

No downloads, no Core ML conversion, and no product imports happen here.
All cases below are synthetic fixtures built from small literal arrays.
"""

import csv
import hashlib
import math
import unittest
from pathlib import Path

EXACT_REVISION_HEX = 40
REPO_ID_TO_ROW = {}


def _is_exact_revision(revision):
    if not isinstance(revision, str):
        return False
    if revision.startswith("sha256-"):
        digest = revision[len("sha256-"):]
        return len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)
    return len(revision) == EXACT_REVISION_HEX and all(
        c in "0123456789abcdef" for c in revision)


def _flatten(values):
    flat = []
    for value in values:
        if isinstance(value, (list, tuple)):
            flat.extend(_flatten(value))
        else:
            flat.append(value)
    return flat


def _shape(values):
    shape = []
    current = values
    while isinstance(current, (list, tuple)):
        shape.append(len(current))
        if not current:
            break
        current = current[0]
    return tuple(shape)


def _reference_digest(revision, outputs):
    payload = revision + "|" + repr(outputs)
    return hashlib.sha256(payload.encode()).hexdigest()


def evaluate_case(case):
    """Evaluate one synthetic validation case -> ValidationResult-shaped dict.

    Case keys: revision, tolerance {atol, rtol, registered_seq, rationale} or
    None, run_seq, source_outputs, candidate_outputs, source_generated_by,
    expected_digest (optional), task_metric / task_metric_threshold
    (optional), plus simulated fault flags: source_load_error, cancelled,
    offline_required, network_attempted. ``synthetic`` marks fixture evidence.
    """
    reasons = []
    revision = case.get("revision")
    if not _is_exact_revision(revision):
        reasons.append("unpinned_revision")

    tolerance = case.get("tolerance")
    if tolerance is None:
        reasons.append("tolerance_missing")
    elif case.get("run_seq", 0) <= tolerance.get("registered_seq", 0):
        reasons.append("tolerance_not_preregistered")
    elif not tolerance.get("rationale"):
        reasons.append("tolerance_without_rationale")

    if case.get("source_generated_by") != "independent_source_process":
        reasons.append("source_not_independent")

    expected_digest = case.get("expected_digest")
    if expected_digest is not None and expected_digest != _reference_digest(
            revision, case.get("source_outputs")):
        reasons.append("corrupt_reference")

    if case.get("source_load_error"):
        reasons.append("corrupt_checkpoint")
    if case.get("offline_required") and case.get("network_attempted"):
        reasons.append("offline_violation")
    if case.get("cancelled"):
        reasons.append("cancelled")

    result = {
        "source_revision": revision,
        "tolerance": tolerance,
        "max_abs_error": None,
        "task_metric": case.get("task_metric"),
        "verdict": None,
        "reasons": reasons,
        "evidence": {"synthetic": bool(case.get("synthetic", True)),
                     "source_independent":
                         case.get("source_generated_by") == "independent_source_process"},
    }
    if reasons:
        result["verdict"] = "blocked"
        return result

    expected = case.get("source_outputs")
    actual = case.get("candidate_outputs")
    if _shape(expected) != _shape(actual) or len(_flatten(expected)) != len(_flatten(actual)):
        result["verdict"] = "fail"
        result["reasons"] = ["shape_mismatch"]
        return result

    flat_expected = _flatten(expected)
    flat_actual = _flatten(actual)
    if not all(math.isfinite(float(v)) for v in flat_actual):
        result["verdict"] = "fail"
        result["reasons"] = ["nonfinite_candidate"]
        return result
    if not all(math.isfinite(float(v)) for v in flat_expected):
        result["verdict"] = "blocked"
        result["reasons"] = ["corrupt_reference"]
        return result

    atol = float(tolerance["atol"])
    rtol = float(tolerance["rtol"])
    errors = [abs(float(a) - float(e)) for a, e in zip(flat_actual, flat_expected)]
    result["max_abs_error"] = max(errors) if errors else 0.0
    within = all(abs(float(a) - float(e)) <= atol + rtol * abs(float(e))
                 for a, e in zip(flat_actual, flat_expected))
    if not within:
        result["verdict"] = "fail"
        result["reasons"] = ["tolerance_exceeded"]
        return result

    threshold = case.get("task_metric_threshold")
    if threshold is not None and (case.get("task_metric") is None
                                  or float(case["task_metric"]) < float(threshold)):
        result["verdict"] = "fail"
        result["reasons"] = ["task_metric_below_threshold"]
        return result

    result["verdict"] = "pass"
    return result


def aggregate_report(rows):
    """CompatibilityReport-shaped rollup; failed/blocked stay in denominators.

    Each row: {category, outcome, evidence_kind: synthetic|real}. Synthetic
    and real denominators are always reported separately.
    """
    report = {"total": len(rows), "by_category": {}, "synthetic": {}, "real": {}}
    for row in rows:
        category = row["category"]
        bucket = row["evidence_kind"]
        outcome = row["outcome"]
        for section in (report["by_category"].setdefault(category, {}), report[bucket]):
            section[outcome] = section.get(outcome, 0) + 1
            section["denominator"] = section.get("denominator", 0) + 1
    return report


def _passing_case(**overrides):
    revision = "a" * 40
    case = {
        "revision": revision,
        "tolerance": {"atol": 0.05, "rtol": 0.05, "registered_seq": 1,
                      "rationale": "synthetic fixture tolerance registered before run"},
        "run_seq": 2,
        "source_outputs": [[1.0, 2.0], [3.0, 4.0]],
        "candidate_outputs": [[1.01, 2.01], [2.99, 4.02]],
        "source_generated_by": "independent_source_process",
        "task_metric": 1.0,
        "task_metric_threshold": 1.0,
        "synthetic": True,
    }
    case["expected_digest"] = _reference_digest(revision, case["source_outputs"])
    case.update(overrides)
    return case


def _corpus_rows():
    path = Path(__file__).resolve().parents[2] / "docs" / "agents" / "CORPUS-10.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


class CorpusManifestTests(unittest.TestCase):
    def setUp(self):
        self.rows = _corpus_rows()

    def test_corpus_has_at_least_forty_rows_with_category_minimums(self):
        self.assertGreaterEqual(len(self.rows), 40)
        counts = {}
        for row in self.rows:
            counts[row["category"]] = counts.get(row["category"], 0) + 1
        self.assertEqual(counts, {
            "text_generation": 10,
            "embeddings_classification": 8,
            "vision": 6,
            "audio": 5,
            "multimodal": 5,
            "hybrid_moe_statespace": 6,
        })

    def test_stress_cases_present(self):
        by_repo = {row["repo_id"]: row for row in self.rows}
        for repo in ("sentence-transformers/all-MiniLM-L6-v2",
                     "ibm-granite/granite-4.0-h-tiny",
                     "google/vit-base-patch16-224",
                     "openai/whisper-tiny",
                     "Qwen/Qwen3.5-0.8B"):
            self.assertIn(repo, by_repo)
            self.assertNotEqual(by_repo[repo]["stress_case"], "none")

    def test_every_row_unapproved_and_unpinned(self):
        for row in self.rows:
            with self.subTest(corpus_id=row["corpus_id"]):
                self.assertEqual(row["approval"], "no")
                self.assertEqual(row["revision"], "TO_PIN_AT_APPROVAL")

    def test_held_out_marked_in_every_category(self):
        categories = {row["category"] for row in self.rows}
        for category in categories:
            with self.subTest(category=category):
                held = [r for r in self.rows
                        if r["category"] == category and r["held_out"] == "yes"]
                self.assertGreaterEqual(len(held), 1)

    def test_unknown_sizes_labeled_estimates(self):
        for row in self.rows:
            with self.subTest(corpus_id=row["corpus_id"]):
                self.assertTrue(row["size_status"].startswith("estimate"),
                                row["size_status"])
                self.assertTrue(row["size_estimate_basis"])


class HarnessPositiveTests(unittest.TestCase):
    def test_synthetic_pass_within_preregistered_tolerance(self):
        result = evaluate_case(_passing_case())
        self.assertEqual(result["verdict"], "pass", result)
        self.assertEqual(result["reasons"], [])
        self.assertAlmostEqual(result["max_abs_error"], 0.02, places=9)
        self.assertEqual(result["source_revision"], "a" * 40)
        self.assertTrue(result["evidence"]["synthetic"])
        self.assertTrue(result["evidence"]["source_independent"])


class HarnessBlockedTests(unittest.TestCase):
    def assert_blocked(self, case, code):
        result = evaluate_case(case)
        self.assertEqual(result["verdict"], "blocked", result)
        self.assertIn(code, result["reasons"])
        return result

    def test_branch_revision_blocked(self):
        self.assert_blocked(_passing_case(revision="main"), "unpinned_revision")

    def test_candidate_generated_source_blocked(self):
        self.assert_blocked(_passing_case(source_generated_by="candidate_package"),
                            "source_not_independent")

    def test_posthoc_tolerance_blocked(self):
        case = _passing_case()
        case["tolerance"] = dict(case["tolerance"], registered_seq=99)
        self.assert_blocked(case, "tolerance_not_preregistered")

    def test_missing_tolerance_blocked(self):
        self.assert_blocked(_passing_case(tolerance=None), "tolerance_missing")

    def test_corrupt_reference_digest_blocked(self):
        self.assert_blocked(_passing_case(expected_digest="0" * 64), "corrupt_reference")

    def test_corrupt_checkpoint_blocked(self):
        self.assert_blocked(_passing_case(source_load_error=True), "corrupt_checkpoint")

    def test_cancellation_blocked_not_pass(self):
        self.assert_blocked(_passing_case(cancelled=True), "cancelled")

    def test_offline_violation_blocked(self):
        self.assert_blocked(
            _passing_case(offline_required=True, network_attempted=True),
            "offline_violation")


class HarnessFailureTests(unittest.TestCase):
    def assert_fail(self, case, code):
        result = evaluate_case(case)
        self.assertEqual(result["verdict"], "fail", result)
        self.assertIn(code, result["reasons"])
        return result

    def test_numeric_exceedance_fails_with_max_error(self):
        result = self.assert_fail(
            _passing_case(candidate_outputs=[[1.0, 2.0], [3.0, 4.5]]),
            "tolerance_exceeded")
        self.assertAlmostEqual(result["max_abs_error"], 0.5, places=9)

    def test_nonfinite_candidate_fails(self):
        self.assert_fail(_passing_case(candidate_outputs=[[1.0, float("nan")], [3.0, 4.0]]),
                         "nonfinite_candidate")

    def test_shape_mismatch_fails(self):
        self.assert_fail(_passing_case(candidate_outputs=[[1.0, 2.0]]), "shape_mismatch")

    def test_task_metric_below_threshold_fails(self):
        self.assert_fail(_passing_case(task_metric=0.5), "task_metric_below_threshold")


class AggregationTests(unittest.TestCase):
    def test_failed_and_blocked_stay_in_denominator(self):
        rows = [
            {"category": "vision", "outcome": "pass", "evidence_kind": "synthetic"},
            {"category": "vision", "outcome": "fail", "evidence_kind": "synthetic"},
            {"category": "vision", "outcome": "blocked", "evidence_kind": "synthetic"},
            {"category": "vision", "outcome": "blocked", "evidence_kind": "real"},
        ]
        report = aggregate_report(rows)
        self.assertEqual(report["total"], 4)
        self.assertEqual(report["by_category"]["vision"]["denominator"], 4)
        self.assertEqual(report["synthetic"]["denominator"], 3)
        self.assertEqual(report["real"]["denominator"], 1)
        self.assertEqual(report["real"]["blocked"], 1)


if __name__ == "__main__":
    unittest.main()
