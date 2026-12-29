"""Reset-correctness tests for bridge.state.ModelState (Agent 06).

Stdlib-only synthetic fixtures: no torch, no checkpoints, no downloads.
Positive cases show prefill/decode/reset happy paths; negative cases show
session A state never leaks to session B (cross-session ops, stale fences,
old session after rebind, reset via the wrong session, snapshot aliasing).
"""

import unittest

from bridge.state import (
    CapacityError,
    ModelState,
    PositionError,
    SessionMismatchError,
    StateError,
)


def make(owner="decoder", session="A", **overrides):
    config = dict(num_layers=2, num_kv_heads=1, head_dim=2, recurrent_dim=2,
                  max_positions=8, dtype="float32", session_id=session)
    config.update(overrides)
    return ModelState(owner, **config)


class ConstructionTests(unittest.TestCase):
    def test_fresh_state_is_empty_and_zero(self):
        state = make()
        self.assertTrue(state.is_empty)
        self.assertEqual(state.length, 0)
        self.assertEqual(state.recurrent_snapshot("A"), ((0.0, 0.0), (0.0, 0.0)))
        self.assertEqual(state.kv_snapshot("A", 0), ())
        self.assertEqual(state.fence, ("A", 0))

    def test_invalid_construction_rejected(self):
        for overrides in (
            dict(num_layers=0), dict(num_layers=True), dict(num_kv_heads=-1),
            dict(head_dim=0), dict(recurrent_dim=0), dict(max_positions=0),
            dict(dtype="float64"), dict(session_id=""), dict(session_id=7),
        ):
            with self.subTest(overrides=overrides), self.assertRaises(StateError):
                make(**overrides)
        with self.assertRaises(StateError):
            ModelState("")
        with self.assertRaises(StateError):
            ModelState(None)

    def test_recurrent_dim_defaults_to_head_dim(self):
        state = ModelState("decoder", head_dim=3, session_id="A")
        self.assertEqual(state.recurrent_dim, 3)
        self.assertEqual(state.recurrent_snapshot("A")[0], (0.0, 0.0, 0.0))


class StepTests(unittest.TestCase):
    def test_prefill_then_decode_positions_are_contiguous(self):
        state = make()
        self.assertEqual(state.prefill("A", [1.0, 2.0]), (0, 1))
        self.assertEqual(state.decode_step("A", 3.0), 2)
        self.assertEqual(state.length, 3)
        for layer in (0, 1):
            entries = state.kv_snapshot("A", layer)
            self.assertEqual([pos for pos, _, _ in entries], [0, 1, 2])

    def test_synthetic_step_values_are_deterministic(self):
        state = make()
        state.append_step("A", 1.0)
        # layer 0: key=(1,2) value=(1,0); layer 1: key=(2,3) value=(2,1)
        self.assertEqual(state.kv_snapshot("A", 0)[0][1:], ((1.0, 2.0), (1.0, 0.0)))
        self.assertEqual(state.kv_snapshot("A", 1)[0][1:], ((2.0, 3.0), (2.0, 1.0)))
        # recurrent: 0.5*0 + token*(layer+1)+j
        self.assertEqual(state.recurrent_snapshot("A"), ((1.0, 2.0), (2.0, 3.0)))
        state.append_step("A", 2.0)
        # layer 0: 0.5*(1,2) + (2,3) = (2.5, 4.0)
        self.assertEqual(state.recurrent_snapshot("A")[0], (2.5, 4.0))

    def test_append_kv_and_apply_recurrent_primitives(self):
        state = make()
        state.append_kv("A", 0, 0, (1, 2), (3, 4))
        self.assertEqual(state.apply_recurrent("A", 0, (1, 1), decay=0.0), (1.0, 1.0))
        self.assertEqual(state.apply_recurrent("A", 0, (1, 3), decay=0.5), (1.5, 3.5))
        self.assertFalse(state.is_empty)

    def test_out_of_order_and_duplicate_positions_rejected(self):
        state = make()
        with self.assertRaises(PositionError):
            state.append_kv("A", 0, 1, (0, 0), (0, 0))  # skips position 0
        state.append_kv("A", 0, 0, (0, 0), (0, 0))
        with self.assertRaises(PositionError):
            state.append_kv("A", 0, 0, (0, 0), (0, 0))  # duplicate
        self.assertEqual(state.layer_length(0), 1)  # failures appended nothing

    def test_capacity_overflow_rejected_without_mutation(self):
        state = make(max_positions=2)
        state.prefill("A", [1.0, 2.0])
        before = state.content_digest()
        with self.assertRaises(CapacityError):
            state.decode_step("A", 3.0)
        with self.assertRaises(CapacityError):
            state.prefill("A", [3.0])
        self.assertEqual(state.content_digest(), before)
        self.assertEqual(state.length, 2)

    def test_invalid_vectors_and_scalars_rejected(self):
        state = make()
        for call in (
            lambda: state.append_kv("A", 0, 0, (1, 2, 3), (0, 0)),  # wrong width
            lambda: state.append_kv("A", 0, 0, (1, float("nan")), (0, 0)),
            lambda: state.append_kv("A", 0, 0, (True, 0), (0, 0)),
            lambda: state.append_kv("A", 9, 0, (0, 0), (0, 0)),  # bad layer
            lambda: state.apply_recurrent("A", 0, (1, 1), decay=1.5),
            lambda: state.append_step("A", float("inf")),
        ):
            with self.assertRaises(StateError):
                call()
        self.assertTrue(state.is_empty)


class ResetAndSessionTests(unittest.TestCase):
    def test_reset_clears_everything_and_restores_fresh_digest(self):
        state = make()
        state.prefill("A", [1.0, 2.0])
        fence = state.reset(session_id="A")
        self.assertEqual(fence, ("A", 1))
        self.assertTrue(state.is_empty)
        self.assertEqual(state.content_digest(), make().content_digest())
        # Same session keeps working after reset, positions restart at 0.
        self.assertEqual(state.decode_step("A", 5.0), 0)

    def test_session_a_state_never_leaks_to_session_b_instance(self):
        a = make(session="A")
        b = make(session="B")
        a.prefill("A", [1.0, 2.0, 3.0])
        self.assertEqual(b.length, 0)
        self.assertTrue(b.is_empty)
        self.assertEqual(b.content_digest(), make(session="B").content_digest())
        self.assertNotEqual(a.content_digest(), b.content_digest())

    def test_cross_session_operations_rejected_and_state_unchanged(self):
        state = make(session="A")
        state.prefill("A", [1.0])
        before = state.content_digest()
        for call in (
            lambda: state.append_step("B", 9.0),
            lambda: state.append_kv("B", 0, 1, (0, 0), (0, 0)),
            lambda: state.apply_recurrent("B", 0, (1, 1)),
            lambda: state.kv_snapshot("B", 0),
            lambda: state.recurrent_snapshot("B"),
            lambda: state.snapshot("B"),
            lambda: state.reset(session_id="B"),
        ):
            with self.assertRaises(SessionMismatchError):
                call()
        self.assertEqual(state.content_digest(), before)

    def test_begin_session_rebinds_and_rejects_old_session(self):
        state = make(session="A")
        state.prefill("A", [1.0, 2.0])
        old_fence = state.fence
        self.assertEqual(state.begin_session("B"), ("B", 1))
        self.assertTrue(state.is_empty)
        with self.assertRaises(SessionMismatchError):
            state.append_step("A", 1.0)
        with self.assertRaises(SessionMismatchError):
            state.append_step("B", 1.0, fence=old_fence)
        self.assertEqual(state.decode_step("B", 1.0, fence=state.fence), 0)

    def test_stale_fence_after_reset_rejected(self):
        state = make(session="A")
        stale = state.fence
        state.append_step("A", 1.0)
        state.reset()
        with self.assertRaises(SessionMismatchError):
            state.decode_step("A", 2.0, fence=stale)
        self.assertTrue(state.is_empty)

    def test_clone_for_session_starts_empty_and_independent(self):
        source = make(session="A")
        source.prefill("A", [1.0, 2.0])
        clone = source.clone_for_session("B")
        self.assertTrue(clone.is_empty)
        self.assertEqual(clone.session_id, "B")
        clone.prefill("B", [7.0])
        self.assertEqual(source.length, 2)  # clone writes do not touch source
        self.assertEqual(source.kv_snapshot("A", 0)[0][1][0], 1.0)

    def test_snapshot_is_immutable_and_detached(self):
        state = make(session="A")
        state.prefill("A", [1.0])
        snap = state.snapshot("A")
        self.assertIsInstance(snap["kv"], tuple)
        self.assertIsInstance(snap["kv"][0], tuple)
        self.assertIsInstance(snap["recurrent"], tuple)
        state.decode_step("A", 2.0)
        self.assertEqual(len(snap["kv"][0]), 1)  # later appends invisible
        self.assertEqual(state.length, 2)


class ContractViewTests(unittest.TestCase):
    def test_to_dict_matches_interfaces_v01_shape(self):
        state = make(session="A")
        state.prefill("A", [1.0])
        view = state.to_dict()
        self.assertEqual(view["ownerComponent"], "decoder")
        self.assertEqual(view["sessionId"], "A")
        self.assertEqual(view["dtype"], "float32")
        self.assertEqual(view["kvCache"]["length"], 1)
        self.assertEqual(view["kvCache"]["layerLengths"], [1, 1])
        self.assertEqual(view["kvCache"]["shape"],
                         [{"fixed": 1}, {"dynamic": "seq_len"},
                          {"fixed": 1}, {"fixed": 2}])
        self.assertEqual(view["recurrentState"]["shape"],
                         [{"fixed": 1}, {"fixed": 2}])
        self.assertIn("reset", view["resetSemantics"])
        self.assertFalse(view["isEmpty"])

    def test_graph_state_entries_propose_kv_and_recurrent_kinds(self):
        entries = make(session="A").to_graph_state_entries()
        kinds = [entry["kind"] for entry in entries]
        self.assertEqual(kinds, ["kv_cache", "recurrent_state"] * 2)
        for entry in entries:
            self.assertEqual(entry["component"], "decoder")
            self.assertEqual(entry["dtype"], "float32")
        self.assertEqual(entries[0]["name"], "decoder.layers.0.kv_cache")
        self.assertEqual(entries[1]["name"], "decoder.layers.0.recurrent_state")

    def test_digest_equal_iff_content_equal(self):
        left, right = make(session="A"), make(session="B")
        self.assertEqual(left.content_digest(), right.content_digest())
        right.append_step("B", 1.0)
        self.assertNotEqual(left.content_digest(), right.content_digest())
        right.reset()
        self.assertEqual(left.content_digest(), right.content_digest())


if __name__ == "__main__":
    unittest.main()
