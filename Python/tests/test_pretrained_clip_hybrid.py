"""Opt-in real-checkpoint CLIP hybrid coverage; all inputs must be local."""
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from bridge import clip_bridge as cb


@unittest.skipUnless(
    sys.platform == "darwin" and os.getenv("BRIDGE_TEST_CLIP_SNAPSHOT")
    and os.getenv("BRIDGE_TEST_CLIP_CASES"),
    "requires macOS and local BRIDGE_TEST_CLIP_SNAPSHOT and BRIDGE_TEST_CLIP_CASES",
)
class PretrainedClipHybridTests(unittest.TestCase):
    def test_each_tower_can_fall_back_independently(self):
        import coremltools as ct

        snapshot = Path(os.environ["BRIDGE_TEST_CLIP_SNAPSHOT"]).resolve(strict=True)
        cases = json.loads(Path(os.environ["BRIDGE_TEST_CLIP_CASES"]).read_text())["clip"]
        self.assertEqual(len(cases), 4)
        for case in cases:
            self.assertTrue(Path(case["image"]).is_file(), case["image"])

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "source").symlink_to(snapshot, target_is_directory=True)
            original_export = cb._export
            original_mlmodel = ct.models.MLModel
            for failed_index in (0, 1):
                with self.subTest(failed_tower=cb._KEYS[failed_index]):
                    def selective_export(wrapper, samples, path, key):
                        if key == cb._KEYS[failed_index]:
                            raise ValueError("injected one-tower export failure")
                        return original_export(wrapper, samples, path, key)

                    with patch.object(cb, "_export", side_effect=selective_export):
                        status, detail, _, components, validated, available = cb.prepare(
                            folder / "source", folder, lambda _: None)
                    expected = cb._NAMES[1 - failed_index]
                    self.assertEqual(status, "hybrid", detail)
                    self.assertIn("injected one-tower export failure", detail)
                    self.assertEqual(components, [expected])
                    self.assertTrue(validated)
                    self.assertTrue(available)
                    self.assertTrue((folder / expected).is_dir())
                    self.assertFalse((folder / cb._NAMES[failed_index]).exists())
                    (folder / "bridge.json").write_text(json.dumps(
                        {"validated": validated, "components": components}))

                    for case in cases:
                        request = dict(folder=str(folder), media=case["image"],
                                       text=case["caption"], policy="cpuOnly")
                        source = cb.run(dict(request, engine="source"))
                        predictions = []

                        def tracked_model(*args, **kwargs):
                            model = original_mlmodel(*args, **kwargs)
                            predict = Mock(wraps=model.predict)
                            predictions.append((args, kwargs, predict))
                            return type("TrackedModel", (), {"predict": predict})()

                        with patch.object(ct.models, "MLModel", side_effect=tracked_model), \
                             patch.object(cb, "_reference", wraps=cb._reference) as reference:
                            hybrid = cb.run(dict(request, engine="coreml"))
                        self.assertEqual(len(predictions), 1)
                        self.assertEqual(Path(predictions[0][0][0]).name, expected)
                        self.assertEqual(predictions[0][1]["compute_units"], ct.ComputeUnit.CPU_ONLY)
                        self.assertEqual(predictions[0][2].call_count, 1)
                        self.assertEqual(reference.call_count, 1)
                        self.assertEqual(type(reference.call_args.args[0]).__name__,
                                         ("ImageTower", "TextTower")[failed_index])
                        routes = ["Core ML", "Core ML"]
                        routes[failed_index] = "PyTorch CPU"
                        self.assertEqual(hybrid["plan"],
                                         f"Image: {routes[0]} · Text: {routes[1]} · ANE unverified")
                        source_score = float(source["text"].split()[-1])
                        hybrid_score = float(hybrid["text"].split()[-1])
                        self.assertTrue(math.isfinite(source_score) and -1 <= source_score <= 1)
                        self.assertTrue(math.isfinite(hybrid_score) and -1 <= hybrid_score <= 1)
                        self.assertAlmostEqual(source_score, hybrid_score, delta=0.01)
                    # The next preparation must start without the previous package.
                    import shutil
                    shutil.rmtree(folder / expected)


if __name__ == "__main__":
    unittest.main()
