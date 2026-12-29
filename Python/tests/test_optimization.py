import json
import tempfile
import unittest
from pathlib import Path

from bridge.optimization import optimize


class OptimizationTests(unittest.TestCase):
    def test_missing_source_never_creates_candidate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "model"
            folder.mkdir()
            (folder / "bridge.json").write_text(json.dumps({"task": "embedding"}))
            with self.assertRaisesRegex(ValueError, "Original local safetensors"):
                optimize({"folder": str(folder), "library": str(root / "library"), "precision": "int8"}, lambda _: None)
            self.assertFalse((root / "library").exists())

    def test_unknown_precision_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Choose int8"):
            optimize({"precision": "unknown"}, lambda _: None)


if __name__ == "__main__":
    unittest.main()
