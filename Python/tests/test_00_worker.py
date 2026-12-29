"""Exercise the isolated worker before in-process tests initialize OpenMP."""
import json
import subprocess
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
import test_pipeline


class IsolatedWorkerTests(unittest.TestCase):
    setUp = test_pipeline.PipelineTests.setUp
    config = test_pipeline.PipelineTests.config
    make_tokenizer = test_pipeline.PipelineTests.make_tokenizer
    worker = test_pipeline.PipelineTests.worker

    @unittest.skipUnless(
        all(find_spec(dep) for dep in ("torch", "transformers", "safetensors", "tokenizers")),
        "Tiny local BERT requires PyTorch, Transformers, safetensors and tokenizers",
    )
    def test_worker_exports_real_local_bert_and_reuses_its_tokenizer(self):
        # Keep the fixture generator and worker in sibling processes. Loading
        # OpenMP in both the parent and child can fail in a sandboxed process.
        self.make_tokenizer()
        subprocess.run([sys.executable, "-I", "-B", "-c", """
from transformers import BertConfig, BertModel
from pathlib import Path
import sys
snapshot = Path(sys.argv[1])
config = BertConfig.from_json_file(str(snapshot / "config.json"))
BertModel(config).eval().save_pretrained(snapshot, safe_serialization=True)
""", str(self.snapshot)], check=True, timeout=60)
        events = self.worker({**self.request, "op": "convert"}, 0)
        dest = Path(events[-1]["result"]["path"])
        self.assertEqual(json.loads((dest / "bridge.json").read_text())["task"], "embedding")
        package = dest / "Model.mlpackage"
        manifest = json.loads((package / "Manifest.json").read_text())
        entry = manifest["itemInfoEntries"][manifest["rootModelIdentifier"]]
        self.assertGreater((package / "Data" / entry["path"]).stat().st_size, 0)
        # The exported folder must work independently of the source snapshot.
        (self.snapshot / "tokenizer.json").unlink()
        events = self.worker({"op": "encode", "folder": str(dest), "text": "hello world"}, 0)
        ids = events[-1]["result"]["ids"]
        self.assertEqual(ids, [1, 2, 3, 4])
        events = self.worker({"op": "decode", "folder": str(dest), "ids": ids}, 0)
        self.assertEqual(events[-1]["result"]["text"], "hello world")
