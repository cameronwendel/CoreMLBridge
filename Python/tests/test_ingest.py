"""Local metadata-only ingestion fixtures for bridge.ingest (Agent 01).

Every fixture is a tiny temp directory built inline: ``config.json`` (or its
deliberate absence/corruption), a few byte-string weight files, and optional
tokenizer/processor files. No downloads, no weight loading, no model code
execution. Weight files contain garbage bytes on purpose: inspection must
succeed from filenames/sizes/index JSON alone.
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bridge import ingest


def _bert(**overrides):
    raw = {
        "model_type": "bert", "architectures": ["BertModel"], "vocab_size": 6,
        "max_position_embeddings": 16, "hidden_size": 16,
    }
    raw.update(overrides)
    return raw


class IngestTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self._counter = 0

    def fixture(self, config=_bert(), files=None, raw_config=None):
        """Create a fixture dir. `files` maps name -> bytes/str (str = text)."""
        self._counter += 1
        directory = self.root / f"tiny{self._counter}"
        directory.mkdir()
        if raw_config is not None:
            (directory / "config.json").write_text(raw_config)
        elif config is not None:
            (directory / "config.json").write_text(json.dumps(config))
        for name, data in (files or {}).items():
            target = directory / name
            if isinstance(data, bytes):
                target.write_bytes(data)
            else:
                target.write_text(data)
        return directory

    @staticmethod
    def codes(manifest):
        return {d["code"] for d in manifest["diagnostics"]}

    @staticmethod
    def severity(manifest, code):
        return next(d["severity"] for d in manifest["diagnostics"] if d["code"] == code)

    def ready_text(self, **config_overrides):
        directory = self.fixture(
            config=_bert(**config_overrides),
            files={"model.safetensors": b"fixture", "tokenizer.json": "{}"})
        return ingest.inspect_local(directory, length=8)

    # -- positive / shape -----------------------------------------------------

    def test_single_safetensors_text_ready_with_full_manifest_shape(self):
        manifest = self.ready_text()
        self.assertEqual(manifest["ingestionStatus"], "ready")
        self.assertIsNone(manifest["status"])          # not yet converted: never "full"
        self.assertFalse(manifest["validated"])        # inspection != validation
        self.assertEqual(manifest["components"], [])
        self.assertIsNone(manifest["diagnostic"])
        self.assertEqual(manifest["diagnostics"], [])
        self.assertEqual(manifest["schema"], 1)
        self.assertEqual(manifest["repository"], "tiny1")
        self.assertTrue(manifest["revision"].startswith("sha256-"))
        self.assertEqual(len(manifest["revision"]), len("sha256-") + 64)
        self.assertEqual(manifest["family"], "bert")
        self.assertEqual(manifest["model_type"], "bert")
        self.assertEqual(manifest["task"], "embedding")
        self.assertEqual(manifest["length"], 8)
        self.assertEqual(manifest["vocabSize"], 6)
        self.assertEqual(manifest["padID"], 0)
        self.assertEqual(manifest["format"], "safetensors")
        self.assertEqual(manifest["weightBytes"], 7)
        self.assertEqual(manifest["weightFiles"], ["model.safetensors"])
        self.assertTrue(manifest["hasSource"])
        self.assertFalse(manifest["quantized"])
        self.assertFalse(manifest["customCode"])
        self.assertFalse(manifest["sharded"])
        self.assertEqual(manifest["files"],
                         ["config.json", "model.safetensors", "tokenizer.json"])
        roles = {d["name"]: d["role"] for d in manifest["fileDetails"]}
        self.assertEqual(roles["config.json"], "config")
        self.assertEqual(roles["model.safetensors"], "weights")
        self.assertEqual(roles["tokenizer.json"], "tokenizer")
        self.assertIn("python", manifest["tools"])
        json.dumps(manifest)  # must be JSON-serializable

    def test_sharded_safetensors_inventoried_via_index_without_loading_weights(self):
        index = {"weight_map": {
            "a": "model-00001-of-00002.safetensors",
            "b": "model-00002-of-00002.safetensors",
            "c": "model-00001-of-00002.safetensors",  # duplicate shard entry
        }}
        directory = self.fixture(files={
            "model.safetensors.index.json": json.dumps(index),
            "model-00001-of-00002.safetensors": b"12345",
            "model-00002-of-00002.safetensors": b"1234567",
            "tokenizer.json": "{}",
        })
        manifest = ingest.inspect_local(directory, length=8)
        self.assertEqual(manifest["ingestionStatus"], "ready")
        self.assertEqual(manifest["format"], "safetensors-sharded")
        self.assertTrue(manifest["sharded"])
        self.assertEqual(manifest["weightFiles"],
                         ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"])
        # Unique shards only; the index JSON itself is not counted as weights.
        self.assertEqual(manifest["weightBytes"], 12)
        self.assertIn("model.safetensors.index.json", manifest["files"])
        roles = {d["name"]: d["role"] for d in manifest["fileDetails"]}
        self.assertEqual(roles["model.safetensors.index.json"], "shard_index")

    def test_hf_cache_snapshot_pins_repository_and_revision(self):
        sha = "f" * 40
        directory = self.root / "models--org--tiny" / "snapshots" / sha
        directory.mkdir(parents=True)
        (directory / "config.json").write_text(json.dumps(_bert()))
        (directory / "model.safetensors").write_bytes(b"fixture")
        (directory / "tokenizer.json").write_text("{}")
        manifest = ingest.inspect_local(directory, length=8)
        self.assertEqual(manifest["repository"], "org/tiny")
        self.assertEqual(manifest["revision"], sha)
        self.assertEqual(manifest["ingestionStatus"], "ready")

    def test_local_revision_is_stable_metadata_digest_that_tracks_file_sizes(self):
        directory = self.fixture(files={"model.safetensors": b"fixture", "tokenizer.json": "{}"})
        first = ingest.inspect_local(directory, length=8)["revision"]
        self.assertEqual(first, ingest.inspect_local(directory, length=8)["revision"])
        with open(directory / "model.safetensors", "ab") as stream:
            stream.write(b"x")
        changed = ingest.inspect_local(directory, length=8)["revision"]
        self.assertTrue(changed.startswith("sha256-"))
        self.assertNotEqual(first, changed)

    def test_generation_task_detected_for_causal_lm(self):
        directory = self.fixture(
            config=_bert(model_type="gpt2", architectures=["GPT2LMHeadModel"]),
            files={"model.safetensors": b"w", "tokenizer.json": "{}"})
        manifest = ingest.inspect_local(directory, length=8)
        self.assertEqual(manifest["task"], "generation")
        self.assertEqual(manifest["ingestionStatus"], "ready")

    def test_explicit_task_overrides_auto_detection(self):
        directory = self.fixture(files={"model.safetensors": b"w", "tokenizer.json": "{}"})
        manifest = ingest.inspect_local(directory, task="classification", length=8)
        self.assertEqual(manifest["task"], "classification")
        self.assertEqual(manifest["ingestionStatus"], "ready")

    def test_both_single_and_sharded_warns_and_single_wins(self):
        index = {"weight_map": {"a": "other.safetensors"}}
        directory = self.fixture(files={
            "model.safetensors": b"single",
            "model.safetensors.index.json": json.dumps(index),
            "other.safetensors": b"shard-data",
            "tokenizer.json": "{}",
        })
        manifest = ingest.inspect_local(directory, length=8)
        self.assertEqual(manifest["ingestionStatus"], "ready")
        self.assertEqual(manifest["format"], "safetensors")
        self.assertEqual(manifest["weightBytes"], len(b"single"))
        self.assertEqual(self.severity(manifest, "both_single_and_sharded"), "warning")

    # -- tokenizer / processor diagnostics (never crash) ----------------------

    def test_vision_without_tokenizer_is_warning_not_crash(self):
        directory = self.fixture(
            config={"model_type": "vit", "architectures": ["ViTForImageClassification"]},
            files={"model.safetensors": b"w", "preprocessor_config.json": "{}"})
        manifest = ingest.inspect_local(directory, length=8)
        self.assertEqual(manifest["task"], "imageClassification")
        self.assertEqual(manifest["schema"], 2)
        self.assertEqual(manifest["ingestionStatus"], "ready")
        self.assertEqual(self.severity(manifest, "tokenizer_not_present"), "warning")
        self.assertIn("not required", manifest["diagnostic"])
        action = next(d["action"] for d in manifest["diagnostics"]
                      if d["code"] == "tokenizer_not_present")
        self.assertIn("preprocessor_config.json", action)

    def test_vision_without_tokenizer_or_processor_is_blocked_diagnostic(self):
        directory = self.fixture(
            config={"model_type": "vit", "architectures": ["ViTForImageClassification"]},
            files={"model.safetensors": b"w"})
        manifest = ingest.inspect_local(directory, length=8)  # must not raise
        self.assertEqual(manifest["ingestionStatus"], "blocked")
        self.assertEqual(manifest["status"], "blocked")
        self.assertEqual(self.severity(manifest, "missing_processor"), "error")

    def test_text_without_tokenizer_is_blocked_diagnostic(self):
        directory = self.fixture(files={"model.safetensors": b"w"})
        manifest = ingest.inspect_local(directory, length=8)  # must not raise
        self.assertEqual(manifest["ingestionStatus"], "blocked")
        self.assertEqual(self.severity(manifest, "missing_tokenizer"), "error")
        action = next(d["action"] for d in manifest["diagnostics"]
                      if d["code"] == "missing_tokenizer")
        self.assertIn("tokenizer.json", action)

    def test_image_text_without_tokenizer_is_warning_diagnostic(self):
        directory = self.fixture(
            config={"model_type": "clip", "architectures": ["CLIPModel"]},
            files={"model.safetensors": b"w", "processor_config.json": "{}"})
        manifest = ingest.inspect_local(directory, length=8)
        self.assertEqual(manifest["task"], "imageText")
        self.assertEqual(manifest["ingestionStatus"], "ready")
        self.assertEqual(self.severity(manifest, "missing_tokenizer"), "warning")

    # -- recognized-but-unsupported formats -------------------------------------

    def test_gguf_recognized_but_unsupported(self):
        directory = self.fixture(
            config=_bert(model_type="llama", architectures=["LlamaForCausalLM"]),
            files={"model.gguf": b"gguf-bytes", "tokenizer.json": "{}"})
        manifest = ingest.inspect_local(directory, length=8)
        self.assertEqual(manifest["ingestionStatus"], "blocked")
        self.assertEqual(manifest["format"], "gguf")
        self.assertEqual(manifest["weightBytes"], len(b"gguf-bytes"))
        self.assertTrue(manifest["hasSource"])
        self.assertEqual(self.codes(manifest), {"unsupported_format_gguf"})
        json.dumps(manifest)

    def test_gguf_without_config_still_recognized(self):
        directory = self.fixture(config=None, files={"model.gguf": b"gguf-bytes"})
        manifest = ingest.inspect_local(directory, length=8)
        self.assertEqual(manifest["format"], "gguf")
        self.assertIn("unsupported_format_gguf", self.codes(manifest))
        self.assertIn("missing_config", self.codes(manifest))

    def test_mlx_quantized_config_recognized_but_unsupported(self):
        directory = self.fixture(
            config=_bert(model_type="qwen2", architectures=["Qwen2ForCausalLM"],
                         quantization={"group_size": 64, "bits": 4}),
            files={"model.safetensors": b"w", "tokenizer.json": "{}"})
        manifest = ingest.inspect_local(directory, length=8)
        self.assertEqual(manifest["ingestionStatus"], "blocked")
        self.assertEqual(manifest["format"], "mlx")
        self.assertTrue(manifest["quantized"])
        self.assertIn("unsupported_format_mlx", self.codes(manifest))

    def test_mlx_named_weight_file_recognized_but_unsupported(self):
        directory = self.fixture(
            config=_bert(model_type="qwen2", architectures=["Qwen2ForCausalLM"]),
            files={"mlx_model.safetensors": b"w", "tokenizer.json": "{}"})
        manifest = ingest.inspect_local(directory, length=8)
        self.assertEqual(manifest["format"], "mlx")
        self.assertIn("unsupported_format_mlx", self.codes(manifest))

    def test_quantized_safetensors_recognized_but_unsupported(self):
        directory = self.fixture(
            config=_bert(quantization_config={"bits": 4}),
            files={"model.safetensors": b"w", "tokenizer.json": "{}"})
        manifest = ingest.inspect_local(directory, length=8)
        self.assertEqual(manifest["ingestionStatus"], "blocked")
        self.assertEqual(manifest["format"], "safetensors")
        self.assertTrue(manifest["quantized"])
        self.assertEqual(self.codes(manifest), {"quantized_unsupported"})

    def test_pytorch_bin_recognized_but_unsupported(self):
        directory = self.fixture(files={"pytorch_model.bin": b"w", "tokenizer.json": "{}"})
        manifest = ingest.inspect_local(directory, length=8)
        self.assertEqual(manifest["ingestionStatus"], "blocked")
        self.assertEqual(manifest["format"], "pytorch")
        self.assertIn("unsupported_format_pytorch", self.codes(manifest))

    # -- safety: custom code / adapters -------------------------------------------

    def test_custom_code_auto_map_blocked_and_code_never_executed(self):
        directory = self.fixture(
            config=_bert(auto_map={"AutoModel": "custom.Model"}),
            files={
                "model.safetensors": b"w", "tokenizer.json": "{}",
                "custom.py": (
                    "marker = open(__file__ + '.ran', 'w')\n"
                    "marker.write('executed')\nmarker.close()\n"
                    "raise AssertionError('repository code was executed')\n"),
            })
        manifest = ingest.inspect_local(directory, length=8)  # must not raise/import
        self.assertEqual(manifest["ingestionStatus"], "blocked")
        self.assertTrue(manifest["customCode"])
        self.assertIn("custom_code_unsupported", self.codes(manifest))
        self.assertFalse((directory / "custom.py.ran").exists())

    def test_python_files_without_auto_map_are_ignored_with_warning(self):
        directory = self.fixture(files={
            "model.safetensors": b"w", "tokenizer.json": "{}",
            "helper.py": "raise AssertionError('must not run')\n",
        })
        manifest = ingest.inspect_local(directory, length=8)
        self.assertEqual(manifest["ingestionStatus"], "ready")
        self.assertEqual(self.severity(manifest, "code_files_ignored"), "warning")

    def test_adapter_checkpoint_blocked(self):
        directory = self.fixture(files={
            "model.safetensors": b"w", "tokenizer.json": "{}", "adapter_config.json": "{}",
        })
        manifest = ingest.inspect_local(directory, length=8)
        self.assertEqual(manifest["ingestionStatus"], "blocked")
        self.assertEqual(self.codes(manifest), {"adapter_unsupported"})

    # -- malformed metadata ---------------------------------------------------------

    def test_shard_index_with_traversal_entry_blocked(self):
        index = {"weight_map": {"weight": "../escape.safetensors"}}
        directory = self.fixture(files={
            "model.safetensors.index.json": json.dumps(index), "tokenizer.json": "{}",
        })
        manifest = ingest.inspect_local(directory, length=8)
        self.assertEqual(manifest["ingestionStatus"], "blocked")
        self.assertIn("invalid_shard_index", self.codes(manifest))
        self.assertIsNone(manifest["weightBytes"])

    def test_shard_index_missing_shard_file_blocked(self):
        index = {"weight_map": {"weight": "model-00001-of-00001.safetensors"}}
        directory = self.fixture(files={
            "model.safetensors.index.json": json.dumps(index), "tokenizer.json": "{}",
        })
        manifest = ingest.inspect_local(directory, length=8)
        self.assertEqual(manifest["ingestionStatus"], "blocked")
        self.assertIn("shard_missing", self.codes(manifest))
        self.assertIsNone(manifest["weightBytes"])

    def test_invalid_json_config_blocked_not_crash(self):
        directory = self.fixture(raw_config="{not json",
                                 files={"model.safetensors": b"w", "tokenizer.json": "{}"})
        manifest = ingest.inspect_local(directory, length=8)
        self.assertEqual(manifest["ingestionStatus"], "blocked")
        self.assertIn("invalid_config", self.codes(manifest))
        self.assertIsNone(manifest["family"])
        self.assertEqual(manifest["format"], "safetensors")

    def test_missing_config_blocked_but_weights_still_inventoried(self):
        directory = self.fixture(config=None,
                                 files={"model.safetensors": b"w", "tokenizer.json": "{}"})
        manifest = ingest.inspect_local(directory, length=8)
        self.assertEqual(manifest["ingestionStatus"], "blocked")
        self.assertEqual(self.codes(manifest), {"missing_config"})
        self.assertEqual(manifest["weightBytes"], 1)

    def test_missing_weights_blocked(self):
        directory = self.fixture(files={"tokenizer.json": "{}"})
        manifest = ingest.inspect_local(directory, length=8)
        self.assertEqual(manifest["ingestionStatus"], "blocked")
        self.assertIn("missing_weights", self.codes(manifest))
        self.assertFalse(manifest["hasSource"])
        self.assertIsNone(manifest["weightBytes"])

    def test_invalid_vocab_size_and_pad_id_blocked(self):
        for overrides, code in (({"vocab_size": 1}, "invalid_vocab_size"),
                                ({"vocab_size": "six"}, "invalid_vocab_size"),
                                ({"pad_token_id": 99}, "invalid_pad_id")):
            with self.subTest(overrides=overrides):
                manifest = self.ready_text(**overrides)
                self.assertEqual(manifest["ingestionStatus"], "blocked")
                self.assertIn(code, self.codes(manifest))

    def test_invalid_length_and_task_are_diagnostics_not_crashes(self):
        directory = self.fixture(files={"model.safetensors": b"w", "tokenizer.json": "{}"})
        for kwargs, code in (({"length": 1}, "invalid_length"),
                             ({"length": True}, "invalid_length"),
                             ({"length": "8"}, "invalid_length"),
                             ({"task": "bogus"}, "invalid_task")):
            with self.subTest(kwargs=kwargs):
                manifest = ingest.inspect_local(directory, **{"length": 8, **kwargs})
                self.assertEqual(manifest["ingestionStatus"], "blocked")
                self.assertIn(code, self.codes(manifest))

    def test_context_length_exceeding_config_blocked(self):
        directory = self.fixture(files={"model.safetensors": b"w", "tokenizer.json": "{}"})
        manifest = ingest.inspect_local(directory, length=128)
        self.assertIn("context_exceeds_config", self.codes(manifest))
        self.assertEqual(manifest["ingestionStatus"], "blocked")

    def test_oversized_config_blocked_via_metadata_cap(self):
        directory = self.fixture(files={"model.safetensors": b"w", "tokenizer.json": "{}"})
        with patch.object(ingest, "_MAX_METADATA_BYTES", 4):
            manifest = ingest.inspect_local(directory, length=8)
        self.assertIn("config_too_large", self.codes(manifest))
        self.assertEqual(manifest["ingestionStatus"], "blocked")

    def test_missing_or_file_path_raises_value_error(self):
        with self.assertRaises(ValueError):
            ingest.inspect_local(self.root / "does-not-exist")
        a_file = self.root / "a-file"
        a_file.write_text("x")
        with self.assertRaises(ValueError):
            ingest.inspect_local(a_file)


if __name__ == "__main__":
    unittest.main()
