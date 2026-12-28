"""Exercise the Hub boundary, conversion transaction and worker protocol offline."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from bridge import pipeline, source


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.snapshot = self.root / "tiny"
        self.snapshot.mkdir()
        self.library = self.root / "library"
        self.request = {
            "local": True, "source": str(self.snapshot), "library": str(self.library),
            "length": 8, "task": "auto",
        }
        self.config()
        (self.snapshot / "model.safetensors").write_bytes(b"fixture")
        (self.snapshot / "tokenizer.json").write_text("{}")

    def config(self, **fields):
        raw = {
            "model_type": "bert", "vocab_size": 6, "max_position_embeddings": 16,
            "hidden_size": 16, "intermediate_size": 32, "num_attention_heads": 2,
            "num_hidden_layers": 1, **fields,
        }
        (self.snapshot / "config.json").write_text(json.dumps(raw))

    def test_auto_task_and_explicit_override(self):
        (self.snapshot / "generation_config.json").write_text("{}")
        for family, head, expected in (
            ("bert", "BertModel", "embedding"),
            ("distilbert", "DistilBertForSequenceClassification", "classification"),
            ("roberta", "RobertaForSequenceClassification", "classification"),
            ("gpt2", "GPT2LMHeadModel", "generation"),
            ("llama", "LlamaForCausalLM", "generation"),
            ("qwen2", "Qwen2ForCausalLM", "generation"),
        ):
            with self.subTest(family=family):
                self.config(model_type=family, architectures=[head])
                metadata, _, files = source.inspect(self.request)
                self.assertEqual(metadata["task"], expected)
                self.assertEqual(metadata["revision"], "local")
                self.assertEqual("generation_config.json" in files, expected == "generation")
        self.config(architectures=["BertForSequenceClassification"])
        metadata, _, _ = source.inspect({**self.request, "task": "embedding"})
        self.assertEqual(metadata["task"], "embedding")

    def test_rejects_custom_code_quantization_and_adapters(self):
        for override in ({"auto_map": {"AutoModel": "custom.Model"}},
                         {"quantization_config": {"bits": 4}}, {"pad_token_id": 6}):
            self.config(**override)
            with self.subTest(override=override), self.assertRaises(ValueError):
                source.inspect(self.request)
        self.config()
        (self.snapshot / "adapter_config.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "adapter"):
            source.inspect(self.request)

    def test_export_format_selection_is_explicit_and_checks_size(self):
        with patch("importlib.util.find_spec", return_value=None):
            for family in ("bert", "distilbert", "roberta", "gpt2", "llama", "qwen2"):
                self.config(model_type=family)
                with self.subTest(family=family):
                    auto = source.inspect(self.request)[0]
                    self.assertEqual(auto["format"], family + "-direct")
                    self.assertEqual(auto["padID"], int(family == "roberta"))
                    full = source.inspect({**self.request, "exporter": "mlprogram"})[0]
                    self.assertEqual(full["format"], "needs-tools")
            self.config(model_type="llama", num_hidden_layers=32, num_attention_heads=32,
                        hidden_size=4096, intermediate_size=11008, vocab_size=32000)
            self.assertEqual(source.inspect(self.request)[0]["format"], "needs-tools")
            with self.assertRaisesRegex(ValueError, "ML Program"):
                source.inspect({**self.request, "exporter": "direct"})
        self.config()
        with patch("importlib.util.find_spec", return_value=object()):
            self.assertEqual(source.inspect(self.request)[0]["format"], "mlprogram")
            direct = source.inspect({**self.request, "exporter": "direct"})[0]
            self.assertEqual(direct["format"], "bert-direct")
        with self.assertRaisesRegex(ValueError, "format"):
            source.inspect({**self.request, "exporter": "unknown"})

    def test_shards_must_be_top_level_safetensors_even_if_listed_by_hub(self):
        (self.snapshot / "model.safetensors").unlink()
        index = self.snapshot / "model.safetensors.index.json"
        for name in ("../escape.safetensors", "/escape.safetensors", "sub/x.safetensors",
                     r"..\escape.safetensors", ".hidden.safetensors", "pytorch_model.bin"):
            index.write_text(json.dumps({"weight_map": {"weight": name}}))
            local = source.Source(self.request)
            local.sizes[name] = 10  # The name itself must fail validation.
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "top-level"):
                local.weights()

    @unittest.skipUnless(find_spec("huggingface_hub"), "Requires huggingface_hub")
    def test_hub_pins_every_file_and_stages_only_required_data(self):
        (self.snapshot / "model.safetensors").unlink()
        index = "model.safetensors.index.json"
        shards = {"a": "a.safetensors", "b": "b.safetensors", "c": "a.safetensors"}
        (self.snapshot / index).write_text(json.dumps({"weight_map": shards}))
        for name in (*shards.values(), "extra.safetensors", "pytorch_model.bin", "custom.py",
                     "tokenizer_config.json", "generation_config.json"):
            (self.snapshot / name).write_bytes(b"fixture")
        sha = "f" * 40
        siblings = [SimpleNamespace(rfilename=p.name, size=p.stat().st_size)
                    for p in self.snapshot.iterdir()]
        request = {"source": "https://huggingface.co/org/tiny/", "revision": "release", "length": 8}
        with patch("huggingface_hub.HfApi") as api, patch("huggingface_hub.hf_hub_download") as fetch:
            api.return_value.model_info.return_value = SimpleNamespace(sha=sha, siblings=siblings)
            fetch.side_effect = lambda **kwargs: str(self.snapshot / kwargs["filename"])
            metadata, hub, files = source.inspect(request)
            api.return_value.model_info.assert_called_once_with(
                "org/tiny", revision="release", files_metadata=True, token=False
            )
            self.assertEqual(metadata["revision"], sha)
            self.assertEqual([c.kwargs["filename"] for c in fetch.call_args_list], ["config.json", index])
            expected = {"config.json", "tokenizer.json", index, *shards.values()}
            self.assertCountEqual(files, expected)
            stage = self.root / "stage"
            hub.stage(stage, files, lambda _: None)
            self.assertEqual({p.name for p in stage.iterdir()}, expected)
            for call in fetch.call_args_list:
                self.assertIn(call.kwargs["filename"], expected)
                self.assertEqual(call.kwargs["repo_id"], "org/tiny")
                self.assertEqual(call.kwargs["revision"], sha)
                self.assertIs(call.kwargs["token"], False)

            api.return_value.model_info.return_value.sha = "main"
            fetch.reset_mock()
            with self.assertRaisesRegex(ValueError, "fixed commit"):
                source.inspect({**request, "authenticated": True})
            self.assertIsNone(api.return_value.model_info.call_args.kwargs["token"])
            fetch.assert_not_called()
            api.return_value.model_info.return_value.sha = "e" * 40
            with self.assertRaisesRegex(ValueError, "different revision"):
                source.inspect({**request, "revision": sha})
            fetch.assert_not_called()

    def make_tokenizer(self):
        if not find_spec("tokenizers"):
            self.skipTest("Requires tokenizers")
        from tokenizers import Tokenizer, models, pre_tokenizers, processors

        vocab = {"[UNK]": 0, "[CLS]": 1, "hello": 2, "world": 3, "[EOS]": 4, "[PAD]": 5}
        tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        tok.add_special_tokens(["[CLS]", "[EOS]", "[PAD]"])
        tok.post_processor = processors.TemplateProcessing(
            single="[CLS] $A [EOS]", special_tokens=[("[CLS]", 1), ("[EOS]", 4)]
        )
        tok.enable_truncation(max_length=4)
        tok.enable_padding(length=6, pad_id=5, pad_token="[PAD]")
        tok.save(str(self.snapshot / "tokenizer.json"))

    def test_tokenization_preserves_special_tokens_without_saved_length_limits(self):
        self.make_tokenizer()
        encoded = pipeline.encode(self.snapshot, "hello world hello")
        self.assertEqual(encoded["ids"], [1, 2, 3, 2, 4])
        self.assertEqual(pipeline.decode(self.snapshot, encoded["ids"] + [5]), {"text": "hello world hello"})

    def run_conversion(self, export):
        # Exercise the real model inspection and staging with only the exporter substituted.
        def find(name, *args):
            return object() if name in ("coremltools", "transformers", "torch") else find_spec(name, *args)

        with patch("importlib.util.find_spec", side_effect=find), patch.object(
            pipeline.decoders, "convert", side_effect=export
        ):
            return pipeline.convert(self.request, lambda _: None)

    def test_success_publishes_one_complete_bundle_and_preserves_existing_models(self):
        self.make_tokenizer()
        self.config(model_type="gpt2")
        (self.snapshot / "unsafe.py").write_text("raise AssertionError()")
        previous = set()

        def export(snapshot, output, task, length, progress):
            self.assertEqual((task, length), ("generation", 8))
            self.assertEqual({p.name for p in snapshot.iterdir()},
                             {"tokenizer.json", "model.safetensors", "config.json"})
            visible = {p for p in self.library.iterdir() if not p.name.startswith(".")}
            self.assertEqual(visible, previous)
            (output / "Model.mlpackage").mkdir()
            (output / "Model.mlpackage" / "Manifest.json").write_text("{}")
            return {"labels": [], "eos_token_ids": [4]}

        for _ in range(2):
            dest = Path(self.run_conversion(export)["path"])
            self.assertNotIn(dest, previous)
            previous.add(dest)
            self.assertEqual(set(self.library.iterdir()), previous)
            self.assertEqual({p.name for p in dest.iterdir()},
                             {"bridge.json", "tokenizer.json", "Model.mlpackage"})
            self.assertFalse((dest / "tokenizer.json").is_symlink())
            self.assertEqual(pipeline.encode(dest, "hello")["ids"], [1, 2, 4])
            manifest = json.loads((dest / "bridge.json").read_text())
            self.assertEqual(manifest["eosIDs"], [4])
            self.assertEqual(manifest["schema"], 1)

    def test_error_cancellation_and_incomplete_export_leave_no_partial_models(self):
        self.make_tokenizer()
        self.config(model_type="gpt2")
        self.library.mkdir()
        existing = self.library / "existing"
        existing.write_text("keep")
        for error in (RuntimeError, KeyboardInterrupt, None):
            def export(snapshot, output, *args):
                (output / "partial").write_bytes(b"partial")
                if error:
                    raise error()
                return {"labels": []}

            with self.subTest(error=error), self.assertRaises(error or ValueError):
                self.run_conversion(export)
            self.assertEqual(list(self.library.iterdir()), [existing])
            self.assertEqual(existing.read_text(), "keep")

        self.config(model_type="gpt2", vocab_size=4)
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            self.run_conversion(lambda *_: self.fail("Invalid tokenizer reached the exporter"))
        self.assertEqual(list(self.library.iterdir()), [existing])

    def worker(self, request, expected_code):
        result = subprocess.run(
            [sys.executable, "-I", "-B", str(Path(__file__).resolve().parents[1] / "worker.py")],
            text=True, capture_output=True, timeout=30, input=json.dumps(request),
            env={**os.environ, "HF_HUB_OFFLINE": "1"},
        )
        self.assertEqual(result.returncode, expected_code, result.stderr)
        events = [json.loads(line) for line in result.stdout.splitlines()]
        for event in events[:-1]:
            self.assertEqual(set(event), {"progress"})
        self.assertEqual(set(events[-1]), {"error" if expected_code else "result"})
        return events

    def test_worker_emits_progress_then_exactly_one_result_or_redacted_error(self):
        request = {**self.request, "op": "inspect"}
        events = self.worker(request, 0)
        self.assertIn("progress", events[0])
        self.assertEqual(events[-1]["result"]["task"], "embedding")
        missing = self.root / "hf_SecretFixture12345"
        events = self.worker({**request, "source": str(missing)}, 1)
        self.assertNotIn(missing.name, events[-1]["error"])
        self.assertIn("[redacted]", events[-1]["error"])
        self.assertEqual(len(self.worker({"op": "unknown"}, 1)), 1)

    @unittest.skipUnless(
        all(find_spec(dep) for dep in ("torch", "transformers", "safetensors", "tokenizers")),
        "Tiny local BERT requires PyTorch, Transformers, safetensors and tokenizers",
    )
    def test_worker_exports_real_local_bert_and_reuses_its_tokenizer(self):
        from transformers import BertConfig, BertModel

        self.make_tokenizer()
        config = BertConfig.from_json_file(str(self.snapshot / "config.json"))
        BertModel(config).eval().save_pretrained(self.snapshot, safe_serialization=True)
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
