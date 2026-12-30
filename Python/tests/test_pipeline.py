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

    @unittest.skipUnless(find_spec("torch") and find_spec("coremltools"), "Full converter required")
    def test_saved_text_validation_rejects_broadcastable_output(self):
        import coremltools as ct
        import numpy as np
        import torch

        metadata = {"family": "bert", "task": "classification", "length": 4,
                    "vocabSize": 6, "padID": 0}
        with patch.object(pipeline.encoders, "_trace", return_value=(lambda *_: torch.ones(1, 2), None)), \
                patch.object(ct.models, "MLModel") as model:
            for shape in ((2,), (1, 1), (2, 2)):
                model.return_value.predict.return_value = {"logits": np.ones(shape)}
                with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "shape"):
                    pipeline.validate_text(self.snapshot, self.root, metadata, lambda _: None)
            model.return_value.predict.return_value = {"logits": np.ones((1, 2))}
            self.assertTrue(pipeline.validate_text(self.snapshot, self.root, metadata, lambda _: None)[0])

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

    @unittest.skipUnless(find_spec("tokenizers"), "Requires tokenizers")
    def test_fallback_uses_closed_vocabulary_and_reserves_generation_space(self):
        from tokenizers import Tokenizer, models
        tok = Tokenizer(models.WordLevel({"word0": 0, "word1": 1}))
        self.assertEqual(pipeline._fallback_prompt(tok, "classification", 1), "word0")
        with self.assertRaisesRegex(ValueError, "No usable"):
            pipeline._fallback_prompt(tok, "generation", 1)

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

        # R-A1: a not-validated (comparison unavailable) result would now
        # legitimately advance to the native phase; stub it unsupported so
        # this X1/bundle test stays isolated from the real native exporter.
        with patch.object(pipeline.decoder_native, "supports_config", return_value=False):
            for _ in range(2):
                dest = Path(self.run_conversion(export)["path"])
                self.assertNotIn(dest, previous)
                previous.add(dest)
                self.assertEqual(set(self.library.iterdir()), previous)
                self.assertEqual({p.name for p in dest.iterdir()},
                                 {"bridge.json", "tokenizer.json", "Model.mlpackage", "source",
                                  "conversion-record.json"})
                self.assertFalse((dest / "tokenizer.json").is_symlink())
                self.assertEqual(pipeline.encode(dest, "hello")["ids"], [1, 2, 4])
                manifest = json.loads((dest / "bridge.json").read_text())
                self.assertEqual(manifest["eosIDs"], [4])
                self.assertEqual(manifest["schema"], 1)

    def test_unvalidated_text_package_publishes_explicit_blocked_status(self):
        # X1 regression: validate_text's (False, "comparison unavailable")
        # path must publish an explicit non-runnable status, never an
        # absent one (Swift would default schema-1 missing -> "legacy").
        self.make_tokenizer()
        self.config(model_type="gpt2")

        def export(snapshot, output, task, length, progress):
            (output / "Model.mlpackage").mkdir()
            (output / "Model.mlpackage" / "Manifest.json").write_text("{}")
            return {"labels": [], "eos_token_ids": [4]}

        with patch.object(pipeline, "validate_text",
                          return_value=(False, "Saved package comparison unavailable: boom")), \
                patch.object(pipeline.decoder_native, "supports_config", return_value=False):
            dest = Path(self.run_conversion(export)["path"])
        manifest = json.loads((dest / "bridge.json").read_text())
        self.assertEqual(manifest["status"], "blocked")
        self.assertIs(manifest["validated"], False)
        self.assertEqual(manifest["components"], [])
        self.assertTrue((dest / "Model.mlpackage").is_dir())

    def test_validated_text_package_still_publishes_full(self):
        # Companion: the validated path is unchanged by the X1 fix.
        self.make_tokenizer()
        self.config(model_type="gpt2")

        def export(snapshot, output, task, length, progress):
            (output / "Model.mlpackage").mkdir()
            (output / "Model.mlpackage" / "Manifest.json").write_text("{}")
            return {"labels": [], "eos_token_ids": [4]}

        with patch.object(pipeline, "validate_text", return_value=(True, "ok")):
            dest = Path(self.run_conversion(export)["path"])
        manifest = json.loads((dest / "bridge.json").read_text())
        self.assertEqual(manifest["status"], "full")
        self.assertIs(manifest["validated"], True)
        self.assertEqual(manifest["components"], ["Model.mlpackage"])

    # --- Wave 6A registry binding (synthetic fake adapters only; these
    # fixtures prove pipeline/record semantics, never real conversion) ---

    def _package_export(self, calls=None, graph=None, error=None):
        def export(snapshot, output, task, length, progress, precision="float16"):
            if calls is not None:
                calls.append(precision)
            if error is not None:
                raise error
            (output / "Model.mlpackage").mkdir(exist_ok=True)
            (output / "Model.mlpackage" / "Manifest.json").write_text("{}")
            result = {"labels": [], "eos_token_ids": [4]}
            if graph is not None:
                result["graph"] = graph
            return result
        return export

    def _native_export(self, calls=None, *, package=True):
        def export(snapshot, output, task, length, progress):
            if calls is not None:
                calls.append(task)
            if package:
                (output / "Model.mlpackage").mkdir(exist_ok=True)
                (output / "Model.mlpackage" / "Manifest.json").write_text("{}")
            return {"labels": [], "eos_token_ids": [4], "precision": "float32"}
        return export

    def _stub_source_fallback(self):
        return patch("bridge.text_source.load", return_value=SimpleNamespace()), patch(
            "bridge.text_source.infer", return_value=None)

    def test_registry_bound_strategy_recorded_in_sidecar(self):
        self.make_tokenizer()
        self.config(model_type="gpt2")
        calls = []
        with patch.object(pipeline, "validate_text", return_value=(True, "ok")):
            dest = Path(self.run_conversion(self._package_export(calls))["path"])
        self.assertEqual(calls, ["float16"])  # decoders default == effective auto
        record = json.loads((dest / "conversion-record.json").read_text())
        self.assertEqual(record["strategyId"], "mlprogram-auto")
        self.assertTrue(record["planSignature"].startswith("cps1:"))
        self.assertEqual(record["precision"], "float16")
        self.assertEqual(record["attempts"][0]["signature"], record["planSignature"])
        self.assertEqual(record["attempts"][0]["strategyId"], "mlprogram-auto")
        self.assertEqual(record["outcome"], "full")
        self.assertEqual(record["validationStatus"], "validated")
        self.assertEqual(record["manifestStatus"], "full")
        self.assertEqual(record["failures"], [])
        self.assertIsNone(record["fallback"])
        self.assertFalse((dest / "graph.json").exists())  # never fabricate a graph
        manifest = json.loads((dest / "bridge.json").read_text())
        self.assertEqual(manifest["status"], "full")
        self.assertEqual(manifest["schema"], 1)

    def test_decoder_validation_failure_retries_different_float32(self):
        self.make_tokenizer()
        self.config(model_type="gpt2")
        calls = []
        mismatch = ValueError("Saved Core ML text output differs from the source beyond tolerance.")
        with patch.object(pipeline, "validate_text", side_effect=[mismatch, (True, "ok")]):
            dest = Path(self.run_conversion(self._package_export(calls))["path"])
        self.assertEqual(calls, ["float16", "float32"])
        record = json.loads((dest / "conversion-record.json").read_text())
        self.assertEqual([a["strategyId"] for a in record["attempts"]],
                         ["mlprogram-auto", "mlprogram-float32"])
        self.assertNotEqual(record["attempts"][0]["signature"],
                            record["attempts"][1]["signature"])
        self.assertEqual(record["strategyId"], "mlprogram-float32")
        self.assertEqual(record["precision"], "float32")
        self.assertEqual(record["validationStatus"], "validated")
        # R-A2: recovery must retain the FIRST attempt's validation failure.
        self.assertTrue(record["failures"])
        self.assertEqual(record["failures"][0]["failureClass"], "validation")
        self.assertIn("differs from the source", record["failures"][0]["reason"])
        manifest = json.loads((dest / "bridge.json").read_text())
        self.assertEqual(manifest["status"], "full")
        self.assertEqual(manifest["precision"], "float32")

    def test_bert_validation_failure_never_repeats_identical_fp32(self):
        # D-NR1 + R-A1: encoders auto already resolves BERT/RoBERTa to
        # float32, so the float32 retry would be an identical attempt and
        # must not run; instead a validation failure advances to the
        # different bert-direct strategy before the source fallback.
        self.make_tokenizer()
        self.config(model_type="bert")
        calls, native_calls = [], []

        def export(snapshot, output, task, length, progress, precision="auto"):
            calls.append(precision)
            (output / "Model.mlpackage").mkdir(exist_ok=True)
            (output / "Model.mlpackage" / "Manifest.json").write_text("{}")
            return {"labels": [], "precision": "float32"}

        def find(name, *args):
            return object() if name in ("coremltools", "transformers", "torch") else find_spec(name, *args)

        load_stub, infer_stub = self._stub_source_fallback()
        mismatch = ValueError("Saved Core ML text output differs from the source beyond tolerance.")
        with patch("importlib.util.find_spec", side_effect=find), patch.object(
            pipeline.encoders, "convert", side_effect=export
        ), patch.object(pipeline.bert_native, "convert",
                        side_effect=self._native_export(native_calls)), patch.object(
            pipeline.bert_native, "supports_config", return_value=True), patch.object(
            pipeline, "validate_text", side_effect=mismatch), load_stub, infer_stub:
            dest = Path(pipeline.convert(self.request, lambda _: None)["path"])
        self.assertEqual(len(calls), 1)  # no identical FP32 retry
        self.assertEqual(len(native_calls), 1)  # R-A1: bert-direct attempted
        record = json.loads((dest / "conversion-record.json").read_text())
        self.assertEqual([a["strategyId"] for a in record["attempts"]],
                         ["mlprogram-auto", "bert-direct"])
        self.assertEqual(record["attempts"][0]["precision"], "float32")  # effective auto
        self.assertEqual(record["validationStatus"], "validation-failed")
        self.assertEqual(record["fallback"]["status"], "alternative")
        self.assertEqual(record["manifestStatus"], "alternative")
        self.assertEqual(record["failures"][0]["failureClass"], "validation")
        manifest = json.loads((dest / "bridge.json").read_text())
        self.assertEqual(manifest["status"], "alternative")
        self.assertEqual(manifest["schema"], 2)
        # R-A4: an unvalidated native package must not claim direct format.
        self.assertNotEqual(manifest["format"], "bert-direct")

    def test_failed_converters_publish_alternative_never_conversion(self):
        self.make_tokenizer()
        self.config(model_type="gpt2")
        load_stub, infer_stub = self._stub_source_fallback()
        with patch.object(pipeline.decoder_native, "supports_config", return_value=False), load_stub, infer_stub:
            dest = Path(self.run_conversion(
                self._package_export(error=RuntimeError("synthetic exporter boom")))["path"])
        manifest = json.loads((dest / "bridge.json").read_text())
        self.assertEqual(manifest["status"], "alternative")
        self.assertEqual(manifest["schema"], 2)
        self.assertEqual(manifest["components"], [])
        self.assertIs(manifest["validated"], False)
        record = json.loads((dest / "conversion-record.json").read_text())
        self.assertEqual(record["outcome"], "failed")
        self.assertEqual(record["manifestStatus"], "alternative")
        self.assertNotEqual(record["outcome"], record["manifestStatus"])
        self.assertEqual(record["fallback"]["status"], "alternative")
        self.assertIn("synthetic exporter boom", record["failures"][0]["reason"])
        # R-A2: EVERY attempt's failure, in order (auto then float32).
        self.assertGreaterEqual(len(record["failures"]), 2)
        self.assertTrue(all("synthetic exporter boom" in f["reason"]
                            for f in record["failures"][:2]))
        self.assertEqual([a["strategyId"] for a in record["attempts"]],
                         ["mlprogram-auto", "mlprogram-float32"])
        self.assertTrue(all(a["outcome"] == "failed" for a in record["attempts"]))

    def test_unvalidated_record_stays_blocked_not_alternative(self):
        self.make_tokenizer()
        self.config(model_type="gpt2")
        # R-A1 isolation: native unsupported, so not-validated stays blocked.
        with patch.object(pipeline, "validate_text",
                          return_value=(False, "Saved package comparison unavailable: boom")), \
                patch.object(pipeline.decoder_native, "supports_config", return_value=False):
            dest = Path(self.run_conversion(self._package_export())["path"])
        manifest = json.loads((dest / "bridge.json").read_text())
        self.assertEqual(manifest["status"], "blocked")
        record = json.loads((dest / "conversion-record.json").read_text())
        self.assertEqual(record["validationStatus"], "not-validated")
        self.assertEqual(record["manifestStatus"], "blocked")
        self.assertIsNone(record["fallback"])

    def test_decoder_fp32_validation_failure_attempts_decoder_direct_before_fallback(self):
        # R-A1: auto -> FP32 both validation-failed (outcome full) must
        # still advance to decoder-direct before the source fallback.
        self.make_tokenizer()
        self.config(model_type="gpt2")
        calls, native_calls = [], []
        load_stub, infer_stub = self._stub_source_fallback()
        mismatch = ValueError("Saved Core ML text output differs from the source beyond tolerance.")
        with patch.object(pipeline.decoder_native, "convert",
                          side_effect=self._native_export(native_calls)), patch.object(
            pipeline.decoder_native, "supports_config", return_value=True), patch.object(
            pipeline, "validate_text", side_effect=mismatch), load_stub, infer_stub:
            dest = Path(self.run_conversion(self._package_export(calls))["path"])
        self.assertEqual(calls, ["float16", "float32"])
        self.assertEqual(len(native_calls), 1)
        record = json.loads((dest / "conversion-record.json").read_text())
        self.assertEqual([a["strategyId"] for a in record["attempts"]],
                         ["mlprogram-auto", "mlprogram-float32", "decoder-direct"])
        self.assertEqual(record["fallback"]["status"], "alternative")
        self.assertTrue(record["failures"])
        self.assertEqual(record["failures"][0]["failureClass"], "validation")
        manifest = json.loads((dest / "bridge.json").read_text())
        self.assertEqual(manifest["status"], "alternative")
        self.assertEqual(manifest["schema"], 2)
        self.assertNotEqual(manifest["format"], "gpt2-direct")  # R-A4 truthfulness

    def test_pinned_mlprogram_validation_failure_falls_back_without_fp32_retry(self):
        # R-A3 zero-drift: legacy FP32 retry was gated on exporter=="auto".
        # A pinned-mlprogram request must fall back, never enqueue FP32
        # (and never advance to native, which keeps its own auto gate).
        self.make_tokenizer()
        self.config(model_type="gpt2")
        self.request["exporter"] = "mlprogram"
        calls, native_calls = [], []
        load_stub, infer_stub = self._stub_source_fallback()
        mismatch = ValueError("Saved Core ML text output differs from the source beyond tolerance.")
        with patch.object(pipeline.decoder_native, "convert",
                          side_effect=self._native_export(native_calls)), patch.object(
            pipeline.decoder_native, "supports_config", return_value=True), patch.object(
            pipeline, "validate_text", side_effect=mismatch), load_stub, infer_stub:
            dest = Path(self.run_conversion(self._package_export(calls))["path"])
        self.assertEqual(calls, ["float16"])  # no FP32 enqueue when pinned
        self.assertEqual(native_calls, [])
        record = json.loads((dest / "conversion-record.json").read_text())
        self.assertEqual([a["strategyId"] for a in record["attempts"]], ["mlprogram-auto"])
        self.assertEqual(record["fallback"]["status"], "alternative")
        manifest = json.loads((dest / "bridge.json").read_text())
        self.assertEqual(manifest["status"], "alternative")
        self.assertEqual(manifest["schema"], 2)

    def test_native_validated_package_sets_direct_format(self):
        # R-A4 positive: "<family>-direct" only when native validated.
        self.make_tokenizer()
        self.config(model_type="bert")
        calls, native_calls = [], []

        def export(snapshot, output, task, length, progress, precision="auto"):
            calls.append(precision)
            (output / "Model.mlpackage").mkdir(exist_ok=True)
            (output / "Model.mlpackage" / "Manifest.json").write_text("{}")
            return {"labels": [], "precision": "float32"}

        def find(name, *args):
            return object() if name in ("coremltools", "transformers", "torch") else find_spec(name, *args)

        mismatch = ValueError("Saved Core ML text output differs from the source beyond tolerance.")
        load_stub, infer_stub = self._stub_source_fallback()
        with patch("importlib.util.find_spec", side_effect=find), patch.object(
            pipeline.encoders, "convert", side_effect=export
        ), patch.object(pipeline.bert_native, "convert",
                        side_effect=self._native_export(native_calls)), patch.object(
            pipeline.bert_native, "supports_config", return_value=True), patch.object(
            pipeline, "validate_text", side_effect=[mismatch, (True, "ok")]), load_stub, infer_stub:
            dest = Path(pipeline.convert(self.request, lambda _: None)["path"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(native_calls), 1)
        manifest = json.loads((dest / "bridge.json").read_text())
        self.assertEqual(manifest["status"], "full")
        self.assertEqual(manifest["schema"], 1)
        self.assertEqual(manifest["format"], "bert-direct")
        record = json.loads((dest / "conversion-record.json").read_text())
        self.assertEqual([a["strategyId"] for a in record["attempts"]],
                         ["mlprogram-auto", "bert-direct"])
        self.assertTrue(record["failures"])  # R-A2: first validation failure kept

    def test_missing_package_does_not_short_circuit_next_strategy(self):
        # R-A4: a failed attempt with no package advances to the next
        # different strategy instead of raising immediately.
        self.make_tokenizer()
        self.config(model_type="bert")
        native_calls = []

        def export(snapshot, output, task, length, progress, precision="auto"):
            return {"labels": [], "precision": "float32"}  # no package created

        def find(name, *args):
            return object() if name in ("coremltools", "transformers", "torch") else find_spec(name, *args)

        with patch("importlib.util.find_spec", side_effect=find), patch.object(
            pipeline.encoders, "convert", side_effect=export
        ), patch.object(pipeline.bert_native, "convert",
                        side_effect=self._native_export(native_calls)), patch.object(
            pipeline.bert_native, "supports_config", return_value=True), patch.object(
            pipeline, "validate_text", return_value=(True, "ok")):
            dest = Path(pipeline.convert(self.request, lambda _: None)["path"])
        self.assertEqual(len(native_calls), 1)
        manifest = json.loads((dest / "bridge.json").read_text())
        self.assertEqual(manifest["status"], "full")
        self.assertEqual(manifest["format"], "bert-direct")

    def test_missing_package_falls_back_when_no_strategy_produces_package(self):
        # R-A4: missing packages from every strategy reach the fallback,
        # not an immediate "did not create a package" short-circuit.
        self.make_tokenizer()
        self.config(model_type="bert")
        native_calls = []

        def export(snapshot, output, task, length, progress, precision="auto"):
            return {"labels": [], "precision": "float32"}  # no package created

        def find(name, *args):
            return object() if name in ("coremltools", "transformers", "torch") else find_spec(name, *args)

        load_stub, infer_stub = self._stub_source_fallback()
        with patch("importlib.util.find_spec", side_effect=find), patch.object(
            pipeline.encoders, "convert", side_effect=export
        ), patch.object(pipeline.bert_native, "convert",
                        side_effect=self._native_export(native_calls, package=False)), patch.object(
            pipeline.bert_native, "supports_config", return_value=True), patch.object(
            pipeline, "validate_text", return_value=(True, "ok")), load_stub, infer_stub:
            dest = Path(pipeline.convert(self.request, lambda _: None)["path"])
        self.assertEqual(len(native_calls), 1)
        record = json.loads((dest / "conversion-record.json").read_text())
        self.assertEqual([a["strategyId"] for a in record["attempts"]],
                         ["mlprogram-auto", "bert-direct"])
        self.assertEqual(record["fallback"]["status"], "alternative")
        manifest = json.loads((dest / "bridge.json").read_text())
        self.assertEqual(manifest["status"], "alternative")
        self.assertEqual(manifest["schema"], 2)

    def test_missing_labels_key_is_strict_not_silent_empty(self):
        # R-A4: restore legacy strict info["labels"] (no silent []).
        self.make_tokenizer()
        self.config(model_type="gpt2")

        def export(snapshot, output, task, length, progress):
            (output / "Model.mlpackage").mkdir(exist_ok=True)
            (output / "Model.mlpackage" / "Manifest.json").write_text("{}")
            return {"eos_token_ids": [4]}  # no "labels" key

        with patch.object(pipeline, "validate_text", return_value=(True, "ok")), \
                self.assertRaises(KeyError):
            self.run_conversion(export)
        self.assertEqual(list(self.library.iterdir()), [])

    def test_graph_sidecar_round_trip_when_adapter_supplies_graph(self):
        # Synthetic graph only: proves dumps/loads + cgf1 equality on the
        # live publishing path when an adapter actually supplies a graph.
        from bridge.graph import build_graph, fingerprint_graph, loads_graph

        self.make_tokenizer()
        self.config(model_type="gpt2")
        graph = build_graph(
            capture_method="fx",
            nodes=[
                {"id": "n0", "op": "placeholder", "inputs": [], "attrs": {"name": "input_ids"},
                 "dtype": "int32", "shape": [{"dynamic": "batch"}, {"fixed": 8}], "component": "Model"},
                {"id": "n1", "op": "call_function", "inputs": ["n0"], "attrs": {"target": "relu"},
                 "dtype": "float32", "shape": [{"dynamic": "batch"}, {"fixed": 8}], "component": "Model"},
            ],
            inputs=[{"name": "input_ids", "nodeId": "n0"}],
            outputs=[{"name": "logits", "nodeId": "n1"}],
        )
        with patch.object(pipeline, "validate_text", return_value=(True, "ok")):
            dest = Path(self.run_conversion(self._package_export(graph=graph))["path"])
        loaded = loads_graph((dest / "graph.json").read_text())
        self.assertEqual(loaded, graph)
        self.assertEqual(fingerprint_graph(loaded), graph["fingerprint"])
        self.assertTrue(graph["fingerprint"].startswith("cgf1:"))
        record = json.loads((dest / "conversion-record.json").read_text())
        self.assertEqual(record["graphFingerprint"], graph["fingerprint"])

    def test_retry_does_not_publish_previous_attempt_graph(self):
        from bridge.graph import build_graph
        self.make_tokenizer()
        self.config(model_type="gpt2")
        graph = build_graph(capture_method="fx", nodes=[
            {"id": "n0", "op": "placeholder", "inputs": [], "attrs": {},
             "dtype": "int32", "shape": None, "component": "root"}],
            inputs=[{"name": "x", "nodeId": "n0"}],
            outputs=[{"name": "y", "nodeId": "n0"}])
        first = self._package_export(graph=graph)
        second = self._package_export()
        calls = []
        def export(*args, **kwargs):
            calls.append(1)
            return (first if len(calls) == 1 else second)(*args, **kwargs)
        with patch.object(pipeline, "validate_text", side_effect=[ValueError("mismatch"), (True, "ok")]):
            dest = Path(self.run_conversion(export)["path"])
        self.assertEqual(len(calls), 2)
        self.assertFalse((dest / "graph.json").exists())
        self.assertIsNone(json.loads((dest / "conversion-record.json").read_text())["graphFingerprint"])

    def test_error_cancellation_and_incomplete_export_leave_no_partial_models(self):
        self.make_tokenizer()
        self.config(model_type="gpt2")
        self.library.mkdir()
        existing = self.library / "existing"
        existing.write_text("keep")
        # R-A4 isolation: stub native unsupported so the incomplete-export
        # case reaches the fallback (and its ValueError) instead of the
        # real native exporter reading the synthetic fixture weights.
        for error in (RuntimeError, KeyboardInterrupt, None):
            def export(snapshot, output, *args):
                (output / "partial").write_bytes(b"partial")
                if error:
                    raise error()
                return {"labels": []}

            with self.subTest(error=error), patch.object(
                    pipeline.decoder_native, "supports_config", return_value=False), \
                    self.assertRaises(error or ValueError):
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
