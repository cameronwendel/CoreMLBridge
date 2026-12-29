"""Exercise real model files, independent loaders and both prediction paths offline."""
import json
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from bridge import pipeline, modalities


@unittest.skipUnless(sys.platform == "darwin" and all(find_spec(n) for n in
    ("torch", "coremltools", "transformers", "PIL", "soundfile")), "Requires full Apple converter")
class MediaRoundTripTests(unittest.TestCase):
    def setUp(self):
        import torch
        torch.manual_seed(735)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.snapshot = self.root / "fixture"

    def compare(self, path):
        import numpy as np
        request = dict(source=str(self.snapshot), local=True, library=str(self.root / "library"))
        export = Path(pipeline.convert(request, lambda _: None)["path"])
        manifest = json.loads((export / "bridge.json").read_text())
        self.assertEqual(manifest["status"], "full", manifest["diagnostic"])
        self.assertTrue(manifest["revision"].startswith("sha256-"))
        self.assertTrue(manifest["validated"])
        job = dict(folder=str(export), policy="cpuOnly", media=str(path))
        src = modalities.run(dict(job, engine="source"))
        converted = modalities.run(dict(job, engine="coreml"))
        self.assertEqual(src["text"], converted["text"])
        np.testing.assert_allclose(src["logits"], converted["logits"], atol=0.02, rtol=0.02)

    def test_vit(self):
        from transformers import ViTConfig, ViTForImageClassification, ViTImageProcessor
        from PIL import Image
        config = ViTConfig(image_size=16, patch_size=4, hidden_size=16, intermediate_size=32,
                           num_hidden_layers=1, num_attention_heads=2)
        ViTForImageClassification(config).eval().save_pretrained(self.snapshot)
        ViTImageProcessor(size={"height": 16, "width": 16}).save_pretrained(self.snapshot)
        image = self.root / "input.png"
        Image.new("RGB", (31, 35), "green").save(image)
        self.compare(image)

    def test_wav2vec(self):
        import numpy as np
        import soundfile as sf
        from transformers import Wav2Vec2Config, Wav2Vec2ForSequenceClassification, Wav2Vec2FeatureExtractor
        config = Wav2Vec2Config(hidden_size=16, num_hidden_layers=1, intermediate_size=32,
            num_attention_heads=2, conv_dim=(8, 8, 8), conv_stride=(5, 8, 8), conv_kernel=(10, 10, 10),
            num_conv_pos_embedding_groups=2, num_conv_pos_embeddings=8, classifier_proj_size=8)
        Wav2Vec2ForSequenceClassification(config).eval().save_pretrained(self.snapshot)
        Wav2Vec2FeatureExtractor(return_attention_mask=False).save_pretrained(self.snapshot)
        audio = self.root / "input.wav"
        sf.write(str(audio), np.sin(np.arange(16000) / 17.0) * .1, 16000)
        self.compare(audio)

    def test_small_whisper_stages(self):
        import torch
        import numpy as np
        import soundfile as sf
        from types import SimpleNamespace
        from unittest.mock import patch
        from transformers import WhisperConfig, WhisperForConditionalGeneration, WhisperFeatureExtractor
        from bridge import whisper_bridge
        config = WhisperConfig(vocab_size=32, num_mel_bins=8, d_model=16, encoder_layers=1,
            decoder_layers=1, encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=32,
            decoder_ffn_dim=32, max_source_positions=50, max_target_positions=12, bos_token_id=1,
            decoder_start_token_id=1, eos_token_id=2, pad_token_id=0, begin_suppress_tokens=[], suppress_tokens=[])
        model = WhisperForConditionalGeneration(config).eval()
        processor = SimpleNamespace(feature_extractor=WhisperFeatureExtractor(feature_size=8, chunk_length=1),
                                    tokenizer=SimpleNamespace(decode=lambda ids, **kwargs: str(ids)))
        with patch.object(modalities, "load", return_value=(processor, model)):
            settings = whisper_bridge.prepare(self.snapshot, self.root, 8, lambda _: None)
            path = self.root / "sample.wav"
            sf.write(str(path), np.sin(np.arange(16000) / 37.0) * .1, 16000)
            request = dict(folder=str(self.root), media=str(path), policy="cpuOnly", limit=4)
            manifest = dict(whisper=settings, validated=True)
            original = whisper_bridge.run(dict(request, engine="source"), manifest)
            actual = whisper_bridge.run(dict(request, engine="coreml"), manifest)
            self.assertEqual(original["text"], actual["text"])
