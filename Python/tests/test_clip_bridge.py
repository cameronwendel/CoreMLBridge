import json
import os
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from bridge import clip_bridge as cb


def create_clip(folder):
    import torch
    from tokenizers import Tokenizer, models, processors
    from transformers import CLIPConfig, CLIPImageProcessor, CLIPModel
    torch.manual_seed(127)
    common = dict(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2)
    config = CLIPConfig(text_config=dict(common, vocab_size=8, max_position_embeddings=8,
                        bos_token_id=1, eos_token_id=7, pad_token_id=0),
                        vision_config=dict(common, image_size=16, patch_size=4), projection_dim=8)
    CLIPModel(config).eval().save_pretrained(folder)
    CLIPImageProcessor(size={"shortest_edge":16}, crop_size={"width":16,"height":16}).save_pretrained(folder)
    tokenizer = Tokenizer(models.WordLevel({"pad":0, "bos":1, "red":2, "blue":3, "white":4,
                                           "green":5, "unk":6, "eos":7}, unk_token="unk"))
    tokenizer.post_processor = processors.TemplateProcessing(single="bos $A eos", special_tokens=[("bos",1),("eos",7)])
    tokenizer.save(str(folder/"tokenizer.json"))


@unittest.skipUnless(all(find_spec(k) for k in ["torch","PIL","transformers"]), "needs converter")
class ClipTests(unittest.TestCase):
    def test_source_and_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            create_clip(dest / "source")
            with patch.object(cb, "_export", side_effect=ValueError("unsupported graph")):
                status, error, _, components, validated, available = cb.prepare(dest/"source", dest, print)
            self.assertEqual(status, "alternative", error)
            self.assertTrue(available)
            self.assertFalse(validated)
            self.assertFalse(components)

    @unittest.skipUnless(sys.platform == "darwin" and find_spec("coremltools"), "needs macOS converter")
    def test_converted_towers_and_hybrid(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            create_clip(dest / "source")
            state, diagnostic, _, components, validated, _ = cb.prepare(dest/"source", dest, print)
            self.assertEqual(state, "full", diagnostic)
            self.assertTrue(validated)
            media = dest / "green.png"
            Image.new("RGB",(50,80),"green").save(media)
            request = dict(folder=tmp, media=str(media), text="green", policy="cpuOnly")
            for subset in (components, components[:1]):
                (dest/"bridge.json").write_text(json.dumps(dict(validated=True,components=subset)))
                a, b = [cb.run(dict(request,engine=e)) for e in ("source","coreml")]
                self.assertAlmostEqual(float(a["text"].split()[-1]),float(b["text"].split()[-1]),delta=.01)
