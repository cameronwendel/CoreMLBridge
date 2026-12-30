"""Build local end-to-end test fixtures and independent PyTorch expectations."""

import json
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from test_architectures import _tiny
from test_decoders import _tiny_decoder
from test_encoders import _tiny_classifier


def generate(root):
    cases = []
    for family in ("bert", "distilbert", "roberta", "gpt2", "llama", "qwen2", "qwen3", "granite", "mistral", "mamba", "jamba", "qwen2_moe", "granitemoehybrid", "falcon_h1"):
        snapshot = root / family
        classifier = family in ("bert", "distilbert", "roberta")
        factory = _tiny if family in ("mamba", "jamba", "qwen2_moe", "granitemoehybrid", "falcon_h1") else (
            _tiny_classifier if classifier else _tiny_decoder)
        model = factory(family, snapshot)
        if family == "distilbert":
            # Exercise a real vocabulary-only import. Set expected IDs independently
            # so a broken tokenizer cannot agree with itself in the app test.
            vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
            vocab.extend(f"word{i}" for i in range(len(vocab), model.config.vocab_size))
            (snapshot / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
            (snapshot / "tokenizer_config.json").write_text('{"do_lower_case":true}', encoding="utf-8")
            prompt = "WORD11 word13 Word12"
            ids = torch.tensor([[2, 11, 13, 12, 3]])
        else:
            tok = Tokenizer(models.WordLevel({f"word{i}": i for i in range(model.config.vocab_size)}))
            tok.pre_tokenizer = pre_tokenizers.Whitespace()
            tok.save(str(snapshot / "tokenizer.json"))
            prompt = "word11 word13 word12"
            ids = torch.tensor([tok.encode(prompt).ids])
        case = dict(family=family, prompt=prompt)
        with torch.no_grad():
            if classifier:
                probs = torch.softmax(model(ids).logits[0], dim=0)
                winner = probs.argmax().item()
                case.update(label=model.config.id2label[winner], score=probs[winner].item())
            else:
                completion = []
                for _ in range(4):
                    token = model(ids).logits[0, -1].argmax().item()
                    eos = model.generation_config.eos_token_id
                    if token in (eos if isinstance(eos, list) else [eos]):
                        break
                    completion.append(token)
                    ids = torch.cat((ids, torch.tensor([[token]])), dim=1)
                case.update(completion=tok.decode(completion))
        cases.append(case)
    (root / "expected.json").write_text(json.dumps(cases, indent=2))


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
