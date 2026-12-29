"""Offline numerical checks of the compression gate on a generated checkpoint."""
import json
from pathlib import Path
import sys
import tempfile

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import BertConfig, BertForSequenceClassification

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Python"))
from bridge import optimization, pipeline


def check(folder):
    torch.manual_seed(101)
    src = folder / "encoder"
    config = BertConfig(vocab_size=160, hidden_size=64, num_hidden_layers=1, num_attention_heads=4,
                        intermediate_size=128, max_position_embeddings=64)
    BertForSequenceClassification(config).eval().save_pretrained(src)
    words = ("A child reads a book person is reading indoors The dog runs through park "
             "An animal plays outside cook prepares meal Food being made in kitchen "
             "service was excellent and fast slow disappointing .")
    vocab = {word: i for i, word in enumerate(dict.fromkeys(["[PAD]", "[UNK]"] + words.split()))}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(src / "tokenizer.json"))
    result = pipeline.convert(dict(source=str(src), local=True, length=16, library=str(folder / "library")), print)
    original = Path(result["path"])
    manifest = json.loads((original / "bridge.json").read_text())
    if not manifest["validated"]:
        raise RuntimeError(manifest["diagnostic"])
    for precision in ("int8", "int4", "mixed"):
        try:
            test = optimization.optimize(dict(folder=str(original), precision=precision,
                                               library=str(folder / "experiment")), print)
        except ValueError as error:
            print("REJECTED", precision, error)
            continue
        print("ACCEPTED", precision, test["quality"])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        check(Path(temp))
