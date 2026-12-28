"""One conversion transaction, and offline tokenizer operations."""

import json
import re
import shutil
import tempfile
import uuid
from pathlib import Path

from . import bert_native, decoder_native, decoders, encoders
from .source import inspect


def tokenizer(path):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(path))
    tok.no_truncation()
    tok.no_padding()
    return tok


def encode(folder, text):
    ids = tokenizer(folder / "tokenizer.json").encode(text, add_special_tokens=True).ids
    if not ids:
        raise ValueError("Enter a prompt with at least one token.")
    return {"ids": ids}


def decode(folder, ids):
    return {"text": tokenizer(folder / "tokenizer.json").decode(ids, skip_special_tokens=True)}


def convert(request, progress):
    progress("Checking model configuration")
    metadata, source, files = inspect(request)
    if metadata["format"] == "needs-tools":
        raise ValueError("This model requires the full converter. Run scripts/setup.sh in the source folder.")
    task = metadata["task"]
    adapter = decoders if task == "generation" else encoders
    if metadata["format"].endswith("-direct"):
        adapter = decoder_native if task == "generation" else bert_native
    library = Path(request["library"]).expanduser().resolve()
    library.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^A-Za-z0-9._-]", "-", metadata["repository"].split("/")[-1])[:80].strip(".-") or "model"
    dest = library / f"{name}-{task}-{metadata['length']}-{uuid.uuid4().hex[:8]}"
    with tempfile.TemporaryDirectory(prefix=".convert-", dir=library) as tmp:
        snapshot, output = Path(tmp) / "input", Path(tmp) / "result"
        output.mkdir()
        source.stage(snapshot, files, progress)
        tok = tokenizer(snapshot / "tokenizer.json")
        if any(not 0 <= tid < metadata["vocabSize"] for tid in tok.get_vocab().values()):
            raise ValueError("This tokenizer contains IDs outside the model vocabulary.")
        shutil.copyfile(snapshot / "tokenizer.json", output / "tokenizer.json")
        info = adapter.convert(snapshot, output, task, metadata["length"], progress)
        if not (output / "Model.mlpackage" / "Manifest.json").is_file():
            raise ValueError("The exporter did not create a Core ML package.")
        manifest = dict(metadata, schema=1, labels=info["labels"], eosIDs=info.get("eos_token_ids", []))
        (output / "bridge.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        # Rename the complete trio together. Existing models are never overwritten.
        progress("Saving the package, tokenizer and model details")
        output.rename(dest)
    return {"path": str(dest)}
