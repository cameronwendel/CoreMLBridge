"""Compare a trusted, app-managed generation import with its local safetensors."""
import argparse
import json
import os
from pathlib import Path
import statistics
import time

os.environ["HF_HUB_OFFLINE"] = "1"

import coremltools as ct
import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM


def generate(model, manifest, prompt, cached):
    sequence = list(prompt)
    length = manifest["length"]
    if cached:
        cache = np.zeros(manifest["stateful_decoder"]["cache_shape"], dtype=np.float32)
        position = 0
    for _ in range(4):
        if cached:
            while position < len(sequence):
                outputs = model.predict({
                    "input_ids": np.array([[sequence[position]]], dtype=np.int32),
                    "position": np.array([position], dtype=np.int32),
                    "cache": cache,
                })
                cache = outputs["cache_out"]
                position += 1
        else:
            padding = [0] * (length - len(sequence))
            outputs = model.predict({
                "input_ids": np.array([sequence + [manifest["padID"]] * len(padding)], dtype=np.int32),
                "attention_mask": np.array([[1] * len(sequence) + padding], dtype=np.int32),
            })
        if not np.isfinite(outputs["logits"]).all():
            raise ValueError("Non-finite decoder output")
        sequence.append(int(outputs["logits"].argmax()))
    return sequence


@torch.no_grad()
def check(folder, require_cache):
    manifest = json.loads((folder / "bridge.json").read_text())
    if manifest["task"] != "generation" or not manifest["validated"] or not manifest["components"]:
        raise ValueError("A validated Core ML generation model is required")
    variants = manifest.get("validatedVariants", {})
    if require_cache and "coreml-kv" not in variants:
        raise ValueError("No validated cache was published")
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    source = AutoModelForCausalLM.from_pretrained(
        folder / "source", local_files_only=True, trust_remote_code=False, use_safetensors=True
    ).eval()
    examples = []
    for text in ("The capital of", "I love", "Today is"):
        prompt = tokenizer.encode(text).ids
        if not prompt or len(prompt) + 4 > manifest["length"]:
            raise ValueError("Reimport with a longer context for the test prompts")
        expected = list(prompt)
        for _ in range(4):
            logits = source(torch.tensor([expected]), use_cache=False).logits[0, -1]
            if not torch.isfinite(logits).all():
                raise ValueError("Non-finite reference output")
            expected.append(int(logits.argmax()))
        examples.append((prompt, expected))
    del source
    for name, package in {"baseline": "Model.mlpackage", **variants}.items():
        model = ct.models.MLModel(str(folder / package), compute_units=ct.ComputeUnit.CPU_ONLY)
        for index, (prompt, expected) in enumerate(examples):
            timings = []
            for _ in range(6):
                start = time.perf_counter()
                actual = generate(model, manifest, prompt, name == "coreml-kv")
                timings.append((time.perf_counter() - start) * 1000)
                if actual != expected:
                    raise ValueError(f"{name} disagrees with source on prompt {index}")
            print(name, index, "PASS median_ms", round(statistics.median(timings[1:]), 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--require-cache", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    check(args.folder.resolve(strict=True), args.require_cache)
