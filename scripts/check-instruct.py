"""Run an offline, greedy instruction benchmark against a managed generation import.

CPU-only Core ML predictions are compared with the locally saved safetensors model.
Timings include Python overhead and compilation/loading is excluded; no ANE claim is made.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

CASES = (
    {"id": "extraction", "prompt": 'Extract the name and city as JSON with keys "name" and "city". Reply with JSON only. Text: Ada lives in Paris.', "expected": {"name": "Ada", "city": "Paris"}},
    {"id": "short_qa", "prompt": "What is the capital of France? Reply with only the city name.", "expected": "Paris"},
    {"id": "instruction", "prompt": "Reverse the order of these words. Reply with only the result: red green blue", "expected": "blue green red"},
)


def score(text, expected):
    text = text.strip()
    if isinstance(expected, dict):
        try:
            return json.loads(text) == expected
        except (ValueError, TypeError):
            return False
    return text.casefold().rstrip(".! ") == expected.casefold()


def prompt_tokens(tokenizer, prompt, chat, family=None):
    if chat and family == "qwen2":
        # Official Qwen2.5 Instruct single-turn ChatML, including its default system.
        # Build from known delimiters, never execute a checkpoint-supplied template.
        vocab = tokenizer.get_vocab()
        delimiters = {"<|im_start|>": 151644, "<|im_end|>": 151645}
        for token, expected in delimiters.items():
            if vocab.get(token) != expected or tokenizer.convert_tokens_to_ids(token) != expected:
                raise ValueError(f"Qwen2.5 ChatML requires {token} token ID {expected}; local tokenizer does not match")
        encode = lambda text: list(tokenizer.encode(text, add_special_tokens=False, truncation=False))
        return ([151644] + encode("system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.") + [151645]
                + encode("\n") + [151644] + encode("user\n" + prompt) + [151645]
                + encode("\n") + [151644] + encode("assistant\n"))
    if chat:
        if not tokenizer.chat_template:
            raise ValueError("Chat format requested but the local tokenizer has no chat template")
        # Qwen3 supports disabling its thinking mode; Qwen2.5 templates ignore this parameter.
        return list(tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                    tokenize=True, add_generation_prompt=True, enable_thinking=False))
    return list(tokenizer.encode(prompt, add_special_tokens=True, truncation=False))


def check_context(ids, limit, max_new_tokens, case):
    if not ids:
        raise ValueError(f"{case}: tokenizer returned an empty prompt")
    if len(ids) + max_new_tokens > limit:
        raise ValueError(f"{case}: {len(ids)} prompt tokens + {max_new_tokens} requested tokens exceed context {limit}; reimport with a longer context or reduce --max-new-tokens")


def generate(step, prompt, max_new_tokens, eos_ids, clock=time.perf_counter):
    sequence = list(prompt)
    start = clock()
    first_at = None
    generated = []
    for _ in range(max_new_tokens):
        token = int(step(sequence))
        generated.append(token)
        sequence.append(token)
        if first_at is None:
            first_at = clock()
        if token in eos_ids:
            break
    end = clock()
    return {"tokens": generated, "prefill_first_token_seconds": first_at - start,
            "decode_seconds": end - first_at, "total_seconds": end - start,
            "stop": "eos" if generated[-1] in eos_ids else "max_new_tokens"}


def package_path(folder, name):
    path = (folder / name).resolve(strict=True)
    if path.parent != folder.resolve() or path.suffix != ".mlpackage":
        raise ValueError(f"Invalid managed package path: {name}")
    return path


def run(folder, max_new_tokens, require_cache, prompt_format, tokenizer_dir=None):
    import coremltools as ct
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast

    manifest = json.loads((folder / "bridge.json").read_text())
    if manifest.get("task") != "generation" or manifest.get("validated") is not True or not manifest.get("components"):
        raise ValueError("A validated managed Core ML generation import is required")
    if "Model.mlpackage" not in manifest["components"]:
        raise ValueError("The managed original Model.mlpackage is absent from components")
    variants = manifest.get("validatedVariants") or {}
    if require_cache and "coreml-kv" not in variants:
        raise ValueError("No validated coreml-kv variant was published")
    packages = {"coreml_original": package_path(folder, "Model.mlpackage")}
    if "coreml-kv" in variants:
        packages["coreml_kv"] = package_path(folder, variants["coreml-kv"])
    if "coreml-layout" in variants:
        packages["coreml_layout"] = package_path(folder, variants["coreml-layout"])
    source_dir = folder / "source"
    tokenizer_dir = tokenizer_dir or source_dir
    # A separate local snapshot may supply the template omitted by older imports.
    # Require the identical tokenizer data to avoid benchmarking different token IDs.
    if tokenizer_dir.resolve() != source_dir.resolve():
        def digest(path):
            return hashlib.sha256(path.read_bytes()).digest()
        if digest(tokenizer_dir / "tokenizer.json") != digest(source_dir / "tokenizer.json"):
            raise ValueError("The supplied tokenizer.json differs from the managed import")
    config = json.loads((source_dir / "config.json").read_text())
    identity = " ".join(str(x) for x in (folder.name, config.get("_name_or_path", ""), manifest.get("source", ""), manifest.get("model", ""), manifest.get("repository", ""))).lower()
    qwen_chat = config.get("model_type") in ("qwen2", "qwen3") and ("instruct" in identity or config.get("model_type") == "qwen3")
    chat = prompt_format == "chat" or (prompt_format == "auto" and qwen_chat)
    # Managed snapshots retain tokenizer.json but can omit slow-tokenizer assets.
    if chat and config.get("model_type") != "qwen2" and (tokenizer_dir / "tokenizer_config.json").is_file():
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True, trust_remote_code=False)
    else:
        tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(source_dir / "tokenizer.json"))
    tokenizer.backend_tokenizer.no_padding()
    tokenizer.backend_tokenizer.no_truncation()
    if chat and config.get("model_type") != "qwen2" and not tokenizer.chat_template:
        raise ValueError("No local chat template found; pass --tokenizer-dir with the original matching local snapshot, or explicitly select --prompt-format plain")
    encoded = [(case, prompt_tokens(tokenizer, case["prompt"], chat, config.get("model_type"))) for case in CASES]
    for case, ids in encoded:
        check_context(ids, int(manifest["length"]), max_new_tokens, case["id"])
    eos = set(manifest.get("eosIDs") or [])
    if tokenizer.eos_token_id is not None:
        eos.add(tokenizer.eos_token_id)
    torch.set_num_threads(2)
    source = AutoModelForCausalLM.from_pretrained(source_dir, local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype=torch.float32, attn_implementation="eager").eval()
    reports = []
    source_results = {}
    with torch.inference_mode():
        for case, ids in encoded:
            def source_step(seq):
                logits = source(torch.tensor([seq]), use_cache=False).logits[0, -1]
                if not torch.isfinite(logits).all():
                    raise ValueError("Non-finite source logits")
                return logits.argmax().item()
            result = generate(source_step, ids, max_new_tokens, eos)
            source_results[case["id"]] = result["tokens"]
            output = tokenizer.decode(result["tokens"], skip_special_tokens=True)
            reports.append(dict(case=case["id"], backend="source_cpu", prompt_tokens=len(ids), output=output, expected=case["expected"], task_pass=score(output, case["expected"]), **result))
    del source
    for backend, path in packages.items():
        model = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_ONLY)
        for case, ids in encoded:
            cache = np.zeros(manifest["stateful_decoder"]["cache_shape"], dtype=np.float32) if backend == "coreml_kv" else None
            position = 0
            def coreml_step(seq):
                nonlocal cache, position
                if backend == "coreml_kv":
                    while position < len(seq):
                        out = model.predict({"input_ids": np.array([[seq[position]]], dtype=np.int32), "position": np.array([position], dtype=np.int32), "cache": cache})
                        cache = out["cache_out"]
                        position += 1
                else:
                    padding = manifest["length"] - len(seq)
                    out = model.predict({"input_ids": np.array([seq + [manifest["padID"]] * padding], dtype=np.int32), "attention_mask": np.array([[1] * len(seq) + [0] * padding], dtype=np.int32)})
                if not np.isfinite(out["logits"]).all():
                    raise ValueError("Non-finite Core ML logits")
                return np.argmax(out["logits"])
            result = generate(coreml_step, ids, max_new_tokens, eos)
            output = tokenizer.decode(result["tokens"], skip_special_tokens=True)
            reports.append(dict(case=case["id"], backend=backend, prompt_tokens=len(ids), output=output, expected=case["expected"], task_pass=score(output, case["expected"]), token_exact_match=result["tokens"] == source_results[case["id"]], **result))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {"parity": exact_parity(reports), "format": "chat" if chat else "plain", "context_limit": manifest["length"], "max_new_tokens": max_new_tokens, "coreml_compute_units": "CPU_ONLY", "placement": "CPU_ONLY requested; prediction executed by Core ML", "memory": {"process_peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024, "scope": "whole process high-water mark, including loading and all backends"}, "results": reports}


def exact_parity(reports):
    """Require every backend to match the source on every prompt."""
    cases = {case["id"] for case in CASES}
    engines = {r["backend"] for r in reports} - {"source_cpu"}
    if not engines or len(reports) != (len(engines) + 1) * len(cases):
        return False
    return (all({r["case"] for r in reports if r["backend"] == backend} == cases
                for backend in engines | {"source_cpu"})
            and all(r.get("token_exact_match") is True for r in reports if r["backend"] in engines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="managed import directory containing bridge.json and source/")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--require-cache", action="store_true")
    parser.add_argument("--tokenizer-dir", type=Path, help="local original snapshot providing the matching tokenizer and chat template")
    parser.add_argument("--prompt-format", choices=("auto", "chat", "plain"), default="auto")
    parser.add_argument("--require-parity", action="store_true", help="exit nonzero on any greedy token mismatch")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    report = run(args.folder.resolve(strict=True), args.max_new_tokens, args.require_cache,
                 args.prompt_format, args.tokenizer_dir)
    print(json.dumps(report, indent=2))
    if args.require_parity and not report["parity"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
