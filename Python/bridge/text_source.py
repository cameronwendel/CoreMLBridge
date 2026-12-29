"""Local Transformers inference for retained text checkpoints."""
import json
import time
from pathlib import Path


def load(folder, task):
    import transformers
    factories = {"embedding": "AutoModel", "classification": "AutoModelForSequenceClassification",
                 "generation": "AutoModelForCausalLM"}
    if task not in factories:
        raise ValueError("Unsupported text task.")
    config = json.loads((Path(folder) / "config.json").read_text(encoding="utf-8"))
    options = {"add_pooling_layer": False} if task == "embedding" and config.get("model_type") in ("bert", "roberta") else {}
    model, info = getattr(transformers, factories[task]).from_pretrained(
        str(folder), local_files_only=True, trust_remote_code=False,
        use_safetensors=True, output_loading_info=True, **options)
    if info.get("missing_keys") or info.get("mismatched_keys") or info.get("error_msgs"):
        raise ValueError("Source checkpoint is incomplete: " + str(info)[:500])
    return model.float().eval()


def infer(source, task, text, limit, length, model=None):
    import torch
    from .pipeline import tokenizer
    model = model or load(source, task)
    ids = tokenizer(source / "tokenizer.json").encode(text, add_special_tokens=True).ids
    if not ids:
        raise ValueError("Enter a prompt with at least one token.")
    if len(ids) > length:
        raise ValueError(f"Prompt exceeds the selected {length}-token context.")
    inputs = torch.tensor([ids], dtype=torch.long)
    mask = torch.ones_like(inputs)
    result = {"outputTokens": 0}
    with torch.no_grad():
        if task == "generation":
            remaining = length - len(ids)
            if remaining <= 0:
                raise ValueError("Prompt fills the selected context; no room remains for generation.")
            tokens = model.generate(input_ids=inputs, attention_mask=mask, do_sample=False,
                                    max_new_tokens=min(max(int(limit), 1), remaining),
                                    pad_token_id=model.config.pad_token_id or 0)
            generated = tokens[0, len(ids):].tolist()
            result.update(text=tokenizer(source / "tokenizer.json").decode(generated, skip_special_tokens=True),
                          outputTokens=len(generated))
        elif task == "embedding":
            hidden = model(input_ids=inputs, attention_mask=mask, return_dict=True).last_hidden_state
            pooled = torch.nn.functional.normalize(hidden.mean(dim=1), dim=1, eps=1e-6)[0]
            result.update(text="", vector=pooled.tolist())
        else:
            scores = model(input_ids=inputs, attention_mask=mask, return_dict=True).logits[0]
            label = int(scores.argmax().item())
            result.update(text=str(model.config.id2label.get(label, label)), logits=scores.tolist())
    return result


def run(request):
    start = time.perf_counter()
    folder = Path(request["folder"]).resolve(strict=True)
    manifest = json.loads((folder / "bridge.json").read_text())
    if request.get("engine", "source") != "source":
        raise ValueError("Text Core ML inference is handled by the Swift runner.")
    result = infer(folder / "source", manifest["task"], request.get("text", ""),
                   request.get("limit", 64), manifest["length"])
    return {**result, "elapsedMilliseconds": (time.perf_counter()-start)*1000,
            "plan": "Transformers local source; CPU"}
