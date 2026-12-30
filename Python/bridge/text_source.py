"""Local Transformers inference for retained text checkpoints."""
import json
import time
import uuid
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



def _validate_decoder_cache(model, token_ids, prompt_length, length):
    """Shadow-check an actual incremental cache; never choose generated tokens.

    Generation remains authoritative, including any model-specific logits
    processors. Cache objects live only for this one validation request.
    """
    import torch
    from .state import DecoderCacheSession

    session = uuid.uuid4().hex
    state = DecoderCacheSession(session, length)
    fence = state.fence
    checked = 0
    try:
        for end in range(prompt_length, len(token_ids)):
            prefix = token_ids[:end]
            new_tokens, past = state.input_for(session, prefix, fence=fence)
            full_ids = torch.tensor([prefix], dtype=torch.long)
            new_ids = torch.tensor([new_tokens], dtype=torch.long)
            with torch.no_grad():
                full = model(input_ids=full_ids, use_cache=False, return_dict=True).logits[:, -1]
                cached = model(input_ids=new_ids, past_key_values=past,
                               use_cache=True, return_dict=True)
                scores = cached.logits[:, -1]
            if (not torch.isfinite(scores).all() or not torch.isfinite(full).all()
                    or not torch.allclose(scores, full, atol=1e-4, rtol=1e-4)
                    or not torch.equal(scores.argmax(dim=-1), full.argmax(dim=-1))):
                state.reset(session, fence=fence)
                return {"status": "mismatch", "steps": checked}
            state.commit(session, prefix, cached.past_key_values, fence=fence)
            checked += 1
        return {"status": "matched" if checked else "not-run", "steps": checked}
    except Exception:
        # Cache representations and incremental calling conventions vary by
        # model. Validation is optional and must not change inference output.
        state.reset(session, fence=fence)
        return {"status": "unsupported", "steps": checked}

def infer(source, task, text, limit, length, model=None, *, validate_decoder_cache=False):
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
            if validate_decoder_cache is True:
                result["cacheValidation"] = _validate_decoder_cache(
                    model, tokens[0].tolist(), len(ids), length)
            result.update(text=tokenizer(source / "tokenizer.json").decode(generated, skip_special_tokens=True),
                          outputTokens=len(generated))
        elif task == "embedding":
            hidden = model(input_ids=inputs, attention_mask=mask, return_dict=True).last_hidden_state
            if model.config.model_type == "qwen3":
                positions = torch.arange(mask.shape[1], device=mask.device)
                index = (mask.to(torch.int64) * positions).argmax(dim=1)
                features = hidden[torch.arange(hidden.shape[0], device=hidden.device), index]
            else:
                weights = mask.unsqueeze(-1).to(hidden.dtype)
                features = (hidden * weights).sum(1) / weights.sum(1).clamp(min=1.0)
            pooled = torch.nn.functional.normalize(features, dim=1, eps=1e-6)[0]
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
    options = {"validate_decoder_cache": True} if request.get("validateDecoderCache") is True else {}
    result = infer(folder / "source", manifest["task"], request.get("text", ""),
                   request.get("limit", 64), manifest["length"], **options)
    return {**result, "elapsedMilliseconds": (time.perf_counter()-start)*1000,
            "plan": "Transformers local source; CPU"}
