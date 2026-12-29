"""One-token Core ML decoder with explicit request-local KV cache.

A caller must initialize a fresh zero cache for each generation and submit
contiguous positions starting at zero. This package is exported only after executable CPU
predictions match independent full-prefix PyTorch scores and greedy tokens.
"""
import json
import shutil
from pathlib import Path


class ParityError(ValueError):
    """A saved cache package disagreed with the reference decoder."""


def _wrapper(model, length):
    import torch
    from torch import nn

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer = model.transformer
            self.lm_head = model.lm_head
            self.length = length
            self.heads = model.config.n_head
            self.width = model.config.n_embd // self.heads
            self.register_buffer("indices", torch.arange(length, dtype=torch.int32))

        def forward(self, input_ids, position, cache):
            updated = []
            slot = (self.indices == position.reshape(1)).reshape(1, 1, self.length, 1)
            valid = (self.indices <= position.reshape(1)).reshape(1, 1, 1, self.length)
            hidden = self.transformer.wte(input_ids.long()) + self.transformer.wpe(position.long()).unsqueeze(1)
            for i, block in enumerate(self.transformer.h):
                residual = hidden
                norm = block.ln_1(hidden)
                q, k, v = block.attn.c_attn(norm).split(model.config.n_embd, dim=2)
                q = q.reshape(1, 1, self.heads, self.width).transpose(1, 2)
                k = k.reshape(1, 1, self.heads, self.width).transpose(1, 2)
                v = v.reshape(1, 1, self.heads, self.width).transpose(1, 2)
                key_state = torch.where(slot, k, cache[2 * i:2 * i + 1])
                value_state = torch.where(slot, v, cache[2 * i + 1:2 * i + 2])
                updated.extend((key_state, value_state))
                scores = torch.matmul(q, key_state.to(q.dtype).transpose(-1, -2)) / (self.width ** 0.5)
                scores = torch.where(valid, scores, torch.full_like(scores, -10000.0))
                attention = torch.matmul(torch.softmax(scores, dim=-1), value_state.to(q.dtype))
                attention = attention.transpose(1, 2).reshape(1, 1, model.config.n_embd)
                hidden = residual + block.attn.c_proj(attention)
                hidden = hidden + block.mlp(block.ln_2(hidden))
            logits = self.lm_head(self.transformer.ln_f(hidden))[:, 0, :]
            return logits, torch.cat(updated, dim=0)
    return Decoder().eval()



def _rotary_wrapper(model, length):
    import torch
    from torch import nn

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = model.model
            self.head = model.lm_head
            self.length = length
            self.heads = model.config.num_attention_heads
            self.kv_heads = model.config.num_key_value_heads
            self.width = getattr(model.config, "head_dim", model.config.hidden_size // self.heads)
            self.register_buffer("indices", torch.arange(length, dtype=torch.int32))
            freq = torch.arange(length, dtype=torch.float32).unsqueeze(1) * self.base.rotary_emb.inv_freq.unsqueeze(0)
            freq = torch.cat((freq, freq), dim=-1)
            scale = self.base.rotary_emb.attention_scaling
            self.register_buffer("cosine", freq.cos() * scale)
            self.register_buffer("sine", freq.sin() * scale)

        def forward(self, input_ids, position, cache):
            slot = (self.indices == position.reshape(1)).reshape(1, 1, self.length, 1)
            valid = (self.indices <= position.reshape(1)).reshape(1, 1, 1, self.length)
            cos = self.cosine[position.long()].reshape(1, 1, 1, self.width)
            sin = self.sine[position.long()].reshape(1, 1, 1, self.width)
            hidden = self.base.embed_tokens(input_ids.long())
            updated = []
            for i, layer in enumerate(self.base.layers):
                residual = hidden
                x = layer.input_layernorm(hidden)
                attn = layer.self_attn
                q = attn.q_proj(x).reshape(1, 1, self.heads, self.width).transpose(1, 2)
                k = attn.k_proj(x).reshape(1, 1, self.kv_heads, self.width).transpose(1, 2)
                v = attn.v_proj(x).reshape(1, 1, self.kv_heads, self.width).transpose(1, 2)
                half = self.width // 2
                q = q * cos + torch.cat((-q[..., half:], q[..., :half]), dim=-1) * sin
                k = k * cos + torch.cat((-k[..., half:], k[..., :half]), dim=-1) * sin
                key = torch.where(slot, k, cache[2 * i:2 * i + 1])
                value = torch.where(slot, v, cache[2 * i + 1:2 * i + 2])
                updated.extend((key, value))
                key_heads = key.repeat_interleave(self.heads // self.kv_heads, dim=1)
                value_heads = value.repeat_interleave(self.heads // self.kv_heads, dim=1)
                scores = torch.matmul(q, key_heads.transpose(-1, -2)) / (self.width ** 0.5)
                scores = torch.where(valid, scores, torch.full_like(scores, -10000.0))
                x = torch.matmul(torch.softmax(scores, dim=-1), value_heads)
                x = x.transpose(1, 2).reshape(1, 1, self.heads * self.width)
                hidden = residual + attn.o_proj(x)
                hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
            return self.head(self.base.norm(hidden))[:, 0, :], torch.cat(updated, dim=0)
    return Decoder().eval()

def convert(snapshot: Path, dest: Path, length: int, progress, precision="float16") -> dict:
    """Export and independently validate a decoder with explicit KV cache.

    ``dest`` is the full package path. Raises on unsupported models, conversion,
    runtime or validation failure; no unusable package remains at ``dest``.
    """
    import coremltools as ct
    import numpy as np
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    from .decoders import validate_config

    snapshot, dest = Path(snapshot), Path(dest)
    raw = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    validate_config(raw, "generation", length)
    family = raw.get("model_type")
    if family not in ("gpt2", "llama", "mistral", "qwen2"):
        raise ValueError("Explicit cache supports GPT-2, Llama, Mistral and Qwen2 only.")
    if precision not in ("float16", "float32"):
        raise ValueError("Unsupported precision.")
    if (snapshot / "adapter_config.json").exists():
        raise ValueError("Adapter checkpoints are unsupported.")
    config = AutoConfig.for_model(**raw)
    if family == "gpt2":
        layers, heads = config.n_layer, config.n_head
        kv_heads, width = heads, config.n_embd // heads
        if config.n_embd % heads:
            raise ValueError("Invalid attention dimensions.")
    else:
        layers, heads = config.num_hidden_layers, config.num_attention_heads
        kv_heads = config.num_key_value_heads
        width = getattr(config, "head_dim", config.hidden_size // heads)
        if width % 2 or heads % kv_heads:
            raise ValueError("Invalid grouped attention dimensions.")
    cache_bytes = 2 * layers * kv_heads * length * width * 4
    if cache_bytes > 512 * 1024 * 1024:
        raise ValueError("Stateful decoder cache exceeds 512 MiB.")
    model, info = AutoModelForCausalLM.from_pretrained(
        str(snapshot), config=config, attn_implementation="eager", local_files_only=True,
        use_safetensors=True, trust_remote_code=False, output_loading_info=True, dtype=torch.float32)
    if info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"]:
        raise ValueError("The checkpoint lacks required decoder weights.")
    model.eval()
    wrapper = _wrapper(model, length) if family == "gpt2" else _rotary_wrapper(model, length)
    token = torch.zeros((1, 1), dtype=torch.int32)
    position = torch.zeros((1,), dtype=torch.int32)
    cache_shape = (2 * layers, kv_heads, length, width)
    cache = torch.zeros(cache_shape, dtype=torch.float32)
    progress(f"Tracing {family} explicit-cache decoder")
    try:
        with torch.no_grad():
            traced = torch.jit.trace(wrapper, (token, position, cache), check_trace=False)
        converted = ct.convert(traced, source="pytorch", convert_to="mlprogram",
            minimum_deployment_target=ct.target.macOS14,
            compute_precision=ct.precision.FLOAT32 if precision == "float32" else ct.precision.FLOAT16,
            inputs=[ct.TensorType(name="input_ids", shape=(1, 1), dtype=np.int32),
                    ct.TensorType(name="position", shape=(1,), dtype=np.int32),
                    ct.TensorType(name="cache", shape=cache_shape, dtype=np.float32)],
            outputs=[ct.TensorType(name="logits", dtype=np.float32),
                     ct.TensorType(name="cache_out", dtype=np.float32)],
            compute_units=ct.ComputeUnit.CPU_ONLY)
        dest.parent.mkdir(parents=True, exist_ok=True)
        converted.save(str(dest))
        executable = ct.models.MLModel(str(dest), compute_units=ct.ComputeUnit.CPU_ONLY)
        progress("Checking stateful Core ML scores against full-prefix PyTorch")
        # Two independent sessions catch state leaking across requests; include
        # nonzero, varied tokens and more than one incremental step.
        for sequence in ([1, 3, 5, 7, 2, 4], [2, 6, 1, 5]):
            sequence = [v % config.vocab_size for v in sequence[:length]]
            state = np.zeros(cache_shape, dtype=np.float32)
            for pos, value in enumerate(sequence):
                output = executable.predict({"input_ids": np.array([[value]], dtype=np.int32),
                    "position": np.array([pos], dtype=np.int32), "cache": state})
                actual, state = output["logits"], output["cache_out"]
                with torch.no_grad():
                    expected = model(torch.tensor([sequence[:pos+1]]), use_cache=False).logits[:, -1].numpy()
                if (not np.isfinite(actual).all() or not np.isfinite(state).all()
                        or not np.allclose(actual, expected, atol=0.02, rtol=0.02)
                        or int(np.argmax(actual)) != int(np.argmax(expected))):
                    raise ParityError(f"Stateful Core ML decoder failed parity at position {pos}.")
        # Feed predictions back as inputs to check an actual greedy rollout.
        state = np.zeros(cache_shape, dtype=np.float32)
        sequence = [1 % config.vocab_size]
        for pos in range(min(length, 6)):
            output = executable.predict({"input_ids": np.array([[sequence[-1]]], dtype=np.int32),
                "position": np.array([pos], dtype=np.int32), "cache": state})
            actual, state = output["logits"], output["cache_out"]
            with torch.no_grad():
                expected = model(torch.tensor([sequence]), use_cache=False).logits[:, -1].numpy()
            if (not np.isfinite(actual).all() or not np.isfinite(state).all()
                    or not np.allclose(actual, expected, atol=0.02, rtol=0.02)
                    or int(np.argmax(actual)) != int(np.argmax(expected))):
                raise ParityError(f"Stateful Core ML greedy rollout failed parity at position {pos}.")
            sequence.append(int(np.argmax(expected)))
        return {"stateful_decoder": {"package": dest.name, "context_length": length,
                "mode": "explicit", "precision": precision, "input_names": ["input_ids", "position", "cache"], "output_name": "logits", "cache_output_name": "cache_out", "cache_shape": list(cache_shape), "cache_dtype": "float32"}}
    except Exception:
        shutil.rmtree(dest, ignore_errors=True)
        raise
