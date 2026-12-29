"""Optional Whisper single-token decoder with externally owned self-attention KV."""
import shutil
from pathlib import Path
import numpy as np


def _wrapper(model, length):
    import torch
    from torch import nn

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder = model.model.decoder
            self.proj = model.proj_out
            self.length = length
            self.heads = model.config.decoder_attention_heads
            self.width = model.config.d_model // self.heads
            self.register_buffer('indices', torch.arange(length, dtype=torch.int32))

        def forward(self, input_ids, position, memory, cache):
            indices = self.indices
            slot = (indices == position.reshape(1)).reshape(1, 1, self.length, 1)
            valid = (indices <= position.reshape(1)).reshape(1, 1, 1, self.length)
            x = self.decoder.embed_tokens(input_ids.long()) + self.decoder.embed_positions.weight[position.long()].unsqueeze(1)
            updated = []
            for i, layer in enumerate(self.decoder.layers):
                residual = x
                norm = layer.self_attn_layer_norm(x)
                attn = layer.self_attn
                q = (attn.q_proj(norm) * attn.scaling).reshape(1, 1, self.heads, self.width).transpose(1, 2)
                k = attn.k_proj(norm).reshape(1, 1, self.heads, self.width).transpose(1, 2)
                v = attn.v_proj(norm).reshape(1, 1, self.heads, self.width).transpose(1, 2)
                key = torch.where(slot, k, cache[2*i:2*i+1])
                value = torch.where(slot, v, cache[2*i+1:2*i+2])
                updated.extend((key, value))
                scores = torch.matmul(q, key.transpose(-1, -2))
                scores = torch.where(valid, scores, torch.full_like(scores, -10000.0))
                x = torch.matmul(torch.softmax(scores, dim=-1), value).transpose(1, 2).reshape(1, 1, -1)
                x = residual + attn.out_proj(x)
                residual = x
                norm = layer.encoder_attn_layer_norm(x)
                attn = layer.encoder_attn
                q = (attn.q_proj(norm) * attn.scaling).reshape(1, 1, self.heads, self.width).transpose(1, 2)
                k = attn.k_proj(memory).reshape(1, -1, self.heads, self.width).transpose(1, 2)
                v = attn.v_proj(memory).reshape(1, -1, self.heads, self.width).transpose(1, 2)
                x = torch.matmul(torch.softmax(torch.matmul(q, k.transpose(-1, -2)), dim=-1), v)
                x = residual + attn.out_proj(x.transpose(1, 2).reshape(1, 1, -1))
                residual = x
                x = layer.final_layer_norm(x)
                x = residual + layer.fc2(layer.activation_fn(layer.fc1(x)))
            return self.proj(self.decoder.layer_norm(x))[:, 0, :], torch.cat(updated, dim=0)
    return Decoder().eval()


def convert(model, memories, settings, dest, progress):
    """Publish only after two encoder memories and multiple greedy steps match source."""
    import coremltools as ct
    import torch
    from .whisper_bridge import _next
    dest = Path(dest)
    config = model.config
    length, heads, layers = settings['length'], config.decoder_attention_heads, config.decoder_layers
    width = config.d_model // heads
    shape = (2 * layers, heads, length, width)
    if config.d_model % heads or np.prod(shape) * 4 > 512 * 1024 * 1024:
        raise ValueError('Whisper cache shape is invalid or exceeds 512 MiB.')
    wrapper = _wrapper(model.eval(), length)
    example = (torch.zeros((1, 1), dtype=torch.int32), torch.zeros((1,), dtype=torch.int32),
               torch.from_numpy(np.asarray(memories[0], dtype=np.float32)), torch.zeros(shape))
    progress('Tracing Whisper explicit-cache decoder')
    try:
        with torch.no_grad():
            traced = torch.jit.trace(wrapper, example, check_trace=False)
        inputs = [ct.TensorType(name=n, shape=tuple(t.shape), dtype=(np.int32 if n in ('input_ids', 'position') else np.float32))
                  for n, t in zip(('input_ids', 'position', 'memory', 'cache'), example)]
        converted = ct.convert(traced, source='pytorch', convert_to='mlprogram',
            minimum_deployment_target=ct.target.macOS14, inputs=inputs,
            outputs=[ct.TensorType(name='logits', dtype=np.float32), ct.TensorType(name='cache_out', dtype=np.float32)],
            compute_precision=ct.precision.FLOAT32, compute_units=ct.ComputeUnit.CPU_ONLY)
        converted.save(str(dest))
        executable = ct.models.MLModel(str(dest), compute_units=ct.ComputeUnit.CPU_ONLY)
        for memory in memories:
            memory = np.asarray(memory, dtype=np.float32)
            cache = np.zeros(shape, np.float32)
            ids = list(settings['prompt'])
            # Process the complete prompt, then generate several tokens.
            for pos in range(min(length, len(ids) + 3)):
                out = executable.predict({'input_ids': np.array([[ids[pos]]], np.int32),
                    'position': np.array([pos], np.int32), 'memory': memory, 'cache': cache})
                cache, actual = out['cache_out'], out['logits']
                with torch.no_grad():
                    hidden = model.model.decoder(input_ids=torch.tensor([ids[:pos+1]]),
                        encoder_hidden_states=torch.from_numpy(memory), use_cache=False).last_hidden_state
                    expected = model.proj_out(hidden[:, -1]).cpu().numpy()
                first = pos == len(settings['prompt']) - 1
                if (not np.isfinite(cache).all() or not np.isfinite(actual).all()
                    or not np.allclose(actual, expected, atol=.05, rtol=.05)
                    or _next(actual, settings, first) != _next(expected, settings, first)):
                    raise ValueError(f'Whisper cached decoder mismatch at position {pos}; max error {float(np.max(np.abs(actual - expected))):.6g}; tokens {_next(actual, settings, first)} / {_next(expected, settings, first)}.')
                if pos >= len(ids) - 1:
                    ids.append(_next(expected, settings, first))
        return {'package': dest.name, 'mode': 'explicit', 'cache_shape': list(shape),
                'cache_dtype': 'float32', 'context_length': length}
    except Exception:
        shutil.rmtree(dest, ignore_errors=True)
        raise
