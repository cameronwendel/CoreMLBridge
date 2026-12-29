"""Bounded English Whisper transcription with separate encoder and decoder packages."""
from pathlib import Path
import shutil
import time
import uuid
import numpy as np
from .component import export, reference
from .state import DecoderCacheSession


def _stages(model, length):
    import torch

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = model.model.encoder

        def forward(self, input_features):
            return self.encoder(input_features=input_features, return_dict=False)[0]

    class Decoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder = model.model.decoder
            self.proj = model.proj_out
            self.register_buffer("mask", torch.full((1, 1, length, length), -10000.0).triu(1))

        def forward(self, input_ids, memory, select):
            hidden = self.decoder(input_ids=input_ids, encoder_hidden_states=memory,
                                  attention_mask=self.mask, use_cache=False, return_dict=False)[0]
            return self.proj((hidden * select.unsqueeze(-1)).sum(dim=1))

    return Encoder().eval(), Decoder().eval()



class _CachedSourceDecoder:
    """Use real Whisper KV tensors only while they match full recomputation."""

    def __init__(self, model, memory, length):
        import torch
        self.model = model
        self.memory = torch.from_numpy(np.asarray(memory))
        self.session_id = uuid.uuid4().hex
        self.state = DecoderCacheSession(self.session_id, length)
        self.fence = self.state.fence
        self.enabled = True
        self.used = False

    def scores(self, ids, baseline, settings, first):
        if not self.enabled:
            return baseline
        try:
            import torch
            new_tokens, past = self.state.input_for(self.session_id, ids, fence=self.fence)
            with torch.no_grad():
                output = self.model.model.decoder(
                    input_ids=torch.tensor([new_tokens], dtype=torch.long),
                    encoder_hidden_states=self.memory, past_key_values=past,
                    use_cache=True, return_dict=True)
                scores = self.model.proj_out(output.last_hidden_state[:, -1]).detach().cpu().numpy()
            if (not np.isfinite(scores).all()
                    or not np.allclose(scores, baseline, atol=1e-4, rtol=1e-4)
                    or _next(scores, settings, first) != _next(baseline, settings, first)):
                raise ValueError("Cached Whisper decoder differs from full recomputation.")
            self.state.commit(self.session_id, ids, output.past_key_values, fence=self.fence)
            self.used = True
            return baseline
        except Exception:
            # Some model/cache versions do not support incremental decoding.
            # Never reuse a possibly mutated cache after an error or mismatch.
            self.state.reset(self.session_id, fence=self.fence)
            self.enabled = False
            return baseline

def _step(ids, memory, length, pad):
    if not 0 < len(ids) <= length:
        raise ValueError("Whisper decoder context exceeded.")
    select = np.zeros((1, length), dtype=np.float32)
    select[0, len(ids) - 1] = 1
    return dict(input_ids=np.array([ids + [pad] * (length - len(ids))], dtype=np.int32),
                memory=memory, select=select)


def _options(model, processor, limit):
    config, generation = model.config, model.generation_config
    prompt = [config.decoder_start_token_id]
    if getattr(generation, "is_multilingual", False):
        prompt += [i for _, i in processor.get_decoder_prompt_ids(language="en", task="transcribe",
                                                                 no_timestamps=True)]
    elif getattr(generation, "no_timestamps_token_id", None) is not None:
        prompt.append(generation.no_timestamps_token_id)
    length = min(limit, config.max_target_positions)
    if length < len(prompt) + 3:
        raise ValueError("Choose a longer context for Whisper.")
    return dict(prompt=prompt, length=length, pad=config.pad_token_id, eos=config.eos_token_id,
                suppress=generation.suppress_tokens or [], initialSuppress=generation.begin_suppress_tokens or [],
                rate=processor.feature_extractor.sampling_rate, samples=processor.feature_extractor.n_samples)


def _next(logits, settings, first):
    scores = logits[0].copy()
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite speech logits.")
    banned = settings["suppress"] + (settings["initialSuppress"] if first else [])
    scores[banned] = -np.inf
    if not np.isfinite(scores).any():
        raise ValueError("Whisper suppressed its entire vocabulary.")
    return int(np.argmax(scores))


def _features(processor, samples, rate):
    return dict(input_features=processor.feature_extractor(samples, sampling_rate=rate,
                       return_tensors="np").input_features.astype(np.float32))


def prepare(folder, output, length, progress, *, enable_cache=False):
    import torch
    from .modalities import load
    processor, model = load(folder, "speechRecognition")
    settings = _options(model, processor, length)
    frames = settings["samples"]
    rate = settings["rate"]
    inputs = [_features(processor, x, rate) for x in (np.zeros(frames, np.float32),
              np.random.default_rng(54).normal(0, .01, frames).astype(np.float32))]
    encoder, decoder = _stages(model, settings["length"])
    progress("Converting Whisper audio encoder")
    memories = export(encoder, inputs, output / "Model.mlpackage", "hidden_states")
    try:
        progress("Checking Whisper decoder prefixes and encoder handoff")
        samples, expected = [], []
        for sample, memory in zip(inputs, memories):
            ids = list(settings["prompt"])
            for step in range(3):
                with torch.no_grad():
                    scores = model(input_features=torch.from_numpy(sample["input_features"]),
                                   decoder_input_ids=torch.tensor([ids]), use_cache=False).logits[:, -1].numpy()
                samples.append(_step(ids, memory, settings["length"], settings["pad"]))
                expected.append(scores)
                ids.append(_next(scores, settings, step == 0))
        results = export(decoder, samples, output / "Decoder.mlpackage", "logits")
        for i, (actual, target) in enumerate(zip(results, expected)):
            if not np.allclose(actual, target, atol=.05, rtol=.05) or (
                _next(actual, settings, i % 3 == 0) != _next(target, settings, i % 3 == 0)):
                raise ValueError("Whisper decoder changed a prediction after the encoder handoff.")
    except Exception:
        shutil.rmtree(output / "Model.mlpackage", ignore_errors=True)
        shutil.rmtree(output / "Decoder.mlpackage", ignore_errors=True)
        raise
    if enable_cache:
        try:
            from .whisper_cache import convert as convert_cache
            settings["cache"] = convert_cache(model, memories, settings, output / "DecoderCache.mlpackage", progress)
        except Exception as exc:
            progress(f"Whisper cache unavailable; using full decoder: {str(exc)[:180]}")
    return settings


def run(request, manifest):
    import coremltools as ct
    from .modalities import load
    import soundfile as sf
    start = time.perf_counter()
    folder = Path(request["folder"])
    settings = manifest["whisper"]
    processor, _ = load(folder / "source", "speechRecognition", processor_only=True)
    audio, rate = sf.read(request["media"], dtype="float32")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if rate != settings["rate"] or len(audio) > settings["samples"] or not len(audio):
        raise ValueError(f"Choose a non-empty {settings['rate']} Hz clip up to {settings['samples']/settings['rate']:g} seconds.")
    units = {"all": ct.ComputeUnit.ALL, "cpuOnly": ct.ComputeUnit.CPU_ONLY,
             "cpuAndGPU": ct.ComputeUnit.CPU_AND_GPU, "cpuAndNeuralEngine": ct.ComputeUnit.CPU_AND_NE}
    policy = request.get("policy", "all")
    if policy not in units:
        raise ValueError("Strict ANE plans are unavailable in this runtime.")
    ids = list(settings["prompt"])
    use_cache = request["engine"] == "coreml-kv"
    core = request["engine"] in ("coreml", "coreml-kv")
    if core:
        if not manifest["validated"]:
            raise ValueError("Unvalidated Whisper packages.")
        encoder = ct.models.MLModel(str(folder / "Model.mlpackage"), compute_units=units[policy])
        decoder = None if use_cache else ct.models.MLModel(str(folder / "Decoder.mlpackage"), compute_units=units[policy])
    else:
        _, model = load(folder / "source", "speechRecognition")
        encoder, decoder = _stages(model, settings["length"])
    features = _features(processor, audio, rate)
    memory = encoder.predict(features)["hidden_states"] if core else reference(encoder, features)
    cache_decoder = None
    cache = None
    if use_cache and not np.isfinite(memory).all():
        raise ValueError("Non-finite Whisper encoder output.")
    if core and use_cache:
        info = settings.get("cache", {})
        shape = info.get("cache_shape")
        if (manifest.get("validatedVariants", {}).get("coreml-kv") != "DecoderCache.mlpackage"
                or info.get("package") != "DecoderCache.mlpackage" or info.get("mode") != "explicit"
                or info.get("context_length") != settings["length"] or info.get("cache_dtype") != "float32"
                or not isinstance(shape, list) or len(shape) != 4
                or any(type(x) is not int or x <= 0 for x in shape)
                or shape[2] != settings["length"] or np.prod(shape, dtype=object) * 4 > 512 * 1024 * 1024):
            raise ValueError("Invalid or unvalidated Whisper cache metadata.")
        cache_decoder = ct.models.MLModel(str(folder / "DecoderCache.mlpackage"), compute_units=units[policy])
        cache = np.zeros(shape, dtype=np.float32)
    cached = (_CachedSourceDecoder(model, memory, settings["length"])
              if not core and request.get("validateDecoderCache") is True else None)
    generated = []
    cache_position = 0
    for _ in range(min(request["limit"], settings["length"] - len(ids))):
        inputs = _step(ids, memory, settings["length"], settings["pad"])
        if cache_decoder is not None:
            scores = None
            while cache_position < len(ids):
                output = cache_decoder.predict({"input_ids": np.array([[ids[cache_position]]], dtype=np.int32),
                    "position": np.array([cache_position], dtype=np.int32), "memory": memory, "cache": cache})
                scores, next_cache = output["logits"], output["cache_out"]
                if (next_cache.shape != cache.shape or not np.isfinite(scores).all()
                        or not np.isfinite(next_cache).all()):
                    raise ValueError("Invalid Whisper cache output.")
                cache = next_cache
                cache_position += 1
            if scores is None:
                raise ValueError("Whisper cache prefix did not advance.")
        else:
            scores = decoder.predict(inputs)["logits"] if core else reference(decoder, inputs)
        if cached is not None:
            scores = cached.scores(ids, scores, settings, not generated)
        token = _next(scores, settings, not generated)
        if token == settings["eos"]:
            break
        generated.append(token)
        ids.append(token)
    result = dict(text=processor.tokenizer.decode(generated, skip_special_tokens=True), outputTokens=len(generated),
                  elapsedMilliseconds=(time.perf_counter()-start)*1000,
                  plan=("Core ML encoder and decoder, ANE unverified" if core else "PyTorch CPU") + " · greedy English transcription")
    if use_cache:
        result["cacheExecution"] = "used"
        result["plan"] = "Core ML encoder and explicit-cache decoder, ANE unverified · greedy English transcription"
    if cached is not None:
        result["cacheValidation"] = ("fallback" if not cached.enabled else
                                     "matched" if cached.used else "not-run")
    return result
