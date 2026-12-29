"""CLIP image/text similarity with independently verifiable Core ML towers."""
import json
from pathlib import Path
import shutil
import time

import numpy as np
from .component import export, reference as _reference


def _load(folder):
    from transformers import CLIPModel
    model, info = CLIPModel.from_pretrained(str(folder), local_files_only=True,
        use_safetensors=True, output_loading_info=True, attn_implementation="eager")
    if any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise ValueError("Incomplete CLIP checkpoint")
    return model.eval().float()


def _processors(folder):
    from transformers import CLIPImageProcessor
    from tokenizers import Tokenizer
    return (CLIPImageProcessor.from_pretrained(str(folder), local_files_only=True),
            Tokenizer.from_file(str(folder / "tokenizer.json")))


def _inputs(folder, image, prompt):
    with (folder / "config.json").open() as file:
        cfg = json.load(file)["text_config"]
    length = cfg.get("max_position_embeddings", 77)
    processor, tokenizer = _processors(folder)
    # A tokenizer with the checkpoint's own special token template is required.
    tokenizer.no_padding()
    tokenizer.no_truncation()
    ids = tokenizer.encode(prompt).ids
    if not ids or len(ids) > length:
        raise ValueError(f"Enter 1 to {length} tokens including special tokens.")
    if cfg.get("eos_token_id", 49407) not in ids and cfg.get("eos_token_id") != 2:
        raise ValueError("CLIP tokenizer is missing its end-of-text token.")
    mask = [1] * len(ids) + [0] * (length - len(ids))
    ids += [cfg.get("pad_token_id", 1)] * (length - len(ids))
    pixels = processor(images=image, return_tensors="np")["pixel_values"].astype(np.float32)
    return ({"pixel_values": pixels},
            {"input_ids": np.array([ids], np.int32), "attention_mask": np.array([mask], np.int32)})


def _wrappers(model):
    import torch

    class ImageTower(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vision, self.projection = model.vision_model, model.visual_projection

        def forward(self, pixel_values):
            return self.projection(self.vision(pixel_values=pixel_values)[1])

    class TextTower(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.text, self.projection = model.text_model, model.text_projection

        def forward(self, input_ids, attention_mask):
            result = self.text(input_ids=input_ids, attention_mask=attention_mask)
            return self.projection(result[1])

    return ImageTower().eval(), TextTower().eval()


def _similarity(a, b):
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if not np.isfinite(norm) or norm < 1e-10 or a.shape != b.shape:
        raise ValueError("Invalid CLIP feature vector")
    return float(np.sum(a * b) / norm)


def _export(wrapper, samples, path, key):
    return export(wrapper, samples, path, key, lambda a, b: _similarity(a, b) >= 0.999)


_NAMES = ("Model.mlpackage", "Text.mlpackage")
_KEYS = ("image_features", "text_features")


def prepare(source_dir, output, progress):
    from PIL import Image
    try:
        examples = [_inputs(source_dir, Image.new("RGB", (83, 75), color), prompt)
                    for color, prompt in [("red", "red"), ("blue", "blue"), ("white", "white")]]
        wrappers = _wrappers(_load(source_dir))
        original = [[_reference(wrapper, pair[i]) for pair in examples]
                    for i, wrapper in enumerate(wrappers)]
        for a, b in zip(*original):
            _similarity(a, b)
    except Exception as error:
        return "blocked", f"CLIP source check failed: {error}", [], [], False, False
    components, errors, outputs = [], [], list(original)
    for i, wrapper in enumerate(wrappers):
        progress(f"Converting and checking CLIP {_KEYS[i]}")
        path = output / _NAMES[i]
        try:
            outputs[i] = _export(wrapper, [pair[i] for pair in examples], path, _KEYS[i])
            components.append(_NAMES[i])
        except Exception as error:
            shutil.rmtree(path, ignore_errors=True)
            errors.append(f"{_KEYS[i]}: {error}"[:350])
    for j in range(len(examples)):
        for k in range(len(examples)):
            a = _similarity(original[0][j], original[1][k])
            b = _similarity(outputs[0][j], outputs[1][k])
            if abs(a - b) > 0.01:
                for name in components:
                    shutil.rmtree(output / name, ignore_errors=True)
                return "alternative", "CLIP cosine parity failed.", [], [], False, True
    state = ("alternative", "hybrid", "full")[len(components)]
    detail = " · ".join(errors) or "Both CLIP projections passed CPU parity checks on nine input combinations."
    return state, detail, [], components, bool(components), True


def run(request):
    from PIL import Image
    start = time.perf_counter()
    folder = Path(request["folder"])
    source = folder / "source"
    info = json.loads((folder / "bridge.json").read_text())
    engine = request.get("engine", "coreml")
    if engine not in ("source", "coreml"):
        raise ValueError("Unsupported CLIP engine")
    if engine == "coreml" and not (info["validated"] and info["components"]):
        raise ValueError("No verified CLIP components")
    names = info["components"] if engine == "coreml" else []
    if names:
        import coremltools as ct
        units = {"cpuOnly": ct.ComputeUnit.CPU_ONLY, "cpuAndNeuralEngine": ct.ComputeUnit.CPU_AND_NE,
                 "cpuAndGPU": ct.ComputeUnit.CPU_AND_GPU, "all": ct.ComputeUnit.ALL}
        policy = request.get("policy", "all")
        if policy not in units:
            raise ValueError("Strict ANE verification requires a native compute plan.")
    with Image.open(request["media"]) as image:
        inputs = _inputs(source, image.convert("RGB"), request["text"])
    wrappers = None
    result, routes = [], []
    for i, name in enumerate(_NAMES):
        if name in names:
            ml = ct.models.MLModel(str(folder / name), compute_units=units[policy])
            result.append(ml.predict(inputs[i])[_KEYS[i]])
            routes.append("Core ML")
        else:
            if wrappers is None:
                wrappers = _wrappers(_load(source))
            result.append(_reference(wrappers[i], inputs[i]))
            routes.append("PyTorch CPU")
    score = _similarity(*result)
    return dict(text=f"Image–text cosine similarity: {score:.5f}", outputTokens=0,
                elapsedMilliseconds=(time.perf_counter()-start)*1000,
                plan=f"Image: {routes[0]} · Text: {routes[1]} · ANE unverified")
