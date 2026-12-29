"""Local-only multimodal loading and an image-classifier Core ML export path."""
import json
import time
from .component import export
from pathlib import Path

TASKS = {"imageClassification", "audioClassification", "speechRecognition", "imageText"}


def load(folder, task, *, processor_only=False):
    import transformers
    models = {"imageClassification": "AutoModelForImageClassification",
              "audioClassification": "AutoModelForAudioClassification",
              "speechRecognition": "AutoModelForSpeechSeq2Seq",
              "imageText": "AutoModelForImageTextToText"}
    processors = {"imageClassification": "AutoImageProcessor",
                  "audioClassification": "AutoFeatureExtractor",
                  "speechRecognition": "AutoProcessor", "imageText": "AutoProcessor"}
    kwargs = {"local_files_only": True, "trust_remote_code": False}
    processor = getattr(transformers, processors[task]).from_pretrained(str(folder), **kwargs)
    if processor_only:
        return processor, None
    model, info = getattr(transformers, models[task]).from_pretrained(str(folder), use_safetensors=True,
                                                output_loading_info=True, **kwargs)
    if info.get("missing_keys") or info.get("mismatched_keys") or info.get("error_msgs"):
        raise ValueError("Source checkpoint is incomplete: " + str(info)[:500])
    return processor, model.float().eval()


def convert_image(folder, output, progress, *, ane_candidate=False):
    import numpy as np
    import torch
    from PIL import Image
    processor, model = load(folder, "imageClassification")

    class Wrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner
        def forward(self, pixel_values):
            return self.inner(pixel_values=pixel_values, return_dict=False)[0]

    wrapper = Wrapper(model).eval()
    inputs = processor(images=Image.new("RGB", (256, 256), (120, 50, 200)), return_tensors="pt")["pixel_values"]
    progress("Converting and checking the saved image classifier")
    samples = [{"pixel_values": inputs.numpy()},
               {"pixel_values": torch.linspace(-0.1, 0.8, inputs.numel()).reshape(inputs.shape).numpy()}]
    export(wrapper, samples, output / "Model.mlpackage", "logits",
           lambda actual, target: np.argmax(actual) == np.argmax(target), ane_candidate=ane_candidate)
    return [str(model.config.id2label.get(i, i)) for i in range(model.config.num_labels)]


def run(request):
    import numpy as np
    import torch
    start = time.perf_counter()
    folder = Path(request["folder"]).resolve(strict=True)
    manifest = json.loads((folder / "bridge.json").read_text())
    task = manifest["task"]
    package = "Model.mlpackage"
    if request.get("engine") == "coreml-layout":
        if (task not in ("imageClassification", "audioClassification")
                or manifest.get("validatedVariants", {}).get("coreml-layout") != "Layout.mlpackage"):
            raise ValueError("No validated layout candidate.")
        package = "Layout.mlpackage"
        request = dict(request, engine="coreml")
    if task == "speechRecognition" and "whisper" in manifest:
        from .whisper_bridge import run as transcribe
        return transcribe(request, manifest)
    if manifest.get("family") == "clip" and task == "imageText":
        from .clip_bridge import run as run_clip
        return run_clip(request)
    if task not in TASKS:
        raise ValueError("This worker operation supports image and audio tasks only.")
    source = folder / "source"
    processor, model = load(source, task, processor_only=request.get("engine") == "coreml")
    media = Path(request.get("media", "")).expanduser().resolve(strict=True)
    if task in ("imageClassification", "imageText"):
        from PIL import Image
        with Image.open(media) as image:
            image = image.convert("RGB")
            if task == "imageClassification":
                inputs = processor(images=image, return_tensors="pt")
            else:
                inputs = processor(text=request.get("text", ""), images=image, return_tensors="pt")
    else:
        import soundfile as sf
        samples, sample_rate = sf.read(str(media), dtype="float32")
        if samples.ndim == 2:
            samples = samples.mean(axis=1)
        expected = getattr(processor, "sampling_rate", None) or getattr(getattr(processor, "feature_extractor", None), "sampling_rate", None)
        if expected and sample_rate != expected:
            raise ValueError(f"Audio sample rate must be {expected} Hz; got {sample_rate} Hz.")
        audio_spec = manifest.get("audioInput") if request.get("engine") == "coreml" else None
        if audio_spec:
            if len(samples) > audio_spec["samples"]:
                raise ValueError("Audio exceeds the converted model's fixed one-second input limit.")
            inputs = processor(samples, sampling_rate=sample_rate, return_tensors="pt",
                               padding="max_length", max_length=audio_spec["samples"], truncation=True)
        else:
            inputs = processor(samples, sampling_rate=sample_rate, return_tensors="pt")
    engine = request.get("engine", "source")
    if engine == "coreml":
        if task not in ("imageClassification", "audioClassification") or not manifest.get("validated"):
            raise ValueError("No validated Core ML runner is available for this task.")
        import coremltools as ct
        policy = request.get("policy", "all")
        if policy == "requireANEPlan":
            raise ValueError("Strict ANE-plan verification is not available in the Python runner.")
        units = {"all": ct.ComputeUnit.ALL, "cpuOnly": ct.ComputeUnit.CPU_ONLY,
                 "cpuAndGPU": ct.ComputeUnit.CPU_AND_GPU,
                 "cpuAndNeuralEngine": ct.ComputeUnit.CPU_AND_NE}
        if policy not in units:
            raise ValueError("Unknown compute policy.")
        mlmodel = ct.models.MLModel(str(folder / package), compute_units=units[policy])
        input_key = "pixel_values" if task == "imageClassification" else manifest["audioInput"]["input"]
        scores = mlmodel.predict({input_key: inputs[input_key].numpy()})["logits"]
        index = int(np.argmax(scores[0]))
        result = str(manifest["labels"][index])
        plan = "Core ML; device execution unverified"
    elif engine == "source":
        with torch.no_grad():
            if task in ("imageClassification", "audioClassification"):
                scores = model(**inputs).logits.detach().cpu().numpy()
                index = int(np.argmax(scores[0]))
                result = str(model.config.id2label.get(index, index))
            else:
                tokens = model.generate(**inputs, do_sample=False, max_new_tokens=max(1, min(int(request.get("limit", 64)), 512)))
                result = processor.batch_decode(tokens, skip_special_tokens=True)[0]
        plan = "Transformers local source; CPU"
    else:
        raise ValueError("Unknown engine.")
    return {"text": result, "elapsedMilliseconds": (time.perf_counter()-start)*1000,
            "plan": plan, "outputTokens": 0,
            "logits": scores[0].tolist() if task in ("audioClassification", "imageClassification") else None}


def convert_audio(folder, output, progress, *, ane_candidate=False):
    import numpy as np
    import torch
    processor, model = load(folder, "audioClassification")
    rate = int(getattr(processor, "sampling_rate", 16000))
    sample_count = rate
    inputs = processor(np.zeros(sample_count, dtype=np.float32), sampling_rate=rate,
                       return_tensors="pt", padding="max_length", max_length=sample_count,
                       truncation=True)
    if "attention_mask" in inputs:
        raise ValueError("Audio models requiring attention masks are not yet supported by this converter.")
    keys = [k for k in ("input_values", "input_features") if k in inputs]
    if len(keys) != 1:
        raise ValueError("Audio processor must expose one input_values or input_features tensor.")
    key = keys[0]
    class Wrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner
        def forward(self, values):
            return self.inner(**{key: values}, return_dict=False)[0]
    wrapper = Wrapper(model).eval()
    values = inputs[key]
    progress("Converting and checking the saved audio classifier")
    samples = [{key: values.numpy()},
               {key: torch.linspace(-0.1, 0.8, values.numel()).reshape(values.shape).numpy()}]
    export(wrapper, samples, output / "Model.mlpackage", "logits",
           lambda actual, target: np.argmax(actual) == np.argmax(target), ane_candidate=ane_candidate)
    labels = [str(model.config.id2label.get(i, i)) for i in range(model.config.num_labels)]
    return labels, {"input": key, "sampleRate": rate, "samples": sample_count}
