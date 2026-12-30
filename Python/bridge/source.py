"""Resolve a Hub revision or local snapshot, then stage a minimal data-only view."""

import importlib.util
import json
import re
from pathlib import Path
from urllib.parse import urlsplit

from . import architectures as architecture_adapter, bert_native, decoder_native, encoders, decoders
from .registry import is_qwen_embedding

_WEIGHTS = "model.safetensors"
_INDEX = "model.safetensors.index.json"
_SHARD = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]*\.safetensors\Z")


def repository_id(value):
    if value.startswith("https://"):
        url = urlsplit(value)
        if url.netloc != "huggingface.co" or url.query or url.fragment:
            raise ValueError("Paste a model ID or a https://huggingface.co/owner/model URL.")
        value = url.path.strip("/")
    from huggingface_hub.utils import validate_repo_id
    validate_repo_id(value)
    return value


class Source:
    def __init__(self, request):
        source = request["source"].strip()
        if not source:
            raise ValueError("Enter a model ID or choose a local model folder.")
        self.local = bool(request.get("local"))
        if self.local:
            self.directory = Path(source).expanduser().resolve(strict=True)
            if not self.directory.is_dir():
                raise ValueError("Choose the folder containing config.json.")
            self.name = self.directory.name
            self.revision = "local"
            if self.directory.parent.name == "snapshots" and re.fullmatch("[a-f0-9]{40}", self.name):
                parent = self.directory.parent.parent.name
                if parent.startswith("models--"):
                    self.revision = self.name
                    self.name = parent[8:].replace("--", "/")
            self.sizes = {p.name: p.stat().st_size for p in self.directory.iterdir() if p.is_file()}
        else:
            from huggingface_hub import HfApi
            from requests.exceptions import ConnectionError as HubConnectionError, Timeout
            self.name = repository_id(source)
            # Explicitly disable ambient credentials for public models.
            self.token = None if request.get("authenticated") else False
            revision = request.get("revision", "").strip() or "main"
            try:
                info = HfApi().model_info(self.name, revision=revision, files_metadata=True, token=self.token)
            except (HubConnectionError, Timeout) as exc:
                raise ValueError("Cannot reach Hugging Face. Check the connection or choose a local snapshot.") from exc
            if not info.sha or not re.fullmatch("[a-f0-9]{40}", info.sha):
                raise ValueError("The Hub did not return a fixed commit for this revision.")
            if re.fullmatch("[a-f0-9]{40}", revision) and info.sha != revision:
                raise ValueError("The Hub returned a different revision. Check the model again.")
            self.revision = info.sha
            self.sizes = {file.rfilename: file.size for file in info.siblings}

    def get(self, name):
        if name not in self.sizes or Path(name).name != name:
            raise ValueError(f"Missing required model file {name}.")
        if self.local:
            return self.directory / name
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(repo_id=self.name, filename=name,
                                    revision=self.revision, token=self.token))

    def read(self, name):
        if (self.sizes.get(name) or 0) > 16 * 1024 * 1024:
            raise ValueError(f"{name} is unexpectedly large.")
        data = json.loads(self.get(name).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Expected a JSON object in {name}.")
        return data

    def weights(self):
        if _WEIGHTS in self.sizes:
            return [_WEIGHTS]
        if _INDEX not in self.sizes:
            raise ValueError("No model.safetensors or shard index found. Use full Transformers safetensors weights.")
        index = self.read(_INDEX).get("weight_map")
        if not isinstance(index, dict) or not index:
            raise ValueError("Invalid safetensors shard index.")
        for name in index.values():
            if not isinstance(name, str) or not _SHARD.fullmatch(name) or name not in self.sizes:
                raise ValueError("Expected existing top-level .safetensors files in the shard index.")
        return [_INDEX, *sorted(set(index.values()))]

    def stage(self, directory, names, progress):
        # Never pass a downloaded directory containing other files to from_pretrained.
        directory.mkdir()
        for i, name in enumerate(names, 1):
            progress(f"{'Reading' if self.local else 'Fetching'} {name} ({i} of {len(names)})")
            (directory / name).symlink_to(self.get(name).resolve(strict=True))


def inspect(request):
    source = Source(request)
    if "adapter_config.json" in source.sizes:
        raise ValueError("This is an adapter. Choose a complete model with merged weights.")
    raw = source.read("config.json")
    family = raw.get("model_type")
    if not isinstance(family, str):
        raise ValueError("The model has no model_type in config.json.")
    if raw.get("auto_map"):
        raise ValueError("This model declares custom code. Choose a standard Transformers model.")
    if raw.get("quantization_config") is not None or raw.get("quantization") is not None:
        raise ValueError("Choose unquantized Transformers weights. MLX, GGUF and quantized models are unsupported.")
    length = request.get("length", 128)
    if type(length) is not int or not 2 <= length <= 512:
        raise ValueError("Choose a context length from 2 to 512 tokens.")
    task = request.get("task", "auto")
    architectures = raw.get("architectures") or []
    if not isinstance(architectures, list):
        raise ValueError("Expected a list of architectures in config.json.")
    if task == "auto":
        if family == "clip" or (isinstance(raw.get("vision_config"), dict) and isinstance(raw.get("text_config"), dict)):
            task = "imageText"
        elif any(str(a).endswith("ForImageClassification") for a in architectures):
            task = "imageClassification"
        elif any(str(a).endswith("ForAudioClassification") for a in architectures) or (family in ("wav2vec2", "hubert", "wavlm", "data2vec-audio") and any(str(a).endswith("ForSequenceClassification") for a in architectures)):
            task = "audioClassification"
        elif any(str(a).endswith(("ForConditionalGeneration", "ForSpeechSeq2Seq")) for a in architectures) and family == "whisper":
            task = "speechRecognition"
        elif any(str(a).endswith(("ForImageTextToText", "ForVision2Seq")) for a in architectures):
            task = "imageText"
        elif any(str(a).endswith("ForSequenceClassification") for a in architectures):
            task = "classification"
        elif is_qwen_embedding(family, source.name):
            task = "embedding"
        elif family in decoders.SUPPORTED_MODELS or family in architecture_adapter.SUPPORTED_MODELS or any(
            str(a).endswith(("ForCausalLM", "LMHeadModel")) for a in architectures
        ):
            task = "generation"
        else:
            task = "embedding"
    modalities = ("imageClassification", "audioClassification", "speechRecognition", "imageText")
    if task in modalities:
        weights = source.weights()
        # Only data files are staged; never execute repository-supplied code.
        allowed = {"config.json", "preprocessor_config.json", "processor_config.json",
                   "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                   "generation_config.json", "vocab.json", "merges.txt", "vocab.txt",
                   "added_tokens.json", "tokenizer.model", "normalizer.json"}
        names = sorted(n for n in source.sizes if n in allowed)
        size = sum(source.sizes[n] or 0 for n in weights)
        return ({"repository": source.name, "revision": source.revision, "task": task,
                 "family": family, "length": length, "weightBytes": size,
                 "format": "mlprogram", "padID": 0, "vocabSize": 0}, source, names + weights)
    adapter = (architecture_adapter if family in architecture_adapter.SUPPORTED_MODELS else decoders) if task == "generation" else encoders
    source_only = False
    try:
        adapter.validate_config(raw, task, length)
    except ValueError as exc:
        # These are exporter limitations, not proof the trusted local source cannot run.
        limitations = ("full causal attention", "unsupported rotary position scaling",
                       "Granite hybrid export requires", "Falcon H1 hybrid export requires", "attention window", "nonstandard attention scaling",
                       "Dense expert export exceeds its supported size limit")
        if task != "generation" or not any(reason in str(exc) for reason in limitations):
            raise
        from .registry import implementation
        implementation(family, task)
        source_only = True
    vocab = raw.get("vocab_size")
    if type(vocab) is not int or not 2 <= vocab < 2**31:
        raise ValueError("Expected a positive vocab_size in config.json.")
    weights = source.weights()
    size = sum(source.sizes[n] or 0 for n in weights) if all(source.sizes[n] for n in weights) else None
    names = ["config.json"]
    if "tokenizer.json" in source.sizes:
        names.append("tokenizer.json")
    else:
        from . import wordpiece
        names.extend(wordpiece.required_files(source.sizes, family, task))
        special = source.read("special_tokens_map.json") if "special_tokens_map.json" in names else None
        wordpiece.build(source.get("vocab.txt"), source.read("tokenizer_config.json"),
                        family, vocab, raw.get("pad_token_id") or 0, special, validate_only=True)
    if "generation_config.json" in source.sizes and task == "generation":
        names.append("generation_config.json")
    pad = raw.get("pad_token_id", 1 if family == "roberta" else 0)
    if pad is None:
        pad = 0
    if type(pad) is not int or not 0 <= pad < vocab:
        raise ValueError("Invalid padding ID in config.json.")
    exporter = request.get("exporter", "auto")
    if exporter not in ("auto", "direct", "mlprogram"):
        raise ValueError("Unknown export format.")
    native = decoder_native if task == "generation" else bert_native
    direct = (weights == [_WEIGHTS] and native.supports_config(raw, task)
              and (size is None or size < 2**31))
    full = all(importlib.util.find_spec(dep) for dep in ("coremltools", "torch", "transformers"))
    if source_only and exporter == "direct":
        raise ValueError("The direct exporter cannot represent this model's attention configuration.")
    if exporter == "direct" and not direct:
        raise ValueError("This checkpoint needs ML Program export. Choose Automatic and install the full converter.")
    if source_only:
        mode = "source-only"
    elif exporter != "direct" and full:
        mode = "mlprogram"
    elif exporter != "mlprogram" and direct:
        mode = f"{family}-direct"
    else:
        mode = "needs-tools"
    metadata = {
        "repository": source.name, "revision": source.revision, "task": task,
        "family": family, "length": length, "weightBytes": size, "format": mode,
        "padID": pad, "vocabSize": vocab,
    }
    return metadata, source, names + weights
