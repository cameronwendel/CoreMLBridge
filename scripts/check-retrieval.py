"""Measure retrieval on a small hand-written corpus using a managed embedding import.

This is a diagnostic, not an external benchmark or a general quality claim. All
inputs and weights are local. Source inference uses CPU. Core ML policy selection does not prove hardware placement.
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Each query names one or more relevant document IDs; other documents distract.
DOCUMENTS = {
    "volcano": "A volcano erupts when molten rock and gases escape from beneath the Earth's surface.",
    "photosynthesis": "Plants use sunlight to turn water and carbon dioxide into sugars through photosynthesis.",
    "heart": "The heart pumps blood through arteries and veins to supply the body with oxygen.",
    "tides": "Ocean tides rise and fall mainly because of the gravitational pull of the Moon and Sun.",
    "rain": "Water vapor cools and condenses into droplets in clouds, which can fall as rain.",
    "vaccine": "Vaccines train the immune system to recognize a pathogen before an infection occurs.",
    "library": "A library lends books and other materials to members of its community.",
    "bread": "Yeast produces gas in bread dough, causing the dough to rise before baking.",
    "moon": "The Moon orbits Earth and reflects sunlight, making it visible in the night sky.",
    "river": "A river carries freshwater downhill toward a lake, another river, or the sea.",
    "battery": "A battery stores chemical energy and converts it into electrical energy in a circuit.",
    "archive": "An archive preserves historical records and documents for future research.",
}
QUERIES = [
    ("What causes a volcano to erupt?", {"volcano"}),
    ("How do plants make food from sunlight?", {"photosynthesis"}),
    ("Which organ circulates blood around the body?", {"heart"}),
    ("Why does the sea level rise and fall along a coast?", {"tides"}),
    ("How does water in clouds become precipitation?", {"rain"}),
    ("How can the body learn to defend against a disease before exposure?", {"vaccine"}),
    ("Where can people borrow books?", {"library"}),
    ("What makes bread dough expand?", {"bread"}),
]


def metrics(query_vectors, document_vectors, document_ids, relevance):
    """Cosine ranking, with deterministic input-order tie breaking."""
    import numpy as np
    q = np.asarray(query_vectors, dtype=np.float64)
    d = np.asarray(document_vectors, dtype=np.float64)
    if (q.ndim != 2 or d.ndim != 2 or q.shape[0] == 0 or d.shape[0] == 0
            or q.shape[1] == 0 or q.shape[1] != d.shape[1]
            or len(document_ids) != d.shape[0] or len(set(document_ids)) != len(document_ids)
            or len(relevance) != q.shape[0]):
        raise ValueError("Invalid embedding dimensions or document/query counts")
    if not np.isfinite(q).all() or not np.isfinite(d).all():
        raise ValueError("Non-finite embedding")
    qnorm, dnorm = np.linalg.norm(q, axis=1), np.linalg.norm(d, axis=1)
    if not np.isfinite(qnorm).all() or not np.isfinite(dnorm).all() or (qnorm == 0).any() or (dnorm == 0).any():
        raise ValueError("Invalid embedding norm")
    scores = (q / qnorm[:, None]) @ (d / dnorm[:, None]).T
    ranks, winners = [], []
    for row, targets in zip(scores, relevance):
        if not targets or not set(targets).issubset(document_ids):
            raise ValueError("Missing or unknown relevance target")
        order = np.argsort(-row, kind="stable")
        winners.append(document_ids[int(order[0])])
        ranks.append(next(i + 1 for i, j in enumerate(order) if document_ids[int(j)] in targets))
    return {"top1": sum(rank == 1 for rank in ranks) / len(ranks),
            "mrr": sum(1 / rank for rank in ranks) / len(ranks),
            "ranks": ranks, "top_documents": winners}


def prepare_tokenizer(path):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(path))
    tok.no_padding()
    tok.no_truncation()
    return tok


def encode_inputs(tokenizer, texts, length, pad):
    import numpy as np
    result = []
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=True).ids
        if not ids or len(ids) > length:
            raise ValueError(f"Text needs {len(ids)} tokens; managed context is {length}. Reimport with a longer context.")
        result.append((np.array([ids + [pad] * (length - len(ids))], dtype=np.int32),
                       np.array([[1] * len(ids) + [0] * (length - len(ids))], dtype=np.int32)))
    return result


def source_embedding(source, ids, mask, drop_padding=True):
    """Follow text_source.infer, which feeds the source model unpadded tokens."""
    import torch
    tensor_ids, tensor_mask = torch.from_numpy(ids).long(), torch.from_numpy(mask).long()
    if tensor_ids.ndim != 2 or tensor_ids.shape[0] != 1 or tensor_ids.shape != tensor_mask.shape:
        raise ValueError("Invalid source input dimensions")
    if not ((tensor_mask == 0) | (tensor_mask == 1)).all() or not tensor_mask.any():
        raise ValueError("Invalid source attention mask")
    if drop_padding:
        tensor_ids = tensor_ids[tensor_mask.bool()].unsqueeze(0)
        tensor_mask = torch.ones_like(tensor_ids)
    with torch.no_grad():
        hidden = source(input_ids=tensor_ids, attention_mask=tensor_mask, return_dict=True).last_hidden_state
        if hidden.ndim != 3 or hidden.shape[:2] != tensor_mask.shape:
            raise ValueError("Invalid source hidden-state dimensions")
        if source.config.model_type == "qwen3":
            positions = torch.arange(tensor_mask.shape[1], device=tensor_mask.device)
            index = (tensor_mask.to(torch.int64) * positions).argmax(dim=1)
            features = hidden[torch.arange(hidden.shape[0], device=hidden.device), index]
        else:
            weights = tensor_mask.unsqueeze(-1).to(hidden.dtype)
            features = (hidden * weights).sum(1) / weights.sum(1).clamp(min=1.0)
        return torch.nn.functional.normalize(features, dim=1, eps=1e-6).detach().cpu().numpy()


def check_package_keys(model):
    spec = model.get_spec().description
    inputs = {feature.name for feature in spec.input}
    outputs = {feature.name for feature in spec.output}
    if inputs != {"input_ids", "attention_mask"} or "embedding" not in outputs:
        raise ValueError(f"Unexpected Core ML input/output keys: {inputs}, {outputs}")


def parity(report):
    candidates = [row for name, row in report["results"].items() if name != "source"]
    return bool(candidates) and all(row["top1_agreement_with_source"] == 1.0
                                    and row["min_cosine_to_source"] >= 0.995 for row in candidates)


def run(folder, variants=False, query_prefix="", passage_prefix="", repeat=1, policies=False):
    import numpy as np
    import torch
    import coremltools as ct
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Python"))
    from bridge.text_source import load

    if repeat < 1:
        raise ValueError("repeat must be positive")
    manifest = json.loads((folder / "bridge.json").read_text())
    if (manifest.get("task") != "embedding" or manifest.get("validated") is not True
            or "Model.mlpackage" not in manifest.get("components", [])):
        raise ValueError("A validated managed embedding package is required")
    length, pad = manifest["length"], manifest["padID"]
    if not isinstance(length, int) or isinstance(length, bool) or length <= 0 or not isinstance(pad, int) or pad < 0:
        raise ValueError("Invalid managed context length or padding ID")
    tok = prepare_tokenizer(folder / "tokenizer.json")
    texts = [query_prefix + q for q, _ in QUERIES] + [passage_prefix + d for d in DOCUMENTS.values()]
    inputs = encode_inputs(tok, texts, length, pad)
    torch.set_num_threads(2)
    source = load(folder / "source", "embedding")
    models = {"source": None, "baseline": "Model.mlpackage"}
    if variants:
        for name, package in manifest.get("validatedVariants", {}).items():
            if name in models or not isinstance(package, str):
                raise ValueError("Invalid variant name or package")
            models[name] = package
    units = ("CPU_ONLY", "CPU_AND_GPU", "CPU_AND_NE", "ALL") if policies else ("CPU_ONLY",)
    report = {"corpus": "hand-written diagnostic; not an external benchmark", "queries": len(QUERIES),
              "documents": len(DOCUMENTS), "repeat": repeat, "coreml_policies_requested": units,
              "query_prefix": query_prefix, "passage_prefix": passage_prefix, "results": {}}
    expected_shape = None
    reference_vectors = None
    reference_winners = None
    trials = [("source", None, "CPU_ONLY")]
    trials.extend((name + "/" + unit if policies else name, package, unit)
                  for name, package in models.items() if package for unit in units)
    for name, package, unit in trials:
        if package is not None:
            path = (folder / package).resolve(strict=True)
            if not path.is_relative_to(folder.resolve()) or path.suffix != ".mlpackage":
                raise ValueError("Invalid variant package path")
            model = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit[unit])
            check_package_keys(model)
        vectors, times = [], []
        for ids, mask in inputs:
            if package is None:
                unpadded = source_embedding(source, ids, mask)
                padded = source_embedding(source, ids, mask, drop_padding=False)
                if (unpadded.shape != padded.shape or not np.isfinite(unpadded).all()
                        or not np.isfinite(padded).all()
                        or not np.allclose(unpadded, padded, atol=1e-4, rtol=1e-3)):
                    raise ValueError("Source embedding changes when padding is dropped")
            outputs = []
            for _ in range(repeat):
                start = time.perf_counter()
                if package is None:
                    vector = source_embedding(source, ids, mask)
                else:
                    vector = model.predict({"input_ids": ids, "attention_mask": mask})["embedding"]
                times.append((time.perf_counter() - start) * 1000)
                vector = np.asarray(vector)
                if vector.ndim != 2 or vector.shape[0] != 1 or vector.shape[1] == 0 or not np.isfinite(vector).all():
                    raise ValueError(f"{name}: invalid embedding shape or values")
                if expected_shape is None:
                    expected_shape = vector.shape
                if vector.shape != expected_shape:
                    raise ValueError(f"{name}: embedding dimension differs from source")
                outputs.append(vector[0])
            vectors.append(outputs[-1])
        n = len(QUERIES)
        result = metrics(vectors[:n], vectors[n:], list(DOCUMENTS), [targets for _, targets in QUERIES])
        if reference_vectors is None:
            reference_vectors = np.asarray(vectors, dtype=np.float64)
            reference_winners = result["top_documents"]
        else:
            current = np.asarray(vectors, dtype=np.float64)
            ref_norm = np.linalg.norm(reference_vectors, axis=1)
            cur_norm = np.linalg.norm(current, axis=1)
            agreement = np.sum((reference_vectors / ref_norm[:, None]) *
                               (current / cur_norm[:, None]), axis=1)
            result["mean_cosine_to_source"] = float(np.mean(agreement))
            result["min_cosine_to_source"] = float(np.min(agreement))
            result["top1_agreement_with_source"] = sum(
                a == b for a, b in zip(reference_winners, result["top_documents"])) / n
        result["median_inference_ms"] = statistics.median(times)
        result["total_inference_ms"] = sum(times)
        report["results"][name] = result
        if package is None:
            del source
        else:
            del model
    report["parity"] = parity(report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="app-managed import folder")
    parser.add_argument("--variants", action="store_true", help="also run published validated variants")
    parser.add_argument("--query-prefix", default="")
    parser.add_argument("--passage-prefix", default="")
    parser.add_argument("--repeat", type=int, default=1, help="timed calls per text, including first call")
    parser.add_argument("--policies", action="store_true", help="request all four Core ML compute policies")
    parser.add_argument("--require-parity", action="store_true", help="fail on changed winners or any cosine below 0.995")
    args = parser.parse_args()
    report = run(args.folder.resolve(strict=True), args.variants, args.query_prefix,
                 args.passage_prefix, args.repeat, args.policies)
    print(json.dumps(report, indent=2))
    if args.require_parity and not report["parity"]:
        sys.exit(1)
