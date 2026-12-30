"""Resolve additional text model implementations from the installed Transformers package."""

import re


def is_qwen_embedding(family, repository):
    """Recognize the named Qwen3 embedding family without changing generic LMs."""
    return (family == "qwen3" and isinstance(repository, str)
            and re.fullmatch(r"Qwen3-Embedding-[A-Za-z0-9][A-Za-z0-9._-]*",
                             repository.rsplit("/", 1)[-1]) is not None)


def implementation(family, task):
    try:
        from transformers.models.auto import modeling_auto as auto
    except ImportError as exc:
        raise ValueError(f"Checking {family} requires the full converter. Run scripts/setup.sh.") from exc
    mapping = {
        "classification": auto.MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING_NAMES,
        "generation": auto.MODEL_FOR_CAUSAL_LM_MAPPING_NAMES,
        "embedding": auto.MODEL_MAPPING_NAMES,
    }[task]
    name = mapping.get(family)
    if not name:
        raise ValueError(f"Installed Transformers has no built-in {task} implementation for {family}.")
    return name if isinstance(name, tuple) else (name,)
