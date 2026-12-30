"""Build a standard, data-only BERT WordPiece tokenizer from a checkpoint."""
import json
from pathlib import Path

_MAX_FILE = 16 * 1024 * 1024
_SPECIAL = {"unk_token": "[UNK]", "sep_token": "[SEP]", "pad_token": "[PAD]",
            "cls_token": "[CLS]", "mask_token": "[MASK]"}
_ALLOWED = set(_SPECIAL) | {"do_lower_case", "do_basic_tokenize", "tokenize_chinese_chars",
    "strip_accents", "model_max_length", "tokenizer_class", "clean_up_tokenization_spaces"}


def required_files(sizes, family, task):
    names = ["vocab.txt", "tokenizer_config.json"]
    if (family not in ("bert", "distilbert") or task not in ("embedding", "classification")
            or not all(n in sizes for n in names) or "added_tokens.json" in sizes):
        raise ValueError("Choose a snapshot with a fast tokenizer (tokenizer.json) or a standard BERT WordPiece vocabulary.")
    if "special_tokens_map.json" in sizes:
        names.append("special_tokens_map.json")
    for name in names:
        if not isinstance(sizes[name], int) or not 0 < sizes[name] <= _MAX_FILE:
            raise ValueError(f"Invalid or unknown file size for {name}.")
    return names


def from_folder(folder, family, vocab_size, pad_id, *, validate_only=False):
    def read(name):
        path = folder / name
        if path.stat().st_size > _MAX_FILE:
            raise ValueError(f"{name} is unexpectedly large.")
        obj = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(obj, dict):
            raise ValueError(f"Expected a JSON object in {name}.")
        return obj

    special = "special_tokens_map.json"
    return build(folder / "vocab.txt", read("tokenizer_config.json"), family, vocab_size,
                 pad_id, read(special) if (folder / special).is_file() else None,
                 validate_only=validate_only)


def build(vocab_path, config, family, vocab_size, pad_id, special=None, *, validate_only=False):
    if family not in ("bert", "distilbert") or not isinstance(config, dict):
        raise ValueError("WordPiece fallback requires a standard BERT or DistilBERT tokenizer.")
    if set(config) - _ALLOWED or config.get("tokenizer_class", "BertTokenizer") not in (
            "BertTokenizer", "BertTokenizerFast", "DistilBertTokenizer", "DistilBertTokenizerFast"):
        raise ValueError("Unsupported WordPiece tokenizer configuration.")
    if type(config.get("do_lower_case")) is not bool:
        raise ValueError("WordPiece tokenizer_config.json must specify do_lower_case.")
    for key in ("do_basic_tokenize", "tokenize_chinese_chars", "clean_up_tokenization_spaces"):
        if key in config and type(config[key]) is not bool:
            raise ValueError(f"Invalid {key} in tokenizer configuration.")
    if config.get("do_basic_tokenize", True) is not True:
        raise ValueError("Disabling basic tokenization is unsupported.")
    if config.get("strip_accents") is not None and type(config["strip_accents"]) is not bool:
        raise ValueError("Invalid strip_accents in tokenizer configuration.")
    if special is not None and (not isinstance(special, dict) or set(special) - set(_SPECIAL)):
        raise ValueError("Unsupported special token configuration.")
    tokens = {}
    for key, default in _SPECIAL.items():
        value = config.get(key, default)
        if value != default or (special is not None and special.get(key, value) != value):
            raise ValueError("Unsupported or conflicting special tokens.")
        tokens[key] = value
    if len(set(tokens.values())) != len(tokens):
        raise ValueError("WordPiece special tokens must be distinct.")
    path = Path(vocab_path)
    if path.stat().st_size > _MAX_FILE:
        raise ValueError("vocab.txt is unexpectedly large.")
    vocab = path.read_text(encoding="utf-8").splitlines()
    if len(vocab) != vocab_size or any(not t or t.strip() != t for t in vocab) or len(set(vocab)) != len(vocab):
        raise ValueError("Invalid WordPiece vocabulary or vocabulary size.")
    ids = {token: i for i, token in enumerate(vocab)}
    if any(value not in ids for value in tokens.values()) or ids[tokens["pad_token"]] != pad_id:
        raise ValueError("Missing special tokens or mismatched padding ID in vocabulary.")
    if validate_only:
        return
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors, decoders, AddedToken
    tok = Tokenizer(models.WordPiece(ids, unk_token=tokens["unk_token"]))
    tok.normalizer = normalizers.BertNormalizer(clean_text=True,
        handle_chinese_chars=config.get("tokenize_chinese_chars", True),
        strip_accents=config.get("strip_accents"), lowercase=config["do_lower_case"])
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.decoder = decoders.WordPiece(prefix="##")
    tok.add_special_tokens([AddedToken(value, special=True, normalized=False) for value in tokens.values()])
    cls, sep = tokens["cls_token"], tokens["sep_token"]
    tok.post_processor = processors.TemplateProcessing(single=f"{cls} $A {sep}",
        pair=f"{cls} $A {sep} $B:1 {sep}:1", special_tokens=[(cls, ids[cls]), (sep, ids[sep])])
    return tok
