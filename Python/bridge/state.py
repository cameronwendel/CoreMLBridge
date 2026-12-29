"""Session-owned ``ModelState``: synthetic KV cache + recurrent state.

Implements the Agent-06-owned contract in ``docs/INTERFACES.md`` v0.1::

    ModelState = {kvCache?, recurrentState?, shape/dtype,
                  reset semantics, owner component}

Reset correctness is the point of this module. Every state object is bound
to exactly one owner component and one session. Mutating and reading
operations require the bound session id (and optionally the current fence
token); a mismatched session or a stale fence — e.g. session A's id after
``begin_session`` rebound the state to session B, or a fence captured
before ``reset`` — is rejected without touching the stored tensors. Two
``ModelState`` instances never share storage, and a clone made for a new
session starts empty: session A's KV/recurrent values can never leak into
session B through this API.

This is a *synthetic* state container for reset-correctness testing. The
KV entries and recurrent updates produced by ``append_step``/``prefill``/
``decode_step`` are deterministic fixture arithmetic, not model inference,
and nothing here executes a checkpoint or claims Core ML conversion.
"""

import hashlib
import json
import math

ALLOWED_DTYPES = ("float32", "float16", "bfloat16", "int32")
RESET_SEMANTICS = (
    "reset() clears KV cache and recurrent state and bumps the epoch fence; "
    "begin_session(new_id) does the same and rebinds the session, after "
    "which the previous session id and fence are rejected"
)


class StateError(ValueError):
    """Invalid ``ModelState`` construction or operation."""


class SessionMismatchError(StateError):
    """Operation attempted under a session/fence that does not own the state."""


class PositionError(StateError):
    """KV append at a position that is not the next contiguous position."""


class CapacityError(StateError):
    """KV append beyond the configured maximum positions."""


def _positive_int(value, name):
    if type(value) is not int or value <= 0:
        raise StateError(f"{name} must be a positive int, got {value!r}.")
    return value


def _label(value, name):
    if not isinstance(value, str) or not value.strip():
        raise StateError(f"{name} must be a non-empty string, got {value!r}.")
    return value


def _finite_vector(values, name, expected=None):
    if isinstance(values, (str, bytes)) or not hasattr(values, "__iter__"):
        raise StateError(f"{name} must be a sequence of numbers.")
    out = []
    for item in values:
        if type(item) is bool or not isinstance(item, (int, float)):
            raise StateError(f"{name} entries must be numbers, got {item!r}.")
        number = float(item)
        if not math.isfinite(number):
            raise StateError(f"{name} entries must be finite, got {item!r}.")
        out.append(number)
    result = tuple(out)
    if expected is not None and len(result) != expected:
        raise StateError(f"{name} must have length {expected}, got {len(result)}.")
    return result


def _finite_scalar(value, name):
    if type(value) is bool or not isinstance(value, (int, float)):
        raise StateError(f"{name} must be a number, got {value!r}.")
    number = float(value)
    if not math.isfinite(number):
        raise StateError(f"{name} must be finite, got {value!r}.")
    return number


class ModelState:
    """One component's KV cache + recurrent state for one session.

    Configuration (``num_layers``, ``num_kv_heads``, ``head_dim``,
    ``recurrent_dim``, ``max_positions``, ``dtype``) is fixed at
    construction; the tensors themselves start empty/zero. ``recurrent_dim``
    defaults to ``head_dim`` (hybrid/SSM layers such as Mamba-style blocks
    and Granite 4.0 H recurrent layers carry state even where no attention
    KV exists; a caller may still keep a KV entry per layer for uniformity
    of the synthetic fixture).
    """

    def __init__(self, owner_component, *, num_layers=2, num_kv_heads=2,
                 head_dim=4, recurrent_dim=None, max_positions=128,
                 dtype="float32", session_id="session-0"):
        self._owner = _label(owner_component, "owner_component")
        self._session_id = _label(session_id, "session_id")
        if dtype not in ALLOWED_DTYPES:
            raise StateError(
                f"dtype must be one of {ALLOWED_DTYPES}, got {dtype!r}.")
        self._dtype = dtype
        self._num_layers = _positive_int(num_layers, "num_layers")
        self._num_kv_heads = _positive_int(num_kv_heads, "num_kv_heads")
        self._head_dim = _positive_int(head_dim, "head_dim")
        self._recurrent_dim = (self._head_dim if recurrent_dim is None
                               else _positive_int(recurrent_dim, "recurrent_dim"))
        self._max_positions = _positive_int(max_positions, "max_positions")
        self._epoch = 0
        self._kv = [[] for _ in range(self._num_layers)]
        self._recurrent = [
            tuple(0.0 for _ in range(self._recurrent_dim))
            for _ in range(self._num_layers)
        ]

    # -- identity / configuration -------------------------------------------
    @property
    def owner_component(self):
        return self._owner

    @property
    def session_id(self):
        return self._session_id

    @property
    def epoch(self):
        return self._epoch

    @property
    def fence(self):
        """Current ``(session_id, epoch)`` token; stale fences are rejected."""
        return (self._session_id, self._epoch)

    @property
    def dtype(self):
        return self._dtype

    @property
    def num_layers(self):
        return self._num_layers

    @property
    def num_kv_heads(self):
        return self._num_kv_heads

    @property
    def head_dim(self):
        return self._head_dim

    @property
    def recurrent_dim(self):
        return self._recurrent_dim

    @property
    def max_positions(self):
        return self._max_positions

    @property
    def kv_width(self):
        return self._num_kv_heads * self._head_dim

    @property
    def length(self):
        """Positions appended so far (layer 0; ``prefill`` appends uniformly)."""
        return len(self._kv[0]) if self._kv else 0

    def layer_length(self, layer):
        return len(self._layer(layer))

    @property
    def is_empty(self):
        return (all(not entries for entries in self._kv)
                and all(all(v == 0.0 for v in row) for row in self._recurrent))

    # -- guards ---------------------------------------------------------------
    def _layer(self, layer):
        if type(layer) is not int or not 0 <= layer < self._num_layers:
            raise StateError(
                f"layer must be an int in [0, {self._num_layers}), got {layer!r}.")
        return self._kv[layer]

    def _check(self, session_id, fence=None):
        if session_id != self._session_id:
            raise SessionMismatchError(
                f"state for {self._owner!r} is bound to session "
                f"{self._session_id!r}, not {session_id!r}; cross-session "
                "access would leak state between sessions")
        if fence is not None and tuple(fence) != self.fence:
            raise SessionMismatchError(
                f"stale fence {tuple(fence)!r}; current fence is {self.fence!r} "
                "(state was reset or rebound since the fence was captured)")

    # -- KV cache -------------------------------------------------------------
    def append_kv(self, session_id, layer, position, key, value, *, fence=None):
        """Append one KV entry; ``position`` must be the next free slot."""
        self._check(session_id, fence)
        entries = self._layer(layer)
        if type(position) is not int or position != len(entries):
            raise PositionError(
                f"KV position must be contiguous: layer {layer} next free "
                f"position is {len(entries)}, got {position!r}.")
        if position >= self._max_positions:
            raise CapacityError(
                f"KV capacity {self._max_positions} positions exceeded.")
        entries.append((
            position,
            _finite_vector(key, "key", self.kv_width),
            _finite_vector(value, "value", self.kv_width),
        ))
        return position

    def kv_snapshot(self, session_id, layer, *, fence=None):
        """Immutable copy of one layer's ``(position, key, value)`` entries."""
        self._check(session_id, fence)
        return tuple(entries for entries in self._layer(layer))

    # -- recurrent state --------------------------------------------------------
    def apply_recurrent(self, session_id, layer, delta, *, decay=1.0, fence=None):
        """``state = decay * state + delta`` for one layer; returns new state."""
        self._check(session_id, fence)
        self._layer(layer)  # range check
        delta = _finite_vector(delta, "delta", self._recurrent_dim)
        decay = _finite_scalar(decay, "decay")
        if not 0.0 <= decay <= 1.0:
            raise StateError(f"decay must be in [0, 1], got {decay!r}.")
        current = self._recurrent[layer]
        updated = tuple(decay * old + change
                        for old, change in zip(current, delta))
        self._recurrent[layer] = updated
        return updated

    def recurrent_snapshot(self, session_id, *, fence=None):
        self._check(session_id, fence)
        return tuple(self._recurrent)

    # -- synthetic prefill / decode steps ---------------------------------------
    def append_step(self, session_id, token_value, *, fence=None):
        """One synthetic step: KV entry per layer + recurrent update.

        Deterministic fixture arithmetic only (documented in the module
        docstring): for layer ``L`` and flat KV index ``j``,
        ``key[j] = token + L + j``, ``value[j] = token * (L + 1) - j``,
        recurrent ``new = 0.5 * old + token * (L + 1) + j``.
        """
        self._check(session_id, fence)
        token = _finite_scalar(token_value, "token_value")
        position = self.length
        if any(len(entries) != position for entries in self._kv):
            raise PositionError(
                "layer KV lengths diverge; use append_kv to fill each layer "
                "to the same contiguous length before append_step")
        if position >= self._max_positions:
            raise CapacityError(
                f"state capacity {self._max_positions} positions exceeded.")
        for layer in range(self._num_layers):
            key = tuple(token + layer + j for j in range(self.kv_width))
            value = tuple(token * (layer + 1) - j for j in range(self.kv_width))
            self._kv[layer].append((position, key, value))
            delta = tuple(token * (layer + 1) + j
                          for j in range(self._recurrent_dim))
            current = self._recurrent[layer]
            self._recurrent[layer] = tuple(
                0.5 * old + change for old, change in zip(current, delta))
        return position

    def prefill(self, session_id, token_values, *, fence=None):
        """Append a prompt's steps at positions ``0..n-1``; returns positions."""
        self._check(session_id, fence)
        tokens = [_finite_scalar(v, "token_values entry") for v in token_values]
        if self.length + len(tokens) > self._max_positions:
            raise CapacityError(
                f"prefill of {len(tokens)} tokens exceeds capacity "
                f"{self._max_positions} at length {self.length}.")
        return tuple(self.append_step(session_id, token, fence=fence)
                     for token in tokens)

    def decode_step(self, session_id, token_value, *, fence=None):
        """Append one decode step at the next contiguous position."""
        return self.append_step(session_id, token_value, fence=fence)

    # -- reset / session lifecycle ---------------------------------------------
    def reset(self, session_id=None):
        """Clear KV + recurrent state and bump the epoch; returns new fence.

        When ``session_id`` is given it must be the bound session — resetting
        another session's state through this object is rejected and leaves
        the tensors untouched.
        """
        if session_id is not None and session_id != self._session_id:
            raise SessionMismatchError(
                f"cannot reset session {self._session_id!r} via "
                f"session {session_id!r}")
        self._kv = [[] for _ in range(self._num_layers)]
        self._recurrent = [
            tuple(0.0 for _ in range(self._recurrent_dim))
            for _ in range(self._num_layers)
        ]
        self._epoch += 1
        return self.fence

    def begin_session(self, new_session_id):
        """Reset and rebind to ``new_session_id``; returns the new fence.

        The previous session id (and any fence captured under it) is
        rejected from this point on.
        """
        self._session_id = _label(new_session_id, "new_session_id")
        self.reset()
        return self.fence

    def clone_for_session(self, new_session_id):
        """A new, empty, independent state with this config for another session."""
        return ModelState(
            self._owner,
            num_layers=self._num_layers,
            num_kv_heads=self._num_kv_heads,
            head_dim=self._head_dim,
            recurrent_dim=self._recurrent_dim,
            max_positions=self._max_positions,
            dtype=self._dtype,
            session_id=new_session_id,
        )

    # -- snapshots / digests / contract views -----------------------------------
    def snapshot(self, session_id, *, fence=None):
        """Deep immutable snapshot: ``{"kv": tuple per layer, "recurrent": ...}``."""
        self._check(session_id, fence)
        return {
            "kv": tuple(tuple(entries) for entries in self._kv),
            "recurrent": tuple(self._recurrent),
        }

    def content_digest(self):
        """SHA-256 over config + tensors only (not session/epoch).

        Equal digests mean equal stored state; a freshly reset state has
        the same digest as a newly constructed one with the same config.
        """
        payload = {
            "ownerComponent": self._owner,
            "dtype": self._dtype,
            "numLayers": self._num_layers,
            "numKvHeads": self._num_kv_heads,
            "headDim": self._head_dim,
            "recurrentDim": self._recurrent_dim,
            "maxPositions": self._max_positions,
            "kv": [[[pos, list(key), list(value)] for pos, key, value in entries]
                   for entries in self._kv],
            "recurrent": [list(row) for row in self._recurrent],
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def to_dict(self):
        """``docs/INTERFACES.md`` v0.1 ModelState shape (lengths, not tensors)."""
        return {
            "ownerComponent": self._owner,
            "sessionId": self._session_id,
            "epoch": self._epoch,
            "dtype": self._dtype,
            "kvCache": {
                "numLayers": self._num_layers,
                "numKvHeads": self._num_kv_heads,
                "headDim": self._head_dim,
                "length": self.length,
                "layerLengths": [len(entries) for entries in self._kv],
                "maxPositions": self._max_positions,
                "shape": [{"fixed": 1}, {"dynamic": "seq_len"},
                          {"fixed": self._num_kv_heads}, {"fixed": self._head_dim}],
            },
            "recurrentState": {
                "numLayers": self._num_layers,
                "recurrentDim": self._recurrent_dim,
                "shape": [{"fixed": 1}, {"fixed": self._recurrent_dim}],
            },
            "resetSemantics": RESET_SEMANTICS,
            "isEmpty": self.is_empty,
            "contentDigest": self.content_digest(),
        }

    def to_graph_state_entries(self):
        """Additive proposal for Agent 02's ``ComputationalGraph.state[]``.

        Kinds ``kv_cache``/``recurrent_state`` extend the current
        parameter/buffer kinds; Hermes ratifies before any consumer relies
        on them (see ``docs/agents/AGENT-06.md`` patch spec P-06-A).
        """
        entries = []
        for layer in range(self._num_layers):
            entries.append({
                "name": f"{self._owner}.layers.{layer}.kv_cache",
                "kind": "kv_cache",
                "dtype": self._dtype,
                "shape": [{"fixed": 1}, {"dynamic": "seq_len"},
                          {"fixed": self._num_kv_heads}, {"fixed": self._head_dim}],
                "component": self._owner,
            })
            entries.append({
                "name": f"{self._owner}.layers.{layer}.recurrent_state",
                "kind": "recurrent_state",
                "dtype": self._dtype,
                "shape": [{"fixed": 1}, {"fixed": self._recurrent_dim}],
                "component": self._owner,
            })
        return entries


__all__ = [
    "ALLOWED_DTYPES",
    "RESET_SEMANTICS",
    "CapacityError",
    "ModelState",
    "PositionError",
    "SessionMismatchError",
    "StateError",
]


class DecoderCacheSession:
    """Request-local opaque decoder cache with a contiguous token prefix.

    This owns an actual model cache, not the synthetic arithmetic above. The
    caller must discard the session if a model mutates its cache and fails.
    Encoder memory is supplied separately on every model call.
    """

    def __init__(self, session_id, max_positions):
        if not isinstance(session_id, str) or not session_id:
            raise ValueError("A decoder cache requires a nonempty session id.")
        if type(max_positions) is not int or max_positions <= 0:
            raise ValueError("A decoder cache requires a positive capacity.")
        self.session_id = session_id
        self.max_positions = max_positions
        self._tokens = ()
        self._cache = None
        self._epoch = 0

    @property
    def fence(self):
        return self.session_id, self._epoch

    def input_for(self, session_id, tokens, *, fence):
        self._check(session_id, fence)
        tokens = tuple(tokens)
        if not tokens or len(tokens) > self.max_positions:
            raise CapacityError("Decoder cache input exceeds its context capacity.")
        if tokens[:len(self._tokens)] != self._tokens or len(tokens) <= len(self._tokens):
            raise PositionError("Decoder cache requires a strictly extended token prefix.")
        return tokens[len(self._tokens):], self._cache

    def commit(self, session_id, tokens, cache, *, fence):
        self.input_for(session_id, tokens, fence=fence)
        if cache is None:
            raise StateError("The decoder did not return a cache.")
        self._tokens = tuple(tokens)
        self._cache = cache

    def reset(self, session_id, *, fence):
        self._check(session_id, fence)
        self._tokens = ()
        self._cache = None
        self._epoch += 1
        return self.fence

    def _check(self, session_id, fence):
        if session_id != self.session_id or fence != self.fence:
            raise SessionMismatchError("Decoder cache session or fence does not match.")
