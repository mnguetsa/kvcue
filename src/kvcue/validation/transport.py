"""Versioned KV envelope for trusted workers. The checksum detects corruption.

The receiver supplies its own expected identity. Authorization and tensor
shape checks belong to the workers. This envelope provides no authentication.
"""

import json
from dataclasses import dataclass
from hashlib import sha256
from struct import Struct

_MAGIC = b"KVCUEKV\x01"
_HEADER = Struct("!8sQ32s")  # Magic and version, payload bytes, SHA-256 digest.


@dataclass(frozen=True)
class Identity:
    model: str
    revision: str
    dtype: str
    scope: str
    prefix: tuple[int, ...]
    layers: int
    kv_heads: int
    head_dim: int

    def __post_init__(self):
        labels = (self.model, self.revision, self.dtype, self.scope)
        if any(not isinstance(s, str) or not s.strip() for s in labels):
            raise ValueError("missing KV model, revision, dtype or scope")
        if any(type(n) is not int or n <= 0 for n in (self.layers, self.kv_heads, self.head_dim)):
            raise ValueError("invalid KV dimensions")
        if not isinstance(self.prefix, tuple) or not self.prefix:
            raise ValueError("expected a nonempty tuple of prefix tokens")
        if any(type(t) is not int or t < 0 for t in self.prefix):
            raise ValueError("invalid prefix token")


def _digest(identity: Identity, payload: bytes) -> bytes:
    if not isinstance(identity, Identity):
        raise ValueError("missing KV identity")
    # Both workers derive the same bytes locally. Only the digest crosses the wire.
    metadata = json.dumps(vars(identity), sort_keys=True, separators=(",", ":")).encode()
    checksum = sha256(metadata)
    checksum.update(payload)
    return checksum.digest()


def pack(identity: Identity, payload: bytes) -> bytes:
    """Wrap serialized safetensors without including the prompt or raw token IDs."""
    if not isinstance(payload, bytes) or not payload:
        raise ValueError("expected nonempty KV payload bytes")
    return _HEADER.pack(_MAGIC, len(payload), _digest(identity, payload)) + payload


def unpack(identity: Identity, data: bytes) -> bytes:
    """Reject an incompatible or damaged transfer before deserializing tensors."""
    if not isinstance(data, bytes) or len(data) <= _HEADER.size:
        raise ValueError("missing KV header or payload")
    magic, size, expected = _HEADER.unpack_from(data)
    if magic != _MAGIC or size != len(data) - _HEADER.size:
        raise ValueError("invalid KV envelope version or length")
    payload = data[_HEADER.size :]
    if _digest(identity, payload) != expected:
        raise ValueError("incompatible KV identity or damaged payload")
    return payload
