# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Weight folds that let GLM attention keep its index keys in BFP4, shared with decode through one file.

The file is a safetensors file of ``layers.<layer>.key_<field>`` tensors: an ``IndexerKeyFold`` per layer with an
indexer of its own. A migrated cache is only readable when prefill and decode use the same file, since the folds decide
what the cached values mean.

Raw keys sit far from zero and their dimensions differ in size, so three mantissa bits under a shared exponent lose what
tells two keys apart. With k the key, q a head's query and m the keys' mean, any matrix N gives

    q . k  =  (inv(N).T q) . (N (k - m))  +  q . m

A 1 in the keys' last value and q . m in the queries' carry the last term. They take the place of the key dimension the
others predict best:

    wk, k_norm        columns in the fold's order less the mean; the last dimension is 1
    wq_b              each head's map: inv(N).T, and m in the last row
    key matrix        N, then the spreading matrix, applied to the rotated key on the device
    query matrix      the spreading matrix, applied to the rotated queries on the device

An error of the 1 is an error of q . m, so BFP4 must store it exactly: the cache write clamps the keys to
``FOLDED_KEY_LIMIT`` and rounds them to the nearest BFP4 value, where a pack to BFP4 truncates.
"""

import dataclasses
import hashlib
from pathlib import Path

import torch
from safetensors import safe_open

INDEX_KEY_DIM = 128
# Leading dimensions RoPE rotates.
INDEX_ROPE_DIM = 64
# Values under one shared exponent, and the magnitude bits of each.
BFP4_GROUP = 16
BFP4_MAGNITUDE_BITS = 3
# The largest BFP4 value whose group still holds a 1.
FOLDED_KEY_LIMIT = 7.0
# The weights the fold changes, by weight-cache stem.
INDEXER_KEY_FOLDED = ("wq_b_repl", "wk", "k_norm", "k_norm_bias")
# Float32 rounding of the two maps' product.
_INVERSE_TOLERANCE = 1e-3


@dataclasses.dataclass(frozen=True)
class IndexerKeyFold:
    """``order`` [128]: the key dimension each stored dimension holds, the dropped one last. ``offset`` [128]:
    subtracted from the key, in the checkpoint's order. ``key_matrix`` [128, 128]: applied to the reordered key.
    ``query_map`` [128, 128]: applied to the checkpoint's query before RoPE."""

    order: torch.Tensor
    offset: torch.Tensor
    key_matrix: torch.Tensor
    query_map: torch.Tensor

    def __post_init__(self) -> None:
        """Refuses a fold of another width, with values that are not finite, or that the rotation or the 1 would break."""
        square = (INDEX_KEY_DIM, INDEX_KEY_DIM)
        shapes = {"order": (INDEX_KEY_DIM,), "offset": (INDEX_KEY_DIM,), "key_matrix": square, "query_map": square}
        for name, shape in shapes.items():
            values = getattr(self, name)
            if tuple(values.shape) != shape or not values.isfinite().all():
                raise ValueError(f"index key fold: {name} must be finite {shape}, got {tuple(values.shape)}")
        if self.order.sort().values.tolist() != list(range(INDEX_KEY_DIM)):
            raise ValueError("index key fold: order must be a permutation")
        if self.order[:INDEX_ROPE_DIM].tolist() != list(range(INDEX_ROPE_DIM)) or self.offset[:INDEX_ROPE_DIM].any():
            raise ValueError("index key fold: the rotated dimensions stay in place and keep their mean")
        one = torch.eye(INDEX_KEY_DIM, dtype=self.key_matrix.dtype)[-1]
        if not all(torch.allclose(line, one, atol=1e-6) for line in (self.key_matrix[-1], self.key_matrix[:, -1])):
            raise ValueError("index key fold: the key matrix must leave the last value alone")
        if not torch.equal(self.query_map[-1], self.offset):
            raise ValueError("index key fold: the query map's last row is the keys' offset")
        scales = self.query_map.diagonal()[:INDEX_ROPE_DIM]
        crossed = self.query_map[:-1].clone()
        crossed[INDEX_ROPE_DIM:, INDEX_ROPE_DIM:] = 0
        crossed[:INDEX_ROPE_DIM, :INDEX_ROPE_DIM] -= scales.diag()
        if crossed.any() or not torch.equal(scales[::2], scales[1::2]):
            raise ValueError("index key fold: the query map may only scale a rotated pair, not mix it with the rest")
        stored = (spreading_matrix().T @ self.key_matrix.double())[:-1, :-1]
        kept = self.query_map[:-1, self.order[:-1]].double().T @ stored
        if not torch.allclose(kept, torch.eye(INDEX_KEY_DIM - 1, dtype=torch.float64), atol=_INVERSE_TOLERANCE):
            raise ValueError("index key fold: the query map must undo the key matrix")

    @classmethod
    def load(cls, path: str | Path, layer: int) -> "IndexerKeyFold":
        """``layer``'s fold from the folds file."""
        with safe_open(str(path), "pt") as folds:
            return cls(**{f.name: folds.get_tensor(f"layers.{layer}.key_{f.name}") for f in dataclasses.fields(cls)})

    @classmethod
    def of_layer(cls, config, layer: int) -> "IndexerKeyFold | None":
        """The layer's fold from ``config.index_key_folds``, the folds file; None without one."""
        path = getattr(config, "index_key_folds", None)
        return cls.load(path, layer) if path else None

    def cache_stem(self, name: str) -> str:
        """The weight-cache stem of ``name``: its own when the fold leaves that weight alone."""
        if name not in INDEXER_KEY_FOLDED:
            return name
        fields = (getattr(self, field.name) for field in dataclasses.fields(self))
        digest = hashlib.sha256(b"".join(t.contiguous().numpy().tobytes() for t in fields)).hexdigest()[:16]
        return f"key_fold_{digest}.{name}"

    def fold_weights(self, weights: dict) -> dict:
        """Indexer host ``weights`` (HF layouts, by ``TtIndexer.WEIGHT_NAMES``) for folded keys and queries. A
        key-only layer has no wq_b."""
        wk, norm, bias = (weights[f"indexer.{name}"] for name in ("wk", "k_norm", "k_norm_bias"))
        gamma = norm[self.order].contiguous()
        beta = (bias.float() - self.offset)[self.order]
        gamma[-1] = 0
        beta[-1] = 1
        folded = {
            **weights,
            "indexer.wk": wk[self.order].contiguous(),
            "indexer.k_norm": gamma,
            "indexer.k_norm_bias": beta.to(bias.dtype),
        }
        wq_b = weights.get("indexer.wq_b")
        if wq_b is not None:
            queries = self.query_map @ wq_b.float().unflatten(0, (-1, INDEX_KEY_DIM))
            folded["indexer.wq_b"] = queries.flatten(0, 1).to(wq_b.dtype)
        return folded

    def stored_keys(self, keys: torch.Tensor) -> torch.Tensor:
        """The values the index cache holds for the checkpoint's rotated ``keys`` [..., 128]."""
        folded = (keys.float() - self.offset)[..., self.order]
        folded[..., -1] = 1
        return encoded_keys(folded @ self.key_matrix.T)


def folded_layers(path: str | Path) -> set[int]:
    """The layers a folds file holds a whole index key fold for; refuses a file with a broken one."""
    with safe_open(str(path), "pt") as folds:
        names = set(folds.keys())
    layers = {int(name.split(".")[1]) for name in names}
    fields = [field.name for field in dataclasses.fields(IndexerKeyFold)]
    whole = {layer for layer in layers if all(f"layers.{layer}.key_{field}" in names for field in fields)}
    for layer in whole:
        IndexerKeyFold.load(path, layer)
    return whole


def encoded_keys(keys: torch.Tensor) -> torch.Tensor:
    """The BFP4 values the cache write stores for folded ``keys`` [..., 128]: clamped, then rounded to nearest even at
    three magnitude bits under the largest exponent of each 16 values."""
    limited = keys.to(torch.bfloat16).float().clamp(-FOLDED_KEY_LIMIT, FOLDED_KEY_LIMIT)
    groups = limited.unflatten(-1, (-1, BFP4_GROUP))
    # frexp's exponent is one above the stored one.
    exponent = torch.frexp(groups.abs().amax(-1, keepdim=True)).exponent - 1
    step = torch.exp2((exponent - BFP4_MAGNITUDE_BITS + 1).float())
    largest = 2**BFP4_MAGNITUDE_BITS - 1
    return ((groups / step).round().clamp(-largest, largest) * step).flatten(-2)


def spreading_matrix() -> torch.Tensor:
    """[128, 128], orthonormal: the Walsh-Hadamard transform, reflected so that the last value maps to itself."""
    hadamard = torch.ones(1, 1, dtype=torch.float64)
    while hadamard.shape[0] < INDEX_KEY_DIM:
        hadamard = torch.kron(torch.tensor([[1, 1], [1, -1]], dtype=torch.float64), hadamard)
    hadamard = hadamard / INDEX_KEY_DIM**0.5
    mirror = hadamard[:, -1].clone()
    mirror[-1] -= 1
    return hadamard - 2 * torch.outer(mirror, mirror @ hadamard) / (mirror @ mirror)
