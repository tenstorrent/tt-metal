# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K5 (CPU part, default OFF): a pruned LM head = the vocab rows of a fixed token set ``S`` instead of all 248,320.

The decode round runs the LM head twice (verify + draft, 285 us each at 135 MB bf8 per chip); a 16K set holds 6.6 % of the rows.  Nothing here touches a device; the device side (pruned
converter shards, the id table in ``resolve``) waits for K1 silicon.

``HeadSet`` = the sorted token ids of ``S``, split into ``devices`` CONTIGUOUS equal chunks: chip c holds ``ids[c * per : (c + 1) * per]``.  Sorted + contiguous keeps the greedy tie-break of the
full head (lowest chip wins an exact bf16 tie, lowest local index inside a chip == lowest global id): the pruned argmax is the full argmax restricted to ``S``, bit for bit
(``resolve_reference`` vs ``masked_argmax``, host tests with ties and a B sweep).  ``per`` = rows per chip comes from the set (the shape of the pruned shard), never from the config's 62,080.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass

import torch

TILE = 32
ENV = "QWEN4_K5_SET"  # path of a saved HeadSet: the MTP DRAFT head runs on that set (default unset: full head); the verify head stays full


@dataclass(frozen=True)
class HeadSet:
    ids: torch.Tensor  # int64, sorted ascending, unique, [0, vocab_size)
    vocab_size: int
    devices: int = 4

    def __post_init__(self):
        ids = self.ids
        if ids.dtype != torch.int64 or ids.ndim != 1 or ids.numel() == 0:
            raise ValueError("HeadSet ids must be a non-empty 1-D int64 tensor")
        if bool((ids[1:] <= ids[:-1]).any()):
            raise ValueError(
                "HeadSet ids must be strictly ascending (sorted + unique): the contiguous split keeps the full head's tie-break"
            )
        if int(ids[0]) < 0 or int(ids[-1]) >= self.vocab_size:
            raise ValueError(f"HeadSet ids must lie in [0, {self.vocab_size})")
        if ids.numel() % (self.devices * TILE):
            raise ValueError(
                f"set size {ids.numel()} must be a multiple of devices x tile = {self.devices * TILE} (whole tiles per chip)"
            )

    @property
    def size(self) -> int:
        return int(self.ids.numel())

    @property
    def per_chip(self) -> int:
        """Rows (vocab columns of the logits) of ONE chip's pruned shard."""
        return self.size // self.devices

    def chip_ids(self, chip: int) -> torch.Tensor:
        return self.ids[chip * self.per_chip : (chip + 1) * self.per_chip]

    def to_global(self, chip: int, local: torch.Tensor) -> torch.Tensor:
        """Token id of local row ``local`` of ``chip`` (the pruned ``resolve`` / slice-mode ``read_tokens`` rebase; the full head adds ``chip * 62080``)."""
        return self.chip_ids(chip)[local.long()]

    def ids_of(self, rows: torch.Tensor) -> torch.Tensor:
        """Token ids of pruned-head rows (the draft row the device resolved: global pruned index = chip * per + local).  A row outside the set is a bug (stale / junk draft row): it raises."""
        r = rows.long()
        if r.numel() and (int(r.min()) < 0 or int(r.max()) >= self.size):
            raise ValueError(f"pruned draft row outside [0, {self.size}): min {int(r.min())} max {int(r.max())}")
        return self.ids[r]

    def contains(self, tokens: torch.Tensor) -> torch.Tensor:
        t = tokens.long()
        pos = torch.searchsorted(self.ids, t).clamp(max=self.size - 1)
        return self.ids[pos] == t

    def row_of(self, tokens: torch.Tensor) -> torch.Tensor:
        """Row of ``tokens`` in the set (global pruned index = chip * per + local), -1 outside."""
        t = tokens.long()
        pos = torch.searchsorted(self.ids, t).clamp(max=self.size - 1)
        return torch.where(self.ids[pos] == t, pos, torch.full_like(pos, -1))

    @property
    def digest(self) -> str:
        """Identity of the set (converter stamp / consumer check): sha256 of the ids, the vocab size and the chip count."""
        h = hashlib.sha256()
        h.update(f"{self.vocab_size}:{self.devices}:".encode())
        h.update(self.ids.numpy().tobytes())
        return h.hexdigest()[:16]

    def save(self, path, meta: dict | None = None) -> None:
        torch.save(
            dict(ids=self.ids, vocab_size=self.vocab_size, devices=self.devices, digest=self.digest, meta=meta or {}),
            path,
        )

    @classmethod
    def load(cls, path) -> "HeadSet":
        d = torch.load(path, map_location="cpu", weights_only=False)
        hs = cls(d["ids"], int(d["vocab_size"]), int(d["devices"]))
        if hs.digest != d["digest"]:
            raise ValueError(f"{path}: digest {hs.digest} != stored {d['digest']} (corrupt or edited set file)")
        return hs

    def lm_head_shard(self, source, chip: int, name: str = "lm_head.weight") -> torch.Tensor:
        """Chip ``chip``'s pruned LM-head shard as the matmul weight ``[hidden, per_chip]`` (bf16): the rows of ``source`` (``Qwen4Checkpoint`` / ``DictSource``) by ``tensor_rows``;
        same layout as ``embedding_head.lm_head_shard`` (column j of the pruned logits = token ``chip_ids(chip)[j]``).
        """
        return source.tensor_rows(name, self.chip_ids(chip)).t().contiguous()


def build_set(counts: torch.Tensor, size: int, vocab_size: int, always=(), devices: int = 4) -> HeadSet:
    """The ``size`` ids of the set: ``always`` (digits, specials, ASCII single characters, EOS ...: the caller's list) first, then by descending corpus count (ties: lower id), then -- the
    corpus has fewer than ``size`` distinct ids -- by ascending id (BPE merges are ordered by frequency: a low id is a better prior than a random one).  ``counts`` [vocab_size] (integer counts or float weights).
    """
    if counts.shape != (vocab_size,):
        raise ValueError(f"counts must be [{vocab_size}], got {tuple(counts.shape)}")
    always = (
        torch.unique(torch.as_tensor(list(always), dtype=torch.int64))
        if len(always)
        else torch.empty(0, dtype=torch.int64)
    )
    if always.numel() > size:
        raise ValueError(f"{always.numel()} always-keep ids exceed the set size {size}")
    taken = torch.zeros(vocab_size, dtype=torch.bool)
    taken[always] = True
    need = size - int(taken.sum())
    ranked = torch.argsort(-counts, stable=True)  # descending count (int or float weights), ties by ascending id
    ranked = ranked[~taken[ranked]]
    seen = ranked[counts[ranked] > 0][:need]
    taken[seen] = True
    need = size - int(taken.sum())
    if need > 0:  # prior: lowest ids not taken yet
        rest = torch.nonzero(~taken).flatten()[:need]
        taken[rest] = True
    return HeadSet(torch.nonzero(taken).flatten().long(), vocab_size, devices)


def coverage(hs: HeadSet, tokens: torch.Tensor) -> float:
    """Fraction of ``tokens`` (any shape) whose id is in the set."""
    return float(hs.contains(tokens.reshape(-1)).float().mean())


def masked_argmax(logits: torch.Tensor, hs: HeadSet) -> torch.Tensor:
    """The pruned head's greedy token as the FULL head would pick it among the set: ``logits`` [rows, vocab] -> argmax over the columns in ``S`` (first max = lowest id)."""
    masked = torch.full_like(logits, float("-inf"))
    masked[:, hs.ids] = logits[:, hs.ids]
    return masked.argmax(dim=-1)


def resolve_reference(pruned_logits: torch.Tensor, hs: HeadSet) -> torch.Tensor:
    """Host model of the pruned decode tail: ``pruned_logits`` [rows, size] (columns in set order = the chips' shards side by side) -> per chip the local argmax (value, first max), then the
    lowest chip among the exact maxima, then ``to_global``: the global token id per row.  ``per`` is taken from the shape of the shard, not from a constant.
    """
    rows, width = pruned_logits.shape
    per = hs.per_chip
    if width != hs.size:
        raise ValueError(f"pruned logits width {width} != set size {hs.size}")
    chips = pruned_logits.reshape(rows, hs.devices, per)
    val, loc = chips.max(dim=-1)  # first max inside a chip
    owner = (val == val.max(dim=-1, keepdim=True).values).long().argmax(dim=-1)  # lowest chip among the ties
    local = loc.gather(1, owner[:, None])[:, 0]
    return hs.ids[owner * per + local]


def env_set(vocab_size: int, devices: int = 4) -> HeadSet | None:
    """The set of ``QWEN4_K5_SET`` (None when unset); the file must match the model's vocabulary and the ring's chip count."""
    path = os.environ.get(ENV)
    if not path:
        return None
    hs = HeadSet.load(path)
    if (hs.vocab_size, hs.devices) != (vocab_size, devices):
        raise ValueError(
            f"{ENV}={path}: set is for vocab {hs.vocab_size} x {hs.devices} chips, the model has {vocab_size} x {devices}"
        )
    return hs
