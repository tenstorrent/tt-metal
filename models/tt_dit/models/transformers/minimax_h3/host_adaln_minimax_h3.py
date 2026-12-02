# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 adaLN modulation computed on the host (prototype).

Every DiT block's modulation depends only on each slot's noise level: `t`, plus the step endpoint `r` under
HyperFlow's two-time conditioning. `HostAdaLN` computes it on the CPU in fp32 from the checkpoint's time embedder(s)
and per-block `adaln_proj` -- with any LoRA deltas on those weights added in fp32, not rounded into bf16 -- the first
time a level is seen, and keeps it for later requests. `HostModulation` turns a step's slot levels into the six
tables per block that the device blocks gather from (`forward(tables=...)`), uploads them under a key the first
time that step is seen, and keeps them on the device within a byte budget (by default the adaLN weights it
replaces), streaming whatever does not fit. The device DiT is then built without `adaln_proj`
(`host_modulation=True`): 13B params, 6.5 GB per chip at TP=4, never allocated.

The tables match the device split in layout: row `slot * MODALITY_NUM + modality`, the scales carry the `+1` and
(when folded) the norm weight, and each TP device holds its contiguous hidden slice. They differ only in precision:
the projection, `+1` and the fold run in fp32 here and are rounded to bf16 once, where the device rounds after each.
"""

from __future__ import annotations

import json
import math
import os
from collections import Counter, OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import torch
from loguru import logger
from safetensors import safe_open

from .transformer_block_minimax_h3 import _SCALE_MLP, _SCALE_MSA, MODALITY_NUM, NUM_MODULATION_PARAMS

#: One slot's noise level: `(t, r)`; `r == t` without two-time conditioning.
Level = tuple[float, float]
#: A step's modulation key: every slot's level, in slot order.
StepKey = tuple[Level, ...]

_TIME_KEYS = ("linear_1.weight", "linear_1.bias", "linear_2.weight", "linear_2.bias")


def step_key(timesteps: torch.Tensor, endpoints: torch.Tensor | None = None) -> StepKey:
    """The key of a step whose slots sit at `timesteps` (and `endpoints`), as the forward's fp32 inputs hold them."""
    t = timesteps.reshape(-1).to(torch.float32).tolist()
    r = t if endpoints is None else endpoints.reshape(-1).to(torch.float32).tolist()
    return tuple(zip(t, r))


class HostAdaLN:
    """fp32 host copies of the time embedder(s) and every block's adaLN projection, and a cache of each level's
    per-block modulation rows.

    `time_embedder` / `endpoint_embedder`: `linear_{1,2}.{weight,bias}` state dicts (`endpoint_embedder` and `gate`
    only for two-time conditioning: `temb = emb_t + gate * (emb_r - emb_t)`). `blocks`: per block, `weight` / `bias`
    of `adaln_proj` and, with `fold_norm_weight`, `norm1` / `norm2` weights. Weights may be bf16 (upcast a block at a
    time) or fp32 (an adapter-merged weight).
    """

    def __init__(
        self,
        *,
        time_embedder: Mapping[str, torch.Tensor] | None,
        blocks: Sequence[Mapping[str, torch.Tensor | None]],
        endpoint_embedder: Mapping[str, torch.Tensor] | None = None,
        gate: float | None = None,
        fold_norm_weight: bool = True,
        freq_dim: int = 256,
        max_period: int = 10000,
        max_cached_levels: int = 512,
    ) -> None:
        if (endpoint_embedder is None) != (gate is None):
            raise ValueError("two-time conditioning needs both endpoint_embedder and gate")
        half = freq_dim // 2
        self.freq_factor = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32) / half)
        # None: only `tables_from_temb` is usable (no noise level -> temb).
        self.time_embedder = None if time_embedder is None else {k: time_embedder[k].float() for k in _TIME_KEYS}
        self.endpoint_embedder = None if endpoint_embedder is None else {k: endpoint_embedder[k].float() for k in _TIME_KEYS}
        self.gate = gate
        self.fold_norm_weight = fold_norm_weight
        self.blocks = [dict(block) for block in blocks]
        self.num_layers = len(self.blocks)
        self.hidden_size = self.blocks[0]["weight"].shape[0] // (NUM_MODULATION_PARAMS * MODALITY_NUM)
        self.max_cached_levels = max_cached_levels
        # level -> [num_layers, MODALITY_NUM, NUM_MODULATION_PARAMS, hidden] bf16 (scales already +1 and folded)
        self._levels: OrderedDict[Level, torch.Tensor] = OrderedDict()

    @classmethod
    def from_checkpoint(
        cls,
        transformer_dir: str | Path,
        *,
        num_layers: int,
        fold_norm_weight: bool = True,
        deltas: Mapping[str, torch.Tensor] | None = None,
        time_embedder: Mapping[str, torch.Tensor] | None = None,
        endpoint_embedder: Mapping[str, torch.Tensor] | None = None,
        gate: float | None = None,
        **kwargs,
    ) -> HostAdaLN:
        """Read the adaLN weights (and, unless given, the time embedder) from a checkpoint folder.

        `deltas`: fp32 LoRA deltas keyed by checkpoint name (`transformer_blocks.{i}.adaln_proj.linear.weight`,
        `time_embedder.linear_1.weight`, ...), added to the base weight in fp32; any other key is refused, so a
        caller filters the adapter to these weights. `time_embedder` / `endpoint_embedder` / `gate`: already-fused
        time-embedder states and the two-time gate (HyperFlow), which replace the checkpoint's time embedder.
        """
        keys = [] if time_embedder is not None else [f"time_embedder.{k}" for k in _TIME_KEYS]
        for i in range(num_layers):
            keys += [f"transformer_blocks.{i}.adaln_proj.linear.weight", f"transformer_blocks.{i}.adaln_proj.linear.bias"]
            if fold_norm_weight:
                keys += [f"transformer_blocks.{i}.norm1.weight", f"transformer_blocks.{i}.norm2.weight"]
        tensors = _read_keys(Path(transformer_dir), keys)
        for key, delta in (deltas or {}).items():
            if key not in tensors:
                raise KeyError(f"host adaLN: adapter delta {key} is not an adaLN or time-embedder weight read here")
            if tensors[key].shape != delta.shape:
                raise ValueError(f"host adaLN: delta {key} {tuple(delta.shape)} != {tuple(tensors[key].shape)}")
            tensors[key] = tensors[key].float() + delta.float()  # fp32: an adapter delta is often < half a bf16 ulp
        if time_embedder is None:
            time_embedder = {k: tensors.pop(f"time_embedder.{k}") for k in _TIME_KEYS}
        blocks = []
        for i in range(num_layers):
            prefix = f"transformer_blocks.{i}"
            weight = tensors.pop(f"{prefix}.adaln_proj.linear.weight")
            blocks.append(
                {
                    "weight": weight if weight.dtype == torch.float32 else weight.to(torch.bfloat16),
                    "bias": tensors.pop(f"{prefix}.adaln_proj.linear.bias").float(),
                    "norm1": tensors.pop(f"{prefix}.norm1.weight").float() if fold_norm_weight else None,
                    "norm2": tensors.pop(f"{prefix}.norm2.weight").float() if fold_norm_weight else None,
                }
            )
        return cls(
            time_embedder=time_embedder,
            blocks=blocks,
            endpoint_embedder=endpoint_embedder,
            gate=gate,
            fold_norm_weight=fold_norm_weight,
            **kwargs,
        )

    @property
    def has_weights(self) -> bool:
        return bool(self.blocks)

    def release_weights(self) -> None:
        """Free the host weights (~26 GB); only levels already computed stay available."""
        self.blocks = []

    def _embed(self, state: Mapping[str, torch.Tensor], t: torch.Tensor) -> torch.Tensor:
        emb = t[:, None] * self.freq_factor[None, :]
        x = torch.cat([torch.cos(emb), torch.sin(emb)], dim=-1)  # cos first (flip_sin_to_cos)
        x = torch.nn.functional.linear(x, state["linear_1.weight"], state["linear_1.bias"])
        return torch.nn.functional.linear(torch.nn.functional.silu(x), state["linear_2.weight"], state["linear_2.bias"])

    def temb(self, levels: Sequence[Level]) -> torch.Tensor:
        """[len(levels), time_embed_dim] fp32."""
        if self.time_embedder is None:
            raise RuntimeError("this HostAdaLN has no time embedder; use tables_from_temb")
        t = torch.tensor([lv[0] for lv in levels], dtype=torch.float32)
        temb = self._embed(self.time_embedder, t)
        if self.endpoint_embedder is not None:
            r = torch.tensor([lv[1] for lv in levels], dtype=torch.float32)
            temb = temb + (self._embed(self.endpoint_embedder, r) - temb) * self.gate
        return temb

    def compute(self, levels: Iterable[Level]) -> int:
        """Compute (one pass over the weights) every level not cached yet; returns how many were computed."""
        levels = list(dict.fromkeys(levels))  # may be a generator; read once
        missing = [lv for lv in levels if lv not in self._levels]
        for lv in levels:
            if lv in self._levels:
                self._levels.move_to_end(lv)
        if not missing:
            return 0
        if not self.has_weights:
            raise RuntimeError(f"host adaLN weights were released; levels {missing[:3]} were never computed")
        rows = self._project(self.temb(missing))
        for i, lv in enumerate(missing):
            self._levels[lv] = rows[i].clone()
        while len(self._levels) > self.max_cached_levels:
            self._levels.popitem(last=False)
        return len(missing)

    def _project(self, temb: torch.Tensor) -> torch.Tensor:
        """[n, num_layers, MODALITY_NUM, NUM_MODULATION_PARAMS, hidden] bf16 modulation rows for `temb` ([n,
        time_embed_dim] fp32): every block's adaln_proj in fp32, scales +1 and (folded) times the norm weight, one
        bf16 rounding at the end."""
        # The reference casts silu(temb) to the projection's dtype before the matmul; keep that rounding of the
        # input and do the matmul and the rest in fp32.
        activated = torch.nn.functional.silu(temb.float()).to(torch.bfloat16).float()
        n = activated.shape[0]
        rows = torch.empty(n, self.num_layers, MODALITY_NUM, NUM_MODULATION_PARAMS, self.hidden_size, dtype=torch.bfloat16)
        for b, block in enumerate(self.blocks):
            projected = torch.nn.functional.linear(activated, block["weight"].float(), block["bias"])
            # [n, modality, param, hidden]: the checkpoint's output order (see the block's `_reorder_for_tp`).
            projected = projected.reshape(n, MODALITY_NUM, NUM_MODULATION_PARAMS, self.hidden_size)
            for p, norm in ((_SCALE_MSA, "norm1"), (_SCALE_MLP, "norm2")):
                scale = projected[:, :, p, :] + 1.0
                if self.fold_norm_weight:
                    scale = scale * block[norm][None, None, :]
                projected[:, :, p, :] = scale
            rows[:, b] = projected.to(torch.bfloat16)
        return rows

    @staticmethod
    def _split(stacked: torch.Tensor) -> list[list[torch.Tensor]]:
        """[num_layers, slots, MODALITY_NUM, NUM_MODULATION_PARAMS, hidden] -> per block, six [slots * MODALITY_NUM,
        hidden] tables (row `slot * MODALITY_NUM + modality`)."""
        layers, slots, modalities, params, hidden = stacked.shape
        return [
            [stacked[b, :, :, p, :].reshape(slots * modalities, hidden).contiguous() for p in range(params)]
            for b in range(layers)
        ]

    def tables_from_temb(self, temb: torch.Tensor) -> list[list[torch.Tensor]]:
        """The tables for one step whose slots have `temb` ([slots, time_embed_dim]), bypassing the level cache."""
        return self._split(self._project(temb).transpose(0, 1))

    def tables(self, key: StepKey) -> list[list[torch.Tensor]]:
        """Per block, the six [len(key) * MODALITY_NUM, hidden] bf16 tables of a step whose slots sit at `key`.

        Rows are `slot * MODALITY_NUM + modality`, as `adaln_indices` address them; columns are the canonical hidden
        order, so sharding the last dim over TP gives each device its slice.
        """
        self.compute(key)
        return self._split(torch.stack([self._levels[lv] for lv in key], dim=1))  # [layer, slot, modality, param, h]

class HostModulation:
    """The device side: each step's tables under its `StepKey`, uploaded on first use and kept across requests.

    At most `budget_bytes` per chip stay resident; `prepare` (once a request, with all its step keys) first drops
    resident keys that request does not use, so a fixed schedule settles fully resident when it fits; a step whose
    tables do not fit is uploaded for its forward and freed after it (`release`).
    """

    def __init__(self, adaln: HostAdaLN, transformer, *, budget_bytes: int) -> None:
        self.adaln = adaln
        self.transformer = transformer
        self.budget_bytes = budget_bytes
        block = transformer.transformer_blocks[0]
        self._bytes_per_row = len(transformer.transformer_blocks) * NUM_MODULATION_PARAMS * block.hidden_local * 2
        self._transient: set[StepKey] = set()
        self.stats: Counter = Counter()

    def key_bytes(self, key: StepKey) -> int:
        """Per-chip bytes of a key's tables: TILE rows round up to 32."""
        return -(-len(key) * MODALITY_NUM // 32) * 32 * self._bytes_per_row

    def resident_bytes(self) -> int:
        return sum(self.key_bytes(k) for k in self.transformer.modulation_keys() if k not in self._transient)

    def prepare(self, keys: Sequence[StepKey]) -> None:
        computed = self.adaln.compute(lv for key in keys for lv in key)
        if computed:
            self.stats["levels_computed"] += computed
        needed = set(keys)
        new = sum(self.key_bytes(k) for k in needed if not self.transformer.has_modulation(k))
        for k in list(self.transformer.modulation_keys()):  # oldest first
            if self.resident_bytes() + new <= self.budget_bytes:
                break
            if k not in needed:
                self.transformer.discard_modulation(k)
                self.stats["evicted"] += 1

    def acquire(self, key: StepKey) -> StepKey:
        """Make `key`'s tables available on the device; returns the `modulation_key` to forward with."""
        if self.transformer.has_modulation(key):
            self.stats["hit"] += 1
            return key
        resident = self.resident_bytes() + self.key_bytes(key) <= self.budget_bytes
        self.transformer.set_modulation(key, self.adaln.tables(key))
        if resident:
            self.stats["uploaded"] += 1
        else:
            self._transient.add(key)
            self.stats["streamed"] += 1
        return key

    def release(self, key: StepKey) -> None:
        if key in self._transient:
            self._transient.discard(key)
            self.transformer.discard_modulation(key)


def default_budget_bytes(*, num_layers: int, hidden_size: int, time_embed_dim: int, weight_shards: int) -> int:
    """The per-chip bytes of the bf16 `adaln_proj` weights host modulation replaces (`weight_shards`: TP, times the
    FSDP factor where the DiT is FSDP-sharded), so it never holds more than the device path did.
    MINIMAX_H3_HOST_ADALN_BUDGET_MB overrides it."""
    env = os.environ.get("MINIMAX_H3_HOST_ADALN_BUDGET_MB")
    if env:
        return int(float(env) * 2**20)
    out = NUM_MODULATION_PARAMS * hidden_size * MODALITY_NUM
    return num_layers * out * (time_embed_dim + 1) * 2 // weight_shards


def log_stats(tag: str, modulation: HostModulation) -> None:
    stats = dict(modulation.stats)
    logger.info(
        f"host adaLN {tag}: {stats}, resident {modulation.resident_bytes() / 2**20:.0f} MiB of "
        f"{modulation.budget_bytes / 2**20:.0f} MiB budget, {len(modulation.adaln._levels)} levels cached on host"
    )


def _read_keys(folder: Path, keys: Sequence[str]) -> dict[str, torch.Tensor]:
    """The named tensors from a folder of safetensors shards (via its index when there is one)."""
    index = folder / "diffusion_pytorch_model.safetensors.index.json"
    wanted = set(keys)
    if index.exists():
        weight_map = json.loads(index.read_text())["weight_map"]
        by_file: dict[str, list[str] | None] = {}
        for key in wanted:
            if key not in weight_map:
                raise KeyError(f"{key} not in {index}")
            by_file.setdefault(weight_map[key], []).append(key)
    else:
        by_file = {p.name: None for p in sorted(folder.glob("*.safetensors"))}
    found: dict[str, torch.Tensor] = {}
    for name, names in by_file.items():
        with safe_open(folder / name, framework="pt") as f:
            for key in names if names is not None else [k for k in f.keys() if k in wanted]:
                found[key] = f.get_tensor(key)
    missing = wanted - found.keys()
    if missing:
        raise KeyError(f"missing from {folder}: {sorted(missing)[:4]}{' ...' if len(missing) > 4 else ''}")
    return found
