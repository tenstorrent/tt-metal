# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""The MiniMax-H3 step cache (a First Block Cache on the shared DBCache): a denoising step whose first block
changes the hidden state almost as it did at the last computed step skips blocks 1.. and adds what they added
then, or a TaylorSeer forecast of it.

The decisions are `utils.dbcache.DBCacheContext`'s: the relative mean-L1 change of block 0's residual against the
last computed step's below `threshold` caches the step, the first `warmup` steps always compute, at most
`max_consecutive` steps cache in a row. The device side is `utils.dbcache_runner.DBCache` over the transformer's
`prologue` / `block_range` / `epilogue` (one leading block, no trailing block, a forecaster of order 0 or 1). This
module holds the setting (`StepCacheSetting`: the pipeline's `step_cache` argument, else MINIMAX_H3_STEP_CACHE),
the rows the change is measured on, and one object per `_denoise` call (`H3StepCache`) that the loop calls in
place of the transformer and releases at its end. Without a setting the loop calls the transformer itself.

Where the change is measured:

- bucketed denoise: every row is computed from the rung's zero padding, so a mask of the packed rows (1 on the
  sequence's rows, 0 on the rung's padding) is exact;
- dynamic-length denoise: the ops that take their row count at run time never write the rows past it, so the
  padding rows (the tail of the last SP shard, fewer than one SP alignment) hold whatever the memory held, and a
  mask multiply would carry a NaN from there into the sum. The change is measured on the leading rows every shard
  holds valid, floored to a tile: the last shard's valid rows. The other shards leave that many rows out of the
  measure, under one alignment (256 rows of the 13,000 and more a 4x8's shard holds for a 15 s clip).

A traced denoise (the decision is a host readback each step), a multi-host mesh (one host's sums) and a VSA
forward (its rows are permuted) are refused.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

import ttnn

from ....utils.dbcache import DBCacheConfig
from ....utils.dbcache_runner import DBCache

if TYPE_CHECKING:
    from .transformer_minimax_h3 import H3Carry, MiniMaxH3Transformer3DModel

STEP_CACHE_ENV = "MINIMAX_H3_STEP_CACHE"
STEP_CACHE_KEYS = ("threshold", "warmup", "max_consecutive", "taylorseer")
TAYLORSEER_ORDERS = (0, 1)


@dataclass(frozen=True)
class StepCacheSetting:
    """One denoise's step-cache knobs.

    `threshold`: the relative mean-L1 change of block 0's residual against the last computed step's below which a
    step is cached. `warmup`: the first steps, always computed. `max_consecutive`: at most this many cached steps in
    a row (None: no cap). `taylorseer`: 0 adds the stored body residual as it is, 1 adds its first-order
    extrapolation over the step index. `source`: where the setting came from (reports).
    """

    threshold: float
    warmup: int = 0
    max_consecutive: int | None = None
    taylorseer: int = 0
    source: str = "kwarg"

    def __post_init__(self) -> None:
        if not (0.0 < self.threshold < math.inf):
            raise ValueError(f"step cache: threshold must be a positive number, got {self.threshold!r}")
        if self.warmup < 0:
            raise ValueError(f"step cache: warmup must be 0 or more steps, got {self.warmup!r}")
        if self.max_consecutive is not None and self.max_consecutive < 1:
            raise ValueError(f"step cache: max_consecutive must be null or 1 or more, got {self.max_consecutive!r}")
        if self.taylorseer not in TAYLORSEER_ORDERS:
            raise ValueError(f"step cache: taylorseer must be one of {TAYLORSEER_ORDERS}, got {self.taylorseer!r}")

    def config(self) -> DBCacheConfig:
        """The shared DBCache's config: one leading block, no trailing block."""
        return DBCacheConfig(
            Fn_compute_blocks=1,
            Bn_compute_blocks=0,
            residual_diff_threshold=self.threshold,
            max_warmup_steps=self.warmup,
            max_continuous_cached_steps=-1 if self.max_consecutive is None else self.max_consecutive,
            taylorseer_order=self.taylorseer,
        )

    def record(self) -> dict:
        return {
            "threshold": self.threshold,
            "warmup": self.warmup,
            "max_consecutive": self.max_consecutive,
            "taylorseer": self.taylorseer,
            "source": self.source,
        }

    def describe(self) -> str:
        cap = "no cap" if self.max_consecutive is None else f"max {self.max_consecutive} in a row"
        return f"threshold {self.threshold:g}, warmup {self.warmup}, {cap}, taylorseer {self.taylorseer}"


def step_cache_setting(value: Mapping | StepCacheSetting | None, *, source: str = "kwarg") -> StepCacheSetting | None:
    """`StepCacheSetting` from the pipeline's `step_cache` argument: None is off, a setting is taken as it is, a dict
    holds `STEP_CACHE_KEYS` with at least `threshold` (0 is off too; the other keys default to no warm-up, no cap,
    order 0)."""
    if value is None:
        return None
    if isinstance(value, StepCacheSetting):
        return value
    if not isinstance(value, Mapping):
        raise ValueError(f"step_cache must be a dict of {STEP_CACHE_KEYS} or null, got {value!r}")
    unknown = set(value) - set(STEP_CACHE_KEYS)
    if unknown:
        raise ValueError(f"step_cache: unknown keys {sorted(unknown)}; the keys are {STEP_CACHE_KEYS}")
    if value.get("threshold") is None:
        raise ValueError("step_cache needs 'threshold' (the relative change below which a step is cached; 0 = off)")
    try:
        threshold = float(value["threshold"])
        warmup = int(value.get("warmup") or 0)
        max_consecutive = value.get("max_consecutive")
        max_consecutive = None if max_consecutive is None else int(max_consecutive)
        taylorseer = int(value.get("taylorseer") or 0)
    except (TypeError, ValueError) as error:
        raise ValueError(f"step_cache: {error}") from None
    if threshold == 0.0:
        return None
    return StepCacheSetting(threshold, warmup, max_consecutive, taylorseer, source)


def step_cache_setting_from_env(environ: Mapping[str, str] | None = None) -> StepCacheSetting | None:
    """MINIMAX_H3_STEP_CACHE=<threshold>: the threshold alone, the other knobs at their first values (no warm-up,
    no cap, order 0). Unset, empty or 0 is off; anything but a number raises."""
    raw = (os.environ if environ is None else environ).get(STEP_CACHE_ENV, "").strip()
    if not raw:
        return None
    try:
        threshold = float(raw)
    except ValueError:
        raise ValueError(f"{STEP_CACHE_ENV}={raw!r}: expected one threshold such as 0.06276, or 0 for off") from None
    if threshold == 0.0:
        return None
    if not (0.0 < threshold < math.inf):
        raise ValueError(f"{STEP_CACHE_ENV}={raw!r}: expected a positive threshold, or 0 for off")
    return StepCacheSetting(threshold=threshold, source="env")


def resolve_step_cache_setting(
    value: Mapping | StepCacheSetting | None, environ: Mapping[str, str] | None = None
) -> StepCacheSetting | None:
    """The `step_cache` argument when given (a threshold of 0 is an explicit off), else the environment variable."""
    if value is not None:
        return step_cache_setting(value)
    return step_cache_setting_from_env(environ)


def measured_rows(sequence_length: int, pad_to: int, sp_factor: int, tile: int = 32) -> int:
    """Dynamic-length denoise: the leading rows per SP shard the change is measured on, the last shard's valid rows
    floored to a tile (see the module docstring). Raises when the last shard holds less than a tile of the
    sequence, as the warm-up's forced lengths do."""
    if pad_to % (sp_factor * tile):
        raise ValueError(f"pad_to={pad_to} must be a multiple of sp_factor * TILE = {sp_factor * tile}")
    local = pad_to // sp_factor
    last = sequence_length - (sp_factor - 1) * local
    rows = min(local, last)
    rows -= rows % tile
    if rows <= 0:
        raise ValueError(
            f"the step cache needs at least {tile} rows of the packed sequence on every SP shard: {sequence_length} "
            f"rows pad to {pad_to} over {sp_factor} shards and the last shard holds {max(0, last)}"
        )
    return rows


def valid_rows_mask(sequence_length: int, pad_to: int) -> torch.Tensor:
    """Bucketed denoise: `[1, 1, pad_to, 1]`, 1 on the sequence's rows and 0 on the rung's padding, to shard on SP."""
    if not 0 < sequence_length <= pad_to:
        raise ValueError(f"sequence_length {sequence_length} must be in (0, pad_to={pad_to}]")
    mask = torch.zeros(1, 1, pad_to, 1)
    mask[:, :, :sequence_length] = 1.0
    return mask


def fix_stage_windows(windows: list) -> tuple[list, Any]:
    """One attention window for a whole stage (the C2S request's `windows_fixed`): every entry becomes the stage's
    middle forward's (index `count // 2`; None, dense, included). Returns the new list and the entry chosen."""
    if not windows:
        return [], None
    chosen = windows[len(windows) // 2]
    return [chosen] * len(windows), chosen


class _CachedTransformer:
    """`MiniMaxH3Transformer3DModel` as `dbcache_runner.CachedTransformer`: `prologue`, `block_range`, `epilogue`."""

    def __init__(self, transformer: MiniMaxH3Transformer3DModel) -> None:
        self._transformer = transformer

    @property
    def num_blocks(self) -> int:
        return self._transformer.num_blocks

    def prologue(self, **inputs: Any) -> tuple[ttnn.Tensor, H3Carry]:
        return self._transformer.prologue(**inputs)

    def run_blocks(
        self, hidden: ttnn.Tensor, carry: H3Carry, /, *, start: int, end: int
    ) -> tuple[ttnn.Tensor, H3Carry]:
        return self._transformer.block_range(hidden, carry, start=start, end=end)

    def epilogue(self, hidden: ttnn.Tensor, carry: H3Carry, /) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        return self._transformer.epilogue(hidden, carry)


class H3StepCache:
    """One `_denoise` call's step cache: built before the loop, `forward` in place of the transformer for every
    step, `release` after the loop. The change is measured under `diff_mask` (bucketed) or on the leading
    `diff_rows` of every shard (dynamic length); give one of them."""

    def __init__(
        self,
        transformer: MiniMaxH3Transformer3DModel,
        setting: StepCacheSetting,
        *,
        mesh_device: ttnn.MeshDevice,
        steps: int,
        path: str,
        diff_mask: ttnn.Tensor | None = None,
        diff_rows: int | None = None,
    ) -> None:
        if (diff_mask is None) == (diff_rows is None):
            raise ValueError("H3StepCache measures the change under a mask or on a row count: give one of them")
        self.setting = setting
        self.steps = int(steps)
        self.path = path
        self._mask = diff_mask
        self._rows = diff_rows
        self._dbcache = DBCache(
            [_CachedTransformer(transformer)], setting.config(), devices=[mesh_device], name="minimax_h3"
        )
        self._released = False

    def forward(self, **inputs: Any) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """One step: what `transformer(**inputs)` returns, blocks 1.. skipped when the cache decides so."""
        if inputs.pop("traced", False):
            raise RuntimeError("the step cache decides each step from a host readback: it runs untraced forwards only")
        self._dbcache.start(0, traced=False, diff_mask=self._mask, diff_rows=self._rows, **inputs)
        return self._dbcache.finish()[0]

    @property
    def cached_steps(self) -> list[int]:
        return self._dbcache.cached_steps

    @property
    def diffs(self) -> dict[int, float]:
        """The relative change of every step it was measured on (not the first, a warm-up or a capped step)."""
        return self._dbcache.diffs

    def release(self) -> None:
        """Free the cache's device buffers and the mask; the counts stay readable."""
        if self._released:
            return
        self._released = True
        self._dbcache.release()
        if self._mask is not None:
            ttnn.deallocate(self._mask)

    def report(self) -> dict:
        cached = self.cached_steps
        diffs = self.diffs
        return {
            **self.setting.record(),
            "path": self.path,
            "measure_rows": self._rows,
            "steps": self.steps,
            "computed": self.steps - len(cached),
            "cached": len(cached),
            "cached_steps": list(cached),
            # One entry per step: the relative change of block 0's residual, None where none was measured.
            "diff_by_step": [None if i not in diffs else float(diffs[i]) for i in range(self.steps)],
        }

    def summary_line(self) -> str:
        report = self.report()
        tested = " ".join(f"{i}:{d:.4f}" for i, d in sorted(self.diffs.items()))
        return (
            f"step cache ({self.setting.describe()}; {self.path} path): reused {report['cached']} of "
            f"{report['steps']} steps {report['cached_steps']}; relative change by step: {tested}"
        )


__all__ = [
    "STEP_CACHE_ENV",
    "STEP_CACHE_KEYS",
    "TAYLORSEER_ORDERS",
    "H3StepCache",
    "StepCacheSetting",
    "fix_stage_windows",
    "measured_rows",
    "resolve_step_cache_setting",
    "step_cache_setting",
    "step_cache_setting_from_env",
    "valid_rows_mask",
]
