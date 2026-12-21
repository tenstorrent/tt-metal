# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""DBCache (cache-dit) on the MiniMax-H3 blocks, run by ``utils.dbcache_runner.DBCache``: the first Fn blocks always
run, and when their residual barely moved since the last computed step the remaining blocks are replaced by their
cached residual."""

from __future__ import annotations

import torch

from ...utils.dbcache import DBCacheConfig
from .vsa_geometry import MiniMaxH3VSAGeometry

# The shipped "balanced" Cache-DiT preset of the MiniMax-H3 serving report (warmup 4, RDT 0.12, max 2
# consecutive skips, TaylorSeer order 1). F1B0 is ours: the report does not state Fn/Bn.
DEFAULT_DBCACHE = DBCacheConfig(
    Fn_compute_blocks=1,
    Bn_compute_blocks=0,
    residual_diff_threshold=0.12,
    max_warmup_steps=4,
    warmup_interval=1,
    max_cached_steps=-1,
    max_continuous_cached_steps=2,
    taylorseer_order=1,
)


class MiniMaxH3CachedRequest:
    """One request's transformer as a ``CachedTransformer``; the step's inputs are the prologue's arguments."""

    def __init__(self, transformer, **request_inputs) -> None:
        self._transformer = transformer
        self._request_inputs = request_inputs
        self.num_blocks = transformer.num_blocks
        self.run_blocks = transformer.run_blocks
        self.epilogue = transformer.epilogue

    def prologue(self, **step_inputs):
        return self._transformer.prologue(**self._request_inputs, **step_inputs)


def real_rows(padded_len: int, logical_n: int, vsa_geometry: MiniMaxH3VSAGeometry | None) -> torch.Tensor:
    """``[padded_len]``, 1 on the packed rows of real tokens and 0 on pad rows, in device row order.

    Without VSA the pad rows trail the ``logical_n`` real ones. Under VSA they are interior: each shard's pad slots
    and the tail of each ragged tile.
    """
    if vsa_geometry is not None:
        return (vsa_geometry.gather_index >= 0).to(torch.float32)
    mask = torch.zeros(padded_len)
    mask[:logical_n] = 1.0
    return mask
