# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host side of the routed experts' ``fused_experts`` layout, shared by ``FusedExperts.from_cache`` and
``tools/fill_expert_cache.py`` so both write the same cache files.

Per expert and chip ``q`` of a ``tp``-chip stage (``s = I / tp``):

* gate_up ``[D, 2 s]``: columns ``q s ..`` of gate.T and up.T, interleaved one 32-column tile at a time
  (``[g_0 | u_0 | g_1 | u_1 ...]``), the order ``FusedExperts`` builds on the device;
* down ``[s, D]``: rows ``q s ..`` of down.T.

The per-chip shards are packed to bfloat4_b on the host and stored as one mesh tensor per expert and part
(``{prefix}.experts.{e}.gate_up_fe.tp{N}d-1`` / ``.down_fe.tp{N}d0``, ``WeightLoader`` naming). Every slice
boundary is a multiple of 32, so each tile packs the same 32 x 32 values as the device path's.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import torch

TILE = 32
DTYPE_SUFFIX = "_dtype_BFLOAT4_B_layout_TILE.tensorbin"


def fe_paths(cache_dir: Optional[Path], prefix: str, e: int, tp: int) -> Optional[tuple[str, str]]:
    """``(gate_up, down)`` cache files of expert ``e`` (``None`` without a cache)."""
    if cache_dir is None:
        return None
    stem = f"{Path(cache_dir)}/{prefix}.experts.{e}"
    return f"{stem}.gate_up_fe.tp{tp}d-1{DTYPE_SUFFIX}", f"{stem}.down_fe.tp{tp}d0{DTYPE_SUFFIX}"


def gate_up_shards(gate_t: torch.Tensor, up_t: torch.Tensor, tp: int) -> list[torch.Tensor]:
    """gate.T, up.T ``[D, I]`` -> each chip's tile-interleaved ``[D, 2 I / tp]``."""
    D, I = gate_t.shape
    s = I // tp
    assert s % TILE == 0, f"intermediate slice {s} is not a multiple of {TILE}"
    out = []
    for q in range(tp):
        g = gate_t[:, q * s : (q + 1) * s].reshape(D, s // TILE, TILE)
        u = up_t[:, q * s : (q + 1) * s].reshape(D, s // TILE, TILE)
        out.append(torch.stack([g, u], dim=2).reshape(D, 2 * s).contiguous())
    return out


def down_shards(down_t: torch.Tensor, tp: int) -> list[torch.Tensor]:
    """down.T ``[I, D]`` -> each chip's ``[I / tp, D]``."""
    s = down_t.shape[0] // tp
    return [down_t[q * s : (q + 1) * s].contiguous() for q in range(tp)]


def host_mesh_tensor(shards: list[torch.Tensor], mesh_shape: tuple[int, int]):
    """Per-chip torch shards -> one bfloat4_b TILE host mesh tensor (chip ``q`` of the stage holds shard ``q``)."""
    import ttnn

    host = [ttnn.from_torch(t, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT) for t in shards]
    return ttnn.from_host_shards(host, ttnn.MeshShape(*mesh_shape))


def dump_atomic(tensor, path: str, scratch: Optional[str] = None) -> None:
    """Write ``tensor`` to ``path`` through a temporary name, so an interrupted write leaves no truncated file."""
    import ttnn

    # the temporary name keeps the .tensorbin suffix: a LOCAL dump refuses any other
    stem = path[: -len(".tensorbin")] if path.endswith(".tensorbin") else path
    tmp = os.path.join(scratch, os.path.basename(path)) if scratch else f"{stem}.tmp{os.getpid()}.tensorbin"
    ttnn.dump_tensor(tmp, tensor, mode=ttnn.DumpTensorMode.LOCAL)  # this host's cache, no other rank involved
    os.replace(tmp, path)
