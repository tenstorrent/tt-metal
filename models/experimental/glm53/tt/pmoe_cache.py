# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host side of the persistent TP16 MoE server's routed-expert cache (``tt/decode/persistent_moe.py``).

One file per expert and part, a bfloat4_b host mesh tensor of the server's 16 chips in the op's banked layout
(``bank_gate_up`` / ``bank_down`` of ``tp_expert``'s per-chip slices), named ``L{i}.experts.{e}.gate_up_pmoe16b`` /
``.down_pmoe16b`` for the ``8 x 2`` column-layout MoE mesh (``{...}_pmoe16b_4x4`` for the ``4 x 4`` one).

The files are made from the TP8 stage cache (``tt/fused_expert_cache.py``), not the checkpoint: TP16 chip ``p``'s
gate/up is the first or second half (``p % 2``) of TP8 chip ``p // 2``'s tile-interleaved ``[D, 2 I / 8]`` columns,
its down the same half of that chip's ``[I / 8, D]`` rows. Every move is of whole tiles, and a tile's bfloat4_b
exponents are its own, so re-packing the unpacked values gives back the same tiles.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import torch

from models.experimental.glm53.tt import fused_expert_cache as fec

TP = 16


def pmoe_paths(cache_dir: Path, prefix: str, e: int, mesh_shape: tuple[int, int]) -> tuple[str, str]:
    tag = "" if tuple(mesh_shape) == (8, 2) else f"_{mesh_shape[0]}x{mesh_shape[1]}"
    stem = f"{Path(cache_dir)}/{prefix}.experts.{e}"
    return (
        f"{stem}.gate_up_pmoe16b{tag}{fec.DTYPE_SUFFIX}",
        f"{stem}.down_pmoe16b{tag}{fec.DTYPE_SUFFIX}",
    )


def _host_shards(path: str) -> list[torch.Tensor]:
    import ttnn

    t = ttnn.load_tensor(path)
    return [ttnn.to_torch(s).float().reshape(s.shape[-2], s.shape[-1]) for s in ttnn.get_device_tensors(t)]


def server_shards_from_tp8(gu_path: str, dn_path: str) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """TP8 cache files of one expert -> the server's 16 per-chip banked ``(gate_up [D, 2 s], down [s, D])``."""
    from models.experimental.glm53.tt.decode.persistent_moe import bank_down, bank_gate_up

    gu8, dn8 = _host_shards(gu_path), _host_shards(dn_path)
    assert len(gu8) == 8 and len(dn8) == 8, f"{gu_path}: expected 8 TP8 shards"
    gu, dn = [], []
    for p in range(TP):
        g, d = gu8[p // 2], dn8[p // 2]
        w, h = g.shape[1] // 2, d.shape[0] // 2
        gu.append(bank_gate_up(g[:, (p % 2) * w : (p % 2 + 1) * w].contiguous()))
        dn.append(bank_down(d[(p % 2) * h : (p % 2 + 1) * h].contiguous()))
    return gu, dn


def write_expert(cache_dir: Path, prefix: str, e: int, mesh_shape, scratch: Optional[str] = None) -> None:
    gu, dn = server_shards_from_tp8(*fec.fe_paths(cache_dir, prefix, e, 8))
    out = pmoe_paths(cache_dir, prefix, e, mesh_shape)
    fec.dump_atomic(fec.host_mesh_tensor(gu, mesh_shape), out[0], scratch)
    fec.dump_atomic(fec.host_mesh_tensor(dn, mesh_shape), out[1], scratch)


def layer_cached(cache_dir: Path, layer: int, E: int, mesh_shape) -> bool:
    return all(os.path.isfile(f) for e in range(E) for f in pmoe_paths(cache_dir, f"L{layer}", e, mesh_shape))
