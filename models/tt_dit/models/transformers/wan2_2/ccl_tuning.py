# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""CCL overlap switches and pinned fused-op configs for Wan 2.2 on a Linear-topology mesh (BH 2x2, QB2).

Switches (environment, read when a block is built; "1" on, "0" off):
  WAN_LINEAR_FUSED_AGMM  fuse each TP activation all-gather into its matmul (all_gather_minimal_matmul_async)
                         on Linear topology, as the Ring path does. Default on.
  WAN_LINEAR_FSDP_AGMM   with it, also gather the FSDP weight shard inside the same op (2x2: natural shards,
                         fsdp_skewed=False). Default off.
  WAN_LINEAR_FUSED_MMRS  run ff2 as the fused matmul + reduce-scatter + addcmul (minimal_matmul_strided_reduce_scatter_async,
                         two-device Linear axis: both ring directions to the one peer, one link each). Default on (11x10 grid; set 0 to keep the unfused ff2 + reduce-scatter + addcmul).
                         WAN_MMRS="gx,gy,Mb,Kb,Nb,sh,sw,nbpc|None,chunk,nwpl" pins its config.
Per-layer config pins for the fused op (sweeps): WAN_AGMM_<LAYER>="gx,gy,Mb,Kb,Nb,sh,sw,T,nwpl[,mcast]" with
LAYER in QKV, OUT1, Q2, OUT2, FF1; T is 1 for the transposed grid (M along x, muxes on the last row).
"""

from __future__ import annotations

import os

import ttnn

from ....utils.matmul import AgmmOverride, FusedMMRSConfig

LAYERS = ("QKV", "OUT1", "Q2", "OUT2", "FF1")


def flag(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    return v not in ("0", "false", "False", "off")


def fused_agmm_enabled() -> bool:
    return flag("WAN_LINEAR_FUSED_AGMM", True)


def fsdp_agmm_enabled() -> bool:
    return flag("WAN_LINEAR_FSDP_AGMM", False)


def fused_mmrs_enabled() -> bool:
    return flag("WAN_LINEAR_FUSED_MMRS", True)


_MMRS_DEFAULT = "11,9,6,8,8,2,2,None,1,4"  # MEASURED bh-31 mm2_a: 5.69 vs 7.53 ms unfused (+addcmul)


def mmrs_config(grid: tuple[int, int]) -> FusedMMRSConfig | None:
    """ff2's fused MM+RS config: WAN_MMRS, else the measured default for the 11x10 grid, else None (rules/table)."""
    spec = os.environ.get("WAN_MMRS") or (_MMRS_DEFAULT if tuple(grid) == (11, 10) else "")
    if not spec:
        return None
    v = spec.split(",")
    gx, gy, mb, kb, nb, sh, sw = (int(t) for t in v[:7])
    nbpc = None if v[7] == "None" else int(v[7])
    return FusedMMRSConfig(ttnn.CoreCoord(gx, gy), mb, kb, nb, sh, sw, nbpc, int(v[8]), int(v[9]))


# Measured winners, BH P150 2x2 (11x10 compute grid), Linear, 2 links, 480p (16384 rows per device).
# Keyed by layer, then by activation rows per device. Empty -> get_agmm_config's choice.
# MEASURED bh-31 sw3_a (agmm_sweep.py, 1.0, burst wall, median of 5 interleaved reps, ratio to get_agmm_config's
# choice): OUT1 0.988, Q2 0.971, FF1 0.952-1.004; QKV keeps get_agmm_config's choice (every pin was slower).
_TUNED: dict[str, dict[int, AgmmOverride]] = {}


def _tuned() -> dict[str, dict[int, AgmmOverride]]:
    if not _TUNED:
        rows = 16384  # 480p, per device
        _TUNED["OUT1"] = {rows: _parse("11,9,8,8,9,1,3,1,6")}
        _TUNED["Q2"] = {rows: _parse("11,9,8,8,9,1,3,1,6")}
        _TUNED["OUT2"] = {rows: _parse("11,9,8,8,9,1,3,1,6")}  # same shape as Q2
        _TUNED["FF1"] = {rows: _parse("11,9,8,8,12,1,4,1,6")}
    return _TUNED


def _parse(spec: str) -> AgmmOverride:
    v = [int(t) for t in spec.split(",")]
    gx, gy, mb, kb, nb, sh, sw, tr, nwpl = v[:9]
    mcast = bool(v[9]) if len(v) > 9 else False
    return AgmmOverride((gx, gy), (mb, kb, nb), (sh, sw), bool(tr), nwpl, mcast)


def agmm_overrides(layer: str, grid: tuple[int, int]) -> dict[int, AgmmOverride] | None:
    """Pinned fused-op configs for `layer` on a device with compute grid `grid`, keyed by rows per device."""
    spec = os.environ.get(f"WAN_AGMM_{layer}")
    if spec:
        o = _parse(spec)
        return _AnyRows(o)
    if tuple(grid) != (11, 10):
        return None
    return _tuned().get(layer)


class _AnyRows(dict):
    """An override that applies to every row count (sweeps)."""

    def __init__(self, o: AgmmOverride) -> None:
        super().__init__()
        self._o = o

    def get(self, key, default=None):  # noqa: ARG002
        return self._o
