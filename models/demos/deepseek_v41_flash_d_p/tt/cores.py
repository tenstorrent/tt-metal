# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Agent rule 18 (OWNER 2026-12-01, replaces every earlier wording; FIX.15, P1.4, P1.6d): on a Galaxy AT MOST
MAX_WORKER_CORES (110, 11 x 10) Tensix cores of a chip run MATMUL compute at the same time. Nothing else is capped: a
fused op's non-matmul roles may use the full 12 x 10 grid.

The Galaxy chassis' power supply trips on a matmul's current step (di/dt), so on a Galaxy:
- matmul programs stay within MAX_WORKER_CORES: the matmul program configs (tt/mm_configs.py: ``worker_grid``,
  11 x 10) and grouped_matmul (``max_grid``);
- a fused op caps ONLY the cores that run its matmul phases. Where every core of the op runs a matmul phase (sparse_sdpa,
  rms_norm's combine, mhc_pre's projection, mhc_post with stats, the RoPE fork: llama's x @ trans_mat on every
  core), the op runs on ``max_grid`` / ``mm_cores``; where the roles sit on different cores (ring_indexer_score_dsa:
  the score cores vs its all-gather workers) only the matmul cores are held to max_grid (CORE_CAPS=matmul:
  indexer.score_config's ccl_beyond_grid puts the workers in the 12th column). The MoE block (ttnn.bringup.moe_block)
  has no cap of its own since P1.7: main's plans keep its matmul cores within 110 (routed experts 48 gate/up + 32 down,
  the head's shared expert <= 11 x 10 engines) and place its other roles on the whole grid;
- everything else runs on the full grid: the stock non-matmul ops at NONMM_MAX_CORES (``sub_cores``, the full grid by
  default), the data-movement forks and the model's own data-movement ops at ``dm_grid`` (None: the op's whole grid;
  DM_GRID=capped: max_grid, the grids before P1.4), the non-matmul mHC forks at ``nonmm_grid`` (CORE_CAPS=op: max_grid,
  the grids before P1.6d). The index top-k (no matmul) stays on mm_cores: its tie order depends on its core count at
  L20's candidate pool, and one grid inside and outside gather-hide regions keeps it one program (DS41-427).
Inside a gather-engine region (tt/single_gather.py, GS.1; ``nonmm_on_mm_grid``) every op answers the region's compute
sub-device (the matmul grid) instead: an op that spans both sub-devices fails there (DS41-382). The three cap-only forks
(nlp_concat_heads, slice_write, nlp_create_q_heads_split) are retired: ``slice_write`` / ``concat_heads`` /
``q_heads_split`` here call the stock ops. Off a Galaxy (or MAX_WORKER_CORES=0) ``max_grid`` / ``sub_cores`` /
``dm_grid`` are None: every call is the one it was.

``init_caps(mesh)`` (model / module construction, tt/common.compute_config) records the mesh, so ``sub_cores()`` with no
argument answers for it; with a tensor or a mesh it answers for that device."""

from __future__ import annotations

import ttnn

from .settings import settings

_GALAXY = None


def is_galaxy() -> bool:
    """Whether the chips sit in a Galaxy chassis (agent rule 18). Read once per process from the cluster type."""
    global _GALAXY
    if _GALAXY is None:
        try:
            ct = ttnn.cluster.get_cluster_type()
            C = ttnn.cluster.ClusterType
            _GALAXY = ct in tuple(getattr(C, n) for n in ("GALAXY", "TG", "BLACKHOLE_GALAXY") if hasattr(C, n))
        except Exception:  # a box with no cluster type (e.g. 8 x P150) is not a Galaxy
            _GALAXY = False
    return _GALAXY


def max_worker_cores(mesh) -> int:
    """Setting MAX_WORKER_CORES (FIX.15, agent rule 18): the most Tensix cores of a chip that may run matmul compute
    at the same time (an op's other roles are not capped). The setting on a Galaxy, the full compute grid elsewhere (or
    with MAX_WORKER_CORES=0)."""
    g = mesh.compute_with_storage_grid_size()
    full = g.x * g.y
    cap = int(settings.get("MAX_WORKER_CORES"))
    return min(cap, full) if cap > 0 and is_galaxy() else full


def _grid_under(mesh, cap: int) -> ttnn.CoreCoord:
    """The compute grid cut to ``cap`` cores: the full grid's rows, as many columns as fit (12 x 10 -> 11 x 10 under
    110). A rectangle starting at (0, 0)."""
    g = mesh.compute_with_storage_grid_size()
    if g.x * g.y <= cap:
        return ttnn.CoreCoord(g.x, g.y)
    if cap >= g.y:
        return ttnn.CoreCoord(cap // g.y, g.y)
    return ttnn.CoreCoord(cap, 1)


def _crs(w: ttnn.CoreCoord) -> ttnn.CoreRangeSet:
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(w.x - 1, w.y - 1))})


def worker_grid(mesh) -> ttnn.CoreCoord:
    """The compute grid a MATMUL may use under max_worker_cores (11 x 10 under 110 on the Galaxy's 12 x 10): a
    program config's compute_with_storage_grid_size."""
    return _grid_under(mesh, max_worker_cores(mesh))


def nonmm_max_cores(mesh) -> int:
    """Setting NONMM_MAX_CORES (owner 2026-11-18): the most Tensix cores of a chip one stock NON-matmul op may run on
    where the matmul cap applies (0: the full grid). The full grid elsewhere."""
    g = mesh.compute_with_storage_grid_size()
    full = g.x * g.y
    cap = int(settings.get("NONMM_MAX_CORES"))
    return min(cap, full) if cap > 0 and is_galaxy() else full


def worker_cores(mesh) -> ttnn.CoreRangeSet:
    """worker_grid as a CoreRangeSet (an op's sub_core_grids / core_grid option)."""
    return _crs(worker_grid(mesh))


_CAPS = {}  # mesh id -> (max_grid | None, matmul sub_core_grids | None, non-matmul sub_core_grids | None)
_NONE = (None, None, None)


def _caps(dev) -> tuple:
    """(max_grid, mm_cores, sub_cores) of the model's mesh (init_caps: one mesh a process, a dict lookup a call), else of
    ``dev`` (a mesh or a tensor on one; a host tensor or None: no cap)."""
    hit = _CAPS.get(None)
    if hit is not None:
        return hit
    if dev is None:
        return _NONE
    if not hasattr(dev, "compute_with_storage_grid_size"):
        dev = dev.device() if hasattr(dev, "device") else None
        if dev is None:
            return _NONE
    key = dev.id()
    hit = _CAPS.get(key)
    if hit is None:
        g, w = dev.compute_with_storage_grid_size(), worker_grid(dev)
        capped = w.x * w.y < g.x * g.y
        # (non-matmul ops: their own cap, NONMM_MAX_CORES, the full grid by default; still an explicit grid where the
        # matmul cap applies, so every capped code path stays the one it was, only on more cores)
        hit = _CAPS[key] = (w, _crs(w), _crs(_grid_under(dev, nonmm_max_cores(dev)))) if capped else _NONE
    return hit


_REGION = [0]  # depth of nonmm_on_mm_grid blocks (a gather-hide region's compute block)


class nonmm_on_mm_grid:
    """GS.1 (SINGLE_GATHER_ENGINE=on, tt/single_gather.py; the batching branch's PB.3H): ``with nonmm_on_mm_grid():``
    every ``sub_cores()`` answers the matmul grid (MAX_WORKER_CORES: 11 x 10 from (0, 0) on the Galaxy) instead of
    NONMM_MAX_CORES' full grid, and every ``dm_grid()`` answers max_grid instead of the whole grid, so the non-matmul
    ops of a region stay inside its compute sub-device. A no-op where no cap applies."""

    def __enter__(self):
        self.hit = _CAPS.get(None)
        if self.hit is not None and self.hit[0] is not None:
            _CAPS[None] = (self.hit[0], self.hit[1], self.hit[1])
        _REGION[0] += 1
        return self

    def __exit__(self, *exc):
        _REGION[0] -= 1
        if self.hit is not None:
            _CAPS[None] = self.hit
        return False


def in_region() -> bool:
    """Inside a gather-hide region's compute block (nonmm_on_mm_grid) on a capped mesh: only the compute sub-device's
    cores (the matmul grid) may run a program."""
    return _REGION[0] > 0 and _CAPS.get(None, _NONE)[0] is not None


def init_caps(mesh) -> None:
    """Record the mesh the model runs on (sub_cores() / max_grid() with no argument)."""
    _CAPS[None] = _caps(mesh)


def max_grid(dev=None):
    """The ``max_grid`` option of the bring-up forks (FIX.15, MAX_WORKER_CORES) for a mesh or a tensor on it: the
    capped grid, or None where no cap applies (the op's whole grid, the call as before)."""
    return _caps(dev)[0]


def dm_grid(dev=None):
    """The ``max_grid`` of a DATA-MOVEMENT fork or of one of the model's own data-movement ops (P1.4, owner 2026-11-30:
    main's convention, matmuls only are capped): None (the op's whole grid, 12 x 10 on the Galaxy), except inside a
    gather-hide region (``in_region``: the compute sub-device, max_grid). DM_GRID=capped: max_grid everywhere (the
    behaviour before P1.4). None wherever no cap applies."""
    g = _caps(dev)[0]
    if g is None or _REGION[0] > 0 or settings.get("DM_GRID") == "capped":
        return g
    return None


def nonmm_grid(dev=None):
    """The ``max_grid`` of a bring-up fork with NO matmul phase that was capped as a whole before P1.6d (mhc_pre_xing in
    every mode, plain mhc_post): CORE_CAPS=matmul (agent rule 18, owner 2026-12-01): ``dm_grid`` (the whole grid; a
    gather-hide region's compute sub-device inside one); CORE_CAPS=op: max_grid (the grids before P1.6d). These forks
    split independent units (token rows, y column tiles, elements) over their cores: the same bytes on any grid."""
    if settings.get("CORE_CAPS") == "op":
        return max_grid(dev)
    return dm_grid(dev)


def rope_grid(dev=None):
    """The ``max_grid`` of the RoPE fork (ttnn.bringup.rotary_embedding_indexed, plain and chain modes): its compute is
    llama's rotary kernel, ``matmul_tiles(x, trans_mat)`` on every core of the op, so the whole op is a matmul program
    under agent rule 18 (owner 2026-12-01): CORE_CAPS=matmul: max_grid (11 x 10 on a Galaxy); CORE_CAPS=op: dm_grid
    (P1.4's whole grid, 120 matmul cores on a Galaxy). Rows are independent: the same bytes on any grid."""
    if settings.get("CORE_CAPS") == "op":
        return dm_grid(dev)
    return max_grid(dev)


def slice_write(src: ttnn.Tensor, dst: ttnn.Tensor, begins, ends, steps) -> None:
    """ttnn.experimental.slice_write (P1.4: the cap-only fork ttnn.bringup.slice_write retired; the stock op on the
    whole grid). Inside a gather-hide region (no stock grid option): RuntimeError (no caller writes there)."""
    if in_region():
        raise RuntimeError("slice_write inside a gather-hide region: the stock op spans both sub-devices (DS41-382)")
    ttnn.experimental.slice_write(src, dst, begins, ends, steps)


def concat_heads(x: ttnn.Tensor, memory_config=None) -> ttnn.Tensor:
    """ttnn.experimental.nlp_concat_heads(x) [B, H, S, W] -> [B, 1, S, H W] (P1.4: the cap-only fork retired; the stock
    op on the whole grid). Inside a gather-hide region (the stock op takes no grid, DS41-382): the H slices
    concatenated on the region's grid (ttnn.slice / ttnn.concat with sub_core_grids): the same bytes."""
    if not in_region():
        return ttnn.experimental.nlp_concat_heads(x, memory_config=memory_config)
    b, h, s, w = (int(d) for d in x.shape)
    sc = sub_cores(x)
    parts = [
        ttnn.slice(x, [0, k, 0, 0], [b, k + 1, s, w], memory_config=memory_config, sub_core_grids=sc) for k in range(h)
    ]
    out = ttnn.concat(parts, dim=-1, memory_config=memory_config, sub_core_grids=sc) if h > 1 else parts[0]
    if h > 1:
        for t in parts:
            ttnn.deallocate(t)
    return out


def q_heads_split(x: ttnn.Tensor, num_heads: int, split_head_dim: int, memory_config=None):
    """ttnn.experimental.nlp_create_q_heads_split (P1.4: the cap-only fork retired; the stock op on the whole grid),
    -> (nope, rope). Not on the ROPE_CHAINS=on paths. Inside a gather-hide region: RuntimeError (the stock op takes no
    grid, DS41-382; ROPE_CHAINS=on reads the heads in the rope chain instead)."""
    if in_region():
        raise RuntimeError(
            "nlp_create_q_heads_split inside a gather-hide region (ROPE_CHAINS=off with SINGLE_GATHER_ENGINE=on): the "
            "stock op spans both sub-devices (DS41-382); use ROPE_CHAINS=on"
        )
    return ttnn.experimental.nlp_create_q_heads_split(
        x, num_heads=num_heads, split_head_dim=split_head_dim, memory_config=memory_config
    )


def mm_cores(dev=None):
    """The ``sub_core_grids`` of a stock op doing matmul work or of a bring-up fork (FIX.15, MAX_WORKER_CORES): the
    matmul-capped grid's cores (110 on a Galaxy), or None where no cap applies."""
    return _caps(dev)[1]


def sub_cores(dev=None):
    """The ``sub_core_grids`` of a stock NON-matmul op for a mesh or a tensor on it: the NONMM_MAX_CORES grid's cores
    (the full 120 on a Galaxy by default; owner 2026-11-18: only matmuls are held to MAX_WORKER_CORES), or None where
    no cap applies (the op picks its grid, the call as before)."""
    return _caps(dev)[2]


def to_rm(x: ttnn.Tensor, memory_config=None) -> ttnn.Tensor:
    """ttnn.to_layout(x, ROW_MAJOR) under the cap (FIX.15): stock untilize takes sub_core_grids only for a tensor one
    tile row tall (untilize_device_operation.cpp), so a capped mesh untilizes through ttnn.untilize_with_unpadding over
    the whole tensor (no unpadding; its interleaved factories split the rows over sub_core_grids): the same values.
    Without a cap: ttnn.to_layout, the call as before."""
    sc = sub_cores(x)
    if sc is None or x.layout == ttnn.ROW_MAJOR_LAYOUT:
        return ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT, memory_config=memory_config)
    end = [int(d) - 1 for d in x.shape]
    return ttnn.untilize_with_unpadding(x, output_tensor_end=end, memory_config=memory_config, sub_core_grids=sc)


def to_tile(x: ttnn.Tensor, memory_config=None) -> ttnn.Tensor:
    """ttnn.to_layout(x, TILE) under the cap (P.73, DS41-289): to_layout of a ROW_MAJOR x whose last two dims are not
    tile-aligned pads through tilize_with_zero_padding WITHOUT the sub_core_grids it was given (119 cores on the
    Galaxy), so a capped mesh calls tilize_with_val_padding(0.0) on the capped grid itself: the same tiles (zero pad).
    Without a cap, or aligned: ttnn.to_layout, the call as before."""
    sc = sub_cores(x)
    s = [int(d) for d in x.shape]
    if sc is None or x.layout == ttnn.TILE_LAYOUT or (s[-1] % 32 == 0 and s[-2] % 32 == 0):
        return ttnn.to_layout(x, ttnn.TILE_LAYOUT, memory_config=memory_config, sub_core_grids=sc)
    padded = s[:-2] + [-(-s[-2] // 32) * 32, -(-s[-1] // 32) * 32]
    return ttnn.tilize_with_val_padding(x, ttnn.Shape(padded), 0.0, memory_config=memory_config, sub_core_grids=sc)


def sub_cores_tiled(x: ttnn.Tensor):
    """sub_cores(x) for an op that takes sub_core_grids only on TILE inputs (ttnn.typecast: typecast_device_op.cpp
    refuses it for a ROW_MAJOR input); None for a ROW_MAJOR x."""
    return sub_cores(x) if x.layout == ttnn.TILE_LAYOUT else None


def maximum(a: ttnn.Tensor, b: ttnn.Tensor, memory_config=None) -> ttnn.Tensor:
    """ttnn.maximum(a, b) under the cap (FIX.15): the stock binding takes no sub_core_grids (binary_nanobind.cpp
    bind_binary_unary_max_operation), so a capped mesh selects with ttnn.where(ttnn.ge(a, b), a, b) on the capped
    grid: the same values bit for bit (a select, no arithmetic). Without a cap: ttnn.maximum, the call as before."""
    sc = sub_cores(a)
    if sc is None:
        return ttnn.maximum(a, b, memory_config=memory_config)
    ge = ttnn.ge(a, b, memory_config=memory_config, sub_core_grids=sc)
    out = ttnn.where(ge, a, b, memory_config=memory_config, sub_core_grids=sc)
    ttnn.deallocate(ge)
    return out


def from_torch(t, *args, device=None, memory_config=None, **kwargs) -> ttnn.Tensor:
    """ttnn.from_torch under the cap (FIX.15): with a device, ttnn builds the tensor there and converts it with device
    ops on the whole grid (py_to_tt_tensor.cpp can_construct_on_device: tilize, typecast, untilize; 120 cores on the
    Galaxy). A capped mesh builds it on the host (the same conversion, host code) and copies it to the device: no device
    program. Without a cap (or no device): ttnn.from_torch, the call as before."""
    if device is None or max_grid(device) is None:
        return ttnn.from_torch(t, *args, device=device, memory_config=memory_config, **kwargs)
    host = ttnn.from_torch(t, *args, **kwargs)
    return ttnn.to_device(host, device, memory_config=memory_config)


def typecast(x: ttnn.Tensor, dtype, memory_config=None) -> ttnn.Tensor:
    """ttnn.typecast(x, dtype) under the cap (FIX.15): a TILE x on the capped grid; a ROW_MAJOR x, which the stock op
    refuses to place on a sub grid (typecast_device_op.cpp), as tilize -> typecast -> untilize, each on the capped
    grid (the same conversion on the same values; the indexer's [Sq, blocks] fp32 block maxes). Without a cap: the
    call as before."""
    sc = sub_cores(x)
    if sc is None or x.layout == ttnn.TILE_LAYOUT:
        return ttnn.typecast(x, dtype, memory_config=memory_config, sub_core_grids=sc)
    xt = ttnn.to_layout(x, ttnn.TILE_LAYOUT, memory_config=memory_config, sub_core_grids=sc)
    yt = ttnn.typecast(xt, dtype, memory_config=memory_config, sub_core_grids=sc)
    ttnn.deallocate(xt)
    y = to_rm(yt, memory_config=memory_config)
    ttnn.deallocate(yt)
    return y
