# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Building blocks shared by the MAGI-2 preview and refiner DiTs.

Layout on the mesh: a sequence (or a CFG pair of sequences) is padded at its end and split into equal row shards over
the sequence-parallel axis; the hidden state is replicated over the tensor-parallel axis, or split along the rows over
it (`MeshLayout.rows_local`) where the preview keeps its mHC residual per device. Column-parallel linears take the full
hidden and give each device its heads (or its slice of the MLP intermediate); row-parallel linears give partial sums
that `MeshLayout.all_reduce` adds over the tensor-parallel axis.

Per-modality weights (MAGI's `num_modality=3` norms and linears) are applied with per-row 0/1 masks (video, audio,
text; padding rows belong to none). A multi-modality linear runs one matmul over the K-concatenated masked inputs
[m_0 x | m_1 x | m_2 x] @ [W_0; W_1; W_2]: each row's sum holds only its own modality's products.
"""

from __future__ import annotations

import math

import torch

import ttnn

from ....layers.module import Module, Parameter, release_device_cache
from ....utils import tensor
from ....utils.matmul import FusedMMRSConfig, register_fused_mmrs_configs
from .eltwise_kernel import mask_kcat, norm_apply, patch_rows, rope_apply, row_sumsq

TILE = 32
# Sequences are padded so each SP device's rows split into whole tiles over 4 TP devices (the row-split residual).
ROW_PAD_TP = 4
# Text rows a DiT sequence reserves for a prompt: the smallest bucket that holds it. Every prompt in a bucket gives the
# same shapes (the same programs and buffers); 512 and 768 keep the production rows of the usual 400-770 token prompts.
TEXT_BUCKETS = (256, 512, 768, 1024, 1536, 2048, 4096, 8192)
# From this many rows per device: the row-split residual, the full-size matmul blockings and the modality-split
# linears; below it the fused low-precision pre-norms.
BIG_ROWS = 4096


_TILE_BYTES = {ttnn.bfloat16: 2048, ttnn.float32: 4096, ttnn.bfloat8_b: 1088}
_NARROW_L1 = 640 << 10  # CB budget per core of a narrow config
_BF = ("DataType.BFLOAT16",) * 3
_F32 = ("DataType.FLOAT32",) * 3
_MM_GRID = ("mm", 12, 10)

# minimal_matmul blockings (M block, K block, N block, subblock h, subblock w) on the 12 x 10 grid per
# (K tiles, N tiles, in dtype, weight dtype, out dtype), for >= BIG_ROWS rows per device. The table is also the
# refiner's (it adds its own shapes).
MM_BIG_CFG: dict[tuple, tuple] = {
    (288, 128, *_BF): (*_MM_GRID, 8, 8, 8, 2, 2),  # dense up_gate, K-concatenated
    (96, 128, *_BF): (*_MM_GRID, 16, 8, 4, 1, 4),  # dense up_gate, video rows
    (288, 1, *_BF): (*_MM_GRID, 8, 8, 1, 1, 1),  # dense linear_g, K-concatenated
    (96, 1, *_BF): (*_MM_GRID, 16, 8, 1, 4, 1),  # linear_g
    (96, 72, *_BF): (*_MM_GRID, 8, 8, 4, 1, 4),  # MoE-layer qkv
    (24, 96, *_BF): (*_MM_GRID, 8, 8, 4, 1, 4),  # attention projection
    (72, 96, *_BF): (*_MM_GRID, 8, 8, 8, 2, 2),  # dense projection, K-concatenated
    (192, 96, *_BF): (*_MM_GRID, 8, 8, 8, 2, 2),  # dense down, K-concatenated
    (96, 24, *_BF): (*_MM_GRID, 16, 8, 4, 1, 4),  # MoE split
    (96, 20, *_BF): (*_MM_GRID, 8, 8, 8, 2, 2),  # shared expert fc1
    (288, 20, *_BF): (*_MM_GRID, 8, 8, 8, 2, 2),  # modality expert fc1, K-concatenated
    (64, 96, *_BF): (*_MM_GRID, 8, 8, 4, 1, 4),  # MoE output, K-concatenated
    (384, 2, *_F32): (*_MM_GRID, 8, 8, 2, 2, 2),  # post-adapter fp32
    (128, 48, *_BF): (*_MM_GRID, 16, 8, 4, 1, 4),  # refiner multi-modality qkv, video rows
    (128, 172, *_BF): (*_MM_GRID, 8, 8, 8, 2, 2),  # refiner multi-modality up_gate, video rows
    (32, 128, *_BF): (*_MM_GRID, 16, 8, 4, 1, 4),  # refiner multi-modality projection, video rows
    (86, 128, *_BF): (*_MM_GRID, 16, 8, 4, 1, 4),  # refiner multi-modality down, video rows
}
# The multi-modality linears' audio / text row-tiles (MagiLinear._modsplit), 512 .. BIG_ROWS rows
MM_TAIL_CFG: dict[tuple, tuple] = {
    (288, 1, *_BF): (*_MM_GRID, 8, 8, 1, 1, 1),  # dense linear_g
    (288, 128, *_BF): (*_MM_GRID, 8, 8, 4, 1, 4),  # dense up_gate
    (288, 20, *_BF): (*_MM_GRID, 8, 4, 8, 2, 2),  # modality expert fc1
}
# The row-split attention projection's full-K matmul (MeshLayout.matmul_sum), per (K tiles, N tiles)
MM_A2A_CFG: dict[tuple, tuple] = {(96, 96): (*_MM_GRID, 16, 8, 4, 1, 4)}
# All-to-all + full-K matmul for row-parallel linears up to this many K tiles per device (the attention projection)
A2A_MAX_K = 24

# The MoE sum's fused matmul + row reduce-scatter (MeshLayout.matmul_reduce_scatter, dim 2) at the full-size t2v
# preview's rows, swept on the 4x8 Blackhole Galaxy (test_mmrs_rows_sweep.py): M blocks of 8 over the rules' 6,
# 1.188 / 1.147 ms against 1.241 / 1.155 ms (bf16 / bf8 weight).
register_fused_mmrs_configs(
    {ttnn.CoreCoord(12, 10): {(14592, 2048, 3072): FusedMMRSConfig(ttnn.CoreCoord(12, 8), 8, 4, 8, 2, 2, None, 1, 5)}}
)


def _bf16_key(k: int, n: int, x, w, out) -> tuple | None:
    """Table key of a matmul; bf8 weights (low precision) take the bf16 entries."""
    if w not in (ttnn.bfloat16, ttnn.bfloat8_b):
        return (k, n, str(x), str(w), str(out))
    return (k, n, str(x), "DataType.BFLOAT16", str(out))


def run_mm_cfg(x: ttnn.Tensor, w: ttnn.Tensor, cfg: tuple, compute, dtype) -> ttnn.Tensor:
    """x @ w by minimal_matmul with a blocking in MM_BIG_CFG's format ("mm", grid x, grid y, M, K, N, sub h, sub w)."""
    _, gx, gy, mb, kb, nb, sh, sw = cfg
    mc = ttnn.MinimalMatmulConfig(M_block_size=mb, K_block_size=kb, N_block_size=nb, subblock_h=sh, subblock_w=sw,
                                  compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy))  # fmt: skip
    return ttnn.experimental.minimal_matmul(input_tensor=x, weight_tensor=w, config=mc, compute_kernel_config=compute,
                                            dtype=dtype)  # fmt: skip


def _table_cfg(x: ttnn.Tensor, w: ttnn.Tensor, dtype, cfg_rows: int | None = None) -> tuple | None:
    """The table blocking for x's shape; `cfg_rows`: pick it as for that many rows (a row chunk of a bigger input takes
    the whole input's blocking: the same K blocking, so the same sums per row)."""
    xs, ws = list(x.padded_shape), list(w.padded_shape)
    rows = cfg_rows or xs[-2]
    if any(d != 1 for d in xs[:-2]) or rows < 512:
        return None
    key = _bf16_key(xs[-1] // TILE, ws[-1] // TILE, x.dtype, w.dtype, dtype)
    if rows < BIG_ROWS:
        return MM_TAIL_CFG.get(key)
    return MM_BIG_CFG.get(key)


def _narrow_config(x: ttnn.Tensor, w: ttnn.Tensor, dtype):
    """Outputs up to 4 tiles wide (the mHC projection, head gate): a 1D config splitting the rows (all batches of x)
    over all cores, in1 multicast, the longest K block (<= 32 tiles) that fits `_NARROW_L1`."""
    xs = list(x.padded_shape)
    k, n = xs[-1] // TILE, list(w.padded_shape)[-1] // TILE
    m = math.prod(xs[:-1]) // TILE
    g = x.device().compute_with_storage_grid_size()
    pm = -(-m // (g.x * g.y))
    t0, t1, t_out = _TILE_BYTES.get(x.dtype), _TILE_BYTES.get(w.dtype), _TILE_BYTES.get(dtype, 4096)
    if t0 is None or t1 is None:
        return None
    kb = next((b for b in range(min(k, 32), 0, -1)
               if k % b == 0 and 2 * b * (pm * t0 + n * t1) + pm * n * (2 * t_out + 4096) <= _NARROW_L1), None)  # fmt: skip
    if kb is None:
        return None
    sw = max(d for d in range(1, min(n, 4) + 1) if n % d == 0)
    sh = max(d for d in range(1, 4 // sw + 1) if pm % d == 0)
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(g.x, g.y), in0_block_w=kb, out_subblock_h=sh,
        out_subblock_w=sw, per_core_M=pm, per_core_N=n, fuse_batch=True, fused_activation=None, mcast_in0=False,
    )  # fmt: skip


def _wide_config(x: ttnn.Tensor, w: ttnn.Tensor, dtype):
    """2D multicast config on the full grid (rows of cores split M, columns split N) with K blocks of up to 8 tiles
    (ttnn's auto config takes K / grid-x tiles, 1-2 for the K 320 / 768 / 960 linears)."""
    xs = list(x.padded_shape)
    if any(d != 1 for d in xs[:-2]):
        return None
    k, n, m = xs[-1] // TILE, list(w.padded_shape)[-1] // TILE, xs[-2] // TILE
    g = x.device().compute_with_storage_grid_size()
    pm, pn = -(-m // g.y), -(-n // g.x)
    # a per-core N that is a multiple of 4 (or 2) allows 1 x 4 (1 x 2) output subblocks: worth up to 25 % idle columns
    pn = next(c for c in (-(-pn // 4) * 4, -(-pn // 2) * 2, pn) if 4 * c <= 5 * pn)
    t0, t1, t_out = _TILE_BYTES.get(x.dtype), _TILE_BYTES.get(w.dtype), _TILE_BYTES.get(dtype, 4096)
    if t0 is None or t1 is None:
        return None
    kb = next((b for b in range(min(k, 8), 0, -1)
               if k % b == 0 and 2 * b * (pm * t0 + pn * t1) + pm * pn * (2 * t_out + 4096) <= 1100 << 10), None)  # fmt: skip
    if kb is None:
        return None
    best = (1, 1)
    for h in range(1, 5):
        for sw in range(1, 5):
            if h * sw <= 4 and pm % h == 0 and pn % sw == 0 and (h == 1 or sw == pn) and h * sw > best[0] * best[1]:
                best = (h, sw)
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(g.x, g.y), in0_block_w=kb, out_subblock_h=best[0],
        out_subblock_w=best[1], per_core_M=pm, per_core_N=pn, transpose_mcast=False, fused_activation=None,
    )  # fmt: skip


def matmul(x: ttnn.Tensor, w: ttnn.Tensor, *, compute, dtype, bias: ttnn.Tensor | None = None,
           cfg_rows: int | None = None) -> ttnn.Tensor:  # fmt: skip
    """x @ w (+ bias): a tabled minimal_matmul blocking, else a narrow / wide multicast config where it fits, else
    ttnn's auto config. The same fidelity and fp32 accumulation either way; only the K blocking differs. `cfg_rows`:
    the table blocking as for that many rows (`_table_cfg`)."""
    flat = bias is None and all(d == 1 for d in list(w.padded_shape)[:-2]) and x.layout == ttnn.TILE_LAYOUT
    if flat:
        cfg = _table_cfg(x, w, dtype, cfg_rows)
        if cfg is not None:
            return run_mm_cfg(x, w, cfg, compute, dtype)
        if not x.memory_config().is_sharded():
            narrow = list(w.padded_shape)[-1] // TILE <= 4
            pc = _narrow_config(x, w, dtype) if narrow else _wide_config(x, w, dtype)
            if pc is not None:
                return ttnn.matmul(x, w, program_config=pc, dtype=dtype, compute_kernel_config=compute)
    if bias is None:
        return ttnn.matmul(x, w, dtype=dtype, compute_kernel_config=compute)
    return ttnn.linear(x, w, bias=bias, dtype=dtype, compute_kernel_config=compute)


def hifi4(device) -> ttnn.DeviceComputeKernelConfig:
    return ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )  # fmt: skip


def linear_compute(device) -> ttnn.DeviceComputeKernelConfig:
    """The bf16 linears' config: HiFi2 with fp32 accumulation."""
    return ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )  # fmt: skip


def norm_compute(device) -> ttnn.DeviceComputeKernelConfig:
    """The fused RMSNorm's config (as tt_dit's DistributedRMSNorm): HiFi4, fp32 dest, no packer L1 accumulation."""
    return ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )  # fmt: skip


def reduce_scatter(ccl, x: ttnn.Tensor, *, dim: int, mesh_axis: int) -> ttnn.Tensor:
    """Sum of x over `mesh_axis`, scattered along `dim` (bf16 partial sums in the ring's device order)."""
    return ttnn.reduce_scatter(x, dim, cluster_axis=mesh_axis, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                               num_links=ccl.num_links, topology=ccl.reduce_scatter_topology)  # fmt: skip


def all_gather(ccl, x: ttnn.Tensor, *, dim: int, mesh_axis: int, use_hyperparams: bool = False) -> ttnn.Tensor:
    return ccl.all_gather(x, dim=dim, mesh_axis=mesh_axis, use_hyperparams=use_hyperparams)


def row_chunk_starts(rows: int, c: int) -> tuple[int, list[int]]:
    """(chunk rows, first rows) of fixed chunks of c rows over `rows` rows: the last one ends at `rows` (it overlaps the
    one before); one chunk of all rows when they are c or fewer."""
    if rows <= c:
        return rows, [0]
    return c, list(range(0, rows - c, c)) + [rows - c]


def concat_chunks(outs: list[ttnn.Tensor], starts: list[int], c: int) -> ttnn.Tensor:
    """The rows of per-chunk outputs [1, 1, c, C] (chunks at `starts`, the last overlapping) as one [1, 1, rows, C];
    frees the parts."""
    parts, done = [], 0
    for start, y in zip(starts, outs):
        if start < done:
            tail = ttnn.slice(y, [0, 0, done - start, 0], [1, 1, c, y.shape[-1]])
            ttnn.deallocate(y)
            y = tail
        parts.append(y)
        done = start + c
    if len(parts) == 1:
        return parts[0]
    out = ttnn.concat(parts, dim=2)
    for t in parts:
        ttnn.deallocate(t)
    return out


class MeshLayout:
    """Mesh axes and collectives for one DiT. `sp` / `tp` are the extents of `sp_axis` / `tp_axis`.
    `rs_rows`: set while a sublayer runs on the row-split residual; `all_reduce` then stops after the reduce-scatter
    along the rows (device t keeps rows t * R / tp ... of the sum, all columns).
    `cfg_rows`: set while a sublayer runs on a row chunk of R rows: its linears take R rows' matmul blockings."""

    def __init__(self, mesh_device: ttnn.MeshDevice, ccl_manager, sp_axis: int, tp_axis: int):
        self.mesh_device, self.ccl_manager, self.sp_axis, self.tp_axis = mesh_device, ccl_manager, sp_axis, tp_axis
        self.rs_rows = False
        self.cfg_rows: int | None = None
        self.ag_chunk_rows = 0  # rows_full_mm's fused all-gather matmul on fixed row chunks of this many rows (0: all)
        self.mmrs_rows = True  # matmul_sum on the row-split residual by the fused matmul + row reduce-scatter
        self.rows_ag = True  # rows_full_ag: an MoE layer's rows from its split linear's all-gather matmul
        self._gathered: dict = {}
        # the fused matmul + reduce-scatter's permanent L1 counter arrays, made while L1 holds nothing else: made at
        # first use they would sit below whatever L1 buffers are live then and cap later ops' circular buffers
        ccl_manager.get_mm_progress_counters_buffer()
        ccl_manager.get_mm_credit_counters_buffer()

    @property
    def sp(self) -> int:
        return tuple(self.mesh_device.shape)[self.sp_axis]

    @property
    def tp(self) -> int:
        return tuple(self.mesh_device.shape)[self.tp_axis]

    def all_reduce(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """Sum of `x` [1, 1, R, C] over the tensor-parallel axis on every device (bf16 collectives); with `rs_rows`
        each device's row chunk of the sum only."""
        if self.tp == 1:
            return x
        x = to_bf16(x)
        if self.rs_rows:
            return reduce_scatter(self.ccl_manager, x, dim=2, mesh_axis=self.tp_axis)
        x = reduce_scatter(self.ccl_manager, x, dim=3, mesh_axis=self.tp_axis)
        return all_gather(self.ccl_manager, x, dim=3, mesh_axis=self.tp_axis, use_hyperparams=True)

    def rows_local(self, s: ttnn.Tensor) -> ttnn.Tensor:
        """[1, 1, R, C] (the same on every TP device) -> [1, 1, R / tp, C]: device t keeps rows t * R / tp ..."""
        return ttnn.mesh_partition(s, 2, cluster_axis=self.tp_axis)

    def rows_full(self, s: ttnn.Tensor) -> ttnn.Tensor:
        """Inverse of `rows_local`: the rows all-gathered over TP in device order."""
        return all_gather(self.ccl_manager, s, dim=2, mesh_axis=self.tp_axis, use_hyperparams=True)

    def tp_all_to_all(self, x: ttnn.Tensor, split_dim: int, cat_dim: int) -> ttnn.Tensor:
        """x split into tp pieces along split_dim (piece j to device j), the received pieces concatenated along
        cat_dim in device order."""
        ccl = self.ccl_manager
        return ttnn.experimental.all_to_all_async_generic(
            x, in_dim=cat_dim, out_dim=split_dim, num_links=ccl.num_links, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            topology=ccl.topology, cluster_axis=self.tp_axis)  # fmt: skip

    def gathered_weight(self, w: ttnn.Tensor, dim: int) -> ttnn.Tensor:
        """A TP-sharded weight's shards in TP order (made once): dim 2 stacks a row-parallel weight's [K_local, N] to
        [tp * K_local, N], dim 3 puts a column-parallel weight's [K, N_local] side by side, [K, tp * N_local]."""
        hit = self._gathered.get((id(w), dim))
        if hit is None or hit[0] is not w:
            k, n = w.shape[-2], w.shape[-1]
            g = ttnn.all_gather(ttnn.reshape(w, [1, 1, k, n]), dim, cluster_axis=self.tp_axis,
                                memory_config=ttnn.DRAM_MEMORY_CONFIG, num_links=self.ccl_manager.num_links,
                                topology=self.ccl_manager.topology)  # fmt: skip
            shape = [self.tp * k, n] if dim == 2 else [k, self.tp * n]
            hit = self._gathered[(id(w), dim)] = (w, ttnn.reshape(g, [*list(w.shape)[:-2], *shape]))
        return hit[1]

    def release_gathered(self, w: ttnn.Tensor) -> None:
        """Frees the gathered copies of weight `w`."""
        for key in [k for k, (src, _) in self._gathered.items() if src is w]:
            ttnn.deallocate(self._gathered.pop(key)[1])

    def rows_full_mm(self, xn: ttnn.Tensor, lin: MagiLinear, small: tuple = ()) -> ttnn.Tensor | None:
        """In place of rows_full(xn) for a sublayer whose only consumers of the gathered rows are `lin` and the narrow
        column-parallel linears `small`: lin(x_full) by an all-to-all rows -> columns and the fused all-gather matmul
        (K gathered under the matmul); each small linear on the local rows against its weight's TP shards side by side,
        then an all-to-all columns -> rows of its narrow output. The results are left in the linears
        (`MagiLinear.forward` returns them when called with the returned tensor, a stand-in for x_full: it holds this
        device's column chunk of the rows). None for multi-modality linears (then rows_full)."""
        lins = (lin, *small)
        if not (self.tp > 1 and all(li.num_modality == 1 and li.bias is None for li in lins)):
            return None
        w = lin.weight.data
        outs = []
        for s in small:
            gl = matmul(xn, self.gathered_weight(s.weight.data, 3), compute=s.compute, dtype=ttnn.bfloat16)
            outs.append(self.tp_all_to_all(gl, 3, 2))  # [1, 1, R, N_local]
            ttnn.deallocate(gl)
        xc = self.tp_all_to_all(xn, 3, 2)  # [1, 1, R, C / tp]
        rows = xc.padded_shape[-2]
        c, starts = row_chunk_starts(rows, self.ag_chunk_rows or rows)
        if len(starts) == 1:
            y = self.ag_matmul(xc, w, lin.compute)
        else:  # fixed row chunks: the gathered K buffers sized by the chunk; the whole input's blocking
            ys = []
            for a in starts:
                part = ttnn.slice(xc, [0, 0, a, 0], [1, 1, a + c, xc.shape[-1]])
                ys.append(self.ag_matmul(part, w, lin.compute, cfg_rows=rows))
                ttnn.deallocate(part)
            y = concat_chunks(ys, starts, c)
        lin._gathered = (xc, y)
        for s, o in zip(small, outs):
            s._gathered = (xc, o)
        return xc

    def rows_full_ag(self, xn: ttnn.Tensor, lin: MagiLinear) -> ttnn.Tensor | None:
        """In place of rows_full(xn) for a sublayer whose first consumer of the gathered rows is `lin` (one modality,
        no bias): an all-to-all rows -> columns and lin's fused all-gather matmul (the gather under the matmul); the
        gathered rows are the matmul's gather buffer, lin's result is left in lin (`MagiLinear.forward` returns it
        when called with the returned rows). The returned rows are the CCL manager's persistent ping-pong buffer: not
        to be freed, valid until the next all-gather matmul of that buffer shape but one. None where it does not
        apply (then rows_full)."""
        if not (self.rows_ag and self.tp > 1 and lin.num_modality == 1 and lin.bias is None
                and not self.ag_chunk_rows):  # fmt: skip
            return None
        xc = self.tp_all_to_all(xn, 3, 2)  # [1, 1, R, C / tp]
        y, rows = self.ag_matmul(xc, lin.weight.data, lin.compute, gathered=True)
        ttnn.deallocate(xc)
        lin._gathered = (rows, y)
        return rows

    def ag_matmul(self, xc: ttnn.Tensor, w: ttnn.Tensor, compute, mux_buffers: int = 24,
                  chunk_sizes: list[int] | None = None, swiglu_mode=ttnn.experimental.SwigluMode.Off,
                  cfg_rows: int | None = None, gathered: bool = False):  # fmt: skip
        """x @ w for x split along its columns over TP (xc [1, 1, R, K / tp]) and w [K, N] (bf16 out): the fused
        all-gather matmul. `mux_buffers`: fabric buffers per channel of its muxes (their cores' L1 grows with it).
        `chunk_sizes`: the output's columns as separate tensors of these widths (a list). `swiglu_mode`: a SwiGLU of
        w's tile-pair-interleaved [gate | up] columns fused (output N / 2 wide). `cfg_rows`: xc is a row chunk of
        that many rows: their config (blocking). `gathered`: (the product, the gather buffer holding the gathered x).
        """
        from ....utils.matmul import get_agmm_config

        ccl = self.ccl_manager
        m, k, n = xc.padded_shape[-2], w.padded_shape[-2], w.padded_shape[-1]
        glu = swiglu_mode != ttnn.experimental.SwigluMode.Off
        grid = self.mesh_device.compute_with_storage_grid_size()
        _, cfg, workers = get_agmm_config(cfg_rows or m, k, n, full_grid=grid,
                                          cluster_size=self.tp, num_links=ccl.num_links, fuse_swiglu=glu,
                                          force_transpose=True)  # fmt: skip
        buf = ccl.get_ag_ping_pong_buffer(xc.shape, -1, self.tp_axis, dtype=xc.dtype)
        outs = ttnn.experimental.all_gather_minimal_matmul_async(
            input_tensor=xc, weight_tensor=w, bias_tensor=None, config=cfg, compute_kernel_config=compute,
            persistent_output_buffer=buf, multi_device_global_semaphore=ccl.get_ag_ping_pong_semaphore(self.tp_axis),
            num_links=ccl.num_links, topology=ccl.topology, cluster_axis=self.tp_axis, barrier_semaphore=None,
            force_transpose=True, num_workers_per_link=workers, num_buffers_per_channel=mux_buffers,
            chunks=len(chunk_sizes) if chunk_sizes else 1, chunk_sizes=chunk_sizes or [], swiglu_mode=swiglu_mode,
            dtype=ttnn.bfloat16)  # fmt: skip
        out = outs if chunk_sizes else outs[0]
        return (out, buf) if gathered else out

    def matmul_reduce_scatter(self, x: ttnn.Tensor, w: ttnn.Tensor, compute, dim: int = 3) -> ttnn.Tensor:
        """Sum over TP of x @ w (x [1, 1, R, K_local], w this device's [K_local, N] rows of a row-parallel weight),
        scattered along the columns: [1, 1, R, N / tp] bf16, by the fused matmul + reduce-scatter (as
        `RowParallelLinear.forward_fused_addcmul`, without the addcmul; exact-size output). `dim` 2: scattered along
        the rows instead, [1, 1, R / tp, N] (device t: rows t * R / tp ...), the blocking as for `cfg_rows` rows."""
        from ....utils.matmul import get_fused_mmrs_config

        ccl, dram = self.ccl_manager, ttnn.DRAM_MEMORY_CONFIG
        grid = self.mesh_device.compute_with_storage_grid_size()
        m, k, n = x.padded_shape[-2], x.padded_shape[-1], w.padded_shape[-1]
        rows = (self.cfg_rows or m) if dim == 2 else m
        params = get_fused_mmrs_config(rows, k, n, grid, ccl.num_links)
        if rows != m and params["mm_window_blocks"] is not None:  # the window clamped to this call's M blocks a core
            cfg = params["config"]
            blocks = -(-(-(-m // TILE) // cfg.compute_with_storage_grid_size.y) // cfg.M_block_size)
            params["mm_window_blocks"] = min(params["mm_window_blocks"], blocks) if blocks > 1 else None
        l1_handoff = params["mm_window_blocks"] is not None
        mm, out = ttnn.experimental.minimal_matmul_strided_reduce_scatter_async(
            input_tensor=x, weight_tensor=w, dim=dim, multi_device_global_semaphore=ccl.get_rs_ping_pong_semaphore(
                self.tp_axis), **params, memory_config_mm=ttnn.L1_MEMORY_CONFIG if l1_handoff else dram,
            rs_intermediate_mem_config=dram, rs_output_mem_config=dram, topology=ccl.topology,
            cluster_axis=self.tp_axis, compute_kernel_config=compute,
            barrier_semaphore=ccl.get_barrier_semaphore(self.tp_axis), using_persistent_buffers=False,
            dtype=ttnn.bfloat16, mm_progress_counters=ccl.get_mm_progress_counters_buffer(),
            mm_credit_counters=ccl.get_mm_credit_counters_buffer() if l1_handoff else None,
        )  # fmt: skip
        ttnn.deallocate(mm)
        return out

    def a2a_ok(self, x: ttnn.Tensor) -> bool:
        """matmul_sum by the all-to-all + full-K matmul: on the row-split residual, up to A2A_MAX_K K tiles."""
        return (self.rs_rows and self.tp > 1 and len(x.shape) == 4 and x.padded_shape[-1] // TILE <= A2A_MAX_K
                and x.shape[-2] == x.padded_shape[-2] and x.padded_shape[-2] % (self.tp * TILE) == 0)  # fmt: skip

    def mmrs_rows_ok(self, x: ttnn.Tensor, w: ttnn.Tensor) -> bool:
        """matmul_sum by the fused matmul + reduce-scatter along the rows: on the row-split residual, rows a whole
        number of tiles per TP device, a measured or rule-derived fused blocking for the shape."""
        from ....utils.matmul import resolves_fused_mmrs_config

        if not (self.mmrs_rows and self.rs_rows and self.tp > 1 and len(x.shape) == 4 and x.layout == ttnn.TILE_LAYOUT
                and all(d == 1 for d in list(x.padded_shape)[:-2] + list(w.padded_shape)[:-2])
                and x.shape[-2] == x.padded_shape[-2] and x.padded_shape[-2] % (self.tp * TILE) == 0):  # fmt: skip
            return False
        rows = self.cfg_rows or x.padded_shape[-2]
        grid = self.mesh_device.compute_with_storage_grid_size()
        return resolves_fused_mmrs_config(rows, x.padded_shape[-1], w.padded_shape[-1], grid)

    def matmul_sum(self, x: ttnn.Tensor, w: ttnn.Tensor, compute) -> ttnn.Tensor:
        """all_reduce(x @ w) (bf16 out). On the row-split residual with a narrow K: an all-to-all of x over TP (each
        device's rows, K gathered) and one full-K matmul against the weight's TP shards stacked in TP order (fp32
        accumulation over the whole K instead of tp bf16-rounded partial sums). Else on the row-split residual where
        `mmrs_rows_ok`: the matmul and the reduce-scatter along the rows fused (overlapped; the same bf16 partial sums
        reduced over the ring)."""
        if not self.a2a_ok(x):
            if self.mmrs_rows_ok(x, w):
                return self.matmul_reduce_scatter(x, w, compute, dim=2)
            return self.all_reduce(matmul(x, w, compute=compute, dtype=ttnn.bfloat16, cfg_rows=self.cfg_rows))
        xa = self.tp_all_to_all(x, 2, 3)  # [1, 1, R / tp, tp * K_local]
        wf = self.gathered_weight(w, 2)
        cfg = MM_A2A_CFG.get((wf.padded_shape[-2] // TILE, wf.padded_shape[-1] // TILE))
        y = run_mm_cfg(xa, wf, cfg, compute, ttnn.bfloat16) if cfg else matmul(xa, wf, compute=compute,
                                                                                dtype=ttnn.bfloat16)  # fmt: skip
        ttnn.deallocate(xa)
        return y

    def linear_all_reduce(self, lin: MagiLinear, x: ttnn.Tensor, masks=None) -> ttnn.Tensor:
        """all_reduce(lin(x, masks)) for a row-parallel linear (bf16 out), by `matmul_sum` where it applies."""
        if lin.num_modality == 1 and lin.bias is None and self.a2a_ok(x):
            return self.matmul_sum(x, lin.weight.data, lin.compute)
        return self.all_reduce(lin(x, masks))

    def replicated(self, x: torch.Tensor, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT) -> ttnn.Tensor:
        return tensor.from_torch(x, device=self.mesh_device, dtype=dtype, layout=layout)

    def rows(self, x: torch.Tensor, dtype=ttnn.float32) -> ttnn.Tensor:
        """Host [1, B, S_padded, C] -> device rows sharded over the sequence-parallel axis (dim 2)."""
        return tensor.from_torch(x, device=self.mesh_device, dtype=dtype, mesh_axes=[None, None, self.sp_axis, None])

    def rows_to_torch(self, x: ttnn.Tensor) -> torch.Tensor:
        return tensor.to_torch(x, mesh_axes=[None, None, self.sp_axis, None])


def text_slots(n_text: int) -> int:
    """The text rows reserved for an n_text-token prompt (TEXT_BUCKETS)."""
    return next((b for b in TEXT_BUCKETS if b >= n_text), TILE * math.ceil(n_text / TILE))


def padded_len(n: int, sp: int) -> int:
    q = TILE * sp * ROW_PAD_TP
    return math.ceil(n / q) * q


class ModalityMasks(list):
    """The per-modality row masks [1, 1, R, 1] fp32 (a list) and, built by `modality_masks(extras=True)`:
    `bf16`: the same masks in bf16 (MagiLinear's K-concatenated inputs); `onehot`: [1, 1, R, 32] bf16, column
    p * M + m = mask m for p = 0, 1, 2 (the fused norm's per-row weight matmul); `tail`: the local row-tile ranges
    that hold audio / text rows on some SP device (MagiLinear._modsplit)."""

    onehot: ttnn.Tensor | None = None
    bf16: list[ttnn.Tensor] | None = None
    tail: list[tuple[int, int]] | None = None
    pad_rows: torch.Tensor | None = None  # host bool per row, SP device order: rows past the sequence (MoE)
    modality: torch.Tensor | None = None  # host modality id per row (-1 padding), SP device order (row chunks)
    pad_ids: ttnn.Tensor | None = None  # the MoE's routing-id mask of pad_rows, made by the first MoE layer, shared
    tail_cfg_rows: int | None = None  # a row chunk's masks: the whole input's tail rows (their matmul blocking)


def modality_masks(modality_of_row: torch.Tensor, layout: MeshLayout, extras: bool = True) -> ModalityMasks:
    """Per-row 0/1 masks [1, 1, R, 1] fp32 (sharded over SP) of the 3 modalities from a host vector of modality ids per
    padded row (-1 for padding); with `extras` also `ModalityMasks.bf16` and `onehot` (the preview's K-concatenated
    linears and fused norms)."""
    host = [(modality_of_row == m).float().view(1, 1, -1, 1) for m in range(3)]
    masks = ModalityMasks(layout.rows(h, dtype=ttnn.float32) for h in host)
    sp = layout.sp
    if modality_of_row.shape[0] % (sp * TILE) == 0:
        local = modality_of_row.shape[0] // sp
        real = (modality_of_row.view(sp, local) > 0).any(dim=0).nonzero()
        if len(real):
            masks.tail = [(int(real.min()) // TILE, int(real.max()) // TILE + 1)]
    if not extras:
        return masks
    masks.bf16 = [layout.rows(h, dtype=ttnn.bfloat16) for h in host]
    onehot = torch.zeros(modality_of_row.shape[0], TILE)
    for p in range(3):
        for m in range(3):
            onehot[:, p * 3 + m] = (modality_of_row == m).float()
    masks.onehot = layout.rows(onehot.view(1, 1, -1, TILE), dtype=ttnn.bfloat16)
    return masks


def to_f32(x: ttnn.Tensor) -> ttnn.Tensor:
    return x if x.dtype == ttnn.float32 else ttnn.typecast(x, ttnn.float32)


def to_bf16(x: ttnn.Tensor) -> ttnn.Tensor:
    return x if x.dtype == ttnn.bfloat16 else ttnn.typecast(x, ttnn.bfloat16)


def select_rows(parts: list[ttnn.Tensor], masks: list[ttnn.Tensor]) -> ttnn.Tensor:
    """sum_m masks[m] * parts[m]: each row keeps its own modality's value (fp32)."""
    out = None
    for part, mask in zip(parts, masks):
        term = ttnn.multiply(to_f32(part), mask)
        out = term if out is None else ttnn.add(out, term)
    return out


class MultiModalityRMSNorm(Module):
    """MAGI's MultiModalityRMSNorm: rms(x) * (1 + w_m) in fp32, w stored zero-centred [num_modality * dim]. With
    `num_modality` 3 each row takes its modality's weight (`masks`). `exact`: the fp32 math in two generic_ops
    (exact fp32 row sums of squares, then the apply); `fused`: the low-precision configuration's fused op below
    BIG_ROWS rows (`lp_fused`), else `exact`."""

    lp_fused = False

    def __init__(self, dim: int, *, num_modality: int = 1, eps: float = 1e-6, mesh_device=None):
        super().__init__()
        self.dim, self.num_modality, self.eps = dim, num_modality, eps
        self.mesh_device = mesh_device
        self.weight = Parameter(total_shape=[num_modality, 1, 1, dim], device=mesh_device, dtype=ttnn.float32)
        self._derived: dict = {}  # tensors made from `weight` (`_weight_bcast`, `_fused_weight`)
        self.register_eviction_hook(lambda: release_device_cache(self._derived))

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        if "weight" in state:
            state["weight"] = state["weight"].float().view(self.num_modality, 1, 1, self.dim) + 1.0

    def forward(self, x: ttnn.Tensor, masks: list[ttnn.Tensor] | None = None) -> ttnn.Tensor:
        return self.exact(x, masks)

    def _cached(self, key, make) -> ttnn.Tensor:
        w_dev = self.weight.data
        hit = self._derived.get(key)
        if hit is None or hit[0] is not w_dev:
            w = ttnn.to_torch(ttnn.get_device_tensors(w_dev)[0]).float().reshape(self.num_modality, self.dim)
            hit = self._derived[key] = (w_dev, make(w))
        return hit[1]

    def _weight_bcast(self) -> ttnn.Tensor:
        """The weight (1 + w) for eltwise_kernel.norm_apply: [1, 1, 32 * M, dim] fp32, tile row m = modality m's
        weight in all 32 rows (exact copies)."""

        def make(w):
            wb = w.view(self.num_modality, 1, self.dim).expand(self.num_modality, TILE, self.dim)
            return tensor.from_torch(wb.reshape(1, 1, TILE * self.num_modality, self.dim).contiguous(),
                                     device=self.mesh_device, dtype=ttnn.float32)  # fmt: skip

        return self._cached("bcast", make)

    def exact(self, x: ttnn.Tensor, masks=None, *, dtype=ttnn.float32) -> ttnn.Tensor:
        """The norm rounded to `dtype`: x [..., dim] bf16 -> same shape."""
        nm = self.num_modality
        assert nm == 1 or masks is not None
        return norm_apply(x, row_sumsq(x), self._weight_bcast(), list(masks)[:nm] if nm > 1 else None, dtype=dtype,
                          inv_dim=1.0 / x.shape[-1], eps=self.eps)  # fmt: skip

    def _fused_weight(self, masks) -> ttnn.Tensor:
        """The weight (1 + w) for the fused op: [1, 1, 1, dim] fp32 with one modality, else per row [1, 1, R, dim]
        fp32 = masks.onehot @ (1 + w) split into three bf16 parts (exact: each row is hi + mid + lo of its
        modality's fp32 weight)."""
        if self.num_modality == 1:
            return self.weight.data

        def make(w):
            nm = self.num_modality
            hi = w.bfloat16().float()
            mid = (w - hi).bfloat16().float()
            lo = (w - hi - mid).bfloat16().float()
            rows = torch.zeros(TILE, w.shape[1])
            rows[0:nm], rows[nm : 2 * nm], rows[2 * nm : 3 * nm] = hi, mid, lo
            return tensor.from_torch(rows.view(1, 1, TILE, -1), device=self.mesh_device, dtype=ttnn.bfloat16)

        return ttnn.matmul(masks.onehot, self._cached("fused", make), dtype=ttnn.float32,
                           compute_kernel_config=hifi4(self.mesh_device))  # fmt: skip

    def fused(self, x: ttnn.Tensor, masks=None, *, dtype=ttnn.float32) -> ttnn.Tensor:
        """The norm rounded to `dtype`; with `lp_fused` below BIG_ROWS rows as one dit_fused_distributed_rmsnorm
        (fp32 internals, FPU multiplies: not bit-exact), else `exact`."""
        # multi-modality rows need the masks' one-hot rows (the row-split residual's local masks have none)
        one_hot = self.num_modality == 1 or getattr(masks, "onehot", None) is not None
        if not (self.lp_fused and one_hot and x.padded_shape[-2] < BIG_ROWS):
            return self.exact(x, masks, dtype=dtype)
        return ttnn.experimental.dit_fused_distributed_rmsnorm(
            x, None, self.mesh_device, [], topology=ttnn.Topology.Linear, epsilon=self.eps, num_heads_per_device=1,
            per_head_norm=False, weight=self._fused_weight(masks), dtype=dtype,
            compute_kernel_config=norm_compute(self.mesh_device),
        )  # fmt: skip


class MagiLinear(Module):
    """MAGI's (multi-modality) bias-free linear, weight [num_modality * out, in] in torch.

    mode "col": out features split over the tensor-parallel axis; `segments` (sizes summing to `out`) are split
    separately, so device t gets [seg0 part t, seg1 part t, ...] (e.g. q, k, v heads), each part zero-padded to whole
    tiles. `out_perm` reorders the out features first (e.g. de-interleaving swiglu's gate / linear columns).
    mode "row": in features split over the tensor-parallel axis, each device's part zero-padded to whole tiles (so it
    takes a "col" linear's padded output); the output is a partial sum (see `MeshLayout.all_reduce`).
    mode "replicated": the whole weight on every device."""

    def __init__(self, in_features: int, out_features: int, *, layout: MeshLayout, mode: str = "replicated",
                 num_modality: int = 1, segments: list[int] | None = None, out_perm: torch.Tensor | None = None,
                 dtype=ttnn.bfloat16, bias: bool = False):  # fmt: skip
        super().__init__()
        assert mode in ("col", "row", "replicated")
        assert not bias or mode == "replicated", "biases only on replicated linears (the adapters)"
        self.layout, self.mode, self.num_modality = layout, mode, num_modality
        self.in_features, self.out_features = in_features, out_features
        self.segments = segments or [out_features]
        self.out_perm = out_perm
        tp = layout.tp if mode != "replicated" else 1
        self.parts = tp
        pad = lambda n: TILE * math.ceil(n / TILE)  # noqa: E731
        if mode == "col":
            assert all(s % tp == 0 for s in self.segments), (self.segments, tp)
            self.local_out = sum(pad(s // tp) for s in self.segments)
            shape, axes = [in_features, tp * num_modality * self.local_out], [None, layout.tp_axis]
        elif mode == "row":
            assert in_features % tp == 0
            self.local_in = pad(in_features // tp)
            self.local_out = out_features
            shape, axes = [tp * self.local_in, num_modality * out_features], [layout.tp_axis, None]
        else:
            self.local_out = out_features
            shape, axes = [in_features, num_modality * out_features], [None, None]
        self.weight = Parameter(total_shape=shape, mesh_axes=axes, device=layout.mesh_device, dtype=dtype)
        self.bias = (
            Parameter(total_shape=[1, num_modality * out_features], device=layout.mesh_device, dtype=dtype)
            if bias
            else None
        )
        # bf16 weights at the linear fidelity (HiFi2); fp32 (the adapters) HiFi4
        self.compute = linear_compute(layout.mesh_device) if dtype == ttnn.bfloat16 else hifi4(layout.mesh_device)
        self._derived: dict = {}  # name -> (weight tensor, tensor made from it), `derived_weight`
        self.register_eviction_hook(self._release_derived)

    def _release_derived(self) -> None:
        """Frees the tensors made from the weight (`derived_weight`, `MeshLayout.gathered_weight`)."""
        for _, t in self._derived.values():
            ttnn.deallocate(t)
        self._derived.clear()
        self.layout.release_gathered(self.weight.data)

    def _arrange_out(self, w: torch.Tensor) -> torch.Tensor:
        """[M * out, ...] -> per-device blocks [tp, M, local_out, ...] flattened to [tp * M * local_out, ...]."""
        m = self.num_modality
        w = w.reshape(m, self.out_features, *w.shape[1:])
        if self.out_perm is not None:
            w = w[:, self.out_perm]
        tp = self.parts if self.mode == "col" else 1
        segs = []
        for seg in torch.split(w, self.segments, dim=1):
            seg = seg.reshape(m, tp, -1, *seg.shape[2:])
            extra = (-seg.shape[2]) % TILE if self.mode == "col" else 0
            if extra:
                seg = torch.cat([seg, seg.new_zeros(m, tp, extra, *seg.shape[3:])], dim=2)
            segs.append(seg)
        w = torch.cat(segs, dim=2)  # [m, tp, local_out, ...]
        return w.transpose(0, 1).reshape(-1, *w.shape[3:])

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        if "weight" in state:
            w = self._arrange_out(state["weight"].float())  # [tp * M * local_out, in] or [M * out, in]
            if self.mode == "row":
                w = w.reshape(w.shape[0], self.parts, -1)
                w = torch.cat([w, w.new_zeros(w.shape[0], self.parts, self.local_in - w.shape[2])], dim=2)
                w = w.reshape(w.shape[0], -1)
            state["weight"] = w.T.contiguous()
        if "bias" in state:
            state["bias"] = self._arrange_out(state["bias"].float().view(-1, 1)).view(1, -1)

    @staticmethod
    def kcat_blocks(w: ttnn.Tensor, num_modality: int) -> ttnn.Tensor:
        """Per-device [in, M * n] (modality blocks side by side) -> [M * in, n] (stacked), on device."""
        n = w.shape[-1] // num_modality
        blocks = [ttnn.slice(w, [0, m * n], [w.shape[0], (m + 1) * n]) for m in range(num_modality)]
        out = ttnn.concat(blocks, dim=0)
        for b in blocks:
            ttnn.deallocate(b)
        return out

    def derived_weight(self, name: str, make) -> ttnn.Tensor:
        """make(weight), made once per weight tensor and kept under `name`."""
        w = self.weight.data
        hit = self._derived.get(name)
        if hit is None or hit[0] is not w:
            hit = self._derived[name] = (w, make(w))
        return hit[1]

    def drop_derived(self, name: str) -> None:
        """Frees the `derived_weight` kept under `name` (once the tensors made from it are made)."""
        hit = self._derived.pop(name, None)
        if hit is not None:
            ttnn.deallocate(hit[1])

    def kcat_weight(self) -> ttnn.Tensor:
        return self.derived_weight("kcat", lambda w: self.kcat_blocks(w, self.num_modality))

    def modality_weight(self, m: int) -> ttnn.Tensor:
        """Modality m's block of the weight, [in, n] per device."""

        def make(w):
            n = w.shape[-1] // self.num_modality
            return ttnn.slice(w, [0, m * n], [w.shape[0], (m + 1) * n])

        return self.derived_weight(f"modality {m}", make)

    def keep_forward_layouts(self) -> None:
        """A multi-modality linear's resident form: the K-concatenated and video-block weights its forward reads, made
        now; the weight as loaded freed (no later saving, retyping or eviction)."""
        assert self.num_modality > 1 and self.bias is None
        self.kcat_weight()
        self.modality_weight(0)
        ttnn.deallocate(self.weight.data)

    def keep_modality_blocks(self, modalities: tuple[int, ...]) -> None:
        """keep_forward_layouts for a caller that reads only the blocks of `modalities` (`modality_weight`)."""
        assert self.num_modality > 1 and self.bias is None
        for m in modalities:
            self.modality_weight(m)
        ttnn.deallocate(self.weight.data)

    def _modsplit(self, x: ttnn.Tensor, masks, dtype) -> ttnn.Tensor:
        """y = x @ W_video on every row, then the tail row-tiles (`masks.tail`: the local row-tile ranges holding audio
        / text rows on some device, at the end of each sequence's rows; a row chunk's: those of its rows, maybe none)
        again by the K-concatenated matmul, written over y's rows in place (two ranges a pass). Video rows: the same
        products, another K blocking. A row chunk's tail takes the whole input's tail blocking (`tail_cfg_rows`)."""
        tail, cfg_rows = masks.tail, self.layout.cfg_rows
        y = matmul(x, self.modality_weight(0), compute=self.compute, dtype=dtype, cfg_rows=cfg_rows)
        tail_rows = masks.tail_cfg_rows if cfg_rows else None
        assert len(tail) <= 2 or tail_rows, tail
        for i in range(0, len(tail), 2):
            pair = tail[i : i + 2]
            n0, d1 = pair[0][1] - pair[0][0], (pair[1][0] if len(pair) > 1 else 0)
            xc = mask_kcat(x, list(masks)[: self.num_modality], rows=(n0, pair[0][0], d1, sum(b - a for a, b in pair)))
            yt = matmul(xc, self.kcat_weight(), compute=self.compute, dtype=dtype, cfg_rows=tail_rows)
            ttnn.deallocate(xc)
            patch_rows(y, yt, n0, pair[0][0], d1)
            ttnn.deallocate(yt)
        return y

    def forward(self, x: ttnn.Tensor, masks: list[ttnn.Tensor] | None = None, *, dtype=ttnn.bfloat16) -> ttnn.Tensor:
        """x [1, 1, R, in(_local)] -> [1, 1, R, local_out]. With several modalities (`masks` with their bf16 copies)
        each row keeps its own, by the K-concatenated matmul (rounded once to `dtype`; on many rows the video weight
        first, `_modsplit`)."""
        pre = self.__dict__.pop("_gathered", None)  # MeshLayout.rows_full_mm: this linear of x, already computed
        if pre is not None:
            if pre[0] is x:
                return pre[1]
            ttnn.deallocate(pre[1])
        cfg_rows = self.layout.cfg_rows
        if self.num_modality == 1:
            return matmul(x, self.weight.data, bias=self.bias.data if self.bias is not None else None,
                          compute=self.compute, dtype=dtype, cfg_rows=cfg_rows)  # fmt: skip
        if masks.tail is not None and (cfg_rows or x.padded_shape[-2]) >= BIG_ROWS:
            return self._modsplit(x, masks, dtype)
        xc = mask_kcat(x, list(masks)[: self.num_modality])
        y = matmul(xc, self.kcat_weight(), compute=self.compute, dtype=dtype)
        ttnn.deallocate(xc)
        return y


def deinterleave_perm(n: int) -> torch.Tensor:
    """Out-feature order that turns MAGI's interleaved [g0, l0, g1, l1, ...] into [g0, g1, ... | l0, l1, ...]."""
    return torch.cat([torch.arange(0, n, 2), torch.arange(1, n, 2)])


def fourier_rope_table(coords: torch.Tensor, head_dim: int, bands: torch.Tensor | None = None) -> torch.Tensor:
    """MAGI's ElementWiseFourierEmbed (inverse-frequency bands, `in_pixels=False`), host: coords [L, 9] = (t, h, w,
    T, H, W, ref_T, ref_H, ref_W) -> [L, 6 * head_dim // 8] = (sin over (t, h, w) bands | cos ...). `bands`: the
    checkpoint's `rope.bands` buffer if given, else the default inverse-frequency bands."""
    if bands is None:
        bands = 1.0 / (10000.0 ** (torch.arange(0, head_dim // 8, 1, dtype=torch.int64).float() / (head_dim // 8)))
    bands = bands.float()
    xyz, sizes, refs = coords[:, :3].float(), coords[:, 3:6].float(), coords[:, 6:9].float()
    scales = (refs - 1) / (sizes - 1)
    scales[(refs == 1) & (sizes == 1)] = 1
    centers = (sizes - 1) / 2
    centers[:, 0] = 0
    proj = (xyz - centers).unsqueeze(-1) * scales.unsqueeze(-1) * bands
    return torch.cat((proj.sin(), proj.cos()), dim=1).flatten(1)


class PartialRope:
    """Non-interleaved RoPE on the first `2 * half` dims of each head (MAGI: 96 of 128), the rest passed through:
    out = x * cos + rotate_half(x) * sin. Tables [1, 1, R, head_dim] per row (sharded over SP), from
    `fourier_rope_table` rows (sin | cos halves). `sin_s` has rotate_half's sign folded in (-sin on the first half):
    the table of eltwise_kernel.rope_apply, which builds the rotation itself."""

    def __init__(self, table_rows: torch.Tensor, head_dim: int, layout: MeshLayout):
        """table_rows [S_padded, rot] host, in device row order (zeros for padding rows)."""
        half = table_rows.shape[-1] // 2
        sin, cos = table_rows[:, :half], table_rows[:, half:]
        pad = head_dim - 2 * half
        self.half = half
        self.cos = layout.rows(torch.cat([cos, cos, torch.ones(cos.shape[0], pad)], dim=-1).view(1, 1, -1, head_dim))
        self.sin_s = layout.rows(
            torch.cat([-sin, sin, torch.zeros(sin.shape[0], pad)], dim=-1).view(1, 1, -1, head_dim)
        )

    def apply(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """x [1, H, R, D] fp32 -> RoPE rounded to bf16, as one generic_op."""
        return rope_apply(x, self.cos, self.sin_s, self.half)

    @classmethod
    def concat_rows(cls, first: PartialRope, second: PartialRope) -> PartialRope:
        """Each device's rows of `first` then its rows of `second` (two sequences in one set of rows)."""
        out = cls.__new__(cls)
        for name in ("cos", "sin_s"):
            setattr(out, name, ttnn.concat([getattr(first, name), getattr(second, name)], dim=2))
        out.half = first.half
        return out


def sdpa_setup(mesh_device, *, q_chunk: int, k_chunk: int, reserve: str, worker=None, extra: bool = False,
               ccl_cores: int = 4):  # fmt: skip
    """SDPA program config with one row ("row") or column ("column") of cores left for the ring's all-gather (HiFi2,
    fp32_dest_acc off: streaming compute). `extra` (row reserve, full width): the reserved row's cores past the
    all-gather's `ccl_cores` also run SDPA (ccl_row_sdpa_start_x).
    Returns (program config, compute config, ccl core grid offset)."""
    grid = mesh_device.compute_with_storage_grid_size()
    if reserve == "row":
        worker, offset = worker or (grid.x, grid.y - 1), (0, grid.y - 1)
    else:
        worker, offset = worker or (grid.x - 1, grid.y), (grid.x - 1, 0)
    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(*worker), q_chunk_size=q_chunk, k_chunk_size=k_chunk,
        exp_approx_mode=False,
    )  # fmt: skip
    if extra:
        assert reserve == "row" and worker == (grid.x, grid.y - 1), "extra SDPA cores need the full-width row reserve"
        program_config.ccl_row_sdpa_start_x = ccl_cores
    compute = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=False
    )
    return program_config, compute, offset


def sdpa_auto_chunks(rows: int, heads: int, grid_x: int, grid_y: int, extra: int = 0) -> tuple[int, int | None]:
    """Ring SDPA Q chunk (rows) and worker grid width (None: full width) for `rows` local Q rows and `heads` local
    heads on a grid_x x grid_y worker grid. Cost: the busiest core's work, (Q chunks per core) x (chunk tiles + 1/3),
    full width; or, with one head per grid row (the worker grid as wide as a head's chunks, one chunk per core),
    chunk tiles + 1/3 - 1: the op then multicasts each head's K / V along its row instead of the store-and-forward
    chain. Ties: the larger chunk. Q chunks up to 8 tiles (with the 512-row K chunks 12 / 13 tiles do not fit L1).
    extra: worker cores past the grid (sdpa_setup extra, full width only)."""
    t = math.ceil(rows / TILE)
    cores = grid_x * grid_y + extra
    options = []
    for qt in range(1, 9):
        per_head = math.ceil(t / qt)
        options.append((math.ceil(heads * per_head / cores) * (qt + 1 / 3), -qt, None))
        if not extra and qt >= 2 and per_head <= grid_x and heads <= grid_y:
            options.append((qt + 1 / 3 - 1, -qt, per_head))
    _, neg_qt, width = min(options, key=lambda o: (o[0], o[1]))
    return -neg_qt * TILE, width


def sdpa_auto_chunks_extra(rows: int, heads: int, grid_x: int, grid_y: int, extra: int):
    """sdpa_auto_chunks with the reserved row's extra cores as an option (full width only): (q chunk rows, width or
    None, use the extra cores). Same cost model; the extra cores win when they cut the busiest core's Q chunks."""
    cost = lambda qt, per_core: per_core * (qt + 1 / 3)  # noqa: E731
    q0, w0 = sdpa_auto_chunks(rows, heads, grid_x, grid_y)
    t = math.ceil(rows / TILE)
    qt0 = q0 // TILE
    c0 = qt0 + 1 / 3 - 1 if w0 else cost(qt0, math.ceil(heads * math.ceil(t / qt0) / (grid_x * grid_y)))
    q1, _ = sdpa_auto_chunks(rows, heads, grid_x, grid_y, extra=extra)
    qt1 = q1 // TILE
    c1 = cost(qt1, math.ceil(heads * math.ceil(t / qt1) / (grid_x * grid_y + extra)))
    return (q1, None, True) if c1 < c0 else (q0, w0, False)


def sdpa_single_chunk(rows: int, heads: int, cores: int, busiest_tiles: int) -> int | None:
    """Q chunk tiles that give every core at most one Q chunk (K / V then stream once per ring step instead of once
    per Q chunk, and Q and the running state stay in L1), if one of 8 to 12 tiles keeps the busiest core's Q tiles
    <= busiest_tiles; else None."""
    t = math.ceil(rows / TILE)
    for qt in range(8, 13):
        if heads * math.ceil(t / qt) <= cores and qt <= busiest_tiles:
            return qt
    return None
