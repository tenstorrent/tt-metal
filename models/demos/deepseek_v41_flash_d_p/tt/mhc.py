# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 mHC mixes (attn_hc / ffn_hc; reference/ds41_ref.py:hc_mixes, inference Block.hc_pre's coefficient
part) on the SP x TP mesh, all fp32:

    flat   = the 4 streams of a token [4H]
    mixes  = (flat @ hc_fn^T) * rsqrt(mean(flat^2) + norm_eps)                    [S, 24]
    pre    = sigmoid(mixes[:4] a0 + b[:4]) + hc_eps
    post   = 2 sigmoid(mixes[4:8] a1 + b[4:8])
    comb   = row softmax(mixes[8:] a2 + b[8:]) + hc_eps, column norm, 19 x (row, column) norms   (eps in each sum)
    out    = [pre 4 | post 4 | comb 16 (row j = input stream, column k = output)]  [S, 24]

Per chip (r, c) the streams are [1, 1, S/SP, 4 x H/TP] (tt/layout.py). The RMS has no weight, so its rsqrt commutes
past the linear: each chip computes its partial mixes (one HiFi4 fp32-acc matmul with its 4 x H/TP rows of hc_fn^T,
permuted on the host to the chip's stream-column order, padded to 32 output columns, rounded at load to the 9
mantissa bits HiFi4 multiplies of in1, DS41-42) and the exact partial sum of
squares (ttnn.bringup.ds41.mhc_pre_pack, SFPU fp32) in column 24 of the same [S/SP, 32] row; one exchange over axis 1
(all_gather + ttnn.add, exact, K-30; tt/common.py:tp_sum) completes both. Then, on every chip of the row (the
output is replicated over TP), ttnn.bringup.ds41.mhc_pre (DeepSeek-V4 coefficient math): one program from the exchanged row, mixes x
rsqrt(sum / 4H + norm_eps), the sigmoids and the Sinkhorn in DeepSeek's order (reference/kernels.py:sinkhorn_split)
lane-wise fp32 on the SFPU (FIX.4).
"""

from __future__ import annotations

import torch

import ttnn

from . import ccl, host_alloc
from . import mm_configs as mm
from .ccl import dealloc
from .common import DRAM, TP_AXIS, compute_config, fpu_weight, tp_sum
from .cores import from_torch, in_region, nonmm_grid
from .layout import HC, streams_cols_to_chip_major
from .settings import settings

W = 32  # one tile row: 24 coefficient columns, the sum of squares in column SS_COL, the rest zero
NC = HC * HC
NG = 2 * HC + NC  # 24
SS_COL = NG


class TtHcMixes:
    """One mHC coefficient block (attn_hc or ffn_hc of one layer). Call with the per-chip streams
    [1, 1, S/SP, 4 x H/TP] fp32 TILE; returns [1, 1, S/SP, 24] fp32 TILE (pre | post | comb), replicated over
    axis 1. Does not consume its input."""

    out_sites = (None, None)  # FORK_OUT_BUFFERS=on (P.16, tt/host_alloc.reserve_forks): fused()'s hc / y sites
    _given = (None, None)  # POST_COLLAPSE (P.34): the site outputs of the last collapse_kwargs call
    # NORM_IN_MHC=on (P.35, set by the block): the tt/norm.py:TtDistributedRmsNorm that reads this step's y (whole
    # bf16 rows); collapse_kwargs then asks the pass for its output instead of y
    norm = None
    # FFN_FEED=on (P.36, set by the block on ffn_hc): a callable giving mhc_post's feed kwargs ({} = not this call);
    # ``fed`` records that the last collapse_kwargs asked the pass for the feed (the block reads and clears it)
    feed = None
    fed = False

    def __init__(
        self, mesh, fn, scale, base, hidden: int, norm_eps: float, hc_eps: float, iters: int, rows: bool = False
    ):
        fn = fn.float()
        assert fn.shape == (NG, HC * hidden), fn.shape
        # OWN_ROWS=on (P.23, ``rows``): the streams are the chip's own rows with the whole hidden [R, 4 x H]: hc_fn^T
        # whole on every chip (stream-major rows), the partial row is the whole row - no exchange over TP
        self.rows = bool(rows)
        tp = 1 if self.rows else mesh.shape[1]
        assert hidden % (tp * 32) == 0, f"hidden {hidden} does not split into tiles over TP {tp}"
        self.mesh, self.hidden = mesh, hidden
        self.norm_eps, self.hc_eps, self.iters = float(norm_eps), float(hc_eps), int(iters)
        self.ckc = compute_config(mesh)
        # MHC_FUSED=on: the residual's mhc_post(stats_weight=fn_t) multiplies x' @ fn^T at the same fidelity (fp32 DEST)
        self.post_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=getattr(ttnn.MathFidelity, settings.get("MATMUL_FIDELITY")),
            fp32_dest_acc_en=True,
            math_approx_mode=False,
        )
        # fn^T in the chip-major (c, j, k) row order, padded to 32 output columns; rows split over mesh columns
        # (axis 1), replicated over mesh rows (axis 0): chip (r, c) holds its [4 x H/TP, 32] block.
        fn_t = torch.zeros(HC * hidden, W, dtype=torch.float32)
        fn_t[:, :NG] = streams_cols_to_chip_major(fn, hidden, tp).T
        self.fn_t = from_torch(
            fpu_weight(fn_t).reshape(1, 1, HC * hidden, W),  # in1 = srcA: 9 mantissa bits at HiFi4, RNE (DS41-42)
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=DRAM,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                mesh, mesh_shape=tuple(mesh.shape), dims=(None, None if self.rows else 2)
            ),
        )
        # the fork's scalars (runtime args of one program shared by every layer; fp32 values, exact)
        self.scale = [float(v) for v in scale.float().reshape(-1)]
        self.base = [float(v) for v in base.float().reshape(-1)]

    def partial_row(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """This chip's partial row [1, 1, R, 32]: x @ fn^T (its hidden slice) in columns 0..23, its sum of x^2 in
        column 24 (what ttnn.bringup.ds41.mhc_post(stats_weight=fn_t) emits in the residual's pass, MHC_FUSED=on)."""
        mix = mm.matmul(
            x, self.fn_t, site="hc.fn", dtype=ttnn.float32, compute_kernel_config=self.ckc, memory_config=DRAM
        )
        packed = ttnn.bringup.ds41.mhc_pre_pack(
            mix, x, n=HC, max_grid=nonmm_grid()
        )  # column 24 = this chip's sum of x^2 (exact)
        dealloc(mix)
        return packed

    def collapse_kwargs(self, pre: ttnn.Tensor, rows: int, cols: int, dtype) -> dict:
        """POST_COLLAPSE=on (P.34): the mhc_post(collapse_pre=) arguments that make the previous residual's pass do
        this step's work (fused() with that pass's row, bit for bit): the pre, this step's scalars (the ones fused()
        passes mhc_pre) and its load-time hc / y outputs (FORK_OUT_BUFFERS, the sites fused() writes)."""
        hs, ys = self.out_sites
        self._given = (
            host_alloc.fork_out(self.mesh, hs, (1, 1, rows, HC * (HC + 2)), ttnn.float32),
            host_alloc.fork_out(self.mesh, ys, (1, 1, rows, cols), dtype),
        )
        return dict(
            collapse_pre=pre,
            hc_scale=self.scale,
            hc_base=self.base,
            hc_norm_width=float(HC * self.hidden),
            hc_norm_eps=self.norm_eps,
            hc_eps=self.hc_eps,
            hc_sinkhorn_iters=self.iters,
            hc_output=self._given[0],
            y_output=self._given[1],
            **self.norm_kwargs(),
            **self.feed_kwargs(),
            fast=True,  # P.83: the fork's pipelined program (MHC_POST_FAST, its only value since CU.1)
            # PB.8: the fork's v2 on the fast program (feed landing in the ports' L1, multicast W share, SFPU hc
            # transposes) on every chunk (MHC_POST_V2 / MHC_POST_V2_SINGLE, True their only values since CU.1)
            v2=True,
            **self.tail_kwargs(),
        )

    def tail_kwargs(self) -> dict:
        """MHC_POST_TAIL (MP.2, read per call): the fork's tail_v2 (needs the norm, NORM_IN_MHC) and roots_beyond (the
        roots on free cores past the matmul cap; off inside a gather-hide region, where the op stays on the compute
        sub-device); {} = v1 (PM.1's program)."""
        if self.norm is None or settings.get("MHC_POST_TAIL") != "v2":
            return {}
        return dict(tail_v2=True, roots_beyond=not in_region())

    def feed_kwargs(self) -> dict:
        """FFN_FEED=on (P.36): mhc_post's feed_output / feed_semaphores / feed_num_links / feed_cluster_axis (needs the
        norm: the feed carries the normalized y); {} = off."""
        self.fed = False
        if self.feed is None or self.norm is None:
            return {}
        kw = self.feed()
        self.fed = bool(kw)
        return kw

    def norm_kwargs(self) -> dict:
        """NORM_IN_MHC=on (P.35): mhc_post's norm_weight / norm_eps (the norm's own replicated whole-row weight, [1, 1,
        1, H] fp32 TILE); {} = off."""
        if self.norm is None:
            return {}
        return dict(norm_weight=self.norm.weight, norm_eps=self.norm.eps)

    def collapse_outputs(self, hc: ttnn.Tensor, y: ttnn.Tensor):
        """(hc, y) of a collapse_kwargs call: the kept site objects where given (the op returns new wrappers of their
        buffers, DS41-149)."""
        hco, yo = self._given
        self._given = (None, None)
        return (hc if hco is None else hco), (y if yo is None else yo)

    def fused(self, x: ttnn.Tensor, pre: ttnn.Tensor, row: ttnn.Tensor | None = None):
        """MHC_FUSED=on: (hc [1, 1, R, 24], y [1, 1, R, H/TP]) = this step's coefficients and the collapse
        y = sum_n pre[:, n] x_n with the GIVEN pre (single-pass mHC, DS41-3: the pending / previous sublayer's), from
        one exchange and ONE ttnn.bringup.ds41.mhc_pre(collapse_pre=pre) program. ``row``: this chip's partial row
        when the previous residual already emitted it (mhc_post stats); None = compute it here (matmul + pack).
        Consumes ``row``, not x / pre."""
        if row is None:
            row = self.partial_row(x)
        tp = self.mesh.shape[TP_AXIS]
        partials = {}
        if self.rows:  # OWN_ROWS=on (P.23): the chip's row is the whole row (full-K fp32 sums), nothing to exchange
            red = row
        elif tp > 1:
            # GLUE_FOLD (P.19): ONE all_gather of the chips' fp32 rows over TP -> [1, TP, R, 32]; mhc_pre adds
            # them in mesh-column order on the SFPU (exact fp32: _gather_add's sum; no bf16 RS, no casts)
            red = ccl.all_gather(row, 1, TP_AXIS, site="mhc.row")  # (HOST_ALLOC: load-time output)
            partials = {"partials": tp}
        else:
            red = tp_sum(self.mesh, row)
        if red is not row:
            dealloc(row)
        hs, ys = self.out_sites  # FORK_OUT_BUFFERS=on (P.16): load-time outputs of an in-layer hc / y
        rows = x.shape[-2]
        hco = host_alloc.fork_out(self.mesh, hs, (1, 1, rows, HC * (HC + 2)), ttnn.float32)
        yo = host_alloc.fork_out(self.mesh, ys, (1, 1, rows, x.shape[-1] // HC), x.dtype)
        hc, y = ttnn.bringup.ds41.mhc_pre(
            red,
            x,
            scale=self.scale,
            base=self.base,
            norm_width=float(HC * self.hidden),
            n=HC,
            norm_eps=self.norm_eps,
            hc_eps=self.hc_eps,
            sinkhorn_iters=self.iters,
            collapse_pre=pre,
            hc_output=hco,
            y_output=yo,
            **partials,
            max_grid=nonmm_grid(),
        )
        dealloc(red)
        # (the kept objects: the op returns new wrappers of their buffers, DS41-149)
        return (hc if hco is None else hco), (y if yo is None else yo)

    def __call__(self, x: ttnn.Tensor) -> ttnn.Tensor:
        mix = mm.matmul(
            x, self.fn_t, site="hc.fn", dtype=ttnn.float32, compute_kernel_config=self.ckc, memory_config=DRAM
        )
        packed = ttnn.bringup.ds41.mhc_pre_pack(
            mix, x, n=HC, max_grid=nonmm_grid()
        )  # column 24 = this chip's sum of x^2 (exact)
        dealloc(mix)
        if self.rows:  # OWN_ROWS=on (P.23): whole rows
            red = packed
        else:
            red = tp_sum(self.mesh, packed)
            dealloc(packed)
        hc, _ = ttnn.bringup.ds41.mhc_pre(
            red,
            None,
            scale=self.scale,
            base=self.base,
            norm_width=float(HC * self.hidden),
            n=HC,
            norm_eps=self.norm_eps,
            hc_eps=self.hc_eps,
            sinkhorn_iters=self.iters,
            max_grid=nonmm_grid(),
        )
        dealloc(red)
        return hc


def build_hc(mesh, ck, cfg, layer: int, step: str, rows: bool = False) -> TtHcMixes:
    """step: 'attn_hc' or 'ffn_hc' (checkpoint layers.<layer>.hc_attn_* / hc_ffn_*, fp32). ``rows``: OWN_ROWS (P.23),
    the streams are the chip's own rows with the whole hidden."""
    kind = {"attn_hc": "attn", "ffn_hc": "ffn"}[step]
    p = f"layers.{layer}.hc_{kind}_"
    fn, scale, base = (ck.weight(p + k, torch.float32) for k in ("fn", "scale", "base"))
    return TtHcMixes(mesh, fn, scale, base, cfg.dim, cfg.eps, cfg.hc_eps, cfg.sinkhorn_iters, rows=rows)
