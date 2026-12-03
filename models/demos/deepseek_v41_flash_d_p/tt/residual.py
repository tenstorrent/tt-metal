# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 mHC residual (attn_residual / ffn_residual; reference/ds41_ref.py:hc_post, inference Block.hc_post)
on the SP x TP mesh, fp32:

    out stream k = post[:, k] * y + sum_j comb[:, j, k] * x_j          (j = input stream, k = output stream)

mixes = [pre 4 | post 4 | comb 16 row-major (j, k)] (tt/mhc.py:TtHcMixes), so post_k is column 4 + k and comb[j, k]
is column 8 + 4 j + k. That is ttnn.bringup.ds41.mhc_post's DEFAULT (comb applied transposed: X'_k = post_k F +
sum_j comb[j n + k] X_j), unlike xing40 (comb_transposed=False).

Per chip (r, c): x [1, 1, S/SP, 4 x H/TP] fp32 streams (tt/layout.py, stream-major), mixes [1, 1, S/SP, 24] fp32
(row-split, replicated over TP), y [1, 1, S/SP, H/TP] fp32 (attn_out: rows over SP, hidden columns over TP) ->
[1, 1, S/SP, 4 x H/TP] fp32. Every chip mixes its own rows and hidden columns: no collective, no weight, no host work.

The mix is ttnn.bringup.ds41.mhc_post in one program (fp32 weighted sum in SFPU registers; no FPU reads, K-30 does not
apply), reading post / comb from the packed mixes (GLUE_FOLD, P.19: post_col=n, comb_col=2n, no slices).
"""

from __future__ import annotations

import ttnn

from . import host_alloc
from .ccl import dealloc
from .common import DRAM
from .cores import max_grid, nonmm_grid, sub_cores
from .layout import HC


class TtHcResidual:
    """Call with (x streams [1, 1, R, n x w] fp32, mixes [1, 1, R, >= (2 + n) n] fp32, y [1, 1, R, w] fp32); returns
    the new streams [1, 1, R, n x w] fp32. Consumes no input."""

    def __init__(self, n: int = HC):
        self.n = n
        # FORK_OUT_BUFFERS=on (P.16, tt/host_alloc.reserve_forks): fused()'s stats row / partials scratch sites
        self.out_sites = (None, None)
        # LEAN_PY=on (P.66, tt/host_alloc.reserve_forks): _collapse's stats row, which nothing reads on that path, into
        # one load-time buffer when out_sites names no row site (ffn_residual's: its row would be read by the next
        # layer on the non-collapse path)
        self.dead_row_site = None
        self._scratch_shapes: dict = {}

    def __call__(self, x: ttnn.Tensor, mix: ttnn.Tensor, y: ttnn.Tensor) -> ttnn.Tensor:
        n = self.n
        # y bf16: the attention's bf16 reduce-scatter result under ATTN_GLUE=on (P.15); mhc_post reads it as is
        # x bf16: BF16_ACTIVATIONS=on (P.20), the new streams written bf16 by mhc_post (one rounding of the fp32 mix)
        assert x.dtype in (ttnn.float32, ttnn.bfloat16) and mix.dtype == ttnn.float32, (x.dtype, mix.dtype)
        assert y.dtype in (ttnn.float32, ttnn.bfloat16), y.dtype
        rows, w = x.shape[-2], y.shape[-1]
        assert x.shape[-1] == n * w and mix.shape[-2] == rows and y.shape[-2] == rows, (x.shape, mix.shape, y.shape)
        assert mix.shape[-1] >= (2 + n) * n, mix.shape
        return ttnn.bringup.ds41.mhc_post(
            y, x, mix, mix, post_col=n, comb_col=2 * n, max_grid=nonmm_grid()
        )  # P1.6d: no matmul (no stats)

    def fused(self, x: ttnn.Tensor, mix: ttnn.Tensor, y: ttnn.Tensor, hc=None, collapse: bool = False):
        """MHC_FUSED=on (tt/model.py): the new streams, and, when ``hc`` (the tt/mhc.py:TtHcMixes that reads them
        next) is given, that step's partial row [1, 1, R, 32] (x' @ fn^T + sum x'^2), emitted by the same mhc_post
        pass (stats_weight); (streams, row or None). The pending pre stays the caller's (the whole mixes).
        ``collapse`` (POST_COLLAPSE=on, P.34; the caller checked the setting's conditions): ``row`` is that step's
        finished (hc, y) instead: the same pass collapses the new bf16 streams with this residual's own pre (the
        mixes' columns 0..n-1: the next step collapses with it, DS41-3) and runs the step's Sinkhorn on the row
        (mhc_post collapse_pre=; = hc.fused(x', mix, row) bit for bit)."""
        if hc is None:
            return TtHcResidual.__call__(self, x, mix, y), None
        if collapse and x.dtype == ttnn.bfloat16 and y.dtype == ttnn.bfloat16:
            return self._collapse(x, mix, y, hc)
        rows = x.shape[-2]
        n = self.n
        ro = so = None
        if self.out_sites[1] is not None:  # FORK_OUT_BUFFERS=on (P.16): the stats row / scratch's load-time outputs
            ro = host_alloc.fork_out(hc.mesh, self.out_sites[0], (1, 1, rows, 32), ttnn.float32)
            so = host_alloc.fork_out(
                hc.mesh, self.out_sites[1], self._scratch(hc.mesh, rows, y.shape[-1]), ttnn.float32
            )
        # GLUE_FOLD (P.19): the packed mixes and a bf16 y as they are
        out, row = ttnn.bringup.ds41.mhc_post(
            y,
            x,
            mix,
            mix,
            stats_weight=hc.fn_t,
            compute_kernel_config=hc.post_cfg,
            post_col=n,
            comb_col=2 * n,
            stats_output=ro,
            stats_scratch=so,
            max_grid=max_grid(),
        )
        return out, (row if ro is None else ro)  # (the kept object, DS41-149)

    def _collapse(self, x, mix, y, hc):
        """POST_COLLAPSE=on: (X', (hc, y_next)) from one mhc_post(collapse_pre=mix) pass (GLUE_FOLD's packed mixes)."""
        rows, n = x.shape[-2], self.n
        ro = so = None
        if self.out_sites[1] is not None:  # FORK_OUT_BUFFERS=on (P.16): the stats row / scratch's load-time outputs
            ro = host_alloc.fork_out(hc.mesh, self.out_sites[0], (1, 1, rows, 32), ttnn.float32)
            so = host_alloc.fork_out(
                hc.mesh, self.out_sites[1], self._scratch(hc.mesh, rows, y.shape[-1]), ttnn.float32
            )
        if ro is None and self.dead_row_site is not None:
            ro = host_alloc.fork_out(hc.mesh, self.dead_row_site, (1, 1, rows, 32), ttnn.float32)
        out, row, h, yn = ttnn.bringup.ds41.mhc_post(
            y,
            x,
            mix,
            mix,
            stats_weight=hc.fn_t,
            compute_kernel_config=hc.post_cfg,
            post_col=n,
            comb_col=2 * n,
            stats_output=ro,
            stats_scratch=so,
            max_grid=max_grid(),
            **hc.collapse_kwargs(mix, rows, y.shape[-1], x.dtype),
        )
        if ro is None:  # (the stats row: nothing reads it on this path)
            dealloc(row)
        return out, hc.collapse_outputs(h, yn)

    def _scratch(self, mesh, rows: int, cols: int):
        key = (rows, cols)
        s = self._scratch_shapes.get(key)
        if s is None:
            s = self._scratch_shapes[key] = tuple(host_alloc.post_scratch_shape(mesh, rows, cols))
        return s


class TtHcFfnResidual(TtHcResidual):
    """ffn_residual: the same mix with ffn_hc's mixes, plus the pending pre for the next layer (DS41-3): ffn_hc's
    pre, mixes[:, 0:n], its own [1, 1, R, n] fp32 tensor (row-split, TP-replicated). Call with (h_mid streams, ffn_hc
    mixes, mlp_out); returns (out streams [1, 1, R, n x w] fp32, pre [1, 1, R, n] fp32). The [S, 4H + 4] packing is
    only the harness boundary's (hooks._ffn_residual_host_fn); on the device the two stay separate."""

    def __call__(self, x: ttnn.Tensor, mix: ttnn.Tensor, y: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        out = super().__call__(x, mix, y)
        pre = ttnn.slice(
            mix, [0, 0, 0, 0], [1, 1, mix.shape[-2], self.n], memory_config=DRAM, sub_core_grids=sub_cores(mix)
        )
        return out, pre


def build_residual(cfg, step: str = "attn_residual") -> TtHcResidual:
    if step == "ffn_residual":
        return TtHcFfnResidual(n=cfg.hc)
    return TtHcResidual(n=cfg.hc)
