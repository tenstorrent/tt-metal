# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Page-level host model of the fused iHC site: what kernels/ihc_site.cpp leaves in every page, computed in torch
on the same page matrices and SFPU units (layout.py), core by core. No device.

It is the kernels' arithmetic written a second time, not a reference: reference/ihc.py is the reference. Its use
is tests/test_ihc_site_host.py, which runs the device cases of tests/test_ihc_site.py against it, so that the
layouts, the decoders and the checks themselves are exercised without the board, for both SFPU lane layouts.
Sums follow the kernels' order where that is cheap (core order, lane sums); everything is rounded to fp32 once per
stage rather than once per instruction, so results agree with the device to rounding, not bit for bit.
"""

from __future__ import annotations

import torch

import ttnn
from models.experimental.hy4_preview.fused.ihc_site import layout
from models.experimental.hy4_preview.fused.ihc_site.op import IhcSite, SiteRef, SiteTable
from models.experimental.hy4_preview.reference.ihc import IHCConfig

PAGE = layout.TILE


class HostTensor:
    """A page matrix standing in for a device tensor."""

    def __init__(self, matrix: torch.Tensor, dtype):
        self.dtype = dtype
        self.m = matrix.to(torch.bfloat16).float() if dtype == ttnn.bfloat16 else matrix.float().clone()

    def store(self, matrix: torch.Tensor):
        self.m = matrix.to(torch.bfloat16).float() if self.dtype == ttnn.bfloat16 else matrix.float().clone()


def _cell(g, h, p):
    return 2 * (2 * h + g) + p


def _face(page, j):
    r, c = 16 * (j // 2), 16 * (j % 2)
    return page[r : r + 16, c : c + 16]


class HostSite(IhcSite):
    """IhcSite with torch page matrices for tensors and this module for programs."""

    def __init__(
        self,
        device=None,
        cfg: IHCConfig = None,
        num_cores=24,
        origin=(0, 0),
        y_dtype=ttnn.float32,
        f_dtype=ttnn.float32,
        lanes=None,
        block_unpack=True,
        root_exchange=None,
        low_unpack=False,
        mm32=False,
        sfpu_proj=True,
        rotate=1,
    ):
        self.device = None
        self.cfg = cfg or IHCConfig()
        self.C, self.K = self.cfg.dim, num_cores
        assert self.C % (128 * num_cores) == 0
        self.px = self.C // 32 // num_cores
        self.py = self.px // 4
        self.y_dtype, self.f_dtype = y_dtype, f_dtype
        self.lanes = lanes or layout.SFPU_LANES
        self.root_exchange = num_cores >= 16 if root_exchange is None else root_exchange
        self.mm32 = mm32
        self.sfpu_proj = sfpu_proj
        self.rotate = rotate  # lane l of a rotated register holds lane (l + rotate) % 8
        self.coef = self._pages(torch.zeros(32, 32 * num_cores), ttnn.float32)
        self.stat = self._pages(torch.zeros(32, 32 * num_cores), ttnn.float32)
        self.dbg = None

    def _pages(self, matrix, dtype):
        return HostTensor(matrix, dtype)

    @staticmethod
    def _matrix(tensor):
        return tensor.m.clone()

    # ------------------------------------------------------------------ programs
    def _get(self, page, unit):
        return layout.unit_get(page, unit, self.lanes).double()

    def _set(self, page, unit, value):
        rows, cols = layout.unit_slices(unit, self.lanes)
        page[rows, cols] = value.to(page.dtype)

    def _post(self, X, F, coef):
        for b in range(self.C // 128):
            for k in range(4):
                t = 4 * b + k
                xp = X[:, 32 * t : 32 * t + 32]
                fp = F[:, 32 * b : 32 * b + 32]
                for g in range(2):
                    for h in range(2):
                        for p in range(2):
                            c = _cell(g, h, p)
                            f = self._get(fp, 8 * k + c)
                            for j in range(4):
                                x = self._get(xp, 8 * j + c)
                                self._set(xp, 8 * j + c, (f * self._get(coef, 2 * (4 + j) + g) + x).float())

    def site_table(self, sites) -> SiteTable:
        w_dtype = self._fn_pages(sites[0][0])[1]
        w = torch.cat([self._fn_pages(fn)[0] for fn, _, _ in sites], dim=1)
        const = torch.cat([layout.const_page(base, scale, self.cfg, self.lanes) for _, base, scale in sites], dim=1)
        return SiteTable(w=HostTensor(w, w_dtype), const=HostTensor(const, ttnn.float32), sites=len(sites))

    def _pre(self, X, params, y: HostTensor, debug: bool):
        K, px = self.K, self.px
        wc = (4 if self.sfpu_proj else 1) * self.C  # columns of one site's fn pages
        if isinstance(params, SiteRef):
            s, t = params.index, params.table
            W = t.w.m[:, s * wc : (s + 1) * wc].double()
            const = t.const.m[:, 32 * s : 32 * s + 32].double()
        else:
            W, const = params.w.m.double(), params.const.m[:, :32].double()
        scratch = [torch.zeros(32, 32, dtype=torch.float64) for _ in range(K)]
        for core in range(K):
            D = torch.zeros(16, 16, dtype=torch.float64)
            acc = [torch.zeros(4, 8, dtype=torch.float64) for _ in range(2)]
            pacc = [[torch.zeros(4, 8, dtype=torch.float64) for _ in range(2)] for _ in range(8)]  # [o][g]
            for t in range(core * px, (core + 1) * px):
                xp = X[:, 32 * t : 32 * t + 32].double()
                for j in range(4):
                    if self.sfpu_proj:
                        wp = W[:, 32 * (4 * t + j) : 32 * (4 * t + j) + 32]
                        for g in range(2):
                            for hp in range(4):
                                x = self._get(xp, 8 * j + _cell(g, hp >> 1, hp & 1))
                                for o in range(8):
                                    pacc[o][g] += x * self._get(wp, 8 * hp + o)
                    else:
                        wp = W[:, 32 * t : 32 * t + 32]
                        # mm32: the product's faces 0 and 3 are B00 A00 + B01 A10 and B10 A01 + B11 A11
                        D += _face(xp, j) @ _face(wp, (0, 2, 1, 3)[j] if self.mm32 else j)
                    for g in range(2):
                        for hp in range(4):
                            acc[g] += self._get(xp, 8 * j + _cell(g, hp >> 1, hp & 1)) ** 2
            s = scratch[core]
            s[:16, :16] = D.float()
            for g in range(2):
                self._set(s, 16 + g, acc[g].float())
                if self.sfpu_proj:
                    mix = torch.stack([pacc[o][g].sum(1) for o in range(8)], dim=1)  # [4 rows, 8 outputs]
                else:
                    mix = self._get(s, _cell(g, 0, 0)) + self._get(s, _cell(g, 1, 1))
                self._set(s, 8 + 2 * g, mix.float())
                self._set(s, 8 + 2 * g + 1, acc[g].float())
        coef = torch.zeros(32, 32)
        for g in range(2):
            m = sum(self._get(scratch[k], 8 + 2 * g) for k in range(K))
            ss = sum(self._get(scratch[k], 8 + 2 * g + 1) for k in range(K)).sum(1, keepdim=True).expand(4, 8)
            rs = torch.rsqrt(ss * self._get(const, layout.CONST_INV_N) + self._get(const, layout.CONST_NORM_EPS))
            mix = (m * rs).float().double()
            z = mix * self._get(const, layout.CONST_SCALE) + self._get(const, layout.CONST_BASE)
            gg = (torch.sigmoid(z) * self._get(const, layout.CONST_GAIN) + self._get(const, layout.CONST_EPS)).float()
            for core in range(K):
                self._set(scratch[core], 24 + g, mix.float())
                self._set(scratch[core], 26 + g, gg)
            if self.root_exchange:
                self._set(coef, 16 + g, mix.float())
                self._set(coef, 18 + g, gg)
            for o in range(8):
                v = (gg.double() * self._get(const, layout.CONST_LANE + o)).sum(1, keepdim=True).expand(4, 8)
                self._set(coef, 2 * o + g, v.float())
        self.coef.store(coef.repeat(1, K))
        Y = torch.zeros(32, self.C // 4)
        for core in range(K):
            accy = [torch.zeros(4, 8, dtype=torch.float64) for _ in range(2)]
            for b in range(core * self.py, (core + 1) * self.py):
                yp = Y[:, 32 * b : 32 * b + 32]
                for k in range(4):
                    t = 4 * b + k
                    xp = X[:, 32 * t : 32 * t + 32]
                    for g in range(2):
                        for hp in range(4):
                            c = _cell(g, hp >> 1, hp & 1)
                            v = sum(self._get(xp, 8 * j + c) * self._get(coef, 2 * j + g) for j in range(4)).float()
                            self._set(yp, 8 * k + c, v)
                            accy[g] += v.double() ** 2
            for g in range(2):
                self._set(scratch[core], 18 + g, accy[g].float())
        y.store(Y)
        stat = torch.zeros(32, 32 * K)
        for g in range(2):
            s = sum(self._get(scratch[k], 18 + g) for k in range(K)).sum(1, keepdim=True).expand(4, 8)
            v = torch.rsqrt(s * self._get(const, layout.CONST_INV_C) + self._get(const, layout.CONST_NORM_EPS))
            self._set(stat[:, :32], 2 * g, v.float())
        self.stat.store(stat)
        if debug:
            self.dbg = HostTensor(torch.cat([s.float() for s in scratch], dim=1), ttnn.float32)

    def pre(self, streams, params, y=None, stop_after=0, debug=False):
        y = y if y is not None else self.empty_rows()
        self._pre(streams.m, params, y, debug)
        return y

    def post(self, streams, f):
        X = streams.m.clone()
        self._post(X, f.m.double(), self.coef.m[:, :32].double())
        streams.m = X
        return streams

    def post_pre(self, streams, f, params, y=None, stop_after=0, debug=False):
        self.post(streams, f)
        return self.pre(streams, params, y, debug=debug)

    # ------------------------------------------------------------------ norm_out, the DFly2 row scalar
    def norm_out(self, y: HostTensor, gamma: torch.Tensor) -> HostTensor:
        """The norm of program(norm_out=...) on the rows pages of ``y`` with the statistic of the last pre (core 0's
        statistic page): x = (y * s) * gamma per element in fp32, packed as BF16 (the packer rounds a tie away from
        zero: fused/collective to_bf16). Returns the xn tensor (the BF16 values as fp32)."""
        from models.experimental.hy4_preview.fused.collective.collective import to_bf16

        stat = layout.stat_from_page(self.stat.m[:, :32])
        g = layout.rows_to_pages(gamma.float().reshape(1, -1).expand(layout.ROWS, -1))
        s = layout.rows_to_pages(stat.reshape(-1, 1).expand(-1, self.C))
        return HostTensor(to_bf16((y.m.float() * s) * g, "away"), ttnn.bfloat16)

    def rs_stat(self, xn: HostTensor) -> torch.Tensor:
        """program(rs_stat=True)'s RS-stat on the xn pages the site handed over: every core's lane sums of x^2 per
        token-row group and lane (its rows pages in order, the 16 cells of a group per page), the K partials summed
        on the root in core order, the 8 lanes summed (hsum8), s = rsqrt(sum * (1 / C) + norm eps) with the
        constants page's fp32 values; s goes into face 1 of every core's statistic page (face 0 kept). Returns s [8]."""
        X = xn.m.double()
        parts = []
        for core in range(self.K):
            acc = [torch.zeros(4, 8, dtype=torch.float64) for _ in range(2)]
            for b in range(core * self.py, (core + 1) * self.py):
                xp = X[:, 32 * b : 32 * b + 32]
                for g in range(2):
                    for k in range(4):
                        for hp in range(4):
                            acc[g] += self._get(xp, 8 * k + _cell(g, hp >> 1, hp & 1)) ** 2
            parts.append([a.float().double() for a in acc])
        inv_c = torch.tensor(1.0 / self.C, dtype=torch.float32).double()
        eps = torch.tensor(self.cfg.norm_eps, dtype=torch.float32).double()
        s = torch.zeros(layout.ROWS)
        for g in range(2):
            total = sum(p[g] for p in parts).float().double().sum(1)  # [4 rows]
            s[4 * g : 4 * g + 4] = torch.rsqrt(total * inv_c + eps).float()
        stat = self.stat.m.clone()
        for core in range(self.K):
            stat[: layout.ROWS, 32 * core + 16 : 32 * core + 32] = s.reshape(-1, 1).expand(-1, 16)
        self.stat.store(stat)
        return s

    def rs_to_torch(self, T: int = layout.ROWS, core: int = 0) -> torch.Tensor:
        return self.stat.m[: layout.ROWS, 32 * core + IhcSite.RS_COLUMN][:T].clone()

    def rs_scale(self, f: HostTensor, out_dtype=ttnn.bfloat16) -> HostTensor:
        """rs_scale_program: F [rows pages] * s of its token row (face 1 of the statistic page), fp32, packed in the
        output's format (BF16: ties away from zero, the packer's rounding). Returns the output's pages."""
        from models.experimental.hy4_preview.fused.collective.collective import to_bf16

        s = self.rs_to_torch()
        v = f.m.float() * layout.rows_to_pages(s.reshape(-1, 1).expand(-1, self.C))
        if out_dtype == ttnn.bfloat16:
            return HostTensor(to_bf16(v, "away"), ttnn.bfloat16)
        return HostTensor(v, ttnn.float32)

    def probe(self, page, const):
        out, stat = torch.zeros(32, 32), torch.zeros(32, 32)
        a = layout.unit_get(page, 0, self.lanes)
        self._set(out, 0, a)
        self._set(out, 1, torch.roll(a, -self.rotate, dims=1))
        self._set(out, 2, layout.unit_get(page, 1, self.lanes))
        self._set(out, 3, a.double().sum(1, keepdim=True).expand(4, 8).float())
        self._set(out, 4, 4.0 * a)
        self._set(out, 5, layout.unit_get(const, 0, self.lanes))
        self._set(out, 6, a.double().rsqrt().float())
        self._set(out, 7, torch.sigmoid(a.double()).float())
        for u in (8, 9, 10):
            self._set(out, u, a)
        self._set(stat, 0, a)
        self._set(stat, 1, layout.unit_get(const, 1, self.lanes))
        return out, stat
