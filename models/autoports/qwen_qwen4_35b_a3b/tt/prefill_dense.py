# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Prefill dense weights read from the decode copy (one copy of every weight in the served config).

Per layer and chunk, before the layer runs, the decode tensors are gathered (kernels/prefill/pf_gather.cpp, tile by
tile, tables built once) into shared scratch tensors in the standard [K, N] TILE layout the prefill matmuls use:
  gdn_in   decode in_proj Matvec (h.mv_in, bf8 [2048, 3088], columns permuted inside tiles: gdn_layout.in_proj_perm)
           -> bf8 scratch -> exact un-permute to bf16 [2048, 3104] (prefill_gather.unpermute_cols)
  gdn_out  decode out_proj FarMatvec (h.mv_out, bf8 [1024, 2048])
  router + sh_gate   decode router Matvec (h.moe.router, bf16 [2048, 257] = W_gate^T | w_sg^T): tiles 0..7 ->
           router [2048, 256], tile 8 -> sh_gate [2048, 32] (column 0 = w_sg)
  sh_gu + sh_dn      the shared expert = slot 256 of the decode experts bank (h.moe.experts.wt, ks 2): its 96 tiles
           per bank -> sh_gu [2048, 256] (gate | up) and sh_dn [128, 2048]
Cost: 4 gathers (~0.18 ms each, fixed-cost dominated) + the un-permute (~0.34 ms) per GDN layer and chunk.

  src = {L: dict(mv_in=h.mv_in, mv_out=h.mv_out, router=h.moe.router, bank=h.moe.experts.wt, bank_experts=257)}
  Prefill(..., dense_src=src)
"""

from __future__ import annotations

import numpy as np

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_gather import (
    NBANKS,
    Gather,
    inv_perm_table,
    unpermute_cols,
    upload_table,
    word,
)

PB = {"bf8": 1088, "bf16": 2048}
DT = {"bf8": ttnn.bfloat8_b, "bf16": ttnn.bfloat16}
NAMES = ("gdn_in", "gdn_out", "router", "sh_gate", "sh_gu", "sh_dn")


def _mv_words(mv, dst_of):
    """matvec tile (k, n) -> (src word in the bank-sharded weight = tensor 0, dst word from dst_of(k, n)); unused
    (padding) tiles of the decode layout are skipped"""
    ts = np.asarray(mv.tile_src, dtype=np.int64)
    nt = mv.nt
    flat = np.nonzero(ts >= 0)[0]
    k, n = flat // nt, flat % nt
    return word(0, ts[flat]), dst_of(k, n)


def shared_expert_words(slot=256, E=257):
    """(src, dst) words: decode experts bank (tensor 0, shard pages E * 96) slot -> sh_gu [2048, 256] (tensor 1,
    tile k * 8 + n) + sh_dn [128, 2048] (tensor 2, tile k * 64 + n)"""
    src, dst = [], []
    for b in range(NBANKS):
        j, h = b % 4, b // 4
        base = b * E * 96 + slot * 96
        for p in range(96):
            src.append(word(0, base + p))
            if p < 32:
                dst.append(word(1, (32 * h + p) * 8 + j))
            elif p < 64:
                dst.append(word(1, (32 * h + p - 32) * 8 + 4 + j))
            else:
                ii = p - 64
                nh, k, n4 = ii // 16, (ii % 16) // 4, ii % 4
                dst.append(word(2, k * 64 + 8 * b + 4 * nh + n4))
    return np.array(src, dtype=np.int64), np.array(dst, dtype=np.int64)


class DenseFromDecode:
    def __init__(self, mesh, src: dict):
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gdn_layout import in_proj_perm

        self.mesh, self.src = mesh, src
        self.g = Gather(mesh)
        self.tabs = {}  # (L, part) -> (table, n entries, page bytes, [(tensor, kind, shard pages)] minus output)
        self.scr = {}
        e8 = lambda shape, dt="bf8": ttnn.empty([1, 1, *shape], DT[dt], ttnn.TILE_LAYOUT, mesh,  # noqa: E731
                                                ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
        self.inv = None
        for L, s in src.items():
            if "mv_in" in s:
                mv = s["mv_in"]
                if "gdn_in" not in self.scr:
                    self.scr["gdn_in"] = e8([mv.kt * 32, mv.nt * 32])
                    self.inv = inv_perm_table(mesh, in_proj_perm(), mv.nt * 32)
                a, b = _mv_words(mv, lambda k, n, nt=mv.nt: word(1, k * nt + n))
                self.tabs[(L, "in")] = (upload_table(mesh, a, b), len(a), PB[mv.wdtype], mv)
            if "mv_out" in s:
                mv = s["mv_out"]
                self.scr.setdefault("gdn_out", e8([mv.kt * 32, mv.nt * 32]))
                a, b = _mv_words(mv, lambda k, n, nt=mv.nt: word(1, k * nt + n))
                self.tabs[(L, "out")] = (upload_table(mesh, a, b), len(a), PB[mv.wdtype], mv)
            if "router" in s:
                mv = s["router"]
                assert mv.nt == 9, mv.nt  # 257 columns: 8 router tiles + the shared gate's tile
                self.scr.setdefault("router", e8([mv.kt * 32, 256], mv.wdtype))
                self.scr.setdefault("sh_gate", e8([mv.kt * 32, 32], mv.wdtype))
                a, b = _mv_words(mv, lambda k, n: np.where(n < 8, word(1, k * 8 + np.minimum(n, 7)), word(2, k)))
                self.tabs[(L, "router")] = (upload_table(mesh, a, b), len(a), PB[mv.wdtype], mv)
            if "bank" in s:
                E = s.get("bank_experts", 257)
                self.scr.setdefault("sh_gu", e8([2048, 256]))
                self.scr.setdefault("sh_dn", e8([128, 2048]))
                a, b = shared_expert_words(E - 1, E)
                self.tabs[(L, "sh")] = (upload_table(mesh, a, b), len(a), 1088, (s["bank"], E))

    def names(self, L):
        s = self.src.get(L, {})
        out = []
        out += ["gdn_in"] if "mv_in" in s else []
        out += ["gdn_out"] if "mv_out" in s else []
        out += ["router", "sh_gate"] if "router" in s else []
        out += ["sh_gu", "sh_dn"] if "bank" in s else []
        return out

    def fill(self, L, w):
        """gather layer L's weights into the scratch tensors and point w[name] at them; returns the tensors to free
        after the layer (the un-permuted gdn_in)"""
        tmp = []
        for part in ("in", "out", "router", "sh"):
            t = self.tabs.get((L, part))
            if t is None:
                continue
            tab, n, pb, src = t
            if part == "in":
                self.g.run(tab, n, pb, [(src.wt, 1, src.shard_tiles), (self.scr["gdn_in"], 0, 1)])
                w["gdn_in"] = unpermute_cols(self.scr["gdn_in"], self.inv)
                tmp.append(w["gdn_in"])
            elif part == "out":
                self.g.run(tab, n, pb, [(src.wt, 1, src.shard_tiles), (self.scr["gdn_out"], 0, 1)])
                w["gdn_out"] = self.scr["gdn_out"]
            elif part == "router":
                self.g.run(tab, n, pb, [(src.wt, 1, src.shard_tiles), (self.scr["router"], 0, 1),
                                        (self.scr["sh_gate"], 0, 1)])  # fmt: skip
                w["router"], w["sh_gate"] = self.scr["router"], self.scr["sh_gate"]
            else:
                bank, E = src
                self.g.run(tab, n, pb, [(bank, 1, E * 96), (self.scr["sh_gu"], 0, 1), (self.scr["sh_dn"], 0, 1)])
                w["sh_gu"], w["sh_dn"] = self.scr["sh_gu"], self.scr["sh_dn"]
        return tmp


class HeadFromDecode:
    """the LM head read from the decode copy (mk/head_stage.py HeadMatvec h.hd.lm, per chip [2048, VCHIP]): the
    last-token logits are computed in `parts` column slices, each gathered into a transient [2048, VCHIP / parts]
    scratch (freed after its matmul), so the prefill holds no second copy of the 0.135 GB/chip weight

      Prefill(..., dense_src={39: dict(lm_head=h.hd.lm), ...})
    """

    def __init__(self, mesh, mv, parts=4):
        self.mesh, self.mv = mesh, mv
        self.g = Gather(mesh)
        ts = np.asarray(mv.tile_src, dtype=np.int64)
        nt = mv.nt
        bounds = np.linspace(0, nt, parts + 1).astype(int)
        self.parts = []
        for n0, n1 in zip(bounds[:-1], bounds[1:]):
            w = n1 - n0
            flat = np.nonzero(ts >= 0)[0]
            k, n = flat // nt, flat % nt
            sel = (n >= n0) & (n < n1)
            a, b = word(0, ts[flat[sel]]), word(1, k[sel] * w + (n[sel] - n0))
            self.parts.append((upload_table(mesh, a, b), len(a), int(n0), int(w)))

    def logits(self, xr, cfg):
        """xr [1, 1, 32, 2048] bf16 (replicated) -> per chip fp32 [1, 1, 32, VCHIP] (column slices concatenated)"""
        mv = self.mv
        outs = []
        for tab, n, n0, w in self.parts:
            scr = ttnn.empty([1, 1, mv.kt * 32, w * 32], DT[mv.wdtype], ttnn.TILE_LAYOUT, self.mesh,
                             ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
            self.g.run(tab, n, PB[mv.wdtype], [(mv.wt, 1, mv.shard_tiles), (scr, 0, 1)])
            outs.append(ttnn.matmul(xr, scr, dtype=ttnn.float32, compute_kernel_config=cfg,
                                    memory_config=ttnn.DRAM_MEMORY_CONFIG))  # fmt: skip
            ttnn.deallocate(scr)
        out = ttnn.concat(outs, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for t in outs:
            ttnn.deallocate(t)
        return out
