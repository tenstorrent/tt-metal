# SPDX-License-Identifier: Apache-2.0
"""Prefill for Qwen4-35B-A3B on a 1x2 mesh (TP=2), ttnn ops, writing the DESIGN.md decode state formats.

One call prefills tokens[0:T] of one user (state slot `slot`) at absolute positions p0 .. p0+T-1, continuing from
the state already in the slot (p0 = 0 starts fresh). Long calls are cut into internal chunks of at most
`max_chunk` tokens; each chunk reads and writes the persistent state, so a call split anywhere gives the same
result as one call. Returns the last token's logits (fp32 [vocab]) or, with all_logits=True (tests), every row's.

Frame: the rows of a chunk are its new tokens, padded to a multiple of 32 by repeating the last token (padded rows
are finite junk: they never reach a state; GDN pad rows run with g = beta = 0, which leaves the recurrence exactly
unchanged). QSA works in a frame starting at the 64-aligned block start a0 <= p0: K/V/raw-key rows [a0, p0) are
read back from the paged caches, query rows [a0, p0) are zero and dropped.

Host work per chunk: token embedding and the PLE n-gram ids/table lookup (tables stay on the host), RoPE cos/sin,
and the MoE token grouping (one readback of the top-8 ids and weights per layer).
"""

from __future__ import annotations

import math
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch

import ttnn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "reference"))
sys.path.insert(0, HERE)
from qwen4_ref import Qwen4Ref, ngram_ids, rope_cos_sin  # noqa: E402
from weights import TP, Qwen4Weights  # noqa: E402

sys.path.insert(0, os.path.join(HERE, "..", "..", "..", ".."))  # tt-metal root (models.demos helpers)
from prefill_combine import PrefillCombine  # noqa: E402
from prefill_conv import PrefillConv  # noqa: E402
from prefill_hc import PrefillHC  # noqa: E402
from prefill_moe import PrefillMoE, route_layout  # noqa: E402

BF16, FP32, BFP8 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
DRAM = ttnn.DRAM_MEMORY_CONFIG
BLOCK = 64  # paged KV block size
NEG = -1.0e4  # additive mask value for unselected keys (finite: every row keeps a finite max in its first K chunk)


def ceil_to(x, m):
    return (x + m - 1) // m * m


# ----------------------------------------------------------------------------------------------------------------
# Persistent state (DESIGN.md formats, per chip)
# ----------------------------------------------------------------------------------------------------------------


class Qwen4State:
    """Per-chip persistent decode state.

    gdn_rec[li]  [32, 16, 128, 128] fp32 TILE     (slot, local v head, k, v)
    gdn_conv[li] [3, 1, 32, 4096] bf16 TILE       (== DESIGN [3, 32 slots, 4096] with a unit head dim, so that
                                                   ttnn.update_cache can write one slot row in place)
    k[li], v[li] [num_blocks, 1, 64, 256] bf16    (local kv head; K post k_norm + RoPE, V raw)
    idx_raw[li]  [num_blocks, 1, 64, 128] bf16    (replicated)
    idx_comp[li] [num_blocks, 1, 16, 128] bf16    (replicated; TILE pads the 16 rows of a block to 32)
    ple_conv     [9, 1, 32, 8192] bf16 TILE       (layer 1; == DESIGN [9, 32 slots, 8192])
    ple_ctx      host: slot -> last 2 token ids
    page_table   host int32 [32, max_blocks]
    """

    def __init__(self, mesh, cfg, num_blocks, max_blocks_per_user, slots=32):
        self.mesh, self.cfg, self.num_blocks, self.slots = mesh, cfg, num_blocks, slots
        z = lambda shape, dt: ttnn.zeros(shape, dtype=dt, layout=TILE, device=mesh, memory_config=DRAM)  # noqa: E731
        nv = cfg.lv_heads // TP
        cd = (2 * cfg.lk_heads * cfg.lk_dim + cfg.lv_heads * cfg.lv_dim) // TP
        self.gdn_rec, self.gdn_conv, self.k, self.v, self.idx_raw, self.idx_comp = {}, {}, {}, {}, {}, {}
        for li, lt in enumerate(cfg.layer_types):
            if lt == "linear_attention":
                self.gdn_rec[li] = z([slots, nv, cfg.lk_dim, cfg.lv_dim], FP32)
                self.gdn_conv[li] = z([cfg.lconv - 1, 1, slots, cd], BF16)
            else:
                self.k[li] = z([num_blocks, 1, BLOCK, cfg.head_dim], BF16)
                self.v[li] = z([num_blocks, 1, BLOCK, cfg.head_dim], BF16)
                self.idx_raw[li] = z([num_blocks, 1, BLOCK, cfg.idx_dim], BF16)
                self.idx_comp[li] = z([num_blocks, 1, BLOCK // cfg.idx_ratio, cfg.idx_dim], BF16)
        self.ple_conv = {
            li: z([(cfg.ple_conv_k - 1) * cfg.ngram_size, 1, slots, cfg.hc * cfg.hidden], BF16) for li in cfg.ple_layers
        }
        self.ple_ctx = {}
        self.page_table = np.zeros((slots, max_blocks_per_user), dtype=np.int32)


# ----------------------------------------------------------------------------------------------------------------
# Prefill
# ----------------------------------------------------------------------------------------------------------------


class Timers:
    def __init__(self, mesh, enabled):
        self.mesh, self.enabled = mesh, enabled
        self.t = defaultdict(float)
        self.n = defaultdict(int)
        self._k, self._t0 = None, None

    def __call__(self, key):
        if not self.enabled:
            return
        ttnn.synchronize_device(self.mesh)
        now = time.perf_counter()
        if self._k is not None:
            self.t[self._k] += now - self._t0
            self.n[self._k] += 1
        self._k, self._t0 = key, now

    def stop(self):
        self(None)
        self._k = None


class Qwen4Prefill:
    def __init__(
        self, mesh, weights: Qwen4Weights, state: Qwen4State, ref: Qwen4Ref | None = None, max_chunk=4096, timers=False
    ):
        self.mesh, self.W, self.S, self.cfg = mesh, weights, state, weights.cfg
        self.ref = ref if ref is not None else Qwen4Ref(cache_dense=False)  # host tables only (embed, PLE)
        self.max_chunk = max_chunk
        self.T = Timers(mesh, timers)
        arch = mesh.arch()
        cc = ttnn.init_device_compute_kernel_config
        # bf16 activations x bfp8 weights: HiFi2 truncates the activation mantissa to 7 bits (measured gain 0.9974
        # per matmul); HiFi3 is exact for this pair (gain 1.0000).
        self.fidelity = os.environ.get("QWEN4_PF_FIDELITY", "HiFi3")
        self.cc_mm = cc(
            arch,
            math_fidelity=getattr(ttnn.MathFidelity, self.fidelity),
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self.cc_hi = cc(
            arch,
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self.cc_norm = cc(
            arch,
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        self.cc_sdpa = cc(
            arch,
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        self.rep = ttnn.ReplicateTensorToMesh(mesh)
        self._gdn_consts = self._make_gdn_consts()
        self._sm_cfg = {}
        self._consts = {}
        self.dbg = None  # dict -> intermediates are kept for tests
        # exact-state GDN scan: measured o gain 0.9965 vs 0.9955, state rel err 0.0037 vs 0.0043 (layer 0)
        self.gdn_exact_state = os.environ.get("QWEN4_PF_GDN_EXACT", "1") == "1"
        # HC as custom programs (tt/prefill_hc.py) with QWEN4_PF_HC=1 (default after validation)
        self.hcp = PrefillHC(mesh, self.cfg, self.cfg.eps) if os.environ.get("QWEN4_PF_HC", "0") == "1" else None
        # routed experts as one program per layer (tt/prefill_moe.py) with QWEN4_PF_MOEK=1
        self.combk = PrefillCombine(mesh, self.cfg.topk) if os.environ.get("QWEN4_PF_COMBK", "0") == "1" else None
        self.moek = PrefillMoE(mesh) if os.environ.get("QWEN4_PF_MOEK", "0") == "1" else None
        # GDN conv + silu as one program (tt/prefill_conv.py) with QWEN4_PF_CONVK=1
        c = self.cfg
        self.convk = (
            PrefillConv(mesh, c.lk_heads // TP * c.lk_dim // 32, c.lv_heads // TP * c.lv_dim // 32)
            if os.environ.get("QWEN4_PF_CONVK", "0") == "1"
            else None
        )
        self._prep_weights()

    # -- small helpers ---------------------------------------------------------------------------------------
    def up(self, t, dtype=BF16, layout=TILE):
        return ttnn.from_torch(
            t.contiguous(), dtype=dtype, layout=layout, device=self.mesh, mesh_mapper=self.rep, memory_config=DRAM
        )

    def _make_gdn_consts(self):
        c = 32
        eye = torch.eye(c)
        tril = torch.tril(torch.ones(c, c))
        ones = torch.ones(c, c)
        ii, jj = torch.arange(32)[:, None], torch.arange(32)[None, :]
        lo_i, lo_j = ii < 16, jj < 16
        masks = torch.cat([(lo_i & lo_j).float(), (~lo_i & ~lo_j).float(), (~lo_i & lo_j).float()], 1)
        return tuple(self.up(t.reshape(1, 1, *t.shape).float(), FP32) for t in (eye, tril, ones, masks))

    def _prep_weights(self):
        """Prefill-side views of the DESIGN tensors (no copies of large weights)."""
        c = self.cfg
        for li, lw in self.W.layers.items():
            if lw.kind == "gdn":
                a = lw.attn
                a["taps"] = self._rows(a["conv_taps"], 4)
                a["negA_r"] = self._rows(a["neg_A"], 1, 16)[0]
                a["dtb_r"] = self._rows(a["dt_bias"], 1, 16)[0]
            lw.moe["Wegu4"] = ttnn.reshape(lw.moe["Wegu"], [1, c.n_experts, c.hidden, 2 * (c.moe_inter // TP)])
            lw.moe["Wed4"] = ttnn.reshape(lw.moe["Wed"], [1, c.n_experts, c.moe_inter // TP, c.hidden])
            if lw.ple is not None:
                p = lw.ple
                p["taps"] = self._rows(p["conv_taps"], 4)

    def _rows(self, t, n, width=None):
        """First n rows of a 2D TILE tensor as n separate [1, W] TILE tensors (broadcast operands)."""
        w = width or t.shape[-1]
        r = ttnn.to_layout(t, RM)
        return [ttnn.to_layout(ttnn.slice(r, [k, 0], [k + 1, w]), TILE) for k in range(n)]

    def rows_rm(self, t_rm, r0, r1):
        """Rows [r0, r1) of a 4D ROW_MAJOR tensor [1, 1, R, W]."""
        s = list(t_rm.shape)
        return ttnn.slice(t_rm, [0, 0, r0, 0], [s[0], s[1], r1, s[3]])

    def cols(self, t, c0, c1):
        s = list(t.shape)
        return ttnn.slice(t, [0] * (len(s) - 1) + [c0], s[:-1] + [c1])

    def mm(self, a, w, dtype=BF16, cc=None):
        return ttnn.matmul(a, w, dtype=dtype, memory_config=DRAM, compute_kernel_config=cc or self.cc_mm)

    def norm(self, x, gamma, eps=None):
        return ttnn.rms_norm(
            x, epsilon=eps or self.cfg.eps, weight=gamma, compute_kernel_config=self.cc_norm, memory_config=DRAM
        )

    def allreduce(self, x):
        return ttnn.all_reduce(x, cluster_axis=1, topology=ttnn.Topology.Linear, memory_config=DRAM)

    def chip0(self, t):
        return ttnn.to_torch(ttnn.get_device_tensors(t)[0])

    # -- hyper-connection --------------------------------------------------------------------------------------
    def hc_mix(self, hc, h, with_inject=True):
        c = self.cfg
        H = c.hidden
        self.T("hc_norm")
        xn = ttnn.concat([self.norm(self.cols(h, s * H, (s + 1) * H), hc.nw_s[s]) for s in range(c.hc)], dim=-1)
        self.T("hc_Wd")
        d = self.mm(ttnn.typecast(xn, BF16), hc.Wd, dtype=FP32)  # [.., 288]
        self.T("hc_Wu")
        g = ttnn.silu(ttnn.multiply(self.cols(d, 0, c.hc_lowrank), 1.0 / c.hc))
        gu = ttnn.sigmoid(self.mm(ttnn.typecast(g, BF16), hc.Wu, dtype=FP32))
        self.T("hc_prod")
        prod = ttnn.multiply(gu, xn)
        mixed = self.cols(prod, 0, H)
        for s in range(1, c.hc):
            mixed = ttnn.add(mixed, self.cols(prod, s * H, (s + 1) * H))
        mixed = ttnn.multiply(mixed, 1.0 / c.hc)
        inj = None
        if with_inject:
            inj = ttnn.multiply(ttnn.sigmoid(ttnn.multiply(self.cols(d, 256, 288), 1.0 / c.hc)), 2.0)  # [.., 32]
        return mixed, inj

    def hc_combine(self, h, y, inj):
        self.T("hc_combine")
        c = self.cfg
        H = c.hidden
        inj_rm = ttnn.to_layout(inj, RM)
        parts = []
        for s in range(c.hc):
            w = ttnn.to_layout(self.cols(inj_rm, s, s + 1), TILE)
            parts.append(ttnn.add(self.cols(h, s * H, (s + 1) * H), ttnn.multiply(y, w)))
        return ttnn.concat(parts, dim=-1)

    # -- depthwise causal conv over time with a state of the previous rows ---------------------------------------
    def tconv(self, x, prev_rm, taps, dil, T, nstate):
        """x [1,1,Tp,C] fp32 TILE; prev_rm [1,1,nstate,C] fp32 RM (oldest first); taps: K x [1, C] fp32.
        Returns conv [1,1,Tp,C] fp32 TILE (pre-activation) and the new state rows [1,1,nstate,C] RM."""
        Tp = x.shape[2]
        hist = ttnn.concat([prev_rm, ttnn.to_layout(x, RM)], dim=2)  # [1,1,nstate+Tp,C]
        out = None
        for k, w in enumerate(taps):
            sh = ttnn.to_layout(self.rows_rm(hist, k * dil, k * dil + Tp), TILE)
            term = ttnn.multiply(sh, w)
            out = term if out is None else ttnn.add(out, term)
        new_state = self.rows_rm(hist, T, T + nstate)
        return out, new_state

    def read_slot_rows(self, st, slot, fresh):
        """State [n, 1, 32, C] bf16 TILE -> rows of `slot` as [1, 1, n, C] fp32 RM (zeros when fresh)."""
        n, C = st.shape[0], st.shape[-1]
        if fresh:
            return self.up(torch.zeros(1, 1, n, C), FP32, RM)
        r = ttnn.to_layout(ttnn.typecast(st, FP32), RM)  # [n,1,32,C]
        r = ttnn.slice(r, [0, 0, slot, 0], [n, 1, slot + 1, C])
        return ttnn.reshape(r, [1, 1, n, C])

    def write_slot_rows(self, st, rows_rm, slot):
        """rows_rm [1, 1, n, C] RM -> state[:, 0, slot, :] (state [n, 1, 32, C] bf16 TILE), written in place:
        where(row == slot, rows, state) over the whole (small) state tensor, then ttnn.copy into its buffer."""
        n, C = st.shape[0], st.shape[-1]
        key = ("slotmask", n, C, slot)
        if key not in self._consts:
            m = torch.zeros(n, 1, 32, C)
            m[:, :, slot, :] = 1.0
            self._consts[key] = self.up(m, BF16)
        r = ttnn.repeat(ttnn.reshape(rows_rm, [n, 1, 1, C]), ttnn.Shape([1, 1, 32, 1]))
        r = ttnn.typecast(ttnn.to_layout(r, TILE), BF16)
        new = ttnn.where(self._consts[key], r, st)
        ttnn.copy(new, st)

    # -- PLE -----------------------------------------------------------------------------------------------------
    def ple(self, li, p, h, emb, T, slot, fresh):
        c = self.cfg
        H = c.hidden
        key = self.mm(emb, p["Wk"], dtype=FP32)  # [1,1,Tp,8192]
        val = self.mm(emb, p["Wv"], dtype=FP32)  # [1,1,Tp,2048]
        gv, cin = [], []
        for s in range(c.hc):
            kn = self.norm(self.cols(key, s * H, (s + 1) * H), p["norm_key_s"][s])
            qn = self.norm(self.cols(h, s * H, (s + 1) * H), p["norm_query_s"][s])
            d = ttnn.multiply(ttnn.sum(ttnn.multiply(kn, qn), dim=-1, keepdim=True), 1.0 / math.sqrt(H))  # [..,1]
            gate = ttnn.multiply(ttnn.sqrt(ttnn.clamp(ttnn.abs(d), min=1e-6)), ttnn.sign(d))
            g = ttnn.multiply(val, ttnn.sigmoid(gate))
            gv.append(g)
            cin.append(self.norm(g, p["norm_conv_s"][s]))
        gv = ttnn.concat(gv, dim=-1)
        cin = ttnn.concat(cin, dim=-1)
        st = self.S.ple_conv[li]
        nstate = st.shape[0]
        prev = self.read_slot_rows(st, slot, fresh)
        conv, new_rows = self.tconv(cin, prev, p["taps"], c.ngram_size, T, nstate)
        self.write_slot_rows(st, new_rows, slot)
        return ttnn.add(ttnn.add(h, gv), ttnn.silu(conv))

    # -- GDN -------------------------------------------------------------------------------------------------------
    def gdn(self, li, a, xa, T, slot, fresh, rowmask):
        c = self.cfg
        Tp = xa.shape[2]
        nk, nv = c.lk_heads // TP, c.lv_heads // TP
        kd = nk * c.lk_dim
        vd = nv * c.lv_dim
        y = self.mm(xa, a["Wqkvzab"], dtype=FP32)  # [1,1,Tp,6176]
        z = self.cols(y, 2 * kd + vd, 2 * kd + 2 * vd)
        ab = ttnn.to_layout(self.cols(y, 2 * kd + 2 * vd, 2 * kd + 2 * vd + 2 * nv), RM)  # [1,1,Tp,32] b|a
        b = ttnn.to_layout(self.cols(ab, 0, nv), TILE)
        aa = ttnn.to_layout(self.cols(ab, nv, 2 * nv), TILE)
        beta = ttnn.multiply(ttnn.sigmoid(b), rowmask)
        g = ttnn.multiply(
            ttnn.multiply(ttnn.softplus(ttnn.add(aa, a["dtb_r"]), beta=1.0, threshold=20.0), a["negA_r"]), rowmask
        )
        prev = self.read_slot_rows(self.S.gdn_conv[li], slot, fresh)
        if self.convk is not None:
            C = 2 * kd + vd
            pt = self.convk.zero_prev if fresh else self.convk.prev_tile(prev)
            q, k, v = self.convk.run(y, pt, self.convk.taps_full(li, a["conv_taps"]))
            # new conv state = last 3 rows of [prev; x[:T]]
            take = min(T, c.lconv - 1)
            a0 = (T - take) // 32 * 32
            blk = ttnn.to_layout(ttnn.slice(y, [0, 0, a0, 0], [1, 1, ceil_to(T, 32), C]), RM)
            blk = self.rows_rm(blk, T - take - a0, T - a0)
            new_rows = blk if take == c.lconv - 1 else ttnn.concat([self.rows_rm(prev, take, c.lconv - 1), blk], dim=2)
            self.write_slot_rows(self.S.gdn_conv[li], new_rows, slot)
            if self.dbg is not None:
                self.dbg.update(gdn_y=y, gdn_g=g, gdn_beta=beta)
            q = ttnn.reshape(q, [1, Tp, kd])
            k = ttnn.reshape(k, [1, Tp, kd])
            v = ttnn.reshape(v, [1, Tp, vd])
        else:
            conv, new_rows = self.tconv(self.cols(y, 0, 2 * kd + vd), prev, a["taps"], 1, T, c.lconv - 1)
            self.write_slot_rows(self.S.gdn_conv[li], new_rows, slot)
            conv = ttnn.silu(conv)
            if self.dbg is not None:
                self.dbg.update(gdn_y=y, gdn_conv=conv, gdn_g=g, gdn_beta=beta)
            q = ttnn.reshape(ttnn.typecast(self.cols(conv, 0, kd), BF16), [1, Tp, kd])
            k = ttnn.reshape(ttnn.typecast(self.cols(conv, kd, 2 * kd), BF16), [1, Tp, kd])
            v = ttnn.reshape(ttnn.typecast(self.cols(conv, 2 * kd, 2 * kd + vd), BF16), [1, Tp, vd])
        g = ttnn.reshape(g, [1, Tp, nv])
        beta = ttnn.reshape(beta, [1, Tp, nv])
        rec = self.S.gdn_rec[li]
        s0 = None if fresh else ttnn.slice(rec, [slot, 0, 0, 0], [slot + 1] + list(rec.shape)[1:])
        eye, tril, ones, masks = self._gdn_consts
        self.T(f"gdn_core")
        o, s1 = ttnn.transformer.chunk_gated_delta_rule(
            q,
            k,
            v,
            g,
            beta,
            scale=c.lk_dim**-0.5,
            initial_state=s0,
            output_final_state=True,
            chunk_size=32,
            output_head_major=True,
            eye=eye,
            tril=tril,
            ones=ones,
            masks=masks,
            num_key_heads=nk,
            exact_state=self.gdn_exact_state,
        )
        ttnn.fill_cache(rec, s1, slot)
        self.T(f"gdn_post")
        o = ttnn.reshape(o, [1, nv, Tp, c.lv_dim])
        if self.dbg is not None:
            self.dbg.update(gdn_o=o, gdn_s1=s1)
        o = self.norm(o, a["norm_w"])
        o = ttnn.experimental.nlp_concat_heads(o, memory_config=DRAM)  # [1,1,Tp,2048]
        if self.dbg is not None:
            self.dbg.update(gdn_onorm=o)
        o = ttnn.multiply(o, ttnn.sigmoid(z))
        if self.dbg is not None:
            self.dbg.update(gdn_gated=o)
        out = self.mm(ttnn.typecast(o, BF16), a["Wout"], dtype=FP32)
        return out

    # -- QSA ---------------------------------------------------------------------------------------------------------
    def rope(self, x, cos, sin):
        """x [..., D] TILE fp32: NeoX rotate-half on the first 64 dims. cos/sin [1,1,R,32] fp32."""
        D = x.shape[-1]
        x1, x2, rest = self.cols(x, 0, 32), self.cols(x, 32, 64), self.cols(x, 64, D)
        o1 = ttnn.subtract(ttnn.multiply(x1, cos), ttnn.multiply(x2, sin))
        o2 = ttnn.add(ttnn.multiply(x2, cos), ttnn.multiply(x1, sin))
        return ttnn.concat([o1, o2, rest], dim=-1)

    def cos_sin(self, pos):
        cos, sin = rope_cos_sin(torch.as_tensor(pos), self.cfg.rotary_dim, self.cfg.rope_theta)
        R = cos.shape[0]
        return (self.up(cos[:, :32].reshape(1, 1, R, 32), FP32), self.up(sin[:, :32].reshape(1, 1, R, 32), FP32))

    def heads_rm(self, x_tile, nh, hd, stride=None, off=0):
        """[1,1,R,nh*stride] TILE -> [1,nh,R,hd] TILE taking columns [off, off+hd) of each head's stride."""
        stride = stride or hd
        R = x_tile.shape[2]
        r = ttnn.reshape(ttnn.to_layout(x_tile, RM), [1, R, nh, stride])
        if stride != hd:
            r = ttnn.slice(r, [0, 0, 0, off], [1, R, nh, off + hd])
        return ttnn.to_layout(ttnn.permute(r, (0, 2, 1, 3)), TILE)

    def prefix_rows(self, cache, pt_row, a0, p0):
        """Rows [a0, p0) (same block) of a paged cache as [1,1,p0-a0,D] RM."""
        page = int(pt_row[a0 // BLOCK])
        D = cache.shape[-1]
        blk = ttnn.to_layout(ttnn.slice(cache, [page, 0, 0, 0], [page + 1, 1, BLOCK, D]), RM)
        return ttnn.slice(blk, [0, 0, 0, 0], [1, 1, p0 - a0, D])

    def fill_paged(self, cache, rows_tile, pt_row, a0, rows_per_block):
        """Write rows [a0, a0+R) (R = rows_tile.shape[2], R / rows_per_block blocks) into the paged cache."""
        R = rows_tile.shape[2]
        nb = ceil_to(R, rows_per_block) // rows_per_block
        b0 = a0 // BLOCK
        pt = self.up(torch.as_tensor(pt_row[b0 : b0 + nb], dtype=torch.int32).reshape(1, nb), ttnn.int32, RM)
        ttnn.experimental.paged_fill_cache(cache, rows_tile, pt, batch_idx=0)

    def comp_keys(self, raw_rm, g0, ng_rows, a, cs_cache):
        """Compressed indexer keys from raw rows (RM [1,1,4*ng_rows,128], group-aligned) for groups g0.. ."""
        c = self.cfg
        R4 = raw_rm.shape[2]
        x = ttnn.to_layout(ttnn.reshape(raw_rm, [1, 1, R4 // 4, 4 * c.idx_dim]), TILE)
        x = ttnn.typecast(x, FP32)
        m = self.cols(x, 0, c.idx_dim)
        for j in range(1, c.idx_ratio):
            m = ttnn.add(m, self.cols(x, j * c.idx_dim, (j + 1) * c.idx_dim))
        m = ttnn.multiply(m, 1.0 / c.idx_ratio)
        m = self.norm(m, a["idx_k_norm"])
        cos, sin = self.cos_sin(np.arange(g0, g0 + R4 // 4) * c.idx_ratio)
        return self.rope(m, cos, sin)  # [1,1,G,128] fp32

    def qsa(self, li, a, xa, T, p0, pt_row, ctx):
        c = self.cfg
        Tp = xa.shape[2]
        hd = c.head_dim
        nq = c.n_heads // TP
        a0 = p0 // BLOCK * BLOCK
        pre = p0 - a0
        y = self.mm(xa, a["Wqkvi"], dtype=FP32)  # [1,1,Tp,5248]
        qd = nq * 2 * hd
        q = self.heads_rm(self.cols(y, 0, qd), nq, hd, stride=2 * hd, off=0)  # [1,8,Tp,256] fp32
        gate = ttnn.reshape(self.heads_rm(self.cols(y, 0, qd), nq, hd, stride=2 * hd, off=hd), [1, nq, Tp, hd])
        gate = ttnn.experimental.nlp_concat_heads(gate, memory_config=DRAM)  # [1,1,Tp,2048]
        k = self.cols(y, qd, qd + hd)
        v = self.cols(y, qd + hd, qd + 2 * hd)
        iq = self.heads_rm(self.cols(y, qd + 2 * hd, qd + 2 * hd + c.idx_heads * c.idx_dim), c.idx_heads, c.idx_dim)
        ik = self.cols(y, qd + 2 * hd + c.idx_heads * c.idx_dim, qd + 2 * hd + (c.idx_heads + 1) * c.idx_dim)
        cos, sin = ctx["cos"], ctx["sin"]
        q = self.rope(self.norm(q, a["q_norm"]), cos, sin)
        k = self.rope(self.norm(k, a["k_norm"]), cos, sin)
        iq = self.rope(self.norm(iq, a["idx_q_norm"]), cos, sin)

        # ---- cache writes in the a0 frame: rows [a0, p0) from the cache + new rows; R rows end at ceil32(p0+T)
        R = ceil_to(p0 + T, 32) - a0
        Kc, Vc, Ic, Cc = self.S.k[li], self.S.v[li], self.S.idx_raw[li], self.S.idx_comp[li]

        def frame(new_tile, cache):
            new_rm = ttnn.to_layout(ttnn.typecast(new_tile, BF16), RM)
            if pre:
                new_rm = ttnn.concat([self.prefix_rows(cache, pt_row, a0, p0), new_rm], dim=2)
            n = new_rm.shape[2]
            if n < R:
                new_rm = ttnn.pad(new_rm, [(0, 0), (0, 0), (0, R - n), (0, 0)], 0.0)
            return self.rows_rm(new_rm, 0, R)

        k_f, v_f, ik_f = frame(k, Kc), frame(v, Vc), frame(ik, Ic)
        for cache, rows in ((Kc, k_f), (Vc, v_f), (Ic, ik_f)):
            self.fill_paged(cache, ttnn.to_layout(rows, TILE), pt_row, a0, BLOCK)
        # compressed keys for groups a0/4 .. (a0+R)/4: written block-wise (16 groups per block, TILE pads to 32)
        G = R // c.idx_ratio
        comp = self.comp_keys(ik_f, a0 // c.idx_ratio, G, a, None)  # [1,1,G,128] fp32
        gpb = BLOCK // c.idx_ratio
        G16 = ceil_to(G, gpb)
        comp_rm = ttnn.to_layout(ttnn.typecast(comp, BF16), RM)
        if G16 != G:
            comp_rm = ttnn.pad(comp_rm, [(0, 0), (0, 0), (0, G16 - G), (0, 0)], 0.0)
        cb = ttnn.reshape(comp_rm, [G16 // gpb, 1, gpb, c.idx_dim])
        cb = ttnn.pad(cb, [(0, 0), (0, 0), (0, 32 - gpb), (0, 0)], 0.0)
        cb = ttnn.to_layout(ttnn.reshape(cb, [1, 1, (G16 // gpb) * 32, c.idx_dim]), TILE)
        self.fill_paged(Cc, cb, pt_row, a0, 32)

        # ---- attention (queries in the a0 frame: zero rows for [a0, p0))
        sparse = (p0 + T) // c.idx_ratio > c.idx_budget // c.idx_ratio  # some query has > 512 complete groups
        # 256x256 chunks with fp32 dest exceed L1 once a core holds >1 Q chunk (measured: 1.68 MB CBs at Sq=1024)
        cap = 128
        qchunk = cap if a0 % cap == 0 else (128 if a0 % 128 == 0 else 64)
        Sq = ceil_to(pre + Tp, qchunk)
        qb = ttnn.typecast(q, BF16)
        if pre or Sq != Tp:
            qr = ttnn.to_layout(qb, RM)
            parts = []
            if pre:
                parts.append(self.up(torch.zeros(1, nq, pre, hd), BF16, RM))
            parts.append(qr)
            if Sq - pre - Tp:
                parts.append(self.up(torch.zeros(1, nq, Sq - pre - Tp, hd), BF16, RM))
            qb = ttnn.to_layout(ttnn.concat(parts, dim=2), TILE)
        npages = ceil_to(ceil_to(a0 + Sq, BLOCK) // BLOCK, max(2, qchunk // BLOCK))
        nvalid = ceil_to(p0 + T, BLOCK) // BLOCK
        pt = np.full(npages, pt_row[nvalid - 1], dtype=np.int32)
        pt[:nvalid] = pt_row[:nvalid]
        pt_dev = self.up(torch.as_tensor(pt).reshape(1, npages), ttnn.int32, RM)
        mask = None
        if sparse:
            self.T("qsa_indexer")
            mask = self.sparse_mask(li, a, iq, comp, a0, pre, Tp, Sq, npages, pt_row, ctx)
            self.T("qsa_sdpa")
        if os.environ.get("QWEN4_PF_DEBUG"):
            print(
                f"[qsa L{li}] p0={p0} T={T} a0={a0} pre={pre} Sq={Sq} qchunk={qchunk} npages={npages} sparse={sparse}",
                flush=True,
            )
        pc = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=self.mesh.compute_with_storage_grid_size(),
            q_chunk_size=qchunk,
            k_chunk_size=qchunk,
            exp_approx_mode=False,
        )
        o = ttnn.transformer.chunked_scaled_dot_product_attention_ext(
            qb,
            Kc,
            Vc,
            pt_dev,
            chunk_start_idx=a0,
            attn_mask=mask,
            scale=hd**-0.5,
            program_config=pc,
            compute_kernel_config=self.cc_sdpa,
            memory_config=DRAM,
        )  # [1,8,Sq,256]
        if pre or Sq != Tp:
            o = ttnn.to_layout(ttnn.slice(ttnn.to_layout(o, RM), [0, 0, pre, 0], [1, nq, pre + Tp, hd]), TILE)
        o = ttnn.experimental.nlp_concat_heads(o, memory_config=DRAM)  # [1,1,Tp,2048]
        o = ttnn.multiply(ttnn.typecast(o, FP32), ttnn.sigmoid(gate))
        return self.mm(ttnn.typecast(o, BF16), a["Wo"], dtype=FP32)

    def sparse_mask(self, li, a, iq, comp, a0, pre, Tp, Sq, npages, pt_row, ctx):
        """Additive [1,1,Sq,npages*64] mask: 0 for keys in the query's top-512 compressed blocks or in its tail
        (positions >= 4*floor((p+1)/4)), NEG elsewhere. Causality is applied by SDPA."""
        c = self.cfg
        R = c.idx_ratio
        Lv = npages * BLOCK
        NB = Lv // R
        # contiguous compressed keys for groups [0, NB): groups < a0/4 from the paged cache, then this chunk's
        g_pre = a0 // R
        parts = []
        for b in range(a0 // BLOCK):
            page = int(pt_row[b])
            blk = ttnn.slice(self.S.idx_comp[li], [page, 0, 0, 0], [page + 1, 1, BLOCK // R, c.idx_dim])
            parts.append(ttnn.to_layout(blk, RM))
        parts.append(ttnn.to_layout(ttnn.typecast(comp, BF16), RM))
        allc = ttnn.concat(parts, dim=2) if len(parts) > 1 else parts[0]
        allc = ttnn.reshape(allc, [1, 1, allc.shape[2], c.idx_dim])
        n_all = allc.shape[2]
        if n_all < NB:
            allc = ttnn.pad(allc, [(0, 0), (0, 0), (0, NB - n_all), (0, 0)], 0.0)
        elif n_all > NB:
            allc = self.rows_rm(allc, 0, NB)
        # indexer queries in the a0 frame
        iqb = ttnn.typecast(iq, BF16)
        if pre or Sq != Tp:
            qparts = []
            if pre:
                qparts.append(self.up(torch.zeros(1, c.idx_heads, pre, c.idx_dim), BF16, RM))
            qparts.append(ttnn.to_layout(iqb, RM))
            if Sq - pre - Tp:
                qparts.append(self.up(torch.zeros(1, c.idx_heads, Sq - pre - Tp, c.idx_dim), BF16, RM))
            iqb = ttnn.to_layout(ttnn.concat(qparts, dim=2), TILE)
        key = ("idx_w", Sq)
        if key not in ctx:
            ctx[key] = self.up(torch.full((1, 1, Sq, c.idx_heads), 1.0 / math.sqrt(c.idx_dim)), BF16)
        wts = ctx[key]
        kblk = ttnn.to_layout(allc, TILE)
        sblk = ttnn.experimental.indexer_score_dsa(iqb, kblk, wts, chunk_start_idx=a0, key_compression_ratio=R)
        sblk = ttnn.to_layout(sblk, TILE)  # [1,1,Sq,NB] bf16, -inf past each query's complete groups
        k_top = c.idx_budget // R
        vals, _ = ttnn.topk(sblk, k_top, dim=-1, largest=True, sorted=True)
        thr = ttnn.to_layout(self.cols(ttnn.to_layout(vals, RM), k_top - 1, k_top), TILE)  # [1,1,Sq,1]
        if os.environ.get("QWEN4_PF_MASK2", "0") == "1" or os.environ.get("QWEN4_PF_MASK_CHECK", "0") == "1":
            # block-level selection expanded to tokens (each complete group's 4 tokens share its score); groups
            # past a query's complete groups are -inf in sblk and covered by the tail term below
            sel2 = ttnn.repeat_interleave(ttnn.ge(sblk, thr), R, dim=3)  # [1,1,Sq,Lv] 1/0
        if os.environ.get("QWEN4_PF_MASK2", "0") != "1":
            # token-level scores: compressed keys repeated per token, ratio 1 (same dot products per complete group)
            ktok = ttnn.to_layout(ttnn.repeat_interleave(allc, R, dim=2), TILE)  # [1,1,Lv,128]
            stok = ttnn.to_layout(
                ttnn.experimental.indexer_score_dsa(iqb, ktok, wts, chunk_start_idx=a0, key_compression_ratio=1), TILE
            )
            sel = ttnn.ge(stok, thr)  # [1,1,Sq,Lv] 1/0
        else:
            sel = sel2
        ik = ("iota", Lv)
        if ik not in ctx:
            ctx[ik] = self.up(torch.arange(Lv, dtype=torch.float32).reshape(1, 1, 1, Lv), FP32)
        p = torch.arange(a0, a0 + Sq, dtype=torch.float64)
        ts = (torch.floor((p + 1) / R) * R).float()
        tail = ttnn.ge(ctx[ik], self.up(ts.reshape(1, 1, Sq, 1), FP32))
        allowed = ttnn.typecast(ttnn.logical_or(ttnn.typecast(sel, FP32), tail), FP32)
        if os.environ.get("QWEN4_PF_MASK_CHECK", "0") == "1":
            al2 = ttnn.typecast(ttnn.logical_or(ttnn.typecast(sel2, FP32), tail), FP32)
            d = float(ttnn.to_torch(ttnn.get_device_tensors(ttnn.subtract(allowed, al2))[0]).abs().max())
            print(f"[mask check L{li}] a0={a0} Sq={Sq} Lv={Lv}: max |allowed - allowed2| = {d}", flush=True)
        return ttnn.typecast(ttnn.multiply(ttnn.rsub(allowed, 1.0), NEG), BF16)

    # -- MoE -------------------------------------------------------------------------------------------------------
    def moe_block_rows(self, T):
        env = os.environ.get("QWEN4_PF_MOE_MB")
        if env:
            return int(env)
        avg = T * self.cfg.topk / self.cfg.n_experts  # mean rows per expert
        mb = 32
        while mb < 128 and mb * 2 <= avg:
            mb *= 2
        return mb

    def _sm_config(self, n_tiles, k_tiles, grid, mt=1):
        key = (n_tiles, k_tiles, grid, mt)
        if key not in self._sm_cfg:
            gx, gy = grid
            ncores = gx * gy
            assert n_tiles % ncores == 0
            pn = n_tiles // ncores
            self._sm_cfg[key] = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
                in0_block_w=min(k_tiles, 8),
                out_subblock_h=1,
                out_subblock_w=min(pn, 4) if pn % min(pn, 4) == 0 else 1,
                out_block_h=mt,
                out_block_w=pn,
                per_core_M=mt,
                per_core_N=pn,
                fuse_batch=False,
                fused_activation=None,
                mcast_in0=True,
            )
        return self._sm_cfg[key]

    def moe(self, li, m, xm, T):
        c = self.cfg
        Tp = xm.shape[2]
        E, K = c.n_experts, c.topk
        I = c.moe_inter // TP
        rl = self.mm(xm, m["Wr"], dtype=FP32, cc=self.cc_hi)  # [1,1,Tp,288]
        probs = ttnn.softmax(self.cols(rl, 0, E), dim=-1, compute_kernel_config=self.cc_norm)
        vals, idx = ttnn.topk(probs, K, dim=-1, largest=True, sorted=True)
        vals = ttnn.divide(vals, ttnn.sum(vals, dim=-1, keepdim=True))
        sg = ttnn.sigmoid(ttnn.to_layout(self.cols(ttnn.to_layout(self.cols(rl, E, E + 32), RM), 0, 1), TILE))
        # shared expert (local half of the intermediate dim)
        sgu = self.mm(xm, m["Wsgu"], dtype=FP32)
        sh = ttnn.multiply(ttnn.silu(self.cols(sgu, 0, I)), self.cols(sgu, I, 2 * I))
        sh = self.mm(ttnn.typecast(sh, BF16), m["Wsd"], dtype=FP32)
        sh = ttnn.multiply(sh, sg)
        self.T("moe_route_host")
        # host grouping: one readback of the top-8 ids (exact in fp32) and weights
        iv = self.chip0(ttnn.concat([ttnn.typecast(idx, FP32), vals], dim=-1)).reshape(-1, 2 * K)[:T].float()
        ids = iv[:, :K].long().numpy()
        wts = iv[:, K:].numpy()
        if self.dbg is not None:
            self.dbg.setdefault("moe_ids", {})[li] = ids
        if self.moek is not None:
            return self._moe_kernel(m, xm, ids, wts, T, Tp, sh)
        flat = ids.reshape(-1)
        order = np.argsort(flat, kind="stable")
        counts = np.bincount(flat, minlength=E)
        Mb = self.moe_block_rows(T)  # rows per expert block: weights are read once per block
        nblk_e = (counts + Mb - 1) // Mb
        NBLK = int(nblk_e.sum())
        R = NBLK * Mb
        gidx = np.zeros(R, dtype=np.int64)
        pos_of = np.zeros(flat.shape[0], dtype=np.int64)
        sp = np.zeros((NBLK, E), dtype=np.float32)
        r = 0
        o = 0
        b = 0
        for e in np.nonzero(counts)[0]:
            n = counts[e]
            sel = order[o : o + n]
            gidx[r : r + n] = sel // K
            pos_of[sel] = np.arange(r, r + n)
            sp[b : b + nblk_e[e], e] = 1.0
            o += n
            r += nblk_e[e] * Mb
            b += nblk_e[e]
        self.T("moe_experts")
        x_rm = ttnn.reshape(ttnn.to_layout(ttnn.typecast(xm, BF16), RM), [Tp, c.hidden])
        gi = self.up(torch.as_tensor(gidx, dtype=torch.int32).reshape(1, R), ttnn.uint32, RM)
        xs = ttnn.embedding(gi, x_rm, layout=TILE, dtype=BF16)  # [1,R,2048]
        xs = ttnn.reshape(xs, [1, NBLK, Mb, c.hidden])
        self.T("moe_e_upload_sparsity")
        spd = self.up(torch.as_tensor(sp).reshape(1, NBLK, 1, E), BF16, RM)
        self.T("moe_e_gu")
        out_gu = ttnn.empty([1, NBLK, Mb, 2 * I], dtype=BF16, layout=TILE, device=self.mesh, memory_config=DRAM)
        gu = ttnn.sparse_matmul(
            xs,
            m["Wegu4"],
            sparsity=spd,
            nnz=NBLK,
            is_input_a_sparse=False,
            is_input_b_sparse=True,
            program_config=self._sm_config(2 * I // 32, c.hidden // 32, (8, 2), Mb // 32),
            compute_kernel_config=self.cc_mm,
            optional_output_tensor=out_gu,
            dtype=BF16,
        )
        self.T("moe_e_act")
        act = ttnn.multiply(ttnn.silu(self.cols(gu, 0, I)), self.cols(gu, I, 2 * I))
        self.T("moe_e_down")
        out_d = ttnn.empty([1, NBLK, Mb, c.hidden], dtype=BF16, layout=TILE, device=self.mesh, memory_config=DRAM)
        dn = ttnn.sparse_matmul(
            act,
            m["Wed4"],
            sparsity=spd,
            nnz=NBLK,
            is_input_a_sparse=False,
            is_input_b_sparse=True,
            program_config=self._sm_config(c.hidden // 32, I // 32, (8, 8), Mb // 32),
            compute_kernel_config=self.cc_mm,
            optional_output_tensor=out_d,
            dtype=BF16,
        )
        self.T("moe_e_weight_gather")
        if os.environ.get("QWEN4_PF_PCR", "0") == "1":
            # each token's 8 expert rows read in place from the expert-major rows (combine_row_index) and
            # weighted-summed in one program (bf16 rows and weights, fp32 accumulation)
            dn_rm = ttnn.reshape(ttnn.to_layout(dn, RM), [R, c.hidden])
            inv_tk = np.zeros((Tp, K), dtype=np.int64)
            inv_tk[:T] = pos_of.reshape(T, K)
            inv_tk[T:] = inv_tk[0]  # pad rows: valid rows with weight 0
            ri = self.up(torch.as_tensor(inv_tk, dtype=torch.int32).reshape(1, 1, Tp, K), ttnn.uint32, RM)
            wk = np.zeros((Tp, K), dtype=np.float32)
            wk[:T] = wts
            wkd = self.up(torch.as_tensor(wk).reshape(1, 1, Tp, K), BF16, RM)
            self.T("moe_e_sum")
            routed = ttnn.experimental.deepseek_prefill.post_combine_reduce(
                dn_rm, wkd, expert_dim=3, output_memory_config=DRAM, combine_row_index=ri
            )  # [1,1,Tp,2048] bf16 TILE
            self.T("moe_post")
            return ttnn.add(ttnn.typecast(routed, FP32), sh)
        return self._combine(dn, pos_of, wts, T, Tp, R, sh)

    def _combine(self, dn, pos_of, wts, T, Tp, R, sh):
        """Each token's K expert rows gathered back (bf16, one embedding program), then sh + routing-weighted
        sum in exact fp32 in one program (prefill_combine)."""
        c = self.cfg
        K = c.topk
        dn_rm = ttnn.reshape(ttnn.to_layout(dn, RM), [R, c.hidden])
        inv = np.zeros((K, Tp), dtype=np.int64)
        inv[:, :T] = pos_of.reshape(T, K).T
        ii = self.up(torch.as_tensor(inv, dtype=torch.int32).reshape(1, K * Tp), ttnn.uint32, RM)
        g = ttnn.reshape(ttnn.embedding(ii, dn_rm, layout=TILE, dtype=BF16), [K, 1, Tp, c.hidden])
        if self.combk is None:  # the ttnn loop: K slices, typecast, multiply, add
            wk = np.zeros((K, 1, Tp, 1), dtype=np.float32)
            wk[:, 0, :T, 0] = wts.T
            wkd = self.up(torch.as_tensor(wk), FP32)
            self.T("moe_e_sum")
            routed = None
            for k in range(K):
                gk = ttnn.slice(g, [k, 0, 0, 0], [k + 1, 1, Tp, c.hidden])
                wkk = ttnn.slice(wkd, [k, 0, 0, 0], [k + 1, 1, Tp, 1])
                term = ttnn.multiply(ttnn.typecast(gk, FP32), wkk)
                routed = term if routed is None else ttnn.add(routed, term)
            self.T("moe_post")
            return ttnn.add(routed, sh)
        wk = np.zeros((1, 1, Tp, 32), dtype=np.float32)
        wk[0, 0, :T, :K] = wts
        wkd = self.up(torch.as_tensor(wk), FP32)
        self.T("moe_e_sum")
        out = self.combk.run(g, wkd, sh)
        for t in (dn_rm, g, wkd):
            ttnn.deallocate(t)
        return out

    def _moe_kernel(self, m, xm, ids, wts, T, Tp, sh):
        """Routed experts in one program (expert-grouped rows), weighted sum via post_combine_reduce."""
        c = self.cfg
        K = c.topk
        gidx, pos_of, items, R = route_layout(ids, c.n_experts)
        self.T("moe_experts")
        x_rm = ttnn.reshape(ttnn.to_layout(xm, RM), [Tp, c.hidden])
        if os.environ.get("QWEN4_PF_MOE_GATHER", "1") == "1":
            # the kernel reads each token row in place (gidx) and tilizes it: no gathered copy in DRAM
            gi = self.up(torch.as_tensor(gidx, dtype=torch.int32).reshape(R // 32, 32), ttnn.uint32, RM)
            self.T("moe_e_kernel")
            dn = self.moek.run(x_rm, m["Wegu"], m["Wed"], items, R, gidx=gi)
        else:
            gi = self.up(torch.as_tensor(gidx, dtype=torch.int32).reshape(1, R), ttnn.uint32, RM)
            xs = ttnn.reshape(ttnn.embedding(gi, x_rm, layout=TILE, dtype=BF16), [1, 1, R, c.hidden])
            self.T("moe_e_kernel")
            dn = self.moek.run(xs, m["Wegu"], m["Wed"], items, R)
        self.T("moe_e_weight_gather")
        if os.environ.get("QWEN4_PF_PCR", "0") != "1":
            return self._combine(dn, pos_of, wts, T, Tp, R, sh)
        dn_rm = ttnn.reshape(ttnn.to_layout(dn, RM), [R, c.hidden])
        inv_tk = np.zeros((Tp, K), dtype=np.int64)
        inv_tk[:T] = pos_of.reshape(T, K)
        inv_tk[T:] = inv_tk[0]  # pad rows: valid rows with weight 0
        ri = self.up(torch.as_tensor(inv_tk, dtype=torch.int32).reshape(1, 1, Tp, K), ttnn.uint32, RM)
        wk = np.zeros((Tp, K), dtype=np.float32)
        wk[:T] = wts
        wkd = self.up(torch.as_tensor(wk).reshape(1, 1, Tp, K), BF16, RM)
        self.T("moe_e_sum")
        routed = ttnn.experimental.deepseek_prefill.post_combine_reduce(
            dn_rm, wkd, expert_dim=3, output_memory_config=DRAM, combine_row_index=ri
        )
        self.T("moe_post")
        return ttnn.add(ttnn.typecast(routed, FP32), sh)

    # -- whole model -------------------------------------------------------------------------------------------------
    def prefill(self, tokens, slot, p0, all_logits=False):
        tokens = [int(t) for t in tokens]
        out = []
        ctx = {}
        for s in range(0, len(tokens), self.max_chunk):
            ch = tokens[s : s + self.max_chunk]
            out.append(self._chunk(ch, slot, p0 + s, all_logits or s + self.max_chunk >= len(tokens), all_logits, ctx))
        self.T.stop()
        if all_logits:
            return torch.cat(out, 0)
        return out[-1][-1]

    def decode_handoff(self, slot, n):
        """After `slot` was prefilled to length n (n = 0: fresh): the decode-only per-slot state of the fused QSA
        layers (tt/fused/qsa_layer.py qsa_step_tensors; no-op before a decoder was built):
          qsa_pos[slot] = n (position of the next token), qsa_pt = page_table (all slots),
          idx_rawbuf[li][slot] slots 0 .. n%4-1 = raw indexer keys of positions n - n%4 .. n-1 (the incomplete group;
          from idx_raw, bf16 as stored)."""
        S = self.S
        if getattr(S, "qsa_pos", None) is None:
            return
        rep = self.rep
        chip0 = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0])  # noqa: E731

        def put(dev_t, host_t, dtype):
            h = ttnn.from_torch(host_t.contiguous(), dtype=dtype, layout=RM, mesh_mapper=rep)
            ttnn.copy_host_to_device_tensor(h, dev_t)

        pos = chip0(S.qsa_pos).reshape(1, -1).to(torch.int32)
        pos[0, slot] = n
        put(S.qsa_pos, pos, ttnn.int32)
        pt = torch.zeros(S.qsa_pt.shape[0], S.qsa_pt.shape[1], dtype=torch.int32)
        w = min(pt.shape[1], S.page_table.shape[1])
        pt[:, :w] = torch.from_numpy(np.asarray(S.page_table[:, :w], dtype=np.int32))
        put(S.qsa_pt, pt, ttnn.int32)
        r = n % 4
        for li, buf in getattr(S, "idx_rawbuf", {}).items():
            b = chip0(buf).reshape(32, -1).bfloat16()
            b[slot] = 0
            if r:
                g0 = n - r
                page = int(S.page_table[slot][g0 // BLOCK])
                D = S.idx_raw[li].shape[-1]
                blk = chip0(ttnn.slice(S.idx_raw[li], [page, 0, 0, 0], [page + 1, 1, BLOCK, D])).reshape(BLOCK, D)
                o = g0 % BLOCK
                b[slot, : r * D] = blk[o : o + r].reshape(-1).bfloat16()
            put(buf, b, ttnn.bfloat16)

    def _chunk(self, tokens, slot, p0, want_logits, all_logits, ctx):
        h = self.prepare(tokens, slot, p0, ctx)
        if self.hcp is None:
            for li in range(self.cfg.n_layers):
                h = self.layer(li, h, ctx)
        else:
            hp = (h, None, None)
            for li in range(self.cfg.n_layers):
                hp = self.layer_p(li, hp, ctx)
            if not want_logits:
                return None
            h = self.hcp.combine(*hp)
        if not want_logits:
            return None
        return self.head(h, ctx, all_logits)

    # padded chunk lengths: with QWEN4_PF_BUCKET=1 a fixed set (128, 256, 512, then multiples of 512), so the
    # programs of a chunk compile once per bucket instead of once per 32-row length (first-request compile time)
    BUCKETS = (128, 256, 512) + tuple(range(1024, 65536 + 1, 512))

    def padded_len(self, T):
        if os.environ.get("QWEN4_PF_BUCKET", "0") == "1":
            for b in self.BUCKETS:
                if b >= T:
                    return b
        return ceil_to(T, 32)

    def prepare(self, tokens, slot, p0, ctx):
        """Host side of a chunk (embedding, PLE ids/rows, RoPE tables) -> h [1,1,Tp,8192] fp32 on device."""
        c = self.cfg
        T = len(tokens)
        Tp = self.padded_len(T)
        fresh = p0 == 0
        ctx.update(T=T, Tp=Tp, slot=slot, p0=p0, fresh=fresh, pt_row=self.S.page_table[slot])
        self.T("embed_host")
        tok_t = torch.tensor(tokens, dtype=torch.long)
        pad_tok = torch.cat([tok_t, tok_t[-1:].repeat(Tp - T)])
        ctx["pad_tok"], ctx["tok_t"] = pad_tok, tok_t
        emb = self.ref.embed(pad_tok)  # [Tp, 2048] fp32 (bf16 values)
        e = ttnn.typecast(self.up(emb.reshape(1, 1, Tp, c.hidden), BF16), FP32)
        h = ttnn.concat([e] * c.hc, dim=-1)  # [1,1,Tp,8192] fp32
        ctx["rowmask"] = self.up((torch.arange(Tp) < T).float().reshape(1, 1, Tp, 1), FP32)
        ctx["cos"], ctx["sin"] = self.cos_sin(np.arange(p0, p0 + Tp))
        return h

    def layer(self, li, h, ctx, dbg=None):
        """One layer on a materialized hyper state h; returns the materialized output (h may be updated in place)."""
        if self.hcp is None:
            return self._layer_ops(li, h, ctx, dbg)
        h, y, inj = self.layer_p(li, (h, None, None), ctx, dbg)
        return self.hcp.combine(h, y, inj)

    def layer_p(self, li, hp, ctx, dbg=None):
        """hp = (h, y, inj4): hyper state with the previous block's combine pending (y = None: none). Returns the
        same form; the pending combine is fused into the next HC norm program. h is updated in place."""
        c = self.cfg
        h, y, inj = hp
        T, slot, fresh, p0 = ctx["T"], ctx["slot"], ctx["fresh"], ctx["p0"]
        lw = self.W.layers[li]
        if lw.ple is not None:
            if y is not None:
                h = self.hcp.combine(h, y, inj)
                y = inj = None
            h = self._ple_layer(li, lw, h, ctx)
            if dbg is not None:
                dbg["ple_out"] = ttnn.clone(h)
        self.T("attn_hc")
        xa, inj = self.hcp.mix(lw.attn_hc, h, y, inj)
        if lw.kind == "gdn":
            self.T("gdn_proj")
            ya = self.gdn(li, lw.attn, xa, T, slot, fresh, ctx["rowmask"])
        else:
            self.T("qsa")
            ya = self.qsa(li, lw.attn, xa, T, p0, ctx["pt_row"], ctx)
        self.T("attn_allreduce")
        ya = self.allreduce(ya)
        self.T("mlp_hc")
        xm, inj_m = self.hcp.mix(lw.mlp_hc, h, ya, inj)
        self.T("moe_router_shared")
        ym = self.moe(li, lw.moe, xm, T)
        self.T("moe_allreduce")
        ym = self.allreduce(ym)
        self.T("combine")
        if dbg is not None:
            dbg.update(attn_in=xa, attn_out=ya, moe_in=xm, moe_out=ym)
        return h, ym, inj_m

    def _ple_layer(self, li, lw, h, ctx):
        c = self.cfg
        T, slot, fresh = ctx["T"], ctx["slot"], ctx["fresh"]
        self.T("ple_host")
        Tp = ctx["Tp"]
        if fresh or slot not in self.S.ple_ctx:
            pctx = torch.full((c.ngram_size - 1,), c.eos, dtype=torch.long)
        else:
            pctx = self.S.ple_ctx[slot]
        mult, sizes, offs, _, _ = self.ref._ple_meta(li)
        ids = ngram_ids(ctx["pad_tok"], pctx, mult, sizes, offs, c.eos, c.ngram_size, c.heads_per_ngram)
        pe = self.ref.ple_lookup(li, ids).reshape(Tp, -1)
        self.S.ple_ctx[slot] = torch.cat([pctx, ctx["tok_t"]])[-(c.ngram_size - 1) :].clone()
        self.T("ple")
        pe_d = self.up(pe.reshape(1, 1, Tp, -1), BF16)
        return self.ple(li, lw.ple, h, pe_d, T, slot, fresh)

    def _layer_ops(self, li, h, ctx, dbg=None):
        c = self.cfg
        T, slot, fresh, p0 = ctx["T"], ctx["slot"], ctx["fresh"], ctx["p0"]
        lw = self.W.layers[li]
        if lw.ple is not None:
            h = self._ple_layer(li, lw, h, ctx)
            if dbg is not None:
                dbg["ple_out"] = h
        self.T("attn_hc")
        xa, inj = self.hc_mix(lw.attn_hc, h)
        xa = ttnn.typecast(xa, BF16)
        if lw.kind == "gdn":
            self.T("gdn_proj")
            ya = self.gdn(li, lw.attn, xa, T, slot, fresh, ctx["rowmask"])
        else:
            self.T("qsa")
            ya = self.qsa(li, lw.attn, xa, T, p0, ctx["pt_row"], ctx)
        self.T("attn_allreduce")
        ya = self.allreduce(ya)
        self.T("mlp_hc")
        h = self.hc_combine(h, ya, inj)
        xm, inj = self.hc_mix(lw.mlp_hc, h)
        xm = ttnn.typecast(xm, BF16)
        self.T("moe_router_shared")
        ym = self.moe(li, lw.moe, xm, T)
        self.T("moe_allreduce")
        ym = self.allreduce(ym)
        self.T("combine")
        if dbg is not None:
            dbg.update(attn_in=xa, attn_out=ya, mid_hyper=h, moe_in=xm, moe_out=ym)
        return self.hc_combine(h, ym, inj)

    def head(self, h, ctx, all_logits=False):
        T = ctx["T"]
        self.T("head")
        if self.hcp is None:
            if all_logits:
                hs = h
            else:
                hs = ttnn.to_layout(self.rows_rm(ttnn.to_layout(h, RM), T - 1, T), TILE)
            mixed, _ = self.hc_mix(self.W.final_hc, hs, with_inject=False)
            mixed = ttnn.typecast(mixed, BF16)
            r_last = 0
        else:
            if all_logits:
                hs, r_last = h, None
            else:  # the 32-row tile block holding the last row (the HC programs work on whole tile rows)
                r0 = (T - 1) // 32 * 32
                hs = ttnn.slice(h, [0, 0, r0, 0], [1, 1, r0 + 32, h.shape[-1]])
                r_last = T - 1 - r0
            mixed, _ = self.hcp.mix(self.W.final_hc, hs, with_inject=False)
        lg = self.mm(mixed, self.W.lm_head, dtype=FP32)  # [1,1,R,V/2] per chip
        lg_t = ttnn.to_torch(lg, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=-1))
        lg_t = lg_t.reshape(-1, lg_t.shape[-1])
        if all_logits:
            return lg_t[:T].float()
        return lg_t[r_last : r_last + 1].float()
