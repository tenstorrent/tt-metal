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
from prefill_convx import PrefillConvX  # noqa: E402
from prefill_gdnpro import PrefillGdnPro  # noqa: E402
from prefill_hc import PrefillHC  # noqa: E402
from prefill_hcx import PrefillHCX  # noqa: E402
from prefill_moe import MAXI as MOE_MAXI  # noqa: E402
from prefill_moe import MT as MOE_MT  # noqa: E402
from prefill_moe import NCORES as MOE_NCORES  # noqa: E402
from prefill_moe import PrefillMoE, route_layout  # noqa: E402
from prefill_pagecopy import PrefillDynCopy, PrefillPageCopy  # noqa: E402
from prefill_ropex import PrefillRopeX  # noqa: E402
from prefill_route import PrefillRoute  # noqa: E402

BF16, FP32, BFP8 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
DRAM = ttnn.DRAM_MEMORY_CONFIG
BLOCK = 64  # paged KV block size
MASK_SLICE_BYTES = 256 << 20  # largest fp32 [rows, Lv] temporary of the sparse-mask build (_mask_from_keys)
MASK_MAX_SLICES = 128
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
    The paged caches hold num_blocks + 1 blocks: block num_blocks (scratch_block) is prefill's write target for
    the padded rows of a chunk past the last allocated block (no page table entry ever names it).
    """

    def __init__(self, mesh, cfg, num_blocks, max_blocks_per_user, slots=32):
        self.mesh, self.cfg, self.num_blocks, self.slots = mesh, cfg, num_blocks, slots
        self.scratch_block = num_blocks
        nbs = num_blocks + 1
        z = lambda shape, dt: ttnn.zeros(shape, dtype=dt, layout=TILE, device=mesh, memory_config=DRAM)  # noqa: E731
        nv = cfg.lv_heads // TP
        cd = (2 * cfg.lk_heads * cfg.lk_dim + cfg.lv_heads * cfg.lv_dim) // TP
        self.gdn_rec, self.gdn_conv, self.k, self.v, self.idx_raw, self.idx_comp = {}, {}, {}, {}, {}, {}
        for li, lt in enumerate(cfg.layer_types):
            if lt == "linear_attention":
                self.gdn_rec[li] = z([slots, nv, cfg.lk_dim, cfg.lv_dim], FP32)
                self.gdn_conv[li] = z([cfg.lconv - 1, 1, slots, cd], BF16)
            else:
                self.k[li] = z([nbs, 1, BLOCK, cfg.head_dim], BF16)
                self.v[li] = z([nbs, 1, BLOCK, cfg.head_dim], BF16)
                self.idx_raw[li] = z([nbs, 1, BLOCK, cfg.idx_dim], BF16)
                self.idx_comp[li] = z([nbs, 1, BLOCK // cfg.idx_ratio, cfg.idx_dim], BF16)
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
        self.combk = PrefillCombine(mesh, self.cfg.topk) if os.environ.get("QWEN4_PF_COMBK", "1") == "1" else None
        self.moek = PrefillMoE(mesh) if os.environ.get("QWEN4_PF_MOEK", "1") == "1" else None
        # HC combine and stream mean as one exact program each (bit-identical to the ttnn chains)
        self.hcx = PrefillHCX(mesh) if os.environ.get("QWEN4_PF_HCX", "1") == "1" else None
        # causal depthwise conv as one exact program (bit-identical to tconv's ttnn chain)
        self.convx = PrefillConvX(mesh) if os.environ.get("QWEN4_PF_CONVX", "0") == "1" else None
        # RoPE as one exact program (bit-identical: test_prefill_route --switch ropex, pf_job45; T=128 169.0 -> 166.1 ms)
        self.ropex = PrefillRopeX(mesh) if os.environ.get("QWEN4_PF_ROPEX", "1") == "1" else None
        # route layout on the device (no routing readback; needs MOEK + COMBK and Tp buckets)
        self.devroute = None
        if os.environ.get("QWEN4_PF_DEVROUTE", "1") == "1" and self.moek is not None and self.combk is not None:
            self.devroute = PrefillRoute(mesh, self.cfg.n_experts, self.cfg.topk, MOE_NCORES, MOE_MAXI, MOE_MT)
        # accuracy noise-floor probes only: 1 = HC norm by norm_alt (fp32 exact, rel err 5e-8 vs fp64, where
        # ttnn.rms_norm is 1.5e-3), 2 = norm_alt rounded through bf16 (rel err ~1.6e-3: rms_norm's precision,
        # different values)
        self.null_norm = os.environ.get("QWEN4_PF_NULLNORM", "0")
        self.null_norm = None if self.null_norm == "0" else int(self.null_norm)
        # GDN conv + silu as one program (tt/prefill_conv.py) with QWEN4_PF_CONVK=1
        c = self.cfg
        self.convk = (
            PrefillConv(mesh, c.lk_heads // TP * c.lk_dim // 32, c.lv_heads // TP * c.lv_dim // 32)
            if os.environ.get("QWEN4_PF_CONVK", "0") == "1"
            else None
        )
        # GDN prologue (conv + silu + q/k/v split, beta / g gates) as one program (QWEN4_PF_GDNPRO, default on:
        # bit-identical to the ttnn chain, pf_job78; =0 for the chain)
        self.gdnpro = None
        if os.environ.get("QWEN4_PF_GDNPRO", "1") == "1":
            nq, nv = c.lk_heads // TP * c.lk_dim // 32, c.lv_heads // TP * c.lv_dim // 32
            self.gdnpro = PrefillGdnPro(mesh, nq, nv, c.lv_heads // TP, (2 * nq + 2 * nv) * 1)
            self._cx = self.convx or PrefillConvX(mesh)  # prev tiles and full taps
        # runtime-offset page copies/gathers: program shapes independent of T, slot and page table
        self.pc = PrefillPageCopy(mesh)
        self.dc = PrefillDynCopy(mesh)
        # persistent L1 (global semaphores) is made here, never later: QWEN4_PF_ARSEM=0 for ttnn.all_reduce's own
        self.ar_sems = self.make_ar_sems() if os.environ.get("QWEN4_PF_ARSEM", "1") == "1" else None
        self._ar_i = 0
        # route program reads the router's uint16 top-k tiles (no typecast / to_layout); QWEN4_PF_ROUTE_TILE
        self.route_tile = os.environ.get("QWEN4_PF_ROUTE_TILE", "1") == "1"  # default on: identical (pf_job89)
        # the sparse mask at long contexts is built in row slices (_mask_from_keys); slice i is written at page
        # offset i * pages-per-slice, read from these (allocated once here: nothing a request creates outlives it)
        self._slice_off = [self.dc.offset_tensor(i) for i in range(MASK_MAX_SLICES)]
        # traced prefill (tt/prefill_trace.py): named persistent device inputs replace every request-dependent upload
        # and runtime argument while set (None: untraced)
        self._tin = None
        self._req_masks = {}
        self._fresh = False  # the current chunk starts at p0 = 0 (its constants are cached; see _mask_from_keys)
        self._slot_f = [self.up(torch.full((1, 1, 1, 1), float(s)), BF16) for s in range(self.S.page_table.shape[0])]
        # prefill starts that are not a multiple of BLOCK take the old QSA path, which compiles per start offset;
        # counted here (and logged) so a served run can show it never happens
        self.stats = defaultdict(int)
        self._prep_weights()

    # -- shape buckets ---------------------------------------------------------------------------------------------
    # padded chunk lengths: a fixed set (128, 256, 512, then multiples of 512), so a chunk's programs depend on its
    # bucket only (QWEN4_PF_BUCKET=0: multiples of 32, one program set per 32-row length)
    BUCKETS = (128, 256, 512) + tuple(range(1024, 65536 + 1, 512))
    # context buckets (QSA page-table width, sparse-mask width): powers of two from 512 (SDPA's flexible chunk start
    # needs a page-table row of a multiple of 32 bytes = 8 pages)
    CTX_BUCKETS = tuple(2**i for i in range(9, 21))

    def bucketing(self):
        return os.environ.get("QWEN4_PF_BUCKET", "1") == "1"

    def padded_len(self, T):
        if self.bucketing():
            for b in self.BUCKETS:
                if b >= T:
                    return b
        return ceil_to(T, 32)

    def ctx_len(self, L):
        """Context bucket (tokens) for a QSA chunk ending at L (multiple of 128)."""
        if self.bucketing() and os.environ.get("QWEN4_PF_CTX_FINE", "0") != "1":
            for b in self.CTX_BUCKETS:
                if b >= L:
                    return b
        return ceil_to(L, 512)

    def moek_rows(self, Tp):
        """Upper bound of the expert-grouped row count (each active expert's rows padded to a tile) for Tp rows."""
        c = self.cfg
        return ceil_to(Tp * c.topk + min(c.n_experts, Tp * c.topk) * 31, 32)

    @staticmethod
    def nblk_bucket(n):
        """MoE expert-block count rounded up on a ladder (<= 12.5% pad, 8 steps per octave)."""
        if n <= 64:
            return ceil_to(max(n, 1), 8)
        step = 2 ** (int(math.log2(n)) - 3)
        return ceil_to(n, step)

    # -- small helpers ---------------------------------------------------------------------------------------
    def up(self, t, dtype=BF16, layout=TILE):
        return ttnn.from_torch(
            t.contiguous(), dtype=dtype, layout=layout, device=self.mesh, mesh_mapper=self.rep, memory_config=DRAM
        )

    def _inp(self, name, fn, dtype, layout=TILE):
        """A request-dependent device input: uploaded from fn() (untraced), or the traced prefill's persistent
        buffer `name` (its data is copied in before each replay; tt/prefill_trace.py)."""
        if self._tin is None:
            return self.up(fn(), dtype, layout)
        assert name in self._tin, f"traced prefill: no input {name}"
        return self._tin[name]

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

    def norm_alt(self, x, gamma, eps=None):
        """Null perturbation for the accuracy noise floor (QWEN4_PF_NULLNORM=1, test only): rms_norm with the sum of
        squares taken in another order (two halves of the row, each an fp32 SFPU sum, added), then x * rsqrt * gamma;
        gamma row 0 of a [32, C] gamma."""
        C = x.shape[-1]
        x2 = ttnn.multiply(x, x)
        kw = dict(dim=-1, keepdim=True, compute_kernel_config=self.cc_norm, memory_config=DRAM)
        ss = ttnn.add(ttnn.sum(self.cols(x2, C // 2, C), **kw), ttnn.sum(self.cols(x2, 0, C // 2), **kw))
        r = ttnn.rsqrt(ttnn.add(ttnn.multiply(ss, 1.0 / C), eps or self.cfg.eps), fast_and_approximate_mode=False)
        g = ttnn.slice(gamma, [0, 0], [1, C])
        o = ttnn.multiply(ttnn.multiply(x, r), g)
        if getattr(self, "null_norm", None) == 2:
            o = ttnn.typecast(ttnn.typecast(o, BF16), FP32)
        return o

    def make_ar_sems(self):
        """Global semaphores for the prefill all-reduces, made once at construction (two sets, used in turn).
        ttnn.all_reduce without them creates 4 + 2 global semaphores in worker L1 per cached program, the first time
        each shape compiles: a warm-up or request after the decoders are built then moves the L1 floor under the
        decoders' static CBs."""
        g = self.mesh.compute_with_storage_grid_size()
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
        mk = lambda: ttnn.create_global_semaphore(self.mesh, crs, 0)  # noqa: E731
        return [([mk(), mk()], [mk(), mk(), mk()], [mk(), mk()]) for _ in range(2)]

    def allreduce(self, x):
        if self.ar_sems is None:
            return ttnn.all_reduce(x, cluster_axis=1, topology=ttnn.Topology.Linear, memory_config=DRAM)
        bar, rs, ag = self.ar_sems[self._ar_i]
        self._ar_i ^= 1
        return ttnn.experimental.all_reduce_async(
            x,
            cluster_axis=1,
            mesh_device=self.mesh,
            barrier_semaphores=bar,
            rs_global_semaphores=rs,
            ag_global_semaphores=ag,
            math_op=ttnn.ReduceType.Sum,
            memory_config=DRAM,
            topology=ttnn.Topology.Linear,
        )

    def chip0(self, t):
        return ttnn.to_torch(ttnn.get_device_tensors(t)[0])

    # -- hyper-connection --------------------------------------------------------------------------------------
    def hc_mix(self, hc, h, with_inject=True):
        c = self.cfg
        H = c.hidden
        self.T("hc_norm")
        nf = self.norm_alt if self.null_norm else self.norm
        xn = ttnn.concat([nf(self.cols(h, s * H, (s + 1) * H), hc.nw_s[s]) for s in range(c.hc)], dim=-1)
        self.T("hc_Wd")
        d = self.mm(ttnn.typecast(xn, BF16), hc.Wd, dtype=FP32)  # [.., 288]
        self.T("hc_Wu")
        g = ttnn.silu(ttnn.multiply(self.cols(d, 0, c.hc_lowrank), 1.0 / c.hc))
        gu = ttnn.sigmoid(self.mm(ttnn.typecast(g, BF16), hc.Wu, dtype=FP32))
        self.T("hc_prod")
        if self.hcx is not None and c.hc == 4:
            mixed = self.hcx.prod(gu, xn)
        else:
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
        if self.hcx is not None and c.hc == 4:
            return self.hcx.combine(h, y, inj)
        inj_rm = ttnn.to_layout(inj, RM)
        parts = []
        for s in range(c.hc):
            w = ttnn.to_layout(self.cols(inj_rm, s, s + 1), TILE)
            parts.append(ttnn.add(self.cols(h, s * H, (s + 1) * H), ttnn.multiply(y, w)))
        return ttnn.concat(parts, dim=-1)

    # -- depthwise causal conv over time with a state of the previous rows ---------------------------------------
    def tconv(self, x, prev_rm, taps, dil, key=None, fresh=False, C=None):
        """x [1,1,Tp,>=C] fp32 TILE (channels = columns [0, C), C default: all); prev_rm [1,1,nstate,C] fp32 RM
        (oldest first); taps: K x [1, C] fp32. Returns conv [1,1,Tp,C] fp32 TILE (pre-activation); the new state
        rows come from state_tail. With QWEN4_PF_CONVX (and a taps cache key): one exact program."""
        C = C or x.shape[-1]
        if self.convx is not None and key is not None and len(taps) == 4:
            cx = self.convx
            return cx.run(x, cx.prev_tile(prev_rm, fresh), cx.taps_full(key, taps), C, dil)
        if C != x.shape[-1]:
            x = self.cols(x, 0, C)
        Tp = x.shape[2]
        hist = ttnn.concat([prev_rm, ttnn.to_layout(x, RM)], dim=2)  # [1,1,nstate+Tp,C]
        out = None
        for k, w in enumerate(taps):
            sh = ttnn.to_layout(self.rows_rm(hist, k * dil, k * dil + Tp), TILE)
            term = ttnn.multiply(sh, w)
            out = term if out is None else ttnn.add(out, term)
        return out

    def state_tail(self, prev_bf, x, C, T, nstate):
        """Rows [T, T + nstate) of hist = [prev; x[:, :C]] (the new conv state) as bf16 RM [1, 1, nstate, C].
        prev_bf [1,1,nstate,C] bf16 RM; x [1,1,Tp,W>=C] fp32 TILE. The two tile rows holding the tail are copied
        at a runtime offset and the rows picked by an uploaded index: no program depends on T."""
        Tp, W = x.shape[2], x.shape[-1]
        nr = min(64, Tp)
        tr0, idx = self.tail_index(T, Tp, nstate)
        if self._tin is None:
            win = self.pc.copy(x, tr0 * (W // 32), [1, 1, nr, W])
        else:  # traced: the tile-row offset is device data
            win = self.dc.copy_dyn(x, self._tin[f"tr0_{nstate}"], W // 32, [1, 1, nr, W])
        if W != C:
            win = self.cols(win, 0, C)
        win = ttnn.to_layout(ttnn.typecast(win, BF16), RM)
        hist = ttnn.concat([prev_bf, win], dim=2)  # [1,1,nstate+nr,C]
        ii = self._inp(f"tail{nstate}", lambda: idx, ttnn.uint32, RM)
        return ttnn.reshape(ttnn.embedding(ii, hist, layout=RM, dtype=BF16), [1, 1, nstate, C])

    def _zeros_rm(self, n, C, dtype):
        """Cached [1, 1, n, C] RM zeros (the state rows of a fresh slot; read-only)."""
        key = ("zeros_rm", n, C, dtype)
        if key not in self._consts:
            self._consts[key] = self.up(torch.zeros(1, 1, n, C), dtype, RM)
        return self._consts[key]

    @staticmethod
    def tail_index(T, Tp, nstate):
        """state_tail's tile-row offset tr0 and row index [1, nstate] int32 (rows T .. T+nstate-1 of [prev; x])."""
        nr = min(64, Tp)
        tr0 = max(0, min((T - nstate) // 32, (Tp - nr) // 32)) if T >= nstate else 0
        idx = [h if h < nstate else nstate + (h - nstate) - tr0 * 32 for h in range(T, T + nstate)]
        return tr0, torch.as_tensor(idx, dtype=torch.int32).reshape(1, nstate)

    def read_slot_rows_bf(self, st, slot, fresh):
        """State [n, 1, 32, C] bf16 TILE -> rows of `slot` as [1, 1, n, C] bf16 RM (zeros when fresh), picked by
        an uploaded index (no program per slot)."""
        n, C = st.shape[0], st.shape[-1]
        if fresh:
            return self._zeros_rm(n, C, BF16)
        r = ttnn.reshape(ttnn.to_layout(st, RM), [1, 1, n * 32, C])
        ii = self.up(
            torch.as_tensor([k * 32 + slot for k in range(n)], dtype=torch.int32).reshape(1, n), ttnn.uint32, RM
        )
        return ttnn.reshape(ttnn.embedding(ii, r, layout=RM, dtype=BF16), [1, 1, n, C])

    def read_slot_rows(self, st, slot, fresh):
        """State rows of `slot` as [1, 1, n, C] fp32 RM (zeros when fresh)."""
        n, C = st.shape[0], st.shape[-1]
        if fresh:
            return self._zeros_rm(n, C, FP32)
        bf = self.read_slot_rows_bf(st, slot, fresh)
        t = ttnn.typecast(ttnn.to_layout(bf, TILE), FP32)
        return self.rows_rm(ttnn.to_layout(t, RM), 0, n)

    def write_slot_rows(self, st, rows_rm, slot):
        """rows_rm [1, 1, n, C] RM -> state[:, 0, slot, :] (state [n, 1, 32, C] bf16 TILE), written in place:
        where(row == slot, rows, state) over the whole (small) state tensor, then ttnn.copy into its buffer."""
        n, C = st.shape[0], st.shape[-1]
        # mask = (row index == slot), once per state shape and request; the slot is a device scalar (preallocated
        # per slot; traced: the trace's input), so no per-slot state-sized constant is allocated while serving
        memo = self._req_masks if self._tin is None else self._tin
        mk = ("slotmask", n, C)
        if mk not in memo:
            ik = ("rowidx", n, C)
            if ik not in self._consts:
                self._consts[ik] = self.up(torch.arange(32.0).reshape(1, 1, 32, 1).repeat(n, 1, 1, C), BF16)
            sf = self._slot_f[slot] if self._tin is None else self._tin["slot_f"]
            memo[mk] = ttnn.eq(self._consts[ik], sf)
        mask = memo[mk]
        r = ttnn.repeat(ttnn.reshape(rows_rm, [n, 1, 1, C]), ttnn.Shape([1, 1, 32, 1]))
        r = ttnn.typecast(ttnn.to_layout(r, TILE), BF16)
        new = ttnn.where(mask, r, st)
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
        prev_bf = self.read_slot_rows_bf(st, slot, fresh)
        prev = self.read_slot_rows(st, slot, fresh)
        conv = self.tconv(cin, prev, p["taps"], c.ngram_size, key=("ple", li), fresh=fresh)
        self.write_slot_rows(st, self.state_tail(prev_bf, cin, cin.shape[-1], T, nstate), slot)
        return ttnn.add(ttnn.add(h, gv), ttnn.silu(conv))

    # -- GDN -------------------------------------------------------------------------------------------------------
    def _gdn_pro(self, li, a, y, z, T, slot, fresh, rowmask):
        """gdn after the projection, with the prologue as one program (tt/prefill_gdnpro.py)."""
        c = self.cfg
        Tp = y.shape[2]
        nk, nv = c.lk_heads // TP, c.lv_heads // TP
        kd, vd = nk * c.lk_dim, nv * c.lv_dim
        C = 2 * kd + vd
        prev_bf = self.read_slot_rows_bf(self.S.gdn_conv[li], slot, fresh)
        prev = self.read_slot_rows(self.S.gdn_conv[li], slot, fresh)
        self.write_slot_rows(self.S.gdn_conv[li], self.state_tail(prev_bf, y, C, T, c.lconv - 1), slot)
        cx = self._cx
        q, k, v, beta, g = self.gdnpro.run(
            y, cx.prev_tile(prev, fresh), cx.taps_full(("gdn", li), a["taps"]), rowmask, a["dt_bias"], a["neg_A"]
        )
        if self.dbg is not None:
            self.dbg.update(gdn_y=y, gdn_g=g, gdn_beta=beta)
        q = ttnn.reshape(q, [1, Tp, kd])
        k = ttnn.reshape(k, [1, Tp, kd])
        v = ttnn.reshape(v, [1, Tp, vd])
        g = ttnn.reshape(g, [1, Tp, nv])
        beta = ttnn.reshape(beta, [1, Tp, nv])
        return self._gdn_core(li, a, q, k, v, g, beta, z, Tp, slot, fresh)

    def gdn(self, li, a, xa, T, slot, fresh, rowmask):
        c = self.cfg
        Tp = xa.shape[2]
        nk, nv = c.lk_heads // TP, c.lv_heads // TP
        kd = nk * c.lk_dim
        vd = nv * c.lv_dim
        y = self.mm(xa, a["Wqkvzab"], dtype=FP32)  # [1,1,Tp,6176]
        z = self.cols(y, 2 * kd + vd, 2 * kd + 2 * vd)
        if self.gdnpro is not None:
            return self._gdn_pro(li, a, y, z, T, slot, fresh, rowmask)
        ab = ttnn.to_layout(self.cols(y, 2 * kd + 2 * vd, 2 * kd + 2 * vd + 2 * nv), RM)  # [1,1,Tp,32] b|a
        b = ttnn.to_layout(self.cols(ab, 0, nv), TILE)
        aa = ttnn.to_layout(self.cols(ab, nv, 2 * nv), TILE)
        beta = ttnn.multiply(ttnn.sigmoid(b), rowmask)
        g = ttnn.multiply(
            ttnn.multiply(ttnn.softplus(ttnn.add(aa, a["dtb_r"]), beta=1.0, threshold=20.0), a["negA_r"]), rowmask
        )
        C = 2 * kd + vd
        prev_bf = self.read_slot_rows_bf(self.S.gdn_conv[li], slot, fresh)
        prev = self.read_slot_rows(self.S.gdn_conv[li], slot, fresh)
        # new conv state = last 3 rows of [prev; x[:T]]
        self.write_slot_rows(self.S.gdn_conv[li], self.state_tail(prev_bf, y, C, T, c.lconv - 1), slot)
        if self.convk is not None:
            pt = self.convk.zero_prev if fresh else self.convk.prev_tile(prev)
            q, k, v = self.convk.run(y, pt, self.convk.taps_full(li, a["conv_taps"]))
            if self.dbg is not None:
                self.dbg.update(gdn_y=y, gdn_g=g, gdn_beta=beta)
            q = ttnn.reshape(q, [1, Tp, kd])
            k = ttnn.reshape(k, [1, Tp, kd])
            v = ttnn.reshape(v, [1, Tp, vd])
        else:
            conv = ttnn.silu(self.tconv(y, prev, a["taps"], 1, key=("gdn", li), fresh=fresh, C=C))
            if self.dbg is not None:
                self.dbg.update(gdn_y=y, gdn_conv=conv, gdn_g=g, gdn_beta=beta)
            q = ttnn.reshape(ttnn.typecast(self.cols(conv, 0, kd), BF16), [1, Tp, kd])
            k = ttnn.reshape(ttnn.typecast(self.cols(conv, kd, 2 * kd), BF16), [1, Tp, kd])
            v = ttnn.reshape(ttnn.typecast(self.cols(conv, 2 * kd, 2 * kd + vd), BF16), [1, Tp, vd])
        g = ttnn.reshape(g, [1, Tp, nv])
        beta = ttnn.reshape(beta, [1, Tp, nv])
        return self._gdn_core(li, a, q, k, v, g, beta, z, Tp, slot, fresh)

    def _gdn_core(self, li, a, q, k, v, g, beta, z, Tp, slot, fresh):
        """Chunked delta-rule scan, state write-back and the output stage (norm, gate, Wout)."""
        c = self.cfg
        nk, nv = c.lk_heads // TP, c.lv_heads // TP
        rec = self.S.gdn_rec[li]
        s0 = None
        if not fresh:  # the slot's state, copied at a runtime page offset (no program per slot)
            shp = [1] + list(rec.shape)[1:]
            n_pg = shp[1] * (shp[2] // 32) * (shp[3] // 32)
            s0 = self.pc.copy(rec, slot * n_pg, shp)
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
        if self._tin is None:
            ttnn.fill_cache(rec, s1, slot)
        else:  # traced: the slot's pages at an offset read from the device
            n_pg = rec.shape[1] * (rec.shape[2] // 32) * (rec.shape[3] // 32)
            self.dc.copy_to(rec, s1 if s1.dtype == rec.dtype else ttnn.typecast(s1, rec.dtype), self._tin["slot"], n_pg)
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
        if self.ropex is not None and x.dtype == FP32 and x.shape[-2] % 32 == 0 and D > 64:
            return self.ropex.run(x, cos, sin)
        x1, x2, rest = self.cols(x, 0, 32), self.cols(x, 32, 64), self.cols(x, 64, D)
        o1 = ttnn.subtract(ttnn.multiply(x1, cos), ttnn.multiply(x2, sin))
        o2 = ttnn.add(ttnn.multiply(x2, cos), ttnn.multiply(x1, sin))
        return ttnn.concat([o1, o2, rest], dim=-1)

    def cos_sin(self, pos):
        pos = np.asarray(pos)
        if self._fresh:  # fresh chunks (and their compressed keys): constant per Tp bucket, cached (warmup_shapes)
            key = ("cos_sin", int(pos[0]), len(pos), int(pos[1] - pos[0]) if len(pos) > 1 else 1)
            if key not in self._consts:
                self._consts[key] = self._cos_sin(pos)
            return self._consts[key]
        return self._cos_sin(pos)

    def _cos_sin(self, pos):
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

        if pre == 0 and Tp % 128 == 0:
            return self._qsa_aligned(li, a, T, p0, pt_row, ctx, q, gate, k, v, iq, ik)
        self.stats["unaligned"] += 1
        print(
            f"[prefill] WARNING: QSA chunk at p0={p0} (not a multiple of {BLOCK}) or Tp={Tp} (not a multiple of 128): "
            f"old path, compiles per offset ({self.stats['unaligned']} so far)",
            flush=True,
        )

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

    def _pages(self, pt_row, b0, nb, nvalid):
        """nb page ids for blocks b0.. : the slot's pages below nvalid, the scratch block above."""
        out = np.full(nb, self.S.scratch_block, dtype=np.int32)
        n = max(0, min(nb, nvalid - b0))
        out[:n] = pt_row[b0 : b0 + n]
        return out

    def _qsa_aligned(self, li, a, T, p0, pt_row, ctx, q, gate, k, v, iq, ik, sparse=None):
        """QSA for a chunk starting on a block boundary. Every program shape depends on Tp and the context bucket
        only: the chunk's Tp rows are written to the paged caches (rows past the allocated blocks go to the scratch
        block), the SDPA chunk start is a device tensor, the compressed keys of the whole context are gathered
        from the paged cache by a page list."""
        c = self.cfg
        Tp = q.shape[2]
        hd = c.head_dim
        nq = c.n_heads // TP
        Kc, Vc, Ic, Cc = self.S.k[li], self.S.v[li], self.S.idx_raw[li], self.S.idx_comp[li]
        b0 = p0 // BLOCK
        nb = Tp // BLOCK
        nvalid = ceil_to(p0 + T, BLOCK) // BLOCK
        key = ("pt_fill", p0, T, Tp)
        if key not in ctx:
            pg = self._pages(pt_row, b0, nb, nvalid)
            ctx[key] = self._inp("pt_fill", lambda: torch.as_tensor(pg).reshape(1, nb), ttnn.int32, RM)
        ptf = ctx[key]
        k_t, v_t, ik_t = (ttnn.typecast(t, BF16) for t in (k, v, ik))
        for cache, rows in ((Kc, k_t), (Vc, v_t), (Ic, ik_t)):
            ttnn.experimental.paged_fill_cache(cache, rows, ptf, batch_idx=0)
        # compressed keys for this chunk's groups, written block-wise (16 groups per block, TILE pads to 32)
        ik_rm = ttnn.to_layout(ik_t, RM)
        G = Tp // c.idx_ratio
        comp = self.comp_keys(ik_rm, p0 // c.idx_ratio, G, a, None)  # [1,1,G,128] fp32
        gpb = BLOCK // c.idx_ratio
        cb = ttnn.reshape(ttnn.to_layout(ttnn.typecast(comp, BF16), RM), [nb, 1, gpb, c.idx_dim])
        cb = ttnn.pad(cb, [(0, 0), (0, 0), (0, 32 - gpb), (0, 0)], 0.0)
        cb = ttnn.to_layout(ttnn.reshape(cb, [1, 1, nb * 32, c.idx_dim]), TILE)
        ttnn.experimental.paged_fill_cache(Cc, cb, ptf, batch_idx=0)

        # ---- attention over the context bucket
        if sparse is None:
            sparse = (p0 + T) // c.idx_ratio > c.idx_budget // c.idx_ratio
        qchunk = 128 if p0 % 128 == 0 else 64
        Lb = self.ctx_len(p0 + Tp)
        npages = Lb // BLOCK
        key = ("pt_attn", p0, T, Lb)
        if key not in ctx:
            pt = np.full(npages, pt_row[nvalid - 1], dtype=np.int32)
            pt[:nvalid] = pt_row[:nvalid]
            ctx[key] = (
                self._inp("pt_attn", lambda: torch.as_tensor(pt).reshape(1, npages), ttnn.int32, RM),
                self._inp("cs", lambda: torch.tensor([p0], dtype=torch.int32), ttnn.int32, RM),
                pt,
            )
        pt_dev, cs_dev, pt_host = ctx[key]
        mask = None
        if sparse:
            self.T("qsa_indexer")
            mask = self.sparse_mask_aligned(li, iq, p0, Tp, npages, pt_host, ctx)
            self.T("qsa_sdpa")
        if os.environ.get("QWEN4_PF_DEBUG"):
            print(f"[qsa L{li}] aligned p0={p0} T={T} Tp={Tp} Lb={Lb} qchunk={qchunk} sparse={sparse}", flush=True)
        pc = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=self.mesh.compute_with_storage_grid_size(),
            q_chunk_size=qchunk,
            k_chunk_size=qchunk,
            exp_approx_mode=False,
        )
        o = ttnn.transformer.chunked_scaled_dot_product_attention_ext(
            ttnn.typecast(q, BF16),
            Kc,
            Vc,
            pt_dev,
            chunk_start_idx_tensor=cs_dev,
            attn_mask=mask,
            scale=hd**-0.5,
            program_config=pc,
            compute_kernel_config=self.cc_sdpa,
            memory_config=DRAM,
        )  # [1,8,Tp,256]
        o = ttnn.experimental.nlp_concat_heads(o, memory_config=DRAM)  # [1,1,Tp,2048]
        o = ttnn.multiply(ttnn.typecast(o, FP32), ttnn.sigmoid(gate))
        return self.mm(ttnn.typecast(o, BF16), a["Wo"], dtype=FP32)

    def sparse_mask_aligned(self, li, iq, a0, Sq, npages, pt_host, ctx):
        """sparse_mask for a block-aligned chunk (a0 = p0, Sq = Tp): the compressed keys of groups [0, Lv/4) are
        gathered from the paged cache (this chunk's were just written) by the attention page list."""
        c = self.cfg
        R = c.idx_ratio
        Lv = npages * BLOCK
        gpb = BLOCK // R
        shp = [1, 1, npages * 32, c.idx_dim]
        if self._tin is None:
            blk = self.pc.gather(self.S.idx_comp[li], [int(x) for x in pt_host], c.idx_dim // 32, shp)
        else:  # traced: the page list is device data
            blk = self.pc.gather_idx(self.S.idx_comp[li], self._tin["pt_gather"], c.idx_dim // 32, shp)
        blk = ttnn.reshape(ttnn.to_layout(blk, RM), [npages, 1, 32, c.idx_dim])
        allc = ttnn.reshape(ttnn.slice(blk, [0, 0, 0, 0], [npages, 1, gpb, c.idx_dim]), [1, 1, Lv // R, c.idx_dim])
        return self._mask_from_keys(iq, allc, a0, Sq, Lv, ctx)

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
        iqb = iq
        if pre or Sq != Tp:
            qparts = []
            if pre:
                qparts.append(self.up(torch.zeros(1, c.idx_heads, pre, c.idx_dim), BF16, RM))
            qparts.append(ttnn.to_layout(ttnn.typecast(iq, BF16), RM))
            if Sq - pre - Tp:
                qparts.append(self.up(torch.zeros(1, c.idx_heads, Sq - pre - Tp, c.idx_dim), BF16, RM))
            iqb = ttnn.to_layout(ttnn.concat(qparts, dim=2), TILE)
        return self._mask_from_keys(iqb, allc, a0, Sq, Lv, ctx)

    @staticmethod
    def mask_rows(Sq, Lv):
        """Rows per slice of the sparse-mask build: the largest multiple of 32 dividing Sq whose fp32 [rows, Lv]
        temporary fits MASK_SLICE_BYTES (Sq itself when it fits: short contexts are built whole)."""
        lim = max(32, MASK_SLICE_BYTES // (4 * Lv) // 32 * 32)
        if Sq <= lim:
            return Sq
        r = lim
        while Sq % r:
            r -= 32
        assert Sq // r <= MASK_MAX_SLICES, (Sq, Lv, r)
        return r

    def _mask_sliced(self, sblk, thr, ts_d, iota, Sq, Lv, rows):
        """The mask of _mask_from_keys (block selection, mask2) built rows at a time with the same element-wise ops
        (bit-identical), each slice copied into its page range of the bf16 output: at most one slice's fp32
        temporaries live (at Lv 131072 and Sq 2560 the whole-height ones were 1.3 GB each)."""
        R = self.cfg.idx_ratio
        out = ttnn.empty([1, 1, Sq, Lv], dtype=BF16, layout=TILE, device=self.mesh, memory_config=DRAM)
        nbk = sblk.shape[-1]
        pps = rows // 32 * (Lv // 32)  # pages per slice
        for i in range(Sq // rows):
            r0, r1 = i * rows, (i + 1) * rows
            sb = ttnn.slice(sblk, [0, 0, r0, 0], [1, 1, r1, nbk])
            th = ttnn.slice(thr, [0, 0, r0, 0], [1, 1, r1, 1])
            sel = ttnn.repeat_interleave(ttnn.ge(sb, th), R, dim=3)
            sb.deallocate(True)
            th.deallocate(True)
            ts = ttnn.slice(ts_d, [0, 0, r0, 0], [1, 1, r1, 1])
            tail = ttnn.ge(iota, ts)
            ts.deallocate(True)
            self_f = ttnn.typecast(sel, FP32)
            sel.deallocate(True)
            lo = ttnn.logical_or(self_f, tail)
            self_f.deallocate(True)
            tail.deallocate(True)
            allowed = ttnn.typecast(lo, FP32)
            lo.deallocate(True)
            rs = ttnn.rsub(allowed, 1.0)
            allowed.deallocate(True)
            mf = ttnn.multiply(rs, NEG)
            rs.deallocate(True)
            m = ttnn.typecast(mf, BF16)
            mf.deallocate(True)
            self.dc.copy_to(out, m, self._slice_off[i], pps)
            m.deallocate(True)
        return out

    def _mask_from_keys(self, iq, allc, a0, Sq, Lv, ctx):
        """Additive mask [1,1,Sq,Lv] from indexer queries iq [1,H,Sq,128] (a0 frame) and the compressed keys of
        groups [0, Lv/4) (allc [1,1,Lv/4,128] bf16 RM)."""
        c = self.cfg
        R = c.idx_ratio
        iqb = ttnn.typecast(iq, BF16)
        # fresh chunks (p0 = 0: Sq = Tp bucket, Lv = context bucket, all created by warmup_shapes) keep their
        # constants; other chunks' live with the request (an allocation that outlives a request after a trace
        # capture would be overwritten by the replay)
        memo = self._consts if self._fresh else ctx
        key = ("idx_w", Sq)
        if key not in memo:
            memo[key] = self.up(torch.full((1, 1, Sq, c.idx_heads), 1.0 / math.sqrt(c.idx_dim)), BF16)
        wts = memo[key]
        kblk = ttnn.to_layout(allc, TILE)
        # seq_shard_axes=[0] (the size-1 mesh axis): every chip uses chunk_start_idx as-is. Unset, the op treats the
        # mesh as a sequence-parallel ring and chip r masks as if its queries started at a0 + r * Sq: chip 1 then
        # let future / incomplete groups into its top-k (its sparse mask differed from chip 0's).
        sblk = ttnn.experimental.indexer_score_dsa(
            iqb, kblk, wts, chunk_start_idx=a0, key_compression_ratio=R, seq_shard_axes=[0]
        )
        sblk = ttnn.to_layout(sblk, TILE)  # [1,1,Sq,NB] bf16, -inf past each query's complete groups
        k_top = c.idx_budget // R
        vals, _ = ttnn.topk(sblk, k_top, dim=-1, largest=True, sorted=True)
        if os.environ.get("QWEN4_PF_THR_OLD", "0") == "1":  # A/B only (same values, 3 programs instead of 1)
            thr = ttnn.to_layout(self.cols(ttnn.to_layout(vals, RM), k_top - 1, k_top), TILE)  # [1,1,Sq,1]
        else:  # the k-th largest score = the minimum of the sorted top-k (exact)
            thr = ttnn.min(vals, dim=-1, keepdim=True)  # [1,1,Sq,1]
        mask2 = os.environ.get("QWEN4_PF_MASK2", "1") == "1"  # bit-identical to token-level scores (MASK_CHECK)
        rows = self.mask_rows(Sq, Lv)
        if rows < Sq:  # long contexts: built in row slices (memory), same values
            assert mask2 and os.environ.get("QWEN4_PF_MASK_CHECK", "0") != "1"
        elif mask2 or os.environ.get("QWEN4_PF_MASK_CHECK", "0") == "1":
            # block-level selection expanded to tokens (each complete group's 4 tokens share its score); groups
            # past a query's complete groups are -inf in sblk and covered by the tail term below
            sel2 = ttnn.repeat_interleave(ttnn.ge(sblk, thr), R, dim=3)  # [1,1,Sq,Lv] 1/0
        if not mask2 and rows == Sq:
            # token-level scores: compressed keys repeated per token, ratio 1 (same dot products per complete group)
            ktok = ttnn.to_layout(ttnn.repeat_interleave(allc, R, dim=2), TILE)  # [1,1,Lv,128]
            stok = ttnn.to_layout(
                ttnn.experimental.indexer_score_dsa(
                    iqb, ktok, wts, chunk_start_idx=a0, key_compression_ratio=1, seq_shard_axes=[0]
                ),
                TILE,
            )
            sel = ttnn.ge(stok, thr)  # [1,1,Sq,Lv] 1/0
        elif rows == Sq:
            sel = sel2
        ik = ("iota", Lv)
        if ik not in memo:
            memo[ik] = self.up(torch.arange(Lv, dtype=torch.float32).reshape(1, 1, 1, Lv), FP32)
        p = torch.arange(a0, a0 + Sq, dtype=torch.float64)
        ts = (torch.floor((p + 1) / R) * R).float()
        if a0 == 0:  # fresh chunks: constant per Sq (cached; traced prefill uploads nothing here)
            tk = ("tail_ts", Sq)
            if tk not in self._consts:
                self._consts[tk] = self.up(ts.reshape(1, 1, Sq, 1), FP32)
            ts_d = self._consts[tk]
        else:
            ts_d = self.up(ts.reshape(1, 1, Sq, 1), FP32)
        if rows < Sq:
            return self._mask_sliced(sblk, thr, ts_d, memo[ik], Sq, Lv, rows)
        tail = ttnn.ge(memo[ik], ts_d)
        allowed = ttnn.typecast(ttnn.logical_or(ttnn.typecast(sel, FP32), tail), FP32)
        if os.environ.get("QWEN4_PF_MASK_CHECK", "0") == "1":
            al2 = ttnn.typecast(ttnn.logical_or(ttnn.typecast(sel2, FP32), tail), FP32)
            d = float(ttnn.to_torch(ttnn.get_device_tensors(ttnn.subtract(allowed, al2))[0]).abs().max())
            print(f"[mask check] a0={a0} Sq={Sq} Lv={Lv}: max |allowed - allowed2| = {d}", flush=True)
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
        if self.devroute is not None and self.bucketing():
            return self._moe_devroute(m, xm, idx, vals, Tp, sh)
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
        Mb = self.moe_block_rows(Tp)  # rows per expert block: weights are read once per block
        nblk_e = (counts + Mb - 1) // Mb
        nreal = int(nblk_e.sum())
        # block count on a ladder so the expert programs do not depend on the routing; pad blocks compute expert
        # `e_pad` on token-0 rows and are never read back
        NBLK = self.nblk_bucket(nreal) if self.bucketing() else nreal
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
        if NBLK > nreal:
            sp[nreal:, int(flat[order[-1]])] = 1.0  # the last real block's expert
        return self._moe_routed(m, xm, gidx, pos_of, sp, NBLK, Mb, wts, T, Tp, sh)

    def _moe_routed(self, m, xm, gidx, pos_of, sp, NBLK, Mb, wts, T, Tp, sh):
        c = self.cfg
        E = c.n_experts
        I = c.moe_inter // TP
        R = NBLK * Mb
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
        K = c.topk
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

    def _moe_devroute(self, m, xm, idx, vals, Tp, sh):
        """MOEK + COMBK with the route layout built on the device (kernels/prefill_route.cpp): every row of the
        padded chunk is routed (padding rows too: rows are independent, the real rows are bit-identical)."""
        c = self.cfg
        K = c.topk
        R = self.moek_rows(Tp)
        self.T("moe_route_dev")
        if self.route_tile and idx.dtype == ttnn.uint16:  # the route program reads the top-k tiles itself
            ids = idx
        else:
            ids = ttnn.reshape(ttnn.to_layout(ttnn.typecast(idx, ttnn.uint32), RM), [1, Tp * K])
        gi, inv, items = self.devroute.run(ids, Tp, R)
        self.T("moe_experts")
        x_rm = ttnn.reshape(ttnn.to_layout(xm, RM), [Tp, c.hidden])
        self.T("moe_e_kernel")
        dn = self.moek.run(x_rm, m["Wegu"], m["Wed"], None, R, gidx=gi, items_dev=items)
        self.T("moe_e_weight_gather")
        dn_rm = ttnn.reshape(ttnn.to_layout(dn, RM), [R, c.hidden])
        g = ttnn.reshape(ttnn.embedding(inv, dn_rm, layout=TILE, dtype=BF16), [K, 1, Tp, c.hidden])
        wk = ttnn.to_layout(
            ttnn.pad(ttnn.to_layout(ttnn.typecast(vals, FP32), RM), [(0, 0), (0, 0), (0, 0), (0, 32 - K)], 0.0), TILE
        )
        self.T("moe_e_sum")
        out = self.combk.run(g, wk, sh)
        for t in ([] if ids is idx else [ids]) + [gi, inv, items, dn, dn_rm, g, wk]:
            ttnn.deallocate(t)
        return out

    def _moe_kernel(self, m, xm, ids, wts, T, Tp, sh):
        """Routed experts in one program (expert-grouped rows), weighted sum via post_combine_reduce."""
        c = self.cfg
        K = c.topk
        gidx, pos_of, items, R = route_layout(ids, c.n_experts)
        if self.bucketing():  # the largest row count this Tp can route to: pad rows are never computed nor read
            Rb = self.moek_rows(Tp)
            gidx = np.concatenate([gidx, np.zeros(Rb - R, dtype=gidx.dtype)])
            R = Rb
        return self._moe_kernel_run(m, xm, gidx, pos_of, items, R, wts, T, Tp, sh)

    def _moe_kernel_run(self, m, xm, gidx, pos_of, items, R, wts, T, Tp, sh):
        c = self.cfg
        K = c.topk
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

    # -- warm-up -------------------------------------------------------------------------------------------------------
    def warmup_shapes(self, max_ctx, max_chunk=None, slot=0, log=print):
        """Compile every program a prefill chunk can run, so a trace captured afterwards sees no allocation from a
        later compile. Covers: every Tp bucket up to max_chunk (fresh and continuing chunks), every context bucket
        up to max_ctx for the QSA attention (both SDPA chunk sizes, with and without the sparse mask) and every MoE
        block count a chunk of that bucket can route to. Uses `slot` with every page on the scratch block (the
        slot's GDN/PLE state is left as junk: the next request there must start at p0 = 0, as after server start).
        Prefill starts that are not a multiple of 64 still compile (counted in self.stats['unaligned'])."""
        assert self.bucketing(), "warmup_shapes needs QWEN4_PF_BUCKET=1"
        c = self.cfg
        max_chunk = max_chunk or self.max_chunk
        t0 = time.time()
        n0 = self.mesh.num_program_cache_entries()
        tps = [b for b in self.BUCKETS if b <= self.padded_len(min(max_chunk, self.max_chunk))]
        pt = self.S.page_table
        saved = pt[slot].copy()
        pt[slot][:] = self.S.scratch_block
        timers, self.T.enabled = self.T.enabled, False
        try:
            lo = 0
            for Tp in tps:
                t1 = time.time()
                toks = [1000 + (i * 7919) % 50000 for i in range(Tp)]
                self.prefill(toks, slot, 0)
                if 2 * Tp <= max_ctx:
                    self.prefill(toks, slot, Tp)
                nq = self._warm_qsa(Tp, max_ctx)
                nm = self._warm_moe(Tp, lo)
                ttnn.synchronize_device(self.mesh)
                log(
                    f"[warmup] Tp={Tp}: {time.time() - t1:.1f} s ({nq} QSA context variants, {nm} MoE block counts), "
                    f"{self.mesh.num_program_cache_entries() - n0} programs so far"
                )
                lo = Tp
        finally:
            pt[slot][:] = saved
            self.S.ple_ctx.pop(slot, None)
            self.T.enabled = timers
        n = self.mesh.num_program_cache_entries() - n0
        log(f"[warmup] done: {n} programs in {time.time() - t0:.1f} s (Tp buckets {tps[0]}..{tps[-1]}, ctx {max_ctx})")
        return dict(programs=n, seconds=time.time() - t0, tp_buckets=tps)

    def _warm_qsa(self, Tp, max_ctx):
        c = self.cfg
        li = next(i for i, lw in self.W.layers.items() if lw.kind != "gdn")
        a = self.W.layers[li].attn
        nq = c.n_heads // TP
        z = lambda shape: ttnn.zeros(shape, dtype=FP32, layout=TILE, device=self.mesh, memory_config=DRAM)  # noqa
        q = z([1, nq, Tp, c.head_dim])
        gate = z([1, 1, Tp, nq * c.head_dim])
        k, v = z([1, 1, Tp, c.head_dim]), z([1, 1, Tp, c.head_dim])
        iq, ik = z([1, c.idx_heads, Tp, c.idx_dim]), z([1, 1, Tp, c.idx_dim])
        # all scratch, as long as the largest context bucket: the warm-up starts p0 = Lb - Tp can lie past the page
        # table's width when max_ctx is not a power of two (122880 -> bucket 131072); the program shapes depend on
        # Tp and Lb only
        npt = max(self.S.page_table.shape[1], self.ctx_len(max_ctx) // BLOCK)
        pt_row = np.full(npt, self.S.scratch_block, dtype=np.int32)
        n = 0
        for Lb in self.CTX_BUCKETS:
            if Lb < self.ctx_len(Tp) or Lb > self.ctx_len(max_ctx):
                continue
            for qc in (128, 64):
                p0 = Lb - Tp - (0 if qc == 128 else 64)
                if p0 < 0 or self.ctx_len(p0 + Tp) != Lb:
                    continue
                p0_min = max(0, ceil_to(Lb // 2 - Tp + 1, BLOCK))  # smallest start with this context bucket
                variants = []
                if p0_min <= 2050:
                    variants.append(False)
                if Lb > 2048:
                    variants.append(True)
                for sp in variants:
                    self._qsa_aligned(li, a, Tp, p0, pt_row, {}, q, gate, k, v, iq, ik, sparse=sp)
                    n += 1
        return n

    def _warm_moe(self, Tp, lo):
        """Every expert-block count a chunk with T in (lo, Tp] can route to (8 distinct experts per token)."""
        c = self.cfg
        E, K = c.n_experts, c.topk
        m = self.W.layers[0].moe
        xm = ttnn.zeros([1, 1, Tp, c.hidden], dtype=BF16, layout=TILE, device=self.mesh, memory_config=DRAM)
        sh = ttnn.zeros([1, 1, Tp, c.hidden], dtype=FP32, layout=TILE, device=self.mesh, memory_config=DRAM)
        pos_of = np.zeros(Tp * K, dtype=np.int64)
        wts = np.zeros((Tp, K), dtype=np.float32)
        if self.moek is not None:
            R = self.moek_rows(Tp)
            self._moe_kernel_run(m, xm, np.zeros(R, dtype=np.int64), pos_of, [(0, 0, 1)], R, wts, Tp, Tp, sh)
            return 1
        Mb = self.moe_block_rows(Tp)
        nmin = max(K, -(-(lo + 1) * K // Mb))
        nmax = Tp * K // Mb + min(E, Tp * K)
        vals = sorted({self.nblk_bucket(n) for n in range(nmin, nmax + 1)})
        for v in vals:
            sp = np.zeros((v, E), dtype=np.float32)
            sp[:, 0] = 1.0
            self._moe_routed(m, xm, np.zeros(v * Mb, dtype=np.int64), pos_of, sp, v, Mb, wts, Tp, Tp, sh)
        return len(vals)

    # -- whole model -------------------------------------------------------------------------------------------------
    def prefill(self, tokens, slot, p0, all_logits=False):
        tokens = [int(t) for t in tokens]
        out = []
        ctx = {}
        for s in range(0, len(tokens), self.max_chunk):
            ch = tokens[s : s + self.max_chunk]
            out.append(self._chunk(ch, slot, p0 + s, all_logits or s + self.max_chunk >= len(tokens), all_logits, ctx))
        self._req_masks = {}  # freed with the request (a traced prefill may replay over them)
        self._fresh = False
        self.T.stop()
        if all_logits:
            return torch.cat(out, 0)
        return out[-1][-1]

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

    def prepare(self, tokens, slot, p0, ctx):
        """Host side of a chunk (embedding, PLE ids/rows, RoPE tables) -> h [1,1,Tp,8192] fp32 on device."""
        c = self.cfg
        T = len(tokens)
        Tp = self.padded_len(T)
        fresh = p0 == 0
        ctx.update(T=T, Tp=Tp, slot=slot, p0=p0, fresh=fresh, pt_row=self.S.page_table[slot])
        self._req_masks = {}
        self._fresh = fresh
        self.T("embed_host")
        tok_t = torch.tensor(tokens, dtype=torch.long)
        pad_tok = torch.cat([tok_t, tok_t[-1:].repeat(Tp - T)])
        ctx["pad_tok"], ctx["tok_t"] = pad_tok, tok_t
        emb = self.ref.embed(pad_tok)  # [Tp, 2048] fp32 (bf16 values)
        ctx["emb_host"] = emb
        e = ttnn.typecast(self._inp("emb", lambda: emb.reshape(1, 1, Tp, c.hidden), BF16), FP32)
        h = ttnn.concat([e] * c.hc, dim=-1)  # [1,1,Tp,8192] fp32
        ctx["rowmask"] = self._inp("rowmask", lambda: (torch.arange(Tp) < T).float().reshape(1, 1, Tp, 1), FP32)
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
        ctx.setdefault("ple_host", {})[li] = pe
        self.T("ple")
        pe_d = self._inp(f"pe{li}", lambda: pe.reshape(1, 1, Tp, -1), BF16)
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
        r_last = None
        if all_logits:
            hs = h
        else:  # the 32-row tile block holding the last row, copied at a runtime offset (no program per T)
            W = h.shape[-1]
            hs = self.pc.copy(h, (T - 1) // 32 * (W // 32), [1, 1, 32, W])
            r_last = (T - 1) % 32
        if self.hcp is None:
            mixed, _ = self.hc_mix(self.W.final_hc, hs, with_inject=False)
            mixed = ttnn.typecast(mixed, BF16)
        else:
            mixed, _ = self.hcp.mix(self.W.final_hc, hs, with_inject=False)
        lg = self.mm(mixed, self.W.lm_head, dtype=FP32)  # [1,1,R,V/2] per chip
        lg_t = ttnn.to_torch(lg, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=-1))
        lg_t = lg_t.reshape(-1, lg_t.shape[-1])
        if all_logits:
            return lg_t[:T].float()
        return lg_t[r_last : r_last + 1].float()
