# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Prefill of Qwen4-35B-A3B on the 1x4 QB2 mesh (TP=4), v0: ttnn ops (doc/PREFILL.md).

Layout during prefill (per chunk of S tokens, Sp = S rounded up to 128, Sl = Sp / 4 rows per chip):
  residual r: TOKEN-SPLIT, chip c holds rows [c Sl, (c + 1) Sl) as 4 branch tensors [1, 1, Sl, 2048] fp32.
  GR reads run on the local rows only; x [Sl, 2048] -> bf16 -> all-gather -> [Sp, 2048] replicated;
  GDN (heads 8c..8c+7) / QSA (q heads 4c..4c+3) / MoE (expert intermediate 128c..) produce per-chip partials
  [Sp, 2048] fp32 -> reduce-scatter over rows -> y [Sl, 2048] -> r_b += c_b y.
Chunks run chunk-outer, layer-inner; each chunk continues from the previous chunk's state (GDN recurrent state +
conv history, QSA kv / kc / tail, PLE n-gram ctx + conv history). The same path serves a prefix-reuse suffix
(pos0 > 0, state imported from the decode layouts).

QSA attention belongs to the QSA prefill agent (tt/qsa_prefill.py QsaPrefill: y_part = qp(L, x, slot=, pos0=, S=));
until it exists `TorchQsa` runs the fp32 reference qsa() on the host (same contract: per-chip partial).

Decode state written (DeviceState layouts, tt/device_state.py): GDN state [B, 8, 128, 128] fp32 slot rows + conv
records; QSA kv / kc / tail by the QSA op; PLE conv ring + n-gram ctx exported for the generator.
"""

from __future__ import annotations

import math
import os
import time

import numpy as np
import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt import prefill_weights as PW

H = 2048
NCHIP = 4
EPS = 1e-6
NLAYERS = 40
QSA_LAYERS = tuple(range(3, 40, 4))
PLE_LAYER = 1
TOPK = 8
NEXP = 256
DRAM = ttnn.DRAM_MEMORY_CONFIG
# QWEN4_PF_SLICE=1: the row reads at S-dependent offsets (GDN conv history, PLE conv windows, last-token rows) by
# ttnn.slice (a program per offset) instead of the table gathers (bisect switch)
SLICE_ROWS = os.environ.get("QWEN4_PF_SLICE", "0") == "1"
ROWQ = 32 * NCHIP  # chunk row quantum: every chip holds whole tiles
# QSA's per-chunk transient per chip: scores [n, Gp] fp32 + mask [n, Tp] bfp8_b = n x bucket x (1 + 1088 / 1024) B;
# chunks at long contexts are halved until it fits the size the served path already holds (8192 rows at 172032)
QSA_TRANSIENT_B_PER = 1 + 1088 / 1024
QSA_TRANSIENT_MAX = 8192 * 172032 * QSA_TRANSIENT_B_PER  # 2.9 GB


# QSA_PF_SPARSE_MIN (tt/qsa_prefill.py): context buckets >= it run the sparse attention path (no mask; scores per query
# sub-chunk of qsa_prefill.sparse_q_chunk rows; the [v | k] rows Tb x 1 KiB; per row ~64 KiB of q / out / index rows)
QSA_SPARSE_MIN = int(os.environ.get("QSA_PF_SPARSE_MIN", "0"))


def qsa_transient(n, T):
    """bytes per chip of QSA's transient for a chunk of n rows ending at context T (its context bucket): scores + mask
    (dense path), or the sparse path's scores of one query sub-chunk + the [v | k] rows + per-row buffers"""
    from models.autoports.qwen_qwen4_35b_a3b.tt.qsa_prefill import ctx_bucket, sparse_q_chunk

    Tb = ctx_bucket(T, n)
    if QSA_SPARSE_MIN and Tb >= QSA_SPARSE_MIN:
        return min(n, sparse_q_chunk(Tb)) * Tb + Tb * 1024 + n * 65536
    return n * Tb * QSA_TRANSIENT_B_PER


# QSA_PF_512_ABOVE=T (opt-in; 0 = off): chunks ending past context T run 512 rows instead of 1024 (QSA transient
# halved at the longest contexts: the 1M warm-up's DRAM budget)
PF_512_ABOVE = int(os.environ.get("QSA_PF_512_ABOVE", "0"))


def chunk_at(pos, chunk):
    """rows of the next prefill chunk at context position pos: `chunk`, halved (down to 1024) while QSA's transient
    exceeds QSA_TRANSIENT_MAX (contexts > 172032: 4096 rows up to ~344K, 2048 above); 512 past PF_512_ABOVE"""
    n = chunk
    while n > 1024 and qsa_transient(n, pos + n) > QSA_TRANSIENT_MAX:
        n //= 2
    if PF_512_ABOVE and n == 1024 and pos + n > PF_512_ABOVE:
        n = 512
    return n


def ck(fid="hifi4"):
    f = {"hifi4": ttnn.MathFidelity.HiFi4, "hifi2": ttnn.MathFidelity.HiFi2, "lofi": ttnn.MathFidelity.LoFi}[fid]
    return ttnn.WormholeComputeKernelConfig(math_fidelity=f, math_approx_mode=False, fp32_dest_acc_en=True,
                                            packer_l1_acc=True)  # fmt: skip


CK4 = None  # set lazily (ttnn config objects)


def _cfg():
    global CK4
    if CK4 is None:
        CK4 = dict(hifi4=ck("hifi4"), hifi2=ck("hifi2"), lofi=ck("lofi"))
    return CK4


def opt_value(old, v: str):
    """an Opts value from its string form (QWEN4_PF_OPTS / --cmp-opt): bool 0/1, ttnn.Topology by name (Ring / Linear),
    else the old value's type"""
    if isinstance(old, bool):
        return bool(int(v))
    if isinstance(old, ttnn.Topology):
        return getattr(ttnn.Topology, v)
    return type(old)(v)


class Opts:
    """precision / path knobs (doc/PREFILL.md precision table)"""

    def __init__(self, **kw):
        self.gr_fid = "hifi4"  # GR matmuls (bf16 weights)
        self.dense_fid = "hifi4"  # bf8 dense / experts (HiFi2 biases the gain low: moe.y 0.993 vs 1.0002, layer 0)
        self.router_fid = "hifi4"
        self.moe_chunk = 8192  # tokens per MoE sub-pass (bounds the gathered rows)
        self.router_fp32_x = False  # router matmul on fp32 x (else bf16 x)
        self.xp = "kernel"  # routed experts: "kernel" (kernels/prefill/pf_xp on the decode bank layout) | "loop" (v0)
        self.xp_rm = True  # experts output: weighted bf16 row-major slabs (else fp32 tile slabs + fp32-weight combine)
        self.xp_mb = 12  # row tiles per expert work item (kernel; weights read once per item)
        self.inject_kernel = True  # r_b += y c_b in place as one kernel (kernels/prefill/pf_inj)
        self.gr_tail = True  # GR x = 1/4 sum sigmoid(u_b) n_b as one kernel (kernels/prefill/pf_grx)
        self.xp_items_dram = True  # experts kernel item lists from a DRAM table (fixed runtime args)
        self.xp_xrm = True  # experts kernel reads the x rows from the row-major activations (no gathered copy)
        # xp_split / xp_wact / xp_shared / gr_head / gr_mid on by default after pf_val2-4 (layer goldens, l1, gengold
        # P200 / P3000 not worse, 32K -5%, 4K -6%); QWEN4_PF_OPTS=xp_split=0,... reverts
        self.xp_split = True  # experts kernel: weights on RISC0, x rows + output rows on RISC1 (PFXP_SPLIT)
        self.xp_wact = True  # experts kernel (with xp_split): routing weight on the act rows before D (PFXP_WACT)
        # shared expert as bank slot 256 inside the experts kernel (9th slab; its gate applied in the combine): no
        # shared-expert ttnn ops, no sh_gu / sh_dn gather or copy
        self.xp_shared = True
        # top-8 of the fp32 router logits on device (ttnn.topk fp32, stable): reads back 8 values + 8 ids per token
        # instead of the 256 logits (host: softmax of the 8)
        self.route_dev = True
        self.gr_norm_w = False  # GR head: rms_norm with the fp32 (1 + hcw) weight (else rms_norm then multiply)
        self.gr_head = True  # GR head as one kernel (kernels/prefill/pf_grh: 4 norms x scale -> n fp32 + n16 concat)
        self.gr_mid = (
            True  # GR middle as one kernel (kernels/prefill/pf_grm: d -> h16 = silu(d / 4), c = 2 sigmoid(d / 4))
        )
        # GDN chunk rule with the recurrent state in fp32 (tt/gdn_chunk.py: the op's prep prim + our scan kernel);
        # the stock op's TF32 state decay drifts over long prompts (doc/PREFILL.md). On by default since the a1 rescore:
        # long KL 0.0576 -> 0.0177, top-1 87.6 -> 89.3 %, code unchanged; 32K +0.22 s. QWEN4_PF_OPTS=gdn_fp32_state=0 reverts
        self.gdn_fp32_state = True
        # gdn_fp32_state as one program (the op's fused structure with our kernels, GdnChunkFp32.run_fused), for calls
        # of >= gdn_fused_min rows. On by default after pf_gdnfused16b / pf_gdnspeed18 (accuracy = phased, 32K 4.235 ->
        # 4.107 s); QWEN4_PF_OPTS=gdn_fused=0 reverts
        self.gdn_fused = True
        # chunks end on absolute multiples of the chunk size (chunk_at(pos)): a resume at any position re-joins the cuts
        # of a cold run from 0, so prefix-cache hits give the same chunking (opt-in until validated)
        self.abs_cuts = False
        # with gdn_fused: fused only for calls of >= this many rows (measured crossover: phased is faster below 3072)
        self.gdn_fused_min = 3072
        # experts kernel: GU pushed per K chunk, D per bank, so the math overlaps the weight reads (PFXP_GU_STREAM,
        # bitwise equal); opt-in until gated
        self.xp_gus = False
        # MoE: the device top-8 is read back non-blocking (cpu(blocking=False) + record_event) and the all-gather of x,
        # the shared gate and the row-major x are queued before the host waits for it, so the device runs them while
        # the host routes and builds the expert tables (same numbers; opt-in until timed)
        self.moe_overlap = False
        # MoE routing plan on device (kernels/prefill/pf_plan_dm.cpp, PfPlan): the top-8 ids all-gathered on device, the
        # experts table and item lists built there (bit-identical to the host's); the host only reads back the 8 top
        # values for the routing weights (softmax, as before) and uploads them; implies moe_overlap. Default on: rel_dplan
        # (TTFT -45 ms at 128-699 tokens, served_check ALL PASS) and dlong_on vs dlong_off (4K 0.875 -> 0.817 s, 32K
        # 4.411 -> 4.302 s, 32K prefix + 1K suffix x12 0.433 -> 0.394 s median, flat per rep); QWEN4_PF_OPTS=moe_dev_plan=0
        self.moe_dev_plan = True
        # moe_dev_plan gates (0 = off): only chunks of <= moe_dev_plan_max_sp rows; moe_dev_plan_first: only chunks at
        # position 0 (a fresh prompt's first chunk, not a cached-prefix suffix)
        self.moe_dev_plan_max_sp = 0
        self.moe_dev_plan_first = False
        # inject folded into the next GR head (kernels/prefill/pf_grh -DPFGH_INJ: r_b <- y c_b + r_b, then the norms on
        # it, one program): the inject before a GR is deferred into that GR (same fp32 op order; needs gr_head and
        # inject_kernel; record runs and the PLE layer / last layer flush it with the inject kernel). Default on
        self.gr_inj = True  # p5_rel512_grinj: TTFT 150 tokens -15 ms, served_check ALL PASS (gr_inj=0 reverts)
        self.topology = ttnn.Topology.Linear
        for k, v in kw.items():
            assert hasattr(self, k), k
            setattr(self, k, v)
        # bisect overrides: QWEN4_PF_OPTS="route_dev=0,inject_kernel=0" (bools / ints)
        for kv in filter(None, os.environ.get("QWEN4_PF_OPTS", "").split(",")):
            k, v = kv.split("=")
            assert hasattr(self, k), k
            setattr(self, k, opt_value(getattr(self, k), v))


# ----------------------------------------------------------------------------------------------------- host helpers
def up_shard(mesh, t, dtype, layout=ttnn.TILE_LAYOUT):
    """t [NCHIP, ...] -> mesh tensor, chip c holds t[c] (shape t.shape[1:] with a leading 1)"""
    h = ttnn.from_torch(t.contiguous(), dtype=dtype, layout=layout, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
    return ttnn.to_device(h, mesh, memory_config=DRAM)  # two steps: a large from_torch(device=mesh) can stall


def up_rep(mesh, t, dtype, layout=ttnn.TILE_LAYOUT):
    h = ttnn.from_torch(t.contiguous(), dtype=dtype, layout=layout, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
    return ttnn.to_device(h, mesh, memory_config=DRAM)


def chip(t, c=0):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[c])


def chips(t):
    return [ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)]


def rows_of(t, S):
    """token-split [1, 1, Sl, W] mesh tensor -> host [S, W] fp32 (chips' rows in order)"""
    return torch.cat([x.float().reshape(-1, x.shape[-1]) for x in chips(t)])[:S]


def fused_const_tiles(mesh, C=32):
    eye = torch.eye(C)
    tril = torch.tril(torch.ones(C, C))
    ones = torch.ones(C, C)
    ii, jj = torch.arange(32)[:, None], torch.arange(32)[None, :]
    lo_i, lo_j = ii < 16, jj < 16
    masks = torch.cat([(lo_i & lo_j).float(), (~lo_i & ~lo_j).float(), (~lo_i & lo_j).float()], 1)
    return tuple(up_rep(mesh, t.reshape(1, 1, *t.shape), ttnn.float32) for t in (eye, tril, ones, masks))


def route_host(logits, top_k=TOPK, norm=True):
    """reference moe() routing on fp32 logits [S, 256] -> ids [S, 8], w [S, 8]. softmax is monotonic and the
    renormalised top-k weights are softmax over the top-k logits alone (the partition function cancels), so the top-k
    runs on the logits (same ids; weights within 3e-7 of softmax-then-renormalise; 8.5 vs 11.7 ms at 32K)"""
    v, i = torch.topk(logits.float(), top_k, dim=-1)
    if norm:
        return i, torch.softmax(v, dim=-1)
    return i, torch.softmax(logits.float(), dim=-1).gather(-1, i)


def route_dev(logits, S, top_k=TOPK):
    """route_host on device: fp32 top-k of the token-split router logits [1, 1, Sl, 256] (ttnn.topk, fp32 values,
    uint32 ids, stable ties) -> host ids [S, 8], weights = softmax of the 8 logits (fp32)"""
    v, i = ttnn.topk(logits, top_k, dim=-1, largest=True, sorted=True, stable=True)
    vh = rows_of(v, S)[:, :top_k]
    ih = torch.cat([x.reshape(-1, x.shape[-1])[:, :top_k].long() for x in chips(i)])[:S]
    ttnn.deallocate(v)
    ttnn.deallocate(i)
    return ih, torch.softmax(vh, dim=-1)


def route_dev_start(mesh, logits, top_k=TOPK):
    """route_dev, first half: the device top-k and a non-blocking read of it; returns a handle for route_dev_finish
    (the read completes in queue order: work enqueued after this call runs on device while the host waits)"""
    v, i = ttnn.topk(logits, top_k, dim=-1, largest=True, sorted=True, stable=True)
    vh, ih = v.cpu(blocking=False), i.cpu(blocking=False)
    return v, i, vh, ih, ttnn.record_event(mesh, 0)


def route_dev_finish(h, S, top_k=TOPK):
    """route_dev, second half: wait for the read of route_dev_start, then the same host ids / weights as route_dev"""
    v, i, vh, ih, ev = h
    ttnn.event_synchronize(ev)
    vv = torch.cat([ttnn.to_torch(x).float().reshape(-1, x.shape[-1]) for x in ttnn.get_device_tensors(vh)])[:S]
    ii = torch.cat([ttnn.to_torch(x).reshape(-1, x.shape[-1])[:, :top_k].long() for x in ttnn.get_device_tensors(ih)])
    ttnn.deallocate(v)
    ttnn.deallocate(i)
    return ii[:S], torch.softmax(vv[:, :top_k], dim=-1)


QSA_BLOCK_TOK = 128  # tokens per QSA block-table entry (tt/qsa_prefill.BLOCK_TOK)


def warm_buckets(buckets, max_tokens):
    """the buckets Prefill.warm can run: its prompts reach `bucket` tokens (bucket - 1, or 1 + bucket - 1 with
    QWEN4_PF_WARM_CONT), so a bucket above the slot's token capacity (the QSA block table, i.e. the state's
    max_seq_len) is skipped; such chunks cannot occur there either. max_tokens None: no limit"""
    return [b for b in buckets if max_tokens is None or b <= max_tokens]


def expert_plan(ids, S, Sp):
    """ids [S, 8] -> (experts [(e, row0, nrows_padded, n)], idx [Npad] token per sorted row, pos [Sp, 8] row of each
    (token, k) pair; padded tokens point at row 0 with weight 0). Vectorized (host time ~1 ms at 8K tokens)."""
    e = ids.reshape(-1).long()
    tok = torch.arange(S).repeat_interleave(TOPK)
    order = torch.argsort(e * (S + 1) + tok, stable=True)
    counts = torch.bincount(e, minlength=NEXP)
    padded = (counts + 31) // 32 * 32
    row0 = torch.cumsum(padded, 0) - padded  # first sorted row of each expert
    first = torch.cumsum(counts, 0) - counts  # first index in `order` of each expert
    es = e[order]
    rank = torch.arange(order.numel()) - first[es]  # rank of each pair within its expert
    rows = row0[es] + rank
    npad = int(padded.sum())
    idx = torch.zeros(npad, dtype=torch.int64)
    idx[rows] = tok[order]
    pos = torch.zeros(Sp, TOPK, dtype=torch.int64)
    pos.view(-1)[: S * TOPK][order] = rows
    nz = torch.nonzero(counts).flatten().tolist()
    plan = [(ex, int(row0[ex]), int(padded[ex]), int(counts[ex])) for ex in nz]
    return plan, idx, pos


# ----------------------------------------------------------------------------------------------------- state carry
class Carry:
    """per-prompt continuation state between chunks (device tensors per chip + small host parts)"""

    def __init__(self):
        self.pos = 0
        self.gdn = {}  # L -> dict(S=[1,8,128,128] fp32 TILE, hist=[1,3,2048] bf16 RM)
        self.qsa = {}  # L -> host st dict (TorchQsa)
        self.ple_ctx = None  # torch [2] long (last two ids), None = EOS-initialised
        self.ple_conv = None  # torch [8192, 9] fp32 (last 9 norm_conv(gated_value) rows, oldest first)
        self.last_logits = None

    def release(self):
        """free the device tensors (GDN S / hist per layer); call once the state is in DeviceState
        (write_gdn_state) and the prompt will not be continued from this carry"""
        for cs in self.gdn.values():
            for t in cs.values():
                if t is not None and t.is_allocated():
                    ttnn.deallocate(t)
        self.gdn = {}


class TorchQsa:
    """QSA prefill fallback (host fp32 reference qsa()) with the QSA agent's contract: returns the per-chip partial
    y / 4 on every chip (sum over chips = y exactly)."""

    def __init__(self, mesh, layers):
        from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint
        from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_ref import model

        self.M = model()
        self.cfg = self.M.Cfg()
        self.mesh = mesh
        ckp = Checkpoint()
        self.W = {L: {k: v for k, v in ckp.layer(L).items() if k.startswith("self_attn.")} for L in layers}

    def __call__(self, L, x, *, S, pos0, carry: Carry, rec=None):
        xs = chip(x, 0).float().reshape(-1, H)[:S]
        st = carry.qsa.setdefault(L, {})
        y = self.M.qsa(self.cfg, xs, self.W[L], st, pos0, rec)
        Sp = x.shape[-2]
        yp = torch.zeros(Sp, H)
        yp[:S] = y / NCHIP
        return up_rep(self.mesh, yp.reshape(1, 1, Sp, H), ttnn.float32)


# ----------------------------------------------------------------------------------------------------- the model
class Prefill:
    def __init__(self, mesh, layers=range(NLAYERS), root=PW.ROOT, qsa=None, opts: Opts | None = None,head=True, ple_table=None, ple_dev=None, xp_banks=None, dense_src=None, buckets=None):  # fmt: skip
        """qsa: QsaPrefill-like callable (L, x, slot=, pos0=, S=) or None -> TorchQsa. ple_table: host NgramTable
        (reference) or None (loaded on first use). ple_dev: device n-gram table (served: the decode stage's
        tt/mk/ple_stage.PleTable, one copy; tests: CompactPleTable) -> the lookup runs on device. xp_banks: {L: the decode
        Experts stage's bank tensor (tt/mk/experts.py, ks 2, expert e at slot e; served: one copy)} -> those layers'
        expert weights are not loaded from the prefill cache. dense_src: {L: decode handles} (tt/prefill_dense.py):
        those layers' GDN in/out, router and shared expert are gathered from the decode tensors per chunk."""
        self.mesh = mesh
        self.layers = list(layers)
        self.o = opts or Opts()
        t0 = time.time()
        xp_banks = xp_banks or {}
        if xp_banks:
            assert self.o.xp == "kernel", "decode expert banks need the experts kernel"
        self.dense = None
        if dense_src and self.o.xp_shared:  # the shared expert is read in the experts kernel from the bank
            dense_src = {
                L: {k: v for k, v in d.items() if k not in ("bank", "bank_experts")} for L, d in dense_src.items()
            }
        if dense_src:
            from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_dense import DenseFromDecode

            self.dense = DenseFromDecode(mesh, dense_src)
        skip = (
            lambda L: (("xp_gu", "xp_dn") if L in xp_banks else ())
            + (tuple(self.dense.names(L)) if self.dense else ())  # noqa: E731
            + (("sh_gu", "sh_dn") if (self.o.xp_shared and L in xp_banks) else ())
        )
        self.w = {L: PW.load(mesh, L, root, skip=skip(L)) for L in self.layers}
        if self.o.xp == "kernel":
            from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_gather import ExpertsToBank
            from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_xp import PfCombine, PfCombineRM, PfExperts

            # v0 cache -> the decode bank layout on device (served: the decode Experts stage's tensor, one copy)
            if self.o.xp_shared:
                assert self.o.xp_rm and self.o.xp_xrm, "xp_shared needs the row-major slab path"
            conv = ExpertsToBank(mesh, shared=self.o.xp_shared)
            for L in self.layers:
                w = self.w[L]
                if L in xp_banks:
                    w["xp_bank"] = xp_banks[L]
                elif self.o.xp_shared:  # slot 256 = the shared expert (as the decode MoE stage's tensor)
                    gu, dn, sgu, sdn = w.pop("xp_gu"), w.pop("xp_dn"), w.pop("sh_gu"), w.pop("sh_dn")
                    w["xp_bank"] = conv(gu, dn, sgu, sdn)
                    for t in (gu, dn, sgu, sdn):
                        ttnn.deallocate(t)
                else:
                    w["xp_bank"] = conv(w.pop("xp_gu"), w.pop("xp_dn"))
            conv.release()
            self.xpk = PfExperts(mesh, None, mb=self.o.xp_mb, fid=self.o.dense_fid, items_dram=self.o.xp_items_dram,
                                 split=self.o.xp_split, wact=self.o.xp_wact, gu_stream=self.o.xp_gus)  # fmt: skip
            self.xp_items = self.xpk.items_buffer() if self.o.xp_items_dram else None
            if self.o.moe_dev_plan:
                from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_xp import PfPlan

                self.xpp = PfPlan(mesh, self.xpk)
            self.comb = PfCombine(mesh)
            self.combr = PfCombineRM(mesh)
        # LM head from the decode copy (dense_src[39]["lm_head"] = the head stage's HeadMatvec): no prefill copy
        lm_src = (dense_src or {}).get(NLAYERS - 1, {}).get("lm_head") if head else None
        self.lm_dec = None
        if lm_src is not None:
            from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_dense import HeadFromDecode

            self.lm_dec = HeadFromDecode(mesh, lm_src)
        self.head = PW.load(mesh, "head", root, skip=("lm_head",) if lm_src is not None else ()) if head else None
        self.load_s = time.time() - t0
        self.qsa_ext = qsa
        # chunk length buckets: a chunk of S tokens runs at Sp = the smallest bucket >= S (every program shape is one
        # of the buckets; warm() compiles them all before a decode trace capture); None: Sp = S rounded to ROWQ
        self.buckets = tuple(sorted(buckets)) if buckets else None
        assert not self.buckets or all(b % ROWQ == 0 for b in self.buckets), self.buckets
        qls = [L for L in self.layers if L in QSA_LAYERS]
        self.qsa_t = TorchQsa(mesh, qls) if (qsa is None and qls) else None
        self.consts = fused_const_tiles(mesh)
        self.zero_start = up_rep(mesh, torch.zeros(1, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        self._small_dev()
        self.ple_table = ple_table
        self.ple_dev = ple_dev
        self.emb = None
        if head:
            emb = torch.load(f"{root}/head/embed.pt")
            self.emb = up_rep(mesh, emb, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        self.timing = {}
        self.prof = False
        self.prof_t = {}
        self._t_last = time.perf_counter()

    # ---- small per-layer device constants
    def _small_dev(self):
        m = self.mesh
        self.sd = {}
        groups = [("mix", self.head["small"])] if self.head else []
        for L in self.layers:
            groups += [((L, "attn"), self.w[L]["small"]), ((L, "mlp"), self.w[L]["small"])]
        for key, sm in groups:
            name = key if isinstance(key, str) else key[1]
            hcw = sm[f"{name}_hcw"].reshape(4, 1, 1, 1, H)
            self.sd[key] = [up_rep(m, 1.0 + hcw[b], ttnn.float32) for b in range(4)]
        for L in self.layers:
            sm = self.w[L]["small"]
            if "gdn_A_log" in sm:
                nega = -torch.exp(sm["gdn_A_log"]).reshape(NCHIP, 1, 1, 1, 8)
                dt = sm["gdn_dt_bias"].reshape(NCHIP, 1, 1, 1, 8)
                self.sd[(L, "gdn")] = dict(
                    nega=up_shard(m, nega, ttnn.float32), dt=up_shard(m, dt, ttnn.float32),
                    norm=up_rep(m, sm["gdn_norm"].reshape(1, 1, 128), ttnn.bfloat16),
                    taps=[ttnn.reshape(ttnn.slice(self.w[L]["gdn_taps"], [0, 0, j, 0], [1, 1, j + 1, H]), (1, 1, H))
                          for j in range(4)],
                )  # fmt: skip

    # ---- GatedResidual on local rows
    def gr(self, r, key, wdi, wu, inject=True, rec=None, inj=None):
        """inj: a deferred inject (y, c) applied to r in the head first (Opts.gr_inj; r updated in place)"""
        cfg = _cfg()
        f = cfg[self.o.gr_fid]
        Sl = r[0].shape[-2]
        ns = []
        assert inj is None or self.o.gr_head
        if self.o.gr_head:
            if not hasattr(self, "grh"):
                from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_gr import PfGrHead

                self.grh = PfGrHead(self.mesh)
            n16, ns = self.grh.run(r, self.sd[key], inj=inj)
            self.mark("gr.head")
        for b in range(4 if not self.o.gr_head else 0):
            if self.o.gr_norm_w:  # the (1 + hcw) scale as the norm's weight (one op per branch)
                ns.append(ttnn.rms_norm(r[b], weight=self.sd[key][b], epsilon=EPS, compute_kernel_config=cfg["hifi4"],
                                        memory_config=DRAM))  # fmt: skip
                continue
            n = ttnn.rms_norm(r[b], epsilon=EPS, compute_kernel_config=cfg["hifi4"], memory_config=DRAM)
            ns.append(ttnn.multiply(n, self.sd[key][b], memory_config=DRAM))
        if not self.o.gr_head:
            n16 = ttnn.concat([ttnn.typecast(n, ttnn.bfloat16) for n in ns], dim=3, memory_config=DRAM)
        d = ttnn.matmul(n16, wdi, dtype=ttnn.float32, compute_kernel_config=f, memory_config=DRAM)
        self.mark("gr.w_down")
        ttnn.deallocate(n16)
        if self.o.gr_mid:
            if not hasattr(self, "grm"):
                from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_gr import PfGrMid

                self.grm = PfGrMid(self.mesh)
            h16, cm = self.grm.run(d)
            h = h16
        else:
            h = ttnn.silu(ttnn.multiply(ttnn.slice(d, [0, 0, 0, 0], [1, 1, Sl, 256]), 0.25), memory_config=DRAM)
            h16 = ttnn.typecast(h, ttnn.bfloat16)
        self.mark("gr.mid")
        u = ttnn.matmul(h16, wu, dtype=ttnn.float32, compute_kernel_config=f, memory_config=DRAM)
        self.mark("gr.w_up")
        if self.o.gr_tail:
            if not hasattr(self, "grx"):
                from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_gr import PfGrTail

                self.grx = PfGrTail(self.mesh)
            x = self.grx.run(u, ns)
            m = u
        else:
            m = ttnn.sigmoid(u, memory_config=DRAM)
            x = None
            for b in range(4):
                mb = ttnn.slice(m, [0, 0, 0, H * b], [1, 1, Sl, H * (b + 1)])
                t = ttnn.multiply(mb, ns[b], memory_config=DRAM)
                x = t if x is None else ttnn.add(x, t, memory_config=DRAM)
            x = ttnn.multiply(x, 0.25, memory_config=DRAM)
        c = None
        if self.o.gr_mid:
            c = cm if inject else None
            if not inject:
                ttnn.deallocate(cm)
        elif inject:
            ci = ttnn.slice(d, [0, 0, 0, 256], [1, 1, Sl, 288])
            c = ttnn.multiply(ttnn.sigmoid(ttnn.multiply(ci, 0.25)), 2.0, memory_config=DRAM)  # cols 0..3 valid
        if rec is not None:
            rec["x"], rec["c"] = x, c
        for t in ns + [d, h] + ([h16] if h16 is not h else []) + [u] + ([m] if m is not u else []):
            ttnn.deallocate(t)
        return x, c

    def inject(self, r, y, c):
        if self.o.inject_kernel:
            if not hasattr(self, "inj"):
                from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_gr import PfInject

                self.inj = PfInject(self.mesh)
            return self.inj.run(r, y, c)
        Sl = y.shape[-2]
        out = []
        for b in range(4):
            cb = ttnn.slice(c, [0, 0, 0, b], [1, 1, Sl, b + 1])
            out.append(ttnn.add(r[b], ttnn.multiply(y, cb), memory_config=DRAM))
            ttnn.deallocate(r[b])
        return out

    def gather(self, x):
        return ttnn.all_gather(x, 2, cluster_axis=1, topology=self.o.topology, memory_config=DRAM)

    def rscatter(self, y):
        return ttnn.reduce_scatter(
            y, 2, cluster_axis=1, topology=self.o.topology, memory_config=DRAM, use_l1_small_for_semaphores=True
        )  # fmt: skip  (persistent semaphores out of the parked L1 range)

    # ---- GDN (heads 8c..8c+7), x replicated [1, 1, Sp, 2048] bf16
    def gdn(self, L, x, S, carry: Carry, rec=None, persist=False):
        """persist: the new state is copied into the carry's tensors (fixed addresses: trace capture)"""
        cfg = _cfg()
        w, sd = self.w[L], self.sd[(L, "gdn")]
        Sp = x.shape[-2]
        cs = carry.gdn.get(L)
        if cs is None:
            cs = dict(S=up_rep(self.mesh, torch.zeros(1, 8, 128, 128), ttnn.float32),
                      hist=up_rep(self.mesh, torch.zeros(1, 3, H), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT))  # fmt: skip
        proj = ttnn.matmul(
            x, w["gdn_in"], dtype=ttnn.bfloat16, compute_kernel_config=cfg[self.o.dense_fid], memory_config=DRAM
        )  # fmt: skip  [1,1,Sp,3104]
        self.mark("gdn.in_proj")  # op-level profile sub-stages (prof only; the stage mark charges the rest)
        p3 = ttnn.reshape(proj, (1, Sp, 3104))
        q, k, v = ttnn.experimental.kda.qkv_causal_conv1d_silu(
            p3, cs["hist"], *sd["taps"], 512, 512, 1024,
            program_config=ttnn.QkvCausalConv1dSiluProgramConfig(channel_chunk_size=512),
            actual_start=self.zero_start, predecessor_carry=cs["hist"], memory_config=DRAM,
        )  # fmt: skip
        # next conv history: the last 3 VALID pre-conv rows (rows S-3..S-1; earlier history if S < 3)
        # (row offsets are gather-table data: one program per bucket for every S; QWEN4_PF_SLICE=1: ttnn.slice)
        if SLICE_ROWS:
            qkv_rm = ttnn.to_layout(ttnn.slice(proj, [0, 0, max(0, S - 32), 0], [1, 1, S, H]), ttnn.ROW_MAJOR_LAYOUT)
            tail = ttnn.reshape(qkv_rm, (1, qkv_rm.shape[-2], H))
            if S >= 3:
                hist = ttnn.slice(tail, [0, tail.shape[1] - 3, 0], [1, tail.shape[1], H])
            else:
                hist = ttnn.concat([ttnn.slice(cs["hist"], [0, S, 0], [1, 3, H]), tail], dim=1)
        else:
            tr0 = max(0, S - 3) // 32
            qkv_rm = ttnn.to_layout(self.tile_rows(proj, [tr0, tr0 + 1 if tr0 + 1 < Sp // 32 else tr0], 2048,
                                                   ttnn.bfloat16, ntile=H // 32), ttnn.ROW_MAJOR_LAYOUT)  # fmt: skip
            hist = self.hist_rows(qkv_rm, cs["hist"], [S - 3 + i - tr0 * 32 for i in range(3)])
        z = ttnn.slice(proj, [0, 0, 0, 2048], [1, 1, Sp, 3072])
        ab = ttnn.typecast(ttnn.slice(proj, [0, 0, 0, 3072], [1, 1, Sp, 3104]), ttnn.float32)
        a = ttnn.slice(ab, [0, 0, 0, 0], [1, 1, Sp, 8])
        b = ttnn.slice(ab, [0, 0, 0, 8], [1, 1, Sp, 16])
        beta = ttnn.sigmoid(b, memory_config=DRAM)
        g = ttnn.multiply(sd["nega"], ttnn.softplus(ttnn.add(a, sd["dt"]), beta=1.0, threshold=20.0),
                          memory_config=DRAM)  # fmt: skip
        if S < Sp:
            mk = torch.zeros(1, 1, Sp, 1)
            mk[..., :S, :] = 1.0
            mk = up_rep(self.mesh, mk, ttnn.float32)
            beta = ttnn.multiply(beta, mk)
            g = ttnn.multiply(g, mk)
        beta = ttnn.reshape(beta, (1, Sp, 8))
        g = ttnn.reshape(g, (1, Sp, 8))
        eye, tril, ones, masks = self.consts
        self.mark("gdn.conv_gates")
        if self.o.gdn_fp32_state and not hasattr(self, "gdnc"):
            from models.autoports.qwen_qwen4_35b_a3b.tt.gdn_chunk import GdnChunkFp32

            self.gdnc = GdnChunkFp32(self.mesh)
        gdn_rule = (
            (
                lambda *t, **kw: (
                    self.gdnc.run_fused
                    if self.o.gdn_fused and t[0].shape[-2] >= self.o.gdn_fused_min
                    else self.gdnc.run
                )(*t[:5], cs["S"], self.consts)
            )
            if self.o.gdn_fp32_state
            else ttnn.transformer.chunk_gated_delta_rule
        )
        o, fs = gdn_rule(
            q,
            k,
            v,
            g,
            beta,
            scale=128**-0.5,
            initial_state=cs["S"],
            output_final_state=True,
            chunk_size=32,
            output_head_major=True,
            eye=eye,
            tril=tril,
            ones=ones,
            masks=masks,
        )  # fmt: skip  o [8, Sp, 128] fp32 TILE
        self.mark("gdn.core")
        n = ttnn.rms_norm(o, weight=sd["norm"], epsilon=EPS, compute_kernel_config=cfg["hifi4"], memory_config=DRAM)
        n = ttnn.experimental.nlp_concat_heads(ttnn.reshape(n, (1, 8, Sp, 128)), memory_config=DRAM)  # [1,1,Sp,1024]
        gated = ttnn.multiply(n, ttnn.sigmoid(z), dtype=ttnn.bfloat16, memory_config=DRAM)
        self.mark("gdn.norm_gate")
        y = ttnn.matmul(gated, w["gdn_out"], dtype=ttnn.float32, compute_kernel_config=cfg[self.o.dense_fid],
                        memory_config=DRAM)  # fmt: skip
        self.mark("gdn.out_proj")
        if rec is not None:
            rec["core_out"] = o
            cat = lambda t, n: torch.cat([u.float().reshape(-1, n) for u in chips(t)], 1)[:S]  # noqa: E731
            rec["z"], rec["g"], rec["beta"] = cat(z, 1024), cat(g, 8), cat(beta, 8)
            rec["qkv_conv"] = torch.cat([cat(q, 512), cat(k, 512), cat(v, 1024)], 1)
        for t in (proj, q, k, v, a, b, ab, gated, n, qkv_rm):
            ttnn.deallocate(t)
        if persist:
            ttnn.copy(fs, cs["S"])
            ttnn.copy(hist, cs["hist"])
            ttnn.deallocate(fs)
            ttnn.deallocate(hist)
            carry.gdn[L] = cs
            return y
        if L in carry.gdn:
            ttnn.deallocate(carry.gdn[L]["S"])
        carry.gdn[L] = dict(S=fs, hist=hist)
        return y

    # ---- MoE: x local [1,1,Sl,2048] fp32
    def moe(self, L, x, S, rec=None):
        cfg = _cfg()
        w = self.w[L]
        Sl = x.shape[-2]
        Sp = Sl * NCHIP
        x16 = ttnn.typecast(x, ttnn.bfloat16)
        xr = x if self.o.router_fp32_x else x16
        logits = ttnn.matmul(xr, w["router"], dtype=ttnn.float32, compute_kernel_config=cfg[self.o.router_fid],
                             memory_config=DRAM)  # fmt: skip
        mc = max(128, self.o.moe_chunk // 128 * 128)
        o = self.o
        dplan = (o.moe_dev_plan and o.route_dev and rec is None and Sp <= mc and o.xp == "kernel" and o.xp_rm
                 and o.xp_xrm and o.xp_items_dram
                 and (not o.moe_dev_plan_max_sp or Sp <= o.moe_dev_plan_max_sp)
                 and (not o.moe_dev_plan_first or getattr(self, "_pos0", 0) == 0))  # fmt: skip
        ovl = (o.moe_overlap or dplan) and o.route_dev and rec is None and not self.prof
        ids_g = None
        if ovl:  # read the top-8 back while the device runs the gather / shared gate / row-major x below
            rh = route_dev_start(self.mesh, logits)
            if dplan:  # every chip gets all tokens' ids for the device plan
                ids_g = ttnn.all_gather(rh[1], 2, cluster_axis=1, topology=o.topology, memory_config=DRAM)
        elif self.o.route_dev:
            ids, wts = route_dev(logits, S)
            lg = rows_of(logits, S) if rec is not None else None
        else:
            lg = rows_of(logits, S)
            ids, wts = route_host(lg)
        if not ovl:
            ttnn.deallocate(logits)
            self.mark("moe.route")
        xa = self.gather(x16)  # [1,1,Sp,2048] bf16 replicated
        ttnn.deallocate(x16)
        f = cfg[self.o.dense_fid]
        if self.o.xp_shared:  # the shared expert runs in the experts kernel; here only its gate sigmoid(x w_sg)
            sg = ttnn.matmul(xa, w["sh_gate"], dtype=ttnn.float32, compute_kernel_config=cfg[self.o.router_fid],
                             memory_config=DRAM)  # fmt: skip
            y = ttnn.sigmoid(sg, memory_config=DRAM)  # [Sp, 32] fp32, column 0
            ttnn.deallocate(sg)
        else:
            y = self._shared(w, xa, Sp, f, cfg)
        self.mark("moe.shared")
        xrm0 = None
        if ovl and Sp <= mc and self.o.xp == "kernel":  # the one sub-pass's row-major x, also before the wait
            xrm0 = ttnn.to_layout(ttnn.reshape(xa, (Sp, H)), ttnn.ROW_MAJOR_LAYOUT)
        if ovl:
            ids, wts = route_dev_finish(rh, S)
            ttnn.deallocate(logits)
        # routed experts in token sub-passes of <= moe_chunk tokens (bounds the gathered rows: 8 per token); each
        # returns shared + routed for its tokens
        dev = None
        if ids_g is not None:  # device plan: the host weights as fp32 [8, Sp] (0 past S)
            wf = torch.zeros(TOPK, Sp)
            wf[:, :S] = wts.t()
            dev = (ids_g, up_rep(self.mesh, wf, ttnn.float32, ttnn.ROW_MAJOR_LAYOUT))
        if Sp <= mc:
            y = self._routed(w, xa, ids, wts, S, Sp, f, y, xrm=xrm0, dev=dev)
        else:
            parts = []
            for t0 in range(0, Sp, mc):
                t1 = min(Sp, t0 + mc)
                n = max(0, min(S, t1) - t0)
                xs = ttnn.slice(xa, [0, 0, t0, 0], [1, 1, t1, H])
                ys = ttnn.slice(y, [0, 0, t0, 0], [1, 1, t1, y.shape[-1]])
                parts.append(self._routed(w, xs, ids[t0 : t0 + n], wts[t0 : t0 + n], n, t1 - t0, f, ys))
                ttnn.deallocate(xs)
            ttnn.deallocate(y)
            y = ttnn.concat(parts, dim=2, memory_config=DRAM)
            for t in parts:
                ttnn.deallocate(t)
        if rec is not None:
            rec["topk_ids"], rec["topk_w"], rec["router_logits"] = ids, wts, lg
        ttnn.deallocate(xa)
        return y

    def _shared(self, w, xa, Sp, f, cfg):
        """shared expert (intermediate 128c..) x its gate (replicated) -> fp32 [1, 1, Sp, 2048]"""
        hs = ttnn.matmul(xa, w["sh_gu"], dtype=ttnn.float32, compute_kernel_config=f, memory_config=DRAM)
        act = ttnn.multiply(ttnn.silu(ttnn.slice(hs, [0, 0, 0, 0], [1, 1, Sp, 128])),
                            ttnn.slice(hs, [0, 0, 0, 128], [1, 1, Sp, 256]), dtype=ttnn.bfloat16)  # fmt: skip
        sh = ttnn.matmul(act, w["sh_dn"], dtype=ttnn.float32, compute_kernel_config=f, memory_config=DRAM)
        sg = ttnn.matmul(xa, w["sh_gate"], dtype=ttnn.float32, compute_kernel_config=cfg[self.o.router_fid],
                         memory_config=DRAM)  # fmt: skip
        sgs = ttnn.sigmoid(ttnn.slice(sg, [0, 0, 0, 0], [1, 1, Sp, 1]))
        y = ttnn.multiply(sh, sgs, memory_config=DRAM)
        for t in (hs, act, sh, sg, sgs):
            ttnn.deallocate(t)
        return y

    def _routed(self, w, xa, ids, wts, S, Sp, f, ysh, xrm=None, dev=None):
        """ysh (fp32 [1, 1, Sp, 2048], consumed) + the routed-expert output (this chip's partial) of the rows xa [1, 1,
        Sp, 2048] bf16 with routes ids / wts [S, 8] (S <= Sp real tokens)"""
        if self.o.xp == "kernel":
            from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_xp import scatter_tables

            # padded tokens get weight-0 routes so every slab row is written; experts kernel scatters rows to the
            # token-major slabs, the combine kernel sums them (fp32) onto the shared expert's output
            self.mark("moe.xslice")
            if xrm is None:  # (moe_overlap: already made before the route wait)
                xrm = ttnn.to_layout(
                    ttnn.reshape(xa, (Sp, H)), ttnn.ROW_MAJOR_LAYOUT
                )  # enqueued before the host tables
            self.mark("moe.xrm")
            if self.o.xp_rm and self.o.xp_xrm:  # x rows read in the kernel: no gathered copy
                from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_xp import xp_tables

                sh = self.o.xp_shared  # ysh is then the shared gate; the shared expert is slot 256 (9th slab)
                if dev is not None:  # tables + item lists on device (PfPlan), from the gathered ids + host weights
                    ids_g, w_t = dev
                    tab_t = ttnn.empty([self.xpp.rows_max(Sp, sh), 96], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh,
                                       DRAM)  # fmt: skip
                    self.xpp.run(ids_g, w_t, tab_t, self.xp_items, S, Sp, shared=sh)
                    for t in (ids_g, w_t):
                        ttnn.deallocate(t)
                    plan = None
                else:
                    plan, tab = xp_tables(ids, wts, S, Sp, shared=sh)
                    tab_t = up_rep(self.mesh, tab, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
                slabs = ttnn.empty([1, 1, (9 if sh else 8) * Sp + 32, H], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT,
                                   self.mesh, DRAM)  # fmt: skip
                self.mark("moe.tables")
                pl = plan
                if (
                    self.prof and self.o.xp_items_dram and plan is not None
                ):  # the item schedule + table write alone (host), then the kernel
                    self.xpk.write_items(plan, self.xp_items)
                    self.mark("moe.items")
                    pl = None
                self.xpk.run(xrm, pl, y=slabs, wt=w["xp_bank"], dst=tab_t, rm=True, xrm=True, items=self.xp_items)
                self.mark("moe.experts")
                out = self.combr.run(slabs, ysh, gate=sh)
                self.mark("moe.combine")
                for t in (xrm, tab_t, slabs, ysh):
                    ttnn.deallocate(t)
                return out
            idf, plan, idx, dst, wk, wsr = scatter_tables(ids, wts, S, Sp)
            npad = idx.numel()
            idx_t = up_rep(self.mesh, idx.reshape(1, npad).to(torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
            xg = ttnn.reshape(ttnn.embedding(idx_t, xrm, layout=ttnn.TILE_LAYOUT, memory_config=DRAM), (1, 1, npad, H))
            ttnn.deallocate(xrm)
            ttnn.deallocate(idx_t)
            self.mark("moe.xgather")
            if self.o.xp_rm:  # weighted bf16 row-major slabs (256-B row writes), combine tilizes
                from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_xp import rm_table

                tab_t = up_rep(self.mesh, rm_table(dst, wsr), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
                slabs = ttnn.empty([1, 1, 8 * Sp + 32, H], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, DRAM)
                self.xpk.run(xg, plan, y=slabs, wt=w["xp_bank"], dst=tab_t, rm=True, items=self.xp_items)
                self.mark("moe.experts")
                out = self.combr.run(slabs, ysh)
                self.mark("moe.combine")
                for t in (xg, tab_t, slabs, ysh):
                    ttnn.deallocate(t)
                return out
            dst_t = up_rep(self.mesh, dst.reshape(npad // 32, 32).to(torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
            wk_t = up_rep(self.mesh, wk, ttnn.float32, ttnn.ROW_MAJOR_LAYOUT)
            slabs = ttnn.empty([1, 1, 8 * Sp + 32, H], ttnn.float32, ttnn.TILE_LAYOUT, self.mesh, DRAM)
            self.xpk.run(xg, plan, y=slabs, wt=w["xp_bank"], dst=dst_t, items=self.xp_items)
            out = self.comb.run(slabs, wk_t, ysh)
            for t in (xg, dst_t, wk_t, slabs, ysh):
                ttnn.deallocate(t)
            return out
        y = ysh
        if S == 0:
            return y
        plan, idx, pos = expert_plan(ids, S, Sp)
        npad = idx.numel()
        xrm = ttnn.to_layout(ttnn.reshape(xa, (Sp, H)), ttnn.ROW_MAJOR_LAYOUT)
        idx_t = up_rep(self.mesh, idx.reshape(1, npad).to(torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        xg = ttnn.embedding(idx_t, xrm, layout=ttnn.TILE_LAYOUT, memory_config=DRAM)  # [1, npad, 2048]
        xg = ttnn.reshape(xg, (1, 1, npad, H))
        Y = self._xp_loop(w, xg, plan, f)
        ttnn.deallocate(xg)
        # combine: fp32 rows gathered as two bf16 halves (hi + lo) so the gather keeps ~16 mantissa bits
        yhi = ttnn.typecast(Y, ttnn.bfloat16)
        ylo = ttnn.typecast(ttnn.subtract(Y, ttnn.typecast(yhi, ttnn.float32)), ttnn.bfloat16)
        tabs = [ttnn.to_layout(ttnn.reshape(t, (npad, H)), ttnn.ROW_MAJOR_LAYOUT) for t in (yhi, ylo)]
        wt = torch.zeros(1, 1, Sp, 32)
        wt[0, 0, :S, :TOPK] = wts
        wt_t = up_rep(self.mesh, wt, ttnn.float32)
        for kk in range(TOPK):
            pk = up_rep(self.mesh, pos[:, kk].reshape(1, Sp).to(torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
            part = None
            for tab in tabs:
                gk = ttnn.typecast(ttnn.reshape(ttnn.embedding(pk, tab, layout=ttnn.TILE_LAYOUT), (1, 1, Sp, H)),
                                   ttnn.float32)  # fmt: skip
                part = gk if part is None else ttnn.add(part, gk)
            wk = ttnn.slice(wt_t, [0, 0, 0, kk], [1, 1, Sp, kk + 1])
            y = ttnn.add(y, ttnn.multiply(part, wk), memory_config=DRAM)
        for t in (xrm, idx_t, Y, yhi, ylo, *tabs, wt_t):
            ttnn.deallocate(t)
        return y

    def _xp_loop(self, w, xg, plan, f):
        """v0 routed experts: one ttnn matmul pair per active expert (standard-layout xp_gu / xp_dn)"""
        outs = []
        for e, r0, nr, n in plan:
            a_ = ttnn.slice(xg, [0, 0, r0, 0], [1, 1, r0 + nr, H])
            wg = ttnn.slice(w["xp_gu"], [0, e, 0, 0], [1, e + 1, H, 256])
            h = ttnn.matmul(a_, wg, dtype=ttnn.float32, compute_kernel_config=f, memory_config=DRAM)
            ac = ttnn.multiply(ttnn.silu(ttnn.slice(h, [0, 0, 0, 0], [1, 1, nr, 128])),
                               ttnn.slice(h, [0, 0, 0, 128], [1, 1, nr, 256]), dtype=ttnn.bfloat16)  # fmt: skip
            wd = ttnn.slice(w["xp_dn"], [0, e, 0, 0], [1, e + 1, 128, H])
            outs.append(ttnn.matmul(ac, wd, dtype=ttnn.float32, compute_kernel_config=f, memory_config=DRAM))
            for t in (a_, wg, h, ac, wd):
                ttnn.deallocate(t)
        Y = ttnn.concat(outs, dim=2, memory_config=DRAM)  # [1,1,npad,2048] fp32
        for t in outs:
            ttnn.deallocate(t)
        return Y

    # ---- PLE (layer 1), on local rows; ids of this chunk (host), r branch tensors
    def ple(self, r, ids, S, carry: Carry, rec=None):
        M = self._M()
        cfg = _cfg()
        sm = self.w[PLE_LAYER]["small"]
        Sl = r[0].shape[-2]
        Sp = Sl * NCHIP
        ctx = carry.ple_ctx if carry.ple_ctx is not None else torch.full((2,), self.cfg.eos, dtype=torch.long)
        rows = M.ngram_ids(self.cfg, ids, ctx, sm)  # [S, 16]
        carry.ple_ctx = torch.cat([ctx, ids.long()])[-2:].clone()
        if self.ple_dev is not None and getattr(self.ple_dev, "bfp8", False):
            # bfp8 table: the rows' codes and exponent pages gathered on device (raw bits, row-major), decoded on the
            # host (tools/ple_bfp8.py, the decode kernel's arithmetic), then uploaded as the host-table path does
            emb = torch.zeros(Sp, H)
            emb[:S] = self.ple_rows_bfp8(rows, S, Sp)
            e16 = up_shard(self.mesh, emb.reshape(NCHIP, 1, Sl, H), ttnn.bfloat16)
        elif self.ple_dev is not None:
            e16 = self.ple_emb_dev(rows, S, Sp)
            emb = None
        else:
            if self.ple_table is None:
                from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint

                self.ple_table = Checkpoint().ngram_table()
            emb = torch.zeros(Sp, H)
            emb[:S] = self.ple_table.lookup(rows).flatten(-2)
            e16 = up_shard(self.mesh, emb.reshape(NCHIP, 1, Sl, H), ttnn.bfloat16)
        f = cfg[self.o.dense_fid]
        key = ttnn.matmul(e16, self.w[PLE_LAYER]["ple_key"], dtype=ttnn.float32, compute_kernel_config=f)
        val = ttnn.matmul(e16, self.w[PLE_LAYER]["ple_val"], dtype=ttnn.float32, compute_kernel_config=f)
        nk = sm["ple.norm_key.weight"].float().reshape(4, 1, 1, 1, H)
        nq = sm["ple.norm_query.weight"].float().reshape(4, 1, 1, 1, H)
        ncv = sm["ple.norm_conv.weight"].float().reshape(4, 1, 1, 1, H)
        gvs, gvns = [], []
        gates = []
        for b in range(4):
            kb = ttnn.rms_norm(ttnn.slice(key, [0, 0, 0, H * b], [1, 1, Sl, H * (b + 1)]), epsilon=EPS,
                               compute_kernel_config=cfg["hifi4"])  # fmt: skip
            kb = ttnn.multiply(kb, up_rep(self.mesh, 1.0 + nk[b], ttnn.float32))
            qb = ttnn.multiply(ttnn.rms_norm(r[b], epsilon=EPS, compute_kernel_config=cfg["hifi4"]),
                               up_rep(self.mesh, 1.0 + nq[b], ttnn.float32))  # fmt: skip
            gt = ttnn.multiply(ttnn.sum(ttnn.multiply(kb, qb), dim=-1, keepdim=True), 1.0 / math.sqrt(H))
            # signed sqrt: sign(g) * sqrt(max(|g|, 1e-6))
            gs = ttnn.multiply(ttnn.sqrt(ttnn.clamp(ttnn.abs(gt), min=1e-6)), ttnn.sign(gt))
            gates.append(gs)
            gv = ttnn.multiply(val, ttnn.sigmoid(gs), memory_config=DRAM)
            gvn = ttnn.multiply(ttnn.rms_norm(gv, epsilon=EPS, compute_kernel_config=cfg["hifi4"]),
                                up_rep(self.mesh, 1.0 + ncv[b], ttnn.float32))  # fmt: skip
            gvs.append(gv)
            gvns.append(gvn)
        gvn = ttnn.concat(gvns, dim=3)  # [1,1,Sl,8192] fp32
        # dilated causal conv (k 4, dilation 3) over time: needs the 9 rows before each chip's block (host v0)
        # only 9-row windows come to the host: each chip's last 9 rows (the next chip's predecessors) and the rows
        # S-9 .. S-1 (the carry for the next chunk)
        hist0 = carry.ple_conv.t() if carry.ple_conv is not None else torch.zeros(9, 4 * H)
        tails = chips(ttnn.slice(gvn, [0, 0, Sl - 9, 0], [1, 1, Sl, 4 * H]))
        hists = [hist0] + [tails[c - 1].float().reshape(9, 4 * H) for c in range(1, NCHIP)]
        g0 = max(0, S - 9)
        win = []
        for c in range(g0 // Sl, (S - 1) // Sl + 1):
            a, b = max(g0, c * Sl) - c * Sl, min(S, (c + 1) * Sl) - c * Sl
            if b - a == 9 and b == Sl:
                win.append(tails[c].float().reshape(9, 4 * H))
            elif SLICE_ROWS:
                t_ = ttnn.slice(gvn, [0, 0, a, 0], [1, 1, b, 4 * H])
                win.append(ttnn.to_torch(ttnn.get_device_tensors(t_)[c]).float().reshape(b - a, 4 * H))
                ttnn.deallocate(t_)
            else:  # rows a..b-1 of chip c: its 1-2 tile rows by a table gather (no per-offset slice program)
                t0r = a // 32
                trs = [t0r, t0r + 1 if t0r + 1 < Sl // 32 else t0r]
                t_ = self.tile_rows(gvn, trs, 4096, ttnn.float32, ntile=4 * H // 32)
                rows = ttnn.to_torch(ttnn.get_device_tensors(t_)[c]).float().reshape(64, 4 * H)
                win.append(rows[a - 32 * t0r : b - 32 * t0r])
                ttnn.deallocate(t_)
        carry.ple_conv = torch.cat([hist0] + win)[-9:].t().contiguous().clone()
        hist_t = up_shard(self.mesh, torch.stack(hists).reshape(NCHIP, 1, 9, 4 * H), ttnn.float32)
        X = ttnn.to_layout(ttnn.concat([hist_t, gvn], dim=2), ttnn.ROW_MAJOR_LAYOUT)  # [1,1,9+Sl,8192]
        cw = sm["ple.conv1d.weight"].float().reshape(4 * H, 4)
        conv = None
        for j in range(4):
            sj = ttnn.to_layout(ttnn.slice(X, [0, 0, 3 * j, 0], [1, 1, 3 * j + Sl, 4 * H]), ttnn.TILE_LAYOUT)
            tj = ttnn.multiply(sj, up_rep(self.mesh, cw[:, j].reshape(1, 1, 1, 4 * H), ttnn.float32))
            conv = tj if conv is None else ttnn.add(conv, tj)
        sc = ttnn.silu(conv)
        out = []
        for b in range(4):
            ob = ttnn.add(gvs[b], ttnn.slice(sc, [0, 0, 0, H * b], [1, 1, Sl, H * (b + 1)]))
            out.append(ttnn.add(r[b], ob, memory_config=DRAM))
            ttnn.deallocate(r[b])
        if rec is not None:
            rec["ngram_rows"], rec["emb"] = rows, (emb[:S] if emb is not None else rows_of(e16, S))
            rec["gate"] = torch.cat([rows_of(g_, S)[:, :1] for g_ in gates], 1)
            rec["value"] = rows_of(val, S)
        return out

    def ple_rows_bfp8(self, rows, S, Sp):
        """n-gram rows [S, 16] -> [S, 16 * 128] fp32 (bf16 values) from the device's bfp8 table. The gathers run
        at the chunk's padded length Sp (a warmed prefill bucket: no new program after the warm-up)"""
        import numpy as np

        from models.autoports.qwen_qwen4_35b_a3b.tools import ple_bfp8 as PB

        tab = self.ple_dev
        hpc = len(tab.slots)
        out = torch.zeros(S, NCHIP * hpc, 128)
        Spad = Sp
        for j in range(hpc):
            idx = torch.zeros(NCHIP, 1, Spad, dtype=torch.int32)
            for c in range(NCHIP):
                idx[c, 0, :S] = tab.local(hpc * c + j, rows[:, hpc * c + j]).to(torch.int32)
            it = up_shard(self.mesh, idx, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
            ie = up_shard(self.mesh, idx // 8, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
            cd = ttnn.embedding(it, tab.table2d(j), layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM)  # [1,Spad,64]
            ex = ttnn.embedding(ie, tab.exps2d(j), layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM)  # [1,Spad,32]
            cds, exs = ttnn.get_device_tensors(cd), ttnn.get_device_tensors(ex)
            for c in range(NCHIP):
                cb = ttnn.to_torch(cds[c]).reshape(Spad, 64)[:S].contiguous().view(torch.uint8).numpy()
                eb = ttnn.to_torch(exs[c]).reshape(Spad, 32)[:S].contiguous().view(torch.uint8).numpy()
                sub = (idx[c, 0, :S].numpy() % 8).astype(np.int64)
                e8 = eb.reshape(S, 8, 8)[np.arange(S), sub]  # [S, 8]: this row's 8 block exponents
                u16 = PB.decode(cb, e8)
                out[:, hpc * c + j] = torch.from_numpy(u16.astype(np.int32) << 16).view(torch.float32)
            for t_ in (it, ie, cd, ex):
                ttnn.deallocate(t_)
        return out.reshape(S, -1)

    def ple_emb_dev(self, rows, S, Sp):
        """n-gram rows [S, 16] -> token-split e16 [1, 1, Sl, 2048] bf16 from the device table sharded by head (chip c
        holds heads 4c .. 4c + 3): per chip 4 lookups of all Sp tokens -> [Sp, 512], all-gather -> [4 Sp, 512] (row
        c' Sp + t = head block c' of token t), then a per-chip row selection (embedding with chip-dependent indices)
        puts this chip's tokens in head order: [4 Sl, 512] row-major = [Sl, 2048]."""
        tab = self.ple_dev
        Sl = Sp // NCHIP
        hpc = len(tab.slots)
        es = []
        for j in range(hpc):
            idx = torch.zeros(NCHIP, 1, Sp, dtype=torch.int32)
            for c in range(NCHIP):
                h = hpc * c + j
                idx[c, 0, :S] = tab.local(h, rows[:, h]).to(torch.int32)
            it = up_shard(self.mesh, idx, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
            es.append(ttnn.embedding(it, tab.table2d(j), layout=ttnn.TILE_LAYOUT, memory_config=DRAM))  # [1,Sp,128]
            ttnn.deallocate(it)
        e = ttnn.reshape(ttnn.concat(es, dim=-1), (1, 1, Sp, hpc * 128))
        for t_ in es:
            ttnn.deallocate(t_)
        eg = self.gather(e)  # [1, 1, NCHIP * Sp, 512]
        ttnn.deallocate(e)
        egr = ttnn.to_layout(ttnn.reshape(eg, (NCHIP * Sp, hpc * 128)), ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(eg)
        i_, k_ = torch.arange(Sl).view(Sl, 1), torch.arange(NCHIP).view(1, NCHIP)
        sel = torch.stack([(k_ * Sp + c * Sl + i_).reshape(-1) for c in range(NCHIP)]).to(torch.int32)
        st = up_shard(self.mesh, sel.reshape(NCHIP, 1, NCHIP * Sl), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        o = ttnn.embedding(st, egr, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM)  # [1, 4 Sl, 512] RM
        ttnn.deallocate(st)
        ttnn.deallocate(egr)
        return ttnn.to_layout(ttnn.reshape(o, (1, 1, Sl, NCHIP * hpc * 128)), ttnn.TILE_LAYOUT, memory_config=DRAM)

    def _M(self):
        if not hasattr(self, "_Mmod"):
            from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_ref import model

            self._Mmod = model()
            self.cfg = self._Mmod.Cfg()
        return self._Mmod

    # ---- one layer
    def mark(self, name):
        """profiling (self.prof True): device sync, the time since the previous mark is charged to `name`"""
        if not self.prof:
            return
        ttnn.synchronize_device(self.mesh)
        t = time.perf_counter()
        self.prof_t[name] = self.prof_t.get(name, 0.0) + t - self._t_last
        self._t_last = t

    def layer(self, L, r, ids, S, pos0, carry: Carry, slot=0, rec=None):
        self._pos0 = pos0  # moe_dev_plan_first
        w = self.w[L]
        dtmp = self.dense.fill(L, w) if self.dense is not None else []
        kind = "qsa" if L in QSA_LAYERS else "gdn"
        self.mark("other")
        rr = {} if rec is not None else None
        ginj = self.o.gr_inj and self.o.gr_head and self.o.inject_kernel and rec is None
        if L == PLE_LAYER:
            r = self.flush_inject(r)
            r = self.ple(r, ids, S, carry, rr.setdefault("ple", {}) if rr is not None else None)
            if rr is not None:
                rr["stream_after_ple"] = self.stream_rows(r, S)
            self.mark("ple")
        pend, self._pend = getattr(self, "_pend", None), None
        x, c = self.gr(r, (L, "attn"), w["attn_wdi"], w["attn_wu"], inj=pend)
        if pend is not None:
            for t in pend:
                ttnn.deallocate(t)
        self.mark("gr")
        if rr is not None:
            rr["attn_gr.x"], rr["attn_gr.c"] = rows_of(x, S), rows_of(c, S)[:, :4]
        x16 = ttnn.typecast(x, ttnn.bfloat16)
        ttnn.deallocate(x)
        xa = self.gather(x16)
        ttnn.deallocate(x16)
        self.mark("ccl")
        sub = {} if rr is not None else None
        if L in QSA_LAYERS:
            if self.qsa_ext is not None:
                Sp = xa.shape[-2]  # the QSA stage takes the padded rows (S valid; shapes follow Sp)
                yp = self.qsa_ext(L, xa, slot=slot, pos0=pos0, S=S)
                if yp.shape[-2] < Sp:
                    yp = ttnn.pad(yp, [(0, 0), (0, 0), (0, Sp - yp.shape[-2]), (0, 0)], 0.0)
            else:
                yp = self.qsa_t(L, xa, S=S, pos0=pos0, carry=carry, rec=sub)
        else:
            yp = self.gdn(L, xa, S, carry, sub)
        self.mark(kind)
        if rr is not None:
            ysum = sum(t.float().reshape(-1, H) for t in chips(yp))[:S]
            rr["blk.y"] = ysum
            if L not in QSA_LAYERS:
                for k_ in ("z", "g", "beta", "qkv_conv"):
                    rr["gdn." + k_] = sub[k_]
                o = sub["core_out"]
                rr["gdn.core_out"] = torch.cat([t.float().permute(1, 0, 2).reshape(t.shape[1], -1) for t in chips(o)],
                                               1)[:S]  # fmt: skip
        ttnn.deallocate(xa)
        if yp.dtype != ttnn.float32:
            yp = ttnn.typecast(yp, ttnn.float32)
        y = self.rscatter(yp)
        ttnn.deallocate(yp)
        self.mark("ccl")
        if ginj:  # the inject runs in the mlp GR's head
            x, c2 = self.gr(r, (L, "mlp"), w["mlp_wdi"], w["mlp_wu"], inj=(y, c))
            ttnn.deallocate(y)
            ttnn.deallocate(c)
            c = c2
        else:
            r = self.inject(r, y, c)
            ttnn.deallocate(y)
            ttnn.deallocate(c)
            self.mark("inject")
            if rr is not None:
                rr["stream_mid"] = self.stream_rows(r, S)
            x, c = self.gr(r, (L, "mlp"), w["mlp_wdi"], w["mlp_wu"])
        self.mark("gr")
        if rr is not None:
            rr["mlp_gr.x"], rr["mlp_gr.c"] = rows_of(x, S), rows_of(c, S)[:, :4]
        mrec = {} if rr is not None else None
        yp = self.moe(L, x, S, mrec)
        ttnn.deallocate(x)
        self.mark("moe")
        if rr is not None:
            rr["moe.y"] = sum(t.float().reshape(-1, H) for t in chips(yp))[:S]
            rr.update({"moe." + k: v for k, v in mrec.items()})
        y = self.rscatter(yp)
        ttnn.deallocate(yp)
        self.mark("ccl")
        if ginj:  # deferred into the next layer's attn GR head (flush_inject when no GR follows)
            self._pend = (y, c)
        else:
            r = self.inject(r, y, c)
            ttnn.deallocate(y)
            ttnn.deallocate(c)
            self.mark("inject")
        if rr is not None:
            rr["stream_out"] = self.stream_rows(r, S)
            rec.setdefault(L, []).append(rr)  # one dict per chunk
        for t in dtmp:
            ttnn.deallocate(t)
        return r

    def flush_inject(self, r):
        """apply a deferred inject (Opts.gr_inj) with the inject kernel: before the PLE layer and after the last layer"""
        pend, self._pend = getattr(self, "_pend", None), None
        if pend is None:
            return r
        r = self.inject(r, *pend)
        for t in pend:
            ttnn.deallocate(t)
        return r

    def stream_rows(self, r, S):
        return torch.cat([rows_of(t, S) for t in r], 1)

    # ---- embedding of the chunk's ids -> token-split r
    def embed(self, ids, Sp):
        Sl = Sp // NCHIP
        idp = torch.zeros(Sp, dtype=torch.int32)
        idp[: ids.numel()] = ids.to(torch.int32)
        it = up_shard(self.mesh, idp.reshape(NCHIP, 1, Sl), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        e = ttnn.embedding(it, self.emb, layout=ttnn.TILE_LAYOUT, memory_config=DRAM)  # [1, Sl, 2048] bf16
        e = ttnn.typecast(ttnn.reshape(e, (1, 1, Sl, H)), ttnn.float32)
        if ids.numel() < Sp:  # zero the padded rows
            mk = torch.zeros(Sp, 1)
            mk[: ids.numel()] = 1
            e = ttnn.multiply(e, up_shard(self.mesh, mk.reshape(NCHIP, 1, Sl, 1), ttnn.float32))
        return [ttnn.clone(e) for _ in range(4)]

    def stream_in(self, stream, Sp):
        """host stream [S, 8192] fp32 -> token-split r (tests: golden stream_in)"""
        S = stream.shape[0]
        Sl = Sp // NCHIP
        full = torch.zeros(Sp, 4 * H)
        full[:S] = stream
        return [up_shard(self.mesh, full[:, H * b : H * (b + 1)].reshape(NCHIP, 1, Sl, H), ttnn.float32)
                for b in range(4)]  # fmt: skip

    # ---- final mixer + LM head on the last token
    def _gather(self):
        from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_gather import Gather

        if not hasattr(self, "_rowg"):
            self._rowg = Gather(self.mesh)
        return self._rowg

    def tile_rows(self, t, trs, page, dtype, ntile=H // 32):
        """[1, 1, R, W] TILE (interleaved, W / 32 tiles per tile row) -> the first ntile tiles of its tile rows trs
        [1, 1, 32 len(trs), 32 ntile] via pf_gather (the rows are table data, not op attributes: one program for
        every offset; a ttnn.slice compiles per offset)"""
        from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_gather import upload_table, word

        wt = t.padded_shape[-1] // 32
        k = np.arange(ntile)
        src = np.concatenate([word(0, tr * wt + k) for tr in trs])
        dst = np.concatenate([word(1, i * ntile + k) for i in range(len(trs))])
        tab = upload_table(self.mesh, src, dst)
        out = ttnn.empty([1, 1, 32 * len(trs), 32 * ntile], dtype, ttnn.TILE_LAYOUT, self.mesh, DRAM)
        self._gather().run(tab, len(src), page, [(t, 0, 1), (out, 0, 1)])
        ttnn.deallocate(tab)
        return out

    def tile_row(self, t, tr, page, dtype):
        return self.tile_rows(t, [tr], page, dtype)

    def hist_rows(self, rows_rm, old, idx):
        """conv history [1, 3, H] bf16 RM: row i = rows_rm row idx[i] ([1, 1, 64, H] RM), or old row 3 + idx[i] when
        idx[i] < 0 (fewer than 3 new rows)"""
        from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_gather import upload_table, word

        src = np.array([word(0, j) if j >= 0 else word(1, 3 + j) for j in idx], dtype=np.int64)
        tab = upload_table(self.mesh, src, word(2, np.arange(3)))
        out = ttnn.empty([1, 3, H], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, DRAM)
        self._gather().run(tab, 3, H * 2, [(rows_rm, 0, 1), (old, 0, 1), (out, 0, 1)])
        ttnn.deallocate(tab)
        return out

    def logits_last(self, r, S):
        cfg = _cfg()
        Sl = r[0].shape[-2]
        cl, j = divmod(S - 1, Sl)
        t0 = (j // 32) * 32
        # the tile rows are copied by a table-driven gather (the offsets are data, not op attributes: one program for
        # every S of a bucket; a ttnn.slice would compile per offset)
        if SLICE_ROWS:
            rt = [ttnn.slice(t, [0, 0, t0, 0], [1, 1, t0 + 32, H]) for t in r]
        else:
            rt = [self.tile_row(t, t0 // 32, 4096, ttnn.float32) for t in r]  # every chip its tile row t0
        x, _ = self.gr(rt, "mix", self.head["mix_wdi"], self.head["mix_wu"], inject=False)
        xa = self.gather(ttnn.typecast(x, ttnn.bfloat16))  # [1,1,128,2048]
        row = cl * 32 + (j - t0)
        if SLICE_ROWS:
            xr = ttnn.slice(xa, [0, 0, (row // 32) * 32, 0], [1, 1, (row // 32) * 32 + 32, H])
        else:
            xr = self.tile_row(xa, row // 32, 2048, ttnn.bfloat16)
        if self.lm_dec is not None:
            lg = self.lm_dec.logits(xr, cfg[self.o.dense_fid])
        else:
            lg = ttnn.matmul(xr, self.head["lm_head"], dtype=ttnn.float32, compute_kernel_config=cfg[self.o.dense_fid],
                             memory_config=DRAM)  # fmt: skip
        out = torch.cat([t.float().reshape(32, -1)[row % 32] for t in chips(lg)])
        for t in rt + [x, xa, xr, lg]:
            ttnn.deallocate(t)
        return out

    def padded(self, S):
        if self.buckets and S <= self.buckets[-1]:
            return next(b for b in self.buckets if b >= S)
        return (S + ROWQ - 1) // ROWQ * ROWQ

    def warm(self, slot=0):
        """compile every bucket's programs (and their CCL semaphores) outside a trace: per bucket a prompt of
        bucket - 1 tokens (a partial chunk) and a continuation chunk of bucket - 1 tokens at position 1; the decode
        state of `slot` is overwritten (QSA pages of positions < max bucket)"""
        assert self.buckets, "warm() needs buckets"
        st = getattr(self.qsa_ext, "state", None)  # device QSA: the slot's block table bounds every prompt
        # blocks a slot really has (DeviceState.bpu, from max_seq_len; the table row is padded to 16 blocks)
        cap = int(getattr(st, "bpu", st.bt.shape[1])) * QSA_BLOCK_TOK if st is not None else None
        bks = warm_buckets(self.buckets, cap)
        assert bks, f"warm(): no bucket fits {cap} tokens"
        g = torch.Generator().manual_seed(0)
        for b in bks:
            ids = torch.randint(0, 1000, (b - 1,), generator=g)
            carry, _ = self.run(ids, chunk=self.buckets[-1], slot=slot)
            carry.release()
        if os.environ.get("QWEN4_PF_WARM_CONT", "0") != "1":  # old: one continuation chunk (smallest bucket)
            carry, _ = self.run(torch.randint(0, 1000, (self.buckets[0] + 3,), generator=g), chunk=self.buckets[0],
                                slot=slot)  # fmt: skip
            carry.release()
            return
        for b in bks:  # per bucket a chunk at a nonzero position (its own programs): 1 token, then b - 1
            carry, _ = self.run(torch.randint(0, 1000, (1,), generator=g), chunk=b, slot=slot)
            carry, _ = self.run(torch.randint(0, 1000, (b - 1,), generator=g), carry=carry, chunk=b, slot=slot)
            carry.release()

    # ---- a prompt (chunk loop)
    def run(self, ids, *, carry: Carry | None = None, chunk=8192, slot=0, rec=None, stream=None, logits=True):
        """ids [N] (tokens at positions carry.pos ..). stream: optional host stream_in [N, 8192] (tests: skip the
        embedding). Returns (carry, last-token logits [248320] or None)."""
        carry = carry or Carry()
        N = ids.numel()
        assert chunk % ROWQ == 0
        p = 0
        lg = None
        while p < N:
            n = chunk_at(carry.pos, chunk)
            S = min(n - carry.pos % n if self.o.abs_cuts else n, N - p)
            Sp = self.padded(S)
            cid = ids[p : p + S]
            t0 = time.time()
            r = self.stream_in(stream[p : p + S], Sp) if stream is not None else self.embed(cid, Sp)
            self._pend = None
            for L in self.layers:
                r = self.layer(L, r, cid, S, carry.pos, carry, slot=slot, rec=rec)
            r = self.flush_inject(r)
            if logits and self.head is not None and p + S == N:
                lg = self.logits_last(r, S)
            ttnn.synchronize_device(self.mesh)
            self.timing.setdefault("chunks", []).append((S, time.time() - t0))
            if os.environ.get("QWEN4_PF_PROGRESS"):  # long runs: a line per chunk (job hang watchdogs)
                print(f"[prefill] chunk at {carry.pos} rows {S}: {time.time() - t0:.3f} s", flush=True)
            for t in r:
                ttnn.deallocate(t)
            if self.qsa_ext is not None and hasattr(self.qsa_ext, "release"):
                self.qsa_ext.release()  # the QSA chunk plan (rope / page-copy tables) is per chunk
            carry.pos += S
            p += S
        carry.last_logits = lg
        return carry, lg

    # ---- decode state export (golden cache_after_prefill format, host) / device write
    def export_state(self, carry: Carry) -> dict:
        """-> {L: dict} in reference/golden.py snapshot_cache form (gdn.conv_state cols 1..3 valid, col 0 zero)"""
        out = {}
        for L, cs in carry.gdn.items():
            S = torch.cat([t.float()[0] for t in chips(cs["S"])])  # [32, 128, 128]
            hist = [t.float().reshape(3, H) for t in chips(cs["hist"])]
            conv = torch.zeros(8192, 4)
            for c in range(NCHIP):
                ch = torch.cat([torch.arange(512 * c, 512 * c + 512), torch.arange(2048 + 512 * c, 2048 + 512 * c + 512),
                                torch.arange(4096 + 1024 * c, 4096 + 1024 * c + 1024)])  # fmt: skip
                conv[ch, 1:4] = hist[c].t()
            out.setdefault(L, {}).update({"gdn.conv_state": conv, "gdn.rec_state": S})
        for L, st in carry.qsa.items():
            out.setdefault(L, {}).update({"qsa.k": st["k"], "qsa.v": st["v"], "qsa.idx_ckeys": st["ckeys"],
                                          "qsa.idx_tail_raw": st["tail"]})  # fmt: skip
        if carry.ple_ctx is not None:
            out.setdefault(PLE_LAYER, {}).update({"ple.ngram_ctx": carry.ple_ctx, "ple.conv_state": carry.ple_conv})
        return out

    def write_gdn_state(self, dstate, slot: int, carry: Carry):
        """GDN recurrent state + conv records of `slot` into DeviceState (tt/device_state.py) tensors, in place"""
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gdn_layout import conv_to_records

        for L, cs in carry.gdn.items():
            rec_t, s_t = dstate.gdn[L]
            ttnn.copy(cs["S"], ttnn.narrow(s_t, 0, slot, 1))
            recs = torch.stack([conv_to_records(t.float().reshape(3, H).t()[None]) for t in chips(cs["hist"])])
            ttnn.copy(up_shard(self.mesh, recs.reshape(NCHIP * 8, -1), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT),
                      ttnn.narrow(rec_t, 0, 8 * slot, 8))  # fmt: skip

    def import_gdn_state(self, dstate, slot: int, carry: Carry):
        """prefix reuse: continue from the slot's decode-layout GDN state"""
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gdn_layout import records_to_conv

        for L in dstate.gdn:
            if L not in self.layers:
                continue
            rec_t, s_t = dstate.gdn[L]
            S = ttnn.clone(ttnn.narrow(s_t, 0, slot, 1), memory_config=DRAM)
            recs = [records_to_conv(t.float(), 1)[0] for t in chips(ttnn.narrow(rec_t, 0, 8 * slot, 8))]
            hist = up_shard(self.mesh, torch.stack([r.t() for r in recs]).reshape(NCHIP, 3, H), ttnn.bfloat16,
                            ttnn.ROW_MAJOR_LAYOUT)  # fmt: skip
            carry.gdn[L] = dict(S=S, hist=hist)
