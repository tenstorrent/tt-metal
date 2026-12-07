# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""qmk MoE half of a decode layer as builder stages (doc/MK_DESIGN.md "MoE block"):

    x [B, 2048] (XFeed) -> router Matvec (x @ [W_gate^T | w_sg^T], bf16 weights, fp32 out, 257 columns)
        -> RouterSelect (router cores: top-8, renormalised softmax weights, sg = sigmoid(x . w_sg); integer math,
           kernels/stages/moe_math.hpp) -> MoeTopkFeed (the top-k buffer multicast to the reader rectangles)
        -> MoeExperts (routed experts + the shared expert as expert 256 with routing weight sg, this chip's expert-TP
           slice; output = the chip's partial of routed + sg * shared, written straight into the all-reduce lanes)
        -> FabricAllReduceStage (sum over the 4 chips) -> consumers (ArOut).

    mw = MoeWeights.from_checkpoint(ck, layer, chips=4)
    moe = add_moe(b, mw, xfeed, ArOut([core], buf, sem_key="moe_res"))   # -> handle: .router, .select, .topk,
                                                                        #    .experts, .ar
Top-k buffer (extends the experts contract, tt/mk/experts.py): uint32 [544]: ids [B][8] at word 0, weights fp32 [B][8]
at word 256, sg fp32 [B] at word 512; then semaphore "topk_epoch" = epoch. Every chip computes the same router result
(replicated x and weights, deterministic integer math): no cross-chip exchange.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

import ttnn

from . import moe_xp_gen
from .builder import TILE, Call, MkBuilder, Stage, tile_bytes
from .experts import I_CHIP, TOPK, Experts, H, TopkFeed
from .far_stage import ArOut, FabricAllReduceStage
from .matvec import Bcast, Matvec, OutL1, XFeed, _hook

SH_ID = 256  # the shared expert's id in the experts stage
TB_WORDS = 544  # top-k buffer words (ids 256 | weights 256 | sg 32)
N_EXPERTS = 256
# router cores (logical, outside the reader rectangles; workers live in columns 3-6 and 10)
ROUTER_CORES = ((3, 0), (3, 1), (3, 2), (3, 3), (5, 0), (5, 1), (5, 2), (5, 3),
                (3, 5), (3, 6), (3, 7), (3, 8), (5, 5), (5, 6), (5, 7), (5, 8))  # fmt: skip
DEFAULT_ROUTER_CORES = ROUTER_CORES[:8]


# ---------------------------------------------------------------------------------------------------------------------
# weights
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class MoeWeights:
    """per chip c: gu[c] [257, 2048, 256] (gate | up columns [128c, 128c + 128) of experts 0..255, then the shared
    expert), dn[c] [257, 128, 2048] (down rows [128c, 128c + 128)); wr [2048, 257] = [W_gate^T | w_sg^T]"""

    gu: list
    dn: list
    wr: torch.Tensor

    @staticmethod
    def from_tensors(gate_up, down, sh_gate, sh_up, sh_down, w_gate, w_sg, chips: int = 4) -> "MoeWeights":
        """checkpoint layouts: gate_up [256, 1024, 2048], down [256, 2048, 512], shared gate / up [512, 2048], shared
        down [2048, 512], w_gate [256, 2048], w_sg [1, 2048] (any float dtype; kept as given until sliced)"""
        inter = down.shape[-1]
        ic = inter // chips
        assert ic == I_CHIP, (inter, chips)
        gus, dns = [], []
        for c in range(chips):
            s = slice(ic * c, ic * c + ic)
            g = torch.cat([gate_up[:, s], gate_up[:, inter + ic * c : inter + ic * c + ic]], 1)  # [256, 256, 2048]
            gsh = torch.cat([sh_gate[s], sh_up[s]], 0)[None]  # [1, 256, 2048]
            gus.append(torch.cat([g, gsh], 0).float().transpose(1, 2).contiguous())  # [257, 2048, 256]
            d = torch.cat([down[:, :, s], sh_down[None, :, s]], 0)  # [257, 2048, 128]
            dns.append(d.float().transpose(1, 2).contiguous())  # [257, 128, 2048]
        wr = torch.cat([w_gate, w_sg], 0).float().T.contiguous()  # [2048, 257]
        return MoeWeights(gus, dns, wr)

    @staticmethod
    def from_checkpoint(ck, layer: int, chips: int = 4) -> "MoeWeights":
        p = f"model.language_model.layers.{layer}.mlp."
        g = lambda n: ck.get(p + n, dtype=None)  # noqa: E731  (bf16 as stored)
        return MoeWeights.from_tensors(g("experts.gate_up_proj"), g("experts.down_proj"),
                                       g("shared_expert.gate_proj.weight"), g("shared_expert.up_proj.weight"),
                                       g("shared_expert.down_proj.weight"), g("gate.weight"),
                                       g("shared_expert_gate.weight"), chips)  # fmt: skip


# ---------------------------------------------------------------------------------------------------------------------
# top-k broadcast (544-word buffer)
# ---------------------------------------------------------------------------------------------------------------------
class MoeTopkFeed(TopkFeed):
    """the MoE top-k buffer (u32 [544], module docstring) from the router leader's L1 (buf / in_key) or a DRAM tensor
    (src, tests) to the readers' "topk" landing"""

    def __init__(self, name, core, *, src=None, buf=None, in_key=None, in_target=None, words: int = TB_WORDS):
        # words: the first `words` words of the buffer only (the ids-first feed: the ids, 8 per row)
        Bcast.__init__(self, name, core, pages=1, page_bytes=4 * words, src=src, buf=buf, in_key=in_key,
                       in_target=in_target)  # fmt: skip

    def declare(self, b, st):
        _hook(b, _alloc_moe_topk_landing)

    @staticmethod
    def tensor(mesh, ids: torch.Tensor, wts: torch.Tensor, sg: torch.Tensor):
        buf = torch.zeros(TB_WORDS, dtype=torch.int64)
        B = ids.shape[0]
        buf[: B * TOPK] = ids.reshape(-1).long()
        buf[256 : 256 + B * TOPK] = wts.float().reshape(-1).contiguous().view(torch.int32).long() & 0xFFFFFFFF
        buf[512 : 512 + B] = sg.float().reshape(-1).contiguous().view(torch.int32).long() & 0xFFFFFFFF
        t = torch.from_numpy(buf.numpy().astype("uint32").view("int32")).reshape(1, TB_WORDS)
        return ttnn.from_torch(t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip


def _alloc_moe_topk_landing(b: MkBuilder):
    st = b.state["topk"]
    st["land"] = b.l1_sharded(b.rect_cores, [1, TB_WORDS], "u32")


def unpack_topk(words: torch.Tensor, B: int):
    """u32 [544] words -> ids [B, 8] int64, weights [B, 8] float, sg [B] float"""
    w = words.reshape(-1)[:TB_WORDS].to(torch.int32)
    ids = (w[: B * TOPK].long() & 0xFFFFFFFF).reshape(B, TOPK)
    wts = w[256 : 256 + B * TOPK].contiguous().view(torch.float32).reshape(B, TOPK)
    sg = w[512 : 512 + B].contiguous().view(torch.float32)
    return ids, wts.clone(), sg.clone()


# ---------------------------------------------------------------------------------------------------------------------
# router selection
# ---------------------------------------------------------------------------------------------------------------------
class RouterSelect(Stage):
    """top-8 + weights + shared gate on the router cores (kernels/stages/moe_route.hpp). mv: the router Matvec (its
    OutL1 lands the [TR, 288] fp32 logits in lbuf on every router core); workers: (core, "nc" | "br") pairs; tbuf: u32
    [TB_WORDS + 256] on every router core (the leader = cores[0] gathers the rows; words 1024.. hold the candidate
    lists of split rows). Work split: P = the largest of 16 / 8 / 4 / 2 / 1 with B * P <= workers: P > 1 splits each
    row's 256 logits over P workers (the DM RISCs' L1 loads cost ~20 cycles: a 256-logit scan is ~4 us), whose sorted
    top-8 lists the row's owner merges; P = 1 deals whole rows round robin."""

    headers = ("stages/moe_math.hpp", "stages/moe_route.hpp")

    KEYW = 768  # ids first: the 8 keys of row r at TBUF word KEYW + 8 r (phase 1 -> phase 2 of the same worker)

    def __init__(self, name, mv: Matvec, cores, lbuf, tbuf, workers, parts: int | None = None, phase: int = 0,
                 first: "RouterSelect | None" = None):  # fmt: skip
        """phase 0: moe_route (top-8 + weights + sg in one call); ids first (QMK_MOE_IDS_FIRST): phase 1 (moe_route_ids:
        the ids, IDS_SEM on the leader, target B) then, after the ids' top-k feed, phase 2 (moe_route_wts, first = the
        phase-1 stage: the same workers / parts / semaphores; DONE_SEM as phase 0)"""
        self.name, self.mv, self.cores = name, mv, [tuple(c) for c in cores]
        self.lbuf, self.tbuf, self.workers = lbuf, tbuf, workers
        self.leader = self.cores[0]
        self.parts_req = parts
        self.phase, self.first = phase, first
        if (phase == 2) != (first is not None):
            raise ValueError(f"{name}: phase 2 needs the phase-1 stage (first), only it")

    def setup(self, b: MkBuilder):
        if self.phase == 2:  # the phase-1 stage's roles / split / semaphores; its own done signal
            f = self.first
            self.roles, self.P, self.lg_sem, self.part_sem = f.roles, f.P, f.lg_sem, f.part_sem
            self.ids_sem = f.ids_sem
            self.done_key = ("rt_done", self.name)
            self.done_sem = b.sem(self.done_key, [self.leader])
            n = len(self.workers) if self.P == 1 else b.batch * (2 if self.P > 1 else 1)
            self.done_target = b.sem_add(self.done_key, self.leader, n)
            return
        self.roles = {}
        for c in self.cores:
            role = f"prod_{c[0]}_{c[1]}"  # the Bcast producer naming: the top-k feed runs on the leader's role
            if role not in b.roles:
                b.role(role, [c])
            self.roles[c] = role
        B, W = b.batch, len(self.workers)
        self.P = self.parts_req or next(p for p in (16, 8, 4, 2, 1) if B * p <= W or p == 1)
        if self.P > 1 and B * self.P > W:
            raise ValueError(f"{self.name}: {B} rows x {self.P} parts > {W} workers")
        # every row has an owner (P = 1: worker w takes rows w, w + W, ...; P > 1: row w // P): fewer workers is
        # slower, never a row nobody selects
        rows = set(range(B)) if self.P == 1 and W > 0 else {w // self.P for w in range(min(W, B * self.P))}
        if rows != set(range(B)):
            raise ValueError(f"{self.name}: rows {sorted(set(range(B)) - rows)} have no router worker ({W} workers)")
        self.lg_sem = b.sem(self.mv.out.sem_key, self.cores)
        self.part_sem = {r: b.sem(("rt_part", self.name, r), self.cores) for r in ("nc", "br")}
        self.done_sem = self.ids_sem = 0
        if self.phase == 0:
            self.done_key = ("rt_done", self.name)
            self.done_sem = b.sem(self.done_key, [self.leader])
            # signals to the leader: one per worker (P = 1), else per row the owner and the last part (sg)
            n = len(self.workers) if self.P == 1 else B * (2 if self.P > 1 else 1)
            self.done_target = b.sem_add(self.done_key, self.leader, n)
        if self.phase == 1:  # one increment per row (its owner, after the row's ids reached the leader)
            self.ids_key = ("rt_ids", self.name)
            self.ids_sem = b.sem(self.ids_key, [self.leader])
            self.ids_target = b.sem_add(self.ids_key, self.leader, B)

    def tensors(self):
        return [self.lbuf, self.tbuf]

    def calls(self, b: MkBuilder):
        tr, P = b.tr, self.P
        lead = b.noc_xy(self.leader)
        out = []
        for w, (core, risc) in enumerate(self.workers):
            if P == 1:
                row, part, owner = w, 0, (core, risc)
            else:
                row, part = divmod(w, P)
                if row >= b.batch:
                    continue
                owner = self.workers[row * P]
            consts = dict(LG_SEM=self.lg_sem, LG_TARGET=self.mv.out.targets[core], TR=tr,
                          LTB=tile_bytes("fp32", tr), BATCH=b.batch, STEP=len(self.workers), P=P,
                          OWN_SEM=self.part_sem[risc], DONE_SEM=self.done_sem, IDS_SEM=self.ids_sem,
                          KEYW=self.KEYW, DBG=int(os.environ.get("QMK_MOE_DBG", "0")))  # fmt: skip
            rt = [self.lbuf.buffer_address(), self.tbuf.buffer_address(), row, *lead, part, *b.noc_xy(owner[0]),
                  self.part_sem[owner[1]]]  # fmt: skip
            fn = ("moe_route", "moe_route_ids", "moe_route_wts")[self.phase]
            out.append(Call(self.roles[core], risc, fn, consts, rt=lambda chip, c, rt=rt: rt))
        return out

    def active(self, b):
        """the (core, risc) workers that run"""
        return self.workers if self.P == 1 else self.workers[: b.batch * self.P]


# ---------------------------------------------------------------------------------------------------------------------
# experts (+ shared) -> all-reduce lanes
# ---------------------------------------------------------------------------------------------------------------------
class MoeExperts(Experts):
    """Experts with the shared expert folded in (stored as the last slot, id 256, routing weight sg) and the output
    written into all-reduce `ar`'s lanes (xpm_io, generated from xp_io by tt/mk/moe_xp_gen.py): the chip's partial of routed + sg *
    shared goes through ONE all-reduce. gu / dn: per chip [E + 1, ...] with the shared expert last; ids_stored: the
    routed ids of rows 0..E-1 (default 0..255)."""

    def __init__(self, name, gu, dn, xfeed, topk: MoeTopkFeed, ar: FabricAllReduceStage, *, ids_stored=None, **kw):
        E = int(gu[0].shape[0]) - 1
        ids = list(ids_stored) if ids_stored is not None else list(range(E))
        super().__init__(name, gu, dn, xfeed, topk, ids_stored=ids + [SH_ID], out_dtype="bf16",
                         out=OutL1(list(ar.lanes), 0, "far_own"), **kw)  # fmt: skip
        if ar.src is not None:
            raise ValueError(f"{ar.name} already has a producer")
        self.ar = ar
        ar.src = self
        self.headers = ("stages/matvec.hpp", *moe_xp_gen.headers())  # xpm_io generated from the current xp_io

    def setup(self, b: MkBuilder):
        super().setup(b)
        self.addr_sem = b.sem("far_addr", b.rect_cores)

    def calls(self, b: MkBuilder):
        lane_xy = [u for l in self.ar.lanes for u in b.noc_xy(l)]
        sh_addr = self.wt.buffer_address() + self.slot[SH_ID] * 96 * self.tb
        out = []
        for c in super().calls(b):
            if c.risc != "nc":
                out.append(c)
                continue
            gm = self.ar.geom
            consts = dict(c.consts, SHARED=1, OUT_MODE=2, LANES=self.ar.L, BROWS=gm.brows, FACE1=32 * min(b.tr, 16), V=gm.v, S=gm.s, QT=gm.qt,
                          ADDR_SEM=self.addr_sem)  # fmt: skip

            def rt(chip, core, base=c.rt):  # xp_io's args without its OutL1 dests (5 per lane), + shared, lanes
                return list(base(chip, core))[: -5 * self.ar.L] + [sh_addr] + lane_xy

            out.append(Call(c.role, "nc", "xpm_io", consts, rt=rt, ct=c.ct))
        return out

    def reference(self, x, ids, wts, sg, chip: int = 0) -> torch.Tensor:
        """this chip's partial (the quantized weights; act rounded to bf16 as the device packs it)"""
        gu, dn = self.guq[chip], self.dnq[chip]
        B = x.shape[0]
        y = torch.zeros(B, H)
        for r in range(B):
            sel = [(int(ids[r, k]), float(wts[r, k])) for k in range(TOPK)] + [(SH_ID, float(sg[r]))]
            for e, w in sel:
                s = self.slot[e]
                h = x[r].float() @ gu[s]
                act = torch.nn.functional.silu(h[:I_CHIP]) * h[I_CHIP:] * w
                y[r] += act.bfloat16().float() @ dn[s]
        return y

    def n_union(self, ids) -> int:
        """experts streamed for these ids (the union + the shared expert)"""
        return len(set(int(i) for i in ids.reshape(-1).tolist())) + 1


# ---------------------------------------------------------------------------------------------------------------------
# the block
# ---------------------------------------------------------------------------------------------------------------------
class Moe:
    """handle of one MoE block in a program (add_moe)"""


def add_moe(b: MkBuilder, mw: MoeWeights, xfeed: XFeed, ar_out: ArOut, *, name: str = "moe",
            router_cores=None, n_router: int | None = None, xp_wdtype: str = "bf8",
            router_wdtype: str = "bf16", router_fidelity: str = "hifi4", ids_stored=None, sched: str = "auto",
            parts: int | None = None, ids_first: bool | None = None,
            **xp_kw) -> Moe:  # fmt: skip
    """router matvec -> selection -> top-k feed -> experts (+ shared) -> all-reduce into ar_out"""
    m = Moe()
    B, tr = b.batch, b.tr
    if router_cores is None:  # 8 cores (16 workers) up to B = 8, else 16 (32 workers: one row each at B = 32)
        router_cores = DEFAULT_ROUTER_CORES if B <= 8 else ROUTER_CORES
    R = n_router or len(router_cores)
    cores = [tuple(c) for c in router_cores[:R]]
    workers = [(c, r) for c in cores for r in ("nc", "br")]
    m.lbuf = b.l1_sharded(cores, [tr, 9 * TILE], "fp32", tile_rows=tr)
    m.tbuf = b.l1_sharded(cores, [1, 1024 + 256], "u32")  # top-k buffer | candidate lists of split rows
    lg = OutL1(cores, m.lbuf, f"{name}_lg")
    m.router = b.add(Matvec(f"{name}_router", mw.wr, xfeed, wdtype=router_wdtype, out_dtype="fp32", out=lg,
                            fidelity=router_fidelity))  # fmt: skip
    if ids_first is None:
        ids_first = (
            os.environ.get("QMK_MOE_IDS_FIRST", "1") == "1"
        )  # default since the tie gate B 1/8/32 (tie_ids); 0: one-phase
    if ids_first:
        # ids first: the experts start streaming on the ids (epoch E); the softmax weights (~3 us of integer math on
        # the DM RISCs) follow at epoch E + 1, needed only after the first block's gate / up partials (TOPK_W)
        m.select = b.add(RouterSelect(f"{name}_sel", m.router, cores, m.lbuf, m.tbuf, workers, parts=parts,
                                      phase=1))  # fmt: skip
        m.topk = b.add(MoeTopkFeed(f"{name}_topk", cores[0], buf=m.tbuf, in_key=m.select.ids_key,
                                   in_target=lambda: m.select.ids_target, words=B * TOPK))  # fmt: skip
        m.select_w = b.add(RouterSelect(f"{name}_selw", m.router, cores, m.lbuf, m.tbuf, workers, parts=parts,
                                        phase=2, first=m.select))  # fmt: skip
        m.topk_w = b.add(MoeTopkFeed(f"{name}_topkw", cores[0], buf=m.tbuf, in_key=m.select_w.done_key,
                                     in_target=lambda: m.select_w.done_target))  # fmt: skip
        if m.topk_w.epoch != m.topk.epoch + 1:
            raise ValueError(
                f"{name}: the weights' top-k epoch must follow the ids' ({m.topk.epoch}, {m.topk_w.epoch})"
            )
    else:
        m.select = b.add(RouterSelect(f"{name}_sel", m.router, cores, m.lbuf, m.tbuf, workers, parts=parts))
        m.topk = b.add(MoeTopkFeed(f"{name}_topk", cores[0], buf=m.tbuf, in_key=m.select.done_key,
                                   in_target=m.select.done_target))  # fmt: skip
    m.ar = FabricAllReduceStage(f"{name}_ar", ar_out, sched=sched)
    gu, dn = mw.gu, mw.dn
    if ids_stored is not None:  # a subset of the routed experts (tests): rows ids_stored + the shared expert
        rows = list(ids_stored) + [N_EXPERTS]
        gu = [g[rows] for g in gu]
        dn = [d[rows] for d in dn]
    m.experts = b.add(MoeExperts(f"{name}_xp", gu, dn, xfeed, m.topk, m.ar, ids_stored=ids_stored, wdtype=xp_wdtype,
                                 **xp_kw))  # fmt: skip
    m.experts.topk_w = bool(ids_first)  # xp_io TOPK_W: the weights wait for epoch topk.epoch + 1
    b.add(m.ar)
    m.cores, m.workers = cores, workers
    return m


def read_l1(t, chip: int = 0) -> torch.Tensor:
    return ttnn.to_torch(ttnn.get_device_tensors(t)[chip])


def router_logits(m: Moe, B: int, chip: int = 0) -> torch.Tensor:
    """the router matvec's output on the leader: [B, 257] fp32 (logits | shared-gate logit)"""
    t = read_l1(m.lbuf, chip).float()
    tr = t.shape[0] // len(m.cores)
    return t[:tr][:B, :257]


def topk_result(m: Moe, B: int, chip: int = 0):
    return unpack_topk(read_l1(m.tbuf, chip).reshape(len(m.cores), -1)[0], B)
