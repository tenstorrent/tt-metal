# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""qmk routed-experts stage (kernels/stages/experts.hpp) and the top-k broadcast it reads (TopkFeed).

Per chip: this chip's expert-TP slice of every expert (gate / up columns [128c, 128c + 128), down rows [128c, +128)):
gate_up [2048, 256] (gate | up) and down [128, 2048] per expert, stored per DRAM bank in the order the reader groups
stream them (experts.hpp). The experts actually stored are `ids_stored` (default all 256); a device table maps an expert
id to its slot's bank-local address (a stored subset lets tests skip the unused experts' bytes).

Top-k contract (the router stage writes this, TopkFeed is the test stand-in): a uint32 [512] buffer on every reader
rectangle core (the "topk" landing, same address everywhere): words [0, B * 8) = expert ids row-major [B][8], words
[256, 256 + B * 8) = the routing weights (fp32 bits, already normalised) [B][8]; then the "topk_epoch" semaphore is set
to the epoch (Bcast).
"""

from __future__ import annotations

import os

import torch

import ttnn

from .builder import DTYPES, NBANKS, TILE, Call, MkBuilder, Stage, tile_bytes
from .matvec import DEFAULT_FID, FID, Bcast, OutDram, OutL1, _hook, quantize

H, I_CHIP, TOPK = 2048, 128, 8
GU_TILES, D_TILES = 64, 32


class TopkFeed(Bcast):
    """the top-k buffer (uint32 [512], see the module docstring) from a DRAM tensor to the readers' topk landing"""

    kind = "topk"

    def __init__(self, name, core, *, src=None, buf=None, in_key=None, in_target=None):
        super().__init__(name, core, pages=1, page_bytes=2048, src=src, buf=buf, in_key=in_key, in_target=in_target)

    def declare(self, b, st):
        _hook(b, _alloc_topk_landing)

    @staticmethod
    def tensor(mesh, ids: torch.Tensor, wts: torch.Tensor):
        """ids int [B, 8], wts float [B, 8] -> the DRAM uint32 [1, 512] buffer (replicated)"""
        buf = torch.zeros(512, dtype=torch.int64)
        B = ids.shape[0]
        buf[: B * TOPK] = ids.reshape(-1).long()
        buf[256 : 256 + B * TOPK] = wts.float().reshape(-1).contiguous().view(torch.int32).long() & 0xFFFFFFFF
        t = buf.to(torch.int64).numpy().astype("uint32")
        return ttnn.from_torch(torch.from_numpy(t.view("int32")).reshape(1, 512), dtype=ttnn.uint32,
                               layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip


def _alloc_topk_landing(b: MkBuilder):
    st = b.state["topk"]
    st["land"] = b.l1_sharded(b.rect_cores, [1, 512], "u32")


class Experts(Stage):
    """Routed experts on the reader groups. gu: [E, 2048, 256] (gate | up of this chip's slice), dn: [E, 128, 2048];
    one tensor (replicated on every chip) or a list per chip. ids_stored: the expert ids these rows belong to (default
    range(E)); xfeed: the x epoch (K = 2048); topk: the TopkFeed epoch."""

    headers = ("stages/matvec.hpp", "stages/experts.hpp")

    def __init__(self, name, gu, dn, xfeed, topk: TopkFeed, *, ids_stored=None, wdtype="bf8", out_dtype="fp32",
                 out=None, lag1: int = 1, lag2: int = 2, fidelity=None, ks: int = 2, block: int = 4):  # fmt: skip
        self.name, self.xfeed, self.topk = name, xfeed, topk
        self.gu, self.dn = gu, dn
        self.ids_stored = list(ids_stored) if ids_stored is not None else None
        self.wdtype, self.out_dtype = wdtype, out_dtype
        self.out = out if out is not None else OutDram()
        self.l1, self.l2 = lag1, lag2
        if not 1 <= lag1 < lag2:
            raise ValueError("experts: need 1 <= lag1 < lag2 (compute runs D(s - lag2) before RED(s - lag1) in a step)")
        if ks not in (2, 8):
            raise ValueError("experts: ks (GU K split over banks) must be 2 (column pairs) or 8")
        self.ks, self.M = ks, block
        self.np = 8 if ks == 8 else 2  # fp32 GU partials per expert per reader
        self.ns = 8 if ks == 8 else 2  # partial sources per owner
        self.fid = fidelity or DEFAULT_FID[wdtype]

    def setup(self, b: MkBuilder):
        rd = b.readers
        if self.xfeed.k != H:
            raise ValueError("experts: x width must be 2048")
        tr = b.tr
        if rd.rpb > 4:
            raise ValueError("experts: rpb <= 4 (the final group sum holds the groups' partials in 4 DST tiles)")
        self.tb = tile_bytes(self.wdtype)
        b.state["x"]["users"][self.xfeed.epoch].append(self)
        b.state["topk"]["users"][self.topk.epoch].append(self)
        b.state.setdefault("rings", set()).add(self.wdtype)
        c = rd.cores
        self.cb_x = b.cb_index("x_land")
        self.cb_w = b.cb(("ring", self.wdtype), c, self.wdtype, 3 * 16)
        self.dh, self.da = self.l1 + 2, self.l2 - self.l1 + 2
        self.cb_tab = b.cb("xp_tab", c, "u32", 1, page_bytes=1024)
        self.cb_meta = b.cb("xp_meta", c, "u32", 2, page_bytes=64)
        self.cb_wl = b.cb("xp_wl", c, "u32", 1, page_bytes=4 * 528)
        ptr, M = b.ptr, self.M
        self.cb_hp = b.cb("xp_hp", c, "fp32", self.dh * M * self.np, tile_rows=ptr)
        self.cb_in = b.cb("xp_in", c, "fp32", 4 * self.ns, tile_rows=ptr, fp32_dest=True)
        self.cb_wt = b.cb("xp_wt", c, "fp32", 2, tile_rows=ptr, fp32_dest=True)
        # act tiles an owner pushes per block: ks 2 with M even -> 8 owners by expert parity (M / 2 each)
        opb = M // 2 if (self.ks == 2 and M % 2 == 0) else M
        self.cb_ao = b.cb("xp_ao", c, "bf16", self.da * opb, tile_rows=tr)
        self.cb_act = b.cb("xp_act", c, "bf16", 4 * M, tile_rows=tr)
        self.cb_y = b.cb("xp_y", c, "fp32", 8, tile_rows=ptr, fp32_dest=True)
        self.cb_yg = b.cb("xp_yg", c, "fp32", max(1, 8 * (rd.rpb - 1)), tile_rows=ptr, fp32_dest=True)
        self.cb_out = b.cb(("xp_out", self.out_dtype), c, self.out_dtype, 8, tile_rows=tr)
        self.s_topk = b.sem("topk_epoch", b.rect_cores)
        self.s_hpr, self.s_hpd = b.sem("xp_hpr", c), b.sem("xp_hpd", c)
        self.s_acr, self.s_acd = b.sem("xp_acr", c), b.sem("xp_acd", c)
        self.s_yg = b.sem("xp_yg", c)
        self.s_yo = b.sem("xp_yo", c)
        if isinstance(self.out, OutL1):
            o = self.out
            o.n1 = o.n1 if o.n1 is not None else H // TILE
            self.dest_sem = b.sem(o.sem_key, o.cores)
            o.targets = {tuple(cc): b.sem_add(o.sem_key, cc, rd.n) for cc in o.cores}
        self._weights(b)
        if isinstance(self.out, OutDram) and self.out.tensor is None:
            self.out.tensor = ttnn.from_torch(
                torch.zeros(1, 1, tr, H), dtype=DTYPES[self.out_dtype], layout=ttnn.TILE_LAYOUT,
                tile=ttnn.Tile([tr, TILE]), device=b.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(b.mesh))  # fmt: skip

    def _bank_layout(self, gu, dn):
        """[E, 2048, 256], [E, 128, 2048] -> [E * 96 * 32, 8 * 32] (bank b = columns 32 b .. 32 b + 31); per expert and
        bank: 64 GU tiles (ks 8: K tiles 8b..8b+7, gate columns 0-3 then up 0-3, k-row major, 4 tiles per k-row; ks 2:
        column pair j = b % 4 over K tiles 32 h .. 32 h + 31 (h = b // 4), gate j then up j, 1 tile per k-row), then 32
        D tiles (output columns 8b..8b+7: columns 0-3 then 4-7, 4 k-rows x 4)"""
        E = gu.shape[0]
        G = gu.reshape(E, 64, TILE, 8, TILE).permute(0, 1, 3, 2, 4)  # [E, kt 64, nt 8, 32, 32]
        D = dn.reshape(E, 4, TILE, 64, TILE).permute(0, 1, 3, 2, 4)  # [E, kt 4, nt 64, 32, 32]
        banks = []
        for b in range(NBANKS):
            if self.ks == 8:
                g = G[:, 8 * b : 8 * b + 8]  # [E, 8 k, 8 n]
                gate = g[:, :, 0:4].reshape(E, 32, TILE, TILE)
                up = g[:, :, 4:8].reshape(E, 32, TILE, TILE)
            else:
                j, h = b % 4, b // 4
                gate = G[:, 32 * h : 32 * h + 32, j]  # [E, 32 k, 32, 32]
                up = G[:, 32 * h : 32 * h + 32, 4 + j]
            d = D[:, :, 8 * b : 8 * b + 8]  # [E, 4 k, 8 n]
            d = d.reshape(E, 4, 2, 4, TILE, TILE).permute(0, 2, 1, 3, 4, 5).reshape(E, 32, TILE, TILE)
            t = torch.cat([gate, up, d], dim=1)  # [E, 96, 32, 32]
            banks.append(t.reshape(E * 96 * TILE, TILE))
        return torch.cat(banks, dim=1)

    def _weights(self, b: MkBuilder):
        per_chip = isinstance(self.gu, (list, tuple))
        gus = self.gu if per_chip else [self.gu]
        dns = self.dn if per_chip else [self.dn]
        self.E = int(gus[0].shape[0])
        if self.ids_stored is None:
            self.ids_stored = list(range(self.E))
        self.slot = {e: i for i, e in enumerate(self.ids_stored)}
        self.guq, self.dnq = [], []
        lay = []
        for gu, dn in zip(gus, dns):
            self.guq.append(quantize(gu.reshape(-1, 256), self.wdtype).reshape(gu.shape))
            self.dnq.append(quantize(dn.reshape(-1, H), self.wdtype).reshape(dn.shape))
            lay.append(self._bank_layout(gu.float(), dn.float()))
        mapper = ttnn.ShardTensorToMesh(b.mesh, dim=0) if per_chip else ttnn.ReplicateTensorToMesh(b.mesh)
        host = ttnn.from_torch(torch.stack(lay) if per_chip else lay[0][None], dtype=DTYPES[self.wdtype],
                               layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper)  # fmt: skip
        rows = self.E * 96 * TILE
        spec = ttnn.ShardSpec(ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(NBANKS - 1, 0))]),
                              [rows, TILE], ttnn.ShardOrientation.ROW_MAJOR)  # fmt: skip
        mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, spec)
        self.wt = ttnn.to_device(host, b.mesh, memory_config=mc)
        base = self.wt.buffer_address()
        tab = torch.zeros(256, dtype=torch.int64)
        for e in range(256):
            tab[e] = base + self.slot.get(e, 0) * 96 * self.tb
        tab32 = torch.from_numpy(tab.numpy().astype("uint32").view("int32")).reshape(1, 256)
        self.table = ttnn.from_torch(tab32, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=b.mesh,
                                     memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                     mesh_mapper=ttnn.ReplicateTensorToMesh(b.mesh))  # fmt: skip

    def finalize(self, b: MkBuilder):
        rings = sorted(b.state["rings"])
        per = b.ring_kb * 1024 // len(rings)
        req = b.cb_reqs[("ring", self.wdtype)]
        req["pages"] = max(per // self.tb, req["pages"])
        users = b.state["x"]["users"][self.xfeed.epoch]
        self.x_wait = users[0] is self
        self.x_pop = users[-1] is self

    def tensors(self):
        out = [self.wt, self.table]
        if isinstance(self.out, OutDram):
            out.append(self.out.tensor)
        elif hasattr(self.out.addr, "buffer_address"):
            out.append(self.out.addr)
        return out

    def calls(self, b: MkBuilder):
        rd = b.readers
        tr = b.tr
        cap = b.cb_reqs[("ring", self.wdtype)]["pages"]
        xcap = b.state["x"]["kmax"] // TILE
        rank = {c: r for r, c in enumerate(rd.cores)}
        member = {(rd.banks[r], rd.idx[r]): rd.cores[r] for r in range(rd.n)}
        topk_land = b.state["topk"]["land"].buffer_address()
        ptb, atb, otb = tile_bytes("fp32", b.ptr), tile_bytes("bf16", tr), tile_bytes(self.out_dtype, tr)
        out = self.out
        ct = list(ttnn.TensorAccessorArgs(self.table).get_compile_time_args())
        if isinstance(out, OutDram):
            mode, ndest, dsem = 0, 0, 0
            ct += list(ttnn.TensorAccessorArgs(out.tensor).get_compile_time_args())
            dargs = [out.tensor.buffer_address()]
        else:
            mode, ndest, dsem = 1, len(out.cores), self.dest_sem
            addr = out.addr.buffer_address() if hasattr(out.addr, "buffer_address") else int(out.addr)
            dargs = []
            for cc in out.cores:
                dargs += [*b.noc_xy(cc), addr, out.n0, out.n1]
        if b.batch * TOPK > 256:
            raise ValueError("experts: B * topk > 256")

        def rt_io(chip, core):
            r = rank[core]
            g, bank = rd.idx[r], rd.banks[r]
            mem = []
            for bb in range(NBANKS):
                mem += list(b.noc_xy(member[(bb, g)]))
            gm = []  # the bank's reader of every group (padded to 4)
            for gg in range(4):
                gm += list(b.noc_xy(member[(bank, min(gg, rd.rpb - 1))]))
            return [g, bank, topk_land, self.table.buffer_address(), *mem, *gm, *dargs]

        # experts dealt to the reader groups by id (xp_io IDDEAL): a row's sums do not depend on the other rows' experts
        # (batch invariance; iddeal: B 8 / 16 row 0 with 15 different neighbours bitwise equal over 108 steps, L0 / L3 /
        # L27). B 1: by union position (the union is the row's own experts: invariant anyway, and evenly dealt).
        # QMK_XP_IDDEAL=0 / 1 forces it. QMK_XP_IDDEAL=2: row-rank dealing (row r's k-th smallest expert -> group
        # k % RPB): batch invariant like 1, and one row's experts evenly dealt (bitwise the B 1 default at one row)
        idd = os.environ.get("QMK_XP_IDDEAL")
        idd = {"1": 1, "2": 2}.get(idd, 0) if idd is not None else int(b.batch > 1)
        io = dict(BATCH=b.batch, TOPK=TOPK, RPB=rd.rpb, L1=self.l1, L2=self.l2, DH=self.dh, DA=self.da, PTR=b.ptr,
                  IDDEAL=idd,
                  M=self.M, KS=self.ks, NP=self.np, NS=self.ns,
                  PTB=ptb, ATB=atb, OUT_TB=otb, CB_TAB=self.cb_tab, CB_META=self.cb_meta, CB_WL=self.cb_wl,
                  CB_HP=self.cb_hp, CB_IN=self.cb_in, CB_WT=self.cb_wt, CB_AO=self.cb_ao, CB_ACT=self.cb_act,
                  CB_Y=self.cb_y, CB_YG=self.cb_yg, CB_OUT=self.cb_out, S_TOPK=self.s_topk,
                  TOPK_EPOCH=self.topk.epoch, TOPK_W=int(getattr(self, "topk_w", False)), S_HPR=self.s_hpr, S_HPD=self.s_hpd, S_ACR=self.s_acr,
                  S_ACD=self.s_acd, S_YG=self.s_yg, S_YO=self.s_yo, OUT_MODE=mode, NDEST=ndest, DEST_SEM=dsem,
                  X_WAIT=int(self.x_wait), X_SEM=b.sem("x_epoch", b.rect_cores), X_EPOCH=self.xfeed.epoch,
                  CB_X=self.cb_x, XCAP=xcap)  # fmt: skip
        st = dict(CB_W=self.cb_w, TB=self.tb, CAP=cap, MAXTX=b.max_tx, CB_WL=self.cb_wl, L2=self.l2, M=self.M)
        cp = dict(CB_X=self.cb_x, XCAP=xcap, X_POP=int(self.x_pop), CB_W=self.cb_w, CAP=cap,
                  FID=int(FID[self.fid].value), CB_META=self.cb_meta, CB_HP=self.cb_hp, CB_IN=self.cb_in,
                  CB_WT=self.cb_wt, CB_AO=self.cb_ao, CB_ACT=self.cb_act, CB_Y=self.cb_y, CB_YG=self.cb_yg,
                  CB_OUT=self.cb_out, L1=self.l1, L2=self.l2, RPB=rd.rpb, M=self.M, KS=self.ks, NP=self.np,
                  NS=self.ns, PTR=b.ptr, HW_A=self.cb_x, HW_B=self.cb_w,
                  HW_OUT=self.cb_hp)  # fmt: skip
        return [
            Call(
                "readers", "br", "xp_stream", st, rt=lambda chip, core: [rd.banks[rank[core]], rd.banks[rank[core]] & 3]
            ),
            Call("readers", "tr", "xp_compute", cp, rt=lambda chip, core: [rd.idx[rank[core]], rd.banks[rank[core]]]),
            Call("readers", "nc", "xp_io", io, rt=rt_io, ct=ct),
        ]

    # ---- reference ------------------------------------------------------------------------------------------------
    def reference(self, x: torch.Tensor, ids: torch.Tensor, wts: torch.Tensor, chip: int = 0) -> torch.Tensor:
        gu, dn = self.guq[chip if len(self.guq) > 1 else 0], self.dnq[chip if len(self.dnq) > 1 else 0]
        B = x.shape[0]
        y = torch.zeros(B, H)
        for r in range(B):
            for k in range(TOPK):
                e = int(ids[r, k])
                s = self.slot[e]
                h = x[r].float() @ gu[s]
                act = torch.nn.functional.silu(h[:I_CHIP]) * h[I_CHIP:] * float(wts[r, k])
                y[r] += act.bfloat16().float() @ dn[s]
        return y

    def result(self, chip: int = 0, rows: int | None = None) -> torch.Tensor:
        t = ttnn.get_device_tensors(self.out.tensor)[chip]
        y = ttnn.to_torch(t).float().reshape(-1, H)
        return y[: rows if rows else y.shape[0]]

    def dram_bytes(self, n_union: int) -> int:
        return n_union * 96 * NBANKS * self.tb
