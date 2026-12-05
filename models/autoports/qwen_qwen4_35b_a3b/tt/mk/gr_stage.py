# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Gated-residual (GR) stages of the fused decode layer (doc/MK_DESIGN.md; kernels/stages/gr.hpp, gr_sfpu.hpp).

The residual stream r [B, 8192] fp32 is replicated on every chip and lives in L1 on NG glue cores (GrStream): core s
holds, of each branch b (2048-column group), column tiles s T .. s T + T - 1 (T = 64 / NG) in the FLAT layout (RB =
batch rows rounded up to a power of 2; chunk j = b T + t = a tiny [RB, 32] tile, chunks back to back in NQ [32, 32]
fp32 pages). All glue math runs on that layout, so its cost scales with RB. NG = 16 for RB <= 8, 32 for RB = 16.
Every chip holds the full GR weights (replicated; bf16 by default, bf8 selectable).

    stream = GrStream(mesh, B, cores)                      # persistent r (set / get from the host)
    rd = add_gr_read(b, "attn", stream, w)                 # -> rd.xfeed: the x [B, 2048] feed of the block
    ... block stages consuming rd.xfeed ...
    add_gr_write(b, rd, ar_out=...)                        # r_b += c_b * y

GR read (Qwen4MoeTextGatedResidual): n = group-RMSNorm(r) (weight 1 + w, eps 1e-6) -> W_down | W_inj (readers) ->
c = 2 sigmoid(inj / 4); h = silu(down / 4) -> W_up (readers) -> m = sigmoid(.) -> x = mean_b(m_b n_b) (bf16).
The glue cores multicast n, h and x straight into the readers' x landing buffer (no producer core).
inject=False (the final mixer): no W_inj, no c.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import Call, Stage, rects_of
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.far_stage import ArOut, FabricAllReduceStage
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.matvec import Matvec, OutL1, _alloc_x_landing, _hook

H, HC = 2048, 4
EPS = 1e-6


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def glue_rows(B: int) -> int:
    """glue rows per half (B > 16: two halves of 16 rows)"""
    for rb in (1, 2, 4, 8, 16):
        if B <= rb:
            return rb
    if B <= 32:
        return 16
    raise ValueError(f"GR glue: batch {B} > 32")


def _sharded(mesh, cores, host: torch.Tensor, dtype):
    """host [n * rows, 32] -> L1 height-sharded [32, 32]-tile tensor over cores (rows per core), replicated"""
    n = len(cores)
    rows = host.shape[0] // n
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in cores])
    spec = ttnn.ShardSpec(grid, [rows, host.shape[1]], ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    # tilized on the host, then moved: from_torch(device=) tilizes on the device through a row-major L1 temporary of
    # the same size, which (top-down allocator) pushes the tensor and everything after it down by that much
    h = ttnn.from_torch(host, dtype=dtype, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
    return ttnn.to_device(h, mesh, memory_config=mc)


def _sharded_chips(mesh, cores, hosts: list, dtype):
    """_sharded with one host tensor per chip (hosts[c] on chip c)"""
    n = len(cores)
    rows = hosts[0].shape[0] // n
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in cores])
    spec = ttnn.ShardSpec(grid, [rows, hosts[0].shape[1]], ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    h = ttnn.from_torch(torch.stack(hosts), dtype=dtype, layout=ttnn.TILE_LAYOUT,
                        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))  # fmt: skip
    return ttnn.to_device(h, mesh, memory_config=mc)


def _stream_to_mat(st: torch.Tensor) -> torch.Tensor:
    """flat page streams [..., 1024 k] (face-major tile images) -> row-major [32 k, 32] whose tilized bytes are st"""
    t = st.reshape(-1, 2, 2, 16, 16)  # page, face row, face col, r, c
    return t.permute(0, 1, 3, 2, 4).reshape(-1, 32)


def _mat_to_stream(m: torch.Tensor) -> torch.Tensor:
    t = m.reshape(-1, 2, 16, 2, 16).permute(0, 1, 3, 2, 4)
    return t.reshape(-1)


def gr_x_local(lay) -> bool:
    """the default W_down form of a (replicated) GR layout: x_local (x_land 2048 wide, 4 K-group partials) at HV 2 and
    from RB >= QMK_GR_XL_RB (8: B 5..16; x_land 8192 wide at TR 8 was 128 KB of the stack's lockstep L1). The weight
    cache keys its W_down variants on it (weight_cache._layout_key), so every override lives here: QMK_GR_XL = 0 / 1
    forces it; QMK_GR_NOFF (the norm off the critical path) needs it at every RB"""
    xl_env = os.environ.get("QMK_GR_XL")
    if xl_env is not None:
        return xl_env == "1"
    if os.environ.get("QMK_GR_NOFF", "0") != "0":
        return True
    return lay.HV == 2 or lay.RB >= int(os.environ.get("QMK_GR_XL_RB", 8))


class Layout:
    """the flat layout of a batch: HV halves (2 if B > 16) of RB rows, NG cores x T tiles per branch, NQ pages per core
    and half (half v: pages v NQ .. v NQ + NQ - 1, rows 16 v ..)"""

    def __init__(self, B: int, nbr: int = HC):
        self.B, self.RB = B, glue_rows(B)
        self.nbr = nbr  # branches per chip (4; branch-sharded: 1)
        self.HV = 2 if B > 16 else 1
        self.NG = 16 if self.RB <= 8 else 32
        self.T = 64 // self.NG
        self.NT = nbr * self.T
        self.NQ = max(1, nbr * self.T * self.RB // 32)

    def to_flat(self, r: torch.Tensor) -> torch.Tensor:
        """r [rows <= HV RB, nbr 2048] -> [NG, HV NQ * 1024] streams (core s, half v: chunk j = b T + t: face h rows
        beta, 16 cols)"""
        RB, NG, T, HV, NB = self.RB, self.NG, self.T, self.HV, self.nbr
        full = torch.zeros(HV * RB, NB * H)
        full[: r.shape[0]] = r.float()
        out = torch.zeros(NG, HV, self.NQ * 1024)
        for hv in range(HV):
            v = full[hv * RB : (hv + 1) * RB].reshape(RB, NB, NG, T, 2, 16)  # beta, b, s, t, h, c
            v = v.permute(2, 1, 3, 4, 0, 5).reshape(NG, self.NT * 32 * RB)
            out[:, hv, : v.shape[1]] = v
        return out.reshape(NG, -1)

    def from_flat(self, st: torch.Tensor, rows: int) -> torch.Tensor:
        RB, NG, T, HV, NB = self.RB, self.NG, self.T, self.HV, self.nbr
        st = st.reshape(NG, HV, -1)
        parts = []
        for hv in range(HV):
            v = st[:, hv, : self.NT * 32 * RB].reshape(NG, NB, T, 2, RB, 16)
            parts.append(v.permute(4, 1, 0, 2, 3, 5).reshape(RB, NB * H))
        return torch.cat(parts)[:rows]

    def host(self, r: torch.Tensor) -> torch.Tensor:
        return _stream_to_mat(self.to_flat(r))


def _plane_idx(p: int, lane: int) -> int:
    """stream index of DST plane p, lane `lane` of a [32, 32] page"""
    f, pp = p // 8, p % 8
    return 256 * f + 16 * ((pp // 2) * 4 + lane // 8) + 2 * (lane % 8) + pp % 2


def mask_page(branch: int | None = None) -> torch.Tensor:
    """planes k = 0..7 of a [32, 32] page: 1 on lane-in-group k (gr_sfpu.hpp); branch (branch-sharded: this chip's):
    planes 8 + b = 1 on every lane for b == branch (gr2_write_sel's selector); returned as a flat stream [1024]"""
    st = torch.zeros(1024)
    for p in range(8):
        for lane in range(32):
            if lane % 8 == p:
                st[_plane_idx(p, lane)] = 1.0
    if branch is not None:
        for lane in range(32):
            st[_plane_idx(8 + branch, lane)] = 1.0
    return st


class GrStream:
    """the persistent residual stream r [B, 8192] fp32 on the glue cores (role "gr"). sharded=True (branch-sharded GR,
    doc/MK_DESIGN.md): chip c holds branch c only (r_c [B, 2048]); the mesh must be opened with tt/mk/mesh.py (fabric)
    """

    def __init__(self, mesh, B: int, cores, sharded: bool = False):
        self.mesh, self.B, self.sharded = mesh, B, sharded
        self.chips = int(mesh.shape[0]) * int(mesh.shape[1])
        if sharded and self.chips != HC:
            raise ValueError("the branch-sharded GR needs 4 chips (one branch each)")
        self.lay = Layout(B, 1 if sharded else HC)
        NG = self.lay.NG
        self.cores = [tuple(int(v) for v in c) for c in cores][:NG]
        assert len(self.cores) == NG, f"GR needs {NG} glue cores"
        zero = self.lay.host(torch.zeros(B, self.lay.nbr * H))
        if sharded:
            self.r = _sharded_chips(mesh, self.cores, [zero] * HC, ttnn.float32)
            mms = [_stream_to_mat(mask_page(c)[None].expand(NG, -1).contiguous()) for c in range(HC)]
            self.mm = _sharded_chips(mesh, self.cores, mms, ttnn.float32)
        else:
            self.r = _sharded(mesh, self.cores, zero, ttnn.float32)
            mm = _stream_to_mat(mask_page()[None].expand(NG, -1).contiguous())
            self.mm = _sharded(mesh, self.cores, mm, ttnn.float32)

    def set(self, r: torch.Tensor):
        """r [B, 8192] (same on every chip; sharded: chip c takes columns [2048 c, 2048 c + 2048))"""
        if self.sharded:
            hosts = torch.stack([self.lay.host(r[:, c * H : (c + 1) * H]) for c in range(HC)])
            h = ttnn.from_torch(hosts, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0))  # fmt: skip
        else:
            h = ttnn.from_torch(self.lay.host(r), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))  # fmt: skip
        ttnn.copy_host_to_device_tensor(h, self.r)

    def get(self, chip: int = 0) -> torch.Tensor:
        """r [B, 8192] as chip `chip` holds it (sharded: the 4 chips' branches, chip ignored)"""
        if self.sharded:
            parts = []
            for c in range(HC):
                m = ttnn.to_torch(ttnn.get_device_tensors(self.r)[c]).float().reshape(-1, 32)
                parts.append(self.lay.from_flat(_mat_to_stream(m), self.B))
            return torch.cat(parts, 1)
        m = ttnn.to_torch(ttnn.get_device_tensors(self.r)[chip]).float()
        return self.lay.from_flat(_mat_to_stream(m), self.B)


@dataclass
class GrWeights:
    """HF layouts: hc_norm [8192], down [256, 8192], up [8192, 256], inject [4, 8192] (None: final mixer)"""

    hc_norm: torch.Tensor
    down: torch.Tensor
    up: torch.Tensor
    inject: torch.Tensor | None = None

    @staticmethod
    def from_checkpoint(ck, prefix: str, inject: bool = True):
        g = lambda n: ck.text(prefix + n)  # noqa: E731
        return GrWeights(g("hc_norm.weight"), g("input_mix_weight_down.weight"), g("input_mix_weight_up.weight"),
                         g("block_inject_weight.weight") if inject else None)  # fmt: skip


def gr_reference(r: torch.Tensor, w: GrWeights, eps: float = EPS):
    """fp32 torch (reference/model.py gated_residual) -> n, m, x, c"""
    rr = r.float().reshape(r.shape[0], HC, H)
    n = (rr * torch.rsqrt(rr.pow(2).mean(-1, keepdim=True) + eps)).reshape(r.shape[0], -1) * (1 + w.hc_norm)
    m = torch.sigmoid(torch.nn.functional.silu(n @ w.down.T / HC) @ w.up.T)
    x = (m.reshape(-1, HC, H) * n.reshape(-1, HC, H)).mean(1)
    c = 2 * torch.sigmoid(n @ w.inject.T / HC) if w.inject is not None else None
    return n, m, x, c


def _up_perm(NG: int, T: int, branches=range(HC)) -> torch.Tensor:
    """W_up output column order (core-major): new tile s 4T + b T + t <- original tile b 64 + s T + t (branches: the
    chip's, branch-sharded: [c] -> tile s T + t <- c 64 + s T + t)"""
    idx = []
    for s in range(NG):
        for b in branches:
            for t in range(T):
                o = b * 64 + s * T + t
                idx += list(range(o * 32, o * 32 + 32))
    return torch.tensor(idx)


class _GrFeed(Stage):
    """an x epoch whose data the glue cores multicast themselves (gr.hpp mcast_land / epoch_set): the epoch and landing
    bookkeeping of matvec.XFeed without a producer core"""

    kind = "x"

    def __init__(self, name, k: int):
        self.name, self.k = name, k

    def setup(self, b):
        st = b.state.setdefault("x", dict(epoch=0, width=0, users={}))
        st["epoch"] += 1
        self.epoch = st["epoch"]
        st["users"][self.epoch] = []
        self.sem_id = b.sem("x_epoch", b.rect_cores)
        st["width"] = max(st["width"], self.k)
        b.cb_tensor("x_land", b.rect_cores, "bf16", tile_rows=b.tr)
        _hook(b, _alloc_x_landing)


# ---------------------------------------------------------------------------------------------- glue stage (gr role)
class _Glue(Stage):
    headers = ("stages/gr_sfpu.hpp", "stages/gr.hpp")  # inlined in this order (gr.hpp's TRISC code uses gr_sfpu)

    def __init__(self, rd: "GrRead", kind: str):
        self.rd, self.kind = rd, kind
        self.name = f"gr_{kind}_{rd.name}"

    def calls(self, b):
        rd, st = self.rd, self.rd.stream
        lay = st.lay
        lx, ly = b.noc_xy(st.cores[0])
        nocs = [v for c in st.cores for v in b.noc_xy(c)]
        rank = {c: i for i, c in enumerate(st.cores)}

        def rt(chip, core):
            s = rank[tuple(core)]
            px = b.noc_xy(core)[0]
            rects = []
            for x0, y0, x1, y1 in b.readers.rects:
                a, c = b.noc_xy((x0, y0)), b.noc_xy((x1, y1))
                n = (x1 - x0 + 1) * (y1 - y0 + 1)
                rects += [a[0], a[1], c[0], c[1], n, int(a[0] <= px)]  # 1: NCRISC / NOC 1 (west), 0: BRISC (east)
            return [s, int(s < 8), lx, ly] + rects

        def rt_n(chip, core):  # gr_norm_nc: + the glue NoC map (the partials all-gather)
            return rt(chip, core) + nocs

        def rt2(chip, core):  # the calls that only read args 0, 1 (TRISC, the BRISC landing copies)
            s = rank[tuple(core)]
            return [s, int(s < 8)]

        cb = rd.cbs
        land = b.state["x"]["land"].buffer_address()
        common = dict(NG=lay.NG, T=lay.T, RB=lay.RB, TRB=b.tr, B=b.batch, NQ=lay.NQ, HV=lay.HV,
                      NRECT=len(b.readers.rects), NRN=rd.nrn, TGT_F_STEP=lay.NG, GFREE_SEM=rd.gfree_sem,
                      TGT_GFREE=rd.tgt_gfree, LDONE_SEM=rd.ldone_sem, TGT_LDONE=rd.tgt_ldone,
                      X_LAND=land, X_SEM=b.sem("x_epoch", b.rect_cores), DBG=int(rd.dbg is not None),
                      CB_DBG=cb.get("DBG", 0), CB_G=cb["G"], XL=int(rd.xl), XL_G=rd.dg, XL_NRECT=0, D_G=rd.dg,
                      D_NT=rd.d_nt, NBR=lay.nbr, SH=int(rd.sh), NOFF=int(rd.noff),
                      XDIRECT=int(os.environ.get("QMK_GR_XDIRECT", "0") == "1" and not rd.sh),
                      XCHG_MC=int(os.environ.get("QMK_GR_XCHG_MC", "0") == "1"), GL_NRECT=0,
                      ABL=int(os.environ.get("QMK_GR_ABL", "0")))  # fmt: skip
        if common["XCHG_MC"]:  # experiment: the glue cores' rectangles (gr.hpp xchg_mc_each)
            glr = rects_of(st.cores)
            assert len(glr) <= 8, glr
            common["GL_NRECT"] = len(glr)
            for i, (x0, y0, x1, y1) in enumerate(glr):
                ga, gz = b.noc_xy((x0, y0)), b.noc_xy((x1, y1))
                common[f"GLR{i}"] = ga[0] | ga[1] << 8 | gz[0] << 16 | gz[1] << 24
                common[f"GLN{i}"] = (x1 - x0 + 1) * (y1 - y0 + 1)
        if rd.sh:  # the all-reduce producers (gr.hpp lane_addr / LanePos)
            (lx0, ly0), (lx1, ly1) = b.noc_xy(rd.ar1.lanes[0]), b.noc_xy(rd.ar1.lanes[-1])
            common.update(LX0=lx0, LY0=ly0, LX1=lx1, LY1=ly1)
        if self.kind == "norm":
            f = rd.feeds["n"]
            wk, wt = rd.wait if rd.wait is not None else (None, 0)
            wt = wt() if callable(wt) else wt
            c = dict(common, WAIT_ON=int(wk is not None), WAIT_SEM=rd.wait_sem, WAIT_TGT=wt, CB_GT=cb["GT"])
            c = dict(c, CB_R=cb["R"], CB_W=cb["W"], CB_MM=cb["MM"], CB_PT=cb["PT"], CB_INB=cb["INB"],
                     CB_SB=cb["SB"], CB_NF=cb["NF"], CB_NB=cb["NB"], NI=rd.ni, FIRST=int(rd.first), W_ADDR=rd.wtile.buffer_address(), NWP=rd.nwp,
                     INV_H=f32_bits(1.0 / H), EPS_BITS=f32_bits(EPS), SEM_P=rd.sem_p, TGT_P=rd.tgt_p,
                     SEM_F=f["sem"], TGT_F=f["tgt"], VAL_SEM=f["val"], EPOCH=f["feed"].epoch,
                     HW_A=cb["R"], HW_B=cb["R"], HW_OUT=cb["PT"])  # fmt: skip
            c.update(FEED_KIND=0, VAL_SEM_BR=f["val_br"])
            if rd.xl:  # the K groups' reader rectangles (gr.hpp xl_each)
                rects = []
                for g, _, _, rs in rd.mv_down.x_ranges(b):
                    for x0, y0, x1, y1 in rs:
                        a, z = b.noc_xy((x0, y0)), b.noc_xy((x1, y1))
                        n = (x1 - x0 + 1) * (y1 - y0 + 1)
                        rects.append((a[0] | a[1] << 8 | z[0] << 16 | z[1] << 24, n | g << 16 | int(a[0] <= lx) << 24))
                assert len(rects) <= 16, rects
                c["XL_NRECT"] = len(rects)
                for i, (pw, qw) in enumerate(rects):
                    c[f"XLR{i}"], c[f"XLN{i}"] = pw, qw
            return [Call("gr", "nc", "gr_norm_nc", c, rt=rt_n), Call("gr", "br", "gr_feed_br", c, rt=rt),
                    Call("gr", "tr", "gr_norm_tr", c, rt=rt2)]  # fmt: skip
        if self.kind == "mid":
            f = rd.feeds["h"]
            c = dict(common, CB_DIN=cb["DIN"], CB_C=cb["C"], CB_HB=cb["HB"], CB_MM=cb["MM"], CB_SB=cb["SB"], ND=rd.nd, NH=rd.nh,
                     INJECT=int(rd.inject), SEM_D=rd.sem_d, TGT_D=rd.tgt_d, D_LAND=rd.dland.buffer_address(),
                     SEM_F=f["sem"], TGT_F=f["tgt"], VAL_SEM=f["val"], VAL_SEM_BR=f["val_br"],
                     EPOCH=f["feed"].epoch, FEED_KIND=1)  # fmt: skip
            if rd.sh:
                c.update(rd.ar1.producer_consts(b, "A1_"), A1_NP=rd.d_nt, TGT_DP=rd.tgt_dp)
            return [Call("gr", "br", "gr_mid_br", c, rt=rt2), Call("gr", "br", "gr_feed_br", c, rt=rt),
                    Call("gr", "nc", "gr_mid_nc", c, rt=rt),
                    Call("gr", "tr", "gr_mid_tr", c, rt=rt2)]  # fmt: skip
        if self.kind == "x":
            f = rd.feeds["x"]
            c = dict(common, CB_UIN=cb["UIN"], CB_NF=cb["NF"], CB_XB=cb["XB"], SEM_U=rd.sem_u, TGT_U=rd.tgt_u,
                     U_LAND=rd.uland.buffer_address(), SEM_F=f["sem"], TGT_F=f["tgt"], VAL_SEM=f["val"],
                     VAL_SEM_BR=f["val_br"], EPOCH=f["feed"].epoch, FEED_KIND=2)  # fmt: skip
            if rd.sh:
                c.update(rd.ar2.producer_consts(b, "A2_"))
                c["TGT_F"] = rd.ar2.out.targets[st.cores[0]]
            return [Call("gr", "br", "gr_x_br", c, rt=rt2), Call("gr", "br", "gr_feed_br", c, rt=rt),
                    Call("gr", "nc", "gr_x_nc", c, rt=rt),
                    Call("gr", "tr", "gr_x_tr", c, rt=rt2)]  # fmt: skip
        wr = self.rd.write
        if callable(wr["tgt"]):
            wr["tgt"] = wr["tgt"]()
        c = dict(common, CB_R=cb["R"], CB_YIN=cb["YIN"], CB_C=cb["C"], CB_MM=cb["MM"], Y_MODE=wr["mode"],
                 Y_ADDR=wr["addr"], SEM_Y=wr["sem"], TGT_Y=wr["tgt"])  # fmt: skip
        return [Call("gr", "br", "gr_write_br", c, rt=rt2), Call("gr", "tr", "gr_write_tr", c, rt=rt2)]

    def tensors(self):
        rd = self.rd
        if self.kind == "norm":
            return [rd.stream.r, rd.stream.mm, rd.wtile] + ([rd.dbg] if rd.dbg is not None else [])
        if self.kind == "write" and getattr(rd, "y", None) is not None:
            return [rd.y]
        return []


class GrRead:
    """handle of one GR read in a program (built by add_gr_read)"""


def y_packed(y: torch.Tensor) -> torch.Tensor:
    """y [B, 2048] -> the all-reduce's packed layout (B <= 16: tile n at n 64 B: B face-0 rows (cols 0-15) then B
    face-1 rows (cols 16-31), bf16) as int32 words [1, 64 * 16 B]"""
    B = y.shape[0]
    if B > 16:  # the whole [32, 32] bf16 tile (faces 0-3), as the all-reduce delivers it for B > 16
        yp = torch.zeros(32, 2048, dtype=torch.bfloat16)
        yp[:B] = y.to(torch.bfloat16)
        v = yp.reshape(2, 16, 64, 2, 16).permute(2, 0, 3, 1, 4).contiguous()  # tile, row half, col half, row, col
        return v.reshape(-1).view(torch.int32).reshape(1, -1)
    v = y.to(torch.bfloat16).reshape(B, 64, 2, 16).permute(1, 2, 0, 3).contiguous()  # tile, face, row, col
    return v.reshape(-1).view(torch.int32).reshape(1, -1)


def w_dram(mesh, w: GrWeights, rbw: int, sharded: bool):
    """(1 + hc_norm) in DRAM, batch-independent (cached on w: one copy per (rbw, sharded) serves every batch bucket):
    interleaved pages of one chunk each (page j = column tile j of the chip's branches: [rbw, 32] fp32, every row the
    same 32 values, face 0 rows then face 1 rows; rbw = min(RB, 4), gr2_apply). Sharded: chip c holds branch c."""
    cache = w.__dict__.setdefault("_w_dram", {})
    key = (id(mesh), rbw, sharded)
    if key not in cache:
        v = (1.0 + w.hc_norm.float()).reshape(-1, 2, 16)  # column tile, face, 16 columns
        ch = v[:, :, None, :].expand(-1, 2, rbw, 16).reshape(-1, 32 * rbw)  # [8192 / 32 chunks, 32 rbw]
        kw = dict(dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                  memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
        if sharded:
            cache[key] = ttnn.from_torch(ch.reshape(HC, 64, 32 * rbw), mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
                                         **kw)  # fmt: skip
        else:
            cache[key] = ttnn.from_torch(ch, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh), **kw)
    return cache[key]


def add_gr_read(b, name: str, stream: GrStream, w: GrWeights, *, wdtype: str = "bf16", fidelity: str = "hifi4",
                debug: bool = False, wait=None) -> GrRead:  # fmt: skip
    """Adds norm glue (+ n feed) -> Matvec(W_down | W_inj) -> mid glue (+ h feed) -> Matvec(W_up) -> x glue (+ x feed)
    to builder b. Returns the handle: .xfeed (x [B, 2048] for the block), used by add_gr_write.
    wait=(sem_key, target): the norm starts once semaphore sem_key (on every glue core) reaches target (int, or a
    callable resolved at build): e.g. a stage in the same program that updates r before this read (PLE)."""
    rd = GrRead()
    rd.wait = wait
    rd.name, rd.stream = name, stream
    lay = stream.lay
    rd.inject = w.inject is not None
    tr = b.tr
    assert tr >= lay.RB, f"builder tile rows {tr} < glue rows {lay.RB}"
    cores = stream.cores
    if "gr" not in b.roles:
        b.role("gr", cores)
        b.state.setdefault("dst_full_sync", set()).add("gr")
    rd.wait_sem = b.sem(wait[0], cores) if wait is not None else 0
    rd.first = not b.state.get("gr_norm_seen", False)
    b.state["gr_norm_seen"] = True
    RB, NQ, NG, HV = lay.RB, lay.NQ, lay.NG, lay.HV
    assert HV == 1 or tr == 32, "two glue halves need 32-row landing tiles"
    rd.ni = max(1, NG * 256 // 4096)
    rd.sh = stream.sharded
    NBR = lay.nbr
    # sharded: x arrives as whole landing tiles from the all-reduce, whose rows >= RB would be uninitialised lane L1
    # (possible NaN / Inf in inactive rows): tiny tiles only (tile rows == glue rows x halves)
    assert not rd.sh or tr == lay.RB * lay.HV, f"branch-sharded GR needs tiny tiles (tile rows {tr}, glue {lay.RB})"
    # x_local W_down (matvec kgroups = 4, x_local): every reader computes one K group (2048 columns of n) and finds it
    # at x landing tile 0 -> x_land 2048 wide instead of 8192 (TR 32: 128 KB, not 512); the 4 partials are summed in
    # gr_mid. Default: gr_x_local (HV 2, RB >= 8); QMK_GR_XL = 0 / 1 overrides (RB 1: tiny tiles only)
    rd.xl = gr_x_local(lay) and (not rd.sh or os.environ.get("QMK_GR_XL") == "1")  # the weight cache's key too
    assert not (rd.xl and rd.sh), "x_local is for the replicated GR (sharded: W_down has K 2048)"
    # RB 1: gr2_gsum / gr2_gsum_s fold the lane groups (gr_sfpu gr_gsum_rb1); tiny tiles (TR 1) only
    assert not rd.xl or RB >= 2 or tr == 1, "GR x_local at RB 1 needs tiny tiles (TR 1)"
    rd.dg = 4 if rd.xl else 1
    # QMK_GR_NOFF=1 / 2 (off by default): the norm off the critical path. The n feed is r (1 + w) without the norm scale S
    # (sent before the cross-core r^2 reduction); gr_mid scales the 4 x_local K-group partials (group g = branch g) by
    # S_g per batch row (gr_sfpu gr2_gsum_s). Needs x_local (RB >= 2), one glue half and one n-feed round.
    # 1: every read but the program's first (whose W_down waits on the readers' cold weight stream at program start:
    # B 2 -0.4 us, B 8 +8 us from a reader whose weight reads end later); 2: every read
    noff = os.environ.get("QMK_GR_NOFF", "0")
    rd.noff = noff == "2" or (noff == "1" and not rd.first)
    if rd.noff:
        assert (
            rd.xl and HV == 1 and not rd.sh
        ), "QMK_GR_NOFF needs x_local W_down (QMK_GR_XL=1 or QMK_GR_XL_RB) and HV 1"
    rd.nd = -(-(12 if rd.xl else 9) * 32 * RB // 1024)  # d: 9 chunks (x_local: h partials at 0..3, inj at 8..11)
    rd.nh = 1  # h: one chunk per core s < 8
    f = "fp32"

    def cb(key, dtype, pages, fp32_dest=False):
        return b.cb(("gr", key), cores, dtype, pages, tile_rows=32, fp32_dest=fp32_dest)

    # the leader's gather buffer (same address on every glue core): 256 bf16 landing tiles, or a quarter (one branch per
    # round of the n feed) when B > 16 (512 KB at TR 32 does not fit next to x_land)
    rd.nrn = int(os.environ.get("QMK_GR_NRN", 1 if HV == 1 or rd.sh else 4))  # env: test the rounds at B <= 16
    assert not rd.noff or rd.nrn == 1, "QMK_GR_NOFF: one n-feed round"
    gbytes = 64 * NBR // rd.nrn * 32 * tr * 2
    # per half: PT, SB, NB, DIN, HB, UIN, XB, YIN cycle once per half; INB, NF, C hold both halves
    cbs = dict(PT=cb("PT", f, 1), INB=cb("INB", f, HV * rd.ni, True), SB=cb("SB", f, 1, True),
               NF=cb("NF", f, HV * NQ, True), NB=cb("NB", "bf16", HV * NQ), DIN=cb("DIN", f, rd.nd, True),
               C=cb("C", f, HV, True),
               HB=cb("HB", "bf16", rd.nh), UIN=cb("UIN", f, NQ, True), XB=cb("XB", "bf16", 1),
               YIN=cb("YIN", "bf16", 1),
               # G: used on the leader only (the other glue cores gather into the leader's); b.state["gr_g_alias"]: an
               # alias key a preceding stage on the glue cores (PLE) shares it with (its use must end before the first
               # n gather into the leader, i.e. before the leader's norm partials)
               G=b.cb(("gr", "G"), cores, "u32", 1, page_bytes=gbytes, alias=b.state.get("gr_g_alias")),
               GT=b.cb(("gr", "GT"), cores, "u32", 1, page_bytes=64))  # fmt: skip
    cbs["R"] = b.cb_tensor(("gr", "R"), cores, f, tile_rows=32, fp32_dest=True)
    b.bind_cb(("gr", "R"), stream.r)
    cbs["MM"] = b.cb_tensor(("gr", "MM"), cores, f, tile_rows=32, fp32_dest=True)
    b.bind_cb(("gr", "MM"), stream.mm)
    # (1 + w): DRAM (interleaved [32, 32] fp32 pages, core s: pages s HV NQ ..), read by gr_norm_nc into the static CB
    # W (one region shared by every GR read of the program; no persistent L1 per read)
    rd.wtile = w_dram(b.mesh, w, min(RB, 4), rd.sh)
    rbw = min(RB, 4)
    rd.nwp = -(-NBR * lay.T * 32 * rbw * 4 // 4096)  # CB_W pages (the core's chunks of rbw rows)
    cbs["W"] = cb("W", f, rd.nwp, True)
    rd.dbg = None
    if debug:  # dump (gr.hpp GR_DBG): partials (packed), S (rsqrt), n page 0
        rd.dbg = _sharded(b.mesh, cores, torch.zeros(NG * 8 * 32, 32), ttnn.float32)
        cbs["DBG"] = b.cb_tensor(("gr", "DBG"), cores, f, tile_rows=32)
        b.bind_cb(("gr", "DBG"), rd.dbg)
    rd.cbs = cbs
    # semaphores
    rd.sem_p = b.sem("gr_p", cores)
    rd.tgt_p = b.sem_add("gr_p", cores[0], HV * NG)  # per half NG incs (the kernel waits for all HV NG)
    for c in cores[1:]:
        b.sem_add("gr_p", c, HV * NG)
    leader = cores[0]

    def feed(key, k, senders):
        fd = b.add(_GrFeed(f"{name}_{key}", k))
        sk = ("gr_f",)
        sem = b.sem(sk, cores)
        tgt = b.sem_add(sk, leader, senders)  # gather: one inc per sending glue core
        return dict(feed=fd, sem=sem, tgt=tgt, val=b.sem(("gr_val",), [leader]), val_br=b.sem(("gr_val_br",), [leader]))

    rd.feeds = {}
    # landing buffers of the matvec outputs ([TRB, 32] fp32 tiles)
    # one pair per program, shared by its GR reads (they run in sequence: a read's W_down lands after the previous
    # read's gr_mid / gr_x consumed theirs, its n feed waits for the previous write)
    lands = b.state.setdefault("gr_lands", {})
    # sharded: the fp32 all-reduce's tiles, 9 padded to the lanes x segments of the program's schedule (every
    # all-reduce of a program uses one schedule: far_mk sets the fabric routes up once per launch)
    rd.ar_sched = "rs" if b.batch >= 8 else "mcast"
    dtiles = (16 if rd.ar_sched == "rs" else 10) if rd.sh else rd.dg * 9
    # QMK_GR_MIDRD=1 (off by default): "mid on the W_up readers": the W_down partials of the h chunks (tiles 0..7 of
    # every K group) also land on every reader (the d landing then spans the glue cores and the readers: one address),
    # and W_up forms its x = silu(sum_g d_g / 4) there (Matvec x_pre), so W_up no longer waits on gr_mid + the h feed.
    # The glue still computes and feeds h until its GLUE_H = 0 branch exists (the h epoch then has no matvec user)
    rd.midrd = os.environ.get("QMK_GR_MIDRD", "0") == "1"
    if rd.midrd:
        assert not rd.sh, "QMK_GR_MIDRD: replicated GR only"
        assert tr <= 8, f"QMK_GR_MIDRD: d landing on every reader ({dtiles} fp32 tiles of {tr} rows)"
    dcores = list(cores) + ([tuple(c) for c in b.readers.cores] if rd.midrd else [])
    dkey, ukey = ("d", tuple(dcores), dtiles, tr), ("u", tuple(cores), lay.NT, tr)
    if dkey not in lands:
        lands[dkey] = b.l1_sharded(dcores, [tr, dtiles * 32], "fp32", tile_rows=tr)
    if ukey not in lands:
        lands[ukey] = b.l1_sharded(cores, [tr, lay.NT * 32], "fp32", tile_rows=tr)
    rd.dland, rd.uland = lands[dkey], lands[ukey]
    b.add(_Glue(rd, "norm"))
    rd.feeds["n"] = feed("n", NBR * H // rd.dg, NG * rd.nrn)
    # n feed rounds: GFREE (every glue core, from the leader's NCRISC) and LDONE (leader, from its BRISC) per round but
    # the last
    rd.gfree_sem, rd.ldone_sem = b.sem(("gr_gfree",), cores), b.sem(("gr_ldone",), cores)
    rd.tgt_gfree = 0
    for c in cores:
        rd.tgt_gfree = b.sem_add(("gr_gfree",), c, rd.nrn - 1)
    rd.tgt_ldone = b.sem_add(("gr_ldone",), leader, rd.nrn - 1)
    wd = w.down.float().T
    if rd.inject:
        wd = torch.cat([wd, w.inject.float().T], 1)  # [8192, 260]
    od = OutL1(list(dcores), rd.dland, f"gr_d_{name}")
    nd = wd.shape[1] // 32 + (wd.shape[1] % 32 > 0)  # 9 (8 h chunks + inj) or 8
    # compact OutL1 destinations (n0, n1, absolute): core s < 8: tiles s .. nd-1 (its h chunk s .. the inj tile,
    # contiguous); the others: the last tile (inj; unused without inj); tile n always lands at dland + n tb
    od.dests = [(s, nd, True) for s in range(8)] + [(nd - 1, nd, True)] * (NG - 8)
    if rd.midrd:  # every reader: the h chunks' tiles 0..7 (of every K group)
        od.dests += [(0, 8, True)] * (len(dcores) - NG)
    if rd.xl:  # group g's partial of tile n at dland tile g nd + n
        od.dests = [(a, z, True, rd.dg) for a, z, _ in od.dests]  # grouped: tiles [g nd + a, g nd + z) of every g
    rd.d_nt = nd
    kw = dict(kgroups=rd.dg, x_local=True) if rd.xl else {}
    if rd.sh:  # chip c: the K rows of branch c -> a partial d_c, summed by an fp32 all-reduce (AR1)
        wd = [wd[c * H : (c + 1) * H] for c in range(HC)]
    rd.mv_down = b.add(Matvec(f"{name}_down", wd, rd.feeds["n"]["feed"], wdtype=wdtype, out_dtype="fp32", out=od,
                              fidelity=fidelity, **kw))  # fmt: skip
    rd.sem_d, rd.tgt_d = b.sem(od.sem_key, cores), od.targets[cores[0]]
    if rd.sh:
        # AR1: glue core s < nd sends landing tile s (its partial) to the lanes; the sum lands back at dland on every
        # glue core (+L on the same semaphore: gr_mid waits the all-reduce's target, the producers the matvec's)
        npad = dtiles
        # result: one multicast per rectangle of the glue cores (rects_of: exactly them), then +1 per core (a unicast
        # copy per core moved NG x the result per lane: 30 us at B 32)
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import rects_of

        a1 = ArOut(list(cores), 0, sem_key=od.sem_key, nodata=True, rects=rects_of(cores), rect_addr=rd.dland)
        rd.ar1 = b.add(FabricAllReduceStage(f"{name}_ar1", a1,
                                            sched=rd.ar_sched, producers=cores[:nd], dtype="fp32", ntiles=npad,
                                            rows=tr))  # fmt: skip
        rd.tgt_dp, rd.tgt_d = rd.tgt_d, rd.ar1.out.targets[cores[0]]
    rd.feeds["h"] = feed("h", 256, 8)
    b.add(_Glue(rd, "mid"))
    ou = OutL1(list(cores), rd.uland, f"gr_u_{name}")
    if rd.sh:  # chip c: branch c's 2048 output columns
        wu = [w.up.float().T[:, _up_perm(NG, lay.T, [c])] for c in range(HC)]
    else:
        wu = w.up.float().T[:, _up_perm(NG, lay.T)]  # [256, 8192] core-major: core s takes tiles s NT .. s NT + NT - 1
    NT = lay.NT
    ou.dests = [(s * NT, s * NT + NT, False) for s in range(NG)]  # core s: its NT tiles at uland
    xpre = dict(land=rd.dland, out=od, dg=rd.dg, nd=nd) if rd.midrd else None
    rd.mv_up = b.add(Matvec(f"{name}_up", wu, rd.feeds["h"]["feed"], wdtype=wdtype, out_dtype="fp32", out=ou,
                            fidelity=fidelity, x_pre=xpre))  # fmt: skip
    rd.sem_u, rd.tgt_u = b.sem(ou.sem_key, cores), ou.targets[cores[0]]
    rd.feeds["x"] = feed("x", H, 0 if rd.sh else NG)
    if rd.sh:
        # AR2: x = sum_c x_c (bf16 [B, 2048]); the glue cores write x_c to the lanes, the lanes multicast x straight
        # into the readers' x landing and inc the leader's feed semaphore; the leader then sets the epoch
        st_x = b.state["x"]
        rd.ar2 = b.add(FabricAllReduceStage(
            f"{name}_ar2", ArOut([leader], 0, sem_key=("gr_f",), nodata=True, rects=list(b.readers.rects),
                                 rect_addr=lambda: st_x["land"]), producers=cores, rows=tr))  # fmt: skip
    b.add(_Glue(rd, "x"))
    rd.xfeed = rd.feeds["x"]["feed"]
    return rd


def add_gr_write(b, rd: GrRead, *, y=None, ar_out=None):
    """r_b += c_b * y. y: an L1 tensor on the glue cores holding y in the all-reduce's packed layout (y_packed; a stub
    / test input, no wait), or ar_out: the all-reduce's ArOut whose cores are the glue cores (packed result at
    ar_out.addr, semaphore ar_out.sem_key)."""
    assert rd.inject, "the final mixer has no write"
    if y is not None:
        rd.write = dict(mode=0, addr=y.buffer_address(), sem=0, tgt=0)
        rd.y = y
    else:
        addr = ar_out.addr.buffer_address() if hasattr(ar_out.addr, "buffer_address") else int(ar_out.addr)
        sem = b.sem(ar_out.sem_key, rd.stream.cores)
        rd.write = dict(mode=1, addr=addr, sem=sem, tgt=lambda: ar_out.targets[rd.stream.cores[0]])
    g = _Glue(rd, "write")
    b.add(g)
    return g
