# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Gated-residual (GR) stages of the fused decode layer (doc/MK_DESIGN.md; kernels/stages/gr.hpp).

The residual stream r [B, 8192] fp32 is replicated on every chip and lives in L1 on NG = 16 glue cores (GrStream):
core s holds, of each branch b (2048-column group), column tiles s T .. s T + T - 1 (T = 4), as [32, 32] fp32 tiles.
Every chip holds the full GR weights (replicated; bf16 by default, bf8 selectable).

    stream = GrStream(mesh, B, cores)                      # persistent r (set / get from the host)
    rd = add_gr_read(b, "attn", stream, w, producer)       # -> rd.xfeed: the x [B, 2048] XFeed of the block
    ... block stages consuming rd.xfeed ...
    add_gr_write(b, rd, y=...)                             # r_b += c_b * y

GR read (Qwen4MoeTextGatedResidual): n = group-RMSNorm(r) (weight 1 + w, eps 1e-6) -> W_down | W_inj (readers) ->
c = 2 sigmoid(inj / 4); h = silu(down / 4) -> W_up (readers) -> m = sigmoid(.) -> x = mean_b(m_b n_b) (bf16).
inject=False (the final mixer): no W_inj, no c.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import Call, Stage
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.matvec import Matvec, OutL1, XFeed

H, HC = 2048, 4
NG, T = 16, 4  # glue cores, column tiles per branch per core
NT = HC * T
EPS = 1e-6


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _sharded(mesh, cores, host: torch.Tensor, dtype):
    """host [n * rows, 32] fp32 -> L1 height-sharded [32, 32]-tile tensor over cores (rows per core), replicated"""
    n = len(cores)
    rows = host.shape[0] // n
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in cores])
    spec = ttnn.ShardSpec(grid, [rows, host.shape[1]], ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    return ttnn.from_torch(host, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=mc,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip


def _to_tiles(r: torch.Tensor) -> torch.Tensor:
    """r [rows <= 32, 8192] -> host [NG * NT * 32, 32] (core s, tile j = b T + t: columns b 2048 + (s T + t) 32 ..)"""
    full = torch.zeros(32, HC * H)
    full[: r.shape[0]] = r.float()
    v = full.reshape(32, HC, NG, T, 32)  # row, b, s, t, col
    return v.permute(2, 1, 3, 0, 4).reshape(NG * NT * 32, 32).contiguous()


def _from_tiles(h: torch.Tensor, rows: int) -> torch.Tensor:
    v = h.reshape(NG, HC, T, 32, 32).permute(3, 1, 0, 2, 4)  # row, b, s, t, col
    return v.reshape(32, HC * H)[:rows]


class GrStream:
    """the persistent residual stream r [B, 8192] fp32 on NG glue cores (role "gr")"""

    def __init__(self, mesh, B: int, cores):
        self.mesh, self.B = mesh, B
        self.cores = [tuple(int(v) for v in c) for c in cores][:NG]
        assert len(self.cores) == NG, f"GR needs {NG} glue cores"
        self.r = _sharded(mesh, self.cores, torch.zeros(NG * NT * 32, 32), ttnn.float32)
        mm = torch.zeros(2, 32, 32)  # lane masks (gr_sfpu.hpp gr_col_bcast): 1 where (column % 16) // 2 == j
        for j in range(2):
            for col in range(32):
                if (col % 16) // 2 == j:
                    mm[j, :, col] = 1.0
        self.mm = _sharded(mesh, self.cores, mm.reshape(1, 2 * 32, 32).expand(NG, -1, -1).reshape(-1, 32).contiguous(),
                           ttnn.float32)  # fmt: skip

    def set(self, r: torch.Tensor):
        """r [B, 8192] (same on every chip)"""
        h = ttnn.from_torch(_to_tiles(r), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))  # fmt: skip
        ttnn.copy_host_to_device_tensor(h, self.r)

    def get(self, chip: int = 0) -> torch.Tensor:
        return _from_tiles(ttnn.to_torch(ttnn.get_device_tensors(self.r)[chip]).float(), self.B)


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


def _up_perm() -> torch.Tensor:
    """W_up output column order (core-major): new tile s NT + b T + t <- original tile b 64 + s T + t"""
    idx = []
    for s in range(NG):
        for b in range(HC):
            for t in range(T):
                o = b * 64 + s * T + t
                idx += list(range(o * 32, o * 32 + 32))
    return torch.tensor(idx)


class _SplitOutMatvec(Matvec):
    """a Matvec whose OutL1 destinations each take their own tile range (kernels/stages/matvec.hpp supports per-
    destination (n0, n1); OutL1 gives one range to all): dest d gets tiles [ranges[d][0], ranges[d][1]) at its addr"""

    def __init__(self, *a, ranges=None, **kw):
        super().__init__(*a, **kw)
        self.dest_ranges = ranges

    def calls(self, b):
        cl = super().calls(b)
        nd = len(self.out.cores)
        for c in cl:
            if c.risc == "nc":
                inner = c.rt

                def rt(chip, core, inner=inner):
                    v = list(inner(chip, core))
                    base = len(v) - 5 * nd
                    for d, (n0, n1) in enumerate(self.dest_ranges):
                        v[base + 5 * d + 3], v[base + 5 * d + 4] = n0, n1
                    return v

                c.rt = rt
        return cl


# ---------------------------------------------------------------------------------------------- glue stage (gr role)
class _Glue(Stage):
    headers = ("stages/gr.hpp",)

    def __init__(self, rd: "GrRead", kind: str):
        self.rd, self.kind = rd, kind
        self.name = f"gr_{kind}_{rd.name}"

    def calls(self, b):
        rd, st = self.rd, self.rd.stream
        px, py = b.noc_xy(rd.producer)
        hx, hy = b.noc_xy(st.cores[0])
        nocs = [v for c in st.cores for v in b.noc_xy(c)]
        rank = {c: i for i, c in enumerate(st.cores)}

        def rt(chip, core):
            s = rank[tuple(core)]
            return [s, int(s == 0), px, py, hx, hy] + nocs

        cb = rd.cbs
        common = dict(NG=NG, T=T, TR=b.tr, B=b.batch)
        if self.kind == "norm":
            c = dict(common, CB_R=cb["R"], CB_W=cb["W"], CB_MM=cb["MM"], CB_PT=cb["PT"], CB_INB=cb["INB"],
                     CB_RSB=cb["RSB"], CB_NF=cb["NF"], CB_NB=cb["NB"],
                     FIRST=int(rd.first), INV_H=f32_bits(1.0 / H), EPS_BITS=f32_bits(EPS), SEM_P=rd.sem_p, TGT_P=rd.tgt_p,
                     SEM_N=rd.sem_n, N_ADDR=rd.nbuf.buffer_address(), HW_A=cb["R"], HW_B=cb["R"],
                     HW_OUT=cb["PT"], DBG=int(rd.dbg is not None), CB_DBG=cb.get("DBG", 0))  # fmt: skip
            return [Call("gr", "nc", "gr_norm_nc", c, rt=rt), Call("gr", "tr", "gr_norm_tr", c, rt=rt)]
        if self.kind == "mid":
            c = dict(common, CB_DIN=cb["DIN"], CB_C=cb["C"], CB_HB=cb["HB"], CB_MM=cb["MM"],
                     ND=9 if rd.inject else 8, INJECT=int(rd.inject), SEM_D=rd.sem_d, TGT_D=rd.tgt_d,
                     D_ADDR=rd.dbuf.buffer_address(), SEM_H=rd.sem_h, H_ADDR=rd.hbuf.buffer_address())  # fmt: skip
            return [Call("gr", "br", "gr_mid_br", c, rt=rt), Call("gr", "nc", "gr_mid_nc", c, rt=rt),
                    Call("gr", "tr", "gr_mid_tr", c, rt=rt)]  # fmt: skip
        if self.kind == "x":
            c = dict(common, CB_UIN=cb["UIN"], CB_NF=cb["NF"], CB_XB=cb["XB"], U_FP32=int(rd.u_fp32),
                     SEM_U=rd.sem_u, TGT_U=rd.tgt_u, U_ADDR=rd.ubuf.buffer_address(), SEM_X=rd.sem_x,
                     X_ADDR=rd.xbuf.buffer_address())  # fmt: skip
            return [Call("gr", "br", "gr_x_br", c, rt=rt), Call("gr", "nc", "gr_x_nc", c, rt=rt),
                    Call("gr", "tr", "gr_x_tr", c, rt=rt)]  # fmt: skip
        wr = self.rd.write
        if callable(wr["tgt"]):
            wr["tgt"] = wr["tgt"]()
        c = dict(common, CB_R=cb["R"], CB_YIN=cb["YIN"], CB_C=cb["C"], Y_MODE=wr["mode"], Y_DRAM=wr["dram"],
                 Y_ADDR=wr["addr"], SEM_Y=wr["sem"], TGT_Y=wr["tgt"])  # fmt: skip
        return [Call("gr", "br", "gr_write_br", c, rt=rt), Call("gr", "tr", "gr_write_tr", c, rt=rt)]

    def tensors(self):
        rd = self.rd
        if self.kind == "norm":
            return [rd.stream.r, rd.stream.mm, rd.wtile] + ([rd.dbg] if rd.dbg is not None else [])
        if self.kind == "write" and getattr(rd, "y", None) is not None:
            return [rd.y]
        return []


class GrRead:
    """handle of one GR read in a program (built by add_gr_read)"""


def add_gr_read(b, name: str, stream: GrStream, w: GrWeights, producer, *, wdtype: str = "bf16",
                fidelity: str = "hifi4", u_fp32: bool | None = None, debug: bool = False) -> GrRead:  # fmt: skip
    """Adds norm glue -> XFeed(n) -> Matvec(W_down | W_inj) -> mid glue -> XFeed(h) -> Matvec(W_up) -> x glue ->
    XFeed(x) to builder b. Returns the handle: .xfeed (x [B, 2048] for the block), used by add_gr_write."""
    rd = GrRead()
    rd.name, rd.stream, rd.producer = name, stream, tuple(producer)
    rd.inject = w.inject is not None
    tr = b.tr
    cores = stream.cores
    if "gr" not in b.roles:
        b.role("gr", cores)
        b.state.setdefault("dst_full_sync", set()).add("gr")
    rd.first = not b.state.get("gr_norm_seen", False)
    b.state["gr_norm_seen"] = True
    rd.u_fp32 = True if u_fp32 is None else u_fp32
    # CBs (all [32, 32] tiles)
    f = "fp32"

    def cb(key, dtype, pages, fp32_dest=False):
        return b.cb(("gr", key), cores, dtype, pages, tile_rows=32, fp32_dest=fp32_dest)

    cbs = dict(PT=cb("PT", f, 1), INB=cb("INB", f, NG, True), RSB=cb("RSB", f, 4, True), NF=cb("NF", f, NT, True),
               NB=cb("NB", "bf16", NT), DIN=cb("DIN", f, 9, True), C=cb("C", f, 4, True), HB=cb("HB", "bf16", 8),
               UIN=b.cb(("gr", "UIN", rd.u_fp32), cores, f if rd.u_fp32 else "bf16", NT, tile_rows=32,
                        fp32_dest=rd.u_fp32),
               XB=cb("XB", "bf16", T), YIN=cb("YIN", "bf16", T))  # fmt: skip
    cbs["R"] = b.cb_tensor(("gr", "R"), cores, f, tile_rows=32, fp32_dest=True)
    b.bind_cb(("gr", "R"), stream.r)
    cbs["MM"] = b.cb_tensor(("gr", "MM"), cores, f, tile_rows=32, fp32_dest=True)
    b.bind_cb(("gr", "MM"), stream.mm)
    wt = (1.0 + w.hc_norm.float()).reshape(1, HC * H).expand(32, -1)
    rd.wtile = _sharded(b.mesh, cores, _to_tiles(wt), ttnn.float32)
    cbs["W"] = b.cb_tensor(("gr", "W", name), cores, f, tile_rows=32, fp32_dest=True)
    b.bind_cb(("gr", "W", name), rd.wtile)
    rd.dbg = None
    if debug:  # dump of the norm's intermediates (gr.hpp GR_DBG): PT, rs (packed), rs branch 0, n[b=0, t=0]
        rd.dbg = _sharded(b.mesh, cores, torch.zeros(NG * 8 * 32, 32), ttnn.float32)
        cbs["DBG"] = b.cb_tensor(("gr", "DBG"), cores, f, tile_rows=32)
        b.bind_cb(("gr", "DBG"), rd.dbg)
    rd.cbs = cbs
    # semaphores
    rd.sem_p = b.sem("gr_p", cores)
    rd.tgt_p = b.sem_add("gr_p", cores[0], NG)
    for c in cores[1:]:
        b.sem_add("gr_p", c, NG)
    # producer buffers and feeds
    P = rd.producer
    rd.nbuf = b.l1_sharded([P], [tr, HC * H], "bf16", tile_rows=tr)
    rd.hbuf = b.l1_sharded([P], [tr, 256], "bf16", tile_rows=tr)
    rd.xbuf = b.l1_sharded([P], [tr, H], "bf16", tile_rows=tr)
    rd.dbuf = b.l1_sharded(cores, [tr, 288], "fp32", tile_rows=tr)
    rd.ubuf = b.l1_sharded(cores, [tr, NT * 32], "fp32" if rd.u_fp32 else "bf16", tile_rows=tr)
    kn, kh, kx = f"gr_n_{name}", f"gr_h_{name}", f"gr_x_{name}"
    rd.sem_n, rd.sem_h, rd.sem_x = b.sem(kn, [P]), b.sem(kh, [P]), b.sem(kx, [P])
    b.add(_Glue(rd, "norm"))
    xn = b.add(XFeed(f"{name}_n", P, HC * H, buf=rd.nbuf, in_key=kn, in_target=b.sem_add(kn, P, NG)))
    wd = w.down.float().T
    if rd.inject:
        wd = torch.cat([wd, w.inject.float().T], 1)  # [8192, 260]
    od = OutL1(list(cores), rd.dbuf, f"gr_d_{name}")
    rd.mv_down = b.add(Matvec(f"{name}_down", wd, xn, wdtype=wdtype, out_dtype="fp32", out=od, fidelity=fidelity))
    rd.sem_d, rd.tgt_d = b.sem(od.sem_key, cores), od.targets[cores[0]]
    b.add(_Glue(rd, "mid"))
    xh = b.add(XFeed(f"{name}_h", P, 256, buf=rd.hbuf, in_key=kh, in_target=b.sem_add(kh, P, 1)))
    ou = OutL1(list(cores), rd.ubuf, f"gr_u_{name}")
    wu = w.up.float().T[:, _up_perm()]  # [256, 8192] core-major columns: core s takes tiles s NT .. s NT + NT - 1
    rd.mv_up = b.add(_SplitOutMatvec(f"{name}_up", wu, xh, wdtype=wdtype, out_dtype="fp32" if rd.u_fp32 else "bf16",
                                     out=ou, fidelity=fidelity, ranges=[(s * NT, s * NT + NT) for s in range(NG)]))  # fmt: skip
    rd.sem_u, rd.tgt_u = b.sem(ou.sem_key, cores), ou.targets[cores[0]]
    b.add(_Glue(rd, "x"))
    rd.xfeed = b.add(XFeed(f"{name}_x", P, H, buf=rd.xbuf, in_key=kx, in_target=b.sem_add(kx, P, NG)))
    return rd


def add_gr_write(b, rd: GrRead, *, y=None, ar_out=None):
    """r_b += c_b * y. y: a [1, 1, TR, 2048] bf16 TILE (tile [TR, 32]) DRAM tensor (stub / test input), or ar_out: the
    all-reduce's ArOut whose cores are the glue cores (packed result at ar_out.addr, semaphore ar_out.sem_key)."""
    assert rd.inject, "the final mixer has no write"
    if y is not None:
        rd.write = dict(mode=0, dram=int(y.memory_config().buffer_type == ttnn.BufferType.DRAM),
                        addr=y.buffer_address(), sem=0, tgt=0)  # fmt: skip
        rd.y = y
    else:
        addr = ar_out.addr.buffer_address() if hasattr(ar_out.addr, "buffer_address") else int(ar_out.addr)
        sem = b.sem(ar_out.sem_key, rd.stream.cores)
        rd.write = dict(mode=1, dram=0, addr=addr, sem=sem, tgt=lambda: ar_out.targets[rd.stream.cores[0]])
    g = _Glue(rd, "write")
    b.add(g)
    return g
