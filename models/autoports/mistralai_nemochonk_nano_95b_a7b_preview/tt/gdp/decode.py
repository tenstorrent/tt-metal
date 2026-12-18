"""GDP mixer decode stage (per chip, TP=4 -> 6 local heads): one core per (user, head) item, one program.

Layouts (README.md has the full interface):
  proj   [1, 1, 32, 4640] bf16 TILE per chip, row = user, "j-major" columns (same layout as prefill):
         q (h, d) 768 | k (j, h, d) 2304 | v (j, h, d) 1152 | z (h, d) 384 | gates 32: col h = decay logit,
         col 8 + 6j + h = beta logit (h, j). (`projection_weight` builds the [3072, 4640] weight.)
  conv   [slots, 3, 4224] bf16 ROW_MAJOR: per slot the raw projection rows x_{t-3}, x_{t-2}, x_{t-1} (conv channels,
         projection column order) = the history layout of ttnn.experimental.kda.qkv_causal_conv1d_silu.
  state  [slots * 6 * 128, 64] fp32 TILE: per (slot, head) S^T [128 k, 64 v] (= ARCH's S[h] transposed).
  slots  [1, 32] uint32 ROW_MAJOR: state slot of each batch row.
  out    [1, 1, 32, 384] bf16 TILE: p of local head h in columns 64h..64h+63, row = user.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F

import ttnn

from .. import ckpt

H_LOCAL, TP, H_ALL = 6, 4, 24
K, V, U = 128, 64, 3
CH = K + U * K + U * V  # 704 conv channels per head
PROJ_W = 4640
QKV_W = H_LOCAL * CH  # 4224 conv channels per chip
Z_COL0, GATE_COL0 = 4224, 4608
STATE_TILES = 8

KDIR = Path(__file__).resolve().parent / "kernels"
REPO = Path(__file__).resolve().parents[5]
_rel = lambda f: str(KDIR / f)  # noqa: E731  (absolute: snapshot jobs run with TT_METAL_HOME = main tree)

BF16, FP32 = ttnn.bfloat16, ttnn.float32
TB = {BF16: 2048, FP32: 4096}
# (ids, dtype, pages); ids sharing an entry share the L1 allocation; must match gdp_cbs.h
CBS = [
    ((0,), BF16, 1), ((1,), BF16, 3), ((2,), BF16, 6), ((3,), FP32, 2), ((4,), BF16, 2), ((5,), BF16, 3),
    ((6, 7), FP32, 8), ((8,), BF16, 14), ((9,), FP32, 4), ((10,), FP32, 1), ((11,), FP32, 1), ((12,), FP32, 2),
    ((13,), FP32, 1), ((14,), FP32, 1), ((15,), FP32, 4), ((16,), FP32, 2), ((17,), FP32, 4), ((18,), FP32, 4),
    ((19,), FP32, 2), ((21,), FP32, 1), ((22,), FP32, 1), ((23,), FP32, 1), ((24,), FP32, 2),
    ((25, 26), FP32, 2), ((27,), FP32, 2), ((28,), FP32, 2), ((29,), BF16, 2), ((30,), FP32, 8),
]
CB_PRJ, PRJ_BYTES = 31, 25 * 2048 + 256 + 4 * 1408
COPY_FP32_CBS = (3, 7, 9, 10, 12, 18, 26, 27)


# ----------------------------------------------------------------------------- host-side constants
def const_tiles_bf16() -> torch.Tensor:
    """[14*32, 32]: J, Gm, Esel0-3, Fsel0-1, EselT0-3, Lneg, I4."""
    t = torch.zeros(14, 32, 32)
    t[0] = 1.0
    for r in range(16):
        for r2 in range(16):
            if r // 4 == r2 // 4:
                t[1, r, r2] = 1.0
    for kt in range(4):
        for j in range(3):
            t[2 + kt, j, 4 + 4 * j + kt] = 1.0
            t[8 + kt, 4 + 4 * j + kt, j] = 1.0
        t[2 + kt, 3, kt] = 1.0
    for vt in range(2):
        for j in range(3):
            t[6 + vt, j, 16 + 2 * j + vt] = 1.0
    for j in range(4):
        for i in range(j):
            t[12, j, i] = -1.0
        t[13, j, j] = 1.0
    return t.reshape(14 * 32, 32)


def const_tiles_fp32() -> torch.Tensor:
    """[4*32, 32]: per-row scale after rsqrt (q: 128^-0.5, k: 1, else 0) and per-row add (v rows: 1) (item-tile rows,
    unused since the norms come from the Gram diagonal); Lneg (the strict lower 4x4 of -1) with row 3 (q) times
    128^-0.5; the K4 scale by column (cols 0..2: 1, col 3 (q): 128^-0.5)."""
    t = torch.zeros(4, 32, 32)
    t[0, 0:4] = K**-0.5
    t[0, 4:16] = 1.0
    t[1, 16:22] = 1.0
    for j in range(4):
        for i in range(j):
            t[2, j, i] = -1.0 * (K**-0.5 if j == 3 else 1.0)
    t[3, :, 0:3] = 1.0
    t[3, :, 3] = K**-0.5
    return t.reshape(128, 32)


def proj_cols_of_head(h: int) -> torch.Tensor:
    """Projection columns (j-major layout) of local head h's 704 conv channels, in item-tile order."""
    q = 128 * h + torch.arange(K)
    k = torch.cat([768 + (6 * j + h) * K + torch.arange(K) for j in range(U)])
    v = torch.cat([3072 + (6 * j + h) * V + torch.arange(V) for j in range(U)])
    return torch.cat([q, k, v])


def local_channels(H: int) -> torch.Tensor:
    """Global qkv conv-channel index (in the [q 3072 | k 9216 | v 4608] concatenation) of head H's 704 local channels."""
    q = H * K + torch.arange(K)
    k = torch.cat([3072 + (H * U + j) * K + torch.arange(K) for j in range(U)])
    v = torch.cat([3072 + 9216 + (H * U + j) * V + torch.arange(V) for j in range(U)])
    return torch.cat([q, k, v])


class GdpWeights:
    """fp32 host copies of one GDP block's weights (ARCH §2 names)."""

    def __init__(self, block: ckpt.Block):
        A = ckpt.sub(block, "mixer") + "attention."
        self.block = block
        self.wqkv = torch.cat([ckpt.linear(A + n) for n in ("wq", "wk", "wv")])  # [16896, 3072]
        self.wgate = ckpt.linear(A + "wo_gate")
        self.wdecay = ckpt.linear(A + "w_decay")
        self.wbeta = ckpt.linear(A + "w_beta")
        self.conv = torch.cat([ckpt.vec(A + f"{n}_conv1d.weight") for n in "qkv"])  # [16896, 4]
        self.A_log = ckpt.vec(A + "decay.A_log")
        self.dt_bias = ckpt.vec(A + "decay.dt_bias")
        self.o_norm = ckpt.vec(A + "o_norm.weight")
        self.wo = ckpt.linear(A + "wo")


def projection_weight(w: GdpWeights, chip: int) -> torch.Tensor:
    """[3072, 4640] fp32: the chip's fused GDP input projection (proj = h @ W), j-major columns (module doc)."""
    W = torch.zeros(PROJ_W, 3072)
    for h in range(H_LOCAL):
        H = chip * H_LOCAL + h
        W[proj_cols_of_head(h)] = w.wqkv[local_channels(H)]
        W[Z_COL0 + V * h : Z_COL0 + V * (h + 1)] = w.wgate[H * V : (H + 1) * V]
        W[GATE_COL0 + h] = w.wdecay[H]
        for j in range(U):
            W[GATE_COL0 + 8 + 6 * j + h] = w.wbeta[H * U + j]
    return W.T.contiguous()


def conv_taps(w: GdpWeights, chip: int) -> torch.Tensor:
    """[4, 4224]: conv taps of the chip's 4224 conv channels in projection column order."""
    t = torch.zeros(QKV_W, 4)
    for h in range(H_LOCAL):
        t[proj_cols_of_head(h)] = w.conv[local_channels(chip * H_LOCAL + h)]
    return t.T.contiguous()


def head_consts(w: GdpWeights, chip: int):
    """bf16 [6*6*32, 32] (taps w0..w3 in item-tile layout, -o_norm at row 3 x2) and fp32 [6*2*32, 32] (dt_bias,
    -exp(A_log) everywhere) for the chip's 6 heads."""
    hb = torch.zeros(H_LOCAL, 6, 32, 32)
    hf = torch.zeros(H_LOCAL, 2, 32, 32)
    for h in range(H_LOCAL):
        H = chip * H_LOCAL + h
        taps = w.conv[local_channels(H)]  # [704, 4]
        for i in range(4):
            hb[h, i].view(-1)[:CH] = taps[:, i]
        on = -w.o_norm[H * V : (H + 1) * V]
        hb[h, 4, 3] = on[:32]
        hb[h, 5, 3] = on[32:]
        hf[h, 0] = w.dt_bias[H]
        hf[h, 1] = -torch.exp(w.A_log[H].double()).float()
    return hb.reshape(-1, 32), hf.reshape(-1, 32)


# ----------------------------------------------------------------------------- fp64 reference of the stage
def reference_step(proj_row, conv_hist, S, w: GdpWeights, chip: int, h: int, dtype=torch.float64):
    """One user's step for local head h of `chip`: proj_row [4640] (bf16 values), conv_hist [3, 704] (oldest first),
    S [64, 128] (ARCH layout). Returns p [64], new conv_hist, new S, o [64]."""
    H = chip * H_LOCAL + h
    d = dtype
    x = proj_row[proj_cols_of_head(h)].to(d)
    z = proj_row[Z_COL0 + V * h : Z_COL0 + V * (h + 1)].to(d)
    dlog = proj_row[GATE_COL0 + h].to(d)
    blog = proj_row[[GATE_COL0 + 8 + 6 * j + h for j in range(U)]].to(d)
    taps = w.conv[local_channels(H)].to(d)
    hist = torch.cat([conv_hist.to(d), x[None]])
    c = F.silu(sum(hist[i] * taps[:, i] for i in range(4)))
    q = c[:K]
    k = c[K : K + U * K].view(U, K)
    v = c[K + U * K :].view(U, V)
    q = q / torch.sqrt(q.pow(2).sum() + 1e-6) * K**-0.5
    k = k / torch.sqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)
    sp = dlog + w.dt_bias[H].to(d)
    sp = torch.where(sp <= 20, torch.log1p(torch.exp(sp)), sp)
    g = torch.exp(-torch.exp(w.A_log[H].to(d)) * sp)
    beta = torch.sigmoid(blog)
    S = S.to(d) * g
    for j in range(U):
        S = S + beta[j] * (v[j] - S @ k[j])[:, None] * k[j][None, :]
    o = S @ q
    p = o * F.silu(z)
    p = p * torch.rsqrt(p.pow(2).mean() + 1e-5) * w.o_norm[H * V : (H + 1) * V].to(d)
    return p, hist[1:], S, o


# ----------------------------------------------------------------------------- device
def _shard0(mesh, per_chip, dtype, layout=ttnn.TILE_LAYOUT, mem=ttnn.DRAM_MEMORY_CONFIG):
    host = torch.cat(per_chip, 0)
    t = ttnn.from_torch(host, dtype=dtype, layout=layout, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
    return ttnn.to_device(t, mesh, memory_config=mem)


def _accessor(t):
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def _rect_set(cores):
    """The cores as few rectangles (launch cost grows with the number of CoreRanges)."""
    from ..fused.program import crs

    return crs(cores)


def nchips(mesh):
    """Chips of the mesh = head groups present (4 on the QB2 1x4 mesh; 2 on a 1x2 test lane: heads 0..11)."""
    return mesh.get_num_devices()


class GdpState:
    """One layer's per-sequence state on the mesh, shared by decode and prefill (both update it in place):
    conv [slots, 3, 4224] bf16 ROW_MAJOR, rec [slots, 6, 128, 64] fp32 TILE (S^T per head)."""

    def __init__(self, mesh, slots):
        self.mesh, self.slots = mesh, slots
        self.conv = _shard0(mesh, [torch.zeros(slots, 3, QKV_W)] * nchips(mesh), BF16, layout=ttnn.ROW_MAJOR_LAYOUT)
        self.rec = _shard0(mesh, [torch.zeros(slots, H_LOCAL, K, V)] * nchips(mesh), FP32)
        self._zconv = _shard0(mesh, [torch.zeros(1, 3, QKV_W)] * nchips(mesh), BF16, layout=ttnn.ROW_MAJOR_LAYOUT)
        self._zrec = _shard0(mesh, [torch.zeros(1, H_LOCAL, K, V)] * nchips(mesh), FP32)

    # Slot management (eager ttnn ops, outside any trace). Every op writes in place: the tensors keep their
    # addresses, so a captured decode trace stays valid. A slot is one contiguous region in each tensor
    # (conv: 3 rows = 25 KB; rec: 6 x 32 KB), so a slot copy is one DRAM copy per tensor.
    def snapshot(self, slot):
        """Device copy of the slot's state (conv window, recurrent S): a handle for restore()."""
        return (ttnn.slice(self.conv, (slot, 0, 0), (slot + 1, 3, QKV_W)),
                ttnn.slice(self.rec, (slot, 0, 0, 0), (slot + 1, H_LOCAL, K, V)))

    def restore(self, handle, slot):
        conv, rec = handle
        ttnn.experimental.slice_write(conv, self.conv, (slot, 0, 0), (slot + 1, 3, QKV_W), (1, 1, 1))
        ttnn.experimental.slice_write(rec, self.rec, (slot, 0, 0, 0), (slot + 1, H_LOCAL, K, V), (1, 1, 1, 1))

    def reset(self, slot):
        """Zero the slot (gdp_prefill with start_pos == 0 also ignores the slot's old contents)."""
        self.restore((self._zconv, self._zrec), slot)

    def move(self, moves: dict):
        """{dst: src} slot copies; all sources are read before any destination is written."""
        snaps = {d: self.snapshot(s) for d, s in moves.items() if d != s}
        for d, hnd in snaps.items():
            self.restore(hnd, d)
        for hnd in snaps.values():
            for t in hnd:
                ttnn.deallocate(t)

    def remap(self, perm):
        """Absolute permutation: new slot i takes the state of old slot perm[i] (slots not listed keep theirs)."""
        self.move({i: int(p) for i, p in enumerate(perm)})


class GdpDecode:
    """Device constants and the standalone program for one GDP block (weights of `w`) on a 1x4 mesh."""

    def __init__(self, mesh, w: GdpWeights, slots: int | None = None, state: GdpState | None = None):
        state = state or GdpState(mesh, slots)
        self.mesh, self.slots, self.st = mesh, state.slots, state
        hb, hf = zip(*(head_consts(w, c) for c in range(nchips(self.mesh))))
        self.hcb = _shard0(mesh, list(hb), BF16)
        self.hcf = _shard0(mesh, list(hf), FP32)
        self.ccb = _shard0(mesh, [const_tiles_bf16()] * nchips(mesh), BF16)
        self.ccf = _shard0(mesh, [const_tiles_fp32()] * nchips(mesh), FP32)
        self._out = None  # standalone program's output (L1): allocated on its first use, not by fused decode
        self._prog = {}

    @property
    def out(self):
        if self._out is None:
            self._out = ttnn.from_torch(
                torch.zeros(1, 1, 32, H_LOCAL * V), dtype=BF16, layout=ttnn.TILE_LAYOUT, device=self.mesh,
                memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )
        return self._out

    # host <-> device state (ARCH layouts) for tests and the prefill hand-off
    def set_state(self, slot, S, conv_hist):
        """S [24, 64, 128] fp32, conv_hist [3, 16896] (raw qkv rows, oldest first) of one sequence -> slot."""
        st = ttnn.to_torch(self.st.rec, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).float()
        cv = ttnn.to_torch(self.st.conv, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).float()
        st = st.view(nchips(self.mesh), self.slots, H_LOCAL, K, V)
        cv = cv.view(nchips(self.mesh), self.slots, 3, QKV_W)
        for c in range(nchips(self.mesh)):
            for h in range(H_LOCAL):
                H = c * H_LOCAL + h
                st[c, slot, h] = S[H].T
                cv[c, slot, :, proj_cols_of_head(h)] = conv_hist[:, local_channels(H)]
        ttnn.copy(_shard0(self.mesh, [st[c] for c in range(nchips(self.mesh))], FP32), self.st.rec)
        ttnn.copy(_shard0(self.mesh, [cv[c] for c in range(nchips(self.mesh))], BF16, layout=ttnn.ROW_MAJOR_LAYOUT),
                  self.st.conv)

    def get_state(self, slot):
        st = ttnn.to_torch(self.st.rec, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).float()
        cv = ttnn.to_torch(self.st.conv, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).float()
        st = st.view(nchips(self.mesh), self.slots, H_LOCAL, K, V)
        cv = cv.view(nchips(self.mesh), self.slots, 3, QKV_W)
        S = torch.zeros(H_ALL, V, K)
        conv = torch.zeros(3, 16896)
        for c in range(nchips(self.mesh)):
            for h in range(H_LOCAL):
                H = c * H_LOCAL + h
                S[H] = st[c, slot, h].T
                conv[:, local_channels(H)] = cv[c, slot, :, proj_cols_of_head(h)]
        return S, conv

    def program(self, proj, slot_tab, batch):
        mesh = self.mesh
        gx = mesh.compute_with_storage_grid_size().x
        items = [(u, h) for u in range(batch) for h in range(H_LOCAL)]
        cores = [ttnn.CoreCoord(i % gx, i // gx) for i in range(len(items))]
        crs = _rect_set(cores)
        cbs = []
        for ids, dt, pages in CBS:
            cbs.append(
                ttnn.CBDescriptor(
                    total_size=pages * TB[dt],
                    core_ranges=crs,
                    format_descriptors=[
                        ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=TB[dt]) for i in ids
                    ],
                )
            )
        cbs.append(
            ttnn.CBDescriptor(
                total_size=PRJ_BYTES,
                core_ranges=crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=CB_PRJ, data_format=BF16, page_size=PRJ_BYTES)],
            )
        )
        rd_t = [proj, self.st.conv, self.st.rec, self.hcb, self.hcf, self.ccb, self.ccf, slot_tab]
        rd_cta = sum((_accessor(t) for t in rd_t), [])
        rd_addr = [t.buffer_address() for t in rd_t]
        wr_t = [self.out, self.st.rec, slot_tab]
        wr_cta = sum((_accessor(t) for t in wr_t), [])
        wr_addr = [t.buffer_address() for t in wr_t]
        reader = ttnn.KernelDescriptor(
            kernel_source=_rel("reader.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=rd_cta,
            runtime_args=[(c, [*rd_addr, 1, *it]) for c, it in zip(cores, items)],
            config=ttnn.ReaderConfigDescriptor(),
        )
        writer = ttnn.KernelDescriptor(
            kernel_source=_rel("writer.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=wr_cta,
            runtime_args=[(c, [*wr_addr, 1, *it]) for c, it in zip(cores, items)],
            config=ttnn.WriterConfigDescriptor(),
        )
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for i in COPY_FP32_CBS:
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        vec = getattr(ttnn, "VectorUnpackToDestMode", None) or getattr(
            ttnn._ttnn.program_descriptor, "VectorUnpackToDestMode", None
        )
        cc.unpack_to_dest_mode = vec(modes) if vec else modes
        compute = ttnn.KernelDescriptor(
            kernel_source=_rel("compute.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=[], runtime_args=[(c, [1]) for c in cores], config=cc,
        )
        return ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)

    def io(self, proj, slot_tab):
        return [proj, self.st.conv, self.st.rec, self.hcb, self.hcf, self.ccb, self.ccf, slot_tab, self.out]

    def __call__(self, proj, slot_tab, batch):
        """proj: device [1,1,32,4640] bf16 (per chip), slot_tab: device [1,32] uint32. Returns self.out."""
        desc = self.program(proj, slot_tab, batch)
        ttnn.generic_op(self.io(proj, slot_tab), desc)
        return self.out


def slot_table(mesh, slots_of_rows):
    t = torch.zeros(1, 32, dtype=torch.int32)
    t[0, : len(slots_of_rows)] = torch.tensor(slots_of_rows, dtype=torch.int32)
    return ttnn.from_torch(
        t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
