# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""GDN decode stage of the fused decode layer (doc/MK_DESIGN.md): conv + silu, l2norm, gates, the fp32 delta-rule
recurrence and the sigmoid-gated RMSNorm for one chip's 8 v-heads and B <= 32 users. Kernels:
kernels/stages/gdn.hpp (per-RISC stage functions), gdn_sfpu.hpp (math), gdn_common.hpp (layouts). Oracle:
tt/mk/gdn_ref.py.

Tensors per chip (all interleaved; the stage reads and writes each state and conv record exactly once per step):
  x      [1,1,B,3088] bf16 (or fp32) TILE, L1 or DRAM: the in_proj row (q 512 | k 512 | v 1024 | z 1024 | a 8 | b 8)
  conv   [B*8, 1152] fp32 ROW_MAJOR DRAM: per item (b, h) its conv record (3 past inputs of the 384 channels it uses,
         q / k duplicated for the 2 v-heads of a k-head; compact plane layout, gdn_common.hpp) -> 4.6 KB per item
  state  [B, 8, 128, 128] fp32 TILE DRAM (16 contiguous pages per item), updated in place
  hc     [8, 2304] fp32 ROW_MAJOR DRAM: per head the constants (conv taps, -exp(A_log), dt_bias, norm weight) + the
         reader scatter table
  out    [1,1,B,1024] bf16 TILE, L1 (face-row writes): rows >= B untouched (zero them once)
Work split: SPLIT (1, 2, 4) cores per item, each owning 4 / SPLIT of the 4 value tiles (gated-norm o planes exchanged
between them); core c of the list -> lane L = c % (8 SPLIT): head L // SPLIT, value block L % SPLIT; users
c // (8 SPLIT), + n / (8 SPLIT), ... (n = cores used, a multiple of 8 SPLIT). Default SPLIT (default_split):
2 for B <= 2 (if 16 B cores fit), else 1 (measured: B = 1 split 1 / 2 / 4 = 19.5 / 11.3 / 14.8 µs; B = 4 split 1 / 2
= 22.4 / 25.9 µs; the per-item prologue and the reader's input scatter do not shrink with SPLIT).
"""

from __future__ import annotations

import math
import os
import struct
import time

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import gdn_ref as R
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.abl import abl as abl_mask
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.ksrc import MODEL_DIR, inline_source

KDIR = os.path.join("models", "autoports", "qwen_qwen4_35b_a3b", "kernels", "stages")
FP32, BF16 = ttnn.float32, ttnn.bfloat16
NH, D = 8, 128
# standalone CB indices / pages: (index, dtype, page bytes, pages)
CB = dict(VEC=0, CONV=1, HC=2, S=3, VEC2=4, DELTA=5, ST=6, ON=7, SCR=8, RECW=10, PSUM=11, PIN=12, CHR=13)
XSEM, CHSEM = 0, 1
CHR_BYTES = 36 * 128 + 256  # slot selector: the composed conv record + the reader's and the writer's sel page


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gdn_layout import (  # noqa: E402
    REC_WORDS,
    conv_to_records,
    head_constants,
    records_to_conv,
)


def default_split(B: int, cap: int) -> int:
    env = os.environ.get("QMK_GDN_SPLIT")  # forces the split (decode buckets: the B 8 stack's split 1)
    if env:
        return int(env)
    # in_perm, standalone: B 1 split 2 / 4 (16 / 32 cores) 12.0 / 11.1 us; B 2 split 2 / 4 10.7 / 18.2 us
    if B == 1 and NH * 4 <= cap:
        return 4
    return 2 if B <= 2 and NH * 2 * B <= cap else 1


# ---------------------------------------------------------------- the stage
class GdnStage:
    """One chip's GDN decode stage (one GDN layer's constants). params: per chip dict from gdn_ref.chip_slice (a list,
    one per mesh device, or one dict for a 1-device mesh)."""

    def __init__(self, device, params, *, cores: list | None = None, in_fp32: bool = False, in_perm: bool = False):
        self.device = device
        self.n_dev = device.get_num_devices() if hasattr(device, "get_num_devices") else 1
        plist = params if isinstance(params, (list, tuple)) else [params]
        assert len(plist) == self.n_dev, (len(plist), self.n_dev)
        hc = torch.stack([head_constants(**p) for p in plist])  # [n_dev, 8, 2304]
        self.hc = self._upload(hc, FP32, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
        self.in_fp32 = in_fp32 or in_perm  # in_perm: x columns permuted by gdn_layout.in_proj_perm (fp32 x)
        self.in_perm = in_perm
        if cores is None:
            g = device.compute_with_storage_grid_size()
            cores = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]
        self.all_cores = cores
        self.scale = 1.0 / math.sqrt(D)
        self.eps = R.EPS

    def _upload(self, t: torch.Tensor, dtype, layout, mem):
        """t [n_dev, ...] -> per-device tensor t[d]."""
        if self.n_dev == 1:
            return ttnn.from_torch(t[0], dtype=dtype, layout=layout, device=self.device, memory_config=mem)
        mapper = ttnn.ShardTensorToMesh(self.device, dim=0)
        x = ttnn.from_torch(t, dtype=dtype, layout=layout, mesh_mapper=mapper)  # [1, ...] per device
        x = ttnn.to_device(x, self.device, memory_config=mem)
        return ttnn.reshape(x, list(t.shape[1:]))

    # ---- persistent per-user state
    def make_state(self, conv: torch.Tensor, S: torch.Tensor):
        """conv [n_dev, B, 2048, 3], S [n_dev, B, 8, 128, 128] (or without the n_dev dim on 1 device) -> (conv
        records, state) device tensors."""
        if conv.dim() == 3:
            conv, S = conv[None], S[None]
        B = conv.shape[1]
        rec = torch.stack([conv_to_records(c) for c in conv])
        rec_t = self._upload(rec, FP32, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
        s_t = self._upload(S.float().contiguous(), FP32, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
        return rec_t, s_t

    def read_state(self, rec_t, s_t, B: int, dev: int = 0):
        rec = ttnn.to_torch(ttnn.get_device_tensors(rec_t)[dev]).float()
        S = ttnn.to_torch(ttnn.get_device_tensors(s_t)[dev]).float()
        return records_to_conv(rec, B), S

    def output(self, B: int, memory_config=ttnn.L1_MEMORY_CONFIG):
        return ttnn.zeros((1, 1, B, NH * D), BF16, ttnn.TILE_LAYOUT, self.device, memory_config)

    # ---- work split
    def _cap(self, max_cores):
        return len(self.all_cores) if max_cores is None else min(max_cores, len(self.all_cores))

    def split(self, B: int, max_cores: int | None = None, split: int | None = None) -> int:
        if split is not None:
            return split
        return default_split(B, self._cap(max_cores))

    def n_cores(self, B: int, max_cores: int | None = None, split: int | None = None, chain: int = 1) -> int:
        lanes = NH * self.split(B, max_cores, split)
        return min(lanes * (B // chain), (self._cap(max_cores) // lanes) * lanes)

    def assignment(self, B: int, n: int, split: int, chain: int = 1):
        """[(core, head, blk, b0, bstep, nb, peers)] for n cores (multiple of 8 split); peers: the other cores of the
        item group in block order. chain > 1 (gdn.hpp chain mode): b0 / bstep in chains of `chain` rows, nb items."""
        lanes = NH * split
        cph = n // lanes
        out = []
        for c in range(n):
            j, L = c // lanes, c % lanes
            h, blk = L // split, L % split
            nb = len(range(j, B // chain, cph)) * chain
            peers = [self.all_cores[j * lanes + h * split + p] for p in range(split) if p != blk]
            out.append((self.all_cores[c], h, blk, j, cph, nb, peers))
        return out

    # ---- program
    def cbs(self, core_ranges, split: int = 1, cb=CB):
        def c(name, dtype, page, pages):
            return ttnn.CBDescriptor(
                total_size=page * pages,
                core_ranges=core_ranges,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb[name], data_format=dtype, page_size=page)],
            )

        return [
            c("VEC", FP32, 4096, 2),
            c("CONV", FP32, 4096, 4),
            c("HC", FP32, 4096, 2),
            c("S", FP32, 4096, 32),
            c("VEC2", FP32, 4096, 1),
            c("DELTA", FP32, 4096, 1),
            c("ST", FP32, 4096, 8),
            c("ON", BF16, 2048, 8),
            c("SCR", FP32, 4096, 1),
            c("RECW", FP32, 2304, 4),
        ] + ([c("PSUM", FP32, 4096, 1), c("PIN", FP32, 4096, 2 * (split - 1))] if split > 1 else [])

    def compute_config(self, cb=CB):
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True,
            dst_full_sync_en=True,
        )  # fmt: skip
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for n in ("VEC", "CONV", "HC", "S", "VEC2", "DELTA", "PIN"):
            modes[cb[n]] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
        return cc

    def program(self, x, rec_t, s_t, out, *, B: int, reps: int = 1, max_cores: int | None = None, abl: int = 0, ts=None, split: int | None = None, chain: int = 1, sel=None,):  # fmt: skip
        """sel: int32 [1, 32] row-major (DRAM or L1), per row read slot | write slot << 16 (gdn.hpp slot selector);
        chain > 1: gdn.hpp chain mode (rows in chains of `chain`, needs sel)"""
        if chain > 1 and sel is None:
            raise ValueError("GdnStage: chain mode needs a sel tensor")
        sp = self.split(B, max_cores, split)
        n = self.n_cores(B, max_cores, sp, chain)
        asg = self.assignment(B, n, sp, chain)
        ranges = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, *_ in asg])
        in_tr, out_tr = x.padded_shape[-2], out.padded_shape[-2]
        in_dram = x.memory_config().buffer_type == ttnn.BufferType.DRAM
        out_dram = out.memory_config().buffer_type == ttnn.BufferType.DRAM
        ct = [CB[k] for k in ("VEC", "CONV", "HC", "S", "VEC2", "DELTA", "ST", "ON", "SCR")]
        ct += [int(self.in_fp32), int(in_dram), int(out_dram), f32_bits(self.scale), f32_bits(self.eps),
               f32_bits(1.0 / D), int(reps), sp, min(in_tr, 32), min(out_tr, 32), CB["RECW"], CB["PSUM"], CB["PIN"],
               XSEM, int(self.in_perm), int(chain), CB["CHR"], CHSEM,
               int(sel is not None and sel.memory_config().buffer_type == ttnn.BufferType.DRAM), int(sel is not None)]  # fmt: skip
        addrs = [x.buffer_address(), rec_t.buffer_address(), self.hc.buffer_address(), s_t.buffer_address(),
                 out.buffer_address()]  # fmt: skip
        rt = ttnn.RuntimeArgs()
        for i, (core, h, blk, b0, bstep, nb, peers) in enumerate(asg):
            pn = []
            for pc in peers:
                v = self.device.worker_core_from_logical_core(pc)
                pn += [v.x, v.y]
            rt[core.x][core.y] = ([h, blk, b0, bstep, nb] + addrs + ([ts.buffer_address(), i] if ts is not None else [0, 0])
                                  + [sel.buffer_address() if sel is not None else 0] + pn)  # fmt: skip
        defines = ([("GDN_ABL", str(abl))] if abl else []) + ([("GDN_TS", "1")] if ts is not None else [])

        def k(name, cfg):
            return ttnn.KernelDescriptor(
                kernel_source=inline_source(os.path.join(MODEL_DIR, "kernels", "stages", f"gdn_standalone_{name}.cpp")),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE, core_ranges=ranges,
                compile_time_args=ct, runtime_args=rt, defines=defines, config=cfg,
            )  # fmt: skip

        kernels = [
            k("reader", ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0,
                                                          noc=ttnn.NOC.RISCV_0_default)),
            k("writer", ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1,
                                                          noc=ttnn.NOC.RISCV_1_default)),
            k("compute", self.compute_config()),
        ]  # fmt: skip
        cbs = self.cbs(ranges, sp)
        if ts is not None:
            cbs.append(ttnn.CBDescriptor(total_size=4096, core_ranges=ranges, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=9, data_format=FP32, page_size=4096)]))  # fmt: skip
        if sel is not None:
            cbs.append(ttnn.CBDescriptor(total_size=CHR_BYTES, core_ranges=ranges, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=CB["CHR"], data_format=FP32, page_size=CHR_BYTES)]))  # fmt: skip
        sems = [ttnn.SemaphoreDescriptor(id=XSEM, core_ranges=ranges, initial_value=0)] if sp > 1 else []
        if chain > 1:
            sems.append(ttnn.SemaphoreDescriptor(id=CHSEM, core_ranges=ranges, initial_value=0))
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)

    def __call__(self, x, rec_t, s_t, out, *, B: int, reps: int = 1, max_cores: int | None = None, abl: int = 0,split: int | None = None, chain: int = 1, sel=None):  # fmt: skip
        """Standalone step: out <- gated o rows; rec_t / s_t updated in place (abl: timing ablation, gdn.hpp)."""
        pd = self.program(x, rec_t, s_t, out, B=B, reps=reps, max_cores=max_cores, abl=abl, split=split, chain=chain,
                          sel=sel)  # fmt: skip
        ttnn.generic_op([x, rec_t, self.hc, s_t, out] + ([sel] if sel is not None else []), pd)
        return out

    def timeline(self, x, rec_t, s_t, out, *, B: int, max_cores=None, split=None):
        """One standalone step with the GDN_TS probe -> (assignment, stamps [n_cores, 128] int64 cycles relative to the
        earliest reader start; 0 = unset). Words: reader 0 start, 1+3j inputs in, 2+3j scattered, 3+3j state in;
        compute 32 start, 33+3j W1, 34+3j W2..5, 35+3j W6; writer 64 start, 65+j item done, 127 end."""
        sp = self.split(B, max_cores, split)
        n = self.n_cores(B, max_cores, sp)
        ts = ttnn.zeros((n, 128), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG)
        pd = self.program(x, rec_t, s_t, out, B=B, max_cores=max_cores, ts=ts, split=sp)
        ttnn.generic_op([x, rec_t, self.hc, s_t, out, ts], pd)
        t = ttnn.to_torch(ttnn.get_device_tensors(ts)[0]).to(torch.int64) & 0xFFFFFFFF
        ttnn.deallocate(ts)
        t0 = t[:, 0][t[:, 0] > 0].min()
        rel = torch.where(t > 0, t - t0, torch.zeros_like(t))
        return self.assignment(B, n, sp), rel

    def time_us(
        self,
        x,
        rec_t,
        s_t,
        out,
        *,
        B: int,
        reps: int = 50,
        runs: int = 5,
        max_cores=None,
        abl: int = 0,
        split=None,
        chain: int = 1,
        sel=None,
    ) -> float:
        """Per-step µs: (t(reps) - t(1)) / (reps - 1), the stage looped inside one program (host wall clock, best of
        runs). The looped steps race on the state (timing only)."""

        def t(r):
            best = 1e9
            for _ in range(runs + 1):
                ttnn.synchronize_device(self.device)
                t0 = time.perf_counter()
                self(x, rec_t, s_t, out, B=B, reps=r, max_cores=max_cores, abl=abl, split=split, chain=chain, sel=sel)
                ttnn.synchronize_device(self.device)
                best = min(best, time.perf_counter() - t0)
            return best

        t1, tn = t(1), t(reps)
        return (tn - t1) / (reps - 1) * 1e6


def floor_us(B: int, dram_gbs: float = 512.0) -> dict:
    """The stage's floors per chip: DRAM bytes (state r+w, conv records r+w) / 512 GB/s."""
    state = B * NH * D * D * 4 * 2
    conv = B * NH * REC_WORDS * 4 * 2
    return dict(bytes=state + conv, dram_us=(state + conv) / (dram_gbs * 1e3))


# ---------------------------------------------------------------- the stage inside the fused program (tt/mk/builder.py)
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import Call, Stage  # noqa: E402


def gdn_input(b, holders, dtype: str, key="gdn_in"):
    """The in_proj output split over several holder cores (GdnMk IN_MODE 2): -> (in_buf, OutL1) for
    Matvec(out=OutL1, out_dtype=dtype) and GdnMk(in_buf=in_buf, in_core=holders, in_key=key,
    in_target=OutL1.targets[holders[0]]). Holder i keeps tiles [i P, (i + 1) P), P = ceil(97 / len(holders)), in a
    P-tile L1 shard (one tensor, same address on every holder). Spreading the GDN cores' ~33 small input reads per
    item over the holders removes the single-holder hotspot (B 8, 64 GDN cores: input arrival spread 15 us)."""
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.matvec import OutL1

    holders = [tuple(int(v) for v in c) for c in holders]
    nt = -(-R.WIDTH // 32)
    P = -(-nt // len(holders))
    holders = holders[: -(-nt // P)]  # no empty holder (e.g. 16 holders: P 7 -> 14 used)
    buf = b.l1_sharded(holders, [b.tr, P * 32], dtype, tile_rows=b.tr)
    dests = [(i * P, min((i + 1) * P, nt), False) for i in range(len(holders))]
    return buf, OutL1(holders, buf, key, dests=dests)


class GdnMk(Stage):
    """The GDN stage as a builder stage (kernels/stages/gdn_mk.hpp). Input: the in_proj output tiles [TR, 32] bf16,
    tile t at in_buf + t * tile bytes on core in_core (a matvec OutL1 with n0 = 0 into an L1 tensor there), ready when
    semaphore in_key on in_core reaches in_target (OutL1.targets[in_core]); the GDN readers poll it over the NoC.
    Output: o rows into out_buf ([TR, 1024] bf16 tiles on out_core, e.g. the out_proj XFeed's buf); then every GDN
    core adds 1 to semaphore out_key on out_core: wait for `self.out_target` (cumulative, MkBuilder.sem_add).
    cores: the worker cores to use (outside the reader rectangles and other roles); the stage takes the largest
    multiple of 8 * SPLIT of them it can use (SPLIT by B as in GdnStage unless given). rec_t / s_t: from
    gdn.make_state (persistent, updated in place each launch). Needs DST full sync on its role: the builder must honour
    b.state["dst_full_sync"] (a set of role names) when it makes the role's compute config. in_perm: the input tiles
    are fp32 with the in_proj columns permuted by gdn_layout.in_proj_perm() (w_in[:, perm], Matvec out_dtype "fp32"):
    the readers DMA them straight into the compact VEC tile (no scalar scatter, ~4 µs less at B = 1)."""

    name = "gdn"
    headers = ("stages/gdn.hpp", "stages/gdn_mk.hpp")

    def __init__(self, gdn: GdnStage, cores, *, rec_t, s_t, in_buf, in_core, in_key, in_target: int, out_buf, out_core, out_key, split: int | None = None, role: str = "gdn", in_perm: bool = False,pos_t=None, chain: int = 1, sel_t=None):  # fmt: skip
        self.gdn, self.rec_t, self.s_t = gdn, rec_t, s_t
        self.cores_avail = [tuple(int(v) for v in c) for c in cores]
        # in_core: one holder core, or a list of holders (gdn_input: tiles split in IN_P-tile chunks over them)
        hold = (
            [tuple(int(v) for v in c) for c in in_core] if isinstance(in_core[0], (tuple, list)) else [tuple(in_core)]
        )
        self.in_holders, self.in_core = hold, hold[0]
        self.in_key, self.in_target = in_key, int(in_target)
        self.in_buf = in_buf
        nt = -(-R.WIDTH // 32)
        self.in_p = -(-nt // len(hold))
        self.out_buf, self.out_core, self.out_key = out_buf, tuple(out_core), out_key
        self.split_req, self.role_name = split, role
        self.in_perm = in_perm
        # pos_t: int32 [1, 32] row-major positions (QSA's DeviceState 'pos'): rows at -1 keep their state / conv record
        self.pos_t = pos_t
        # sel_t: int32 [1, 32] row-major, per row read slot | write slot << 16 (gdn.hpp slot selector); chain > 1:
        # speculative verify rows (gdn.hpp chain mode, needs sel_t)
        self.chain, self.sel_t = int(chain), sel_t
        if sel_t is not None and int(sel_t.shape[-1]) != 32:
            raise ValueError("GdnMk: sel_t must be int32 [1, 32]")
        if self.chain > 1 and sel_t is None:
            raise ValueError("GdnMk: chain mode needs sel_t")
        if pos_t is not None and (pos_t.dtype not in (ttnn.int32, ttnn.uint32) or int(pos_t.shape[-1]) != 32):
            raise ValueError(f"GdnMk: pos_t must be int32 [1, 32] row-major, got {pos_t.dtype} {list(pos_t.shape)}")
        # the input format follows in_buf (bf16 or fp32 tiles); in_perm needs fp32
        self.in_fp32 = in_buf.dtype == ttnn.float32
        if in_perm and not self.in_fp32:
            raise ValueError("GdnMk: in_perm needs an fp32 in_buf (Matvec out_dtype fp32)")
        if not self.in_fp32 and in_buf.dtype != ttnn.bfloat16:
            raise ValueError(f"GdnMk: in_buf dtype {in_buf.dtype}: bf16 or fp32")

    def setup(self, b):
        B = b.batch
        cap = len(self.cores_avail)
        sp = self.split_req or default_split(B, cap)
        lanes = NH * sp
        ch = self.chain
        if B < ch:
            raise ValueError(f"GDN: batch {B} < the chain length {ch}")
        # (rows past the last whole chain are not run: they must be inactive)
        n = min(lanes * (B // ch), (cap // lanes) * lanes)
        if n == 0:
            raise ValueError(f"GDN: {cap} cores < {lanes} lanes")
        self.sp, self.n = sp, n
        cores = self.cores_avail[:n]
        cph = n // lanes
        self.asg = []
        for c in range(n):
            j, L = c // lanes, c % lanes
            h, blk = L // sp, L % sp
            peers = [cores[j * lanes + h * sp + p] for p in range(sp) if p != blk]
            self.asg.append((cores[c], h, blk, j, cph, len(range(j, B // ch, cph)) * ch, peers))
        self.cores = b.role(self.role_name, cores)
        b.state.setdefault("dst_full_sync", set()).add(self.role_name)
        f = "fp32"
        k = lambda n_: ("gdn", n_)  # noqa: E731
        self.cb = dict(
            VEC=b.cb(k("VEC"), cores, f, 2, fp32_dest=True),
            CONV=b.cb(k("CONV"), cores, f, 4, fp32_dest=True),
            HC=b.cb(k("HC"), cores, f, 2, fp32_dest=True),
            S=b.cb(k("S"), cores, f, 32, fp32_dest=True),
            VEC2=b.cb(k("VEC2"), cores, f, 1, fp32_dest=True),
            DELTA=b.cb(k("DELTA"), cores, f, 1, fp32_dest=True),
            ST=b.cb(k("ST"), cores, f, 8),
            ON=b.cb(k("ON"), cores, "bf16", 8),
            SCR=b.cb(k("SCR"), cores, f, 1),
            RECW=b.cb(k("RECW"), cores, f, 4, page_bytes=2304),
        )
        self.cb["POS"] = b.cb(k("POS"), cores, "u32", 1, page_bytes=128) if self.pos_t is not None else 0
        if sp > 1:
            self.cb["PSUM"] = b.cb(k("PSUM"), cores, f, 1)
            self.cb["PIN"] = b.cb(k("PIN"), cores, f, 2 * (sp - 1), fp32_dest=True)
            self.xsem = b.sem(k("x"), cores)
        else:
            self.cb["PSUM"] = self.cb["PIN"] = self.cb["SCR"]  # unused
            self.xsem = 0
        self.cb["CHR"] = b.cb(k("CHR"), cores, f, 1, page_bytes=CHR_BYTES) if self.sel_t is not None else 0
        self.chsem = b.sem(k("ch"), cores) if ch > 1 else 0
        self.wait_sem = b.sem(self.in_key, self.in_holders)
        self.sig_sem = b.sem(self.out_key, [self.out_core])
        self.out_target = b.sem_add(self.out_key, self.out_core, n)

    def calls(self, b):
        g = self.gdn
        cb = self.cb
        consts = dict(CB_VEC=cb["VEC"], CB_CONV=cb["CONV"], CB_HC=cb["HC"], CB_S=cb["S"], CB_VEC2=cb["VEC2"],
                      CB_DELTA=cb["DELTA"], CB_ST=cb["ST"], CB_ON=cb["ON"], CB_SCR=cb["SCR"], CB_RECW=cb["RECW"],
                      CB_PSUM=cb["PSUM"], CB_PIN=cb["PIN"], XSEM=self.xsem, IN_FP32=int(self.in_fp32), IN_PERM=int(self.in_perm),
                      IN_DRAM=0, OUT_DRAM=0,
                      IN_MODE=2 if len(self.in_holders) > 1 else 1, IN_P=self.in_p, IN_H=len(self.in_holders), OUT_MODE=1, IN_TR=b.tr, OUT_TR=b.tr, SPLIT=self.sp, SCALE_BITS=f32_bits(g.scale),
                      EPS_BITS=f32_bits(g.eps), INV_V_BITS=f32_bits(1.0 / D), WAIT_SEM=self.wait_sem,
                      SIGNAL_SEM=self.sig_sem, CB_TS=0, POLL=int(os.environ.get("QMK_GDN_POLL", "32")), ABL=abl_mask("GDN"), POS=int(self.pos_t is not None), CB_POS=cb["POS"],
                      POS_DRAM=int(self.pos_t is not None
                                   and self.pos_t.memory_config().buffer_type == ttnn.BufferType.DRAM),
                      CH=self.chain, CB_CHR=self.cb["CHR"], CHSEM=self.chsem, SEL=int(self.sel_t is not None),
                      SEL_DRAM=int(self.sel_t is not None
                                   and self.sel_t.memory_config().buffer_type == ttnn.BufferType.DRAM))  # fmt: skip
        ix, iy = b.noc_xy(self.in_core)
        ox, oy = b.noc_xy(self.out_core)
        addrs = [self.in_buf.buffer_address(), self.rec_t.buffer_address(), g.hc.buffer_address(),
                 self.s_t.buffer_address(), self.out_buf.buffer_address()]  # fmt: skip
        by = {a[0]: a for a in self.asg}

        def rt(chip, core):
            _, h, blk, b0, bstep, nb, peers = by[tuple(core)]
            pn = [v for p in peers for v in b.noc_xy(p)]
            pos = [self.pos_t.buffer_address()] if self.pos_t is not None else []
            pos += [self.sel_t.buffer_address()] if self.sel_t is not None else []
            hold = [v for c in self.in_holders for v in b.noc_xy(c)] if len(self.in_holders) > 1 else []
            return [h, blk, b0, bstep, nb] + addrs + [ix, iy, ox, oy, self.in_target, 1] + pn + [ox, oy] + pos + hold

        r = self.role_name
        return [
            Call(r, "br", "gdn_mk_reader", consts, rt=rt),
            Call(r, "nc", "gdn_mk_writer", consts, rt=rt),
            Call(r, "tr", "gdn_mk_compute", dict(consts, HW_A=cb["VEC"], HW_B=cb["VEC"], HW_OUT=cb["ST"]), rt=rt),
        ]

    def tensors(self):
        return (
            [self.rec_t, self.s_t, self.gdn.hc, self.in_buf, self.out_buf]
            + ([self.pos_t] if self.pos_t is not None else [])
            + ([self.sel_t] if self.sel_t is not None else [])
        )
