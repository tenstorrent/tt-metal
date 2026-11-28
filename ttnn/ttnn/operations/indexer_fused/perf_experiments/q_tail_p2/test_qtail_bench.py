# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Isolated bench of the Q tail: the Q nope matmul (L1-resident operands, NKB K-blocks) + the q writer (per output row
group, as the op), on the 8x8 Q rectangle at (0, 1) with the bank_stride column map. Variants differ in how the last
K-block becomes bf8 (kernels/bench_compute.cpp QV); suffix _nw = writer stubbed (compute alone).

    QT_SHAPES="5x2,1x2,20x2,5x4" QT_NKB=2 QT_WDT=bf8 QT_VARIANTS=base,fuse1,fuse2 scripts/run_safe_pytest.sh \
        ttnn/ttnn/operations/indexer_fused/perf_experiments/q_tail_p2/test_qtail_bench.py -s
"""

import os

os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")
os.environ.setdefault("TT_METAL_PROFILER_CPP_POST_PROCESS", "1")
os.environ.setdefault("TT_METAL_LOGGER_LEVEL", "error")

import statistics
from pathlib import Path

import pytest
import importlib

torch = importlib.import_module("torch")  # ttnn forbids a global torch import (pre-commit)
from loguru import logger

import ttnn

KDIR = Path(__file__).parent / "kernels"
TILE = 32
QX, QY = 8, 8
NUM_Q = QX * QY
KB_Q = 4
NKB = int(os.environ.get("QT_NKB", "2"))
SHAPES = [tuple(int(v) for v in s.split("x")) for s in os.environ.get("QT_SHAPES", "5x2").split(",")]
VARIANTS = os.environ.get("QT_VARIANTS", "base,fuse1,fuse2").split(",")
WDT = ttnn.bfloat16 if os.environ.get("QT_WDT", "bf8") == "bf16" else ttnn.bfloat8_b
ROUNDS = int(os.environ.get("QT_ROUNDS", "1"))
CALLS = 5
DUR = "DEVICE KERNEL DURATION [ns]"
CB_IN0, CB_IN1, CB_INTERM, CB_OUT, CB_OUT2 = 0, 1, 2, 3, 4


def _ldl(n, limit):
    return max(d for d in range(1, min(n, limit) + 1) if n % d == 0)


def _split(variant):
    # suffix _s<num0>of<den>: tiles with ((r * C + c) * num0) % den < num0 go out on NoC0 from the reader
    for part in variant.split("_"):
        if part.startswith("s") and "of" in part:
            a, b = part[1:].split("of")
            return int(a), int(b)
    return 0, 0


def _cfg(variant, C):
    # (QV, rows per reload, writer flush_mode)
    flush = 2 if variant.endswith("_nw") else 0 if variant.endswith("_nf") else 1
    v = "_".join(p for p in variant.split("_") if not (p.startswith("s") and "of" in p))
    v = v.removesuffix("_nw").removesuffix("_lin").removesuffix("_nf").removesuffix("_n0")
    return {
        "base": (0, 1),
        "fuse1": (1, 1),
        "fuse2": (2, max(1, 4 // C)),
        "wronly": (9, 1),
        "noreload": (3, 1),
        "fusea": (5, 1),
    }[v] + (flush,)


def _shard_cfg(h, w, crs):
    return ttnn.create_sharded_memory_config(
        shape=(h, w),
        core_grid=crs,
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


class Bench:
    def __init__(self, device, Rb, C):
        self.device, self.Rb, self.C = device, Rb, C
        self.Nq_t = NUM_Q * C
        self.Kt = NKB * KB_Q
        self.sb_w = _ldl(C, 4)
        self.sb_h = _ldl(Rb, max(1, 4 // self.sb_w))
        banks = ttnn.get_memory_view(device, ttnn.BufferType.DRAM).num_banks
        per_bank = self.Nq_t // banks
        self.col_stride = banks
        self.n0 = [(i * C % per_bank) * banks + i * C // per_bank for i in range(NUM_Q)]
        self.n0_T = [self.n0[(i % QX) * QY + i // QX] for i in range(NUM_Q)]
        self.cores = [ttnn.CoreCoord(x, 1 + y) for y in range(QY) for x in range(QX)]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 1), ttnn.CoreCoord(QX - 1, QY))])

        torch.manual_seed(0)
        qr = torch.randn(Rb * TILE, self.Kt * TILE)
        wqb = torch.randn(self.Kt * TILE, self.Nq_t * TILE) * 0.05
        # in0 shard per core: K-block-major [kb][i][k]
        in0 = qr.view(Rb * TILE, NKB, KB_Q * TILE).permute(1, 0, 2).reshape(NKB * Rb * TILE, KB_Q * TILE)
        in0_all = in0.repeat(NUM_Q, 1)
        self.t_in0 = ttnn.from_torch(
            in0_all,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=_shard_cfg(NKB * Rb * TILE, KB_Q * TILE, self.crs),
        )
        # in1 shard per core: columns n0 + j * col_stride, [k][j]
        wq_tiles = wqb.view(self.Kt * TILE, self.Nq_t, TILE)
        in1_all = torch.cat(
            [
                wq_tiles[:, [n0 + j * self.col_stride for j in range(C)], :].reshape(self.Kt * TILE, C * TILE)
                for n0 in self.n0
            ],
            0,
        )
        self.t_in1 = ttnn.from_torch(
            in1_all,
            dtype=WDT,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=_shard_cfg(self.Kt * TILE, C * TILE, self.crs),
        )
        # reference with the bf8-rounded weights
        in1_back = ttnn.to_torch(self.t_in1).float()
        w_used = torch.zeros_like(wqb).view(self.Kt * TILE, self.Nq_t, TILE)
        for ci, n0 in enumerate(self.n0):
            blk = in1_back[ci * self.Kt * TILE : (ci + 1) * self.Kt * TILE].view(self.Kt * TILE, C, TILE)
            for j in range(C):
                w_used[:, n0 + j * self.col_stride, :] = blk[:, j, :]
        w_used = w_used.reshape(self.Kt * TILE, self.Nq_t * TILE)
        qr_used = qr.bfloat16().float()
        full = qr_used @ w_used  # (Rb*32, Nq_t*32)
        self.ref = full.view(Rb * TILE, self.Nq_t // 4, 128).permute(1, 0, 2).unsqueeze(0)
        self.t_out = self.new_out()

    def new_out(self):
        z = torch.zeros(1, self.Nq_t // 4, self.Rb * TILE, 128)
        return ttnn.from_torch(
            z, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

    def descriptor(self, variant):
        Rb, C = self.Rb, self.C
        qv, rows, flush_mode = _cfg(variant, C)
        out_rows = self.sb_h
        w_noc, r_noc = (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1) if "_n0" in variant else (ttnn.NOC.NOC_1, ttnn.NOC.NOC_0)
        bf8_tile = ttnn.tile_size(ttnn.bfloat8_b)
        rt = ttnn.RuntimeArgs()
        n0 = self.n0
        for i, c in enumerate(self.cores):
            rt[c.x][c.y] = [n0[i]]
        cbs = [
            ttnn.cb_descriptor_from_sharded_tensor(CB_IN0, self.t_in0),
            ttnn.cb_descriptor_from_sharded_tensor(CB_IN1, self.t_in1),
        ]
        num0, den = _split(variant)
        for idx, dt in ((CB_INTERM, ttnn.float32), (CB_OUT, ttnn.bfloat8_b), (CB_OUT2, ttnn.bfloat8_b)):
            page = ttnn.tile_size(dt)
            cbs.append(
                ttnn.CBDescriptor(
                    total_size=Rb * C * page,
                    core_ranges=self.crs,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=page)],
                )
            )
        reader = ttnn.KernelDescriptor(
            kernel_source=str(KDIR / "bench_reader.cpp"),
            core_ranges=self.crs,
            compile_time_args=[CB_IN0, CB_IN1, NKB * Rb * KB_Q, self.Kt * C],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=r_noc),
        )
        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=False
        )
        if qv and qv != 5:
            modes = [ttnn.UnpackToDestMode.Default] * 64
            modes[CB_INTERM] = ttnn.UnpackToDestMode.UnpackToDestFp32
            ccfg.unpack_to_dest_mode = modes
        compute = ttnn.KernelDescriptor(
            kernel_source=str(KDIR / "bench_compute.cpp"),
            core_ranges=self.crs,
            compile_time_args=[CB_IN0, CB_IN1, CB_INTERM, CB_OUT, Rb, C, KB_Q, NKB, self.sb_h, self.sb_w, qv, rows]
            + [CB_OUT2, num0, den],
            config=ccfg,
        )
        writer = ttnn.KernelDescriptor(
            kernel_source=str(KDIR / "bench_writer.cpp"),
            core_ranges=self.crs,
            compile_time_args=[
                CB_OUT,
                Rb,
                C,
                self.sb_h,
                self.sb_w,
                bf8_tile,
                out_rows,
                self.col_stride,
                flush_mode,
                int("_lin" in variant),
            ]
            + list(ttnn.TensorAccessorArgs(self.t_out).get_compile_time_args()),
            common_runtime_args=[self.t_out.buffer_address()],
            runtime_args=rt,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=w_noc),
        )
        if den:
            ta = list(ttnn.TensorAccessorArgs(self.t_out).get_compile_time_args())
            ins = [CB_IN0, CB_IN1, NKB * Rb * KB_Q, self.Kt * C]

            def share(cb, noc0, risc, noc):
                return ttnn.KernelDescriptor(
                    kernel_source=str(KDIR / "bench_writer_split.cpp"),
                    core_ranges=self.crs,
                    compile_time_args=[cb, Rb, C, self.sb_h, bf8_tile, self.col_stride, num0, den, noc0] + ins + ta,
                    common_runtime_args=[self.t_out.buffer_address()],
                    runtime_args=rt,
                    config=ttnn.DataMovementConfigDescriptor(processor=risc, noc=noc),
                )

            reader = share(CB_OUT2, 1, ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_0)
            writer = share(CB_OUT, 0, ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_1)
        return ttnn.ProgramDescriptor(kernels=[reader, compute, writer], semaphores=[], cbs=cbs)

    def run(self, desc):
        return ttnn.generic_op([self.t_in0, self.t_in1, self.t_out], desc)

    def pcc(self):
        out = ttnn.to_torch(self.t_out).float()
        a, b = out.flatten().double(), self.ref.flatten().double()
        pcc = torch.corrcoef(torch.stack([a, b]))[0, 1].item()
        rms = ((a - b) ** 2).mean().sqrt().item() / (b**2).mean().sqrt().item()
        return pcc, rms, out


def _gated(v):
    return not v.endswith("_nw") and not v.startswith("wronly") and not v.startswith("noreload")


def _read_ns(device):
    ttnn.ReadDeviceProfiler(device)
    vals = []
    for programs in (ttnn.get_latest_programs_perf_data() or {}).values():
        for p in programs:
            e = (getattr(p, "program_analyses_results", None) or {}).get(DUR)
            if e is not None:
                vals.append(float(e.duration))
    return vals


@pytest.mark.parametrize("shape", SHAPES, ids=[f"{r}x{c}" for r, c in SHAPES])
def test_q_tail_bench(device, shape):
    Rb, C = shape
    b = Bench(device, Rb, C)
    pccs, outs = {}, {}
    for v in VARIANTS:
        b.t_out = b.new_out()
        b.run(b.descriptor(v))
        ttnn.synchronize_device(device)
        if _gated(v):
            pccs[v] = b.pcc()[:2]
            outs[v] = b.pcc()[2]
        else:
            pccs[v] = (float("nan"), float("nan"))
    descs = {v: b.descriptor(v) for v in VARIANTS}
    _read_ns(device)
    samples = {v: [] for v in VARIANTS}
    for r in range(ROUNDS):
        order = VARIANTS if r % 2 == 0 else VARIANTS[::-1]
        for v in order:
            for _ in range(CALLS):
                b.run(descs[v])
            ttnn.synchronize_device(device)
            samples[v] += _read_ns(device)
    lines = [f"shape Rb={Rb} C={C} NKB={NKB} sb={b.sb_h}x{b.sb_w} wdt={WDT}"]
    first = next((v for v in VARIANTS if v in outs), None)
    base = statistics.median(samples[VARIANTS[0]])
    for v in VARIANTS:
        med = statistics.median(samples[v])
        lines.append(
            f"  {v:10s} median {med:9.0f} ns  min {min(samples[v]):9.0f}  max {max(samples[v]):9.0f}  "
            f"n={len(samples[v])}  vs {VARIANTS[0]} {med - base:+7.0f} ns  pcc {pccs[v][0]:.6f} rel-rms {pccs[v][1]:.5f}"
            + (f" bitid {torch.equal(outs[v], outs[first])}" if v in outs and first else "")
        )
    with open(Path(__file__).parent / "results" / "bench.jsonl", "a") as f:
        import json

        for v in VARIANTS:
            f.write(
                json.dumps(
                    {
                        "Rb": Rb,
                        "C": C,
                        "nkb": NKB,
                        "wdt": str(WDT),
                        "variant": v,
                        "ns": statistics.median(samples[v]),
                        "pcc": pccs[v][0],
                        "rrms": pccs[v][1],
                    }
                )
                + "\n"
            )
    logger.info("\n" + "\n".join(lines))
    for v in VARIANTS:
        if _gated(v):
            assert pccs[v][0] > 0.999, f"{v}: pcc {pccs[v]}"
