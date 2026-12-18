# SPDX-License-Identifier: Apache-2.0
"""Per-program launch overhead probe: near-empty programs on all 110 cores, traced back to back.

Variants: kernel groups (distinct binaries), binary padding per RISC, CBs per core, runtime args per core.
Prints traced us per program (same program x NREP, and two programs alternating) and the device span
(first start -> last end stamp) on chip 0. Env: NREP (default 50).
"""
import os
import sys
import time

import numpy as np

import ttnn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from tt.fused.common import CBAlloc, core, crs, open_q4_mesh, ts_read, ts_tensor  # noqa: E402

from models.demos.deepseek_v3_b1.unified_kernel_descriptor import (  # noqa: E402
    PerCoreRuntimeArgsDescriptor,
    UnifiedCompileTimeCoreDescriptor,
    UnifiedKernelDescriptor,
)

KSRC = "models/autoports/qwen_qwen4_35b_a3b/kernels/probe_launch.cpp"
GHZ = 1.35

# name: (groups, pad words per RISC, CBs per core, rt args per core)
CASES = {
    "base": (1, 0, 1, 1),
    "g8": (8, 0, 1, 1),
    "g110": (110, 0, 1, 1),
    "g8_rows": (-8, 0, 1, 1),
    "g2": (2, 0, 1, 1),
    "pad8k": (1, 2048, 1, 1),
    "g8_pad8k": (8, 2048, 1, 1),
    "g8_pad12k": (8, 3072, 1, 1),
    "g8_pad24k": (8, 6144, 1, 1),
    "cb60": (1, 0, 60, 1),
    "rta200": (1, 0, 1, 200),
    "gdn_like": (8, 3072, 60, 60),
    "fused_like": (14, 5600, 64, 120),
    "rows_one_range": (0, 0, 1, 1),
}


def build(md, t_ts, groups, padw, ncb, nrta, salt):
    cores = [core(i) for i in range(110)]
    cr = crs(cores)
    if groups == 0:  # the whole grid as one rectangle (the other cases list 110 single-core ranges, as the layers do)
        cr = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(10, 9))])
        groups = 1
    cb = CBAlloc(cr)
    cb.add("ts", "bf16", 2)
    for i in range(ncb - 1):
        cb.add(f"x{i}", "bf16", 2)
    named = [("cb_ts", 0), ("padw", padw), ("salt", salt)]
    if groups < 0:  # -n: n groups of whole rows, each one rectangle
        groups = -groups
        grp_d = [
            UnifiedCompileTimeCoreDescriptor(
                "grp",
                ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, g), ttnn.CoreCoord(10, g))]),
                g,
                0,
            )
            for g in range(1, groups)
        ]
    else:
        grp_d = [
            UnifiedCompileTimeCoreDescriptor("grp", crs([c for i, c in enumerate(cores) if i % groups == g]), g, 0)
            for g in range(1, groups)
        ]
    if groups == 1:
        grp_d = [UnifiedCompileTimeCoreDescriptor("grp", crs(cores[:1]), 0, 0)]
    rt = [(c, [i] + [0] * (nrta - 1)) for i, c in enumerate(cores)]
    common = [t_ts.buffer_address(), 0, 0]
    ukd = UnifiedKernelDescriptor(
        kernel_source=KSRC,
        core_ranges=cr,
        ncrisc_named_compile_time_args=named,
        brisc_named_compile_time_args=named,
        trisc_named_compile_time_args=named,
        ncrisc_common_runtime_args=common,
        brisc_common_runtime_args=common,
        trisc_common_runtime_args=common,
        trisc_compute_config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True),
        unified_compile_time_core_descriptors=grp_d,
        per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(ncrisc_args=rt, brisc_args=rt, trisc_args=rt),
        noc_mode=ttnn.NOC_MODE.DM_DYNAMIC_NOC,
    )
    kr = ukd.get_kernel_descriptors()
    prog = ttnn.ProgramDescriptor(kernels=kr.kernels, cbs=cb.descs, semaphores=[])
    mpd = ttnn.MeshProgramDescriptor()
    for col in range(2):
        coord = ttnn.MeshCoordinate(0, col)
        mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
    return mpd


def timed(md, fs, nrep):
    tr = ttnn.begin_trace_capture(md, cq_id=0)
    for _ in range(nrep):
        for f in fs:
            f()
    ttnn.end_trace_capture(md, tr, cq_id=0)
    ttnn.execute_trace(md, tr, cq_id=0, blocking=True)
    t0 = time.time()
    ttnn.execute_trace(md, tr, cq_id=0, blocking=True)
    dt = (time.time() - t0) / (nrep * len(fs)) * 1e6
    ttnn.release_trace(md, tr)
    return dt


def main():
    nrep = int(os.environ.get("NREP", "50"))
    md = open_q4_mesh()
    try:
        t_ts = ts_tensor(md)
        io = [t_ts, t_ts]
        for name in os.environ.get("CASES", ",".join(CASES)).split(","):
            g, p, c, r = CASES[name]
            a = build(md, t_ts, g, p, c, r, 0)
            b = build(md, t_ts, g, p, c, r, 1)
            fa = lambda: ttnn.generic_op(io, a)
            fb = lambda: ttnn.generic_op(io, b)
            fa()
            fb()
            ttnn.synchronize_device(md)
            ts = ts_read(t_ts, md)
            spans = []
            for ch in range(2):
                st = ts[ch, :, :, 0].astype(np.float64)
                en = ts[ch, :, :, 1].astype(np.float64)
                spans.append((en.max() - st.min()) / GHZ / 1e3)
            same = timed(md, [fa], nrep)
            alt = timed(md, [fa, fb], nrep)
            print(
                f"CASE {name:10s} groups={g:3d} pad={p*4//1024:2d}KB/RISC cbs={c:2d} rta={r:3d}: same {same:6.2f} us/prog, "
                f"alternating {alt:6.2f} us/prog, device span chip0 {spans[0]:.2f} chip1 {spans[1]:.2f} us",
                flush=True,
            )
    finally:
        ttnn.close_mesh_device(md)


if __name__ == "__main__":
    main()
