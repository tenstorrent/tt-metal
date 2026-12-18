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
    "gdn_roles": ("gdn", 3072, 60, 1),
    "gdn_roles_rect": ("gdn_rect", 3072, 60, 1),
    "g2_rect_halves": (-2, 0, 1, 1),
    "moe_roles": ("moe", 2048, 52, 1),
    "moe_noleader": ("moe_noleader", 2048, 52, 1),
    "moe_hc_only": ("moe_hc_only", 2048, 52, 1),
    "exp_only": ("exp_only", 2048, 52, 1),
    "gdn_noleader": ("gdn_noleader", 3072, 60, 1),
    "gdn_hc_proj": ("gdn_hc_proj", 3072, 60, 1),
    "fused_rows": (-10, 5600, 60, 1),
    "half_rows": (-10, 2800, 60, 1),
}


def rects(idx):
    """Linear core indices -> CoreRangeSet of maximal row runs merged across rows into rectangles."""
    rows = {}
    for i in sorted(set(idx)):
        rows.setdefault(i // 11, []).append(i % 11)
    runs = []
    for y, xs in sorted(rows.items()):
        a = xs[0]
        for k in range(1, len(xs) + 1):
            if k == len(xs) or xs[k] != xs[k - 1] + 1:
                runs.append([a, xs[k - 1], y, y])
                if k < len(xs):
                    a = xs[k]
    out = []
    for r in runs:
        if out and out[-1][0] == r[0] and out[-1][1] == r[1] and out[-1][3] == r[2] - 1:
            out[-1][3] = r[3]
        else:
            out.append(r)
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(a, y0), ttnn.CoreCoord(b, y1)) for a, b, y0, y1 in out])


GDN_ROLES = {
    "is_hc": list(range(64)),
    "is_leader": list(range(0, 64, 8)),
    "is_hub": [109],
    "is_proj": list(range(93)),
    "is_gdn": list(range(93, 109)),
    "is_red": list(range(99, 108)),
}


ROLE_SETS = {}


def fill_role_sets(md):
    from tt.fused import moe_layer as ml

    exp, router = ml.roles(md, 3)
    EXP = sorted(ml.lin(*v) for v in exp.values())
    RT = sorted(ml.lin(*v) for v in router.values())
    moe = {
        "is_hc": ml.HC,
        "is_leader": ml.LEAD,
        "is_mhub": [ml.MHUB],
        "is_router": RT,
        "is_hub": [ml.RHUB],
        "is_exp": EXP,
        "is_red": ml.RED,
    }
    ROLE_SETS["moe"] = moe
    ROLE_SETS["moe_noleader"] = {k: v for k, v in moe.items() if k != "is_leader"}
    ROLE_SETS["moe_hc_only"] = {"is_hc": ml.HC}
    ROLE_SETS["gdn_noleader"] = {k: v for k, v in GDN_ROLES.items() if k != "is_leader"}
    ROLE_SETS["gdn_hc_proj"] = {"is_hc": GDN_ROLES["is_hc"], "is_proj": GDN_ROLES["is_proj"]}
    ROLE_SETS["exp_only"] = {"is_exp": EXP}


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
    if isinstance(groups, str) and groups in ROLE_SETS:
        grp_d = [
            UnifiedCompileTimeCoreDescriptor(k, crs([core(i) for i in v]), 1, 0) for k, v in ROLE_SETS[groups].items()
        ]
    elif groups in ("gdn", "gdn_rect"):
        mk = rects if groups == "gdn_rect" else (lambda ix: crs([core(i) for i in ix]))
        if groups == "gdn_rect":
            cr = rects(range(110))
        grp_d = [UnifiedCompileTimeCoreDescriptor(k, mk(v), 1, 0) for k, v in GDN_ROLES.items()]
    elif groups < 0:  # -n: n groups of whole rows, each one rectangle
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
    named = named + [("grp", 0)] if isinstance(groups, str) else named
    rt = [(c, [i] + [0] * (nrta - 1)) for i, c in enumerate(cores)]
    common = [t_ts.buffer_address(), int(float(os.environ.get("BUSY_US", "0")) * 1350), 0]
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
        fill_role_sets(md)
        io = [t_ts, t_ts]
        for name in os.environ.get("CASES", ",".join(CASES)).split(","):
            g, p, c, r = CASES[name]
            if r > 1:
                print(f"CASE {name}: skipped (per-core RTA count probe needs a fixed-size arg map)", flush=True)
                continue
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
                f"CASE {name:14s} groups={g!s:>8} pad={p*4//1024:2d}KB/RISC cbs={c:2d} rta={r:3d}: same {same:6.2f} us/prog, "
                f"alternating {alt:6.2f} us/prog, device span chip0 {spans[0]:.2f} chip1 {spans[1]:.2f} us",
                flush=True,
            )
    finally:
        ttnn.close_mesh_device(md)


if __name__ == "__main__":
    main()
