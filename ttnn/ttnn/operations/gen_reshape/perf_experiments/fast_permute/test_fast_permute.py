# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""fast_permute bake-off: gen_reshape's image-path permute stage in isolation.

Run (from the tt-metal root):
    FP_PATTERNS=fr8_37 FP_VARIANTS=base,batch scripts/run_safe_pytest.sh --run-all \
        ttnn/ttnn/operations/gen_reshape/perf_experiments/fast_permute/test_fast_permute.py

Each (pattern, variant) is one program on one core: both DM RISCs run a mover (own staging / list / image), each
repeating the permute REPS times inside a "pf.perm" zone. Reported: median pf.perm zone ns per mover (over both
RISCs and reps 2..REPS) and DEVICE KERNEL DURATION. Correctness: the image must equal the host-computed gather
bit for bit (both movers).
"""

import os
from pathlib import Path

_HERE = Path(__file__).parent
os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")
os.environ.setdefault("TT_METAL_PROFILER_CPP_POST_PROCESS", "1")
os.environ["TT_METAL_PROFILER_DIR"] = str(_HERE / "profiler")
os.environ.pop("TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES", None)

import csv
import random
import statistics

import numpy as np
import pytest
import importlib

torch = importlib.import_module("torch")  # ttnn tree: no global torch import (pre-commit)
import ttnn

KERNEL = _HERE / "kernels" / "permute_bench.cpp"
REPS = int(os.environ.get("FP_REPS", "12"))
VARIANT_IDS = {
    "base": 0,
    "batch": 1,
    "swp": 2,
    "noc": 3,
    "noctrid": 4,
    "hybrid": 5,
    "batch2": 6,
    "nocraw": 7,
    "nocraw_trid": 8,
    "interleave": 9,
    "nocraw_pf": 10,
    "noc_pf": 11,
}
NOC_SHARE8 = int(os.environ.get("FP_NOC_SHARE8", "4"))
STORE_BARRIER = int(os.environ.get("FP_STORE_BARRIER", "0"))  # 0: store left in flight, like the op

# pattern -> (kind, elem bytes, entry bytes (fixed) or None, num copies)
PATTERNS = {
    "fr8_37": ("fixed", 2, 32, 37),  # lcm: bf16 face-rows, ~37 per mover block
    "fr8_128": ("fixed", 2, 32, 128),  # larger bf16 block
    "fr16_37": ("fixed", 4, 64, 37),  # fp32 / int32 face-rows
    "fr4_37": ("fixed", 2, 16, 37),  # bfloat8_b face-rows (16 mantissa bytes)
    "er32_64": ("var32", 2, None, 64),  # bf16 element runs, word-aligned
    "er16_64": ("var16", 2, None, 64),  # bf16 element runs, 2-byte phase (16-bit path)
}


def _pattern(name, seed):
    kind, elem, eb, n = PATTERNS[name]
    rng = random.Random(seed)
    if kind == "fixed":
        rows = max(2 * n, 64)
        stage_bytes = rows * eb
        srcs = [r * eb for r in rng.sample(range(rows), n)]
        lens = [eb] * n
        dsts = [i * eb for i in range(n)]
        fixed_words = eb // 4
    else:
        stage_bytes = 8192
        step = 4 if kind == "var32" else 2
        choices = [8, 12, 16, 20, 24, 28] if kind == "var32" else [2, 6, 10, 14, 18, 30]
        lens = [rng.choice(choices) for _ in range(n)]
        srcs = [rng.randrange(0, stage_bytes - 64, step) for _ in range(n)]
        dsts, off = [], 0
        for ln in lens:
            dsts.append(off)
            off += ln
        fixed_words = 0
    total = dsts[-1] + lens[-1]
    image_bytes = (total + 63) // 64 * 64
    return dict(
        elem=elem,
        fixed_words=fixed_words,
        n=n,
        stage_bytes=stage_bytes,
        image_bytes=image_bytes,
        total=total,
        srcs=srcs,
        dsts=dsts,
        lens=lens,
    )


def _u32_tensor(device, arr2d):
    t = torch.from_numpy(arr2d.view(np.int32).copy())
    return ttnn.from_torch(
        t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


_RAW_OFFSET = 0


def _read_profile(device):
    global _RAW_OFFSET
    ttnn.ReadDeviceProfiler(device)
    path = Path(os.environ["TT_METAL_PROFILER_DIR"]) / ".logs/profile_log_device.csv"
    with path.open() as f:
        if path.stat().st_size < _RAW_OFFSET:
            _RAW_OFFSET = 0
        f.seek(_RAW_OFFSET)
        lines = f.readlines()
        _RAW_OFFSET = f.tell()
    freq = 1350.0
    starts, zones, kern = {}, [], {}
    for line in lines:
        if "CHIP_FREQ[MHz]:" in line:
            freq = float(line.split("CHIP_FREQ[MHz]:")[1].split(",")[0])
            continue
        r = [v.strip() for v in line.split(",")]
        if len(r) < 12 or r[11] not in ("ZONE_START", "ZONE_END"):
            continue
        key = (r[1], r[2], r[3], r[7], r[10])
        t = int(r[5])
        if r[10].endswith("-KERNEL"):
            k = kern.setdefault(r[7], [1 << 62, 0])
            if r[11] == "ZONE_START":
                k[0] = min(k[0], t)
            else:
                k[1] = max(k[1], t)
        if r[10] == "pf.perm":
            if r[11] == "ZONE_START":
                starts[key] = t
            elif key in starts:
                zones.append((r[3], (t - starts.pop(key)) * 1000 / freq))
    kdur = [(e - s) * 1000 / freq for s, e in kern.values()]
    return zones, kdur


def run_variant(device, pat, variant):
    p = pat
    rng = np.random.default_rng(1234)
    movers = 2
    stage = rng.integers(0, 2**32, size=(movers, p["stage_bytes"] // 4), dtype=np.uint64).astype(np.uint32)
    list_words = 2 * (p["n"] + 4) + 14  # + the prefetch slot, padded to a 64-B multiple
    list_words = (list_words + 15) // 16 * 16
    lst = np.zeros((movers, list_words), dtype=np.uint32)
    for i in range(p["n"]):
        lst[:, 2 * i] = p["srcs"][i]
        lst[:, 2 * i + 1] = (p["dsts"][i] << 8) | p["lens"][i]
    out = np.zeros((movers, p["image_bytes"] // 4), dtype=np.uint32)
    t_stage, t_list, t_out = _u32_tensor(device, stage), _u32_tensor(device, lst), _u32_tensor(device, out)

    core = ttnn.CoreCoord(0, 0)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])

    def cb(idx, size):
        return ttnn.CBDescriptor(
            total_size=size,
            core_ranges=crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.uint32, page_size=size)],
        )

    cbs, kernels = [], []
    procs = [(ttnn.ReaderConfigDescriptor(), (0, 1, 2)), (ttnn.WriterConfigDescriptor(), (3, 4, 5))]
    for m, (cfg, ids) in enumerate(procs):
        cbs += [cb(ids[0], p["stage_bytes"]), cb(ids[1], list_words * 4), cb(ids[2], p["image_bytes"])]
        ct = [
            VARIANT_IDS[variant],
            p["elem"],
            p["fixed_words"],
            REPS,
            p["stage_bytes"],
            list_words * 4,
            p["image_bytes"],
            ids[0],
            ids[1],
            ids[2],
            NOC_SHARE8,
            STORE_BARRIER,
        ]
        for t in (t_stage, t_list, t_out):
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        rt = ttnn.RuntimeArgs()
        rt[core.x][core.y] = [t_stage.buffer_address(), t_list.buffer_address(), t_out.buffer_address(), m, p["n"]]
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL), core_ranges=crs, compile_time_args=ct, runtime_args=rt, config=cfg
            )
        )
    desc = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    ttnn.synchronize_device(device)
    _read_profile(device)  # flush older records
    ttnn.generic_op([t_stage, t_list, t_out], desc)
    ttnn.synchronize_device(device)
    zones, kdur = _read_profile(device)
    got = ttnn.to_torch(t_out).numpy().view(np.uint32)

    # Correctness: byte-exact gather.
    sb = stage.view(np.uint8).reshape(movers, -1)
    gb = got.view(np.uint8).reshape(movers, -1)
    ok = True
    for m in range(movers):
        exp = np.zeros(p["total"], dtype=np.uint8)
        for s, d, ln in zip(p["srcs"], p["dsts"], p["lens"]):
            exp[d : d + ln] = sb[m, s : s + ln]
        ok &= bool(np.array_equal(gb[m, : p["total"]], exp))
    # Drop rep 1 per RISC (first zone record of each RISC).
    per_risc = {}
    for risc, ns in zones:
        per_risc.setdefault(risc, []).append(ns)
    vals = [v for lst_ in per_risc.values() for v in lst_[1:]]
    return ok, statistics.median(vals) if vals else None, (max(vals) if vals else None), kdur


def test_fast_permute(device):
    pats = os.environ.get("FP_PATTERNS", "fr8_37").split(",")
    variants = os.environ.get("FP_VARIANTS", "base,batch").split(",")
    lines = []
    all_ok = True
    for pn in pats:
        pat = _pattern(pn, seed=7)
        for v in variants:
            if PATTERNS[pn][0] != "fixed" and v not in ("base", "batch"):
                continue
            if v == "swp" and pat["fixed_words"] > 8:
                continue
            ok, med, mx, kdur = run_variant(device, pat, v)
            all_ok &= ok
            lines.append(
                f"FP_RESULT pattern={pn} variant={v} ok={ok} perm_med_ns={med:.0f} perm_max_ns={mx:.0f} "
                f"sb={STORE_BARRIER} per_copy_ns={med / pat['n']:.1f} kernel_ns={kdur[0] if kdur else -1:.0f} reps={REPS}"
            )
            print(lines[-1], flush=True)
    rep = _HERE / "logs"
    rep.mkdir(exist_ok=True)
    with open(rep / "results.txt", "a") as f:
        f.write("\n".join(lines) + "\n")
    assert all_ok, "a variant produced a wrong image"
