# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""lean_pack_compute bake-off (in-process A/B of compute-kernel variants of gen_typecast).

Every variant = the op's own program descriptor (create_program_descriptor) built with KERNEL_DIR pointed at
kernels_<variant>/ of this dir (only gen_typecast_compute.cpp differs from kernels_base = copy of the op's kernels).
Correctness: every variant's output bit-identical to base; base bit-identical to torch for bf16->fp32.
Perf: kernel span per program from the device profiler log (min start .. max end over cores), median of
launches 2..N. Reported, never asserted.

Env: LPC_CASES, LPC_VARIANTS (comma; first must be base), LPC_LAUNCHES (12), LPC_REVERSE=1, LPC_REPORT (append).
Run: scripts/run_safe_pytest.sh ttnn/ttnn/operations/gen_typecast/perf_experiments/lean_pack_compute/test_lpc.py
"""

import os

os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")
os.environ.setdefault("TT_METAL_PROFILER_CPP_POST_PROCESS", "1")
os.environ.pop("TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES", None)

import importlib as _importlib
import statistics
from collections import defaultdict
from pathlib import Path

import ttnn
from ttnn.operations.gen_typecast import gen_typecast_program_descriptor as pd

torch = _importlib.import_module("torch")

HERE = Path(__file__).resolve().parent
BF16, F32, BF8B, I32 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b, ttnn.int32
DRAM = ttnn.DRAM_MEMORY_CONFIG

CASES = {
    "Q2198": ((1, 31, 12), BF16, F32),
    "Q2207": ((1, 77, 12), BF16, F32),
    "Q2213": ((1, 129, 12), BF16, F32),
    "Q2197": ((1, 1, 31, 256), BF16, BF8B),
    "Q2194": ((1, 1, 64, 256), BF16, BF8B),
    "Q2206": ((1, 1, 77, 256), BF16, BF8B),
    "Q2212": ((1, 1, 129, 256), BF16, BF8B),
    "Q2218": ((1, 1, 4096, 256), BF16, BF8B),
    "Q2185": ((16, 4096, 12), BF16, F32),
    # domain cells: other arms through the same compute kernel (SFPU arms, whole-tile and split regimes)
    "S_f32_bf16": ((1, 2, 100, 140), F32, BF16),
    "S_bf16_i32": ((2, 300, 20), BF16, I32),
    "S_i32_bf16": ((2, 300, 12), I32, BF16),
    "S_f32_bf8b": ((1, 1, 129, 256), F32, BF8B),
    "S_bf16_i32_1t": ((1, 31, 12), BF16, I32),  # split regime (NF < 4)
}
FOCUS = "Q2198,Q2207,Q2197,Q2194,Q2212,Q2218,Q2185"

_RAW_OFFSET = 0
_FREQ = None


def _spans(device):
    global _RAW_OFFSET, _FREQ
    ttnn.ReadDeviceProfiler(device)
    root = Path(
        os.environ.get("TT_METAL_PROFILER_DIR", str(Path(os.environ.get("TT_METAL_HOME", ".")) / "generated/profiler"))
    )
    path = root / ".logs/profile_log_device.csv"
    if not path.exists():
        return []
    if path.stat().st_size < _RAW_OFFSET:
        _RAW_OFFSET = 0
    with path.open() as f:
        f.seek(_RAW_OFFSET)
        lines = f.readlines()
        _RAW_OFFSET = f.tell()
    progs = defaultdict(lambda: [None, None])
    marks = defaultdict(dict)  # prog -> {(x, y, name): first start cycle}
    order = []
    for line in lines:
        if "CHIP_FREQ[MHz]:" in line:
            _FREQ = float(line.split("CHIP_FREQ[MHz]:")[1].split(",")[0])
        r = [v.strip() for v in line.split(",")]
        if len(r) >= 12 and r[10] in ("LPC_RD_PUSH", "LPC_WR_GOT") and r[11] == "ZONE_START":
            marks[(r[0], r[7])].setdefault((r[1], r[2], r[10]), int(r[5]))
            continue
        if len(r) < 12 or not r[10].endswith("-KERNEL") or r[11] not in ("ZONE_START", "ZONE_END"):
            continue
        key = (r[0], r[7])
        if key not in progs:
            order.append(key)
        t = int(r[5])
        p = progs[key]
        if r[11] == "ZONE_START":
            p[0] = t if p[0] is None else min(p[0], t)
        else:
            p[1] = t if p[1] is None else max(p[1], t)
    out = []
    for k in order:
        m = marks.get(k, {})
        lat = [
            m[(x, y, "LPC_WR_GOT")] - c
            for (x, y, n), c in m.items()
            if n == "LPC_RD_PUSH" and (x, y, "LPC_WR_GOT") in m
        ]
        out.append(
            ((progs[k][1] - progs[k][0]) * 1000 / _FREQ, statistics.mean(lat) if lat else 0.0, max(lat) if lat else 0)
        )
    return out


def _input(shape, src):
    torch.manual_seed(0)
    if src == I32:
        return torch.randint(-(2**24), 2**24, shape, dtype=torch.int32)
    x = torch.randn(shape, dtype=torch.float32) * 50
    return x.to(torch.bfloat16) if src == BF16 else x


def _build(tin, out, variant):
    saved = pd.KERNEL_DIR
    pd.KERNEL_DIR = HERE / f"kernels_{variant}"
    try:
        desc, plan = pd.create_program_descriptor(tin, out, None)
    finally:
        pd.KERNEL_DIR = saved
    return desc, plan


def _run_case(device, cid, variants, launches):
    shape, src, dst = CASES[cid]
    x = _input(shape, src)
    tin = ttnn.from_torch(x, dtype=src, layout=ttnn.TILE_LAYOUT, device=device, memory_config=DRAM)
    built = {}
    for v in variants:
        out = ttnn.allocate_tensor_on_device(tin.shape, dst, ttnn.TILE_LAYOUT, device, DRAM)
        desc, plan = _build(tin, out, v)
        built[v] = (desc, out, plan)
    outs = {v: ttnn.to_torch(ttnn.generic_op([tin, built[v][1]], built[v][0])) for v in variants}
    bkey = [v for v in variants if v.startswith("base")][0]
    base = outs[bkey]
    if src == BF16 and dst == F32:
        assert torch.equal(base.float(), x.float()), f"{cid}: base != torch"
    exact = {}
    for v in variants:
        if v.startswith("abl"):
            continue
        exact[v] = torch.equal(outs[v], base)
        assert exact[v], f"{cid}: {v} != base (max diff {(outs[v].float() - base.float()).abs().max()})"
    ttnn.synchronize_device(device)
    _spans(device)
    res = {}
    for v in variants:
        desc, out, _ = built[v]
        for _ in range(launches):
            ttnn.generic_op([tin, out], desc)
            ttnn.synchronize_device(device)
        sp = _spans(device)
        assert len(sp) == launches, f"{cid} {v}: {len(sp)} programs"
        sp = sp[1:] if launches > 1 else sp
        res[v] = (
            statistics.median(s[0] for s in sp),
            statistics.median(s[1] for s in sp),
            statistics.median(s[2] for s in sp),
        )
    return res, built[bkey][2]


def test_lpc(device):
    cases = os.environ.get("LPC_CASES", FOCUS).split(",")
    variants = os.environ.get("LPC_VARIANTS", "base,raw,pe,peni,penip").split(",")
    assert variants[0].startswith("base")
    run_order = variants[::-1] if os.environ.get("LPC_REVERSE") == "1" else variants
    launches = int(os.environ.get("LPC_LAUNCHES", "12"))
    lines = [f"order={run_order} launches={launches}"]
    for cid in cases:
        r, plan = _run_case(device, cid, run_order, launches)
        b = r[variants[0]][0]  # variants[0] = the base key (display order)
        cells = [
            f"{v}={r[v][0]:.0f}"
            + ("" if v == variants[0] else f"({b / r[v][0]:.3f}x)")
            + (f"[lat {r[v][1]:.0f}/{r[v][2]:.0f}cy]" if r[v][1] else "")
            for v in variants
        ]
        tag = f"{plan.get('regime')}/c{plan.get('num_cores')}/b{plan.get('block_tiles', plan.get('faces_per_core'))}"
        lines.append(f"LPC {cid:<14} {tag:<22} " + "  ".join(cells) + "  bitexact=all")
    text = "\n".join(lines)
    print("\n" + text)
    rep = os.environ.get("LPC_REPORT")
    if rep:
        with open(rep, "a") as f:
            f.write(text + "\n")
