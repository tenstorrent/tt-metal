# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Device perf of the e4m3_lean_sfpu variants (in-process device profiler; perf is measured, never asserted).

test_sfpu_zone:  MATH-thread SFPU ns per 32x32 tile of one E4m3V call (single core, DEST seeded once, `reps` calls
                 inside a DeviceZoneScopedN; TRISC_1 zone / reps). "none" = empty loop.
test_op_cells:   DEVICE KERNEL DURATION [ns] of the whole op (variant swapped in) on the focus cell and the domain
                 sweep, one fresh run per (cell, variant) after an unmeasured compile run; E4M3_ROUND=k rotates the
                 variant order so repeated rounds alternate positions.

    E4M3_VARIANTS=op,base,magic  E4M3_CELLS=focus|sweep|all  scripts/run_safe_pytest.sh <this file> --import-mode=prepend
"""

import os

os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")
os.environ.setdefault("TT_METAL_PROFILER_CPP_POST_PROCESS", "1")
os.environ.setdefault("TT_METAL_LOGGER_LEVEL", "error")

import statistics
import sys
from pathlib import Path

import ttnn
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e4m3_bench import (  # noqa: E402
    VARIANTS,
    ZONE_NAME,
    reference,
    run_f8,
    run_zone,
    selected_variants,
    to_device,
    zone_input,
)

_DEVICE_CSV = os.path.join(os.environ.get("TT_METAL_HOME", "."), "generated/profiler/.logs/profile_log_device.csv")


def _csv_size(path):
    return os.path.getsize(path) if os.path.exists(path) else 0


def _zone_ns(offset):
    """{risc: median ns} of ZONE_NAME in rows appended after `offset`."""
    with open(_DEVICE_CSV, "rb") as f:
        header = f.readline().decode()
        f.readline()
        if f.tell() < offset:
            f.seek(offset)
        lines = f.read().decode().splitlines()
    freq = 1000.0
    for part in header.split(","):
        if "CHIP_FREQ" in part:
            freq = float(part.split(":")[1])
    starts, ends = {}, {}
    for ln in lines:
        r = [c.strip() for c in ln.split(",")]
        if len(r) < 12 or r[10] != ZONE_NAME:
            continue
        (starts if r[11] == "ZONE_START" else ends).setdefault(r[3], []).append(int(r[5]))
    out = {}
    for risc, s in starts.items():
        e = ends.get(risc, [])
        d = [(b - a) * 1000.0 / freq for a, b in zip(sorted(s), sorted(e))]
        if d:
            out[risc] = statistics.median(d)
    return out, freq


def test_sfpu_zone(device):
    import torch  # local: no module-level torch import under ttnn/

    reps = int(os.environ.get("E4M3_REPS", "64"))
    torch.manual_seed(3)
    x = (torch.randn(32, 32) * torch.exp2(torch.randint(-12, 9, (32, 32)).float())).clamp(-464, 464)
    x_dev = zone_input(device, x)
    rows = []
    for v in (None,) + selected_variants(tuple(VARIANTS)):
        out = run_zone(x_dev, v, 1)  # compile + correctness at reps=1
        if v is not None:
            got = ttnn.to_torch(out).to(torch.float32)
            assert torch.equal(got, reference(x)), f"zone bench {v}: wrong values"
        run_zone(x_dev, v, reps)
        ttnn.synchronize_device(device)
        ttnn.ReadDeviceProfiler(device)
        off = _csv_size(_DEVICE_CSV)
        run_zone(x_dev, v, reps)
        ttnn.synchronize_device(device)
        ttnn.ReadDeviceProfiler(device)
        z, freq = _zone_ns(off)
        math_ns = z.get("TRISC_1", float("nan")) / reps
        rows.append((v or "none", math_ns, math_ns * freq / 1000.0))
    logger.info(f"SFPU zone (single tile, reps={reps}, clock {freq:.0f} MHz): ns / tile, cycles / tile, cycles / row")
    for name, ns, cyc in rows:
        logger.info(f"  {name:12s} {ns:8.1f} ns  {cyc:7.1f} cyc  {cyc / 32:6.2f} cyc/row")


CELLS = {
    "focus": [((2, 3, 64, 512), "bfloat16"), ((2, 3, 64, 512), "float32"), ((2, 3, 64, 512), "int32")],
    "sweep": [
        ((1, 128, 3072), "bfloat16"),
        ((1, 128, 3072), "float32"),
        ((1, 128, 3072), "int32"),
        ((1, 1, 2048, 2048), "bfloat16"),
        ((1, 1, 2048, 2048), "float32"),
        ((1, 1, 2048, 2048), "int32"),
        ((3, 50, 200), "bfloat16"),
        ((3, 50, 200), "float32"),
        ((3, 50, 200), "int32"),
    ],
}


def _input(shape, src):
    import torch  # local: no module-level torch import under ttnn/

    g = torch.Generator().manual_seed(0)
    if src == "int32":
        return (torch.exp2(torch.empty(shape, dtype=torch.float64).uniform_(0, 8.86, generator=g)).floor()).to(
            torch.int32
        )
    m = torch.exp2(torch.empty(shape, dtype=torch.float64).uniform_(-14, 8.86, generator=g))
    s = torch.where(torch.rand(shape, generator=g) < 0.5, -1.0, 1.0).to(torch.float64)
    return (m * s).clamp(-464, 464).to(torch.float32)


def _kernel_ns(device, fn):
    ttnn.synchronize_device(device)
    ttnn.ReadDeviceProfiler(device)
    fn()
    ttnn.synchronize_device(device)
    ttnn.ReadDeviceProfiler(device)
    total = 0
    for _chip, programs in ttnn.get_latest_programs_perf_data().items():
        for p in programs:
            r = p.program_analyses_results.get("DEVICE KERNEL DURATION [ns]")
            if r is not None:
                total = max(total, int(r.duration))
    return total


def test_op_cells(device):
    import torch  # local: no module-level torch import under ttnn/

    which = os.environ.get("E4M3_CELLS", "focus")
    cells = CELLS["focus"] + CELLS["sweep"] if which == "all" else CELLS[which]
    variants = list(selected_variants(("op",) + tuple(VARIANTS)))
    rnd = int(os.environ.get("E4M3_ROUND", "0"))
    order = variants[rnd % len(variants) :] + variants[: rnd % len(variants)]
    if rnd % 2:
        order = order[::-1]
    results = {}
    for shape, src in cells:
        x = _input(shape, src).to({"bfloat16": torch.bfloat16, "float32": torch.float32, "int32": torch.int32}[src])
        x_dev = to_device(x, src, device)
        exp = reference(x)
        for v in order:  # compile + correctness (unmeasured)
            got = ttnn.to_torch(run_f8(x_dev, src, v)).reshape(shape).to(torch.float32)
            assert torch.equal(got, exp), f"{shape} {src} {v}: wrong values"
        for v in order:
            results[(shape, src, v)] = _kernel_ns(device, lambda: run_f8(x_dev, src, v))
    logger.info(f"DEVICE KERNEL DURATION [ns], round {rnd}, order {order}")
    for shape, src in cells:
        base = (
            results.get((shape, src, "base")) or results.get((shape, src, "op")) or results[(shape, src, variants[0])]
        )
        line = f"  {'x'.join(map(str, shape)):>14s} {src:>9s}->f8 "
        for v in variants:
            ns = results[(shape, src, v)]
            line += f" {v}={ns:7d} ({100.0 * (ns - base) / base:+5.1f}%)"
        logger.info(line)
