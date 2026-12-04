# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""trunc_fast device timing: DEVICE KERNEL DURATION [ns], in-process (ReadDeviceProfiler), one measured launch per
(case, variant) after one warm-up launch that is value-checked against torch; the variant order is reversed with
TRUNC_PERF_REVERSE=1.

suite "iso":   one core, one tile, the truncation applied R times: (t[R] - t[1]) / (R - 1) = SFPU ns per tile, with the
               init hoisted ("hoisted") and re-run per tile ("reinit", as the trunc_wrap* chains re-init per block).
suite "bench": compute-only, input / output sharded in L1 (no reader / writer) -> unpack + truncation + pack per core.
suite "op":    the op's own program (DRAM interleaved, its reader / writer / work split) with the compute kernel swapped.
Perf is reported, never asserted.
Run: CHIP=N scripts/run_safe_pytest.sh <this file> --import-mode=prepend -k <suite>
"""

import os

os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")
os.environ.setdefault("TT_METAL_PROFILER_CPP_POST_PROCESS", "1")
os.environ.setdefault("TT_METAL_LOGGER_LEVEL", "error")

import json
import socket
import sys
from pathlib import Path

import pytest
import ttnn
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent))
import trunc_bench  # noqa: E402
from test_trunc_correctness import _check  # noqa: E402

RESULTS = Path(__file__).parent / "results"
_KEY = "DEVICE KERNEL DURATION [ns]"

_ALL = list(trunc_bench.VARIANTS.values())
VARIANTS = [v for v in os.environ.get("TRUNC_PERF_VARIANTS", ",".join(_ALL)).split(",") if v]
if os.environ.get("TRUNC_PERF_REVERSE") == "1":
    VARIANTS = VARIANTS[::-1]
TAG = os.environ.get("TRUNC_PERF_TAG", "run")

# (name, src, dst, shape)
OP_CASES = {
    "focus": [
        ("op_2x3x64x512_bf16_i32", "bfloat16", "int32", (2, 3, 64, 512)),
        ("op_2x3x64x512_bf16_i64", "bfloat16", "int64", (2, 3, 64, 512)),
        ("op_2x3x64x512_f32_i32", "float32", "int32", (2, 3, 64, 512)),
    ],
    "domain": [
        ("op_2x3x64x512_bf16_i16", "bfloat16", "int16", (2, 3, 64, 512)),
        ("op_2x3x64x512_f32_i8", "float32", "int8", (2, 3, 64, 512)),
        ("op_1x128x1024_bf16_i32", "bfloat16", "int32", (1, 128, 1024)),
        ("op_1x128x3072_bf16_i32", "bfloat16", "int32", (1, 128, 3072)),
        ("op_1x1x2048x2048_bf16_i32", "bfloat16", "int32", (1, 1, 2048, 2048)),
        ("op_1x1x2048x2048_f32_i32", "float32", "int32", (1, 1, 2048, 2048)),
    ],
}
_sel = os.environ.get("TRUNC_PERF_CASES")
if _sel:
    OP_CASES = {k: [c for c in v if c[0] in _sel.split(",")] for k, v in OP_CASES.items()}
# (name, src, cores, tiles_per_core, block_tiles)
BENCH_CASES = [
    ("bench_1c_64t_b1_bf16", "bfloat16", 1, 64, 1),
    ("bench_1c_64t_b4_bf16", "bfloat16", 1, 64, 4),
    ("bench_1c_64t_b1_f32", "float32", 1, 64, 1),
    ("bench_64c_2t_b1_bf16", "bfloat16", 64, 2, 1),
]
ISO_REPS = int(os.environ.get("TRUNC_ISO_REPS", "257"))


def _read_ns(device):
    ttnn.ReadDeviceProfiler(device)
    total, found = 0.0, False
    for programs in (ttnn.get_latest_programs_perf_data() or {}).values():
        for program in programs:
            entry = (getattr(program, "program_analyses_results", None) or {}).get(_KEY)
            if entry is not None:
                total += float(entry.duration)
                found = True
    return total if found else None


def _measure(device, fn):
    ttnn.synchronize_device(device)
    _read_ns(device)  # flush: the window then holds exactly this launch
    out = fn()
    ttnn.synchronize_device(device)
    return _read_ns(device), out


def _make_x(src, shape, seed=5):
    import torch  # local: no module-level torch import under ttnn/

    g = torch.Generator().manual_seed(seed)
    x = torch.randn(shape, generator=g) * torch.exp2(torch.randint(-4, 24, shape, generator=g).float())
    return x.clamp(-(2.0**31), 2.0**31 - 128).to(torch.float32 if src == "float32" else torch.bfloat16)


def _save(suite, rows, header):
    RESULTS.mkdir(exist_ok=True)
    arch = header["arch"]
    (RESULTS / f"perf_{suite}_{TAG}.json").write_text(
        json.dumps({"box": socket.gethostname(), "arch": arch, "order": VARIANTS, "rows": rows}, indent=1)
    )


def _report(suite, rows, arch, key="ns"):
    by_case = {}
    for r in rows:
        by_case.setdefault(r["case"], {})[r["variant"]] = r[key]
    lines = [f"trunc_fast {suite}  box={socket.gethostname()} arch={arch}  order={','.join(VARIANTS)}  tag={TAG}"]
    for case, d in by_case.items():
        base = d.get("baseline")
        cells = "  ".join(
            f"{v}={d[v]:.1f}" + (f"({base / d[v]:.2f}x)" if base and v != "baseline" and d[v] else "") for v in d
        )
        lines.append(f"  {case:28s} {cells}")
    logger.info("\n" + "\n".join(lines))


@pytest.mark.parametrize("which", ["focus", "domain"])
def test_op(device, which):
    arch = str(device.arch()).split(".")[-1]
    rows = []
    for name, src, dst, shape in OP_CASES[which]:
        x = _make_x(src, shape)
        x_dev = ttnn.from_torch(
            x,
            dtype=trunc_bench.TTNN_DT[src],
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        wrap = {"int16": (16, True), "int8": (8, True), "uint8": (8, False)}.get(dst)
        for variant in VARIANTS:
            out = trunc_bench.run_op(x_dev, device, src=src, dst=dst, variant=variant)  # warm-up + value check
            _check(ttnn.to_torch(out), x, f"{name} {variant}", wrap=wrap)
            ns, _ = _measure(device, lambda: trunc_bench.run_op(x_dev, device, src=src, dst=dst, variant=variant))
            rows.append({"case": name, "variant": variant, "ns": ns})
    _save(f"op_{which}", rows, {"arch": arch})
    _report(f"op_{which}", rows, arch)


def test_bench(device):
    arch = str(device.arch()).split(".")[-1]
    rows = []
    for name, src, cores, tpc, block in BENCH_CASES:
        x = _make_x(src, (cores * tpc * 32, 32))
        for variant in VARIANTS:
            for measured in (False, True):
                xt, out, _ = trunc_bench.bench_tensors(x, device, src=src, num_cores=cores)
                desc = trunc_bench.bench_descriptor(
                    xt, out, src=src, variant=variant, tiles_per_core=tpc, num_cores=cores, block_tiles=block
                )
                ns, res = _measure(device, lambda: ttnn.generic_op([xt, out], desc))
                if not measured:
                    _check(ttnn.to_torch(res), x, f"{name} {variant}")
            rows.append({"case": name, "variant": variant, "ns": ns, "ns_per_tile": ns / tpc})
    _save("bench", rows, {"arch": arch})
    _report("bench", rows, arch, key="ns_per_tile")


@pytest.mark.parametrize("src", ["bfloat16", "float32"])
def test_iso(device, src):
    arch = str(device.arch()).split(".")[-1]
    x = _make_x(src, (32, 32), seed=3)
    x_dev = ttnn.from_torch(
        x,
        dtype=trunc_bench.TTNN_DT[src],
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=trunc_bench.iso_sharded_cfg(),
    )
    rows = []
    for mode in ("hoisted", "reinit"):
        for variant in VARIANTS:
            reinit = mode == "reinit"
            t1, out1 = _measure(
                device, lambda: trunc_bench.run_iso(x_dev, device, src=src, variant=variant, reps=1, reinit=reinit)
            )
            _check(ttnn.to_torch(out1), x, f"iso {src} {mode} {variant}")
            tr, _ = _measure(
                device,
                lambda: trunc_bench.run_iso(x_dev, device, src=src, variant=variant, reps=ISO_REPS, reinit=reinit),
            )
            per = (tr - t1) / (ISO_REPS - 1)
            rows.append({"case": f"iso_{src}_{mode}", "variant": variant, "ns": per, "t1": t1, "tR": tr})
    _save(f"iso_{src}", rows, {"arch": arch})
    _report(f"iso_{src} (SFPU ns / tile, R={ISO_REPS})", rows, arch)
