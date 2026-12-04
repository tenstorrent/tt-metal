# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""fuse_i2f_round device timing: DEVICE KERNEL DURATION [ns], in-process (ReadDeviceProfiler), one run per
(case, variant); FUSE_PERF_REVERSE=1 runs the variants in reverse order (alternate A B / B A between runs).

suite "bench": compute-only, input / output sharded in L1 (no reader / writer) -> unpack + SFPU + pack per core.
suite "op":    the op's own program (DRAM interleaved, its reader / writer / work split) with the compute kernel swapped.
Every run is also checked against torch (exact for the exact-claimed variants). Perf is reported, never asserted.
Env: FUSE_PERF_VARIANTS=a,b,...  FUSE_PERF_CASES=name,...  FUSE_PERF_TAG=<tag> (results/perf_<suite>_<tag>.json)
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
import fuse_bench  # noqa: E402

RESULTS = Path(__file__).parent / "results"
_KEY = "DEVICE KERNEL DURATION [ns]"

# (name, dst, shape)  — op harness
OP_CASES = [
    ("op_3x50x200_bf16", "bfloat16", (3, 50, 200)),  # focus: 42 tiles, 1 tile / core, latency-bound
    ("op_3x50x200_f8", "float8_e4m3fn", (3, 50, 200)),
    ("op_2x3x64x512_bf16", "bfloat16", (2, 3, 64, 512)),  # 192 tiles, DRAM-bound
    ("op_2x3x64x512_f8", "float8_e4m3fn", (2, 3, 64, 512)),
    ("op_1x32x32_bf16", "bfloat16", (1, 32, 32)),  # 1 tile, 1 core
    ("op_1x128x1024_bf16", "bfloat16", (1, 128, 1024)),  # 128 tiles
    ("op_1x1x2048x2048_bf16", "bfloat16", (1, 1, 2048, 2048)),  # 4096 tiles, multi-block cores
    ("op_1x1x2048x2048_f8", "float8_e4m3fn", (1, 1, 2048, 2048)),
]
# (name, dst, (cores, tiles_per_core), block_tiles)  — compute-only bench
BENCH_CASES = [
    ("bench_1c_64t_b1_bf16", "bfloat16", (1, 64), 1),
    ("bench_1c_64t_b4_bf16", "bfloat16", (1, 64), 4),
    ("bench_64c_1t_b1_bf16", "bfloat16", (64, 1), 1),
    ("bench_1c_64t_b1_f8", "float8_e4m3fn", (1, 64), 1),
    ("bench_1c_64t_b4_f8", "float8_e4m3fn", (1, 64), 4),
    ("bench_64c_1t_b1_f8", "float8_e4m3fn", (64, 1), 1),
]
_sel = os.environ.get("FUSE_PERF_CASES")
if _sel:
    OP_CASES = [c for c in OP_CASES if c[0] in _sel.split(",")]
    BENCH_CASES = [c for c in BENCH_CASES if c[0] in _sel.split(",")]
_vsel = os.environ.get("FUSE_PERF_VARIANTS")


def _variants(dst):
    vs = [v for v in fuse_bench.BY_DST[dst] if not _vsel or v in _vsel.split(",")]
    return vs[::-1] if os.environ.get("FUSE_PERF_REVERSE") == "1" else vs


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


def _make_x(dst, shape, seed):
    import torch  # local: no module-level torch import under ttnn/

    g = torch.Generator().manual_seed(seed)
    if dst == "bfloat16":
        return torch.randint(-(1 << 31), (1 << 31) - 1, shape, generator=g, dtype=torch.int64).to(torch.int32)
    return torch.randint(-464, 465, shape, generator=g, dtype=torch.int32)


def _check(out, x, dst, variant, label):
    import torch  # local: no module-level torch import under ttnn/

    got = ttnn.to_torch(out).reshape(x.shape).to(torch.float32)
    ref = x.to(torch.bfloat16 if dst == "bfloat16" else torch.float8_e4m3fn).to(torch.float32)
    bad = int((got != ref).sum())
    if variant in fuse_bench.EXACT_CLAIMED:
        assert bad == 0, f"{label} {variant}: {bad} mismatches"
    return bad


@pytest.mark.parametrize("suite", ["bench", "op"])
def test_fuse_perf(device, suite):
    arch = str(device.arch()).split(".")[-1]
    rows = []
    cases = BENCH_CASES if suite == "bench" else OP_CASES
    for name, dst, geom, *rest in cases:
        for variant in _variants(dst):
            if suite == "bench":
                cores, tpc = geom
                x = _make_x(dst, (cores * tpc * 32, 32), seed=3)
                xt, out, _ = fuse_bench.bench_tensors(x, device, num_cores=cores)
                desc = fuse_bench.bench_descriptor(
                    xt, out, variant=variant, dst=dst, tiles_per_core=tpc, num_cores=cores, block_tiles=rest[0]
                )
            else:
                x = _make_x(dst, geom, seed=3)
                xt, out = fuse_bench.op_tensors(x, device)
                desc = fuse_bench.op_descriptor(xt, out, variant=variant, dst=dst)
            ttnn.synchronize_device(device)
            _read_ns(device)  # flush: the window then holds exactly this launch
            ttnn.generic_op([xt, out], desc)
            ttnn.synchronize_device(device)
            ns = _read_ns(device)
            bad = _check(out, x, dst, variant, name)
            rows.append({"case": name, "variant": variant, "ns": ns, "mismatch": bad})
            logger.info(f"{name:24s} {variant:12s} {ns:10.0f} ns  mismatches={bad}")
    RESULTS.mkdir(exist_ok=True)
    tag = os.environ.get("FUSE_PERF_TAG", "run")
    (RESULTS / f"perf_{suite}_{tag}.json").write_text(
        json.dumps({"box": socket.gethostname(), "arch": arch, "rows": rows}, indent=1)
    )
    by_case = {}
    for r in rows:
        by_case.setdefault(r["case"], {})[r["variant"]] = r["ns"]
    lines = [f"fuse_i2f_round {suite}  box={socket.gethostname()} arch={arch}  N=1 run/variant"]
    for case, d in by_case.items():
        base = d.get("base")
        cells = "  ".join(f"{v}={d[v]:.0f}" + (f"({base / d[v]:.3f}x)" if base and v != "base" else "") for v in d)
        lines.append(f"  {case:24s} {cells}")
    logger.info("\n" + "\n".join(lines))
