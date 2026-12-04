# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""rne_bf16_fast device timing: DEVICE KERNEL DURATION [ns], in-process (ReadDeviceProfiler), one run per
(case, variant); the variant order alternates per pass (RNE_PERF_REVERSE=1 runs it backwards).

suite "bench": compute-only, input / output sharded in L1 (no reader / writer) -> unpack + RNE + pack per core.
suite "op":    the op's own program (DRAM interleaved, its reader / writer / work split) with the compute kernel swapped.
Every run is also checked against torch (exact for the exact-claimed variants). Perf is reported, never asserted.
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
import rne_bench  # noqa: E402

RESULTS = Path(__file__).parent / "results"
_KEY = "DEVICE KERNEL DURATION [ns]"

_ALL = list(rne_bench.VARIANTS.values())
VARIANTS = [v for v in os.environ.get("RNE_PERF_VARIANTS", ",".join(_ALL)).split(",") if v]
if os.environ.get("RNE_PERF_REVERSE") == "1":
    VARIANTS = VARIANTS[::-1]

# (name, src, shape-or-(cores, tiles_per_core), block_tiles)
BENCH_CASES = [
    ("bench_1c_64t_b1_f32", "float32", (1, 64), 1),
    ("bench_1c_64t_b4_f32", "float32", (1, 64), 4),
    ("bench_64c_2t_b1_f32", "float32", (64, 2), 1),
    ("bench_1c_64t_b1_i32", "int32", (1, 64), 1),
]
OP_CASES = [
    ("op_1x128x1024_f32", "float32", (1, 128, 1024)),
    ("op_2x3x64x512_f32", "float32", (2, 3, 64, 512)),
    ("op_1x128x3072_f32", "float32", (1, 128, 3072)),
    ("op_1x1x2048x2048_f32", "float32", (1, 1, 2048, 2048)),
    ("op_2x3x64x512_i32", "int32", (2, 3, 64, 512)),
    ("op_3x50x200_i32", "int32", (3, 50, 200)),
]
_sel = os.environ.get("RNE_PERF_CASES")
if _sel:
    BENCH_CASES = [c for c in BENCH_CASES if c[0] in _sel.split(",")]
    OP_CASES = [c for c in OP_CASES if c[0] in _sel.split(",")]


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


def _make_x(src, shape, seed):
    import torch  # local: no module-level torch import under ttnn/

    g = torch.Generator().manual_seed(seed)
    if src == "float32":
        # finite normals over a wide exponent range, plus exact ties
        e = torch.randint(-60, 60, shape, generator=g).to(torch.float32)
        x = (
            torch.rand(shape, generator=g)
            * torch.exp2(e)
            * torch.where(torch.rand(shape, generator=g) < 0.5, -1.0, 1.0)
        )
        bits = x.view(torch.int32)
        tie = torch.rand(shape, generator=g) < 0.25
        bits = torch.where(tie, (bits & ~0xFFFF) | 0x8000, bits)
        return bits.view(torch.float32)
    return torch.randint(-(1 << 31), (1 << 31) - 1, shape, generator=g, dtype=torch.int64).to(torch.int32)


def _check(out, x, variant, label):
    import torch  # local: no module-level torch import under ttnn/

    got = ttnn.to_torch(out).reshape(x.shape).contiguous().view(torch.int16)
    ref = x.to(torch.bfloat16).contiguous().view(torch.int16)
    bad = int((got != ref).sum())
    if variant in rne_bench.EXACT_CLAIMED:
        assert bad == 0, f"{label} {variant}: {bad} mismatches"
    return bad


def test_rne_harness_sanity(device):
    """The unmodified op vs its own SFPU ablation (ATEN_TYPECAST_ABLATE=sfpu) on the focus cell, same timing method:
    checks that the op harness's baseline / packer columns reproduce the real op's."""
    from ttnn.operations.aten_typecast.aten_typecast import aten_typecast

    shape = (1, 128, 1024)
    x = _make_x("float32", shape, seed=3)
    order = ["real", "real_ablate_sfpu"]
    if os.environ.get("RNE_PERF_REVERSE") == "1":
        order = order[::-1]
    for label in order:
        if label == "real_ablate_sfpu":
            os.environ["ATEN_TYPECAST_ABLATE"] = "sfpu"
        else:
            os.environ.pop("ATEN_TYPECAST_ABLATE", None)
        xt = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
        ttnn.synchronize_device(device)
        _read_ns(device)
        out = aten_typecast(xt, src="float32", dst="bfloat16")
        ttnn.synchronize_device(device)
        ns = _read_ns(device)
        os.environ.pop("ATEN_TYPECAST_ABLATE", None)
        logger.info(f"sanity op_1x128x1024_f32 {label:18s} {ns:10.0f} ns")


@pytest.mark.parametrize("suite", ["bench", "op"])
def test_rne_perf(device, suite):
    arch = str(device.arch()).split(".")[-1]
    rows = []
    cases = BENCH_CASES if suite == "bench" else OP_CASES
    for name, src, geom, *rest in cases:
        for variant in VARIANTS:
            if suite == "bench":
                cores, tpc = geom
                x = _make_x(src, (cores * tpc * 32, 32), seed=3)
                tiles_per_core = tpc
                mem = rne_bench.shard_config(tiles_per_core, cores)
                dt = ttnn.float32 if src == "float32" else ttnn.int32
                xt = ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mem)
                out = ttnn.allocate_tensor_on_device(
                    ttnn.Shape([cores * tpc * 32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mem
                )
                desc = rne_bench.bench_descriptor(
                    xt, out, variant=variant, tiles_per_core=tpc, num_cores=cores, block_tiles=rest[0]
                )
            else:
                x = _make_x(src, geom, seed=3)
                dt = ttnn.float32 if src == "float32" else ttnn.int32
                xt = ttnn.from_torch(
                    x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
                )
                out = ttnn.allocate_tensor_on_device(
                    ttnn.Shape(list(geom)), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
                )
                desc = rne_bench.op_descriptor(xt, out, variant=variant)
            ttnn.synchronize_device(device)
            _read_ns(device)  # flush: the window then holds exactly this launch
            ttnn.generic_op([xt, out], desc)
            ttnn.synchronize_device(device)
            ns = _read_ns(device)
            bad = _check(out, x, variant, name)
            rows.append({"case": name, "variant": variant, "ns": ns, "mismatch": bad})
            logger.info(f"{name:24s} {variant:11s} {ns:10.0f} ns  mismatches={bad}")
    RESULTS.mkdir(exist_ok=True)
    tag = os.environ.get("RNE_PERF_TAG", "run")
    (RESULTS / f"perf_{suite}_{tag}.json").write_text(
        json.dumps({"box": socket.gethostname(), "arch": arch, "rows": rows}, indent=1)
    )
    # report
    by_case = {}
    for r in rows:
        by_case.setdefault(r["case"], {})[r["variant"]] = r["ns"]
    lines = [
        f"rne_bf16_fast {suite}  box={socket.gethostname()} arch={arch}  N=1 run/variant  order={','.join(VARIANTS)}"
    ]
    for case, d in by_case.items():
        base = d.get("baseline")
        cells = "  ".join(f"{v}={d[v]:.0f}" + (f"({base / d[v]:.2f}x)" if base and v != "baseline" else "") for v in d)
        lines.append(f"  {case:24s} {cells}")
    logger.info("\n" + "\n".join(lines))
