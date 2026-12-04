# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""latency_chain device timing: DEVICE KERNEL DURATION [ns], in-process (ReadDeviceProfiler), one run per
(case, variant), every run checked EXACT against torch (golden helpers) on an output prefilled with a sentinel (a
page left unwritten cannot pass on stale data). Perf is reported, never asserted.

Env:
  LC_VARIANTS=a,b,...   variants (lc_bench.VARIANTS), in this order; LC_REVERSE=1 runs them reversed
  LC_CASES=name,...     cases (CASES below)
  LC_TAG=<tag>          results/perf_<tag>.json
Run: CHIP=N scripts/run_safe_pytest.sh <this file> --import-mode=prepend
"""

import os

os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")
os.environ.setdefault("TT_METAL_PROFILER_CPP_POST_PROCESS", "1")
os.environ.setdefault("TT_METAL_LOGGER_LEVEL", "error")
# Per-run device log (zones) in this dir, so parallel siblings never share generated/profiler/.logs.
os.environ.setdefault(
    "TT_METAL_PROFILER_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", f"prof_{os.environ.get('LC_TAG', 'run')}"),
)

import json
import socket
import sys
from pathlib import Path

import pytest
import ttnn
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent))
import lc_bench  # noqa: E402

RESULTS = Path(__file__).parent / "results"
_KEY = "DEVICE KERNEL DURATION [ns]"

# (name, shape, src, dst[, "l1" output])
CASES = [
    ("3x50x200_i32_bf16", (3, 50, 200), "int32", "bfloat16"),  # focus (golden)
    ("3x50x200_bf16_f8", (3, 50, 200), "bfloat16", "float8_e4m3fn"),  # focus (guard g09)
    ("grid_f32_bf16", (2, 3, 64, 512), "float32", "bfloat16"),
    ("grid_bf16_f32", (2, 3, 64, 512), "bfloat16", "float32"),
    ("grid_f32_i32", (2, 3, 64, 512), "float32", "int32"),
    ("grid_i32_f32", (2, 3, 64, 512), "int32", "float32"),
    ("grid_i32_i16", (2, 3, 64, 512), "int32", "int16"),
    ("grid_i64_bool", (2, 3, 64, 512), "int64", "bool"),
    ("grid_f32_f8", (2, 3, 64, 512), "float32", "float8_e4m3fn"),
    ("grid_f32_i8", (2, 3, 64, 512), "float32", "int8"),  # trunc + wrap: the non-hoistable chain (c_early fallback)
    ("2048sq_f32_bf16", (1, 1, 2048, 2048), "float32", "bfloat16"),  # multi-block cores
    ("3072_f32_bf16_l1out", (1, 128, 3072), "float32", "bfloat16", "l1"),  # L1-interleaved output (guard g07)
    # correctness of the ragged paths: 643 tiles -> 5 tiles / core in blocks 2, 2, 1 (partial final block), last core 3
    ("ragged_f32_bf16", (1, 1, 32, 643 * 32), "float32", "bfloat16"),
    ("ragged_i32_f8", (1, 1, 32, 643 * 32), "int32", "float8_e4m3fn"),
    ("ragged_f32_i8", (1, 1, 32, 643 * 32), "float32", "int8"),
]
_sel = os.environ.get("LC_CASES")
if _sel:
    CASES = [c for c in CASES if c[0] in _sel.split(",")]


def _variants():
    sel = os.environ.get("LC_VARIANTS")
    vs = sel.split(",") if sel else list(lc_bench.VARIANTS)
    return vs[::-1] if os.environ.get("LC_REVERSE") == "1" else vs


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


def test_lc_perf(device):
    from eval.golden_tests.aten_typecast.helpers import (
        HOLDER,
        check_exact,
        create_ttnn_input_tensor,
        make_input,
        pytorch_aten_typecast,
        to_holder,
    )

    arch = str(device.arch()).split(".")[-1]
    rows = []
    failures = []
    for name, shape, src, dst, *out_mem in CASES:
        mem = ttnn.L1_MEMORY_CONFIG if out_mem == ["l1"] else None
        x = make_input(shape, src, dst, seed=0)
        expected = pytorch_aten_typecast(x, dst)
        tx = create_ttnn_input_tensor(to_holder(x), device, dtype=HOLDER[src], layout=ttnn.TILE_LAYOUT)
        for variant in _variants():
            out = lc_bench.prefilled_output(shape, dst, device, memory_config=mem)
            ttnn.synchronize_device(device)
            _read_ns(device)  # flush: the window then holds exactly this launch
            out = lc_bench.run(tx, out, src, dst, variant)
            ttnn.synchronize_device(device)
            ns = _read_ns(device)
            ok = True
            try:
                check_exact(out, expected, x=x, shape=list(shape), dtype=HOLDER[dst], expected_layout=ttnn.TILE_LAYOUT)
            except Exception as e:  # noqa: BLE001 — record and keep measuring; asserted below
                ok = False
                failures.append(f"{name} {variant}: {str(e)[:300]}")
            rows.append({"case": name, "variant": variant, "ns": ns, "exact": ok})
            logger.info(f"{name:20s} {variant:11s} {ns:9.0f} ns  exact={ok}")
            ttnn.deallocate(out)
        ttnn.deallocate(tx)
    RESULTS.mkdir(exist_ok=True)
    tag = os.environ.get("LC_TAG", "run")
    (RESULTS / f"perf_{tag}.json").write_text(
        json.dumps({"box": socket.gethostname(), "arch": arch, "rows": rows}, indent=1)
    )
    by_case = {}
    for r in rows:
        by_case.setdefault(r["case"], {})[r["variant"]] = r["ns"]
    lines = [f"latency_chain  tag={tag} box={socket.gethostname()} arch={arch}  1 run / variant"]
    for case, d in by_case.items():
        base = d.get("base")
        cells = "  ".join(
            f"{v}={d[v]:.0f}" + (f"({100 * (d[v] - base) / base:+.1f}%)" if base and v != "base" else "") for v in d
        )
        lines.append(f"  {case:20s} {cells}")
    logger.info("\n" + "\n".join(lines))
    print("\n".join(lines))
    assert not failures, "correctness failures:\n" + "\n".join(failures)
