# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""e4m3_nan_lean device timing: DEVICE KERNEL DURATION [ns], in-process (ReadDeviceProfiler). Perf is reported, never
asserted; every whole-op run is checked exact against torch on an output prefilled with a sentinel.

  test_iso_perf    one core, one tile in DEST, the element `reps` times: ns per tile = (t[R] - t[1]) / (R - 1)
  test_whole_perf  the op's program with the compute swapped per variant (nl_bench.py), one fresh run per
                   (cell, variant)

Env: NL_VARIANTS=a,b (whole op; default base,lenan5), NL_REVERSE=1 (reverse the variant order), NL_CELLS=focus|domain|
     all|name,..., NL_TAG=<tag> (results/perf_<tag>.json), NL_ISO_REPS (default 257).
Run: CHIP=N scripts/run_safe_pytest.sh <this file> --import-mode=prepend
"""

import os

os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")
os.environ.setdefault("TT_METAL_PROFILER_CPP_POST_PROCESS", "1")
os.environ.setdefault("TT_METAL_LOGGER_LEVEL", "error")
os.environ.setdefault(
    "TT_METAL_PROFILER_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", f"prof_{os.environ.get('NL_TAG', 'run')}"),
)

import json
import socket
import sys
from pathlib import Path

import pytest
import ttnn
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent))
import nl_bench  # noqa: E402

RESULTS = Path(__file__).parent / "results"
_KEY = "DEVICE KERNEL DURATION [ns]"
F8 = "float8_e4m3fn"

# (name, shape, src, dst, output memory)
CELLS = {
    "focus": [
        ("2x3x64x512_bf16_f8", (2, 3, 64, 512), "bfloat16", F8, None),
        ("1x128x3072_bf16_f8_l1", (1, 128, 3072), "bfloat16", F8, "l1"),
        ("3x50x200_bf16_f8", (3, 50, 200), "bfloat16", F8, None),
    ],
    "domain": [
        ("2x3x64x512_f32_f8", (2, 3, 64, 512), "float32", F8, None),
        ("2048sq_f32_f8", (1, 1, 2048, 2048), "float32", F8, None),
    ],
}
CELLS["all"] = CELLS["focus"] + CELLS["domain"]


def _cells():
    sel = os.environ.get("NL_CELLS", "all")
    if sel in CELLS:
        return CELLS[sel]
    names = sel.split(",")
    return [c for c in CELLS["all"] if c[0] in names]


def _variants():
    vs = os.environ.get("NL_VARIANTS", "base,lenan5").split(",")
    return vs[::-1] if os.environ.get("NL_REVERSE") == "1" else vs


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


class _Skip(Exception):
    """The ablation variant's output is wrong by design: not checked."""


def _save(name, payload):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(json.dumps(payload, indent=1))


def test_whole_perf(device):
    from eval.golden_tests.aten_typecast.helpers import (
        HOLDER,
        check_exact,
        create_ttnn_input_tensor,
        make_input,
        pytorch_aten_typecast,
        to_holder,
    )

    arch = str(device.arch()).split(".")[-1]
    tag = os.environ.get("NL_TAG", "run")
    rows, failures = [], []
    for name, shape, src, dst, mem in _cells():
        x = make_input(shape, src, dst, seed=0)
        expected = pytorch_aten_typecast(x, dst)
        tx = create_ttnn_input_tensor(to_holder(x), device, dtype=HOLDER[src], layout=ttnn.TILE_LAYOUT)
        for variant in _variants():
            out = nl_bench.prefilled_output(shape, dst, device, ttnn.L1_MEMORY_CONFIG if mem == "l1" else None)
            ttnn.synchronize_device(device)
            _read_ns(device)  # flush: the window then holds exactly this launch
            out = nl_bench.run(tx, out, src, dst, variant)
            ttnn.synchronize_device(device)
            ns = _read_ns(device)
            ok = True
            try:
                if variant == "abl_sfpu":
                    raise _Skip()
                check_exact(out, expected, x=x, shape=list(shape), dtype=HOLDER[dst], expected_layout=ttnn.TILE_LAYOUT)
            except _Skip:
                ok = None
            except Exception as e:  # noqa: BLE001 — recorded, asserted below
                ok = False
                failures.append(f"{name} {variant}: {str(e)[:300]}")
            rows.append({"cell": name, "variant": variant, "ns": ns, "exact": ok})
            logger.info(f"{name:24s} {variant:8s} {ns:9.0f} ns exact={ok}")
            ttnn.deallocate(out)
        ttnn.deallocate(tx)
    _save(f"perf_{tag}.json", {"box": socket.gethostname(), "arch": arch, "chip": os.environ.get("CHIP"), "rows": rows})
    by_cell = {}
    for r in rows:
        by_cell.setdefault(r["cell"], {})[r["variant"]] = r["ns"]
    grid = device.compute_with_storage_grid_size()
    lines = [
        f"e4m3_nan_lean whole op  tag={tag} box={socket.gethostname()} arch={arch} grid={grid.x}x{grid.y}  1 run / variant"
    ]
    for cell, d in by_cell.items():
        base = d.get("base")
        cells = "  ".join(
            f"{v}={d[v]:.0f}" + (f"({100 * (d[v] - base) / base:+.1f}%)" if base and v != "base" else "") for v in d
        )
        lines.append(f"  {cell:24s} {cells}")
    logger.info("\n" + "\n".join(lines))
    print("\n".join(lines))
    assert not failures, "correctness failures:\n" + "\n".join(failures)


ISO_REPS = int(os.environ.get("NL_ISO_REPS", "257"))


@pytest.mark.parametrize("src", ["float32", "bfloat16"])
def test_iso_perf(device, src):
    import torch

    torch.manual_seed(1)
    td = getattr(torch, src)
    x = (torch.randn(32, 32) * torch.exp2(torch.randint(-14, 9, (32, 32)).float())).clamp(-464, 464).to(td)
    x_dev = ttnn.from_torch(
        x, dtype=ttnn.float32 if src == "float32" else ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
        memory_config=nl_bench.sharded_tile_config(),
    )  # fmt: skip
    variants = os.environ.get("NL_ISO_VARIANTS", "nl_base,lenan5,nonan").split(",")
    if os.environ.get("NL_REVERSE") == "1":
        variants = variants[::-1]
    lines = [f"isolated SFPU ({src}), ns per tile = (t[{ISO_REPS}] - t[1]) / {ISO_REPS - 1}"]
    res = {}
    for variant in variants:
        ttnn.synchronize_device(device)
        _read_ns(device)
        o1 = nl_bench.run_iso(device, x_dev, variant, 1)
        ttnn.synchronize_device(device)
        t1 = _read_ns(device)
        oR = nl_bench.run_iso(device, x_dev, variant, ISO_REPS)
        ttnn.synchronize_device(device)
        tR = _read_ns(device)
        ref = x.to(torch.float8_e4m3fn).to(torch.float32)
        for o in (o1, oR):
            assert bool((ttnn.to_torch(o).float() == ref).all()), f"{variant}: iso output not exact"
        per = (tR - t1) / (ISO_REPS - 1)
        res[variant] = {"t1": t1, "tR": tR, "ns_per_tile": per}
        lines.append(f"  {variant:8s} {per:8.1f} ns/tile   (t1={t1:.0f}, tR={tR:.0f})")
    _save(f"iso_{src}_{os.environ.get('NL_TAG', 'run')}.json", res)
    logger.info("\n" + "\n".join(lines))
    print("\n".join(lines))
