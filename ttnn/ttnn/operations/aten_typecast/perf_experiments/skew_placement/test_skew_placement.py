# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""skew_placement step 2 — core-set variants (placement.py) on the focus cells, three numbers per launch:

  dkd        DEVICE KERNEL DURATION [ns] (the profiler's: last kernel end - first kernel start, every core on its OWN
             wall clock -> includes the per-core clock-base offsets the probe measured)
  real_go    the REAL makespan from the go signal: max over cores of (real start + own-clock duration), real start =
             results/skew_map.json "real" (ns after the chip's earliest core starts; probe, offset-corrected)
  real_run   max(end - theta) - min(start - theta) over the op's cores (offset-corrected, referenced to the set's own
             earliest core; hides a set that starts late as a whole, so real_go is the comparison number)
  resid      rms (ns) of the op's own offset-corrected starts vs the probe's real-start map (validates that the op
             sees the probe's start pattern)

One warm-up launch per (cell, variant), value-checked exactly against torch, then one measured launch. Variant order
reversed with SKEW_REVERSE=1. Perf is reported, never asserted.
Run: CHIP=N scripts/run_safe_pytest.sh <this file> --import-mode=prepend -k cells -s
"""

import os
from pathlib import Path

HERE = Path(__file__).parent
os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")
os.environ.setdefault("TT_METAL_PROFILER_CPP_POST_PROCESS", "1")
os.environ.setdefault("TT_METAL_PROFILER_DIR", str(HERE / "prof"))
os.environ.setdefault("TT_METAL_LOGGER_LEVEL", "error")

import csv
import json
import socket
import sys
from collections import defaultdict

import pytest
import ttnn
from loguru import logger

sys.path.insert(0, str(HERE))
import placement  # noqa: E402

_KEY = "DEVICE KERNEL DURATION [ns]"
TAG = os.environ.get("SKEW_TAG", "run")
CELLS = [
    ("42_i32_bf16", (3, 50, 200), "int32", "bfloat16"),
    ("42_bf16_e4m3", (3, 50, 200), "bfloat16", "float8_e4m3fn"),
    ("64_f32_bf16", (1, 128, 1024), "float32", "bfloat16"),
    ("86_f32_f32", (64, 4096), "float32", "float32"),
    ("96_f32_i32", (2, 3, 64, 512), "float32", "int32"),
    ("108_bf16_f32", (1, 1, 2048, 2048), "bfloat16", "float32"),
    ("32_f32_bf16", (1, 1, 1024), "float32", "bfloat16"),
]
_sel = os.environ.get("SKEW_CELLS")
CELLS = [c for c in CELLS if c[0] in _sel.split(",")] if _sel else CELLS[:6]
VARIANTS = [v for v in os.environ.get("SKEW_VARIANTS", "baseline,east,profiler_early").split(",") if v]
if os.environ.get("SKEW_REVERSE") == "1":
    VARIANTS = VARIANTS[::-1]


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
    _read_ns(device)
    out = fn()
    ttnn.synchronize_device(device)
    return _read_ns(device), out


def _last_op_cores():
    """Per core (virtual x, y): (first *-KERNEL start, last *-KERNEL end) in cycles, for the newest run host ID."""
    path = Path(os.environ["TT_METAL_PROFILER_DIR"]) / ".logs" / "profile_log_device.csv"
    with open(path) as f:
        hdr = f.readline()
        freq = float(hdr.split("CHIP_FREQ[MHz]:")[1].split(",")[0])
        rd = csv.reader(f)
        next(rd)
        st, en = defaultdict(dict), defaultdict(dict)
        for r in rd:
            name, typ = r[10].strip(), r[11].strip()
            if not name.endswith("-KERNEL"):
                continue
            op = int(r[7])
            c = (int(r[1]), int(r[2]))
            t = int(r[5])
            if typ == "ZONE_START":
                st[op][c] = min(st[op].get(c, t), t)
            else:
                en[op][c] = max(en[op].get(c, 0), t)
    op = max(st)
    return op, freq, {c: (st[op][c], en[op][c]) for c in st[op]}


_P2L = {}


def _phys_map(device):
    """The device log names cores by NOC0 (physical) coordinates, the API by translated ones (harvested columns
    removed). Run the full-grid probe program once and map the log's sorted physical columns / rows to logical x / y
    (BH translation keeps the order)."""
    if _P2L:
        return _P2L
    from test_skew_probe import run_probe

    grid = device.compute_with_storage_grid_size()
    ttnn.synchronize_device(device)
    _read_ns(device)
    run_probe(device, (0, 0))
    ttnn.synchronize_device(device)
    _read_ns(device)
    _, _, cores = _last_op_cores()
    xs = sorted({c[0] for c in cores})
    ys = sorted({c[1] for c in cores})
    assert len(cores) == grid.x * grid.y and len(xs) == grid.x and len(ys) == grid.y, (len(cores), xs, ys)
    _P2L.update({(px, py): (xs.index(px), ys.index(py)) for px, py in cores})
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "physmap.json").write_text(json.dumps({"phys_x_by_logical_x": xs, "phys_y_by_logical_y": ys}))
    return _P2L


def _analyze(device, info):
    real, theta, _ = placement.real_start_map()
    v2l = _P2L
    op, freq, cores = _last_op_cores()
    k = 1000.0 / freq
    lc = {v2l[c]: se for c, se in cores.items() if c in v2l}
    others = sorted(c for c in cores if c not in v2l)  # dispatch cores (they log -KERNEL zones too)
    assert set(lc) == set(map(tuple, info["set"])), "device log cores != the variant's core set"
    s0 = min(se[0] for se in lc.values())
    e1 = max(se[1] for se in lc.values())
    dkd_log = (e1 - s0) * k
    real_go = max(real[c] + (e - s) for c, (s, e) in lc.items()) * k
    cs = {c: s - theta[c] for c, (s, e) in lc.items()}
    ce = {c: e - theta[c] for c, (s, e) in lc.items()}
    real_run = (max(ce.values()) - min(cs.values())) * k
    m_op = min(cs.values())
    m_map = min(real[c] for c in lc)
    resid = (sum(((cs[c] - m_op) - (real[c] - m_map)) ** 2 for c in lc) / len(lc)) ** 0.5 * k
    dur = sorted((e - s) * k for s, e in lc.values())
    latest_real = max(real[c] for c in lc) * k
    return {
        "op_id": op,
        "dkd_log": dkd_log,
        "real_go": real_go,
        "real_run": real_run,
        "resid": resid,
        "latest_real_start": latest_real,
        "dur_max": dur[-1],
        "dur_med": dur[len(dur) // 2],
        "non_worker_cores": others,
    }


def test_cells(device):
    from eval.golden_tests.aten_typecast.helpers import (
        HOLDER,
        check_exact,
        create_ttnn_input_tensor,
        make_input,
        pytorch_aten_typecast,
        to_holder,
    )

    _phys_map(device)  # before any measured launch (it runs a program of its own)
    rows = []
    for name, shape, src, dst in CELLS:
        x = make_input(shape, src, dst, seed=0)
        expected = pytorch_aten_typecast(x, dst)
        tx = create_ttnn_input_tensor(to_holder(x), device, dtype=HOLDER[src], layout=ttnn.TILE_LAYOUT)
        for variant in VARIANTS:
            out, info = placement.run(tx, src, dst, variant)  # warm-up + exact check
            check_exact(out, expected, x=x, shape=list(shape), dtype=HOLDER[dst], expected_layout=ttnn.TILE_LAYOUT)
            ns, (out2, info) = _measure(device, lambda: placement.run(tx, src, dst, variant))
            a = _analyze(device, info)
            rows.append(
                {
                    "cell": name,
                    "variant": variant,
                    "dkd": ns,
                    "ranges": info["ranges"],
                    "num_cores": info["num_cores"],
                    **a,
                }
            )
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"cells_{TAG}.json").write_text(
        json.dumps({"box": socket.gethostname(), "arch": str(device.arch()), "order": VARIANTS, "rows": rows}, indent=1)
    )
    lines = [
        f"skew_placement cells box={socket.gethostname()} tag={TAG} order={','.join(VARIANTS)}",
        f"{'cell':14s} {'variant':15s} {'cores':>5s} {'rng':>3s} {'dkd ns':>8s} {'dkd_log':>8s} {'real_go':>8s} "
        f"{'real_run':>8s} {'latest_s':>8s} {'dur_max':>8s} {'resid':>6s}",
    ]
    for r in rows:
        lines.append(
            f"{r['cell']:14s} {r['variant']:15s} {r['num_cores']:5d} {r['ranges']:3d} {r['dkd']:8.0f} "
            f"{r['dkd_log']:8.0f} {r['real_go']:8.0f} {r['real_run']:8.0f} {r['latest_real_start']:8.0f} "
            f"{r['dur_max']:8.0f} {r['resid']:6.1f}"
        )
    logger.info("\n" + "\n".join(lines))
