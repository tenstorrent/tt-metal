# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""dyn_claim device bake-off: DEVICE KERNEL DURATION [ns] (in-process ReadDeviceProfiler) and the per-core end spread
(raw device log) for each (cell, variant); every run is checked exact against torch (golden helpers).

Variant specs (DYN_VARIANTS, comma separated):
  baseline                         the op's own descriptor
  dyn:f=<base_frac>:c=<chunk blocks>:s=<steal 0/1>[:t=<max pending blocks>][:na]   (na = no claim-ahead)
  sw:<exp>                         static weighted ranges: core weight (1 / this cell's baseline end time) ** exp
                                   (needs baseline earlier in DYN_VARIANTS)
DYN_SW_ENDS=<ends json> [+ DYN_SW_FROM=<cell>]: calibrate sw from a saved baseline (of another cell).
Cells: DYN_CELLS = comma-separated keys of CELLS (default: the two focus cells). DYN_REVERSE=1 reverses variant order.
Run: CHIP=N scripts/run_safe_pytest.sh <this file> --import-mode=prepend
"""

import os
from pathlib import Path

_HERE = Path(__file__).parent
os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")
os.environ.setdefault("TT_METAL_PROFILER_CPP_POST_PROCESS", "1")
os.environ.setdefault("TT_METAL_LOGGER_LEVEL", "error")
# private profiler dir: sibling experiments on other chips share generated/profiler/
os.environ.setdefault("TT_METAL_PROFILER_DIR", str(_HERE / "results" / f"profiler_chip{os.environ.get('CHIP', 'x')}"))

import csv
import json
import socket
import statistics
import sys
from collections import defaultdict

import pytest
import ttnn
from loguru import logger

sys.path.insert(0, str(_HERE))
import dyn_bench  # noqa: E402

RESULTS = _HERE / "results"
_KEY = "DEVICE KERNEL DURATION [ns]"

CELLS = {
    "f32_bf16_2048": ((1, 1, 2048, 2048), "float32", "bfloat16"),
    "bf16_f32_2048": ((1, 1, 2048, 2048), "bfloat16", "float32"),
    "f32_f32_2048": ((1, 1, 2048, 2048), "float32", "float32"),
    "bf16_i32_2048": ((1, 1, 2048, 2048), "bfloat16", "int32"),
    "i32_bf16_2048": ((1, 1, 2048, 2048), "int32", "bfloat16"),
    "f32_f8_2048": ((1, 1, 2048, 2048), "float32", "float8_e4m3fn"),
    "bf16_f32_2048x3072": ((1, 2048, 3072), "bfloat16", "float32"),
    "f32_bf16_2048x3072": ((1, 2048, 3072), "float32", "bfloat16"),
    "bf16_f32_768": ((1, 1, 768, 1024), "bfloat16", "float32"),
    "f32_bf16_768": ((1, 1, 768, 1024), "float32", "bfloat16"),
    "bf16_f32_1024": ((1, 1, 1024, 1024), "bfloat16", "float32"),
    "f32_bf16_1024": ((1, 1, 1024, 1024), "float32", "bfloat16"),
    "f32_f32_1024": ((1, 1, 1024, 1024), "float32", "float32"),
    # small cells: the scheme must not engage (descriptor identical to the op's)
    "f32_bf16_128x3072": ((1, 128, 3072), "float32", "bfloat16"),
    "bf16_f32_128x1024": ((1, 128, 1024), "bfloat16", "float32"),
    "bf16_f32_2x3x64x512": ((2, 3, 64, 512), "bfloat16", "float32"),
    "i32_bf16_3x50x200": ((3, 50, 200), "int32", "bfloat16"),
}


def _parse_variant(spec):
    if spec == "baseline":
        return dict(variant="baseline")
    if spec.startswith("sw:"):  # weights filled in by the caller from this cell's baseline ends
        return dict(variant="static_w", weights=None, exponent=float(spec[3:]))
    parts = spec.split(":")
    assert parts[0] == "dyn", spec
    kw = dict(variant="dyn", base_frac=0.0, chunk=1, steal=True)
    for p in parts[1:]:
        if p == "na":
            kw["defines"] = [("DYN_NO_CLAIM_AHEAD", "1")]
            continue
        k, v = p.split("=")
        if k == "f":
            kw["base_frac"] = float(v)
        elif k == "c":
            kw["chunk"] = int(v)
        elif k == "s":
            kw["steal"] = bool(int(v))
        elif k == "t":
            kw["max_pending"] = int(v)
    return kw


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


def _core_ends():
    if os.environ.get("TT_METAL_DEVICE_PROFILER") != "1":
        return None
    """Per-core (logical-ish physical x, y) kernel end (ns after the op's first kernel start) of the LAST run in the
    device log, plus NCRISC / BRISC ends."""
    path = Path(os.environ["TT_METAL_PROFILER_DIR"]) / ".logs" / "profile_log_device.csv"
    if not path.exists():
        return None
    with open(path) as f:
        hdr = f.readline()
        freq = float(hdr.split("CHIP_FREQ[MHz]:")[1].split(",")[0])
        rd = csv.reader(f)
        next(rd)
        rows = list(rd)
    last = max(int(r[7]) for r in rows if r[7].strip())
    st, en = {}, defaultdict(dict)
    for r in rows:
        if not r[7].strip() or int(r[7]) != last:
            continue
        name, typ = r[10].strip(), r[11].strip()
        if not name.endswith("-KERNEL"):
            continue
        c = (int(r[1]), int(r[2]))
        t = int(r[5])
        if typ == "ZONE_START":
            st[c] = min(st.get(c, t), t)
        else:
            en[c][r[3].strip()] = max(en[c].get(r[3].strip(), 0), t)
    g = min(st.values())
    ns = lambda t: (t - g) / freq * 1000.0
    return {
        f"{c[0]},{c[1]}": dict(
            end=ns(max(en[c].values())),
            ncrisc=ns(en[c].get("NCRISC", g)),
            brisc=ns(en[c].get("BRISC", g)),
        )
        for c in st
    }


def _spread(ends):
    if not ends:
        return None
    v = sorted(e["end"] for e in ends.values())
    q = lambda p: v[min(len(v) - 1, int(p * (len(v) - 1) + 0.5))]
    return [round(q(p) / 1000.0, 1) for p in (0.0, 0.25, 0.5, 0.75, 1.0)]


def _weights(device, ends, exponent):
    """Per logical core: (1 / baseline end time) ** exponent (static rate model). The device log names cores by
    physical NoC0 (x, y); logical x / y are the ranks of the worker columns / rows (monotonic maps)."""
    grid = device.compute_with_storage_grid_size()
    xs = sorted({int(k.split(",")[0]) for k in ends})
    ys = sorted({int(k.split(",")[1]) for k in ends})
    assert len(xs) == grid.x and len(ys) == grid.y, f"cannot rank-map {xs} x {ys} to grid {grid.x}x{grid.y}"
    out = {}
    for k, e in ends.items():
        px, py = map(int, k.split(","))
        out[(xs.index(px), ys.index(py))] = (1.0 / e["end"]) ** exponent
    return out


def _run_one(device, cell, spec, seed=0, baseline_ends=None):
    from eval.golden_tests.aten_typecast.helpers import (
        HOLDER,
        check_exact,
        create_ttnn_input_tensor,
        make_input,
        pytorch_aten_typecast,
        to_holder,
    )
    from ttnn.operations.aten_typecast import aten_typecast_program_descriptor as op_pd

    shape, src, dst = CELLS[cell]
    x = make_input(shape, src, dst, seed=seed)
    expected = pytorch_aten_typecast(x, dst)
    tx = create_ttnn_input_tensor(to_holder(x), device, dtype=HOLDER[src], layout=ttnn.TILE_LAYOUT)
    import torch

    # pre-filled output: a page the variant never writes cannot pass on a previous run's stale result
    fill = torch.full(tuple(tx.shape), -7, dtype=torch.int32 if HOLDER[dst] == ttnn.int32 else torch.float32)
    out = ttnn.from_torch(
        fill, dtype=HOLDER[dst], layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    kw = _parse_variant(spec)
    if kw["variant"] == "static_w":
        assert baseline_ends, "sw needs this cell's baseline run first"
        kw["weights"] = _weights(device, baseline_ends, kw.pop("exponent"))
    engaged = dyn_bench.engages(tx, out)
    if engaged and kw["variant"] != "baseline":
        lay = {k: v for k, v in kw.items() if k not in ("defines", "max_pending")}
        dyn_bench.coverage_check(*dyn_bench.layout(tx, out, **lay))
    desc = dyn_bench.descriptor(tx, out, op_pd.select_recipe(src, dst), **kw)
    ttnn.synchronize_device(device)
    _read_ns(device)  # flush: the next window holds exactly this launch
    print(f"DYN_LAUNCH {cell} {spec}", flush=True)
    res = ttnn.generic_op([tx, out], desc)
    ttnn.synchronize_device(device)
    ns = _read_ns(device)
    ends = _core_ends()
    err = None
    try:
        check_exact(res, expected, x=x, shape=list(shape), dtype=HOLDER[dst], expected_layout=ttnn.TILE_LAYOUT)
    except Exception as e:  # noqa: BLE001
        err = str(e)[:400]
    return dict(cell=cell, variant=spec, ns=ns, exact=err is None, err=err, engaged=engaged, spread=_spread(ends)), ends


def test_dyn_claim(device):
    arch = str(device.arch()).split(".")[-1]
    grid = device.compute_with_storage_grid_size()
    variants = [v for v in os.environ.get("DYN_VARIANTS", "baseline,dyn:f=0:c=1:s=1").split(",") if v]
    if os.environ.get("DYN_REVERSE") == "1":
        variants = variants[::-1]
    cells = [c for c in os.environ.get("DYN_CELLS", "f32_bf16_2048,bf16_f32_2048").split(",") if c]
    tag = os.environ.get("DYN_TAG", "run")
    rows, all_ends = [], {}
    saved = json.loads(Path(os.environ["DYN_SW_ENDS"]).read_text()) if os.environ.get("DYN_SW_ENDS") else {}
    sw_from = os.environ.get("DYN_SW_FROM")  # calibrate sw on another cell's saved baseline (robustness check)
    for cell in cells:
        base_ends = saved.get(f"{sw_from or cell}|baseline")
        for v in variants:
            row, ends = _run_one(device, cell, v, baseline_ends=base_ends)
            if v == "baseline" and ends and not sw_from:
                base_ends = ends
            rows.append(row)
            all_ends[f"{cell}|{v}"] = ends
            logger.info(
                f"{cell:22s} {v:22s} {row['ns'] or 0:10.0f} ns exact={row['exact']} engaged={row['engaged']} "
                f"end p0/25/50/75/max us={row['spread']}" + (f"  ERR {row['err']}" if row["err"] else "")
            )
    RESULTS.mkdir(exist_ok=True)
    meta = dict(box=socket.gethostname(), arch=arch, grid=[grid.x, grid.y], chip=os.environ.get("CHIP"))
    (RESULTS / f"perf_{tag}.json").write_text(json.dumps(dict(meta=meta, rows=rows), indent=1))
    (RESULTS / f"ends_{tag}.json").write_text(json.dumps(all_ends))
    lines = [f"dyn_claim {tag} box={meta['box']} arch={arch} grid={grid.x}x{grid.y} chip={meta['chip']}"]
    for r in rows:
        lines.append(
            f"  {r['cell']:22s} {r['variant']:22s} {r['ns'] or 0:10.0f} ns  exact={r['exact']}  spread={r['spread']}"
        )
    logger.info("\n" + "\n".join(lines))
    bad = [r for r in rows if not r["exact"]]
    assert not bad, f"inexact: {[(r['cell'], r['variant'], r['err']) for r in bad]}"
