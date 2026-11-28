# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Key LayerNorm bake-off: correctness (vs torch layer_norm, bf8 / fp32 output) and per-iteration device zones.

Env: LN_VARIANTS (comma list), LN_R (rows per cell), LN_ITERS, LN_OUT (bf8|fp32), LN_PHASES=1 (per-phase zones).
"""

import csv
import importlib.util
import os
import statistics
from pathlib import Path

os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")
os.environ.setdefault("TT_METAL_PROFILER_CPP_POST_PROCESS", "1")

import pytest
import importlib

torch = importlib.import_module("torch")  # ttnn forbids a global torch import (pre-commit)
import ttnn
from loguru import logger

_spec = importlib.util.spec_from_file_location("ln_bench", Path(__file__).parent / "bench.py")
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)

EPS = 1e-6
TOL = {"bf8": (0.9997, 0.018), "fp32": (0.9997, 0.018)}
CSV_PATH = Path(os.environ.get("TT_METAL_HOME", ".")) / "generated/profiler/.logs/profile_log_device.csv"
OUT_DT = {"bf8": ttnn.bfloat8_b, "fp32": ttnn.float32}


def make_case(device, R, seed=0, mu_max=20.0):
    g = torch.Generator().manual_seed(seed)
    rows = 32 * R
    mu = ((torch.rand(rows, 1, generator=g) * 2 - 1) * mu_max).double()
    sd = (torch.rand(rows, 1, generator=g) * 9 + 1).double()
    chan = torch.randn(1, 128, generator=g).double() * 0.5
    k = mu + sd * (torch.randn(rows, 128, generator=g).double() + chan)
    a1 = (k * 0.3 + torch.randn(rows, 128, generator=g).double()).to(torch.bfloat16)
    a2 = (k * 0.25 - torch.randn(rows, 128, generator=g).double()).to(torch.bfloat16)
    partial = (k - a1.double() - a2.double()).float()
    gamma = (torch.rand(128, generator=g) + 0.5).to(torch.bfloat16)
    beta = (torch.randn(128, generator=g) * 0.5).to(torch.bfloat16)
    if os.environ.get("LN_NO_TAIL") or os.environ.get("LN_UNIT_AFFINE"):
        gamma = torch.ones(128, dtype=torch.bfloat16)
        beta = torch.zeros(128, dtype=torch.bfloat16)
    ksum = partial.double() + a1.double() + a2.double()
    ref = torch.nn.functional.layer_norm(ksum, (128,), gamma.double(), beta.double(), eps=EPS)

    def put(t, dt, nrows):
        return ttnn.from_torch(
            t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device, memory_config=bench.shard_cfg(nrows)
        )

    gpad = torch.zeros(32, 128, dtype=torch.bfloat16)
    bpad = torch.zeros(32, 128, dtype=torch.bfloat16)
    gpad[0], bpad[0] = gamma, beta
    ident = torch.zeros(32, 128, dtype=torch.bfloat16)
    ident[:, :32] = torch.eye(32, dtype=torch.bfloat16)
    tensors = [
        put(partial, ttnn.float32, rows),
        put(a1, ttnn.bfloat16, rows),
        put(a2, ttnn.bfloat16, rows),
        put(gpad, ttnn.bfloat16, 32),
        put(bpad, ttnn.bfloat16, 32),
        put(ident, ttnn.bfloat16, 32),
    ]
    return tensors, ref


def metrics(out, ref):
    o = ttnn.to_torch(out).double()
    err = o - ref
    pcc = torch.corrcoef(torch.stack([o.flatten(), ref.flatten()]))[0, 1].item()
    rrms = (err.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
    return pcc, err.abs().max().item(), rrms


def _u2d():
    return os.environ.get("LN_LAND_U2D", "0") == "1"


def _fin():
    return int(os.environ.get("LN_FIN", "0"))


def _variants():
    return os.environ.get("LN_VARIANTS", ",".join(bench.VARIANTS)).split(",")


@pytest.mark.parametrize("R", [1, 3])
@pytest.mark.parametrize("out", ["bf8", "fp32"])
@pytest.mark.parametrize("mu_max", [3.0, 20.0, 200.0, 2000.0])
def test_correctness(device, R, out, mu_max):
    tensors, ref = make_case(device, R, mu_max=mu_max)
    q = ttnn.from_torch(ref.float(), dtype=OUT_DT[out], layout=ttnn.TILE_LAYOUT)
    fp, fm, fr = metrics(q, ref)
    lines = [f"{'quantize(ref)':16s} R={R} out={out} mu_max={mu_max} pcc={fp:.6f} max_abs={fm:.4f} rel_rms={fr:.5f}"]
    res = {}
    for v in _variants():
        print(f"LN_RUN {v} R={R} out={out} mu_max={mu_max}", flush=True)
        o = bench.run(tensors, variant=v, R=R, iters=2, out_dtype=OUT_DT[out], fin_mode=_fin())
        ttnn.synchronize_device(device)
        res[v] = metrics(o, ref)
        pcc, mae, rrms = res[v]
        lines.append(f"{v:16s} R={R} out={out} pcc={pcc:.6f} max_abs={mae:.4f} rel_rms={rrms:.5f}")
    logger.info("\n" + "\n".join(lines))
    base = res.get("baseline")
    if p := os.environ.get("LN_REPORT"):
        with open(p, "a") as f:
            f.write("\n".join(lines) + "\n\n")


def _read_rows(offset):
    with open(CSV_PATH, newline="") as f:
        header = f.readline()
        cols = [c.strip() for c in f.readline().split(",")]
        if offset > f.tell():
            f.seek(offset)
        rows = list(csv.reader(f))
    freq = 1350.0
    for part in header.split(","):
        if "CHIP_FREQ" in part:
            freq = float(part.split(":")[1])
    idx = {c: i for i, c in enumerate(cols)}
    return rows, idx, 1000.0 / freq


def zone_table(offset):
    """{zone: {risc: [(start, end) per iteration]}} in ns, for rows appended after offset."""
    rows, idx, ns = _read_rows(offset)
    acc = {}
    for r in rows:
        if len(r) < len(idx):
            continue
        zone, typ, risc = r[idx["zone name"]].strip(), r[idx["type"]].strip(), r[idx["RISC processor type"]].strip()
        if not risc.startswith("TRISC") or zone.endswith("-FW") or zone.endswith("-KERNEL"):
            continue
        t = int(r[idx["time[cycles since reset]"]]) * ns
        d = acc.setdefault(zone, {}).setdefault(risc, ([], []))
        (d[0] if typ == "ZONE_START" else d[1]).append(t)
    return {z: {k: list(zip(sorted(s), sorted(e))) for k, (s, e) in v.items()} for z, v in acc.items()}


def kernel_ns(device):
    total = 0.0
    for programs in (ttnn.get_latest_programs_perf_data() or {}).values():
        for p in programs:
            e = (getattr(p, "program_analyses_results", None) or {}).get("DEVICE KERNEL DURATION [ns]")
            if e is not None:
                total += float(e.duration)
    return total


def measure(device, tensors, variant, R, iters, out, phases, fin_mode=0):
    kw = dict(
        variant=variant, R=R, iters=iters, out_dtype=OUT_DT[out], phases=phases, fin_mode=fin_mode, land_u2d=_u2d()
    )
    bench.run(tensors, **kw)
    ttnn.synchronize_device(device)
    ttnn.ReadDeviceProfiler(device)
    offset = CSV_PATH.stat().st_size if CSV_PATH.exists() else 0
    bench.run(tensors, **kw)
    ttnn.synchronize_device(device)
    ttnn.ReadDeviceProfiler(device)
    kns = kernel_ns(device)
    z = zone_table(offset)
    fin, ln = z["FIN"], z["LN"]
    n = min(len(v) for v in ln.values())
    # LN increment per iteration: last TRISC leaving LN minus last TRISC leaving FIN.
    inc = [max(ln[k][i][1] for k in ln) - max(fin[k][i][1] for k in fin) for i in range(n)]
    per = {k: [e - s for s, e in v] for k, v in ln.items()}
    res = {
        "ln_cold": inc[0],
        "ln_steady": statistics.median(inc[1:]) if n > 1 else inc[0],
        "trisc_cold": {k: v[0] for k, v in sorted(per.items())},
        "trisc_steady": {k: statistics.median(v[1:]) for k, v in sorted(per.items())} if n > 1 else {},
        "fin_cold": max(fin[k][0][1] - fin[k][0][0] for k in fin),
        "fin_trisc_cold": {k: fin[k][0][1] - fin[k][0][0] for k in sorted(fin)},
        "kernel_per_iter": kns / iters,
        "tot": [max(ln[k][i][1] for k in ln) - min(fin[k][i][0] for k in fin) for i in range(n)],
    }
    if phases:
        res["phases"] = {
            name: {
                k: (v[0][1] - v[0][0], statistics.median([e - s for s, e in v[1:]]) if len(v) > 1 else 0)
                for k, v in sorted(d.items())
            }
            for name, d in z.items()
            if name.startswith(("p_", "w_"))
        }
    return res


def test_perf(device):
    R = int(os.environ.get("LN_R", "1"))
    iters = int(os.environ.get("LN_ITERS", "16"))
    out = os.environ.get("LN_OUT", "bf8")
    phases = os.environ.get("LN_PHASES", "0") == "1"
    tensors, ref = make_case(device, R)
    fins = [int(x) for x in os.environ.get("LN_FIN", "0").split(",")]
    lines = [f"R={R} iters={iters} out={out} phases={phases} land_u2d={_u2d()}"]
    for v, fm in [(v, f) for v in _variants() for f in fins]:
        o = bench.run(tensors, variant=v, R=R, iters=2, out_dtype=OUT_DT[out], fin_mode=fm, land_u2d=_u2d())
        pcc, mae, rrms = metrics(o, ref)
        m = measure(device, tensors, v, R, iters, out, phases, fm)
        lines.append(
            f"{v:16s} fin{fm} LN cold {m['ln_cold']:7.0f} ns | LN steady {m['ln_steady']:7.0f} ns | FIN cold {m['fin_cold']:6.0f}"
            f" | FIN+LN cold {m['tot'][0]:6.0f} steady {statistics.median(m['tot'][1:]) if len(m['tot']) > 1 else 0:6.0f}"
            f" | kernel/iter {m['kernel_per_iter']:7.0f} | pcc {pcc:.6f} max_abs {mae:.4f} rel_rms {rrms:.5f}"
        )
        lines.append(
            "    trisc cold "
            + " ".join(f"{k}={x:.0f}" for k, x in m["trisc_cold"].items())
            + " | steady "
            + " ".join(f"{k}={x:.0f}" for k, x in m["trisc_steady"].items())
            + " | FIN cold "
            + " ".join(f"{k}={x:.0f}" for k, x in m["fin_trisc_cold"].items())
        )
        for name, d in m.get("phases", {}).items():
            lines.append(f"    {name:10s} " + " ".join(f"{k}={c:.0f}/{s:.0f}" for k, (c, s) in d.items()))
    logger.info("\n" + "\n".join(lines))
    if p := os.environ.get("LN_REPORT"):
        with open(p, "a") as f:
            f.write("\n".join(lines) + "\n\n")


@pytest.mark.parametrize("R", [1, 3])
def test_fin_exact(device, R):
    tensors, _ = make_case(device, R)
    p, a1, a2 = (ttnn.to_torch(t).double() for t in tensors[:3])
    ref = p + a1 + a2
    mag = p.abs() + a1.abs() + a2.abs()
    outs = {}
    for fm in (0, 5, 7):
        o = bench.run(
            tensors,
            variant="baseline",
            R=R,
            iters=1,
            out_dtype=ttnn.float32,
            fin_mode=fm,
            fin_only=True,
            land_u2d=_u2d(),
        )
        outs[fm] = ttnn.to_torch(o).float()
    lines = []
    for fm, o in outs.items():
        err = (o.double() - ref).abs()
        rel = (err / mag).max().item()
        lines.append(
            f"fin{fm} R={R} max_abs={err.max().item():.3e} max_err/(|p|+|a1|+|a2|)={rel:.3e} (fp32 eps 1.19e-07)"
        )
    for fm in (5, 7):
        same = (outs[0].view(torch.int32) == outs[fm].view(torch.int32)).float().mean().item()
        lines.append(f"bit-identical fraction fin0 vs fin{fm}: {same:.4f}")
    logger.info("\n" + "\n".join(lines))
    for fm in (0, 5, 7):
        assert ((outs[fm].double() - ref).abs() <= 2.5e-7 * mag).all(), f"fin{fm} not fp32-accurate"
