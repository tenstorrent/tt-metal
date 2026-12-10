# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""select_fast bake-off: correctness (bit-exact vs torch.gather with clamp) + device timing.

Perf is reported (to SF_REPORT / stdout), never asserted.
  SF_PERF_CASES: comma list of case names (see PERF_CASES) for test_perf.
  SF_CONFIGS:    comma list of config names (see CONFIGS) for test_perf.
"""

import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")
os.environ.setdefault("TT_METAL_PROFILER_CPP_POST_PROCESS", "1")
os.environ.pop("TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES", None)

import pytest
import importlib

torch = importlib.import_module("torch")  # bench artifact, never imported by the ttnn package
import ttnn

sys.path.insert(0, str(Path(__file__).parent))
import sf_bench as sf  # noqa: E402

TT = {
    torch.bfloat16: ttnn.bfloat16,
    torch.float32: ttnn.float32,
    torch.int32: ttnn.int32,
    "u16": ttnn.uint16,
    "u32": ttnn.uint32,
}


def make_x(shape, dt, device, layout):
    torch.manual_seed(1)
    if dt == "u16":
        xt = torch.randint(0, 65535, shape, dtype=torch.int32)
        tt = ttnn.from_torch(xt, dtype=ttnn.uint16, layout=layout, device=device)
    elif dt == torch.int32:
        xt = torch.randint(-(2**31), 2**31 - 1, shape, dtype=torch.int32)
        tt = ttnn.from_torch(xt, dtype=ttnn.int32, layout=layout, device=device)
    else:
        xt = torch.randn(shape, dtype=torch.float32).to(dt)
        tt = ttnn.from_torch(xt, dtype=TT[dt], layout=layout, device=device)
    return xt, tt


def make_idx(shape, D, idt, device, layout, oob=True):
    torch.manual_seed(2)
    hi = D + (7 if oob else 0)
    it = torch.randint(0, hi, shape, dtype=torch.int64)
    tt = ttnn.from_torch(it.to(torch.int32), dtype=TT[idt], layout=layout, device=device)
    return it, tt


def golden(xt, dim, it):
    D = xt.shape[dim]
    ic = it.clamp(max=D - 1)
    # The index may be smaller than x on the other dims: slice x to the index extents there.
    sl = tuple(slice(0, it.shape[k]) if k != (dim % xt.dim()) else slice(None) for k in range(xt.dim()))
    return torch.gather(xt[sl], dim, ic)


def to_host(t, dt):
    r = ttnn.to_torch(t)
    if dt == "u16":
        r = r.to(torch.int32) & 0xFFFF
    return r


def check(out, xt, dim, it, dt):
    ref = golden(xt, dim, it)
    got = to_host(out, dt)
    if dt == "u16":
        ref = ref.to(torch.int32)
    assert got.shape == ref.shape, (got.shape, ref.shape)
    if got.dtype.is_floating_point:
        ok = torch.equal(
            got.view(torch.int16 if got.dtype == torch.bfloat16 else torch.int32),
            ref.to(got.dtype).view(torch.int16 if got.dtype == torch.bfloat16 else torch.int32),
        )
    else:
        ok = torch.equal(got.to(torch.int64), ref.to(torch.int64))
    return ok


RM, TL = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
# name: (x_shape, idx_shape, dim, layout)
FORMS = {
    "rm_w": ((3, 1000), (3, 700), -1, RM),
    "rm_w_odd": ((2, 999), (2, 333), -1, RM),
    "rm_h": ((64, 200), (40, 200), -2, RM),
    "rm_b": ((5, 3, 64), (4, 3, 64), 0, RM),
    "tile_w": ((64, 96), (50, 40), -1, TL),
    "tile_h": ((96, 64), (40, 50), -2, TL),
    "tile_b": ((3, 32, 64), (2, 32, 64), 0, TL),
}
# config name: (variant, reader_share_64, balanced_chunk)
CONFIGS = {
    "base": (0, 0, False),
    "unroll": (1, 0, False),
    "pack": (2, 0, False),
    "split": (2, 32, False),
    "bal": (2, 0, True),
    "split_bal": (2, 32, True),
    "unroll_split_bal": (1, 32, True),
    "unroll_bal": (1, 0, True),
    # explicit RM chunk (elements): more, smaller units per core (select overlaps the next index read)
    "unroll_split_c704": (1, 32, 704),
    "unroll_split_c352": (1, 32, 352),
    "unroll_split_c176": (1, 32, 176),
    "unroll_c352": (1, 0, 352),
    "u16b_c352": (3, 0, 352),
    "u16b_split_c352": (3, 32, 352),
    "pack_c352": (2, 0, 352),
    "rec": (1, 0, "policy"),
    "rec_split": (1, 32, "policy"),
}


@pytest.mark.parametrize("cfg", list(CONFIGS))
@pytest.mark.parametrize("idt", ["u32", "u16"])
@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float32, "u16", torch.int32], ids=["bf16", "fp32", "u16", "i32"])
@pytest.mark.parametrize("form", list(FORMS))
def test_correct(device, form, dt, idt, cfg):
    xs, ixs, dim, layout = FORMS[form]
    if layout == TL and dt == "u16":
        pytest.skip("uint16 TILE not exercised")
    variant, share, bal = CONFIGS[cfg]
    xt, xtt = make_x(xs, dt, device, layout)
    it, itt = make_idx(ixs, xs[dim], idt, device, layout)
    chunk = None
    rows = 1
    for v in ixs[:-1]:
        rows *= v
    if bal == "policy" and layout == RM:
        chunk = sf.policy_chunk(rows, ixs[-1], sf.grid_key(device))
    elif bal is True and layout == RM:
        chunk = sf.balanced_chunk(rows, ixs[-1], sf.grid_key(device))
    elif bal and layout == RM:
        chunk = bal
    out, plan = sf.run(xtt, dim, itt, variant=variant, reader_share_64=share, chunk=chunk)
    assert check(out, xt, dim, it, dt), f"{form} {cfg}: mismatch (plan unit {plan.unit_elems})"
    if layout == RM and dim == -1 or form == "rm_w":
        res = sf.make_resident(xt if dt != "u16" else xt, TT.get(dt, ttnn.uint16), device)
        out2, _ = sf.run(xtt, dim, itt, variant=variant, reader_share_64=share, chunk=chunk, resident=res)
        assert check(out2, xt, dim, it, dt), f"{form} {cfg} resident: mismatch"


# ----------------------------------------------------------------------------------------------- perf
_RAW_OFFSET = 0
_FREQ = None


def read_profile(device):
    """-> (kernel_ns, {zone: {(x, y, risc): total_cycles}}) of the newest program."""
    global _RAW_OFFSET, _FREQ
    ttnn.ReadDeviceProfiler(device)
    root = Path(os.environ.get("TT_METAL_HOME", ".")) / "generated/profiler"
    path = root / ".logs/profile_log_device.csv"
    if path.stat().st_size < _RAW_OFFSET:
        _RAW_OFFSET = 0
    with path.open() as f:
        f.seek(_RAW_OFFSET)
        lines = f.readlines()
        _RAW_OFFSET = f.tell()
    progs = defaultdict(list)
    for line in lines:
        if "CHIP_FREQ[MHz]:" in line:
            _FREQ = float(line.split("CHIP_FREQ[MHz]:")[1].split(",")[0])
        r = [v.strip() for v in line.split(",")]
        if len(r) < 12 or r[11] not in ("ZONE_START", "ZONE_END"):
            continue
        progs[r[7]].append(r)
    if not progs:
        return None, {}
    key = max(progs, key=lambda k: int(k) if k.isdigit() else -1)
    rows = progs[key]
    open_ = {}
    zones = defaultdict(lambda: defaultdict(int))
    kstart, kend = None, None
    for r in rows:
        core = (int(r[1]), int(r[2]), r[3])
        name, typ, t = r[10], r[11], int(r[5])
        if name.endswith("-KERNEL"):
            if typ == "ZONE_START":
                kstart = t if kstart is None else min(kstart, t)
            else:
                kend = t if kend is None else max(kend, t)
            continue
        if typ == "ZONE_START":
            open_[(core, name)] = t
        elif (core, name) in open_:
            zones[name][core] += t - open_.pop((core, name))
    return (kend - kstart) * 1000.0 / _FREQ, zones


PERF_CASES = {
    # name: (x_shape, idx_shape, dim, layout, x dtype, idx dtype, resident)
    "rm_vocab_res": ((1, 151936), (1, 151936), -1, RM, torch.bfloat16, "u32", True),
    "rm_vocab": ((1, 151936), (1, 151936), -1, RM, torch.bfloat16, "u32", False),
    "rm_4x65536_res": ((4, 65536), (4, 65536), -1, RM, torch.bfloat16, "u32", True),
    "rm_2x65536_fp32_res": ((2, 65536), (2, 65536), -1, RM, torch.float32, "u32", True),
    "rm_u16idx_res": ((1, 60000), (1, 151936), -1, RM, torch.bfloat16, "u16", True),
    "rm_h_64x2048": ((64, 2048), (64, 2048), -2, RM, torch.bfloat16, "u32", False),
    "tile_w_64x8192": ((64, 8192), (64, 8192), -1, TL, torch.bfloat16, "u32", False),
    "tile_h_2048x256": ((2048, 256), (2048, 256), -2, TL, torch.bfloat16, "u32", False),
}


def test_perf(device):
    cases = os.environ.get("SF_PERF_CASES", "rm_vocab_res").split(",")
    cfgs = os.environ.get("SF_CONFIGS", "base,unroll,pack").split(",")
    lines = []
    for cname in cases:
        xs, ixs, dim, layout, dt, idt, resident = PERF_CASES[cname]
        xt, xtt = make_x(xs, dt, device, layout)
        it, itt = make_idx(ixs, xs[dim], idt, device, layout)
        res = sf.make_resident(xt, TT[dt], device) if resident else None
        rows = 1
        for v in ixs[:-1]:
            rows *= v
        for cfg in cfgs:
            variant, share, bal = CONFIGS[cfg]
            chunk = sf.balanced_chunk(rows, ixs[-1], sf.grid_key(device)) if (bal is True and layout == RM) else None
            if bal == "policy" and layout == RM:
                chunk = sf.policy_chunk(rows, ixs[-1], sf.grid_key(device))
            elif bal is not True and bal and layout == RM:
                chunk = bal
            ttnn.synchronize_device(device)
            read_profile(device)  # flush
            out, plan = sf.run(xtt, dim, itt, variant=variant, reader_share_64=share, chunk=chunk, resident=res)
            ttnn.synchronize_device(device)
            ns, zones = read_profile(device)
            assert ns is not None, "no profiler data"
            ok = check(out, xt, dim, it, dt)
            wsel = max(zones["wr_select"].values()) if zones["wr_select"] else 0
            rsel = max(zones["rd_select"].values()) if zones["rd_select"] else 0
            wk = max(zones["wr_kernel"].values()) if zones["wr_kernel"] else 0
            _, _, _, mpc = sf.pdm._split(plan.grid, plan.total_units)
            line = (
                f"{cname:22s} {cfg:18s} unit={plan.unit_elems:5d} units={plan.total_units:4d} maxpc={mpc} "
                f"kernel_ns={ns:9.0f} wr_select_busiest_cyc={wsel:7d} rd_select_busiest_cyc={rsel:7d} "
                f"wr_kernel_busiest_cyc={wk:7d} exact={ok}"
            )
            print(line)
            lines.append(line)
            assert ok, line
        if res is not None:
            ttnn.deallocate(res)
    rep = os.environ.get("SF_REPORT")
    if rep:
        with open(rep, "a") as f:
            f.write("\n".join(lines) + "\n")
