# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""e4m3_loadmacro bake-off: the aten_typecast E4m3 chain element (fp32 DEST -> float8_e4m3fn grid, RNE) — baseline
sfpi element vs the exact 3-MAD algorithm, plain and SFPLOADMACRO-scheduled (see e4m3_variants.hpp).

Two benches, both measured in-process (DEVICE KERNEL DURATION [ns] from the device profiler):
  * whole op: the real aten_typecast program (its reader / writer / work split) with the compute kernel's E4m3
    element swapped (kdirs/impl<N>/, the descriptor's KERNEL_DIR pointed there);
  * isolated SFPU: one core, one tile in DEST, the element applied `reps` times on the math thread.
Correctness (exact vs torch) is the only pass/fail; perf is reported, never asserted.

Selection (env): E4M3_IMPLS="0,1,2,3,4,5", E4M3_WHOLE_SHAPES="focus" | "domain".
"""

import os

os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")
os.environ.setdefault("TT_METAL_PROFILER_CPP_POST_PROCESS", "1")
os.environ.setdefault("TT_METAL_LOGGER_LEVEL", "error")

import json
import math
from pathlib import Path

import pytest
import ttnn
from loguru import logger

import ttnn.operations.aten_typecast.aten_typecast_program_descriptor as pd

HERE = Path(__file__).resolve().parent
IMPL_NAMES = {
    0: "baseline",
    1: "mad3_plain",
    2: "mad3_lm",
    3: "mad3_lm_tile",
    4: "mad3nan_plain",
    5: "mad3nan_lm_tile",
}
NAN_TAIL = {4, 5}
IMPLS = [int(i) for i in os.environ.get("E4M3_IMPLS", "0,1,2,3,4,5").split(",")]
F8_MAX_INPUT = 464.0


class _TorchDtypes(dict):
    """torch dtypes by name, resolved on first use (no module-level torch import under ttnn/)."""

    def __missing__(self, name):
        import torch

        return getattr(torch, name)


TORCH = _TorchDtypes()
TTNN = {"float32": ttnn.float32, "bfloat16": ttnn.bfloat16, "int32": ttnn.int32}
RESULTS = HERE / "results.json"


def _save(key, value):
    data = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    data[key] = value
    RESULTS.write_text(json.dumps(data, indent=1, sort_keys=True))


# ---------------------------------------------------------------- measurement ----------------------------------------
def _kernel_ns(device):
    ttnn.ReadDeviceProfiler(device)
    total, found = 0.0, False
    for programs in (ttnn.get_latest_programs_perf_data() or {}).values():
        for program in programs:
            entry = (getattr(program, "program_analyses_results", None) or {}).get("DEVICE KERNEL DURATION [ns]")
            if entry is not None:
                total += float(entry.duration)
                found = True
    return total if found else None


def _measure(device, fn):
    ttnn.synchronize_device(device)
    ttnn.ReadDeviceProfiler(device)  # flush
    out = fn()
    ttnn.synchronize_device(device)
    return _kernel_ns(device), out


# ---------------------------------------------------------------- whole op -------------------------------------------
def _whole_op(device, x_dev, src, impl):
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(x_dev.shape)), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    old = pd.KERNEL_DIR
    pd.KERNEL_DIR = HERE / "kdirs" / f"impl{impl}"
    try:
        desc = pd.create_program_descriptor(x_dev, out, pd.select_recipe(src, "float8_e4m3fn"))
    finally:
        pd.KERNEL_DIR = old
    return ttnn.generic_op([x_dev, out], desc)


def _to_dev(x, src, device):
    return ttnn.from_torch(
        x.to(TORCH[src]), dtype=TTNN[src], layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def _check(actual, x, impl, label):
    """Exact (as values, -0.0 == +0.0) on finite |x| <= 464; returns how the rest behaved."""
    import torch  # local: no module-level torch import under ttnn/

    xf = x.double() if x.dtype != torch.int32 else x.double()
    inside = torch.isfinite(xf) & (xf.abs() <= F8_MAX_INPUT)
    ref = x.to(torch.float8_e4m3fn).to(torch.float32)
    a = actual.reshape(x.shape).to(torch.float32)
    same = (a == ref)[inside]
    if not bool(same.all()):
        bad = (~same).nonzero().flatten()[:6]
        xi, ai, ri = x[inside].flatten(), a[inside].flatten(), ref[inside].flatten()
        shown = "; ".join(f"x={xi[i].item()!r} got={ai[i].item()!r} torch={ri[i].item()!r}" for i in bad.tolist())
        pytest.fail(f"{IMPL_NAMES[impl]} {label}: {int((~same).sum())} mismatches: {shown}")
    outside = a[~inside]
    nonfinite = int((~torch.isfinite(outside)).sum())
    if impl in NAN_TAIL or impl == 0:
        assert nonfinite == outside.numel(), f"{IMPL_NAMES[impl]} {label}: finite output above 464"
    return {"checked": int(inside.sum()), "above464": int(outside.numel()), "above464_nonfinite": nonfinite}


def _float8_values():
    import torch  # local: no module-level torch import under ttnn/

    codes = torch.cat([torch.arange(0x00, 0x7F), torch.arange(0x80, 0xFF)])
    return codes.to(torch.uint8).view(torch.float8_e4m3fn)


def _over(values, shape):
    n = math.prod(shape)
    v = values.flatten()
    return v.repeat(-(-n // v.numel()))[:n].reshape(shape)


def _midpoint_set(td):
    import torch  # local: no module-level torch import under ttnn/

    v = _float8_values()[:0x7F].double()
    mid = torch.cat([(v[:-1] + v[1:]) / 2, torch.tensor([F8_MAX_INPUT], dtype=torch.float64)]).to(td)
    mid = mid[mid > 0]
    view = torch.int32 if td == torch.float32 else torch.int16
    b = mid.view(view)
    neigh = torch.cat([mid, (b + 1).view(td), (b - 1).view(td)])
    s = 2.0**-10
    reg = torch.tensor(
        [448.0, 449.0, 456.0, 463.0, 464.0, 384.0, 400.0, 416.0, 432.0, 0.0, s, 1.5 * s, 2 * s, 2.5 * s, 3 * s,
         2.0**-6, 2.0**-6 * (1 - 2.0**-5), 1.0625, 1.1875, 240.0, 248.0, 272.0, 288.0, 2.0**-30, 0.1, 2.0**-9,
         2.0**-130, 1.0e-40],
        dtype=torch.float64,
    ).to(td)  # fmt: skip
    vals = torch.cat([reg, neigh])
    return torch.cat([vals, -vals])


def _above_set(td):
    import torch  # local: no module-level torch import under ttnn/

    t = torch.tensor([464.0001, 465.0, 479.0, 480.0, 500.0, 511.0, 512.0, 1000.0, 3.0e38, float("inf"), float("nan")])
    t = t.to(td)
    return torch.cat([t, -t])


def _random_float(shape, td, seed=7):
    import torch  # local: no module-level torch import under ttnn/

    torch.manual_seed(seed)
    x = torch.randn(shape, dtype=torch.float32)
    scale = torch.exp2(torch.randint(-14, 9, shape).to(torch.float32))
    return (x * scale).clamp(-F8_MAX_INPUT, F8_MAX_INPUT).to(td)


def _correctness_inputs():
    """(label, src, tensor) sets."""
    import torch  # local: no module-level torch import under ttnn/

    sets = []
    bf_all = torch.arange(0, 1 << 16, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).reshape(256, 256)
    sets.append(("bf16_every_value", "bfloat16", bf_all.reshape(1, 1, 256, 256)))
    for src in ("float32", "bfloat16"):
        td = TORCH[src]
        sets.append((f"{src}_midpoints", src, _over(torch.cat([_midpoint_set(td), _above_set(td)]), (1, 1, 64, 128))))
        sets.append((f"{src}_random_2x3x64x512", src, _random_float((2, 3, 64, 512), td)))
        sets.append((f"{src}_random_1x1x2048x2048_multiblock", src, _random_float((1, 1, 2048, 2048), td, seed=11)))
    ints = torch.arange(-464, 465, dtype=torch.int32)
    extra = torch.tensor([465, -465, 479, 480, 500, 1000, 2**31 - 1, -(2**31)], dtype=torch.int32)
    sets.append(("int32_every_in_range", "int32", _over(torch.cat([ints, extra]), (1, 1, 64, 128))))
    torch.manual_seed(3)
    sets.append(("int32_random_2x3x64x512", "int32", torch.randint(-464, 465, (2, 3, 64, 512), dtype=torch.int32)))
    sets.append(
        (
            "int32_random_1x1x2048x2048_multiblock",
            "int32",
            torch.randint(-464, 465, (1, 1, 2048, 2048), dtype=torch.int32),
        )
    )
    return sets


@pytest.mark.parametrize("impl", IMPLS, ids=[IMPL_NAMES[i] for i in IMPLS])
def test_whole_op_correctness(device, impl):
    summary = {}
    for label, src, x in _correctness_inputs():
        out = _whole_op(device, _to_dev(x, src, device), src, impl)
        summary[label] = _check(ttnn.to_torch(out), x, impl, label)
    logger.info(f"{IMPL_NAMES[impl]}: exact on every set: {summary}")
    _save(f"correct/{IMPL_NAMES[impl]}", summary)


WHOLE_SHAPES = {
    "focus": [((2, 3, 64, 512), "bfloat16"), ((2, 3, 64, 512), "float32"), ((2, 3, 64, 512), "int32")],
    "domain": [
        ((2, 3, 64, 512), "bfloat16"),
        ((2, 3, 64, 512), "float32"),
        ((2, 3, 64, 512), "int32"),
        ((1, 1, 32, 32), "bfloat16"),
        ((1, 128, 3072), "bfloat16"),
        ((1, 128, 3072), "float32"),
        ((1, 128, 3072), "int32"),
        ((1, 1, 2048, 2048), "bfloat16"),
        ((1, 1, 2048, 2048), "float32"),
    ],
}


def test_whole_op_perf(device):
    import torch  # local: no module-level torch import under ttnn/

    which = os.environ.get("E4M3_WHOLE_SHAPES", "focus")
    order = IMPLS if os.environ.get("E4M3_REVERSE", "0") == "0" else list(reversed(IMPLS))
    rows = []
    for shape, src in WHOLE_SHAPES[which]:
        x = (
            torch.randint(-464, 465, shape, dtype=torch.int32)
            if src == "int32"
            else _random_float(shape, TORCH[src], seed=5)
        )
        x_dev = _to_dev(x, src, device)
        for impl in order:
            out = _whole_op(device, x_dev, src, impl)  # warm (compile) + correctness
            _check(ttnn.to_torch(out), x, impl, f"{shape} {src}")
            ns, _ = _measure(device, lambda: _whole_op(device, x_dev, src, impl))
            rows.append((str(shape), src, IMPL_NAMES[impl], ns))
            _save(f"whole/{which}/{os.environ.get('E4M3_TAG', 'run')}/{shape}/{src}/{IMPL_NAMES[impl]}", ns)
    lines = [f"whole op (DEVICE KERNEL DURATION, one fresh run each), set={which}"]
    base = {}
    for shape, src, name, ns in rows:
        if name == "baseline":
            base[(shape, src)] = ns
    for shape, src, name, ns in rows:
        b = base.get((shape, src))
        rel = f"{ns / b:6.3f}x" if b else ""
        lines.append(f"  {shape:20s} {src:9s} {name:16s} {ns:10.0f} ns  {rel}")
    logger.info("\n" + "\n".join(lines))


# ---------------------------------------------------------------- isolated SFPU ---------------------------------------
def _single_core():
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])


def _sharded_cfg():
    return ttnn.create_sharded_memory_config(
        shape=(32, 32),
        core_grid=_single_core(),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def _iso_op(device, x_dev, impl, reps, reinit, chain):
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, _sharded_cfg())
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=False
    )
    if x_dev.dtype in (ttnn.float32, ttnn.int32):
        modes = [ttnn.UnpackToDestMode.Default] * pd.NUM_CIRCULAR_BUFFERS
        modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
    k = ttnn.KernelDescriptor(
        kernel_source=str(HERE / "iso_compute.cpp"),
        core_ranges=_single_core(),
        compile_time_args=[reinit, chain],
        defines=[("E4M3_IMPL", str(impl))],
        runtime_args=[(ttnn.CoreCoord(0, 0), [reps])],
        config=cfg,
    )
    cbs = [ttnn.cb_descriptor_from_sharded_tensor(0, x_dev), ttnn.cb_descriptor_from_sharded_tensor(16, out)]
    return ttnn.generic_op([x_dev, out], ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=cbs))


ISO_REPS = int(os.environ.get("E4M3_ISO_REPS", "257"))


@pytest.mark.parametrize("src", ["float32", "bfloat16"])
def test_iso_perf(device, src):
    """Per-tile SFPU ns of the element alone (init hoisted), with init re-run per tile, and (float32 tile reinterpreted
    as int32) the two-element chain Typecast<Int32, Float32> + E4m3 with both inits per tile."""
    import torch  # local: no module-level torch import under ttnn/

    td = TORCH[src]
    x = _over(torch.cat([_midpoint_set(td), _random_float((1024,), td)]), (32, 32))
    x_dev = ttnn.from_torch(x, dtype=TTNN[src], layout=ttnn.TILE_LAYOUT, device=device, memory_config=_sharded_cfg())
    lines = [f"isolated SFPU, one tile ({src}), ns per tile = (t[reps={ISO_REPS}] - t[reps=1]) / {ISO_REPS - 1}"]
    modes = [("hoisted", 0, 0), ("reinit", 1, 0)]
    xi = None
    if src == "float32":
        modes.append(("i2f_chain", 1, 1))
        xi = torch.randint(-464, 465, (32, 32), dtype=torch.int32)
        xi_dev = ttnn.from_torch(
            xi, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=_sharded_cfg()
        )
    for mode, reinit, chain in modes:
        for impl in IMPLS:
            dev_in = xi_dev if chain else x_dev
            ref_in = xi if chain else x
            t1, out1 = _measure(device, lambda: _iso_op(device, dev_in, impl, 1, reinit, chain))
            _check(ttnn.to_torch(out1), ref_in, impl, f"iso {mode} reps=1")
            tr, outr = _measure(device, lambda: _iso_op(device, dev_in, impl, ISO_REPS, reinit, chain))
            if not chain:
                _check(ttnn.to_torch(outr), ref_in, impl, f"iso {mode} reps={ISO_REPS}")
            per = (tr - t1) / (ISO_REPS - 1)
            lines.append(f"  {mode:10s} {IMPL_NAMES[impl]:16s} {per:8.1f} ns/tile   (t1={t1:.0f}, tR={tr:.0f})")
            _save(f"iso/{src}/{mode}/{IMPL_NAMES[impl]}", per)
    logger.info("\n" + "\n".join(lines))
