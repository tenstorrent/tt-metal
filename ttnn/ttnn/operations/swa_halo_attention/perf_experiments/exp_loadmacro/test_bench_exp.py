# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""exp_loadmacro single-core bench: the op's exp chain (fp32 tiles in DEST, Sub bcast col -> exp(scale x) -> fp32
pack) per variant. One generic_op per variant in VARIANTS order (read DEVICE KERNEL DURATION from the --profile ops
CSV in that order). Correctness gate: finite, -inf -> exactly 0, relative error vs fp64 below 1e-3; the error numbers
are printed (EXPBENCH lines), never asserted on.

run: scripts/run_safe_pytest.sh --profile --no-py-zones <this file>
"""
import json
import os
import struct
from pathlib import Path

import numpy as np
import pytest
import ttnn

HERE = Path(__file__).parent
SCALE = 192**-0.5
R, C = 8, 6
ITERS = int(os.environ.get("EXPBENCH_ITERS", "20"))
VARIANTS = [("base", 6), ("sp", 20), ("splm", 21), ("prop", 22)]  # base = j6, the op's exp today
_sel = os.environ.get("EXPBENCH_VARIANTS")
if _sel:
    VARIANTS = [v for v in VARIANTS if v[0] in _sel.split(",")]


def _src_hash():
    """Kernel-cache key over the kernel-local sources (the JIT cache does not always see header edits)."""
    import hashlib

    h = hashlib.sha1()
    for f in ("bench_compute.cpp", "exp_variants.hpp", "swa_exp_nonpos_splm.hpp"):
        h.update((HERE / f).read_bytes())
    return h.hexdigest()[:12]


def _bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _tf32(a):
    a = np.asarray(a, np.float32).copy()
    u = a.view(np.uint32)
    fin = np.isfinite(a)
    u[fin] &= np.uint32(0xFFFFE000)
    return a


def make_inputs():
    rng = np.random.default_rng(1)
    n = R * C * 1024
    parts = [
        -rng.uniform(0, 89, 26000),
        -np.logspace(-7, 1, 12000),
        -rng.uniform(85, 110, 3000),
        np.zeros(64),
        np.full(512, -np.inf),
        -np.logspace(2.5, 30, 200),  # deep finite x (scaled below)
        rng.uniform(0, 88.5, 4000),  # x > 0: outside the op's guarantee (scale > 0); domain probe only
    ]
    x = np.concatenate(parts)
    x = np.concatenate([x, -rng.uniform(0, 30, n - len(x))])
    rng.shuffle(x)
    s = _tf32((x / SCALE).astype(np.float32))
    return s


def _cfg():
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
    )


def _shard_cfg(rows, cols):
    core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    return ttnn.create_sharded_memory_config(
        shape=(rows, cols),
        core_grid=core,
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def run_variant(device, s_t, m_t, vid):
    core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([R * 32, C * 32]), ttnn.float32, ttnn.TILE_LAYOUT, device, _shard_cfg(R * 32, C * 32)
    )
    k = ttnn.KernelDescriptor(
        kernel_source=str(HERE / "bench_compute.cpp"),
        core_ranges=core,
        compile_time_args=[R, C, ITERS, _bits(SCALE)],
        defines=[("EXP_VARIANT", str(vid)), ("EXPV_SRC_HASH", _src_hash())],
        runtime_args=[],
        config=_cfg(),
    )
    cbs = [
        ttnn.cb_descriptor_from_sharded_tensor(0, s_t),
        ttnn.cb_descriptor_from_sharded_tensor(1, m_t),
        ttnn.cb_descriptor_from_sharded_tensor(16, out),
    ]
    prog = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=cbs)
    return ttnn.generic_op([s_t, m_t, out], prog)


def errors(s, y):
    s64 = np.float64(s)
    xs = np.float64(np.float32(s) * np.float32(SCALE))  # the fp32 argument the exp sees
    ref = np.exp(s64 * SCALE)  # true function
    ref_x = np.exp(xs)
    y64 = np.float64(y)
    res = {}
    res["nonfinite"] = int((~np.isfinite(y)).sum())
    neginf = np.isneginf(s)
    res["neginf_not_zero"] = int((y[neginf] != 0).sum())
    deep = (xs < -88.8) & np.isfinite(s)
    res["deep_max"] = float(np.abs(y64[deep]).max()) if deep.any() else 0.0
    for name, r in (("true", ref), ("fp32arg", ref_x)):
        for lo, tag in ((2e-38, "normal"), (1e-6, "gt1e-6")):
            m = (r > lo) & np.isfinite(s) & (xs <= 0)
            rel = np.abs(y64[m] - r[m]) / r[m]
            res[f"maxrel_{name}_{tag}"] = float(rel.max())
    pos = (xs > 0) & (xs < 88.5)
    res["maxrel_fp32arg_pos"] = float((np.abs(y64[pos] - ref_x[pos]) / ref_x[pos]).max())
    m = (ref_x > 1e-6) & np.isfinite(s) & (xs <= 0)
    rel = (y64[m] - ref_x[m]) / ref_x[m]
    res["meanrel_fp32arg_gt1e-6"] = float(rel.mean())
    return res


def test_bench_exp(device):
    import torch

    s = make_inputs()
    s_2d = torch.from_numpy(s.reshape(R * 32, C * 32))
    s_t = ttnn.from_torch(
        s_2d, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=_shard_cfg(R * 32, C * 32)
    )
    m_t = ttnn.from_torch(
        torch.zeros(R * 32, 32),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=_shard_cfg(R * 32, 32),
    )
    s_back = ttnn.to_torch(s_t).numpy().reshape(-1)
    s_flat = s_2d.numpy().reshape(-1)
    assert np.array_equal(s_back.view(np.uint32), s_flat.view(np.uint32))
    outs = {}
    for name, vid in VARIANTS:
        out = run_variant(device, s_t, m_t, vid)
        y = ttnn.to_torch(out).numpy().reshape(-1).astype(np.float32)
        outs[name] = y
        e = errors(s_flat, y)
        if "base" in outs and name != "base":
            e["bit_identical_to_base"] = bool(np.array_equal(y.view(np.uint32), outs["base"].view(np.uint32)))
            fin = np.isfinite(s_flat)
            b = np.float64(outs["base"][fin])
            e["maxdiff_vs_base_rel"] = float(np.max(np.abs(np.float64(y[fin]) - b) / np.maximum(b, 1e-30)))
        print("EXPBENCH", json.dumps({"variant": name, "iters": ITERS, "tiles": R * C, **e}))
        ttnn.deallocate(out)
    for a, b in (("sp", "splm"), ("splm", "prop")):
        if a in outs and b in outs:
            print(
                f"EXPBENCH {a}_vs_{b}_bit_identical",
                bool(np.array_equal(outs[a].view(np.uint32), outs[b].view(np.uint32))),
            )
    for name, _ in VARIANTS:
        y = outs[name]
        e = errors(s_flat, y)
        assert e["nonfinite"] == 0, name
        assert e["neginf_not_zero"] == 0, name
        assert e["deep_max"] < 1.2e-38, name
        assert e["maxrel_true_normal"] < 1e-3, name


def test_debug(device):
    """EXPBENCH_DEBUG=<variant name>: run one variant, print where (tile row, tile col) the error is."""
    import torch

    name = os.environ.get("EXPBENCH_DEBUG")
    if not name:
        pytest.skip("EXPBENCH_DEBUG not set")
    vid = dict(VARIANTS)[name] if name in dict(VARIANTS) else int(name)
    s = make_inputs()
    s_2d = torch.from_numpy(s.reshape(R * 32, C * 32))
    s_t = ttnn.from_torch(
        s_2d, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=_shard_cfg(R * 32, C * 32)
    )
    m_t = ttnn.from_torch(
        torch.zeros(R * 32, 32),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=_shard_cfg(R * 32, 32),
    )
    out = run_variant(device, s_t, m_t, vid)
    y = ttnn.to_torch(out).numpy().astype(np.float32)
    s2 = s_2d.numpy()
    ref = np.exp(np.float64(s2) * SCALE)
    fin = np.isfinite(s2)
    rel = np.where(fin & (ref > 1e-30), np.abs(np.float64(y) - ref) / np.maximum(ref, 1e-300), 0.0)
    rel = np.where(np.isneginf(s2), np.abs(np.float64(y)), rel)
    bad = rel > 1e-4
    rr = bad.reshape(R, 32, C, 32).sum(axis=(0, 2))
    print("DEBUG bad count", int(bad.sum()), "of", bad.size)
    np.set_printoptions(linewidth=250, threshold=100000)
    print("DEBUG bad per (row in tile, col in tile):")
    print(rr)
    idx = np.argwhere(bad)[:12]
    for i, j in idx:
        print("DEBUG", i, j, "x", float(s2[i, j]) * SCALE, "y", float(y[i, j]), "ref", float(ref[i, j]))
