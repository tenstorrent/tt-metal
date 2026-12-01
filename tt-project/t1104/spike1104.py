"""t1104 spike (one blx04 job, no model load): one block and one conv over frames of the learned latent upscaler on the
4x8 mesh, at 48x84 and 32x56, each against the node's torch output on the same input (prep1104.py's files), timed warm.

run1104.sh copies this file into the tree's tests folder and runs `-k test_t1104_spike`. Every probe appends one line
to <data>/spike/results.jsonl (fsynced), so a job stopped by the clock keeps what it measured; probes run most
important first and one is skipped when too little time is left. Reads only derived files under <data>/ref.
"""
import json
import os
import time
import traceback

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

import ttnn

from ....models.vae.minimax_h3 import encoder_minimax_h3 as enc
from ....models.vae.minimax_h3.latent_upscaler_minimax_h3 import BLOCKING, CHANNELS, Block, Temporal, ZeroPadConv
from ....parallel.manager import CCLManager
from .common import MESH_4X8_RING

DATA = os.environ.get("T1104_DATA", "/home/smarton/fasth3/data/t1104")
REF, OUT = DATA + "/ref", DATA + "/spike"
DEADLINE = float(os.environ.get("T1104_DEADLINE") or time.time() + 450)
JOB = os.environ.get("T1104_JOB", "")
SWEEP = [(320, 32, 1, 8, 16), (640, 32, 1, 8, 8), (160, 160, 1, 4, 8), (64, 320, 1, 4, 8), (128, 128, 1, 4, 8),
         (64, 128, 1, 8, 16)]


def emit(row):
    row.update(job=JOB, at=round(time.time(), 1))
    with open(OUT + "/results.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())
    print("T1104", json.dumps(row), flush=True)


def probe(name, need_s, fn):
    left = DEADLINE - time.time()
    if left < need_s:
        emit({"probe": name, "skipped": f"{left:.0f} s left, needs {need_s}"})
        return None
    t0 = time.time()
    try:
        row = fn() or {}
        row.update(probe=name, ok=True, wall_s=round(time.time() - t0, 1))
        emit(row)
        return row
    except Exception as e:  # a probe that fails must not cost the ones after it
        emit({"probe": name, "ok": False, "wall_s": round(time.time() - t0, 1), "error": repr(e)[:800],
              "trace": traceback.format_exc()[-1500:]})
        return None


def npy(name):
    return torch.from_numpy(np.load(f"{REF}/{name}.npy")).float()


def put(x_thwc, mesh, dtype):
    """torch [T, H, W, C] -> (1, T/8, H/4, W, C) a chip: rows over mesh axis 0, frames over mesh axis 1."""
    mapper = ttnn.ShardTensor2dMesh(mesh, dims=(2, 1), mesh_shape=tuple(mesh.shape))
    return ttnn.from_torch(x_thwc[None].contiguous(), dtype=dtype, device=mesh, layout=ttnn.ROW_MAJOR_LAYOUT,
                           mesh_mapper=mapper)


def get(x, mesh, cols=None):
    shards = ttnn.get_device_tensors(x)
    rows, ncols = tuple(mesh.shape)
    cols = range(ncols) if cols is None else cols
    return torch.cat([torch.cat([ttnn.to_torch(shards[i * ncols + j]).float() for j in cols], dim=1)
                      for i in range(rows)], dim=2)[0]


def dot(a, b):
    return float((a * b).sum(dtype=torch.float64))


def pcc(a, b):
    a = a - float(a.mean(dtype=torch.float64))
    b = b - float(b.mean(dtype=torch.float64))
    return dot(a, b) / max((dot(a, a) * dot(b, b)) ** 0.5, 1e-30)


def compare(got, ref, x=None):
    d = got - ref
    row = {"pcc_out": pcc(got, ref), "rel_rms_out": (dot(d, d) / dot(ref, ref)) ** 0.5,
           "max_abs_diff": float(d.abs().max()), "ref_abs_max": float(ref.abs().max())}
    if x is not None:  # the block's own branch: the output is mostly its input, so its PCC alone says little
        br = ref - x
        row.update(pcc_branch=pcc(got - x, br), rel_rms_branch=(dot(d, d) / dot(br, br)) ** 0.5)
    return row


def clock(mesh, fn):
    ttnn.synchronize_device(mesh)
    t = time.perf_counter()
    out = fn()
    ttnn.synchronize_device(mesh)
    return time.perf_counter() - t, out


def warm(mesh, fn, n=3):
    times = []
    for _ in range(n):
        dt, y = clock(mesh, fn)
        ttnn.deallocate(y)
        times.append(round(dt * 1e3, 2))
    return {"warm_ms": times, "warm_min_ms": min(times), "warm_med_ms": sorted(times)[len(times) // 2]}


def staged(mesh, m, x):
    """One pass with a device sync after every stage: where the block's time goes."""
    out = {}

    def st(name, fn):
        dt, y = clock(mesh, fn)
        out[name] = round(dt * 1e3, 2)
        return y

    if isinstance(m, Block):
        h = st("norm1", lambda: m.norm1(x, fuse_silu=True))
        h = st("halo1", lambda h=h: m.conv1.halo(h))
        h = st("conv1", lambda h=h: m.conv1.conv(h))
        h = st("norm2", lambda h=h: m.norm2(h, fuse_silu=True))
        h = st("halo2", lambda h=h: m.conv2.halo(h))
        h = st("conv2", lambda h=h: m.conv2.conv(h))
    else:
        h = st("norm", lambda: m.norm(x, fuse_silu=True))
        h = st("halo", lambda h=h: m.conv.halo(h))
        h = st("conv", lambda h=h: m.conv.conv(h))
    ttnn.deallocate(st("add", lambda h=h: ttnn.add(x, h)))
    out["sum"] = round(sum(out.values()), 2)
    return out


def build(cls, x_t, weights, prefix, mesh, ccl, dtype, blocking=BLOCKING):
    T, H, W, _ = x_t.shape
    rows, cols = tuple(mesh.shape)
    m = cls((T // cols, H // rows, W), mesh_device=mesh, ccl_manager=ccl, dtype=dtype, blocking=blocking)
    m.load_torch_state_dict({k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)})
    return m


def block_probe(cls, x_t, ref_t, weights, prefix, mesh, ccl, dtype, keep=None):
    t0 = time.time()
    m = build(cls, x_t, weights, prefix, mesh, ccl, dtype)
    row = {"shape": list(x_t.shape), "dtype": str(dtype), "blocking": list(BLOCKING), "load_s": round(time.time() - t0, 1)}
    x = put(x_t, mesh, dtype)
    cold, y = clock(mesh, lambda: m(x))
    row["cold_s"] = round(cold, 2)
    if ref_t is not None:
        row.update(compare(get(y, mesh), ref_t, x_t))
    ttnn.deallocate(y)
    row.update(warm(mesh, lambda: m(x)))
    row["stages_ms"] = staged(mesh, m, x)
    if keep is not None:
        keep.update(m=m, x=x)
    return row


@pytest.mark.parametrize(("mesh_device", "device_params"), [MESH_4X8_RING], indirect=["mesh_device", "device_params"])
def test_t1104_spike(mesh_device):
    os.makedirs(OUT, exist_ok=True)
    mesh = mesh_device
    ccl = CCLManager(mesh_device=mesh, topology=ttnn.Topology.Linear)
    w = load_file(REF + "/spike-weights.safetensors")
    bf16, fp32 = ttnn.bfloat16, ttnn.float32
    emit({"probe": "start", "mesh": list(tuple(mesh.shape)), "left_s": round(DEADLINE - time.time())})
    x_hi, rb_hi = npy("x_hi"), npy("rb_hi")
    hi = {}
    first = probe("rb_hi_bf16", 150, lambda: block_probe(Block, x_hi, rb_hi, w, "hi.", mesh, ccl, bf16, keep=hi))

    def two_pass_variance():
        enc.MINIMAX_H3_ONE_PASS_VARIANCE = False
        try:
            cold, y = clock(mesh, lambda: hi["m"](hi["x"]))
            row = compare(get(y, mesh), rb_hi, x_hi)
            ttnn.deallocate(y)
            row.update(warm(mesh, lambda: hi["m"](hi["x"])), cold_s=round(cold, 2))
            return row
        finally:
            enc.MINIMAX_H3_ONE_PASS_VARIANCE = True

    if hi:
        probe("rb_hi_bf16_two_pass_variance", 60, two_pass_variance)
    x_lo, rb_lo = npy("x_lo"), npy("rb_lo")
    probe("rb_lo_bf16", 60, lambda: block_probe(Block, x_lo, rb_lo, w, "lo.", mesh, ccl, bf16))
    probe("tc_hi_bf16", 80, lambda: block_probe(Temporal, rb_hi, npy("tc_hi"), w, "thi.", mesh, ccl, bf16))
    probe("tc_lo_bf16", 60, lambda: block_probe(Temporal, rb_lo, npy("tc_lo"), w, "tlo.", mesh, ccl, bf16))

    # conv blocking sweep at 48x84: the 3x3 conv alone on the first block's own input, each against the baseline's output
    if hi:
        m = hi["m"]
        xin = m.conv1.halo(m.norm1(hi["x"], fuse_silu=True))
        y = m.conv1.conv(xin)
        base = get(y, mesh, cols=[0])
        ttnn.deallocate(y)
        probe("conv_hi_base", 30, lambda: {"blocking": list(BLOCKING), **warm(mesh, lambda: m.conv1.conv(xin))})
        for blocking in SWEEP:
            def one(blocking=blocking):
                c = ZeroPadConv(CHANNELS, CHANNELS, (1, 3, 3), mesh_device=mesh, ccl_manager=ccl, dtype=bf16, blocking=blocking)
                c.load_torch_state_dict({"weight": w["hi.conv1.weight"], "bias": w["hi.conv1.bias"]})
                cold, y = clock(mesh, lambda: c.conv(xin))
                row = {"blocking": list(blocking), "cold_s": round(cold, 2), **compare(get(y, mesh, cols=[0]), base)}
                ttnn.deallocate(y)
                row.update(warm(mesh, lambda: c.conv(xin)))
                return row
            probe("conv_hi_" + "_".join(map(str, blocking)), 45, one)
        ttnn.deallocate(xin)
    hi.clear()
    probe("rb_hi_fp32", 90, lambda: block_probe(Block, x_hi, rb_hi, w, "hi.", mesh, ccl, fp32))
    # the other two sizes, time only: 26 rows run as 28 and 30 as 32 (rows a multiple of the 4 mesh rows)
    for name, x_t, prefix in (("rb_lo28x46", x_lo[:, :28, :46], "lo."), ("rb_lo32x40", x_lo[:, :, :40], "lo."),
                              ("rb_hi48x64", x_hi[:, :, :64], "hi.")):
        probe(name + "_bf16_time", 50, lambda x_t=x_t, prefix=prefix: block_probe(Block, x_t, None, w, prefix, mesh, ccl, bf16))
    probe("tc_hi_fp32", 80, lambda: block_probe(Temporal, rb_hi, npy("tc_hi"), w, "thi.", mesh, ccl, fp32))
    emit({"probe": "end", "left_s": round(DEADLINE - time.time())})
    assert first is not None, "the first probe (one block at 48x84, bf16) did not finish"
