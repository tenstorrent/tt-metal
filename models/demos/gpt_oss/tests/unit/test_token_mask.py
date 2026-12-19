# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""dflash/token_mask.py: the on-device xgrammar token mask of the batched DFlash verify logits.

On the 1x4 mesh (gpt-oss-20b: W 50272 columns per device, V 201088): random BF16 (and BFLOAT8_B) logits and per-row
masks mixing unconstrained rows (all -1), sparse grammar-like rows, single-token rows, dense random rows, contiguous
token ranges and rows allowed on one device only. The op's output must equal a torch reference bit for bit (disallowed
tokens -inf, the rest unchanged), eagerly and from a trace replayed after a new mask and new logits were uploaded into
the same tensors.

test_token_mask_bench (TOKEN_MASK_BENCH=1) times the op by trace replay (10 calls per trace, median of 50 replays).
Measured on one P300X2 (us, R = 32 / 64 / 256): every row constrained, sparse
(1-2000 random allowed tokens) 40 / 68 / 201, single token 22 / 33 / 102, one token range 38 / 65 / 218, 97% allowed
38 / 64 / 189, dense random (50%, worst case) 57 / 103 / 343; one constrained row (sparse) 21 / 22 / 44; no row
constrained 13 / 15 / 33. BFLOAT8_B input (typecast + mask, all sparse) 54 / 95 / 321 (typecast alone 17 / 32 / 114).
Host: host_tensor() 80 / 134 / 347, upload 66 / 132 / 505 (synchronized).
"""

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.gpt_oss.tt.dflash.token_mask import TokenMask

W, V = 50272, 201088
WORDS = -(-V // 32)
KINDS = ("all", "sparse", "single", "dense", "most", "range", "shard")
MESH = [((1, 4), {"fabric_config": None, "trace_region_size": 32 * 1024 * 1024})]


def pack(allowed):
    """bool [R, V] -> xgrammar int32 words [R, ceil(V / 32)]."""
    R = allowed.shape[0]
    a = torch.zeros(R, WORDS * 32, dtype=torch.int64)
    a[:, :V] = allowed.long()
    w = (a.reshape(R, WORDS, 32) << torch.arange(32)).sum(-1)
    return (((w + (1 << 31)) % (1 << 32)) - (1 << 31)).to(torch.int32)


def make_mask(kinds, g):
    rows = []
    for k in kinds:
        a = torch.zeros(V, dtype=torch.bool)
        if k == "all":
            a[:] = True
        elif k == "sparse":
            a[torch.randint(0, V, (int(torch.randint(1, 2000, (1,), generator=g)),), generator=g)] = True
        elif k == "single":
            a[int(torch.randint(0, V, (1,), generator=g))] = True
        elif k == "dense":
            a = torch.rand(V, generator=g) < 0.5
        elif k == "most":  # (e.g. inside a JSON string: nearly everything allowed)
            a = torch.rand(V, generator=g) < 0.97
        elif k == "range":
            lo = int(torch.randint(0, V - 5000, (1,), generator=g))
            a[lo : lo + int(torch.randint(1, 5000, (1,), generator=g))] = True
        elif k == "shard":
            d = int(torch.randint(0, 4, (1,), generator=g))
            a[d * W : (d + 1) * W] = torch.rand(W, generator=g) < 0.1
        rows.append(a)
    return pack(torch.stack(rows))


def reference(x, mask):
    """x [R, 4 W] BF16, mask [R, WORDS] int32 -> masked BF16."""
    v = torch.arange(x.shape[1])
    bits = (mask.long()[:, (v // 32).clamp(max=WORDS - 1)] >> (v % 32)) & 1
    ok = (bits == 1) | (v >= V)
    return torch.where(ok, x, torch.tensor(float("-inf"), dtype=torch.bfloat16))


def logits_host(mesh, x, dtype):
    return ttnn.from_torch(x.reshape(1, 1, *x.shape), dtype=dtype, layout=ttnn.TILE_LAYOUT,
                           mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=3))  # fmt: skip


def to_host(mesh, t):
    return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=3))[0, 0]


def expect_equal(got, want, what):
    assert got.dtype == torch.bfloat16 and want.dtype == torch.bfloat16 and got.shape == want.shape
    gi, wi = got.view(torch.int16), want.view(torch.int16)
    bad = (gi != wi).sum().item()
    assert bad == 0, f"{what}: {bad} of {gi.numel()} elements differ"


def kinds_for(R, g):
    ks = [KINDS[i % len(KINDS)] for i in range(R)]
    return [ks[i] for i in torch.randperm(R, generator=g).tolist()]


@pytest.mark.parametrize("mesh_device, device_params", MESH, indirect=True, ids=["1x4"])
@pytest.mark.parametrize("R", [32, 64, 256])
@pytest.mark.parametrize("dtype", ["bf16", "bf8"])
def test_token_mask_matches(mesh_device, device_params, R, dtype):
    dt = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b}[dtype]
    g = torch.Generator().manual_seed(R + (7 if dtype == "bf8" else 0))
    tm = TokenMask(mesh_device, R, W, V)
    x = torch.randn(R, 4 * W, generator=g).to(torch.bfloat16)
    mask = make_mask(kinds_for(R, g), g)
    dev = ttnn.to_device(logits_host(mesh_device, x, dt), mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    x = to_host(mesh_device, dev).to(torch.bfloat16)  # (the values as stored: BFLOAT8_B rounds, exact in BF16)
    tm.upload(mask)
    out = tm.apply(dev)
    expect_equal(to_host(mesh_device, out), reference(x, mask), f"eager R={R} {dtype}")

    if dt == ttnn.bfloat16:  # traced, after new logits and a new mask were uploaded into the same tensors
        tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        tm.apply(dev)
        ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
        x2 = torch.randn(R, 4 * W, generator=g).to(torch.bfloat16)
        mask2 = make_mask(kinds_for(R, g), g)
        ttnn.copy_host_to_device_tensor(logits_host(mesh_device, x2, dt), dev)
        tm.upload(mask2)
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
        ttnn.release_trace(mesh_device, tid)
        expect_equal(to_host(mesh_device, dev), reference(x2, mask2), f"traced R={R}")
    logger.info(f"token mask R={R} {dtype}: bit-exact")


def _time_trace(mesh, fn, n=10, reps=50):
    fn()
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(n):
        fn()
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        ts.append((time.perf_counter() - t0) / n)
    ttnn.release_trace(mesh, tid)
    ts.sort()
    return ts[reps // 2] * 1e6


@pytest.mark.skipif(os.environ.get("TOKEN_MASK_BENCH") != "1", reason="TOKEN_MASK_BENCH=1 runs it")
@pytest.mark.parametrize("mesh_device, device_params", MESH, indirect=True, ids=["1x4"])
def test_token_mask_bench(mesh_device, device_params):
    g = torch.Generator().manual_seed(0)
    res = []
    for R in (32, 64, 256):
        tm = TokenMask(mesh_device, R, W, V)
        x = torch.randn(R, 4 * W, generator=g).to(torch.bfloat16)
        dev = ttnn.to_device(logits_host(mesh_device, x, ttnn.bfloat16), mesh_device,
                             memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
        d8 = ttnn.to_device(logits_host(mesh_device, x, ttnn.bfloat8_b), mesh_device,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
        cases = {
            "all allowed": ["all"] * R,
            "all sparse": ["sparse"] * R,
            "all single": ["single"] * R,
            "all range": ["range"] * R,
            "all dense": ["dense"] * R,
            "all 97%": ["most"] * R,
            "1 sparse row": ["sparse"] + ["all"] * (R - 1),
            "1 dense row": ["dense"] + ["all"] * (R - 1),
        }
        for name, kinds in cases.items():
            mask = make_mask(kinds, g)
            tm.upload(mask)
            us = _time_trace(mesh_device, lambda: tm.apply(dev))
            res.append(f"R={R:3d} {name:13s} {us:7.1f} us")
        mask = make_mask(["sparse"] * R, g)
        h = tm.host_tensor(mask)
        t0 = time.perf_counter()
        for _ in range(20):
            h = tm.host_tensor(mask)
        t_host = (time.perf_counter() - t0) / 20 * 1e6
        ttnn.synchronize_device(mesh_device)
        t0 = time.perf_counter()
        for _ in range(20):
            tm.upload(h)
        ttnn.synchronize_device(mesh_device)
        t_up = (time.perf_counter() - t0) / 20 * 1e6
        res.append(f"R={R:3d} host_tensor {t_host:.0f} us, upload {t_up:.0f} us")
        tm.upload(mask)
        o16 = ttnn.typecast(d8, ttnn.bfloat16)
        us = _time_trace(mesh_device, lambda: tm.apply(d8, output=o16))
        res.append(f"R={R:3d} bf8 in (typecast + mask, all sparse) {us:7.1f} us")
        tc = _time_trace(mesh_device, lambda: ttnn.typecast(d8, ttnn.bfloat16, output_tensor=o16))
        res.append(f"R={R:3d} typecast alone {tc:7.1f} us")
    for r in res:
        logger.info("BENCH " + r)
