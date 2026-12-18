# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""kf_tail TAR (DSV41_KF_TAIL_TAILAR), full 4x8 mesh: the MoE tail inside the MoE-side fused-tail program against the stock pair
(moe_tail program, then call_post), catalog flags.

Per T (KFT_T, default 4,6,8,12,16): the mHC post output (every chip, all T rows, fp32 bits) and the MoE partial (rows < T, bf16 bits) of
TAR against stock, random routed data; then the traced us per call of both sequences, alternated KFT_ALT times. KFTAR lines +
KFT_OUT/kft_tar.json. KFT_PROF=1: a few eager calls of each under the device profiler instead of the timing.
"""

import json
import os
import statistics
import time

for _k, _v in (
    ("DSV41_FUSE_TAIL", "1"),
    ("DSV41_FUSE_TAIL_SMALL", "1"),
    ("DSV41_FUSE_TAIL_T16", "1"),
    ("DSV41_FT_ER_FAST", "1"),
    ("DSV41_FT_RED_FAST", "2"),
    ("DSV41_MOE_TAIL_V2", "1"),
    ("DSV41_TAIL_CORES", "40"),
    ("DSV41_TAIL_FOLD", "1"),
    ("DSV41_TAIL_TILIZE", "1"),
):
    os.environ.setdefault(_k, _v)

os.environ.setdefault("DSV41_KF_TAIL_L1PROBE", os.path.join(os.environ.get("KFT_OUT", "/tmp/kft"), "l1probe_tar.json"))

import pytest  # noqa: E402
import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt import fuse_tail_ar as FT  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt import kft_l1probe  # noqa: E402,F401
from models.demos.blackhole.deepseek_v41_flash.tt import mhc_stream_pool  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt.moe_tail import make_col_tensor, moe_tail  # noqa: E402

D, K, E, ROWS, COLS = 5120, 6, 384, 4, 8
OUT = os.environ.get("KFT_OUT", "/tmp/kft")
N = int(os.environ.get("KFT_N", "10"))
R = int(os.environ.get("KFT_R", "10"))
ALT = int(os.environ.get("KFT_ALT", "3"))


@pytest.fixture(scope="module")
def mesh_device():
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    md = ttnn.open_mesh_device(ttnn.MeshShape(ROWS, COLS), l1_small_size=16384, trace_region_size=200000000)
    yield md
    ttnn.close_mesh_device(md)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


def _inputs(md, T, seed):
    g = torch.Generator().manual_seed(seed)
    kw = dict(device=md, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    per_chip = ttnn.ShardTensor2dMesh(md, dims=(0, 1), mesh_shape=(ROWS, COLS))
    per_row = ttnn.ShardTensor2dMesh(md, dims=(0, None), mesh_shape=(ROWS, COLS))
    comb = ttnn.from_torch(
        torch.randn(ROWS * K, COLS * T, D, generator=g).to(torch.bfloat16),
        dtype=ttnn.bfloat16,
        mesh_mapper=per_chip,
        **kw,
    )
    sc = ttnn.from_torch(
        torch.rand(ROWS * T, 1, 1, K, generator=g).to(torch.bfloat16), dtype=ttnn.bfloat16, mesh_mapper=per_row, **kw
    )
    idx = ttnn.from_torch(
        torch.randint(0, E, (ROWS * T, 1, 1, K), generator=g).to(torch.int32),
        dtype=ttnn.uint16,
        mesh_mapper=per_row,
        **kw,
    )
    mp = ttnn.from_torch(
        torch.randint(0, ROWS * COLS, (1, E), generator=g).to(torch.int32),
        device=md,
        dtype=ttnn.uint16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(md),
    )
    fold = ttnn.from_torch(
        torch.randn(ROWS, 1, 32, COLS * D, generator=g).to(torch.bfloat16),
        device=md,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(md, dims=(0, 3), mesh_shape=(ROWS, COLS)),
    )
    fold = ttnn.reshape(fold, (1, 1, 32, D))
    up = lambda t: ttnn.from_torch(  # noqa: E731
        t.contiguous(),
        device=md,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(md),
    )
    x = up(torch.randn(T, 1, 4, D, generator=g))
    post = up(torch.rand(T, 1, 4, 1, generator=g) * 2)
    cmix = up(torch.rand(T, 1, 4, 4, generator=g))
    return dict(combine=comb, scores=sc, indices=idx, mapping=mp, fold=fold), x, post, cmix


def _bits(t):
    return [ttnn.to_torch(d).contiguous() for d in ttnn.get_device_tensors(t)]


def _eq(a, b, T=None):
    """bit equality of per-chip host tensors (rows < T when given)"""
    for x, y in zip(a, b):
        if T is not None:
            x, y = x[..., :T, :], y[..., :T, :]
        if not torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)):
            return False
    return True


def _wall(md, fn):
    fn()
    ttnn.synchronize_device(md)
    tid = ttnn.begin_trace_capture(md, cq_id=0)
    try:
        for _ in range(N):
            fn()
    finally:
        ttnn.end_trace_capture(md, tid, cq_id=0)
    ttnn.execute_trace(md, tid, cq_id=0, blocking=True)
    ws = []
    for _ in range(R):
        t0 = time.perf_counter()
        ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(md)
        ws.append((time.perf_counter() - t0) / N * 1e6)
    ttnn.release_trace(md, tid)
    return statistics.median(ws)


@pytest.mark.timeout(3000)
def test_kft_tar(mesh_device):
    md = mesh_device
    os.makedirs(OUT, exist_ok=True)
    col = make_col_tensor(md)
    ar = FT.shared(md)
    res, ok = {}, True
    for T in [int(t) for t in os.environ.get("KFT_T", "4,6,8,12,16").split(",") if t]:
        os.environ["DSV41_KF_TAIL_TAILAR"] = "1"
        assert FT.tar_applies(md, T), T
        tin, x, post, cmix = _inputs(md, T, 100 + T)
        tail = dict(tin, col=col)
        b_st = mhc_stream_pool.get(md, T, D, "kft", "stock")
        b_ta = mhc_stream_pool.get(md, T, D, "kft", "tar")
        part = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, T, D]), ttnn.bfloat16, ttnn.TILE_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG
        )

        def stock():
            red = moe_tail(tin["combine"], tin["scores"], tin["indices"], tin["mapping"], col, fold=tin["fold"])
            ar.call_post(red, x, cmix, post, b_st)
            return red

        def tar():
            ar.call_post(part, x, cmix, post, b_ta, tail=tail)

        red = stock()
        tar()
        ttnn.synchronize_device(md)
        r = dict(T=T, post_bits=_eq(_bits(b_st), _bits(b_ta)), part_bits=_eq(_bits(red), _bits(part), T))
        ttnn.deallocate(red)
        ok &= r["post_bits"] and r["part_bits"]
        if os.environ.get("KFT_PROF") == "1":
            ttnn.ReadDeviceProfiler(md)
            for _ in range(3):
                ttnn.deallocate(stock())
                ttnn.synchronize_device(md)
                tar()
                ttnn.synchronize_device(md)
            ttnn.ReadDeviceProfiler(md)
        else:
            walls = {"stock": [], "tar": []}
            for _ in range(ALT):
                walls["stock"].append(_wall(md, lambda: ttnn.deallocate(stock())))
                walls["tar"].append(_wall(md, tar))
            r.update(
                stock_us=round(statistics.median(walls["stock"]), 2),
                tar_us=round(statistics.median(walls["tar"]), 2),
                walls={k: [round(v, 2) for v in w] for k, w in walls.items()},
            )
            r["saving_us"] = round(r["stock_us"] - r["tar_us"], 2)
        res[f"T{T}"] = r
        print("KFTAR " + json.dumps(r), flush=True)
        ttnn.deallocate(part)
    json.dump(res, open(os.path.join(OUT, "kft_tar.json"), "w"), indent=1)
    print("KFTAR_DONE ok=" + str(ok), flush=True)
    assert ok
