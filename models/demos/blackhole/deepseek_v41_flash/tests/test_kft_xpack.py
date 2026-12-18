# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""kf_tail XPACK (DSV41_KF_TAIL_XPACK, writer side of kf_attn/P1B_LAYOUT.md), full 4x8 mesh: the fused-tail call_post on the packed mHC
stream against the stock stream.

Per T (KFT_XP_T, default 4,6,8,12,16,24) the same residual x is uploaded stock ([T,1,4,D], rows 0..3 per token) and packed ([1,1,32P,D], tile
row 4 (t % 8) + i = token t stream i); call_post runs on both (same partial, comb, post); the packed output, unpacked on the host, must equal
the stock output bit for bit on every chip, and the packed buffer's absent-token rows must stay zero. Then the traced us per call of both.
KFTXP lines + KFT_OUT/kft_xpack.json.
"""

import json
import os
import statistics
import time

for _k, _v in (
    ("DSV41_FUSE_TAIL", "1"),
    ("DSV41_FUSE_TAIL_SMALL", "1"),
    ("DSV41_FUSE_TAIL_T16", "1"),
    ("DSV41_FUSE_TAIL_T24", "1"),
    ("DSV41_FT_ER_FAST", "1"),
    ("DSV41_FT_RED_FAST", "2"),
):
    os.environ.setdefault(_k, _v)

import pytest  # noqa: E402
import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tests.test_fuse_tail_ar import make_part  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt import fuse_tail_ar as FT  # noqa: E402

D = 5120
OUT = os.environ.get("KFT_OUT", "/tmp/kft")
N = int(os.environ.get("KFT_N", "10"))
R = int(os.environ.get("KFT_R", "10"))
ALT = int(os.environ.get("KFT_ALT", "3"))


@pytest.fixture(scope="module")
def mesh_device():
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    md = ttnn.open_mesh_device(ttnn.MeshShape(4, 8), l1_small_size=16384, trace_region_size=200000000)
    yield md
    ttnn.close_mesh_device(md)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


def pack(x):
    """[T,1,4,D] -> [1,1,32 P,D]: row 32 (t // 8) + 4 (t % 8) + i = x[t, 0, i]"""
    T = x.shape[0]
    P = -(-T // 8)
    xp = torch.zeros(32 * P, x.shape[-1], dtype=x.dtype)
    for t in range(T):
        xp[32 * (t // 8) + 4 * (t % 8) : 32 * (t // 8) + 4 * (t % 8) + 4] = x[t, 0]
    return xp.reshape(1, 1, 32 * P, -1)


def unpack(xp, T):
    rows = xp.reshape(-1, xp.shape[-1])
    return torch.stack(
        [rows[32 * (t // 8) + 4 * (t % 8) : 32 * (t // 8) + 4 * (t % 8) + 4] for t in range(T)]
    ).unsqueeze(1)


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
@torch.no_grad()
def test_kft_xpack(mesh_device):
    md = mesh_device
    os.makedirs(OUT, exist_ok=True)
    rep = ttnn.ReplicateTensorToMesh(md)
    up = lambda t: ttnn.from_torch(  # noqa: E731
        t.contiguous(),
        device=md,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=rep,
    )
    ar = FT.shared(md)
    _, part = make_part(md, 3)
    res, ok = {}, True
    for T in [int(t) for t in os.environ.get("KFT_XP_T", "4,6,8,12,16,24").split(",") if t]:
        g = torch.Generator().manual_seed(400 + T)
        xh = torch.randn(T, 1, 4, D, generator=g)
        x, xp = up(xh), up(pack(xh))
        post = up(torch.rand(T, 1, 4, 1, generator=g) * 2)
        cmix = up(torch.rand(T, 1, 4, 4, generator=g))
        out_s = up(torch.zeros(T, 1, 4, D))
        out_p = up(torch.zeros(1, 1, 32 * (-(-T // 8)), D))

        def stock():
            os.environ["DSV41_KF_TAIL_XPACK"] = "0"
            ar.call_post(part, x, cmix, post, out_s)

        def packed():
            os.environ["DSV41_KF_TAIL_XPACK"] = "1"
            ar.call_post(part, xp, cmix, post, out_p, T=T)

        stock()
        packed()
        ttnn.synchronize_device(md)
        same = zero = True
        for a, b in zip(ttnn.get_device_tensors(out_s), ttnn.get_device_tensors(out_p)):
            hs, hp = ttnn.to_torch(a).float(), ttnn.to_torch(b).float()
            same &= torch.equal(
                hs[:, :, :4].contiguous().view(torch.int32), unpack(hp, T).contiguous().view(torch.int32)
            )
            mask = torch.ones(hp.reshape(-1, D).shape[0], dtype=torch.bool)
            for t in range(T):
                mask[32 * (t // 8) + 4 * (t % 8) : 32 * (t // 8) + 4 * (t % 8) + 4] = False
            zero &= bool((hp.reshape(-1, D)[mask] == 0).all())
        r = dict(T=T, bits=bool(same), absent_rows_zero=bool(zero))
        ok &= same and zero
        walls = {"stock": [], "packed": []}
        for _ in range(ALT):
            walls["stock"].append(_wall(md, stock))
            walls["packed"].append(_wall(md, packed))
        r.update({f"{a}_us": round(statistics.median(v), 2) for a, v in walls.items()})
        r["saving_us"] = round(r["stock_us"] - r["packed_us"], 2)
        res[f"T{T}"] = r
        print("KFTXP " + json.dumps(r), flush=True)
        os.environ["DSV41_KF_TAIL_XPACK"] = "0"
    json.dump(res, open(os.path.join(OUT, "kft_xpack.json"), "w"), indent=1)
    print("KFTXP_DONE ok=" + str(ok), flush=True)
    assert ok
