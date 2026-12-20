# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""fz_tail TAR2 (DSV41_FZTAIL_TAR2), full 4x8 mesh at the served kernel-config ring: the MoE tail inside the MoE call_post program
(tail kernels on the program's free cores, output tiles handed to the all-reduce in L1) against the stock pair (moe_tail program, then
call_post), catalog flags.

FZT_MODE=bits (default): per T (FZT_T, default 4,6,8,12,16) the mHC post output of TAR2 against stock (every chip, fp32 bits), random routed
data, two input sets; then traced us per call of both sequences, alternated FZT_ALT times. FZTAR2 lines + FZT_OUT/fzt_tar2.json.
FZT_MODE=stress: at T = FZT_T (first value) a trace of FZT_NB calls alternating two input sets, each call into its own output buffer, replayed
until FZT_PROGRAMS programs have run (all chips together); every FZT_CHECK replays every output buffer is compared with the stock result
of its input set (bits). A stale or missing hand-over shows as a bit difference or as a hang (watchdog of the job).
FZT_PROF=1 (bits mode): a few eager calls of each under the device profiler instead of the timing.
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

import pytest  # noqa: E402
import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt import fuse_tail_ar as FT  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt import mhc_stream_pool  # noqa: E402
from models.demos.blackhole.deepseek_v41_flash.tt.moe_tail import make_col_tensor, moe_tail  # noqa: E402

D, K, E, ROWS, COLS = 5120, 6, 384, 4, 8
OUT = os.environ.get("FZT_OUT", "/tmp/fzt")
MODE = os.environ.get("FZT_MODE", "bits")
N = int(os.environ.get("FZT_N", "10"))
R = int(os.environ.get("FZT_R", "10"))
ALT = int(os.environ.get("FZT_ALT", "3"))
WL1 = int(os.environ.get("DSV41_HARNESS_WL1", "1344544"))


@pytest.fixture(scope="module")
def mesh_device():
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    md = ttnn.open_mesh_device(
        ttnn.MeshShape(ROWS, COLS),
        l1_small_size=24576,
        trace_region_size=200000000,
        **({"worker_l1_size": WL1} if WL1 else {}),
    )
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


def _eq(a, b):
    return all(torch.equal(x.view(torch.uint8), y.view(torch.uint8)) for x, y in zip(a, b))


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


class _Case:
    def __init__(self, md, T, seed, col, ar):
        self.tin, self.x, self.post, self.cmix = _inputs(md, T, seed)
        self.tail = dict(self.tin, col=col, tar2=True)
        self.md, self.T, self.col, self.ar = md, T, col, ar

    def stock(self, out):
        t = self.tin
        red = moe_tail(t["combine"], t["scores"], t["indices"], t["mapping"], self.col, fold=t["fold"])
        self.ar.call_post(red, self.x, self.cmix, self.post, out)
        ttnn.deallocate(red)

    def tar2(self, out):
        self.ar.call_post(None, self.x, self.cmix, self.post, out, tail=self.tail)


@pytest.mark.timeout(7200)
def test_fzt_tar2(mesh_device):
    md = mesh_device
    os.makedirs(OUT, exist_ok=True)
    os.environ["DSV41_FZTAIL_TAR2"] = "1"
    col = make_col_tensor(md)
    ar = FT.shared(md)
    Ts = [int(t) for t in os.environ.get("FZT_T", "4,6,8,12,16").split(",") if t]
    res, ok = {}, True
    if MODE == "stress":
        T = Ts[0]
        nb = int(os.environ.get("FZT_NB", "64"))
        target = int(float(os.environ.get("FZT_PROGRAMS", "1e8")))
        every = int(os.environ.get("FZT_CHECK", "500"))
        cases = [_Case(md, T, 300 + T, col, ar), _Case(md, T, 400 + T, col, ar)]
        ref = []
        for i, c in enumerate(cases):
            b = mhc_stream_pool.get(md, T, D, "fzt_ref", str(i))
            c.stock(b)
            ttnn.synchronize_device(md)
            ref.append(_bits(b))
        outs = [mhc_stream_pool.get(md, T, D, "fzt_st", str(i)) for i in range(nb)]
        for i in range(nb):
            cases[i % 2].tar2(outs[i])
        ttnn.synchronize_device(md)
        tid = ttnn.begin_trace_capture(md, cq_id=0)
        for i in range(nb):
            cases[i % 2].tar2(outs[i])
        ttnn.end_trace_capture(md, tid, cq_id=0)
        per_replay = nb * ROWS * COLS
        replays = -(-target // per_replay)
        bad, done, t0 = [], 0, time.perf_counter()
        while done < replays:
            n = min(every, replays - done)
            for _ in range(n):
                ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(md)
            done += n
            for i in range(nb):
                if not _eq(_bits(outs[i]), ref[i % 2]):
                    bad.append((done, i))
            print(
                f"FZT_STRESS replays {done}/{replays} programs {done * per_replay} bad {len(bad)} t {time.perf_counter() - t0:.0f} s",
                flush=True,
            )
        ttnn.release_trace(md, tid)
        r = dict(
            T=T,
            programs=done * per_replay,
            replays=done,
            calls_per_replay=nb,
            bad=bad[:50],
            n_bad=len(bad),
            seconds=round(time.perf_counter() - t0, 1),
        )
        ok = not bad
        print("FZTAR2_STRESS " + json.dumps(r), flush=True)
        json.dump(r, open(os.path.join(OUT, f"fzt_tar2_stress_T{T}.json"), "w"), indent=1)
        assert ok
        return
    for T in Ts:
        assert FT.tar2_applies(md, T), T
        r = dict(T=T, bits=[])
        for seed in (100 + T, 200 + T):
            c = _Case(md, T, seed, col, ar)
            b_st = mhc_stream_pool.get(md, T, D, "fzt", "stock")
            b_t2 = mhc_stream_pool.get(md, T, D, "fzt", "tar2")
            c.stock(b_st)
            c.tar2(b_t2)
            ttnn.synchronize_device(md)
            r["bits"].append(_eq(_bits(b_st), _bits(b_t2)))
        ok &= all(r["bits"])
        if os.environ.get("FZT_PROF") == "1":
            ttnn.ReadDeviceProfiler(md)
            for _ in range(3):
                c.stock(b_st)
                ttnn.synchronize_device(md)
                c.tar2(b_t2)
                ttnn.synchronize_device(md)
            ttnn.ReadDeviceProfiler(md)
        else:
            walls = {"stock": [], "tar2": []}
            for _ in range(ALT):
                walls["stock"].append(_wall(md, lambda: c.stock(b_st)))
                walls["tar2"].append(_wall(md, lambda: c.tar2(b_t2)))
            r.update(
                stock_us=round(statistics.median(walls["stock"]), 2),
                tar2_us=round(statistics.median(walls["tar2"]), 2),
                walls={k: [round(v, 2) for v in w] for k, w in walls.items()},
            )
            r["saving_us"] = round(r["stock_us"] - r["tar2_us"], 2)
        res[f"T{T}"] = r
        print("FZTAR2 " + json.dumps(r), flush=True)
    json.dump(res, open(os.path.join(OUT, "fzt_tar2.json"), "w"), indent=1)
    print("FZTAR2_DONE ok=" + str(ok), flush=True)
    assert ok
