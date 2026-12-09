"""dense2 (opt2): mHC front variants DSV41_MHC_XFIRST / DSV41_MHC_WBANK against the stock FRONT_FAST front.

test_d2_mhc_bits : every variant == stock, bit for bit, on pre / post / comb / h / rm of every chip (T in D2_T, 2 seeds, emit_rm 0/1,
                   comb deferred 0/1)
test_d2_mhc_us   : traced us per call of the front (attention side and FFN side + rm, comb deferred like production, the deferred Sinkhorn
                   flushed after the front) for each variant, arms alternated D2_ALT times; prints D2US lines
test_d2_mhc_prof : eager fronts under the device profiler (TT_METAL_DEVICE_PROFILER=1) for the variant set in the env
"""
import os
import statistics
import time

import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import comb_defer as CD
from models.demos.blackhole.deepseek_v41_flash.tt.mhc import DSV41MHC

D = 5120
DEV = dict(l1_small_size=16384, fabric_config=ttnn.FabricConfig.FABRIC_1D_RING, trace_region_size=100_000_000)
VARIANTS = {
    "stock": {"DSV41_MHC_XFIRST": "0", "DSV41_MHC_WBANK": "0"},
    "xfirst": {"DSV41_MHC_XFIRST": "1", "DSV41_MHC_WBANK": "0"},
    "wbank": {"DSV41_MHC_XFIRST": "1", "DSV41_MHC_WBANK": "1"},
}
# production front switches (catalog of the opt stack): FRONT_FAST via LANEPAR, one post core per token group, fronts up to T = 24, h / rm in L1
PROD = {
    "DSV41_MHC_LANEPAR": "1",
    "DSV41_MHC_PAR_SINKHORN": "1",
    "DSV41_MHC_PRE16": "1",
    "DSV41_MHC_PRE24": "1",
    "DSV41_MHC_H_L1": "both",
    "DSV41_MHC_EXPAND_VALID": "1",
    "DSV41_MHC_COMB_DEFER": "1",
}


def _ts(default):
    return [int(v) for v in os.environ.get("D2_T", default).split(",")]


def _variants():
    return [v for v in os.environ.get("D2_VARIANTS", "stock,xfirst,wbank").split(",")]


def _set(env):
    for k, v in env.items():
        os.environ[k] = v


def _all(t):
    return [ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(t)]


def _mk(md):
    rep = ttnn.ReplicateTensorToMesh(md)
    return lambda t, dt=ttnn.float32: ttnn.from_torch(
        t.contiguous(),
        device=md,
        dtype=dt,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=rep,
    )


def _front(m, x, pre_in, w, emit_rm, defer):
    md = x.device()
    out = m.mixes_collapse(x, pre_in, w, 1e-20, emit_rm=emit_rm, defer=defer)
    if defer:
        CD.flush(md)
    return out


def _model(md, seed):
    torch.manual_seed(seed)
    return DSV41MHC(md, torch.randn(24, 4 * D) * 0.02, torch.randn(24) * 0.3, torch.tensor([0.4, 0.3, 0.5]))


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", [pytest.param(DEV, id="ring")], indirect=True)
@torch.no_grad()
def test_d2_mhc_bits(mesh_device):
    md = mesh_device
    _set(PROD)
    up = _mk(md)
    bad = tot = 0
    for seed in (5, 11):
        m = _model(md, seed)
        w = up(torch.rand(1, 1, 1, D) + 0.5)
        for T in _ts("1,2,3,4,5,6,7,8,12,16,20,24"):
            x = up(torch.randn(T, 1, 4, D) + 0.3 * torch.randn(T, 1, 1, D))
            pre_in = up(torch.rand(T, 1, 1, 4))
            for emit_rm in (False, True):
                for defer in (False, True):
                    if defer and not CD.enabled(T):
                        continue
                    ref = None
                    for v in _variants():
                        _set(VARIANTS[v])
                        o = _front(m, x, pre_in, w, emit_rm, defer)
                        flat = [o[0][0], o[0][1], o[0][2], o[1]] + ([o[2]] if emit_rm else [])
                        got = [_all(t) for t in flat]
                        if ref is None:
                            ref = got
                            continue
                        for name, a, b in zip(("pre", "post", "comb", "h", "rm"), ref, got):
                            for c, (ta, tb) in enumerate(zip(a, b)):
                                tot += 1
                                if not torch.equal(ta, tb):
                                    bad += 1
                                    print(
                                        f"D2BITS DIFF seed={seed} T={T} rm={emit_rm} defer={defer} var={v} {name} chip={c} "
                                        f"maxabs={(ta - tb).abs().max().item():.3e}",
                                        flush=True,
                                    )
            print(f"D2BITS seed={seed} T={T} done bad={bad}/{tot}", flush=True)
    _set(VARIANTS["stock"])
    print(f"D2BITS_TOTAL differing {bad} of {tot}", flush=True)
    assert bad == 0


def _traced_us(md, fn, n=20, reps=5):
    fn()
    ttnn.synchronize_device(md)
    tid = ttnn.begin_trace_capture(md, cq_id=0)
    for _ in range(n):
        fn()
    ttnn.end_trace_capture(md, tid, cq_id=0)
    ttnn.synchronize_device(md)
    ttnn.execute_trace(md, tid, cq_id=0, blocking=True)
    ws = []
    for _ in range(reps):
        t0 = time.perf_counter()
        ttnn.execute_trace(md, tid, cq_id=0, blocking=True)
        ws.append((time.perf_counter() - t0) / n * 1e6)
    ttnn.release_trace(md, tid)
    return statistics.median(ws)


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", [pytest.param(DEV, id="ring")], indirect=True)
@torch.no_grad()
def test_d2_mhc_us(mesh_device):
    md = mesh_device
    _set(PROD)
    up = _mk(md)
    m = _model(md, 1)
    w = up(torch.rand(1, 1, 1, D) + 0.5)
    alt = int(os.environ.get("D2_ALT", "3"))
    for T in _ts("4,6,8,12,16,24"):
        x = up(torch.randn(T, 1, 4, D) + 0.3 * torch.randn(T, 1, 1, D))
        pre_in = up(torch.rand(T, 1, 1, 4))
        defer = CD.enabled(T)
        res = {}
        for a in range(alt):
            for v in _variants():
                _set(VARIANTS[v])
                f1 = _traced_us(md, lambda: _front(m, x, pre_in, w, False, defer))
                f2 = _traced_us(md, lambda: _front(m, x, pre_in, w, True, defer))
                res.setdefault(v, []).append((f1, f2))
                print(
                    f"D2US T={T} alt={a} var={v} defer={int(defer)} front_attn={f1:.2f} front_ffn_rm={f2:.2f}",
                    flush=True,
                )
        base = res[_variants()[0]]
        for v, xs in res.items():
            f1 = statistics.median(p[0] for p in xs)
            f2 = statistics.median(p[1] for p in xs)
            b1 = statistics.median(p[0] for p in base)
            b2 = statistics.median(p[1] for p in base)
            print(
                f"D2US_MED T={T} var={v} front_attn={f1:.2f} ({f1 - b1:+.2f}) front_ffn_rm={f2:.2f} ({f2 - b2:+.2f})",
                flush=True,
            )
    _set(VARIANTS["stock"])


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", [pytest.param(DEV, id="ring")], indirect=True)
@torch.no_grad()
def test_d2_mhc_prof(mesh_device):
    """eager fronts for the profiler: per T, warm-up + profiler drain, then each variant twice (attention side, FFN side + rm)"""
    md = mesh_device
    _set(PROD)
    up = _mk(md)
    m = _model(md, 3)
    w = up(torch.rand(1, 1, 1, D) + 0.5)
    for T in _ts("4,8,16"):
        x = up(torch.randn(T, 1, 4, D) + 0.3 * torch.randn(T, 1, 1, D))
        pre_in = up(torch.rand(T, 1, 1, 4))
        defer = CD.enabled(T)
        for v in _variants():
            _set(VARIANTS[v])
            _front(m, x, pre_in, w, True, defer)
            ttnn.synchronize_device(md)
            ttnn.ReadDeviceProfiler(md)
            for _ in range(2):
                _front(m, x, pre_in, w, False, defer)
                ttnn.synchronize_device(md)
                _front(m, x, pre_in, w, True, defer)
                ttnn.synchronize_device(md)
            ttnn.ReadDeviceProfiler(md)
            print(f"D2PROF_DONE T={T} var={v}", flush=True)
    _set(VARIANTS["stock"])
