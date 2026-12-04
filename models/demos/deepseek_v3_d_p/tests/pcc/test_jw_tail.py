# jw: mHC fused tail (V41_MHC_FUSED_TAIL) -- original vs DEST-chained variant: byte identity + device time
import importlib
import os
import types
import pytest
import torch
import ttnn
from loguru import logger
import models.demos.deepseek_v3_d_p.tt.v41.mhc_fused_tail as FT

KER = "DEVICE KERNEL DURATION [ns]"


def _ns(device):
    ttnn.synchronize_device(device)
    ttnn.ReadDeviceProfiler(device)
    data = ttnn.get_latest_programs_perf_data()
    return [int(p.program_analyses_results[KER].duration) for pl in data.values() for p in pl if KER in p.program_analyses_results]


def _consts():
    from models.demos.deepseek_v3_d_p.tt.v4 import mhc_math as M
    torch.manual_seed(0)
    hidden = 64
    W = M.prep_hyper_connection(torch.randn(24, M.HC * hidden) * 0.05, torch.randn(24) * 0.5, torch.tensor([1.0, 1.0, 1.0]), hidden)
    K = M.sinkhorn_constants(1e-6)
    c = {k: W[k] for k in ("SV", "BV", "COMB_MASK", "ONE_COL", "R_SOFT")}
    c.update({k: K[k] for k in ("R_AUG", "C_AUG", "EPS_COMB")})
    return c


def test_jw_tail(device):
    hc = types.SimpleNamespace(hc_eps=1e-6)
    consts = _consts()
    mix = ttnn.from_torch(torch.randn(1, 1, 512, 32) * 2, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    ref_src = FT.COMPUTE
    t0 = FT.FusedTail(device, hc, consts, 20)
    a = [ttnn.to_torch(x) for x in t0(mix)]
    _ns(device)
    t0(mix); t0(mix)
    ta = _ns(device)
    new_src = open(os.environ["JW_TAIL_SRC"]).read()
    FT.COMPUTE = new_src
    t1 = FT.FusedTail(device, hc, consts, 20)
    b = [ttnn.to_torch(x) for x in t1(mix)]
    _ns(device)
    t1(mix); t1(mix)
    tb = _ns(device)
    FT.COMPUTE = ref_src
    same = [torch.equal(x.view(torch.int32), y.view(torch.int32)) for x, y in zip(a, b)]
    finite = [bool(torch.isfinite(x).all()) for x in a]
    logger.info(f"JWTAIL orig us {[round(n / 1e3, 1) for n in ta]} new us {[round(n / 1e3, 1) for n in tb]} "
                f"byte-identical(pre,post,X) {same} finite {finite}")
    assert all(same)
