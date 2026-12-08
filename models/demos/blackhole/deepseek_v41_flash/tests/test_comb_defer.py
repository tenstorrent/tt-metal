# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Deferred comb Sinkhorn of the fused mHC front (tt/comb_defer.py, DSV41_MHC_COMB_DEFER) on one chip, production front switches.

test_comb_defer_exact: pre / post / comb / h / h_tok of the deferred front, with the Sinkhorn run alone (flush) and riding on the
router program (router_fused, random gate), bit-compared with the stock front, T = 4, 6, 8, 12, 16.
test_comb_defer_timing: trace wall per call of the front alone and of front + router, stock vs deferred (COMB_DEFER_LINES)."""
import os
import time

import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import comb_defer as CD
from models.demos.blackhole.deepseek_v41_flash.tt.mhc import DSV41MHC
from models.demos.blackhole.deepseek_v41_flash.tt.router_mm import bias_tile, relayout_weight, router_fused

D = 5120
TS = [int(v) for v in os.environ.get("CDF_T", "4,6,8,12,16").split(",")]
PARAMS = [pytest.param({"l1_small_size": 16384, "trace_region_size": 200_000_000}, id="plain")]
ENV = {
    "DSV41_MHC_LANEPAR": "1",
    "DSV41_MHC_PAR_SINKHORN": "1",
    "DSV41_MHC_PRE16": "1",
    "DSV41_MHC_PRE24": "1",
    "DSV41_MHC_H_L1": "both",
}


def host(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()


def traced_us(md, fn, n=20, reps=5):
    fn()
    ttnn.synchronize_device(md)
    tid = ttnn.begin_trace_capture(md, cq_id=0)
    for _ in range(n):
        fn()
    ttnn.end_trace_capture(md, tid, cq_id=0)
    ttnn.synchronize_device(md)
    ttnn.execute_trace(md, tid, cq_id=0, blocking=True)
    walls = []
    for _ in range(reps):
        t0 = time.perf_counter()
        ttnn.execute_trace(md, tid, cq_id=0, blocking=True)
        walls.append((time.perf_counter() - t0) / n * 1e6)
    ttnn.release_trace(md, tid)
    return sorted(walls)[len(walls) // 2]


class Setup:
    def __init__(self, md):
        os.environ.update(ENV)
        torch.manual_seed(7)
        rep = ttnn.ReplicateTensorToMesh(md)
        self.md = md
        self.up = lambda t, dt=ttnn.float32: ttnn.from_torch(
            t.contiguous(),
            device=md,
            dtype=dt,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=rep,
        )
        self.m = DSV41MHC(md, torch.randn(24, 4 * D) * 0.02, torch.randn(24) * 0.3, torch.tensor([0.4, 0.3, 0.5]))
        self.w = self.up(torch.rand(1, 1, 1, D) + 0.5)
        S = 5
        self.wk = self.up(relayout_weight(torch.randn(D, 384) * 0.02, S), ttnn.bfloat16)
        self.bt = self.up(bias_tile(torch.randn(384) * 0.1))
        self.S = S

    def inputs(self, T):
        x_h = torch.randn(T, 1, 1, D) + 0.3 * torch.randn(T, 1, 4, D)
        x_h[..., :4] *= 300.0
        return self.up(x_h), self.up(torch.rand(T, 1, 1, 4))

    def front(self, x, pre, defer):
        (p, po, c), h, rm = self.m.mixes_collapse(x, pre, self.w, 1e-20, emit_rm=True, defer=defer)
        return p, po, c, h, rm

    def router(self, h):
        return router_fused(h, self.wk, self.bt, self.S, 6, 1e-20, 1.5, out_l1=True)


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", PARAMS, indirect=True)
@torch.no_grad()
def test_comb_defer_exact(mesh_device):
    st = Setup(mesh_device)
    bad = tot = 0
    for T in TS:
        for trial in range(3):
            x, pre = st.inputs(T)
            ref = [host(t) for t in st.front(x, pre, False)]
            for how in ("flush", "router"):
                outs = st.front(x, pre, True)
                assert CD.pending(mesh_device) is not None
                if how == "flush":
                    CD.flush(mesh_device)
                else:
                    st.router(outs[3])
                    assert CD.pending(mesh_device) is None, "router did not take the deferred Sinkhorn"
                got = [host(t) for t in outs]
                for name, a, b in zip(("pre", "post", "comb", "h", "h_tok"), got, ref):
                    tot += 1
                    if not torch.equal(a, b):
                        bad += 1
                        print(
                            f"COMB_DEFER DIFF T={T} trial {trial} {how} {name} max|d| {(a - b).abs().max().item():.3e}"
                        )
        print(f"COMB_DEFER T={T} checked (running differing {bad} of {tot})", flush=True)
    print(f"COMB_DEFER_EXACT differing {bad} of {tot}", flush=True)
    assert bad == 0


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", PARAMS, indirect=True)
@torch.no_grad()
def test_comb_defer_timing(mesh_device):
    st = Setup(mesh_device)
    md = mesh_device
    for T in TS:
        x, pre = st.inputs(T)

        def front_only(defer):
            st.front(x, pre, defer)
            CD._PENDING.clear()  # timing of the front alone: the comb is never completed

        def pair(defer):
            o = st.front(x, pre, defer)
            st.router(o[3])
            CD.flush(md)

        r = {
            "front_stock": traced_us(md, lambda: front_only(False)),
            "front_defer": traced_us(md, lambda: front_only(True)),
            "pair_stock": traced_us(md, lambda: pair(False)),
            "pair_defer": traced_us(md, lambda: pair(True)),
        }
        print(
            f"COMB_DEFER_LINES T={T:2d} "
            + " ".join(f"{k} {v:6.2f}" for k, v in r.items())
            + f" saving_pair {r['pair_stock'] - r['pair_defer']:5.2f} us",
            flush=True,
        )
