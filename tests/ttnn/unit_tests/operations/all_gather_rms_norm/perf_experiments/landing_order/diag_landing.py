# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Landing-time diagnostic of the landing_order copy (AGRLO_DIAG=1 observer on the hub core).

    AGRLO_DIAG=1 [AGRLO_MODE=...] scripts/run_safe_pytest.sh --no-precompile <this file> -s
Steady state: a trace of (spin, CALLS calls) executed once; the hub scratch of the LAST call is printed per chip:
per row t and slice q, landing time and re-arm (reader finished the row) time in us from the observer start.
"""
import os
import sys

import pytest
import torch
import ttnn

from eval import ccl_perf
from eval.golden_tests.all_gather_rms_norm.feature_spec import LOOSE_CASES
from eval.golden_tests.all_gather_rms_norm.helpers import prepare_all_gather_rms_norm

sys.path.insert(0, os.path.dirname(__file__))
from _load import load  # noqa: E402

mod = load()
CASE = next(c for c in LOOSE_CASES if c.get("extras", {}).get("perf_focus"))
CALLS = int(os.environ.get("AGRLO_CALLS", "4"))
MHZ = 1350.0


def _router():
    cfg = ttnn.FabricRouterConfig()
    cfg.max_packet_payload_size_bytes = 14 * 1024 + 64
    return cfg


@pytest.mark.parametrize(
    "device_params",
    [
        {
            "fabric_config": ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
            "fabric_router_config": _router(),
            "reliability_mode": ttnn.FabricReliabilityMode.RELAXED_INIT,
            "trace_region_size": ccl_perf.TRACE_REGION_SIZE,
        }
    ],
    indirect=True,
)
@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
def test_diag(mesh_device):
    axes = {k: v for k, v in CASE.items() if k not in ("inputs", "extras")}
    for name, tagger in mod.INPUT_TAGGERS.items():
        axes[name] = tagger(CASE["inputs"], axes)
    call, check = prepare_all_gather_rms_norm(
        CASE["inputs"], mesh_device=mesh_device, extras=CASE["extras"], op=mod.all_gather_rms_norm, epsilon=1e-5, **axes
    )
    check(call())
    spin = ccl_perf.spin_op(mesh_device)
    spin()
    call()
    ttnn.synchronize_device(mesh_device)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    spin()
    for _ in range(CALLS):
        call()
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
    ttnn.release_trace(mesh_device, tid)
    ttnn.synchronize_device(mesh_device)

    impl = sys.modules["agrms_lo_copy.all_gather_rms_norm"]
    _, scratch = impl._persistent_state(mesh_device)
    pd = sys.modules["agrms_lo_copy.all_gather_rms_norm_program_descriptor"]
    pl = pd.plan(mesh_device, cluster_axis=1, topology=ttnn.Topology.Linear, num_links=2)
    gx, gy = pl["grid"]
    hx, hy = pl["hub"]
    G = pl["G"]
    Mt = CASE["inputs"][0][-2] // 32
    for coord, ch in sorted(pl["chips"].items(), key=lambda kv: kv[1]["p"]):
        pass
    devs = ttnn.get_device_tensors(scratch)
    order = [c for c in sorted(pl["chips"], key=lambda c: pl["chips"][c]["p"])]
    for coord in order:
        p = pl["chips"][coord]["p"]
        idx = coord[0] * mesh_device.shape[1] + coord[1]
        w = ttnn.to_torch(devs[idx]).to(torch.int64) & 0xFFFFFFFF
        row = w[hy * gx + hx].tolist()
        t0 = row[0]
        us = lambda v: v / MHZ
        go = [
            ((row[1] - t0) & 0xFFFFFFFF) / MHZ if row[1] else -1,
            ((row[2] - t0) & 0xFFFFFFFF) / MHZ if row[2] else -1,
        ]
        print(f"\nchip p={p} coord={coord}: hub GO fwd {go[0]:.2f} us, bwd {go[1]:.2f} us (from observer start)")
        last = 0
        for t in range(Mt):
            cells = []
            for q in range(G):
                if q == p:
                    cells.append("   own        ")
                    continue
                L, R = row[4 + 2 * (t * G + q)], row[5 + 2 * (t * G + q)]
                cells.append(f"{us(L):7.2f}/{us(R):6.2f}")
                last = max(last, L)
            print(f"  row {t:2d}: " + "  ".join(cells))
        print(f"  last landing {us(last):.2f} us")
