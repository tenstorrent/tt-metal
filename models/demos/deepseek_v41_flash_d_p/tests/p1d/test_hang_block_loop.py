# pone hang track (relpf/pone/audit_hang.md): P's prefill MoE block (moe_head -> sparse_dispatch_2d ->
# routed_experts_combine -> moe_tail; DeepSeek-V4.1-Flash dims, random weights, as test_pfab_block.py) run in a loop on
# 4x8 FABRIC_1D_RING at p7demo's settings, to count combine relay hangs per call and to A/B the relay fix
# (DS41_COMBINE_RELAY_ZERO_FIRST, default on since 2026-12-03; =0 = the old late clear). One block call = one
# routed_experts_combine call; a P request of 186k tokens is 37 chunks x 20 MoE layers (decode skip) = ~740 of them.
# Env:
#   PFAB_MESH 4x8 | PFAB_FAB 1d_ring | PFAB_SP 0 | PFAB_CHUNK 5120   (as test_pfab_block.py)
#   HANG_PAYLOAD 5184     fabric payload (p7demo / P-in-rel7)
#   HANG_L1_SMALL 20480   l1_small (p7demo / P-in-rel7)
#   HANG_CALLS 20000      block calls in all
#   HANG_INPUTS 4         distinct inputs (one trace each), replayed in turn
#   HANG_SYNC 50          calls between host syncs; a progress line 'HANG_LOOP <calls> of <total>' per HANG_PRINT calls
#   HANG_CHECK 200        syncs between output checks (each input's output vs its first one: bit-identical)
#   HANG_TRACE 1          traced replays (0: eager calls)
#   HANG_TAG              label of the saved first outputs (PFAB_OUT/hang_<tag>_in<i>.pt: bit-identity across flags)
import os
import sys
import time
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn

TT = Path(os.environ.get("TT_METAL_HOME", "/home/container_app_user/tt-metal"))
sys.path.insert(0, str(TT / "tests/ttnn/unit_tests/operations/experimental/moe_block"))
from block_cases import MODELS  # noqa: E402

from models.demos.deepseek_v3_d_p.tests.fabric_profiles import (  # noqa: E402
    fabric_1d_device_params,
    torus_xy_device_params,
)

R, C = (int(v) for v in os.environ.get("PFAB_MESH", "4x8").split("x"))
FAB = os.environ.get("PFAB_FAB", "1d_ring")
SP_AXIS = int(os.environ.get("PFAB_SP", "0"))
CHUNK = int(os.environ.get("PFAB_CHUNK", "5120"))
CALLS = int(os.environ.get("HANG_CALLS", "20000"))
INPUTS = int(os.environ.get("HANG_INPUTS", "4"))
SYNC = int(os.environ.get("HANG_SYNC", "50"))
PRINT = int(os.environ.get("HANG_PRINT", "1000"))
CHECK = int(os.environ.get("HANG_CHECK", "200"))
TRACE = os.environ.get("HANG_TRACE", "1") == "1"
TAG = os.environ.get("HANG_TAG", "run")
M = MODELS["dsv41_flash"]


def _params():
    mp = M.mesh_params(trace_region=(64 << 20) * max(1, INPUTS))
    mp["fabric_payload_size"] = int(os.environ.get("HANG_PAYLOAD", "5184"))
    mp["l1_small_size"] = int(os.environ.get("HANG_L1_SMALL", "20480"))
    if FAB == "torus_xy":
        return torus_xy_device_params(**mp)
    p = fabric_1d_device_params(**mp)
    if FAB == "1d_ring":
        p["fabric_config"] = ttnn.FabricConfig.FABRIC_1D_RING
    return p


ID = f"hang-{R}x{C}-{FAB}-sp{SP_AXIS}-{CHUNK}-{TAG}"


@pytest.mark.parametrize(
    "mesh_device, device_params", [pytest.param((R, C), _params(), id=ID)], indirect=["mesh_device", "device_params"]
)
@pytest.mark.timeout(0)
def test_hang_block_loop(mesh_device, device_params):
    from models.demos.deepseek_v41_flash_d_p.tt.moe_block_v2_adapter import _fork_ops

    with _fork_ops():
        _run(mesh_device)


def _run(mesh_device):
    from models.demos.deepseek_v3_d_p.tt.kimi_k3.moe_block_ffn import MoEBlockFfnOptions, TtK3MoEBlockFfn

    logger.info(
        f"HANG {ID}: mesh {tuple(mesh_device.shape)} fabric {ttnn.get_fabric_config()} relay env "
        + " ".join(f"{k}={v}" for k, v in sorted(os.environ.items()) if k.startswith("DS41_COMBINE_RELAY"))
    )
    H = M.cfg.EMB_SIZE
    sd = M.weights(R * C)
    ffn = TtK3MoEBlockFfn(
        mesh_device, M.cfg, layer_idx=M.layer, state_dict=sd, options=MoEBlockFfnOptions(sp_axis=SP_AXIS)
    )
    dims = (2, 3) if SP_AXIS == 0 else (3, 2)
    xs = []
    for i in range(INPUTS):
        x = (torch.randn(CHUNK, H, generator=torch.Generator().manual_seed(7 + i)) * M.x_scale).to(torch.bfloat16)
        xs.append(
            ttnn.from_torch(
                x.reshape(1, 1, CHUNK, H),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(R, C), dims=dims),
            )
        )
    composer = ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=(R, C), dims=dims)

    def host(y):
        return ttnn.to_torch(y, mesh_composer=composer).reshape(CHUNK, H)

    # first outputs (eager): the references of the loop's checks, saved for the cross-flag bit-identity check
    out_dir = os.environ.get("PFAB_OUT", "/tmp")
    os.makedirs(out_dir, exist_ok=True)
    refs = []
    for i, x in enumerate(xs):
        y = ffn(x)
        refs.append(host(y))
        ttnn.deallocate(y)
        torch.save(refs[-1], os.path.join(out_dir, f"hang_{TAG}_in{i}.pt"))
    finite = all(bool(torch.isfinite(r.float()).all()) for r in refs)
    logger.info(f"HANG {ID}: first outputs saved ({INPUTS} inputs), finite {finite}")
    done = INPUTS
    ys, tids = [], []
    if TRACE:
        for x in xs:
            tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
            ys.append(ffn(x))
            ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
            tids.append(tid)
        done += INPUTS  # (capture runs the programs once)
    ttnn.synchronize_device(mesh_device)
    print(f"HANG_LOOP {done} of {CALLS} calls t=0.0", flush=True)
    t0 = time.time()
    syncs = mism = checks = 0
    last_print = done
    while done < CALLS:
        n = min(SYNC, CALLS - done)
        for k in range(n):
            i = (done + k) % INPUTS
            if TRACE:
                ttnn.execute_trace(mesh_device, tids[i], cq_id=0, blocking=False)
            else:
                ttnn.deallocate(ffn(xs[i]))
        ttnn.synchronize_device(mesh_device)
        done += n
        syncs += 1
        if TRACE and syncs % CHECK == 0:
            for i, y in enumerate(ys):  # (the trace's output buffer holds the last replay of input i)
                same = torch.equal(host(y), refs[i])
                checks += 1
                mism += 0 if same else 1
                if not same:
                    logger.warning(f"HANG {ID}: input {i} output differs from its first after {done} calls")
        if done - last_print >= PRINT or done >= CALLS:
            last_print = done
            dt = time.time() - t0
            per = 1e3 * dt / max(1, done - 2 * INPUTS)
            print(f"HANG_LOOP {done} of {CALLS} calls t={dt:.1f} ({per:.3f} ms/call)", flush=True)
    if TRACE:
        for i, y in enumerate(ys):
            same = torch.equal(host(y), refs[i])
            checks += 1
            mism += 0 if same else 1
        for tid in tids:
            ttnn.release_trace(mesh_device, tid)
    dt = time.time() - t0
    logger.info(
        f"HANG_RESULT {ID}: {done} calls, no hang, {dt:.1f} s ({1e3 * dt / max(1, done):.3f} ms/call) | output checks "
        f"{checks}, mismatches {mism}"
    )
    assert mism == 0, f"{mism} of {checks} output checks differ"
