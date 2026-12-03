# p1d-head (P1D_HEAD_DESIGN.md): P's fork moe_head (ttnn.bringup.moe_block.moe_head) ALONE on the DeepSeek-V4.1-Flash
# dims (384 experts, top 6, H 5120, shared I 2304), seeded random weights, one 5,120-token chunk, 8x4 SP x TP.
# The block (MoEBlockResources + MoEBlock, the fork's ops as P's moe_block_v2_adapter builds it) is planned only for its
# arena / accumulators; the head is called on its own (no dispatch / combine: those are other tracks on 1D).
# Env:
#   P1DH_FAB   "torus_xy" | "1d_ring" | "1d" | "2d" (2D lines: FABRIC_1D's geometry control)
#   P1DH_MODE  (or PFAB_MODE, run_p1d.sh) "mock" (build + enqueue only) | "device" (outputs saved; compared vs a
#              saved torus run; times)
#   P1DH_OUT   (or PFAB_OUT) where outputs go (default /tmp)
#   P1DH_REF   (device) a saved run's .pt to compare with (e.g. the torus_xy run's)
#   P1DH_CHUNK 5120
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

from models.demos.deepseek_v3_d_p.tests.fabric_profiles import (  # noqa: E402
    fabric2d_device_params,
    fabric_1d_device_params,
    torus_xy_device_params,
)

FAB = os.environ.get("P1DH_FAB", "torus_xy")
MODE = os.environ.get("P1DH_MODE", os.environ.get("PFAB_MODE", "mock"))
CHUNK = int(os.environ.get("P1DH_CHUNK", "5120"))
R, C = 8, 4
ID = f"dsv41-head-{R}x{C}-{FAB}-{CHUNK}-{MODE}"


def _fork_as_experimental():
    """block_cases / MoEBlock read ttnn.experimental.moe_block: point it at P's fork (as moe_block_v2_adapter's
    _fork_ops does), for the whole test process."""
    ttnn.experimental.moe_block = ttnn.bringup.moe_block


def _params():
    _fork_as_experimental()
    from block_cases import MODELS  # noqa: E402  (after the patch: its config builds the fork's dims)

    M = MODELS["dsv41_flash"]
    mk = {
        "torus_xy": torus_xy_device_params,
        "2d": fabric2d_device_params,  # (2D lines: the line geometry's control for FABRIC_1D)
        "1d": fabric_1d_device_params,
        "1d_ring": fabric_1d_device_params,
    }[FAB]
    p = mk(**M.mesh_params())
    if FAB == "1d_ring":
        p["fabric_config"] = ttnn.FabricConfig.FABRIC_1D_RING
    return p


OUTPUTS = ("routing_rows", "route_words", "counts", "regions", "token_index", "table", "plan", "dispatch_buffer")


def _host(mesh, t):
    """Every chip's shard, stacked in mesh order (no layout assumption)."""
    return torch.stack([ttnn.to_torch(s).reshape(-1) for s in ttnn.get_device_tensors(t)])


@pytest.mark.parametrize(
    "mesh_device, device_params", [pytest.param((R, C), _params(), id=ID)], indirect=["mesh_device", "device_params"]
)
@pytest.mark.timeout(3600)
def test_p1d_head(mesh_device, device_params):
    _fork_as_experimental()
    from block_cases import MODELS

    from models.demos.moe_block.tt.moe_block import MoEBlock

    mb = ttnn.bringup.moe_block
    M = MODELS["dsv41_flash"]
    K = M.cfg
    logger.info(f"P1DH {ID}: mesh {tuple(mesh_device.shape)} fabric {ttnn.get_fabric_config()}")
    dims, _ = K.moe_block_dims()
    dtypes = mb.MoEDtypes()
    dtypes.routed_weights = ttnn.bfloat4_b
    dtypes.shared_fidelity = ttnn.MathFidelity.LoFi
    cfg = mb.MoEBlockConfig(chunk_tokens=CHUNK, num_links=2, persist_l1_small=True)
    t0 = time.time()
    res = mb.MoEBlockResources(mesh_device, dims, cfg, dtypes)
    blk = MoEBlock(
        mesh_device,
        res,
        dtypes=dtypes,
        max_tokens_per_expert=max(CHUNK, 256),
        layout=mb.FlatLayoutOptions(weights_nk=True),
    )
    logger.info(
        f"P1DH {ID}: block planned in {time.time() - t0:.1f} s: accumulators {blk.accumulators}, splits "
        f"{blk.splits}, row blocks {blk.row_blocks}, pad rows {blk.pad_rows}, arena "
        f"{blk.arena_spec.memory_config.shard_spec.shape[0] * 64 >> 10} KB a core"
    )
    assert blk.splits == 1 and blk.row_blocks == 1, "head alone: one call (no splits / row blocks)"
    fit = mb.plan_moe_head(res, dtypes, blk.accumulators)
    logger.info(f"P1DH {ID}: head fit {bool(fit)} {fit.reason} {fit.note}")
    sd = M.weights(R * C)
    g, s = sd["gate_weights"], sd["shared_expert_weights"]
    host = lambda t: ttnn.from_torch(t.float().contiguous(), dtype=ttnn.float32)  # noqa: E731
    head_w = mb.prepare_moe_head_weights(
        host(s["gate_proj"]),
        host(s["up_proj"]),
        host(s["down_proj"]),
        None,
        host(g["weight"]),
        host(g["e_score_correction_bias"]),
        resources=res,
        dtypes=dtypes,
        accumulators=blk.accumulators,
    )
    H = K.EMB_SIZE
    x = (torch.randn(CHUNK, H, generator=torch.Generator().manual_seed(7)) * M.x_scale).to(torch.bfloat16)
    x_tt = ttnn.from_torch(
        x.reshape(1, 1, CHUNK, H),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(R, C), dims=(2, 3)),
    )

    def call():
        arena = ttnn.allocate_tensor_on_device(blk.arena_spec, mesh_device)
        head = mb.moe_head(x_tt, head_w, resources=res, dtypes=dtypes, accumulators=blk.accumulators, arena=arena)
        ttnn.deallocate(arena)
        return head

    t0 = time.time()
    head = call()
    logger.info(f"P1DH {ID}: first head call built + enqueued in {time.time() - t0:.1f} s")
    if MODE == "mock":
        logger.info(f"P1DH_RESULT {ID}: BUILD_OK (mock: no execution)")
        return
    ttnn.synchronize_device(mesh_device)
    out = {k: _host(mesh_device, getattr(head, k)) for k in OUTPUTS}
    out["shared_expert_output"] = _host(mesh_device, head.shared_expert_output).float()
    # reruns: the head is deterministic (fixed arrival orders, the planner's fixed order) - every output bit-equal
    reruns_equal = True
    for _ in range(2):
        h2 = call()
        ttnn.synchronize_device(mesh_device)
        for k in OUTPUTS:
            reruns_equal &= bool(torch.equal(_host(mesh_device, getattr(h2, k)), out[k]))
        reruns_equal &= bool(
            torch.equal(_host(mesh_device, h2.shared_expert_output).float(), out["shared_expert_output"])
        )
    # eager device+host wall of a warm call (synchronised)
    ew = []
    for _ in range(10):
        t = time.perf_counter()
        call()
        ttnn.synchronize_device(mesh_device)
        ew.append((time.perf_counter() - t) * 1e3)
    med = lambda v: sorted(v)[len(v) // 2]  # noqa: E731
    # traced device time of the head alone (real-time profiler, slowest chip a program; op_checks' helpers)
    dev_us = float("nan")
    try:
        from op_checks import median_us, traced_op_device_times

        arena = ttnn.allocate_tensor_on_device(blk.arena_spec, mesh_device)
        mb.moe_head(x_tt, head_w, resources=res, dtypes=dtypes, accumulators=blk.accumulators, arena=arena)
        ttnn.synchronize_device(mesh_device)
        tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        mb.moe_head(x_tt, head_w, resources=res, dtypes=dtypes, accumulators=blk.accumulators, arena=arena)
        ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
        ops = {"moe_head": "moe_block_ttnn/moe_head/device/kernels"}
        t = traced_op_device_times(mesh_device, tid, 10, ops)
        dev_us = median_us(t["moe_head"])
        ttnn.release_trace(mesh_device, tid)
        ttnn.deallocate(arena)
    except Exception as e:  # (the timing is a report, not the check)
        logger.warning(f"P1DH {ID}: traced device time failed: {e!r}")
    out_dir = os.environ.get("P1DH_OUT", os.environ.get("PFAB_OUT", "/tmp"))
    os.makedirs(out_dir, exist_ok=True)
    torch.save(out, os.path.join(out_dir, f"p1dh_{ID}.pt"))
    msg = (
        f"reruns bit-equal {reruns_equal} | traced device {dev_us:.1f} us | eager wall med {med(ew):.3f} ms "
        f"(min {min(ew):.3f})"
    )
    ref_path = os.environ.get("P1DH_REF")
    verdict = True
    if ref_path:
        ref = torch.load(ref_path)
        same = {k: bool(torch.equal(out[k], ref[k])) for k in OUTPUTS}
        if FAB != Path(ref_path).name.split("-")[3]:
            # (another fabric kind than the ref's: the combine's ports follow first_hops - the fabric's own on 2D, Plan1D's
            # X-first first legs on 1D - so the table's port field (bits 1-2) and the plan's per-port counts n_inj / n_ret
            # (words 0-15) differ by design; their totals and everything else must not [M .32 08:04Z])
            same["table"] = bool(torch.equal(out["table"].long() & ~0x6, ref["table"].long() & ~0x6))
            p, q = out["plan"].long(), ref["plan"].long()
            same["plan"] = bool(
                torch.equal(p[:, 16:], q[:, 16:])
                and torch.equal(p[:, 0:8].sum(1), q[:, 0:8].sum(1))
                and torch.equal(p[:, 8:16].sum(1), q[:, 8:16].sum(1))
            )
            msg += " | (table port field / plan per-port counts compared modulo the fabric's port choice)"
        a, b = ref["shared_expert_output"].flatten().double(), out["shared_expert_output"].flatten().double()
        pcc = float(torch.corrcoef(torch.stack([a, b]))[0, 1])
        se_equal = bool(torch.equal(ref["shared_expert_output"], out["shared_expert_output"]))
        msg += f" | vs {Path(ref_path).name}: equal {same}, SE bit-equal {se_equal} PCC {pcc:.7f}"
        verdict = all(same.values()) and pcc >= 0.9999
    logger.info(f"P1DH_RESULT {ID}: {msg}")
    assert reruns_equal and verdict, msg
