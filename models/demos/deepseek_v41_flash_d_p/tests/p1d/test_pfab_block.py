# pfab (G1-P / G2): P's prefill MoE block (moe_head -> sparse_dispatch_2d -> routed_experts_combine -> moe_tail,
# DeepSeek-V4.1-Flash dims, random weights) through the block's model adapter TtK3MoEBlockFfn, on a chosen mesh shape,
# fabric and SP axis. Env:
#   PFAB_MESH   "8x4" | "4x8"           (mesh shape rows x cols)
#   PFAB_FAB    "torus_xy" | "1d" | "2d" | "1d_ring"
#   PFAB_SP     0 | 1                   (mesh axis SP runs on; 1 = the block's transposed mode)
#   PFAB_CHUNK  5120
#   PFAB_MODE   "mock" (build + enqueue only) | "device" (PCC vs the fp32 reference + traced / eager time)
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
    fabric2d_device_params,
    fabric_1d_device_params,
    torus_xy_device_params,
)

R, C = (int(v) for v in os.environ.get("PFAB_MESH", "8x4").split("x"))
FAB = os.environ.get("PFAB_FAB", "torus_xy")
SP_AXIS = int(os.environ.get("PFAB_SP", "0"))
CHUNK = int(os.environ.get("PFAB_CHUNK", "5120"))
MODE = os.environ.get("PFAB_MODE", "mock")
M = MODELS["dsv41_flash"]


def _params():
    mk = {
        "torus_xy": torus_xy_device_params,
        "1d": fabric_1d_device_params,
        "2d": fabric2d_device_params,
        "1d_ring": fabric_1d_device_params,
    }[FAB]
    p = mk(**M.mesh_params())
    if FAB == "1d_ring":
        p["fabric_config"] = ttnn.FabricConfig.FABRIC_1D_RING
    return p


ID = f"dsv41-{R}x{C}-{FAB}-sp{SP_AXIS}-{CHUNK}-{MODE}-{os.environ.get('PFAB_OPS', 'fork')}"
if os.environ.get("PFAB_TAG"):  # (a run label in the result line and the saved output's name, e.g. relay on / off)
    ID += "-" + os.environ["PFAB_TAG"]


@pytest.mark.parametrize(
    "mesh_device, device_params", [pytest.param((R, C), _params(), id=ID)], indirect=["mesh_device", "device_params"]
)
@pytest.mark.timeout(3600)
def test_pfab_block(mesh_device, device_params):
    # P1D: PFAB_OPS=fork (default) runs the block on P's fork ttnn.bringup.moe_block (where the 1D work lands) by pointing
    # ttnn.experimental.moe_block at it for the whole test (moe_block_v2_adapter._fork_ops); upstream = the stock ops
    import contextlib

    from models.demos.deepseek_v41_flash_d_p.tt.moe_block_v2_adapter import _fork_ops

    ctx = _fork_ops() if os.environ.get("PFAB_OPS", "fork") == "fork" else contextlib.nullcontext()
    with ctx:
        _run(mesh_device)


def _run(mesh_device):
    from models.demos.deepseek_v3_d_p.tt.kimi_k3.moe_block_ffn import MoEBlockFfnOptions, TtK3MoEBlockFfn

    logger.info(f"PFAB {ID}: mesh {tuple(mesh_device.shape)} fabric {ttnn.get_fabric_config()}")
    H = M.cfg.EMB_SIZE
    sd = M.weights(R * C)
    x = (torch.randn(CHUNK, H, generator=torch.Generator().manual_seed(7)) * M.x_scale).to(torch.bfloat16)
    t0 = time.time()
    ffn = TtK3MoEBlockFfn(
        mesh_device, M.cfg, layer_idx=M.layer, state_dict=sd, options=MoEBlockFfnOptions(sp_axis=SP_AXIS)
    )
    dims = (2, 3) if SP_AXIS == 0 else (3, 2)
    x_tt = ttnn.from_torch(
        x.reshape(1, 1, CHUNK, H),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(R, C), dims=dims),
    )
    y = ffn(x_tt)  # (every program built, compiled and enqueued)
    logger.info(f"PFAB {ID}: first forward built + enqueued in {time.time() - t0:.1f} s")
    if MODE == "mock":
        logger.info(f"PFAB_RESULT {ID}: BUILD_OK (mock: no execution)")
        return
    yh = ttnn.to_torch(y, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=(R, C), dims=dims))
    yh = yh.float().reshape(CHUNK, H)
    ttnn.deallocate(y)
    ref = M.reference(x, sd)
    a, b = ref.flatten().double(), yh.flatten().double()
    pcc = float(torch.corrcoef(torch.stack([a, b]))[0, 1])
    finite = bool(torch.isfinite(yh).all())
    # eager wall (warm)
    for _ in range(2):
        ttnn.deallocate(ffn(x_tt))
    ttnn.synchronize_device(mesh_device)
    ew = []
    for _ in range(5):
        t = time.perf_counter()
        ttnn.deallocate(ffn(x_tt))
        ttnn.synchronize_device(mesh_device)
        ew.append((time.perf_counter() - t) * 1e3)
    # traced replay wall
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    yt = ffn(x_tt)
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
    tw = []
    for _ in range(10):
        t = time.perf_counter()
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
        tw.append((time.perf_counter() - t) * 1e3)
    yth = ttnn.to_torch(yt, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=(R, C), dims=dims))
    same = bool(torch.equal(yth.float().reshape(CHUNK, H), yh))
    ttnn.release_trace(mesh_device, tid)
    med = lambda v: sorted(v)[len(v) // 2]  # noqa: E731
    logger.info(
        f"PFAB_RESULT {ID}: PCC {pcc:.6f} (floor {M.pcc}) finite {finite} | eager wall med {med(ew):.3f} ms "
        f"(min {min(ew):.3f}) | traced replay wall med {med(tw):.3f} ms (min {min(tw):.3f}) | trace==eager0 {same}"
    )
    out_dir = os.environ.get("PFAB_OUT", "/tmp")
    os.makedirs(out_dir, exist_ok=True)
    torch.save(yh.to(torch.bfloat16), os.path.join(out_dir, f"pfab_{ID}.pt"))
    assert finite and pcc >= M.pcc, f"{ID}: PCC {pcc}"
