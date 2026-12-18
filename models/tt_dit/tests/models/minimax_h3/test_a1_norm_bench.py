# Stage-4 a1 bench: norm1/norm2 of the MiniMax-H3 block on the 2x2 line at the production per-device
# geometry (18880 x 2688, per-token dynamic weight + bias), timed by host wall over A1_NORM_ITERS back-to-back
# calls. A1_NORM_CAPACITY=<rows> pins row_capacity (as the pipeline does); WAN_RMSNORM_WORKER_CAP (read once by
# the op) forces the worker count; the op still clamps it to sticks_per_packet * num_links.
import os
import time

import pytest
import torch
from loguru import logger

import ttnn

from ....layers.normalization import DistributedRMSNorm
from ....parallel.manager import CCLManager
from ....utils.tensor import bf16_tensor_2dshard
from .common import QB2_LINE_ROW


@pytest.mark.parametrize(
    ("mesh_device", "sp_axis", "tp_axis", "num_links", "device_params", "topology", "is_fsdp"),
    [QB2_LINE_ROW],
    indirect=["mesh_device", "device_params"],
)
def test_a1_norm_bench(mesh_device, sp_axis, tp_axis, num_links, device_params, topology, is_fsdp):
    rows, hidden = 18880, 5376
    sp = tuple(mesh_device.shape)[sp_axis]
    capacity = int(os.environ.get("A1_NORM_CAPACITY", "0")) or None
    iters = int(os.environ.get("A1_NORM_ITERS", "40"))
    ccl = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
    norm = DistributedRMSNorm(
        embedding_dim=hidden,
        norm_eps=1e-5,
        norm_elementwise_affine=True,
        mesh_axis=tp_axis,
        mesh_device=mesh_device,
        ccl_manager=ccl,
        row_capacity=capacity,
    )
    # The block folds the static weight into the dynamic one, but the norm still reads its parameter.
    norm.load_torch_state_dict({"weight": torch.ones(hidden)})
    mapping = {sp_axis: 2, tp_axis: 3}
    x = bf16_tensor_2dshard(torch.randn(1, 1, rows * sp, hidden), device=mesh_device, shard_mapping=mapping)
    wgt = bf16_tensor_2dshard(1 + 0.1 * torch.randn(1, 1, rows * sp, hidden), device=mesh_device, shard_mapping=mapping)
    bias = bf16_tensor_2dshard(0.1 * torch.randn(1, 1, rows * sp, hidden), device=mesh_device, shard_mapping=mapping)

    def run():
        return norm(x, dynamic_weight=wgt, dynamic_bias=bias, dynamic_weight_includes_static=True)

    out = run()
    ttnn.synchronize_device(mesh_device)
    out.deallocate()
    for _ in range(3):
        run().deallocate()
    ttnn.synchronize_device(mesh_device)
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(iters):
            run().deallocate()
        ttnn.synchronize_device(mesh_device)
        times.append((time.perf_counter() - t0) / iters * 1e3)
    cap = os.environ.get("WAN_RMSNORM_WORKER_CAP", "default")
    logger.info(f"NORM_BENCH cap={cap} capacity={capacity} per_call_ms={[round(t, 4) for t in times]} min={min(times):.4f}")
