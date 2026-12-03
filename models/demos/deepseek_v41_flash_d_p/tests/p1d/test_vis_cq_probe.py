# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""vis probe: CQ 1 writes + cross-queue events on the 4x8 mesh, step by step (each step logged before it runs), to
isolate where P_VIS's override upload fails. VIS_PROBE_STEPS (comma list, in order) of:
  ev_main   record_event(1) on the main thread, wait_for_event(0) on it
  copy_main copy_host_to_device_tensor(cq_id=1) on the main thread, then record(1) / wait(0)
  ev_worker record_event(1) on a worker thread, wait_for_event(0) on the main thread
  copy_worker copy(cq_id=1) + record_event(1) on a worker thread, wait(0) on the main thread
  ev_back   record_event(0) on the main thread, wait_for_event(1) on a worker thread
Env: VIS_MODE mock | device (as test_vis_head.py), VIS_CQS 2."""

import os
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from loguru import logger

import ttnn

R, C = 4, 8
MODE = os.environ.get("VIS_MODE", "mock")
STEPS = os.environ.get("VIS_PROBE_STEPS", "ev_main,copy_main,ev_worker,copy_worker,ev_back").split(",")


def _params():
    from models.demos.common.bringup.testing.harness import spec
    from models.demos.deepseek_v41_flash_d_p.bringup.hooks import device_params

    p = dict(device_params(spec()))
    p["num_command_queues"] = int(os.environ.get("VIS_CQS", "2"))
    p["fabric_config"] = ttnn.FabricConfig.FABRIC_1D_RING
    return p


@pytest.mark.parametrize(
    "mesh_device, device_params", [pytest.param((R, C), _params(), id=f"vis-cq-probe-{MODE}")], indirect=True
)
@pytest.mark.timeout(1200)
def test_vis_cq_probe(mesh_device, device_params):
    mesh = mesh_device
    pool = ThreadPoolExecutor(1, thread_name_prefix="pvis-upload")
    t = torch.arange(4 * 256, dtype=torch.int32).reshape(4, 256)
    mm = ttnn.ShardTensor2dMesh(mesh, mesh_shape=(R, C), dims=(0, None))
    dev = ttnn.to_device(
        ttnn.from_torch(t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=mm),
        mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    host = lambda: ttnn.from_torch(t + 1, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=mm)  # noqa: E731
    for step in STEPS:
        logger.info(f"VIS_PROBE step {step}: begin")
        if step == "ev_main":
            ev = ttnn.record_event(mesh, 1)
            ttnn.wait_for_event(0, ev)
        elif step == "copy_main":
            ttnn.copy_host_to_device_tensor(host(), dev, cq_id=1)
            ttnn.wait_for_event(0, ttnn.record_event(mesh, 1))
        elif step == "ev_worker":
            ev = pool.submit(lambda: ttnn.record_event(mesh, 1)).result()
            ttnn.wait_for_event(0, ev)
        elif step == "copy_worker":

            def job():
                ttnn.copy_host_to_device_tensor(host(), dev, cq_id=1)
                return ttnn.record_event(mesh, 1)

            ttnn.wait_for_event(0, pool.submit(job).result())
        elif step == "ev_back":
            ev0 = ttnn.record_event(mesh, 0)
            pool.submit(lambda: ttnn.wait_for_event(1, ev0)).result()
        ttnn.synchronize_device(mesh)
        logger.info(f"VIS_PROBE step {step}: ok")
    if MODE != "mock":
        got = ttnn.to_torch(ttnn.get_device_tensors(dev)[0]).reshape(-1)[:4]
        logger.info(f"VIS_PROBE readback {got.tolist()}")
    logger.info("PFAB_RESULT vis-cq-probe: all steps ok")
