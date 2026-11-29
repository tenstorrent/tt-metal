# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Scratch: device-profile GLM-5.3's MoE block layer (moe_head's x all-gather waits) on the 4x4 [RING, RING] carve.

    TT_METAL_DEVICE_PROFILER=1 models/demos/deepseek_v3_d_p/tests/run_subtorus_4x4_tests.sh --expect 1 \
        models/demos/deepseek_v3_d_p/tests/moe_block/test_zz_glm_head_gather_scratch.py -k "glm53 and 10240"
"""
import os

import pytest

import ttnn
from models.demos.deepseek_v3_d_p.tests.perf import test_moe_block_host_perf as hp

CASES = [
    c
    for c in hp._params()
    if c.id.startswith("glm53-xy4-sp1")
    or c.id.startswith("kimi_k3_1-xy4")
    or c.id.startswith("kimi_k3-xy4")
    or c.id in ("glm53-8x4-5120", "kimi_k3-8x4-5120")
]
RUNS = int(os.environ.get("SCRATCH_RUNS", "3"))


@pytest.mark.parametrize("case, mesh_device, device_params", CASES, indirect=["mesh_device", "device_params"])
def test_glm_head_gather_scratch(case, mesh_device, device_params):
    ffn, x_tt, kwargs = hp._setup(case, mesh_device)
    for _ in range(RUNS):
        out = ffn(x_tt, **kwargs)
        ttnn.synchronize_device(mesh_device)
        ttnn.deallocate(out)
    ttnn.ReadDeviceProfiler(mesh_device)
