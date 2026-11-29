# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Scratch (not committed): the whole MoE block's ops (traced device time) at several fabric payloads, one process.

Each payload opens its own mesh (the payload is the fabric's, fixed at open); the host state dict is made once per
process (block_cases caches it). Env: PAYLOADS="7232,12352,14400", PAYLOAD_CASE (a host-perf case id prefix,
default the K3 5k packed carve), PAYLOAD_REPLAYS=5.
"""
import os
import sys
from pathlib import Path

import pytest
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.perf import test_moe_block_host_perf as hp

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "tests/ttnn/unit_tests/operations/experimental/moe_block"))
from block_cases import MESHES, MODELS  # noqa: E402
from op_checks import BLOCK_OPS, median_us, traced_op_device_times  # noqa: E402

PAYLOADS = [int(p) for p in os.environ.get("PAYLOADS", "7232,12352,14400").split(",")]
CASE = os.environ.get("PAYLOAD_CASE", "kimi_k3-xy4-sp1-5120-packed")
REPLAYS = int(os.environ.get("PAYLOAD_REPLAYS", "5"))


def _params():
    case = next(c for c in hp.CASES if c.id.startswith(CASE))
    shape, make_params, topology = MESHES[case.mesh]
    out = []
    for p in PAYLOADS:
        mp = dict(MODELS[case.model].mesh_params())
        mp["fabric_payload_size"] = p
        out.append(
            pytest.param(
                case,
                p,
                shape,
                make_params(**mp),
                marks=pytest.mark.requires_mesh_topology(mesh_shape=shape, topology=topology),
                id=f"{case.id}-p{p}",
            )
        )
    return out


@pytest.mark.timeout(3600)
@pytest.mark.parametrize(
    "case, payload, mesh_device, device_params", _params(), indirect=["mesh_device", "device_params"]
)
def test_payload_scratch(case, payload, mesh_device, device_params):
    logger.info(f"PAYLOAD {payload}: fabric max payload {ttnn.get_tt_fabric_max_payload_size_bytes()} B")
    ffn, x_tt, kwargs = hp._setup(case, mesh_device)
    out = ffn(x_tt, **kwargs)  # (compile + the block's first build)
    ttnn.synchronize_device(mesh_device)
    ttnn.deallocate(out)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    out = ffn(x_tt, **kwargs)
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    t = traced_op_device_times(mesh_device, tid, REPLAYS, BLOCK_OPS)
    ttnn.release_trace(mesh_device, tid)
    ops = {op: median_us(v) for op, v in t.items() if op in BLOCK_OPS}
    logger.info(
        f"PAYLOAD {payload} {case.id}: "
        + " ".join(f"{op} {us:.1f}" for op, us in ops.items())
        + f" | sum {sum(ops.values()):.1f} us"
    )
