# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""K3.1 or GLM-5.3 tail on the Blackhole xy4 carve. Run explicitly through run_subtorus_4x4_tests.sh.

Use pytest -k kimi_k3_1 or -k glm53 to select one model.
Use seeded inputs and the production weight layout. Only the tail runs on the mesh.
"""

import hashlib
import json
import os
from statistics import median, quantiles

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tests.moe_block.block_cases import MESHES, MODELS
from models.demos.deepseek_v3_d_p.tt.moe_impl import moe_block_dims, moe_block_utils, moe_block_words_slab
from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import require_high_power
from tt_py_test_utils_common.moe_block_op_checks import DeterminismMarker, MeshBarrier, traced_op_device_times

RUNS = int(os.environ.get("MOE_TAIL_RUNS", "21"))


def cases():
    shape, params, topology = MESHES["xy4"]
    for name in ("kimi_k3_1", "glm53"):
        model = MODELS[name]
        for tokens, blocks in [(2560, 1), (5120, 1), (7680, 3), (10240, 2)]:
            yield pytest.param(
                model,
                tokens,
                blocks,
                shape,
                params(**model.mesh_params()),
                marks=pytest.mark.requires_mesh_topology(mesh_shape=shape, topology=topology),
                id=f"{name}-xy4-{tokens}",
            )


def profile(mesh, barrier, step, check):
    barrier()
    y = step()
    check.add({"output": y})
    ttnn.deallocate(y)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    barrier()
    y = step()
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    try:
        for _ in range(4):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        times = traced_op_device_times(mesh, tid, RUNS)["moe_tail"]
        assert len(times) == RUNS
        return [ns / 1000 for ns in times]
    finally:
        ttnn.release_trace(mesh, tid)
        check.add({"output": y})
        ttnn.deallocate(y)


def tail_input(mesh, model, tokens, blocks, request):
    latent = getattr(model.cfg, "ROUTED_EXPERT_HIDDEN_SIZE", None)
    width = latent or model.cfg.EMB_SIZE
    sp, tp = mesh.shape
    op = ttnn.experimental.moe_block
    cfg = moe_block_utils.MoEBlockConfig(chunk_tokens=tokens, num_links=2, persist_l1_small=True)
    cfg.sp_axis = 0
    cfg.forward_chunks = tokens // 2560 if latent else 1
    cfg.words_slab_bytes = moe_block_words_slab(model.cfg)
    res = moe_block_utils.MoEBlockResources(mesh, moe_block_dims(model.cfg)[0], cfg, moe_block_utils.MoEDtypes())
    request.addfinalizer(res.release)
    gen = torch.Generator().manual_seed(22)

    def rand(*s):
        return torch.randn(*s, generator=gen)

    yc = ttnn.from_torch(
        rand(1, 1, tokens, width).bfloat16(),
        device=mesh,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=2),
    )
    if not latent:
        shared = ttnn.from_torch(
            rand(1, 1, tokens, width).bfloat16(),
            device=mesh,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=2),
        )

        def all_to_all(**span):
            return op.moe_tail(yc, shared, resources=res, row_blocks=blocks, **span)

        return all_to_all

    shared = ttnn.from_torch(
        rand(1, 1, tokens // sp, model.cfg.EMB_SIZE // tp).bfloat16(),
        device=mesh,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    w = op.prepare_moe_tail_weights(
        ttnn.from_torch(rand(model.cfg.EMB_SIZE, width) * 0.016, dtype=ttnn.float32),
        ttnn.from_torch(1 + 0.01 * rand(width), dtype=ttnn.float32),
        resources=res,
        row_blocks=blocks,
    )

    # The latent path ignores padding metadata. Match the head's physical row blocks.
    def step():
        return op.moe_tail(yc, shared, resources=res, w_up=w, row_blocks=blocks)

    return step


@pytest.mark.parametrize(
    "model,tokens,blocks,mesh_device,device_params", list(cases()), indirect=["mesh_device", "device_params"]
)
def test_moe_tail_xy4(model, tokens, blocks, mesh_device, device_params, request):
    require_high_power(f"{model.name} tail")
    mesh = mesh_device
    assert tuple(mesh.shape) == (4, 4) and RUNS >= 2
    payload = device_params["fabric_router_config"].max_packet_payload_size_bytes
    assert payload == model.mesh_params()["fabric_payload_size"]
    barrier = MeshBarrier(mesh)
    request.addfinalizer(barrier.close)
    step = tail_input(mesh, model, tokens, blocks, request)
    latent = getattr(model.cfg, "ROUTED_EXPERT_HIDDEN_SIZE", None)
    check = DeterminismMarker(mesh)
    if not latent:
        # Exercise packed metadata with every row marked live. Compare all 16 shards with the dense trace.
        metadata = ttnn.from_torch(
            torch.tensor([[[[0, 0, tokens]]]], dtype=torch.int64),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        reference = step(metadata=metadata)
        check.add({"output": reference})
        ttnn.deallocate(reference)
    samples = profile(mesh, barrier, step, check)
    assert len(check.ref["output"]) == 16
    digest = hashlib.sha256(b"".join(t.numpy().tobytes() for t in check.ref["output"])).hexdigest()
    check.assert_identical(f"tail-{tokens}")
    # Four directed links at 25 GB/s each. GLM sends a quarter over each of 1, 1 and 2 hops.
    # The Kimi gather sends three full latent shards.
    hop_elements = latent * 3 if latent else model.cfg.EMB_SIZE
    sol = tokens / 16 * hop_elements * 2 / 100000
    result = dict(
        model=model.name,
        tokens=tokens,
        fabric_payload_bytes=payload,
        sha256=digest,
        sol_us=sol,
        median_us=median(samples),
        p90_us=quantiles(samples, n=10, method="inclusive")[-1],
    )
    result["isolated_us"] = samples
    result["within_budget"] = result["median_us"] <= 1.25 * sol and result["p90_us"] <= 1.35 * sol
    print("TAIL_RESULT " + json.dumps(result), flush=True)
