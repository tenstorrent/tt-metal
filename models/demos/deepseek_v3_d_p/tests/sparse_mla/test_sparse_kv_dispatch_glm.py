# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The sparse KV dispatch beside sparse_sdpa on a sub-device (GLM shared layers): exactness and per-step perf.

GLM-5.3 prefill shape on the 8x4 Galaxy (SP8 x TP4, 64 heads resharded head->seq, TOPK 2048, latent 512 +
rope 64). Timings come from back-to-back trace replays, measured on the host.
"""

import time

import numpy as np
import pytest
import torch
from loguru import logger

import ttnn
from models.common.ci_failure import assert_perf_gate
from models.common.utility_functions import run_for_blackhole
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config
from models.demos.deepseek_v3_d_p.tests.sparse_mla.kv_dispatch_test_data import (
    GLM_1M_START,
    glm_1m_topk,
    seeded_kvpe_cache,
)
from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_dispatch import SparseKvDispatchPart as Part
from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_dispatch import SparseKvDispatchPlanner
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import create_fabric_router_config, moe_fabric_payload_size
from models.demos.deepseek_v3_d_p.tt.moe_impl import moe_block_fabric_payload_size
from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import require_high_power

K_DIM, V_DIM, TOPK, H = 576, 512, 2048, 64
TP = 4

# The production KVPE row: scaled FP8 (512 fp8 latents | 4 fp32 block scales | 64 bf16 rope = 656 B).
_FP8_ROW_WIDTH = 656


def _zero_kv_buffer(mesh_device, tokens):
    zeros = ttnn.from_torch(
        torch.zeros(1, 1, tokens, _FP8_ROW_WIDTH, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    return ttnn.typecast(zeros, ttnn.fp8_e4m3)


def _sparse_sdpa(q, kv, idx, chunk_local, **grid):
    return ttnn.transformer.sparse_sdpa(
        q,
        kv,
        idx,
        V_DIM,
        kv_format=ttnn.transformer.SparseKVFormat.SCALED_FP8,
        scale=K_DIM**-0.5,
        k_chunk_size=128,
        block_cyclic_sp_axis=0,
        block_cyclic_chunk_local=chunk_local,
        block_cyclic_cache_tp_sharded=True,
        **grid,
    )


# the GLM-5.3 mesh's fabric (its production packet payload)
_TORUS_XY_GLM = {
    "fabric_config": ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
    "reliability_mode": ttnn.FabricReliabilityMode.RELAXED_INIT,
    "l1_small_size": 2048,
    "trace_region_size": 64 * 1024 * 1024,
    # (GLM-5.3's MoE is the MoE block: the payload the runner opens with, moe_impl.moe_block_fabric_payload_size)
    "fabric_router_config": create_fabric_router_config(
        max_payload_size=moe_block_fabric_payload_size(GLM53Config, moe_fabric_payload_size(GLM53Config))
    ),
}
LINKS, CHUNK = 2, 5120


class _Glm1M:
    """A GLM-5.3 shared layer at the 1M request on one Galaxy: a two-slot fp8 cache (layers L and L + 1), the queries,
    the staged top-k of `layer`, and the model's planner (grids, sub-device manager, buffers, plan once dispatch
    many)."""

    def __init__(self, mesh_device, layer):
        natural = glm_1m_topk(layer)
        self.mesh_device = mesh_device
        n = mesh_device.get_num_devices()
        self.query_rows = self.stripe_chunk = CHUNK // n
        self.cache_tokens = GLM_1M_START + CHUNK
        common = dict(layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        shard_seq = ttnn.ShardTensorToMesh(mesh_device, dim=2)
        self.cache = seeded_kvpe_cache(mesh_device, 2, self.cache_tokens, "fp8", shard_seq, seed=2)
        self.q = ttnn.from_torch(
            torch.randn(1, H, n * self.query_rows, K_DIM).to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            mesh_mapper=shard_seq,
            **common,
        )
        self.start = ttnn.from_torch(
            torch.tensor([[[[GLM_1M_START]]]], dtype=torch.int32),
            dtype=ttnn.uint32,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
            **common,
        )
        natural = natural.reshape(n, self.query_rows, TOPK)
        self.indices = ttnn.from_torch(
            torch.from_numpy(natural.reshape(1, 1, n * self.query_rows, TOPK).astype(np.int32)),
            dtype=ttnn.uint32,
            mesh_mapper=shard_seq,
            **common,
        )
        self.planner = SparseKvDispatchPlanner(mesh_device, LINKS)
        self.attention_grid, _ = self.planner.grids(self.query_rows)
        self.manager = self.planner.prefetch_manager(self.query_rows)
        self.plan_kw = dict(
            stripe_chunk=self.stripe_chunk,
            max_rows=self.cache_tokens,
            chunk_start_tensor=self.start,
        )
        self.plan = self.planner.plan(self.indices, **self.plan_kw)
        geometry = dict(
            distinct_rows=self.query_rows * TOPK, max_rows=self.cache_tokens, stripe_chunk=self.stripe_chunk
        )
        self.buffers = [self.planner.compact_buffer(parity, self.cache, **geometry) for parity in (0, 1)]

    def dispatch(self, slot, part, single_program=False):
        """Layer L + slot's rows of `part` into buffer `slot`, as the model sends them (the dispatch grid; REST after a
        pre-send as one program)."""
        return self.planner.dispatch(
            self.cache,
            self.buffers[slot],
            self.plan,
            part,
            query_rows=self.query_rows,
            sp_axis=0,
            single_program=single_program,
            batch_index=slot,
        )

    def attention(self, slot):
        return ttnn.transformer.sparse_sdpa(
            self.q,
            self.buffers[slot],
            self.plan.compact_indices,
            V_DIM,
            kv_format=ttnn.transformer.SparseKVFormat.SCALED_FP8,
            scale=K_DIM**-0.5,
            k_chunk_size=128,
        )

    def attention_beside_prefix(self, controller=None):
        """The production overlap: layer L's attention on sub-device 0, layer L + 1's prefix dispatch on sub-device
        1."""
        (controller.sub_device_load if controller else self.mesh_device.load_sub_device_manager)(self.manager)
        out = self.attention(0)
        self.dispatch(1, Part.PREFIX)
        (controller.sub_device_clear if controller else self.mesh_device.clear_loaded_sub_device_manager)()
        return out


@run_for_blackhole()
@pytest.mark.timeout(0)
@pytest.mark.parametrize("device_params", [_TORUS_XY_GLM], indirect=True)
@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize("layer", [14, 62], ids=["L14", "L62"])
def test_sparse_kv_dispatch_real_topk_matches_gather(mesh_device, layer):
    """With real 1M top-k, a buffer filled by one full dispatch, and one filled by the prefix dispatch (beside
    attention, on a sub-device) plus the rest, must both give the dense gather's attention exactly."""
    glm = _Glm1M(mesh_device, layer)
    glm.dispatch(0, Part.ALL)
    beside_prefix = glm.attention_beside_prefix()
    glm.dispatch(1, Part.REST, single_program=True)

    def dense(slot, **grid):
        out = _zero_kv_buffer(mesh_device, glm.cache_tokens)
        ttnn.experimental.high_bw_all_gather(
            glm.cache, dim=2, output_tensor=out, cluster_axis=None, num_links=LINKS, input_batch_index=slot
        )
        return _sparse_sdpa(glm.q, out, glm.indices, glm.query_rows * TP, **grid)

    host = lambda t: ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=2))
    # Attention on sub-device 0's cores only. The grid sets the work split (and so the rounding): compare on this grid.
    assert torch.equal(
        host(dense(0, sub_core_grids=glm.attention_grid)), host(beside_prefix)
    ), f"layer {layer}: attention on the sub-device, beside the prefix dispatch, differs from the dense gather"
    for slot in (0, 1):
        assert torch.equal(
            host(dense(slot)), host(glm.attention(slot))
        ), f"layer {layer} slot {slot}: the dispatch path differs from the dense gather"
    glm.planner.release()


def _segmented_traced_us(mesh_device, fn, n=20):
    """Mean wall time of one replay of fn(controller), captured as a segmented trace so fn may load and clear a
    sub-device manager, over n back-to-back replays."""
    from models.demos.deepseek_v3_d_p.utils.sub_device_trace import SubDeviceTraceController

    controller = SubDeviceTraceController(mesh_device)
    fn(None)
    ttnn.synchronize_device(mesh_device)
    controller.begin_capture()
    fn(controller)
    controller.end_capture()
    controller.replay()
    t0 = time.perf_counter()
    for _ in range(n):
        controller.replay(sync=False)
    ttnn.synchronize_device(mesh_device)
    us = (time.perf_counter() - t0) / n * 1e6
    controller.release()
    return us


# Per layer: the most each production step may take at the 1M request on one Galaxy (traced, us).
_GLM_DISPATCH_STEPS = (
    "plan",
    "dispatch all rows",
    "dispatch prefix",
    "dispatch rest, one program",
    "attention, full grid",
    "attention + prefix dispatch on sub-devices",
)
_GLM_DISPATCH_PERF_CEILING_US = {
    14: dict(zip(_GLM_DISPATCH_STEPS, (150, 231, 217, 129, 966, 1027))),
    62: dict(zip(_GLM_DISPATCH_STEPS, (157, 653, 642, 129, 930, 1200))),
}


@run_for_blackhole()
@pytest.mark.timeout(0)
@pytest.mark.parametrize("device_params", [_TORUS_XY_GLM], indirect=True)
@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize("layer", [14, 62], ids=["L14", "L62"])
def test_sparse_kv_dispatch_glm_perf(mesh_device, layer):
    """Each step of the dispatch in a GLM-5.3 shared layer at the 1M request, with real top-k and the production
    configuration (2 links, scaled FP8 rows, 160-row blocks, the planner's grids, sub-device manager and replay)."""
    require_high_power("GLM-5.3 sparse KV dispatch perf")
    glm = _Glm1M(mesh_device, layer)
    # (plan once, dispatch many: this call exchanges and records, every timed one replays)
    glm.dispatch(0, Part.ALL)
    ttnn.synchronize_device(mesh_device)

    def plan(controller):
        for t in ttnn.experimental.sparse_kv_plan(glm.indices, **glm.plan_kw):
            ttnn.deallocate(t)

    steps = {
        "plan": plan,
        "dispatch all rows": lambda controller: glm.dispatch(0, Part.ALL),
        "dispatch prefix": lambda controller: glm.dispatch(1, Part.PREFIX),
        "dispatch rest, one program": lambda controller: glm.dispatch(1, Part.REST, single_program=True),
        "attention, full grid": lambda controller: ttnn.deallocate(glm.attention(0)),
        "attention + prefix dispatch on sub-devices": lambda controller: ttnn.deallocate(
            glm.attention_beside_prefix(controller)
        ),
    }
    measured = {name: _segmented_traced_us(mesh_device, fn) for name, fn in steps.items()}
    for name, us in measured.items():
        logger.info(f"GLM dispatch perf L{layer} {name}: {us:.1f} us")
    glm.planner.release()

    ceilings = _GLM_DISPATCH_PERF_CEILING_US[layer]
    over = {name: (round(us, 1), ceilings[name]) for name, us in measured.items() if us > ceilings[name]}
    assert_perf_gate(not over, f"L{layer} steps over their ceiling (measured, ceiling us): {over}")
