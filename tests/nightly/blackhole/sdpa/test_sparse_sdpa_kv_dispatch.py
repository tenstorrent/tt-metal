# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The sparse KV dispatch beside sparse_sdpa on a sub-device (GLM shared layers): exactness and per-step perf.

GLM-5.3 prefill shape on the 8x4 Galaxy (SP8 x TP4, 64 heads resharded head->seq, TOPK 2048, latent 512 +
rope 64). Timings come from back-to-back trace replays, measured on the host.
"""

import os
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger

import ttnn
from models.common.ci_failure import assert_perf_gate
from models.common.utility_functions import run_for_blackhole
from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_push import SparseKvPushPart as Part
from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_push import SparseKvPushPlanner

K_DIM, V_DIM, TOPK, H = 576, 512, 2048, 64
SP, TP = 8, 4

_TORUS_XY = {
    "fabric_config": ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
    "reliability_mode": ttnn.FabricReliabilityMode.RELAXED_INIT,
    "l1_small_size": 2048,
    "trace_region_size": 64 * 1024 * 1024,
}


# KVPE cache formats: production is scaled FP8 (512 fp8 latents | 4 fp32 block scales | 64 bf16 rope = 656 B rows).
_KV_FORMATS = {
    "fp8": (ttnn.transformer.SparseKVFormat.SCALED_FP8, ttnn.fp8_e4m3, 656),
    "bf16": (ttnn.transformer.SparseKVFormat.BF16, ttnn.bfloat16, K_DIM),
}


def _kv_cache(mesh_device, batch, tokens, kv_fmt, mesh_mapper, seed=0):
    """A KVPE cache in kv_fmt. Scaled FP8 is packed on device by the same ops the model's cache writer uses."""
    gen = torch.Generator().manual_seed(seed)
    common = dict(
        layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mesh_mapper
    )
    if kv_fmt == "bf16":
        host = torch.randn(batch, 1, tokens, K_DIM, generator=gen).to(torch.bfloat16)
        return ttnn.from_torch(host, dtype=ttnn.bfloat16, **common)
    latent = torch.randn(batch, 1, tokens, V_DIM, generator=gen).to(torch.bfloat16)
    rope = torch.randn(batch, 1, tokens, K_DIM - V_DIM, generator=gen).to(torch.bfloat16)
    fp8, scales = ttnn.experimental.deepseek_prefill.per_token_cast_to_fp8(
        ttnn.from_torch(latent, dtype=ttnn.bfloat16, **common), round_scale_to_power_of_two=True
    )
    return ttnn.experimental.deepseek_prefill.pack_scaled_fp8_kv_cache(
        fp8, scales, ttnn.from_torch(rope, dtype=ttnn.bfloat16, **common)
    )


def _zero_kv_buffer(mesh_device, tokens, kv_fmt):
    _, dtype, width = _KV_FORMATS[kv_fmt]
    zeros = ttnn.from_torch(
        torch.zeros(1, 1, tokens, width, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    return zeros if dtype == ttnn.bfloat16 else ttnn.typecast(zeros, dtype)


def _sparse_sdpa(q, kv, idx, chunk_local, kv_fmt, k_chunk=128, **grid):
    return ttnn.transformer.sparse_sdpa(
        q,
        kv,
        idx,
        V_DIM,
        kv_format=_KV_FORMATS[kv_fmt][0],
        scale=K_DIM**-0.5,
        k_chunk_size=k_chunk,
        block_cyclic_sp_axis=0,
        block_cyclic_chunk_local=chunk_local,
        block_cyclic_cache_tp_sharded=True,
        **grid,
    )


_ROUTER = ttnn.FabricRouterConfig()
_ROUTER.max_packet_payload_size_bytes = 12352  # the GLM-5.3 mesh's (moe_fabric_payload_size)
_TORUS_XY_GLM = {**_TORUS_XY, "fabric_router_config": _ROUTER}
_TRACE_1M = Path(
    os.environ.get(
        "GLM53_1M_TRACE", "/mnt/weka/model-cache/scratch/zai-org/GLM-5.3-Cache/golden_traces/glm53-1020k-last5120"
    )
)
_TRACE_1M_START = 1039360  # prompt position of the trace's first row (a whole number of 5120 slabs)
LINKS, CHUNK = 2, 5120


def _trace_1m_topk(layer):
    """The staged 1M top-k of `layer`. Skips locally when it is not staged; in CI it must be."""
    f = _TRACE_1M / "dsa" / f"dsa_topk_indices_layer_{layer}" / "rows_00000000_00005120.safetensors"
    if not f.exists():
        if os.environ.get("CI") == "true":
            pytest.fail(f"1M GLM-5.3 top-k not staged on this CI machine: {f}")
        pytest.skip(f"1M GLM-5.3 top-k not staged: {f}")
    return f


class _Glm1M:
    """A GLM-5.3 shared layer at the 1M request on one Galaxy: a two-slot fp8 cache (layers L and L + 1), the queries,
    the staged top-k of `layer`, and the model's planner (grids, sub-device manager, buffers, plan once dispatch
    many)."""

    def __init__(self, mesh_device, layer):
        from safetensors.numpy import load_file

        f = _trace_1m_topk(layer)
        self.mesh_device = mesh_device
        n = mesh_device.get_num_devices()
        self.query_rows = self.stripe_chunk = CHUNK // n
        self.cache_tokens = _TRACE_1M_START + CHUNK
        common = dict(layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        shard_seq = ttnn.ShardTensorToMesh(mesh_device, dim=2)
        self.cache = _kv_cache(mesh_device, 2, self.cache_tokens, "fp8", shard_seq, seed=2)
        self.q = ttnn.from_torch(
            torch.randn(1, H, n * self.query_rows, K_DIM).to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            mesh_mapper=shard_seq,
            **common,
        )
        self.start = ttnn.from_torch(
            torch.tensor([[[[_TRACE_1M_START]]]], dtype=torch.int32),
            dtype=ttnn.uint32,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
            **common,
        )
        natural = next(iter(load_file(str(f)).values())).astype(np.int64).reshape(n, self.query_rows, TOPK)
        self.indices = ttnn.from_torch(
            torch.from_numpy(natural.reshape(1, 1, n * self.query_rows, TOPK).astype(np.int32)),
            dtype=ttnn.uint32,
            mesh_mapper=shard_seq,
            **common,
        )
        self.planner = SparseKvPushPlanner(mesh_device, LINKS)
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
        self.buffers = [self.planner.push_buffer(parity, self.cache, **geometry) for parity in (0, 1)]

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
            kv_format=_KV_FORMATS["fp8"][0],
            scale=K_DIM**-0.5,
            k_chunk_size=128,
        )

    def attention_beside_prefix(self, controller=None):
        """The production overlap: layer L's attention on sub-device 0, layer L + 1's prefix dispatch on sub-device 1."""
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
        out = _zero_kv_buffer(mesh_device, glm.cache_tokens, "fp8")
        ttnn.experimental.high_bw_all_gather(
            glm.cache, dim=2, output_tensor=out, cluster_axis=None, num_links=LINKS, input_batch_index=slot
        )
        return _sparse_sdpa(glm.q, out, glm.indices, glm.query_rows * TP, "fp8", **grid)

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
        controller._replay_steps(controller._program, None)
    ttnn.synchronize_device(mesh_device)
    us = (time.perf_counter() - t0) / n * 1e6
    controller.release()
    return us


# Per layer: the most each production step may take at the 1M request on one Galaxy (traced, us).
_GLM_DISPATCH_PERF_CEILING_US = {
    14: {},
    62: {},
}


@run_for_blackhole()
@pytest.mark.skipif(os.getenv("MESH_DEVICE") != "TG", reason="Blackhole Galaxy perf gate requires MESH_DEVICE=TG")
@pytest.mark.timeout(0)
@pytest.mark.parametrize("device_params", [_TORUS_XY_GLM], indirect=True)
@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize("layer", [14, 62], ids=["L14", "L62"])
def test_sparse_kv_dispatch_glm_perf(mesh_device, layer):
    """Each step of the dispatch in a GLM-5.3 shared layer at the 1M request, with real top-k and the production
    configuration (2 links, scaled FP8 rows, 160-row blocks, the planner's grids, sub-device manager and replay)."""
    glm = _Glm1M(mesh_device, layer)
    # (plan once, dispatch many: this call exchanges and records, every timed one replays)
    glm.dispatch(0, Part.ALL)
    ttnn.synchronize_device(mesh_device)

    def plan(controller):
        for t in ttnn.experimental.sparse_push_plan(glm.indices, **glm.plan_kw):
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

    ceilings = _GLM_DISPATCH_PERF_CEILING_US.get(layer)
    if ceilings:
        over = {name: (us, ceilings[name]) for name, us in measured.items() if us > ceilings[name]}
        assert_perf_gate(not over, f"L{layer} steps over their ceiling (measured, ceiling us): {over}")
