# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Block timing on real 2,560-token activations. Use scripts.block_inputs to prepare inputs."""

import json
import os
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.common.prefill.chunk_layout import rotate_chunk_tokens
from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import (
    LONG_CACHE_TOKENS,
    WARM_CACHE_TOKENS,
    prefix_chunk_input,
)
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import release_blocks
from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import require_high_power
from models.demos.nemochonk_flash_422b_a24b_preview.reference.config import load_config, moe_layers
from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import NemoChonkReference
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.block_inputs import load_inputs
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import stage_mesh
from models.demos.nemochonk_flash_422b_a24b_preview.tests.moe_reference import stored_routed
from models.demos.nemochonk_flash_422b_a24b_preview.tests.perf.block_limits import (
    LAST_FULL_START,
    block_cases,
    check_budgets,
    moe_fixture_starts,
    moe_replay_groups,
)
from models.demos.nemochonk_flash_422b_a24b_preview.tests.perf.measure_block import (
    gdp_state_hash,
    measure_block,
    measure_moe_case,
    put_block_input,
    record_block,
)
from models.demos.nemochonk_flash_422b_a24b_preview.tt.kv_cache import StageState
from models.demos.nemochonk_flash_422b_a24b_preview.tt.layer import FlashLayer
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK, FlashStage
from models.demos.nemochonk_flash_422b_a24b_preview.tt.weight_cache import claim_routed_cache
from tt_py_test_utils_common.realtime_profiler_utils import require_realtime_profiler


def _dsa_steps(mesh, attention, cache, first):
    """Use the same K3.1/GLM prefix generator and single slot for each projection pass."""
    yield 0, first
    direction = torch.randn(5632, generator=torch.Generator().manual_seed(999))

    def seeded(pos):
        return prefix_chunk_input(
            mesh,
            SimpleNamespace(hidden_size=5632),
            pos,
            chunk=CHUNK,
            shard_dims=[-2, -1],
            prompt_direction=direction,
        )

    span = 0
    for length in (WARM_CACHE_TOKENS, LONG_CACHE_TOKENS, LAST_FULL_START):
        for start in range(span, length, CHUNK):
            previous = seeded(start)
            attention.indexer.write_k(
                previous, 640, start, cache_user_id=1, index_kbuf=cache.index_key, actual_end=start + CHUNK
            )
            q = attention.write_kv(previous, cache, 1, start, start + CHUNK)
            ttnn.deallocate(q)
            ttnn.deallocate(previous)
        x = seeded(length)
        yield length, x
        ttnn.deallocate(x)
        span = length


def _cases():
    if os.getenv("M5_SWEEP_BLOCKS") == "1":
        cfg = load_config(Path(os.environ["M5_CHECKPOINT"]))
        return [pytest.param(block, i, id=f"{block}{i}") for block, i in block_cases(cfg, int(os.environ["M5_RANK"]))]
    if os.getenv("M5_SWEEP_MOE_LAYERS") == "1":
        cfg = load_config(Path(os.environ["M5_CHECKPOINT"]))
        return [pytest.param("moe", i, id=f"moe{i}") for i in moe_layers(cfg, int(os.environ["M5_RANK"]))]
    return [
        pytest.param("ffn", 0, id="ffn0"),
        pytest.param("gdp", 2, id="gdp2"),
        pytest.param("dsa", 3, id="dsa3"),
        pytest.param("moe", 5, id="moe5"),
        pytest.param("moe", 41, id="moe41"),
    ]


@stage_mesh(trace_region_size=128 << 20)
@pytest.mark.parametrize("block,i", _cases())
@pytest.mark.timeout(1800)
def test_block_perf(mesh_device, device_params, block, i, request):
    require_high_power("Flash F1 block perf")
    require_realtime_profiler("Flash F1 block perf")
    # Pytest retains failed frames until teardown. Keep layer weights and
    # the block's device tensors out of those frames on a multi-layer sweep.
    results, failures = _measure_block(mesh_device, device_params, block, i, request)
    check_budgets(results)
    assert not failures, failures


def _measure_block(mesh, device_params, block, i, request):
    root = Path(os.environ["M5_CHECKPOINT"])
    inputs = Path(os.environ["M5_BLOCK_INPUTS"])
    if block == "moe":
        starts = moe_fixture_starts(int(os.getenv("M5_MOE_START", "0")), int(os.getenv("M5_MOE_CHUNKS", "1")))
    else:
        starts = (0,)
    values, source = load_inputs(inputs, root, i, starts[0])
    ref = NemoChonkReference({"paths.hf": str(root), "reference.weight_dtype": "bfloat16"}, layers=[i])
    stage = FlashStage.build(ref.cfg, i // 26, forward_chunks=1, users=16)

    def put(x):
        return put_block_input(mesh, x)

    groups = [(inputs, starts, None)]
    try:
        if block == "moe" and os.getenv("M5_MOE_EXTRA_REPLAYS"):
            groups = moe_replay_groups(
                inputs, starts, os.environ["M5_GOLDEN"], json.loads(os.environ["M5_MOE_EXTRA_REPLAYS"])
            )
        layer = FlashLayer(mesh, ref.cfg, stage, i, ref.w[i])
        if block == "dsa":
            request.addfinalizer(layer.attention.release_sparse_mla_overlap_manager)
        cases = []
        if block == "moe":
            # An isolated MoE uses just this chunk's activations. It needs no live user state.
            folder = layer.feed_forward.adapter.weight_cache_path(tuple(mesh.shape))
            if folder is not None:
                layer.feed_forward.cache = claim_routed_cache(folder, ref.ckpt, mesh.arch())
        elif block == "ffn":
            x = put(values["ffn_norm"])
            cases.append((0, lambda: layer.feed_forward(x), values["mlp_out"]))
        elif block == "gdp":
            state = StageState.allocate(mesh, stage)
            x = put(values["attn_norm"])

            def run():
                return layer.attention.forward_slot(x, state, layer=layer.local, slot=1, start=0)

            cases.append((0, run, values["attn_out"]))
        else:
            state = StageState.allocate(mesh, stage)
            x = put(values["attn_norm"])

        failures = []
        results = []

        def report(start, fn, target, reset=None, *, attention=None):
            payload = device_params["fabric_router_config"].max_packet_payload_size_bytes
            r, _ = measure_block(
                mesh,
                fn,
                block,
                target,
                reset,
                start=start,
                payload_bytes=payload,
                attention=attention,
                state_hash=(lambda: gdp_state_hash(state, layer.local, start + CHUNK)) if block == "gdp" else None,
            )
            r.update(
                layer=i, block=block, start=start, tokens=CHUNK, source=source, trace_median_ms=median(r["replay_ms"])
            )
            r["fabric_payload_bytes"] = payload
            if block == "dsa":
                att = attention
                r.update(
                    kv_transfer="dispatch" if att._full_layer_dispatches(start, None) else "overlap",
                    scratch_rows=att._sparse_kv_gather_buffer.shape[2],
                )
            record_block(r, results, failures)

        if block == "moe":
            for folder, offsets, replay in groups:
                for start in offsets:
                    if start != starts[0]:
                        values, source = load_inputs(folder, root, i, start)
                    if replay is not None and replay["records"][f"{start}-L{i}"] != source:
                        raise ValueError("MoE fixture does not match the original replay inputs")
                    projected = values.get("routed_projected_v1")
                    if projected is None:
                        projected = stored_routed(ref, i, values["shortcut"], values["router"])
                    packed = values["shared_out"] + projected
                    row = measure_moe_case(
                        mesh,
                        layer.feed_forward,
                        i,
                        start,
                        source,
                        device_params["fabric_router_config"].max_packet_payload_size_bytes,
                        values["shortcut"],
                        values["ffn_norm"],
                        values["router"],
                        values["shared_out"] + values["routed_out"],
                        packed,
                    )
                    record_block(row, results, failures)
        for start, fn, target in cases:
            report(start, fn, target)
        if block == "gdp":
            # K3.1's SP4xTP4 case starts 320 rows into an SP shard. Run with
            # nonempty recurrent and convolution state, reading and replacing
            # the same slot each time. Reseed before the exact comparison.
            pos = 1600
            perm = rotate_chunk_tokens(list(range(CHUNK)), pos, 4)
            rotated = put(values["attn_norm"][perm])

            def advance():
                return layer.attention.forward_slot(rotated, state, layer=layer.local, slot=1, start=pos)

            def seed():
                ttnn.deallocate(layer.attention.forward_slot(x, state, layer=layer.local, slot=1, start=0, length=pos))

            report(pos, advance, None, reset=seed)
        if block == "dsa":
            attention = layer.attention
            for start, data in _dsa_steps(mesh, attention, state.dsa, x):

                def step(data=data, start=start):
                    return attention(data, state.dsa, slot=1, start=start, end=start + CHUNK)

                report(start, step, values["attn_out"] if start == 0 else None, attention=attention)
        return results, failures
    finally:
        release_blocks(mesh)
        ref.ckpt.close()
