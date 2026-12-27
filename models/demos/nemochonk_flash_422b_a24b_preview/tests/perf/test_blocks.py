# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Block timing on real 2,560-token activations. Use scripts.block_inputs to prepare inputs."""

import json
import os
from itertools import chain
from pathlib import Path

import pytest

import ttnn
from models.demos.common.prefill.chunk_layout import rotate_chunk_tokens
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import flash_stage_mesh
from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import LONG_CACHE_TOKENS, WARM_CACHE_TOKENS
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import release_blocks
from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import require_high_power
from models.demos.nemochonk_flash_422b_a24b_preview.reference.config import load_config
from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import NemoChonkReference
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.block_inputs import load_inputs
from models.demos.nemochonk_flash_422b_a24b_preview.tests.dsa_data import prefix_steps
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import routed_cache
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
    moe_inputs,
    put_block_input,
    record_block,
)
from models.demos.nemochonk_flash_422b_a24b_preview.tt.kv_cache import StageState
from models.demos.nemochonk_flash_422b_a24b_preview.tt.layer import FlashLayer
from models.demos.nemochonk_flash_422b_a24b_preview.tt.moe import build_moe
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK, FlashStage
from tt_py_test_utils_common.realtime_profiler_utils import require_realtime_profiler


def _cases():
    if os.getenv("M5_SWEEP_BLOCKS") == "1":
        cfg = load_config(Path(os.environ["M5_CHECKPOINT"]))
        return [pytest.param(block, i, id=f"{block}{i}") for block, i in block_cases(cfg, int(os.environ["M5_RANK"]))]
    return [
        pytest.param("ffn", 0, id="ffn0"),
        pytest.param("gdp", 2, id="gdp2"),
        pytest.param("dsa", 3, id="dsa3"),
        pytest.param("moe", 5, id="moe5"),
        pytest.param("moe", 41, id="moe41"),
    ]


@flash_stage_mesh(trace_region_size=128 << 20)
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
    payload = device_params["fabric_router_config"].max_packet_payload_size_bytes
    ref = NemoChonkReference(root, layers=[i])
    results, failures = [], []
    try:
        if block == "moe":
            starts = moe_fixture_starts(int(os.getenv("M5_MOE_START", "0")), int(os.getenv("M5_MOE_CHUNKS", "1")))
            extra = os.getenv("M5_MOE_EXTRA_REPLAYS")
            groups = (
                moe_replay_groups(inputs, starts, os.environ["M5_GOLDEN"], json.loads(extra))
                if extra
                else [(inputs, starts, None)]
            )
            cache = routed_cache(mesh, ref.ckpt)
            moe = build_moe(mesh, i, ref.w[i], cache_path=cache)
            for start, values, source in moe_inputs(root, i, groups):
                projected = values.get("routed_projected_v1")
                if projected is None:
                    projected = stored_routed(ref, i, values["shortcut"], values["router"], cache=cache)
                row = measure_moe_case(
                    mesh, moe, i, start, source, payload, values, packed=values["shared_out"] + projected
                )
                record_block(row, results, failures)
            return results, failures

        values, source = load_inputs(inputs, root, i)
        stage = FlashStage.build(ref.cfg, i // 26, forward_chunks=1, users=16)
        layer = FlashLayer(mesh, ref.cfg, stage, i, ref.w[i], cache_path=routed_cache(mesh, ref.ckpt))

        def report(start, fn, target=None, **options):
            row, _ = measure_block(mesh, fn, block, target, start=start, payload_bytes=payload, **options)
            row.update(layer=i, source=source)
            record_block(row, results, failures)

        if block == "ffn":
            x = put_block_input(mesh, values["ffn_norm"])
            report(0, lambda: layer.feed_forward(x), values["mlp_out"])
            return results, failures

        att = layer.attention
        state = StageState.allocate(mesh, stage)
        x = put_block_input(mesh, values["attn_norm"])
        if block == "gdp":

            def step(data, start=0, length=CHUNK):
                return att.forward_slot(data, state, layer=layer.local, slot=1, start=start, length=length)

            report(0, lambda: step(x), values["attn_out"], state_hash=lambda: gdp_state_hash(state, layer.local, CHUNK))
            # K3.1's SP4xTP4 case starts 320 rows into an SP shard and carries nonempty history.
            pos = 1600
            perm = rotate_chunk_tokens(list(range(CHUNK)), pos, 4)
            rotated = put_block_input(mesh, values["attn_norm"][perm])
            report(
                pos,
                lambda: step(rotated, pos),
                reset=lambda: ttnn.deallocate(step(x, length=pos)),
                state_hash=lambda: gdp_state_hash(state, layer.local, pos + CHUNK),
            )
        else:
            assert block == "dsa"
            request.addfinalizer(att.release_sparse_mla_overlap_manager)
            starts = (WARM_CACHE_TOKENS, LONG_CACHE_TOKENS, LAST_FULL_START)
            for start, data in chain([(0, x)], prefix_steps(att, state.dsa, 1, starts)):

                def step(data=data, start=start):
                    return att(data, state.dsa, slot=1, start=start, end=start + CHUNK)

                report(start, step, values["attn_out"] if start == 0 else None, attention=att)
        return results, failures
    finally:
        release_blocks(mesh)
        ref.ckpt.close()
