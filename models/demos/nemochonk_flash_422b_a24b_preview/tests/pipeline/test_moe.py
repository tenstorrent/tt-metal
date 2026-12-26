# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Measure F1 or packed F4 MoEs through the Blaze loader on both physical 4×4 stages together."""

import hashlib
import json
import os
from pathlib import Path
from statistics import median

import pytest
import torch

import ttnn
from models.demos.common.prefill.runners import prefill_runner as runner
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import release_blocks
from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import require_high_power
from models.demos.nemochonk_flash_422b_a24b_preview.reference.config import load_config
from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import NemoChonkReference
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.block_inputs import load_inputs, serving_moe_inputs
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import check_worker_l1
from models.demos.nemochonk_flash_422b_a24b_preview.tests.perf.block_limits import check_budgets
from models.demos.nemochonk_flash_422b_a24b_preview.tests.perf.measure_block import measure_moe_case, record_block
from models.demos.nemochonk_flash_422b_a24b_preview.tt.model_config import FlashConfig
from models.demos.nemochonk_flash_422b_a24b_preview.tt.moe import FlashMoE
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK, FlashStage
from models.demos.nemochonk_flash_422b_a24b_preview.tt.weight_cache import claim_routed_cache
from tt_py_test_utils_common.realtime_profiler_utils import require_realtime_profiler


def _packed_moe(mesh, moe, layer, inputs, results, failures):
    """Measure one AAAB forward on the four F1 inputs. Score each live chunk separately."""
    from models.demos.common.prefill.chunk_layout import pack_forward_tokens
    from models.demos.common.prefill.prefill_chunk import PrefillChunk, forward_metadata_words
    from models.demos.deepseek_v3_d_p.tests.kimi_k3.test_k3_prefill_multiuser import _metadata_msg
    from models.demos.nemochonk_flash_422b_a24b_preview.tests.moe_reference import (
        expert_counts,
        owner_loads,
        packed_route_rows,
    )
    from models.demos.nemochonk_flash_422b_a24b_preview.tests.perf.block_limits import block_accuracy
    from models.demos.nemochonk_flash_422b_a24b_preview.tests.perf.measure_block import measure_block, put_block_input
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.moe import moe_forward_kwargs

    starts = [s for s, _, _ in inputs]
    assert starts == [0, CHUNK, 2 * CHUNK, 53760]
    chunks = [PrefillChunk(int(i == 3), s, s + CHUNK) for i, s in enumerate(starts)]
    order = torch.tensor(pack_forward_tokens([list(range(i * CHUNK, (i + 1) * CHUNK)) for i in range(4)], starts, 4))

    def upload(key):
        return put_block_input(mesh, torch.cat([v[key] for _, v, _ in inputs])[order], width=4)

    def digest(tensor):
        return hashlib.sha256(tensor.contiguous().numpy()).hexdigest()

    a, b = upload("shortcut"), upload("ffn_norm")
    metadata = _metadata_msg(mesh, forward_metadata_words(chunks, 4))
    kwargs = moe_forward_kwargs(chunks, metadata)
    try:
        ttnn.synchronize_device(mesh)
        ttnn.distributed_context_barrier()
        row, actual = measure_block(
            mesh, lambda: moe(a, b, **kwargs), "moe", None, start=0, payload_bytes=runner._FABRIC_PAYLOAD_SIZE, width=4
        )
    finally:
        for tensor in (a, b, metadata):
            ttnn.deallocate(tensor)

    block = moe._block(4 * CHUNK, 4)
    shards = [ttnn.to_torch(t).reshape(-1, 20) for t in ttnn.get_device_tensors(block.last_head.routing_rows)]
    routes = packed_route_rows(torch.stack(shards), block.row_blocks)
    outputs = actual[torch.argsort(order)].reshape(4, CHUNK, -1)
    lanes = []
    matched = 0
    for (start, v, source), output, words in zip(inputs, outputs, routes, strict=True):
        logical = moe.checkpoint_ids[words[:, :10]]
        matched += int((v["router"].gather(1, logical) > 0).sum())
        score = block_accuracy(output, v["shared_out"] + v["routed_out"])
        if not (score["pcc"] >= 0.99 and score["nrmse"] <= 0.10):
            failures.append((layer, start, score["pcc"], score["nrmse"]))
        lanes.append(
            dict(
                start=start,
                source=source,
                output_sha256=digest(output),
                logical_topk_sha256=digest(logical),
                router_weights_sha256=digest(words[:, 10:]),
                **score,
            )
        )
    row.update(
        layer=layer,
        block="moe",
        start=0,
        lanes=lanes,
        tokens=4 * CHUNK,
        picks=4 * CHUNK * 10,
        matched=matched,
        **owner_loads(expert_counts(routes[:, :, :10])),
        relay_requested=runner.D2D_RELAY,
        trace_median_ms=median(row["replay_ms"]),
        fabric_payload_bytes=runner._FABRIC_PAYLOAD_SIZE,
        serving_conversion="projected",
        pin_two_experts=moe.options.pin_two_experts,
        remapped_slots=moe.dims.router.remap_experts,
        down_ksplit=moe._routed_layout(block)["down_ksplit"],
        routed_weight_format="bfloat4_b",
    )
    print("Flash block " + json.dumps(row, allow_nan=False), flush=True)
    results.append(row)


def _measure_layer(mesh, stage, root, layer, groups, results, failures):
    ref = NemoChonkReference({"paths.hf": str(root), "reference.weight_dtype": "bfloat16"}, layers=[layer])
    try:
        folder = runner.ADAPTER.weight_cache_path(tuple(mesh.shape), runner.SP_AXIS)
        if folder is not None:
            folder = claim_routed_cache(folder, ref.ckpt, mesh.arch())
        moe = FlashMoE(
            mesh,
            layer,
            ref.w[layer],
            cache_path=folder,
            combine_landing=stage.combine_landing,
            pin_two_experts=stage.forward_chunks == 1,
        )
        width = stage.forward_chunks
        block = moe._block(CHUNK * width, width)
        moe._weights(block)
        assert block.dtypes.routed_weights == ttnn.bfloat4_b and moe._routed_layout(block)["down_ksplit"] == 8

        def inputs():
            for path, starts, manifest in groups:
                for start in starts:
                    v, source = load_inputs(path, root, layer, start)
                    assert source == manifest["records"][f"{start}-L{layer}"]
                    yield start, v, source

        if width == 4:
            return _packed_moe(mesh, moe, layer, list(inputs()), results, failures)
        for start, v, source in inputs():
            # Keep loading, packing and the wait for the other rank outside the timers.
            ttnn.synchronize_device(mesh)
            ttnn.distributed_context_barrier()
            row = measure_moe_case(
                mesh,
                moe,
                layer,
                start,
                source,
                runner._FABRIC_PAYLOAD_SIZE,
                v["shortcut"],
                v["ffn_norm"],
                v["router"],
                v["shared_out"] + v["routed_out"],
                packed=None,
            )
            row.update(serving_conversion="projected", relay_requested=runner.D2D_RELAY)
            misses = []
            record_block(row, results, misses)
            failures.extend((layer, *miss) for miss in misses)
    finally:
        ref.ckpt.close()


# A cold run converts and uploads 18 complete expert layers per rank.
@pytest.mark.timeout(7200)
@torch.inference_mode()
def test_serving_moe(monkeypatch):
    assert runner.ADAPTER.name == "mistral_5_flash"
    assert runner.NUM_USERS == 16 and runner.FORWARD_CHUNKS in (1, 4)
    assert runner._FABRIC_PAYLOAD_SIZE == FlashConfig.FABRIC_PAYLOAD_SIZE
    assert runner.D2D_RELAY
    assert os.getenv("MOE_PERF_BARRIER", "1") == "1"
    root = Path(os.environ["M5_CHECKPOINT"])
    cfg = load_config(root)
    stages, groups = serving_moe_inputs(cfg, root, os.environ)
    if not ttnn.distributed_context_is_initialized():
        ttnn.init_distributed_context()
    assert int(ttnn.distributed_context_get_size()) == 2
    rank = int(ttnn.distributed_context_get_rank())
    layers = stages[rank]
    print(f"Flash MoE rank={rank} testing {len(layers)}/18 layers {layers}", flush=True)
    stage = FlashStage.build(cfg, rank, forward_chunks=runner.FORWARD_CHUNKS, users=16)
    monkeypatch.setattr(runner, "_TRACE_REGION_SIZE", 256 << 20)
    results, failures = [], []
    with runner._runner_mesh(rank, 2) as mesh:
        check_worker_l1(mesh)
        require_high_power("Flash serving MoE")
        require_realtime_profiler("Flash serving MoE")
        try:
            for layer in layers:
                _measure_layer(mesh, stage, root, layer, groups, results, failures)
            ttnn.distributed_context_barrier()
        finally:
            release_blocks(mesh)
    assert len(results) * stage.forward_chunks == len(layers) * 4
    if failures:
        print(f"Flash MoE rank={rank} original checkpoint misses {failures}", flush=True)
    if stage.forward_chunks == 1:
        check_budgets(results)
    assert not failures, failures
