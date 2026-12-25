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
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.routed_layout import CHECKPOINT_CONVERSIONS, PAIR_BLOCKS
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.stage_profile import isolated_profile
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import stage_mesh
from models.demos.nemochonk_flash_422b_a24b_preview.tests.moe_reference import stored_routed
from models.demos.nemochonk_flash_422b_a24b_preview.tests.perf.block_limits import (
    LAST_FULL_START,
    block_accuracy,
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
from models.demos.nemochonk_flash_422b_a24b_preview.tests.perf.measure_moe import moe_payload_sizes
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


@stage_mesh(
    trace_region_size=128 << 20,
    payloads=moe_payload_sizes() if os.getenv("M5_SWEEP_PAYLOADS") == "1" else None,
)
@pytest.mark.parametrize("block,i", _cases())
@pytest.mark.timeout(1800)
def test_block_perf(mesh_device, device_params, block, i, request, monkeypatch):
    require_high_power("Flash F1 block perf")
    require_realtime_profiler("Flash F1 block perf")
    # Pytest retains failed frames until teardown. Keep layer weights and
    # the block's device tensors out of those frames on a multi-layer sweep.
    results, failures = _measure_block(mesh_device, device_params, block, i, request, monkeypatch)
    check_budgets(results)
    assert not failures, failures


def _measure_block(mesh, device_params, block, i, request, monkeypatch):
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

    routed_digest = None
    converted, calibration, correction = None, None, None
    conversion = os.getenv("M5_MOE_CONVERSION", "plain") if block == "moe" else "plain"
    residual_count = 0
    groups = [(inputs, starts, None)]
    try:
        if conversion not in ("plain", *CHECKPOINT_CONVERSIONS):
            raise ValueError(f"Unknown MoE conversion {conversion!r}")
        if conversion != "plain" and (os.getenv("M5_MOE_CALIBRATION") or "M5_MOE_UP_RESIDUAL" in os.environ):
            raise ValueError("Checkpoint-only conversion cannot use calibration or per-layer W1 overrides")
        if conversion in ("half-w1", *PAIR_BLOCKS) and os.getenv("PREFILL_TTNN_CACHE"):
            raise ValueError(f"The {conversion} comparison requires uncached host weights")
        if block == "moe" and "M5_MOE_UP_RESIDUAL" in os.environ:
            from models.demos.nemochonk_flash_422b_a24b_preview.tests.fitted_moe import up_residual_count

            residual_count = up_residual_count(
                i,
                os.environ["M5_MOE_UP_RESIDUAL"],
                fitted=bool(os.getenv("M5_MOE_CALIBRATION")),
                cached=bool(os.getenv("PREFILL_TTNN_CACHE")),
            )
        placement = os.getenv("M5_GDP_PLACEMENT") if block == "gdp" else None
        if block == "moe" and (
            conversion != "plain" or os.getenv("M5_MOE_CALIBRATION") or os.getenv("M5_MOE_EXTRA_REPLAYS")
        ):
            extra = json.loads(os.getenv("M5_MOE_EXTRA_REPLAYS", "[]"))
            groups = moe_replay_groups(inputs, starts, os.environ["M5_GOLDEN"], extra)
        if conversion != "plain":
            from models.demos.nemochonk_flash_422b_a24b_preview.scripts.routed_conversion import checkpoint_experts

            converted, correction = checkpoint_experts(ref.w[i], conversion)
            if correction is not None:
                residual_count = correction.per_chip
        elif block == "moe" and os.getenv("M5_MOE_CALIBRATION"):
            from models.demos.nemochonk_flash_422b_a24b_preview.scripts.routed_calibration import load_calibrated

            converted, calibration = load_calibrated(
                ref, i, Path(os.environ["M5_MOE_CALIBRATION"]), *(manifest for _, _, manifest in groups)
            )
        if converted is not None:
            from models.demos.nemochonk_flash_422b_a24b_preview.tests.moe_reference import verify_packing

            verify_packing(converted)
            ref.w[i]["experts"] = converted
            if residual_count and correction is None:
                from models.demos.nemochonk_flash_422b_a24b_preview.scripts.routed_correction import UpResiduals

                correction = UpResiduals(converted, residual_count)
        # The normal benchmark measures the deployed path once. Only the
        # explicit comparison refills history and times both projections.
        compare_qkv = block == "dsa" and os.getenv("M5_DSA_GATHER_QKV") == "1"
        layer = FlashLayer(
            mesh,
            ref.cfg,
            stage,
            i,
            ref.w[i],
            gdp_placement=placement,
            gdp_direct_prep=os.getenv("M5_GDP_DIRECT_PREP", "1") == "1",
            gdp_compact_state=os.getenv("M5_GDP_COMPACT_STATE", "1") == "1",
            gather_qkv=compare_qkv,
            pin_two_experts=os.getenv("M5_MOE_PIN_TWO", "1") == "1",
            balance_experts=os.getenv("M5_MOE_BALANCE") == "1",
            up_residuals=correction,
        )
        if correction is not None:
            assert len(correction.delta) == 16 * residual_count
        if converted is not None:
            from models.demos.nemochonk_flash_422b_a24b_preview.scripts.stored_replay import conversion_digest

            if layer.feed_forward.options.routed_bf8:
                raise ValueError("Converted experts require the BFP4_B packing path")
            # Include all W1, W2 and delta values after owner selection, outside the measured interval.
            routed_digest = conversion_digest(converted, correction)
        if block == "dsa":
            request.addfinalizer(layer.attention.release_sparse_mla_overlap_manager)
            if os.getenv("M5_FULL_KV_PACKETS") == "1":
                layer.attention._dispatch_vk_only = False
        cases = []
        if block == "moe":
            # An isolated MoE uses just this chunk's activations. It needs no live user state.
            if os.getenv("M5_HEAD_GATHER") == "1":
                monkeypatch.setattr(layer.feed_forward._block(CHUNK, 1), "gather_shared_input", True)
            folder = layer.feed_forward.adapter.weight_cache_path(tuple(mesh.shape))
            if folder is not None:
                if converted is not None:
                    recipe = "projected-v1" if conversion == "projected" else "calibrated-v2"
                    folder = Path(folder) / f"{recipe}-{routed_digest}"
                layer.feed_forward.cache = claim_routed_cache(folder, ref.ckpt, mesh.arch())
        elif block == "ffn":
            x = put(values["ffn_norm"])
            cases.append((0, lambda: layer.feed_forward(x), values["mlp_out"]))
        elif block == "gdp":
            if "M5_PARALLEL_GDP_SCAN" in os.environ:
                layer.attention.scan.parallel_summary_paths = os.environ["M5_PARALLEL_GDP_SCAN"] == "1"
            layer.attention.scan.share_summary_state = os.getenv("M5_GDP_SHARE_SCAN_STATE") == "1"
            state = StageState.allocate(mesh, stage)
            x = put(values["attn_norm"])

            def run():
                return layer.attention.forward_slot(x, state, layer=layer.local, slot=1, start=0)

            cases.append((0, run, values["attn_out"]))
        else:
            state = StageState.allocate(mesh, stage)
            x = put(values["attn_norm"])

        controls = {}
        failures = []
        results = []

        def report(start, fn, target, reset=None, *, attention=None):
            payload = device_params["fabric_router_config"].max_packet_payload_size_bytes
            r, actual = measure_block(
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
            if block == "gdp":
                from models.demos.deepseek_v3_d_p.tt.kda.config import preparation_bytes

                scan = layer.attention.scan
                relay, geo = scan._affine_relay, scan._geometry
                shape = geo.batch_heads, geo.num_chunks, geo.key_dim, geo.value_dim
                mask = 0x7F if scan._preparation_memory.buffer_type == ttnn.BufferType.L1 else scan.preparation_l1_mask
                prepared = preparation_bytes(*shape)
                on_chip = preparation_bytes(*shape, output_mask=mask)
                r.update(
                    gdp_placement=layer.attention.placement,
                    gdp_direct_prep=scan.compact_gdp,
                    relay_state_width=64 if layer.attention.compact_state else 128,
                    heads_per_relay_core=relay.heads_per_relay_core,
                    parallel_summary_paths=scan.parallel_summary_paths,
                    share_summary_state=scan.share_summary_state,
                    summary_workers=geo.batch_heads * (geo.value_dim // 32) * (2 if scan.parallel_summary_paths else 1),
                    rows_per_rank=geo.local_rows,
                    chunks_per_head=geo.num_chunks,
                    correction_cores_per_head=relay.cores_per_head,
                    prepare_bytes=prepared,
                    prepare_in_dram=prepared > on_chip,
                    prepare_l1_mask=mask,
                    prepare_l1_bytes=on_chip,
                    prepare_dram_bytes=prepared - on_chip,
                    terms_bytes=geo.batch_heads * 2 * geo.local_rows * geo.value_dim * 4,
                    terms_in_dram=relay.terms_memory_config.buffer_type == ttnn.BufferType.DRAM,
                )
            if block == "dsa":
                att = attention
                r.update(
                    gather_qkv=att.gathered_qkv is not None,
                    kv_transfer="dispatch" if att._full_layer_dispatches(start, None) else "overlap",
                    scratch_rows=att._sparse_kv_gather_buffer.shape[2],
                )
            records = r.pop("records", None)
            if records is not None:
                index = r["device_us"].index(median(r["device_us"]))
                r.update(
                    isolated_profile(
                        block, records[index], r["device_us"], gdp_direct_prep=r.get("gdp_direct_prep", False)
                    )
                )
                if directory := os.environ.get("M5_PROFILE_DIR"):
                    folder = Path(directory)
                    folder.mkdir(parents=True, exist_ok=True)
                    side = "_scatter" if attention is not None and attention is not layer.attention else ""
                    (folder / f"{block}{i}_{start}{side}.json").write_text(json.dumps(records[index]))
            if attention is not None:
                if attention is not layer.attention:
                    controls[start] = r, actual
                    return
                if compare_qkv:
                    base, reference = controls.pop(start)
                    assert base["topk_sha256"] == r["topk_sha256"]
                    parity = block_accuracy(actual, reference)
                    r.update(scatter_control=base, scatter_pcc=parity["pcc"], scatter_nrmse=parity["nrmse"])
                    if not (r["scatter_pcc"] >= 0.99 and r["scatter_nrmse"] <= 0.10):
                        failures.append((start, "QKV scatter parity", r["scatter_pcc"], r["scatter_nrmse"]))
                    if start == 0 and not (base["pcc"] >= 0.99 and base["nrmse"] <= 0.10):
                        failures.append((start, "QKV control parity", base["pcc"], base["nrmse"]))
            record_block(r, results, failures)

        if block == "moe":
            for folder, offsets, replay in groups:
                for start in offsets:
                    if start != starts[0]:
                        values, source = load_inputs(folder, root, i, start)
                    if replay is not None and replay["records"][f"{start}-L{i}"] != source:
                        raise ValueError("MoE fixture does not match the original replay inputs")
                    packed = None
                    if not layer.feed_forward.options.routed_bf8:
                        if converted is not None or "routed_bfp4" not in values:
                            values["routed_bfp4"] = stored_routed(
                                ref, i, values["shortcut"], values["router"], verified=correction or converted
                            )
                        packed = values["shared_out"] + values["routed_bfp4"]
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
                        conversion=conversion,
                        correction=correction,
                        routed_digest=routed_digest,
                        calibration=calibration,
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

            def run_dsa(attention):
                for start, data in _dsa_steps(mesh, attention, state.dsa, x):

                    def step(data=data, start=start):
                        return attention(data, state.dsa, slot=1, start=start, end=start + CHUNK)

                    report(start, step, values["attn_out"] if start == 0 else None, attention=attention)

            if compare_qkv:
                # Retain four host outputs only. The next pass refills the
                # same device slot and never shares projected history.
                baseline = FlashLayer(mesh, ref.cfg, stage, i, ref.w[i], gather_qkv=False).attention
                request.addfinalizer(baseline.release_sparse_mla_overlap_manager)
                baseline._dispatch_vk_only = layer.attention._dispatch_vk_only
                run_dsa(baseline)
            run_dsa(layer.attention)
            assert not controls
        return results, failures
    finally:
        if converted is not None:
            from models.demos.nemochonk_flash_422b_a24b_preview.scripts.stored_replay import release_conversion

            release_conversion(converted, correction)
        release_blocks(mesh)
        ref.ckpt.close()
