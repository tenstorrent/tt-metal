# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check resident expert corrections, 16 full-depth slots and shared F1/F4 storage."""

import hashlib
import json
import os
from contextlib import nullcontext
from pathlib import Path

import pytest
import torch

import ttnn
from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import release_blocks
from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import NemoChonkReference
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.block_inputs import load_inputs
from models.demos.nemochonk_flash_422b_a24b_preview.tests.fitted_moe import (
    RESIDENT_UP_RESIDUALS,
    converted_moe,
    resident_conversion,
)
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import stage_mesh
from models.demos.nemochonk_flash_422b_a24b_preview.tests.moe_reference import stored_routed
from models.demos.nemochonk_flash_422b_a24b_preview.tests.perf.block_limits import block_accuracy, moe_replay_groups
from models.demos.nemochonk_flash_422b_a24b_preview.tt.adapter import FlashAdapter
from models.demos.nemochonk_flash_422b_a24b_preview.tt.decoder import FlashDecoderStage
from models.demos.nemochonk_flash_422b_a24b_preview.tt.kv_cache import StageState
from models.demos.nemochonk_flash_422b_a24b_preview.tt.moe import moe_forward_kwargs
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK
from models.demos.nemochonk_flash_422b_a24b_preview.tt.weight_cache import claim_routed_cache


def _memory(mesh, label):
    ttnn.synchronize_device(mesh)
    allocated = []
    for name in ("DRAM", "L1_SMALL"):
        view = ttnn.get_memory_view(mesh, getattr(ttnn.BufferType, name))
        allocated.append(view.total_bytes_allocated_per_bank)
        print(
            f"Flash mixed {label} {name} banks={view.num_banks} allocated={view.total_bytes_allocated_per_bank} "
            f"free={view.total_bytes_free_per_bank} contiguous={view.largest_contiguous_bytes_free_per_bank}",
            flush=True,
        )
    return tuple(allocated)


def _references(ref, i, groups, correction):
    records = {}
    for folder, starts, manifest in groups:
        for start in starts:
            values, source = load_inputs(folder, Path(os.environ["M5_CHECKPOINT"]), i, start)
            assert source == manifest["records"][f"{start}-L{i}"]
            packed = values.get("routed_bfp4")
            if correction is not None or packed is None:
                packed = stored_routed(ref, i, values["shortcut"], values["router"], verified=correction)
            records[start] = dict(
                source=source,
                router=values["router"],
                shortcut=values["shortcut"],
                shared=values["ffn_norm"],
                packed=values["shared_out"] + packed,
                raw=values["shared_out"] + values["routed_out"],
            )
    return records


def _materialize(model, ref, groups, conversion, measure=None):
    shared = {}
    checks = {}
    for layer in model.layers:
        if layer.ffn != "moe":
            continue
        i = layer.layer
        count = RESIDENT_UP_RESIDUALS.get(i, 0)
        trial = nullcontext()
        if conversion:
            trial = converted_moe(layer, ref, None, (), 0, conversion=conversion)
            count = 32
        elif count:
            trial = converted_moe(layer, ref, Path(os.environ["M5_MOE_CALIBRATION"]), [m for _, _, m in groups], count)
        with trial as correction:
            moe = layer.feed_forward
            for width in (1, 4):
                block = moe._block(width * CHUNK, width)
                assert shared.setdefault((bool(count), width), block) is block
                weights = moe._weights(block)
                if count:
                    assert weights.up_layout.up_residual_experts == count
                    if conversion:
                        assert weights.up_layout.up_residual_k_blocks == correction.k_blocks
                        layout = moe._routed_layout(block)
                        assert layout["down_residual_k_blocks"] == getattr(correction, "down_k_blocks", 0)
                        if layout["down_residual_k_blocks"]:
                            correction.check_traffic(layout)
                if width == 1:
                    first = weights
                else:
                    assert weights.down is first.down and weights.gate_up is first.gate_up
            assert len(moe._routed_w) == 1
            if count or i in (27, 49):
                records = _references(ref, i, groups, correction)
                if measure is not None:
                    measure(i, moe, records, correction)
                for values in records.values():
                    del values["router"]
                checks[i] = (moe, records)
        _memory(model.mesh, f"L{i}")
    if conversion:
        assert len(shared) == 2 and len(checks) == 18
    else:
        assert len(shared) == 4 and set(checks) == set(RESIDENT_UP_RESIDUALS) | {27, 49}
    return checks


def _run(mesh, moe, inputs):
    # Each SP chip holds one 640-row piece of each chunk, in forward order.
    width = len(inputs)

    def put(key):
        x = torch.stack([record[key] for record in inputs])
        x = x.reshape(width, 4, CHUNK // 4, 5632).transpose(0, 1)
        return ttnn.from_torch(
            x.reshape(1, 1, width * CHUNK, 5632).bfloat16(),
            device=mesh,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(4, 4), dims=(2, 3)),
        )

    chunks = [PrefillChunk(15 - i, 0, CHUNK) for i in range(width)]
    a, b = put("shortcut"), put("shared")
    out = moe(a, b, **moe_forward_kwargs(chunks))
    composer = ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(4, 4), dims=(2, 3))
    actual = ttnn.to_torch(out, mesh_composer=composer)
    for t in (out, a, b):
        ttnn.deallocate(t)
    return actual.reshape(4, width, CHUNK // 4, 5632).transpose(0, 1).reshape(width, CHUNK, 5632).float()


def _check(mesh, checks, measured=()):
    # The full-residency F1 run must reproduce the timed output bit for bit.
    seen = {(r["layer"], 1, r["start"]): r["output_sha256"] for r in measured}
    if measured:
        assert len(measured) == len(seen) == 4 * len(checks)
    failures = []
    for turn in range(2):
        for width in (1, 4):
            for i, (moe, records) in checks.items():
                for start in range(0, len(records), width):
                    offsets = list(records)[start : start + width]
                    actual = _run(mesh, moe, [records[s] for s in offsets])
                    for s, y in zip(offsets, actual, strict=True):
                        key = (i, width, s)
                        digest = hashlib.sha256(y.contiguous().numpy()).hexdigest()
                        assert seen.setdefault(key, digest) == digest, key
                        if turn:
                            continue
                        count = moe.options.up_residual_experts
                        scores = block_accuracy(y, records[s]["raw"], records[s]["packed"])
                        row = dict(
                            layer=i,
                            width=width,
                            start=s,
                            count=count,
                            k_blocks=moe.options.up_residual_k_blocks,
                            output_sha256=digest,
                            accuracy_precision=scores["accuracy_precision"],
                            conversion_nrmse=scores["conversion_nrmse"],
                        )
                        for source, prefix in (("packed", "packed_"), ("raw", "")):
                            m = row[source] = {name: scores[prefix + name] for name in ("pcc", "nrmse")}
                            # Plain layers are controls for executing the stored BFP4_B matrices.
                            if (source == "packed" or count) and not (m["pcc"] >= 0.99 and m["nrmse"] <= 0.10):
                                failures.append((key, source, m))
                        print("Flash resident " + json.dumps(row), flush=True)
            memory = _memory(mesh, f"pass_{turn}_F{width}")
        if turn == 0:
            warm = memory
        else:
            assert warm == memory, (warm, memory)
    assert len(seen) == len(checks) * 2 * 4
    # The stage replay is an independent measurement. Preserve every numerical
    # failure for the final gate. Identity and allocation errors still stop early.
    return failures


@stage_mesh(trace_region_size=256 << 20)
@pytest.mark.timeout(25200 if os.getenv("M5_RESIDENT_TIMING") == "1" else 18000)
@torch.inference_mode()
def test_resident_corrected_moe(mesh_device, device_params):
    """Use a uniform checkpoint conversion on either stage or the calibrated lower-stage control."""
    rank = int(os.environ["M5_RANK"])
    folder = FlashAdapter().weight_cache_path(tuple(mesh_device.shape))
    conversion = resident_conversion(
        rank,
        os.environ.get("M5_MOE_CONVERSION"),
        calibrated=bool(os.environ.get("M5_MOE_CALIBRATION")),
        cached=folder is not None,
        selection=os.environ.get("M5_MOE_UP_RESIDUAL"),
    )
    timing = os.getenv("M5_RESIDENT_TIMING") == "1"
    if timing:
        from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import require_high_power
        from tt_py_test_utils_common.realtime_profiler_utils import require_realtime_profiler

        if not conversion or os.getenv("MOE_PERF_BARRIER", "1") != "1":
            raise ValueError("Resident timing requires a uniform conversion and synchronized program profiles")
        require_high_power("Flash resident F1 MoE")
        require_realtime_profiler("Flash resident F1 MoE")
    groups = moe_replay_groups(
        Path(os.environ["M5_BLOCK_INPUTS"]),
        (0, CHUNK, 2 * CHUNK),
        os.environ["M5_GOLDEN"],
        json.loads(os.environ["M5_MOE_EXTRA_REPLAYS"]),
    )
    assert sum(len(starts) for _, starts, _ in groups) == 4
    prompt = None
    directory = os.getenv("M5_RESIDENT_BOUNDARY_DIR")
    if directory and os.getenv("M5_RESIDENT_CHAIN") != "1":
        raise ValueError("Capturing a stage boundary requires M5_RESIDENT_CHAIN=1")
    if os.getenv("M5_RESIDENT_CHAIN") == "1":
        from models.demos.nemochonk_flash_422b_a24b_preview.scripts.stored_replay import prompt_tokens

        if not conversion:
            raise ValueError("A resident stage replay requires a uniform checkpoint conversion")
        root = Path(os.environ["M5_GOLDEN"])
        prompt, size = prompt_tokens(root)
        if size != CHUNK or len(prompt) != 3 * CHUNK:
            raise ValueError("Expected the three consecutive F1 chunks used in the short block comparison")
    mesh = mesh_device
    ref = NemoChonkReference(
        {"paths.hf": os.environ["M5_CHECKPOINT"], "reference.weight_dtype": "bfloat16"},
        layers=range(rank * 26, (rank + 1) * 26),
    )
    if prompt is not None:
        from models.demos.nemochonk_flash_422b_a24b_preview.tests.layers.resident_replay import (
            check_resident_case,
            stage_replays,
        )

        replays = stage_replays(
            root,
            prompt,
            ref.cfg,
            rank=rank,
            conversion=conversion,
            directory=directory,
            held_out=os.getenv("M5_HELD_OUT_REPLAY"),
        )
    model = None
    try:
        model = FlashDecoderStage(mesh, ref, rank, users=16, forward_chunks=4)
        if folder is not None:
            model.set_routed_cache(claim_routed_cache(folder, ref.ckpt, mesh.arch()))
        state = StageState.allocate(mesh, model.stage)
        assert model.stage.layout.slots == 16 and model.stage.layout.padded_extent >= 1 << 20
        _memory(mesh, "before_experts")
        measured, failures = [], []

        def measure(i, moe, records, correction):
            from models.demos.nemochonk_flash_422b_a24b_preview.scripts.stored_replay import conversion_digest
            from models.demos.nemochonk_flash_422b_a24b_preview.tests.perf.measure_block import (
                measure_moe_case,
                record_block,
            )

            digest = conversion_digest(correction.fitted, correction)
            for start, values in records.items():
                row = measure_moe_case(
                    mesh,
                    moe,
                    i,
                    start,
                    values["source"],
                    device_params["fabric_router_config"].max_packet_payload_size_bytes,
                    values["shortcut"],
                    values["shared"],
                    values["router"],
                    values["raw"],
                    values["packed"],
                    conversion=conversion,
                    correction=correction,
                    routed_digest=digest,
                )
                row["timed_during_stage_load"] = True
                record_block(row, measured, failures)

        checks = _materialize(model, ref, groups, conversion, measure if timing else None)
        failures.extend(_check(mesh, checks, measured))
        if prompt is not None:
            from models.demos.nemochonk_flash_422b_a24b_preview.tests.layers.test_resident import isolate

            isolated = isolate(mesh, model, state, ref.cfg, prepare_packed=False)
            print(f"Flash stage isolation rank={rank} layers={len(model.layers)} failures={len(isolated)}", flush=True)
            failures.extend(isolated)
            for case, handoff in replays:
                print(
                    f"Flash stage replay rank={rank} tokens={len(case.tokens)} conversion={conversion} handoff={handoff is not None}",
                    flush=True,
                )
                chain_failures = check_resident_case(mesh, model, ref, state, case, handoff=handoff)
                _memory(mesh, "after_stage_replay")
                print(f"Flash stage replay rank={rank} failures={len(chain_failures)}", flush=True)
                failures.extend(chain_failures)
        if failures:
            # A separate timing failure should not hide any failed accuracy checks.
            print(f"Flash resident accuracy failures rank={rank} {failures}", flush=True)
        if timing:
            from models.demos.nemochonk_flash_422b_a24b_preview.tests.perf.block_limits import check_budgets

            check_budgets(measured)
        assert not failures, failures
        del state
    finally:
        if model is not None:
            model.release_sub_device_managers()
        release_blocks(mesh)
        ref.ckpt.close()
