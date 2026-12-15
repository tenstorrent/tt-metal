# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check two-bank dispatch against a dense gather and time each step at 1M tokens.

Only the top-k comes from GLM-5.3 (L14 median, L62 max). Both paths use the same
synthetic cache and queries. The dense path gathers the entire slot and runs
sparse_sdpa on the original joint list.

Full-grid attention must match bit for bit. Overlapping attention with a pre-send
changes the core count and reduction order, so that case uses the pre-send tolerance.
"""

import gc

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.deepseek_v3_d_p.tests.glm54.accuracy import BARS, check  # noqa: E402
from models.demos.deepseek_v3_d_p.tests.glm54.two_bank_sparse_sdpa_perf_case import (
    LOOP_LAYERS,
    _mesh_params,
    build_two_bank_sparse_sdpa_perf_case,
)
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_equal
from models.demos.deepseek_v3_d_p.tests.measure.timing import free
from models.demos.deepseek_v3_d_p.tests.sparse_mla.kv_dispatch_test_data import GLM_1M_START


def _per_chip(t):
    return [ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)]


def _bitwise_failure(expected, actual, layer):
    """Return the first mismatching chip's diagnostic, or None if every chip matches."""
    for chip, (ref, got) in enumerate(zip(expected, actual, strict=True)):
        try:
            assert_equal(ref, got, name=f"layer {layer} chip {chip} vs dense gather", bitwise=True)
        except AssertionError as error:
            return str(error)
    return None


def _attention_outputs(stage, presend: bool):
    """Capture each layer's query and attention output before the buffers are reused."""
    recorded = {}
    for layer in LOOP_LAYERS:
        mla = stage.layers[layer]
        original = mla._finish_sparse_chunked_attn

        def wrapper(*, tt_q, _layer=layer, _original=original, **kw):
            q_copy = ttnn.clone(tt_q, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            out = _original(tt_q=tt_q, **kw)
            recorded[_layer] = [q_copy, ttnn.clone(out, memory_config=ttnn.DRAM_MEMORY_CONFIG)]
            return out

        mla._finish_sparse_chunked_attn = wrapper
    try:
        for layer in LOOP_LAYERS:
            free(stage.forward(layer, presend=presend))
        ttnn.synchronize_device(stage.mesh)
    finally:
        for layer in LOOP_LAYERS:
            del stage.layers[layer]._finish_sparse_chunked_attn
    return recorded


def _dense_reference(stage, layer, q_copy):
    """Run attention on the full cache slot with the original joint list."""
    mla = stage.layers[layer]
    slot = mla._cache_batch_idx(0, LOOP_LAYERS.index(layer))
    seq_local = mla.indexer_indices_shape()[2] * stage.tp
    kv = mla._gather_kvpe_prefix(stage.cache, slot, stage.capacity, block_cyclic_chunk_local=seq_local, metadata=None)
    joint = mla._two_bank._joint[1]
    out = mla._sparse_mla(q_copy, kv, joint, block_cyclic_chunk_local=seq_local, cache_batch_idx=None, compact=False)
    ttnn.synchronize_device(stage.mesh)
    return out


@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (sparse SDPA, KV dispatch) are Blackhole-only")
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device, device_params", _mesh_params(), indirect=True)
@pytest.mark.parametrize("presend", [False, True], ids=["inline", "presend"])
@pytest.mark.parametrize("layer", [14, 62], ids=["L14", "L62"])
def test_glm54_two_bank_dispatch_matches_dense_gather(mesh_device, device_params, layer, presend):
    stage = build_two_bank_sparse_sdpa_perf_case(
        mesh_device, GLM_1M_START, staged_topk_layer=layer, groups=(LOOP_LAYERS,)
    )
    recorded = _attention_outputs(stage, presend)
    failures = []
    refs = {}
    outputs = {}
    for loop_layer in LOOP_LAYERS:
        q_copy, got = recorded[loop_layer]
        ref = _dense_reference(stage, loop_layer, q_copy)
        refs[loop_layer] = _per_chip(ref)
        outputs[loop_layer] = _per_chip(got)
        mismatch = _bitwise_failure(refs[loop_layer], outputs[loop_layer], loop_layer)
        if not all(torch.isfinite(b).all() and b.abs().max() > 0 for b in refs[loop_layer]):
            failures.append(f"layer {loop_layer}: the dense reference is all zero or not finite")
        worst = max(
            (a.float() - b.float()).abs().max().item() / max(b.abs().max().item(), 1e-9)
            for a, b in zip(outputs[loop_layer], refs[loop_layer], strict=True)
        )
        logger.info(
            f"[two-bank dispatch] top-k L{layer} {'presend' if presend else 'inline'} loop layer {loop_layer}: "
            f"bit-equal {mismatch is None}, worst per-chip max|diff|/max|ref| {worst:.3e}"
        )
        if presend and loop_layer == LOOP_LAYERS[0]:
            cat = lambda ts: torch.cat([t.flatten() for t in ts])  # noqa: E731
            metrics, bar_failures = check(
                f"two-bank L{loop_layer} beside the pre-send",
                cat(refs[loop_layer]),
                cat(outputs[loop_layer]),
                BARS["two_bank.presend_vs_inline"],
            )
            logger.info(f"[two-bank dispatch] beside the pre-send: {metrics}")
            failures.extend(bar_failures)
        elif mismatch is not None:
            failures.append(mismatch)
        free([ref, q_copy])
    # Negative control. Swapping the two references must break equality.
    other = dict(zip(LOOP_LAYERS, reversed(LOOP_LAYERS)))
    for loop_layer in LOOP_LAYERS:
        if _bitwise_failure(refs[other[loop_layer]], outputs[loop_layer], loop_layer) is None:
            failures.append(f"layer {loop_layer}: equals layer {other[loop_layer]}'s reference (control)")
    free([recorded[L][1] for L in LOOP_LAYERS])
    stage.free()
    gc.collect()
    assert not failures, "; ".join(failures)


# Keep step names aligned with the GLM-5.3 dispatch benchmark.
DISPATCH_STEPS = (
    "plan",
    "dispatch all rows",
    "dispatch prefix",
    "dispatch rest, one program",
    "attention, full grid",
    "attention + prefix dispatch on sub-devices",
)
# Ceilings in us use the slower of two 14 kW runs (2026-12-13) plus 10%, rounded up to 0.1 us.
DISPATCH_CEILINGS_US = {
    14: dict(zip(DISPATCH_STEPS, (141.3, 274.1, 266.0, 61.8, 446.1, 547.0))),
    62: dict(zip(DISPATCH_STEPS, (148.2, 667.4, 660.7, 61.5, 566.3, 1023.6))),
}


@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (sparse SDPA, KV dispatch) are Blackhole-only")
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device, device_params", _mesh_params(), indirect=True)
@pytest.mark.parametrize("layer", [14, 62], ids=["L14", "L62"])
def test_glm54_two_bank_dispatch_perf(mesh_device, device_params, layer):
    """Time the six dispatch steps as mean host time per traced replay.

    The joint list has 128 window entries and 2,048 top-k entries. Its width
    requires k_chunk=128. Only steps with a ceiling can fail on time.
    """
    from models.demos.deepseek_v3_d_p.tests.sparse_mla.test_sparse_kv_dispatch_glm import _segmented_traced_us
    from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_dispatch import SparseKvDispatchPart as Part
    from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import require_high_power

    require_high_power("GLM-5.4 two-bank dispatch perf")
    stage = build_two_bank_sparse_sdpa_perf_case(
        mesh_device, GLM_1M_START, staged_topk_layer=layer, groups=(LOOP_LAYERS,)
    )
    first = LOOP_LAYERS[0]
    free(stage.forward(first))  # Build the joint list and record dispatches.
    ttnn.synchronize_device(mesh_device)
    mla = stage.layers[first]
    joint = mla._two_bank._joint[1]
    storage = stage.cache.storage
    plan = mla._sparse_dispatch_plan(joint, mla._pass2_prefix_rows, None)
    slot = mla._sparse_dispatch_slot_kwargs(storage, mla._cache_batch_idx(0, 0), stage.metadata)
    plan_kw = dict(
        stripe_chunk=mla._dispatch_stripe_chunk,
        max_rows=mla._sparse_kv_gather_buffer.shape[2],
        chunk_start=mla._pass2_prefix_rows,
    )

    # Prefill the compact buffer so attention can run independently.
    buffer = mla._kv_send(storage, mla._pass2_buffer(None), plan, Part.ALL, slot)
    next_slot = mla._sparse_dispatch_slot_kwargs(storage, mla._cache_batch_idx(0, 1), stage.metadata)
    rows = mla.indexer_indices_shape()[2]  # query rows per chip after the head-to-sequence reshard
    n = mesh_device.get_num_devices()
    k_dim = mla.kv_lora_rank + mla.qk_rope_head_dim
    q = ttnn.from_torch(
        torch.randn(1, mla.num_heads, n * rows, k_dim).to(torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=2),
    )
    width = plan.compact_indices.shape[-1]
    k_chunk = next(c for c in (256, 128, 64, 32) if width % c == 0)  # ttMLA._sparse_mla's pick for scaled FP8
    ttnn.synchronize_device(mesh_device)

    def attention():
        return ttnn.transformer.sparse_sdpa(
            q,
            buffer,
            plan.compact_indices,
            mla.kv_lora_rank,
            kv_format=stage.cache.format.sparse_sdpa_format,
            scale=mla.scale,
            k_chunk_size=k_chunk,
        )

    def attention_beside_prefix(controller):
        """Overlap attention on sub-device 0 with the next layer's prefix send on sub-device 1."""
        manager = mla._dispatch_prefetch_manager
        (controller.sub_device_load if controller else mesh_device.load_sub_device_manager)(manager)
        out = attention()
        mla._kv_send(storage, mla._pass2_buffer(0), plan, Part.PREFIX, next_slot)
        (controller.sub_device_clear if controller else mesh_device.clear_loaded_sub_device_manager)()
        return out

    def plan_only(controller):
        for t in ttnn.experimental.sparse_kv_plan(joint, **plan_kw):
            ttnn.deallocate(t)

    steps = {
        "plan": plan_only,
        "dispatch all rows": lambda c: mla._kv_send(storage, mla._pass2_buffer(None), plan, Part.ALL, slot),
        "dispatch prefix": lambda c: mla._kv_send(storage, mla._pass2_buffer(0), plan, Part.PREFIX, slot),
        "dispatch rest, one program": lambda c: mla._kv_send(storage, mla._pass2_buffer(0), plan, Part.REST, slot),
        "attention, full grid": lambda c: ttnn.deallocate(attention()),
        "attention + prefix dispatch on sub-devices": lambda c: ttnn.deallocate(attention_beside_prefix(c)),
    }
    assert tuple(steps) == DISPATCH_STEPS
    measured = {name: _segmented_traced_us(mesh_device, fn) for name, fn in steps.items()}
    for name, us in measured.items():
        logger.info(f"GLM-5.4 two-bank dispatch perf L{layer} {name}: {us:.1f} us")
        print(f"GLM-5.4 two-bank dispatch perf L{layer} {name}: {us:.1f} us")
    print(f"GLM-5.4 two-bank dispatch perf L{layer}: attention over {width} keys, k_chunk {k_chunk}")
    free(q)
    stage.free()
    assert all(us > 0 for us in measured.values())
    ceilings = DISPATCH_CEILINGS_US.get(layer, {})
    over = [
        f"{name}: {us:.1f} us above the ceiling {ceilings[name]:.1f} us"
        for name, us in measured.items()
        if name in ceilings and us > ceilings[name]
    ]
    assert not over, f"GLM-5.4 two-bank dispatch L{layer}: " + "; ".join(over)
