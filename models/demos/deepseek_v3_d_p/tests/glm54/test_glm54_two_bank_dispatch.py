# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check two-bank dispatch against a dense gather and time each step at 1M tokens.

Only the top-k comes from GLM-5.3 (L14 median, L62 max). Both paths use the same
synthetic cache and queries. The dense path gathers the entire slot and runs
sparse_sdpa on the original joint list.

Full-grid attention must match bit for bit. Overlapping attention with a pre-send
changes the core count and reduction order, so that case uses the pre-send tolerance.
"""

from unittest.mock import patch

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.deepseek_v3_d_p.tests.glm54.accuracy import BARS, check  # noqa: E402
from models.demos.deepseek_v3_d_p.tests.glm54.two_bank_sparse_sdpa_perf_case import LOOP_LAYERS, two_bank_mesh_params
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_equal
from models.demos.deepseek_v3_d_p.tests.measure.timing import free
from models.demos.deepseek_v3_d_p.tests.measure.trace import segmented_traced_us
from models.demos.deepseek_v3_d_p.tests.sparse_mla.kv_dispatch_test_data import GLM_1M_START
from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_dispatch import SparseKvDispatchPart as Part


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


def _overwrite_receiver_prefix(case, compact):
    """Replace only the receiver's bank-A rows, leaving the window in the compact buffer intact."""
    sender = case.mla_by_layer[LOOP_LAYERS[0]]
    plan = sender._pass2_plan(sender._two_bank._joint[1])
    storage = case.cache.storage
    slot = sender._sparse_dispatch_slot_kwargs(storage, sender._cache_batch_idx(0, 0), case.metadata)
    sender._kv_send(storage, compact, plan, Part.PREFIX, slot)


def _attention_outputs(case, presend: bool):
    """Capture each layer's query and attention output before the buffers are reused."""
    recorded = {}
    wrong_prefix = None
    for layer in LOOP_LAYERS:
        mla = case.mla_by_layer[layer]
        original = mla._finish_sparse_chunked_attn

        def wrapper(*, tt_q, _layer=layer, _original=original, **kw):
            nonlocal wrong_prefix
            q_copy = ttnn.clone(tt_q, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            out = _original(tt_q=tt_q, **kw)
            recorded[_layer] = [q_copy, ttnn.clone(out, memory_config=ttnn.DRAM_MEMORY_CONFIG)]
            if presend and _layer == LOOP_LAYERS[1]:
                _overwrite_receiver_prefix(case, kw["kvpe_dev"].storage)
                wrong_prefix = _original(tt_q=ttnn.clone(q_copy, memory_config=ttnn.DRAM_MEMORY_CONFIG), **kw)
            return out

        with patch.object(mla, "_finish_sparse_chunked_attn", wrapper), patch.object(
            mla, "_kv_send", wraps=mla._kv_send
        ) as send:
            free(case.forward(layer, presend=presend))
            expected = (
                [Part.ALL] if not presend else ([Part.ALL, Part.PREFIX] if layer == LOOP_LAYERS[0] else [Part.REST])
            )
            assert [call.args[3] for call in send.call_args_list] == expected
            case.snapshot_active_kv(layer)
    ttnn.synchronize_device(case.mesh)
    return recorded, wrong_prefix


def _dense_reference(case, layer, q_copy):
    """Run attention on the full cache slot with the original joint list."""
    mla = case.mla_by_layer[layer]
    # Pass 2 reserves only the compact dispatch rows. The reference gathers the entire slot.
    capacity = mla._pass2_dispatch_geometry["max_rows"]
    spec = dict(mla._sparse_kv_gather_spec, seq_len=capacity)
    mla.tt_ccl.reserve_mla_sparse_kv_gather_rows(**spec, rows=capacity)
    slot = mla._cache_batch_idx(0, LOOP_LAYERS.index(layer))
    seq_local = mla.indexer_indices_shape()[2] * case.tp
    with patch.object(mla, "_sparse_kv_gather_spec", spec):
        kv = mla._gather_kvpe_prefix(case.dense, slot, capacity, block_cyclic_chunk_local=seq_local, metadata=None)
    joint = mla._two_bank._joint[1]
    out = mla._sparse_mla(q_copy, kv, joint, block_cyclic_chunk_local=seq_local, cache_batch_idx=None, compact=False)
    ttnn.synchronize_device(case.mesh)
    return out


@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (sparse SDPA, KV dispatch) are Blackhole-only")
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device, device_params", two_bank_mesh_params(), indirect=True)
@pytest.mark.parametrize("presend", [False, True], ids=["inline", "presend"])
@pytest.mark.parametrize("layer", [14, 62], ids=["L14", "L62"])
def test_glm54_two_bank_dispatch_matches_dense_gather(make_two_bank_case, mesh_device, device_params, layer, presend):
    case = make_two_bank_case(GLM_1M_START, staged_topk_layer=layer, groups=(LOOP_LAYERS,), distinct_bank_a=True)
    recorded, wrong_prefix = _attention_outputs(case, presend)
    failures = []
    refs = {}
    outputs = {}
    for loop_layer in LOOP_LAYERS:
        q_copy, got = recorded[loop_layer]
        ref = _dense_reference(case, loop_layer, q_copy)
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
    if presend:
        receiver = LOOP_LAYERS[1]
        control = _per_chip(wrong_prefix)
        if not all(torch.isfinite(t).all() for t in control):
            failures.append("wrong-prefix control produced non-finite values")
        elif _bitwise_failure(refs[receiver], control, receiver) is None:
            failures.append("receiver still matches dense gather with the sender's prefix")
        free(wrong_prefix)
    else:
        for current, other in zip(LOOP_LAYERS, reversed(LOOP_LAYERS)):
            if _bitwise_failure(refs[other], outputs[current], current) is None:
                failures.append(f"layer {current}: equals layer {other}'s reference (control)")
    free([recorded[L][1] for L in LOOP_LAYERS])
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
# Ceilings use the faster time per step from two local 14 kW Galaxy runs plus 10%, rounded up to 0.1 us.
DISPATCH_CEILINGS_US = {
    14: dict(zip(DISPATCH_STEPS, (141.1, 274.8, 267.3, 61.0, 442.2, 546.9))),
    62: dict(zip(DISPATCH_STEPS, (147.4, 669.4, 660.7, 60.7, 564.0, 1020.5))),
}


@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (sparse SDPA, KV dispatch) are Blackhole-only")
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device, device_params", two_bank_mesh_params(), indirect=True)
@pytest.mark.parametrize("layer", [14, 62], ids=["L14", "L62"])
def test_glm54_two_bank_dispatch_perf(make_two_bank_case, mesh_device, device_params, layer):
    """Time the six dispatch steps as mean host time per traced replay.

    The joint list has 128 window entries and 2,048 top-k entries. Its width
    requires k_chunk=128. Only steps with a ceiling can fail on time.
    """
    from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import require_high_power

    require_high_power("GLM-5.4 two-bank dispatch perf")
    case = make_two_bank_case(GLM_1M_START, staged_topk_layer=layer, groups=(LOOP_LAYERS,))
    first = LOOP_LAYERS[0]
    free(case.forward(first))  # Build the joint list and record dispatches.
    ttnn.synchronize_device(mesh_device)
    mla = case.mla_by_layer[first]
    joint = mla._two_bank._joint[1]
    storage = case.cache.storage
    plan = mla._pass2_plan(joint)
    slot = mla._sparse_dispatch_slot_kwargs(storage, mla._cache_batch_idx(0, 0), case.metadata)
    plan_kw = dict(
        stripe_chunk=plan.stripe_chunk,
        max_rows=plan.max_rows,
        chunk_start=mla.max_seq_len,
    )

    # Prefill the compact buffer so attention can run independently.
    buffer = mla._kv_send(storage, mla._pass2_buffer(None), plan, Part.ALL, slot)
    next_slot = mla._sparse_dispatch_slot_kwargs(storage, mla._cache_batch_idx(0, 1), case.metadata)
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
            kv_format=case.cache.format.sparse_sdpa_format,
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
    measured = {name: segmented_traced_us(mesh_device, fn) for name, fn in steps.items()}
    for name, us in measured.items():
        logger.info(f"GLM-5.4 two-bank dispatch perf L{layer} {name}: {us:.1f} us")
        print(f"GLM-5.4 two-bank dispatch perf L{layer} {name}: {us:.1f} us")
    print(f"GLM-5.4 two-bank dispatch perf L{layer}: attention over {width} keys, k_chunk {k_chunk}")
    free(q)
    assert all(us > 0 for us in measured.values())
    ceilings = DISPATCH_CEILINGS_US.get(layer, {})
    over = [
        f"{name}: {us:.1f} us above the ceiling {ceilings[name]:.1f} us"
        for name, us in measured.items()
        if name in ceilings and us > ceilings[name]
    ]
    assert not over, f"GLM-5.4 two-bank dispatch L{layer}: " + "; ".join(over)
