# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check two-bank dispatch against a dense gather and time each step at 1M tokens.

Only the top-k is captured (a median and a max loop layer). Both paths use the same
synthetic cache and queries. The dense path gathers the entire slot and runs
sparse_sdpa on the original joint list.

Full-grid attention must match bit for bit. Overlapping attention with a pre-send
changes the core count and reduction order, so that case uses the pre-send tolerance.
"""

from unittest.mock import patch

import numpy as np
import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.deepseek_v3_d_p.tests.glm54.accuracy import BARS, check  # noqa: E402
from models.demos.deepseek_v3_d_p.tests.glm54.real_data import LOOP_1M_LAYERS, loop_1m_topk
from models.demos.deepseek_v3_d_p.tests.glm54.two_bank_sparse_sdpa_perf_case import (
    LOOP_LAYERS,
    topk_to_device,
    two_bank_mesh_params,
)
from models.demos.deepseek_v3_d_p.tests.measure.trace import segmented_traced_us
from models.demos.deepseek_v3_d_p.tests.sparse_mla.kv_dispatch_test_data import GLM_1M_START
from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_dispatch import SparseKvDispatchPart as Part
from tt_py_test_utils_common.measure.accuracy import assert_equal
from tt_py_test_utils_common.measure.timing import free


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


def _overwrite_receiver_bank_a(case, compact):
    """Replace only the receiver's bank-A rows, leaving the window in the compact buffer intact."""
    sender = case.mla_by_layer[LOOP_LAYERS[0]]
    plan = case.plans[0]
    storage = case.cache.storage
    slot = sender._sparse_dispatch_slot_kwargs(storage, sender._cache_batch_idx(0, 0), case.metadata)
    sender._kv_send(storage, compact, plan, Part.ALL, slot)


def _attention_outputs(case, presend: bool):
    """Capture each layer's query and attention output before the buffers are reused."""
    recorded = {}
    wrong_bank_a = None
    case._record_routes()
    first, second = LOOP_LAYERS
    sender, receiver = case._bank_a(first), case._bank_a(second)
    if presend:
        sender.presend(case.mla_by_layer[first], case.cache, 0, case.metadata)()
    for layer, incoming, outgoing in ((first, sender, receiver if presend else None), (second, receiver, None)):
        mla = case.mla_by_layer[layer]
        original = mla._finish_sparse_chunked_attn

        def wrapper(*, tt_q, _layer=layer, _original=original, **kw):
            nonlocal wrong_bank_a
            # Overlapped attention restores the next layer's history into the shared window.
            case.snapshot_active_kv(_layer)
            q_copy = ttnn.clone(tt_q, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            out = _original(tt_q=tt_q, **kw)
            recorded[_layer] = [q_copy, ttnn.clone(out, memory_config=ttnn.DRAM_MEMORY_CONFIG)]
            if presend and _layer == LOOP_LAYERS[1]:
                _overwrite_receiver_bank_a(case, kw["kvpe_dev"].storage)
                wrong_bank_a = _original(tt_q=ttnn.clone(q_copy, memory_config=ttnn.DRAM_MEMORY_CONFIG), **kw)
            return out

        with patch.object(mla, "_finish_sparse_chunked_attn", wrapper):
            free(case._run_layer(layer, incoming, outgoing))
            assert receiver.sent == presend
    ttnn.synchronize_device(case.mesh)
    return recorded, wrong_bank_a


def _dense_indices(case):
    """Build original slot positions independently of the compact dispatch plans."""
    chunk = case.capacity - case.prior
    window = case.config.loop_window_size
    # The 1M trace ends on a full chunk. The preceding history wraps into the second workspace slab.
    assert case.prior % chunk == 0 and case.prior >= window
    offsets = np.arange(chunk)[:, None] + np.arange(1 - window, 1)
    rows = case.capacity + offsets % (2 * chunk)
    topk = loop_1m_topk(case.staged_layer, required=True).reshape(chunk, -1)
    joint = np.concatenate((rows, topk), axis=1).astype(np.int32)
    return topk_to_device(case.mesh, joint, case.prior)


def _dense_reference(case, layer, q_copy, joint):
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
    out = mla._sparse_mla(q_copy, kv, joint, block_cyclic_chunk_local=seq_local, cache_batch_idx=None, compact=False)
    ttnn.synchronize_device(case.mesh)
    return out


@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (sparse SDPA, KV dispatch) are Blackhole-only")
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device, device_params", two_bank_mesh_params(), indirect=True)
@pytest.mark.parametrize("presend", [False, True], ids=["inline", "presend"])
@pytest.mark.parametrize("layer", LOOP_1M_LAYERS.values(), ids=LOOP_1M_LAYERS)
def test_glm54_two_bank_dispatch_matches_dense_gather(make_two_bank_case, mesh_device, device_params, layer, presend):
    case = make_two_bank_case(GLM_1M_START, staged_topk_layer=layer, groups=(LOOP_LAYERS,), distinct_bank_a=True)
    recorded, wrong_bank_a = _attention_outputs(case, presend)
    joint = _dense_indices(case)
    failures = []
    refs = {}
    outputs = {}
    for loop_layer in LOOP_LAYERS:
        q_copy, got = recorded[loop_layer]
        ref = _dense_reference(case, loop_layer, q_copy, joint)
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
        control = _per_chip(wrong_bank_a)
        if not all(torch.isfinite(t).all() for t in control):
            failures.append("wrong-bank-A control produced non-finite values")
        elif _bitwise_failure(refs[receiver], control, receiver) is None:
            failures.append("receiver still matches dense gather with the sender's bank A")
        free(wrong_bank_a)
    else:
        for current, other in zip(LOOP_LAYERS, reversed(LOOP_LAYERS)):
            if _bitwise_failure(refs[other], outputs[current], current) is None:
                failures.append(f"layer {current}: equals layer {other}'s reference (control)")
    free(joint)
    free([recorded[L][1] for L in LOOP_LAYERS])
    assert not failures, "; ".join(failures)


DISPATCH_STEPS = (
    "plan bank A",
    "plan window",
    "dispatch bank A",
    "dispatch window",
    "attention, full grid",
    "attention + bank A dispatch on sub-devices",
)
# Use the faster of two 14 kW Galaxy runs per step plus 10%, rounded up to 0.1 us.
DISPATCH_CEILINGS_US = {
    38: dict(zip(DISPATCH_STEPS, (137.5, 32.6, 486.7, 57.9, 558.1, 845.0))),
    46: dict(zip(DISPATCH_STEPS, (142.8, 31.9, 630.3, 56.9, 585.2, 982.0))),
}


@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (sparse SDPA, KV dispatch) are Blackhole-only")
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device, device_params", two_bank_mesh_params(), indirect=True)
@pytest.mark.parametrize("layer", LOOP_1M_LAYERS.values(), ids=LOOP_1M_LAYERS)
def test_glm54_two_bank_dispatch_perf(make_two_bank_case, mesh_device, device_params, layer):
    """Time the six dispatch steps as mean host time per traced replay.

    The joint list has 128 window entries and 2,048 top-k entries. Its width
    requires k_chunk=128.
    """
    from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import require_high_power

    require_high_power("GLM-5.4 two-bank dispatch perf")
    case = make_two_bank_case(GLM_1M_START, staged_topk_layer=layer, groups=(LOOP_LAYERS,))
    first, second = LOOP_LAYERS
    mla = case.mla_by_layer[first]
    case._record_routes()
    incoming, outgoing = case._bank_a(first), case._bank_a(second)
    send_bank_a = incoming.presend(mla, case.cache, 0, case.metadata)
    send_next = outgoing.presend(mla, case.cache, 0, case.metadata)
    send_bank_a()
    free(case._run_layer(first, incoming, outgoing))
    assert outgoing.sent
    buffer = mla._pass2_buffer(incoming.parity)
    joint = mla._two_bank._joint[1]
    window_plan = mla._two_bank._chunk.window_plan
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
    width = joint.shape[-1]
    k_chunk = next(c for c in (256, 128, 64, 32) if width % c == 0)  # ttMLA._sparse_mla's pick for scaled FP8
    ttnn.synchronize_device(mesh_device)

    def attention():
        return ttnn.transformer.sparse_sdpa(
            q,
            buffer,
            joint,
            mla.kv_lora_rank,
            kv_format=case.cache.format.sparse_sdpa_format,
            scale=mla.scale,
            k_chunk_size=k_chunk,
        )

    def attention_beside_bank_a(controller):
        """Overlap attention on sub-device 0 with the next layer's bank A send on sub-device 1."""
        manager = mla._dispatch_prefetch_manager
        (controller.sub_device_load if controller else mesh_device.load_sub_device_manager)(manager)
        out = attention()
        send_next()
        (controller.sub_device_clear if controller else mesh_device.clear_loaded_sub_device_manager)()
        return out

    def plan_bank_a(controller):
        mla._dispatch.build(
            mla._dispatch_plan_slot,
            case.topks[0],
            incoming.plan.stripe_chunk,
            incoming.plan.max_rows,
            chunk_start_tensor=case.metadata[1],
        )

    steps = {
        "plan bank A": plan_bank_a,
        "plan window": lambda c: mla._plan_window(mla._two_bank._window_outputs[0]),
        "dispatch bank A": lambda c: send_bank_a(),
        "dispatch window": lambda c: mla._kv_send(
            case.window.active_kv, buffer, window_plan, Part.REST, {"batch_index": 0}
        ),
        "attention, full grid": lambda c: ttnn.deallocate(attention()),
        "attention + bank A dispatch on sub-devices": lambda c: ttnn.deallocate(attention_beside_bank_a(c)),
    }
    assert tuple(steps) == DISPATCH_STEPS
    measured = {name: segmented_traced_us(mesh_device, fn) for name, fn in steps.items()}
    for name, us in measured.items():
        logger.info(f"GLM-5.4 two-bank dispatch perf L{layer} {name}: {us:.1f} us")
        print(f"GLM-5.4 two-bank dispatch perf L{layer} {name}: {us:.1f} us")
    print(f"GLM-5.4 two-bank dispatch perf L{layer}: attention over {width} keys, k_chunk {k_chunk}")
    free(q)
    assert all(us > 0 for us in measured.values())
    ceilings = DISPATCH_CEILINGS_US[layer]
    over = [
        f"{name}: {us:.1f} us above the ceiling {ceilings[name]:.1f} us"
        for name, us in measured.items()
        if us > ceilings[name]
    ]
    assert not over, f"GLM-5.4 two-bank dispatch L{layer}: " + "; ".join(over)
