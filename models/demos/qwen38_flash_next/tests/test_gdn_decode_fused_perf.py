# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Trace-replay timing of one GDN decode step: recurrent_gated_delta_rule_decode_reordered_ttnn vs the fused
ttnn.transformer.gdn_decode op, on Galaxy (8, 4) with per-device Flash-Next shapes.

Both paths start from the same bf16 q, k, v, beta, g in L1, the way TPGatedDeltaNet.forward_decode hands them over,
and from an fp32 state. The fused path does the same typecast, l2 norm and q scaling outside the op.
state "dram" is the decode-trace setup (rec_state in DRAM, the current path copies the L1 result back);
state "l1" keeps the state in L1 for both paths.

Run: pytest models/demos/qwen38_flash_next/tests/test_gdn_decode_fused_perf.py -v -s

Times are host-observed synchronized trace-replay times per step, not kernel cycle counts.
"""
import statistics
import time

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy, pcc
from models.experimental.gated_attention_gated_deltanet.tt.ttnn_delta_rule_ops import (
    l2_norm_ttnn,
    recurrent_gated_delta_rule_decode_reordered_ttnn,
)

H, K, V = 12, 128, 128
SCALE = K**-0.5
REPLAYS = 100
REPEATS = 5
_L1 = ttnn.L1_MEMORY_CONFIG


def _upload(mesh_device, x, dtype, memory_config):
    return ttnn.from_torch(
        x,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=memory_config,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def _device0(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).double()


def _current_step(mesh_device, inputs, state):
    o, new_h = recurrent_gated_delta_rule_decode_reordered_ttnn(
        **inputs, scale=SCALE, initial_state=state, device=mesh_device, high_precision=True
    )
    # Same as forward_decode under _stable_state: keep the state at its fixed address.
    if new_h.buffer_address() != state.buffer_address():
        ttnn.copy(new_h, state)
        ttnn.deallocate(new_h)
    return o


def _fused_step(mesh_device, inputs, state):
    q, k, v, beta, g = (ttnn.typecast(inputs[name], ttnn.float32) for name in ("q", "k", "v", "beta", "g"))
    qn = l2_norm_ttnn(q, dim=-1)
    ttnn.deallocate(q)
    q = ttnn.multiply(qn, SCALE, memory_config=_L1)
    ttnn.deallocate(qn)
    kn = l2_norm_ttnn(k, dim=-1)
    ttnn.deallocate(k)
    o = ttnn.transformer.gdn_decode(q, kn, v, beta, g, state)
    for t in (q, kn, v, beta, g):
        ttnn.deallocate(t)
    return o


STEPS = {"current": _current_step, "fused": _fused_step}


def _measure_trace(mesh_device, step, inputs, state):
    # Compile kernels and fill the program cache before capture.
    ttnn.deallocate(step(mesh_device, inputs, state))
    ttnn.synchronize_device(mesh_device)

    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    o = step(mesh_device, inputs, state)
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    try:
        for _ in range(10):
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh_device)

        samples = []
        for _ in range(REPEATS):
            start = time.perf_counter()
            for _ in range(REPLAYS):
                ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh_device)
            samples.append((time.perf_counter() - start) * 1e6 / REPLAYS)
        return statistics.median(samples)
    finally:
        ttnn.release_trace(mesh_device, trace_id)
        ttnn.deallocate(o)


@torch.no_grad()
@parametrize_galaxy(trace_region_size=20_000_000)
@pytest.mark.parametrize("state_memory", ["dram", "l1"])
@pytest.mark.parametrize("batch", [32, 1])
def test_gdn_decode_fused_perf(mesh_device, batch, state_memory):
    state_mc = ttnn.DRAM_MEMORY_CONFIG if state_memory == "dram" else _L1
    gen = torch.Generator().manual_seed(0)
    h0 = torch.randn(batch, H, K, V, generator=gen) * 0.1
    host_inputs = {
        "q": torch.randn(batch, 1, H, K, generator=gen),
        "k": torch.randn(batch, 1, H, K, generator=gen),
        "v": torch.randn(batch, 1, H, V, generator=gen),
        "beta": torch.rand(batch, 1, H, generator=gen),
        "g": -torch.rand(batch, 1, H, generator=gen) * 2,
    }
    inputs = {name: _upload(mesh_device, x, ttnn.bfloat16, _L1) for name, x in host_inputs.items()}

    # One step from the same state first: both paths must agree before their times mean anything.
    outs = {}
    for name, step in STEPS.items():
        state = _upload(mesh_device, h0, ttnn.float32, state_mc)
        o = step(mesh_device, inputs, state)
        outs[name] = (_device0(o), _device0(state))
        ttnn.deallocate(o)
        ttnn.deallocate(state)
    o_pcc = pcc(outs["current"][0], outs["fused"][0])
    h_pcc = pcc(outs["current"][1], outs["fused"][1])
    print(f"\nB={batch} state={state_memory}: fused vs current  o pcc {o_pcc:.7f}, h pcc {h_pcc:.7f}")
    assert o_pcc >= 0.9999 and h_pcc >= 0.9999

    # Alternate the order between configurations so neither path always runs on a warmer device.
    order = list(STEPS) if batch == 32 else list(reversed(STEPS))
    times = {}
    for name in order:
        state = _upload(mesh_device, h0, ttnn.float32, state_mc)
        times[name] = _measure_trace(mesh_device, STEPS[name], inputs, state)
        ttnn.deallocate(state)
    for t in inputs.values():
        ttnn.deallocate(t)

    saved = times["current"] - times["fused"]
    print(
        f"B={batch} state={state_memory}: current {times['current']:.1f} us, fused {times['fused']:.1f} us, "
        f"saved {saved:.1f} us per GDN layer step ({times['current'] / times['fused']:.2f}x)"
    )
    assert all(t > 0 for t in times.values())
