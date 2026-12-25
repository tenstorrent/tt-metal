# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole


def _oracle(streams, projected, weight, eps):
    def normalize(x):
        x = x.double().reshape(160, 4, 5120)
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)

    h = normalize(streams)
    k = normalize(projected[..., :20480])
    dot = (h * k * weight.double()).sum(-1) / (5120**0.5)
    root = dot.abs().clamp_min(1e-6).sqrt()
    return torch.sigmoid(torch.where(dot < 0, -root, root)).float()[None, None]


@pytest.mark.skipif(not is_blackhole(), reason="Blackhole Engram gate")
@pytest.mark.parametrize("device_params", [dict(trace_region_size=2 << 20)], indirect=True)
@pytest.mark.parametrize("stream_dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_engram_gate_native(device, expect_error, stream_dtype):
    """Four independent streams, changed addresses, a second epsilon and trace replay."""
    device.enable_program_cache()
    torch.manual_seed(32)

    def put(x):
        return ttnn.from_torch(
            x.contiguous(),
            device=device,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16 if x.dtype == torch.bfloat16 else ttnn.float32,
        )

    def sample():
        streams = torch.randn(1, 1, 160, 20480).to(stream_dtype)
        projected = torch.randn(1, 1, 160, 25600, dtype=torch.bfloat16)
        streams[:, :, 0] = 0
        streams[:, :, 1] *= 1e-4
        projected[:, :, 2, :20480] = 0
        projected[..., 20480:] = float("nan")  # The shared value never participates in gate math.
        weight = torch.randn(4, 5120)
        args = put(streams), put(projected), put(weight.reshape(1, 1, 1, -1).expand(1, 1, 32, -1))
        return args, [_oracle(streams, projected, weight, eps) for eps in (1e-6, 1e-20)]

    gate = ttnn.experimental.deepseek_prefill.engram_gate
    old, refs = sample()
    y = gate(*old, 1e-6)
    assert y.dtype == ttnn.float32
    torch.testing.assert_close(ttnn.to_torch(y), refs[0], atol=3e-4, rtol=0)
    args, refs = sample()
    entries = device.num_program_cache_entries()
    output = ttnn.to_torch(gate(*args, 1e-6))
    torch.testing.assert_close(output, refs[0], atol=3e-4, rtol=0)
    assert device.num_program_cache_entries() == entries > 0
    result = ttnn.to_torch(gate(*args, 1e-20))
    torch.testing.assert_close(result, refs[1], atol=3e-4, rtol=0)
    assert not torch.equal(result, output)
    tid = ttnn.begin_trace_capture(device, cq_id=0)
    try:
        try:
            replay = gate(*args, 1e-20)
        finally:
            ttnn.end_trace_capture(device, tid, cq_id=0)
        for _ in range(3):
            ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
            assert torch.equal(ttnn.to_torch(replay), result)
    finally:
        ttnn.release_trace(device, tid)

    with expect_error(RuntimeError, "positive finite epsilon"):
        gate(*args, 0.0)
    with expect_error(RuntimeError, "engram_gate expects"):
        gate(args[1], args[0], args[2], 1e-6)
    with expect_error(RuntimeError, "engram_gate expects"):
        gate(args[0], args[1], args[0], 1e-6)
