# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Physical output formats at the Flash query and compression projection boundaries."""

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tests.measure.trace import recorded_call
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.bfp4 import rounded_index_rows
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.rope import FlashAngles, TtV41RoPE
from models.demos.deepseek_v3_d_p.tt.mla.rope import get_rot_transformation_mat


def assert_packed_equal(output, reference):
    assert (output.dtype, output.layout, output.shape) == (reference.dtype, reference.layout, reference.shape)

    def raw(t):
        buf = ttnn.from_device(t).host_buffer()
        return torch.from_dlpack(buf.get_shard(ttnn.MeshCoordinate(0, 0))).view(torch.uint8).clone()

    assert torch.equal(raw(output), raw(reference))


def check_rebind_and_replay(device, tensors, reference, direct):
    first, second = [ttnn.to_device(t, device) for t in tensors]
    expected_first, expected_second = reference(first), reference(second)
    assert_packed_equal(direct(first), expected_first)
    assert_packed_equal(direct(second), expected_second)
    with recorded_call(device, direct, first) as (trace, output):
        # Replay reads the bound first address, now filled with the other fixture.
        for host, expected in zip(tensors[::-1], (expected_second, expected_first), strict=True):
            ttnn.copy_host_to_device_tensor(host, first)
            ttnn.execute_trace(device, trace, cq_id=0, blocking=True)
            assert_packed_equal(output, expected)


@pytest.mark.parametrize("device_params", [dict(trace_region_size=8 << 20)], indirect=True)
@pytest.mark.parametrize(
    "width,rows,target", [(1280, 160, "bfloat8_b"), (1280, 160, "bfloat16"), (512, 80, "bfloat16")]
)
def test_flash_rms_output(device, width, rows, target):
    if device.arch() != ttnn.Arch.BLACKHOLE:
        pytest.skip("Flash production uses Blackhole")
    rng = torch.Generator().manual_seed(123)
    gamma = ttnn.from_torch(torch.randn(1, 1, 1, width, generator=rng), device=device, layout=ttnn.TILE_LAYOUT)
    source = ttnn.float32 if width == 512 else ttnn.bfloat16
    inputs = [
        ttnn.from_torch(torch.randn(1, 1, rows, width, generator=rng), dtype=source, layout=ttnn.TILE_LAYOUT)
        for _ in range(2)
    ]
    dtype = getattr(ttnn, target)

    def rms(x, **kwargs):
        return ttnn.rms_norm(x, weight=gamma, epsilon=1e-20, **kwargs)

    x = ttnn.to_device(inputs[0], device)
    default = rms(x)
    assert default.dtype == source
    assert_packed_equal(default, rms(x, dtype=None))
    check_rebind_and_replay(
        device,
        inputs,
        lambda x: ttnn.typecast(rms(ttnn.typecast(x, ttnn.float32)), dtype),
        lambda x: rms(x, dtype=dtype),
    )


@pytest.mark.parametrize("device_params", [dict(trace_region_size=8 << 20)], indirect=True)
def test_flash_rotary_round_bfp4(device):
    if device.arch() != ttnn.Arch.BLACKHOLE:
        pytest.skip("Flash production uses Blackhole")
    rng = torch.Generator().manual_seed(81)
    rows = 160

    def upload(x):
        return ttnn.from_torch(x, dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT)

    # Alternating identity / quarter rotation. A fixed group peak and half-step
    # lanes exercise nearest-even in both the prefix and the rotary tail.
    sin = (torch.arange(rows) % 2).reshape(1, 1, rows, 1).expand(1, 1, rows, 64)
    rope = TtV41RoPE(upload(torch.cat([1 - sin, sin], dim=-1)), upload(get_rot_transformation_mat()))
    inputs = []
    for _ in range(2):
        data = torch.randint(-31, 32, (1, 1, rows, 4096), generator=rng).bfloat16()
        data[..., ::16] = 31
        inputs.append(ttnn.from_torch(data, layout=ttnn.TILE_LAYOUT))

    def reference(q):
        split, _, _ = ttnn.experimental.nlp_create_qkv_heads(q, num_heads=32, num_kv_heads=0, transpose_k_heads=False)
        return ttnn.typecast(rounded_index_rows(rope.forward(split), magnitude_bits=3), ttnn.bfloat4_b)

    check_rebind_and_replay(
        device, inputs, reference, lambda q: rope.forward(q, input_heads_per_group=32, round_bfp4=True)
    )


@pytest.mark.parametrize("device_params", [dict(trace_region_size=8 << 20)], indirect=True)
def test_flash_window_rotary_row_major(device):
    if device.arch() != ttnn.Arch.BLACKHOLE:
        pytest.skip("Flash production uses Blackhole")
    rows = 160
    positions = ttnn.from_torch(torch.arange(rows).reshape(1, rows), dtype=ttnn.uint32, device=device)
    rope = FlashAngles(device, rows, theta=10000)(positions)
    generator = torch.Generator().manual_seed(51)
    inputs = [
        ttnn.from_torch(torch.randn(1, 1, rows, 512, generator=generator).bfloat16(), layout=ttnn.TILE_LAYOUT)
        for _ in range(2)
    ]
    check_rebind_and_replay(
        device,
        inputs,
        lambda kv: ttnn.to_layout(rope.forward(kv), ttnn.ROW_MAJOR_LAYOUT),
        lambda kv: rope.forward(kv, row_major_output=True),
    )
