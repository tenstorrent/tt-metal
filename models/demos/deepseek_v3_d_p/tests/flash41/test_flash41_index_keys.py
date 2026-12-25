# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Compare the physical Flash index cache against the pre-fusion device operations."""

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tests.measure.trace import recorded_call
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.bfp4 import rounded_index_rows
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.slot_storage import history_shard, history_stride, uint32_buffer
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import declared_seq_shard_factor


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [dict(trace_region_size=64 << 20)], indirect=True)
def test_served_index_key_tiles(mesh_device):
    mesh = mesh_device
    ops = ttnn.experimental.deepseek_prefill
    cap = 5120
    stride = history_stride(cap)

    def buffers(dtype):
        return (
            history_shard(mesh, 2, stride, 128, dtype),
            history_shard(mesh, 1, stride, 128, dtype),
            uint32_buffer(mesh, 1, 1, 1, 1),
        )

    def record(slot, start, stop):
        return ttnn.from_torch(torch.tensor([slot, start, stop]).reshape(1, 1, 1, 3), dtype=ttnn.uint32)

    def uploaded(seed):
        gen = torch.Generator().manual_seed(seed)
        data = torch.randn(1, 1, 2560, 128, generator=gen).bfloat16()
        data[0, 0, ::19, :16] = 0
        data[0, 0, ::23, 16:32] = torch.arange(-8, 8) / 32
        return ttnn.from_torch(data.contiguous(), device=mesh)

    old = buffers(ttnn.bfloat16)
    new = buffers(ttnn.bfloat8_b)
    meta = ttnn.to_device(record(0, 0, 5120), mesh)
    inputs = [uploaded(i) for i in (17, 31)]

    def run(x):
        enc, scale = ops.per_token_cast_to_fp8(x, round_scale_to_power_of_two=False)
        decoded = ops.per_token_cast_back(enc, scale, output_dtype=ttnn.float32)
        rounded = rounded_index_rows(ttnn.to_layout(decoded, ttnn.TILE_LAYOUT), magnitude_bits=7)
        ops.stage_flash_history(meta, ttnn.to_layout(rounded, ttnn.ROW_MAJOR_LAYOUT), *old, cap, rank_bound=True)
        ops.stage_flash_index_keys(meta, enc, scale, *new, cap)

    def check():
        for i in (0, 1):
            for original in (old[i], new[i]):
                assert tuple(original.tensor_topology().distribution_shape()) == (8, 4)
                assert declared_seq_shard_factor(original) == 32
            want = ttnn.to_layout(old[i], ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)
            expected = ttnn.from_device(want).host_buffer()
            actual = ttnn.from_device(new[i]).host_buffer()
            # The two mesh axes both shard the token dimension. Compare every chip's
            # physical pages without asking a tensor serializer to deduplicate replicas.
            for r in range(mesh.shape[0]):
                for c in range(mesh.shape[1]):
                    coord = ttnn.MeshCoordinate(r, c)

                    def page_bytes(buffer):
                        return torch.from_dlpack(buffer.get_shard(coord)).view(torch.uint8).reshape(-1)

                    ref, got = page_bytes(expected), page_bytes(actual)
                    assert ref.numel() == got.numel() == new[i].shape[0] * stride // 32 * 4 * 1088
                    if not torch.equal(ref, got):
                        offset = (ref != got).nonzero()[0].item()
                        pytest.fail(
                            f"buffer {i}, chip ({r}, {c}), byte {offset}, tile offset {offset % 1088}: "
                            f"{got[offset].item()} != {ref[offset].item()}"
                        )
        # Rank length is replicated and drives the cutover on replay.
        old_bounds, new_bounds = [ttnn.get_device_tensors(ttnn.from_device(x[2])) for x in (old, new)]
        assert all(torch.equal(ttnn.to_torch(a), ttnn.to_torch(b)) for a, b in zip(old_bounds, new_bounds, strict=True))

    run(inputs[0])
    check()
    with recorded_call(mesh, run, inputs[0]) as (trace, _):
        for slot, start, end in ((1, 0, 2536), (1, 2464, 6072), (0, 5120, 10240), (0, 32, 32)):
            ttnn.copy_host_to_device_tensor(record(slot, start, end), meta)
            if slot:
                # Eager call at new source addresses exercises program-cache rebinding.
                run(inputs[1])
                check()
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            check()


@pytest.mark.parametrize("arg", [0, 1])
def test_index_key_page_orientation(arg, expect_error):
    # The packed page splice assumes standard face order. Reject this spec before dispatch.
    def host(shape, dtype, **kw):
        return ttnn.from_torch(torch.zeros(shape), dtype=dtype, **kw)

    enc = host((1, 1, 2560, 128), ttnn.fp8_e4m3, layout=ttnn.ROW_MAJOR_LAYOUT)
    scales = host((1, 1, 2560, 1), ttnn.float32)
    banks = [
        host(
            (1, 1, 96, 128), ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, tile=ttnn.Tile([32, 32], transpose_tile=i == arg)
        )
        for i in range(2)
    ]
    with expect_error(RuntimeError, "Expected standard untransposed"):
        ttnn.experimental.deepseek_prefill.stage_flash_index_keys(
            host((1, 1, 1, 3), ttnn.uint32), enc, scales, *banks, host((1, 1, 1, 1), ttnn.uint32), 2560
        )
