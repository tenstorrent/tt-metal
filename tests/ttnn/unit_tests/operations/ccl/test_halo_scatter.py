# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

# Single-chip test of ttnn.experimental.halo_scatter: it uses no fabric, so one chip covers it.

import pytest
import torch
import ttnn


def golden_padded(compact, x, pH, pW):
    """[B,T,H+2pH,W+2pW,C] from the unpadded interior x and the compact border buffer [total_sticks, C].

    Border sections and stick order match neighbor_pad_halo's compact buffer: H-top, H-bot (pH rows of the
    interior W columns), then W-left, W-right (pW columns of all padded rows), each ordered (frame, row, col)."""
    B, T, H, W, C = x.shape
    outer, Hp, Wp = B * T, H + 2 * pH, W + 2 * pW
    out = torch.zeros(outer, Hp, Wp, C, dtype=x.dtype)
    out[:, pH : pH + H, pW : pW + W, :] = x.reshape(outer, H, W, C)
    h_sec, w_sec = outer * pH * W, outer * Hp * pW
    sections = torch.split(compact, [h_sec, h_sec, w_sec, w_sec])
    out[:, :pH, pW : pW + W, :] = sections[0].reshape(outer, pH, W, C)
    out[:, pH + H :, pW : pW + W, :] = sections[1].reshape(outer, pH, W, C)
    out[:, :, :pW, :] = sections[2].reshape(outer, Hp, pW, C)
    out[:, :, pW + W :, :] = sections[3].reshape(outer, Hp, pW, C)
    return out.reshape(B, T, Hp, Wp, C)


def to_device(t, device, dtype):
    return ttnn.from_torch(
        t, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=dtype, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


@pytest.mark.parametrize(
    "input_shape, pH, pW",
    [
        ([1, 2, 4, 6, 32], 1, 1),
        ([1, 3, 16, 20, 64], 2, 1),
        ([1, 2, 8, 8, 32], 1, 0),
        ([2, 4, 18, 32, 128], 1, 1),
    ],
    ids=["tiny", "pH2", "no_w_pad", "multi_batch"],
)
@pytest.mark.parametrize(
    "dtype, torch_dtype", [(ttnn.bfloat16, torch.bfloat16), (ttnn.float32, torch.float32)], ids=["bf16", "fp32"]
)
@pytest.mark.parametrize("border_only", [False, True], ids=["repack", "border_only"])
def test_halo_scatter(device, input_shape, pH, pW, dtype, torch_dtype, border_only):
    torch.manual_seed(0)
    B, T, H, W, C = input_shape
    outer, Hp = B * T, H + 2 * pH
    total_sticks = outer * (2 * pH * W + 2 * pW * Hp)

    cache_entries = None
    for _ in range(2):  # the second call is a program-cache hit on new buffers
        x = torch.rand(input_shape).to(torch_dtype)
        compact = torch.rand(total_sticks, C).to(torch_dtype)
        expected = golden_padded(compact, x, pH, pW)
        compact_tt = to_device(compact, device, dtype)
        if border_only:
            # Interior already in place; the border holds junk that halo_scatter must overwrite.
            prefilled = torch.rand(expected.shape).to(torch_dtype)
            prefilled[:, :, pH : pH + H, pW : pW + W, :] = x
            padded_tt = to_device(prefilled, device, dtype)
            out_tt = ttnn.experimental.halo_scatter(
                compact_tt, padded_tt, np_padding_h=pH, np_padding_w=pW, border_only=True
            )
        else:
            out_tt = ttnn.experimental.halo_scatter(
                compact_tt, to_device(x, device, dtype), np_padding_h=pH, np_padding_w=pW
            )
        assert list(out_tt.shape) == list(expected.shape)
        assert torch.equal(ttnn.to_torch(out_tt), expected)
        if cache_entries is None:
            cache_entries = device.num_program_cache_entries()
        else:
            assert device.num_program_cache_entries() == cache_entries


def test_halo_scatter_compact_buffer_moves_to_l1(device):
    # The program is specialized to the compact buffer's memory, so moving it from DRAM to L1 must not hit the cache.
    torch.manual_seed(0)
    input_shape, pH, pW = [1, 2, 4, 6, 32], 1, 1
    B, T, H, W, C = input_shape
    total_sticks = B * T * (2 * pH * W + 2 * pW * (H + 2 * pH))
    for memory_config in (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG):
        x = torch.rand(input_shape).to(torch.bfloat16)
        compact = torch.rand(total_sticks, C).to(torch.bfloat16)
        compact_tt = ttnn.from_torch(
            compact, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, memory_config=memory_config
        )
        out_tt = ttnn.experimental.halo_scatter(
            compact_tt, to_device(x, device, ttnn.bfloat16), np_padding_h=pH, np_padding_w=pW
        )
        assert torch.equal(ttnn.to_torch(out_tt), golden_padded(compact, x, pH, pW))


def test_halo_scatter_mixed_page_alignment(device):
    # 48-byte sticks pad to 64 bytes in DRAM but stay 48 bytes in L1, so each copy must move only the stick.
    torch.manual_seed(0)
    input_shape, pH, pW = [1, 2, 4, 6, 24], 1, 1
    B, T, H, W, C = input_shape
    total_sticks = B * T * (2 * pH * W + 2 * pW * (H + 2 * pH))
    x = torch.rand(input_shape).to(torch.bfloat16)
    compact = torch.rand(total_sticks, C).to(torch.bfloat16)
    x_tt = ttnn.from_torch(
        x, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    out_tt = ttnn.experimental.halo_scatter(
        to_device(compact, device, ttnn.bfloat16),
        x_tt,
        np_padding_h=pH,
        np_padding_w=pW,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    assert torch.equal(ttnn.to_torch(out_tt), golden_padded(compact, x, pH, pW))
