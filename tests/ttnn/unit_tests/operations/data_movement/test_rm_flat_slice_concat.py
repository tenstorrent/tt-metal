# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

# These tests cover row-major slices and concats with runtime_rows whose output pages are a range of
# the input's pages, or the inputs' pages one after the other: every dim before the sliced or
# concatenated one is 1. Such as the frames of a [1, T, H, W, C] video along T. They are exact
# against torch, and one program serves every shape of one row width.

import pytest
import torch

import ttnn


def _to_device(device, t, dtype):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)


def _torch_dtype(dtype):
    return torch.float32 if dtype == ttnn.float32 else torch.bfloat16


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("channels", [32, 96, 384])
def test_rm_flat_concat_one_program_over_shapes(device, channels, dtype):
    """Concats of [1, T, H, W, C] tensors along T at several frame counts and frame sizes build one
    program, and each output is exact."""
    torch.manual_seed(0)
    entries = []
    for t1, t2, h, w in [(2, 1, 8, 13), (1, 4, 30, 52), (2, 2, 17, 34), (1, 1, 1, 1), (2, 3, 60, 104)]:
        a = torch.randn(1, t1, h, w, channels).to(_torch_dtype(dtype))
        b = torch.randn(1, t2, h, w, channels).to(_torch_dtype(dtype))
        out = ttnn.concat([_to_device(device, a, dtype), _to_device(device, b, dtype)], dim=1, runtime_rows=True)
        assert torch.equal(ttnn.to_torch(out), torch.cat([a, b], dim=1)), f"{t1}+{t2} frames of {h}x{w}"
        entries.append(device.num_program_cache_entries())
    assert entries[1:] == entries[:1] * (len(entries) - 1), f"program cache entries after each shape: {entries}"


def test_rm_flat_concat_many_inputs_and_inner_dim(device):
    """Three inputs, and a concat along an inner dim whose leading dims are 1, are exact."""
    torch.manual_seed(0)
    parts = [torch.randn(1, 1, rows, 64, dtype=torch.bfloat16) for rows in (5, 70, 1)]
    out = ttnn.concat([_to_device(device, p, ttnn.bfloat16) for p in parts], dim=2, runtime_rows=True)
    assert torch.equal(ttnn.to_torch(out), torch.cat(parts, dim=2))


def test_rm_flat_concat_other_row_width_gets_its_own_program(device):
    torch.manual_seed(0)
    entries = []
    for channels in (64, 128):
        a = torch.randn(1, 2, 4, 4, channels, dtype=torch.bfloat16)
        b = torch.randn(1, 1, 4, 4, channels, dtype=torch.bfloat16)
        out = ttnn.concat(
            [_to_device(device, a, ttnn.bfloat16), _to_device(device, b, ttnn.bfloat16)], dim=1, runtime_rows=True
        )
        assert torch.equal(ttnn.to_torch(out), torch.cat([a, b], dim=1))
        entries.append(device.num_program_cache_entries())
    assert entries[0] < entries[1]


def test_rm_concat_with_leading_dims_is_exact(device):
    """A concat whose leading dims are not all 1 takes the regular path, also with runtime_rows."""
    torch.manual_seed(0)
    a = torch.randn(2, 3, 5, 64, dtype=torch.bfloat16)
    b = torch.randn(2, 1, 5, 64, dtype=torch.bfloat16)
    out = ttnn.concat(
        [_to_device(device, a, ttnn.bfloat16), _to_device(device, b, ttnn.bfloat16)], dim=1, runtime_rows=True
    )
    assert torch.equal(ttnn.to_torch(out), torch.cat([a, b], dim=1))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("channels", [32, 96, 384])
def test_rm_flat_slice_one_program_over_shapes(device, channels, dtype):
    """Slices of frames of [1, T, H, W, C] tensors along T, at several frame counts, frame sizes and
    starts, build one program, and each output is exact."""
    torch.manual_seed(0)
    entries = []
    for t, start, end, h, w in [(4, 2, 4, 8, 13), (5, 0, 1, 30, 52), (3, 1, 2, 17, 34), (2, 1, 2, 1, 1)]:
        x = torch.randn(1, t, h, w, channels).to(_torch_dtype(dtype))
        out = ttnn.slice(_to_device(device, x, dtype), [0, start, 0, 0, 0], [1, end, h, w, channels], runtime_rows=True)
        assert torch.equal(ttnn.to_torch(out), x[:, start:end]), f"frames {start}:{end} of {t} at {h}x{w}"
        entries.append(device.num_program_cache_entries())
    assert entries[1:] == entries[:1] * (len(entries) - 1), f"program cache entries after each shape: {entries}"


def test_rm_flat_slice_inner_dim(device):
    """Rows of a [1, 1, N, C] tensor are one page range too."""
    torch.manual_seed(0)
    x = torch.randn(1, 1, 300, 64, dtype=torch.bfloat16)
    out = ttnn.slice(_to_device(device, x, ttnn.bfloat16), [0, 0, 7, 0], [1, 1, 290, 64], runtime_rows=True)
    assert torch.equal(ttnn.to_torch(out), x[:, :, 7:290])


def test_rm_slice_not_flat_is_exact(device):
    """A slice that cuts a dim after the first cut one takes the regular path, also with
    runtime_rows."""
    torch.manual_seed(0)
    x = torch.randn(1, 4, 6, 8, 64, dtype=torch.bfloat16)
    out = ttnn.slice(_to_device(device, x, ttnn.bfloat16), [0, 1, 2, 0, 0], [1, 3, 5, 8, 64], runtime_rows=True)
    assert torch.equal(ttnn.to_torch(out), x[:, 1:3, 2:5])


@pytest.mark.parametrize("channels", [96, 192, 384])
def test_rm_flat_slice_channel_halves_one_program(device, channels):
    """Each half of the channels of a frame of a [1, T, H, W, 2C] tensor is one program for every
    frame, size and half, and exact."""
    torch.manual_seed(0)
    entries = []
    for t, frame, h, w in [(1, 0, 8, 13), (2, 1, 30, 52), (3, 2, 17, 34)]:
        x = torch.randn(1, t, h, w, 2 * channels, dtype=torch.bfloat16)
        tt_x = _to_device(device, x, ttnn.bfloat16)
        for half in range(2):
            out = ttnn.slice(
                tt_x,
                [0, frame, 0, 0, half * channels],
                [1, frame + 1, h, w, (half + 1) * channels],
                runtime_rows=True,
            )
            expected = x[:, frame : frame + 1, :, :, half * channels : (half + 1) * channels]
            assert torch.equal(ttnn.to_torch(out), expected), f"frame {frame} of {t}, half {half}, {h}x{w}"
        entries.append(device.num_program_cache_entries())
    assert entries[1:] == entries[:1] * (len(entries) - 1), f"program cache entries after each shape: {entries}"


def test_rm_flat_channels_to_frames(device):
    """[1, T, H, W, 2C] to [1, 2T, H, W, C], frame 2t + s from channel half s of frame t, as the Wan
    VAE's temporal upsample does it with flat slices and one flat concat, equals the reshape and
    permute."""
    torch.manual_seed(0)
    t, h, w, c = 2, 6, 10, 96
    x = torch.randn(1, t, h, w, 2 * c, dtype=torch.bfloat16)
    tt_x = _to_device(device, x, ttnn.bfloat16)
    pieces = [
        ttnn.slice(tt_x, [0, i, 0, 0, s * c], [1, i + 1, h, w, (s + 1) * c], runtime_rows=True)
        for i in range(t)
        for s in range(2)
    ]
    out = ttnn.concat(pieces, dim=1, runtime_rows=True)
    expected = x.reshape(1, t, h, w, 2, c).permute(0, 1, 4, 2, 3, 5).reshape(1, 2 * t, h, w, c)
    assert torch.equal(ttnn.to_torch(out), expected)


def test_rm_slice_last_dim_with_leading_dims(device):
    """A slice of only the last dim keeps every page, also with leading dims that are not 1."""
    torch.manual_seed(0)
    x = torch.randn(2, 3, 5, 128, dtype=torch.bfloat16)
    out = ttnn.slice(_to_device(device, x, ttnn.bfloat16), [0, 0, 0, 64], [2, 3, 5, 128], runtime_rows=True)
    assert torch.equal(ttnn.to_torch(out), x[..., 64:])


def test_rm_slice_strided_one_program(device):
    """The odd rows and columns of [1, T, H, W, C] frames, as the Wan VAE's encoder takes them after a
    stride-2 conv, are exact and one program for every size and frame count."""
    torch.manual_seed(0)
    entries = []
    for t, h, w in [(1, 30, 52), (4, 16, 40), (2, 38, 26)]:
        x = torch.randn(1, t, h, w, 96, dtype=torch.bfloat16)
        out = ttnn.slice(
            _to_device(device, x, ttnn.bfloat16), [0, 0, 1, 1, 0], [1, t, h, w, 96], [1, 1, 2, 2, 1], runtime_rows=True
        )
        assert torch.equal(ttnn.to_torch(out), x[:, :, 1::2, 1::2, :]), f"{t}x{h}x{w}"
        entries.append(device.num_program_cache_entries())
    assert entries[1:] == entries[:1] * (len(entries) - 1), f"program cache entries after each shape: {entries}"


def test_rm_slice_strided_mixed_bounds(device):
    """Steps, starts and ends on several dims at once, with a channel range, read the right pages."""
    torch.manual_seed(0)
    x = torch.randn(3, 7, 9, 128, dtype=torch.bfloat16)
    out = ttnn.slice(
        _to_device(device, x, ttnn.bfloat16), [1, 2, 0, 64], [3, 7, 9, 128], [1, 2, 3, 1], runtime_rows=True
    )
    assert torch.equal(ttnn.to_torch(out), x[1:3, 2:7:2, 0:9:3, 64:128])
