# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for packed convolutions and resampling."""

import math
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

import ttnn
from models.tt_dit.layers import audio_ops
from models.tt_dit.layers.audio_pack import (
    PackedResample,
    _packed_resample_weight,
    conv1d_same,
    downsample2x_ref,
    kaiser_taps,
    packed_weight,
    upsample2x_ref,
)
from models.tt_dit.parallel.config import ParallelFactor

BANDS = [(8, 4), (16, 2)]


def _pack(x_1CT, k):
    """``(1, C, T) -> (1, k*C, T/k)``."""
    c, t = x_1CT.shape[1], x_1CT.shape[2]
    return x_1CT[0].transpose(0, 1).reshape(t // k, k * c).transpose(0, 1).unsqueeze(0)


def _unpack(y_1PT, k, c):
    p, t = y_1PT.shape[1], y_1PT.shape[2]
    return y_1PT[0].transpose(0, 1).reshape(t * k, c).transpose(0, 1).unsqueeze(0)


def _psnr(ref, test):
    mse = torch.mean((ref - test) ** 2).item()
    return float("inf") if mse == 0 else 20 * math.log10(ref.abs().max().item()) - 10 * math.log10(mse)


@pytest.mark.parametrize(("channels", "pack"), BANDS)
@pytest.mark.parametrize("kernel", [3, 7, 11])
@pytest.mark.parametrize("dilation", [1, 3, 5])
def test_packed_conv_matches_conv1d(channels, pack, kernel, dilation):
    torch.manual_seed(0)
    w = torch.randn(channels, channels, kernel)
    t = 64 * pack
    x = torch.randn(1, channels, t)
    ref = conv1d_same(w, dilation)(x.double()).float()
    wp = packed_weight(
        conv1d_same(w, dilation),
        c_in=channels,
        c_out=channels,
        k_in=pack,
        k_out=pack,
        support=(kernel - 1) * dilation + 1,
    )
    assert wp.shape[0] == pack * channels and wp.shape[1] == pack * channels and wp.shape[-1] % 2 == 1
    out = _unpack(F.conv1d(_pack(x, pack), wp, padding=wp.shape[-1] // 2), pack, channels)
    assert torch.allclose(out, ref, atol=1e-4, rtol=1e-4), (out - ref).abs().max()


@pytest.mark.parametrize(("channels", "pack"), BANDS)
def test_packed_upsample_matches_interior(channels, pack):
    torch.manual_seed(1)
    taps = kaiser_taps()
    t = 64 * pack
    x = torch.randn(1, channels, t)
    ref = upsample2x_ref(taps, channels)(x.double()).float()
    wp = packed_weight(
        upsample2x_ref(taps, channels), c_in=channels, c_out=channels, k_in=pack, k_out=2 * pack, support=26
    )
    out = _unpack(F.conv1d(_pack(x, pack), wp, padding=wp.shape[-1] // 2), 2 * pack, channels)
    assert out.shape == ref.shape
    edge = 2 * pack * (wp.shape[-1] // 2 + 1)
    assert torch.allclose(out[..., edge:-edge], ref[..., edge:-edge], atol=1e-4, rtol=1e-4)
    assert _psnr(ref, out) > 40, "end padding difference dominates the whole clip"


@pytest.mark.parametrize(("channels", "pack"), BANDS)
def test_packed_downsample_matches_interior(channels, pack):
    torch.manual_seed(2)
    taps = kaiser_taps()
    k_in = 2 * pack
    t = 64 * k_in
    x = torch.randn(1, channels, t)
    ref = downsample2x_ref(taps, channels)(x.double()).float()
    wp = packed_weight(
        downsample2x_ref(taps, channels), c_in=channels, c_out=channels, k_in=k_in, k_out=pack, support=26
    )
    out = _unpack(F.conv1d(_pack(x, k_in), wp, padding=wp.shape[-1] // 2), pack, channels)
    assert out.shape == ref.shape
    edge = pack * (wp.shape[-1] // 2 + 1)
    assert torch.allclose(out[..., edge:-edge], ref[..., edge:-edge], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("up", [True, False], ids=["up", "down"])
@pytest.mark.parametrize(("channels", "pack"), BANDS)
def test_unsharded_packed_resample_matches_unpacked_to_the_ends(monkeypatch, channels, pack, up):
    """Whole clip, both clip ends included, through ``PackedResample.forward`` with a host conv."""
    k_in, k_out = (pack, 2 * pack) if up else (2 * pack, pack)
    taps = kaiser_taps()
    weight = _packed_resample_weight(taps, channels, k_in, k_out, up)

    def host_conv(*, input_tensor, padding, **_):
        x = input_tensor[:, :, 0, 0, :].transpose(1, 2).double()
        return F.conv1d(x, weight.double(), padding=padding[0]).transpose(1, 2)[:, :, None, None, :]

    monkeypatch.setattr(audio_ops, "get_conv3d_config", Mock())
    monkeypatch.setattr(audio_ops.Conv1dViaConv3d, "_alloc_weight_bias", Mock())
    conv_args = Mock(return_value=(None, None, None, None, channels * k_out))
    monkeypatch.setattr(audio_ops.Conv1dViaConv3d, "_conv_args", conv_args)
    monkeypatch.setattr(audio_ops, "conv3d_maybe_split", host_conv)
    monkeypatch.setattr(ttnn, "init_device_compute_kernel_config", Mock())
    monkeypatch.setattr(ttnn, "ROW_MAJOR_LAYOUT", torch.strided)
    monkeypatch.setattr(ttnn, "reshape", torch.reshape)
    monkeypatch.setattr(ttnn, "concat", torch.cat)
    monkeypatch.setattr(ttnn, "slice", lambda x, starts, ends: x[:, starts[1] : ends[1], starts[2] : ends[2]])

    resample = PackedResample(
        channels, k_in=k_in, k_out=k_out, up=up, mesh_device=Mock(), parallel_config=ParallelFactor(1, 0)
    )
    torch.manual_seed(3)
    x = torch.randn(1, channels, 32 * k_in, dtype=torch.float64)
    out = resample(_pack(x, k_in).transpose(1, 2))
    ref = (upsample2x_ref if up else downsample2x_ref)(taps, channels)(x)
    torch.testing.assert_close(_unpack(out.transpose(1, 2), k_out, channels), ref, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(("channels", "pack"), BANDS)
def test_packed_kernel_widths(channels, pack):
    """Packed taps stay short."""
    for kernel, dilation in [(3, 1), (7, 1), (11, 1), (3, 3), (7, 3), (11, 3), (3, 5), (7, 5), (11, 5)]:
        wp = packed_weight(
            conv1d_same(torch.ones(channels, channels, kernel), dilation),
            c_in=channels,
            c_out=channels,
            k_in=pack,
            k_out=pack,
            support=(kernel - 1) * dilation + 1,
        )
        assert wp.shape[-1] == 2 * math.ceil((kernel - 1) * dilation / 2 / pack) + 1
