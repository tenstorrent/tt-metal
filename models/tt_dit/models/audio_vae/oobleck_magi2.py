# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 audio decoder: the Stable Audio Open 1.0 "Oobleck" VAE decoder (`inference/model/sa_audio_vae.py`).

(B, 64, T) latent -> (B, 2, 2048 T) stereo waveform (MAGI-2 FFT-resamples it to 44.1 kHz on host afterwards).
conv k7 -> 5 x [SnakeBeta -> ConvTranspose1d (k = 2 stride) -> 3 residual units (dilation 1, 3, 9)] -> SnakeBeta ->
conv k7 (no bias). Weight norm is folded at load; SnakeBeta's log-scale alpha / beta are exponentiated at load.

fp32 throughout, as upstream decodes in fp32 (and as `vocoder_ltx.py` found necessary for long audio conv chains).
fp32 conv3d is not fp32-exact: with split_mode "off" the prepared weight is bf16(w) and the multiply keeps ~11
significand bits (`audio_ops.prepare_conv3d_weight_state`, `conv3d_maybe_split`), measured 1.7e-3 RMSE/std per conv
(run 246581). The default split_mode "kernel" adds the hi/lo operand split inside each conv3d launch (as MiniMax-H3).
Activations are (B, T, C) ROW_MAJOR on one device; the input is replicated on a mesh.
"""

from __future__ import annotations

import os
import re
from typing import Sequence

import torch

import ttnn

from ...layers.audio_ops import Conv1dViaConv3d, ConvTranspose1dViaConv3d, SnakeBeta, _AlignedOutConv1d
from ...layers.module import Module, ModuleList
from ...utils.tensor import local_device_to_torch


def fold_weight_norm(state: dict[str, torch.Tensor]) -> None:
    """Replace `weight_g` / `weight_v` (or `parametrizations.weight.original0/1`) with `weight = g v / |v|`,
    the norm taken over every dim but 0 (`torch.nn.utils.weight_norm`'s default dim=0)."""
    pairs = []
    for k in list(state):
        if k.endswith("weight_v"):
            pairs.append((k[: -len("weight_v")], k[: -len("v")] + "g", k))
        elif k.endswith("parametrizations.weight.original1"):
            prefix = k[: -len("parametrizations.weight.original1")]
            pairs.append((prefix, prefix + "parametrizations.weight.original0", k))
    for prefix, g_key, v_key in pairs:
        v = state.pop(v_key).float()
        g = state.pop(g_key).float()
        norm = v.flatten(1).norm(dim=1).view(-1, *([1] * (v.dim() - 1)))
        state[prefix + "weight"] = v * (g / norm)


def _rename_layers(state: dict[str, torch.Tensor], names: dict[int, str]) -> None:
    """`layers.<i>.<rest>` -> `<names[i]>.<rest>` (the reference's nn.Sequential indices)."""
    for k in list(state):
        m = re.fullmatch(r"layers\.(\d+)\.(.+)", k)
        if m is not None and int(m[1]) in names:
            state[f"{names[int(m[1])]}.{m[2]}"] = state.pop(k)


def _row_major(x: ttnn.Tensor) -> ttnn.Tensor:
    return ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT) if x.layout != ttnn.ROW_MAJOR_LAYOUT else x


class OobleckResidualUnit(Module):
    """SnakeBeta -> conv k7 (dilation d, "same") -> SnakeBeta -> conv k1, plus the input."""

    def __init__(
        self, channels: int, *, dilation: int, mesh_device: ttnn.MeshDevice, dtype: ttnn.DataType, split_mode: str
    ) -> None:
        super().__init__()
        common = dict(mesh_device=mesh_device, dtype=dtype)
        self.act1 = SnakeBeta(channels, alpha_logscale=True, **common)
        self.conv1 = Conv1dViaConv3d(
            channels, channels, kernel_size=7, dilation=dilation, split_mode=split_mode, **common
        )
        self.act2 = SnakeBeta(channels, alpha_logscale=True, **common)
        self.conv2 = Conv1dViaConv3d(channels, channels, kernel_size=1, split_mode=split_mode, **common)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        _rename_layers(state, {0: "act1", 1: "conv1", 2: "act2", 3: "conv2"})

    def forward(self, x_BTC: ttnn.Tensor) -> ttnn.Tensor:
        y = self.conv1(_row_major(self.act1(x_BTC)))
        y = self.conv2(_row_major(self.act2(y)))
        return ttnn.add(x_BTC, y)


class OobleckDecoderBlock(Module):
    """SnakeBeta -> ConvTranspose1d (kernel 2 stride, padding ceil(stride / 2)) -> residual units (dilation 1, 3, 9)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        stride: int,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType,
        split_mode: str,
    ) -> None:
        super().__init__()
        # ConvTranspose1dViaConv3d implements padding (k - stride) // 2, which is ceil(stride / 2) for even strides.
        assert stride % 2 == 0, f"odd stride {stride} needs padding ceil(stride / 2) != (k - stride) // 2"
        common = dict(mesh_device=mesh_device, dtype=dtype)
        self.act = SnakeBeta(in_channels, alpha_logscale=True, **common)
        # MAGI2_AUDIO_POLYPHASE=1: the transposed conv as one conv over the input with stride x the output channels
        # (no zero-stuffed input, ~5x less work; same weights, the zero products dropped)
        self.up = ConvTranspose1dViaConv3d(
            in_channels, out_channels, kernel_size=2 * stride, stride=stride, split_mode=split_mode,
            polyphase=os.environ.get("MAGI2_AUDIO_POLYPHASE", "1") == "1", **common  # 2.13 -> 1.81 s, identical (254179)
        )  # fmt: skip
        self.res = ModuleList(
            OobleckResidualUnit(out_channels, dilation=d, split_mode=split_mode, **common) for d in (1, 3, 9)
        )

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        _rename_layers(state, {0: "act", 1: "up", 2: "res.0", 3: "res.1", 4: "res.2"})

    def forward(self, x_BTC: ttnn.Tensor) -> ttnn.Tensor:
        x_BTC = self.up(_row_major(self.act(x_BTC)))
        for unit in self.res:
            x_BTC = unit(x_BTC)
        return x_BTC


class OobleckDecoder(Module):
    """`OobleckDecoder(use_snake=True, use_nearest_upsample=False)`; defaults are Stable Audio Open 1.0's."""

    def __init__(
        self,
        *,
        out_channels: int = 2,
        channels: int = 128,
        latent_dim: int = 64,
        c_mults: Sequence[int] = (1, 2, 4, 8, 16),
        strides: Sequence[int] = (2, 4, 4, 8, 8),
        final_tanh: bool = False,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.float32,
        split_mode: str = "kernel",
    ) -> None:
        super().__init__()
        common = dict(mesh_device=mesh_device, dtype=dtype)
        mults = [1, *c_mults]

        self.mesh_device = mesh_device
        self.dtype = dtype
        self.out_channels = out_channels
        self.final_tanh = final_tanh

        self.conv_in = Conv1dViaConv3d(latent_dim, mults[-1] * channels, kernel_size=7, split_mode=split_mode, **common)
        self.blocks = ModuleList(
            OobleckDecoderBlock(
                mults[i] * channels, mults[i - 1] * channels, stride=strides[i - 1], split_mode=split_mode, **common
            )
            for i in range(len(mults) - 1, 0, -1)
        )
        self.act_out = SnakeBeta(mults[0] * channels, alpha_logscale=True, **common)
        self.conv_out = _AlignedOutConv1d(
            mults[0] * channels, out_channels, kernel_size=7, bias=False, split_mode=split_mode, **common
        )

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        fold_weight_norm(state)
        n = len(self.blocks)
        names = {0: "conv_in", n + 1: "act_out", n + 2: "conv_out"}
        names.update({i + 1: f"blocks.{i}" for i in range(n)})
        _rename_layers(state, names)

    def forward_device(self, x_BTC: ttnn.Tensor) -> ttnn.Tensor:
        """(B, T, latent_dim) ROW_MAJOR -> (B, T * prod(strides), out_channels) ROW_MAJOR."""
        x_BTC = self.conv_in(x_BTC)
        for block in self.blocks:
            x_BTC = block(x_BTC)
        x_BTC = self.conv_out(_row_major(self.act_out(x_BTC)))
        if self.final_tanh:
            x_BTC = ttnn.tanh(x_BTC)
        return x_BTC

    def forward(self, latent_BCT: torch.Tensor) -> torch.Tensor:
        """(B, latent_dim, T) torch -> (B, out_channels, T * prod(strides)) float32 torch."""
        x = ttnn.from_torch(
            latent_BCT.transpose(1, 2).float().contiguous(),
            device=self.mesh_device,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            dtype=self.dtype,
        )
        y = local_device_to_torch(self.forward_device(x))
        return y[..., : self.out_channels].float().transpose(1, 2).contiguous()

    def chunk_windows(self, frames: int, halo: int) -> list[tuple[int, int, int]] | None:
        """Equal latent windows, one per device: (window start, kept start, kept end) in latent frames, with at least
        `halo` frames of context on each side of the kept part except at the clip's own ends. None if the windows do
        not fit (short clips: decode on one device)."""
        n = self.mesh_device.get_num_devices()
        core = -(-frames // n)
        length = core + 2 * halo
        if n == 1 or length > frames:
            return None
        windows = []
        for i in range(n):
            lo, hi = min(i * core, frames), min((i + 1) * core, frames)
            windows.append((min(max(i * core - halo, 0), frames - length), lo, hi))
        return windows

    def forward_chunked(self, latent_BCT: torch.Tensor, *, halo: int = 16) -> torch.Tensor:
        """forward() split over the mesh's devices along time: device i decodes an overlapping latent window (all the
        same length) and keeps the samples of its own frames. The decoder's receptive field is ~10 latent frames
        (conv_in k7, then the first block's dilated k7 units at 8x), so with `halo` >= 16 each kept sample sees the
        same inputs as in the whole-clip decode. Every op is per device (weights replicated), no collectives."""
        assert latent_BCT.shape[0] == 1
        frames = latent_BCT.shape[2]
        windows = self.chunk_windows(frames, halo)
        if windows is None:
            return self.forward(latent_BCT)
        n = len(windows)
        core = -(-frames // n)
        length = core + 2 * halo
        x = latent_BCT[0].transpose(0, 1).float()  # (T, C)
        stacked = torch.stack([x[s : s + length] for s, _, _ in windows]).contiguous()  # (n, L, C)
        x_tt = ttnn.from_torch(stacked, device=self.mesh_device, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=self.dtype,
                               mesh_mapper=ttnn.ShardTensorToMesh(self.mesh_device, dim=0))  # fmt: skip
        y_tt = self.forward_device(x_tt)
        y = ttnn.to_torch(y_tt, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh_device, dim=0))  # (n, L * up, C')
        up = y.shape[1] // length
        parts = [y[i, (lo - s) * up : (hi - s) * up, : self.out_channels] for i, (s, lo, hi) in enumerate(windows) if hi > lo]
        return torch.cat(parts, dim=0).float().T.unsqueeze(0).contiguous()
