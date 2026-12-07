# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 TurboVAED video decoder (`inference/model/turbo_vaed.py::TurboVAEDDecoder3d`).

Default config TurboV3-Wan22-TinyShallow_7_7: widths (64, 128, 256, 512), layers (2, 2, 2, 3, 3), 48 latent channels,
non-causal, no attention, conv_out to 3 x 2 x 2 channels and unpatchify 2 (compression 4x16x16). Convs are the LTX-2
VAE's `LTXCausalConv3d` (replicate time padding, zero H/W padding, halo exchange when H/W are sharded) at HiFi4.

Activations are BTHWC, ROW_MAJOR, H sharded on parallel_config.height_parallel and W on width_parallel, as the LTX
decoder. Every op other than the conv halos (RMSNorm over channels, time conv, nearest upsample, channel-to-time
interleave) is local to a device, so the module runs unchanged on an (h, w) mesh. The latent de-normalisation and the
sliding window over latent frames (`TurboVAED._sliding_window_decode`) stay with the caller.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch

import ttnn

from ...layers.module import Module, ModuleList
from ...layers.normalization import RMSNorm
from ...parallel.config import VaeHWParallelConfig
from ...parallel.manager import CCLManager
from ...utils import tensor
from ...utils.conv3d import conv_pad_height, conv_pad_in_channels, conv_pad_width
from ...utils.substate import rename_substate
from .vae_ltx import LTXCausalConv3d

# bf16 conv3d blockings (C_in_block, C_out_block, T_out_block, H_out_block, W_out_block) by aligned (C_in, C_out,
# kernel). Conservative, not swept: utils/conv3d.py has no entry for most of these channel pairs, and its hardcoded
# default (C_in_block = C_in) overflows L1 at 512 inputs. C_in_block 256 at 512 x 3x3x3 is the LTX fallback's choice.
_BLOCKINGS = {
    (64, 512, (3, 3, 3)): (64, 128, 1, 2, 2),  # conv_in
    (512, 512, (3, 3, 3)): (256, 32, 1, 1, 1),  # mid block, up block 0
    (512, 1024, (3, 1, 1)): (256, 32, 1, 4, 4),  # up block 0 time conv
    (512, 512, (1, 3, 3)): (256, 32, 1, 4, 4),  # up block 0 spatial conv
    (512, 256, (3, 3, 3)): (256, 32, 1, 1, 1),  # up block 1 conv_in
    (512, 256, (1, 1, 1)): (512, 32, 1, 4, 4),  # up block 1 shortcut
    (256, 512, (3, 1, 1)): (256, 32, 1, 4, 4),  # up block 1 time conv
    (256, 256, (1, 3, 3)): (256, 32, 1, 4, 4),  # up block 1 spatial conv
    (256, 256, (3, 3, 3)): (128, 32, 1, 2, 2),  # up block 1
    (256, 128, (3, 3, 3)): (128, 32, 1, 2, 2),  # up block 2 conv_in
    (256, 128, (1, 1, 1)): (256, 32, 1, 4, 4),  # up block 2 shortcut
    (128, 128, (1, 3, 3)): (128, 32, 1, 8, 8),  # up block 2 spatial conv
    (128, 128, (3, 3, 3)): (128, 32, 1, 8, 8),  # up block 2
    (128, 64, (3, 3, 3)): (128, 32, 1, 8, 8),  # up block 3 conv_in
    (128, 64, (1, 1, 1)): (128, 32, 1, 8, 8),  # up block 3 shortcut
    (64, 64, (3, 3, 3)): (64, 32, 1, 8, 8),  # up block 3
    (64, 32, (3, 3, 3)): (64, 32, 1, 8, 8),  # conv_out (12 channels padded to 32)
}


# Per-shape blockings at the production size (refined 1088x1920 on the 4x8 mesh), from a one-chip HiFi4 conv3d sweep at
# the middle-chunk shapes: ((C_in, C_out, kernel), per-device input height (0: any)) -> blocking.
_SHAPE_BLOCKINGS: dict = {
    ((512, 512, (3, 3, 3)), 17): (128, 64, 3, 4, 8),  # mid block
    ((512, 512, (3, 3, 3)), 34): (128, 64, 6, 4, 8),  # up block 0
    ((512, 256, (3, 3, 3)), 34): (128, 64, 6, 4, 8),  # up block 1 conv_in
    ((256, 256, (3, 3, 3)), 34): (128, 64, 6, 4, 8),
    ((256, 256, (3, 3, 3)), 68): (128, 64, 3, 8, 4),  # up block 1
    ((256, 128, (3, 3, 3)), 68): (128, 64, 6, 8, 4),  # up block 2 conv_in
    ((128, 128, (3, 3, 3)), 68): (64, 128, 6, 8, 4),  # C_in_block shared with the next
    ((128, 128, (3, 3, 3)), 136): (64, 128, 6, 8, 4),  # up block 2
    ((128, 64, (3, 3, 3)), 136): (128, 64, 6, 8, 4),  # up block 3 conv_in
    ((64, 64, (3, 3, 3)), 136): (64, 64, 6, 2, 16),  # up block 3
    ((64, 32, (3, 3, 3)), 136): (64, 32, 6, 2, 16),  # conv_out
    ((64, 512, (3, 3, 3)), 17): (64, 256, 1, 2, 16),  # conv_in
    ((512, 512, (1, 3, 3)), 34): (256, 64, 1, 4, 8),  # up block 0 upsampler
    ((256, 256, (1, 3, 3)), 68): (256, 128, 1, 8, 4),  # up block 1 upsampler
    ((128, 128, (1, 3, 3)), 136): (128, 128, 1, 2, 16),  # up block 2 upsampler
    ((512, 1024, (3, 1, 1)), 17): (512, 256, 3, 8, 4),  # up block 0 time conv
    ((256, 512, (3, 1, 1)), 34): (256, 512, 1, 2, 16),  # up block 1 time conv
}


def _compute_config(
    mesh_device: ttnn.MeshDevice, fidelity: ttnn.MathFidelity = ttnn.MathFidelity.HiFi4
) -> ttnn.DeviceComputeKernelConfig:
    return ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity=fidelity,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


def _unpatchify(x: torch.Tensor, patch_size: int) -> torch.Tensor:
    """`turbo_vaed._turbo_unpatchify`: (B, C*p*p, T, H, W) -> (B, C, T, H*p, W*p)."""
    b, cpp, t, h, w = x.shape
    c = cpp // (patch_size * patch_size)
    x = x.reshape(b, c, patch_size, patch_size, t, h, w).permute(0, 1, 4, 5, 3, 6, 2)
    return x.reshape(b, c, t, h * patch_size, w * patch_size)


def frames_uint8_device(y_tt: ttnn.Tensor) -> ttnn.Tensor:
    """The video post-processing ((y * 0.5 + 0.5).clamp(0, 1) * 255 in fp32, truncated to uint8) on device, before the
    unpatchify: bf16 ROW_MAJOR (any shape) -> uint8 ROW_MAJOR.

    Bit-identical to the host's floor(fl(fl(y * 0.5 + 0.5).clamp(0, 1) * 255)): for a bf16 y, y * 0.5 + 0.5 is exact
    in fp32 whenever it matters and fl(u * 255) never rounds up onto an integer (u * 255 = 255 (2^s + M) / 2^(s+1) is
    at least 2^-(s+1) away from one, more than half an fp32 ulp, for every bf16 y = M / 2^s whose u is exact), so the
    host result is floor(127.5 y + 127.5) clamped to [0, 255]. On device 127.5 y is exact in fp32 (8 x 8 bit
    significands) and + 127.5 is exact when y >= 2^-16 in magnitude (smaller y give 127 whatever the rounding); floor
    and clamp then leave integers 0..255, which the typecast converts exactly. Checked over all finite bf16 values by
    test_vae_magi2.py::test_frames_uint8_device_exhaustive."""
    x = ttnn.to_layout(y_tt, ttnn.TILE_LAYOUT)
    x = ttnn.typecast(x, ttnn.float32)
    x = ttnn.multiply(x, 127.5)
    x = ttnn.add(x, 127.5)
    x = ttnn.floor(x)
    x = ttnn.clamp(x, 0.0, 255.0)
    x = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
    return ttnn.typecast(x, ttnn.uint8)


def shard_frames_into(shard: torch.Tensor, out: torch.Tensor, r0: int, c0: int, rows: int, cols: int, c: int, p: int):
    """One device's uint8 shard (1, T, h_s, w_s * c p p) -> its pixels of `out` (T, H, W, c): unpatchified, the
    (rows, cols) valid shard pixels written at latent-grid offset (r0, c0). Shard channel c p p + p_w p + p_h."""
    t, hs = shard.shape[1], shard.shape[2]
    x = shard[0].view(t, hs, -1, c, p, p)[:, :rows, :cols].permute(0, 1, 5, 2, 4, 3)
    out[:, r0 * p : (r0 + rows) * p, c0 * p : (c0 + cols) * p].view(t, rows, p, cols, p, c).copy_(x)


def _norm(norm: RMSNorm, x: ttnn.Tensor, compute_kernel_config) -> ttnn.Tensor:
    """`norm` on a ROW_MAJOR (B, T, H, W, C) x, flattened to (1, 1, B T H W, C): the layernorm op tilizes in its kernel
    and writes ROW_MAJOR, and the flat shape avoids padding W to the tile."""
    shape = list(x.shape)
    x = norm(ttnn.reshape(x, (1, 1, math.prod(shape[:-1]), shape[-1])), compute_kernel_config=compute_kernel_config)
    return ttnn.reshape(x, shape)


class TurboVAEDConv3d(LTXCausalConv3d):
    """`TurboVAEDCausalConv3d` (is_causal=False): (k_t - 1) / 2 replicated edge frames on each side, zero H/W pad."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int | Sequence[int],
        mesh_device: ttnn.MeshDevice,
        parallel_config: VaeHWParallelConfig,
        ccl_manager: CCLManager,
        dtype: ttnn.DataType = ttnn.bfloat16,
    ) -> None:
        super().__init__(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=1,
            mesh_device=mesh_device,
            parallel_config=parallel_config,
            ccl_manager=ccl_manager,
            dtype=dtype,
        )
        self.compute_kernel_config = _compute_config(mesh_device)

        # The replicated edge frames are read by conv3d (padding_mode replicate clamps the time index) instead of
        # concatenated onto a copy of the input. Only where no spatial padding is internal (H and W sharded), else
        # replicate would also apply to H / W.
        both_external = self.external_padding[1] > 0 and self.external_padding[2] > 0
        halo_only = self._use_halo_conv and not (self._persist_pad and both_external)  # time pad zero in halo mode
        if self.time_pad > 0 and not halo_only and self.internal_padding[1] == 0 and self.internal_padding[2] == 0:
            self.internal_padding = (self.time_pad // 2, 0, 0)
            self.time_pad = 0
            self.conv_padding_mode = "replicate"

        key = (self.in_channels, self.out_channels, self.kernel_size)
        # Per-shape blockings (by the per-device input height, which tells the stage apart): the first entry's
        # C_in_block lays out the weights; entries with another C_in_block are skipped.
        self._shape_configs: dict[int, ttnn.Conv3dConfig] = {}
        shaped = [(h, b) for (k, h), b in _SHAPE_BLOCKINGS.items() if k == key]
        blocking = shaped[0][1] if shaped else _BLOCKINGS.get(key)
        if blocking is not None and dtype != ttnn.float32:
            self.conv_config = self._config(blocking)  # set before load: the weights are laid out by C_in_block
        self._base_config = self.conv_config
        if blocking is not None and dtype != ttnn.float32:
            for h, b in shaped:
                if b[0] == blocking[0]:
                    self._shape_configs[h] = self._config(b)

    def _config(self, blocking) -> ttnn.Conv3dConfig:
        c_in_block, c_out_block, t_block, h_block, w_block = blocking
        return ttnn.Conv3dConfig(
            weights_dtype=self.dtype,
            output_layout=ttnn.ROW_MAJOR_LAYOUT,
            T_out_block=t_block,
            W_out_block=w_block,
            H_out_block=h_block,
            C_out_block=c_out_block,
            C_in_block=c_in_block,
            compute_with_storage_grid_size=self.mesh_device.compute_with_storage_grid_size(),
        )

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        # LTXCausalConv3d pads the weight's out channels to the tile but not the stored bias (conv_out: 12 -> 32).
        for key in ("conv.bias", "bias"):
            if key in state and state[key].shape[0] < self.out_channels:
                state[key] = torch.nn.functional.pad(state[key], (0, self.out_channels - state[key].shape[0]))
        super()._prepare_torch_state(state)

    def forward(self, x_BTHWC: ttnn.Tensor, logical_h: int, logical_w: int) -> ttnn.Tensor:
        if self._shape_configs:
            base = self._shape_configs.get(0, self._base_config)
            self.conv_config = self._shape_configs.get(int(x_BTHWC.shape[2]), base)
        return super().forward(x_BTHWC, causal=False, logical_h=logical_h, logical_w=logical_w)


class TurboVAEDResnetBlock3D(Module):
    """RMSNorm (no affine) -> SiLU (ReLU after an upsampler) -> conv -> RMSNorm -> SiLU -> conv, plus a
    RMSNorm -> 1x1x1 conv shortcut when the channel count changes."""

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        eps: float = 1e-6,
        relu_first: bool = False,
        mesh_device: ttnn.MeshDevice,
        parallel_config: VaeHWParallelConfig,
        ccl_manager: CCLManager,
        dtype: ttnn.DataType = ttnn.bfloat16,
    ) -> None:
        super().__init__()

        conv = dict(mesh_device=mesh_device, parallel_config=parallel_config, ccl_manager=ccl_manager, dtype=dtype)
        norm = dict(norm_elementwise_affine=False, mesh_device=mesh_device, dtype=dtype)

        first_act = ttnn.UnaryOpType.RELU if relu_first else ttnn.UnaryOpType.SILU
        self.norm1 = RMSNorm(in_channels, norm_eps=1e-8, fused_activation=first_act, **norm)
        self.conv1 = TurboVAEDConv3d(in_channels, out_channels, kernel_size=3, **conv)
        self.norm2 = RMSNorm(out_channels, norm_eps=1e-8, fused_activation=ttnn.UnaryOpType.SILU, **norm)
        self.conv2 = TurboVAEDConv3d(out_channels, out_channels, kernel_size=3, **conv)

        self.has_shortcut = in_channels != out_channels
        if self.has_shortcut:
            self.norm3 = RMSNorm(in_channels, norm_eps=eps, **norm)
            self.conv_shortcut = TurboVAEDConv3d(in_channels, out_channels, kernel_size=1, **conv)

        self.norm_compute_kernel_config = _compute_config(mesh_device)

    def _norm(self, norm: RMSNorm, x: ttnn.Tensor) -> ttnn.Tensor:
        return _norm(norm, x, self.norm_compute_kernel_config)

    def forward(self, x_BTHWC: ttnn.Tensor, logical_h: int, logical_w: int) -> ttnn.Tensor:
        h = self._norm(self.norm1, x_BTHWC)
        h = self.conv1(h, logical_h, logical_w)
        h = self._norm(self.norm2, h)
        h = self.conv2(h, logical_h, logical_w)

        if self.has_shortcut:
            x_BTHWC = self.conv_shortcut(self._norm(self.norm3, x_BTHWC), logical_h, logical_w)

        return ttnn.add(x_BTHWC, h)


class TurboVAEDMidBlock3D(Module):
    def __init__(
        self,
        *,
        channels: int,
        num_layers: int,
        eps: float,
        mesh_device: ttnn.MeshDevice,
        parallel_config: VaeHWParallelConfig,
        ccl_manager: CCLManager,
        dtype: ttnn.DataType = ttnn.bfloat16,
    ) -> None:
        super().__init__()
        self.resnets = ModuleList(
            TurboVAEDResnetBlock3D(
                in_channels=channels,
                out_channels=channels,
                eps=eps,
                mesh_device=mesh_device,
                parallel_config=parallel_config,
                ccl_manager=ccl_manager,
                dtype=dtype,
            )
            for _ in range(num_layers)
        )

    def forward(self, x_BTHWC: ttnn.Tensor, logical_h: int, logical_w: int) -> ttnn.Tensor:
        for resnet in self.resnets:
            x_BTHWC = resnet(x_BTHWC, logical_h, logical_w)
        return x_BTHWC


class TurboVAEDUpsampler(Module):
    """`WanResample` as TurboVAED uses it. upsample3d: time conv (3,1,1) to 2C, channels to time (T -> 2T, first frame
    dropped on the first chunk); then per frame nearest 2x and a 3x3 conv (upsample2d: only the latter)."""

    def __init__(
        self,
        *,
        dim: int,
        out_dim: int,
        temporal: bool,
        mesh_device: ttnn.MeshDevice,
        parallel_config: VaeHWParallelConfig,
        ccl_manager: CCLManager,
        dtype: ttnn.DataType = ttnn.bfloat16,
    ) -> None:
        super().__init__()
        conv = dict(mesh_device=mesh_device, parallel_config=parallel_config, ccl_manager=ccl_manager, dtype=dtype)

        self.temporal = temporal
        if temporal:
            self.time_conv = TurboVAEDConv3d(dim, 2 * dim, kernel_size=(3, 1, 1), **conv)
        self.conv = TurboVAEDConv3d(dim, out_dim, kernel_size=(1, 3, 3), **conv)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        # resample.0 is the parameter-free nearest upsample, resample.1 the Conv2d.
        if "resample.1.weight" in state:
            state["conv.weight"] = state.pop("resample.1.weight").unsqueeze(2)
        if "resample.1.bias" in state:
            state["conv.bias"] = state.pop("resample.1.bias")

    def forward(
        self, x_BTHWC: ttnn.Tensor, is_first_chunk: bool, logical_h: int, logical_w: int
    ) -> tuple[ttnn.Tensor, int, int]:
        if self.temporal:
            B, T, H, W, C = x_BTHWC.shape
            x = self.time_conv(x_BTHWC, logical_h, logical_w)
            # Channel n * C + c of frame t becomes channel c of frame 2t + n.
            x = ttnn.reshape(x, (B, T, H, W, 2, C))
            x = ttnn.permute(x, (0, 1, 4, 2, 3, 5))
            x_BTHWC = ttnn.reshape(x, (B, 2 * T, H, W, C))
            if is_first_chunk:
                x_BTHWC = x_BTHWC[:, 1:, :, :, :]

        B, T, H, W, C = x_BTHWC.shape
        x = ttnn.reshape(x_BTHWC, (B * T, H, W, C))
        x = ttnn.upsample(x, scale_factor=2)
        x_BTHWC = ttnn.reshape(x, (B, T, 2 * H, 2 * W, C))
        logical_h, logical_w = 2 * logical_h, 2 * logical_w

        return self.conv(x_BTHWC, logical_h, logical_w), logical_h, logical_w


class TurboVAEDUpBlock3D(Module):
    """`TurboVAEDUpBlock3d`: channel-changing ResNet block, optional upsampler, ResNet blocks (ReLU after the first
    norm when the block upsamples)."""

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        num_layers: int,
        eps: float,
        upsample: str | None,
        mesh_device: ttnn.MeshDevice,
        parallel_config: VaeHWParallelConfig,
        ccl_manager: CCLManager,
        dtype: ttnn.DataType = ttnn.bfloat16,
    ) -> None:
        super().__init__()
        assert upsample in (None, "2d", "3d")
        common = dict(mesh_device=mesh_device, parallel_config=parallel_config, ccl_manager=ccl_manager, dtype=dtype)

        self.conv_in = (
            TurboVAEDResnetBlock3D(in_channels=in_channels, out_channels=out_channels, eps=eps, **common)
            if in_channels != out_channels
            else None
        )
        self.upsampler = (
            TurboVAEDUpsampler(dim=out_channels, out_dim=out_channels, temporal=upsample == "3d", **common)
            if upsample is not None
            else None
        )
        self.resnets = ModuleList(
            TurboVAEDResnetBlock3D(
                in_channels=out_channels,
                out_channels=out_channels,
                eps=eps,
                relu_first=upsample is not None,
                **common,
            )
            for _ in range(num_layers)
        )

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        rename_substate(state, "upsamplers.0", "upsampler")

    def forward(
        self, x_BTHWC: ttnn.Tensor, is_first_chunk: bool, logical_h: int, logical_w: int
    ) -> tuple[ttnn.Tensor, int, int]:
        if self.conv_in is not None:
            x_BTHWC = self.conv_in(x_BTHWC, logical_h, logical_w)
        if self.upsampler is not None:
            x_BTHWC, logical_h, logical_w = self.upsampler(x_BTHWC, is_first_chunk, logical_h, logical_w)
        for resnet in self.resnets:
            x_BTHWC = resnet(x_BTHWC, logical_h, logical_w)
        return x_BTHWC, logical_h, logical_w


class TurboVAEDDecoder(Module):
    """`TurboVAEDDecoder3d` with use_unpatchify=True: (B, 48, T, h, w) latent -> (B, 3, T', 16h, 16w) video, where
    T' = 4T - 3 on the first chunk (each temporal upsample drops its first frame) and 4T otherwise."""

    def __init__(
        self,
        *,
        latent_channels: int = 48,
        out_channels: int = 3,
        block_out_channels: Sequence[int] = (64, 128, 256, 512),
        layers_per_block: Sequence[int] = (2, 2, 2, 3, 3),
        spatio_temporal_scaling: Sequence[bool] = (False, True, True, True),
        spatio_only: Sequence[bool] = (False, True, False, False),
        patch_size: int = 2,
        resnet_norm_eps: float = 1e-6,
        mesh_device: ttnn.MeshDevice,
        parallel_config: VaeHWParallelConfig,
        ccl_manager: CCLManager,
        dtype: ttnn.DataType = ttnn.bfloat16,
    ) -> None:
        super().__init__()
        common = dict(mesh_device=mesh_device, parallel_config=parallel_config, ccl_manager=ccl_manager, dtype=dtype)

        self.mesh_device = mesh_device
        self.parallel_config = parallel_config
        self.dtype = dtype
        self.out_channels = out_channels
        self.patch_size = patch_size

        widths = tuple(reversed(block_out_channels))
        layers = tuple(reversed(layers_per_block))
        scaling = tuple(reversed(spatio_temporal_scaling))
        only = tuple(reversed(spatio_only))

        self.conv_in = TurboVAEDConv3d(latent_channels, widths[0], kernel_size=3, **common)
        self.mid_block = TurboVAEDMidBlock3D(channels=widths[0], num_layers=layers[0], eps=resnet_norm_eps, **common)

        self.up_blocks = ModuleList()
        channels = widths[0]
        for i, width in enumerate(widths):
            upsample = ("2d" if only[i] else "3d") if scaling[i] else None
            self.up_blocks.append(
                TurboVAEDUpBlock3D(
                    in_channels=channels,
                    out_channels=width,
                    num_layers=layers[i + 1],
                    eps=resnet_norm_eps,
                    upsample=upsample,
                    **common,
                )
            )
            channels = width

        self.norm_out = RMSNorm(
            channels,
            norm_eps=1e-8,
            norm_elementwise_affine=False,
            mesh_device=mesh_device,
            dtype=dtype,
            fused_activation=ttnn.UnaryOpType.SILU,
        )
        self.conv_out = TurboVAEDConv3d(channels, out_channels * patch_size**2, kernel_size=3, **common)
        self.norm_compute_kernel_config = _compute_config(mesh_device)

    def set_low_precision(self) -> None:
        """The low-precision configuration: the convs' matmuls at HiFi2 (fp32 accumulation kept)."""
        config = _compute_config(self.mesh_device, ttnn.MathFidelity.HiFi2)
        for module in self._all_modules():
            if isinstance(module, TurboVAEDConv3d):
                module.compute_kernel_config = config

    @classmethod
    def from_config(cls, config: dict, **kwargs) -> TurboVAEDDecoder:
        """From a TurboVAED config json (`AutoencoderKLTurboVAED`)."""
        assert not config.get("decoder_causal", False), "only the non-causal decoder is implemented"
        assert config.get("use_unpatchify", False), "only the unpatchify output head is implemented"
        assert not any(config.get("decoder_is_dw_conv", ())), "depthwise-separable convs are not implemented"
        return cls(
            latent_channels=config["latent_channels"],
            out_channels=config["out_channels"],
            block_out_channels=config["decoder_block_out_channels"],
            layers_per_block=config["decoder_layers_per_block"],
            spatio_temporal_scaling=config["decoder_spatio_temporal_scaling"],
            spatio_only=config["decoder_spatio_only"],
            patch_size=config["patch_size"],
            resnet_norm_eps=config["resnet_norm_eps"],
            **kwargs,
        )

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        # Accept the full TurboVAED state (decoder.*) as well as the decoder's own.
        if any(k.startswith("decoder.") for k in state):
            for k in [k for k in state if not k.startswith("decoder.")]:
                del state[k]
            rename_substate(state, "decoder", "")

    def forward_device(
        self, x_BTHWC: ttnn.Tensor, is_first_chunk: bool, logical_h: int, logical_w: int
    ) -> tuple[ttnn.Tensor, int, int]:
        """(B, T, h, w, 64) ROW_MAJOR latent (channels zero-padded to 64) -> (B, T', 8h, 8w, 32) ROW_MAJOR, the first
        out_channels * patch_size**2 channels valid, still patchified."""
        x = self.conv_in(x_BTHWC, logical_h, logical_w)
        x = self.mid_block(x, logical_h, logical_w)
        for block in self.up_blocks:
            x, logical_h, logical_w = block(x, is_first_chunk, logical_h, logical_w)

        x = _norm(self.norm_out, x, self.norm_compute_kernel_config)
        return self.conv_out(x, logical_h, logical_w), logical_h, logical_w

    def _upload(self, z_BCTHW: torch.Tensor) -> tuple[ttnn.Tensor, int, int]:
        pc = self.parallel_config
        x = conv_pad_in_channels(z_BCTHW.permute(0, 2, 3, 4, 1))
        x, logical_h = conv_pad_height(x, pc.height_parallel.factor)
        x, logical_w = conv_pad_width(x, pc.width_parallel.factor)
        mesh_axes = [None, None, pc.height_parallel.mesh_axis, pc.width_parallel.mesh_axis, None]
        x_tt = tensor.from_torch(
            x, device=self.mesh_device, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=self.dtype, mesh_axes=mesh_axes
        )
        return x_tt, logical_h, logical_w

    def _output_rows(
        self, z_BCTHW: torch.Tensor, is_first_chunk: bool, keep: tuple[int, int] | None
    ) -> tuple[ttnn.Tensor, int, int]:
        """The decoder on device; output frames `keep` (lo, hi) (default all) with only the valid channels, as
        (B, T', h, w * C p p): one page per image row, which the download is bound by."""
        x_tt, logical_h, logical_w = self._upload(z_BCTHW)
        y_tt, logical_h, logical_w = self.forward_device(x_tt, is_first_chunk, logical_h, logical_w)
        b, t, h, w, _ = y_tt.shape
        c = self.out_channels * self.patch_size**2
        t_lo, t_hi = keep if keep is not None else (0, t)
        y_tt = ttnn.slice(y_tt, [0, t_lo, 0, 0, 0], [b, t_hi, h, w, c])
        return ttnn.reshape(y_tt, (b, t_hi - t_lo, h, w * c)), logical_h, logical_w

    def _concat_dims(self) -> list[int]:
        pc = self.parallel_config
        concat = [None, None]
        concat[pc.height_parallel.mesh_axis], concat[pc.width_parallel.mesh_axis] = 2, 3
        return concat

    def forward(self, z_BCTHW: torch.Tensor, *, is_first_chunk: bool = True) -> torch.Tensor:
        """One decoder call (one sliding-window chunk) on a de-normalised latent; returns float32 (B, 3, T', H, W)."""
        y_tt, logical_h, logical_w = self._output_rows(z_BCTHW, is_first_chunk, None)
        y = tensor.fast_device_to_host(y_tt, self.mesh_device, self._concat_dims())
        c = self.out_channels * self.patch_size**2
        y = y.view(y.shape[0], y.shape[1], y.shape[2], -1, c)[:, :, :logical_h, :logical_w]
        return _unpatchify(y.float().permute(0, 4, 1, 2, 3), self.patch_size)

    def start_async(self, z_BCTHW: torch.Tensor, *, is_first_chunk: bool, keep: tuple[int, int]):
        """Dispatches one chunk, its uint8 conversion and a non-blocking read of output frames `keep` (lo, hi);
        returns `finish(out, pool=None)`, which waits for the read and writes the frames unpatchified into `out`
        (T, H, W, out_channels) uint8, each device's shard copied on `pool` when given. The caller dispatches the
        next chunk before calling it (from another thread), so each download overlaps the next chunk's device work."""
        y_tt, logical_h, logical_w = self._output_rows(z_BCTHW, is_first_chunk, keep)
        u8_tt = frames_uint8_device(y_tt)
        ttnn.deallocate(y_tt)
        mesh_coords = list(u8_tt.tensor_topology().mesh_coords())
        host = u8_tt.cpu(blocking=False)
        event = ttnn.record_event(self.mesh_device, 0)
        pc, c, p = self.parallel_config, self.out_channels * self.patch_size**2, self.patch_size

        def finish(out: torch.Tensor, pool=None) -> None:
            ttnn.event_synchronize(event)
            shards = ttnn.get_device_tensors(host)
            shape = list(shards[0].shape)
            trim = tuple(slice(0, d) for d in shape)
            hs, ws = shape[2], shape[3] // c
            ha, wa = pc.height_parallel.mesh_axis, pc.width_parallel.mesh_axis
            jobs = []
            for coord, s in zip(mesh_coords, shards):
                r0, c0 = int(coord[ha]) * hs, int(coord[wa]) * ws
                rows, cols = min(hs, logical_h - r0), min(ws, logical_w - c0)
                if rows > 0 and cols > 0:
                    jobs.append((tensor._to_torch_zero_copy(s)[trim], out, r0, c0, rows, cols, self.out_channels, p))
            if pool is None:
                for j in jobs:
                    shard_frames_into(*j)
            else:
                for f in [pool.submit(shard_frames_into, *j) for j in jobs]:
                    f.result()

        finish.device_output = u8_tt  # kept alive until the read is done; freed with `finish` on the caller's thread
        return finish
