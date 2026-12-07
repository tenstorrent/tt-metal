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
import os
import time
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


# Per-shape blockings at the production size (refined 1088x1920 on the 4x8 mesh), from test_conv3d_sweep_magi2.py:
# ((C_in, C_out, kernel), per-device input height (0: any)) -> blocking. Used with MAGI2_VAE_SHAPE_BLK=1 (the
# default); MAGI2_VAE_BLK="cin,cout,kt,kh,kw@h=cb,ob,t,hb,wb;..." replaces the table (sweeps / A/B). The values: the
# HiFi4 one-chip sweep at the middle-chunk shapes (test_conv3d_sweep_magi2.py, job 254248; one-chip us in the
# comments, before -> after). The first table (LTX-2's blockings, job 253894/254179) is _SHAPE_BLOCKINGS_LTX.
_SHAPE_BLOCKINGS: dict = {
    ((512, 512, (3, 3, 3)), 17): (128, 64, 3, 4, 8),  # mid block 1272 -> 664 us
    ((512, 512, (3, 3, 3)), 34): (128, 64, 6, 4, 8),  # up block 0 4876 -> 4122
    ((512, 256, (3, 3, 3)), 34): (128, 64, 6, 4, 8),  # up block 1 conv_in 3085 -> 2287
    ((256, 256, (3, 3, 3)), 34): (128, 64, 6, 4, 8),  # (not swept)
    ((256, 256, (3, 3, 3)), 68): (128, 64, 3, 8, 4),  # up block 1 8139 -> 6691
    ((256, 128, (3, 3, 3)), 68): (128, 64, 6, 8, 4),  # up block 2 conv_in 27961 (old table) -> 2886
    ((128, 128, (3, 3, 3)), 68): (64, 128, 6, 8, 4),  # (not swept; C_in_block shared with the next)
    ((128, 128, (3, 3, 3)), 136): (64, 128, 6, 8, 4),  # up block 2 5689 -> 5283
    ((128, 64, (3, 3, 3)), 136): (128, 64, 6, 8, 4),  # up block 3 conv_in 3202 -> 2860
    ((64, 64, (3, 3, 3)), 136): (64, 64, 6, 2, 16),  # up block 3 2438
    ((64, 32, (3, 3, 3)), 136): (64, 32, 6, 2, 16),  # conv_out 2401
    ((64, 512, (3, 3, 3)), 17): (64, 256, 1, 2, 16),  # conv_in 490 -> 91
    ((512, 512, (1, 3, 3)), 34): (256, 64, 1, 4, 8),  # up block 0 upsampler 2959 (old) -> 1257
    ((256, 256, (1, 3, 3)), 68): (256, 128, 1, 8, 4),  # up block 1 upsampler 4956 (old) -> 2360
    ((128, 128, (1, 3, 3)), 136): (128, 128, 1, 2, 16),  # up block 2 upsampler 8552 (old) -> 1855
    ((512, 1024, (3, 1, 1)), 17): (512, 256, 3, 8, 4),  # up block 0 time conv 1086 (old) -> 176
    ((256, 512, (3, 1, 1)), 34): (256, 512, 1, 2, 16),  # up block 1 time conv 2396 (old) -> 197
}

# The previous table (LTX-2's swept blockings + job 254179's spatial / time conv blockings), for A/B.
_SHAPE_BLOCKINGS_LTX: dict = {
    ((512, 512, (3, 3, 3)), 17): (64, 256, 1, 16, 2),
    ((512, 512, (3, 3, 3)), 34): (64, 256, 1, 16, 2),
    ((512, 256, (3, 3, 3)), 34): (64, 256, 1, 16, 2),
    ((256, 256, (3, 3, 3)), 34): (64, 256, 1, 16, 2),
    ((256, 256, (3, 3, 3)), 68): (64, 256, 1, 16, 2),
    ((128, 128, (3, 3, 3)), 68): (128, 64, 7, 2, 16),
    ((128, 128, (3, 3, 3)), 136): (128, 64, 7, 2, 16),
    ((128, 64, (3, 3, 3)), 136): (128, 64, 7, 2, 16),
    ((64, 64, (3, 3, 3)), 136): (64, 64, 7, 2, 16),
    ((64, 32, (3, 3, 3)), 136): (64, 32, 7, 2, 16),
    ((512, 512, (1, 3, 3)), 34): (256, 128, 2, 8, 4),
    ((256, 256, (1, 3, 3)), 68): (256, 128, 2, 8, 4),
    ((128, 128, (1, 3, 3)), 136): (128, 128, 2, 8, 4),
    ((512, 1024, (3, 1, 1)), 17): (256, 128, 3, 4, 4),
    ((256, 512, (3, 1, 1)), 34): (256, 128, 3, 4, 4),
}


def _shape_blockings() -> dict:
    spec = os.environ.get("MAGI2_VAE_BLK")
    if spec is None:
        choice = os.environ.get("MAGI2_VAE_SHAPE_BLK", "1")  # 1: swept table, ltx: the previous one, 0: none
        return {"1": _SHAPE_BLOCKINGS, "ltx": _SHAPE_BLOCKINGS_LTX}.get(choice, {})
    table = {}
    spec = spec.replace("/", ";").replace(".", ",")  # sbatch --export splits on commas: "." and "/" also accepted
    for item in filter(None, spec.split(";")):
        lhs, rhs = item.split("=")
        conv, h = lhs.split("@") if "@" in lhs else (lhs, "0")
        ci, co, kt, kh, kw = (int(v) for v in conv.split(","))
        table[((ci, co, (kt, kh, kw)), int(h))] = tuple(int(v) for v in rhs.split(","))
    return table


def _hifi4(mesh_device: ttnn.MeshDevice) -> ttnn.DeviceComputeKernelConfig:
    return ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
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


def frames_uint8(y_BTHWC: torch.Tensor, out: torch.Tensor, patch_size: int = 2) -> None:
    """Raw decoder output (TurboVAEDDecoder.forward(raw=True): (1, T, h, w, C p p), channel c p p + p_w p + p_h) ->
    uint8 frames (T, h p, w p, C) written into `out`, with the same float32 arithmetic as decode_video's
    (x * 0.5 + 0.5).clamp(0, 1) * 255 then truncation, so the result is bit-identical."""
    b, t, h, w, cpp = y_BTHWC.shape
    p = patch_size
    c = cpp // (p * p)
    x = y_BTHWC[0].float().view(t, h, w, c, p, p).permute(0, 1, 5, 2, 4, 3).reshape(t, h * p, w * p, c)
    x = x.mul(0.5).add_(0.5).clamp_(0, 1).mul_(255)
    out.copy_(x.to(torch.uint8))


def device_u8_enabled() -> bool:
    """MAGI2_VAE_DEVICE_U8 (default 1; identical frames, 254937): the decoder output turned into uint8 on device (frames_uint8_device), only uint8 read."""
    return os.environ.get("MAGI2_VAE_DEVICE_U8", "1") == "1"


def frames_uint8_device(y_tt: ttnn.Tensor) -> ttnn.Tensor:
    """frames_uint8's arithmetic on device, before the unpatchify: bf16 ROW_MAJOR (any shape) -> uint8 ROW_MAJOR.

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
    (rows, cols) valid shard pixels written at latent-grid offset (r0, c0) (frames_uint8's channel order)."""
    t, hs = shard.shape[1], shard.shape[2]
    x = shard[0].view(t, hs, -1, c, p, p)[:, :rows, :cols].permute(0, 1, 5, 2, 4, 3)
    out[:, r0 * p : (r0 + rows) * p, c0 * p : (c0 + cols) * p].view(t, rows, p, cols, p, c).copy_(x)


def _norm_rm_enabled() -> bool:
    """MAGI2_VAE_NORM_RM=1: RMSNorm on the ROW_MAJOR activation (the layernorm op tilizes in its kernel and writes
    ROW_MAJOR for a ROW_MAJOR interleaved input) instead of to_layout(TILE) -> norm -> to_layout(ROW_MAJOR)."""
    return os.environ.get("MAGI2_VAE_NORM_RM", "1") == "1"


def _norm_rm(norm: RMSNorm, x: ttnn.Tensor, compute_kernel_config, extra_activation=None) -> ttnn.Tensor:
    """`norm` on a ROW_MAJOR x, flattened to (1, 1, rows, C); `extra_activation` (ReLU) replaces a None fused one."""
    shape = list(x.shape)
    x = ttnn.reshape(x, (1, 1, math.prod(shape[:-1]), shape[-1]))
    saved = norm.fused_activation
    if extra_activation is not None:
        assert saved is None
        norm.fused_activation = extra_activation
    try:
        x = norm(x, compute_kernel_config=compute_kernel_config)
    finally:
        norm.fused_activation = saved
    assert x.layout == ttnn.ROW_MAJOR_LAYOUT, x.layout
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
        self.compute_kernel_config = _hifi4(mesh_device)
        if os.environ.get("MAGI2_LOW_PRECISION", "0") == "1" and os.environ.get("MAGI2_LP_VAE_FIDELITY", "HiFi2") != "HiFi4":
            # low-precision configuration: the convs' matmuls at HiFi2 (or LoFi), fp32 accumulation kept
            self.compute_kernel_config = ttnn.init_device_compute_kernel_config(
                mesh_device.arch(),
                math_fidelity=getattr(ttnn.MathFidelity, os.environ.get("MAGI2_LP_VAE_FIDELITY", "HiFi2")),
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                packer_l1_acc=False,
            )

        # MAGI2_VAE_TPAD_CONV=1: the replicated edge frames are read by conv3d (padding_mode replicate clamps the time
        # index) instead of concatenated onto a copy of the input; the same values in the same order (identical).
        # Only where no spatial padding is internal (H and W sharded), else replicate would also apply to H / W.
        both_external = self.external_padding[1] > 0 and self.external_padding[2] > 0
        halo_only = self._use_halo_conv and not (self._persist_pad and both_external)  # time pad zero in halo mode
        if (os.environ.get("MAGI2_VAE_TPAD_CONV", "1") == "1" and self.time_pad > 0 and not halo_only
                and self.internal_padding[1] == 0 and self.internal_padding[2] == 0):  # fmt: skip
            self.internal_padding = (self.time_pad // 2, 0, 0)
            self.time_pad = 0
            self.conv_padding_mode = "replicate"

        key = (self.in_channels, self.out_channels, self.kernel_size)
        # Per-shape blockings (by the per-device input height, which tells the stage apart): the first entry's
        # C_in_block lays out the weights; entries with another C_in_block are skipped.
        self._shape_configs: dict[int, ttnn.Conv3dConfig] = {}
        shaped = [(h, b) for (k, h), b in _shape_blockings().items() if k == key]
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

        self.relu_first = relu_first
        self.norm1 = RMSNorm(
            in_channels, norm_eps=1e-8, fused_activation=None if relu_first else ttnn.UnaryOpType.SILU, **norm
        )
        self.conv1 = TurboVAEDConv3d(in_channels, out_channels, kernel_size=3, **conv)
        self.norm2 = RMSNorm(out_channels, norm_eps=1e-8, fused_activation=ttnn.UnaryOpType.SILU, **norm)
        self.conv2 = TurboVAEDConv3d(out_channels, out_channels, kernel_size=3, **conv)

        self.has_shortcut = in_channels != out_channels
        if self.has_shortcut:
            self.norm3 = RMSNorm(in_channels, norm_eps=eps, **norm)
            self.conv_shortcut = TurboVAEDConv3d(in_channels, out_channels, kernel_size=1, **conv)

        self.norm_compute_kernel_config = _hifi4(mesh_device)

    def _norm(self, norm: RMSNorm, x: ttnn.Tensor, *, relu: bool = False) -> ttnn.Tensor:
        if os.environ.get("MAGI2_VAE_NORM_FLAT", "1") == "1":
            # (B, T, H, W, C) -> (1, 1, B T H W, C) before the tile round trip: no W padding to the tile (W = 120,
            # 240 per device), same per-pixel norm over C
            shape = list(x.shape)
            x = self._norm_tiled(norm, ttnn.reshape(x, (1, 1, math.prod(shape[:-1]), shape[-1])), relu)
            return ttnn.reshape(x, shape)
        return self._norm_tiled(norm, x, relu)

    def _norm_tiled(self, norm: RMSNorm, x: ttnn.Tensor, relu: bool) -> ttnn.Tensor:
        if _norm_rm_enabled():  # the norm reads / writes ROW_MAJOR itself (tilizes in its kernel)
            return _norm_rm(norm, x, self.norm_compute_kernel_config, ttnn.UnaryOpType.RELU if relu else None)
        x = ttnn.to_layout(x, ttnn.TILE_LAYOUT)
        if relu and os.environ.get("MAGI2_VAE_RELU_FUSE", "1") == "1":
            # the ReLU inside the norm kernel (as the SiLU of the other norms): one tensor pass less; relu commutes
            # with the bf16 rounding of the output, so the values are the same
            norm.fused_activation = ttnn.UnaryOpType.RELU
            try:
                x = norm(x, compute_kernel_config=self.norm_compute_kernel_config)
            finally:
                norm.fused_activation = None
            return ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
        x = norm(x, compute_kernel_config=self.norm_compute_kernel_config)
        if relu:
            x = ttnn.relu(x)
        return ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)

    def forward(self, x_BTHWC: ttnn.Tensor, logical_h: int, logical_w: int) -> ttnn.Tensor:
        h = self._norm(self.norm1, x_BTHWC, relu=self.relu_first)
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
        self.norm_compute_kernel_config = _hifi4(mesh_device)
        # Per-call time split (seconds, summed over calls): host -> device, device (synchronized only when
        # sync_stats), device -> host, host unpatchify. Read and reset by timing tests.
        self.sync_stats = False
        self.stats: dict[str, float] = {}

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

        if _norm_rm_enabled():
            x = _norm_rm(self.norm_out, x, self.norm_compute_kernel_config)
            return self.conv_out(x, logical_h, logical_w), logical_h, logical_w
        shape = list(x.shape)
        flat = os.environ.get("MAGI2_VAE_NORM_FLAT", "1") == "1"  # as TurboVAEDResnetBlock3D._norm
        if flat:
            x = ttnn.reshape(x, (1, 1, math.prod(shape[:-1]), shape[-1]))
        x = ttnn.to_layout(x, ttnn.TILE_LAYOUT)
        x = self.norm_out(x, compute_kernel_config=self.norm_compute_kernel_config)
        x = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
        if flat:
            x = ttnn.reshape(x, shape)
        return self.conv_out(x, logical_h, logical_w), logical_h, logical_w

    def forward(
        self, z_BCTHW: torch.Tensor, *, is_first_chunk: bool = True, raw: bool = False, keep: tuple | None = None
    ) -> torch.Tensor:
        """One decoder call (one sliding-window chunk) on a de-normalised latent; returns float32 (B, 3, T', H, W).
        `raw`: the device output as downloaded instead, bf16 (B, T', H / 2, W / 2, 12), still patchified (for
        frames_uint8, which turns it into frames without float32 copies of the whole clip). `keep` (lo, hi): only
        those output frames are downloaded (with the 12-channel slice)."""
        pc = self.parallel_config
        mesh_axes = [None, None, pc.height_parallel.mesh_axis, pc.width_parallel.mesh_axis, None]
        t0 = time.time()

        x = conv_pad_in_channels(z_BCTHW.permute(0, 2, 3, 4, 1))
        x, logical_h = conv_pad_height(x, pc.height_parallel.factor)
        x, logical_w = conv_pad_width(x, pc.width_parallel.factor)
        x_tt = tensor.from_torch(
            x, device=self.mesh_device, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=self.dtype, mesh_axes=mesh_axes
        )
        t1 = time.time()

        y_tt, logical_h, logical_w = self.forward_device(x_tt, is_first_chunk, logical_h, logical_w)
        if os.environ.get("MAGI2_VAE_SLICE_OUT", "1") == "1":
            # only the valid channels (12 of the 32 conv_out writes) go to the host: same values, 2.7x fewer bytes
            b, t, h, w, _ = y_tt.shape
            c = self.out_channels * self.patch_size**2
            t_lo, t_hi = keep if keep is not None else (0, t)
            y_tt = ttnn.slice(y_tt, [0, t_lo, 0, 0, 0], [b, t_hi, h, w, c])
            t = t_hi - t_lo
            if os.environ.get("MAGI2_VAE_WIDE_OUT", "1") == "1":
                # one page per image row (w * c values) instead of one per pixel: the download is page-bound
                y_tt = ttnn.reshape(y_tt, (b, t, h, w * c))
        if self.sync_stats:
            ttnn.synchronize_device(self.mesh_device)
        t2 = time.time()

        if os.environ.get("MAGI2_VAE_DL_SPLIT") == "1":  # timing: device -> host shards, then the composition
            y_tt = ttnn.from_device(y_tt)
            self.stats["dl_device_s"] = self.stats.get("dl_device_s", 0.0) + time.time() - t2
        if os.environ.get("MAGI2_VAE_FAST_D2H", "1") == "1" and ttnn.is_tensor_storage_on_device(y_tt):
            # async DMA from all 32 devices at once, zero-copy shards, host-side concat (as the LTX decoder)
            concat = [None, None]
            concat[pc.height_parallel.mesh_axis], concat[pc.width_parallel.mesh_axis] = 2, 3
            y = tensor.fast_device_to_host(y_tt, self.mesh_device, concat)
        else:
            y = tensor.to_torch(y_tt, mesh_axes=mesh_axes[: len(y_tt.shape)], composer_device=self.mesh_device)
        if y.dim() == 4:  # wide download: (B, T, H, W * c) -> (B, T, H, W, c)
            y = y.view(y.shape[0], y.shape[1], y.shape[2], -1, self.out_channels * self.patch_size**2)
        t3 = time.time()
        y = y[:, :, :logical_h, :logical_w, : self.out_channels * self.patch_size**2]
        if not raw:
            y = _unpatchify(y.float().permute(0, 4, 1, 2, 3), self.patch_size)
        t4 = time.time()
        for k, v in (("upload_s", t1 - t0), ("device_s", t2 - t1), ("download_s", t3 - t2), ("host_s", t4 - t3)):
            self.stats[k] = self.stats.get(k, 0.0) + v
        self.stats["calls"] = self.stats.get("calls", 0) + 1
        return y

    def start_async(self, z_BCTHW: torch.Tensor, *, is_first_chunk: bool, keep: tuple | None = None):
        """forward(raw=True, keep=keep) split in two: dispatches the chunk and a non-blocking read of its (sliced,
        row-paged) output, returns `finish()` which waits for that read and returns the same raw bf16 tensor. The
        caller can dispatch the next chunk before calling finish (from another thread), so the host side of each
        download overlaps the next chunk's device work."""
        pc = self.parallel_config
        mesh_axes = [None, None, pc.height_parallel.mesh_axis, pc.width_parallel.mesh_axis, None]
        x = conv_pad_in_channels(z_BCTHW.permute(0, 2, 3, 4, 1))
        x, logical_h = conv_pad_height(x, pc.height_parallel.factor)
        x, logical_w = conv_pad_width(x, pc.width_parallel.factor)
        x_tt = tensor.from_torch(
            x, device=self.mesh_device, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=self.dtype, mesh_axes=mesh_axes
        )
        y_tt, logical_h, logical_w = self.forward_device(x_tt, is_first_chunk, logical_h, logical_w)
        b, t, h, w, _ = y_tt.shape
        c = self.out_channels * self.patch_size**2
        t_lo, t_hi = keep if keep is not None else (0, t)
        y_tt = ttnn.slice(y_tt, [0, t_lo, 0, 0, 0], [b, t_hi, h, w, c])
        y_tt = ttnn.reshape(y_tt, (b, t_hi - t_lo, h, w * c))
        u8 = device_u8_enabled()
        if u8:
            bf16_out = y_tt
            y_tt = frames_uint8_device(y_tt)
            ttnn.deallocate(bf16_out)
        mesh_coords = list(y_tt.tensor_topology().mesh_coords())
        if os.environ.get("MAGI2_VAE_CQ2_READ", "0") == "1":
            # read on command queue 1 (mesh opened with num_command_queues=2) once CQ0 has produced the output, so
            # the DMA runs alongside the next chunk's compute on CQ0
            ttnn.wait_for_event(1, ttnn.record_event(self.mesh_device, 0))
            host = y_tt.cpu(blocking=False, cq_id=1)
            event = ttnn.record_event(self.mesh_device, 1)
        else:
            host = y_tt.cpu(blocking=False)
            event = ttnn.record_event(self.mesh_device, 0)
        concat = [None, None]
        concat[pc.height_parallel.mesh_axis], concat[pc.width_parallel.mesh_axis] = 2, 3

        def finish() -> torch.Tensor:
            ttnn.event_synchronize(event)
            shards = ttnn.get_device_tensors(host)
            shape = list(shards[0].shape)
            trim = tuple(slice(0, d) for d in shape)
            parts = [tensor._to_torch_zero_copy(s)[trim] for s in shards]
            y = tensor._reassemble_2d(mesh_coords, parts, shape, tuple(self.mesh_device.shape), concat)
            y = y.view(y.shape[0], y.shape[1], y.shape[2], -1, c)
            return y[:, :, :logical_h, :logical_w]

        def finish_into(out: torch.Tensor, pool=None) -> None:
            """MAGI2_VAE_DEVICE_U8: waits for the uint8 read and writes each device's shard straight into `out`
            (T, H, W, out_channels) uint8, unpatchified (the shards' copies on `pool` when given)."""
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

        p = self.patch_size
        finish.u8 = u8
        finish.into = finish_into
        finish.device_output = y_tt  # freed with `finish`, on the caller's thread, after the read
        return finish
