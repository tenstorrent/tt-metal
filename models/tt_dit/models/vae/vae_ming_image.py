# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""VAE decoder of Ming-Image-0.2-Design (``AutoencoderKLQwenImage`` with 4 image channels, RGBA).

The architecture is the Wan 2.1 / Qwen-Image VAE run on one frame, so the decoder is ``WanVaeDecoder2D`` with 4 output
channels (``input_channels: 4`` in the checkpoint config) and the checkpoint's own keys, read from the safetensors
file (diffusers' ``AutoencoderKLWan`` does not know ``input_channels``).

The latents are unscaled with a scalar, ``latents / scaling_factor + shift_factor`` (8.0064 and 0), as in the
reference pipeline.
"""

from __future__ import annotations

import json
from functools import cache as memoize
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import ttnn
from models.tt_dit.models.vae.vae_wan_2d import WanVaeDecoder2D, _bhwc_mesh_axes, _check_divisible
from models.tt_dit.parallel.config import VaeHWParallelConfig
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.utils import cache, tensor
from models.tt_dit.utils.conv3d import _walk_conv3d_modules, conv3d_blocking_hash

# 1x3x3 conv blockings on a Blackhole Galaxy (H split 8 ways, W 4 ways), swept at a 2048x2048 output:
# (in, out) channels -> (C_in, C_out, T_out, H_out, W_out). C_in is that of the shared fallback table, so the output
# matches the fallback blocking bit for bit. Times per device, this blocking vs the fallback.
_BH_8X4_BLOCKINGS = {
    (32, 384): (32, 96, 1, 2, 32),  # conv_in: 42 vs 420 us
    (384, 384): (384, 96, 1, 8, 4),  # 267 vs 8231 us at 64x128, 111 vs 2371 us at 32x64
    (384, 192): (192, 96, 1, 16, 8),  # 521 vs 588 us at 128x256, 179 vs 182 us at 64x128
    (192, 384): (192, 96, 1, 8, 4),  # 154 vs 4515 us
    (192, 192): (192, 96, 1, 16, 2),  # 256 vs 8994 us
    (192, 96): (192, 96, 1, 16, 4),  # 473 vs 699 us
    (96, 96): (96, 96, 1, 8, 16),  # 343 vs 10314 us
    (96, 4): (96, 32, 1, 16, 16),  # conv_out (RGBA): 272 vs 4420 us
}


def _apply_conv_blockings(decoder: WanVaeDecoder2D, parallel_config: VaeHWParallelConfig) -> None:
    """Set the swept blockings on the decoder's own conv configs (each conv has its own object). Call it before the
    weights are loaded: their layout and cache key depend on C_in_block."""
    split = (parallel_config.height_parallel.factor, parallel_config.width_parallel.factor)
    if split != (8, 4) or not ttnn.device.is_blackhole():
        return
    for conv in _walk_conv3d_modules(decoder):
        blocking = _BH_8X4_BLOCKINGS.get((conv._aligned_in_channels, conv.out_channels))
        if blocking is not None and conv._kernel_3d == (1, 3, 3):
            config = conv.conv_config
            config.C_in_block, config.C_out_block, config.T_out_block, config.H_out_block, config.W_out_block = blocking


class MingVaeDecoderAdapter:
    """The Ming-Image VAE decoder: the scheduler's latents [B, 16, h, w] (still scaled by ``scaling_factor``) to RGBA
    PIL images."""

    def __init__(
        self,
        *,
        vae_dir: str | Path,
        parallel_config: VaeHWParallelConfig,
        ccl_manager: CCLManager,
    ) -> None:
        self._vae_dir = Path(vae_dir)
        self._parallel_config = parallel_config
        self._device = ccl_manager.mesh_device

        config = json.loads((self._vae_dir / "config.json").read_text())
        if config.get("latents_mean") is not None or config.get("latents_std") is not None:
            msg = "per-channel latents_mean / latents_std are not supported (Ming uses a scalar scaling factor)"
            raise ValueError(msg)
        if config.get("attn_scales"):
            msg = "attention in the up blocks (attn_scales) is not supported"
            raise ValueError(msg)
        self.z_dim: int = config["z_dim"]
        self.out_channels: int = config.get("input_channels", 3)
        self.scaling_factor: float = float(config["scaling_factor"])
        self.shift_factor: float = float(config.get("shift_factor") or 0.0)
        self.spatial_compression_ratio: int = 2 ** len(config["temperal_downsample"])

        self._decoder = WanVaeDecoder2D(
            base_dim=config["base_dim"],
            decoder_base_dim=None,
            z_dim=config["z_dim"],
            dim_mult=config["dim_mult"],
            num_res_blocks=config["num_res_blocks"],
            out_channels=self.out_channels,
            is_residual=False,
            parallel_config=parallel_config,
            device=self._device,
            ccl_manager=ccl_manager,
        )
        _apply_conv_blockings(self._decoder, parallel_config)
        cache.load_model(
            self._decoder,
            get_torch_state_dict=self._load_torch_state_dict,
            model_name="Ming-Image-0.2-Design",
            subfolder=f"vae_{conv3d_blocking_hash(self._decoder)}",
            parallel_config=parallel_config,
            mesh_shape=tuple(self._device.shape),
            mesh_device=self._device,
        )

    def _load_torch_state_dict(self) -> dict[str, torch.Tensor]:
        from safetensors.torch import load_file

        state = load_file(str(self._vae_dir / "diffusion_pytorch_model.safetensors"))
        return {k: v.float() for k, v in state.items() if not k.startswith(("encoder.", "quant_conv."))}

    def _decode_to_host(self, latents: torch.Tensor) -> torch.Tensor:
        """Scaled latents [B, z_dim, h, w] -> bf16 image [B, 8h, 8w, C]. Unscaled in fp32, decoded in bf16."""
        b, c, h, w = latents.shape
        assert c == self.z_dim, f"expected {self.z_dim} latent channels, got {c}"
        _check_divisible(self._parallel_config, latents_h=h, latents_w=w)
        z = tensor.from_torch(
            latents.permute(0, 2, 3, 1).float(),
            device=self._device,
            dtype=ttnn.float32,
            mesh_axes=_bhwc_mesh_axes(self._parallel_config),
        )
        z = ttnn.multiply(z, 1.0 / self.scaling_factor)
        if self.shift_factor != 0.0:
            z = ttnn.add(z, self.shift_factor)
        out = tensor.to_torch(self._decoder.forward(ttnn.typecast(z, ttnn.bfloat16)))
        r = self.spatial_compression_ratio
        return out.reshape(b, h * r, w * r, self.out_channels)

    @torch.no_grad()
    def decode_pil(self, latents: torch.Tensor) -> list[Image.Image]:
        """The result of ``VaeImageProcessor.postprocess``, but each bf16 value is looked up in a table of
        8-bit pixels: at 2048x2048 the processor's fp32 arithmetic takes the host about a second."""
        out = self._decode_to_host(latents)
        assert out.dtype == torch.bfloat16, out.dtype
        pixels = _bf16_pixel_table()[out.view(torch.int16).numpy().view(np.uint16)]
        return [Image.fromarray(i) for i in pixels]


@memoize
def _bf16_pixel_table() -> np.ndarray:
    """uint8[65536]: the pixel ``(x / 2 + 0.5).clamp(0, 1) * 255``, rounded, of each bf16 bit pattern x."""
    x = torch.from_numpy(np.arange(65536, dtype=np.uint16).view(np.int16)).view(torch.bfloat16).float()
    return ((x / 2 + 0.5).clamp(0, 1).numpy() * 255).round().astype(np.uint8)
