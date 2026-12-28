# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""VAE decoder of Ming-Image-0.2-Design (``AutoencoderKLQwenImage`` with 4 image channels, RGBA).

The architecture is the Wan 2.1 / Qwen-Image VAE run on one frame, so the decoder is ``WanVaeDecoder2D`` with 4 output
channels (``input_channels: 4`` in the checkpoint config) and the checkpoint's own keys, read from the safetensors
file (diffusers' ``AutoencoderKLWan`` does not know ``input_channels``).

The latents are unscaled with the scalar ``latents / scaling_factor + shift_factor`` (8.0064 and 0; the config
has no per-channel latents_mean / latents_std), as in the reference pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import ttnn
from models.tt_dit.models.vae.vae_wan_2d import WanVaeDecoder2D, _bhwc_mesh_axes, _check_divisible
from models.tt_dit.parallel.config import VaeHWParallelConfig
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.utils import cache, tensor
from models.tt_dit.utils.conv3d import conv3d_blocking_hash


class MingVaeDecoderAdapter:
    """Torch-in, torch-out decoder for the Ming-Image VAE.

    ``decode`` takes the scheduler's latents [B, 16, h, w] (BCHW, fp32, still scaled by ``scaling_factor``) and
    returns the image [B, 4, 8h, 8w] (RGBA, fp32 values in [-1, 1]), like ``vae.decode`` after the reference
    pipeline's unscale. ``decode_pil`` returns the PIL images of the reference ``VaeImageProcessor``.
    """

    def __init__(
        self,
        *,
        vae_dir: str | Path,
        parallel_config: VaeHWParallelConfig,
        ccl_manager: CCLManager,
        model_name: str = "Ming-Image-0.2-Design",
    ) -> None:
        self._vae_dir = Path(vae_dir)
        self._parallel_config = parallel_config
        self._ccl_manager = ccl_manager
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
        cache.load_model(
            self._decoder,
            get_torch_state_dict=self._load_torch_state_dict,
            model_name=model_name,
            subfolder=f"vae_{conv3d_blocking_hash(self._decoder)}",
            parallel_config=parallel_config,
            mesh_shape=tuple(self._device.shape),
            mesh_device=self._device,
        )

    def _load_torch_state_dict(self) -> dict[str, torch.Tensor]:
        from safetensors.torch import load_file

        state = load_file(str(self._vae_dir / "diffusion_pytorch_model.safetensors"))
        return {k: v.float() for k, v in state.items() if not k.startswith(("encoder.", "quant_conv."))}

    @property
    def latents_mesh_axes(self) -> list[int | None]:
        return _bhwc_mesh_axes(self._parallel_config)

    def decode_device(self, tt_latents: ttnn.Tensor) -> ttnn.Tensor:
        """Scaled latents [B, h, w, z_dim] (fp32 tile, sharded on H and W as ``latents_mesh_axes``) -> image
        [B, 8h, 8w * C] row-major bf16, replicated on every device. Unscaled in fp32, then decoded in bf16."""
        z = ttnn.multiply(tt_latents, 1.0 / self.scaling_factor)
        if self.shift_factor != 0.0:
            z = ttnn.add(z, self.shift_factor)
        return self._decoder.forward(ttnn.typecast(z, ttnn.bfloat16))

    def _decode_to_host(self, latents: torch.Tensor) -> torch.Tensor:
        """Scaled latents [B, z_dim, h, w] -> bf16 image [B, 8h, 8w, C] (BHWC)."""
        b, c, h, w = latents.shape
        assert c == self.z_dim, f"expected {self.z_dim} latent channels, got {c}"
        _check_divisible(self._parallel_config, latents_h=h, latents_w=w)
        tt_latents = tensor.from_torch(
            latents.permute(0, 2, 3, 1).float(),
            device=self._device,
            dtype=ttnn.float32,
            mesh_axes=self.latents_mesh_axes,
        )
        out = tensor.to_torch(self.decode_device(tt_latents))
        r = self.spatial_compression_ratio
        return out.reshape(b, h * r, w * r, self.out_channels)

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Scaled latents [B, z_dim, h, w] (torch, as the scheduler returns them) -> image [B, C, 8h, 8w] fp32 in
        [-1, 1]."""
        return self._decode_to_host(latents).float().permute(0, 3, 1, 2)

    @torch.no_grad()
    def decode_pil(self, latents: torch.Tensor) -> list[Image.Image]:
        """``VaeImageProcessor.postprocess(decode(latents), "pil")``: each bf16 value maps to its 8-bit pixel through
        a 65536-entry table built with the postprocess arithmetic, without an fp32 image on the host."""
        out = self._decode_to_host(latents)
        assert out.dtype == torch.bfloat16, out.dtype
        pixels = _bf16_pixel_table()[out.view(torch.int16).numpy().view(np.uint16)]
        return [Image.fromarray(i) for i in pixels]


_PIXEL_TABLE = None


def _bf16_pixel_table() -> np.ndarray:
    """uint8[65536]: the pixel ``(x / 2 + 0.5).clamp(0, 1) * 255``, rounded, of each bf16 bit pattern x."""
    global _PIXEL_TABLE
    if _PIXEL_TABLE is None:
        x = torch.from_numpy(np.arange(65536, dtype=np.uint16).view(np.int16)).view(torch.bfloat16).float()
        x = (x / 2 + 0.5).clamp(0, 1).numpy()
        _PIXEL_TABLE = (x * 255).round().astype(np.uint8)
    return _PIXEL_TABLE
