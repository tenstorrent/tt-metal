# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""VAE decoder of Ming-Image-0.2-Design (``AutoencoderKLQwenImage`` with 4 image channels, RGBA).

The architecture is the Wan 2.1 / Qwen-Image VAE run on one frame, so the decoder is ``WanVaeDecoder2D`` with
two changes:

- 4 output channels (``input_channels: 4`` in the checkpoint config) and the checkpoint's own keys, read from
  the safetensors file (diffusers' ``AutoencoderKLWan`` does not know ``input_channels``).
- the mid-block attention (one head of 384 over all h * w latent tokens, 65536 at 2048x2048) computes only each
  device's own query rows (its spatial shard) against the all-gathered keys and values, with fp32 scores
  (``dense_attention_fp32``): ttnn SDPA drifts 5-10% over 65536 keys.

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
from models.tt_dit.layers.linear import ColParallelLinear, Linear, RowParallelLinear
from models.tt_dit.layers.module import ModuleList
from models.tt_dit.models.transformers.ming_image.ops import dense_attention_fp32
from models.tt_dit.models.vae.vae import VaeAttention, VaeContext, VaeNormDesc, VaeNormDescRms, VaeRmsNorm
from models.tt_dit.models.vae.vae_wan_2d import WanVaeDecoder2D, _bhwc_mesh_axes, _check_divisible
from models.tt_dit.parallel.config import VaeHWParallelConfig
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.utils import cache, tensor
from models.tt_dit.utils.conv3d import conv3d_blocking_hash

# fp32 scores for 512 queries x 65536 keys are 128 MB per device.
_QUERY_SLAB = 512


def _hifi4(device: ttnn.MeshDevice) -> ttnn.DeviceComputeKernelConfig:
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


class MingVaeAttention(VaeAttention):
    """Single-head mid-block attention with local queries and fp32 scores.

    Each device normalizes and projects only its own spatial shard of tokens; k and v are then all-gathered over
    the H and W mesh axes. Attention is invariant to the order of the keys as long as k and v share it, so the
    gathered (shard-major) order needs no reordering, and the output rows are the device's own tokens, so no
    re-partition is needed either.
    """

    def __init__(self, *, num_channels: int, norm: VaeNormDesc, ctx: VaeContext) -> None:
        if ctx.tp_axis is not None:
            msg = "MingVaeAttention supports spatial parallelism only (tp_axis None)"
            raise ValueError(msg)
        super().__init__(num_channels=num_channels, norm=norm, ctx=ctx)
        # The projections are small next to the attention; keep them at full precision.
        self._mm_compute_kernel_config = _hifi4(ctx.device)

    def forward(self, x: ttnn.Tensor) -> ttnn.Tensor:
        identity = x
        n, h_local, w_local, c = x.shape

        x = ttnn.reshape(x, [n, 1, h_local * w_local, c])
        x = self.norm.forward(x)
        q, k, v = self.to_qkv.forward(x, compute_kernel_config=self._mm_compute_kernel_config)
        del x

        ctx = self._ctx
        for factor, axis in ((ctx.h_factor, ctx.h_mesh_axis), (ctx.w_factor, ctx.w_mesh_axis)):
            if factor > 1:
                k = ctx.ccl_manager.all_gather(k, dim=2, mesh_axis=axis, use_hyperparams=True)
                v = ctx.ccl_manager.all_gather(v, dim=2, mesh_axis=axis, use_hyperparams=True)

        rows = q.shape[2]
        if rows <= _QUERY_SLAB:
            out = dense_attention_fp32(q, k, v)
        else:
            slabs = [
                dense_attention_fp32(ttnn.slice(q, [0, 0, i, 0], [n, 1, min(i + _QUERY_SLAB, rows), c]), k, v)
                for i in range(0, rows, _QUERY_SLAB)
            ]
            out = ttnn.concat(slabs, dim=2)
            for s in slabs:
                ttnn.deallocate(s)
        ttnn.deallocate(k)
        ttnn.deallocate(v)

        out = self.to_out.forward(out, compute_kernel_config=self._mm_compute_kernel_config)
        return ttnn.reshape(out, [n, h_local, w_local, c]) + identity


class MingVaeDecoder2D(WanVaeDecoder2D):
    """``WanVaeDecoder2D`` (Wan 2.1 layout) with the local-query fp32 mid-block attention, and the RMS norms and
    1x1 linears (conv shortcuts, post_quant_conv) at HiFi4 with fp32 accumulation like the convs (their defaults
    are approximate math without fp32 accumulation, and HiFi2)."""

    def __init__(
        self,
        *,
        base_dim: int,
        z_dim: int,
        dim_mult: list[int],
        num_res_blocks: int,
        out_channels: int,
        parallel_config: VaeHWParallelConfig,
        device: ttnn.MeshDevice,
        ccl_manager: CCLManager | None,
    ) -> None:
        super().__init__(
            base_dim=base_dim,
            decoder_base_dim=None,
            z_dim=z_dim,
            dim_mult=dim_mult,
            num_res_blocks=num_res_blocks,
            out_channels=out_channels,
            is_residual=False,
            parallel_config=parallel_config,
            device=device,
            ccl_manager=ccl_manager,
        )
        self.mid_block.attentions = ModuleList(
            [MingVaeAttention(num_channels=base_dim * dim_mult[-1], norm=VaeNormDescRms(eps=1e-12), ctx=self._ctx)]
        )
        ckc = _hifi4(device)
        for m in self._all_modules():
            if isinstance(m, VaeRmsNorm):
                m.compute_kernel_config = ckc
            elif isinstance(m, (Linear, ColParallelLinear, RowParallelLinear)):
                m.compute_config = ckc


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

        self._decoder = MingVaeDecoder2D(
            base_dim=config["base_dim"],
            z_dim=config["z_dim"],
            dim_mult=config["dim_mult"],
            num_res_blocks=config["num_res_blocks"],
            out_channels=self.out_channels,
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
