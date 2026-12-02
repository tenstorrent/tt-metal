# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Krea-2 text-to-image pipeline on one BH Galaxy (4, 8), following the reference sampler
(models/tt_dit/reference/krea2/sampling.py `sample`): text encoder -> text fusion -> DiT with Euler
flow-matching steps -> VAE decode.

- Text encoder (Qwen3-VL-4B, 12 taps): TP on `tp_axis`, compact path (valid tokens only).
- Text fusion: replicated, once per prompt.
- DiT: TP on `tp_axis` x SP on `sp_axis`. The valid text tokens (prompt and suffix) go first: every
  text token sits at RoPE position (0, 0, 0) and padded keys are masked, so their order does not
  change the result.
- Euler update and latent noise on the host in bf16, as the reference.
- VAE: the Wan 2D decoder (Qwen-Image VAE), latent height on `sp_axis`, width on `tp_axis`.

Weights: a local copy of the Krea-2-Turbo repo (turbo.safetensors, text_encoder/, tokenizer/,
vae/). Set TT_DIT_CACHE_DIR to cache the converted DiT and fusion weights.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import torch
from loguru import logger
from PIL import Image

import ttnn

from ...encoders.qwen3vl.loader_krea2 import Krea2TextEncoder
from ...models.transformers.krea2.text_fusion_krea2 import KreaTextFusion
from ...models.transformers.krea2.transformer_krea2 import KreaTransformer
from ...models.vae.vae_wan_2d import WanVaeDecoder2DAdapter
from ...parallel.config import DiTParallelConfig, ParallelFactor, VaeHWParallelConfig
from ...parallel.manager import CCLManager
from ...utils import cache, tensor

CHECKPOINT = "turbo.safetensors"
FUSION_PREFIX = "txtfusion."
TEXT_LEN = 512
LATENT_CHANNELS = 16
VAE_COMPRESSION = 8
PATCH = 2


def timesteps(steps: int, mu: float) -> list[float]:
    """Reference `timesteps` with a constant shift `mu` (t: 1 -> 0, steps + 1 values)."""
    ts = torch.linspace(1, 0, steps + 1)
    return (math.exp(mu) / (math.exp(mu) + (1.0 / ts - 1.0))).tolist()


def patchify(latent: torch.Tensor) -> torch.Tensor:
    """[1, c, h, w] -> [1, (h/2)(w/2), c*2*2], reference order `b (h w) (c ph pw)`."""
    b, c, h, w = latent.shape
    x = latent.reshape(b, c, h // PATCH, PATCH, w // PATCH, PATCH)
    return x.permute(0, 2, 4, 1, 3, 5).reshape(b, (h // PATCH) * (w // PATCH), c * PATCH * PATCH)


def unpatchify(x: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Inverse of `patchify` for a latent of h x w."""
    b = x.shape[0]
    x = x.reshape(b, h // PATCH, w // PATCH, LATENT_CHANNELS, PATCH, PATCH)
    return x.permute(0, 3, 1, 4, 2, 5).reshape(b, LATENT_CHANNELS, h, w)


def _load_safetensors(path: Path, *, keep) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as f:
        return {k: f.get_tensor(k).bfloat16() for k in f.keys() if keep(k)}


class Krea2Pipeline:
    def __init__(
        self,
        *,
        mesh_device: ttnn.MeshDevice,
        weights_dir: str | Path,
        sp_axis: int = 1,
        tp_axis: int = 0,
        num_links: int = 2,
    ) -> None:
        self.mesh_device = mesh_device
        self.sp_axis = sp_axis
        self.tp_axis = tp_axis
        weights_dir = Path(weights_dir)
        checkpoint = weights_dir / CHECKPOINT
        shape = tuple(mesh_device.shape)
        self.parallel_config = DiTParallelConfig(
            cfg_parallel=ParallelFactor(factor=1, mesh_axis=0),
            tensor_parallel=ParallelFactor(factor=shape[tp_axis], mesh_axis=tp_axis),
            sequence_parallel=ParallelFactor(factor=shape[sp_axis], mesh_axis=sp_axis),
        )
        self.ccl_manager = CCLManager(mesh_device, num_links=num_links, topology=ttnn.Topology.Ring)
        model_name = f"krea2_{cache.checkpoint_id(checkpoint)}"
        self.load_s = {}

        start = time.perf_counter()
        self.text_encoder = Krea2TextEncoder(
            weights_dir, mesh_device=mesh_device, tp_axis=tp_axis, ccl_manager=self.ccl_manager
        )
        self.load_s["text_encoder"] = time.perf_counter() - start

        start = time.perf_counter()
        self.text_fusion = KreaTextFusion(mesh_device=mesh_device)
        cache.load_model(
            self.text_fusion,
            model_name=model_name,
            subfolder="text_fusion",
            parallel_config=self.parallel_config,
            mesh_shape=shape,
            mesh_device=mesh_device,
            get_torch_state_dict=lambda: {
                k[len(FUSION_PREFIX) :]: v
                for k, v in _load_safetensors(checkpoint, keep=lambda k: k.startswith(FUSION_PREFIX)).items()
            },
        )
        self.load_s["text_fusion"] = time.perf_counter() - start

        start = time.perf_counter()
        self.transformer = KreaTransformer(
            mesh_device=mesh_device, ccl_manager=self.ccl_manager, parallel_config=self.parallel_config
        )
        cache.load_model(
            self.transformer,
            model_name=model_name,
            subfolder="transformer",
            parallel_config=self.parallel_config,
            mesh_shape=shape,
            mesh_device=mesh_device,
            get_torch_state_dict=lambda: _load_safetensors(checkpoint, keep=lambda k: not k.startswith(FUSION_PREFIX)),
        )
        self.load_s["transformer"] = time.perf_counter() - start

        start = time.perf_counter()
        self.vae = WanVaeDecoder2DAdapter(
            checkpoint_name=str(weights_dir),
            parallel_config=VaeHWParallelConfig.from_axes(mesh_device, h_axis=sp_axis, w_axis=tp_axis),
            ccl_manager=CCLManager(mesh_device, num_links=num_links, topology=ttnn.Topology.Linear),
            use_torch=False,
        )
        self.load_s["vae"] = time.perf_counter() - start
        logger.info(f"load times (s): { {k: round(v, 1) for k, v in self.load_s.items()} }")

    def encode_prompt(self, prompt: str) -> tuple[ttnn.Tensor, int]:
        """Prompt -> DiT text embedding (embed_context output) with the valid tokens first, and their count."""
        taps, mask = self.text_encoder.encode([prompt], compact=True)  # [1, 512, 12, 2560], [1, 512]
        tt_taps = tensor.from_torch(taps.bfloat16(), device=self.mesh_device, mesh_axes=[None] * 4)
        fused = self.text_fusion(tt_taps, mask=mask[0])  # [1, 512, 2560], reference order
        ttnn.deallocate(tt_taps)
        fused = ttnn.to_torch(ttnn.get_device_tensors(fused)[0]).reshape(1, TEXT_LEN, -1)
        keep = mask[0].bool()
        order = torch.cat([keep.nonzero().flatten(), (~keep).nonzero().flatten()])
        tt_context = tensor.from_torch(fused[:, order], device=self.mesh_device, mesh_axes=[None] * 3)
        return self.transformer.embed_context(tt_context), int(keep.sum())

    def __call__(
        self,
        prompt: str,
        *,
        width: int = 2048,
        height: int = 2048,
        steps: int = 8,
        mu: float = 1.15,
        seed: int = 0,
    ) -> tuple[Image.Image, dict[str, float]]:
        """Reference `sample` with guidance 0 (CFG off) and a constant shift `mu`. Returns the image and
        host-side wall times in seconds."""
        align = VAE_COMPRESSION * PATCH
        assert width % align == 0 and height % align == 0, f"width and height must be multiples of {align}"
        lh, lw = height // VAE_COMPRESSION, width // VAE_COMPRESSION
        image_len = (lh // PATCH) * (lw // PATCH)
        times = {}
        dit = self.transformer

        start = time.perf_counter()
        txt, valid_text = self.encode_prompt(prompt)
        tt_txt = dit.place_text(txt, valid_text=valid_text, image_len=image_len)
        ttnn.deallocate(txt)
        tt_mask = dit.image_mask(valid_text=valid_text, text_len=TEXT_LEN, image_len=image_len)
        pos = KreaTransformer.positions(TEXT_LEN, lh // PATCH, lw // PATCH)
        tt_cos, tt_sin = dit.place_rope(pos, valid_text=valid_text, text_len=TEXT_LEN)
        times["encode"] = time.perf_counter() - start

        generator = torch.Generator().manual_seed(seed)
        noise = torch.randn(1, LATENT_CHANNELS, lh, lw, dtype=torch.bfloat16, generator=generator)
        x = patchify(noise)  # bf16, as the reference
        ts = timesteps(steps, mu)

        start = time.perf_counter()
        for i, (tcurr, tprev) in enumerate(zip(ts[:-1], ts[1:])):
            step_start = time.perf_counter()
            t = torch.tensor([tcurr], dtype=torch.bfloat16).item()  # the reference passes t in bf16
            tt_temb = tensor.from_torch(
                KreaTransformer.timestep_embedding(t), device=self.mesh_device, mesh_axes=[None] * 3
            )
            tt_img = dit.place_image(x, valid_text=valid_text, text_len=TEXT_LEN)
            out = dit(
                img=tt_img, txt=tt_txt, image_mask=tt_mask, temb=tt_temb, cos=tt_cos, sin=tt_sin,
                logical_n=valid_text + image_len,
            )  # fmt: skip
            v = tensor.to_torch(out, mesh_axes=[None, self.sp_axis, None])[:, valid_text : valid_text + image_len]
            for tt in (out, tt_img, tt_temb):
                ttnn.deallocate(tt)
            x = x + (tprev - tcurr) * v.bfloat16()
            logger.info(f"step {i + 1}/{steps} t={tcurr:.4f} {time.perf_counter() - step_start:.2f} s")
        times["denoise"] = time.perf_counter() - start

        start = time.perf_counter()
        latent = unpatchify(x, lh, lw)
        decoded = self.vae.decode(latent.permute(0, 2, 3, 1).float(), traced=False)  # [1, 3, H, W]
        img = decoded.float().clamp(-1, 1) * 0.5 + 0.5
        img = (img[0].permute(1, 2, 0) * 255.0).byte().numpy()
        times["decode"] = time.perf_counter() - start
        for tt in (tt_txt, tt_mask, tt_cos, tt_sin):
            ttnn.deallocate(tt)
        return Image.fromarray(img), times
