# SPDX-FileCopyrightText: Copyright (c) 2026 Krea AI
# SPDX-License-Identifier: Apache-2.0
#
# From https://github.com/krea-ai/krea-2 (autoencoder.py) @ db3984f, Apache-2.0. Changed by
# Tenstorrent: the VAE path is a parameter (default as upstream).

import torch
from einops import rearrange
from torch import Tensor, nn


class QwenAutoencoder(nn.Module):
    """qwen-ae-f8-16c: the Qwen-Image VAE (f8, 16 latent channels)."""

    def __init__(self, path: str = "Qwen/Qwen-Image", subfolder: str | None = "vae"):
        super().__init__()
        from diffusers import AutoencoderKLQwenImage

        self.ae = AutoencoderKLQwenImage.from_pretrained(path, subfolder=subfolder)
        self.compression = 8
        self.channels = 16
        self.register_buffer("latents_mean", torch.tensor(self.ae.latents_mean).view(1, -1, 1, 1, 1))
        self.register_buffer("latents_std", torch.tensor(self.ae.latents_std).view(1, -1, 1, 1, 1))

    def decode(self, x: Tensor) -> Tensor:
        x = rearrange(x, "b c h w -> b c 1 h w")
        x = (x * self.latents_std) + self.latents_mean
        return rearrange(self.ae.decode(x).sample, "b c 1 h w -> b c h w")
