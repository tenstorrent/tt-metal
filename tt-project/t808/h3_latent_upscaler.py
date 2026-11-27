# SPDX-License-Identifier: MIT
"""The published learned H3 x2 latent upscaler (3D conv v1), in torch for the host CPU.

Weights: LBH-123-AI/Minimax_h3_latent_Upscaler on Hugging Face (Apache-2.0), file
minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors. The network is
written here from reading nodes/minimax_h3_latent_upscaler_3d.py of
https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler (MIT, notice below): the same layer names, so the
file loads strictly, and the same time chunking as that node's default. None of that repository's code is imported
or run, and weights load with safetensors only.

The network works on normalized latents ((raw - mean) / std with the H3 VAE's per-channel statistics; the node
normalizes before it and de-normalizes after it). tt_dit's H3 pipeline denoises in that same normalized space
(models/minimax-h3/vae/config.json holds the same 24 means and stds), so its latents go in and come out as they are.

Shape: (B, 24, T, H, W) -> (B, 24, T, 2H, 2W); only height and width grow.

MIT License

Copyright (c) 2026 LBH-123-AI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

CHANNELS = 512
LATENT_CHANNELS = 24
BLOCKS = 12  # residual blocks before the resize, and again after it
EMBED = 64
TEMPORAL_KERNEL = 5
CHUNK = 32  # latent frames per time chunk, as the node's default


class ResBlock(nn.Module):
    """GroupNorm, SiLU, 3x3x3 conv, a scale and shift from the scale-factor embedding, SiLU, 3x3x3 conv, plus x."""

    def __init__(self) -> None:
        super().__init__()
        self.in_layers = nn.Sequential(nn.GroupNorm(32, CHANNELS), nn.SiLU(), nn.Conv3d(CHANNELS, CHANNELS, 3, padding=1))
        self.emb_layers = nn.Sequential(nn.SiLU(), nn.Linear(EMBED, 2 * CHANNELS))
        self.out_norm = nn.GroupNorm(32, CHANNELS)
        # index 1 is the training-time dropout: it has no weights, the conv keeps the file's index 2
        self.out_layers = nn.Sequential(nn.SiLU(), nn.Identity(), nn.Conv3d(CHANNELS, CHANNELS, 3, padding=1))

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.in_layers(x)
        scale, shift = self.emb_layers(emb)[:, :, None, None, None].chunk(2, dim=1)
        return x + self.out_layers(self.out_norm(h) * (1 + scale) + shift)


class TemporalConv(nn.Module):
    """GroupNorm, SiLU, a depthwise conv over 5 frames, a 1x1x1 conv, plus x."""

    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(32, CHANNELS)
        self.dwconv = nn.Conv3d(
            CHANNELS, CHANNELS, (TEMPORAL_KERNEL, 1, 1), padding=(TEMPORAL_KERNEL // 2, 0, 0), groups=CHANNELS
        )
        self.pwconv = nn.Conv3d(CHANNELS, CHANNELS, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pwconv(self.dwconv(F.silu(self.norm(x))))


def _half() -> nn.ModuleList:
    """12 residual blocks, a temporal conv after every second one (the file's indices 1, 4, 7, ...)."""
    layers = []
    for b in range(BLOCKS):
        layers.append(ResBlock())
        if b % 2 == 0:
            layers.append(TemporalConv())
    return nn.ModuleList(layers)


class H3LatentUpscaler(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv_in = nn.Conv3d(LATENT_CHANNELS, CHANNELS, 3, padding=1)
        self.embed = nn.Sequential(nn.Linear(1, EMBED), nn.SiLU(), nn.Linear(EMBED, EMBED))
        self.in_blocks = _half()
        self.out_blocks = _half()
        self.norm_out = nn.GroupNorm(32, CHANNELS)
        self.conv_out = nn.Conv3d(CHANNELS, LATENT_CHANNELS, 3, padding=1)

    def forward_segment(self, x: torch.Tensor, scale: float) -> torch.Tensor:
        """One pass over a run of frames: blocks at the input size, a trilinear resize, blocks at the output size."""
        emb = self.embed(torch.tensor([[scale - 1.0]], dtype=x.dtype))
        size = (x.shape[2], round(x.shape[3] * scale), round(x.shape[4] * scale))
        x = self.conv_in(x)
        for block in self.in_blocks:
            x = block(x, emb) if isinstance(block, ResBlock) else block(x)
        x = F.interpolate(x, size=size, mode="trilinear", align_corners=False)
        for block in self.out_blocks:
            x = block(x, emb) if isinstance(block, ResBlock) else block(x)
        return self.conv_out(F.silu(self.norm_out(x)))

    @torch.inference_mode()
    def forward(self, x: torch.Tensor, scale: float = 2.0) -> torch.Tensor:
        """Normalized latents (B, 24, T, H, W) -> (B, 24, T, scale*H, scale*W).

        More than 32 frames run as the node runs them by default: chunks of 32 frames, each widened by 5 frames
        on both sides for its output and by 10 more frames of input before it (the clip's ends padded by
        repeating the end frame), the widened outputs cross-faded where they overlap.
        """
        frames = x.shape[2]
        if frames <= CHUNK:
            return self.forward_segment(x, scale)
        lap = TEMPORAL_KERNEL
        padded = F.pad(x, (0, 0, 0, 0, lap, lap), mode="replicate")  # frame f sits at index f + lap
        out = x.new_zeros(*x.shape[:3], round(x.shape[3] * scale), round(x.shape[4] * scale))
        weight_sum = x.new_zeros(frames)
        for start in range(0, frames, CHUNK):
            end = min(frames, start + CHUNK)
            out_start, out_end = max(0, start - lap), min(frames, end + lap)
            lo = max(0, out_start - lap)  # in `padded`: the input reaches 2 * lap frames before out_start
            seg = self.forward_segment(padded[:, :, lo : out_end + lap].contiguous(), scale)
            first = out_start + lap - lo
            weight = x.new_ones(out_end - out_start)
            head, tail = start - out_start, out_end - end  # the frames this chunk shares with its neighbours
            if head:
                weight[:head] = torch.arange(1, head + 1, dtype=x.dtype) / (head + 1)
            if tail:
                weight[-tail:] = torch.arange(tail, 0, -1, dtype=x.dtype) / (tail + 1)
            out[:, :, out_start:out_end] += seg[:, :, first : first + out_end - out_start] * weight[:, None, None]
            weight_sum[out_start:out_end] += weight
        return out / weight_sum[:, None, None]


def load_upscaler(path: str) -> H3LatentUpscaler:
    """The network in float32 on the CPU, weights read with safetensors (the file stores bfloat16)."""
    model = H3LatentUpscaler()
    model.load_state_dict({k: v.float() for k, v in load_file(path).items()}, strict=True)
    return model.eval().requires_grad_(False)
