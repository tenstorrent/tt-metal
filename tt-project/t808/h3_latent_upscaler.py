# SPDX-License-Identifier: MIT
"""The published learned H3 x2 latent upscaler (3D conv v1), in torch for the host CPU.

Weights: LBH-123-AI/Minimax_h3_latent_Upscaler on Hugging Face (Apache-2.0), file
minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors. The network is
written here from reading nodes/minimax_h3_latent_upscaler_3d.py of
https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler (MIT, notice below): the same layer names, so the
file loads strictly, and the same time chunking as that node's default. None of that repository's code is imported
or run, and weights load with safetensors only.

The node normalizes its input before the network, (x - mean) / std with the H3 VAE's per-channel statistics, and
de-normalizes the output. forward() does the same to the latents of tt_dit's H3 pipeline, although that pipeline
already denoises in a normalized space with the same 24 means and stds (models/minimax-h3/vae/config.json): measured
on a saved low-res latent at x2 (test_h3_latent_upscaler.py), the output pooled back to the input's size tracks the
input only with the node's normalization applied once more; on the latent as it is the network gives PCC 0.13 and
6.7 times the input's spread. A pass at scale 1.0 (diag808b.py: PCC 0.944 against 0.171) points the same way, but
the node itself never runs the network at scale 1.0, so that one is a hint, not the proof.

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
# the node's LATENTS_MEAN and LATENTS_STD (the H3 VAE's per-channel latent statistics)
LATENTS_MEAN = [
    0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
    -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
    -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
    -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
    -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
    -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264,
]  # fmt: skip
LATENTS_STD = [
    1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037,
    1.5636216402053833, 2.194143533706665, 0.9653137922286987, 1.0569885969161987,
    0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
    0.7996809482574463, 0.44988900423049927, 0.7197399735450745, 0.6936293244361877,
    2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264,
    3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523,
]  # fmt: skip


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
        """The H3 pipeline's latents (B, 24, T, H, W) -> (B, 24, T, scale*H, scale*W), in the same space.

        The node's normalization goes around the network (see the module docstring). More than 32 frames run as
        the node runs them by default: chunks of 32 frames, each widened by 5 frames on both sides for its output
        and by 10 more frames of input before it (the clip's ends padded by repeating the end frame), the widened
        outputs cross-faded where they overlap.
        """
        mean = x.new_tensor(LATENTS_MEAN).view(1, -1, 1, 1, 1)
        std = x.new_tensor(LATENTS_STD).view(1, -1, 1, 1, 1)
        return self._chunked((x - mean) / std, scale) * std + mean

    def _chunked(self, x: torch.Tensor, scale: float) -> torch.Tensor:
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
