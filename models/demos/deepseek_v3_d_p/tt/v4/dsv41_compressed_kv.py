# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Local DeepSeek V4.1 compressed KV and shared index latent."""

from collections.abc import Mapping
from dataclasses import dataclass

import torch

import ttnn

from .dsv41_checkpoint import PrefillCheckpoint
from .dsv41_chunks import PrefillReplayChunk
from .dsv41_compress import CompressionPartial, pool_compression
from .dsv41_roles import PrefillRole
from .norm import TtLocalRmsNorm
from .rope import TtV41RoPE


@dataclass(frozen=True)
class CompressedKV:
    """One BF16 [rows, 512] tensor per output, both absent when no group completes.

    positions gives absolute first-token positions for both tensors. The index
    projection takes latent before RoPE. kv is the decoded Frozen device BFP4
    round trip, distinct from logical E2M1 with E4M3 scales.
    """

    positions: range
    latent: ttnn.Tensor | None
    kv: ttnn.Tensor | None
    partial: CompressionPartial | None


def _bfp4_round_trip(x: ttnn.Tensor) -> ttnn.Tensor:
    """Frozen device CKV uses nearest-even SFPU rounding, unlike the native tile packer."""
    groups = ttnn.reshape(ttnn.typecast(x, ttnn.float32), (x.shape[2] * 32, 16))
    peak = ttnn.max(ttnn.abs(groups), dim=1, keepdim=True)
    exponent = ttnn.bitwise_and(ttnn.bitcast(peak, ttnn.int32), 0x7F800000)
    # For exponent E, the three magnitude bits represent multiples of 2**(E-2).
    step = ttnn.multiply(ttnn.bitcast(exponent, ttnn.float32), 0.25)
    # Around 1.5 * 2**23 * step, adjacent FP32 values are exactly one step apart.
    bias = ttnn.multiply(step, 1.5 * 2**23)
    rounded = ttnn.subtract(ttnn.add(groups, bias), bias)
    limit = ttnn.multiply(step, 7.0)
    clipped = ttnn.maximum(ttnn.minimum(rounded, limit), ttnn.neg(limit))
    return ttnn.reshape(ttnn.typecast(clipped, ttnn.bfloat16), tuple(x.shape))


class TtCompressedKV:
    def __init__(
        self, device: ttnn.MeshDevice, checkpoint: PrefillCheckpoint, role: PrefillRole, text_config: Mapping
    ) -> None:
        if not role.writes_compressed_kv:
            raise ValueError("Expected a compressed KV source layer")
        self.device = device
        self.ratio = role.compress_ratio
        self.theta = text_config["compress_rope_theta"]
        self.scaling = text_config["rope_scaling"]
        prefix = f"layers.{role.layer_id}.attn.compressor."
        names = [prefix + "wkv.weight", prefix + "norm.weight"]
        if self.ratio == 2:
            names.append(prefix + "wgate.weight")
        weights = checkpoint.load(*names)

        def projection(key: str) -> ttnn.Tensor:
            weight = weights[prefix + key]
            if weight.shape != (512, 5120):
                raise ValueError("Expected compressor weight [512, 5120]")
            return ttnn.from_torch(weight.T.contiguous(), device=device, layout=ttnn.TILE_LAYOUT)

        self.wkv = projection("wkv.weight")
        self.wgate = projection("wgate.weight") if self.ratio == 2 else None
        self.norm = TtLocalRmsNorm(device, weight=weights[prefix + "norm.weight"], norm_eps=text_config["rms_norm_eps"])
        self.compute = ttnn.types.BlackholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
        )

    def replay(self, x: ttnn.Tensor, chunk: PrefillReplayChunk) -> CompressedKV:
        """Consume padded attn_norm, skipping protected rows and retaining a writable odd tail."""
        if x.shape != (chunk.chunk_size, 5120):
            raise ValueError("Expected one padded chunk of attn_norm")
        writes = chunk.history_writes(self.ratio)
        end = chunk.chunk.actual_end
        if writes.start >= end:
            return CompressedKV(writes, None, None, None)
        offset = chunk.chunk.actual_start
        return self.forward(x[writes.start - offset : end - offset, :], start=writes.start)

    def forward(self, x: ttnn.Tensor, *, start: int, partial: CompressionPartial | None = None) -> CompressedKV:
        """Consume consecutive writable attn_norm rows. Carry partial across fragments of the same sequence."""
        if (
            len(x.shape) != 2
            or x.shape[1] != 5120
            or not x.shape[0]
            or x.dtype != ttnn.bfloat16
            or x.layout != ttnn.TILE_LAYOUT
        ):
            raise ValueError("Expected nonempty tiled BF16 attn_norm [tokens, 5120]")
        values = ttnn.matmul(x, self.wkv, dtype=ttnn.float32, compute_kernel_config=self.compute)
        gates = None
        if self.wgate is not None:
            gates = ttnn.matmul(x, self.wgate, dtype=ttnn.float32, compute_kernel_config=self.compute)
        result = pool_compression(values, gates, start=start, ratio=self.ratio, partial=partial)
        if result.pooled is None:
            return CompressedKV(result.positions, None, None, result.partial)

        latent = self.norm(ttnn.typecast(result.pooled, ttnn.bfloat16))
        rope = TtV41RoPE(self.device, torch.tensor(result.positions), theta=self.theta, scaling=self.scaling)
        rows = len(result.positions)
        rotated = rope.forward(ttnn.reshape(latent, (1, 1, rows, 512)))
        kv = _bfp4_round_trip(rotated)
        return CompressedKV(result.positions, latent, ttnn.reshape(kv, (rows, 512)), result.partial)
