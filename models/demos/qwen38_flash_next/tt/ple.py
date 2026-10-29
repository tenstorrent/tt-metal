# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8 Flash-Next PLE on TTNN.

Input/output: [1, 1, N, hc_count * hidden_size] TILE on a TTNN mesh.
N-gram embedding lookup is deliberately external: pass its [1,1,N,ple_embed_dim]
TTNN tensor as ``ngram_embeddings``. This module never loads the ~102 GB table.

Weights are HF names relative to ``layers.<layer>.ple.``. This implementation
uses replicated weights, a device-side 4-tap dilated depthwise convolution and
an optional persistent device-side decode history. It is a functional baseline,
not an optimized Galaxy tensor-parallel implementation.
"""
from dataclasses import dataclass
from pathlib import Path

import torch

import ttnn
from models.demos.qwen38_flash_next.sim import PACKER_L1_ACC

COMPUTE_HIFI4 = ttnn.types.BlackholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi4,
    math_approx_mode=False,
    fp32_dest_acc_en=True,
    packer_l1_acc=PACKER_L1_ACC,
)


@dataclass(frozen=True)
class PLEConfig:
    hidden: int
    hc_count: int = 4
    embed_dim: int = 2560
    conv_kernel_size: int = 4
    conv_dilation: int = 3
    eps: float = 1e-6

    @property
    def channels(self):
        return self.hidden * self.hc_count

    @property
    def history_len(self):
        return (self.conv_kernel_size - 1) * self.conv_dilation

    @classmethod
    def from_args(cls, args):
        return cls(
            hidden=getattr(args, "dim", getattr(args, "hidden_size", None)),
            hc_count=getattr(args, "hc_count", 4),
            embed_dim=getattr(args, "ple_embed_dim", 2560),
            conv_kernel_size=getattr(args, "ple_conv_kernel_size", 4),
            conv_dilation=getattr(args, "ngram_size", 3),
            eps=getattr(args, "rms_norm_eps", 1e-6),
        )


class Qwen38PLE:
    """Device-side PLE. `sd` maps HF relative weight names to torch tensors.

    The optional `history` is a row-sharded TTNN tensor with local
    shape [1,1,history_len,C] in ROW_MAJOR. Each DP row has independent
    history, replicated across its TP columns.
    `forward` returns (injection, next_history), where injection is added to
    the four-stream residual *before* attention hyper-connection.
    """

    def __init__(self, mesh, cfg: PLEConfig, sd, cache_dir=None):
        self.mesh, self.cfg = mesh, cfg
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        replicate = ttnn.ReplicateTensorToMesh(mesh)

        def put(name, value, *, layout=ttnn.TILE_LAYOUT):
            return ttnn.as_tensor(
                value.contiguous(),
                device=mesh,
                dtype=ttnn.bfloat16,
                layout=layout,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=replicate,
                cache_file_name=None if self.cache_dir is None else str(self.cache_dir / name),
            )

        c = cfg.channels
        self.w_key = put("key_proj", sd["key_proj.weight"].T[None, None])
        self.w_value = put("value_proj", sd["value_proj.weight"].T[None, None])
        # HF RMSNorm uses (1 + weight), with per-stream groups of `hidden`.
        self.norm_key = put("norm_key", (1 + sd["norm_key.weight"]).reshape(1, 1, 1, c))
        self.norm_query = put("norm_query", (1 + sd["norm_query.weight"]).reshape(1, 1, 1, c))
        self.norm_conv = put("norm_conv", (1 + sd["norm_conv.weight"]).reshape(1, 1, 1, c))
        conv = sd["conv1d.weight"]
        if tuple(conv.shape) != (c, 1, cfg.conv_kernel_size):
            raise ValueError(f"Expected conv1d.weight {(c,1,cfg.conv_kernel_size)}, got {tuple(conv.shape)}")
        # Store one broadcastable [1,1,1,C] tensor per tap (oldest -> newest).
        self.conv_taps = [put(f"conv_tap_{i}", conv[:, 0, i].reshape(1, 1, 1, c)) for i in range(cfg.conv_kernel_size)]

    def _group_rms(self, x, weight):
        """RMSNorm per residual stream, preserving input precision."""
        cfg = self.cfg
        n = x.shape[-2]

        grouped = ttnn.reshape(
            x,
            (x.shape[0], 1, n * cfg.hc_count, cfg.hidden),
        )

        normalized = ttnn.rms_norm(
            grouped,
            epsilon=cfg.eps,
            compute_kernel_config=COMPUTE_HIFI4,
        )

        out = ttnn.reshape(
            normalized,
            (x.shape[0], 1, n, cfg.channels),
        )

        # Match the norm weight dtype to the normalized activation.
        if out.dtype != weight.dtype:
            weight = ttnn.typecast(weight, out.dtype)

        return ttnn.mul(out, weight)

    def _conv(self, x, history=None, valid_len=None):
        """Causal dilated depthwise conv, using TTNN slice/mul/add, no host roundtrip.

        x: [1,1,N,C] TILE; history: [1,1,L,C] ROW_MAJOR or None.
        valid_len: real positions of x (the rest is right padding); the history ends at the last real one.
        Returns (silu(conv(x)), updated ROW_MAJOR history).
        """
        cfg = self.cfg
        n, c, l = x.shape[-2], cfg.channels, cfg.history_len
        x_rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
        if history is None:
            # Independent convolution history for each DP row.
            # Replicated only across the TP columns within that row.
            dp_size = self.mesh.shape[0]
            zeros = torch.zeros((dp_size, 1, l, c), dtype=torch.bfloat16)
            history = ttnn.from_torch(
                zeros,
                device=self.mesh,
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensor2dMesh(
                    self.mesh,
                    dims=(0, None),
                    mesh_shape=tuple(self.mesh.shape),
                ),
            )
        # DP sharding distributes the global [DP, 1, L, C] history
        # into local [1, 1, L, C] tensors, replicated across TP columns.
        expected_local_shape = (1, 1, l, c)
        if tuple(history.shape) != expected_local_shape:
            raise ValueError(f"Expected local history {expected_local_shape}, " f"got {tuple(history.shape)}")
        joined = ttnn.concat([history, x_rm], dim=2)
        accum = None

        # Experimental FP32 convolution accumulation to reduce BF16 rounding.
        for i, tap in enumerate(self.conv_taps):
            start = i * cfg.conv_dilation

            segment = ttnn.slice(
                joined,
                (0, 0, start, 0),
                (1, 1, start + n, c),
            )
            segment = ttnn.to_layout(segment, ttnn.TILE_LAYOUT)

            segment_fp32 = ttnn.typecast(segment, ttnn.float32)
            tap_fp32 = ttnn.typecast(tap, ttnn.float32)

            term = ttnn.mul(segment_fp32, tap_fp32)

            if accum is None:
                accum = term
            else:
                updated = ttnn.add(accum, term)
                ttnn.deallocate(accum)
                ttnn.deallocate(term)
                accum = updated

            ttnn.deallocate(segment_fp32)
            ttnn.deallocate(tap_fp32)
            ttnn.deallocate(segment)

        result = ttnn.silu(accum)
        ttnn.deallocate(accum)
        end = n if valid_len is None else valid_len
        next_history = ttnn.slice(joined, (0, 0, end, 0), (1, 1, end + l, c))
        ttnn.deallocate(joined)
        ttnn.deallocate(x_rm)
        return result, next_history

    def forward(self, hyper_input, ngram_embeddings, history=None, conv_mask=None, valid_len=None):
        """Return (PLE injection, next history); do NOT add injection twice.

        conv_mask, when provided, must be TTNN [1,1,N,1] containing 0/1.
        It is applied to both pre-conv residual and conv inputs as in HF.
        valid_len: the first valid_len of the N positions are real, the rest right padding: the causal conv keeps
        them out of the real outputs, and the next history is taken from the real tail.
        """
        cfg = self.cfg
        n = hyper_input.shape[-2]
        if hyper_input.shape[-1] != cfg.channels:
            raise ValueError(f"Expected {cfg.channels} residual channels")
        if (ngram_embeddings.shape[-2], ngram_embeddings.shape[-1]) != (n, cfg.embed_dim):
            raise ValueError(f"Expected embedding trailing shape {(n,cfg.embed_dim)}")
        key = ttnn.linear(ngram_embeddings, self.w_key, compute_kernel_config=COMPUTE_HIFI4)
        value = ttnn.linear(ngram_embeddings, self.w_value, compute_kernel_config=COMPUTE_HIFI4)
        # Preserve FP32 precision before normalization and gating.
        key = self._group_rms(
            ttnn.typecast(key, ttnn.float32),
            self.norm_key,
        )
        query = self._group_rms(
            ttnn.typecast(hyper_input, ttnn.float32),
            self.norm_query,
        )

        # [1,1,N,4,H] -> per-stream scalar gate [1,1,N,4,1]
        k = ttnn.reshape(
            key,
            (key.shape[0], 1, n * cfg.hc_count, cfg.hidden),
        )
        q = ttnn.reshape(
            query,
            (query.shape[0], 1, n * cfg.hc_count, cfg.hidden),
        )

        # Keep the entire dot-product and gate path in FP32.
        prod = ttnn.mul(k, q)
        dot = ttnn.sum(prod, dim=-1, keepdim=True)
        ttnn.deallocate(prod)

        scaled_dot = ttnn.multiply(
            dot,
            1.0 / (cfg.hidden**0.5),
        )
        ttnn.deallocate(dot)

        # signed_sqrt(z) = sign(z) * sqrt(max(abs(z), 1e-6))
        abs_dot = ttnn.abs(scaled_dot)
        clamped = ttnn.maximum(abs_dot, 1e-6)
        magnitude = ttnn.sqrt(clamped)
        sign = ttnn.sign(scaled_dot)
        signed_magnitude = ttnn.mul(magnitude, sign)

        gate_fp32 = ttnn.sigmoid(signed_magnitude)

        # Convert only the final gate to BF16 for the value branch.
        gate = ttnn.typecast(gate_fp32, ttnn.bfloat16)

        ttnn.deallocate(abs_dot)
        ttnn.deallocate(clamped)
        ttnn.deallocate(magnitude)
        ttnn.deallocate(sign)
        ttnn.deallocate(signed_magnitude)
        ttnn.deallocate(scaled_dot)
        ttnn.deallocate(gate_fp32)

        v = ttnn.repeat(value, ttnn.Shape((1, 1, cfg.hc_count, 1)))
        # Repeat along sequence then rearrange to per-token stream order.
        v = ttnn.reshape(v, (value.shape[0], 1, cfg.hc_count, n, cfg.hidden))
        v = ttnn.permute(v, (0, 1, 3, 2, 4))
        v = ttnn.reshape(v, (value.shape[0], 1, n * cfg.hc_count, cfg.hidden))
        gated = ttnn.mul(v, gate)
        gated = ttnn.reshape(gated, (value.shape[0], 1, n, cfg.channels))
        normed = self._group_rms(gated, self.norm_conv)
        if conv_mask is not None:
            gated = ttnn.mul(gated, conv_mask)
            normed = ttnn.mul(normed, conv_mask)
        conv, next_history = self._conv(normed, history, valid_len)
        injection = ttnn.add(gated, conv)
        # Caller owns hyper_input, ngram_embeddings, and returned history/output.
        return injection, next_history

    __call__ = forward
