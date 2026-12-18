# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Sol-Attn block-sparse attention for the MiniMax-H3 DiT: its configuration.

The routing pre-pass (`sol_prepass.SolPrepass`) picks, per 64-token Q block, the K blocks attended exactly; the rest
enter the softmax through their pooled (block-mean) K / V. `ttnn.transformer.sparse_ring_sdpa` consumes its outputs.
The transformer owns one pre-pass, shared by its attention layers, and prepares it for each request.

Sol-Attn runs only on the eager denoise paths, bucketed or dynamic-length: the pre-pass uploads per-request host
constants (the packed length and the prefix length), which a captured trace would replay stale.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import ttnn

from .sol_prepass import BLOCK, SolPrepass

SOL_ATTN_ENV = "MINIMAX_H3_SOL_ATTN"
SOL_TAU_ENV = "MINIMAX_H3_SOL_TAU"
SOL_K_CHUNK_ENV = "MINIMAX_H3_SOL_K_CHUNK"
SOL_PREFIX_ENV = "MINIMAX_H3_SOL_PREFIX"
SOL_KEEP_REFERENCE_DENSE_ENV = "MINIMAX_H3_SOL_KEEP_REFERENCE_DENSE"
SOL_LENGTH_TENSOR_ENV = "MINIMAX_H3_SOL_LENGTH_TENSOR"

# The sparse op holds at most this many K pieces per shard.
MAX_K_PIECES_PER_SHARD = 128


@dataclass(frozen=True)
class MiniMaxH3SolConfig:
    """Sol-Attn routing threshold and op blocking, fixed for the life of a transformer."""

    tau: float = 1.0
    # K piece length of the sparse op; grown per shard so a shard never holds more than MAX_K_PIECES_PER_SHARD.
    k_chunk: int = 256
    # Prefix query rows (everything before the video rows) attend densely inside the sparse op's mask.
    dense_prefix_queries: bool = False
    band: int = 1
    # The exact sink is every row before the video rows (the paper's sink), reference media included. False keeps only
    # the text and audio rows exact when the request supplies them as ranges (ref2va), and routes the reference media
    # like the video rows.
    keep_video_reference_dense: bool = True
    # The sparse op reads the packed length from the dense ring op's device tensor, so one program serves a whole rung.
    # Always on with dynamic_length, where one program serves every request.
    length_tensor: bool = False
    # Diagnostics: read every routed mask back to the host for its kept fraction (`SolPrepass.last_density`).
    report_density: bool = False

    @classmethod
    def from_env(cls) -> MiniMaxH3SolConfig | None:
        """The config `MINIMAX_H3_SOL_ATTN=1` asks for, None when it is off."""
        raw = os.environ.get(SOL_ATTN_ENV, "0")
        if raw not in ("0", "1"):
            raise ValueError(f"{SOL_ATTN_ENV}={raw!r} must be '0' or '1'")
        if raw == "0":
            return None
        prefix = os.environ.get(SOL_PREFIX_ENV, "off")
        if prefix not in ("fused", "off"):
            raise ValueError(f"{SOL_PREFIX_ENV}={prefix!r} must be 'fused' or 'off'")
        keep_reference = os.environ.get(SOL_KEEP_REFERENCE_DENSE_ENV, "1")
        if keep_reference not in ("0", "1"):
            raise ValueError(f"{SOL_KEEP_REFERENCE_DENSE_ENV}={keep_reference!r} must be '0' or '1'")
        length_tensor = os.environ.get(SOL_LENGTH_TENSOR_ENV, "0")
        if length_tensor not in ("0", "1"):
            raise ValueError(f"{SOL_LENGTH_TENSOR_ENV}={length_tensor!r} must be '0' or '1'")
        return cls(
            keep_video_reference_dense=keep_reference == "1",
            length_tensor=length_tensor == "1",
            tau=float(os.environ.get(SOL_TAU_ENV, cls.tau)),
            k_chunk=int(os.environ.get(SOL_K_CHUNK_ENV, cls.k_chunk)),
            dense_prefix_queries=prefix == "fused",
        )

    def k_chunk_for(self, rows_per_shard: int) -> int:
        min_piece = -(-rows_per_shard // MAX_K_PIECES_PER_SHARD)
        return max(self.k_chunk, -(-min_piece // BLOCK) * BLOCK)

    def make_prepass(self, *, mesh_device: ttnn.MeshDevice, ccl_manager, sp_axis: int) -> SolPrepass:
        return SolPrepass(
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            sp_axis=sp_axis,
            tau=self.tau,
            band=self.band,
            dense_prefix_queries=self.dense_prefix_queries,
        )
