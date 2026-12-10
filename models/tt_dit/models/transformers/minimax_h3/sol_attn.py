# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Sol-Attn block-sparse attention for the MiniMax-H3 DiT: the switches, the per-request state and the routing
pre-pass that feeds ``ttnn.transformer.sparse_ring_sdpa``.

Off unless ``MINIMAX_H3_SOL_ATTN=1``. Runs only on the eager bucketed path (``MINIMAX_H3_DYNAMIC_LENGTH=0``, no
denoise trace).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from loguru import logger

import ttnn
from models.common.utility_functions import is_blackhole

from .sol_prepass import SolGeometry, SolPrepass

SOL_ATTN_ENV = "MINIMAX_H3_SOL_ATTN"
SOL_TAU_ENV = "MINIMAX_H3_SOL_TAU"
SOL_K_CHUNK_ENV = "MINIMAX_H3_SOL_K_CHUNK"
SOL_PREFIX_ENV = "MINIMAX_H3_SOL_PREFIX"
SOL_DENSITY_ENV = "MINIMAX_H3_SOL_REPORT_DENSITY"
SOL_SINK_ENV = "MINIMAX_H3_SOL_SINK"
SOL_LOFI_ENV = "MINIMAX_H3_SOL_LOFI"
SOL_KV_DTYPE_ENV = "MINIMAX_H3_SOL_KV_DTYPE"
SOL_LENGTH_TENSOR_ENV = "MINIMAX_H3_SOL_LENGTH_TENSOR"

DEFAULT_TAU = 1.0
DEFAULT_K_CHUNK = 256
SOL_BLOCK = 64
# The sparse op allows at most 64 K pieces per shard.
MAX_K_PIECES_PER_SHARD = 64


def sol_attn_requested() -> bool:
    raw = os.environ.get(SOL_ATTN_ENV, "0")
    if raw not in ("0", "1"):
        raise ValueError(f"{SOL_ATTN_ENV}={raw!r} must be '0' or '1'")
    return raw == "1"


@dataclass
class SolAttnState:
    """Shared by every attention layer of a transformer: one pre-pass instance (its constants are per geometry, not
    per layer) and the host-side facts of the current request."""

    tau: float
    k_chunk: int
    # Prefix query rows (everything before the video rows) get dense attention inside the sparse op's mask.
    dense_prefix_queries: bool
    band: int = 1
    # LoFi matmuls inside the sparse op; K / V in bf8 (Q stays bf16) halves the ring's K / V traffic.
    lofi: bool = False
    kv_dtype: ttnn.DataType = ttnn.bfloat16
    # The sparse op reads the packed length from the dense op's device tensor, so one program serves every length of a rung.
    length_tensor: bool = False
    active: bool = True
    logical_n: int | None = None
    # "prefix": every row before the video rows is an exact sink. "text_audio": only the text and audio rows are, when
    # the request supplies them as ranges; reference media then goes through routing like the video rows.
    sink_mode: str = "prefix"
    sink_tokens: int | tuple[tuple[int, int], ...] = 0
    prepass: SolPrepass | None = None
    # Kept fraction of the real (Q block, K block) cells of the last routed call; reads the mask back to the host.
    report_density: bool = False
    last_density: float | None = None
    density_log: list[float] = field(default_factory=list)
    rejected_rows: set[int] = field(default_factory=set)

    @classmethod
    def from_env(cls, *, dynamic_length: bool, sp_factor: int) -> SolAttnState | None:
        if not sol_attn_requested():
            return None
        if dynamic_length:
            raise ValueError(f"{SOL_ATTN_ENV}=1 needs the bucketed path: set MINIMAX_H3_DYNAMIC_LENGTH=0")
        if not is_blackhole():
            raise ValueError(f"{SOL_ATTN_ENV}=1 is Blackhole only")
        if sp_factor <= 1:
            raise ValueError(f"{SOL_ATTN_ENV}=1 needs sequence parallelism: the sparse op is a ring op")
        prefix = os.environ.get(SOL_PREFIX_ENV, "off")
        if prefix not in ("fused", "off"):
            raise ValueError(f"{SOL_PREFIX_ENV}={prefix!r} must be 'fused' or 'off'")
        lofi = os.environ.get(SOL_LOFI_ENV, "0")
        if lofi not in ("0", "1"):
            raise ValueError(f"{SOL_LOFI_ENV}={lofi!r} must be '0' or '1'")
        kv_dtype = os.environ.get(SOL_KV_DTYPE_ENV, "bf16")
        if kv_dtype not in ("bf16", "bf8"):
            raise ValueError(f"{SOL_KV_DTYPE_ENV}={kv_dtype!r} must be 'bf16' or 'bf8'")
        length_tensor = os.environ.get(SOL_LENGTH_TENSOR_ENV, "0")
        if length_tensor not in ("0", "1"):
            raise ValueError(f"{SOL_LENGTH_TENSOR_ENV}={length_tensor!r} must be '0' or '1'")
        sink_mode = os.environ.get(SOL_SINK_ENV, "prefix")
        if sink_mode not in ("prefix", "text_audio"):
            raise ValueError(f"{SOL_SINK_ENV}={sink_mode!r} must be 'prefix' or 'text_audio'")
        return cls(
            sink_mode=sink_mode,
            tau=float(os.environ.get(SOL_TAU_ENV, DEFAULT_TAU)),
            k_chunk=int(os.environ.get(SOL_K_CHUNK_ENV, DEFAULT_K_CHUNK)),
            dense_prefix_queries=prefix == "fused",
            lofi=lofi == "1",
            kv_dtype=ttnn.bfloat8_b if kv_dtype == "bf8" else ttnn.bfloat16,
            length_tensor=length_tensor == "1",
            report_density=os.environ.get(SOL_DENSITY_ENV, "0") == "1",
        )

    def supports(self, rows_per_shard: int) -> bool:
        return rows_per_shard not in self.rejected_rows

    def reject(self, rows_per_shard: int, reason: str) -> None:
        """Remember a shard length the sparse op cannot build a program for, so later calls skip straight to dense."""
        if rows_per_shard not in self.rejected_rows:
            logger.warning(f"Sol-Attn: dense attention at {rows_per_shard} rows/device: {reason.splitlines()[0]}")
        self.rejected_rows.add(rows_per_shard)

    def k_chunk_for(self, rows_per_shard: int) -> int:
        """K piece length for a shard: grows with the shard so it never holds more than the op's 64 pieces."""
        return max(self.k_chunk, -(-(-(-rows_per_shard // MAX_K_PIECES_PER_SHARD)) // SOL_BLOCK) * SOL_BLOCK)

    def set_request(
        self, *, logical_n: int, sink_tokens: int, sink_ranges: tuple[tuple[int, int], ...] | None = None
    ) -> None:
        self.logical_n = logical_n
        use_ranges = self.sink_mode == "text_audio" and sink_ranges is not None
        self.sink_tokens = sink_ranges if use_ranges else sink_tokens

    def route(
        self,
        q: ttnn.Tensor,
        k: ttnn.Tensor,
        v: ttnn.Tensor,
        *,
        mesh_device: ttnn.MeshDevice,
        ccl_manager,
        sp_axis: int,
        sp_factor: int,
        scale: float,
    ) -> dict:
        """The sparse op's block mask and pooled K / V for this layer's Q, K, V shards."""
        assert self.logical_n is not None, "set_request must run before a sparse forward"
        geo = SolGeometry(shards=sp_factor, rows=q.shape[2], logical_n=self.logical_n)
        if self.prepass is None:
            self.prepass = SolPrepass(
                mesh_device=mesh_device,
                ccl_manager=ccl_manager,
                sp_axis=sp_axis,
                tau=self.tau,
                band=self.band,
                dense_prefix_queries=self.dense_prefix_queries,
            )
        self.prepass.prepare(geo, self.sink_tokens, scale)
        routed = self.prepass(q, k, v, scale=scale, report_density=self.report_density)
        if self.report_density:
            self.last_density = self.prepass.last_density
            self.density_log.append(self.last_density)
        return routed
