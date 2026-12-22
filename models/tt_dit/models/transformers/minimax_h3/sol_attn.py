# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Sol-Attn unified on-the-fly block-sparse attention for the MiniMax-H3 DiT: configuration and request state.

Every attention layer invokes the unified C++ TTNN operator (`ttnn.transformer.sol_ring_sdpa` for sequence-parallel
ring meshes, `ttnn.transformer.sol_sdpa` for single-chip), which performs block pooling, query-dependent threshold
estimation, on-chip routing, and proxy-score-reused online softmax in a single pass with zero O(N_b^2) DRAM block
mask.

Because `logical_n` is passed as a device tensor and no per-request host constants are uploaded, Sol-Attn supports
eager bucketed, `dynamic_length=True`, and `trace_denoise=True` execution paths.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass

import torch

import ttnn

from .sol_prepass import BLOCK, SolPrepass, sink_ranges as normalize_sink_ranges

SOL_ATTN_ENV = "MINIMAX_H3_SOL_ATTN"
SOL_TAU_ENV = "MINIMAX_H3_SOL_TAU"
SOL_K_CHUNK_ENV = "MINIMAX_H3_SOL_K_CHUNK"
SOL_PREFIX_ENV = "MINIMAX_H3_SOL_PREFIX"
SOL_KEEP_REFERENCE_DENSE_ENV = "MINIMAX_H3_SOL_KEEP_REFERENCE_DENSE"
SOL_LENGTH_TENSOR_ENV = "MINIMAX_H3_SOL_LENGTH_TENSOR"
SOL_THRESH_TYPE_ENV = "MINIMAX_H3_SOL_THRESH_TYPE"
SOL_LOW_PRECISION_ENV = "MINIMAX_H3_SOL_LOW_PRECISION"

# Kept for backwards compatibility with k_chunk sizing helpers.
MAX_K_PIECES_PER_SHARD = 128


def _clean_sink_ranges(
    sink_tokens: int = 0,
    sink_ranges: Sequence[tuple[int, int]] | None = None,
) -> tuple[tuple[int, int], ...]:
    """Normalize half-open sink ranges, dropping empty [start, stop) spans with start >= stop."""
    raw = normalize_sink_ranges(sink_ranges if sink_ranges is not None else int(sink_tokens))
    return tuple((int(lo), int(hi)) for lo, hi in raw if int(lo) < int(hi))


class MiniMaxH3SolState:
    """Shared per-request Sol-Attn state across all layers of a transformer (or a standalone attention module).

    Holds request sink metadata, pre-allocated ping-pong global semaphores for the pooled KC/VC all-gathers
    (so trace capture never creates semaphores), and a lazily allocated DRAM buffer for optional density reporting.
    """

    def __init__(
        self,
        *,
        mesh_device: ttnn.MeshDevice,
        ccl_manager,
        sp_axis: int,
    ) -> None:
        self.mesh_device = mesh_device
        self.ccl_manager = ccl_manager
        self.sp_axis = sp_axis
        self.padded_length: int | None = None
        self.logical_n: int | None = None
        self.sink_tokens: int = 0
        self.sink_ranges: tuple[tuple[int, int], ...] | None = None
        self.last_density: float | None = None

        ring_size = tuple(mesh_device.shape)[sp_axis]
        self._pooled_ag_sems: list[list] | None = None
        self._pooled_ag_idx: int = 0
        if ring_size > 1:
            grid = mesh_device.compute_with_storage_grid_size()
            full_crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
            # Two ping-pong sets of 6 semaphores (2 for KC gather, 2 for VC gather, plus 2 barrier semaphores
            # required by non-persistent all_gather_async inside trace replays), separate from the ring K/V pool.
            self._pooled_ag_sems = [
                [ttnn.create_global_semaphore(mesh_device, full_crs, 0) for _ in range(6)] for _ in range(2)
            ]
            ttnn.synchronize_device(mesh_device)

        self._density_stats: ttnn.Tensor | None = None
        self._density_stats_cores: int = 0

    @property
    def effective_sink_ranges(self) -> tuple[tuple[int, int], ...]:
        """Normalized non-empty half-open sink ranges for the active request."""
        return _clean_sink_ranges(self.sink_tokens, self.sink_ranges)

    def prepare(
        self,
        *,
        padded_length: int | None = None,
        logical_n: int | None = None,
        sink_tokens: int = 0,
        sink_ranges: Sequence[tuple[int, int]] | None = None,
    ) -> None:
        """Record per-request Sol-Attn metadata with zero host-to-device uploads."""
        self.padded_length = padded_length
        self.logical_n = logical_n
        self.sink_tokens = int(sink_tokens)
        self.sink_ranges = normalize_sink_ranges(sink_ranges) if sink_ranges is not None else None

    def next_pooled_ag_semaphores(self) -> list | None:
        """Return the next ping-pong set of 6 global semaphores (k0, k1, v0, v1, k_barrier, v_barrier) for pooled KC/VC all-gathers."""
        if self._pooled_ag_sems is None:
            return None
        sems = self._pooled_ag_sems[self._pooled_ag_idx]
        self._pooled_ag_idx ^= 1
        return sems

    def get_density_stats_tensor(self, num_cores: int) -> ttnn.Tensor:
        """Return a reusable [1, 1, num_cores, 2] ROW_MAJOR UINT32 DRAM tensor for density reporting."""
        if self._density_stats is None or not self._density_stats.is_allocated() or self._density_stats_cores != num_cores:
            self.release()
            self._density_stats = ttnn.from_torch(
                torch.zeros((1, 1, num_cores, 2), dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.mesh_device,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            self._density_stats_cores = num_cores
        return self._density_stats

    def read_density_stats(self) -> float:
        """Read the per-core [kept_cells, total_cells] buffer across the mesh and update `last_density`."""
        assert self._density_stats is not None, "density_stats buffer not allocated"
        if self.mesh_device.get_num_devices() > 1:
            composer = ttnn.ConcatMesh2dToTensor(
                self.mesh_device, dims=[0, 1], mesh_shape=tuple(self.mesh_device.shape)
            )
            stats = ttnn.to_torch(self._density_stats, mesh_composer=composer).to(torch.int64)
        else:
            stats = ttnn.to_torch(self._density_stats).to(torch.int64)
        kept = int(stats[..., 0].sum().item())
        total = int(stats[..., 1].sum().item())
        self.last_density = float(kept) / float(total) if total > 0 else 0.0
        return self.last_density

    def release(self) -> None:
        """Free the optional density diagnostics buffer if allocated."""
        if self._density_stats is not None:
            if self._density_stats.is_allocated():
                ttnn.deallocate(self._density_stats)
            self._density_stats = None
            self._density_stats_cores = 0


@dataclass(frozen=True)
class MiniMaxH3SolConfig:
    """Sol-Attn routing threshold and op configuration, fixed for the life of a transformer."""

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
    # Kept for env-switch compatibility; unified sol_ring_sdpa always consumes the device logical_n tensor.
    length_tensor: bool = False
    # Diagnostics: read per-core density_stats back to the host for the kept fraction (`MiniMaxH3SolState.last_density`).
    report_density: bool = False
    # Query-dependent threshold estimator: "diag" (Eq. 15, H3 default) or "exact" (Eq. 5, full D x D covariance).
    thresh_type: str = "diag"
    # Low-precision mode: bf16 Q with bfloat8_b K/V and LoFi matmuls.
    low_precision: bool = False

    def __post_init__(self) -> None:
        if self.thresh_type not in ("diag", "exact"):
            raise ValueError(f"thresh_type={self.thresh_type!r} must be 'diag' or 'exact'")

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
        thresh_type = os.environ.get(SOL_THRESH_TYPE_ENV, cls.thresh_type)
        if thresh_type not in ("diag", "exact"):
            raise ValueError(f"{SOL_THRESH_TYPE_ENV}={thresh_type!r} must be 'diag' or 'exact'")
        low_precision = os.environ.get(SOL_LOW_PRECISION_ENV, "0")
        if low_precision not in ("0", "1"):
            raise ValueError(f"{SOL_LOW_PRECISION_ENV}={low_precision!r} must be '0' or '1'")
        return cls(
            keep_video_reference_dense=keep_reference == "1",
            length_tensor=length_tensor == "1",
            tau=float(os.environ.get(SOL_TAU_ENV, cls.tau)),
            k_chunk=int(os.environ.get(SOL_K_CHUNK_ENV, cls.k_chunk)),
            dense_prefix_queries=prefix == "fused",
            thresh_type=thresh_type,
            low_precision=low_precision == "1",
        )

    def k_chunk_for(self, rows_per_shard: int) -> int:
        min_piece = -(-rows_per_shard // MAX_K_PIECES_PER_SHARD)
        return max(self.k_chunk, -(-min_piece // BLOCK) * BLOCK)

    def make_state(self, *, mesh_device: ttnn.MeshDevice, ccl_manager, sp_axis: int) -> MiniMaxH3SolState:
        return MiniMaxH3SolState(mesh_device=mesh_device, ccl_manager=ccl_manager, sp_axis=sp_axis)

    def make_prepass(self, *, mesh_device: ttnn.MeshDevice, ccl_manager, sp_axis: int) -> SolPrepass:
        return SolPrepass(
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            sp_axis=sp_axis,
            tau=self.tau,
            band=self.band,
            dense_prefix_queries=self.dense_prefix_queries,
        )
