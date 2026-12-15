# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""VSA routing pre-pass for ``ttnn.transformer.sparse_ring_sdpa``.

One instance per ladder rung, or one at the longest served length on the dynamic-length path, where a call's Q/K/V may
hold fewer rows (``BlockTopKRouting`` takes them at run time). Every buffer has a shape fixed by the rung, the SP factor
and the local heads, and ``update`` writes a request's geometry into them in place, so the rung's trace replays for
every request it serves.
Each region's top-k ``k`` is data too: the selection is sized for the widest ``k`` at the call's rows (the rung's at
the rung's rows) and reads each region's ``k`` from a device buffer.

Per device, from the local Q/K/V shards [1, H, rows, D] laid out by ``vsa_geometry`` (one tile slot per
``tile_size`` rows, ``rows = rung / S``), the fused ``BlockTopKRouting`` op (``models/tt_dit/layers/block_topk_routing.py``)
produces the sparse op's mask and counts and the coarse branch output; this class derives its constants from the
geometry:

* ``block_mask`` uint32 row-major [1, H, nb_pad, n_blocks_pad], in tiles: 1 = local Q tile attends global key tile
  ``s * nb_pad + b`` exactly. A row holds every exempt tile plus the row's top-k of each region (every real tile for
  an exempt query tile); a pad slot's row holds nothing, and the op outputs zeros for a row that keeps nothing.
* ``block_counts`` uint32 row-major [1, 1, 1, n_blocks_pad * blocks_per_tile]: real tokens per global 64-row block,
  so the op drops the pad rows of a ragged tile.
* ``coarse_out`` [1, 1, rows, H * D]: softmax(Q̄ K̄ᵀ / sqrt(D)) V̄ per tile, copied to the tile's rows, in the
  head-concatenated layout the gate is applied in. None when called with ``coarse=False``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

import ttnn

from ....layers.block_topk_routing import BlockTopKRouting, RoutingRegion, RoutingRequest
from ....pipelines.minimax_h3.packing_ref2va import MINIMAX_H3_MAX_REFERENCE_VIDEOS
from ....pipelines.minimax_h3.vsa_geometry import VSA_BLOCK_ROWS, MiniMaxH3VSAGeometry, vsa_tile_shape
from ....utils.torch_threads import cap_torch_threads_to_half_the_cpus

TILE = 32
# The generated video plus at most MINIMAX_H3_MAX_REFERENCE_VIDEOS reference videos.
MAX_REGIONS = 1 + MINIMAX_H3_MAX_REFERENCE_VIDEOS


@dataclass(frozen=True)
class MiniMaxH3VSAConfig:
    """``sparsity`` of the generated video's top-k, the ``tile_size`` in tokens (64, 128 or 256) and the keep rate of
    each reference video's own top-k; ``ref_keep_rate=None`` keeps reference videos dense."""

    sparsity: float
    tile_size: int = 64
    ref_keep_rate: float | None = None

    def __post_init__(self) -> None:
        vsa_tile_shape(self.tile_size)
        if self.ref_keep_rate is not None and not 0.0 < self.ref_keep_rate <= 1.0:
            raise ValueError(f"VSA ref_keep_rate must be in (0, 1] or None, got {self.ref_keep_rate}")

    @property
    def blocks_per_tile(self) -> int:
        return self.tile_size // VSA_BLOCK_ROWS


def compute_topk(sparsity: float, num_candidates: int) -> int:
    """Candidate tiles to keep; FastVideo's compute_topk, clamped to [1, n]."""
    return max(1, min(math.ceil((1 - sparsity) * num_candidates), num_candidates))


def region_sparsities(n_regions: int, sparsity: float, ref_keep_rate: float | None) -> tuple[float, ...]:
    """Each region's top-k sparsity, FastVideo's ``span_sparsities``: ``1 - ref_keep_rate`` per reference video, then
    ``sparsity`` for the generated video; every region dense when ``sparsity <= 0``."""
    if n_regions > 1 and ref_keep_rate is None:
        raise ValueError(f"{n_regions - 1} reference-video region(s) need a ref_keep_rate")
    if sparsity <= 0.0:
        return (0.0,) * n_regions
    references = (1.0 - ref_keep_rate,) * (n_regions - 1) if n_regions > 1 else ()
    return (*references, sparsity)


def _round_up(value: int, multiple: int) -> int:
    return -(-value // multiple) * multiple


def vsa_routing_request(
    geometry: MiniMaxH3VSAGeometry, nb_pad: int, sparsity: float, ref_keep_rate: float | None = None
) -> RoutingRequest:
    """The geometry's routing rules in the padded per-shard tile numbering: dense tiles are exempt, each region's tiles
    are its own candidates with its own ``k``, and only the video query tiles are scored. ``scored = False`` on a dense
    query tile makes it a dense row of the fine op (every key tile kept); pad query slots keep nothing and are dropped
    at unpacking."""
    sp, tiles = geometry.sp_factor, geometry.tiles_per_shard

    def per_shard(per_tile: torch.Tensor, fill: int = 0) -> torch.Tensor:
        out = torch.full((sp, nb_pad), fill, dtype=per_tile.dtype)
        out[:, :tiles] = per_tile.reshape(sp, tiles)
        return out

    counts = per_shard(geometry.tile_counts)
    exempt = per_shard(geometry.is_exempt)
    region = per_shard(geometry.region_of_tile, fill=-1)
    regions = tuple(
        RoutingRegion(candidate=region == r, k=compute_topk(s, end - start))
        for r, ((start, end), s) in enumerate(
            zip(geometry.region_spans, region_sparsities(geometry.n_regions, sparsity, ref_keep_rate))
        )
    )
    return RoutingRequest(counts=counts, exempt=exempt, scored=(counts > 0) & ~exempt, regions=regions)


class VSAPrepass:
    """Device-side VSA selection and coarse branch for one rung (a capacity: requests up to it); shared by every
    attention layer."""

    def __init__(
        self,
        *,
        rung: int,
        sp_factor: int,
        config: MiniMaxH3VSAConfig,
        num_heads: int,
        head_dim: int,
        mesh_device: ttnn.MeshDevice,
        ccl_manager,
        sp_axis: int,
    ) -> None:
        assert tuple(mesh_device.shape)[sp_axis] == sp_factor, "the SP factor must match the mesh"
        self.rung = rung
        self.sp_factor = sp_factor
        self.config = config
        self.mesh_device = mesh_device
        self.sp_axis = sp_axis
        self.num_heads = num_heads
        self.head_dim = head_dim

        self.rows = rung // sp_factor
        self.tiles_per_shard = self._tiles(self.rows)
        self.nb_pad = _round_up(self.tiles_per_shard, TILE)
        self.n_blocks_pad = sp_factor * self.nb_pad
        # The widest top-k any geometry in the rung can need: every tile a candidate of the least sparse region.
        self.k_max = self._k_max(self.rows)

        self.routing = BlockTopKRouting(
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            sp_axis=sp_axis,
            num_heads=num_heads,
            head_dim=head_dim,
            rows=self.rows,
            k_max=self.k_max,
            tile_tokens=config.tile_size,
            max_regions=MAX_REGIONS if config.ref_keep_rate is not None else 1,
        )

    @property
    def n_regions(self) -> int:
        """The regions of the last `update`'s request: one route pass each."""
        return self.routing.n_regions

    def _tiles(self, rows: int) -> int:
        return -(-rows // self.config.tile_size)

    def _k_max(self, rows: int) -> int:
        sparsities = [self.config.sparsity]
        if self.config.ref_keep_rate is not None:
            sparsities.append(1.0 - self.config.ref_keep_rate)
        return compute_topk(min(sparsities), self.sp_factor * self._tiles(rows))

    @cap_torch_threads_to_half_the_cpus()
    def update(self, geometry: MiniMaxH3VSAGeometry, *, traced: bool) -> None:
        """Write one request's geometry into the rung's buffers; in place when `traced`, so a captured trace replays."""
        assert geometry.padded_len <= self.rung and geometry.sp_factor == self.sp_factor, "the geometry must fit"
        assert geometry.tile_size == self.config.tile_size, (geometry.tile_size, self.config.tile_size)
        request = vsa_routing_request(geometry, self.nb_pad, self.config.sparsity, self.config.ref_keep_rate)
        self.routing.update(request, traced=traced)

    def __call__(
        self,
        q: ttnn.Tensor,
        k: ttnn.Tensor,
        v: ttnn.Tensor,
        *,
        coarse: bool = True,
    ) -> dict:
        rows = q.shape[2]
        assert rows <= self.rows and q.shape[1] == self.num_heads, (q.shape, self.rows, self.num_heads)
        # The widest top-k a geometry of these rows can need, so the sort follows the call's rows.
        return self.routing(q, k, v, coarse=coarse, k_max=self._k_max(rows))
