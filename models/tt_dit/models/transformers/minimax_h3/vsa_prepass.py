# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""VSA routing pre-pass for ``ttnn.transformer.sparse_ring_sdpa``.

One instance per ladder rung. Every buffer has a shape fixed by the rung, the SP factor and the local heads, and
``update`` writes a request's geometry into them in place, so the rung's trace replays for every request it serves.
The request's top-k ``k`` is data too: the selection is sized for the rung's widest ``k`` and reads the request's
``k`` from a device buffer.

Per device, from the local Q/K/V shards [1, H, rows, D] laid out by ``vsa_geometry`` (one 64-row block per tile,
``rows = rung / S``), the fused ``BlockTopKRouting`` op (``models/tt_dit/layers/block_topk_routing.py``) produces the
sparse op's mask and counts and the coarse branch output; this class derives its constants from the geometry:

* ``block_mask`` uint32 row-major [1, H, nb_pad, n_blocks_pad]: 1 = local Q tile attends global key tile
  ``s * nb_pad + b`` exactly. A row holds every exempt tile plus the row's top-k candidate tiles (every real tile
  for an exempt query tile); a pad block's row holds nothing, and the op outputs zeros for a row that keeps nothing.
* ``block_counts`` uint32 row-major [1, 1, 1, n_blocks_pad]: real tokens per global block, so the op drops the pad
  rows of a ragged tile.
* ``coarse_out`` [1, 1, rows, H * D]: softmax(Q̄ K̄ᵀ / sqrt(D)) V̄ per tile, copied to the tile's 64 rows, in the
  head-concatenated layout the gate is applied in. None when called with ``coarse=False``.

Cube sparse attention (SGLang's ``cube_sparse_attn``, ``topk_ratios`` set) is the same selection without the coarse
branch: each video query tile keeps ``floor(ratio * candidates)`` video tiles (at least 1) plus its own tile, and the
ratio changes per denoise step. A step at ratio 1.0 makes every query tile a dense row. Only buffers change between
steps, so one captured trace serves sparse and dense steps alike.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

import ttnn

from ....layers.block_topk_routing import BlockTopKRouting, RoutingRequest
from ....pipelines.minimax_h3.vsa_geometry import VSA_TILE_TOKENS, MiniMaxH3VSAGeometry
from ....utils.torch_threads import cap_torch_threads_to_half_the_cpus

TILE = 32


@dataclass(frozen=True)
class MiniMaxH3VSAConfig:
    """VSA at `sparsity` (the fraction of video tiles each query tile drops) with its gated coarse branch, or, with
    `topk_ratios`, cube sparse attention: one keep ratio per denoise step in (0, 1], no coarse branch and no gate;
    `sparsity` is then unused."""

    sparsity: float = 0.0
    topk_ratios: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if self.topk_ratios is not None:
            if not self.topk_ratios or not all(0.0 < r <= 1.0 for r in self.topk_ratios):
                raise ValueError(f"cube topk_ratios must be non-empty and in (0, 1], got {self.topk_ratios}")
            object.__setattr__(self, "topk_ratios", tuple(float(r) for r in self.topk_ratios))

    @property
    def coarse(self) -> bool:
        """VSA's coarse branch and its `to_gate_compress` gate; cube sparse attention has neither."""
        return self.topk_ratios is None

    def topk_ratio(self, step: int, num_steps: int) -> float:
        """Cube keep ratio of denoise step `step` of `num_steps`. A list as long as the schedule maps one to one, as in
        SGLang (which requires that length); another length is stretched over the steps, so a 7-entry list also
        drives a 50-step run and warmup's 2-step runs."""
        assert self.topk_ratios is not None and 0 <= step < num_steps, (step, num_steps)
        return self.topk_ratios[step * len(self.topk_ratios) // num_steps]


def compute_topk(sparsity: float, num_candidates: int) -> int:
    """Candidate tiles to keep; FastVideo's compute_topk, clamped to [1, n]."""
    return max(1, min(math.ceil((1 - sparsity) * num_candidates), num_candidates))


def compute_cube_topk(topk_ratio: float, num_candidates: int) -> int:
    """Candidate tiles to keep at a cube keep ratio; SGLang's count (fp32 product, truncated), clamped to [1, n]."""
    kept = int(torch.tensor(float(num_candidates), dtype=torch.float32) * topk_ratio)
    return max(1, min(kept, num_candidates))


def _round_up(value: int, multiple: int) -> int:
    return -(-value // multiple) * multiple


def vsa_routing_request(geometry: MiniMaxH3VSAGeometry, nb_pad: int, k: int, *, dense: bool = False) -> RoutingRequest:
    """The geometry's routing rules in the padded per-shard numbering: prefix tiles are exempt, video tiles are
    candidates, and only the video query tiles are scored. ``scored = False`` on a prefix query tile makes it a dense
    row of the fine op (every key block kept); pad query blocks keep nothing and are dropped at unpacking. ``dense``
    scores no row, so every real query tile is a dense row (a cube step at ratio 1.0)."""
    sp, tiles = geometry.sp_factor, geometry.blocks_per_shard

    def per_shard(per_block: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(sp, nb_pad, dtype=per_block.dtype)
        out[:, :tiles] = per_block.reshape(sp, tiles)
        return out

    counts = per_shard(geometry.valid_counts)
    exempt = per_shard(geometry.is_exempt)
    return RoutingRequest(
        counts=counts,
        candidate=per_shard(geometry.is_candidate),
        exempt=exempt,
        scored=(counts > 0) & ~exempt & (not dense),
        k=k,
    )


class VSAPrepass:
    """Device-side VSA selection and coarse branch for one rung; shared by every attention layer. With `topk_ratios`
    (cube sparse attention) `sparsity` is unused and the selection also keeps each query tile's own tile."""

    def __init__(
        self,
        *,
        rung: int,
        sp_factor: int,
        sparsity: float,
        num_heads: int,
        head_dim: int,
        mesh_device: ttnn.MeshDevice,
        ccl_manager,
        sp_axis: int,
        topk_ratios: tuple[float, ...] | None = None,
    ) -> None:
        assert tuple(mesh_device.shape)[sp_axis] == sp_factor, "the SP factor must match the mesh"
        self.rung = rung
        self.sp_factor = sp_factor
        self.sparsity = sparsity
        self.topk_ratios = topk_ratios
        self.mesh_device = mesh_device
        self.sp_axis = sp_axis
        self.num_heads = num_heads
        self.head_dim = head_dim

        self.rows = rung // sp_factor
        self.blocks_per_shard = -(-self.rows // VSA_TILE_TOKENS)
        self.nb_pad = _round_up(self.blocks_per_shard, TILE)
        self.n_blocks_pad = sp_factor * self.nb_pad
        # The widest top-k any geometry in the rung can need: every block a candidate. Cube steps at ratio 1.0 keep
        # every block through dense rows, not the sort, so they do not widen it.
        n_max = sp_factor * self.blocks_per_shard
        if topk_ratios is None:
            self.k_max = compute_topk(sparsity, n_max)
        else:
            sparse = [r for r in topk_ratios if r < 1.0]
            self.k_max = compute_cube_topk(max(sparse), n_max) if sparse else 1

        self.routing = BlockTopKRouting(
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            sp_axis=sp_axis,
            num_heads=num_heads,
            head_dim=head_dim,
            rows=self.rows,
            k_max=self.k_max,
            force_diagonal=topk_ratios is not None,
        )
        self._geometry: MiniMaxH3VSAGeometry | None = None
        self._topk_ratio: float | None = None

    def _request(self, geometry: MiniMaxH3VSAGeometry, topk_ratio: float | None) -> RoutingRequest:
        candidates = int(geometry.is_candidate.sum())
        if self.topk_ratios is None:
            return vsa_routing_request(geometry, self.nb_pad, compute_topk(self.sparsity, candidates))
        assert topk_ratio in self.topk_ratios, (topk_ratio, self.topk_ratios)
        if topk_ratio == 1.0:
            return vsa_routing_request(geometry, self.nb_pad, 1, dense=True)
        return vsa_routing_request(geometry, self.nb_pad, compute_cube_topk(topk_ratio, candidates))

    @cap_torch_threads_to_half_the_cpus()
    def update(self, geometry: MiniMaxH3VSAGeometry, *, traced: bool, topk_ratio: float | None = None) -> None:
        """Write one request's geometry into the rung's buffers; in place when `traced`, so a captured trace replays.
        Cube sparse attention also takes the first step's keep ratio."""
        sp = self.sp_factor
        assert geometry.padded_len == self.rung and geometry.sp_factor == sp, "the geometry must fill this rung"

        self._geometry, self._topk_ratio = geometry, topk_ratio
        self.routing.update(self._request(geometry, topk_ratio), traced=traced)

    @cap_torch_threads_to_half_the_cpus()
    def set_topk_ratio(self, topk_ratio: float, *, traced: bool) -> None:
        """Cube sparse attention: route the bound request at another step's keep ratio; nothing to do when it is
        unchanged."""
        assert self.topk_ratios is not None and self._geometry is not None, "update() binds a cube request first"
        if topk_ratio != self._topk_ratio:
            self._topk_ratio = topk_ratio
            self.routing.update(self._request(self._geometry, topk_ratio), traced=traced, geometry=False)

    def __call__(
        self,
        q: ttnn.Tensor,
        k: ttnn.Tensor,
        v: ttnn.Tensor,
        *,
        coarse: bool = True,
    ) -> dict:
        assert q.shape[2] == self.rows and q.shape[1] == self.num_heads, (q.shape, self.rows, self.num_heads)
        return self.routing(q, k, v, coarse=coarse)
