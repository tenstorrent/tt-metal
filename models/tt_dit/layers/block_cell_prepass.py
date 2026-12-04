# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Block-mask pre-pass of block-sparse ring attention: reduce, transport, score and select on device.

Per device of an SP ring of ``S`` devices, each holding ``rows`` consecutive tokens of the sequence (shard ``s`` =
tokens ``[s * rows, (s + 1) * rows)``), turns the local Q and K ``[1, H, rows, D]`` (bf16) into the inputs of
``ttnn.transformer.sparse_ring_sdpa`` in kept-only mode: ``block_mask`` uint32 ``[1, H, nb_pad, S * nb_pad]`` on
64-token blocks (row = local query block, column ``s * nb_pad + v`` = block ``v`` of shard ``s``) and ``block_counts``
uint32 ``[1, 1, 1, S * nb_pad]``, the real tokens of every block. Three pieces run in turn:

1. ``BlockTopKRouting`` in a reduce mode: Q and K per 16-token cell, and the all-gather of the reduced K;
2. ``BlockCellScore``: the weight of every key block for every local query block;
3. ``BlockSelect``: the key blocks each query block keeps, as the mask on 64-token blocks.

Scoring modes (``block_scoring_reference`` defines both):

* ``dba``, Dual-Band Attention (arXiv 2612.01823): cells folded at patch size 16, 128-token blocks, cell scores over
  ``2 * 16 * sqrt(D)``, softmax over all real key cells, block sums; a kept block is written as its 2 x 2 blocks of 64.
  The blocks are the paper's contiguous blocks when ``rows`` is a multiple of 128.
* ``subblock``, SGLang's SubBlock router: cell means, 64-token blocks, log-sum-exp over the 4 x 4 cell scores of a
  block pair (the device ranks the sums of the exponentials, which order the blocks the same way).

Selection rules, either one with either mode: ``top_p`` keeps, per query block, the heaviest key blocks until their
weights reach ``tau`` of the row's total; ``top_k`` keeps the blocks whose weight reaches the k-th largest,
``k = ceil(keep_ratio * real blocks of the sequence)``. Blocks tied with the threshold are all kept. No block is
always kept, every real query block keeps at least one, and every call computes the mask anew.

``update`` takes the real tokens of every shard (its first rows; the rest is padding) and the rule's parameter, and
derives what each piece reads from them. Every device buffer of the three pieces is allocated at construction and
written in place afterwards, so a trace captured at any time after construction replays for every request.

The reduced K is gathered into one of two buffers, taken in turn per call, so a capture of ONE call gathers into the
same buffer at every replay. Such replays may run back to back when a ring-wide op follows the pre-pass in the capture:
the attention op's K/V gather does (no device ends it before every device has started it, that is, has finished
reading the reduced K). Replays of the pre-pass alone need a device sync between them, or a capture of two calls.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

import ttnn

from .block_cell_score import CELL, BlockCellScore
from .block_scoring_reference import DBA, SUBBLOCK
from .block_select import MASK_BLOCK, TOP_K, TOP_P, BlockSelect, SelectRequest
from .block_topk_routing import BlockTopKRouting, RoutingRequest

# Per scoring mode: the reduce mode of the cells, and the tokens of a scored block.
SCORING = {DBA: ("fold16", 128), SUBBLOCK: ("mean16", 64)}


@dataclass(frozen=True)
class PrepassRequest:
    """One request. ``tokens[s]``: real tokens of shard ``s``, its first rows. ``tau`` in (0, 1] for top-p,
    ``keep_ratio`` in (0, 1] for top-k."""

    tokens: tuple[int, ...]
    tau: float | None = None
    keep_ratio: float | None = None


def real_blocks(tokens: tuple[int, ...], block_size: int) -> int:
    """Blocks of ``block_size`` tokens that hold a real token, over all shards."""
    return sum(-(-int(t) // block_size) for t in tokens)


def top_k_blocks(keep_ratio: float, blocks: int) -> int:
    """``ceil(keep_ratio * blocks)``, at least 1; a product a rounding error above an integer is that integer."""
    return max(1, math.ceil(keep_ratio * blocks - 1e-9))


class BlockCellPrepass:
    """The pre-pass for one shape (local heads, head dim, local rows, SP factor), scoring mode and selection rule.

    ``k_max``: how many of a row's largest weights the selection sorts (``BlockSelect``): top-k needs ``k <= k_max``,
    and None sorts every block, which top-p needs to be exact. ``math_fidelity`` is the score matmul's.
    """

    def __init__(
        self,
        *,
        mesh_device: ttnn.MeshDevice,
        ccl_manager,
        sp_axis: int,
        num_heads: int,
        head_dim: int,
        rows: int,
        mode: str,
        select: str,
        k_max: int | None = None,
        math_fidelity=ttnn.MathFidelity.HiFi4,
    ) -> None:
        assert mode in SCORING and select in (TOP_K, TOP_P), (mode, select)
        reduce, self.block_size = SCORING[mode]
        self.mesh_device = mesh_device
        self.sp_factor = tuple(mesh_device.shape)[sp_axis]
        self.rows = rows
        self.mode = mode
        self.rule = select
        self.reducer = BlockTopKRouting(
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            sp_axis=sp_axis,
            num_heads=num_heads,
            head_dim=head_dim,
            rows=rows,
            k_max=1,
            reduce=reduce,
        )
        self.scorer = BlockCellScore(
            mesh_device=mesh_device,
            sp_axis=sp_axis,
            num_heads=num_heads,
            head_dim=head_dim,
            rows=rows,
            mode=mode,
            math_fidelity=math_fidelity,
        )
        self.selector = BlockSelect(
            mesh_device=mesh_device,
            sp_axis=sp_axis,
            num_heads=num_heads,
            rows=rows,
            block_size=self.block_size,
            mode=select,
            k_max=k_max,
        )
        self.nb_pad = self.selector.nb_pad64
        self.request: PrepassRequest | None = None
        # A full request allocates the pieces' per-request buffers; written again, it compiles their in-place copies,
        # so no later update allocates or builds a program.
        full = (rows,) * self.sp_factor
        placeholder = PrepassRequest(full, tau=1.0) if select == TOP_P else PrepassRequest(full, keep_ratio=1e-9)
        self._write(placeholder, traced=False)
        self._write(placeholder, traced=True)

    # ------------------------------------------------------------------ per-request data

    def update(self, request: PrepassRequest) -> None:
        """Write one request into the pieces' buffers, in place."""
        self._write(request, traced=True)
        self.request = request

    def _write(self, request: PrepassRequest, *, traced: bool) -> None:
        """Everything the pieces read of a request, derived from the real tokens per shard."""
        tokens = [int(t) for t in request.tokens]
        assert len(tokens) == self.sp_factor and all(0 <= t <= self.rows for t in tokens), (tokens, self.rows)
        assert sum(tokens) > 0, "a request holds at least one real token"
        # Real tokens of every 64-token block: what the reduce sums per cell and the attention op counts per block.
        first = MASK_BLOCK * torch.arange(self.nb_pad)
        counts = (torch.tensor(tokens)[:, None] - first).clamp(0, MASK_BLOCK).to(torch.int32)
        real = counts > 0
        # The reduce modes read only the counts; the routing fields are filled so that the update accepts them.
        routing = RoutingRequest(counts=counts, candidate=real, exempt=torch.zeros_like(real), scored=real, k=1)
        self.reducer.update(routing, traced=traced)
        self.scorer.update([-(-t // CELL) for t in tokens], traced=traced)
        blocks = tuple(-(-t // MASK_BLOCK) for t in tokens)
        if self.rule == TOP_P:
            assert request.keep_ratio is None and request.tau is not None, request
            self.selector.update(SelectRequest(key_blocks=blocks, tau=request.tau))
        else:
            assert request.tau is None and 0.0 < request.keep_ratio <= 1.0, request
            k = top_k_blocks(request.keep_ratio, real_blocks(request.tokens, self.block_size))
            self.selector.update(SelectRequest(key_blocks=blocks, k=k))

    # ------------------------------------------------------------------ forward

    def __call__(self, q: ttnn.Tensor, k: ttnn.Tensor) -> dict:
        """``block_mask`` and ``block_counts`` for the local shards ``q`` and ``k`` [1, H, rows, D]. The caller owns
        and deallocates ``block_mask``; ``block_counts`` is this instance's buffer."""
        assert self.request is not None, "update() sets the request first"
        reduced_q, reduced_k = self.reducer.reduce(q, k)
        weights = self.scorer(reduced_q, reduced_k)
        return {"block_mask": self.selector(weights), "block_counts": self.reducer.block_counts.value}
