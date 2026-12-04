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

The score matmuls are the score piece's default for the mode: exact for ``subblock`` (one product per lane of the
matrix engine), plain for ``dba``, whose exact program is many times slower. ``exact_matmuls`` overrides the default.

Selection rules, either one with either mode: ``top_p`` keeps, per query block, the heaviest key blocks until their
weights reach ``tau`` of the row's total; ``top_k`` keeps the blocks whose weight reaches the k-th largest,
``k = ceil(keep_ratio * real blocks of the sequence)``. Blocks tied with the threshold are all kept. No block is
always kept, every real query block keeps at least one, and every call computes the mask anew.

``update`` takes the real tokens of every shard (its first rows; the rest is padding) and the rule's parameter, and
derives what each piece reads from them. It checks the whole request before it writes anything: a refused request
(``ValueError``) leaves every buffer, and so the next mask, as the last accepted request made them. ``q`` and ``k``
of a call are bf16 tiles in interleaved DRAM (``ValueError`` otherwise, raised by the reduce).

Construct before any trace is captured. Every device buffer of the three pieces is allocated at construction and
written in place afterwards, so a trace captured at any time AFTER construction replays for every request. A trace
captured BEFORE it does not mix with it: a replay writes to the addresses its capture used, the buffers allocated here
can lie on them, and one replay of the earlier trace then changes constants, weights and request words on every
device, with no error. The constructor therefore raises ``RuntimeError`` when it can see a trace on the mesh device: a
capture in progress, or a captured trace held in the device's trace region. It cannot see a trace held by a device
that was opened without a trace region (such a trace lives in ordinary DRAM); the rule holds there all the same. A
trace that was released no longer counts.

The reduced K is gathered into one of two buffers, taken in turn per call, so a capture of ONE call gathers into the
same buffer at every replay. Such replays may run back to back, with or without another op after the pre-pass in the
capture: the gather starts behind a ring-wide barrier (``BlockTopKRouting._gather``), which a device passes only when
every device of the ring has reached it, that is, has finished reading the reduced K of the replay before.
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


def held_trace(mesh_device: ttnn.MeshDevice) -> str | None:
    """What the host can see of a trace on ``mesh_device``, or None: a capture in progress, or a captured trace held
    in the device's trace region. It reads the host's allocator state only. A device opened without a trace region
    keeps its traces in ordinary DRAM, where this cannot tell them from tensors."""
    if ttnn.is_trace_capture_active(mesh_device):
        return "a trace is being captured"
    held = int(ttnn.get_memory_view(mesh_device, ttnn.BufferType.TRACE).total_bytes_allocated_per_bank)
    if held:
        return f"a captured trace holds {held} B per bank of the trace region"
    return None


class BlockCellPrepass:
    """The pre-pass for one shape (local heads, head dim, local rows, SP factor), scoring mode and selection rule.

    ``k_max``: how many of a row's largest weights the selection sorts (``BlockSelect``): top-k needs ``k <= k_max``,
    and None sorts every block, which top-p needs to be exact. ``math_fidelity`` is the score matmul's and
    ``exact_matmuls`` the score piece's (None: its default for the mode, exact for ``subblock`` and plain for ``dba``).

    Construct it before any trace is captured on ``mesh_device``: the constructor raises ``RuntimeError`` when it sees
    one (module docstring).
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
        exact_matmuls: bool | None = None,
    ) -> None:
        assert mode in SCORING and select in (TOP_K, TOP_P), (mode, select)
        # Before any buffer is allocated: one allocated after a capture can lie on that trace's addresses.
        seen = held_trace(mesh_device)
        if seen is not None:
            raise RuntimeError(
                f"BlockCellPrepass must be constructed before any trace is captured on its mesh device, but {seen}: "
                "a replay of that trace writes to its capture-time addresses, where the buffers allocated here can "
                "lie. Construct the pre-pass first, or release the trace."
            )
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
            exact_matmuls=exact_matmuls,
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
        self._write(*self._derive(placeholder), traced=False)
        self._write(*self._derive(placeholder), traced=True)

    # ------------------------------------------------------------------ per-request data

    def update(self, request: PrepassRequest) -> None:
        """Write one request into the pieces' buffers, in place. The whole request is checked first: a request that
        is refused (``ValueError``) writes nothing, and the last accepted one stays in force."""
        derived = self._derive(request)
        # From here to the end of the three writes no request is in force: should a write fail, the next call refuses
        # instead of returning a mask for mixed geometry.
        self.request = None
        self._write(*derived, traced=True)
        self.request = request

    def _derive(self, request: PrepassRequest) -> tuple[RoutingRequest, list[int], SelectRequest]:
        """Everything the pieces read of a request, derived from the real tokens per shard, after every check the
        pieces make of it. Raises ``ValueError``; touches no buffer."""
        tokens = [int(t) for t in request.tokens]
        if len(tokens) != self.sp_factor or not all(0 <= t <= self.rows for t in tokens):
            raise ValueError(f"tokens must be {self.sp_factor} counts in [0, {self.rows}], got {request.tokens}")
        if sum(tokens) == 0:
            raise ValueError("a request holds at least one real token")
        blocks = tuple(-(-t // MASK_BLOCK) for t in tokens)
        if self.rule == TOP_P:
            if request.keep_ratio is not None or request.tau is None or not 0.0 < request.tau <= 1.0:
                raise ValueError(f"top_p takes tau in (0, 1] and no keep_ratio, got {request}")
            select = SelectRequest(key_blocks=blocks, tau=float(request.tau))
        else:
            if request.tau is not None or request.keep_ratio is None or not 0.0 < request.keep_ratio <= 1.0:
                raise ValueError(f"top_k takes keep_ratio in (0, 1] and no tau, got {request}")
            scored = real_blocks(tokens, self.block_size)
            k = top_k_blocks(request.keep_ratio, scored)
            if k > min(self.selector.k_max, scored):
                raise ValueError(
                    f"top_k: keep_ratio {request.keep_ratio} of {scored} real blocks is k = {k}, beyond the sort "
                    f"width k_max = {self.selector.k_max} this pre-pass was built with"
                )
            select = SelectRequest(key_blocks=blocks, k=k)
        # Real tokens of every 64-token block: what the reduce sums per cell and the attention op counts per block.
        first = MASK_BLOCK * torch.arange(self.nb_pad)
        counts = (torch.tensor(tokens)[:, None] - first).clamp(0, MASK_BLOCK).to(torch.int32)
        real = counts > 0
        # The reduce modes read only the counts; the routing fields are filled so that the update accepts them.
        routing = RoutingRequest(counts=counts, candidate=real, exempt=torch.zeros_like(real), scored=real, k=1)
        return routing, [-(-t // CELL) for t in tokens], select

    def _write(self, routing: RoutingRequest, cells: list[int], select: SelectRequest, *, traced: bool) -> None:
        """A derived request into the buffers of the three pieces."""
        self.reducer.update(routing, traced=traced)
        self.scorer.update(cells, traced=traced)
        self.selector.update(select)

    # ------------------------------------------------------------------ forward

    def __call__(self, q: ttnn.Tensor, k: ttnn.Tensor) -> dict:
        """``block_mask`` and ``block_counts`` for the local shards ``q`` and ``k`` [1, H, rows, D], bf16 tiles in
        interleaved DRAM. The caller owns and deallocates ``block_mask``; ``block_counts`` is this instance's
        buffer."""
        if self.request is None:
            raise RuntimeError("no request is in force: update() sets one (a write that failed leaves none)")
        reduced_q, reduced_k = self.reducer.reduce(q, k)
        weights = self.scorer(reduced_q, reduced_k)
        return {"block_mask": self.selector(weights), "block_counts": self.reducer.block_counts.value}
