# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``sampled_rows``: ``greedy_rows`` for a request that samples. From every verify row's largest logits on each device
(``lanes_head.consumer`` with ``top``) to what the pass reads next, as one program: the accepted drafts, the token behind
them, both as ids and embedding rows. The host decides nothing, so the pass is launched ahead like a greedy one.

The law is plain sampling's (``sampling._filter``: temperature, top-k, top-p with the token that crosses it, min-p) with
point-mass acceptance (``speculative_sampling.accept_point_mass``), in integers: a logit ``x`` of a row whose largest is
``m`` weighs ``round(2^26 exp((x - m) / T))``, from a table over the 2^-10 grid that differences of bf16 logits lie on (an
error below fp32's own). Every sum, cut and comparison behind it is exact (:func:`decide`). A device's 32 largest logits
hold every candidate of ``top_k <= 32``: nothing can be missed and no row needs the host.

The draws are the request's splitmix64 stream (``sampling.UniformStream``), ``rows`` a pass, advanced by the program itself:
the host writes the stream's state where the pass loop is entered and follows it in its own copy."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, NamedTuple, Sequence

import torch
from ttnn.tools.trace_allocation_tracker import acknowledge_corruptible

import ttnn

from ...contracts import TP_SIZE
from .. import gr_fold, greedy_rows, halfprog, row_ccl
from .. import program as fp
from ..lanes_head import entries
from ..registry import BITWISE, FusedKernel, enabled, register

NAME = "sampled_rows"
ROWS = 4  # 3 drafts and the row behind them
TOP = 32  # logits a device keeps of every row
WEIGHT_ONE = 1 << 26  # the largest logit's weight: 32 of them stay below 2^32
DRAW_BITS = 24
GRID, TABLE = 1024, 65536  # entries per unit of logit; entries, the last one 0
TABLE_PAGE = 1024
MAX_TEMPERATURE = 4.0  # exp(-64 / 4) is below fp32's epsilon
WORDS = 16  # of the policy, the state and the statistics
CB = 0
HUB_BYTES = 4096 + 2 * 128 + 2 * 64 + 192 + 64 + ROWS * TOP * 64 + ROWS * 1280  # kernels/hub.cpp
FP32, U32, BF16 = ttnn.float32, ttnn.uint32, ttnn.bfloat16
KERNEL = fp.kernel_source(NAME, "hub.cpp")
MASK64 = (1 << 64) - 1


# --- the law on the host ---------------------------------------------------------------------------------------------


def weight_table(temperature: float) -> torch.Tensor:
    """``round(2^26 exp(-i / (1024 T)))``, int64 ``[65536]``, 0 at the end."""

    if not 0 < temperature <= MAX_TEMPERATURE:
        raise ValueError(f"temperature must be in (0, {MAX_TEMPERATURE}], got {temperature}")
    index = torch.arange(TABLE, dtype=torch.float64)
    table = torch.round(WEIGHT_ONE * torch.exp(-index / (GRID * float(temperature)))).to(torch.int64)
    table[-1] = 0
    return table


class Policy(NamedTuple):
    """A request's filters as the program reads them: ``top_p`` in 2^-32 (ignored unless ``cuts``), ``min_weight`` >= 1."""

    top_k: int
    top_p: int
    cuts: int
    min_weight: int

    @classmethod
    def of(cls, *, top_k: int, top_p: float, min_p: float) -> "Policy":
        if not 1 <= top_k <= TOP or not 0 < top_p <= 1 or not 0 <= min_p <= 1:
            raise ValueError(
                f"{NAME} takes top_k 1..{TOP}, top_p in (0, 1], min_p in [0, 1]: {top_k}, {top_p}, {min_p}"
            )
        share = math.ceil(top_p * 2**32)  # up: entries that sum to just top_p do not cut the next one
        cuts = int(share < 1 << 32)
        return cls(top_k, share if cuts else 0, cuts, max(1, math.ceil(min_p * WEIGHT_ONE)))


class Nucleus(NamedTuple):
    ids: list
    weights: list

    @property
    def total(self) -> int:
        return sum(self.weights)

    def draw(self, draw: int, skip: int | None = None) -> int:
        """The first entry whose prefix sum passes ``draw`` / 2^24 of the sum, ``skip`` left out."""

        left = [(i, w) for j, (i, w) in enumerate(zip(self.ids, self.weights)) if j != skip]
        total, running = sum(w for _, w in left), 0
        for token, weight in left:
            running += weight
            if running << DRAW_BITS > draw * total:
                return token
        return left[-1][0]


def nucleus(values: torch.Tensor, ids: torch.Tensor, policy: Policy, table: torch.Tensor) -> Nucleus:
    """One row's kept candidates: ``values`` fp32 and ``ids`` of every device's ``TOP`` largest logits."""

    order = sorted(range(len(values)), key=lambda i: (-float(values[i]), int(ids[i])))[: policy.top_k]
    largest = float(values[order[0]])
    index = [min(int((largest - float(values[i])) * GRID), TABLE - 1) for i in order]
    weights = [int(table[i]) for i in index]
    total, kept, before = sum(weights), 0, 0
    for weight in weights:
        if kept and ((policy.cuts and before << 32 > policy.top_p * total) or weight < policy.min_weight):
            break
        before, kept = before + weight, kept + 1
    return Nucleus([int(ids[i]) for i in order[:kept]], weights[:kept])


class Decision(NamedTuple):
    accepted: int
    token: int
    weights: tuple  # of the drafts looked at, and their rows' sums
    totals: tuple
    resampled: bool
    draw: int  # the one that chose the token
    kept: int

    def statistics(self) -> torch.Tensor:
        """The program's statistics row (``fused.mtp_accept``'s lanes; the guard's is 0, no row needs one)."""

        row = torch.zeros(WORDS, dtype=torch.float32)
        row[:10] = -1.0
        for j, (weight, total) in enumerate(zip(self.weights, self.totals)):
            row[j], row[5 + j] = float(weight), float(total)
        row[11:] = torch.tensor([self.resampled, self.accepted, self.token, self.draw, self.kept], dtype=torch.float32)
        return row


def decide(
    pages: Sequence[torch.Tensor], drafts: Sequence[int], policy: Policy, table, draws: Sequence[int]
) -> Decision:
    """The program's decision: ``pages`` the devices' ``[rows, TOP]`` words, ``draws`` the pass's 24-bit draws."""

    weights, totals = [], []
    for r in range(len(drafts) + 1):
        own = [entries(page[r]) for page in pages]
        values = torch.cat([v for v, _ in own])
        ids = torch.cat([i + d * greedy_rows.LOCAL_VOCAB for d, (_, i) in enumerate(own)])
        row = nucleus(values, ids, policy, table)
        if r == len(drafts):
            return Decision(r, row.draw(draws[r]), tuple(weights), tuple(totals), False, draws[r], len(row.ids))
        at = row.ids.index(int(drafts[r])) if int(drafts[r]) in row.ids else None
        weights.append(0 if at is None else row.weights[at])
        totals.append(row.total)
        if draws[r] * row.total >= weights[-1] << DRAW_BITS:
            token = row.draw(draws[r + 1], at)
            return Decision(r, token, tuple(weights), tuple(totals), True, draws[r + 1], len(row.ids))
    raise AssertionError("unreachable")


# --- the device side -------------------------------------------------------------------------------------------------


@dataclass
class Constants:
    """The program's replicated host-written tensors: the policy, the table of the request's temperature and the state of
    its stream of draws."""

    mesh: Any
    policy: Any  # uint32 [1, 1, 1, 16]: Policy's fields
    state: Any  # uint32 [1, 1, 1, 16]: the splitmix64 state, low word first
    weights: Any  # uint32 [1, 1, 64, 1024]
    temperature: float
    resident: Policy

    @classmethod
    def build(cls, mesh) -> "Constants":
        policy = Policy.of(top_k=20, top_p=0.95, min_p=0.0)
        put = lambda host: _host(host, mesh).to(mesh, ttnn.DRAM_MEMORY_CONFIG)  # noqa: E731
        return cls(mesh, put(_words(policy)), put(_words(())), put(_table(1.0)), 1.0, policy)

    def _write(self, host: torch.Tensor, target) -> None:
        ttnn.copy_host_to_device_tensor(_host(host, self.mesh), target)

    def write_policy(self, policy: Policy, temperature: float) -> None:
        """At a request's start."""

        if temperature != self.temperature:
            self._write(_table(temperature), self.weights)
            self.temperature = temperature
        if policy != self.resident:
            self._write(_words(policy), self.policy)
            self.resident = policy

    def write_state(self, state: int) -> None:
        """Where the pass loop is entered: the next pass's draws follow ``state``."""

        self._write(_words((state & 0xFFFFFFFF, (state & MASK64) >> 32)), self.state)

    def tensors(self) -> tuple:
        return self.policy, self.state, self.weights

    def mark_corruptible(self) -> None:
        for tensor in self.tensors():
            acknowledge_corruptible(tensor)

    def release(self) -> None:
        for tensor in self.tensors():
            ttnn.deallocate(tensor)


def _words(values: Sequence[int]) -> torch.Tensor:
    row = torch.zeros(1, 1, 1, WORDS, dtype=torch.int64)
    row[..., : len(values)] = torch.tensor([int(v) for v in values], dtype=torch.int64)
    return row


def _table(temperature: float) -> torch.Tensor:
    return weight_table(temperature).reshape(1, 1, TABLE // TABLE_PAGE, TABLE_PAGE)


def _host(values: torch.Tensor, mesh):
    signed = torch.where(values >= 1 << 31, values - (1 << 32), values).to(torch.int32)  # the bit pattern
    return ttnn.from_torch(
        signed, dtype=U32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
    )


def sampled_rows(mesh, candidates, constants: Constants, *, drafts, table, statistics) -> greedy_rows.Result:
    """``candidates``: every row's :data:`TOP` largest logits on this device, ``lanes_head.consumer``'s pages
    ``[1, 1, rows, TOP]``. ``drafts`` (fp32 lanes ``[d_1 .. d_k, sentinel ..]``), ``table`` as ``greedy_rows``' ones. The
    result is ``greedy_rows``' with the emitted ids ``[d_1 .. d_a, x, sentinel ..]`` for the argmaxes, zero embeddings
    behind them; ``statistics`` (fp32 ``[1, 1, 1, 16]``) takes :meth:`Decision.statistics`."""

    shape = tuple(int(v) for v in candidates.shape)
    if shape != (1, 1, ROWS, TOP) or candidates.dtype != U32:
        raise ValueError(f"{NAME} takes uint32 candidates [1, 1, {ROWS}, {TOP}], got {candidates.dtype} {shape}")
    rm, tile = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
    scalar = lambda dtype, layout=rm: fp.allocate((1, 1, 1, 1), dtype, layout, mesh)  # noqa: E731
    lanes = fp.allocate((1, 1, 1, fp.TILE), FP32, rm, mesh)
    accept = greedy_rows.Accept(scalar(FP32, tile), scalar(FP32), scalar(U32), scalar(FP32))
    embedding = fp.allocate((1, 1, fp.TILE, greedy_rows.LOCAL_HIDDEN), BF16, tile, mesh)

    family = row_ccl._family(mesh, NAME, 1)
    hub_core = ttnn.CoreCoord(int(row_ccl.HUB.x), int(row_ccl.HUB.y))
    hub = halfprog.core_set([(hub_core.x, hub_core.y)])
    read = [candidates, drafts, constants.policy, constants.weights, table]
    written = [constants.state, lanes, *accept, embedding, statistics]
    bound = [lanes, drafts, *accept, constants.policy, constants.weights, table, embedding, candidates, statistics]
    bound.append(constants.state)
    args = [ROWS, CB, greedy_rows.LOCAL_VOCAB, greedy_rows._bits(greedy_rows.SENTINEL), TABLE_PAGE]
    args += [a for t in bound for a in fp.accessor_args(t)]

    def kernels(rank, backward, forward):
        own = [rank, family.slots_addr, row_ccl.slot_stride(family.rows_max), *family.data_addr, family.seq_addr]
        own += [t.buffer_address() for t in bound]
        return [
            fp.reader_kernel(KERNEL, hub, args, [(hub_core, own + backward)]),
            fp.writer_kernel(KERNEL, hub, args, [(hub_core, own + forward)]),
        ]

    cbs = [fp.cb_descriptor(CB, BF16, HUB_BYTES, 1, hub)]
    semaphores = [fp.semaphore_descriptor(i, hub) for i in range(3)]
    fp.run_program(read + written, row_ccl.line_program(mesh, gr_fold.line(mesh), kernels, cbs, semaphores, hub_core))
    for t in (lanes, *accept, embedding):
        fp.stamp_topology(t, table, 3 if t is embedding else None)
    return greedy_rows.Result(lanes, accept, embedding)


def serves(mesh, rows: int) -> bool:
    """Whether a pass of ``rows`` rows can end in this program: switched on, on the TP=4 line."""

    return rows == ROWS and enabled(NAME) and greedy_rows.serves(mesh, rows) and TP_SIZE == 4


def composed(*_, **__):
    raise RuntimeError(f"without {NAME} the host decides (tools/qwen38_sampling.py accept_pass)")


register(
    FusedKernel(
        name=NAME,
        replaces="a sampled pass's candidate gather, its host decision and the emitted ids' embedding",
        tolerance=BITWISE,
        fused=sampled_rows,
        composed=composed,
    )
)
