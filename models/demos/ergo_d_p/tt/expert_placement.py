# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Online expert re-placement between Ergo prefill chunks: plan expert swaps from routed counts, apply them.

Per MoE layer the chip with the most routed rows sets the time: its column's dispatch and combine wait for it, its
experts and their norm run longest, and every other chip waits in the reduce-scatter. ``layer_us`` models that with
the PF-LAYERPROBE-C fit (fixed us plus us per row for each phase; dispatch and combine follow the column's busiest
chip, experts and norm the chip itself). Every term grows with rows, so the layer time is the fixed part plus
``US_PER_ROW`` times the busiest chip's rows, and a trial swap needs only its new busiest chip: the larger of its two
chips' new rows and the most rows on any other chip. ``plan_swaps`` lowers it greedily: each layer swaps an expert
of its busiest chip with an expert of a partner chip, up to ``STEPS_PER_LAYER`` steps that each gain more than
``MIN_GAIN_US``; steps of all layers are admitted by descending gain while both chips have joined fewer than
``SWAPS_PER_CHIP`` swaps at this boundary, which bounds the boundary's move time on every chip.

Partners share a mesh column (``PARTNER_AXES``), so an expert's rows still go back to its tokens' chips in that
column, which sum the token's local experts in top-k order before the reduce-scatter across columns: a token's MoE
output is bit-identical in every placement. Swapping across columns would regroup those sums.

The model's route ledger holds per-label counts [MoE layers, experts]; each mesh column counts its own labels, so the
8 column shards add to the totals, and the label table in force for that chunk maps them to expert ids
(``expert_counts``). The model's ``label_table`` is the only copy of the placement; the planner reads it.

``OnlineExpertSwaps`` is the boundary step with lag 2: after chunk k it enqueues a non-blocking read of chunk k's
ledger, then waits for chunk k-1's (finished on device, since chunk k is queued behind it) and plans from it while
chunk k runs; before chunk k+1 it applies that plan, all moves and then one label-table write on the one command
queue, so chunk k+1 sees new weights and new labels together.
"""

import heapq
import time

import torch
from loguru import logger

import ttnn

# Swaps a chip joins per boundary, over all layers.
SWAPS_PER_CHIP = 4
STEPS_PER_LAYER = 24
MIN_GAIN_US = 20.0
# Mesh axes a partner may differ along; (0,) keeps columns.
PARTNER_AXES = (0,)
# (fixed us, us per row) per phase.
DISPATCH_US = (401.2, 0.1852)
EXPERTS_US = (1014.4, 0.3071)
EXPERT_NORM_US = (79.2, 0.0692)
COMBINE_US = (-144.4, 0.5962)
FIXED_US = DISPATCH_US[0] + COMBINE_US[0] + EXPERTS_US[0] + EXPERT_NORM_US[0]
US_PER_ROW = DISPATCH_US[1] + COMBINE_US[1] + EXPERTS_US[1] + EXPERT_NORM_US[1]


def layer_us(rows: torch.Tensor) -> torch.Tensor:
    """Modeled MoE time of a layer from routed rows per chip [..., chips]: set by the busiest chip."""
    return FIXED_US + US_PER_ROW * rows.amax(-1)


def owners(labels: torch.Tensor, num_labels: int) -> torch.Tensor:
    """The expert served under each label [..., num_labels] for label table ``labels`` [..., slices, experts]; -1
    where none is."""
    experts = torch.arange(labels.shape[-1]).expand(labels.shape)
    owner = torch.full((*labels.shape[:-2], num_labels), -1, dtype=torch.long)
    return owner.scatter_(-1, labels.flatten(-2).long(), experts.flatten(-2))


def expert_counts(column_counts: list[torch.Tensor], labels: torch.Tensor) -> torch.Tensor:
    """Routed rows per expert id [MoE layers, experts] from the ledger's column shards, given the label table
    [MoE layers, slices, experts] that was in force for that chunk: each expert sums its labels."""
    layers, _, experts = labels.shape
    by_label = torch.stack([c.long().reshape(layers, -1) for c in column_counts]).sum(0)
    owner = owners(labels, by_label.shape[-1])
    counts = torch.zeros(layers, experts + 1, dtype=torch.long)
    return counts.scatter_add_(1, owner.where(owner >= 0, experts), by_label)[:, :experts]


def _layer_steps(chip_of: torch.Tensor, counts: torch.Tensor, mesh_shape: tuple[int, int]) -> list[list[tuple]]:
    """Each layer's greedy swap steps from placement ``chip_of`` [layers, experts], each step assuming the earlier
    ones: per layer [(gain us, expert a, expert b, chip a, chip b)]."""
    layers = chip_of.shape[0]
    mesh_rows, mesh_cols = mesh_shape
    chip = torch.arange(mesh_rows * mesh_cols)
    coords = torch.stack([chip % mesh_rows, chip // mesh_rows], dim=-1)
    same = coords[:, None, :] == coords[None, :, :]
    partners = torch.stack([same[..., 1 - axis] for axis in PARTNER_AXES]).any(0) & (chip[:, None] != chip[None, :])
    rows = torch.arange(layers)
    chip_of = chip_of.clone()
    active = torch.ones(layers, dtype=torch.bool)
    steps = [[] for _ in range(layers)]
    for _ in range(STEPS_PER_LAYER):
        load = torch.zeros(layers, len(chip), dtype=counts.dtype).scatter_add_(1, chip_of, counts)
        busiest = load.argmax(1, keepdim=True)
        mine = torch.nonzero(chip_of == busiest)[:, 1].reshape(layers, -1)
        theirs = torch.nonzero(partners[busiest[:, 0]].gather(1, chip_of))[:, 1].reshape(layers, -1)
        their_chip = chip_of.gather(1, theirs)
        delta = counts.gather(1, theirs)[:, None, :] - counts.gather(1, mine)[:, :, None]
        others = load.scatter(1, busiest, -torch.inf).topk(2, dim=1)
        rest = torch.where(their_chip == others.indices[:, :1], others.values[:, 1:], others.values[:, :1])
        peak = torch.maximum(load.gather(1, busiest)[..., None] + delta, load.gather(1, their_chip)[:, None, :] - delta)
        peak = torch.maximum(peak, rest[:, None, :]).flatten(1)
        best = peak.argmin(1)
        gain = layer_us(load) - layer_us(peak[rows, best][:, None])
        active &= gain > MIN_GAIN_US
        if not active.any():
            break
        a, b = mine[rows, best // theirs.shape[1]], theirs[rows, best % theirs.shape[1]]
        chip_a, chip_b = chip_of[rows, a], chip_of[rows, b]
        for row, step in zip(rows[active].tolist(), zip(*(t[active].tolist() for t in (gain, a, b, chip_a, chip_b)))):
            steps[row].append(step)
        chip_of[rows[active], a[active]] = chip_b[active]
        chip_of[rows[active], b[active]] = chip_a[active]
    return steps


def plan_swaps(
    labels: torch.Tensor, counts: torch.Tensor, mesh_shape: tuple[int, int], experts_per_chip: int
) -> tuple[list[tuple[int, int, int]], torch.Tensor]:
    """Swaps for label table ``labels`` from routed rows per expert ``counts`` [MoE layers, experts]: [(MoE layer row,
    expert a, expert b)] in apply order, and how many swaps each chip joins."""
    steps = _layer_steps(labels.long() // experts_per_chip, counts.double(), mesh_shape)
    joined = [0] * (mesh_shape[0] * mesh_shape[1])
    taken = [0] * len(steps)
    heap = [(-layer[0][0], row) for row, layer in enumerate(steps) if layer]
    heapq.heapify(heap)
    swaps = []
    while heap:
        _, row = heapq.heappop(heap)
        _, a, b, chip_a, chip_b = steps[row][taken[row]]
        if joined[chip_a] >= SWAPS_PER_CHIP or joined[chip_b] >= SWAPS_PER_CHIP:
            continue
        joined[chip_a] += 1
        joined[chip_b] += 1
        swaps.append((row, a, b))
        taken[row] += 1
        if taken[row] < len(steps[row]):
            heapq.heappush(heap, (-steps[row][taken[row]][0], row))
    return swaps, torch.tensor(joined)


class OnlineExpertSwaps:
    """The lag-2 chunk boundary step on an ErgoModel built with ``movable_experts``; one record per boundary."""

    def __init__(self, model):
        self.model = model
        self.boundaries = []
        self._read = None
        self._plan = None

    def reset(self) -> None:
        """Drops the pending ledger read and plan, so the chunks run so far (a warm-up) place nothing."""
        if self._read is not None:
            ttnn.event_synchronize(self._read[1])
        self._read = None
        self._plan = None

    def before_chunk(self) -> None:
        """Applies the pending plan: every move, then one label-table write."""
        plan, self._plan = self._plan, None
        if plan is None:
            return
        start = time.perf_counter()
        if plan["swaps"]:
            self.model.swap_experts(plan["swaps"])
        plan["boundary_ms"] = plan.pop("planning_ms") + (time.perf_counter() - start) * 1e3
        self.boundaries.append(plan)
        logger.info(
            f"[ergo-pf] expert swaps at boundary {len(self.boundaries)}: {len(plan['swaps'])} swaps, busiest chip "
            f"{plan['busiest']}, plan {plan['plan_ms']:.2f} ms, boundary {plan['boundary_ms']:.2f} ms"
        )

    def after_chunk(self) -> None:
        """Enqueues the ledger read of the chunk just queued, then plans from the previous chunk's counts."""
        start = time.perf_counter()
        model = self.model
        shards = ttnn.get_device_tensors(model.route_ledger)[: model.mesh_device.shape[1]]
        read = [ttnn.from_device(shard, blocking=False) for shard in shards]
        previous, self._read = self._read, (read, ttnn.record_event(model.mesh_device), model.label_table.clone())
        if previous is None:
            return
        hosts, event, labels = previous
        ttnn.event_synchronize(event)
        counts = expert_counts([ttnn.to_torch(host) for host in hosts], labels)
        planned = time.perf_counter()
        swaps, joined = plan_swaps(
            model.label_table[:, 0], counts, tuple(model.mesh_device.shape), model.moes[0].experts_per_chip
        )
        end = time.perf_counter()
        self._plan = {
            "swaps": [(model.moe_layer_ids[row], a, b) for row, a, b in swaps],
            "busiest": int(joined.max()),
            "plan_ms": (end - planned) * 1e3,
            "planning_ms": (end - start) * 1e3,
        }

    def totals(self, first: int = 0) -> dict:
        """Swaps and host time summed over the boundaries from ``first`` on."""
        records = self.boundaries[first:]
        return {
            "boundaries": len(records),
            "swaps": sum(len(r["swaps"]) for r in records),
            "busiest_chip_max": max((r["busiest"] for r in records), default=0),
            "plan_ms": round(sum(r["plan_ms"] for r in records), 2),
            "boundary_ms": round(sum(r["boundary_ms"] for r in records), 2),
        }
