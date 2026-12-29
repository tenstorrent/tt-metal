# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Online expert re-placement between Ergo prefill chunks: plan expert swaps and hot-expert replicas from routed
counts, apply them.

Per MoE layer the chip with the most routed rows sets the time: its column's dispatch and combine wait for it, its
experts and their norm run longest, and every other chip waits in the reduce-scatter. ``layer_us`` models that with
the PF-LAYERPROBE-C fit (fixed us plus us per row for each phase; dispatch and combine follow the column's busiest
chip, experts and norm the chip itself). Every term grows with rows, so the layer time is the fixed part plus
``US_PER_ROW`` times the busiest chip's rows.

A layer's placement is its label table [slices, experts] (``moe.py``); ``owners`` gives the expert each label serves,
-1 for a free spare slot. The gate deals token row t to slice t % slices, so a label that takes s of an expert's
slices takes that share of its rows; ``label_rows`` builds the table from the slices per label. ``level_slices`` splits
each expert evenly over its labels, then hands slices of replicated experts from each column's busiest chip to chips
with fewer rows, which changes labels only. Every label keeps a slice, so ``owners`` finds it.

``plan_moves`` first frees every replica whose removal does not raise its layer's modeled time (a label-table change
only), then lowers each layer's busiest chip greedily, up to ``STEPS_PER_LAYER`` steps that each gain more than
``MIN_GAIN_US`` once the slices are leveled again. With spare slots a step is the best copy of one of the ``REPLICA_CANDIDATES`` heaviest experts on the
busiest chip from its home slot into a free spare slot of a partner chip that does not hold it yet. Without spare
slots it is the best swap of a home expert of the busiest chip with a home expert of a partner chip. Steps of all
layers are admitted by descending gain; a refused step ends its layer's plan. All copies of a boundary run at once
(``copy_expert_slots``), so the busiest link of a column sets their time: on a ring ``copy_route`` sends each copy the
short way round, or the less loaded way when both are as short, and a copy is admitted while its links carry fewer than
``COPIES_PER_LINK``. Copies read home slots and write free spares, so they need no order. Swaps run one after the
other, and each chip joins at most ``SWAPS_PER_CHIP``.

Partners share a mesh column (``PARTNER_AXES``), so an expert and its replicas stay in its home column and its rows
still go back to its tokens' chips in that column, which sum the token's local experts in top-k order before the
reduce-scatter across columns: a token's MoE output is bit-identical in every placement. Moving across columns would
regroup those sums.

The model's route ledger holds per-label counts [MoE layers, labels]; each mesh column counts its own labels, so the
8 column shards add to the totals, and the label table in force for that chunk maps them to expert ids by summing
each expert's labels (``expert_counts``). The model's ``label_table`` is the only copy of the placement; the planner
reads it and returns the next one.

``OnlineExpertSwaps`` is the boundary step with lag 2: after chunk k it enqueues a non-blocking read of chunk k's
ledger, then waits for chunk k-1's (finished on device, since chunk k is queued behind it) and plans while chunk k
runs; before chunk k+1 it applies that plan, all moves and then one label-table write on the one command queue, so
chunk k+1 sees new weights and new labels together. A grouped forward of any size (``prefill_forward_group``) is one
step: one boundary before it, and its ledger counts the rows of all its chunks. It plans from a running average of the counts so far, each chunk
weighing ``COUNT_DECAY`` of the next: one chunk's counts are a noisy guess of a later chunk's, and moves that follow
the noise use up the budget.
"""

import heapq
import time

import torch
from loguru import logger

import ttnn

# Swaps per chip per boundary, on models without spares.
SWAPS_PER_CHIP = 4
# Replica copies per ring link and direction per boundary.
COPIES_PER_LINK = 4
STEPS_PER_LAYER = 24
# Weight of older chunks in the planned counts.
COUNT_DECAY = 0.85
MIN_GAIN_US = 20.0
# Busiest chip's heaviest experts tried as replicas.
REPLICA_CANDIDATES = 3
# Mesh axes a swap partner may differ along; (0,) keeps columns.
PARTNER_AXES = (0,)
# Slice moves and replicas must save this.
MIN_GAIN_ROWS = 1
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
    """Expert served under each label [..., num_labels] of table ``labels`` [..., slices, experts]; -1 if none."""
    experts = torch.arange(labels.shape[-1]).expand(labels.shape)
    owner = torch.full((*labels.shape[:-2], num_labels), -1, dtype=torch.long)
    return owner.scatter_(-1, labels.flatten(-2).long(), experts.flatten(-2))


def expert_counts(column_counts: list[torch.Tensor], labels: torch.Tensor) -> torch.Tensor:
    """Routed rows per expert [layers, experts] from the ledger's column shards and that chunk's label table."""
    layers, _, experts = labels.shape
    by_label = torch.stack([c.long().reshape(layers, -1) for c in column_counts]).sum(0)
    owner = owners(labels, by_label.shape[-1])
    counts = torch.zeros(layers, experts + 1, dtype=torch.long)
    return counts.scatter_add_(1, owner.where(owner >= 0, experts), by_label)[:, :experts]


def label_rows(owner: torch.Tensor, taken: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Label table [layers, slices, experts] of ``owner``: its label i serves ``taken[i]`` slices of its expert."""
    order = owner.where(owner >= 0, num_experts).sort(dim=-1, stable=True).indices
    labels = torch.repeat_interleave(order.flatten(), taken.gather(-1, order).flatten())
    return labels.reshape(len(owner), num_experts, -1).transpose(-1, -2)


def _columns(owner: torch.Tensor, counts: torch.Tensor, mesh_cols: int, slices: int) -> tuple[torch.Tensor, ...]:
    """Owners and rows per slice of each label, one row per layer and mesh column [layers * mesh_cols, labels]."""
    weight = (counts.gather(-1, owner.where(owner >= 0, 0)) / slices).where(owner >= 0, 0)
    return owner.reshape(len(owner) * mesh_cols, -1), weight.reshape(len(owner) * mesh_cols, -1)


def _same_expert(owner: torch.Tensor) -> torch.Tensor:
    """Which labels of a mesh column serve the same expert [columns, labels, labels]."""
    return (owner[:, :, None] == owner[:, None, :]) & (owner >= 0)[:, :, None]


def _level(owner: torch.Tensor, taken: torch.Tensor, weight: torch.Tensor, experts_per_chip: int) -> torch.Tensor:
    """``taken`` [columns, labels] after moving slices one at a time off each column's busiest chip, while that lowers
    the pair's higher load by ``MIN_GAIN_ROWS``."""
    taken, same = taken.clone(), _same_expert(owner)
    rows, chip = torch.arange(len(owner)), torch.arange(owner.shape[-1]) // experts_per_chip
    while True:
        load = _chip_rows(taken * weight, experts_per_chip)
        peak, busiest = load.max(-1, keepdim=True)
        gives = (chip == busiest) & (taken > 1)
        gets = (same & gives[:, None, :]).any(-1) & (chip != busiest)
        best, to = torch.maximum(peak - weight, load[:, chip] + weight).where(gets, torch.inf).min(-1)
        moved = best <= peak[:, 0] - MIN_GAIN_ROWS
        if not moved.any():
            return taken
        source = (same[rows, to] & gives).long().argmax(-1)
        taken[rows[moved], source[moved]] -= 1
        taken[rows[moved], to[moved]] += 1


def level_slices(
    owner: torch.Tensor, counts: torch.Tensor, mesh_cols: int, experts_per_chip: int, slices: int
) -> torch.Tensor:
    """Slices each label takes [layers, labels]: an even split per expert, then leveled inside each mesh column."""
    column, weight = _columns(owner, counts, mesh_cols, slices)
    same = _same_expert(column)
    n = same.sum(-1)
    even = ((slices - same.tril(-1).sum(-1) + n - 1) // n.clamp(min=1)).where(column >= 0, 0)
    return _level(column, even, weight, experts_per_chip).reshape(owner.shape)


def _chip_rows(shares: torch.Tensor, experts_per_chip: int) -> torch.Tensor:
    """Routed rows per chip [..., chips] from rows per label [..., labels]."""
    chip = (torch.arange(shares.shape[-1]) // experts_per_chip).expand_as(shares)
    rows = torch.zeros(*shares.shape[:-1], shares.shape[-1] // experts_per_chip, dtype=shares.dtype)
    return rows.scatter_add_(-1, chip, shares)


def _drop_cold(
    owner: torch.Tensor, counts: torch.Tensor, mesh_cols: int, experts_per_chip: int, slices: int
) -> tuple[torch.Tensor, int]:
    """Frees, in label order, each replica its layer's busiest chip does not need; returns owners, count."""
    homes = counts.shape[-1] * experts_per_chip // owner.shape[-1]
    column, weight = _columns(owner, counts, mesh_cols, slices)
    taken = level_slices(owner, counts, mesh_cols, experts_per_chip, slices).reshape(column.shape)
    peak = _chip_rows(taken * weight, experts_per_chip).reshape(len(owner), -1).amax(-1)
    peak = peak.repeat_interleave(mesh_cols) + MIN_GAIN_ROWS
    column, label, dropped = column.clone(), torch.arange(column.shape[-1]), 0
    for spare in label[label % experts_per_chip >= homes].tolist():
        held = torch.nonzero(column[:, spare] >= 0)[:, 0]
        if not len(held):
            continue
        fewer, trial, rows = column[held], taken[held], torch.arange(len(held))
        home = ((fewer == fewer[:, spare, None]) & (label % experts_per_chip < homes)).long().argmax(-1)
        trial[rows, home] += trial[:, spare]
        fewer[:, spare], trial[:, spare] = -1, 0
        trial = _level(fewer, trial, weight[held], experts_per_chip)
        drop = _chip_rows(trial * weight[held], experts_per_chip).amax(-1) <= peak[held]
        column[held[drop]], taken[held[drop]] = fewer[drop], trial[drop]
        dropped += int(drop.sum())
    return column.reshape(owner.shape), dropped


def copy_route(
    source: int, target: int, rows: int, load: dict[tuple[int, int], int], ring: bool
) -> tuple[int, int, list]:
    """Direction (0 to the next chip, 1 to the previous), hops and links (chip, direction) of a copy between two chips
    of one column, given the copies ``load`` already on each link; only a ``ring`` links its last chip to its first."""
    first, a, b = source - source % rows, source % rows, target % rows
    routes = []
    for direction, step in enumerate((1, -1)):
        if not ring and (b - a) * step < 0:
            continue
        hops = (b - a) * step % rows
        links = [(first + (a + step * hop) % rows, direction) for hop in range(hops)]
        routes.append((hops, max(load.get(link, 0) for link in links), direction, links))
    hops, _, direction, links = min(routes)
    return direction, hops, links


def _copy_steps(
    owner: torch.Tensor, counts: torch.Tensor, mesh_shape: tuple[int, int], experts_per_chip: int, slices: int
) -> list[list[tuple]]:
    """Each layer's greedy replica copies [(gain us, home label, spare label, chip, chip)], in order."""
    layers, (mesh_rows, mesh_cols) = len(owner), mesh_shape
    column, weight = (t.clone() for t in _columns(owner, counts, mesh_cols, slices))
    taken = level_slices(owner, counts, mesh_cols, experts_per_chip, slices).reshape(column.shape)
    label = torch.arange(column.shape[-1])
    is_spare = label % experts_per_chip >= counts.shape[-1] // (mesh_rows * mesh_cols)
    hops = torch.arange(1, mesh_rows).repeat(REPLICA_CANDIDATES)
    active = torch.arange(layers)
    steps = [[] for _ in range(layers)]
    for _ in range(STEPS_PER_LAYER):
        load = _chip_rows(taken * weight, experts_per_chip).reshape(layers, mesh_cols, mesh_rows)[active]
        peaks, chips = load.max(-1)
        busiest = peaks.argmax(-1, keepdim=True)
        others = peaks.scatter(1, busiest, 0).amax(-1)
        source = chips.gather(1, busiest)
        at = active * mesh_cols + busiest[:, 0]
        held = source * experts_per_chip + torch.arange(experts_per_chip)
        hot = held.gather(1, (taken * weight)[at].gather(1, held).topk(REPLICA_CANDIDATES).indices)

        # One trial per hot label and other chip.
        row = torch.arange(len(active)).repeat_interleave(len(hops))
        hot, target = hot.repeat_interleave(mesh_rows - 1, 1).flatten(), ((source + hops) % mesh_rows).flatten()
        grown, more, split = column[at][row], weight[at][row], taken[at][row]
        trial = torch.arange(len(row))
        expert, on_target = grown[trial, hot], label // experts_per_chip == target[:, None]
        free = on_target & is_spare & (grown < 0)
        holds = (on_target & (grown == expert[:, None])).any(-1)
        valid = free.any(-1) & ~holds & (split[trial, hot] > 1)
        spare = free.long().argmax(-1)
        grown[trial, spare], more[trial, spare] = expert, more[trial, hot]
        split[trial, hot] -= 1
        split[trial, spare] = 1
        peak = torch.full((len(row),), torch.inf, dtype=load.dtype)
        split[valid] = _level(grown[valid], split[valid], more[valid], experts_per_chip)
        peak[valid] = _chip_rows(split[valid] * more[valid], experts_per_chip).amax(-1)
        peak, best = torch.maximum(peak, others[row]).reshape(len(active), -1).min(-1)
        gain = layer_us(peaks) - layer_us(peak[:, None])
        keep = gain > MIN_GAIN_US
        if not keep.any():
            break
        best = (torch.arange(len(active)) * len(hops) + best)[keep]
        active, at, busiest, gain = active[keep], at[keep], busiest[keep, 0], gain[keep]
        column[at], weight[at], taken[at] = grown[best], more[best], split[best]
        home = ((grown[best] == expert[best, None]) & ~is_spare).long().argmax(-1)
        a, b = (busiest * len(label) + local for local in (home, spare[best]))
        fields = (gain, a, b, a // experts_per_chip, b // experts_per_chip)
        for layer, step in zip(active.tolist(), zip(*(t.tolist() for t in fields))):
            steps[layer].append(step)
    return steps


def _swap_steps(
    owner: torch.Tensor, counts: torch.Tensor, mesh_shape: tuple[int, int], homes: int
) -> list[list[tuple]]:
    """Each layer's greedy home swaps [(gain us, label a, label b, chip a, chip b)], in order."""
    layers, mesh_rows = len(owner), mesh_shape[0]
    chip = torch.arange(mesh_rows * mesh_shape[1])
    coords = torch.stack([chip % mesh_rows, chip // mesh_rows], dim=-1)
    same = coords[:, None, :] == coords[None, :, :]
    partners = torch.stack([same[..., 1 - axis] for axis in PARTNER_AXES]).any(0) & (chip[:, None] != chip[None, :])
    partner_chips = torch.nonzero(partners)[:, 1].reshape(len(chip), -1)
    slots, rows = torch.arange(homes), torch.arange(layers)
    owner = owner.clone()
    active = torch.ones(layers, dtype=torch.bool)
    steps = [[] for _ in range(layers)]
    for _ in range(STEPS_PER_LAYER):
        share = counts.gather(1, owner)
        load = _chip_rows(share, homes)
        busiest = load.argmax(1)
        mine = busiest[:, None] * homes + slots
        theirs = (partner_chips[busiest][..., None] * homes + slots).flatten(1)
        their_chip = theirs // homes
        delta = share.gather(1, theirs)[:, None, :] - share.gather(1, mine)[:, :, None]
        others = load.scatter(1, busiest[:, None], -torch.inf).topk(2, dim=1)
        rest = torch.where(their_chip == others.indices[:, :1], others.values[:, 1:], others.values[:, :1])
        peak = torch.maximum(
            load.gather(1, busiest[:, None])[..., None] + delta, load.gather(1, their_chip)[:, None] - delta
        )
        peak = torch.maximum(peak, rest[:, None, :]).flatten(1)
        best = peak.argmin(1)
        gain = layer_us(load) - layer_us(peak[rows, best][:, None])
        active &= gain > MIN_GAIN_US
        if not active.any():
            break
        a, b = mine[rows, best // theirs.shape[1]], theirs[rows, best % theirs.shape[1]]
        held_a, held_b = owner[rows, a], owner[rows, b]
        fields = (gain, a, b, a // homes, b // homes)
        for row, step in zip(rows[active].tolist(), zip(*(t[active].tolist() for t in fields))):
            steps[row].append(step)
        owner[rows[active], b[active]] = held_a[active]
        owner[rows[active], a[active]] = held_b[active]
    return steps


def plan_moves(
    labels: torch.Tensor, counts: torch.Tensor, mesh_shape: tuple[int, int], experts_per_chip: int, ring: bool
) -> tuple[list[tuple[int, str, int, int]], torch.Tensor, int, int]:
    """Moves [(layer row, kind, label a, label b)] in order, the label table after them, copies on the busiest link (or
    swaps on the busiest chip), replicas freed."""
    layers, slices, num_experts = labels.shape
    chips = mesh_shape[0] * mesh_shape[1]
    counts = counts.double()
    owner = owners(labels, experts_per_chip * chips)
    if experts_per_chip * chips > num_experts:
        owner, dropped = _drop_cold(owner, counts, mesh_shape[1], experts_per_chip, slices)
        steps = _copy_steps(owner, counts, mesh_shape, experts_per_chip, slices)
        kind, budget = "copy", COPIES_PER_LINK
    else:
        steps, dropped = _swap_steps(owner, counts, mesh_shape, experts_per_chip), 0
        kind, budget = "swap", SWAPS_PER_CHIP
    load = {}
    taken = [0] * layers
    heap = [(-layer[0][0], row) for row, layer in enumerate(steps) if layer]
    heapq.heapify(heap)
    moves = []
    while heap:
        _, row = heapq.heappop(heap)
        _, a, b, *used = steps[row][taken[row]]
        if kind == "copy":
            _, _, used = copy_route(*used, mesh_shape[0], load, ring)
        if any(load.get(key, 0) >= budget for key in used):
            continue
        for key in used:
            load[key] = load.get(key, 0) + 1
        moves.append((row, kind, a, b))
        held_a, held_b = int(owner[row, a]), int(owner[row, b])
        owner[row, b] = held_a
        owner[row, a] = held_b if kind == "swap" else held_a
        taken[row] += 1
        if taken[row] < len(steps[row]):
            heapq.heappush(heap, (-steps[row][taken[row]][0], row))
    taken = level_slices(owner, counts, mesh_shape[1], experts_per_chip, slices)
    return moves, label_rows(owner, taken, num_experts), max(load.values(), default=0), dropped


class OnlineExpertSwaps:
    """The lag-2 chunk boundary step on an ErgoModel built with ``movable_experts``; one record per boundary."""

    def __init__(self, model):
        self.model = model
        self.boundaries = []
        self._read = None
        self._plan = None
        self._counts = 0
        self._weight = 0

    def reset(self) -> None:
        """Drops the pending ledger read, the plan and the counts, so the chunks run so far (a warm-up) place nothing."""
        if self._read is not None:
            ttnn.event_synchronize(self._read[1])
        self._read = None
        self._plan = None
        self._counts = 0
        self._weight = 0

    def before_chunk(self) -> None:
        """Applies the pending plan: every move, then one label-table write."""
        plan, self._plan = self._plan, None
        if plan is None:
            return
        start = time.perf_counter()
        labels = plan.pop("labels")
        if not torch.equal(labels, self.model.label_table):
            self.model.move_experts(plan["moves"], labels)
        plan["boundary_ms"] = plan.pop("planning_ms") + (time.perf_counter() - start) * 1e3
        self.boundaries.append(plan)
        copies = sum(kind == "copy" for _, kind, _, _ in plan["moves"])
        logger.info(
            f"[ergo-pf] expert moves at boundary {len(self.boundaries)}: {len(plan['moves']) - copies} swaps, "
            f"{copies} replica copies, {plan['dropped']} replicas freed, busiest link or chip {plan['busiest']}, plan "
            f"{plan['plan_ms']:.2f} ms, boundary {plan['boundary_ms']:.2f} ms"
        )

    def after_chunk(self, chunks: int = 1) -> None:
        """Enqueues the ledger read of the forward of ``chunks`` chunks just queued (a group's ledger counts all its
        chunks), then plans from the counts up to the previous forward."""
        start = time.perf_counter()
        model = self.model
        ledger = model.route_ledger if chunks == 1 else model.group_route_ledgers[chunks]
        shards = ttnn.get_device_tensors(ledger)[: model.mesh_device.shape[1]]
        read = [ttnn.from_device(shard, blocking=False) for shard in shards]
        previous, self._read = self._read, (read, ttnn.record_event(model.mesh_device), model.label_table.clone())
        if previous is None:
            return
        hosts, event, labels = previous
        ttnn.event_synchronize(event)
        self._counts = COUNT_DECAY * self._counts + expert_counts([ttnn.to_torch(host) for host in hosts], labels)
        self._weight = COUNT_DECAY * self._weight + 1
        planned = time.perf_counter()
        moves, labels, busiest, dropped = plan_moves(
            model.label_table,
            self._counts / self._weight,
            tuple(model.mesh_device.shape),
            model.moes[0].experts_per_chip,
            model.ring,
        )
        end = time.perf_counter()
        self._plan = {
            "moves": [(model.moe_layer_ids[row], kind, a, b) for row, kind, a, b in moves],
            "labels": labels,
            "dropped": dropped,
            "busiest": busiest,
            "plan_ms": (end - planned) * 1e3,
            "planning_ms": (end - start) * 1e3,
        }

    def totals(self, first: int = 0) -> dict:
        """Moves and host time summed over the boundaries from ``first`` on."""
        records = self.boundaries[first:]
        kinds = [kind for r in records for _, kind, _, _ in r["moves"]]
        return {
            "boundaries": len(records),
            "swaps": kinds.count("swap"),
            "copies": kinds.count("copy"),
            "dropped": sum(r["dropped"] for r in records),
            "busiest_max": max((r["busiest"] for r in records), default=0),
            "plan_ms": round(sum(r["plan_ms"] for r in records), 2),
            "boundary_ms": round(sum(r["boundary_ms"] for r in records), 2),
        }
