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
slices takes that share of its rows; ``label_rows`` builds the table from the slices per label. The planner weighs
moves as if an expert's labels, home first and then its replicas in label order, shared the slices evenly
(``even_slices``). Once the moves are chosen, ``level_slices`` hands slices of replicated experts from each column's
busiest chip to chips with fewer rows, which changes labels only. Every label keeps a slice, so ``owners`` finds it.

``plan_moves`` first frees every replica whose removal does not raise its layer's modeled time (a label-table change
only), then lowers each layer's busiest chip greedily, up to ``STEPS_PER_LAYER`` steps that each gain more than
``MIN_GAIN_US``. With spare slots a step is the best copy of one of the ``REPLICA_CANDIDATES`` heaviest experts on the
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
chunk k+1 sees new weights and new labels together. It plans from a running average of the counts so far, each chunk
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
# A replica saving no more than this is freed.
DROP_TOLERANCE_US = 1e-6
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


def _placement(owner: torch.Tensor, num_experts: int, experts_per_chip: int) -> tuple[torch.Tensor, ...]:
    """Each label's position in its expert's cycle [layers, labels]; each expert's label count and home label."""
    layers, num_labels = owner.shape
    homes = num_experts * experts_per_chip // num_labels
    label = torch.arange(num_labels)
    spare_labels, home_labels = label[label % experts_per_chip >= homes], label[label % experts_per_chip < homes]
    spare_owner = owner[:, spare_labels]
    position = torch.zeros_like(owner)
    size = torch.ones(layers, num_experts + 1, dtype=torch.long)
    if len(spare_labels):
        grouped, order = spare_owner.sort(dim=-1, stable=True)
        index = torch.arange(len(spare_labels)).expand_as(grouped)
        starts = torch.ones_like(grouped, dtype=torch.bool)
        starts[:, 1:] = grouped[:, 1:] != grouped[:, :-1]
        rank = torch.empty_like(order).scatter_(-1, order, index - index.where(starts, 0).cummax(-1).values)
        position[:, spare_labels] = torch.where(spare_owner >= 0, 1 + rank, 0)
        size.scatter_add_(1, spare_owner.where(spare_owner >= 0, num_experts), torch.ones_like(spare_owner))
    home = torch.empty(layers, num_experts, dtype=torch.long).scatter_(
        1, owner[:, home_labels], home_labels.expand(layers, -1)
    )
    return position, size[:, :num_experts], home


def _expert_labels(
    owner: torch.Tensor, home: torch.Tensor, experts: torch.Tensor, experts_per_chip: int
) -> torch.Tensor:
    """Labels of ``experts`` [layers, k] in cycle order (home, then replicas by label), -1 padded [layers, k, n]."""
    num_labels, homes = owner.shape[-1], home.shape[-1] * experts_per_chip // owner.shape[-1]
    label = torch.arange(num_labels)
    spare_labels = label[label % experts_per_chip >= homes]
    mine = owner[:, None, spare_labels] == experts[..., None]
    width = int(mine.sum(-1).max()) if len(spare_labels) else 0
    spares = spare_labels.where(mine, num_labels).sort(-1).values[..., :width]
    return torch.cat([home.gather(1, experts)[..., None], spares.where(spares < num_labels, -1)], -1)


def even_slices(owner: torch.Tensor, num_experts: int, experts_per_chip: int, slices: int) -> torch.Tensor:
    """Slices each label takes [layers, labels] when an expert's labels share its slices evenly, home first."""
    position, size, _ = _placement(owner, num_experts, experts_per_chip)
    n = size.gather(-1, owner.where(owner >= 0, 0))
    return ((slices - position + n - 1) // n).where(owner >= 0, 0)


def label_rows(owner: torch.Tensor, taken: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Label table [layers, slices, experts] of ``owner``: its label i serves ``taken[i]`` slices of its expert."""
    order = owner.where(owner >= 0, num_experts).sort(dim=-1, stable=True).indices
    labels = torch.repeat_interleave(order.flatten(), taken.gather(-1, order).flatten())
    return labels.reshape(len(owner), num_experts, -1).transpose(-1, -2)


def level_slices(
    owner: torch.Tensor, counts: torch.Tensor, mesh_cols: int, experts_per_chip: int, slices: int
) -> torch.Tensor:
    """Slices each label takes [layers, labels], moved from the even split one at a time off each mesh column's busiest
    chip while that lowers the pair's higher load by a row or more."""
    shape = owner.shape
    taken = even_slices(owner, counts.shape[-1], experts_per_chip, slices)
    weight = (counts.gather(-1, owner.where(owner >= 0, 0)) / slices).where(owner >= 0, 0)
    # One row per layer and mesh column.
    owner, taken, weight = (t.reshape(shape[0] * mesh_cols, -1) for t in (owner, taken, weight))
    rows, chip = torch.arange(len(owner)), torch.arange(owner.shape[-1]) // experts_per_chip
    same = (owner[:, :, None] == owner[:, None, :]) & (owner >= 0)[:, :, None]
    while True:
        load = _chip_rows(taken * weight, experts_per_chip)
        peak, busiest = load.max(-1, keepdim=True)
        gives = (chip == busiest) & (taken > 1)
        gets = (same & gives[:, None, :]).any(-1) & (chip != busiest)
        best, to = torch.maximum(peak - weight, load[:, chip] + weight).where(gets, torch.inf).min(-1)
        moved = best <= peak[:, 0] - 1
        if not moved.any():
            return taken.reshape(shape)
        source = (same[rows, to] & gives).long().argmax(-1)
        taken[rows[moved], source[moved]] -= 1
        taken[rows[moved], to[moved]] += 1


def _shares(
    owner: torch.Tensor, counts: torch.Tensor, experts_per_chip: int, slices: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rows each label takes [layers, labels] under an even split, and each expert's home label."""
    taken = even_slices(owner, counts.shape[-1], experts_per_chip, slices)
    return (
        counts.gather(-1, owner.where(owner >= 0, 0)) * taken / slices,
        _placement(owner, counts.shape[-1], experts_per_chip)[2],
    )


def _chip_rows(shares: torch.Tensor, experts_per_chip: int) -> torch.Tensor:
    """Routed rows per chip [..., chips] from rows per label [..., labels]."""
    chip = (torch.arange(shares.shape[-1]) // experts_per_chip).expand_as(shares)
    rows = torch.zeros(*shares.shape[:-1], shares.shape[-1] // experts_per_chip, dtype=shares.dtype)
    return rows.scatter_add_(-1, chip, shares)


def _contribution(
    labels: torch.Tensor, counts: torch.Tensor, num_chips: int, experts_per_chip: int, slices: int
) -> torch.Tensor:
    """Rows per chip [..., chips] of an expert with ``counts`` rows served under cycle-ordered ``labels``."""
    held = labels >= 0
    n = held.sum(-1, keepdim=True).clamp(min=1)
    share = counts[..., None] * ((slices - torch.arange(labels.shape[-1]) + n - 1) // n) / slices
    rows = torch.zeros(*labels.shape[:-1], num_chips, dtype=counts.dtype)
    return rows.scatter_add_(-1, (labels // experts_per_chip).where(held, 0), share.where(held, 0))


def _cycle_order(labels: torch.Tensor) -> torch.Tensor:
    """``labels`` [..., n] with the first (the home) kept first, the rest sorted and -1 moved last."""
    last = torch.iinfo(torch.long).max
    rest = labels[..., 1:].where(labels[..., 1:] >= 0, last).sort(-1).values
    return torch.cat([labels[..., :1], rest.where(rest != last, -1)], -1)


def _drop_cold(
    owner: torch.Tensor, counts: torch.Tensor, experts_per_chip: int, slices: int
) -> tuple[torch.Tensor, int]:
    """Frees, in label order, each replica whose removal keeps its layer's modeled time; returns owners, count."""
    layers, num_labels = owner.shape
    num_experts, chips = counts.shape[-1], num_labels // experts_per_chip
    homes = num_experts // chips
    share, home = _shares(owner, counts, experts_per_chip, slices)
    load = _chip_rows(share, experts_per_chip)
    owner, rows, dropped = owner.clone(), torch.arange(layers), 0
    for label in range(num_labels):
        expert = owner[:, label]
        held = expert >= 0
        if label % experts_per_chip < homes or not held.any():
            continue
        served = expert.where(held, 0)
        mine, rows_of = _expert_labels(owner, home, served[:, None], experts_per_chip)[:, 0], counts[rows, served]
        kept = _cycle_order(mine.where(mine != label, -1))
        trial = load - _contribution(mine, rows_of, chips, experts_per_chip, slices)
        trial += _contribution(kept, rows_of, chips, experts_per_chip, slices)
        drop = held & (layer_us(trial) <= layer_us(load) + DROP_TOLERANCE_US)
        owner[drop, label] = -1
        load = torch.where(drop[:, None], trial, load)
        dropped += int(drop.sum())
    return owner, dropped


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


def _layer_steps(
    owner: torch.Tensor, counts: torch.Tensor, mesh_shape: tuple[int, int], experts_per_chip: int, slices: int
) -> list[list[tuple]]:
    """Each layer's greedy steps [(gain us, label a, label b, chip a, chip b)], in order."""
    layers = owner.shape[0]
    num_experts = counts.shape[1]
    mesh_rows, mesh_cols = mesh_shape
    chip = torch.arange(mesh_rows * mesh_cols)
    homes = num_experts // len(chip)
    coords = torch.stack([chip % mesh_rows, chip // mesh_rows], dim=-1)
    same = coords[:, None, :] == coords[None, :, :]
    partners = torch.stack([same[..., 1 - axis] for axis in PARTNER_AXES]).any(0) & (chip[:, None] != chip[None, :])
    partner_chips = torch.nonzero(partners)[:, 1].reshape(len(chip), -1)
    home_slots, spare_slots = torch.arange(homes), torch.arange(homes, experts_per_chip)
    rows = torch.arange(layers)
    owner = owner.clone()
    active = torch.ones(layers, dtype=torch.bool)
    steps = [[] for _ in range(layers)]
    for _ in range(STEPS_PER_LAYER):
        share, home = _shares(owner, counts, experts_per_chip, slices)
        load = _chip_rows(share, experts_per_chip)
        busiest = load.argmax(1)

        if len(spare_slots):
            held = busiest[:, None] * experts_per_chip + torch.arange(experts_per_chip)
            top = share.gather(1, held).topk(REPLICA_CANDIDATES, dim=1)
            expert = owner.gather(1, held.gather(1, top.indices))
            served = expert.where(expert >= 0, 0)
            labels, rows_of = _expert_labels(owner, home, served, experts_per_chip), counts.gather(1, served)
            target = partner_chips[labels[..., 0] // experts_per_chip]
            spare = target[..., None] * experts_per_chip + spare_slots
            free = owner.gather(1, spare.flatten(1)).reshape(spare.shape) < 0
            spare = spare.gather(-1, free.long().argmax(-1, keepdim=True))[..., 0]
            holds = (labels[:, :, None, :] // experts_per_chip == target[..., None]).any(-1)
            valid = free.any(-1) & ~holds & (top.values > 0)[..., None]
            grown = _cycle_order(torch.cat([labels[:, :, None, :].expand(*target.shape, -1), spare[..., None]], -1))
            trial = _contribution(grown, rows_of[..., None], len(chip), experts_per_chip, slices) + load[:, None, None]
            trial -= _contribution(labels, rows_of, len(chip), experts_per_chip, slices)[:, :, None]
            peak = trial.amax(-1).where(valid, torch.inf).flatten(1)
            label_a = labels[..., :1].expand_as(target).flatten(1)
            label_b = spare.flatten(1)
        else:
            mine = busiest[:, None] * experts_per_chip + home_slots
            theirs = (partner_chips[busiest][..., None] * experts_per_chip + home_slots).flatten(1)
            their_chip = theirs // experts_per_chip
            delta = share.gather(1, theirs)[:, None, :] - share.gather(1, mine)[:, :, None]
            others = load.scatter(1, busiest[:, None], -torch.inf).topk(2, dim=1)
            rest = torch.where(their_chip == others.indices[:, :1], others.values[:, 1:], others.values[:, :1])
            peak = torch.maximum(
                load.gather(1, busiest[:, None])[..., None] + delta, load.gather(1, their_chip)[:, None] - delta
            )
            peak = torch.maximum(peak, rest[:, None, :]).flatten(1)
            label_a = mine[:, :, None].expand(-1, -1, theirs.shape[1]).flatten(1)
            label_b = theirs[:, None, :].expand(-1, homes, -1).flatten(1)

        best = peak.argmin(1)
        gain = layer_us(load) - layer_us(peak[rows, best][:, None])
        active &= gain > MIN_GAIN_US
        if not active.any():
            break
        a, b = label_a[rows, best], label_b[rows, best]
        held_a, held_b = owner[rows, a], owner[rows, b]
        fields = (gain, a, b, a // experts_per_chip, b // experts_per_chip)
        for row, step in zip(rows[active].tolist(), zip(*(t[active].tolist() for t in fields))):
            steps[row].append(step)
        owner[rows[active], b[active]] = held_a[active]
        owner[rows[active], a[active]] = (held_a if len(spare_slots) else held_b)[active]
    return steps


def plan_moves(
    labels: torch.Tensor, counts: torch.Tensor, mesh_shape: tuple[int, int], experts_per_chip: int, ring: bool
) -> tuple[list[tuple[int, str, int, int]], torch.Tensor, int, int]:
    """Moves [(layer row, kind, label a, label b)] in order, the label table after them, copies on the busiest link (or
    swaps on the busiest chip), replicas freed."""
    layers, slices, num_experts = labels.shape
    chips = mesh_shape[0] * mesh_shape[1]
    counts = counts.double()
    owner, dropped = _drop_cold(owners(labels, experts_per_chip * chips), counts, experts_per_chip, slices)
    steps = _layer_steps(owner, counts, mesh_shape, experts_per_chip, slices)
    kind, budget = ("copy", COPIES_PER_LINK) if experts_per_chip * chips > num_experts else ("swap", SWAPS_PER_CHIP)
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

    def after_chunk(self) -> None:
        """Enqueues the ledger read of the chunk just queued, then plans from the counts up to the previous chunk."""
        start = time.perf_counter()
        model = self.model
        shards = ttnn.get_device_tensors(model.route_ledger)[: model.mesh_device.shape[1]]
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
