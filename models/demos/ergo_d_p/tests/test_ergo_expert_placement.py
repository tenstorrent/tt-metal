# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The online expert placement planner on the host, no device: budget, partners, replica label rows, ledger mapping.

Counts are synthetic: four hot experts on chip 0 in the first half of the layers, which swaps spread over the column,
and in the second half one expert on chip 9 hotter than a whole chip's traffic, which only a replica splits. The
layers want more moves than the per-chip budget allows, so the budget is what stops the plan. Each case runs with 8
slots per chip (swaps only) and with one spare slot per chip (swaps and replica copies).
"""

from types import SimpleNamespace

import pytest
import torch

from models.demos.ergo_d_p.tt import expert_placement
from models.demos.ergo_d_p.tt.expert_placement import (
    COUNT_DECAY,
    MOVE_US,
    MOVES_PER_CHIP,
    OnlineExpertSwaps,
    _queue_order,
    expert_counts,
    label_rows,
    layer_us,
    owners,
    plan_moves,
)

MESH_SHAPE = (4, 8)
CHIPS = MESH_SHAPE[0] * MESH_SHAPE[1]
HOMES_PER_CHIP = 8
EXPERTS = 256
LAYERS = 12
SLICES = 8


def home_table(spare: int) -> torch.Tensor:
    """Every expert in its home slot, the same in all slices [LAYERS, SLICES, EXPERTS]."""
    home = torch.arange(EXPERTS)
    return (home + home // HOMES_PER_CHIP * spare).repeat(LAYERS, SLICES, 1)


def skewed_counts(seed: int = 0) -> torch.Tensor:
    """Routed rows per expert [LAYERS, EXPERTS]: background, hot experts on chip 0, then one on chip 9."""
    counts = torch.randint(0, 200, (LAYERS, EXPERTS), generator=torch.Generator().manual_seed(seed))
    counts[: LAYERS // 2, :4] += 3000
    counts[LAYERS // 2 :, 9 * HOMES_PER_CHIP] += 8000
    return counts


def modeled_us(labels: torch.Tensor, counts: torch.Tensor, epc: int) -> float:
    """Sum over layers of the busiest chip's modeled time; each expert's rows split over its slices' labels."""
    rows = torch.zeros(LAYERS, CHIPS, dtype=torch.float64)
    rows.scatter_add_(1, (labels // epc).flatten(1), (counts.double() / SLICES).repeat(1, SLICES))
    return float(layer_us(rows).sum())


def replay(labels: torch.Tensor, moves: list, epc: int) -> torch.Tensor:
    """Owners [LAYERS, labels] after applying ``moves`` to ``labels``'s owners in order."""
    owner = owners(labels, epc * CHIPS)
    for row, kind, a, b in moves:
        held_a, held_b = int(owner[row, a]), int(owner[row, b])
        owner[row, b] = held_a
        owner[row, a] = held_b if kind == "swap" else held_a
    return owner


@pytest.mark.parametrize("spare", [0, 1], ids=["no-spare", "spare"])
@pytest.mark.parametrize("start", ["home", "shuffled"])
def test_plan_keeps_budget_and_columns(start, spare):
    epc = HOMES_PER_CHIP + spare
    column = MESH_SHAPE[0] * epc
    labels = home_table(spare)
    if start == "shuffled":
        generator = torch.Generator().manual_seed(1)
        for row in range(LAYERS):
            for col in range(MESH_SHAPE[1]):
                block = labels[row, 0, col * 32 : (col + 1) * 32]
                labels[row, :, col * 32 : (col + 1) * 32] = block[torch.randperm(32, generator=generator)]
    counts = skewed_counts()
    moves, after, joined, _ = plan_moves(labels, counts, MESH_SHAPE, epc)
    chips = [(a // epc, b // epc) for _, _, a, b in moves]
    applied = torch.zeros(CHIPS, dtype=torch.long)
    for pair in chips:
        applied[list(pair)] += 1

    assert moves, "skewed counts planned no move"
    assert torch.equal(joined, applied), f"planner counted {joined.tolist()}, moves join {applied.tolist()}"
    assert int(joined.max()) == MOVES_PER_CHIP, f"budget {MOVES_PER_CHIP} not reached: {joined.tolist()}"
    assert all(a != b and a // MESH_SHAPE[0] == b // MESH_SHAPE[0] for a, b in chips), f"cross-column move: {chips}"
    assert torch.equal(after // column, labels // column), "an expert or replica left its column"
    assert modeled_us(after, counts, epc) < modeled_us(labels, counts, epc), "moves did not lower the busiest chips"
    copies = [(a, b) for _, kind, a, b in moves if kind == "copy"]
    assert bool(copies) == bool(spare), f"{len(copies)} replica copies with {spare} spare slots"
    assert all(a % epc < HOMES_PER_CHIP <= b % epc for a, b in copies), f"copy not home -> spare: {copies}"
    assert torch.equal(replay(labels, moves, epc), owners(after, epc * CHIPS)), "moves do not give the new table"


def test_label_rows_are_replica_cycles():
    epc = HOMES_PER_CHIP + 1
    labels = home_table(1)
    for seed in range(3):
        _, labels, _, _ = plan_moves(labels, skewed_counts(seed), MESH_SHAPE, epc)
    owner = owners(labels, epc * CHIPS)
    assert torch.equal(label_rows(owner, EXPERTS, epc, SLICES), labels), "table is not its own placement's rows"
    home_slot = torch.arange(epc * CHIPS) % epc < HOMES_PER_CHIP
    assert torch.equal(owner[:, home_slot].sort(1).values, torch.arange(EXPERTS).repeat(LAYERS, 1)), "homes"
    assert bool((owner[:, ~home_slot] >= 0).any()), "no replica placed"
    for row in range(LAYERS):
        for expert in range(EXPERTS):
            served = labels[row, :, expert].tolist()
            held = sorted(set(served), key=lambda label: (label % epc >= HOMES_PER_CHIP, label))
            assert served == [held[s % len(held)] for s in range(SLICES)], f"layer {row} expert {expert}: {served}"
            assert len({label // epc for label in held}) == len(held), f"two labels on one chip: {held}"


def test_cold_replica_is_freed():
    epc = HOMES_PER_CHIP + 1
    labels = home_table(1)
    labels[:, 1::2, 200] = 24 * epc + HOMES_PER_CHIP
    counts = torch.full((LAYERS, EXPERTS), 160)
    moves, after, _, freed = plan_moves(labels, counts, MESH_SHAPE, epc)
    assert moves == [] and freed == LAYERS, f"{freed} replicas freed, moves {moves}"
    assert torch.equal(after, home_table(1)), "the freed replica is still in the table"


@pytest.mark.parametrize("spare", [0, 1], ids=["no-spare", "spare"])
def test_balanced_counts_plan_nothing(spare):
    labels = home_table(spare)
    moves, after, joined, freed = plan_moves(
        labels, torch.full((LAYERS, EXPERTS), 160), MESH_SHAPE, HOMES_PER_CHIP + spare
    )
    assert moves == [] and freed == 0 and int(joined.sum()) == 0 and torch.equal(after, labels)


def test_row_partners_when_allowed(monkeypatch):
    monkeypatch.setattr(expert_placement, "PARTNER_AXES", (0, 1))
    labels = home_table(0)
    moves, _, joined, _ = plan_moves(labels, skewed_counts(), MESH_SHAPE, HOMES_PER_CHIP)
    chips = [(a // HOMES_PER_CHIP, b // HOMES_PER_CHIP) for _, _, a, b in moves]
    rows = MESH_SHAPE[0]
    assert all(a % rows == b % rows or a // rows == b // rows for a, b in chips), f"partner off row and column: {chips}"
    assert any(a // rows != b // rows for a, b in chips), "row partners allowed but never used"
    assert int(joined.max()) <= MOVES_PER_CHIP


def test_counts_map_back_to_experts():
    epc = HOMES_PER_CHIP + 1
    _, labels, _, _ = plan_moves(home_table(1), skewed_counts(), MESH_SHAPE, epc)
    counts = skewed_counts(seed=3)
    by_label = torch.zeros(LAYERS, epc * CHIPS, dtype=torch.long)
    for row in range(LAYERS):
        for expert in range(EXPERTS):
            dealt = torch.bincount(labels[row, :, expert], minlength=epc * CHIPS)
            split = counts[row, expert] * dealt // SLICES
            split[labels[row, 0, expert]] += counts[row, expert] - split.sum()
            by_label[row] += split
    column_of_label = torch.arange(epc * CHIPS) // (MESH_SHAPE[0] * epc)
    shards = [torch.where(column_of_label == column, by_label, 0).int() for column in range(MESH_SHAPE[1])]
    assert torch.equal(expert_counts(shards, labels), counts)


def test_queue_order_keeps_layers_and_cuts_waiting():
    def finish_us(moves):
        free = [0.0] * CHIPS
        for _, kind, a, b in moves:
            free[a // epc] = free[b // epc] = max(free[a // epc], free[b // epc]) + MOVE_US[kind]
        return max(free)

    epc, rows = HOMES_PER_CHIP + 1, MESH_SHAPE[0]
    draw = torch.randint(0, 1 << 16, (60, 4), generator=torch.Generator().manual_seed(0)).tolist()
    planned = []
    for layer, column, row, kind in draw:
        chip, partner = (column % MESH_SHAPE[1] * rows + r % rows for r in (row, row + 1))
        planned.append((layer % LAYERS, "swap" if kind % 4 == 0 else "copy", chip * epc, partner * epc + 1))
    queued = _queue_order(planned, CHIPS, epc)
    assert len(queued) == len(planned)
    for layer in range(LAYERS):
        assert [m for m in queued if m[0] == layer] == [m for m in planned if m[0] == layer], f"layer {layer} reordered"
    assert finish_us(queued) < finish_us(planned)


def test_plan_averages_counts_until_reset(monkeypatch):
    chunks = [skewed_counts(seed) for seed in range(3)]
    ledger, planned = iter(chunks + chunks), []
    device = SimpleNamespace(
        get_device_tensors=lambda _: [None] * MESH_SHAPE[1],
        from_device=lambda shard, blocking: shard,
        record_event=lambda mesh_device, *_: None,
        event_synchronize=lambda event: None,
        to_torch=lambda host: host,
    )
    monkeypatch.setattr(expert_placement, "ttnn", device)
    monkeypatch.setattr(expert_placement, "expert_counts", lambda columns, labels: next(ledger))
    monkeypatch.setattr(
        expert_placement,
        "plan_moves",
        lambda labels, counts, *_: planned.append(counts) or ([], labels, torch.zeros(CHIPS), 0),
    )
    swaps = OnlineExpertSwaps(
        SimpleNamespace(
            mesh_device=SimpleNamespace(shape=MESH_SHAPE),
            route_ledger=None,
            label_table=home_table(1),
            moes=[SimpleNamespace(experts_per_chip=HOMES_PER_CHIP + 1)],
            moe_layer_ids=list(range(LAYERS)),
        )
    )
    for _ in range(4):
        swaps.after_chunk()
    weights = [COUNT_DECAY**2, COUNT_DECAY, 1]
    assert torch.equal(planned[0], chunks[0].float()), "the first plan must use the first chunk's counts alone"
    expected = sum(w * c for w, c in zip(weights, chunks)) / sum(weights)
    assert torch.allclose(planned[2], expected), "older chunks must weigh COUNT_DECAY less per chunk"
    swaps.reset()
    swaps.after_chunk()
    swaps.after_chunk()
    assert torch.equal(planned[3], chunks[0].float()), "reset must forget earlier counts"
