# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The online expert placement planner on the host, no device: budgets, partners, replica slices, ledger mapping.

Counts are synthetic: four hot experts on chip 0 in the first half of the layers, which swaps spread over the column,
and in the second half one expert on chip 9 hotter than a whole chip's traffic, which only a replica splits. The
layers want more moves than the budget allows, so the budget is what stops the plan. Each case runs with 8 slots per
chip (swaps, limited per chip) and with one spare slot per chip (replica copies, limited per ring link).
"""

from types import SimpleNamespace

import pytest
import torch

from models.demos.ergo_d_p.tt import expert_placement
from models.demos.ergo_d_p.tt.expert_placement import (
    COPIES_PER_LINK,
    COUNT_DECAY,
    SWAPS_PER_CHIP,
    OnlineExpertSwaps,
    copy_route,
    expert_counts,
    label_rows,
    layer_us,
    level_slices,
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
@pytest.mark.parametrize("ring", [True, False], ids=["ring", "line"])
def test_plan_keeps_budget_and_columns(ring, start, spare):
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
    moves, after, busiest, _ = plan_moves(labels, counts, MESH_SHAPE, epc, ring)
    chips = [(a // epc, b // epc) for _, _, a, b in moves]
    load = {}
    for pair in chips:
        for key in copy_route(*pair, MESH_SHAPE[0], load, ring)[2] if spare else pair:
            load[key] = load.get(key, 0) + 1
    budget = COPIES_PER_LINK if spare else SWAPS_PER_CHIP

    assert moves, "skewed counts planned no move"
    assert busiest == max(load.values()) == budget, f"budget {budget}, planner counted {busiest}, moves give {load}"
    assert all(a != b and a // MESH_SHAPE[0] == b // MESH_SHAPE[0] for a, b in chips), f"cross-column move: {chips}"
    assert torch.equal(after // column, labels // column), "an expert or replica left its column"
    assert modeled_us(after, counts, epc) < modeled_us(labels, counts, epc), "moves did not lower the busiest chips"
    assert {kind for _, kind, _, _ in moves} == {
        "copy" if spare else "swap"
    }, f"moves with {spare} spare slots: {moves}"
    if spare:
        targets = [(row, b) for row, _, _, b in moves]
        assert all(a % epc < HOMES_PER_CHIP <= b % epc for _, _, a, b in moves), f"copy not home -> spare: {moves}"
        assert len(set(targets)) == len(targets), f"two copies write one slot: {moves}"
    assert torch.equal(replay(labels, moves, epc), owners(after, epc * CHIPS)), "moves do not give the new table"


def test_copy_route_balances_the_ring():
    rows, first, load = MESH_SHAPE[0], 2 * MESH_SHAPE[0], {}
    assert copy_route(first, first + 1, rows, load, ring=True) == (0, 1, [(first, 0)])
    assert copy_route(first, first + 3, rows, load, ring=True) == (1, 1, [(first, 1)])
    around = [copy_route(first + 1, first + 3, rows, load, ring=True)]
    for link in around[0][2]:
        load[link] = 1
    around.append(copy_route(first + 1, first + 3, rows, load, ring=True))
    assert [links for _, _, links in around] == [[(first + 1, 0), (first + 2, 0)], [(first + 1, 1), (first, 1)]]


def test_copy_route_stays_on_a_line():
    rows, first = MESH_SHAPE[0], 2 * MESH_SHAPE[0]
    for a in range(rows):
        for b in set(range(rows)) - {a}:
            direction, hops, links = copy_route(first + a, first + b, rows, {}, ring=False)
            chips = range(a, b) if b > a else range(a, b, -1)
            assert (direction, hops) == (int(b < a), abs(b - a))
            assert links == [(first + chip, direction) for chip in chips]


def test_labels_level_the_columns():
    epc = HOMES_PER_CHIP + 1
    labels = home_table(1)
    for seed in range(3):
        counts = skewed_counts(seed)
        _, labels, _, _ = plan_moves(labels, counts, MESH_SHAPE, epc, ring=True)
    owner = owners(labels, epc * CHIPS)
    home_slot = torch.arange(epc * CHIPS) % epc < HOMES_PER_CHIP
    assert torch.equal(owner[:, home_slot].sort(1).values, torch.arange(EXPERTS).repeat(LAYERS, 1)), "homes"
    assert bool((owner[:, ~home_slot] >= 0).any()), "no replica placed"
    even = level_slices(owner, torch.zeros_like(counts), MESH_SHAPE[1], epc, SLICES)
    level = level_slices(owner, counts, MESH_SHAPE[1], epc, SLICES)
    assert torch.equal(label_rows(owner, level, EXPERTS), labels), "table is not its own placement's rows"
    assert not torch.equal(level, even), "skewed counts kept the even split"
    assert torch.equal(level > 0, owner >= 0), "a label lost its last slice"
    assert torch.equal(owners(label_rows(owner, even, EXPERTS), epc * CHIPS), owner), "the split changed the owners"
    rows = counts.gather(1, owner.clamp(min=0)) / SLICES
    for name, taken in (("even", even), ("level", level)):
        dealt = torch.zeros(LAYERS, EXPERTS, dtype=torch.long).scatter_add_(1, owner.clamp(min=0), taken)
        assert bool((dealt == SLICES).all()), f"{name} split does not serve every slice once"
    busiest = [(rows * t).reshape(LAYERS * MESH_SHAPE[1], MESH_SHAPE[0], epc).sum(-1).amax(1) for t in (level, even)]
    assert bool((busiest[0] <= busiest[1]).all()), "leveling raised a column's busiest chip"
    assert modeled_us(labels, counts, epc) < modeled_us(label_rows(owner, even, EXPERTS), counts, epc)


def test_cold_replica_is_freed():
    epc = HOMES_PER_CHIP + 1
    labels = home_table(1)
    labels[:, 1::2, 200] = 24 * epc + HOMES_PER_CHIP
    counts = torch.full((LAYERS, EXPERTS), 160)
    moves, after, _, freed = plan_moves(labels, counts, MESH_SHAPE, epc, ring=True)
    assert moves == [] and freed == LAYERS, f"{freed} replicas freed, moves {moves}"
    assert torch.equal(after, home_table(1)), "the freed replica is still in the table"


@pytest.mark.parametrize("spare", [0, 1], ids=["no-spare", "spare"])
def test_balanced_counts_plan_nothing(spare):
    labels = home_table(spare)
    moves, after, busiest, freed = plan_moves(
        labels, torch.full((LAYERS, EXPERTS), 160), MESH_SHAPE, HOMES_PER_CHIP + spare, ring=True
    )
    assert moves == [] and freed == 0 and busiest == 0 and torch.equal(after, labels)


def test_row_partners_when_allowed(monkeypatch):
    monkeypatch.setattr(expert_placement, "PARTNER_AXES", (0, 1))
    labels = home_table(0)
    moves, _, busiest, _ = plan_moves(labels, skewed_counts(), MESH_SHAPE, HOMES_PER_CHIP, ring=True)
    chips = [(a // HOMES_PER_CHIP, b // HOMES_PER_CHIP) for _, _, a, b in moves]
    rows = MESH_SHAPE[0]
    assert all(a % rows == b % rows or a // rows == b // rows for a, b in chips), f"partner off row and column: {chips}"
    assert any(a // rows != b // rows for a, b in chips), "row partners allowed but never used"
    assert busiest <= SWAPS_PER_CHIP


def test_counts_map_back_to_experts():
    epc = HOMES_PER_CHIP + 1
    _, labels, _, _ = plan_moves(home_table(1), skewed_counts(), MESH_SHAPE, epc, ring=True)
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
        lambda labels, counts, *_: planned.append(counts) or ([], labels, 0, 0),
    )
    swaps = OnlineExpertSwaps(
        SimpleNamespace(
            mesh_device=SimpleNamespace(shape=MESH_SHAPE),
            route_ledger=None,
            label_table=home_table(1),
            moes=[SimpleNamespace(experts_per_chip=HOMES_PER_CHIP + 1)],
            moe_layer_ids=list(range(LAYERS)),
            ring=True,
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


def test_each_group_size_reads_its_own_ledger(monkeypatch):
    read = []
    device = SimpleNamespace(
        get_device_tensors=lambda ledger: read.append(ledger) or [None] * MESH_SHAPE[1],
        from_device=lambda shard, blocking: shard,
        record_event=lambda mesh_device, *_: None,
    )
    monkeypatch.setattr(expert_placement, "ttnn", device)
    model = SimpleNamespace(
        mesh_device=SimpleNamespace(shape=MESH_SHAPE),
        route_ledger="one chunk",
        group_route_ledgers={2: "pair", 4: "quad"},
        label_table=home_table(1),
    )
    for chunks in [1, 2, 4]:
        OnlineExpertSwaps(model).after_chunk(chunks)
    assert read == ["one chunk", "pair", "quad"]
