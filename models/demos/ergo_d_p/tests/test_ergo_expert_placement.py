# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The online expert-swap planner on the host, no device: budget, partners, label table and ledger mapping.

Counts are synthetic: a few hot experts per layer piled on chip 0 (and in one case on a chip of another column), so
every layer wants more swaps than the per-chip budget allows and the budget is what stops the plan.
"""

import pytest
import torch

from models.demos.ergo_d_p.tt import expert_placement
from models.demos.ergo_d_p.tt.expert_placement import SWAPS_PER_CHIP, expert_counts, layer_us, plan_swaps

MESH_SHAPE = (4, 8)
EXPERTS_PER_CHIP = 8
EXPERTS = 256
LAYERS = 12
COLUMN = MESH_SHAPE[0] * EXPERTS_PER_CHIP


def skewed_counts(seed: int = 0) -> torch.Tensor:
    """Routed rows per expert [LAYERS, EXPERTS]: background traffic plus hot experts on chips 0 and 9."""
    counts = torch.randint(0, 200, (LAYERS, EXPERTS), generator=torch.Generator().manual_seed(seed))
    counts[:, :4] += 3000
    counts[: LAYERS // 2, 9 * EXPERTS_PER_CHIP] += 4000
    return counts


def apply(labels: torch.Tensor, swaps: list) -> tuple[torch.Tensor, list[tuple[int, int]], torch.Tensor]:
    """``labels`` after ``swaps`` in order, each swap's two chips, and how many swaps each chip joined."""
    labels = labels.clone()
    chips, joined = [], torch.zeros(MESH_SHAPE[0] * MESH_SHAPE[1], dtype=torch.long)
    for row, a, b in swaps:
        pair = (int(labels[row, a]) // EXPERTS_PER_CHIP, int(labels[row, b]) // EXPERTS_PER_CHIP)
        chips.append(pair)
        joined[list(pair)] += 1
        labels[row, a], labels[row, b] = labels[row, b].clone(), labels[row, a].clone()
    return labels, chips, joined


def modeled_us(labels: torch.Tensor, counts: torch.Tensor) -> float:
    """Sum over layers of the busiest chip's modeled time under ``labels``."""
    rows = torch.zeros(LAYERS, MESH_SHAPE[0] * MESH_SHAPE[1], dtype=torch.float64)
    rows.scatter_add_(1, labels // EXPERTS_PER_CHIP, counts.double())
    return float(layer_us(rows, MESH_SHAPE).sum())


@pytest.mark.parametrize("start", ["identity", "shuffled"])
def test_plan_keeps_budget_and_columns(start):
    labels = torch.arange(EXPERTS).repeat(LAYERS, 1)
    if start == "shuffled":
        generator = torch.Generator().manual_seed(1)
        for row in range(LAYERS):
            for column in range(MESH_SHAPE[1]):
                block = labels[row, column * COLUMN : (column + 1) * COLUMN]
                labels[row, column * COLUMN : (column + 1) * COLUMN] = block[
                    torch.randperm(COLUMN, generator=generator)
                ]
    counts = skewed_counts()
    swaps, joined = plan_swaps(labels, counts, MESH_SHAPE, EXPERTS_PER_CHIP)
    after, chips, applied_joined = apply(labels, swaps)

    assert swaps, "skewed counts planned no swap"
    assert torch.equal(
        joined, applied_joined
    ), f"planner counted {joined.tolist()}, swaps join {applied_joined.tolist()}"
    assert int(joined.max()) == SWAPS_PER_CHIP, f"budget {SWAPS_PER_CHIP} not reached: {joined.tolist()}"
    assert all(a != b and a // MESH_SHAPE[0] == b // MESH_SHAPE[0] for a, b in chips), f"cross-column swap: {chips}"
    assert torch.equal(after.sort(1).values, torch.arange(EXPERTS).repeat(LAYERS, 1)), "labels are not a permutation"
    assert torch.equal(after // COLUMN, labels // COLUMN), "an expert left its column"
    assert modeled_us(after, counts) < modeled_us(labels, counts), "swaps did not lower the modeled busiest chips"


def test_row_partners_when_allowed(monkeypatch):
    monkeypatch.setattr(expert_placement, "PARTNER_AXES", (0, 1))
    labels = torch.arange(EXPERTS).repeat(LAYERS, 1)
    swaps, _ = plan_swaps(labels, skewed_counts(), MESH_SHAPE, EXPERTS_PER_CHIP)
    _, chips, joined = apply(labels, swaps)
    rows = MESH_SHAPE[0]
    assert all(a % rows == b % rows or a // rows == b // rows for a, b in chips), f"partner off row and column: {chips}"
    assert any(a // rows != b // rows for a, b in chips), "row partners allowed but never used"
    assert int(joined.max()) <= SWAPS_PER_CHIP


def test_balanced_counts_plan_nothing():
    labels = torch.arange(EXPERTS).repeat(LAYERS, 1)
    swaps, joined = plan_swaps(labels, torch.full((LAYERS, EXPERTS), 160), MESH_SHAPE, EXPERTS_PER_CHIP)
    assert swaps == [] and int(joined.sum()) == 0


def test_counts_map_back_to_experts():
    generator = torch.Generator().manual_seed(2)
    labels = torch.stack([torch.randperm(EXPERTS, generator=generator) for _ in range(LAYERS)])
    counts = skewed_counts(seed=3)
    by_label = torch.zeros_like(counts).scatter_(1, labels, counts)
    column_of_label = torch.arange(EXPERTS) // COLUMN
    shards = [torch.where(column_of_label == column, by_label, 0).int() for column in range(MESH_SHAPE[1])]
    assert torch.equal(expert_counts(shards, labels), counts)
