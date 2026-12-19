# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The input checks of ``trace_cases``: each passes a trace input that reproduces what the trace recorded downstream of
it and refuses one that does not (the rows of another position), and ``checked`` fails closed below a bar and on NaN.
A check that always passed would feed the device a wrong input and score it against a reference it never produced,
unseen. CPU only, tiny dimensions."""

from __future__ import annotations

import math

import pytest
import torch

from models.demos.deepseek_v3_d_p.tests.long_context_accuracy.kimi_k3_1 import trace_cases as tc
from models.demos.deepseek_v3_d_p.tests.long_context_accuracy.kimi_k3_1.golden_producer import Dims, layer_keys, route64

SMALL = Dims(heads=2, nope=4, rope=4, v=4, lora=8, index_heads=2, index_dim=8, topk=4, eps=1e-6)
HIDDEN = 16


def _dsa_weights(gen: torch.Generator) -> dict[str, torch.Tensor]:
    return {
        "kv_a_proj_with_mqa.weight": torch.randn(SMALL.lora + SMALL.rope, HIDDEN, generator=gen, dtype=torch.float64),
        "kv_a_layernorm.weight": 1 + 0.1 * torch.randn(SMALL.lora, generator=gen, dtype=torch.float64),
        "indexer.wk.weight": torch.randn(SMALL.index_dim, HIDDEN, generator=gen, dtype=torch.float64),
        "indexer.k_norm.weight": 1 + 0.1 * torch.randn(SMALL.index_dim, generator=gen, dtype=torch.float64),
        "indexer.k_norm.bias": 0.1 * torch.randn(SMALL.index_dim, generator=gen, dtype=torch.float64),
    }


def test_dsa_input_check_passes_the_producing_input_and_refuses_another() -> None:
    gen = torch.Generator().manual_seed(0)
    w = _dsa_weights(gen)
    x = torch.randn(32, HIDDEN, generator=gen).to(torch.bfloat16)
    keys = layer_keys(x, w, SMALL)
    stored = torch.cat([keys["latent"], keys["kpe"]], -1).to(torch.bfloat16)  # (as the trace stores them)
    index_key = keys["index_key"].to(torch.bfloat16)
    good = tc.dsa_input_check(x, stored, index_key, w, SMALL)
    assert set(good) == {"latent_pcc", "kpe_pcc", "index_key_pcc"} and min(good.values()) >= tc.DSA_INPUT_PCC
    shifted = tc.dsa_input_check(x.roll(1, 0), stored, index_key, w, SMALL)
    assert max(shifted.values()) < tc.DSA_INPUT_PCC


def test_moe_input_check_passes_the_routed_input_and_refuses_another() -> None:
    gen = torch.Generator().manual_seed(1)
    gate = torch.randn(32, HIDDEN, generator=gen, dtype=torch.float64)
    bias = 0.01 * torch.randn(32, generator=gen, dtype=torch.float64)
    x = torch.randn(64, HIDDEN, generator=gen).to(torch.bfloat16)
    ids = route64(x.double(), gate, bias, 4)[0].int()
    assert tc.moe_input_check(x, ids, gate, bias) == {"router_recall": 1.0, "router_set_equal": 1.0}
    assert tc.moe_input_check(x.roll(1, 0), ids, gate, bias)["router_recall"] < tc.MOE_INPUT_RECALL


@pytest.mark.parametrize("value", [0.5, math.nan])
def test_checked_fails_below_its_bar_and_on_nan(value: float, expect_error) -> None:
    tc.checked("case", 0, 8, {"a": 1.0}, {"a": 1.0})
    with expect_error(ValueError, "fails its check"):
        tc.checked("case", 0, 8, {"a": value}, {"a": 0.9})


def test_check_rows_spread_over_the_chunk() -> None:
    assert tc.check_rows(4).tolist() == [0, 1, 2, 3]
    rows = tc.check_rows(2560)
    assert rows.numel() == tc.CHECK_ROWS and rows[0] == 0 and rows[-1] == 2559
