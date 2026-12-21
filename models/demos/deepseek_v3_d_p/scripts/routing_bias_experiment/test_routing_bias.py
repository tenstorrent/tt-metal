# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Router-bias routing control, CPU only: the key claims of README.md as assertions.

    PYTHONPATH=<tt-metal root> pytest -q test_routing_bias.py
"""

from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import routing_bias as rb  # noqa: E402

MODEL_KEYS = list(rb.MODELS)
STAGES = {"8x4": ((8, 4), 5120), "4x4": ((4, 4), 2560)}


@pytest.fixture(scope="module", params=MODEL_KEYS)
def model(request):
    return rb.MODELS[request.param]


_SCORES = {}


def scores_for(model, kind, T, seed_index=0):
    key = (model.name, model.layer, kind, T, seed_index)
    if key not in _SCORES:
        gate, _ = rb.repo_gate_weights(model, seed_index)
        x = rb.hidden_states(kind, T, model.hidden, seed=1000 + 17 * seed_index + model.layer)
        _SCORES[key] = rb.scores_fp32(x, gate["weight"])
    return _SCORES[key]


def placement(stage, model):
    mesh, chunk = STAGES[stage]
    return rb.Placement(mesh, chunk, "tray").bind(model.experts)


# ---------------------------------------------------------------------------------------------------------------------


def test_router_facts_no_grouping(model):
    """2c precondition: both routers are ungrouped (n_group = topk_group = 1), sigmoid, noaux_tc; the device MoE block
    has no grouped top-k at all, so the grouped-top-k trap cannot occur."""
    assert model.n_group == 1 and model.topk_group == 1 and model.score_func == "sigmoid"
    assert model.top_k <= 16  # DISPATCH_FABRIC2D_MAX_TOPK (init_helpers.py:125)


def test_copies_match_repo():
    cc = rb.crosscheck_init_helpers()
    if not cc.get("imported"):
        pytest.skip(f"init_helpers did not import under a stub ttnn: {cc.get('error')}")
    bad = {k: v for k, v in cc.items() if isinstance(v, bool) and k != "imported" and not v}
    assert not bad, bad
    assert "block_order_perm_error" not in cc, cc.get("block_order_perm_error")


@pytest.mark.parametrize("kind", ["normal", "rmsnorm"])
def test_reference_gate_identical(model, kind):
    """6: our ref selection == the repo's own gate (MoEGate / KimiMoEGate) exactly, zero, repo and hot biases; the
    device-key emulation agrees on >= 97% of tokens (it drops the score's low 8 / 10 mantissa bits for the expert id,
    so near-ties can flip) and exactly on the hot case."""
    pl = placement("8x4", model)
    gate, _ = rb.repo_gate_weights(model, 0)
    x = rb.hidden_states(kind, 128, model.hidden, seed=4242)
    s = rb.scores_fp32(x, gate["weight"])
    hot = pl.chip_experts(7)
    bstar = rb.min_bias_for_containment(s, hot, model.top_k)
    for name, bias in (
        ("zero", torch.zeros(model.experts)),
        ("repo", gate["e_score_correction_bias"].float()),
        ("hot", torch.zeros(model.experts).index_fill_(0, hot, 2 * bstar)),
    ):
        ridx, rw = rb.reference_gate_select(model, x, gate, bias)
        mine = rb.select(s, bias, model.top_k, "ref")
        dev = rb.select(s, bias, model.top_k, "device", block_id=pl.block_id)
        assert torch.equal(ridx.sort(-1)[0], mine.sort(-1)[0]), name
        same = float((ridx.sort(-1)[0] == dev.sort(-1)[0]).all(-1).float().mean())
        assert same >= 0.97, (name, same)
        assert rb.containment(dev, hot, model.experts)["leaked_tokens"] == 0 or name != "hot"
        rs, ro = ridx.sort(-1)
        ms, mo = mine.sort(-1)
        torch.testing.assert_close(rw.gather(1, ro), rb.combine_weights(s, mine, model.route_scale).gather(1, mo))


@pytest.mark.parametrize("stage", ["8x4", "4x4"])
@pytest.mark.parametrize("seed_index", range(5))
def test_avg_roughly_even(model, stage, seed_index):
    """1: zero bias, seeded random router.
    normal input: per-chip token-expert pairs within mean + 5 sigma (Poisson sigma = sqrt(mean); 5 sigma over <= 32
    chips is a < 1e-5 false-alarm bound) - "even" up to sampling noise.
    rmsnorm input (outlier channels): the random gate rows meet a few x20 channels, so some experts are structurally
    preferred (chi-square rejects uniform); bound max/mean per chip <= 1.5 and per UBB <= 1.15 (measured <= ~1.48 /
    ~1.07 over 5 seeds). No expert above capacity in either."""
    pl = placement(stage, model)
    for kind in ("normal", "rmsnorm"):
        s = scores_for(model, kind, pl.chunk, seed_index)
        idx = rb.select(s, torch.zeros(model.experts), model.top_k, "device", block_id=pl.block_id)
        st = rb.load_stats(idx, pl, model.experts)
        mean = st["per_chip"]["mean"]
        if kind == "normal":
            assert st["per_chip"]["max_over_mean"] <= 1 + 5 / mean**0.5, (kind, st["per_chip"])
        else:
            assert st["per_chip"]["max_over_mean"] <= 1.5, (kind, st["per_chip"])
            assert st["per_ubb"]["max_over_mean"] <= 1.15, (kind, st["per_ubb"])
        assert st["per_expert_max_le_capacity"], st


@pytest.mark.parametrize("stage,d", [("8x4", 0), ("8x4", 7), ("8x4", 31), ("4x4", 0), ("4x4", 7), ("4x4", 15)])
def test_hot_chip(model, stage, d):
    """2a/2e/4: the exact minimum B is tight (just below it a token leaks), 2x it holds 100% in fp32 (ref), the device
    key (fp32 + id bits) and bf16; B = 1 holds by construction (sigmoid < 1); per-expert load <= capacity."""
    pl = placement(stage, model)
    hot = pl.chip_experts(d)
    assert hot.numel() == pl.epc >= model.top_k
    for kind in ("normal", "rmsnorm"):
        for T in sorted({pl.chunk, 1024, 128}):
            s = scores_for(model, kind, T)
            bstar = rb.min_bias_for_containment(s, hot, model.top_k)
            assert 0 < bstar < 1
            below = torch.zeros(model.experts).index_fill_(0, hot, bstar * (1 - 1e-3) - 1e-7)
            assert rb.containment(rb.select(s, below, model.top_k, "ref"), hot, model.experts)["leaked_tokens"] >= 1
            for B in (2 * bstar, 1.0):
                bias = torch.zeros(model.experts).index_fill_(0, hot, B)
                for mode in ("ref", "device", "bf16"):
                    idx = rb.select(s, bias, model.top_k, mode, block_id=pl.block_id)
                    c = rb.containment(idx, hot, model.experts)
                    assert c["tokens_all_hot_pct"] == 100.0, (kind, T, B, mode, c)
                    if T == pl.chunk and mode == "device":
                        st = rb.load_stats(idx, pl, model.experts)
                        assert st["per_expert_max"] <= pl.capacity
                        assert st["max_rows_on_a_chip"] == T * model.top_k  # every pick lands on chip d


def test_tray_layout_matches_measured_map():
    """The "tray" UBB layout is the map measured on 4 galaxies (README.md, UBB map): each tray is a 4-row x 2-column
    block. GLM-5.3 on 8x4 (epc 8): UBB 0 holds experts 0-31 and 64-95; K3.1 on 4x4 (epc 56): UBB 1 holds 448-895."""
    glm = rb.Placement((8, 4), 5120, "tray").bind(256)
    assert glm.ubbs == 4
    assert glm.ubb_experts(0).tolist() == list(range(0, 32)) + list(range(64, 96))
    assert glm.ubb_experts(3).tolist() == list(range(160, 192)) + list(range(224, 256))
    k31 = rb.Placement((4, 4), 2560, "tray").bind(896)
    assert k31.ubbs == 2 and k31.ubb_experts(1).tolist() == list(range(448, 896))


@pytest.mark.parametrize("stage,u", [("8x4", 0), ("8x4", 3), ("4x4", 0), ("4x4", 1)])
def test_hot_ubb(model, stage, u):
    """3: a bias on one UBB's experts (UBB = a 4-row x 2-column mesh block, measured; 8 chips on both stages) keeps
    every pick inside it at 2x the exact minimum, in every mode."""
    pl = placement(stage, model)
    hot = pl.ubb_experts(u)
    for kind in ("normal", "rmsnorm"):
        s = scores_for(model, kind, pl.chunk)
        bstar = rb.min_bias_for_containment(s, hot, model.top_k)
        bias = torch.zeros(model.experts).index_fill_(0, hot, 2 * bstar)
        for mode in ("ref", "device", "bf16"):
            c = rb.containment(rb.select(s, bias, model.top_k, mode, block_id=pl.block_id), hot, model.experts)
            assert c["tokens_all_hot_pct"] == 100.0, (kind, mode, c)


def test_weights_exclude_bias(model):
    """2d: the combine weights are the picks' UNBIASED scores normalized, x route_scale: they sum to route_scale and
    equal what the repo's gate returns (test_reference_gate_identical); a bias inside them would flatten them."""
    pl = placement("8x4", model)
    s = scores_for(model, "normal", 5120)
    hot = pl.chip_experts(0)
    bias = torch.zeros(model.experts).index_fill_(0, hot, 1.0)
    idx = rb.select(s, bias, model.top_k, "device", block_id=pl.block_id)
    w = rb.combine_weights(s, idx, model.route_scale)
    torch.testing.assert_close(w.sum(-1), torch.full((w.shape[0],), model.route_scale))
    flat = rb.combine_weights(s + bias, idx, model.route_scale)
    assert float(w.std()) > 1.5 * float(flat.std())


def test_bias_has_no_per_token_control(model):
    """5: with a bias on two chips, which chip a token uses is decided by its raw scores alone (picks == the token's
    top-k among the hot experts by raw score); the bias is one [E] vector added to every token."""
    pl = placement("8x4", model)
    s = scores_for(model, "normal", 1024)
    hot = torch.cat([pl.chip_experts(0), pl.chip_experts(31)])
    bias = torch.zeros(model.experts).index_fill_(0, hot, 1.0)
    idx = rb.select(s, bias, model.top_k, "ref")
    assert rb.in_hot_spread(idx, s, hot, model.top_k)["token_pick_matches_ideal_pct"] == 100.0
