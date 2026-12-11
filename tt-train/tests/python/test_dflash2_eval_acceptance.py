# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""DFlash 2 held-out acceptance: ``recipe.acceptance_summary`` and ``recipe.bootstrap_tau`` (CPU only; ``recipe`` is
loaded by path so the test needs neither ttnn nor a device)."""

import importlib.util
import os

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "dflash2_recipe",
    os.path.join(os.path.dirname(__file__), "..", "..", "sources", "ttml", "ttml", "models", "dflash2", "recipe.py"),
)
recipe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(recipe)


def test_summary_matches_pooled_mean():
    acc = [np.array([0, 2, 3]), np.array([1]), np.array([0, 0, 5, 1])]
    s = recipe.acceptance_summary([10, 11, 12], acc, block_size=8)
    allc = np.concatenate(acc)
    assert s["tau"] == pytest.approx(1 + allc.mean())  # same number the trainer logged before (anchor-pooled)
    assert s["per_seq"] == {
        "10": {"anchors": 3, "matches": 5},
        "11": {"anchors": 1, "matches": 1},
        "12": {"anchors": 4, "matches": 6},
    }
    assert len(s["reach"]) == 7
    assert s["reach"][0] == pytest.approx((allc >= 1).mean())
    assert s["reach"][4] == pytest.approx((allc >= 5).mean())
    assert s["reach"][6] == 0.0
    # reach sums to the mean number of matches
    assert sum(s["reach"]) == pytest.approx(allc.mean())


def test_bootstrap_value_and_interval():
    rng = np.random.default_rng(1)
    acc = [rng.integers(0, 6, size=rng.integers(50, 200)) for _ in range(256)]
    s = recipe.acceptance_summary(list(range(256)), acc, block_size=8)
    b = recipe.bootstrap_tau(s["per_seq"], samples=500, seed=3)
    assert b["value"] == pytest.approx(s["tau"])
    assert b["lo"] < b["value"] < b["hi"]
    assert 0 < b["se"] < 0.1


def test_bootstrap_paired_difference():
    rng = np.random.default_rng(2)
    base = [rng.integers(0, 6, size=100) for _ in range(128)]
    better = [np.minimum(a + (rng.random(len(a)) < 0.2), 7) for a in base]  # +~0.2 matches per anchor
    sb = recipe.acceptance_summary(list(range(128)), base, 8)
    sn = recipe.acceptance_summary(list(range(128)), better, 8)
    d = recipe.bootstrap_tau(sn["per_seq"], base=sb["per_seq"], samples=500, seed=4)
    assert d["value"] == pytest.approx(sn["tau"] - sb["tau"])
    assert d["lo"] > 0  # a real gain is detected
    same = recipe.bootstrap_tau(sb["per_seq"], base=sb["per_seq"], samples=200)
    assert same["value"] == 0 and same["se"] == 0


def test_dpace_position_and_row_weights():
    # Closed-form check at B=5, alpha=0.5:
    # conf = [1.0, 0.0, 1.0, 0.0] -> smoothed = [1.0, 0.5, 1.0, 0.5]
    # prefix = [1.0, 0.5, 0.5, 0.25] -> suffix cumsum = [2.25, 1.25, 0.75, 0.25]
    w = recipe.dpace_position_weights(np.array([[1.0, 0.0, 1.0, 0.0]]), alpha=0.5)
    assert np.allclose(w, [[2.25, 1.25, 0.75, 0.25]])

    # Uncertain anchor (ce large -> conf ~ 0) concentrates weight on slot 1 vs confident anchor (ce = 0 -> conf = 1)
    ce = np.array([[0.0, 20.0, 20.0, 20.0, 20.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    mask = np.array([[0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0]], dtype=np.float32)
    rw = recipe.dpace_row_weights(ce, mask, block_size=5, alpha=0.5)
    assert rw[0, 0] == 0.0 and rw[0, 5] == 0.0  # anchor slots always 0
    assert np.allclose(rw[0, 1:5], [0.9375, 0.4375, 0.1875, 0.0625], atol=1e-6)
    assert np.allclose(rw[0, 6:10], [4.0, 3.0, 2.0, 1.0], atol=1e-6)


def test_no_weight_decay_names():
    names = [
        "DFlash2Drafter/fc/weight",
        "DFlash2Drafter/hidden_norm",
        "DFlash2Drafter/norm",
        "DFlash2Drafter/layer_0/input_layernorm",
        "DFlash2Drafter/layer_0/self_attn/q_a_proj/weight",
        "DFlash2Drafter/layer_0/self_attn/q_a_layernorm/weight",
        "DFlash2Drafter/layer_0/attention_conv/prepare_projection",
        "DFlash2Drafter/layer_0/attention_conv/prepare_base",
        "DFlash2Drafter/candidate_selector/hidden_projection/weight",
        "DFlash2Drafter/candidate_selector/predecessor_codebook",
        "DFlash2Drafter/candidate_selector/successor_codebook",
    ]
    skip = recipe.no_weight_decay_names(names)
    assert skip == {
        "DFlash2Drafter/hidden_norm",
        "DFlash2Drafter/norm",
        "DFlash2Drafter/layer_0/input_layernorm",
        "DFlash2Drafter/layer_0/self_attn/q_a_layernorm/weight",
        "DFlash2Drafter/layer_0/attention_conv/prepare_base",
        "DFlash2Drafter/candidate_selector/predecessor_codebook",
        "DFlash2Drafter/candidate_selector/successor_codebook",
    }
