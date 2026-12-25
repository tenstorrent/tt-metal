# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Exercise stored weight diagnostics with deterministic CPU records."""

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from models.demos.nemochonk_flash_422b_a24b_preview.scripts import control_report
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.compare_replays import within_tolerance


@pytest.fixture
def pair(tmp_path, monkeypatch):
    raw, stored = tmp_path / "raw", tmp_path / "stored"
    weights = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    ref = SimpleNamespace(
        ckpt=SimpleNamespace(close=lambda: None),
        cfg=dict(layer_types=["linear_attention", "deepseek_sparse_attention"], ffn_layer_types=["none", "moe"]),
        H=2,
        n_experts=2,
        top_k=1,
        embed_weight=lambda: weights,
        logits=lambda x: x,
    )
    monkeypatch.setattr(control_report, "NemoChonkReference", lambda *args, **kwargs: ref)
    monkeypatch.setattr(control_report, "prompt_tokens", lambda *args, **kwargs: ([0, 1, 0, 1], 2))
    for directory in raw, stored:
        directory.mkdir()
        (directory / "manifest.json").write_text(json.dumps(dict(inputs={}, layer_record_start=2)))
        for start in (0, 2):
            # Stored predictions disagree on one high-margin row. The
            # low-margin prediction becomes confident only after rounding.
            norm = (
                torch.tensor([[0.0, 1.0], [0.9, 1.0]]) if directory == raw else torch.tensor([[0.6, 0.0], [3.0, 1.0]])
            )
            for name, x in (("embed", weights), ("final_norm", norm), ("logits", norm[-1:])):
                save_file({name: x}, directory / f"{start}-{name}.safetensors")
        for i, fields in enumerate((["gdp_state", "conv_state"], ["key", "value", "index_key"])):
            record = {"out": weights, **{"post." + k: weights.clone() for k in fields}}
            if i:
                record["router"] = weights.clone() if directory == raw else torch.tensor([[1.0, 0.0], [1.0, 0.0]])
            save_file(record, directory / f"2-L{i}.safetensors")
    return tmp_path, raw, stored


def test_control_uses_original_margin_and_only_recorded_layers(pair):
    report = control_report.compare(*pair, layer_tail_chunks=1)
    first, last = report["chunks"]
    assert "layers" not in first
    assert [set(r["state"]) for r in last["layers"]] == [{"conv_state", "gdp_state"}, {"key", "value", "index_key"}]
    assert last["layers"][0]["out"]["passed"]
    assert last["layers"][0]["token_error"] == dict(peak_position=None, peak_share=0.0, top10_share=0.0)
    assert last["layers"][1]["routes"] == dict(matched=1, picks=2)
    for chunk in (first, last):
        assert (chunk["matched"], chunk["eligible"]) == (0, 1)
        assert not (chunk["top1_match"] or chunk["logits"]["passed"] or chunk["window"]["passed"])
    assert within_tolerance(0.99, 0.10) and not within_tolerance(0.989, 0.09) and not within_tolerance(1, 0.101)


def test_all_predictions_use_original_margins_and_global_positions(pair):
    first, last = control_report.compare(*pair, layer_tail_chunks=1, all_positions=True)["chunks"]
    for row in (first, last):
        assert row["all_positions"] == dict(
            rows=2, top1_matches=0, matched=0, eligible=1, largest_flip=dict(position=row["start"], gap=1.0)
        )


def test_streamed_predictions_cover_tail_ties_and_missing_rows(expect_error):
    shapes = []

    def project(x):
        shapes.append(len(x))
        return x

    ref = SimpleNamespace(H=3, logits=project)
    expected = torch.tensor([[2.0, 2.0, 0.0], [0.0, 2.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 5.0, 0.0]])
    actual = expected.clone()
    actual[0, 0] += 1
    actual[[2, 4]] = torch.tensor([0.0, 0.0, 1.0])
    stats = control_report.all_predictions(ref, expected, actual, 2560, batch_rows=2)
    assert shapes == [2, 2, 2, 2, 1, 1]
    assert stats == dict(rows=5, top1_matches=3, eligible=4, matched=2, largest_flip=dict(position=2564, gap=5.0))
    assert control_report.all_predictions(ref, expected, expected, 0)["largest_flip"] is None
    for size in (0, -1, True):
        with expect_error(ValueError, "positive batch"):
            control_report.all_predictions(ref, expected, actual, 0, batch_rows=size)
    with expect_error(ValueError, "matching final norm"):
        control_report.all_predictions(ref, expected, actual[:2], 0)
    ref.logits = lambda x: x[:-1]
    with expect_error(ValueError, "Incomplete vocabulary"):
        control_report.all_predictions(ref, expected, actual, 0)
    ref.logits = project
    actual[4, 0] = torch.nan
    with expect_error(ValueError, "Nonfinite logit"):
        control_report.all_predictions(ref, expected, actual, 0)


def test_control_checks_checkpoint_conversion_before_scoring(pair, monkeypatch):
    called = []
    cfg = object()
    monkeypatch.setattr(control_report, "load_config", lambda path: cfg)

    def validate(*args, **kwargs):
        called.append((args, kwargs))
        return dict(tokens=[0, 1, 0, 1], chunk_size=2), None, None

    monkeypatch.setattr(control_report, "checkpoint_replay", validate)
    row = control_report.compare(*pair, layer_tail_chunks=1, conversion="half-w1", all_positions=True)["chunks"][1]
    assert called == [((pair[1], pair[2], cfg, "half-w1"), dict(layer_tail_chunks=1))]
    assert row["all_positions"]["largest_flip"] == dict(position=2, gap=1.0)


def test_token_error_pools_streams_and_keeps_absolute_position(expect_error):
    expected = torch.zeros(12 * 3, 2)
    actual = torch.ones_like(expected)
    actual[3 * 4 : 3 * 5] = 2
    actual[3 * 8 + 1, 0] = 4
    # 11 ordinary tokens plus the token at index four and extra error
    # in a single channel on another token. The largest element alone
    # does not determine the largest full-token error.
    result = control_report._token_error(actual, expected, 2560, 12)
    assert result["peak_position"] == 2564
    assert result["peak_share"] == pytest.approx(24 / 105)
    assert result["top10_share"] == pytest.approx(93 / 105)
    assert control_report._token_error(actual[:3], expected[:3], 5120, 1)["top10_share"] == 1
    with expect_error(ValueError, "aligned replay streams"):
        control_report._token_error(actual, expected, 0, 7)
    actual[0, 0] = torch.inf
    with expect_error(ValueError, "Invalid hidden error"):
        control_report._token_error(actual, expected, 0, 12)


@pytest.mark.parametrize("bad", ["state", "routes", "head", "nonfinite"])
def test_reject_inconsistent_control(pair, bad, expect_error):
    _, _, stored = pair
    if bad == "state":
        save_file({"out": torch.ones(2)}, stored / "2-L0.safetensors")
    elif bad == "routes":
        r = {k: torch.eye(2) for k in ("post.key", "post.value", "post.index_key", "out")}
        r["router"] = torch.ones(2, 2)
        save_file(r, stored / "2-L1.safetensors")
    elif bad == "head":
        save_file({"logits": torch.zeros(1, 2)}, stored / "0-logits.safetensors")
    else:
        save_file({"final_norm": torch.full((2, 2), float("nan"))}, stored / "0-final_norm.safetensors")
    with expect_error(
        ValueError, {"state": "state", "routes": "assignments", "head": "logits", "nonfinite": "norm"}[bad]
    ):
        control_report.compare(*pair, layer_tail_chunks=1)


def test_prediction_batches_require_each_position_once(expect_error):
    ref = SimpleNamespace(logits=lambda x: x)
    logits = torch.tensor([[0.0, 3.0], [4.0, 1.0]])
    for ids in (([1], [1]), ([0, 0],), ([-1, 0],), ([2, 0],)):
        with expect_error(ValueError, "repeated prediction"):
            control_report.score_projections(ref, logits, 0, [(torch.tensor(i), logits[: len(i)]) for i in ids])
    with expect_error(ValueError, "Missing prediction"):
        control_report.score_projections(ref, logits, 0, [(torch.tensor([1]), logits[1:])])
    reversed_rows = [(torch.tensor([i]), logits[1 - i : 2 - i]) for i in (1, 0)]
    row = control_report.score_projections(ref, logits, 2560, reversed_rows)
    assert row["largest_flip"] == dict(position=2560, gap=3.0)
