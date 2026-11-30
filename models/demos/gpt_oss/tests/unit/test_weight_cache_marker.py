# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only checks of the weight-cache marker (ModelArgs.weight_cache_is_complete / mark_weight_cache_complete): the
settings that choose the rounded weights are recorded per build kind, so a change of them (another pinned revision,
say) makes the next build load the HF weights, while builds that read none of those weights are not affected. The
GPTQ dense weights are read by every build (prefill and decode)."""

import json
import types

import pytest

from models.demos.gpt_oss.tt.model_config import ModelArgs

ROUND_DIR = "GPT_OSS_DECODE_SPLIT_ROUND_DIR"
DENSE = "GPT_OSS_DENSE_ROUNDED_DECODE"
PREFILL_GPTQ = "GPT_OSS_PREFILL_GPTQ"


def _args(tmp_path, routed=False):
    """A stand-in carrying what the two marker methods use; routed: the routed prefill experts are built."""
    a = types.SimpleNamespace(model_name="gpt-oss-20b", n_layers=24)
    for name in (
        "WEIGHT_CACHE_MARKER",
        "WEIGHT_CACHE_FORMAT_VERSION",
        "FUSED_DECODE_WEIGHTS_VERSION",
        "DENSE_MOE_DECODE_WEIGHTS_VERSION",
        "DENSE_SETTING_VARS",
        "FUSED_DECODE_SETTING_VARS",
        "ROUTED_PREFILL_SETTING_VARS",
    ):
        setattr(a, name, getattr(ModelArgs, name))
    a._settings = ModelArgs._settings
    a._routed_decode_bf8_layers = ModelArgs._routed_decode_bf8_layers
    # Every layer's dense MoE weight files are checked in test_weight_cache_dense_moe.py; here they count as present.
    a._dense_moe_weights_cached = lambda cache_path: True
    a._dense_moe_decode_version = types.MethodType(ModelArgs._dense_moe_decode_version, a)
    a.weight_cache_path = lambda dtype: tmp_path
    a._routed_prefill_weights_version = lambda: "1" if routed else None
    a.weight_cache_is_complete = types.MethodType(ModelArgs.weight_cache_is_complete, a)
    a.mark_weight_cache_complete = types.MethodType(ModelArgs.mark_weight_cache_complete, a)
    (tmp_path / "w.tensorbin").write_bytes(b"")  # the marker also needs a tensor file next to it
    return a


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in (
        set(ModelArgs.DENSE_SETTING_VARS)
        | set(ModelArgs.FUSED_DECODE_SETTING_VARS)
        | set(ModelArgs.ROUTED_PREFILL_SETTING_VARS)
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.delenv("GPT_OSS_FORCE_MODEL_LOAD", raising=False)


def test_fused_settings_change_invalidates(tmp_path, monkeypatch):
    monkeypatch.setenv(ROUND_DIR, "hf://o/r@rev1/experts")
    a = _args(tmp_path)
    a.mark_weight_cache_complete("bf8", fused_decode=False)  # the conventional weights (see below)
    a.mark_weight_cache_complete("bf8", fused_decode=True)
    assert a.weight_cache_is_complete("bf8", fused_decode=True)
    monkeypatch.setenv(ROUND_DIR, "hf://o/r@rev2/experts")
    assert not a.weight_cache_is_complete("bf8", fused_decode=True)
    # A build without the fused decode (or the routed prefill experts) reads none of these weights: still complete.
    assert a.weight_cache_is_complete("bf8", fused_decode=False)


def test_dense_settings_checked_for_every_build(tmp_path, monkeypatch):
    """Prefill and decode both read the GPTQ dense weights, so a change of them invalidates every build."""
    monkeypatch.setenv(DENSE, "hf://o/r@rev1/dense.pt")
    a = _args(tmp_path)
    a.mark_weight_cache_complete("bf8", fused_decode=False, dense_moe=True)
    assert a.weight_cache_is_complete("bf8", dense_moe=True)
    monkeypatch.setenv(DENSE, "hf://o/r@rev2/dense.pt")
    assert not a.weight_cache_is_complete("bf8", dense_moe=True)
    monkeypatch.delenv(DENSE)
    assert not a.weight_cache_is_complete("bf8", dense_moe=True)


def test_non_fused_build_keeps_fused_settings(tmp_path, monkeypatch):
    monkeypatch.setenv(ROUND_DIR, "hf://o/r@rev1/experts")
    a = _args(tmp_path)
    a.mark_weight_cache_complete("bf8", fused_decode=True)
    a.mark_weight_cache_complete("bf8", fused_decode=False, dense_moe=True)  # e.g. a batch-32 build afterwards
    assert a.weight_cache_is_complete("bf8", fused_decode=True)
    assert a.weight_cache_is_complete("bf8", dense_moe=True)


def test_routed_settings_checked_only_where_routed(tmp_path, monkeypatch):
    monkeypatch.setenv(PREFILL_GPTQ, "1")
    monkeypatch.setenv(ROUND_DIR, "hf://o/r@rev1/experts")
    routed = _args(tmp_path, routed=True)
    routed.mark_weight_cache_complete("bf8")
    assert routed.weight_cache_is_complete("bf8")
    monkeypatch.setenv(ROUND_DIR, "hf://o/r@rev2/experts")
    assert not routed.weight_cache_is_complete("bf8")
    assert _args(tmp_path, routed=False).weight_cache_is_complete("bf8")


def test_old_marker_without_settings(tmp_path, monkeypatch):
    """A marker written before the settings were recorded: complete unless a setting is now set for that build."""
    a = _args(tmp_path)
    a.mark_weight_cache_complete("bf8", fused_decode=True)
    assert a.weight_cache_is_complete("bf8", fused_decode=True)
    monkeypatch.setenv(DENSE, "hf://o/r@rev1/dense.pt")
    assert not a.weight_cache_is_complete("bf8", fused_decode=True)


def test_fused_only_cache_lacks_conventional_weights(tmp_path):
    """A fused (batch-1) build reads QKV, o_proj, the router and the LM head from its decode streams and does not write
    their conventional files: a cache only fused builds wrote is incomplete for every other build until one of them
    loads the HF weights (and writes them)."""
    a = _args(tmp_path)
    a.mark_weight_cache_complete("bf8", fused_decode=True)
    assert a.weight_cache_is_complete("bf8", fused_decode=True)
    assert not a.weight_cache_is_complete("bf8", fused_decode=False)
    assert not a.weight_cache_is_complete("bf8", dense_moe=True)
    a.mark_weight_cache_complete("bf8", fused_decode=False)  # e.g. a batch-32 build that loaded the HF weights
    assert a.weight_cache_is_complete("bf8", fused_decode=False)
    a.mark_weight_cache_complete("bf8", fused_decode=True)  # a later fused build keeps them recorded
    assert a.weight_cache_is_complete("bf8", fused_decode=False)


def test_marker_before_conventional_entry(tmp_path):
    """A marker written before the conventional-weights entry: every build then wrote those weights."""
    a = _args(tmp_path)
    a.mark_weight_cache_complete("bf8", fused_decode=True)
    marker = tmp_path / a.WEIGHT_CACHE_MARKER
    meta = json.loads(marker.read_text())
    del meta["conventional_weights"]
    marker.write_text(json.dumps(meta))
    assert a.weight_cache_is_complete("bf8", fused_decode=False)
    a.mark_weight_cache_complete("bf8", fused_decode=True)  # rewritten by a fused build: still recorded
    assert a.weight_cache_is_complete("bf8", fused_decode=False)
