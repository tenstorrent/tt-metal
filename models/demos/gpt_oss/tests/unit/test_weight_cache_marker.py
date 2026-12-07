# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only checks of the weight-cache marker (ModelArgs.weight_cache_is_complete / mark_weight_cache_complete): the
settings that choose the rounded weights are recorded per build kind, so a change of them (another pinned revision,
say) makes the next build load the HF weights, while builds that read none of those weights are not affected. The
GPTQ dense weights are read by every build (prefill and decode)."""

import json
import os
import pathlib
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
    a._built_with = ModelArgs._built_with
    a._routed_decode_bf8_layers = ModelArgs._routed_decode_bf8_layers
    # Every layer's dense MoE weight files are checked in test_weight_cache_dense_moe.py; here they count as present.
    a._dense_moe_weights_cached = lambda cache_path: True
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


def _release(monkeypatch, on):
    """The weight settings of a gpt-oss-20b release build (models/demos/gpt_oss/settings.py) or a
    GPT_OSS_RELEASE_DEFAULTS=0 one (none set)."""
    for k, v in ((DENSE, "hf://o/r@rev1/dense.pt"), (ROUND_DIR, "hf://o/r@rev1/experts"), (PREFILL_GPTQ, "1")):
        if on:
            monkeypatch.setenv(k, v)
        else:
            monkeypatch.delenv(k, raising=False)


def test_release_and_legacy_builds_share_a_cache(tmp_path, monkeypatch):
    """CI (models_e2e_tests.yaml, QuietBox 2) runs the release text demo, then DFlash with GPT_OSS_RELEASE_DEFAULTS=0, on
    one cache: their settings name different files, so once each has been built neither loads the HF weights again."""
    a = _args(tmp_path, routed=True)
    a._routed_prefill_weights_version = lambda: "1:gptq" if os.environ.get(PREFILL_GPTQ) else "1"
    _release(monkeypatch, True)
    a.mark_weight_cache_complete("bf8", fused_decode=True)
    _release(monkeypatch, False)
    assert not a.weight_cache_is_complete("bf8", fused_decode=True)  # its files were never written: load once
    a.mark_weight_cache_complete("bf8", fused_decode=True)
    for on in (True, False, True):
        _release(monkeypatch, on)
        assert a.weight_cache_is_complete("bf8", fused_decode=True)
        assert a.weight_cache_is_complete("bf8", fused_decode=False)
    # A combination no build wrote still loads.
    monkeypatch.setenv(ROUND_DIR, "hf://o/r@rev2/experts")
    assert not a.weight_cache_is_complete("bf8", fused_decode=True)
    # A non-fused build's record does not vouch for the fused streams of its settings.
    monkeypatch.setenv(DENSE, "hf://o/r@rev2/dense.pt")
    a.mark_weight_cache_complete("bf8", fused_decode=False)
    assert a.weight_cache_is_complete("bf8", fused_decode=False)
    assert not a.weight_cache_is_complete("bf8", fused_decode=True)


def test_records_of_another_layer_count_are_dropped(tmp_path, monkeypatch):
    monkeypatch.setenv(DENSE, "hf://o/r@rev1/dense.pt")
    a = _args(tmp_path)
    a.n_layers = 1  # a partial build: its files cover one layer
    a.mark_weight_cache_complete("bf8")
    monkeypatch.delenv(DENSE)
    a.n_layers = 24
    a.mark_weight_cache_complete("bf8")
    monkeypatch.setenv(DENSE, "hf://o/r@rev1/dense.pt")
    assert not a.weight_cache_is_complete("bf8")


def test_read_only_and_old_markers(tmp_path, monkeypatch):
    """A marker without complete_settings (an older build) is read from its top-level entries; a marker that cannot be
    written (a read-only cache) is left as it is and still read."""
    marker = tmp_path / ModelArgs.WEIGHT_CACHE_MARKER
    a = _args(tmp_path)
    old = {"format_version": ModelArgs.WEIGHT_CACHE_FORMAT_VERSION, "model_name": "gpt-oss-20b", "n_layers": 24}
    marker.write_text(json.dumps(dict(old, dense_settings={DENSE: "hf://o/r@rev1/dense.pt"})))
    monkeypatch.setenv(DENSE, "hf://o/r@rev1/dense.pt")
    assert a.weight_cache_is_complete("bf8")
    monkeypatch.delenv(DENSE)
    assert not a.weight_cache_is_complete("bf8")
    # a read-only marker: its write raises PermissionError (not chmod 0o444, which root, as in CI, writes through)
    write_text = pathlib.Path.write_text

    def read_only(path, *args, **kwargs):
        if path == marker:
            raise PermissionError(13, "Permission denied", str(path))
        return write_text(path, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "write_text", read_only)
    before = marker.read_text()
    a.mark_weight_cache_complete("bf8")  # logs a warning, writes nothing
    assert marker.read_text() == before
    assert not a.weight_cache_is_complete("bf8")


@pytest.mark.parametrize("revision", ["main", "v1.0", "110a7d8d"])
def test_hub_location_needs_commit_hash(revision, expect_error):
    # the caches are named by the location as given: a branch, tag or short hash could move under the same name
    from models.demos.gpt_oss.tt import weight_source

    with expect_error(ValueError, "full commit hash"):
        weight_source.resolve(f"hf://o/r@{revision}/experts")
    sha = "110a7d8d43e2a0ec9ac12bea3f6b681e2c2d0961"
    assert weight_source._parse(f"hf://o/r@{sha}/experts") == ("o/r", sha, "experts")
