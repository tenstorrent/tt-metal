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


def _args(tmp_path, routed=False, n_layers=24, tp_stream_layers=None):
    """A stand-in carrying what the two marker methods use; routed: the routed prefill experts are built (their marker
    version, "1" for True). tp_stream_layers: the routed version is the real one (ModelArgs._routed_prefill_weights_
    version) for base version `routed`, the layout following the build kind: in a fused GPTQ build these layers' routed
    experts read the decode streams (experts/prefill_routed.py decode_stream_kinds), every layer when "all"."""
    a = types.SimpleNamespace(model_name="gpt-oss-20b", n_layers=n_layers)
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
    a._dense_moe_decode_version = types.MethodType(ModelArgs._dense_moe_decode_version, a)
    a.weight_cache_path = lambda dtype: tmp_path
    a._routed_prefill_weights_version = lambda *_: ("1" if routed is True else routed) or None
    a._routed_prefill_reads_own_files = ModelArgs._routed_prefill_reads_own_files
    a._legacy_routed_ep_built = types.MethodType(ModelArgs._legacy_routed_ep_built, a)
    if tp_stream_layers is not None:
        tp = range(n_layers) if tp_stream_layers == "all" else tp_stream_layers
        a._routed_prefill_base_version = lambda: ("1" if routed is True else routed) or None
        a._routed_prefill_layout = lambda fused, dense: ModelArgs._routed_prefill_mode(
            fused, dense, os.environ.get(PREFILL_GPTQ) == "1", tp, n_layers
        )
        a._routed_prefill_weights_version = types.MethodType(ModelArgs._routed_prefill_weights_version, a)
    a._expert_prefill_weights_built = types.MethodType(ModelArgs._expert_prefill_weights_built, a)
    a._legacy_expert_prefill_weights = ModelArgs._legacy_expert_prefill_weights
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


def test_conventional_weights_kept_only_for_same_dense_settings(tmp_path, monkeypatch):
    """A conventional build for dense weights A, then a fused-only build for B: B's conventional files were never
    written, so a later non-fused build for B loads the HF weights (and A's conventional entry is not carried)."""
    monkeypatch.setenv(DENSE, "hf://o/r@revA/dense.pt")
    a = _args(tmp_path)
    a.mark_weight_cache_complete("bf8", fused_decode=False)
    monkeypatch.setenv(DENSE, "hf://o/r@revB/dense.pt")
    a.mark_weight_cache_complete("bf8", fused_decode=True)
    assert a.weight_cache_is_complete("bf8", fused_decode=True)
    assert not a.weight_cache_is_complete("bf8", fused_decode=False)
    a.mark_weight_cache_complete("bf8", fused_decode=False)  # B's conventional build writes them
    a.mark_weight_cache_complete("bf8", fused_decode=True)
    assert a.weight_cache_is_complete("bf8", fused_decode=False)


def test_conventional_weights_kept_only_for_same_layers(tmp_path):
    """Recorded weight sets of a build of another layer count do not cover this one's layers."""
    _args(tmp_path, n_layers=12).mark_weight_cache_complete("bf8", fused_decode=False)
    a = _args(tmp_path)
    a.mark_weight_cache_complete("bf8", fused_decode=True)
    assert a.weight_cache_is_complete("bf8", fused_decode=True)
    assert not a.weight_cache_is_complete("bf8", fused_decode=False)


def test_routed_gptq_fused_cache_lacks_per_expert_weights(tmp_path, monkeypatch):
    """A fused build with the GPTQ routed prefill experts runs every prefill on them and does not write the per-expert
    prefill weights (mlp.py routed_only_prefill). The same fused model with GPT_OSS_ROUTED_PREFILL=0 (no routed experts)
    loads those weights, so it loads the HF weights once to write them."""
    monkeypatch.setenv(PREFILL_GPTQ, "1")
    routed = _args(tmp_path, routed="1:gptq2")
    routed.mark_weight_cache_complete("bf8", fused_decode=True)  # only routed GPTQ fused builds wrote this cache
    assert routed.weight_cache_is_complete("bf8", fused_decode=True)
    plain = _args(tmp_path, routed=None)  # GPT_OSS_ROUTED_PREFILL=0
    assert not plain.weight_cache_is_complete("bf8", fused_decode=True)
    plain.mark_weight_cache_complete("bf8", fused_decode=True)  # that fused build loaded the HF weights
    assert plain.weight_cache_is_complete("bf8", fused_decode=True)
    routed.mark_weight_cache_complete("bf8", fused_decode=True)  # a later routed GPTQ build keeps them recorded
    assert plain.weight_cache_is_complete("bf8", fused_decode=True)


def test_per_expert_weights_of_a_conventional_build_count(tmp_path, monkeypatch):
    """A conventional build writes the per-expert prefill weights: a routed GPTQ fused build afterwards keeps them."""
    monkeypatch.setenv(PREFILL_GPTQ, "1")
    _args(tmp_path).mark_weight_cache_complete("bf8", fused_decode=False)
    _args(tmp_path, routed="1:gptq2").mark_weight_cache_complete("bf8", fused_decode=True)
    assert _args(tmp_path).weight_cache_is_complete("bf8", fused_decode=True)
    assert _args(tmp_path).weight_cache_is_complete("bf8", fused_decode=False)


def test_marker_before_per_expert_entry(tmp_path, monkeypatch):
    """A marker without the per-expert entry: assumed written unless it records GPTQ routed prefill experts."""
    a = _args(tmp_path)
    a.mark_weight_cache_complete("bf8", fused_decode=False)
    a.mark_weight_cache_complete("bf8", fused_decode=True)
    marker = tmp_path / a.WEIGHT_CACHE_MARKER
    meta = json.loads(marker.read_text())
    del meta["expert_prefill_weights"]
    marker.write_text(json.dumps(meta))
    assert a.weight_cache_is_complete("bf8", fused_decode=True)
    meta["routed_prefill_weights"] = "1:gptq2"
    marker.write_text(json.dumps(meta))
    assert not a.weight_cache_is_complete("bf8", fused_decode=True)
    # the routed GPTQ fused model itself does not read them
    monkeypatch.setenv(PREFILL_GPTQ, "1")
    meta["routed_prefill_settings"] = {PREFILL_GPTQ: "1"}
    marker.write_text(json.dumps(meta))
    assert _args(tmp_path, routed="1:gptq2").weight_cache_is_complete("bf8", fused_decode=True)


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
    a._routed_prefill_weights_version = lambda *_: "1:gptq" if os.environ.get(PREFILL_GPTQ) else "1"
    _release(monkeypatch, True)
    a.mark_weight_cache_complete("bf8", fused_decode=True)
    _release(monkeypatch, False)
    assert not a.weight_cache_is_complete("bf8", fused_decode=True)  # its files were never written: load once
    a.mark_weight_cache_complete("bf8", fused_decode=True)
    for on in (True, False, True):
        _release(monkeypatch, on)
        assert a.weight_cache_is_complete("bf8", fused_decode=True)
        # fused builds alone do not write the conventional weights a non-fused build loads
        assert not a.weight_cache_is_complete("bf8", fused_decode=False)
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


def test_routed_layouts_are_recorded_separately(tmp_path, monkeypatch):
    """The routed prefill experts of a fused GPTQ (batch-1) build read the decode streams (TP mode) and write no EP
    expert files; a batch-2 build with them on needs those files. Batch 1 with routing, then batch 2 without (it loads
    the HF weights: the fused build wrote no conventional weights), then batch 2 with routing: the last build must load
    the HF weights once too, else RoutedWeightsUnavailable (no EP files, no HF weights)."""
    monkeypatch.setenv(PREFILL_GPTQ, "1")
    monkeypatch.setenv(ROUND_DIR, "hf://o/r@rev1/experts")
    routed = _args(tmp_path, routed="1:gptq2", tp_stream_layers="all")
    assert routed._routed_prefill_weights_version(True, False) == "1:gptq2:tp"
    assert routed._routed_prefill_weights_version(False, False) == "1:gptq2:ep"
    routed.mark_weight_cache_complete("bf8", fused_decode=True)  # batch 1, routed (TP mode)
    assert routed.weight_cache_is_complete("bf8", fused_decode=True)
    plain = _args(tmp_path, routed=None)  # GPT_OSS_ROUTED_PREFILL=0
    assert not plain.weight_cache_is_complete("bf8")
    plain.mark_weight_cache_complete("bf8")  # batch 2, no routed experts
    assert plain.weight_cache_is_complete("bf8")
    assert not routed.weight_cache_is_complete("bf8")  # batch 2, routed (EP mode): its files were never written
    routed.mark_weight_cache_complete("bf8")  # that build loaded the HF weights and wrote them
    assert routed.weight_cache_is_complete("bf8")
    assert routed.weight_cache_is_complete("bf8", fused_decode=True)  # both layouts stay recorded
    assert plain.weight_cache_is_complete("bf8")


def test_routed_layouts_without_own_files(tmp_path, monkeypatch):
    """The TP modes (fused decode streams, batched dense MoE weights) read no routed files of their own, so they need
    no routed record; a dense build's record does not vouch for the EP files either. A fused build with layers whose
    streams carry no rounded part holds EP weights for those layers only."""
    monkeypatch.setenv(PREFILL_GPTQ, "1")
    plain = _args(tmp_path, routed=None)
    plain.mark_weight_cache_complete("bf8", dense_moe=True)
    plain.mark_weight_cache_complete("bf8", fused_decode=False)
    plain.mark_weight_cache_complete("bf8", fused_decode=True)
    routed = _args(tmp_path, routed="1:gptq2", tp_stream_layers="all")
    assert routed.weight_cache_is_complete("bf8", dense_moe=True)
    assert routed.weight_cache_is_complete("bf8", fused_decode=True)
    routed.mark_weight_cache_complete("bf8", dense_moe=True)
    assert routed._routed_prefill_weights_version(False, True) == "1:gptq2:dense"
    assert not routed.weight_cache_is_complete("bf8")
    mixed = _args(tmp_path, routed="1:gptq2", tp_stream_layers=[0, 1, 3])
    assert mixed._routed_prefill_weights_version(True, False) == "1:gptq2:tp+ep=2," + ",".join(
        str(i) for i in range(4, 24)
    )
    assert not mixed.weight_cache_is_complete("bf8", fused_decode=True)
    mixed.mark_weight_cache_complete("bf8", fused_decode=True)
    assert mixed.weight_cache_is_complete("bf8", fused_decode=True)
    assert not routed.weight_cache_is_complete("bf8")  # the mixed build wrote EP files for some layers only
    # Without GPT_OSS_PREFILL_GPTQ every fused layer holds EP weights, and so does the batched dense-decode model
    # (routed_tp_dense_supported needs GPTQ): its build writes EP files, so a dense build without them is incomplete.
    monkeypatch.delenv(PREFILL_GPTQ)
    assert _args(tmp_path, routed="1", tp_stream_layers="all")._routed_prefill_weights_version(True, False) == "1:ep"
    (tmp_path / "no_gptq").mkdir()
    _args(tmp_path / "no_gptq", routed=None).mark_weight_cache_complete("bf8", dense_moe=True)  # routed prefill off
    no_gptq = _args(tmp_path / "no_gptq", routed="1", tp_stream_layers="all")
    assert no_gptq._routed_prefill_weights_version(False, True) == "1:ep"
    assert not no_gptq.weight_cache_is_complete("bf8", dense_moe=True)


def test_routed_marker_without_layout(tmp_path, monkeypatch):
    """A marker whose routed version has no layout (an older build) does not vouch for this build's routed files: it
    may have been a TP-mode build. The next routed build loads the HF weights once."""
    monkeypatch.setenv(PREFILL_GPTQ, "1")
    _args(tmp_path, routed="1:gptq2").mark_weight_cache_complete("bf8")
    routed = _args(tmp_path, routed="1:gptq2", tp_stream_layers="all")
    assert not routed.weight_cache_is_complete("bf8")
    routed.mark_weight_cache_complete("bf8")
    assert routed.weight_cache_is_complete("bf8")


def test_routed_checkpoint_marker_without_layout_is_ep(tmp_path):
    """Before the layout was recorded only EP builds wrote routed files of the checkpoint values (the TP modes need the
    GPTQ experts), so such a marker (version "1") still covers an all-EP build: existing caches, read-only CI ones
    (gpt-oss-120b) included, are not reloaded."""
    old = _args(tmp_path, routed="1")
    old.mark_weight_cache_complete("bf8")  # routed_prefill_weights "1", no layout
    ep = _args(tmp_path, routed="1", tp_stream_layers=[])
    assert ep._routed_prefill_weights_version() == "1:ep"
    assert ep.weight_cache_is_complete("bf8")


@pytest.mark.parametrize("revision", ["main", "v1.0", "110a7d8d"])
def test_hub_location_needs_commit_hash(revision, expect_error):
    # the caches are named by the location as given: a branch, tag or short hash could move under the same name
    from models.demos.gpt_oss.tt import weight_source

    with expect_error(ValueError, "full commit hash"):
        weight_source.resolve(f"hf://o/r@{revision}/experts")
    sha = "110a7d8d43e2a0ec9ac12bea3f6b681e2c2d0961"
    assert weight_source._parse(f"hf://o/r@{sha}/experts") == ("o/r", sha, "experts")
