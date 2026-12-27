# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only checks of the gpt-oss-20b release settings (models/demos/gpt_oss/settings.py): ModelArgs turns them on for
gpt-oss-20b with real weights on a QuietBox 2 (cluster type P300_X2, 1x4 mesh) by default, on any machine with
GPT_OSS_RELEASE_DEFAULTS=1, never with =0; a set environment variable overrides one switch; nothing writes os.environ.
The cluster type is faked."""

import os
import types

import pytest

from models.demos.gpt_oss import settings

QB2_MESH = types.SimpleNamespace(shape=(1, 4))


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    for k in [*settings.RELEASE_DEFAULTS_20B, "GPT_OSS_RELEASE_DEFAULTS"]:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(settings, "_release", {})
    ckpt = tmp_path / "gpt-oss-20b"
    ckpt.mkdir()
    (ckpt / "model.safetensors.index.json").write_text("{}")
    return str(ckpt)


def _cluster(monkeypatch, name):
    """Fake ttnn.cluster.get_cluster_type() -> ClusterType.<name>."""
    import ttnn

    monkeypatch.setattr(ttnn.cluster, "get_cluster_type", lambda: getattr(ttnn.cluster.ClusterType, name))


@pytest.mark.parametrize(
    "cluster, mesh_shape, expected",
    [
        ("P300_X2", (1, 4), True),  # QuietBox 2
        ("P150_X4", (1, 4), False),  # 4 x P150: same chip count, other boards
        ("P300_X2", (2, 2), False),
        ("P300", (1, 2), False),
        ("BLACKHOLE_GALAXY", (1, 4), False),  # QuietBox 2 emulation needs GPT_OSS_RELEASE_DEFAULTS=1
        ("T3K", (1, 8), False),
    ],
)
def test_quietbox_2_by_cluster_type(monkeypatch, cluster, mesh_shape, expected):
    _cluster(monkeypatch, cluster)
    assert settings.is_quietbox_2(types.SimpleNamespace(shape=mesh_shape)) == expected
    assert not settings.is_quietbox_2(None)


@pytest.mark.parametrize("cluster", ["P300_X2", "P150_X4"])
def test_on_for_quietbox_2_only(monkeypatch, _clean, cluster):
    _cluster(monkeypatch, cluster)
    env_before = dict(os.environ)
    on = settings.configure_release_defaults(_clean, QB2_MESH)
    assert bool(on) == (cluster == "P300_X2")
    assert dict(os.environ) == env_before, "the release settings must not write os.environ"
    assert settings.setting("GPT_OSS_BOUNDARY_FIDELITY", "HiFi2") == ("HiFi3" if on else "HiFi2")
    assert settings.flag("GPT_OSS_PREFILL_GPTQ") == bool(on)


def test_environment_overrides_one_switch(monkeypatch, _clean):
    _cluster(monkeypatch, "P300_X2")
    monkeypatch.setenv("GPT_OSS_BOUNDARY_FIDELITY", "HiFi2")
    monkeypatch.setenv("GPT_OSS_DENSE_ROUNDED_DECODE", "")  # set to "": off
    on = settings.configure_release_defaults(_clean, QB2_MESH)
    assert "GPT_OSS_BOUNDARY_FIDELITY" not in on and "GPT_OSS_DENSE_ROUNDED_DECODE" not in on
    assert len(on) == len(settings.RELEASE_DEFAULTS_20B) - 2
    assert settings.setting("GPT_OSS_BOUNDARY_FIDELITY") == "HiFi2"
    assert settings.setting("GPT_OSS_DENSE_ROUNDED_DECODE") == ""
    assert settings.setting("GPT_OSS_QKV_ROPE_EXACT") == "2"


def test_forced_on_and_off(monkeypatch, _clean):
    _cluster(monkeypatch, "BLACKHOLE_GALAXY")
    monkeypatch.setenv("GPT_OSS_RELEASE_DEFAULTS", "1")
    assert settings.configure_release_defaults(_clean, QB2_MESH)
    _cluster(monkeypatch, "P300_X2")
    monkeypatch.setenv("GPT_OSS_RELEASE_DEFAULTS", "0")
    assert settings.configure_release_defaults(_clean, QB2_MESH) == []
    assert settings.setting("GPT_OSS_PREFILL_GPTQ") == ""


def test_last_model_args_wins(monkeypatch, _clean, tmp_path):
    """A later ModelArgs (gpt-oss-120b, dummy weights) turns the settings off again."""
    _cluster(monkeypatch, "P300_X2")
    assert settings.configure_release_defaults(_clean, QB2_MESH)
    assert settings.configure_release_defaults(_clean, QB2_MESH, dummy_weights=True) == []
    assert not settings.flag("GPT_OSS_PREFILL_GPTQ")
    assert settings.configure_release_defaults(_clean, QB2_MESH)
    assert settings.configure_release_defaults("openai/gpt-oss-120b", QB2_MESH) == []


def test_model_rules(monkeypatch, tmp_path):
    _cluster(monkeypatch, "P300_X2")
    monkeypatch.setenv("GPT_OSS_RELEASE_DEFAULTS", "1")
    config_only = tmp_path / "configs" / "gpt-oss-20b"
    config_only.mkdir(parents=True)  # random-weight unit-test directory
    assert settings.configure_release_defaults(str(config_only), QB2_MESH) == []
    assert settings.configure_release_defaults("openai/gpt-oss-120b", QB2_MESH) == []
    assert settings.configure_release_defaults("openai/gpt-oss-20b", QB2_MESH)


@pytest.mark.parametrize(
    "path, expected",
    [
        ("openai/gpt-oss-20b", True),
        ("someone/gpt-oss-20b", False),  # another Hub repo of the same name: a fine-tune, say
        ("someone/gpt-oss-20b-finetune", False),
        ("openai/gpt-oss-120b", False),
    ],
)
def test_model_rule_hub_ids(path, expected):
    assert settings.is_gpt_oss_20b(path) == expected


@pytest.mark.parametrize(
    "name, expected", [("gpt-oss-20b", True), ("my-gpt-oss-20b-ft", False), ("gpt-oss-120b", False)]
)
def test_model_rule_directories(tmp_path, name, expected):
    d = tmp_path / "models" / name
    d.mkdir(parents=True)
    assert settings.is_gpt_oss_20b(str(d)) == expected
    assert settings.is_gpt_oss_20b(str(d) + "/") == expected
