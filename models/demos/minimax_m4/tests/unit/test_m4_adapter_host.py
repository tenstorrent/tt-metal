# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only: the MiniMax-M4 prefill adapter (tt/runners/adapters/minimax_m4.py) and its common-runner registration.

M3's test_adapter_packed_forward / test_factory analogue. No device: the runtime class is replaced by a recorder.
  * PREFILL_MODEL=minimax_m4 resolves through the runner's registry;
  * the default config is the in-tree one (no /data paths), PREFILL_HF_MODEL / M4_CONFIG override it;
  * D2D planes per boundary; weight-cache naming;
  * build_runtime picks weights through the seam: bank (default), on-demand synthetic (M4_EXPERT_BANK=0), or the
    real checkpoint (M4_WEIGHTS=real / HF_MODEL).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from models.demos.common.prefill.adapter import get_adapter
from models.demos.minimax_m4.reference import weights_source as ws
from models.demos.minimax_m4.reference.m4ref import SyntheticM4Weights
from models.demos.minimax_m4.reference.m4ref.config import DEFAULT_CONFIG
from models.demos.minimax_m4.tt.runners.adapters import minimax_m4 as am


@pytest.fixture
def env(monkeypatch):
    for k in (
        "M4_CONFIG",
        "PREFILL_HF_MODEL",
        "M4_WEIGHTS",
        "HF_MODEL",
        "M4_EXPERT_BANK",
        "M4_SEED",
        "M4_SYNTHETIC_DISTINCT_EXPERTS",
        "M4_EXPERT_BANK_STREAM",
    ):
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def test_registered(env):
    a = get_adapter("minimax_m4")
    assert isinstance(a, am.MiniMaxM4PrefillAdapter) and a.name == "minimax_m4"


def test_default_config_in_tree(env):
    assert Path(am.DEFAULT_CONFIG) == Path(DEFAULT_CONFIG)
    repo = Path(__file__).resolve().parents[5]
    assert Path(am.DEFAULT_CONFIG).is_relative_to(repo) and Path(am.DEFAULT_CONFIG).is_file()
    assert "models/demos/minimax_m4/configs/MiniMax-M4" in am.DEFAULT_CONFIG
    d = am.model_dims()
    assert (d.EMB_SIZE, d.NUM_LAYERS, d.LOOKAHEAD, d.VOCAB_SIZE) == (7168, 68, 2, 200064)


def test_config_override(env, tmp_path):
    (tmp_path / "config.json").write_text(Path(DEFAULT_CONFIG).read_text())
    env.setenv("PREFILL_HF_MODEL", str(tmp_path))
    assert am._config_path() == str(tmp_path / "config.json")


def test_planes_and_cache_path(env, tmp_path, expect_error):
    a = am.MiniMaxM4PrefillAdapter()
    assert [a.pipeline_activation_planes(b) for b in (0, 1, 2, 20)] == [1, 2, 3, 3]
    env.setenv("PREFILL_TTNN_CACHE", str(tmp_path))
    assert a.weight_cache_path((8, 1)) == tmp_path / "minimax_m4_seed51_w2_8x1"
    with expect_error(ValueError, ""):
        a.weight_cache_path((8, 1), sp_axis=1)


def _params():
    return SimpleNamespace(
        num_layers=1,
        first_layer_idx=0,
        is_first_rank=True,
        is_last_rank=True,
        chunk_size=5120,
        max_seq_len=163840,
        num_users=1,
        mesh_shape=(8, 1),
        sp_axis=0,
        tp_axis=1,
        num_links=1,
        use_trace=False,
        forward_chunks=1,
        weight_cache_path=None,
    )


def _build(env, monkeypatch_target):
    built = {}
    import models.demos.minimax_m4.tt.runtime as rt

    monkeypatch_target.setattr(rt, "TtM4PrefillRuntime", lambda mesh, cfg, w, rc, **kw: built.update(w=w, rc=rc, kw=kw))
    a = am.MiniMaxM4PrefillAdapter()
    a.build_runtime(mesh_device=None, hf_config=a.load_hf_config(), params=_params())
    return built


def test_build_runtime_synthetic_on_demand(env):
    env.setenv("M4_EXPERT_BANK", "0")
    b = _build(env, env)
    assert isinstance(b["w"], SyntheticM4Weights) and b["w"].seed == 51
    assert b["rc"].chunk_size == 5120 and b["rc"].num_users == 1


def test_build_runtime_real_through_seam(env, tmp_path):
    import json

    from models.demos.minimax_m4.reference.m4ref import keymap_dequant as K

    config = json.loads(Path(DEFAULT_CONFIG).read_text())
    config["quantization_config"] = dict(K.QUANTIZATION_CONFIG)  # the release-format checkpoint the loader reads
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}))
    (tmp_path / "model.safetensors").write_bytes(b"")
    env.setenv("HF_MODEL", str(tmp_path))
    b = _build(env, env)
    assert isinstance(b["w"], ws.RealM4Weights)


def test_build_runtime_real_missing_checkpoint_fails(env, tmp_path, expect_error):
    env.setenv("M4_WEIGHTS", "real")
    env.setenv("HF_MODEL", str(tmp_path / "nope"))
    with expect_error(FileNotFoundError, ""):
        _build(env, env)
