# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU-only tests of the prefill stack on tencent/Hy4 next to Hy4-preview (#68944): which checkpoint a run reads
(reference/hy4_identity.py), the config the adapter builds for each, the low-rank norm epsilon at every device site,
no MTP layer for Hy4, and the checkpoint stamp of every converted file. No device: the tests that import ttnn only
use its host side (they skip without it).

The checkpoints here are small directories written by the tests (config.json, the index, the revision file
``hf download`` leaves), with the configs built from the constants (test_hy4_vl_config.py).
"""

import json
from pathlib import Path

import pytest

from models.demos.deepseek_v3_d_p.reference import hy4_identity as hid
from models.demos.deepseek_v3_d_p.reference.hy4_config import Hy4Config, hy4_hf_config, hy4_hf_config_from_json
from models.demos.deepseek_v3_d_p.reference.hy4_vl_config import Hy4VLTextConfig, Hy4VLTP32Config
from models.demos.deepseek_v3_d_p.tests.test_hy4_vl_config import _hy4, _preview_text

PREVIEW_REV = "705d81ee51566a186d645b74c974d642ef2828fe"
HY4_REV = "d5189e504c89ca3bcf58a2d1b58e5a9f2ecdbe3d"
# The keys of the stack's config that differ between the two checkpoints; every other one is the same value.
HY4_ONLY = {"mla_low_rank_norm_eps", "index_k_norm_eps", "num_nextn_predict_layers", "model_family"}


def _checkpoint(root: Path, family: str, revision=None, names=None, total_size=None) -> Path:
    """A checkpoint directory: config.json, model.safetensors.index.json (tensor names only), the revision file."""
    root.mkdir(parents=True, exist_ok=True)
    cfg = _hy4() if family == hid.FAMILY_HY4 else _preview_text()
    (root / "config.json").write_text(json.dumps(cfg))
    if names is None:
        names = ["model.layers.0.self_attn.q_a_proj.weight"]
        names += ["vit.patch_embedding.weight", "model.dfly_layers.0.final_norm.weight"] if family == "hy4" else []
        names += ["model.mtp_layers.0.enorm.weight"] if family == "hy4_preview" else []
    index = {"metadata": {"total_size": total_size} if total_size else {}, "weight_map": {n: "x" for n in names}}
    (root / "model.safetensors.index.json").write_text(json.dumps(index))
    if revision:
        meta = root / ".cache" / "huggingface" / "download"
        meta.mkdir(parents=True, exist_ok=True)
        (meta / "config.json.metadata").write_text(f"{revision}\nabc\n0\n")
    return root


@pytest.fixture
def checkpoints(tmp_path):
    return {
        "hy4": _checkpoint(tmp_path / "Hy4", "hy4", HY4_REV, total_size=1548929595126),
        "preview": _checkpoint(tmp_path / "Hy4-Preview", "hy4_preview", PREVIEW_REV),
    }


@pytest.fixture
def no_run_env(monkeypatch):
    for name in hid.CHECKPOINT_ENVS + (hid.EPS_OVERRIDE_ENV,):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


# ---------------------------------------------------------------------------------------------------------------
# Identity, epsilon, the stack's config
# ---------------------------------------------------------------------------------------------------------------


def test_family_and_low_rank_eps_of_each_config(expect_error):
    assert hid.family_of_config(_preview_text()) == hid.FAMILY_PREVIEW
    assert hid.family_of_config(_hy4()) == hid.FAMILY_HY4
    assert hid.config_low_rank_norm_eps(_preview_text()) == 1e-6  # transformers hy_v4: HYV4RMSNorm default
    assert hid.config_low_rank_norm_eps(_hy4()) == 1e-5  # transformers hy_v4_vl: rms_norm_eps
    with expect_error(hid.CheckpointMismatch, "neither"):  # Hy4's text_config on its own is not a checkpoint config
        hid.family_of_config(_hy4()["text_config"])


def test_stack_config_of_each_checkpoint(no_run_env):
    preview = hy4_hf_config_from_json(_preview_text())
    hy4 = hy4_hf_config_from_json(_hy4())
    # the preview through the new entry point is exactly what the preview's own builder gives
    assert vars(preview) == vars(hy4_hf_config(config_dict=_preview_text()))
    assert (preview.mla_low_rank_norm_eps, preview.index_k_norm_eps) == (1e-6, 1e-6)
    assert (preview.num_nextn_predict_layers, preview.model_family) == (1, "hy4_preview")
    assert (hy4.mla_low_rank_norm_eps, hy4.index_k_norm_eps) == (1e-5, 1e-5)
    assert (hy4.num_nextn_predict_layers, hy4.model_family) == (0, "hy4")
    # every other value the stack reads is the preview's
    differ = {k for k in vars(preview) if vars(preview)[k] != vars(hy4)[k]}
    assert differ == HY4_ONLY and set(vars(hy4)) == set(vars(preview))


def test_preview_stack_config_keeps_its_values(no_run_env):
    """The values the preview's stack ran with before the Hy4 change (the device's eps 1e-6 for both norms)."""
    cfg = hy4_hf_config()
    assert cfg.mla_low_rank_norm_eps == Hy4Config.LOW_RANK_NORM_EPS == 1e-6
    assert cfg.index_k_norm_eps == Hy4Config.INDEX_K_NORM_EPS == 1e-6  # tt/mla/indexer.py's former literal
    assert cfg.rms_norm_eps == 1e-5 and cfg.num_nextn_predict_layers == 1


def test_one_checkpoint_per_config(expect_error):
    with expect_error(hid.CheckpointMismatch, "Hy4-preview constants"):
        hy4_hf_config_from_json(_hy4(), model_cfg=Hy4Config)
    with expect_error(hid.CheckpointMismatch, "Hy4 constants"):
        hy4_hf_config_from_json(_preview_text(), model_cfg=Hy4VLTextConfig)
    assert hy4_hf_config_from_json(_hy4(), model_cfg=Hy4VLTP32Config).mla_low_rank_norm_eps == 1e-5
    assert Hy4VLTP32Config.FFN_2D_TP and Hy4VLTP32Config.NUM_MTP_LAYERS == 0


def test_eps_override_is_a_control(no_run_env):
    no_run_env.setenv(hid.EPS_OVERRIDE_ENV, "1e-6")
    assert hy4_hf_config_from_json(_hy4()).mla_low_rank_norm_eps == 1e-6
    assert hid.low_rank_norm_eps() == 1e-6


def test_run_eps_follows_the_checkpoint(checkpoints, no_run_env, expect_error):
    assert hid.low_rank_norm_eps() == 1e-6  # no checkpoint named: the preview, as before
    no_run_env.setenv("HY4_HF_MODEL", str(checkpoints["hy4"]))
    assert hid.low_rank_norm_eps() == 1e-5 and hid.run_family() == hid.FAMILY_HY4
    no_run_env.setenv("PREFILL_HF_MODEL", str(checkpoints["hy4"]))
    assert hid.run_checkpoint_dir() == str(checkpoints["hy4"])
    no_run_env.setenv("PREFILL_HF_MODEL", str(checkpoints["preview"]))
    with expect_error(hid.CheckpointMismatch, "name different checkpoints"):
        hid.run_checkpoint_dir()
    no_run_env.delenv("HY4_HF_MODEL")
    assert hid.low_rank_norm_eps() == 1e-6


def test_fused_decode_eps_sites(checkpoints, no_run_env):
    """The fused decode's q_a norm (kernel define and host model), its kv_a norm, and the decode references' config."""
    import torch

    from models.experimental.hy4_preview.fused.projections import layout as PL
    from models.experimental.hy4_preview.reference.attention import AttentionConfig

    lanes = torch.full((8, 8), 1e-3)
    assert PL.norm_eps_defines() == [] and AttentionConfig().norm_eps == 1e-6  # the preview: as before
    preview_scalar = PL.norm_scalar(lanes)
    assert torch.equal(preview_scalar, torch.rsqrt(lanes.double().sum(dim=1) / PL.Q_LORA + 1e-6).float())
    no_run_env.setenv("HY4_HF_MODEL", str(checkpoints["preview"]))
    assert PL.norm_eps_defines() == [] and AttentionConfig().norm_eps == 1e-6
    no_run_env.setenv("HY4_HF_MODEL", str(checkpoints["hy4"]))
    assert PL.norm_eps_defines() == [("HY4_LOW_RANK_NORM_EPS", "1e-05f")]
    assert AttentionConfig().norm_eps == 1e-5 and PL.low_rank_norm_eps() == 1e-5
    assert not torch.equal(PL.norm_scalar(lanes), preview_scalar)


def test_kernel_default_eps_is_the_previews():
    """Without the define the projection kernel adds the preview's literal 1e-6f, as before."""
    import models.experimental.hy4_preview.fused.projections as proj

    src = (Path(proj.__file__).parent / "kernels" / "proj_sfpu.hpp").read_text()
    assert "#ifndef HY4_LOW_RANK_NORM_EPS\n#define HY4_LOW_RANK_NORM_EPS 1e-6f\n#endif" in src
    assert "a = a * (1.0f / NORM_N) + HY4_LOW_RANK_NORM_EPS;" in src and "+ 1e-6f;" not in src


def test_prefill_index_key_norm_eps_reads_the_config():
    import models.demos.deepseek_v3_d_p.tt.mla as mla

    src = (Path(mla.__file__).parent / "indexer.py").read_text()
    assert 'epsilon=float(getattr(self.config, "index_k_norm_eps", 1e-6)),' in src


# ---------------------------------------------------------------------------------------------------------------
# The stamp, config against weights, MTP
# ---------------------------------------------------------------------------------------------------------------


def test_checkpoint_stamp(checkpoints):
    hy4, preview = hid.checkpoint_stamp(checkpoints["hy4"]), hid.checkpoint_stamp(checkpoints["preview"])
    assert hy4 == {
        "repo_id": "tencent/Hy4",
        "revision": HY4_REV,
        "model_type": "hy_v4_vl",
        "index_total_size": 1548929595126,
        "low_rank_norm_eps": 1e-5,
    }
    assert preview["repo_id"] == "tencent/Hy4-preview" and preview["revision"] == PREVIEW_REV
    assert preview["low_rank_norm_eps"] == 1e-6 and preview["index_total_size"] is None
    assert hid.stamp_difference(hy4, dict(hy4, revision=None)) == {}  # an unknown revision is not a difference
    assert set(hid.stamp_difference(hy4, preview)) == {"repo_id", "revision", "model_type", "low_rank_norm_eps"}


def test_converted_file_check(checkpoints, expect_error):
    hy4, preview = hid.checkpoint_stamp(checkpoints["hy4"]), hid.checkpoint_stamp(checkpoints["preview"])
    hid.check_checkpoint_stamp(hy4, hy4, "f")
    hid.check_checkpoint_stamp(None, preview, "f")  # converted before the stamp: the preview's
    with expect_error(hid.CheckpointMismatch, "no checkpoint stamp"):
        hid.check_checkpoint_stamp(None, hy4, "f")
    with expect_error(hid.CheckpointMismatch, "another checkpoint"):
        hid.check_checkpoint_stamp(preview, hy4, "f")
    with expect_error(hid.CheckpointMismatch, "another checkpoint"):
        hid.check_checkpoint_stamp(hy4, preview, "f")
    with expect_error(hid.CheckpointMismatch, "revision"):
        hid.check_checkpoint_stamp(dict(hy4, revision="0" * 40), hy4, "f")


def test_config_against_weights(tmp_path, expect_error):
    assert hid.check_config_matches_weights(_checkpoint(tmp_path / "a", "hy4")) == hid.FAMILY_HY4
    assert hid.check_config_matches_weights(_checkpoint(tmp_path / "b", "hy4_preview")) == hid.FAMILY_PREVIEW
    hy4_names = ["vit.patch_embedding.weight", "model.dfly_layers.0.final_norm.weight"]
    with expect_error(hid.CheckpointMismatch, "Hy4-preview config.json over weights"):
        hid.check_config_matches_weights(
            _checkpoint(tmp_path / "c", "hy4_preview", names=hy4_names + ["model.mtp_layers.0.enorm.weight"])
        )
    with expect_error(hid.CheckpointMismatch, "without vit"):
        hid.check_config_matches_weights(_checkpoint(tmp_path / "d", "hy4", names=["model.mtp_layers.0.enorm.weight"]))
    with expect_error(hid.CheckpointMismatch, "num_nextn_predict_layers=0"):
        hid.check_config_matches_weights(
            _checkpoint(tmp_path / "e", "hy4", names=hy4_names + ["model.mtp_layers.0.enorm.weight"])
        )


def test_no_mtp_layer_for_hy4(checkpoints, no_run_env, expect_error):
    hid.require_mtp_layer(checkpoints["preview"])
    with expect_error(hid.CheckpointMismatch, "has no MTP layer"):
        hid.require_mtp_layer(checkpoints["hy4"])
    from models.demos.deepseek_v3_d_p.tt.runners.hy4_checkpoint import load_hy4_mtp_state_dict

    with expect_error(hid.CheckpointMismatch, "has no MTP layer"):
        load_hy4_mtp_state_dict(checkpoints["hy4"], None, Hy4VLTextConfig, 78)
    no_run_env.setenv("HY4_HF_MODEL", str(checkpoints["hy4"]))
    from models.experimental.hy4_preview.fused.mtp import weights as MW

    with expect_error(hid.CheckpointMismatch, "has no MTP layer"):
        MW.tensors(["enorm.weight"])
    with expect_error(hid.CheckpointMismatch, "has no MTP layer"):
        MW.prepare_experts(str(checkpoints["hy4"].parent / "out"))


# ---------------------------------------------------------------------------------------------------------------
# Converted files: the routed-expert streams (fused/moe/prepare.py) and the prefill weight cache (the adapter)
# ---------------------------------------------------------------------------------------------------------------


def _expert_manifests(out: Path, stamp, prepare):
    """Layer 0's format-1 manifest and layer 1's format-2 manifest as prepare.py writes them, with ``stamp``."""
    for layer, path, container in (
        (0, prepare.manifest_path(out, 0, "tp32"), prepare.container_stamp("tp32", dense=True)),
        (1, prepare.shared_manifest_path(out, 1, "tp8g4"), prepare.shared_stamp("tp8g4", kinds=("gate_up", "down"))),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        info = {"layer": layer, "stamp": container}
        if stamp is not None:
            info["checkpoint"] = stamp
        path.write_text(json.dumps(info))


def test_expert_streams_are_refused_for_another_checkpoint(checkpoints, no_run_env, tmp_path, expect_error):
    pytest.importorskip("ttnn")
    from models.experimental.hy4_preview.fused.moe import prepare

    hy4, preview = hid.checkpoint_stamp(checkpoints["hy4"]), hid.checkpoint_stamp(checkpoints["preview"])
    files = {"hy4": tmp_path / "hy4", "preview": tmp_path / "preview", "old": tmp_path / "old"}
    _expert_manifests(files["hy4"], hy4, prepare)
    _expert_manifests(files["preview"], preview, prepare)
    _expert_manifests(files["old"], None, prepare)  # converted before the stamp

    def check(which):
        prepare.check_stamp(files[which], 0, "tp32", dense=True)
        prepare.check_checkpoint(json.loads(prepare.shared_manifest_path(files[which], 1, "tp8g4").read_text()), which)

    no_run_env.setenv("HY4_HF_MODEL", str(checkpoints["hy4"]))
    check("hy4")
    for other in ("preview", "old"):
        with expect_error(hid.CheckpointMismatch, "checkpoint"):
            check(other)
    no_run_env.setenv("HY4_HF_MODEL", str(checkpoints["preview"]))
    check("preview")
    check("old")
    with expect_error(hid.CheckpointMismatch, "another checkpoint"):
        check("hy4")
    no_run_env.delenv("HY4_HF_MODEL")  # no checkpoint named: the preview's files as before, never Hy4's
    check("old")
    with expect_error(hid.CheckpointMismatch, "set HY4_HF_MODEL"):
        check("hy4")


def test_conversion_writes_the_stamp(checkpoints, no_run_env):
    pytest.importorskip("ttnn")
    from models.experimental.hy4_preview.fused.moe import prepare

    no_run_env.setenv("HY4_HF_MODEL", str(checkpoints["hy4"]))
    assert prepare.source_stamp() == hid.checkpoint_stamp(checkpoints["hy4"])


@pytest.fixture
def adapter():
    pytest.importorskip("ttnn")
    from models.demos.common.prefill.adapter import get_adapter

    return get_adapter("hy4_preview")


def test_adapter_reads_hy4(adapter, checkpoints, no_run_env, tmp_path):
    import ttnn
    from models.common.utility_functions import is_blackhole
    from models.demos.common.prefill.adapter import PrefillRunParams
    from models.demos.deepseek_v3_d_p.tt.hy4 import layout as hy4_layout

    no_run_env.setattr(ttnn, "get_num_devices", lambda: 32)
    no_run_env.setenv("PREFILL_TTNN_CACHE", str(tmp_path / "cache"))
    no_run_env.setenv(hy4_layout.LAYOUT_ENV, "glm_prefill_sp8_tp4")
    arch = "bh" if is_blackhole() else "wh"
    params = PrefillRunParams(
        mesh_shape=(8, 4),
        num_layers=1,
        first_layer_idx=0,
        is_first_rank=True,
        is_last_rank=True,
        max_seq_len=8192,
        chunk_size=4096,
        num_users=1,
        capacity_factor=1,
        num_links=2,
        gate_mode_name="DEVICE_FP32",
        kv_only_last_layer=False,
        weight_cache_path=None,
    )
    for which, family, mtp, eps, consts in (
        ("preview", "hy4_preview", True, 1e-6, Hy4Config),
        ("hy4", "hy4", False, 1e-5, Hy4VLTextConfig),
    ):
        no_run_env.setenv("PREFILL_HF_MODEL", str(checkpoints[which]))
        assert adapter.checkpoint_family() == family and adapter.supports_mtp is mtp
        cfg = adapter.load_hf_config()
        assert cfg.model_family == family and cfg.mla_low_rank_norm_eps == eps
        assert adapter.model_config_for(params) is consts
        path = adapter.weight_cache_path((8, 4), sp_axis=0)
        assert path == tmp_path / "cache" / f"{family}_{arch}_32dev" / "8x4"
        assert hid.read_stamp_file(path / "checkpoint.stamp.json") == hid.checkpoint_stamp(checkpoints[which])


def test_adapter_refuses_another_checkpoints_cache(adapter, checkpoints, no_run_env, tmp_path, expect_error):
    import ttnn
    from models.demos.deepseek_v3_d_p.tt.hy4 import layout as hy4_layout
    from models.demos.deepseek_v3_d_p.tt.runners.adapters import hy4_preview as A

    no_run_env.setattr(ttnn, "get_num_devices", lambda: 32)
    no_run_env.setenv(hy4_layout.LAYOUT_ENV, "glm_prefill_sp8_tp4")
    hy4, preview = hid.checkpoint_stamp(checkpoints["hy4"]), hid.checkpoint_stamp(checkpoints["preview"])
    stamped = tmp_path / "stamped"
    stamped.mkdir()
    A.check_cache_stamp(stamped, preview)  # empty: stamped now
    with expect_error(hid.CheckpointMismatch, "another checkpoint"):
        A.check_cache_stamp(stamped, hy4)
    old = tmp_path / "old"
    old.mkdir()
    (old / "layer_0.mla.q_a_proj.tensorbin").write_bytes(b"")  # a cache built before the stamp: the preview's
    A.check_cache_stamp(old, preview)
    with expect_error(hid.CheckpointMismatch, "no checkpoint stamp"):
        A.check_cache_stamp(old, hy4)
    # the cache directory the runtime is given is checked when the adapter names it
    no_run_env.setenv("PREFILL_TTNN_CACHE", str(tmp_path / "cache"))
    no_run_env.setenv("PREFILL_HF_MODEL", str(checkpoints["hy4"]))
    path = adapter.weight_cache_path((8, 4), sp_axis=0)
    hid.write_stamp_file(path / A.CACHE_STAMP_FILE, preview)
    with expect_error(hid.CheckpointMismatch, "another checkpoint"):
        adapter.weight_cache_path((8, 4), sp_axis=0)


def test_adapter_refuses_mtp_and_mixed_configs(adapter, checkpoints, no_run_env, expect_error):
    from types import SimpleNamespace

    no_run_env.setenv("PREFILL_HF_MODEL", str(checkpoints["hy4"]))
    with expect_error(ValueError, "no MTP layer"):
        adapter._check_family(SimpleNamespace(model_family="hy4"), SimpleNamespace(mtp_levels=1))
    adapter._check_family(SimpleNamespace(model_family="hy4"), SimpleNamespace(mtp_levels=0))
    with expect_error(hid.CheckpointMismatch, "the config is hy4_preview's"):
        adapter._check_family(SimpleNamespace(model_family="hy4_preview"), SimpleNamespace(mtp_levels=0))
