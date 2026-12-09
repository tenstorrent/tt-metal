# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host checks of the model identity (checkpoint.py, reference/attention.py ``configs``): hy4_specs/
hy4_backbone_decode_spec.md section 3.2, work package B1a.

* Both real checkpoint directories give the identity and the constants of the spec's header table (name, Hub
  revision, embedding fingerprint, eps, MTP layer, forms, mask and vision ids); their text configs are the frozen
  copies.
* Validation: a synthetic config (a real config.json with one change) is refused, by the key's name, for every
  named key, for ``qk_norm`` false, for drafter fields ``Dfly2Config.from_hf`` refuses, for a key that is new, missing
  or differs from the frozen copy, and for a flag given as a number; keys on the allow-list may differ.
* The HY4_FAMILY guard; no checkpoint without HY4_HF_MODEL; a missing directory; the cache.
* ``assert_text_only`` names the first vision token and its position.
* ``configs(None)`` equals the dataclass defaults; ``configs(checkpoint(Hy4))`` differs from them in the latent eps
  only (``attention.norm_eps``, which ``decoder.attention`` is); the preview's equal the defaults.
* checkpoint.py and reference/attention.py import no ttnn (a child process); the constants repeated from modules
  that import ttnn equal theirs.
* fused/dfly2/weights.py's five functions are checkpoint.py's, and the drafter's files of both configurations on disk
  still load against the stamp a run makes (shard 245 is not re-read: its sampled stamp is taken from the record).

Runs without ttnn and without a conftest (the golden recorder's environment) as well as in python_env. Reads the
two config.json files, the safetensors index and header of the embedding's shard, 192 embedding rows a checkpoint and
the drafter's stamp.json files; writes only under pytest's tmp_path. The directories: $HY4_DF8O_HY4 and
$HY4_DF8O_PREVIEW (the two checkpoints, as fused/serve/tests/test_board_engine_open_host.py names them) and
$HY4_DFLY2_CONVERSIONS (the directory of the drafter's conversions hy4 and mechanical), with this host's paths as
defaults. Without the two checkpoints nearly every case skips.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib.util
import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch

from models.experimental.hy4_preview import checkpoint as C
from models.experimental.hy4_preview.fused.dfly2 import weights as WT
from models.experimental.hy4_preview.reference.attention import AttentionConfig, Configs, configs
from models.experimental.hy4_preview.reference.decoder import DecoderConfig
from models.experimental.hy4_preview.reference.indexer import IndexerConfig

T = Path(__file__).resolve().parents[1]  # models/experimental/hy4_preview
TREE = T.parents[2]
DIRS = {
    "hy4": Path(os.environ.get("HY4_DF8O_HY4", "/mnt/data/zni/models/Hy4")),
    "preview": Path(os.environ.get("HY4_DF8O_PREVIEW", "/mnt/data/zni/models/Hy4-preview")),
}
# the drafter's conversions: hy4, mechanical
DRAFTER = Path(os.environ.get("HY4_DFLY2_CONVERSIONS", "/mnt/data/zni/hy4/kernel/weights/dfly2"))
# the spec's header table and row 10 of its section 2
WANT = {
    "hy4": {
        "family": "hy4",
        "name": "tencent/Hy4",
        "revision": "d5189e504c89ca3bcf58a2d1b58e5a9f2ecdbe3d",
        "fingerprint": "744b1b0788bb1558e7138bd0b351491d",
        "latent_eps": 1e-5,
        "norm_eps": 1e-5,
        "hc_eps": 1e-6,
        "index_key_eps": 1e-5,
        "mtp_layers": 0,
        "forms": ("plain", "dfly2"),
        "mask_token_id": 120009,
        "vision_token_ids": tuple(range(120118, 120125)),
    },
    "preview": {
        "family": "preview",
        "name": "tencent/Hy4-preview",
        "revision": "705d81ee51566a186d645b74c974d642ef2828fe",
        "fingerprint": "a24571545cd850067f33621733141105",
        "latent_eps": 1e-6,
        "norm_eps": 1e-5,
        "hc_eps": 1e-6,
        "index_key_eps": 1e-5,
        "mtp_layers": 1,
        "forms": ("plain", "mtp", "dfly2"),
        "mask_token_id": None,
        "vision_token_ids": (),
    },
}
needs_dirs = pytest.mark.skipif(
    not all((d / "config.json").is_file() for d in DIRS.values()), reason=f"the two checkpoints: {DIRS}"
)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    """No family guard, no revision override, an empty cache: each test sets what it checks."""
    for name in (C.FAMILY_ENV, C.REVISION_ENV, "HY4_DFLY_REVISION"):
        monkeypatch.delenv(name, raising=False)
    C.checkpoint.cache_clear()
    yield
    C.checkpoint.cache_clear()


def synthetic(tmp_path, family: str, change, embedding: bool = False) -> Path:
    """A directory with ``family``'s real config.json after ``change(config, text)`` (``text``: the dict the text
    keys live in: text_config for Hy4, the file for the preview). With ``embedding``: the real index and the
    embedding's shard linked in (the fingerprint reads 192 rows by slice)."""
    src = DIRS[family]
    config = json.loads((src / "config.json").read_text())
    change(config, config.get("text_config", config))
    root = tmp_path / f"{family}_synthetic"
    root.mkdir()
    (root / "config.json").write_text(json.dumps(config))
    if embedding:
        index = src / "model.safetensors.index.json"
        (root / index.name).symlink_to(index)
        shard = json.loads(index.read_text())["weight_map"][C.EMBEDDING]
        (root / shard).symlink_to(src / shard)
    return root


def put(key, value):
    """Set ``key`` where the text config reads it: text_config when it holds the key, else the top level."""

    def change(config, text):
        (text if key in text else config)[key] = value

    return change


def put_rope(key, value):
    def change(config, text):
        text["rope_parameters"][key] = value

    return change


def put_item(key, index, value):
    def change(config, text):
        text[key][index] = value

    return change


def drop(key):
    """Remove ``key`` from the text config: from text_config and from the top level beneath it."""

    def change(config, text):
        text.pop(key, None)
        config.pop(key, None)

    return change


# (named key in the message, change, families): one per named check of checkpoint.py
NAMED = [
    ("hidden_size", put("hidden_size", 7168), ("hy4", "preview")),
    ("num_hidden_layers", put("num_hidden_layers", 61), ("hy4", "preview")),
    ("vocab_size", put("vocab_size", 129280), ("hy4", "preview")),
    ("num_attention_heads", put("num_attention_heads", 128), ("hy4", "preview")),
    ("q_lora_rank", put("q_lora_rank", 1536), ("hy4", "preview")),
    ("kv_lora_rank", put("kv_lora_rank", 256), ("hy4", "preview")),
    ("qk_nope_head_dim", put("qk_nope_head_dim", 128), ("hy4", "preview")),
    ("qk_rope_head_dim", put("qk_rope_head_dim", 32), ("hy4", "preview")),
    ("v_head_dim", put("v_head_dim", 128), ("hy4", "preview")),
    ("index_n_heads", put("index_n_heads", 64), ("hy4", "preview")),
    ("index_head_dim", put("index_head_dim", 64), ("hy4", "preview")),
    ("index_topk", put("index_topk", 1024), ("hy4", "preview")),
    ("n_routed_experts", put("n_routed_experts", 128), ("hy4", "preview")),
    ("num_experts_per_tok", put("num_experts_per_tok", 6), ("hy4", "preview")),
    ("n_shared_experts", put("n_shared_experts", 2), ("hy4", "preview")),
    ("routed_scaling_factor", put("routed_scaling_factor", 2.5), ("hy4", "preview")),
    ("swiglu_limit", put("swiglu_limit", 7.0), ("hy4", "preview")),
    ("hc_mult", put("hc_mult", 2), ("hy4", "preview")),
    ("rope_parameters.rope_theta", put_rope("rope_theta", 1000000), ("hy4", "preview")),
    ("tie_word_embeddings", put("tie_word_embeddings", True), ("hy4", "preview")),
    ("indexer_types", put_item("indexer_types", 2, "full"), ("hy4", "preview")),
    ("mlp_layer_types[0]", put_item("mlp_layer_types", 0, "sparse"), ("hy4", "preview")),
    ("mlp_layer_types[1:]", put_item("mlp_layer_types", 7, "dense"), ("hy4", "preview")),
    ("layer_types", put_item("layer_types", 3, "sliding_attention"), ("hy4", "preview")),
    ("rms_norm_eps", put("rms_norm_eps", 1e-6), ("hy4", "preview")),
    ("hc_eps", put("hc_eps", 1e-5), ("hy4", "preview")),
    ("hc_magnitude", put("hc_magnitude", 1.0), ("hy4", "preview")),
    ("enable_ihc", put("enable_ihc", False), ("hy4", "preview")),
    ("gated_mla", put("gated_mla", False), ("hy4", "preview")),
    ("gating_type", put("gating_type", "headwise"), ("hy4", "preview")),
    ("learnable_sink", put("learnable_sink", False), ("hy4", "preview")),
    ("norm_topk_prob", put("norm_topk_prob", False), ("hy4", "preview")),
    ("enable_lm_head_fp32", put("enable_lm_head_fp32", False), ("hy4", "preview")),
    ("intermediate_size", put("intermediate_size", 12288), ("hy4", "preview")),
    ("moe_intermediate_size", put("moe_intermediate_size", 1024), ("hy4", "preview")),
    ("hidden_act", put("hidden_act", "gelu"), ("hy4", "preview")),
    ("n_group", put("n_group", 8), ("hy4", "preview")),
    ("topk_group", put("topk_group", 4), ("hy4", "preview")),
    ("max_position_embeddings", put("max_position_embeddings", 131072), ("hy4", "preview")),
    ("rope_parameters.mrope_section", put_rope("mrope_section", [16, 8, 8]), ("hy4",)),
    ("rope_parameters.mrope_interleaved", put_rope("mrope_interleaved", False), ("hy4",)),
    ("num_nextn_predict_layers", put("num_nextn_predict_layers", 2), ("preview",)),
]


@needs_dirs
@pytest.mark.parametrize("family", ["hy4", "preview"])
def test_real_directories(family, monkeypatch):
    """Both directories give the header table's values; ``text`` is the frozen copy, key for key."""
    monkeypatch.setenv(C.ROOT_ENV, str(DIRS[family]))
    ck = C.checkpoint()
    assert {k: getattr(ck, k) for k in WANT[family]} == WANT[family]
    assert ck.root == DIRS[family].resolve()
    assert ck.stamp() == {k: WANT[family][k] for k in ("family", "name", "revision", "fingerprint")}
    assert ck.text == C.frozen_text(family)
    assert ck.fingerprint == WT.embedding_stamp(root=DIRS[family])["sha"]
    assert C.checkpoint_or_none() is ck


NAMED_CASES = [(f, key, change) for key, change, families in NAMED for f in families]


@needs_dirs
@pytest.mark.parametrize("family, key, change", NAMED_CASES, ids=[f"{f}-{key}" for f, key, _ in NAMED_CASES])
def test_named_key_refused(tmp_path, family, key, change):
    """Refused by the key's named check (its line says what the engine bakes), not only by the catch-all."""
    root = synthetic(tmp_path, family, change)
    with pytest.raises(C.CheckpointError) as e:  # allow-pytest.raises: a host check, no device
        C.checkpoint(root)
    assert re.search(rf"\n  {re.escape(key)}: [^\n]*, the engine bakes ", str(e.value)), str(e.value)


@needs_dirs
@pytest.mark.parametrize(
    "family, change, line",
    [
        ("hy4", put("qk_norm", False), "\n  qk_norm: false"),
        ("preview", put("qk_norm", False), "\n  qk_norm: false"),
        ("hy4", put("dfly_mlp_type", "moe"), "\n  dfly_*: Dfly2Config.from_hf refuses"),
        ("hy4", put("dfly_target_kv_layers", [60, 65, 69, 73, 77]), "\n  dfly_*: Dfly2Config.from_hf refuses"),
        ("hy4", put("brand_new_key", 1), "\n  brand_new_key: a key the frozen hy4 config does not have"),
        ("preview", put("brand_new_key", 1), "\n  brand_new_key: a key the frozen preview config does not have"),
        ("hy4", drop("num_key_value_heads"), "\n  num_key_value_heads: missing"),
        ("preview", drop("qk_head_dim"), "\n  qk_head_dim: missing"),
        ("hy4", put("num_key_value_heads", 4), "\n  num_key_value_heads: 4, the frozen hy4 config has 8"),
        ("hy4", put("head_dim", 128), "\n  head_dim: 128, the frozen hy4 config has 64"),
        ("preview", put("num_hidden_layers", 78.0), "\n  num_hidden_layers: 78.0, the frozen preview config has 78"),
        ("hy4", put("rope_parameters", "default"), "\n  rope_parameters.rope_theta: None, the engine bakes"),
        ("preview", put("rope_parameters", "default"), "\n  rope_parameters.rope_theta: None, the engine bakes"),
        ("preview", put("transformers_version", "5.17.0"), "\n  transformers_version: '5.17.0'"),
        ("hy4", put("image_token_id", 120130), "\n  image_token_id: 120130"),
        ("hy4", put("enable_ihc", 1), "\n  enable_ihc: 1, the engine bakes True"),
        ("preview", put("tie_word_embeddings", 0), "\n  tie_word_embeddings: 0, the engine bakes False"),
    ],
    ids=lambda v: v.strip().split(":")[0] if isinstance(v, str) and v.startswith("\n") else None,
)
def test_other_refusals(tmp_path, family, change, line):
    """qk_norm false, the drafter's fields, the catch-all (new, missing, different), a flag given as a number."""
    root = synthetic(tmp_path, family, change)
    with pytest.raises(C.CheckpointError) as e:  # allow-pytest.raises: a host check, no device
        C.checkpoint(root)
    assert line in str(e.value), str(e.value)


@needs_dirs
def test_hy4_with_an_mtp_layer_is_no_checkpoint(tmp_path):
    """model_name names no checkpoint for the VL architecture with an MTP layer."""
    root = synthetic(tmp_path, "hy4", put("num_nextn_predict_layers", 1))
    with pytest.raises(C.CheckpointError, match="not a Hy4 checkpoint's config: .* MTP 1 "):  # allow-pytest.raises
        C.checkpoint(root)


@needs_dirs
@pytest.mark.parametrize(
    "family, change, message",
    [
        ("hy4", put("text_config", None), "text_config: None, not an object"),
        ("hy4", put("text_config", []), "text_config: [], not an object"),
        ("preview", put("num_nextn_predict_layers", "1"), "name the checkpoint"),
        ("preview", put("architectures", 5), "name the checkpoint"),
    ],
    ids=["text_config-null", "text_config-list", "mtp-as-string", "architectures-number"],
)
def test_malformed_config_is_a_checkpoint_error(tmp_path, family, change, message):
    """A damaged config.json is a CheckpointError that names the key, not a raw exception."""
    root = synthetic(tmp_path, family, change)
    with pytest.raises(C.CheckpointError) as e:  # allow-pytest.raises: a host check, no device
        C.checkpoint(root)
    assert message in str(e.value), str(e.value)


def test_unreadable_config_is_a_checkpoint_error(tmp_path):
    for name, content in (("not_json", "{"), ("a_list", "[1, 2]")):
        root = tmp_path / name
        root.mkdir()
        (root / "config.json").write_text(content)
        with pytest.raises(C.CheckpointError, match="config.json: "):  # allow-pytest.raises: a host check
            C.checkpoint(root)


@needs_dirs
@pytest.mark.parametrize("family", ["hy4", "preview"])
def test_allowed_keys_may_differ(tmp_path, family):
    """The allow-list: keys no code reads. Hy4's vision_config is not part of the text config."""

    def change(config, text):
        text["initializer_range"] = 0.02
        text["first_k_dense_replace"] = 3
        text.pop("use_cache")
        text["architectures"] = text["architectures"] + ["SomeOtherHead"]
        if family == "hy4":
            config["vision_config"]["patch_size"] = 14

    root = synthetic(tmp_path, family, change, embedding=True)
    ck = C.checkpoint(root)
    assert ck.name == WANT[family]["name"] and ck.fingerprint == WANT[family]["fingerprint"]
    assert ck.text["architectures"][-1] == "SomeOtherHead"
    assert ck.revision is None  # (the synthetic directory records no download)


def test_allow_list_is_the_spec_s():
    """Spec 3.2: the four keys no code reads, no more."""
    assert C.ALLOWED_TO_DIFFER == ("first_k_dense_replace", "initializer_range", "use_cache", "architectures")


@needs_dirs
def test_family_guard(monkeypatch):
    """HY4_FAMILY set: the process's directory ($HY4_HF_MODEL, by default or handed in) must be of that family, at
    every call (the cache included); another directory handed in is validated, not guarded; unset: no guard."""
    monkeypatch.setenv(C.ROOT_ENV, str(DIRS["hy4"]))
    hy4 = C.checkpoint()
    monkeypatch.setenv(C.FAMILY_ENV, "hy4")
    assert C.checkpoint() is hy4 and C.checkpoint(DIRS["hy4"]) is hy4
    assert C.checkpoint(DIRS["preview"]).family == "preview"  # not the process's directory
    monkeypatch.setenv(C.FAMILY_ENV, "preview")
    for root in (None, DIRS["hy4"]):
        with pytest.raises(C.CheckpointError) as e:  # allow-pytest.raises: a host check, no device
            C.checkpoint(root)
        assert "HY4_FAMILY=preview (tencent/Hy4-preview)" in str(e.value) and "is tencent/Hy4 (hy4)" in str(e.value)
    C.checkpoint.cache_clear()
    with pytest.raises(C.CheckpointError, match="is tencent/Hy4 "):  # allow-pytest.raises: a host check
        C.checkpoint()
    monkeypatch.setenv(C.ROOT_ENV, str(DIRS["preview"]))
    assert C.checkpoint().family == "preview"
    monkeypatch.setenv(C.FAMILY_ENV, "hy4")
    wrong = r"HY4_FAMILY=hy4 \(tencent/Hy4\) but .* is tencent/Hy4-preview"
    with pytest.raises(C.CheckpointError, match=wrong):  # allow-pytest.raises: a host check
        C.checkpoint()
    monkeypatch.setenv(C.FAMILY_ENV, "Hy4")
    with pytest.raises(C.CheckpointError, match="one of"):  # allow-pytest.raises: a host check
        C.checkpoint()
    monkeypatch.delenv(C.FAMILY_ENV)
    assert C.checkpoint().family == "preview"


@needs_dirs
def test_no_checkpoint_and_missing_directory(tmp_path, monkeypatch):
    monkeypatch.delenv(C.ROOT_ENV, raising=False)
    with pytest.raises(C.NoCheckpointError, match=C.ROOT_ENV):  # allow-pytest.raises: a host check
        C.checkpoint()
    assert C.checkpoint_or_none() is None
    missing = tmp_path / "nowhere"
    with pytest.raises(FileNotFoundError, match=rf"{missing}.* \(directory {missing}\)"):  # allow-pytest.raises
        C.checkpoint(missing)
    monkeypatch.setenv(C.ROOT_ENV, str(missing))
    with pytest.raises(FileNotFoundError, match=rf"{missing}.* \({C.ROOT_ENV}={missing}\)"):  # allow-pytest.raises
        C.checkpoint_or_none()
    with pytest.raises(C.CheckpointError, match="not a Hy4 checkpoint"):  # allow-pytest.raises: a host check
        C.checkpoint(synthetic(tmp_path, "preview", put("architectures", ["LlamaForCausalLM"])))


@needs_dirs
def test_cache(tmp_path, monkeypatch):
    """One instance per resolved directory; HY4_HF_REVISION names the revision of the process's directory only; a
    rewritten config.json is read again."""
    monkeypatch.setenv(C.ROOT_ENV, str(DIRS["hy4"]))
    link = tmp_path / "link"
    link.symlink_to(DIRS["hy4"])
    ck = C.checkpoint(DIRS["hy4"])
    assert C.checkpoint() is ck and C.checkpoint(link) is ck and C.checkpoint(str(DIRS["hy4"])) is ck
    preview = C.checkpoint(DIRS["preview"])
    monkeypatch.setenv(C.REVISION_ENV, "e" * 40)
    other = C.checkpoint()
    assert other is not ck and other.revision == "e" * 40 and other.fingerprint == ck.fingerprint
    assert C.checkpoint(DIRS["preview"]) is preview and preview.revision == WANT["preview"]["revision"]
    monkeypatch.setenv(C.REVISION_ENV, "")
    assert C.checkpoint() is ck  # an empty override is none

    root = synthetic(tmp_path, "preview", lambda config, text: None, embedding=True)
    first = C.checkpoint(root)
    config = json.loads((root / "config.json").read_text())
    config["initializer_range"] = 0.0125
    (root / "config.json").write_text(json.dumps(config))
    stat = (root / "config.json").stat()
    os.utime(root / "config.json", ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    second = C.checkpoint(root)
    assert second is not first and second.text["initializer_range"] == 0.0125


@needs_dirs
def test_assert_text_only(monkeypatch):
    hy4, preview = C.checkpoint(DIRS["hy4"]), C.checkpoint(DIRS["preview"])
    C.assert_text_only([120000, 5, 120025, 120117, 120125], hy4)
    first = r"token 120120 at position 3 is a vision token of tencent/Hy4"
    with pytest.raises(ValueError, match=first):  # allow-pytest.raises: a host check
        C.assert_text_only([120000, 5, 6, 120120, 120118], hy4)
    ids = torch.tensor([[1, 2, 3], [4, 5, 120124]], dtype=torch.int32)
    with pytest.raises(ValueError, match=r"token 120124 at position \(1, 2\)"):  # allow-pytest.raises: host check
        C.assert_text_only(ids, hy4)
    with pytest.raises(ValueError, match=r"token 120118 at position 0 "):  # allow-pytest.raises: a host check
        C.assert_text_only(torch.tensor([120118, 1]), hy4)
    C.assert_text_only(torch.tensor([1, 2, 3]), hy4)
    C.assert_text_only([120118, 120124], preview)  # the preview has no vision tokens
    # other containers and dtypes: nested lists, numpy, generators, small integer and float dtypes, 0-D and empty
    import numpy as np

    for ids, where in (
        ([[1, 2], [120122, 4]], r"\(1, 0\)"),
        (np.array([[1, 2], [3, 120123]]), r"\(1, 1\)"),
        ((t for t in (7, 120119)), "1"),
        (torch.tensor([3.0, 120120.0]), "1"),
        (torch.tensor(120124), r"\(\)"),
    ):
        with pytest.raises(ValueError, match=rf"at position {where} is a vision token"):  # allow-pytest.raises
            C.assert_text_only(ids, hy4)
    for ids in (torch.tensor([1, 2], dtype=torch.int16), torch.tensor([1, 2], dtype=torch.uint8), [], 5):
        C.assert_text_only(ids, hy4)
    monkeypatch.delenv(C.ROOT_ENV, raising=False)
    C.assert_text_only([1, 120121])  # no checkpoint: no vision tokens
    monkeypatch.setenv(C.ROOT_ENV, str(DIRS["hy4"]))
    with pytest.raises(ValueError, match="position 1"):  # allow-pytest.raises: the process's checkpoint
        C.assert_text_only([1, 120121])


def _flat(obj, prefix=""):
    if dataclasses.is_dataclass(obj):
        obj = dataclasses.asdict(obj)
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            out.update(_flat(v, f"{prefix}{k}."))
        return out
    return {prefix[:-1]: obj}


@needs_dirs
def test_configs():
    defaults = Configs(AttentionConfig(), IndexerConfig(), DecoderConfig())
    assert configs() == defaults and configs(None) == defaults
    base = _flat(defaults._asdict())
    hy4 = configs(C.checkpoint(DIRS["hy4"]))
    got = _flat(hy4._asdict())
    assert got.keys() == base.keys()
    assert {k for k in base if got[k] != base[k]} == {"attention.norm_eps", "decoder.attention.norm_eps"}
    assert hy4.attention.norm_eps == 1e-5 and hy4.decoder.attention is hy4.attention
    assert configs(C.checkpoint(DIRS["preview"])) == defaults
    # every eps wired to its field: four distinct values, none a default
    eps = {"latent_eps": 7e-6, "norm_eps": 2e-5, "hc_eps": 4e-6, "index_key_eps": 3e-5}
    fake = configs(dataclasses.replace(C.checkpoint(DIRS["hy4"]), **eps))
    got = _flat(fake._asdict())
    want = {
        "attention.norm_eps": eps["latent_eps"],
        "decoder.attention.norm_eps": eps["latent_eps"],
        "indexer.norm_eps": eps["index_key_eps"],
        "decoder.norm_eps": eps["norm_eps"],
        "decoder.ihc.norm_eps": eps["norm_eps"],
        "decoder.ihc.eps": eps["hc_eps"],
    }
    assert {k: got[k] for k in base if got[k] != base[k]} == want
    assert fake.decoder.attention is fake.attention


@needs_dirs
def test_no_ttnn_import():
    """checkpoint.py and reference/attention.py (configs included) run without ttnn, in a child process; importing
    reference/attention.py imports none of the three config classes' other modules."""
    code = textwrap.dedent(
        """
        import sys
        from models.experimental.hy4_preview import checkpoint as C
        from models.experimental.hy4_preview.reference import attention as A
        prefix = "models.experimental.hy4_preview.reference."
        loaded = [m for m in ("decoder", "indexer", "ihc") if prefix + m in sys.modules]
        assert not loaded, loaded
        for root in sys.argv[1:]:
            ck = C.checkpoint(root)
            A.configs(ck)
            C.assert_text_only([1, 2, 3], ck)
            C.text_of(C.read_config(root))
        A.configs()
        bad = sorted(m for m in sys.modules if m == "ttnn" or m.startswith("ttnn."))
        assert not bad, bad
        print("no ttnn")
        """
    )
    env = {k: v for k, v in os.environ.items() if k != C.FAMILY_ENV}
    env["PYTHONPATH"] = os.pathsep.join([str(TREE)] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    r = subprocess.run(
        [sys.executable, "-c", code, str(DIRS["hy4"]), str(DIRS["preview"])],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert r.returncode == 0 and "no ttnn" in r.stdout, r.stderr[-4000:]


def test_constants_of_modules_with_ttnn():
    """VOCAB_PER_CHIP is fused/model/ends_fused.py's (read from its source: that module imports ttnn); the frozen
    indexer_types are fused/projections/prepare.py's is_full."""
    from models.experimental.hy4_preview.fused.projections.prepare import is_full

    tree = ast.parse((T / "fused" / "model" / "ends_fused.py").read_text())
    found = [
        node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "VOCAB_PER_CHIP" for t in node.targets)
    ]
    assert found == [C.VOCAB_PER_CHIP]
    assert C.HEAD_CHIPS * C.VOCAB_PER_CHIP == 120832
    for family in ("hy4", "preview"):
        text = C.frozen_text(family)
        assert text["indexer_types"] == ["full" if is_full(L) else "shared" for L in range(78)]
        assert C.frozen_text(family) is not C.frozen_text(family)  # a copy


def test_weights_takes_the_functions_from_checkpoint():
    for name in ("model_name", "read_config", "hub_revision", "backbone_latent_eps", "embedding_stamp"):
        assert getattr(WT, name) is getattr(C, name), name
    for name in ("MODEL", "PREVIEW", "PREVIEW_LATENT_EPS", "EMBEDDING", "STAMP_ROWS"):
        assert getattr(WT, name) == getattr(C, name), name


@needs_dirs
@pytest.mark.parametrize("configuration", ["hy4", "mechanical"])
def test_drafter_stamps_on_disk_still_load(configuration, monkeypatch):
    """The drafter's conversions of both configurations load against the stamp a run makes now (run_stamp: model
    names, revisions, the backbone's latent eps, the drafter's config) and, for the tables, against the embedding
    stamp of the run's backbone. Shard 245 is not re-read: its sampled stamp is the record's. Without ttnn the
    layout part of the stamp (fused/moe's container stamp, a module that imports ttnn) is the record's as well."""
    out = DRAFTER / configuration
    if not (out / WT.STAMP_FILE).is_file():
        pytest.skip(f"no drafter conversion at {out}")
    record = json.loads((out / WT.STAMP_FILE).read_text())
    backbone = DIRS["hy4" if configuration == "hy4" else "preview"]
    monkeypatch.setenv(C.ROOT_ENV, str(backbone))
    shard = DIRS["hy4"] / record["stamp"]["drafter"]["shard"]["file"]
    monkeypatch.setenv(WT.SHARD_ENV, str(shard))
    monkeypatch.setattr(WT, "shard_stamp", lambda path: record["stamp"]["drafter"]["shard"])
    if importlib.util.find_spec("ttnn") is None:
        monkeypatch.setattr(WT, "layout_stamp", lambda cfg: record["stamp"]["layout"])
    want = WT.run_stamp(WT.Source.from_shard(), mechanical=configuration == "mechanical")
    assert want["configuration"] == configuration
    for part in record["parts"]:
        embedding = WT.embedding_stamp() if part == "tables" else None
        assert WT.check(out, want, part, embedding=embedding)["complete"] is True
