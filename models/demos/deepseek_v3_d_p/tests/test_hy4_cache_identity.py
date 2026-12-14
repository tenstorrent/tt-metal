# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU-only tests of the weight cache's checkpoint record (``tt/runners/hy4_checkpoint.py`` ``checkpoint_identity`` /
``check_cache_identity``): a cache directory of one checkpoint is never loaded, purged or written over for another
checkpoint of the same class. Synthetic checkpoint directories (a config.json, an index, one small safetensors file
with the embedding); the real checkpoints' identities are compared when HY4_TEST_PREVIEW_DIR / HY4_TEST_HY4_DIR name them. No device.
"""

import json
import os
from pathlib import Path

import pytest
import torch

from models.demos.deepseek_v3_d_p.tt.runners import hy4_checkpoint as hc


def _checkpoint_dir(env: str, arch: str) -> Path:
    """The directory ``env`` names; unset: HY4_HF_MODEL when its config.json names ``arch`` (so a run of either
    family covers its own checkpoint without further variables); else a directory that does not exist (skip)."""
    given = os.environ.get(env, "")
    if given:
        return Path(given)
    own = Path(os.environ.get("HY4_HF_MODEL", "") or "/nonexistent")
    try:
        names = json.loads((own / "config.json").read_text()).get("architectures") or []
    except (OSError, ValueError):
        names = []
    return own if arch in names else Path("/nonexistent")


PREVIEW_DIR = _checkpoint_dir("HY4_TEST_PREVIEW_DIR", "HYV4ForCausalLM")
HY4_DIR = _checkpoint_dir("HY4_TEST_HY4_DIR", "HYV4VLForConditionalGeneration")
EMBED = "model.embed_tokens.weight"


def _checkpoint(root: Path, vl: bool, seed: int = 0, vocab: int = 256, width: int = 8) -> Path:
    """A checkpoint directory: config.json (flat HYV4ForCausalLM with one MTP layer, or HYV4VLForConditionalGeneration
    with text_config and none), model.safetensors.index.json and one shard holding the embedding."""
    from safetensors.torch import save_file

    root.mkdir(parents=True, exist_ok=True)
    if vl:
        text = {"architectures": ["HYV4VLForConditionalGeneration"], "num_nextn_predict_layers": 0}
        cfg = {"architectures": ["HYV4VLForConditionalGeneration"], "model_type": "hy_v4_vl", "text_config": text}
    else:
        cfg = {"architectures": ["HYV4ForCausalLM"], "model_type": "hy_v4", "num_nextn_predict_layers": 1}
    (root / "config.json").write_text(json.dumps(cfg))
    g = torch.Generator().manual_seed(seed)
    save_file({EMBED: torch.randn(vocab, width, generator=g).to(torch.bfloat16)}, str(root / "model-1.safetensors"))
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {EMBED: "model-1.safetensors"}}))
    return root


def _listing(d: Path) -> dict:
    return {f.name: (f.stat().st_mtime_ns, f.stat().st_size) for f in d.iterdir()}


def test_identity_fields(tmp_path):
    causal = hc.checkpoint_identity(_checkpoint(tmp_path / "a", vl=False))
    vl = hc.checkpoint_identity(_checkpoint(tmp_path / "b", vl=True))
    assert causal["format"] == vl["format"] == 1
    assert causal["architectures"] == ["HYV4ForCausalLM"] and causal["num_nextn_predict_layers"] == 1
    assert vl["architectures"] == ["HYV4VLForConditionalGeneration"] and vl["num_nextn_predict_layers"] == 0
    assert causal["embed"]["shape"] == [256, 8] and len(causal["embed"]["sha256"]) == 64
    assert (
        causal["embed"] == vl["embed"]
    )  # (the same seed: the same embedding; the record tells them apart by the rest)
    # the hash covers the sampled rows only: a row outside them does not change it, one inside does
    root = _checkpoint(tmp_path / "c", vl=False, vocab=512)
    base = hc.checkpoint_identity(root)["embed"]["sha256"]
    from safetensors.torch import load_file, save_file

    t = load_file(str(root / "model-1.safetensors"))[EMBED]
    t[100] += 1  # (rows 64 .. 223 are not sampled at vocab 512)
    save_file({EMBED: t}, str(root / "model-1.safetensors"))
    assert hc.checkpoint_identity(root)["embed"]["sha256"] == base
    t[256] += 1  # (the middle sample: rows 224 .. 287)
    save_file({EMBED: t}, str(root / "model-1.safetensors"))
    assert hc.checkpoint_identity(root)["embed"]["sha256"] != base


@pytest.mark.parametrize("vl", [False, True], ids=["causal", "vl"])
def test_empty_directory_written_then_equal(tmp_path, vl):
    ck = _checkpoint(tmp_path / "ck", vl=vl)
    cache = tmp_path / "cache"
    assert hc.check_cache_identity(cache, ck) == "written"
    assert json.loads((cache / hc.CHECKPOINT_RECORD).read_text()) == hc.checkpoint_identity(ck)
    assert sorted(os.listdir(cache)) == [hc.CHECKPOINT_RECORD]  # (no temporary file left)
    (cache / "layer_0.mla.q_a_proj.tensorbin").write_bytes(b"x")
    assert hc.check_cache_identity(cache, ck) == "equal"


@pytest.mark.parametrize("first_vl", [False, True], ids=["causal-then-vl", "vl-then-causal"])
def test_another_checkpoint_is_refused(tmp_path, first_vl):
    first = _checkpoint(tmp_path / "first", vl=first_vl)
    other = _checkpoint(tmp_path / "other", vl=not first_vl, seed=1)
    cache = tmp_path / "cache"
    assert hc.check_cache_identity(cache, first) == "written"
    (cache / "layer_0.mla.q_a_proj.tensorbin").write_bytes(b"x")
    before = _listing(cache)
    with pytest.raises(RuntimeError, match="another checkpoint") as caught:  # allow-pytest.raises: host check
        hc.check_cache_identity(cache, other)
    assert str(cache) in str(caught.value) and "PREFILL_TTNN_CACHE" in str(caught.value)
    assert _listing(cache) == before  # nothing written, nothing deleted
    # the same class and layout, another embedding: refused as well
    same_kind = _checkpoint(tmp_path / "same_kind", vl=first_vl, seed=2)
    with pytest.raises(RuntimeError, match="another checkpoint"):  # allow-pytest.raises: host check
        hc.check_cache_identity(cache, same_kind)
    assert _listing(cache) == before


def test_legacy_directory(tmp_path):
    """Weight files and no record: the HYV4ForCausalLM checkpoint's cache (written before records existed); nothing is
    added to it. Another checkpoint is refused and the directory is neither changed nor purged."""
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "layer_0.mla.q_a_proj.tensorbin").write_bytes(b"x")
    before = _listing(cache)
    assert hc.check_cache_identity(cache, _checkpoint(tmp_path / "causal", vl=False)) == "legacy"
    assert _listing(cache) == before
    with pytest.raises(RuntimeError, match="no checkpoint record"):  # allow-pytest.raises: host check
        hc.check_cache_identity(cache, _checkpoint(tmp_path / "vl", vl=True))
    assert _listing(cache) == before


def test_config_only_checkpoint(tmp_path):
    """A checkpoint directory with config.json only (no index): compared on architectures and the MTP count when the
    cache has a record; with none, the legacy rule."""
    full = _checkpoint(tmp_path / "full", vl=True)
    cache = tmp_path / "cache"
    assert hc.check_cache_identity(cache, full) == "written"
    cfg_only = tmp_path / "cfg_only"
    cfg_only.mkdir()
    (cfg_only / "config.json").write_text((full / "config.json").read_text())
    assert hc.check_cache_identity(cache, cfg_only) == "equal"
    causal_only = tmp_path / "causal_only"
    causal_only.mkdir()
    (causal_only / "config.json").write_text((_checkpoint(tmp_path / "c", vl=False) / "config.json").read_text())
    with pytest.raises(RuntimeError, match="another checkpoint"):  # allow-pytest.raises: host check
        hc.check_cache_identity(cache, causal_only)
    empty = tmp_path / "empty"
    assert hc.check_cache_identity(empty, causal_only) == "legacy" and not empty.exists()
    with pytest.raises(RuntimeError, match="no checkpoint record"):  # allow-pytest.raises: host check
        hc.check_cache_identity(empty, cfg_only)


def test_no_config_json(tmp_path):
    """No config.json at the checkpoint path (a cache-only run on the stack's constants, the HYV4ForCausalLM
    checkpoint's): a directory without a record, or with that checkpoint's record, runs as before; one recording
    another checkpoint cannot be compared and is refused."""
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "layer_0.mla.q_a_proj.tensorbin").write_bytes(b"x")
    assert hc.check_cache_identity(cache, tmp_path / "nowhere") == "unchecked"
    assert hc.check_cache_identity(cache, "") == "unchecked"
    assert hc.check_cache_identity(tmp_path / "c2", _checkpoint(tmp_path / "ck", vl=False)) == "written"
    assert hc.check_cache_identity(tmp_path / "c2", tmp_path / "nowhere") == "unchecked"
    assert hc.check_cache_identity(tmp_path / "c3", _checkpoint(tmp_path / "ck_vl", vl=True)) == "written"
    with pytest.raises(RuntimeError, match="no config.json"):  # allow-pytest.raises: host check
        hc.check_cache_identity(tmp_path / "c3", tmp_path / "nowhere")


def test_embedding_read_only_when_compared_or_written(tmp_path):
    """The legacy outcome and the refusal without a record never open the embedding shard; a record compares it."""
    ck = _checkpoint(tmp_path / "causal", vl=False)
    (ck / "model-1.safetensors").unlink()  # (an index whose shard is absent: reading it would raise)
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "layer_0.mla.q_a_proj.tensorbin").write_bytes(b"x")
    assert hc.check_cache_identity(cache, ck) == "legacy"
    vl = _checkpoint(tmp_path / "vl", vl=True)
    (vl / "model-1.safetensors").unlink()
    with pytest.raises(RuntimeError, match="no checkpoint record"):  # allow-pytest.raises: host check
        hc.check_cache_identity(cache, vl)


def test_record_of_another_format(tmp_path):
    ck = _checkpoint(tmp_path / "ck", vl=True)
    cache = tmp_path / "cache"
    assert hc.check_cache_identity(cache, ck) == "written"
    rec = json.loads((cache / hc.CHECKPOINT_RECORD).read_text())
    rec["format"] = hc.CHECKPOINT_RECORD_FORMAT + 1
    (cache / hc.CHECKPOINT_RECORD).write_text(json.dumps(rec))
    with pytest.raises(RuntimeError, match="record of format"):  # allow-pytest.raises: host check
        hc.check_cache_identity(cache, ck)


def test_record_written_by_another_rank_meanwhile(tmp_path, monkeypatch):
    """Two ranks on one new directory: the record and a first weight file appear after this rank read "no record";
    it reads the record again before refusing, and finds it equal."""
    ck = _checkpoint(tmp_path / "ck", vl=True)
    other = tmp_path / "other_rank_cache"
    assert hc.check_cache_identity(other, ck) == "written"
    cache = tmp_path / "cache"
    cache.mkdir()
    real = hc._config_json

    def other_rank_writes(path):  # (called after this rank's first read of the record)
        (cache / hc.CHECKPOINT_RECORD).write_text((other / hc.CHECKPOINT_RECORD).read_text())
        (cache / "layer_0.mla.q_a_proj.tensorbin").write_bytes(b"x")
        return real(path)

    monkeypatch.setattr(hc, "_config_json", other_rank_writes)
    assert hc.check_cache_identity(cache, ck) == "equal"


@pytest.mark.skipif(
    not all((d / "model.safetensors.index.json").is_file() for d in (PREVIEW_DIR, HY4_DIR)),
    reason=f"the two checkpoints: {PREVIEW_DIR}, {HY4_DIR}",
)
def test_real_checkpoints_differ_in_every_field():
    preview, hy4 = hc.checkpoint_identity(PREVIEW_DIR), hc.checkpoint_identity(HY4_DIR)
    assert preview["architectures"] == ["HYV4ForCausalLM"] and preview["num_nextn_predict_layers"] == 1
    assert hy4["architectures"] == ["HYV4VLForConditionalGeneration"] and hy4["num_nextn_predict_layers"] == 0
    assert preview["embed"]["shape"] == hy4["embed"]["shape"] == [120832, 6144]
    assert preview["embed"]["sha256"] != hy4["embed"]["sha256"]
    assert all(preview[k] != hy4[k] for k in ("architectures", "num_nextn_predict_layers", "embed"))


def test_runtime_checks_before_it_loads_or_purges(tmp_path, monkeypatch):
    """TtHy4Runtime._build_model: the identity check is its first step, before the stale-layer purge and the build."""
    pytest.importorskip("ttnn")
    from types import SimpleNamespace

    from models.demos.deepseek_v3_d_p.tt.hy4 import runtime as rt

    cache = tmp_path / "cache"
    cache.mkdir()
    stale = cache / "layer_0.mla.q_a_proj.tensorbin"  # (no format stamp: a stale layer the purge would delete)
    stale.write_bytes(b"x")
    calls = []
    monkeypatch.setattr(rt.hc, "stale_mla_cache_layers", lambda *a: calls.append("stale") or [])
    monkeypatch.setattr(rt.TtPrefillRuntime, "_build_model", lambda self, sd: calls.append("build"))
    runtime = rt.TtHy4Runtime.__new__(rt.TtHy4Runtime)
    runtime.config = SimpleNamespace(
        weight_cache_path=cache,
        first_layer_idx=0,
        num_layers=1,
        hf_model_path=str(_checkpoint(tmp_path / "vl", vl=True)),
    )
    with pytest.raises(RuntimeError, match="no checkpoint record"):  # allow-pytest.raises: host check
        runtime._build_model({})
    assert calls == [] and stale.exists()
    runtime.config.hf_model_path = str(_checkpoint(tmp_path / "causal", vl=False))
    monkeypatch.setattr(rt.hc, "stamp_mla_cache", lambda *a: calls.append("stamp"))
    runtime._build_model({})
    assert calls == ["stale", "build", "stamp"] and not (cache / hc.CHECKPOINT_RECORD).exists()
