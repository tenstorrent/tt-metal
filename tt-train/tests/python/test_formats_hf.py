# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Device-free tests for ``ttml.formats.hf`` (``load``, ``HfSpec``, ``HfLoadPlan``, multi-rank coordination, and
shared spec / config-sync helpers)."""

from __future__ import annotations

import dataclasses
import threading
from types import SimpleNamespace

import numpy as np
import pytest

import ttml.distributed_checkpointing as dcp
from dcp_test_helpers import stub_canonical_model
from llama_safetensors_helpers import coverage_config, save_checkpoint
from thread_ranks import run_ranks
from ttml.common.utils import unpermute_proj_rows
from ttml.distributed_checkpointing import _canonical as canonical_mod
from ttml.distributed_checkpointing._coordinator import Group, LoopbackTransport
from ttml.formats import (
    AddOffset,
    CustomTransform,
    GroupLayout,
    RopePermute,
    TensorRef,
    TensorTransform,
    Transpose,
    WeightRule,
    check_canonical_shape,
    hf as hf_format,
)
from ttml.formats.hf import HfCheckpoint, HfLoadPlan, HfSpec, _reader as reader_mod
from ttml.models.llama import Llama


# ---------------------------------------------------------------------------
# HfSpec / HfLoadPlan validation & immutability
# ---------------------------------------------------------------------------


def test_hf_spec_and_load_plan_validate_and_freeze_all_fields(expect_error):
    r = WeightRule.one_to_one("p", "w", (4, 2))
    spec = HfSpec(
        rules=(r,),
        patch_hf_config=lambda c: None,
        canonical_name=lambda n: n,
        aliases={"a": "b"},
        ignored_key_suffixes=(".inv_freq",),
        tied_embeddings=("embed", "head"),
        prepare_load=lambda ckpt, names, sp: None,
        check_export=lambda: None,
    )

    def patcher(c):
        return None

    assert HfSpec((r,), patcher).patch_hf_config is patcher
    assert isinstance(hash(spec), int) and isinstance(hash(Llama.hf_spec(coverage_config())), int)
    with expect_error(TypeError, "check_export must be callable or None"):
        HfSpec(rules=(r,), check_export="bad")  # type: ignore[arg-type]
    with expect_error(TypeError, "does not support item assignment"):
        spec.aliases["x"] = "y"  # type: ignore[index]

    plan = HfLoadPlan(rules=(r,), aliases={"h": "e"}, allow_row_padding=["p"], slice_rows=["p"])
    assert plan.allow_row_padding == ("p",) and plan.slice_rows == ("p",)
    assert isinstance(hash(plan), int)
    with expect_error(TypeError, "does not support item assignment"):
        plan.aliases["x"] = "y"  # type: ignore[index]

    with expect_error(TypeError, "canonical_name must be callable"):
        HfSpec(rules=(r,), canonical_name="bad")
    with expect_error(TypeError, "aliases must be a mapping"):
        HfSpec(rules=(r,), aliases=["a"])
    with expect_error(ValueError, "must be non-empty"):
        HfSpec(rules=(r,), aliases={"a": ""})
    for bad_suffixes in (".inv_freq", {".inv_freq": False}, memoryview(b"")):
        with expect_error(TypeError, "ignored_key_suffixes must be an iterable"):
            HfSpec(rules=(r,), ignored_key_suffixes=bad_suffixes)
    with expect_error(TypeError, "tied_embeddings must be a"):
        HfSpec(rules=(r,), tied_embeddings=memoryview(b"ab"))
    with expect_error(ValueError, "length 2"):
        HfSpec(rules=(r,), tied_embeddings=("only_one",))
    with expect_error(ValueError, "must differ"):
        HfSpec(rules=(r,), tied_embeddings=("embed", "embed"))
    with expect_error(TypeError, "prepare_load must be callable"):
        HfSpec(rules=(r,), prepare_load="bad")
    for bad_pad in ({"p": False}, memoryview(b"")):
        with expect_error(TypeError, "iterable of parameter names"):
            HfLoadPlan(allow_row_padding=bad_pad)
    for bad_slice in ({"p": 4}, "p", memoryview(b"")):
        with expect_error(TypeError, "iterable of parameter names"):
            HfLoadPlan(slice_rows=bad_slice)


# ---------------------------------------------------------------------------
# Spec resolution, fail-closed checks, and pre-opened HfCheckpoint
# ---------------------------------------------------------------------------


def test_hf_load_fails_closed_without_hf_spec(tmp_path, monkeypatch, expect_error):
    w = np.arange(8, dtype=np.float32).reshape(4, 2)
    save_checkpoint(tmp_path, {"raw_w": w})
    stub = stub_canonical_model(monkeypatch, {"p1": (1, 1, 4, 2)}, has_hf_spec=False)
    with expect_error(TypeError, "does not define hf_spec"):
        hf_format.load(stub.model, tmp_path)
    assert stub.reshard_calls[0] == 0


def test_hf_load_populates_load_result_and_open_checkpoint_stays_open(tmp_path, monkeypatch, expect_error):
    w = np.arange(8, dtype=np.float32).reshape(4, 2)
    save_checkpoint(tmp_path, {"raw_w": w, "extra.weight": w, "layer.rotary_emb.inv_freq": w})
    spec = HfSpec(
        rules=(WeightRule.one_to_one("p1", "w", (4, 2)),),
        canonical_name=lambda n: n.removeprefix("raw_"),
        ignored_key_suffixes=("rotary_emb.inv_freq",),
    )
    stub = stub_canonical_model(monkeypatch, {"p1": (1, 1, 4, 2), "p_unused": (1, 1, 4, 2)}, spec_fn=lambda _n: spec)
    res = hf_format.load(stub.model, tmp_path)
    assert res.loaded == ("p1",) and res.left_at_init == ("p_unused",) and res.unused == ("extra.weight",)
    assert "Loaded 1 parameters." in str(res)
    assert "parameters the spec does not map (kept as they were):" in str(res)
    assert "p_unused" in str(res) and "extra.weight" in str(res)
    assert np.array_equal(stub.placed["p1"].reshape(4, 2), w)

    with HfCheckpoint(tmp_path, canonical_name=lambda n: n.removeprefix("raw_")) as ckpt:
        with expect_error(ValueError, "canonical_name cannot be passed"):
            hf_format.load(stub.model, ckpt, canonical_name=lambda n: n)
        res2 = hf_format.load(stub.model, ckpt)
        assert res2.loaded == ("p1",) and np.array_equal(ckpt["w"], w)
    with expect_error(TypeError, "allowed_dtypes must be an iterable"):
        HfCheckpoint(tmp_path, allowed_dtypes=memoryview(b""))


def test_hf_load_explicit_spec_forms_and_prepare_load_rules_override(tmp_path, monkeypatch, expect_error):
    w = np.arange(8, dtype=np.float32).reshape(4, 2)
    save_checkpoint(tmp_path, {"raw_w": w})
    spec = HfSpec(
        rules=(WeightRule.one_to_one("p1", "w", (4, 2)),),
        canonical_name=lambda n: n.removeprefix("raw_"),
    )
    model_with_spec = stub_canonical_model(
        monkeypatch, {"p1": (1, 1, 4, 2), "p_unused": (1, 1, 4, 2)}, spec_fn=lambda _n: spec
    ).model
    no_spec = stub_canonical_model(monkeypatch, {"p1": (1, 1, 4, 2), "p_unused": (1, 1, 4, 2)}, has_hf_spec=False).model

    assert hf_format.load(no_spec, tmp_path, spec=(type(model_with_spec), model_with_spec.config)).loaded == ("p1",)
    assert hf_format.load(no_spec, tmp_path, spec=lambda _names: spec).loaded == ("p1",)
    assert hf_format.load(
        no_spec,
        tmp_path,
        spec=HfSpec(rules=(WeightRule.one_to_one("p1", "w", (4, 2)),)),
        canonical_name=lambda n: n.removeprefix("raw_"),
    ).loaded == ("p1",)
    with expect_error(TypeError, "pass \\(StubModel, config\\)"):
        hf_format.load(no_spec, tmp_path, spec=type(model_with_spec))
    with expect_error(TypeError, "canonical_name must be callable"):
        hf_format.load(model_with_spec, tmp_path, canonical_name="bad")
    bad_plan_spec = HfSpec(rules=(WeightRule.one_to_one("p1", "w", (4, 2)),), prepare_load=lambda *_: "bad")
    with expect_error(TypeError, "must return an HfLoadPlan or None"):
        hf_format.load(no_spec, tmp_path, spec=bad_plan_spec)
    override_rules_spec = HfSpec(
        rules=(WeightRule.one_to_one("p_unused", "raw_w", (4, 2)),),
        prepare_load=lambda *_: HfLoadPlan(rules=(WeightRule.one_to_one("p1", "raw_w", (4, 2)),)),
    )
    assert hf_format.load(model_with_spec, tmp_path, spec=override_rules_spec).loaded == ("p1",)


def test_hf_load_slice_rows_allow_row_padding_and_fused_layout_guards(tmp_path, monkeypatch, expect_error):
    save_checkpoint(
        tmp_path,
        {
            "v1d": np.ones(4, np.float32),
            "short2d": np.ones((2, 2), np.float32),
            "badcol2d": np.ones((6, 3), np.float32),
            "tr2d": np.ones((2, 4), np.float32),
            "s3d": np.ones((1, 4, 2), np.float32),
            "f0": np.ones((2, 2), np.float32),
            "f1": np.ones((2, 2), np.float32),
        },
    )
    m_g = stub_canonical_model(
        monkeypatch,
        {
            "p1d": (1, 1, 1, 4),
            "p2d": (1, 1, 4, 2),
            "ptr": (1, 1, 4, 2),
            "pcol": (1, 1, 4, 2),
            "pfused": (1, 1, 4, 2),
        },
        has_hf_spec=False,
    ).model
    g_spec = HfSpec(
        rules=(
            WeightRule.one_to_one("p1d", "v1d", (4,)),
            WeightRule.one_to_one("p2d", "short2d", (4, 2)),
            WeightRule.one_to_one("ptr", "tr2d", (2, 4), transforms=(Transpose(),)),
            WeightRule.one_to_one("pcol", "badcol2d", (4, 2)),
            WeightRule.fuse("pfused", (TensorRef("f0", (2, 2)), TensorRef("f1", (2, 2)))),
        )
    )
    for target in ("p1d", "ptr", "pfused"):
        with expect_error(ValueError, "1-to-1 untransformed 2-D"):
            hf_format.load(m_g, tmp_path, spec=g_spec, slice_rows=(target,))
    with expect_error(RuntimeError, r"implies \[>= 4, 2\]"):
        hf_format.load(m_g, tmp_path, spec=g_spec, slice_rows=("p2d",))
    with expect_error(RuntimeError, r"badcol2d: has shape \[6, 3\]; the model's config implies \[>= 4, 2\]"):
        hf_format.load(
            m_g, tmp_path, spec=HfSpec(rules=(WeightRule.one_to_one("pcol", "badcol2d", (4, 2)),)), slice_rows=("pcol",)
        )
    with expect_error(ValueError, "supports only 2-D"):
        hf_format.load(m_g, tmp_path, spec=g_spec, allow_row_padding=("p1d",))

    # stack_dim0 single-ref rule changes rank (2-D <-> 3-D) and must be refused by slice_rows before placement.
    stack_stub = stub_canonical_model(monkeypatch, {"p2d": (1, 1, 4, 2)}, has_hf_spec=False)
    stack_rule = WeightRule(
        ttml=GroupLayout((TensorRef("p2d", (4, 2)),), "stack_dim0"),
        target=GroupLayout((TensorRef("s3d", (1, 4, 2)),), "single"),
    )
    with expect_error(ValueError, "1-to-1 untransformed 2-D"):
        hf_format.load(stack_stub.model, tmp_path, spec=HfSpec(rules=(stack_rule,)), slice_rows=("p2d",))
    assert stack_stub.reshard_calls[0] == 0

    # check_fused_layout refusal runs after reshard and BEFORE clearing _cached_shards or writing.
    fused_stub = stub_canonical_model(
        monkeypatch,
        {"pfused": (1, 1, 4, 2)},
        tp_splits={"pfused": (1, 1, 2, 1)},
        transforms={"pfused": dcp.Identity()},
        has_hf_spec=False,
    )
    fused_spec = HfSpec(rules=(WeightRule.fuse("pfused", (TensorRef("f0", (2, 2)), TensorRef("f1", (2, 2)))),))
    with expect_error(ValueError, "fused_segments and the model's HF spec disagree"):
        hf_format.load(fused_stub.model, tmp_path, spec=fused_spec)
    assert fused_stub.reshard_calls[0] == 1 and fused_stub.cached_shards and not fused_stub.placed


# ---------------------------------------------------------------------------
# Rules (N->1 split, N<->M repack), aliases/padding/slicing, tying, validation, numerics
# ---------------------------------------------------------------------------


def test_loads_n_to_1_split_rule_and_nm_repack_through_hf_load(tmp_path, monkeypatch):
    rng = np.random.default_rng(13)
    q_hf = rng.standard_normal((8, 4)).astype(np.float32)
    k_hf = rng.standard_normal((4, 4)).astype(np.float32)
    v_hf = rng.standard_normal((4, 4)).astype(np.float32)
    save_checkpoint(tmp_path, {"model.qkv.weight": np.concatenate([q_hf, k_hf, v_hf], axis=0)})

    split_spec = HfSpec(
        rules=(
            WeightRule.split(
                (
                    TensorRef("tt/q", (8, 4), transforms=(RopePermute(2),)),
                    TensorRef("tt/k", (4, 4), transforms=(RopePermute(1),)),
                    TensorRef("tt/v", (4, 4)),
                ),
                "model.qkv.weight",
            ),
        )
    )
    stub = stub_canonical_model(
        monkeypatch,
        {"tt/q": (1, 1, 8, 4), "tt/k": (1, 1, 4, 4), "tt/v": (1, 1, 4, 4)},
        spec_fn=lambda _n: split_spec,
    )
    res = hf_format.load(stub.model, tmp_path)
    assert res.loaded == ("tt/q", "tt/k", "tt/v") and res.left_at_init == () and res.unused == ()
    assert np.array_equal(stub.placed["tt/q"].reshape(8, 4), unpermute_proj_rows(q_hf, 2))
    assert np.array_equal(stub.placed["tt/k"].reshape(4, 4), unpermute_proj_rows(k_hf, 1))
    assert np.array_equal(stub.placed["tt/v"].reshape(4, 4), v_hf)

    nm_dir = tmp_path / "nm"
    nm_dir.mkdir()
    save_checkpoint(nm_dir, {"q.w": q_hf, "k.w": k_hf, "v.w": v_hf})
    nm_spec = HfSpec(
        rules=(
            WeightRule(
                ttml=GroupLayout((TensorRef("tt/q", (8, 4)), TensorRef("tt/kv", (8, 4))), "concat_rows"),
                target=GroupLayout(
                    (
                        TensorRef("q.w", (8, 4), transforms=(RopePermute(2),)),
                        TensorRef("k.w", (4, 4), transforms=(RopePermute(1),)),
                        TensorRef("v.w", (4, 4)),
                    ),
                    "concat_rows",
                ),
            ),
        )
    )
    nm_stub = stub_canonical_model(
        monkeypatch, {"tt/q": (1, 1, 8, 4), "tt/kv": (1, 1, 8, 4)}, spec_fn=lambda _n: nm_spec
    )
    nm_res = hf_format.load(nm_stub.model, nm_dir)
    assert nm_res.loaded == ("tt/q", "tt/kv") and nm_res.unused == ()
    assert np.array_equal(nm_stub.placed["tt/q"].reshape(8, 4), unpermute_proj_rows(q_hf, 2))
    assert np.array_equal(
        nm_stub.placed["tt/kv"].reshape(8, 4), np.concatenate([unpermute_proj_rows(k_hf, 1), v_hf], axis=0)
    )


def test_aliases_allow_row_padding_slice_rows_and_prepare_load_precedence(tmp_path, monkeypatch, expect_error):
    w_emb = np.arange(12, dtype=np.float32).reshape(6, 2)
    w_pos = np.arange(20, dtype=np.float32).reshape(10, 2)
    save_checkpoint(tmp_path, {"embed": w_emb, "wpe": w_pos})

    plan_wins_spec = HfSpec(
        rules=(
            WeightRule.one_to_one("emb", "embed", (6, 2)),
            WeightRule.one_to_one("head", "lm_head", (6, 2)),
            WeightRule.one_to_one("pos", "wpe", (4, 2)),
        ),
        aliases={"lm_head": "nonexistent_spec_alias"},
        prepare_load=lambda ckpt, names, sp: HfLoadPlan(
            aliases={"lm_head": "embed"},
            allow_row_padding=("emb", "head"),
            slice_rows=("pos",),
        ),
    )
    stub = stub_canonical_model(
        monkeypatch,
        {"emb": (1, 1, 8, 2), "head": (1, 1, 8, 2), "pos": (1, 1, 4, 2)},
        spec_fn=lambda _n: plan_wins_spec,
    )
    res = hf_format.load(stub.model, tmp_path)
    assert set(res.loaded) == {"emb", "head", "pos"}
    assert np.array_equal(stub.placed["emb"].reshape(8, 2)[:6], w_emb) and np.all(
        stub.placed["emb"].reshape(8, 2)[6:] == 0.0
    )
    assert np.array_equal(stub.placed["head"].reshape(8, 2)[:6], w_emb) and np.all(
        stub.placed["head"].reshape(8, 2)[6:] == 0.0
    )
    assert np.array_equal(stub.placed["pos"].reshape(4, 2), w_pos[:4])

    base_spec = HfSpec(
        rules=plan_wins_spec.rules,
        aliases={"lm_head": "nonexistent_spec_alias"},
        prepare_load=lambda ckpt, names, sp: HfLoadPlan(
            aliases={"lm_head": "nonexistent_plan_alias"},
            allow_row_padding=("emb", "head"),
            slice_rows=("pos",),
        ),
    )
    stub2 = stub_canonical_model(
        monkeypatch, {"emb": (1, 1, 8, 2), "head": (1, 1, 8, 2), "pos": (1, 1, 4, 2)}, spec_fn=lambda _n: base_spec
    )
    res2 = hf_format.load(stub2.model, tmp_path, aliases={"lm_head": "embed"})
    assert set(res2.loaded) == {"emb", "head", "pos"} and np.array_equal(stub2.placed["head"].reshape(8, 2)[:6], w_emb)

    stub2.reshard_calls[0] = 0
    with expect_error(RuntimeError, "the model's config implies"):
        hf_format.load(stub2.model, tmp_path, aliases={"lm_head": "embed"}, slice_rows=())
    assert stub2.reshard_calls[0] == 0

    with expect_error(RuntimeError, "canonical shape"):
        hf_format.load(stub2.model, tmp_path, aliases={"lm_head": "embed"}, allow_row_padding=())

    stub2.reshard_calls[0] = 0
    with expect_error(ValueError, "slice_rows names a parameter not in spec"):
        hf_format.load(stub2.model, tmp_path, aliases={"lm_head": "embed"}, slice_rows=("no_such_param",))
    with expect_error(ValueError, "allow_row_padding names a parameter not in spec"):
        hf_format.load(stub2.model, tmp_path, aliases={"lm_head": "embed"}, allow_row_padding=("no_such_param",))
    assert stub2.reshard_calls[0] == 0


def test_tied_parameter_aliases_and_duplicate_tied_refusal(tmp_path, monkeypatch, expect_error):
    emb = np.arange(8, dtype=np.float32).reshape(4, 2)
    save_checkpoint(tmp_path, {"model.embed_tokens.weight": emb, "lm_head.weight": emb})

    alias_spec = HfSpec(rules=(WeightRule.one_to_one("fc/weight", "model.embed_tokens.weight", (4, 2)),))
    stub = stub_canonical_model(
        monkeypatch,
        {"tok_emb/weight": (1, 1, 4, 2)},
        tied_aliases={"tok_emb/weight": ("fc/weight",)},
        spec_fn=lambda _n: alias_spec,
    )
    res = hf_format.load(stub.model, tmp_path)
    assert res.loaded == ("tok_emb/weight",) and np.array_equal(stub.placed["tok_emb/weight"].reshape(4, 2), emb)

    dup_spec = HfSpec(
        rules=(
            WeightRule.one_to_one("tok_emb/weight", "model.embed_tokens.weight", (4, 2)),
            WeightRule.one_to_one("fc/weight", "lm_head.weight", (4, 2)),
        )
    )
    with expect_error(ValueError, "map the same tied parameter"):
        hf_format.load(stub.model, tmp_path, spec=dup_spec)


def test_validation_errors_reshard_ordering_and_write_nothing(tmp_path, monkeypatch, expect_error):
    save_checkpoint(tmp_path, {"a": np.zeros((4, 2), np.int8)})
    spec = HfSpec(rules=(WeightRule.one_to_one("p1", "a", (4, 2)),))
    stub = stub_canonical_model(monkeypatch, {"p1": (1, 1, 4, 2)}, spec_fn=lambda _n: spec)
    with HfCheckpoint(tmp_path, allowed_dtypes=None) as ckpt:
        with expect_error(RuntimeError, "stored as I8"):
            hf_format.load(stub.model, ckpt)
    assert stub.reshard_calls[0] == 0 and stub.cached_shards and not stub.placed

    d_tied_i8 = tmp_path / "tied_i8"
    d_tied_i8.mkdir()
    save_checkpoint(d_tied_i8, {"embed": np.ones((4, 2), np.float32), "head": np.zeros((4, 2), np.int8)})
    tied_i8_spec = HfSpec(rules=(WeightRule.one_to_one("p1", "embed", (4, 2)),), tied_embeddings=("embed", "head"))
    with HfCheckpoint(d_tied_i8, allowed_dtypes=None) as ckpt:
        with expect_error(RuntimeError, "stored as I8"):
            hf_format.load(stub.model, ckpt, spec=tied_i8_spec)
    assert stub.reshard_calls[0] == 0 and stub.cached_shards and not stub.placed

    d_fused_i8 = tmp_path / "fused_i8"
    d_fused_i8.mkdir()
    save_checkpoint(d_fused_i8, {"f0": np.ones((2, 2), np.float32), "f1": np.zeros((2, 2), np.int8)})
    fused_i8_spec = HfSpec(rules=(WeightRule.fuse("p1", (TensorRef("f0", (2, 2)), TensorRef("f1", (2, 2)))),))
    with HfCheckpoint(d_fused_i8, allowed_dtypes=None) as ckpt:
        with expect_error(RuntimeError, "stored as I8"):
            hf_format.load(stub.model, ckpt, spec=fused_i8_spec)
    assert stub.reshard_calls[0] == 0 and stub.cached_shards and not stub.placed

    unknown_param_spec = HfSpec(rules=(WeightRule.one_to_one("no_such_param", "a", (4, 2)),))
    with expect_error(RuntimeError, "the spec maps parameters the model does not have"):
        hf_format.load(stub.model, tmp_path, spec=unknown_param_spec)
    assert stub.reshard_calls[0] == 0 and stub.cached_shards and not stub.placed

    d_alias_prio = tmp_path / "alias_prio"
    d_alias_prio.mkdir()
    save_checkpoint(
        d_alias_prio, {"direct": np.full((6, 2), 7.0, np.float32), "fallback": np.full((6, 2), 9.0, np.float32)}
    )
    ap_stub = stub_canonical_model(
        monkeypatch, {"emb": (1, 1, 8, 2)}, tied_aliases={"emb": ("head_alias",)}, has_hf_spec=False
    )
    ap_spec = HfSpec(rules=(WeightRule.one_to_one("emb", "direct", (4, 2)),), aliases={"direct": "fallback"})
    hf_format.load(
        ap_stub.model, d_alias_prio, spec=ap_spec, allow_row_padding=("head_alias",), slice_rows=("head_alias",)
    )
    assert np.all(ap_stub.placed["emb"].reshape(8, 2)[:4] == 7.0) and np.all(
        ap_stub.placed["emb"].reshape(8, 2)[4:] == 0.0
    )

    d_f32 = tmp_path / "f32"
    d_f32.mkdir()
    save_checkpoint(d_f32, {"a": np.ones((4, 2), np.float32)})
    i32_stub = stub_canonical_model(monkeypatch, {"p1": (1, 1, 4, 2)}, dtypes={"p1": "I32"}, spec_fn=lambda _n: spec)
    with expect_error(ValueError, "supports BF16, F32 parameters, not I32"):
        hf_format.load(i32_stub.model, d_f32)
    assert i32_stub.reshard_calls[0] == 1 and i32_stub.cached_shards and not i32_stub.placed


def test_numerics_overflow_nonfinite_and_partial_failure_advice(tmp_path, monkeypatch, expect_error):
    d_ovf = tmp_path / "ovf"
    d_ovf.mkdir()
    save_checkpoint(d_ovf, {"w": np.full((4, 2), 3.4e38, dtype=np.float32)})
    spec = HfSpec(rules=(WeightRule.one_to_one("p1", "w", (4, 2)),))
    stub = stub_canonical_model(monkeypatch, {"p1": (1, 1, 4, 2)}, dtypes={"p1": "BF16"}, spec_fn=lambda _n: spec)
    with expect_error(dcp.DtypeMismatchError, "overflows"):
        hf_format.load(stub.model, d_ovf)

    d_part = tmp_path / "part"
    d_part.mkdir()
    save_checkpoint(d_part, {"a": np.ones((4, 2), np.float32), "b": np.full((4, 2), np.nan, np.float32)})
    spec2 = HfSpec(rules=(WeightRule.one_to_one("p1", "a", (4, 2)), WeightRule.one_to_one("p2", "b", (4, 2))))
    stub2 = stub_canonical_model(monkeypatch, {"p1": (1, 1, 4, 2), "p2": (1, 1, 4, 2)}, spec_fn=lambda _n: spec2)
    with expect_error(dcp.CheckpointError, "hf.load failed at p2 after 1 of 2 parameters were loaded"):
        hf_format.load(stub2.model, d_part)
    assert set(stub2.placed) == {"p1"}


# ---------------------------------------------------------------------------
# Multi-rank loopback coordination (split into per-scenario tests)
# ---------------------------------------------------------------------------


@pytest.fixture
def multirank_hf_env(tmp_path, monkeypatch):
    """Two-rank in-process Group harness wired to a 2-parameter stub model and two distinct checkpoints."""
    d1, d2 = tmp_path / "d1", tmp_path / "d2"
    d1.mkdir()
    d2.mkdir()
    a = np.ones((4, 2), np.float32)
    b = np.full((4, 2), 2.0, np.float32)
    save_checkpoint(d1, {"a": a, "b": b})
    save_checkpoint(d2, {"a": a, "b": b * 3.0})

    spec = HfSpec(rules=(WeightRule.one_to_one("p1", "a", (4, 2)), WeightRule.one_to_one("p2", "b", (4, 2))))
    stub = stub_canonical_model(
        monkeypatch,
        {"p1": (1, 1, 4, 2), "p2": (1, 1, 4, 2)},
        spec_fn=lambda _n: spec,
        place_fn=lambda lt, shards, dev, loc: None,
    )
    tls = threading.local()
    reshards = [0, 0]

    monkeypatch.setattr(
        canonical_mod,
        "current_group",
        lambda ranks=None: Group(LoopbackTransport(tls.rank), (tls.rank,), tls.group.size)
        if ranks == [tls.rank]
        else tls.group,
    )
    monkeypatch.setattr(canonical_mod, "mesh_holding", lambda: (0, 1, 1))
    monkeypatch.setattr(
        canonical_mod,
        "reshard_fsdp_modules",
        lambda _m: (reshards.__setitem__(tls.rank, reshards[tls.rank] + 1), [])[1],
    )

    def run_two(dirs):
        def body(group, _fake):
            tls.rank = group.rank
            tls.group = group
            return hf_format.load(stub.model, dirs[group.rank])

        return run_ranks(2, body)

    return SimpleNamespace(
        d1=d1, d2=d2, a=a, b=b, model=stub.model, tls=tls, reshards=reshards, run_two=run_two, tmp_path=tmp_path
    )


def test_multirank_hf_load_happy_path_and_symlink_agreement(multirank_hf_env):
    env = multirank_hf_env
    ok_res, ok_err = env.run_two([env.d1, env.d1])
    assert not ok_err and all(val.loaded == ("p1", "p2") for val in ok_res.values()), (ok_res, ok_err)

    d1_copy = env.tmp_path / "d1_copy"
    d1_copy.mkdir()
    save_checkpoint(d1_copy, {"a": env.a, "b": env.b})
    link_dir = env.tmp_path / "host_link"
    link_dir.symlink_to(env.d1)
    with HfCheckpoint(link_dir) as c_link:
        assert c_link._directory == str(link_dir)

    def symlink_same_logical(group, _fake):
        env.tls.rank = group.rank
        env.tls.group = group
        with HfCheckpoint(env.d1 if group.rank == 0 else d1_copy) as ckpt:
            ckpt._directory = str(link_dir)
            return hf_format.load(env.model, ckpt)

    sym_res, sym_err = run_ranks(2, symlink_same_logical)
    assert not sym_err and all(val.loaded == ("p1", "p2") for val in sym_res.values()), (sym_res, sym_err)


def test_multirank_hf_load_directory_disagreement_stops_before_reshard(multirank_hf_env):
    env = multirank_hf_env
    _, dis_err = env.run_two([env.d1, env.d2])
    assert set(dis_err) == {0, 1} and all(
        isinstance(v, dcp.CheckpointError) and "the HF checkpoint and load options" in str(v) for v in dis_err.values()
    ), dis_err
    assert env.reshards == [0, 0]


def test_multirank_hf_load_same_path_divergent_bytes_caught_by_crc(multirank_hf_env):
    env = multirank_hf_env

    def same_path_diff_bytes(group, _fake):
        env.tls.rank = group.rank
        env.tls.group = group
        with HfCheckpoint(env.d1 if group.rank == 0 else env.d2) as ckpt:
            ckpt._directory = "/shared/logical/ckpt"
            return hf_format.load(env.model, ckpt)

    _, crc_err = run_ranks(2, same_path_diff_bytes)
    assert set(crc_err) == {0, 1} and all(
        isinstance(v, dcp.CheckpointError) and "streamed tensor contents" in str(v) for v in crc_err.values()
    ), crc_err


def test_multirank_hf_load_transform_signatures_and_custom_transform_crc_backstop(multirank_hf_env):
    env = multirank_hf_env

    # Built-in transforms sign their fields; distinct named CustomTransform functions sign distinct qualnames.
    r_rope_2 = WeightRule.one_to_one("p1", "a", (8, 2), transforms=(RopePermute(2),))
    r_rope_4 = WeightRule.one_to_one("p1", "a", (8, 2), transforms=(RopePermute(4),))
    assert reader_mod._rule_agreement_sig(r_rope_2) != reader_mod._rule_agreement_sig(r_rope_4)
    assert reader_mod._transform_sig(AddOffset(1.0)) != reader_mod._transform_sig(AddOffset(2.0))
    assert reader_mod._transform_sig(Transpose()) == ("Transpose", [])

    def fn_a(x):
        return x * 2.0

    def fn_b(x):
        return x * 3.0

    r_fn_a = WeightRule.one_to_one("p1", "a", (4, 2), transforms=(CustomTransform(fn_a, fn_a),))
    r_fn_b = WeightRule.one_to_one("p1", "a", (4, 2), transforms=(CustomTransform(fn_b, fn_b),))
    assert reader_mod._rule_agreement_sig(r_fn_a) != reader_mod._rule_agreement_sig(r_fn_b)
    assert "0x" not in str(reader_mod._rule_agreement_sig(r_fn_a))

    # Non-dataclass TensorTransform, dataclass TensorTransform holding a callable, and dataclass subclass of a built-in
    # transform holding a non-JSON-serializable field all work on 1-rank & 2-rank hf.load.
    class _PlainTransform(TensorTransform):
        def forward_shape(self, shape):
            return shape

        def inverse_shape(self, shape):
            return shape

        def forward_np(self, x):
            return x

        def inverse_np(self, x):
            return x

    @dataclasses.dataclass(frozen=True)
    class _DcTransform(TensorTransform):
        fn: object

        def forward_shape(self, shape):
            return shape

        def inverse_shape(self, shape):
            return shape

        def forward_np(self, x):
            return self.fn(x)

        def inverse_np(self, x):
            return self.fn(x)

    @dataclasses.dataclass(frozen=True)
    class _SubAddOffset(AddOffset):
        fn: object = fn_a

    assert reader_mod._transform_sig(_PlainTransform()) == reader_mod._transform_sig(_PlainTransform())
    assert "0x" not in str(reader_mod._transform_sig(_DcTransform(fn_a)))
    assert reader_mod._transform_sig(_SubAddOffset(1.0, fn_a)) == (
        _SubAddOffset.__module__,
        _SubAddOffset.__qualname__,
    )

    def run_custom_subclass(tr, n_ranks):
        def body(group, _fake):
            env.tls.rank = group.rank
            env.tls.group = group
            spec = HfSpec(
                rules=(
                    WeightRule.one_to_one("p1", "a", (4, 2), transforms=(tr,)),
                    WeightRule.one_to_one("p2", "b", (4, 2)),
                )
            )
            return hf_format.load(env.model, env.d1, spec=spec)

        return run_ranks(n_ranks, body)

    for tr in (_PlainTransform(), _DcTransform(fn_a), _SubAddOffset(1.0, fn_a)):
        for n_ranks in (1, 2):
            ok_res, ok_err = run_custom_subclass(tr, n_ranks)
            assert not ok_err and all(val.loaded == ("p1", "p2") for val in ok_res.values()), (ok_res, ok_err)

    # Divergent CustomTransform closure values (same type/qualname) are caught by post-placement CRC32.
    @dataclasses.dataclass(frozen=True)
    class _CallableScale:
        factor: float

        def __call__(self, x):
            return x * self.factor

        def inv(self, x):
            return x / self.factor

    def run_divergent_custom(group, _fake):
        env.tls.rank = group.rank
        env.tls.group = group
        sc = _CallableScale(2.0 if group.rank == 0 else 3.0)
        ct_spec = HfSpec(
            rules=(
                WeightRule.one_to_one("p1", "a", (4, 2), transforms=(CustomTransform(sc, sc.inv),)),
                WeightRule.one_to_one("p2", "b", (4, 2)),
            )
        )
        return hf_format.load(env.model, env.d1, spec=ct_spec)

    _, div_err = run_ranks(2, run_divergent_custom)
    assert set(div_err) == {0, 1} and all(
        isinstance(v, dcp.CheckpointError) and "streamed tensor contents" in str(v) for v in div_err.values()
    ), div_err


def test_check_canonical_shape_3d_stacked_refuses_leading_ones(expect_error):
    check_canonical_shape("s", (8, 64, 128), (8, 1, 64, 128))
    with expect_error(RuntimeError, "does not match expected stacked"):
        check_canonical_shape("s", (8, 64, 128), (1, 8, 64, 128))
    with expect_error(RuntimeError, "does not match expected stacked"):
        check_canonical_shape("s", (8, 64, 128), (1, 1, 8, 64, 128))


def test_multirank_hf_load_prepare_failure_and_mid_placement_partial_note(multirank_hf_env, monkeypatch):
    env = multirank_hf_env
    _, phase_err = env.run_two([env.d1, env.tmp_path / "missing_rank1"])
    assert set(phase_err) == {0, 1} and all(
        isinstance(v, dcp.CheckpointError) and "FileNotFoundError" in str(v) for v in phase_err.values()
    ), phase_err
    assert env.reshards == [0, 0]

    def fail_rank1_p2(lt, shards, dev, loc):
        if env.tls.rank == 1 and lt.key == "model/p2":
            raise RuntimeError("rank1 device fault")

    monkeypatch.setattr(canonical_mod, "_place", fail_rank1_p2)
    _, part_err = env.run_two([env.d1, env.d1])
    assert set(part_err) == {0, 1} and all(
        isinstance(v, dcp.CheckpointError)
        and "hf.load failed at p2 after 1 of 2 parameters were loaded" in str(v)
        and "rank 0 had loaded 2 of 2 parameters" in str(v)
        for v in part_err.values()
    ), part_err


def test_multirank_hf_load_single_rank_subset_does_not_block_peer(multirank_hf_env):
    """GRPO remote-rollout regression: rank 0 loads with ``ranks=[0]`` while rank 1 never calls load."""
    env = multirank_hf_env

    def grpo_remote_rollout(group, _fake):
        env.tls.rank = group.rank
        env.tls.group = group
        if group.rank == 0:
            res = hf_format.load(env.model, env.d1, ranks=[0])
            group.transport.send_bytes(b"ready", 1)
            return res.loaded
        return group.transport.recv_bytes(5, 0)

    grpo_res, grpo_err = run_ranks(2, grpo_remote_rollout)
    assert not grpo_err and grpo_res == {0: ("p1", "p2"), 1: b"ready"}, (grpo_res, grpo_err)


# ---------------------------------------------------------------------------
# Shared formats.hf helpers: coverage, embedding_rules, check_export, RoPE & field sync
# ---------------------------------------------------------------------------


def test_check_parameter_coverage_and_embedding_rules(expect_error):
    from ttml.formats.hf import check_parameter_coverage, embedding_rules

    tied = embedding_rules("M", {"M/tok_emb/weight"}, vocab_size=32, hidden_size=16, tied=True)
    assert len(tied) == 1 and tied[0].ttml.tensors[0].name == "M/tok_emb/weight"
    tied_fc = embedding_rules("M", {"M/fc/weight"}, vocab_size=32, hidden_size=16, tied=True)
    assert tied_fc[0].ttml.tensors[0].name == "M/fc/weight"
    untied = embedding_rules("M", None, vocab_size=32, hidden_size=16, tied=False)
    assert [r.ttml.tensors[0].name for r in untied] == ["M/tok_emb/weight", "M/fc/weight"]

    r = WeightRule.one_to_one("M/w", "w", (4, 2))
    check_parameter_coverage(["M/w", "M/b"], [r], model_name="Stub", exempt=("M/b",))
    with expect_error(RuntimeError, "no rule feeds.*M/extra"):
        check_parameter_coverage(["M/w", "M/extra"], [r], model_name="Stub")
    with expect_error(RuntimeError, "no such parameter.*M/w"):
        check_parameter_coverage(["M/other"], [r], model_name="Stub")
    with expect_error(TypeError, "model_name must be str"):
        check_parameter_coverage(["M/w"], [r], model_name=123)  # type: ignore[arg-type]
    with expect_error(ValueError, "non-empty str"):
        check_parameter_coverage(["M/w"], [r], model_name="  ")
    with expect_error(TypeError, "exempt"):
        check_parameter_coverage(["M/w", "M/b"], [r], model_name="Stub", exempt="M/b")


def test_is_positive_finite():
    from ttml.common.utils import is_positive_finite

    assert is_positive_finite(1) and is_positive_finite(1.5)
    assert is_positive_finite(np.float32(1e-6)) and is_positive_finite(np.int64(1000000))
    for bad_num in (True, False, np.bool_(True), 0, -1, float("nan"), float("inf"), float("-inf"), 10**400, "1"):
        assert not is_positive_finite(bad_num), f"expected False for {bad_num!r}"


def test_parse_rope_config_valid():
    from ttml.formats.hf import parse_rope_config

    assert parse_rope_config({"rope_theta": 500000.0}, default_theta=10000.0) == (500000.0, None)
    assert parse_rope_config({"rope_theta": np.float32(500000.0)}) == (500000.0, None)
    assert parse_rope_config({}, default_theta=1000000.0) == (1000000.0, None)
    assert parse_rope_config({"rope_theta": 250000.0, "rope_parameters": {"rope_type": None, "rope_theta": None}}) == (
        250000.0,
        None,
    )
    assert parse_rope_config(
        {"rope_theta": None, "rope_parameters": {"rope_type": "default", "rope_theta": None}},
        default_theta=1000000.0,
    ) == (1000000.0, None)
    assert parse_rope_config(
        {
            "rope_theta": 500000.0,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
            "rope_scaling": {"rope_type": "default"},
        }
    ) == (500000.0, None)
    theta, llama3 = parse_rope_config(
        {
            "rope_parameters": {
                "rope_type": "llama3",
                "rope_theta": 500000.0,
                "factor": 8.0,
                "original_max_position_embeddings": np.int64(8192),
            }
        }
    )
    assert theta == 500000.0 and llama3 == {
        "scaling_factor": 8.0,
        "original_context_length": 8192,
        "high_freq_factor": 4.0,
        "low_freq_factor": 1.0,
    }
    assert type(llama3["original_context_length"]) is int


@pytest.mark.parametrize(
    ("bad_cfg", "err_cls", "msg"),
    [
        ({"rope_parameters": "yarn"}, TypeError, "rope_parameters must be a mapping or None"),
        ({"rope_scaling": "yarn"}, TypeError, "rope_scaling must be a mapping or None"),
        ({"rope_parameters": {"rope_type": "yarn", "factor": 4.0}}, ValueError, "rope type 'yarn' is not supported"),
        ({"rope_parameters": {"rope_type": ""}}, ValueError, "rope type '' is not supported"),
        (
            {"rope_scaling": {"rope_type": "default", "type": "yarn", "factor": 4.0}},
            ValueError,
            "conflicting rope_type",
        ),
        ({"rope_scaling": {"rope_type": "default", "factor": 40.0}}, ValueError, "unrecognized rope scaling config"),
        ({"rope_scaling": {"factor": 4.0}}, ValueError, "unrecognized rope scaling config"),
        ({"rope_parameters": {"factor": 4.0}}, ValueError, "unrecognized rope scaling config"),
        (
            {"rope_parameters": {"full_attention": {"rope_type": "yarn"}}},
            ValueError,
            "unrecognized rope scaling config",
        ),
        (
            {
                "rope_parameters": {"rope_type": "default", "rope_theta": 1_000_000.0},
                "rope_scaling": {"rope_type": "yarn", "factor": 4.0},
            },
            ValueError,
            "rope type 'yarn' is not supported",
        ),
        (
            {"rope_scaling": {}, "rope_parameters": {"rope_type": "yarn", "rope_theta": 1_000_000.0, "factor": 4.0}},
            ValueError,
            "rope type 'yarn' is not supported",
        ),
        (
            {
                "rope_scaling": {
                    "rope_type": "llama3",
                    "factor": 8.0,
                    "original_max_position_embeddings": 8192,
                    "partial_rotary_factor": 0.5,
                }
            },
            ValueError,
            "unrecognized llama3 rope scaling keys",
        ),
        (
            {
                "rope_parameters": {
                    "rope_type": "llama3",
                    "factor": 8.0,
                    "original_max_position_embeddings": 8192,
                    "low_freq_factor": 4.0,
                    "high_freq_factor": 2.0,
                }
            },
            ValueError,
            "low_freq_factor < high_freq_factor",
        ),
        ({"rope_theta": 0.0}, ValueError, "rope_theta must be a finite positive"),
        ({"rope_theta": -1.0}, ValueError, "rope_theta must be a finite positive"),
        ({"rope_theta": True}, ValueError, "rope_theta must be a finite positive"),
        ({"rope_theta": float("inf")}, ValueError, "rope_theta must be a finite positive"),
        ({"rope_theta": 10**400}, ValueError, "rope_theta must be a finite positive"),
        ({"rope_scaling": {"rope_type": "llama3", "factor": 8.0}}, ValueError, "requires positive 'factor'"),
        (
            {"rope_scaling": {"rope_type": "llama3", "factor": 0.0, "original_max_position_embeddings": 8192}},
            ValueError,
            "requires positive 'factor'",
        ),
        (
            {"rope_scaling": {"rope_type": "llama3", "factor": False, "original_max_position_embeddings": 8192}},
            ValueError,
            "requires positive 'factor'",
        ),
        (
            {"rope_scaling": {"rope_type": "llama3", "factor": True, "original_max_position_embeddings": 8192}},
            ValueError,
            "requires positive 'factor'",
        ),
        (
            {"rope_scaling": {"rope_type": "llama3", "factor": float("nan"), "original_max_position_embeddings": 8192}},
            ValueError,
            "requires positive 'factor'",
        ),
        (
            {"rope_scaling": {"rope_type": "llama3", "factor": float("inf"), "original_max_position_embeddings": 8192}},
            ValueError,
            "requires positive 'factor'",
        ),
        (
            {"rope_scaling": {"rope_type": "llama3", "factor": 8.0, "original_max_position_embeddings": 0}},
            ValueError,
            "requires positive 'factor'",
        ),
        (
            {"rope_scaling": {"rope_type": "llama3", "factor": 8.0, "original_max_position_embeddings": True}},
            ValueError,
            "requires positive 'factor'",
        ),
    ],
)
def test_parse_rope_config_rejects_invalid(expect_error, bad_cfg, err_cls, msg):
    from ttml.formats.hf import parse_rope_config

    with expect_error(err_cls, msg):
        parse_rope_config(bad_cfg)


def test_sync_rope_config_hardening():
    from ttml.formats.hf import parse_rope_config, sync_rope_config

    rs_none_unscaled = SimpleNamespace(
        scaling_factor=0.0, high_freq_factor=4.0, low_freq_factor=1.0, original_context_length=0
    )
    rs_llama3 = SimpleNamespace(
        scaling_factor=8.0, high_freq_factor=4.0, low_freq_factor=1.0, original_context_length=8192
    )
    cfg_unscaled = SimpleNamespace(rope_theta=50000.0, rope_scaling=rs_none_unscaled)
    cfg_llama3 = SimpleNamespace(rope_theta=500000.0, rope_scaling=rs_llama3)

    # 1. Extra keys stripped from rope_parameters (both unscaled and llama3) even when rope_type/rope_theta match.
    extra_v5_unscaled = {
        "rope_parameters": {"rope_type": "default", "rope_theta": 50000.0, "factor": 40, "mscale": 1.0}
    }
    sync_rope_config(cfg_unscaled, extra_v5_unscaled)
    assert extra_v5_unscaled["rope_parameters"] == {"rope_type": "default", "rope_theta": 50000.0}
    assert parse_rope_config(extra_v5_unscaled) == (50000.0, None)

    extra_v5_llama3 = {
        "rope_parameters": {
            "rope_type": "llama3",
            "rope_theta": 500000.0,
            "factor": 8.0,
            "high_freq_factor": 4.0,
            "low_freq_factor": 1.0,
            "original_max_position_embeddings": 8192,
            "mscale": 1.0,
        }
    }
    sync_rope_config(cfg_llama3, extra_v5_llama3)
    assert "mscale" not in extra_v5_llama3["rope_parameters"]
    assert parse_rope_config(extra_v5_llama3) == (
        500000.0,
        {"scaling_factor": 8.0, "original_context_length": 8192, "high_freq_factor": 4.0, "low_freq_factor": 1.0},
    )

    # 2. Config without rope_scaling attribute (rs is None) updates embedded rope_theta and dual-key top-level theta.
    preserve_embedded = {
        "rope_theta": 10000.0,
        "rope_scaling": {"rope_type": "yarn", "rope_theta": 10000.0, "factor": 4.0},
    }
    sync_rope_config(SimpleNamespace(rope_theta=500000.0), preserve_embedded)
    assert preserve_embedded["rope_theta"] == 500000.0
    assert preserve_embedded["rope_scaling"]["rope_theta"] == 500000.0

    preserve_dual = {
        "rope_parameters": {"rope_type": "yarn", "rope_theta": 10000.0, "factor": 4.0},
        "rope_scaling": {"rope_type": "yarn", "factor": 4.0},
    }
    sync_rope_config(SimpleNamespace(rope_theta=500000.0), preserve_dual)
    assert preserve_dual["rope_parameters"]["rope_theta"] == 500000.0
    assert preserve_dual["rope_theta"] == 500000.0

    # 3. Llama3 scaling replaces dict rope_scaling carrying extra/conflicting keys and syncs dual-key theta.
    llama3_extra_v4 = {
        "rope_theta": 10000.0,
        "rope_scaling": {
            "rope_type": "llama3",
            "type": "yarn",
            "rope_theta": 10000.0,
            "factor": 8.0,
            "high_freq_factor": 4.0,
            "low_freq_factor": 1.0,
            "original_max_position_embeddings": 8192,
            "partial_rotary_factor": 0.5,
        },
    }
    sync_rope_config(cfg_llama3, llama3_extra_v4)
    assert llama3_extra_v4["rope_theta"] == 500000.0
    assert "partial_rotary_factor" not in llama3_extra_v4["rope_scaling"]
    assert "type" not in llama3_extra_v4["rope_scaling"]
    assert parse_rope_config(llama3_extra_v4) == (
        500000.0,
        {"scaling_factor": 8.0, "original_context_length": 8192, "high_freq_factor": 4.0, "low_freq_factor": 1.0},
    )

    llama3_dual = {
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        "rope_scaling": {"rope_type": "default"},
    }
    sync_rope_config(cfg_llama3, llama3_dual)
    assert llama3_dual["rope_theta"] == 500000.0
    assert parse_rope_config(llama3_dual)[0] == 500000.0

    # 4. Unscaled config without rope_parameters clears typeless/extra/conflicting/stale-theta rope_scaling dicts.
    for bad_scaling in (
        {},
        {"rope_theta": 50000.0},
        {"rope_type": "default", "rope_theta": 10000.0},
        {"rope_type": "default", "rope_theta": None},
        {"rope_type": "default", "factor": 40, "mscale": 1.0},
        {"rope_type": "default", "type": "yarn"},
    ):
        v4_bad = {"rope_theta": 10000.0, "rope_scaling": dict(bad_scaling)}
        sync_rope_config(cfg_unscaled, v4_bad)
        assert v4_bad["rope_theta"] == 50000.0 and v4_bad["rope_scaling"] is None
        assert parse_rope_config(v4_bad) == (50000.0, None)

    # 5. Bool/np.bool_ vs float equality guard and default_theta=None explicit legacy write.
    bool_llama3_v4 = {
        "rope_theta": np.bool_(True),
        "rope_scaling": {
            "rope_type": "llama3",
            "factor": 8.0,
            "high_freq_factor": 4.0,
            "low_freq_factor": True,
            "original_max_position_embeddings": 8192,
        },
    }
    sync_rope_config(SimpleNamespace(rope_theta=1.0, rope_scaling=rs_llama3), bool_llama3_v4)
    assert type(bool_llama3_v4["rope_theta"]) is float
    assert type(bool_llama3_v4["rope_scaling"]["low_freq_factor"]) is float
    assert parse_rope_config(bool_llama3_v4)[1]["low_freq_factor"] == 1.0

    bool_llama3_v5 = {
        "rope_parameters": {
            "rope_type": "llama3",
            "rope_theta": 500000.0,
            "factor": 8.0,
            "high_freq_factor": 4.0,
            "low_freq_factor": np.bool_(True),
            "original_max_position_embeddings": 8192,
        }
    }
    sync_rope_config(cfg_llama3, bool_llama3_v5)
    assert type(bool_llama3_v5["rope_parameters"]["low_freq_factor"]) is float

    explicit_legacy: dict[str, object] = {}
    sync_rope_config(SimpleNamespace(rope_theta=10000.0), explicit_legacy, default_theta=None)
    assert explicit_legacy == {"rope_theta": 10000.0}


def test_sync_hf_fields():
    from ttml.formats.hf import sync_hf_fields

    cfg: dict[str, object] = {"a": 1, "b": True, "f": np.bool_(True)}
    sync_hf_fields(cfg, {"a": 1, "b": 1, "c": False, "d": 2, "e": None, "f": 1}, defaults={"c": False})
    assert cfg == {"a": 1, "b": 1, "d": 2, "e": None, "f": 1}
    assert type(cfg["b"]) is int and type(cfg["f"]) is int and "c" not in cfg


def test_check_export_runs_before_io(tmp_path, monkeypatch, expect_error):
    def _forbid():
        raise ValueError("cannot export this config")

    spec = HfSpec(rules=(WeightRule.one_to_one("p1", "w", (4, 2)),), check_export=_forbid)
    out = tmp_path / "blocked"
    with expect_error(ValueError, "cannot export this config"):
        hf_format.write([], spec, out, dtype=np.float32)
    assert not out.exists()

    # check_export also runs up front in export() / export_from_checkpoint() before reading tensors or creating out_dir.
    stub = stub_canonical_model(monkeypatch, {"p1": (1, 1, 4, 2)}, spec_fn=lambda _n: spec)
    monkeypatch.setattr(
        dcp, "canonical_parameters", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("read model"))
    )
    monkeypatch.setattr(dcp, "iter_canonical", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("read ckpt")))
    out_export = tmp_path / "blocked_export"
    with expect_error(ValueError, "cannot export this config"):
        hf_format.export(stub.model, out_export)
    assert not out_export.exists()

    ckpt_dir = tmp_path / "fake_ckpt"
    ckpt_dir.mkdir()
    monkeypatch.setattr(
        dcp,
        "read_index",
        lambda _p: type(
            "FakeIdx",
            (),
            {
                "entries": {"model/p1": type("FakeE", (), {"dtype": "F32", "role": "param", "live_keys": ()})()},
                "world": {"group_size": 1},
            },
        )(),
    )
    out_offline = tmp_path / "blocked_offline"
    with expect_error(ValueError, "cannot export this config"):
        hf_format.export_from_checkpoint(ckpt_dir, spec, out_offline)
    assert not out_offline.exists()
