# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Device-free tests for shared ``ttml.formats.hf`` helpers: mapped buffers, ``check_parameter_coverage``,
``resolve_tied_name``, ``sync_rope_config(..., clear_scaling=True)``, and ``_export_dtype`` buffer widening."""

from __future__ import annotations

import json
import struct
import threading
import zlib
from contextlib import ExitStack
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

import ttml.distributed_checkpointing as dcp
from hf_io_test_helpers import make_fake_dcp_entry, make_fake_tensor_info
from llama_safetensors_helpers import read_safetensors_dir
from thread_ranks import run_ranks
from ttml.formats import (
    CustomTransform,
    TensorRef,
    WeightRule,
    apply_to_ttml,
    check_canonical_shape,
)
from ttml.formats import hf
from ttml.formats.hf import (
    HfCheckpoint,
    HfSpec,
    check_parameter_coverage,
    resolve_tied_name,
    sync_rope_config,
)
from ttml.formats.hf._writer import _export_dtype

safetensors_numpy = pytest.importorskip("safetensors.numpy")


def test_check_parameter_coverage_and_resolve_tied_name_validation(expect_error):
    rule = WeightRule.one_to_one("M/w", "w.weight", (4, 2))

    # Happy paths
    check_parameter_coverage({"M/w"}, (rule,), model_name="TestModel")
    check_parameter_coverage(["M/w"], (rule,), model_name="TestModel")
    assert resolve_tied_name("M", {"M/tok_emb/weight"}) == "M/tok_emb/weight"
    assert resolve_tied_name("M", {"M/fc/weight", "M/tok_emb/weight"}) == "M/fc/weight"
    assert resolve_tied_name("M", None) == "M/fc/weight"

    # Uncovered parameter refuses with actionable public hf_spec() hint
    with expect_error(RuntimeError, r"(?s)no rule feeds.*M/extra.*Update TestModel\.hf_spec"):
        check_parameter_coverage({"M/w", "M/extra"}, (rule,), model_name="TestModel")

    # Input validation guards
    with expect_error(ValueError, "model_name must be a non-empty str"):
        check_parameter_coverage({"M/w"}, (rule,), model_name="")
    with expect_error(TypeError, "model_name must be str"):
        check_parameter_coverage({"M/w"}, (rule,), model_name=123)  # type: ignore[arg-type]
    with expect_error(TypeError, "parameter_names must be an iterable"):
        check_parameter_coverage("M/w", (rule,), model_name="TestModel")
    with expect_error(TypeError, "parameter_names must be an iterable"):
        check_parameter_coverage({"M/w": 1}, (rule,), model_name="TestModel")  # type: ignore[arg-type]
    with expect_error(TypeError, "parameter_names elements must be str"):
        check_parameter_coverage([123], (rule,), model_name="TestModel")  # type: ignore[list-item]
    with expect_error(TypeError, "rules must be an iterable of WeightRule"):
        check_parameter_coverage({"M/w"}, "bad", model_name="TestModel")  # type: ignore[arg-type]
    with expect_error(ValueError, "must contain at least one WeightRule"):
        check_parameter_coverage(set(), (), model_name="TestModel")

    with expect_error(TypeError, "root must be str"):
        resolve_tied_name(123, None)  # type: ignore[arg-type]
    with expect_error(ValueError, "root must be a non-empty string"):
        resolve_tied_name("", None)
    with expect_error(ValueError, "root must be a non-empty string"):
        resolve_tied_name("M/", None)
    with expect_error(TypeError, "candidates must be a sequence"):
        resolve_tied_name("M", None, candidates={"fc/weight", "tok_emb/weight"})  # type: ignore[arg-type]
    with expect_error(ValueError, "candidates must be non-empty"):
        resolve_tied_name("M", None, candidates=())
    with expect_error(ValueError, "must not start or end with '/'"):
        resolve_tied_name("M", None, candidates=("/fc/weight",))
    with expect_error(TypeError, "names must be an iterable"):
        resolve_tied_name("M", "prefix/M/tok_emb/weight_extra")
    # One-shot iterator works without exhausting on candidate[0].
    assert resolve_tied_name("M", iter(["M/tok_emb/weight"])) == "M/tok_emb/weight"


def test_sync_rope_config_clear_scaling_and_dual_key_theta():
    transformers = pytest.importorskip("transformers")

    # Dual-key v5 + default rope_scaling with changed rope_theta clears rope_scaling so transformers v5 does not revert.
    cfg_ds = SimpleNamespace(rope_theta=50000.0)
    # Empty or type-less rope_scaling dict is also cleared so transformers v4/v5 reloads cleanly.
    typeless = {"model_type": "deepseek_v3", "rope_theta": 50000.0, "rope_scaling": {}}
    sync_rope_config(cfg_ds, typeless, clear_scaling=True)
    assert typeless["rope_scaling"] is None
    typeless_theta = {"model_type": "deepseek_v3", "rope_theta": 50000.0, "rope_scaling": {"rope_theta": 50000.0}}
    sync_rope_config(cfg_ds, typeless_theta, clear_scaling=True)
    assert typeless_theta["rope_scaling"] is None
    dual = {
        "model_type": "deepseek_v3",
        "rope_parameters": {"rope_type": "yarn", "rope_theta": 10000.0, "factor": 40},
        "rope_scaling": {"rope_type": "default"},
    }
    sync_rope_config(cfg_ds, dual, clear_scaling=True)
    assert dual["rope_parameters"] == {"rope_type": "default", "rope_theta": 50000.0}
    assert dual["rope_scaling"] is None
    assert transformers.DeepseekV3Config(**dual).rope_parameters == {"rope_type": "default", "rope_theta": 50000.0}

    # v4 rope_scaling with embedded stale rope_theta is cleared when config.rope_theta changes.
    v4_embedded = {
        "model_type": "deepseek_v3",
        "rope_theta": 10000.0,
        "rope_scaling": {"rope_type": "default", "rope_theta": 10000.0},
    }
    sync_rope_config(cfg_ds, v4_embedded, clear_scaling=True)
    assert v4_embedded["rope_theta"] == 50000.0
    assert v4_embedded["rope_scaling"] is None
    assert transformers.DeepseekV3Config(**v4_embedded).rope_parameters == {
        "rope_type": "default",
        "rope_theta": 50000.0,
    }

    # Stale YaRN extra keys inside a rope_type="default" rope_parameters dict are stripped.
    stale_extra = {
        "model_type": "deepseek_v3",
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "factor": 40, "mscale": 1.0},
    }
    sync_rope_config(SimpleNamespace(rope_theta=10000.0), stale_extra, clear_scaling=True)
    assert stale_extra["rope_parameters"] == {"rope_type": "default", "rope_theta": 10000.0}

    # Default clear_scaling=False still preserves existing scaling when config has no rope_scaling attribute.
    preserve = {"rope_scaling": {"type": "yarn", "factor": 40}, "rope_theta": 10000.0}
    sync_rope_config(SimpleNamespace(rope_theta=10000.0), preserve)
    assert preserve["rope_scaling"] == {"type": "yarn", "factor": 40}

    # Preserved scaling with dual-key rope_parameters + rope_scaling or embedded rope_theta syncs theta cleanly.
    preserve_dual = {
        "rope_parameters": {"rope_type": "yarn", "rope_theta": 10000.0, "factor": 4.0},
        "rope_scaling": {"rope_type": "yarn", "factor": 4.0},
    }
    sync_rope_config(SimpleNamespace(rope_theta=500000.0), preserve_dual)
    assert transformers.Qwen3Config(**preserve_dual).rope_parameters["rope_theta"] == 500000.0

    preserve_embedded = {
        "rope_theta": 10000.0,
        "rope_scaling": {"rope_type": "yarn", "rope_theta": 10000.0, "factor": 4.0},
    }
    sync_rope_config(SimpleNamespace(rope_theta=500000.0), preserve_embedded)
    assert preserve_embedded["rope_scaling"]["rope_theta"] == 500000.0
    assert transformers.Qwen3Config(**preserve_embedded).rope_parameters["rope_theta"] == 500000.0

    # Llama3 dual-key & embedded-theta configs preserve updated rope_theta on transformers reload.
    rs_llama3 = SimpleNamespace(
        scaling_factor=8.0, high_freq_factor=4.0, low_freq_factor=1.0, original_context_length=8192
    )
    llama3_dual = {
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        "rope_scaling": {"rope_type": "default"},
    }
    sync_rope_config(SimpleNamespace(rope_theta=500000.0, rope_scaling=rs_llama3), llama3_dual)
    assert transformers.Qwen3Config(**llama3_dual).rope_parameters["rope_theta"] == 500000.0

    llama3_embedded = {
        "rope_theta": 10000.0,
        "rope_scaling": {
            "rope_type": "llama3",
            "rope_theta": 10000.0,
            "factor": 8.0,
            "high_freq_factor": 4.0,
            "low_freq_factor": 1.0,
            "original_max_position_embeddings": 8192,
            "mscale": 1.0,
        },
    }
    sync_rope_config(SimpleNamespace(rope_theta=500000.0, rope_scaling=rs_llama3), llama3_embedded)
    assert "rope_theta" not in llama3_embedded["rope_scaling"] and "mscale" not in llama3_embedded["rope_scaling"]
    assert transformers.LlamaConfig(**llama3_embedded).rope_parameters["rope_theta"] == 500000.0

    # Unscaled rope_scaling with null rope_theta, extra YaRN keys, or conflicting type is cleared.
    for bad_scaling in (
        {"rope_type": "default", "rope_theta": None},
        {"rope_type": "default", "factor": 40, "mscale": 1.0},
        {"rope_type": "default", "type": "yarn"},
    ):
        cfg_bad = {"model_type": "deepseek_v3", "rope_theta": 10000.0, "rope_scaling": dict(bad_scaling)}
        sync_rope_config(cfg_ds, cfg_bad, clear_scaling=True)
        assert cfg_bad["rope_scaling"] is None
        assert transformers.DeepseekV3Config(**cfg_bad).rope_parameters == {
            "rope_type": "default",
            "rope_theta": 50000.0,
        }


def test_apply_to_ttml_errors_stacked_middle_dim_and_write_preserves_existing_config(tmp_path, expect_error):
    # apply_to_ttml validation branches
    rule = WeightRule.fuse("p", (TensorRef("a", (2, 4)), TensorRef("b", (2, 4))))
    with expect_error(RuntimeError, "missing from values"):
        apply_to_ttml({"a": np.zeros((2, 4))}, rule)
    with expect_error(RuntimeError, "has shape"):
        apply_to_ttml({"a": np.zeros((3, 4)), "b": np.zeros((2, 4))}, rule)

    bad_shape_rule = WeightRule.one_to_one(
        "p", "a", (2, 4), transforms=(CustomTransform(lambda a: a[:, :2], lambda a: a),)
    )
    with expect_error(RuntimeError, "block has shape"):
        apply_to_ttml({"a": np.zeros((2, 4))}, bad_shape_rule)

    # Stacked 3-D check_canonical_shape refuses non-unit interior dim
    with expect_error(RuntimeError, "expected stacked"):
        check_canonical_shape("p", (2, 3, 4), (2, 2, 3, 4))

    # Multi-shard HfCheckpoint preserves native float16 + float32 dtypes
    shards = tmp_path / "shards"
    shards.mkdir()
    a = np.arange(8, dtype=np.float16).reshape(2, 4)
    b = np.arange(8, dtype=np.float32).reshape(2, 4)
    safetensors_numpy.save_file({"a": a}, str(shards / "model-00001-of-00002.safetensors"))
    safetensors_numpy.save_file({"b": b}, str(shards / "model-00002-of-00002.safetensors"))
    with HfCheckpoint(shards) as ckpt:
        assert ckpt["a"].dtype == np.float16 and ckpt["b"].dtype == np.float32
        np.testing.assert_array_equal(ckpt["a"], a)
        np.testing.assert_array_equal(ckpt["b"], b)

    # hf.write(..., hf_source_dir=None) leaves an existing config.json untouched
    out = tmp_path / "out"
    out.mkdir()
    sentinel = b'{"tie_word_embeddings": true, "sentinel": true}\n'
    (out / "config.json").write_bytes(sentinel)
    w_rule = WeightRule.one_to_one("M/w", "w.weight", (2, 4))
    hf.write(
        [("M/w", np.zeros((2, 4), np.float32))], HfSpec(rules=(w_rule,)), out, dtype=np.float32, hf_source_dir=None
    )
    assert (out / "config.json").read_bytes() == sentinel

    # HfSpec.check_export validates callability, stays hashable, and refuses export before creating out_dir.
    with expect_error(TypeError, "HfSpec.check_export must be callable or None"):
        HfSpec(rules=(w_rule,), check_export="not-callable")  # type: ignore[arg-type]

    def _refuse() -> None:
        raise ValueError("export refused by spec")

    refused_spec = HfSpec(rules=(w_rule,), check_export=_refuse)
    assert isinstance(hash(refused_spec), int)
    refused_out = tmp_path / "refused_out"
    with expect_error(ValueError, "export refused by spec"):
        hf.write([("M/w", np.zeros((2, 4), np.float32))], refused_spec, refused_out, dtype=np.float32)
    assert not refused_out.exists()


def test_export_dtype_buffer_only_and_widening_rules(expect_error):
    bf16 = np.dtype(ml_dtypes.bfloat16)
    f32 = np.dtype(np.float32)

    # Buffer-only spec with one buffer dtype succeeds; mixed buffer-only dtypes fail
    assert _export_dtype(None, set(), buffer_stored={bf16}) == bf16
    with expect_error(ValueError, "parameters and mapped buffers are stored as bfloat16, float32"):
        _export_dtype(None, set(), buffer_stored={bf16, f32})

    # Lossless widening (bf16 buffer -> f32 params) succeeds; narrowing (f32 buffer -> bf16 params) fails
    assert _export_dtype(None, {f32}, buffer_stored={bf16}) == f32
    with expect_error(ValueError, "parameters and mapped buffers are stored as bfloat16, float32"):
        _export_dtype(None, {bf16}, buffer_stored={f32})


def test_hf_load_export_and_offline_export_mapped_buffers_device_free(tmp_path, monkeypatch, expect_error):
    """Device-free: positive & negative coverage for mapped/unmapped buffers in hf.load, hf.export, and
    hf.export_from_checkpoint — including real unmocked dcp.iter_canonical on disk with tied buffer aliases."""
    w_arr = np.arange(8, dtype=np.float32).reshape(4, 2)
    bias_arr = np.array([0.25, -0.5, 0.75, -1.0], dtype=np.float32)
    bias_bf16 = bias_arr.astype(ml_dtypes.bfloat16)

    # --- 1. Positive & negative hf.load with mapped buffer (via tied alias) + unmapped non-float buffer ---
    ckpt_dir = tmp_path / "buf_hf_ckpt"
    ckpt_dir.mkdir()
    safetensors_numpy.save_file({"w.weight": w_arr, "bias": bias_arr}, str(ckpt_dir / "model.safetensors"))

    fake_model = SimpleNamespace()
    load_infos = {
        "M/w": make_fake_tensor_info("M/w", (1, 1, 4, 2), dtype="F32", role="param"),
        "M/buf": make_fake_tensor_info(
            "M/buf", (1, 1, 1, 4), dtype="BF16", role="buffer", live_keys=("model/M/buf", "model/M/buf_alias")
        ),
        "M/_token_counts": make_fake_tensor_info("M/_token_counts", (1, 1, 1, 4), dtype="U32", role="buffer"),
    }
    alias_calls: list[bool] = []
    assign_roles: list[tuple[str, ...]] = []
    streamed: dict[str, np.ndarray] = {}

    def _fake_aliases(_m, *, include_buffers=False):
        alias_calls.append(include_buffers)
        mapping = {"M/w": "M/w"}
        if include_buffers:
            mapping.update({"M/buf": "M/buf", "M/buf_alias": "M/buf", "M/_token_counts": "M/_token_counts"})
        return ("M/w",), mapping

    def _fake_assign_stream(_m, prepare, *, roles=None, wording=None, ranks=None):
        assign_roles.append(tuple(roles or ()))
        with ExitStack() as stack:
            plan = prepare(stack)
            plan.validate_model(load_infos)
            for name, arr in plan.stream():
                streamed[name] = arr.copy()
        return tuple(plan.target_names)

    monkeypatch.setattr(dcp, "model_parameter_aliases", _fake_aliases)
    monkeypatch.setattr(dcp, "assign_canonical_stream", _fake_assign_stream)

    spec_alias_buf = HfSpec(
        rules=(
            WeightRule.one_to_one("M/w", "w.weight", (4, 2)),
            WeightRule.one_to_one("M/buf_alias", "bias", (4,)),
        )
    )
    res = hf.load(fake_model, ckpt_dir, spec=spec_alias_buf)
    assert alias_calls == [True]
    assert assign_roles == [("param", "buffer")]
    assert res.loaded == ("M/w", "M/buf")
    assert res.left_at_init == ()
    assert res.unused == ()
    np.testing.assert_array_equal(streamed["M/w"], w_arr)
    np.testing.assert_array_equal(streamed["M/buf"], bias_arr.reshape(1, 4))

    # Missing or mis-shaped mapped buffer fails upfront before FSDP reshard / device writes.
    missing_buf_dir = tmp_path / "missing_buf"
    missing_buf_dir.mkdir()
    safetensors_numpy.save_file({"w.weight": w_arr}, str(missing_buf_dir / "model.safetensors"))
    with expect_error(RuntimeError, "bias"):
        hf.load(fake_model, missing_buf_dir, spec=spec_alias_buf)

    bad_buf_dir = tmp_path / "bad_buf_shape"
    bad_buf_dir.mkdir()
    safetensors_numpy.save_file(
        {"w.weight": w_arr, "bias": np.ones((8,), np.float32)}, str(bad_buf_dir / "model.safetensors")
    )
    with expect_error(RuntimeError, "bias.*shape"):
        hf.load(fake_model, bad_buf_dir, spec=spec_alias_buf)

    # Mapped non-float buffer is rejected by validate_model.
    load_infos["M/buf"] = make_fake_tensor_info(
        "M/buf", (1, 1, 1, 4), dtype="U32", role="buffer", live_keys=("model/M/buf", "model/M/buf_alias")
    )
    with expect_error(ValueError, "M/buf: hf.load supports"):
        hf.load(fake_model, ckpt_dir, spec=spec_alias_buf)

    # --- 2. hf.export with mapped buffer + unmapped non-float buffer + master_dtype float32 ---
    seen_spec_names: list[tuple[str, ...]] = []
    seen_export_roles: list[tuple[str, ...]] = []
    export_infos = {
        "M/w": make_fake_tensor_info("M/w", (1, 1, 4, 2), dtype="F32", role="param"),
        "M/buf": make_fake_tensor_info("M/buf", (1, 1, 1, 4), dtype="BF16", role="buffer"),
        "M/_token_counts": make_fake_tensor_info("M/_token_counts", (1, 1, 1, 4), dtype="U32", role="buffer"),
    }
    monkeypatch.setattr(
        dcp, "inspect_model", lambda _m, roles=None: (seen_export_roles.append(tuple(roles or ())) or export_infos)
    )

    def _fake_canon_params(_m, *, names=None, roles=None, preserve_order=False):
        seen_export_roles.append(tuple(roles or ()))
        data = {
            "M/w": w_arr.reshape(1, 1, 4, 2),
            "M/buf": bias_bf16.reshape(1, 1, 1, 4),
        }
        for k in names:
            yield k, data[k]

    monkeypatch.setattr(dcp, "canonical_parameters", _fake_canon_params)

    def _spec_fn(names):
        seen_spec_names.append(tuple(names))
        return HfSpec(
            rules=(
                WeightRule.one_to_one("M/w", "w.weight", (4, 2)),
                WeightRule.one_to_one("M/buf", "bias", (4,)),
            )
        )

    live_out = hf.export(fake_model, tmp_path / "live_f32_buf", spec=_spec_fn)
    assert seen_spec_names == [("M/w",)]
    assert seen_export_roles == [("param", "buffer"), ("param", "buffer")]
    written = read_safetensors_dir(live_out)
    assert written["w.weight"].dtype == np.float32 and written["bias"].dtype == np.float32
    np.testing.assert_array_equal(written["w.weight"], w_arr)
    np.testing.assert_array_equal(written["bias"], bias_bf16.astype(np.float32))

    # Narrowing a float32 mapped buffer into bfloat16 params must refuse default dtype=None.
    export_infos["M/w"] = make_fake_tensor_info("M/w", (1, 1, 4, 2), dtype="BF16", role="param")
    export_infos["M/buf"] = make_fake_tensor_info("M/buf", (1, 1, 1, 4), dtype="F32", role="buffer")
    with expect_error(ValueError, "parameters and mapped buffers are stored as bfloat16, float32"):
        hf.export(fake_model, tmp_path / "live_narrow_err", spec=_spec_fn)

    # --- 3. Real unmocked hf.export_from_checkpoint with tied buffer alias, unmapped buffer & optimizer state ---
    from ttml.distributed_checkpointing._boxes import Box
    from ttml.distributed_checkpointing._index import ChunkRecord, FileRecord

    dcp_dir = tmp_path / "dcp_buf_ckpt"
    dcp_dir.mkdir()
    shard_name = "rank0_dev0.safetensors"
    shard_path = dcp_dir / shard_name
    w_chunk = w_arr.reshape(1, 1, 4, 2)
    b_chunk = bias_bf16.reshape(1, 1, 1, 4)
    tc_chunk = np.array([1, 2, 3, 4], dtype=np.uint32).reshape(1, 1, 1, 4)
    opt_chunk = np.zeros((1, 1, 4, 2), dtype=np.float32)
    safetensors_numpy.save_file(
        {
            "model/M/w": w_chunk,
            "model/M/buf": b_chunk,
            "model/M/_token_counts": tc_chunk,
            "optimizer/M/w/exp_avg": opt_chunk,
        },
        str(shard_path),
    )
    raw_file = shard_path.read_bytes()
    header_len = struct.unpack("<Q", raw_file[:8])[0]
    header = json.loads(raw_file[8 : 8 + header_len])
    file_rec = FileRecord(path=shard_name, nbytes=len(raw_file), world_rank=0, mesh_id=0, coord=(0,))

    def _pack_chunk(arr: np.ndarray, tensor_key: str) -> list[ChunkRecord]:
        start, end = header[tensor_key]["data_offsets"]
        payload = raw_file[8 + header_len + start : 8 + header_len + end]
        return [
            ChunkRecord(
                box=Box(offsets=(0,) * arr.ndim, sizes=arr.shape),
                file=0,
                data_offset=start,
                nbytes=end - start,
                crc32=zlib.crc32(payload) & 0xFFFFFFFF,
            )
        ]

    entries = {
        "model/M/w": make_fake_dcp_entry(
            "model/M/w", (1, 1, 4, 2), dtype="F32", role="param", chunks=_pack_chunk(w_chunk, "model/M/w")
        ),
        "model/M/buf": make_fake_dcp_entry(
            "model/M/buf",
            (1, 1, 1, 4),
            dtype="BF16",
            role="buffer",
            live_keys=("model/M/buf", "model/M/buf_alias"),
            chunks=_pack_chunk(b_chunk, "model/M/buf"),
        ),
        "model/M/_token_counts": make_fake_dcp_entry(
            "model/M/_token_counts",
            (1, 1, 1, 4),
            dtype="U32",
            role="buffer",
            chunks=_pack_chunk(tc_chunk, "model/M/_token_counts"),
        ),
        "optimizer/M/w/exp_avg": make_fake_dcp_entry(
            "optimizer/M/w/exp_avg",
            (1, 1, 4, 2),
            dtype="F32",
            role="optimizer_state",
            chunks=_pack_chunk(opt_chunk, "optimizer/M/w/exp_avg"),
        ),
    }
    (dcp_dir / "index.json").write_text(
        json.dumps(
            dcp.Index(
                checkpoint_id="t", world={"group_size": 1}, files=[file_rec], entries=entries, scalars={}
            ).to_json()
        )
    )

    # Real unmocked dcp.iter_canonical resolves tied buffer live_key alias, skips optimizer & unmapped U32 buffer, and widens BF16->F32.
    off_buf_out = hf.export_from_checkpoint(dcp_dir, spec_alias_buf, tmp_path / "off_buf_out")
    off_written = read_safetensors_dir(off_buf_out)
    assert off_written["w.weight"].dtype == np.float32 and off_written["bias"].dtype == np.float32
    np.testing.assert_array_equal(off_written["w.weight"], w_arr)
    np.testing.assert_array_equal(off_written["bias"], bias_bf16.astype(np.float32))

    # Param-only spec still calls dcp.iter_canonical with role="param".
    real_iter = dcp.iter_canonical
    seen_roles: list[str | None] = []

    def _spy_iter(*args, **kwargs):
        seen_roles.append(kwargs.get("role"))
        return real_iter(*args, **kwargs)

    monkeypatch.setattr(dcp, "iter_canonical", _spy_iter)
    check_calls = 0

    def _count_check() -> None:
        nonlocal check_calls
        check_calls += 1

    param_only_spec = HfSpec(rules=(WeightRule.one_to_one("M/w", "w.weight", (4, 2)),), check_export=_count_check)
    hf.export_from_checkpoint(dcp_dir, param_only_spec, tmp_path / "off_param_only")
    assert seen_roles == ["param"]
    assert check_calls == 1, "check_export must run exactly once on export_from_checkpoint"

    # check_export refuses export_from_checkpoint before validating entries or creating out_dir.
    def _refuse_offline() -> None:
        raise ValueError("offline export refused")

    refused_off = tmp_path / "off_refused"
    with expect_error(ValueError, "offline export refused"):
        hf.export_from_checkpoint(
            dcp_dir, HfSpec(rules=param_only_spec.rules, check_export=_refuse_offline), refused_off
        )
    assert not refused_off.exists()

    # check_export refuses live hf.export before reading canonical_parameters or creating out_dir.
    live_canon_calls = 0

    def _fail_if_read(*_a, **_kw):
        nonlocal live_canon_calls
        live_canon_calls += 1
        raise AssertionError("canonical_parameters must not run when check_export fails")

    monkeypatch.setattr(
        dcp, "inspect_model", lambda _m, roles=("param",): {"M/w": make_fake_tensor_info("M/w", (1, 1, 4, 2))}
    )
    monkeypatch.setattr(dcp, "canonical_parameters", _fail_if_read)
    refused_live = tmp_path / "live_refused"
    with expect_error(ValueError, "offline export refused"):
        hf.export(
            object(),
            refused_live,
            spec=HfSpec(rules=param_only_spec.rules, check_export=_refuse_offline),
        )
    assert not refused_live.exists() and live_canon_calls == 0

    # Non-float mapped buffer in checkpoint fails before creating out_dir.
    entries["model/M/buf"] = make_fake_dcp_entry(
        "model/M/buf", (1, 1, 1, 4), dtype="U32", role="buffer", live_keys=("model/M/buf", "model/M/buf_alias")
    )
    (dcp_dir / "index.json").write_text(
        json.dumps(
            dcp.Index(
                checkpoint_id="t", world={"group_size": 1}, files=[file_rec], entries=entries, scalars={}
            ).to_json()
        )
    )
    bad_out = tmp_path / "off_bad_buf"
    with expect_error(ValueError, "saved as U32"):
        hf.export_from_checkpoint(dcp_dir, spec_alias_buf, bad_out)
    assert not bad_out.exists()


def test_hf_load_multirank_mapped_buffers_and_coverage_failure(tmp_path, monkeypatch):
    """Device-free 2-rank ``run_ranks`` test for ``hf.load`` with ``roles=("param", "buffer")``: happy path with
    tied buffer alias + unmapped U32 buffer, rank-asymmetric missing/non-float buffer, and single-rank coverage fail."""
    import ttml.distributed_checkpointing._canonical as canon_mod
    from ttml.distributed_checkpointing._state_dict import LiveTensor

    w_arr = np.arange(8, dtype=np.float32).reshape(4, 2)
    bias_arr = np.array([0.25, -0.5, 0.75, -1.0], dtype=np.float32)
    ckpt_dir = tmp_path / "mr_buf_ckpt"
    ckpt_dir.mkdir()
    safetensors_numpy.save_file({"w.weight": w_arr, "bias": bias_arr}, str(ckpt_dir / "model.safetensors"))

    class _FakeModel:
        def __init__(self, *, has_buf: bool = True, buf_dtype: str = "BF16", extra_param: bool = False) -> None:
            self.has_buf = has_buf
            self.buf_dtype = buf_dtype
            self.extra_param = extra_param
            self.placed: dict[str, np.ndarray] = {}

    def _fake_aliases(model: _FakeModel, include_buffers: bool = False):
        params = ("M/w", "M/extra") if model.extra_param else ("M/w",)
        aliases = {p: p for p in params}
        if include_buffers:
            aliases["M/_token_counts"] = "M/_token_counts"
            if model.has_buf:
                aliases["M/buf"] = "M/buf"
                aliases["M/buf_alias"] = "M/buf"
        return params, aliases

    def _fake_collect_model(model: _FakeModel):
        items = [
            LiveTensor(
                key="model/M/w",
                tensor=None,
                info=make_fake_tensor_info("M/w", (1, 1, 4, 2), dtype="F32", role="param"),
                fused_name=False,
            ),
            LiveTensor(
                key="model/M/_token_counts",
                tensor=None,
                info=make_fake_tensor_info("M/_token_counts", (1, 1, 1, 4), dtype="U32", role="buffer"),
                fused_name=False,
            ),
        ]
        if model.extra_param:
            items.append(
                LiveTensor(
                    key="model/M/extra",
                    tensor=None,
                    info=make_fake_tensor_info("M/extra", (1, 1, 4, 2), dtype="F32", role="param"),
                    fused_name=False,
                )
            )
        if model.has_buf:
            items.append(
                LiveTensor(
                    key="model/M/buf",
                    tensor=None,
                    info=make_fake_tensor_info(
                        "M/buf",
                        (1, 1, 1, 4),
                        dtype=model.buf_dtype,
                        role="buffer",
                        live_keys=("model/M/buf", "model/M/buf_alias"),
                    ),
                    fused_name=False,
                )
            )
        return items

    tls = threading.local()

    def _fake_place(lt: LiveTensor, shards, _dev, _loc):
        carrier_arr = next(iter(shards.values()))
        logical = ml_dtypes.bfloat16 if lt.info.dtype == "BF16" else np.float32
        tls.model.placed[lt.key[len("model/") :]] = carrier_arr.view(logical).copy()

    monkeypatch.setattr(dcp, "model_parameter_aliases", _fake_aliases)
    monkeypatch.setattr(canon_mod, "current_group", lambda ranks=None: tls.group)
    monkeypatch.setattr(canon_mod, "collect_model", _fake_collect_model)
    monkeypatch.setattr(canon_mod, "reshard_fsdp_modules", lambda _m: [])
    monkeypatch.setattr(canon_mod, "mesh_device", lambda: SimpleNamespace(shape=(1,)))
    monkeypatch.setattr(canon_mod, "local_coords", lambda: [(0,)])
    monkeypatch.setattr(canon_mod, "check_label_unchanged", lambda *_a, **_kw: None)
    monkeypatch.setattr(canon_mod, "_place", _fake_place)

    def _prep(_ckpt, param_names, spec):
        check_parameter_coverage(param_names, spec.rules, model_name="TestModel")

    spec = HfSpec(
        rules=(
            WeightRule.one_to_one("M/w", "w.weight", (4, 2)),
            WeightRule.one_to_one("M/buf_alias", "bias", (4,)),
        ),
        prepare_load=_prep,
    )

    def _run(models):
        def _body(group, _fake):
            tls.group = group
            tls.model = models[group.rank]
            return hf.load(models[group.rank], ckpt_dir, spec=spec)

        return run_ranks(2, _body)

    # 1. Happy path across 2 ranks: mapped buffer lands via tied alias; unmapped U32 buffer omitted from left_at_init.
    models = [_FakeModel(), _FakeModel()]
    res, err = _run(models)
    assert not err, err
    for r in range(2):
        assert res[r].loaded == ("M/w", "M/buf")
        assert res[r].left_at_init == ()
        np.testing.assert_array_equal(models[r].placed["M/w"], w_arr.reshape(1, 1, 4, 2))
        np.testing.assert_array_equal(
            models[r].placed["M/buf"], bias_arr.astype(ml_dtypes.bfloat16).reshape(1, 1, 1, 4)
        )

    # 2. Rank 1 missing mapped buffer fails both ranks with CheckpointError without writing rank 0.
    m_missing = [_FakeModel(), _FakeModel(has_buf=False)]
    _, err = _run(m_missing)
    assert set(err) == {0, 1} and all(isinstance(e, dcp.CheckpointError) for e in err.values()), err
    assert "M/buf_alias" in str(err[1]), err[1]
    assert not m_missing[0].placed and not m_missing[1].placed

    # 3. Rank 1 having non-float (U32) mapped buffer fails both ranks before any write.
    m_u32 = [_FakeModel(), _FakeModel(buf_dtype="U32")]
    _, err = _run(m_u32)
    assert set(err) == {0, 1} and all(isinstance(e, dcp.CheckpointError) for e in err.values()), err
    assert "U32" in str(err[1]), err[1]
    assert not m_u32[0].placed and not m_u32[1].placed

    # 4. Single-rank check_parameter_coverage failure inside prepare_load aborts both ranks cleanly.
    m_cov = [_FakeModel(extra_param=True), _FakeModel()]
    _, err = _run(m_cov)
    assert set(err) == {0, 1} and all(isinstance(e, dcp.CheckpointError) for e in err.values()), err
    assert "M/extra" in str(err[0]), err[0]
    assert not m_cov[0].placed and not m_cov[1].placed

    # 5. Subset ranks=[1, 2] (of 3) with mapped buffers enforces require_whole_meshes before any write.
    from ttml.distributed_checkpointing._coordinator import Group

    m_sub_ok = [_FakeModel(), _FakeModel()]
    monkeypatch.setattr(canon_mod, "mesh_holding", lambda: (0, 2, 1))

    def _run_subset(models, holding):
        monkeypatch.setattr(canon_mod, "mesh_holding", lambda: holding)

        def _body(group, _fake):
            tls.group = Group(group.transport, (1, 2), 3)
            tls.model = models[group.rank]
            return hf.load(models[group.rank], ckpt_dir, spec=spec, ranks=[1, 2])

        return run_ranks(2, _body)

    sub_res, sub_err = _run_subset(m_sub_ok, (0, 2, 1))
    assert not sub_err and all(sub_res[r].loaded == ("M/w", "M/buf") for r in range(2)), (sub_res, sub_err)
    m_sub_partial = [_FakeModel(), _FakeModel()]
    _, partial_err = _run_subset(m_sub_partial, (0, 4, 1))
    assert set(partial_err) == {0, 1} and all(
        isinstance(e, dcp.CheckpointError) and "hold only part of their meshes" in str(e) for e in partial_err.values()
    ), partial_err
    assert not m_sub_partial[0].placed and not m_sub_partial[1].placed
