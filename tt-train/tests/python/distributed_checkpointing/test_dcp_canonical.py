# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Reading canonical arrays from a checkpoint on the host, device-free.

``FakeCheckpoint`` writes real checkpoint directories from device-layout arrays built by slicing
(``per_shard_fused`` and ``device_global``), so every case checks ``iter_canonical`` against the canonical array it
started from: a fused weight sharded over TP, a padded vocab weight whose padding must not come back, and a weight
sharded on two dims.
"""

import dataclasses
import json
import tracemalloc
from types import SimpleNamespace

import ml_dtypes
import numpy as np
from dcp_oracle import R, S, FakeCheckpoint, arange, device_global, info, per_shard_fused, world

import ttml.distributed_checkpointing as dcp
import ttml.distributed_checkpointing._canonical as canonical_module
from ttml.distributed_checkpointing._canonical import from_canonical, to_canonical
from ttml.distributed_checkpointing._errors import (
    CheckpointError,
    CoverageError,
    IncompleteCheckpointError,
    LayoutError,
)
from ttml.distributed_checkpointing._index import Index
from ttml.distributed_checkpointing._layouts import Identity, Pad, fused_segments
from ttml.distributed_checkpointing._state_dict import (
    LiveTensor,
    check_member_union,
    check_param_groups,
    filter_trainable_scalars,
    frozen_param_names,
    live_group_members,
    only_trainable,
)

TP2_ROWS = world([R(), S(2)], (1, 2))  # a column-parallel weight: rows split over two devices
ROWS2_COLS2 = world([S(2), S(3)], (2, 2))


def _write(tmp_path, tensors):
    """``tensors[key] = (canonical array, label, transform, global shape)`` -> a checkpoint directory."""
    ckpt = FakeCheckpoint()
    ckpt.save(
        {
            key: (device_global(canonical, transform, shape, pad_value=7.0), label, transform)
            for key, (canonical, label, transform, shape) in tensors.items()
        }
    )
    ckpt.write(str(tmp_path))
    return str(tmp_path)


def _read(path, name):
    return dict(dcp.iter_canonical(path))[name]


def test_a_fused_weight_saved_over_two_shards_reads_back_in_segment_order(tmp_path):
    sizes = (64, 32, 32)  # [Q; K; V]
    canonical = arange((1, 1, sum(sizes), 32))
    ckpt = FakeCheckpoint()
    ckpt.save({"model/qkv": (per_shard_fused(canonical, sizes, 2, dim=2), TP2_ROWS, fused_segments(2, sizes, 2))})
    ckpt.write(str(tmp_path))
    np.testing.assert_array_equal(_read(str(tmp_path), "qkv"), canonical)


def test_vocab_padding_is_left_out(tmp_path):
    canonical = arange((1, 1, 50, 32))
    transform = Pad(2, 50, 64)
    path = _write(tmp_path, {"model/fc": (canonical, TP2_ROWS, transform, (1, 1, 64, 32))})
    out = _read(path, "fc")
    assert out.shape == (1, 1, 50, 32)
    np.testing.assert_array_equal(out, canonical)


def test_a_weight_sharded_on_two_dims_reads_back_whole(tmp_path):
    canonical = arange((1, 1, 64, 64))
    path = _write(tmp_path, {"model/w": (canonical, ROWS2_COLS2, Identity(), canonical.shape)})
    np.testing.assert_array_equal(_read(path, "w"), canonical)


def test_iter_canonical_yields_the_prefix_in_key_order(tmp_path):
    a, b, c = arange((1, 1, 32, 32)), arange((1, 1, 32, 64)) + 1, arange((1, 1, 64, 32)) + 2
    path = _write(
        tmp_path,
        {
            "model/b": (b, TP2_ROWS, Identity(), b.shape),
            "model/a": (a, TP2_ROWS, Identity(), a.shape),
            "other/c": (c, TP2_ROWS, Identity(), c.shape),
        },
    )
    out = list(dcp.iter_canonical(path))
    assert [name for name, _ in out] == ["a", "b"]
    np.testing.assert_array_equal(out[0][1], a)
    np.testing.assert_array_equal(out[1][1], b)

    other = list(dcp.iter_canonical(path, prefix="other/", role=None))
    assert [name for name, _ in other] == ["c"]
    np.testing.assert_array_equal(other[0][1], c)


def test_iter_canonical_reads_the_names_asked_for(tmp_path, expect_error):
    a, b = arange((1, 1, 32, 32)), arange((1, 1, 32, 64)) + 1
    path = _write(
        tmp_path, {"model/a": (a, TP2_ROWS, Identity(), a.shape), "model/b": (b, TP2_ROWS, Identity(), b.shape)}
    )
    ((name, got),) = dcp.iter_canonical(path, names=["b"])
    assert name == "b"
    np.testing.assert_array_equal(got, b)
    with expect_error(dcp.MissingKeyError, "nope"):
        list(dcp.iter_canonical(path, names=["b", "nope"]))


def test_iter_canonical_opens_each_data_file_once(tmp_path, monkeypatch):
    tensors = {f"model/w{i}": (arange((1, 1, 32, 32)) + i, TP2_ROWS, Identity(), (1, 1, 32, 32)) for i in range(4)}
    path = _write(tmp_path, tensors)
    opened = []
    real_open = canonical_module.open_data_file

    def counting(ckpt_dir, record):
        opened.append(record.path)
        return real_open(ckpt_dir, record)

    monkeypatch.setattr(canonical_module, "open_data_file", counting)
    out = dict(dcp.iter_canonical(path))
    assert len(out) == 4
    assert len(opened) == 2 and len(opened) == len(set(opened))  # each data file opened once across all four entries


def test_a_damaged_chunk_fails_its_checksum(tmp_path, expect_error):
    canonical = arange((1, 1, 64, 32))
    path = _write(tmp_path, {"model/w": (canonical, TP2_ROWS, Identity(), canonical.shape)})
    data_file = sorted((tmp_path / "data").rglob("*.safetensors"))[0]
    raw = bytearray(data_file.read_bytes())
    raw[-1] ^= 0xFF
    data_file.write_bytes(bytes(raw))
    with expect_error(CheckpointError, "CRC32"):
        list(dcp.iter_canonical(path))


def test_overlapping_chunks_are_refused(tmp_path, expect_error):
    canonical = arange((1, 1, 64, 32))
    path = _write(tmp_path, {"model/w": (canonical, TP2_ROWS, Identity(), canonical.shape)})
    index_path = tmp_path / "index.json"
    index_json = json.loads(index_path.read_text())
    # Point the second chunk at the first chunk's box: volume matches, but the boxes overlap and leave a gap.
    index_json["state"]["model/w"]["chunks"]["offsets"][1] = index_json["state"]["model/w"]["chunks"]["offsets"][0]
    index_path.write_text(json.dumps(index_json))
    with expect_error(CoverageError, "do not tile"):
        list(dcp.iter_canonical(path))


def test_missing_or_truncated_data_file_raises_checkpoint_error(tmp_path, expect_error):
    canonical = arange((1, 1, 64, 32))
    path = _write(tmp_path, {"model/w": (canonical, TP2_ROWS, Identity(), canonical.shape)})
    index_path = tmp_path / "index.json"
    saved_index = index_path.read_text()
    index_json = json.loads(saved_index)
    index_json["state"]["model/w"]["chunks"]["data_offset"][0] = -1
    index_path.write_text(json.dumps(index_json))
    with expect_error(IncompleteCheckpointError, "negative data_offset"):
        list(dcp.iter_canonical(path))
    # A positive data_offset reaching past EOF while file size matches the index fails in _read_chunks.
    index_json = json.loads(saved_index)
    index_json["state"]["model/w"]["chunks"]["data_offset"][0] = 10**9
    index_path.write_text(json.dumps(index_json))
    with expect_error(IncompleteCheckpointError, "reaches past end of file"):
        list(dcp.iter_canonical(path))
    # Mismatched chunk nbytes is refused by read_index.
    index_json = json.loads(saved_index)
    index_json["state"]["model/w"]["chunks"]["nbytes"] = [16]
    index_path.write_text(json.dumps(index_json))
    with expect_error(CheckpointError, r"records 16 bytes, expected"):
        list(dcp.iter_canonical(path))
    # Legacy index without trainable_only defaults to False; non-bool trainable_only is refused.
    index_json = json.loads(saved_index)
    index_json.pop("trainable_only", None)
    index_path.write_text(json.dumps(index_json))
    assert dcp.read_index(path).trainable_only is False
    index_json["trainable_only"] = "true"
    with expect_error(CheckpointError, "trainable_only"):
        Index.from_json(index_json)
    index_path.write_text(json.dumps(index_json))
    with expect_error(CheckpointError, "trainable_only"):
        dcp.read_index(path)
    index_path.write_text(saved_index)

    data_file = sorted((tmp_path / "data").rglob("*.safetensors"))[0]
    data_file.write_bytes(data_file.read_bytes()[:-16])
    with expect_error(IncompleteCheckpointError, "truncated"):
        list(dcp.iter_canonical(path))
    data_file.unlink()
    with expect_error(CheckpointError, "missing"):
        list(dcp.iter_canonical(path))


def test_the_identity_hands_back_the_array_it_was_given():
    array = arange((1, 1, 32, 32))
    assert to_canonical(array, Identity(), array.shape) is array
    assert from_canonical(array, Identity(), array.shape) is array


def test_a_canonical_shape_the_transform_does_not_fill_is_refused(expect_error):
    with expect_error(LayoutError, "canonical"):
        to_canonical(arange((1, 1, 32, 32)), Identity(), (1, 1, 64, 32))
    with expect_error(LayoutError, "canonical"):
        to_canonical(arange((1, 1, 64, 32)), Pad(2, 50, 64), (1, 1, 60, 32))


def test_from_canonical_refuses_shape_mismatches(expect_error):
    with expect_error(LayoutError, "canonical"):
        from_canonical(arange((1, 1, 32, 32)), Identity(), (1, 1, 64, 32))
    with expect_error(LayoutError, "canonical"):
        from_canonical(arange((1, 1, 64, 32)), Identity(), (1, 1, 32, 32))
    with expect_error(LayoutError, "padded"):
        from_canonical(arange((1, 1, 50, 32)), Pad(2, 50, 64), (1, 1, 80, 32))


def test_from_canonical_lays_a_fused_weight_out_per_shard():
    """Each of two shards holds its piece of q, of k and of v, in that order: built here by slicing
    (``per_shard_fused``), independently of ``fused_segments``."""
    q, k, v = 64, 32, 32
    canonical = arange((1, 1, q + k + v, 32))
    transform = fused_segments(2, (q, k, v), 2)
    device = from_canonical(canonical, transform, canonical.shape)
    np.testing.assert_array_equal(device, per_shard_fused(canonical, (q, k, v), 2, dim=2))
    np.testing.assert_array_equal(to_canonical(device, transform, canonical.shape), canonical)


def test_from_canonical_fills_the_padding_rows_with_zeros(expect_error):
    canonical = arange((1, 1, 50, 32)) + 1  # no zeros of its own
    device = from_canonical(canonical, Pad(2, 50, 64), (1, 1, 64, 32))
    np.testing.assert_array_equal(device[:, :, :50], canonical)
    assert not device[:, :, 50:].any()
    with expect_error(LayoutError, "canonical"):  # more rows than the logical extent
        from_canonical(arange((1, 1, 60, 32)), Pad(2, 50, 64), (1, 1, 64, 32))


def _live(role, requires_grad=False, key="model/w", ref=None):
    """A stand-in for a ``LiveTensor``: ``only_trainable`` reads its role, key/param_ref and whether its tensor
    requires a gradient."""
    return SimpleNamespace(
        key=key,
        info=SimpleNamespace(role=role, param_ref=ref),
        tensor=SimpleNamespace(get_requires_grad=lambda: requires_grad),
    )


def test_canonical_parameters_refuses_missing_local_replica_group(expect_error, monkeypatch):
    """Multi-rank TP/FSDP where a replica group lives on another rank is refused before yielding anything."""
    replicated = world([R(), R()], (1, 2))
    live = [
        LiveTensor("model/local", SimpleNamespace(), info("model/local", replicated, (1, 1, 32, 32), Identity())),
        LiveTensor("model/w", SimpleNamespace(), info("model/w", TP2_ROWS, (1, 1, 64, 32), Identity())),
    ]
    monkeypatch.setattr(canonical_module, "check_fsdp_resharded", lambda model: None)
    monkeypatch.setattr(canonical_module, "collect_model", lambda model: live)
    monkeypatch.setattr(canonical_module, "local_coords", lambda: [(0, 0)])  # missing (0, 1)
    monkeypatch.setattr(
        canonical_module,
        "_read_live",
        lambda lt, chunks: (_ for _ in ()).throw(AssertionError("should fail before reading any parameter")),
    )
    with expect_error(CheckpointError, "not held by this rank"):
        next(dcp.canonical_parameters(object()))


def test_only_trainable_keeps_trained_parameters_and_every_buffer():
    trained = _live("param", True, key="model/a")
    frozen = _live("param", False, key="model/b")
    buffer = _live("buffer", key="model/buf")
    trained_opt = _live("optimizer_state", key="optimizer/exp_avg/a", ref="model/a")
    frozen_opt = _live("optimizer_state", key="optimizer/exp_avg/b", ref="model/b")
    unkeyed_opt = _live("optimizer_state", key="optimizer/other", ref=None)
    assert only_trainable([frozen, trained, buffer, trained_opt, frozen_opt, unkeyed_opt]) == [
        trained,
        buffer,
        trained_opt,
        unkeyed_opt,
    ]
    # A rank with no trainable parameters (e.g. a frozen pipeline stage) still keeps its buffers; the merged plan
    # checks that at least one rank has a trainable parameter.
    assert only_trainable([frozen, buffer, frozen_opt]) == [buffer]


def test_iter_canonical_refuses_undeclared_tp_fused_weight(tmp_path, expect_error, monkeypatch):
    kv = arange((1, 1, 64, 32))
    other = arange((1, 1, 32, 32)) + 1
    path = _write(
        tmp_path,
        {
            "model/layer/kv_linear/weight": (kv, TP2_ROWS, Identity(), kv.shape),
            "model/layer/other/weight": (other, TP2_ROWS, Identity(), other.shape),
        },
    )
    opened = []
    real_open = canonical_module.open_data_file
    monkeypatch.setattr(canonical_module, "open_data_file", lambda *a: (opened.append(a), real_open(*a))[1])
    with expect_error(LayoutError, "fused_segments"):
        list(dcp.iter_canonical(path))
    assert not opened  # refused before any data file is opened

    # Selecting only the non-fused weight succeeds.
    ((name, got),) = dcp.iter_canonical(path, names=["layer/other/weight"])
    assert name == "layer/other/weight"
    np.testing.assert_array_equal(got, other)

    # A declared fused weight or a non-TP (replicated / FSDP-only) fused weight passes.
    declared_dir = tmp_path / "declared"
    declared_dir.mkdir()
    declared_path = _write(
        declared_dir,
        {"model/layer/kv_linear/weight": (kv, TP2_ROWS, fused_segments(2, (32, 32), 2), kv.shape)},
    )
    np.testing.assert_array_equal(_read(declared_path, "layer/kv_linear/weight"), kv)

    single_dir = tmp_path / "single"
    single_dir.mkdir()
    single_path = _write(
        single_dir,
        {"model/layer/kv_linear/weight": (kv, world([R(), R()], (1, 2)), Identity(), kv.shape)},
    )
    np.testing.assert_array_equal(_read(single_path, "layer/kv_linear/weight"), kv)


def test_live_canonical_apis_refuse_undeclared_tp_fused_weight(expect_error, monkeypatch):
    """``canonical_parameters`` and ``assign_canonical`` refuse undeclared TP-sharded fused weights before reading or
    writing any tensor."""
    key = "model/layer/kv_linear/weight"
    live = LiveTensor(key, None, info(key, TP2_ROWS, (1, 1, 64, 32), Identity()), fused_name=True)
    monkeypatch.setattr(canonical_module, "check_fsdp_resharded", lambda model: None)
    monkeypatch.setattr(canonical_module, "reshard_fsdp_modules", lambda model: [])
    monkeypatch.setattr(canonical_module, "collect_model", lambda model: [live])
    monkeypatch.setattr(
        canonical_module,
        "local_coords",
        lambda: (_ for _ in ()).throw(AssertionError("should fail before reading device coords")),
    )
    with expect_error(LayoutError, "fused_segments"):
        list(dcp.canonical_parameters(object()))
    with expect_error(LayoutError, "fused_segments"):
        dcp.assign_canonical(object(), {"layer/kv_linear/weight": np.zeros((1, 1, 64, 32), np.float32)})


def test_iter_and_canonical_validate_role_and_names(tmp_path, expect_error, monkeypatch):
    """``iter_canonical`` refuses unknown or non-string roles, canonical readers refuse bare ``str``/``bytes``/
    ``bytearray`` or non-string elements in ``names``, and ``assign_canonical`` refuses non-string keys before
    resharding."""
    canonical = arange((1, 1, 32, 32))
    path = _write(tmp_path, {"model/w": (canonical, TP2_ROWS, Identity(), canonical.shape)})
    with expect_error(ValueError, "role"):
        list(dcp.iter_canonical(path, role="params"))
    with expect_error(ValueError, "role"):
        list(dcp.iter_canonical(path, role=["param"]))
    with expect_error(TypeError, "str"):
        list(dcp.iter_canonical(path, names="w"))
    with expect_error(TypeError, "bytes"):
        list(dcp.iter_canonical(path, names=b"w"))
    with expect_error(TypeError, "bytearray"):
        list(dcp.iter_canonical(path, names=bytearray(b"w")))
    with expect_error(TypeError, "only str"):
        list(dcp.iter_canonical(path, names=["w", 123]))
    with expect_error(TypeError, "str"):
        list(dcp.canonical_parameters(object(), names="w"))
    with expect_error(TypeError, "only str"):
        list(dcp.canonical_parameters(object(), names=["w", 123]))
    resharded = []
    monkeypatch.setattr(canonical_module, "reshard_fsdp_modules", lambda model: (resharded.append(True), [])[1])
    with expect_error(CheckpointError, "parameter names must be str"):
        dcp.assign_canonical(object(), {1: canonical, "w": canonical})
    assert resharded == []


def test_iter_canonical_defaults_role_by_prefix(tmp_path, expect_error):
    """Omitting ``role`` defaults to ``'param'`` for ``model/`` prefixes and ``None`` for other prefixes such as
    ``optimizer/``; when ``names`` is passed, omitted ``role`` looks up across every role while an explicit ``role``
    still filters."""
    w = arange((1, 1, 32, 32))
    buf = arange((1, 1, 32, 32)) + 1
    opt = arange((1, 1, 32, 32)) + 2
    path = _write(
        tmp_path,
        {
            "model/w": (w, TP2_ROWS, Identity(), w.shape),
            "model/buf": (buf, TP2_ROWS, Identity(), buf.shape),
            "optimizer/exp_avg/w": (opt, TP2_ROWS, Identity(), opt.shape),
        },
    )
    index_path = tmp_path / "index.json"
    index_json = json.loads(index_path.read_text())
    index_json["state"]["model/buf"]["role"] = "buffer"
    index_json["state"]["optimizer/exp_avg/w"]["role"] = "optimizer_state"
    index_path.write_text(json.dumps(index_json))

    assert [name for name, _ in dcp.iter_canonical(path)] == ["w"]
    assert [name for name, _ in dcp.iter_canonical(path, prefix="model/", role=None)] == ["buf", "w"]
    # Requesting a buffer by name succeeds with the default role; an explicit role still filters and names it.
    ((buf_name, got_buf),) = dcp.iter_canonical(path, names=["buf"])
    assert buf_name == "buf"
    np.testing.assert_array_equal(got_buf, buf)
    with expect_error(dcp.MissingKeyError, "of role 'param'"):
        list(dcp.iter_canonical(path, role="param", names=["buf"]))
    opt_items = list(dcp.iter_canonical(path, prefix="optimizer/"))
    assert [name for name, _ in opt_items] == ["exp_avg/w"]
    np.testing.assert_array_equal(opt_items[0][1], opt)
    assert [name for name, _ in dcp.iter_canonical(path, prefix="")] == [
        "model/buf",
        "model/w",
        "optimizer/exp_avg/w",
    ]
    assert list(dcp.iter_canonical(path, prefix="optimizer/", role="param")) == []


def test_canonical_apis_resolve_tied_weight_aliases(tmp_path, expect_error, monkeypatch):
    """A tied weight reachable under multiple ``live_keys`` can be requested or assigned by any of its names."""
    arr = arange((1, 1, 32, 32))
    single = world([R(), R()], (1, 1))
    base_info = info("model/embedding/weight", single, arr.shape, Identity())
    tied_info = dataclasses.replace(base_info, live_keys=("model/embedding/weight", "model/head/weight"))
    live = [LiveTensor("model/embedding/weight", SimpleNamespace(), tied_info)]

    reads = []
    monkeypatch.setattr(canonical_module, "check_fsdp_resharded", lambda model: None)
    monkeypatch.setattr(canonical_module, "reshard_fsdp_modules", lambda model: [])
    monkeypatch.setattr(canonical_module, "collect_model", lambda model: live)
    monkeypatch.setattr(canonical_module, "local_coords", lambda: [(0, 0)])
    monkeypatch.setattr(canonical_module, "mesh_device", lambda: SimpleNamespace(shape=(1, 1)))
    monkeypatch.setattr(canonical_module, "_read_live", lambda lt, chunks: (reads.append(lt.key), arr.copy())[1])

    assert [n for n, _ in dcp.canonical_parameters(object())] == ["embedding/weight"]
    reads.clear()
    ((got_name, got_arr),) = dcp.canonical_parameters(object(), names=["head/weight"])
    assert got_name == "head/weight"
    np.testing.assert_array_equal(got_arr, arr)
    assert reads == ["model/embedding/weight"]

    reads.clear()
    # Mutating the first yielded alias in place during streaming must not corrupt the subsequent alias.
    streamed = []
    for i, (n, a) in enumerate(dcp.canonical_parameters(object(), names=["embedding/weight", "head/weight"])):
        if i == 0:
            a *= 10.0
        streamed.append((n, a))
    assert [n for n, _ in streamed] == ["embedding/weight", "head/weight"]
    assert reads == ["model/embedding/weight"]  # read once even when both aliases are requested
    assert not np.shares_memory(streamed[0][1], streamed[1][1])
    np.testing.assert_array_equal(streamed[0][1], arr * 10.0)
    np.testing.assert_array_equal(streamed[1][1], arr)

    placed = []
    monkeypatch.setattr(canonical_module, "_place", lambda lt, shards, device, local: placed.append(lt.key))
    monkeypatch.setattr(canonical_module, "check_label_unchanged", lambda lt, when: None)
    dcp.assign_canonical(object(), {"head/weight": arr})
    assert placed == ["model/embedding/weight"]

    placed.clear()
    with expect_error(CheckpointError, "same tied parameter"):
        dcp.assign_canonical(object(), {"embedding/weight": arr, "head/weight": arr})
    assert placed == []

    # iter_canonical also resolves tied aliases from entry.live_keys, reading the entry once.
    path = _write(tmp_path, {"model/embedding/weight": (arr, TP2_ROWS, Identity(), arr.shape)})
    index_path = tmp_path / "index.json"
    index_json = json.loads(index_path.read_text())
    index_json["state"]["model/embedding/weight"]["live_keys"] = ["model/embedding/weight", "model/head/weight"]
    index_path.write_text(json.dumps(index_json))

    chunk_reads = []
    real_read_chunks = canonical_module._read_chunks
    monkeypatch.setattr(
        canonical_module,
        "_read_chunks",
        lambda ckpt_dir, index, entry, files: (
            chunk_reads.append(entry.key),
            real_read_chunks(ckpt_dir, index, entry, files),
        )[1],
    )
    ((name, got),) = dcp.iter_canonical(path, names=["head/weight"])
    assert name == "head/weight"
    np.testing.assert_array_equal(got, arr)
    assert chunk_reads == ["model/embedding/weight"]

    chunk_reads.clear()
    streamed_ckpt = []
    for i, (n, a) in enumerate(dcp.iter_canonical(path, names=["embedding/weight", "head/weight"])):
        if i == 0:
            a *= 10.0
        streamed_ckpt.append((n, a))
    assert [n for n, _ in streamed_ckpt] == ["embedding/weight", "head/weight"]
    assert chunk_reads == ["model/embedding/weight"]
    assert not np.shares_memory(streamed_ckpt[0][1], streamed_ckpt[1][1])
    np.testing.assert_array_equal(streamed_ckpt[0][1], arr * 10.0)
    np.testing.assert_array_equal(streamed_ckpt[1][1], arr)

    # Requesting a tied alias under a sub-prefix that differs from the primary key's prefix also resolves it.
    ((sub_name, sub_got),) = dcp.iter_canonical(path, prefix="model/head/", names=["weight"])
    assert sub_name == "weight"
    np.testing.assert_array_equal(sub_got, arr)


def test_assign_canonical_reports_partial_update_on_midway_failure(expect_error, monkeypatch):
    """A failure after ``assign_canonical`` has updated at least one parameter reports that the model is partly
    updated."""
    arr = arange((1, 1, 32, 32))
    single = world([R(), R()], (1, 1))
    live = [
        LiveTensor("model/a", SimpleNamespace(), info("model/a", single, arr.shape, Identity())),
        LiveTensor("model/b", SimpleNamespace(), info("model/b", single, arr.shape, Identity())),
    ]
    monkeypatch.setattr(canonical_module, "reshard_fsdp_modules", lambda model: [])
    monkeypatch.setattr(canonical_module, "collect_model", lambda model: live)
    monkeypatch.setattr(canonical_module, "local_coords", lambda: [(0, 0)])
    monkeypatch.setattr(canonical_module, "mesh_device", lambda: SimpleNamespace(shape=(1, 1)))
    monkeypatch.setattr(canonical_module, "check_label_unchanged", lambda lt, when: None)

    def fail_on_b(lt, shards, device, local):
        if lt.key == "model/b":
            raise RuntimeError("simulated device failure")

    monkeypatch.setattr(canonical_module, "_place", fail_on_b)
    with expect_error(
        CheckpointError,
        r"assign_canonical failed at b after 1 of 2 parameters were updated \(the first: a\); "
        r"the model is partly updated: assign again or discard it",
    ):
        dcp.assign_canonical(object(), {"a": arr, "b": arr})

    # A failure in check_label_unchanged after the first tensor was installed also counts it as updated.
    monkeypatch.setattr(canonical_module, "_place", lambda lt, shards, device, local: None)
    monkeypatch.setattr(
        canonical_module,
        "check_label_unchanged",
        lambda lt, when: (_ for _ in ()).throw(RuntimeError("label drifted")),
    )
    with expect_error(
        CheckpointError,
        r"assign_canonical failed at a after 1 of 2 parameters were updated \(the first: a\); "
        r"the model is partly updated",
    ):
        dcp.assign_canonical(object(), {"a": arr, "b": arr})

    # A failure on the first tensor before placement completes on a non-shared mesh does not claim a partial update.
    monkeypatch.setattr(canonical_module, "check_label_unchanged", lambda lt, when: None)
    monkeypatch.setattr(
        canonical_module,
        "_place",
        lambda lt, shards, device, local: (_ for _ in ()).throw(RuntimeError("failed immediately")),
    )
    with expect_error(CheckpointError, r"placing the parameters failed: RuntimeError: failed immediately"):
        dcp.assign_canonical(object(), {"a": arr, "b": arr})


def test_assign_canonical_aligns_unaligned_buffers_and_refuses_unsupported_param_dtype(expect_error, monkeypatch):
    """Unaligned C-contiguous buffers are aligned before placement, and unsupported live parameter dtypes raise
    ``DtypeMismatchError``."""
    single = world([R(), R()], (1, 1))
    f32_live = [
        LiveTensor("model/w", SimpleNamespace(), info("model/w", single, (1, 1, 4, 4), Identity(), dtype="F32"))
    ]
    seen = []
    monkeypatch.setattr(canonical_module, "reshard_fsdp_modules", lambda model: [])
    monkeypatch.setattr(canonical_module, "collect_model", lambda model: f32_live)
    monkeypatch.setattr(canonical_module, "local_coords", lambda: [(0, 0)])
    monkeypatch.setattr(canonical_module, "mesh_device", lambda: SimpleNamespace(shape=(1, 1)))
    monkeypatch.setattr(canonical_module, "check_label_unchanged", lambda lt, when: None)
    monkeypatch.setattr(canonical_module, "_place", lambda lt, shards, device, local: seen.append(shards))

    # Build a C-contiguous float32 array starting at byte offset 1 (unaligned for float32).
    raw = bytearray(1 + 16 * 4)
    unaligned = np.frombuffer(raw, dtype=np.float32, count=16, offset=1).reshape(1, 1, 4, 4)
    unaligned[...] = arange((1, 1, 4, 4))
    assert unaligned.flags.c_contiguous and not unaligned.flags.aligned
    dcp.assign_canonical(object(), {"w": unaligned})
    shard = seen[0][()]
    assert shard.flags.c_contiguous and shard.flags.aligned
    np.testing.assert_array_equal(shard, unaligned)

    # All NUMPY_CARRIERS integer dtypes are supported as full inverse of canonical_parameters; unknown dtypes fail.
    for dtype_name, np_dtype, values in (
        ("I32", np.int32, np.arange(-8, 8, dtype=np.int32).reshape(1, 1, 4, 4)),
        ("U32", np.uint32, np.arange(16, dtype=np.uint32).reshape(1, 1, 4, 4)),
        ("U16", np.uint16, np.arange(16, dtype=np.uint16).reshape(1, 1, 4, 4)),
        ("U8", np.uint8, np.arange(16, dtype=np.uint8).reshape(1, 1, 4, 4)),
        ("I8", np.int8, np.arange(-8, 8, dtype=np.int8).reshape(1, 1, 4, 4)),
    ):
        int_live = [
            LiveTensor(
                "model/w", SimpleNamespace(), info("model/w", single, (1, 1, 4, 4), Identity(), dtype=dtype_name)
            )
        ]
        seen.clear()
        monkeypatch.setattr(canonical_module, "collect_model", lambda model, live=int_live: live)
        dcp.assign_canonical(object(), {"w": values})
        assert seen[0][()].dtype == np.dtype(np_dtype)
        np.testing.assert_array_equal(seen[0][()], values)

    # In-range integer narrowing/widening succeeds cleanly.
    u8_live = [LiveTensor("model/w", SimpleNamespace(), info("model/w", single, (1, 1, 4, 4), Identity(), dtype="U8"))]
    seen.clear()
    monkeypatch.setattr(canonical_module, "collect_model", lambda model: u8_live)
    dcp.assign_canonical(object(), {"w": np.arange(16, dtype=np.int64).reshape(1, 1, 4, 4)})
    assert seen[0][()].dtype == np.uint8
    np.testing.assert_array_equal(seen[0][()], np.arange(16, dtype=np.uint8).reshape(1, 1, 4, 4))

    bad_dtype_live = [
        LiveTensor("model/w", SimpleNamespace(), info("model/w", single, (1, 1, 4, 4), Identity(), dtype="F16"))
    ]
    monkeypatch.setattr(canonical_module, "collect_model", lambda model: bad_dtype_live)
    with expect_error(dcp.DtypeMismatchError, "assign_canonical supports"):
        dcp.assign_canonical(object(), {"w": np.zeros((1, 1, 4, 4), dtype=np.float16)})


def test_assign_canonical_refuses_lossy_overflowing_and_non_finite_conversions(expect_error, monkeypatch):
    """``assign_canonical`` refuses float64 downcasts, cross-kind casts, non-finite inputs, float->bf16 overflow,
    and out-of-range integer casts before placing any parameter."""
    single = world([R(), R()], (1, 1))
    shape = (1, 1, 4, 4)
    placed: dict[str, np.ndarray] = {}
    monkeypatch.setattr(canonical_module, "reshard_fsdp_modules", lambda model: [])
    monkeypatch.setattr(canonical_module, "local_coords", lambda: [(0, 0)])
    monkeypatch.setattr(canonical_module, "mesh_device", lambda: SimpleNamespace(shape=(1, 1)))
    monkeypatch.setattr(canonical_module, "check_label_unchanged", lambda lt, when: None)
    monkeypatch.setattr(
        canonical_module, "_place", lambda lt, shards, device, local: placed.__setitem__(lt.key, shards[()])
    )

    # Two parameters ("a" valid, "b" bad) ensure every refusal happens before any placement.
    bf16_live = [
        LiveTensor("model/a", SimpleNamespace(), info("model/a", single, shape, Identity(), dtype="BF16")),
        LiveTensor("model/b", SimpleNamespace(), info("model/b", single, shape, Identity(), dtype="BF16")),
    ]
    valid_bf16 = np.ones(shape, dtype=ml_dtypes.bfloat16)
    monkeypatch.setattr(canonical_module, "collect_model", lambda model: bf16_live)

    # float16 and big-endian float32 convert cleanly to native BF16 carrier bytes (uint16).
    f16_vals = (np.arange(16, dtype=np.float16).reshape(shape) - 4) * np.float16(0.5)
    be_f32_vals = (np.arange(16, dtype=">f4").reshape(shape) + 1.25).astype(">f4")
    dcp.assign_canonical(object(), {"a": f16_vals, "b": be_f32_vals})
    assert list(placed) == ["model/a", "model/b"]
    assert placed["model/a"].dtype == np.uint16
    assert placed["model/b"].dtype == np.uint16
    np.testing.assert_array_equal(placed["model/a"].view(ml_dtypes.bfloat16), f16_vals.astype(ml_dtypes.bfloat16))
    np.testing.assert_array_equal(placed["model/b"].view(ml_dtypes.bfloat16), be_f32_vals.astype(ml_dtypes.bfloat16))
    placed.clear()

    # float64 -> BF16 silent downcast is refused.
    with expect_error(dcp.DtypeMismatchError, "refusing silent downcast"):
        dcp.assign_canonical(object(), {"a": valid_bf16, "b": np.ones(shape, dtype=np.float64)})
    assert placed == {}

    # Integer and bool arrays -> floating parameter are refused.
    with expect_error(dcp.DtypeMismatchError, "cannot convert"):
        dcp.assign_canonical(object(), {"a": valid_bf16, "b": np.ones(shape, dtype=np.int32)})
    assert placed == {}
    with expect_error(dcp.DtypeMismatchError, "cannot convert"):
        dcp.assign_canonical(object(), {"a": valid_bf16, "b": np.ones(shape, dtype=np.bool_)})
    assert placed == {}

    # Finite float32 overflowing BF16 max (~3.39e38) to inf is refused.
    overflow_f32 = np.full(shape, 3.4e38, dtype=np.float32)
    assert np.all(np.isfinite(overflow_f32))
    with expect_error(dcp.DtypeMismatchError, "overflows to non-finite"):
        dcp.assign_canonical(object(), {"a": valid_bf16, "b": overflow_f32})
    assert placed == {}

    # Non-finite inputs (NaN / Inf) are refused for both float32 and exact-dtype bfloat16 arrays.
    for bad in (
        np.full(shape, np.nan, dtype=np.float32),
        np.full(shape, np.inf, dtype=ml_dtypes.bfloat16),
    ):
        with expect_error(CheckpointError, "non-finite"):
            dcp.assign_canonical(object(), {"a": valid_bf16, "b": bad})
        assert placed == {}

    # F32 target accepts big-endian float32 (normalized to native) and refuses float64 / integer arrays.
    f32_live = [LiveTensor("model/w", SimpleNamespace(), info("model/w", single, shape, Identity(), dtype="F32"))]
    monkeypatch.setattr(canonical_module, "collect_model", lambda model: f32_live)
    dcp.assign_canonical(object(), {"w": be_f32_vals})
    assert placed["model/w"].dtype == np.dtype(np.float32)
    np.testing.assert_array_equal(placed["model/w"], be_f32_vals.astype(np.float32))
    placed.clear()
    with expect_error(dcp.DtypeMismatchError, "refusing silent downcast"):
        dcp.assign_canonical(object(), {"w": np.ones(shape, dtype=np.float64)})
    with expect_error(dcp.DtypeMismatchError, "cannot convert"):
        dcp.assign_canonical(object(), {"w": np.ones(shape, dtype=np.int32)})
    assert placed == {}

    # Integer targets accept big-endian ints (normalized to native) and refuse floats, bools, timedelta64,
    # and out-of-range / sign-wrapping integers before any placement.
    i32_live = [LiveTensor("model/w", SimpleNamespace(), info("model/w", single, shape, Identity(), dtype="I32"))]
    monkeypatch.setattr(canonical_module, "collect_model", lambda model: i32_live)
    be_i32_vals = np.arange(-8, 8, dtype=">i4").reshape(shape)
    dcp.assign_canonical(object(), {"w": be_i32_vals})
    assert placed["model/w"].dtype == np.dtype(np.int32)
    np.testing.assert_array_equal(placed["model/w"], be_i32_vals.astype(np.int32))
    placed.clear()
    for td_dtype in ("timedelta64[ns]", "timedelta64[s]"):
        with expect_error(dcp.DtypeMismatchError, "cannot convert"):
            dcp.assign_canonical(object(), {"w": np.arange(16, dtype=td_dtype).reshape(shape)})
    if hasattr(np.dtypes, "StringDType"):
        with expect_error(dcp.DtypeMismatchError, "cannot convert"):
            dcp.assign_canonical(object(), {"w": np.full(shape, "x", dtype=np.dtypes.StringDType())})
    assert placed == {}

    int_live = [
        LiveTensor("model/a", SimpleNamespace(), info("model/a", single, shape, Identity(), dtype="U8")),
        LiveTensor("model/b", SimpleNamespace(), info("model/b", single, shape, Identity(), dtype="U8")),
    ]
    valid_u8 = np.ones(shape, dtype=np.uint8)
    monkeypatch.setattr(canonical_module, "collect_model", lambda model: int_live)
    with expect_error(dcp.DtypeMismatchError, "cannot convert"):
        dcp.assign_canonical(object(), {"a": valid_u8, "b": np.ones(shape, dtype=np.float32)})
    assert placed == {}
    with expect_error(dcp.DtypeMismatchError, "cannot convert"):
        dcp.assign_canonical(object(), {"a": valid_u8, "b": np.ones(shape, dtype=np.bool_)})
    assert placed == {}
    with expect_error(dcp.DtypeMismatchError, "out of range"):
        dcp.assign_canonical(object(), {"a": valid_u8, "b": np.full(shape, -1, dtype=np.int32)})
    assert placed == {}
    with expect_error(dcp.DtypeMismatchError, "out of range"):
        dcp.assign_canonical(object(), {"a": valid_u8, "b": np.full(shape, 256, dtype=np.int32)})
    assert placed == {}

    i8_live = [LiveTensor("model/w", SimpleNamespace(), info("model/w", single, shape, Identity(), dtype="I8"))]
    monkeypatch.setattr(canonical_module, "collect_model", lambda model: i8_live)
    with expect_error(dcp.DtypeMismatchError, "out of range"):
        dcp.assign_canonical(object(), {"w": np.full(shape, 200, dtype=np.uint8)})
    assert placed == {}


def test_trainable_only_filters_frozen_params_from_optimizer_param_groups():
    """``frozen_param_names`` and ``filter_trainable_scalars`` strip frozen parameter FQNs (including tied aliases)
    from ``optimizer/param_groups.<g>.params``, so a ``trainable_only`` save and load agree whether the optimizer was
    built before freezing or over only the trainable parameters."""
    live = [
        SimpleNamespace(
            key="model/train_w",
            info=SimpleNamespace(role="param", live_keys=("model/train_w",)),
            tensor=SimpleNamespace(get_requires_grad=lambda: True),
        ),
        SimpleNamespace(
            key="model/frozen_w",
            info=SimpleNamespace(role="param", live_keys=("model/frozen_w", "model/frozen_alias")),
            tensor=SimpleNamespace(get_requires_grad=lambda: False),
        ),
        SimpleNamespace(
            key="model/buf",
            info=SimpleNamespace(role="buffer", live_keys=("model/buf",)),
            tensor=SimpleNamespace(get_requires_grad=lambda: False),
        ),
    ]
    excluded = frozen_param_names(live)
    assert excluded == {"frozen_w", "frozen_alias"}

    raw_scalars = {
        "optimizer/steps": 5,
        "optimizer/num_param_groups": 1,
        "optimizer/param_groups.0.params": "train_w\nfrozen_w\nfrozen_alias",
    }
    saved_scalars = filter_trainable_scalars(raw_scalars, excluded)
    assert saved_scalars["optimizer/param_groups.0.params"] == "train_w"
    assert saved_scalars["optimizer/steps"] == 5

    # Scenario A: saved with built-before-freezing optimizer, loaded with trainable-only optimizer.
    trainable_opt = SimpleNamespace(get_state_dict=lambda: {"num_param_groups": 1, "param_groups.0.params": "train_w"})
    check_param_groups(trainable_opt, saved_scalars, strict=True, excluded=excluded)
    check_member_union(saved_scalars, [live_group_members(trainable_opt, excluded=excluded)])

    # Scenario B: saved with trainable-only optimizer, loaded with built-before-freezing optimizer (strict and non-strict).
    full_opt = SimpleNamespace(
        get_state_dict=lambda: {"num_param_groups": 1, "param_groups.0.params": "train_w\nfrozen_w"}
    )
    for strict in (True, False):
        check_param_groups(full_opt, saved_scalars, strict=strict, excluded=excluded)
    check_member_union(saved_scalars, [live_group_members(full_opt, excluded=excluded)])


def test_assign_canonical_converts_one_parameter_at_a_time(monkeypatch):
    """Dtype conversion happens per parameter in ``place()`` rather than keeping every converted array alive at once."""
    single = world([R(), R()], (1, 1))
    shape = (1, 1, 512, 512)
    count = 8
    live = [
        LiveTensor(f"model/w{i}", SimpleNamespace(), info(f"model/w{i}", single, shape, Identity(), dtype="BF16"))
        for i in range(count)
    ]
    inputs = {f"w{i}": np.ones(shape, dtype=np.float32) for i in range(count)}

    monkeypatch.setattr(canonical_module, "reshard_fsdp_modules", lambda model: [])
    monkeypatch.setattr(canonical_module, "collect_model", lambda model: live)
    monkeypatch.setattr(canonical_module, "mesh_device", lambda: object())
    monkeypatch.setattr(canonical_module, "local_coords", lambda: [(0, 0)])
    monkeypatch.setattr(canonical_module, "_shares_mesh", lambda local, dev: False)
    monkeypatch.setattr(canonical_module, "_place", lambda lt, shards, dev, local: None)
    monkeypatch.setattr(canonical_module, "check_label_unchanged", lambda lt, where: None)

    one_converted_bytes = 512 * 512 * 2
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        before, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        dcp.assign_canonical(object(), inputs)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()

    assert peak - before < 3 * one_converted_bytes


def test_bf16_range_blocks_handles_extremes_non_finite_and_strided(expect_error, monkeypatch):
    """Blocked float32 range checks for bfloat16 match direct min/max across block boundaries, extremes,
    ``-0.0``, NaN/Inf in any block, and non-contiguous views."""
    from ttml.common import utils as common_utils

    monkeypatch.setattr(common_utils, "FINITE_RANGE_BLOCK", 5)
    bf16_max = ml_dtypes.finfo(ml_dtypes.bfloat16).max

    # 13 elements -> blocks of 5, 5, 3; includes -0.0 and +/- bf16 max across blocks.
    vals = np.array(
        [-0.0, 1.0, -2.5, 0.5, 3.0, -bf16_max, 0.25, 4.0, -1.0, 2.0, 0.0, bf16_max, -0.5],
        dtype=ml_dtypes.bfloat16,
    )
    lo, hi = common_utils.finite_range(vals, widen_f32=True, stop_on_nonfinite=True)
    assert lo == np.float32(-bf16_max) and hi == np.float32(bf16_max)
    canonical_module._check_assign_dtype("w", vals, "BF16")
    canonical_module._check_assign_dtype("w", vals, "F32")

    # Non-finite values in first, middle, and partial tail blocks are all refused.
    for bad_val in (np.nan, np.inf, -np.inf):
        for idx in (0, 7, 12):
            bad = vals.copy()
            bad[idx] = ml_dtypes.bfloat16(bad_val)
            with expect_error(CheckpointError, "non-finite"):
                canonical_module._check_assign_dtype("w", bad, "BF16")

    # F-contiguous and non-contiguous strided views spanning multiple blocks.
    grid = np.arange(-12, 12, dtype=ml_dtypes.bfloat16).reshape(4, 6)
    f_contig = np.asfortranarray(grid)
    assert f_contig.flags.f_contiguous and not f_contig.flags.c_contiguous
    assert common_utils.finite_range(f_contig, widen_f32=True, stop_on_nonfinite=True) == (
        np.float32(-12.0),
        np.float32(11.0),
    )

    strided = np.arange(-24, 24, dtype=ml_dtypes.bfloat16).reshape(6, 8)[::2, ::2]
    assert not strided.flags.c_contiguous and not strided.flags.f_contiguous
    assert common_utils.finite_range(strided, widen_f32=True, stop_on_nonfinite=True) == (
        np.float32(-24.0),
        np.float32(14.0),
    )
    canonical_module._check_assign_dtype("w", strided, "BF16")

    strided_bad = np.arange(48, dtype=ml_dtypes.bfloat16).reshape(6, 8)
    strided_bad[4, 6] = ml_dtypes.bfloat16(np.nan)
    with expect_error(CheckpointError, "non-finite"):
        canonical_module._check_assign_dtype("w", strided_bad[::2, ::2], "BF16")

    # Direct helper boundaries: iter_bounded_chunks chunk sizes & C-order reconstruction, explicit block_elems,
    # invalid block_elems <= 0 / bool, all-NaN non-contiguous skip vs stop_on_nonfinite short-circuit, and
    # range_fits_dtype warning-free overflow check outside np.errstate.
    import warnings

    nc_4d = np.arange(96, dtype=np.float32).reshape(1, 1, 8, 12)[:, :, ::2, ::3]
    chunks = list(common_utils.iter_bounded_chunks(nc_4d, 5))
    assert chunks and all(chunk.size <= 5 for chunk in chunks)
    np.testing.assert_array_equal(
        np.concatenate([np.ascontiguousarray(c).reshape(-1) for c in chunks]),
        np.ascontiguousarray(nc_4d).reshape(-1),
    )
    for bad_blk in (0, -1):
        with expect_error(ValueError, "block_elems must be positive"):
            common_utils.iter_bounded_chunks(nc_4d, bad_blk)
        with expect_error(ValueError, "block_elems must be positive"):
            common_utils.finite_range(nc_4d, block_elems=bad_blk)
    with expect_error(TypeError, "block_elems must be int"):
        common_utils.iter_bounded_chunks(nc_4d, True)

    assert common_utils.finite_range(nc_4d, block_elems=5) == (np.float32(0.0), np.float32(81.0))
    all_nan_nc = np.full((6, 6), np.nan, dtype=ml_dtypes.bfloat16)[::2, ::2]
    assert common_utils.finite_range(all_nan_nc, widen_f32=True, stop_on_nonfinite=False, block_elems=3) == (None, None)
    lo_stop, hi_stop = common_utils.finite_range(
        np.array([np.nan, 1.0, 2.0, 3.0, 4.0, 5.0], dtype=ml_dtypes.bfloat16),
        widen_f32=True,
        stop_on_nonfinite=True,
        block_elems=2,
    )
    assert not (np.isfinite(lo_stop) and np.isfinite(hi_stop))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert common_utils.range_fits_dtype(np.float32(-1e5), np.float32(1e5), np.dtype(np.float16)) is False
        assert common_utils.range_fits_dtype(np.float32(-100.0), np.float32(100.0), np.dtype(np.float16)) is True
    assert not caught, f"range_fits_dtype emitted unexpected warnings: {caught}"


def test_yield_aliases_releases_array_reference_before_next_yield():
    import weakref

    arr = np.zeros((4, 2), dtype=np.float32)
    ref = weakref.ref(arr)
    gen = canonical_module._yield_aliases(["only"], arr)
    del arr
    name, yielded = next(gen)
    assert name == "only"
    del yielded
    # Generator is still suspended right after yielding, yet holds no reference to the array.
    assert ref() is None


def test_iter_canonical_default_order_is_sorted_and_preserve_order_is_opt_in(tmp_path, monkeypatch, expect_error):
    """Public ``iter_canonical`` keeps deterministic sorted key order even when ``names`` is a set or reversed list;
    ``preserve_order=True`` streams in ``names`` order, rejects unordered sets, and releases each array before the next.
    """
    import weakref

    a = arange((1, 1, 32, 32))
    b = arange((1, 1, 32, 32)) + 100
    c = arange((1, 1, 32, 32)) + 200
    path = _write(
        tmp_path,
        {
            "model/blocks/10/w": (c, TP2_ROWS, Identity(), c.shape),
            "model/blocks/2/w": (b, TP2_ROWS, Identity(), b.shape),
            "model/tok_emb": (a, TP2_ROWS, Identity(), a.shape),
        },
    )
    requested = ["tok_emb", "blocks/2/w", "blocks/10/w"]

    # Public iter_canonical yields in sorted key order regardless of names order (including sets).
    assert [name for name, _ in dcp.iter_canonical(path, names=requested)] == ["blocks/10/w", "blocks/2/w", "tok_emb"]
    assert [name for name, _ in dcp.iter_canonical(path, names=set(requested))] == [
        "blocks/10/w",
        "blocks/2/w",
        "tok_emb",
    ]
    with expect_error(TypeError, "ordered iterable"):
        dcp.iter_canonical(path, names=set(requested), preserve_order=True)

    # Public iter_canonical(..., preserve_order=True, index=...) preserves names order and releases each array promptly.
    index = dcp.read_index(path)
    refs: dict[str, weakref.ref] = {}
    orig_read_chunks = canonical_module._read_chunks

    def tracking_read_chunks(ckpt_dir, idx, entry, files):
        arr = orig_read_chunks(ckpt_dir, idx, entry, files)
        refs[entry.key] = weakref.ref(arr)
        return arr

    monkeypatch.setattr(canonical_module, "_read_chunks", tracking_read_chunks)
    gen = dcp.iter_canonical(path, role="param", names=requested, preserve_order=True, index=index)
    got_names: list[str] = []
    for name, arr in gen:
        got_names.append(name)
        del arr
        assert refs[f"model/{name}"]() is None
    assert got_names == requested

    # Public canonical_parameters and inspect_model respect roles and preserve_order.
    buf_info = dcp.TensorInfo(
        key="model/buf",
        role="buffer",
        dtype="F32",
        layout="TILE",
        label=TP2_ROWS,
        local_shape=(1, 1, 16, 32),
        transform=Identity(),
        live_keys=("model/buf",),
        tp_split=(1, 1, 2, 1),
    )
    live_items = [
        LiveTensor(
            key="model/blocks/10/w",
            tensor=None,
            info=info("model/blocks/10/w", TP2_ROWS, c.shape, Identity()),
            fused_name=False,
        ),
        LiveTensor(
            key="model/blocks/2/w",
            tensor=None,
            info=info("model/blocks/2/w", TP2_ROWS, b.shape, Identity()),
            fused_name=False,
        ),
        LiveTensor(
            key="model/tok_emb",
            tensor=None,
            info=info("model/tok_emb", TP2_ROWS, a.shape, Identity()),
            fused_name=False,
        ),
        LiveTensor(key="model/buf", tensor=None, info=buf_info, fused_name=False),
    ]
    by_key = {"model/blocks/10/w": c, "model/blocks/2/w": b, "model/tok_emb": a, "model/buf": a}
    monkeypatch.setattr(canonical_module, "check_fsdp_resharded", lambda m: None)
    monkeypatch.setattr(canonical_module, "collect_model", lambda m: live_items)
    monkeypatch.setattr(canonical_module, "local_coords", lambda: [(0, 0), (0, 1)])
    monkeypatch.setattr(canonical_module, "_read_live", lambda live, chunks: by_key[live.key].copy())

    assert sorted(dcp.inspect_model(object())) == ["blocks/10/w", "blocks/2/w", "tok_emb"]
    assert sorted(dcp.inspect_model(object(), roles=("param", "buffer"))) == [
        "blocks/10/w",
        "blocks/2/w",
        "buf",
        "tok_emb",
    ]
    assert sorted(dcp.inspect_model(object(), roles=None)) == ["blocks/10/w", "blocks/2/w", "buf", "tok_emb"]
    with expect_error(TypeError, "iterable of role names"):
        dcp.inspect_model(object(), roles="param")
    with expect_error(ValueError, "roles elements"):
        dcp.inspect_model(object(), roles=("bogus",))
    with expect_error(ValueError, "non-empty"):
        dcp.inspect_model(object(), roles=())

    def _raise_gathered(m):
        raise dcp.CheckpointError("FSDP module is gathered")

    monkeypatch.setattr(canonical_module, "check_fsdp_resharded", _raise_gathered)
    with expect_error(dcp.CheckpointError, "gathered"):
        dcp.inspect_model(object())
    monkeypatch.setattr(canonical_module, "check_fsdp_resharded", lambda m: None)

    default_order = [name for name, _ in dcp.canonical_parameters(object(), names=requested)]
    assert default_order == ["blocks/10/w", "blocks/2/w", "tok_emb"]

    preserved_order = [name for name, _ in dcp.canonical_parameters(object(), names=requested, preserve_order=True)]
    assert preserved_order == requested

    with_buf = [
        name
        for name, _ in dcp.canonical_parameters(
            object(), names=["buf", "tok_emb"], roles=("param", "buffer"), preserve_order=True
        )
    ]
    assert with_buf == ["buf", "tok_emb"]

    with expect_error(TypeError, "ordered iterable"):
        dcp.canonical_parameters(object(), names=set(requested), preserve_order=True)
    # Ordered dict.keys() is accepted with preserve_order=True, while Mapping roles and non-Index index are rejected.
    from_keys = [
        name
        for name, _ in dcp.canonical_parameters(object(), names=dict.fromkeys(requested).keys(), preserve_order=True)
    ]
    assert from_keys == requested
    with expect_error(TypeError, "iterable of role names"):
        dcp.inspect_model(object(), roles={"param": 1})
    with expect_error(ValueError, "roles elements must be in"):
        dcp.inspect_model(object(), roles=("optimizer_state",))
    with expect_error(ValueError, "roles elements must be in"):
        dcp.canonical_parameters(object(), roles=("optimizer_state",))
    with expect_error(TypeError, "Index or None"):
        dcp.iter_canonical("unused", index="bad")

    # preserve_order=True groups non-adjacent aliases of one tied parameter at the first alias's position (single read).
    tied_info = info("model/tok_emb", TP2_ROWS, a.shape, Identity())
    tied_info = dataclasses.replace(tied_info, live_keys=("model/tok_emb", "model/head"))
    tied_live = [
        LiveTensor(key="model/tok_emb", tensor=None, info=tied_info, fused_name=False),
        LiveTensor(
            key="model/blocks/2/w",
            tensor=None,
            info=info("model/blocks/2/w", TP2_ROWS, b.shape, Identity()),
            fused_name=False,
        ),
    ]
    read_keys: list[str] = []
    monkeypatch.setattr(canonical_module, "collect_model", lambda m: tied_live)
    monkeypatch.setattr(
        canonical_module,
        "_read_live",
        lambda live, chunks: (read_keys.append(live.key), by_key[live.key].copy())[1],
    )
    grouped = [
        name
        for name, _ in dcp.canonical_parameters(object(), names=["head", "blocks/2/w", "tok_emb"], preserve_order=True)
    ]
    assert grouped == ["head", "tok_emb", "blocks/2/w"]
    assert read_keys == ["model/tok_emb", "model/blocks/2/w"]


def test_extract_local_shards_copies_and_detaches_sharded_slices():
    arr = np.arange(8 * 4, dtype=np.float32).reshape(1, 1, 8, 4)
    lt = LiveTensor(
        key="model/w",
        tensor=None,
        info=info("model/w", TP2_ROWS, arr.shape, Identity(), dtype="F32"),
        fused_name=False,
    )

    # When this rank owns every shard, contiguous row slices avoid an extra 2x RAM copy.
    shards = canonical_module._extract_local_shards(lt, arr, {(0, 0), (0, 1)})
    assert set(shards) == {(0,), (1,)}
    assert np.array_equal(shards[(0,)], arr[:, :, :4, :])
    assert np.array_equal(shards[(1,)], arr[:, :, 4:, :])
    for shard in shards.values():
        assert shard.flags["C_CONTIGUOUS"]
        assert shard.flags["ALIGNED"]
        assert np.shares_memory(shard, arr)

    # When this rank owns a strict subset of shards, slices detach so the larger global array can be freed.
    partial = canonical_module._extract_local_shards(lt, arr, {(0, 1)})
    assert set(partial) == {(1,)}
    assert np.array_equal(partial[(1,)], arr[:, :, 4:, :])
    assert not np.shares_memory(partial[(1,)], arr)


def test_assign_canonical_stream_padding_dtype_and_partial_failure(monkeypatch, expect_error):
    w_info = info("model/w", TP2_ROWS, (1, 1, 8, 4), Identity(), dtype="BF16")
    v_info = info("model/v", TP2_ROWS, (1, 1, 8, 4), Identity(), dtype="F32")
    live = [
        LiveTensor(key="model/w", tensor=None, info=w_info, fused_name=False),
        LiveTensor(key="model/v", tensor=None, info=v_info, fused_name=False),
    ]
    placed_shards: dict[str, dict] = {}
    reshard_calls = 0

    def fake_reshard(_model):
        nonlocal reshard_calls
        reshard_calls += 1
        return []

    monkeypatch.setattr(canonical_module, "reshard_fsdp_modules", fake_reshard)
    monkeypatch.setattr(canonical_module, "collect_model", lambda _m: live)
    monkeypatch.setattr(canonical_module, "mesh_device", lambda: SimpleNamespace(shape=(1, 2)))
    monkeypatch.setattr(canonical_module, "local_coords", lambda: [(0, 0), (0, 1)])
    monkeypatch.setattr(
        canonical_module, "_place", lambda lt, shards, dev, loc: placed_shards.__setitem__(lt.key, shards)
    )
    monkeypatch.setattr(canonical_module, "check_label_unchanged", lambda lt, when: None)

    # Row padding zero-fills rows past the provided 6 rows up to 8.
    short_w = np.ones((6, 4), dtype=np.float32)
    full_v = np.arange(32, dtype=np.float32).reshape(8, 4)

    def ok_prepare(_stack):
        return dcp.CanonicalAssignPlan(
            target_names=("w", "v"),
            allow_row_padding=("w",),
            stream=lambda: iter([("w", short_w), ("v", full_v)]),
        )

    got = dcp.assign_canonical_stream(object(), ok_prepare, wording=dcp.AssignWording(op="test_stream"))
    assert got == ("w", "v") and reshard_calls == 1
    w_top = placed_shards["model/w"][(0,)].view(ml_dtypes.bfloat16).astype(np.float32)
    w_bot = placed_shards["model/w"][(1,)].view(ml_dtypes.bfloat16).astype(np.float32)
    assert np.all(w_top == 1.0)
    assert np.all(w_bot[:, :, :2, :] == 1.0) and np.all(w_bot[:, :, 2:, :] == 0.0)

    # Prepare failure runs BEFORE FSDP reshard.
    reshard_calls = 0

    def bad_prepare(_stack):
        raise FileNotFoundError("no file")

    with expect_error(FileNotFoundError, "no file"):
        dcp.assign_canonical_stream(object(), bad_prepare)
    assert reshard_calls == 0

    # Mid-stream failure after parameter 1 reports partial update naming the failing parameter.
    placed_shards.clear()

    def mid_fail_prepare(_stack):
        def failing_stream():
            yield "v", full_v
            yield "w", np.full((8, 4), np.nan, dtype=np.float32)

        return dcp.CanonicalAssignPlan(target_names=("v", "w"), stream=failing_stream)

    with expect_error(CheckpointError, "failed at w after 1 of 2 parameters were updated"):
        dcp.assign_canonical_stream(object(), mid_fail_prepare)
    assert set(placed_shards) == {"model/v"}
    v_placed = np.concatenate([placed_shards["model/v"][(0,)], placed_shards["model/v"][(1,)]], axis=2)
    assert np.array_equal(v_placed.reshape(8, 4), full_v)


def test_f16_nonfinite_fast_path_and_reshape_canonical_array_edges(monkeypatch, expect_error):
    # F16 bit-test accepts finite extremes (including big-endian, 1-D/2-D/4-D strided views) and rejects NaN/+Inf/-Inf.
    finite = np.array([-65504.0, -6.1035e-5, -0.0, 0.0, 1.5, 65504.0], dtype=np.float16)
    canonical_module._check_assign_dtype("w", finite, "BF16")
    canonical_module._check_assign_dtype("w", finite, "F32")
    canonical_module._check_assign_dtype("w", finite.astype(">f2"), "BF16")
    strided_2d = np.arange(64, dtype=np.float16).reshape(8, 8).T[:, ::2]
    assert not strided_2d.flags.c_contiguous and not strided_2d.flags.f_contiguous
    canonical_module._check_assign_dtype("w", strided_2d, "BF16")
    strided_1d = np.arange(16, dtype=np.float16)[::2]
    assert not strided_1d.flags.c_contiguous and not strided_1d.flags.f_contiguous
    canonical_module._check_assign_dtype("w", strided_1d, "BF16")
    strided_4d = np.arange(64, dtype=np.float16).reshape(1, 1, 8, 8)[:, :, :, ::2]
    assert not strided_4d.flags.c_contiguous and not strided_4d.flags.f_contiguous
    canonical_module._check_assign_dtype("w", strided_4d, "BF16")

    # Crosses the 1M-element chunk boundary cleanly.
    big = np.zeros(canonical_module._CHUNK_BLOCK_ELEMS + 17, dtype=np.float16)
    canonical_module._check_assign_dtype("w", big, "BF16")
    big[-1] = np.float16(np.inf)
    with expect_error(CheckpointError, "non-finite"):
        canonical_module._check_assign_dtype("w", big, "BF16")

    # Exercise multi-chunk bounded stepping on truly non-contiguous 1-D, 2-D, and 4-D (1, 1, R, C) views.
    monkeypatch.setattr(canonical_module, "_CHUNK_BLOCK_ELEMS", 4)
    for bad_val in (np.nan, np.inf, -np.inf):
        for dt in (np.float16, ">f2"):
            arr = np.array([1.0, bad_val, 2.0], dtype=dt)
            with expect_error(CheckpointError, "non-finite"):
                canonical_module._check_assign_dtype("w", arr, "BF16")
            b1 = np.zeros(12, dtype=dt)
            b1[10] = np.float16(bad_val)
            v1 = b1[::2]
            assert not v1.flags.c_contiguous and not v1.flags.f_contiguous
            with expect_error(CheckpointError, "non-finite"):
                canonical_module._check_assign_dtype("w", v1, "BF16")
        b2 = np.zeros((6, 6), dtype=np.float16)
        b2[4, 4] = np.float16(bad_val)
        v2 = b2[::2, ::2]
        assert not v2.flags.c_contiguous and not v2.flags.f_contiguous
        with expect_error(CheckpointError, "non-finite"):
            canonical_module._check_assign_dtype("w", v2, "BF16")
        b4 = np.zeros((1, 1, 6, 6), dtype=np.float16)
        b4[0, 0, 4, 4] = np.float16(bad_val)
        v4 = b4[:, :, :, ::2]
        assert not v4.flags.c_contiguous and not v4.flags.f_contiguous
        with expect_error(CheckpointError, "non-finite"):
            canonical_module._check_assign_dtype("w", v4, "BF16")

    # _update_array_crc matches contiguous CRC32 on non-contiguous 1-D/2-D/4-D (f32/bf16), empty, object, non-ASCII.
    for raw_arr in (
        np.arange(16, dtype=np.float32)[::2],
        np.arange(16, dtype=np.float32).astype(ml_dtypes.bfloat16)[::2],
        np.arange(36, dtype=np.float32).reshape(6, 6)[::2, ::2],
        np.arange(36, dtype=np.float32).astype(ml_dtypes.bfloat16).reshape(1, 1, 6, 6)[:, :, :, ::2],
        np.arange(36, dtype=np.float32).reshape(1, 1, 6, 6).swapaxes(2, 3),
    ):
        assert canonical_module._update_array_crc(0, "w", raw_arr) == canonical_module._update_array_crc(
            0, "w", np.ascontiguousarray(raw_arr)
        )
    assert isinstance(canonical_module._update_array_crc(0, "empty", np.empty((0, 4), dtype=np.float32)), int)
    assert isinstance(canonical_module._update_array_crc(0, "obj", np.empty((2, 2), dtype=object)), int)
    non_ascii_dt = np.dtype([("α", np.float32)])
    assert isinstance(canonical_module._update_array_crc(0, "u", np.zeros((2,), dtype=non_ascii_dt)), int)

    with expect_error(dcp.DtypeMismatchError, "my_op supports"):
        canonical_module._check_assign_dtype("w", finite, "F16", op_name="my_op")

    # _reshape_canonical_array: 3-D stacked (D, rows, cols) -> (D, 1, rows, cols), and rank-check with allow_row_padding.
    stacked = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    got_stacked = canonical_module._reshape_canonical_array("e", stacked, (2, 1, 3, 4))
    assert got_stacked.shape == (2, 1, 3, 4) and np.array_equal(got_stacked[:, 0], stacked)

    short_4d = np.ones((1, 1, 6, 4), dtype=np.float32)
    padded_4d = canonical_module._reshape_canonical_array(
        "p", short_4d, (1, 1, 8, 4), allow_row_padding=True, dtype=ml_dtypes.bfloat16
    )
    assert padded_4d.shape == (1, 1, 8, 4) and padded_4d.dtype == np.dtype(ml_dtypes.bfloat16)
    assert np.all(padded_4d[:, :, :6].astype(np.float32) == 1.0) and np.all(
        padded_4d[:, :, 6:].astype(np.float32) == 0.0
    )

    # Higher-rank and 0-row arrays must NOT bypass shape checks even with allow_row_padding=True.
    with expect_error(dcp.ShapeMismatchError, "canonical"):
        canonical_module._reshape_canonical_array(
            "p", np.ones((1, 1, 1, 6, 4), np.float32), (1, 1, 8, 4), allow_row_padding=True
        )
    with expect_error(dcp.ShapeMismatchError, "canonical"):
        canonical_module._reshape_canonical_array(
            "p", np.ones((10, 4), np.float32), (1, 1, 8, 4), allow_row_padding=True
        )
    with expect_error(dcp.ShapeMismatchError, "canonical"):
        canonical_module._reshape_canonical_array(
            "p", np.empty((0, 4), np.float32), (1, 1, 8, 4), allow_row_padding=True
        )


def test_model_parameter_aliases_handles_tied_buffers_lazy_and_cpp_fallback(expect_error):
    from ttml.modules.parameter import Parameter, TensorMetadata

    emb_t = object()
    norm_t = object()
    buf_t = object()
    p_emb = Parameter(emb_t)
    p_norm = Parameter(norm_t)
    lazy_p = Parameter(TensorMetadata((4, 2), lambda _s, _m: None))

    class Child:
        def __init__(self):
            self.weight = p_emb

    class Model:
        def __init__(self, include_lazy=False):
            self.tok_emb = Child()
            self.fc = Child()  # tied alias sharing emb_t
            self.norm = p_norm
            if include_lazy:
                self.uninit = lazy_p

        def parameters(self):
            return {"M/tok_emb/weight": emb_t, "M/norm": norm_t}

        def named_modules(self):
            yield "", self
            yield "tok_emb", self.tok_emb
            yield "fc", self.fc

        def named_buffers(self):
            yield "router.bias", buf_t
            yield "router.bias_alias", buf_t

    names, aliases = dcp.model_parameter_aliases(Model())
    assert names == ("M/tok_emb/weight", "M/norm")
    assert aliases["M/tok_emb/weight"] == "M/tok_emb/weight"
    assert aliases["M/fc/weight"] == "M/tok_emb/weight"
    assert "M/router/bias" not in aliases

    names_b, aliases_b = dcp.model_parameter_aliases(Model(), include_buffers=True)
    assert names_b == ("M/tok_emb/weight", "M/norm")
    assert aliases_b["M/router/bias"] == "M/router/bias"
    assert aliases_b["M/router/bias_alias"] == "M/router/bias"

    with expect_error(dcp.LazyParameterError, "has not been materialized"):
        dcp.model_parameter_aliases(Model(include_lazy=True))

    # C++-bound model (no named_modules / named_buffers) still returns primary names cleanly.
    class CppModel:
        def parameters(self):
            return {"Cpp/w": emb_t}

    assert dcp.model_parameter_aliases(CppModel(), include_buffers=True) == (("Cpp/w",), {"Cpp/w": "Cpp/w"})

    # Ephemeral buffer wrappers yielded by named_buffers() must not collide via recycled id().
    class EphemeralBufModel:
        def parameters(self):
            return {"M/w": emb_t}

        def named_buffers(self):
            for i in range(6):
                yield f"b{i}", object()

    _, eph_aliases = dcp.model_parameter_aliases(EphemeralBufModel(), include_buffers=True)
    for i in range(6):
        assert eph_aliases[f"M/b{i}"] == f"M/b{i}"


def test_assign_canonical_stream_contract_guards_attribution_and_memory(monkeypatch, expect_error):
    import gc
    import weakref

    single = world([R(), R()], (1, 1))
    w_info = dataclasses.replace(
        info("model/w", single, (1, 1, 4, 2), Identity(), dtype="F32"),
        live_keys=("model/w", "model/w_alias"),
    )
    v_info = info("model/v", single, (1, 1, 4, 2), Identity(), dtype="F32")
    b_info = dataclasses.replace(info("model/buf", single, (1, 1, 4, 2), Identity(), dtype="F32"), role="buffer")
    live = [
        LiveTensor(key="model/w", tensor=None, info=w_info, fused_name=False),
        LiveTensor(key="model/v", tensor=None, info=v_info, fused_name=False),
        LiveTensor(key="model/buf", tensor=None, info=b_info, fused_name=False),
    ]
    placed: dict[str, np.ndarray] = {}
    reshards = [0]

    monkeypatch.setattr(
        canonical_module, "reshard_fsdp_modules", lambda _m: (reshards.__setitem__(0, reshards[0] + 1), [])[1]
    )
    monkeypatch.setattr(canonical_module, "collect_model", lambda _m: live)
    monkeypatch.setattr(canonical_module, "mesh_device", lambda: SimpleNamespace(shape=(1, 1)))
    monkeypatch.setattr(canonical_module, "local_coords", lambda: [(0, 0)])
    monkeypatch.setattr(
        canonical_module, "_place", lambda lt, shards, dev, loc: placed.__setitem__(lt.key, shards[()].copy())
    )
    monkeypatch.setattr(canonical_module, "check_label_unchanged", lambda lt, when: None)

    arr = np.ones((4, 2), dtype=np.float32)

    # Plan / wording / agreement / roles validation fail BEFORE resharding.
    with expect_error(TypeError, "iterable of parameter names"):
        dcp.CanonicalAssignPlan(target_names="w", stream=lambda: ())
    with expect_error(TypeError, "iterable of parameter names"):
        dcp.CanonicalAssignPlan(target_names=memoryview(b""), stream=lambda: ())
    with expect_error(TypeError, "ordered iterable"):
        dcp.CanonicalAssignPlan(target_names={"w"}, stream=lambda: ())
    with expect_error(ValueError, "duplicate name"):
        dcp.CanonicalAssignPlan(target_names=("w", "w"), stream=lambda: ())
    with expect_error(TypeError, "iterable of parameter names"):
        dcp.CanonicalAssignPlan(target_names=("w",), stream=lambda: (), allow_row_padding={"w": False})
    with expect_error(TypeError, "iterable of parameter names"):
        dcp.CanonicalAssignPlan(target_names=("w",), stream=lambda: (), allow_row_padding=memoryview(b""))
    with expect_error(TypeError, "RankAgreement or None"):
        dcp.CanonicalAssignPlan(target_names=("w",), stream=lambda: (), agreement=("bad", 1, 1))
    with expect_error(ValueError, "non-empty"):
        dcp.AssignWording(op="   ")
    with expect_error(ValueError, "non-empty"):
        dcp.RankAgreement(what="", state=1)

    # Invalid wording fails before resharding.
    with expect_error(TypeError, "AssignWording or None"):
        dcp.assign_canonical_stream(
            object(),
            lambda _s: dcp.CanonicalAssignPlan(target_names=("w",), stream=lambda: [("w", arr)]),
            wording="bad",
        )
    assert reshards[0] == 0

    # Non-JSON-serializable agreement state fails even on single-process runs before resharding.
    with expect_error(TypeError, "JSON serializable"):
        dcp.assign_canonical_stream(
            object(),
            lambda _s: dcp.CanonicalAssignPlan(
                target_names=("w",), stream=lambda: [("w", arr)], agreement=dcp.RankAgreement("x", {1, 2})
            ),
        )
    assert reshards[0] == 0

    # roles validation: None matches params+buffers; optimizer_state, empty, str, memoryview, Mapping are refused.
    with expect_error(ValueError, "roles elements"):
        dcp.assign_canonical_stream(
            object(),
            lambda _s: dcp.CanonicalAssignPlan(target_names=("w",), stream=lambda: [("w", arr)]),
            roles=("optimizer_state",),
        )
    with expect_error(ValueError, "non-empty or None"):
        dcp.assign_canonical_stream(
            object(),
            lambda _s: dcp.CanonicalAssignPlan(target_names=("w",), stream=lambda: [("w", arr)]),
            roles=(),
        )
    for bad_roles in ({"param": 1}, "param", memoryview(b"")):
        with expect_error(TypeError, "iterable of model role names"):
            dcp.assign_canonical_stream(
                object(),
                lambda _s: dcp.CanonicalAssignPlan(target_names=("w",), stream=lambda: [("w", arr)]),
                roles=bad_roles,
            )
    assert reshards[0] == 0
    got_all_roles = dcp.assign_canonical_stream(
        object(),
        lambda _s: dcp.CanonicalAssignPlan(target_names=("w", "buf"), stream=lambda: [("w", arr), ("buf", arr)]),
        roles=None,
    )
    assert got_all_roles == ("w", "buf")

    # Yielding an undeclared tied alias or non-str key is refused uniformly on single-rank (matching multi-rank).
    with expect_error(dcp.UnexpectedKeyError, "not declared in target_names"):
        dcp.assign_canonical_stream(
            object(),
            lambda _s: dcp.CanonicalAssignPlan(target_names=("w",), stream=lambda: [("w_alias", arr)]),
        )
    with expect_error(dcp.UnexpectedKeyError, "not declared in target_names"):
        dcp.assign_canonical_stream(
            object(),
            lambda _s: dcp.CanonicalAssignPlan(target_names=("w",), stream=lambda: [(123, arr)]),
        )
    # assign_canonical preserves UnexpectedKeyError for empty-string keys (not generic CheckpointError).
    with expect_error(dcp.UnexpectedKeyError, r"no parameters named \[''\]"):
        dcp.assign_canonical(object(), {"": arr})

    # prepare wrong return type, tied duplicates, unknown targets/allow_row_padding, and validate_model order.
    with expect_error(TypeError, "must return a CanonicalAssignPlan"):
        dcp.assign_canonical_stream(object(), lambda _s: "bad")
    with expect_error(CheckpointError, "name the same tied parameter"):
        dcp.assign_canonical_stream(
            object(), lambda _s: dcp.CanonicalAssignPlan(target_names=("w", "w_alias"), stream=lambda: ())
        )
    val_called = [False]
    with expect_error(dcp.UnexpectedKeyError, "no parameters named"):
        dcp.assign_canonical_stream(
            object(),
            lambda _s: dcp.CanonicalAssignPlan(
                target_names=(n for n in ("w", "missing_target")),
                stream=lambda: (),
                validate_model=lambda infos: val_called.__setitem__(0, True),
            ),
        )
    assert not val_called[0], "unknown target_names must fail before validate_model runs"
    with expect_error(ValueError, "allow_row_padding names parameters the model does not have"):
        dcp.assign_canonical_stream(
            object(),
            lambda _s: dcp.CanonicalAssignPlan(target_names=("w",), allow_row_padding=("typo_pad",), stream=lambda: ()),
        )
    with expect_error(ValueError, "allow_row_padding names a parameter not in target_names"):
        dcp.assign_canonical_stream(
            object(),
            lambda _s: dcp.CanonicalAssignPlan(target_names=("w",), allow_row_padding=("v",), stream=lambda: ()),
        )

    # Stream guards & error attribution: none of these mid-stream errors should blame "v" (which succeeded).
    def stream_undeclared_known():
        yield "v", arr
        yield "w", arr

    with expect_error(CheckpointError, "failed at the entry after v after 1 of 1"):
        dcp.assign_canonical_stream(
            object(), lambda _s: dcp.CanonicalAssignPlan(target_names=("v",), stream=stream_undeclared_known)
        )

    def stream_undeclared_unknown():
        yield "v", arr
        yield "totally_bogus", arr

    with expect_error(CheckpointError, "failed at the entry after v after 1 of 1"):
        dcp.assign_canonical_stream(
            object(), lambda _s: dcp.CanonicalAssignPlan(target_names=("v",), stream=stream_undeclared_unknown)
        )

    def stream_duplicate():
        yield "v", arr
        yield "v", arr

    with expect_error(CheckpointError, "failed at the entry after v after 1 of 2"):
        dcp.assign_canonical_stream(
            object(), lambda _s: dcp.CanonicalAssignPlan(target_names=("v", "w"), stream=stream_duplicate)
        )

    def stream_io_err():
        yield "v", arr
        raise OSError("simulated read error")

    with expect_error(CheckpointError, "failed at the entry after v after 1 of 2"):
        dcp.assign_canonical_stream(
            object(), lambda _s: dcp.CanonicalAssignPlan(target_names=("v", "w"), stream=stream_io_err)
        )

    def stream_early_end():
        yield "v", arr

    with expect_error(CheckpointError, "failed at the end of the stream after 1 of 2"):
        dcp.assign_canonical_stream(
            object(), lambda _s: dcp.CanonicalAssignPlan(target_names=("v", "w"), stream=stream_early_end)
        )

    # Shape check runs before dtype scan/cast (raises ShapeMismatchError when both shape and dtype are wrong).
    with expect_error(dcp.ShapeMismatchError, "canonical"):
        dcp.assign_canonical_stream(
            object(),
            lambda _s: dcp.CanonicalAssignPlan(
                target_names=("v",), stream=lambda: [("v", np.zeros((3, 3), dtype=np.float64))]
            ),
        )

    # resolved_stream drops its frame reference before yielding so the yielded array can be freed before _place.
    class TrackedArray(np.ndarray):
        pass

    refs: list[weakref.ref] = []

    def stream_tracked():
        a = np.ones((4, 2), dtype=np.float32).view(TrackedArray)
        refs.append(weakref.ref(a))
        box = [a]
        del a
        yield "v", box.pop()

    seen_alive_at_place: list[bool] = []

    def check_freed_place(lt, shards, dev, loc):
        gc.collect()
        seen_alive_at_place.append(refs[0]() is not None)

    # Use BF16 target so validate_and_reshape converts F32 -> BF16 and the original F32 TrackedArray should be freed.
    v_bf16 = [
        LiveTensor(
            key="model/v",
            tensor=None,
            info=info("model/v", single, (1, 1, 4, 2), Identity(), dtype="BF16"),
            fused_name=False,
        )
    ]
    monkeypatch.setattr(canonical_module, "collect_model", lambda _m: v_bf16)
    monkeypatch.setattr(canonical_module, "_place", check_freed_place)
    dcp.assign_canonical_stream(
        object(), lambda _s: dcp.CanonicalAssignPlan(target_names=("v",), stream=stream_tracked)
    )
    assert seen_alive_at_place == [False], "streamed source array stayed pinned across yield into _place"


def test_assign_canonical_stream_ranks_validation_and_multirank_coordination(monkeypatch, expect_error):
    import threading
    from dcp_oracle import fake_context
    from thread_ranks import run_ranks
    from ttml.distributed_checkpointing import _coordinator
    from ttml.distributed_checkpointing._coordinator import Group, LoopbackTransport

    single = world([R(), R()], (1, 1))
    arr0 = np.ones((4, 2), dtype=np.float32)
    arr1 = np.full((4, 2), 3.0, dtype=np.float32)
    tls = threading.local()

    # 1. Real _coordinator.current_group(ranks) tests:
    #    - ranks= validation on single process (assign_canonical_stream unwraps TypeError/ValueError, assign_canonical wraps).
    #    - ranks=[0] in a 2-rank world NEVER calls world.duplicate() (GRPO remote-rollout deadlock regression).
    #    - ranks=[1, 2] in a 3-rank world uses create_sub_context([1, 2], tag="ttml.dcp") and refuses if untagged.
    #    - _coordinator._FATAL fails fast before prepare() runs for ranks=None, [0], and [1, 2].
    monkeypatch.setattr(canonical_module, "reshard_fsdp_modules", lambda _m: [])
    monkeypatch.setattr(canonical_module, "local_coords", lambda: [(0, 0)])
    monkeypatch.setattr(canonical_module, "mesh_device", lambda: SimpleNamespace(shape=(1, 1)))
    monkeypatch.setattr(canonical_module, "mesh_holding", lambda: (0, 1, 1))
    monkeypatch.setattr(canonical_module, "_place", lambda lt, shards, dev, loc: None)
    monkeypatch.setattr(canonical_module, "check_label_unchanged", lambda lt, when: None)
    monkeypatch.setattr(
        canonical_module,
        "collect_model",
        lambda _m: [
            LiveTensor(
                key="model/stage0/w",
                tensor=None,
                info=info("model/stage0/w", single, (1, 1, 4, 2), Identity(), dtype="F32"),
                fused_name=False,
            )
        ],
    )

    def _reset() -> None:
        _coordinator._TRANSPORTS.clear()
        _coordinator._FATAL = None

    fake_context(monkeypatch, rank=0, size=1)
    _reset()
    for bad_ranks, err_cls, msg in (
        ("0", TypeError, "must be a list of ranks, not str"),
        (bytearray(b"\x00"), TypeError, "must be a list of ranks, not bytearray"),
        (memoryview(b"\x00"), TypeError, "must be a list of ranks, not memoryview"),
        ({0: "a"}, TypeError, "must be a list of ranks, not dict"),
        ({0}, TypeError, "must be a list of ranks, not set"),
        ([True], TypeError, "must be a list of int ranks"),
        (["0"], TypeError, "must be a list of int ranks"),
        ([], ValueError, "ranks is empty"),
        ([1], ValueError, "not all ranks of the current context"),
        ([0, 0], ValueError, "sorted and without duplicates"),
    ):
        with expect_error(err_cls, msg):
            dcp.assign_canonical_stream(
                object(),
                lambda _s: dcp.CanonicalAssignPlan(target_names=("stage0/w",), stream=lambda: [("stage0/w", arr0)]),
                ranks=bad_ranks,
            )
    with expect_error(CheckpointError, "not all ranks of the current context"):
        dcp.assign_canonical(object(), {"stage0/w": arr0}, ranks=[1])

    # Real current_group([0]) in a 2-rank world: must NOT call world.duplicate() (GRPO remote rollout).
    world_calls: list[object] = []

    class _FakeWorld:
        def __init__(self, *, tagged: bool = True) -> None:
            self._tagged = tagged

        def supports_tagged_sub_context(self) -> bool:
            return self._tagged

        def duplicate(self):
            world_calls.append("duplicate")
            raise AssertionError("duplicate() must not be called for ranks=[0]!")

        def create_sub_context(self, members, tag=None):
            world_calls.append(("sub", list(members), tag))
            return SimpleNamespace(rank=lambda: 0, size=lambda: len(members))

    fake_context(monkeypatch, rank=0, size=2)
    monkeypatch.setattr(_coordinator, "current_world", lambda: _FakeWorld(tagged=True))
    _reset()
    assert dcp.assign_canonical_stream(
        object(),
        lambda _s: dcp.CanonicalAssignPlan(target_names=("stage0/w",), stream=lambda: [("stage0/w", arr0)]),
        ranks=[0],
    ) == ("stage0/w",)
    dcp.assign_canonical(object(), {"stage0/w": arr0}, ranks=[0])
    assert world_calls == [], f"ranks=[0] must not touch MPI communicators, got {world_calls}"

    # Shared-mesh refusal for ranks=[0] via real require_whole_meshes before FSDP reshard.
    reshards_sub = [0]
    monkeypatch.setattr(
        canonical_module, "reshard_fsdp_modules", lambda _m: (reshards_sub.__setitem__(0, reshards_sub[0] + 1), [])[1]
    )
    monkeypatch.setattr(canonical_module, "mesh_holding", lambda: (0, 2, 1))
    with expect_error(CheckpointError, "the listed ranks hold only part of their meshes"):
        dcp.assign_canonical_stream(
            object(),
            lambda _s: dcp.CanonicalAssignPlan(target_names=("stage0/w",), stream=lambda: [("stage0/w", arr0)]),
            ranks=[0],
        )
    with expect_error(CheckpointError, "the listed ranks hold only part of their meshes"):
        dcp.assign_canonical(object(), {"stage0/w": arr0}, ranks=[0])
    assert reshards_sub[0] == 0
    monkeypatch.setattr(canonical_module, "mesh_holding", lambda: (0, 1, 1))
    monkeypatch.setattr(canonical_module, "reshard_fsdp_modules", lambda _m: [])

    # 3-rank world: ranks=[1, 2] uses tagged create_sub_context (or refuses cleanly when untagged), and rank 0 not in [1, 2] fails.
    fake_context(monkeypatch, rank=0, size=3)
    _reset()
    with expect_error(CheckpointError, r"rank 0 is not in ranks \[1, 2\]"):
        dcp.assign_canonical_stream(
            object(),
            lambda _s: dcp.CanonicalAssignPlan(target_names=("stage0/w",), stream=lambda: [("stage0/w", arr0)]),
            ranks=[1, 2],
        )
    fake_context(monkeypatch, rank=1, size=3)
    monkeypatch.setattr(_coordinator, "current_world", lambda: _FakeWorld(tagged=False))
    _reset()
    with expect_error(CheckpointError, "needs tagged sub-contexts"):
        dcp.assign_canonical_stream(
            object(),
            lambda _s: dcp.CanonicalAssignPlan(target_names=("stage0/w",), stream=lambda: [("stage0/w", arr0)]),
            ranks=[1, 2],
        )
    monkeypatch.setattr(_coordinator, "current_world", lambda: _FakeWorld(tagged=True))
    _reset()
    sub_group = _coordinator.current_group([1, 2])
    assert sub_group.subset and sub_group.members == (1, 2) and world_calls == [("sub", [1, 2], "ttml.dcp")]

    # Process-global _coordinator._FATAL fails fast before prepare() runs (for ranks=None, [0], and [1, 2]).
    _coordinator._FATAL = "prior peer failure"
    prepare_ran = [False]
    try:
        for r_arg in (None, [1], [1, 2]):
            with expect_error(
                dcp.CheckpointFatalError, "an exchange between the ranks already failed.*prior peer failure"
            ):
                dcp.assign_canonical_stream(
                    object(),
                    lambda _s: (
                        prepare_ran.__setitem__(0, True),
                        dcp.CanonicalAssignPlan(target_names=("stage0/w",), stream=lambda: [("stage0/w", arr0)]),
                    )[1],
                    ranks=r_arg,
                )
        assert not prepare_ran[0], "_FATAL must fail fast before prepare() runs"
    finally:
        _reset()

    # FSDP drop_unfinished_backward() (#69691) is called alongside _cached_shards.clear() during placement.
    dropped_bw = [0]
    fake_fsdp_state = SimpleNamespace(
        _cached_shards={"k": object()},
        drop_unfinished_backward=lambda: dropped_bw.__setitem__(0, dropped_bw[0] + 1),
    )
    fake_context(monkeypatch, rank=0, size=1)
    _reset()
    monkeypatch.setattr(canonical_module, "reshard_fsdp_modules", lambda _m: [fake_fsdp_state])
    dcp.assign_canonical(object(), {"stage0/w": arr0})
    assert fake_fsdp_state._cached_shards == {} and dropped_bw == [1]
    monkeypatch.setattr(canonical_module, "reshard_fsdp_modules", lambda _m: [])

    # 2. Thread-rank multi-rank coordination tests (with current_group accepting ranks=None).
    monkeypatch.setattr(canonical_module, "current_group", lambda ranks=None: tls.group)
    monkeypatch.setattr(
        canonical_module,
        "collect_model",
        lambda _m: [
            LiveTensor(
                key=f"model/stage{tls.group.rank}/w",
                tensor=None,
                info=info(f"model/stage{tls.group.rank}/w", single, (1, 1, 4, 2), Identity(), dtype="F32"),
                fused_name=False,
            )
        ],
    )

    def all_ranks_ok(group, _fake):
        tls.group = group
        return dcp.assign_canonical_stream(
            object(),
            lambda _s: dcp.CanonicalAssignPlan(target_names=("stage0/w",), stream=lambda: [("stage0/w", arr0)]),
            ranks=[0, 1],
        )

    res, err = run_ranks(2, all_ranks_ok)
    assert err == {} and res == {0: ("stage0/w",), 1: ()}, (res, err)

    # Multi-rank subset (2 of 3 ranks) sharing one 2-device mesh succeeds via require_whole_meshes.
    monkeypatch.setattr(canonical_module, "mesh_holding", lambda: (0, 2, 1))

    def subset_two_of_three_ok(group, _fake):
        tls.group = Group(group.transport, (1, 2), 3)
        return dcp.assign_canonical_stream(
            object(),
            lambda _s: dcp.CanonicalAssignPlan(target_names=("stage0/w",), stream=lambda: [("stage0/w", arr0)]),
            ranks=[1, 2],
        )

    sub_res, sub_err = run_ranks(2, subset_two_of_three_ok)
    assert sub_err == {} and sub_res == {0: ("stage0/w",), 1: ()}, (sub_res, sub_err)
    monkeypatch.setattr(canonical_module, "mesh_holding", lambda: (0, 1, 1))

    # Multi-rank unknown_pad raises CheckpointError (consistent with documented multi-rank contract),
    # and allow_row_padding order differs across ranks without triggering false disagreement.
    def multirank_unknown_pad(group, _fake):
        tls.group = group
        return dcp.assign_canonical_stream(
            object(),
            lambda _s: dcp.CanonicalAssignPlan(
                target_names=("stage0/w",), allow_row_padding=("typo_pad",), stream=lambda: [("stage0/w", arr0)]
            ),
        )

    _, err = run_ranks(2, multirank_unknown_pad)
    assert set(err) == {0, 1} and all(
        isinstance(e, CheckpointError) and "allow_row_padding names parameters the model does not have" in str(e)
        for e in err.values()
    ), err

    def multirank_pad_order_invariant(group, _fake):
        tls.group = group
        pad_order = ("stage0/w", "stage1/w") if group.rank == 0 else ("stage1/w", "stage0/w")
        return dcp.assign_canonical_stream(
            object(),
            lambda _s: dcp.CanonicalAssignPlan(
                target_names=("stage0/w", "stage1/w"),
                allow_row_padding=pad_order,
                stream=lambda: [("stage0/w", arr0), ("stage1/w", arr0)],
            ),
        )

    res, err = run_ranks(2, multirank_pad_order_invariant)
    assert err == {} and res == {0: ("stage0/w",), 1: ("stage1/w",)}, (res, err)

    def multirank_non_str_stream_key(group, _fake):
        tls.group = group
        return dcp.assign_canonical_stream(
            object(),
            lambda _s: dcp.CanonicalAssignPlan(target_names=("stage0/w",), stream=lambda: [(123, arr0)]),
        )

    _, err = run_ranks(2, multirank_non_str_stream_key)
    assert set(err) == {0, 1} and all(
        isinstance(e, dcp.UnexpectedKeyError) and "not declared in target_names" in str(e) for e in err.values()
    ), err

    # 2-rank pipeline: 0-work rank (rank 1 holds only stage1/w) still enters placing phase & verifies content CRC.
    def pipeline_ok(group, _fake):
        tls.group = group
        return dcp.assign_canonical_stream(
            object(),
            lambda _s: dcp.CanonicalAssignPlan(target_names=("stage0/w",), stream=lambda: [("stage0/w", arr0)]),
        )

    res, err = run_ranks(2, pipeline_ok)
    assert err == {} and res == {0: ("stage0/w",), 1: ()}, (res, err)

    # 2-rank content CRC mismatch catches divergent bytes even with identical target_names & agreement=None.
    def content_mismatch(group, _fake):
        tls.group = group
        val = arr0 if group.rank == 0 else arr1
        return dcp.assign_canonical_stream(
            object(),
            lambda _s: dcp.CanonicalAssignPlan(target_names=("stage0/w",), stream=lambda: [("stage0/w", val)]),
        )

    _, err = run_ranks(2, content_mismatch)
    assert set(err) == {0, 1} and all("streamed tensor contents" in str(e) for e in err.values()), err

    # Uncoordinated failures (bad roles, wrong prepare return type, asymmetric agreement/validate_model) fail BOTH ranks.
    def asymmetric_prepare(group, _fake):
        tls.group = group
        return dcp.assign_canonical_stream(
            object(),
            lambda _s: (
                dcp.CanonicalAssignPlan(target_names=("stage0/w",), stream=lambda: [("stage0/w", arr0)])
                if group.rank == 0
                else "not-a-plan"
            ),
        )

    _, err = run_ranks(2, asymmetric_prepare)
    assert set(err) == {0, 1} and all(
        isinstance(e, CheckpointError) and "must return a CanonicalAssignPlan" in str(e) for e in err.values()
    ), err

    def asymmetric_agreement(group, _fake):
        tls.group = group
        ag = dcp.RankAgreement("opts", [1], "opts") if group.rank == 0 else None
        return dcp.assign_canonical_stream(
            object(),
            lambda _s: dcp.CanonicalAssignPlan(
                target_names=("stage0/w",), stream=lambda: [("stage0/w", arr0)], agreement=ag
            ),
        )

    _, err = run_ranks(2, asymmetric_agreement)
    assert set(err) == {0, 1} and all(
        isinstance(e, CheckpointError) and "roles and agreement mode" in str(e) for e in err.values()
    ), err

    def bad_roles_one_rank(group, _fake):
        tls.group = group
        return dcp.assign_canonical_stream(
            object(),
            lambda _s: dcp.CanonicalAssignPlan(target_names=("stage0/w",), stream=lambda: [("stage0/w", arr0)]),
            roles=("param",) if group.rank == 0 else ("optimizer_state",),
        )

    _, err = run_ranks(2, bad_roles_one_rank)
    assert set(err) == {0, 1} and all(
        isinstance(e, CheckpointError) and "roles elements must be in" in str(e) for e in err.values()
    ), err

    def asymmetric_validate_model(group, _fake):
        tls.group = group
        vm = (lambda _infos: None) if group.rank == 0 else None
        return dcp.assign_canonical_stream(
            object(),
            lambda _s: dcp.CanonicalAssignPlan(
                target_names=("stage0/w",), stream=lambda: [("stage0/w", arr0)], validate_model=vm
            ),
        )

    _, err = run_ranks(2, asymmetric_validate_model)
    assert set(err) == {0, 1} and all(
        isinstance(e, CheckpointError) and "roles and agreement mode" in str(e) for e in err.values()
    ), err

    # Multi-rank mid-placement failure reports custom AssignWording in placed_note on every rank.
    custom_w = dcp.AssignWording(
        op="custom.load",
        item_noun="weights",
        past_verb="loaded",
        partly="the model is partly loaded",
        retry="reload or discard it",
        verb="loading",
    )
    monkeypatch.setattr(
        canonical_module,
        "collect_model",
        lambda _m: [
            LiveTensor(
                key=f"model/p{i}",
                tensor=None,
                info=info(f"model/p{i}", single, (1, 1, 4, 2), Identity(), dtype="F32"),
                fused_name=False,
            )
            for i in (0, 1)
        ],
    )

    def fail_rank1_p1(lt, shards, dev, loc):
        if tls.group.rank == 1 and lt.key == "model/p1":
            raise RuntimeError("boom on rank 1")

    monkeypatch.setattr(canonical_module, "_place", fail_rank1_p1)

    def partial_multirank_stream(group, _fake):
        tls.group = group
        return dcp.assign_canonical_stream(
            object(),
            lambda _s: dcp.CanonicalAssignPlan(target_names=("p0", "p1"), stream=lambda: [("p0", arr0), ("p1", arr0)]),
            wording=custom_w,
        )

    _, err = run_ranks(2, partial_multirank_stream)
    assert set(err) == {0, 1} and all(
        isinstance(e, CheckpointError)
        and "custom.load failed at p1 after 1 of 2 weights were loaded" in str(e)
        and "rank 0 had loaded 2 of 2 weights" in str(e)
        for e in err.values()
    ), err

    # Multi-rank disagreement on target_names / allow_row_padding when agreement=None stops BEFORE FSDP reshard.
    reshards = [0, 0]
    monkeypatch.setattr(
        canonical_module,
        "reshard_fsdp_modules",
        lambda _m: (reshards.__setitem__(tls.group.rank, reshards[tls.group.rank] + 1), [])[1],
    )

    def targets_mismatch(group, _fake):
        tls.group = group
        targets = ("p0", "p1") if group.rank == 0 else ("p1", "p0")
        return dcp.assign_canonical_stream(
            object(),
            lambda _s: dcp.CanonicalAssignPlan(target_names=targets, stream=lambda: [(n, arr0) for n in targets]),
        )

    _, err = run_ranks(2, targets_mismatch)
    assert set(err) == {0, 1} and all(
        isinstance(e, CheckpointError) and "target names and row-padding" in str(e) for e in err.values()
    ), err
    assert reshards == [0, 0]

    # Single-rank failure inside validate_model propagates CheckpointError to both ranks before placement.
    placed_keys: list[str] = []
    monkeypatch.setattr(canonical_module, "_place", lambda lt, shards, dev, loc: placed_keys.append(lt.key))

    def rank1_validate_fail(group, _fake):
        tls.group = group

        def vm(_infos):
            if group.rank == 1:
                raise ValueError("bad layout on rank 1")

        return dcp.assign_canonical_stream(
            object(),
            lambda _s: dcp.CanonicalAssignPlan(target_names=("p0",), stream=lambda: [("p0", arr0)], validate_model=vm),
        )

    _, err = run_ranks(2, rank1_validate_fail)
    assert set(err) == {0, 1} and all(
        isinstance(e, CheckpointError) and "bad layout on rank 1" in str(e) for e in err.values()
    ), err
    assert not placed_keys

    # Public dcp.assign_canonical accepts 3-D stacked (D, rows, cols) arrays for (D, 1, rows, cols) parameters.
    stacked_placed: dict[str, np.ndarray] = {}
    stacked_arr = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    monkeypatch.setattr(
        canonical_module,
        "collect_model",
        lambda _m: [
            LiveTensor(
                key="model/e",
                tensor=None,
                info=info("model/e", single, (2, 1, 3, 4), Identity(), dtype="F32"),
                fused_name=False,
            )
        ],
    )
    monkeypatch.setattr(
        canonical_module,
        "_place",
        lambda lt, shards, dev, loc: stacked_placed.__setitem__(lt.key, next(iter(shards.values())).copy()),
    )
    tls.group = Group(LoopbackTransport(0))
    dcp.assign_canonical(object(), {"e": stacked_arr})
    assert stacked_placed["model/e"].shape == (2, 1, 3, 4)
    assert np.array_equal(stacked_placed["model/e"][:, 0], stacked_arr)

    # Single-rank empty target_names still drains stream() so undeclared yields are caught consistently.
    monkeypatch.setattr(
        canonical_module,
        "collect_model",
        lambda _m: [
            LiveTensor(
                key=f"model/p{i}",
                tensor=None,
                info=info(f"model/p{i}", single, (1, 1, 4, 2), Identity(), dtype="F32"),
                fused_name=False,
            )
            for i in (0, 1)
        ],
    )
    with expect_error(dcp.UnexpectedKeyError, "not declared in target_names"):
        dcp.assign_canonical_stream(
            object(),
            lambda _s: dcp.CanonicalAssignPlan(target_names=(), stream=lambda: [("stage0/w", arr0)]),
        )
    with expect_error(CheckpointError, "mapping of parameter names"):
        dcp.assign_canonical(object(), [("stage0/w", arr0)])
