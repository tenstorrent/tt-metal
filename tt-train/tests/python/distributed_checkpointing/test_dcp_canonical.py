# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Reading canonical arrays from a checkpoint on the host, device-free.

``FakeCheckpoint`` writes real checkpoint directories from device-layout arrays built by slicing
(``device_global``), so every case checks ``iter_canonical`` against the canonical array it started from: a fused
weight sharded over TP, a padded vocab weight whose padding must not come back, and a weight sharded on two dims.
"""

import dataclasses
import json
from types import SimpleNamespace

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
from ttml.distributed_checkpointing._layouts import Identity, Pad, fused_segments
from ttml.distributed_checkpointing._state_dict import LiveTensor, only_trainable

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
    index_path.write_text(json.dumps(index_json))
    with expect_error(IncompleteCheckpointError, "trainable_only"):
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


def test_iter_and_canonical_validate_role_and_names(tmp_path, expect_error):
    """``iter_canonical`` refuses unknown roles, and both canonical readers refuse a bare ``str``/``bytes`` for
    ``names`` instead of iterating its characters."""
    canonical = arange((1, 1, 32, 32))
    path = _write(tmp_path, {"model/w": (canonical, TP2_ROWS, Identity(), canonical.shape)})
    with expect_error(ValueError, "role"):
        list(dcp.iter_canonical(path, role="params"))
    with expect_error(TypeError, "str"):
        list(dcp.iter_canonical(path, names="w"))
    with expect_error(TypeError, "bytes"):
        list(dcp.iter_canonical(path, names=b"w"))
    with expect_error(TypeError, "str"):
        list(dcp.canonical_parameters(object(), names="w"))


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
    monkeypatch.setattr(canonical_module, "_read_live", lambda lt, chunks: (reads.append(lt.key), arr)[1])

    assert [n for n, _ in dcp.canonical_parameters(object())] == ["embedding/weight"]
    reads.clear()
    ((got_name, got_arr),) = dcp.canonical_parameters(object(), names=["head/weight"])
    assert got_name == "head/weight"
    np.testing.assert_array_equal(got_arr, arr)
    assert reads == ["model/embedding/weight"]

    reads.clear()
    both = list(dcp.canonical_parameters(object(), names=["embedding/weight", "head/weight"]))
    assert [n for n, _ in both] == ["embedding/weight", "head/weight"]
    assert reads == ["model/embedding/weight"]  # read once even when both aliases are requested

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
    both_ckpt = list(dcp.iter_canonical(path, names=["embedding/weight", "head/weight"]))
    assert [n for n, _ in both_ckpt] == ["embedding/weight", "head/weight"]
    assert chunk_reads == ["model/embedding/weight"]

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

    i32_live = [
        LiveTensor("model/w", SimpleNamespace(), info("model/w", single, (1, 1, 4, 4), Identity(), dtype="I32"))
    ]
    monkeypatch.setattr(canonical_module, "collect_model", lambda model: i32_live)
    with expect_error(dcp.DtypeMismatchError, "assign_canonical supports BF16, F32"):
        dcp.assign_canonical(object(), {"w": np.zeros((1, 1, 4, 4), dtype=np.int32)})
