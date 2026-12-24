# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Canonical arrays of a live tensor-parallel / FSDP model, and saving only its trained parameters, on ``[1, 2]``.

Checks are done against each device's own slice (``ttnn.get_device_tensors``) without going through the layout
transforms under test: a fused weight is compared through ``per_shard_fused``, and a padded weight is cut at its
logical row count.
"""

import ml_dtypes
import numpy as np
import pytest
import ttnn
from dcp_oracle import per_shard_fused
from tp_block import device_slices, gathered_fsdp_stack, make_adamw, train_step

import ttml
import ttml.distributed_checkpointing as dcp
import ttml.distributed_checkpointing._canonical as canonical_module
from ttml.fsdp import _ShardedState
from ttml.modules import AbstractModuleBase, Buffer, ColumnParallelLinear, LinearLayer

pytestmark = [pytest.mark.requires_device, pytest.mark.timeout(1800)]

DIM = 64
SEGMENTS = (("q", 64), ("k", 32), ("v", 32))  # [Q; K; V] rows, each split evenly over the two TP shards
SIZES = tuple(size for _, size in SEGMENTS)
LOGICAL_ROWS = 50  # of a 64-row weight whose last 14 rows are padding


class _Fused(AbstractModuleBase):
    def __init__(self) -> None:
        super().__init__()
        self.qkv = ColumnParallelLinear(DIM, sum(SIZES), has_bias=False, fused_segments=SEGMENTS)
        self.head = ColumnParallelLinear(DIM, 64, has_bias=False, gather_output=True)
        self.head.weight.checkpoint_layout = {"logical_extent": (2, LOGICAL_ROWS)}
        self.inp = LinearLayer(DIM, DIM)
        bias = np.arange(DIM, dtype=np.float32).reshape(1, 1, 1, DIM) * 0.01
        self.expert_bias = Buffer(ttml.autograd.Tensor.from_numpy(bias, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16))

    def forward(self, x):
        return self.head(self.inp(x))


def _shards(param) -> list[np.ndarray]:
    return device_slices(param.get_value(ttml.autograd.PreferredPrecision.NATIVE))


def _as_float(array) -> np.ndarray:
    return np.asarray(array).astype(np.float32)


def test_a_fused_weight_comes_back_in_segment_order(tp_mesh):
    model = _Fused()
    name = next(n for n in model.parameters() if n.endswith("qkv/weight"))
    shards = _shards(model.parameters()[name])
    ((got_name, got),) = dcp.canonical_parameters(model, names=[name])
    assert got_name == name
    np.testing.assert_array_equal(per_shard_fused(_as_float(got), SIZES, 2, dim=2), np.concatenate(shards, axis=2))


def test_padding_rows_are_cut_and_a_replicated_weight_is_one_copy(tp_mesh, expect_error):
    model = _Fused()
    params = model.parameters()
    head = next(n for n in params if n.endswith("head/weight"))
    inp = next(n for n in params if n.endswith("inp/weight"))
    out = dict(dcp.canonical_parameters(model, names=[head, inp]))
    expected_head = np.concatenate(_shards(params[head]), axis=2)[:, :, :LOGICAL_ROWS, :]
    np.testing.assert_array_equal(_as_float(out[head]), expected_head)
    np.testing.assert_array_equal(_as_float(out[inp]), _shards(params[inp])[0])
    with expect_error(dcp.MissingKeyError, "nope"):
        list(dcp.canonical_parameters(model, names=["nope"]))


def test_a_replicated_weight_is_read_from_one_device_and_a_sharded_one_from_each(tp_mesh, monkeypatch):
    model = _Fused()
    params = model.parameters()
    qkv = next(n for n in params if n.endswith("qkv/weight"))
    inp = next(n for n in params if n.endswith("inp/weight"))
    read = canonical_module._read_shards
    devices_read = []

    def counting(value, mesh_coords):
        devices_read.append(len(mesh_coords))
        return read(value, mesh_coords)

    monkeypatch.setattr(canonical_module, "_read_shards", counting)
    ((_, replicated),) = dcp.canonical_parameters(model, names=[inp])
    assert devices_read == [1]  # one copy of a weight both devices hold
    np.testing.assert_array_equal(_as_float(replicated), _shards(params[inp])[0])
    devices_read.clear()
    list(dcp.canonical_parameters(model, names=[qkv]))
    assert devices_read == [2]  # one device per TP shard


def test_the_host_read_of_a_checkpoint_matches_the_live_model(tp_mesh, tmp_path):
    model = _Fused()
    dcp.save(str(tmp_path / "ckpt"), model=model)
    live = dict(dcp.canonical_parameters(model))
    saved = dict(dcp.iter_canonical(str(tmp_path / "ckpt")))
    assert saved.keys() == live.keys()
    for name in live:
        assert saved[name].dtype == live[name].dtype, name
        np.testing.assert_array_equal(saved[name].view(np.uint16), live[name].view(np.uint16), err_msg=name)


def test_trainable_only_saves_and_loads_only_what_is_trained(tp_mesh, tmp_path, expect_error):
    model = _Fused()
    params = model.parameters()
    # Build the optimizer before freezing so AdamW allocates moments for the frozen parameters too, exercising
    # only_trainable's param_ref filter and structural param-group scalar filtering. Freeze qkv and inp/bias so
    # trained spans both a TP-sharded parameter (head/weight) and a replicated parameter (inp/weight).
    optimizer = make_adamw(params)
    frozen = [n for n in params if "qkv" in n or n.endswith("inp/bias")]
    for name in frozen:
        params[name].set_requires_grad(False)
    trained = [n for n in params if n not in frozen]
    train_step(model, optimizer, DIM)

    ckpt = str(tmp_path / "trained")
    dcp.save(ckpt, model=model, optimizer=optimizer, trainable_only=True)
    index = dcp.read_index(ckpt)
    keys = set(index.entries)
    buffer_keys = {k for k, e in index.entries.items() if e.role == "buffer"}
    assert any(k.endswith("/expert_bias") for k in buffer_keys), "buffers must be retained under trainable_only"
    assert {k for k in keys if k.startswith("model/") and index.entries[k].role == "param"} == {
        f"model/{n}" for n in trained
    }
    assert not any(frozen_name in key for key in keys for frozen_name in frozen)
    assert index.trainable_only is True

    # Save a full checkpoint before mutating a frozen parameter so loading it with trainable_only=True, strict=False
    # genuinely tests that frozen parameters are left untouched.
    full_ckpt = str(tmp_path / "full")
    dcp.save(full_ckpt, model=model, optimizer=optimizer)

    saved = {n: _as_float(a) for n, a in dcp.canonical_parameters(model, names=trained)}
    qkv = next(n for n in frozen if n.endswith("qkv/weight"))
    mutated_qkv = np.ones((1, 1, sum(SIZES), DIM), dtype=np.float32) * 3.0
    dcp.assign_canonical(model, {qkv: mutated_qkv})
    frozen_after_mutation = {n: _as_float(a) for n, a in dcp.canonical_parameters(model, names=frozen)}
    train_step(model, optimizer, DIM)  # moves the trained parameters away from the checkpoint
    after_step = {n: _as_float(a) for n, a in dcp.canonical_parameters(model, names=trained)}
    assert any(not np.array_equal(after_step[n], saved[n]) for n in trained), "step must move trained weights"

    # Strict load mismatch hints:
    with expect_error(dcp.MissingKeyError, "trainable_only=True"):  # without the flag, the frozen ones are missing
        dcp.load(ckpt, model=model, optimizer=optimizer)
    with expect_error(dcp.UnexpectedKeyError, "full checkpoint saved with trainable_only=False"):
        dcp.load(full_ckpt, model=model, optimizer=optimizer, trainable_only=True)
    # Loading a trainable_only checkpoint with trainable_only=True before freezing the base:
    params[qkv].set_requires_grad(True)
    with expect_error(dcp.MissingKeyError, "freeze the parameters it leaves out"):
        dcp.load(ckpt, model=model, optimizer=optimizer, trainable_only=True)
    params[qkv].set_requires_grad(False)
    # Loading a trainable_only checkpoint when a saved entry is now frozen in the live model:
    params[trained[0]].set_requires_grad(False)
    with expect_error(dcp.UnexpectedKeyError, "some checkpoint entries are frozen in the live model"):
        dcp.load(ckpt, model=model, optimizer=optimizer, trainable_only=True)
    params[trained[0]].set_requires_grad(True)

    dcp.load(ckpt, model=model, optimizer=optimizer, trainable_only=True)
    for name, array in dcp.canonical_parameters(model, names=trained):
        np.testing.assert_array_equal(_as_float(array), saved[name], err_msg=name)
    for name, array in dcp.canonical_parameters(model, names=frozen):
        np.testing.assert_array_equal(_as_float(array), frozen_after_mutation[name], err_msg=name)
    # Repeating the same step after reload must match bit for bit, proving the optimizer state values were restored.
    train_step(model, optimizer, DIM)
    for name, array in dcp.canonical_parameters(model, names=trained):
        np.testing.assert_array_equal(_as_float(array), after_step[name], err_msg=name)

    # Resuming a checkpoint saved with a built-before-freezing optimizer into a fresh trainable-only optimizer works.
    trainable_opt = make_adamw({n: params[n] for n in trained})
    dcp.load(ckpt, model=model, optimizer=trainable_opt, trainable_only=True)
    train_step(model, trainable_opt, DIM)
    for name, array in dcp.canonical_parameters(model, names=trained):
        np.testing.assert_array_equal(_as_float(array), after_step[name], err_msg=name)

    # Loading the full checkpoint (which holds the pre-mutation qkv) with trainable_only=True, strict=False restores
    # only the trained parameters and leaves the mutated frozen qkv untouched.
    dcp.load(full_ckpt, model=model, optimizer=optimizer, trainable_only=True, strict=False)
    for name, array in dcp.canonical_parameters(model, names=trained):
        np.testing.assert_array_equal(_as_float(array), saved[name], err_msg=name)
    for name, array in dcp.canonical_parameters(model, names=frozen):
        np.testing.assert_array_equal(_as_float(array), frozen_after_mutation[name], err_msg=name)

    # Freezing every parameter refuses trainable_only save and load on the merged plan.
    for name in trained:
        params[name].set_requires_grad(False)
    with expect_error(dcp.CheckpointError, "requires a gradient"):
        dcp.save(str(tmp_path / "none"), model=model, trainable_only=True)
    with expect_error(dcp.CheckpointError, "requires a gradient"):
        dcp.load(ckpt, model=model, trainable_only=True)


def test_assign_canonical_writes_each_device_its_piece(tp_mesh, expect_error):
    model = _Fused()
    params = model.parameters()
    qkv, head, inp = (next(n for n in params if n.endswith(f"{module}/weight")) for module in ("qkv", "head", "inp"))
    shapes = {name: array.shape for name, array in dcp.canonical_parameters(model, names=[qkv, head, inp])}
    rng = np.random.default_rng(0)
    # bf16 values, so they come back bit for bit.
    arrays = {
        name: rng.standard_normal(shape).astype(ml_dtypes.bfloat16).astype(np.float32) for name, shape in shapes.items()
    }
    dcp.assign_canonical(model, arrays)
    for name, got in dcp.canonical_parameters(model, names=list(arrays)):
        np.testing.assert_array_equal(_as_float(got), arrays[name], err_msg=name)

    # Each device holds its own piece, built here by slicing (per_shard_fused): shard d is [Q_d; K_d; V_d] ...
    np.testing.assert_array_equal(
        np.concatenate(_shards(params[qkv]), axis=2), per_shard_fused(arrays[qkv], SIZES, 2, dim=2)
    )
    # ... the padded weight's padding rows are zeros, and the replicated weight is whole on both devices.
    head_rows = np.concatenate(_shards(params[head]), axis=2)
    np.testing.assert_array_equal(head_rows[:, :, :LOGICAL_ROWS], arrays[head])
    assert not head_rows[:, :, LOGICAL_ROWS:].any()
    for shard in _shards(params[inp]):
        np.testing.assert_array_equal(shard, arrays[inp])

    # 2D input matching the trailing dims of a 4D canonical shape is accepted and writes new values.
    head_2d = -arrays[head][0, 0]
    dcp.assign_canonical(model, {head: head_2d})
    np.testing.assert_array_equal(
        _as_float(dict(dcp.canonical_parameters(model, names=[head]))[head]), head_2d[None, None]
    )

    # A bad array (including same element count with transposed dims) is refused before any parameter is written.
    with expect_error(dcp.ShapeMismatchError, "canonical"):
        dcp.assign_canonical(model, {inp: np.zeros(shapes[inp], np.float32), head: np.zeros((1, 1, 3, 3), np.float32)})
    np.testing.assert_array_equal(_shards(params[inp])[0], arrays[inp])
    transposed_head = np.zeros((DIM, LOGICAL_ROWS), np.float32)  # same size as (1, 1, LOGICAL_ROWS, DIM)
    with expect_error(dcp.ShapeMismatchError, "canonical"):
        dcp.assign_canonical(model, {inp: np.zeros(shapes[inp], np.float32), head: transposed_head})
    np.testing.assert_array_equal(_shards(params[inp])[0], arrays[inp])
    with expect_error(dcp.DtypeMismatchError, "cannot convert"):
        dcp.assign_canonical(model, {inp: np.zeros(shapes[inp], np.float32), head: np.full(shapes[head], "bad")})
    np.testing.assert_array_equal(_shards(params[inp])[0], arrays[inp])
    with expect_error(dcp.UnexpectedKeyError, "nope"):
        dcp.assign_canonical(model, {"nope": arrays[inp]})


def test_canonical_apis_refuse_undeclared_tp_fused_weight(tp_mesh, tmp_path, expect_error):
    class _UndeclaredFused(AbstractModuleBase):
        def __init__(self) -> None:
            super().__init__()
            self.kv_linear = ColumnParallelLinear(DIM, DIM * 2, has_bias=False)
            self.inp = LinearLayer(DIM, DIM)

    model = _UndeclaredFused()
    params = model.parameters()
    kv = next(n for n in params if n.endswith("kv_linear/weight"))
    inp = next(n for n in params if n.endswith("inp/weight"))
    inp_before = _shards(params[inp])[0].copy()

    with expect_error(dcp.LayoutError, "fused_segments"):
        list(dcp.canonical_parameters(model))
    # Selecting only the non-fused parameter succeeds.
    ((got_name, got_inp),) = dcp.canonical_parameters(model, names=[inp])
    assert got_name == inp
    np.testing.assert_array_equal(_as_float(got_inp), inp_before)

    # assign_canonical refuses before writing any parameter.
    with expect_error(dcp.LayoutError, "fused_segments"):
        dcp.assign_canonical(
            model,
            {
                inp: np.zeros((1, 1, DIM, DIM), np.float32),
                kv: np.zeros((1, 1, DIM * 2, DIM), np.float32),
            },
        )
    np.testing.assert_array_equal(_shards(params[inp])[0], inp_before)

    # A checkpoint of the same model is also refused by iter_canonical.
    ckpt = str(tmp_path / "undeclared")
    dcp.save(ckpt, model=model)
    with expect_error(dcp.LayoutError, "fused_segments"):
        list(dcp.iter_canonical(ckpt))


def test_canonical_refuses_and_assign_reshards_gathered_fsdp_module(fsdp_mesh, expect_error):
    """canonical_parameters refuses a still-gathered FSDP module without mutating it (the caller must reshard() on
    every rank first), while assign_canonical reshards gathered FSDP modules and frees _cached_shards early."""
    model, _, x = gathered_fsdp_stack(DIM)

    with expect_error(dcp.CheckpointError, "reshard"):
        list(dcp.canonical_parameters(model))
    assert model._fsdp_state.sharded_state == _ShardedState.UNSHARDED

    model.reshard()
    assert model._fsdp_state.sharded_state == _ShardedState.SHARDED
    before = {name: _as_float(arr) for name, arr in dcp.canonical_parameters(model)}

    # Re-gather, then overwrite via assign_canonical and verify the new values survive another forward + reshard.
    model(x)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    assert model._fsdp_state.sharded_state == _ShardedState.UNSHARDED, "precondition"
    rng = np.random.default_rng(1)
    updated = {
        name: rng.standard_normal(arr.shape).astype(ml_dtypes.bfloat16).astype(np.float32)
        for name, arr in before.items()
    }
    dcp.assign_canonical(model, updated)
    assert model._fsdp_state.sharded_state == _ShardedState.SHARDED
    assert not model._fsdp_state._cached_shards

    model(x)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    model.reshard()
    after = {name: _as_float(arr) for name, arr in dcp.canonical_parameters(model)}
    for name in updated:
        np.testing.assert_array_equal(after[name], updated[name], err_msg=name)
