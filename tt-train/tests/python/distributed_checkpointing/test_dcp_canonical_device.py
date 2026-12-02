# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Canonical arrays of a live tensor-parallel model, and saving a subset of its parameters, on the ``[1, 2]`` mesh.

The expected canonical arrays are assembled from each device's own slice (``ttnn.get_device_tensors``), so they do
not go through the layout transforms they check: a fused weight's segments are taken from every shard in turn, and a
padded weight is cut at its logical row count.
"""

import numpy as np
import pytest
import ttnn
from tp_block import device_slices, make_adamw, train_step

import ttml
import ttml.distributed_checkpointing as dcp
from ttml.modules import AbstractModuleBase, ColumnParallelLinear, LinearLayer

pytestmark = [pytest.mark.requires_device, pytest.mark.timeout(1800)]

DIM = 64
SEGMENTS = (64, 32, 32)  # [Q; K; V] rows, each split evenly over the two TP shards
LOGICAL_ROWS = 50  # of a 64-row weight whose last 14 rows are padding


class _Fused(AbstractModuleBase):
    def __init__(self) -> None:
        super().__init__()
        self.qkv = ColumnParallelLinear(DIM, sum(SEGMENTS), has_bias=False, fused_segments=SEGMENTS)
        self.head = ColumnParallelLinear(DIM, 64, has_bias=False, gather_output=True)
        self.head.weight.checkpoint_layout = {"logical_extent": (2, LOGICAL_ROWS)}
        self.inp = LinearLayer(DIM, DIM)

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
    pieces = []
    for g, size in enumerate(SEGMENTS):
        start = sum(SEGMENTS[:g]) // 2
        pieces.extend(shard[:, :, start : start + size // 2, :] for shard in shards)
    expected = np.concatenate(pieces, axis=2)
    ((got_name, got),) = dcp.canonical_parameters(model, names=[name])
    assert got_name == name
    np.testing.assert_array_equal(_as_float(got), expected)


def test_padding_rows_are_cut_and_a_replicated_weight_is_one_copy(tp_mesh):
    model = _Fused()
    params = model.parameters()
    head = next(n for n in params if n.endswith("head/weight"))
    inp = next(n for n in params if n.endswith("inp/weight"))
    out = dict(dcp.canonical_parameters(model, names=[head, inp]))
    expected_head = np.concatenate(_shards(params[head]), axis=2)[:, :, :LOGICAL_ROWS, :]
    np.testing.assert_array_equal(_as_float(out[head]), expected_head)
    np.testing.assert_array_equal(_as_float(out[inp]), _shards(params[inp])[0])


def test_the_host_read_of_a_checkpoint_matches_the_live_model(tp_mesh, tmp_path):
    model = _Fused()
    dcp.save(str(tmp_path / "ckpt"), model=model)
    live = dict(dcp.canonical_parameters(model))
    saved = dict(dcp.iter_canonical(str(tmp_path / "ckpt")))
    assert saved.keys() == live.keys()
    for name in live:
        assert saved[name].dtype == live[name].dtype, name
        np.testing.assert_array_equal(saved[name].view(np.uint16), live[name].view(np.uint16), err_msg=name)


def test_a_subset_saves_and_loads_only_what_is_trained(tp_mesh, tmp_path):
    model = _Fused()
    params = model.parameters()
    frozen = [n for n in params if "qkv" in n or "head" in n]
    for name in frozen:
        params[name].set_requires_grad(False)
    optimizer = make_adamw(params)
    train_step(model, optimizer, DIM)
    subset = dcp.trainable(model)
    assert set(subset.names) == set(params) - set(frozen)

    ckpt = str(tmp_path / "subset")
    dcp.save(ckpt, model=subset, optimizer=optimizer)
    keys = set(dcp.read_index(ckpt).entries)
    assert {k for k in keys if k.startswith("model/")} == {f"model/{n}" for n in subset.names}
    assert not any(frozen_name in key for key in keys for frozen_name in frozen)

    saved = {n: _as_float(a) for n, a in dcp.canonical_parameters(model, names=subset.names)}
    frozen_before = {n: _as_float(a) for n, a in dcp.canonical_parameters(model, names=frozen)}
    train_step(model, optimizer, DIM)  # moves the trained parameters away from the checkpoint
    dcp.load(ckpt, model=dcp.trainable(model), optimizer=optimizer)
    for name, array in dcp.canonical_parameters(model, names=subset.names):
        np.testing.assert_array_equal(_as_float(array), saved[name], err_msg=name)
    for name, array in dcp.canonical_parameters(model, names=frozen):
        np.testing.assert_array_equal(_as_float(array), frozen_before[name], err_msg=name)
