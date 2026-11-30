# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""FSDP with its collectives on a sub-device of their own (``fully_shard(collective_sub_device=1)``).

Each chip is split into sub-device 0 (compute, every column but the last two) and sub-device 1 (the last two columns).
With the split loaded, moving the collectives to sub-device 1 must not change a bit of the forward output or of the
gradients: the collectives' results don't depend on their cores, and switching sub-devices keeps the device's work in
order. The reference keeps the collectives on sub-device 0 under the same split, so compute runs on the same cores in
both runs.
"""

from __future__ import annotations

import contextlib
from typing import Dict

import numpy as np
import pytest

import ttnn
import ttml
from ttml.modules import AbstractModuleBase, LinearLayer

from test_fsdp import (
    _build_block_with_known_weights,
    _read_fsdp_sharded_to_numpy,
    _read_replicated_to_numpy,
    _replicated_mapper,
)

pytestmark = pytest.mark.requires_device

COLLECTIVE_COLUMNS = 2


@contextlib.contextmanager
def _split():
    ctx = ttml.autograd.AutoContext.get_instance()
    ctx.load_sub_devices(ttml.core.split_last_columns(ctx.get_device(), COLLECTIVE_COLUMNS))
    try:
        yield
    finally:
        ctx.unload_sub_devices()


def _run(collective_sub_device, input_np, hidden, monkeypatch):
    """Forward and backward of a two-layer block under FSDP; returns the output, the gathered gradients and the cores
    each collective was placed on."""
    placements = []
    for name in ("all_gather", "reduce_scatter"):
        collective = getattr(ttml.core.distributed, name)

        def recorded(*args, _collective=collective, **kwargs):
            placements.append(ttml.core.sub_core_grids())
            return _collective(*args, **kwargs)

        monkeypatch.setattr(ttml.core.distributed, name, recorded)
    model = _build_block_with_known_weights(64, hidden, 64, seed=42)
    model.train()
    ttml.fsdp.fully_shard(model, collective_sub_device=collective_sub_device)
    x = ttml.autograd.Tensor.from_numpy(input_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, _replicated_mapper())
    out = model(x)
    mesh = ttml.mesh()
    out_np = _read_replicated_to_numpy(out, mesh)
    loss = ttml.ops.unary.mean(out)
    loss.backward(False)
    grads: Dict[str, np.ndarray] = {}
    for name, t in model.named_parameters():
        assert ttml.fsdp.is_fsdp_managed(t), name
        grads[name] = _read_fsdp_sharded_to_numpy(t.get_grad_tensor(), mesh, int(t._fsdp_shard_dim))
    ttml.autograd.AutoContext.get_instance().reset_graph()
    monkeypatch.undo()
    return out_np, grads, placements


class TestFSDPOnACollectiveSubDevice:
    @pytest.fixture(autouse=True)
    def _setup(self, fsdp_mesh):
        ttml.autograd.AutoContext.get_instance().set_seed(42)

    def test_placement_follows_the_scope(self):
        assert ttml.core.sub_core_grids() is None
        with _split():
            compute = ttml.core.sub_core_grids()
            with ttml.core.sub_device(1):
                collectives = ttml.core.sub_core_grids()
            assert ttml.core.sub_core_grids() == compute
            assert compute.subtract(collectives) == compute
        assert ttml.core.sub_core_grids() is None

    def test_collectives_on_their_sub_device_change_nothing(self, monkeypatch):
        input_np = np.random.default_rng(1).standard_normal((2, 1, 32, 64)).astype(np.float32) * 0.1
        with _split():
            compute = ttml.core.sub_core_grids()
            with ttml.core.sub_device(1):
                collectives = ttml.core.sub_core_grids()
            ref_out, ref_grads, ref_placements = _run(None, input_np, 128, monkeypatch)
            out, grads, placements = _run(1, input_np, 128, monkeypatch)
        # Both runs gather and reduce-scatter; only the second does it on the collective columns.
        assert ref_placements and all(cores == compute for cores in ref_placements)
        assert len(placements) == len(ref_placements) and all(cores == collectives for cores in placements)
        np.testing.assert_array_equal(out, ref_out)
        assert grads.keys() == ref_grads.keys()
        for name, grad in grads.items():
            np.testing.assert_array_equal(grad, ref_grads[name], err_msg=name)

    def test_shards_that_are_not_whole_tiles_are_refused(self, expect_error):
        # hidden=48 splits fc1's bias into shards of 24 elements.
        model = _build_block_with_known_weights(64, 48, 64, seed=42)
        with _split():
            with expect_error(RuntimeError, "aren't whole tiles"):
                ttml.fsdp.fully_shard(model, collective_sub_device=1)
        # The refusal comes before anything is sharded.
        assert not hasattr(model, "_fsdp_state")
        assert not any(ttml.fsdp.is_fsdp_managed(t) for _, t in model.named_parameters())

    def test_a_scope_object_opens_once(self, expect_error):
        with _split():
            scope = ttml.core.sub_device(1)
            with scope:
                with expect_error(RuntimeError, "already open"):
                    with scope:
                        pass
                assert ttml.core.sub_core_grids() is not None
