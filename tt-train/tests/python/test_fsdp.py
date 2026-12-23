# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``ttml.fsdp.fully_shard`` on a multi-device mesh.

Covered:
  * Shard mechanics on a single ``LinearLayer`` — local-shape change,
    dtype preservation, ``_fsdp_managed`` marker.
  * ``shard -> gather`` matches the source tensor (proves the shards are
    the correct slices, not arbitrary garbage).
  * ``shard -> unshard`` round-trip preserves the full tensor's values.
  * ``fully_shard`` guard rails: double-wrap raises, unknown axis raises.
  * Root-wrapping with nested blocks (FSDP2-root semantics: the root
    wrapper claims only parameters NOT already owned by a nested
    wrapper).
  * Forward and backward equivalence against a replicated reference
    (every device runs the same computation, every device sees the same
    weights). With identical inputs on every device the reduce-scatter
    mean inside FSDP's backward_post collapses to the per-device full
    grad sliced to the local shard, so the gathered FSDP grad must
    match the full reference grad (modulo bf16 rounding).

These tests need two devices on the ``"fsdp"`` axis (the smallest viable
layout, e.g. an N300 board); the shared module-scoped ``fsdp_mesh`` fixture in
``conftest.py`` skips the whole file when the mesh cannot be opened.

NOTE: placements on the underlying ttnn tensors are NOT a reliable
indicator of shard state in TTML right now — several CCL ops drop or
fail to update them. The tests below intentionally do not assert on
``tensor_topology().placements()``; they rely on the ``_fsdp_managed``
marker and on actual data-level checks via host-side numpy gathers.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pytest

import ttnn
import ttml
from ttml.modules import AbstractModuleBase, LinearLayer, ModuleList

from tensor_helpers import relative_l2


pytestmark = pytest.mark.requires_device


# ---------------------------------------------------------------------------
# Numpy <-> distributed tensor helpers
# ---------------------------------------------------------------------------


def _replicated_mapper():
    """A mesh mapper that replicates a tensor on every mesh axis."""
    device = ttml.autograd.AutoContext.get_instance().get_device()
    mesh = ttml.mesh()
    placements = [ttnn.PlacementReplicate() for _ in mesh.shape]
    return ttnn.create_mesh_mapper(device, ttnn.MeshMapperConfig(placements))


def _read_replicated_to_numpy(autograd_tensor, mesh, *, dtype=ttnn.DataType.FLOAT32):
    """Read a tensor identical on every mesh device into canonical numpy.

    Compose along an unused tensor dim per mesh axis (the first ``n_axes``
    dims), then slice each stacking dim back to the per-device size.
    Works for any tensor of rank >= ``len(mesh.shape)``.
    """
    device = ttml.autograd.AutoContext.get_instance().get_device()
    n_axes = len(mesh.shape)
    composer_dims = list(range(n_axes))
    composer = ttnn.create_mesh_composer(device, ttnn.MeshComposerConfig(composer_dims))
    full_np = autograd_tensor.to_numpy(dtype, composer=composer)
    slicer = [slice(None)] * full_np.ndim
    for d in range(n_axes):
        per_dev_size = full_np.shape[d] // mesh.shape[d]
        slicer[d] = slice(0, per_dev_size)
    return full_np[tuple(slicer)]


def _read_mean_over_devices(autograd_tensor, mesh, *, dtype=ttnn.DataType.FLOAT32):
    """The mean over the mesh devices of a tensor that differs from device to device, and how far the first device
    is from that mean (relative L2). The tensor's first ``len(mesh.shape)`` dims have to be 1."""
    device = ttml.autograd.AutoContext.get_instance().get_device()
    axes = tuple(range(len(mesh.shape)))
    composer = ttnn.create_mesh_composer(device, ttnn.MeshComposerConfig(list(axes)))
    per_device = autograd_tensor.to_numpy(dtype, composer=composer)
    mean = per_device.mean(axis=axes, keepdims=True)
    return mean, relative_l2(per_device[(slice(0, 1),) * len(axes)], mean)


def _read_fsdp_sharded_to_numpy(autograd_tensor, mesh, shard_dim, *, dtype=ttnn.DataType.FLOAT32):
    """Gather an FSDP-sharded tensor across the ``"fsdp"`` axis into numpy.

    The "fsdp" axis composes along ``shard_dim`` (concat the shards);
    every other axis (replicated) gets a scratch tensor dim that we slice
    back to its per-device size afterwards.
    """
    device = ttml.autograd.AutoContext.get_instance().get_device()
    fsdp_axis = mesh.axis_index("fsdp")
    rank = autograd_tensor.get_rank()

    composer_dims = []
    scratch_iter = iter(d for d in range(rank) if d != shard_dim)
    scratch_axes = []
    for ax_idx in range(len(mesh.shape)):
        if ax_idx == fsdp_axis:
            composer_dims.append(shard_dim)
        else:
            d = next(scratch_iter)
            composer_dims.append(d)
            scratch_axes.append((ax_idx, d))

    composer = ttnn.create_mesh_composer(device, ttnn.MeshComposerConfig(composer_dims))
    full_np = autograd_tensor.to_numpy(dtype, composer=composer)

    if scratch_axes:
        slicer = [slice(None)] * full_np.ndim
        for ax_idx, d in scratch_axes:
            per_dev_size = full_np.shape[d] // mesh.shape[ax_idx]
            slicer[d] = slice(0, per_dev_size)
        full_np = full_np[tuple(slicer)]
    return full_np


def _set_param_replicated(autograd_tensor, full_np, *, dtype=ttnn.DataType.BFLOAT16) -> None:
    """Overwrite a parameter's value with a freshly built replicated tensor."""
    mapper = _replicated_mapper()
    new_t = ttml.autograd.Tensor.from_numpy(full_np.astype(np.float32), ttnn.Layout.TILE, dtype, mapper)
    autograd_tensor.set_value(new_t.get_value())


# ---------------------------------------------------------------------------
# Tiny test models
# ---------------------------------------------------------------------------


class _TinyBlock(AbstractModuleBase):
    """Two-linear-layer block with biases."""

    def __init__(self, in_features: int, hidden: int, out_features: int) -> None:
        super().__init__()
        self.fc1 = LinearLayer(in_features, hidden, has_bias=True)
        self.fc2 = LinearLayer(hidden, out_features, has_bias=True)

    def forward(self, x):
        return self.fc2(self.fc1(x))


class _TinyModel(AbstractModuleBase):
    """A few blocks + a head, used to exercise FSDP2-root wrapping semantics."""

    def __init__(self, in_features: int, hidden: int, out_features: int, num_blocks: int = 2) -> None:
        super().__init__()
        self.blocks = ModuleList([_TinyBlock(in_features, hidden, out_features) for _ in range(num_blocks)])
        self.head = LinearLayer(out_features, out_features, has_bias=False)

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        return self.head(x)


class _TiedPair(AbstractModuleBase):
    """Two linears sharing one weight, the way ``tok_emb``/``fc`` are tied in Llama."""

    def __init__(self, features: int) -> None:
        super().__init__()
        self.fc1 = LinearLayer(features, features, has_bias=False)
        self.fc2 = LinearLayer(features, features, has_bias=False)
        self.fc2.weight = self.fc1.weight

    def forward(self, x):
        return self.fc2(self.fc1(x))


def _build_block_with_known_weights(in_features: int, hidden: int, out_features: int, *, seed: int = 42) -> _TinyBlock:
    """Build a ``_TinyBlock`` whose parameters are deterministic and replicated.

    LinearLayer's default uniform init is non-deterministic across processes;
    we overwrite every param with seeded random data so the reference run
    and the FSDP run start from the exact same numbers on every device.
    """
    rng = np.random.default_rng(seed)
    block = _TinyBlock(in_features, hidden, out_features)
    for _, t in block.named_parameters():
        shape = tuple(t.shape())
        data = rng.standard_normal(shape).astype(np.float32) * 0.1
        _set_param_replicated(t, data)
    return block


# ---------------------------------------------------------------------------
# fully_shard mechanics on a single LinearLayer
# ---------------------------------------------------------------------------


class TestFullyShardLinear:
    """``fully_shard`` mechanics on a single ``LinearLayer``."""

    @pytest.fixture(autouse=True)
    def _setup(self, fsdp_mesh):
        self.mesh = fsdp_mesh
        self.axis_size = fsdp_mesh.axis_size("fsdp")
        ttml.autograd.AutoContext.get_instance().set_seed(42)
        np.random.seed(42)

    def test_shard_changes_local_shape(self):
        """After ``fully_shard``, the per-device shape collapses along the chosen dim.

        Auto picks ``rank-2`` for weight (the typical "O" dim in
        ``[1,1,O,I]``). Bias has ``shape[rank-2] == 1`` so auto falls
        through to ``rank-1``.
        """
        in_features, out_features = 64, 128
        linear = LinearLayer(in_features, out_features, has_bias=True)

        assert linear.weight.tensor.shape() == [1, 1, out_features, in_features]
        assert linear.bias.tensor.shape() == [1, 1, 1, out_features]

        ttml.fsdp.fully_shard(linear)

        assert linear.weight.tensor.shape() == [1, 1, out_features // self.axis_size, in_features]
        assert linear.bias.tensor.shape() == [1, 1, 1, out_features // self.axis_size]

        assert ttml.fsdp.is_fsdp_managed(linear.weight.tensor)
        assert ttml.fsdp.is_fsdp_managed(linear.bias.tensor)
        assert ttml.fsdp.fsdp_axis_of(linear.weight.tensor) == self.mesh.axis_index("fsdp")

    def test_shard_preserves_dtype(self):
        """``fully_shard`` does not change the parameter dtype (bf16 stays bf16)."""
        linear = LinearLayer(64, 128, has_bias=True)
        weight_dtype_before = linear.weight.tensor.get_value().dtype
        bias_dtype_before = linear.bias.tensor.get_value().dtype

        ttml.fsdp.fully_shard(linear)

        assert linear.weight.tensor.get_value().dtype == weight_dtype_before
        assert linear.bias.tensor.get_value().dtype == bias_dtype_before

    def test_shard_gather_matches_original(self):
        """Set known random weights, shard, gather across mesh, compare to source.

        The gather is bit-exact against the bf16-quantised pre-shard
        snapshot: FSDP's shard step is a redistribute through host, so it
        must not perturb values, only their layout.
        """
        in_features, out_features = 64, 128
        linear = LinearLayer(in_features, out_features, has_bias=True)

        rng = np.random.default_rng(0)
        weight_np = rng.standard_normal((1, 1, out_features, in_features)).astype(np.float32) * 0.1
        bias_np = rng.standard_normal((1, 1, 1, out_features)).astype(np.float32) * 0.1
        _set_param_replicated(linear.weight.tensor, weight_np)
        _set_param_replicated(linear.bias.tensor, bias_np)

        # Snapshot the bf16-quantised baseline AFTER set_value, so the
        # comparison below isn't fighting bf16 rounding from the
        # fp32 -> bf16 host -> device hop.
        weight_bf16 = _read_replicated_to_numpy(linear.weight.tensor, self.mesh)
        bias_bf16 = _read_replicated_to_numpy(linear.bias.tensor, self.mesh)

        ttml.fsdp.fully_shard(linear)

        weight_shard_dim = int(linear.weight.tensor._fsdp_shard_dim)
        bias_shard_dim = int(linear.bias.tensor._fsdp_shard_dim)
        gathered_w = _read_fsdp_sharded_to_numpy(linear.weight.tensor, self.mesh, weight_shard_dim)
        gathered_b = _read_fsdp_sharded_to_numpy(linear.bias.tensor, self.mesh, bias_shard_dim)

        assert gathered_w.shape == weight_bf16.shape
        assert gathered_b.shape == bias_bf16.shape
        np.testing.assert_array_equal(gathered_w, weight_bf16)
        np.testing.assert_array_equal(gathered_b, bias_bf16)

    def test_shard_unshard_round_trip_preserves_values(self):
        """``shard -> unshard`` returns the parameter to its full shape and values."""
        in_features, out_features = 64, 128
        linear = LinearLayer(in_features, out_features, has_bias=True)

        rng = np.random.default_rng(123)
        weight_np = rng.standard_normal((1, 1, out_features, in_features)).astype(np.float32) * 0.1
        _set_param_replicated(linear.weight.tensor, weight_np)
        weight_before = _read_replicated_to_numpy(linear.weight.tensor, self.mesh)
        dtype_before = linear.weight.tensor.get_value().dtype

        ttml.fsdp.fully_shard(linear)
        assert linear.weight.tensor.shape() == [1, 1, out_features // self.axis_size, in_features]

        linear.unshard()
        assert linear.weight.tensor.shape() == [1, 1, out_features, in_features]
        assert linear.weight.tensor.get_value().dtype == dtype_before
        weight_after = _read_replicated_to_numpy(linear.weight.tensor, self.mesh)
        np.testing.assert_array_equal(weight_before, weight_after)

    def test_double_wrap_raises(self, expect_error):
        """Calling ``fully_shard`` twice on the same module raises."""
        linear = LinearLayer(64, 128, has_bias=False)
        ttml.fsdp.fully_shard(linear)
        with expect_error(RuntimeError, "already wrapped with fully_shard"):
            ttml.fsdp.fully_shard(linear)

    def test_replicate_patterns_keep_params_replicated(self):
        """Params matching ``replicate`` are left unsharded."""
        linear = LinearLayer(64, 48, has_bias=True)
        ttml.fsdp.fully_shard(linear, replicate=["bias"])

        assert linear.bias.tensor.shape() == [1, 1, 1, 48]
        assert not ttml.fsdp.is_fsdp_managed(linear.bias.tensor)
        assert ttml.fsdp.is_fsdp_managed(linear.weight.tensor)
        assert ttml.fsdp.replicated_parameters(linear) == {"bias": ["bias"]}
        assert ttml.fsdp.unmatched_replicate_patterns(linear, ["bias", "no_such_param"]) == ["no_such_param"]

    def test_replicate_keeps_a_lazy_param_replicated(self):
        """A lazy param built without a mapper has no placements yet; it is replicated, so the pattern holds."""
        with ttml.lazy_init():
            linear = LinearLayer(64, 48, has_bias=True)
        ttml.fsdp.fully_shard(linear, replicate=["bias"])
        ttml.materialize_module(linear)

        assert linear.bias.tensor.shape() == [1, 1, 1, 48]
        assert not ttml.fsdp.is_fsdp_managed(linear.bias.tensor)
        assert ttml.fsdp.is_fsdp_managed(linear.weight.tensor)
        assert ttml.fsdp.replicated_parameters(linear) == {"bias": ["bias"]}

    def test_unmatched_patterns_empty_without_fully_shard(self):
        """If nothing was wrapped, no pattern was applied, so none is reported."""
        linear = LinearLayer(64, 48, has_bias=True)
        assert ttml.fsdp.unmatched_replicate_patterns(linear, ["no_such_param"]) == []

    def test_replicate_rejects_a_bare_string(self, expect_error):
        linear = LinearLayer(64, 48, has_bias=True)
        with expect_error(TypeError, "replicate must be a list of regex patterns"):
            ttml.fsdp.fully_shard(linear, replicate="bias")

    def test_replicate_rejects_an_invalid_regex(self, expect_error):
        linear = LinearLayer(64, 48, has_bias=True)
        with expect_error(ValueError, "invalid pattern"):
            ttml.fsdp.fully_shard(linear, replicate=["bias("])
        assert not hasattr(linear, "_fsdp_state"), "a rejected pattern must not leave the module half-wrapped"

    def test_replicate_matches_any_alias_of_a_tied_param(self):
        """A pattern naming the second alias of a tied weight still keeps it replicated."""
        model = _TiedPair(64)
        ttml.fsdp.fully_shard(model, replicate=[r"^fc2\.weight$"])

        assert model.fc1.weight is model.fc2.weight
        assert model.fc1.weight.tensor.shape() == [1, 1, 64, 64]
        assert not ttml.fsdp.is_fsdp_managed(model.fc1.weight.tensor)
        assert ttml.fsdp.replicated_parameters(model) == {"fc1.weight": [r"^fc2\.weight$"]}

    def test_outer_wrapper_skips_a_tied_param_an_inner_wrapper_replicated(self):
        """The root sees the tied weight through ``fc2`` but must not shard what ``fc1``'s wrapper replicated."""
        model = _TiedPair(64)
        ttml.fsdp.fully_shard(model.fc1, replicate=["weight"])
        ttml.fsdp.fully_shard(model)

        assert model.fc2.weight.tensor.shape() == [1, 1, 64, 64]
        assert not ttml.fsdp.is_fsdp_managed(model.fc2.weight.tensor)
        assert ttml.fsdp.replicated_parameters(model) == {"fc1.weight": ["weight"]}

    def test_replicate_rejects_a_param_already_sharded_on_the_axis(self, expect_error):
        """A param already sharded on the FSDP axis can't be reported as replicated."""
        linear = LinearLayer(64, 128, has_bias=False)
        data = np.zeros(tuple(linear.weight.tensor.shape()), dtype=np.float32)
        sharded = ttml.autograd.Tensor.from_numpy(
            data, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, self.mesh.axis_mapper("fsdp", tdim=2)
        )
        linear.weight.tensor.set_value(sharded.get_value())
        with expect_error(RuntimeError, "already sharded on mesh axis 'fsdp'"):
            ttml.fsdp.fully_shard(linear, replicate=["weight"])

    def test_invalid_axis_raises(self, expect_error):
        """Sharding on an axis the mesh doesn't have raises before any state change."""
        linear = LinearLayer(64, 128, has_bias=False)
        with expect_error(RuntimeError, "Mesh has no axis named"):
            ttml.fsdp.fully_shard(linear, mesh_axis="this_axis_does_not_exist")

    def test_prefers_tile_aligned_shard_dim(self):
        """``[1,1,24k,32k]`` over ``k``: rows would split into 24 (sub-tile), so columns (32) are sharded."""
        in_features, out_features = 32 * self.axis_size, 24 * self.axis_size
        linear = LinearLayer(in_features, out_features, has_bias=False)
        ttml.fsdp.fully_shard(linear)

        assert linear.weight.tensor.shape() == [1, 1, out_features, 32]
        assert linear.weight.tensor._fsdp_shard_dim == 3

    def test_warns_once_per_shape_when_no_dim_is_tile_aligned(self, monkeypatch):
        """Bias ``[1,1,1,24k]`` has no aligned dim: still sharded, warned once per shape."""
        monkeypatch.setattr(ttml.fsdp, "_warned_misaligned", set())
        in_features, out_features = 32 * self.axis_size, 24 * self.axis_size
        first = LinearLayer(in_features, out_features, has_bias=True)
        second = LinearLayer(in_features, out_features, has_bias=True)
        with pytest.warns(UserWarning, match="composite path") as record:
            ttml.fsdp.fully_shard(first)
            ttml.fsdp.fully_shard(second)

        assert sum("composite path" in str(w.message) for w in record) == 1
        for linear in (first, second):
            assert ttml.fsdp.is_fsdp_managed(linear.bias.tensor)
            assert linear.bias.tensor.shape() == [1, 1, 1, 24]


# ---------------------------------------------------------------------------
# Root-wrapping semantics
# ---------------------------------------------------------------------------


class TestFullyShardRoot:
    """``fully_shard`` on a multi-block model in FSDP2-root style."""

    @pytest.fixture(autouse=True)
    def _setup(self, fsdp_mesh):
        self.mesh = fsdp_mesh
        ttml.autograd.AutoContext.get_instance().set_seed(7)
        np.random.seed(7)

    def test_root_wrapper_excludes_block_params(self):
        """Per-block wrappers manage their own params; the root manages only ``head``."""
        model = _TinyModel(64, 128, 64, num_blocks=2)

        for blk in model.blocks:
            ttml.fsdp.fully_shard(blk)
        ttml.fsdp.fully_shard(model)

        # Every block's parameters are FSDP-managed (by the block wrapper).
        for blk in model.blocks:
            assert ttml.fsdp.is_fsdp_managed(blk.fc1.weight.tensor)
            assert ttml.fsdp.is_fsdp_managed(blk.fc1.bias.tensor)
            assert ttml.fsdp.is_fsdp_managed(blk.fc2.weight.tensor)
            assert ttml.fsdp.is_fsdp_managed(blk.fc2.bias.tensor)

        # The head, owned only by the root, is FSDP-managed too.
        assert ttml.fsdp.is_fsdp_managed(model.head.weight.tensor)


# ---------------------------------------------------------------------------
# Forward / backward equivalence vs replicated reference
# ---------------------------------------------------------------------------


class TestFSDPEquivalence:
    """Equivalence vs a replicated (non-FSDP) reference run.

    Both runs use the *same* multi-device mesh and the *same* replicated
    input on every device, so for the reference the forward output and
    every parameter's grad are identical on every rank — which means we
    can compare a single device's view to the full FSDP gather.

    With identical replicated inputs the reduce-scatter mean inside
    ``backward_post`` collapses to the per-device full grad sliced to
    the local shard, so the gathered FSDP grad equals the full reference
    grad.
    """

    @pytest.fixture(autouse=True)
    def _setup(self, fsdp_mesh):
        self.mesh = fsdp_mesh
        ttml.autograd.AutoContext.get_instance().set_seed(0)
        np.random.seed(0)

    @staticmethod
    def _make_input(batch_size: int, seq_len: int, features: int, *, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.standard_normal((batch_size, 1, seq_len, features)).astype(np.float32) * 0.1

    @pytest.mark.parametrize("replicate", [(), ("fc1.bias",)], ids=["sharded", "bias_replicated"])
    @pytest.mark.parametrize("hidden", [128, 48], ids=["tile_aligned", "misaligned"])
    def test_forward_matches_reference(self, replicate, hidden):
        """FSDP forward output ≈ replicated-reference forward output."""
        in_features, out_features = 64, 64
        batch_size, seq_len = 2, 32
        input_np = self._make_input(batch_size, seq_len, in_features, seed=0)
        mapper = _replicated_mapper()

        # ---- Reference: replicated model, no fully_shard.
        ref_model = _build_block_with_known_weights(in_features, hidden, out_features, seed=42)
        ref_model.eval()
        x_ref = ttml.autograd.Tensor.from_numpy(input_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, mapper)
        out_ref = ref_model(x_ref)
        out_ref_np = _read_replicated_to_numpy(out_ref, self.mesh)
        ttml.autograd.AutoContext.get_instance().reset_graph()

        # ---- FSDP: same initial weights, fully_shard, same input.
        fsdp_model = _build_block_with_known_weights(in_features, hidden, out_features, seed=42)
        fsdp_model.eval()
        ttml.fsdp.fully_shard(fsdp_model, replicate=replicate)
        x_fsdp = ttml.autograd.Tensor.from_numpy(input_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, mapper)
        out_fsdp = fsdp_model(x_fsdp)
        out_fsdp_np = _read_replicated_to_numpy(out_fsdp, self.mesh)
        ttml.autograd.AutoContext.get_instance().reset_graph()

        assert out_fsdp_np.shape == out_ref_np.shape
        np.testing.assert_array_equal(out_fsdp_np, out_ref_np)

    @pytest.mark.parametrize("replicate", [(), ("fc1.bias",)], ids=["sharded", "bias_replicated"])
    @pytest.mark.parametrize("hidden", [128, 48], ids=["tile_aligned", "misaligned"])
    def test_backward_matches_reference(self, replicate, hidden):
        """FSDP gathered gradients ≈ replicated-reference gradients (``hidden=48`` shards ``fc1.bias`` sub-tile)."""
        in_features, out_features = 64, 64
        batch_size, seq_len = 2, 32
        input_np = self._make_input(batch_size, seq_len, in_features, seed=1)
        mapper = _replicated_mapper()

        # ---- Reference backward
        ref_model = _build_block_with_known_weights(in_features, hidden, out_features, seed=42)
        ref_model.train()
        x_ref = ttml.autograd.Tensor.from_numpy(input_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, mapper)
        out_ref = ref_model(x_ref)
        loss_ref = ttml.ops.unary.mean(out_ref)
        loss_ref.backward(False)

        ref_grads: Dict[str, np.ndarray] = {}
        for name, t in ref_model.named_parameters():
            if not t.is_grad_initialized():
                continue
            grad_t = t.get_grad_tensor()
            ref_grads[name] = _read_replicated_to_numpy(grad_t, self.mesh)
        ttml.autograd.AutoContext.get_instance().reset_graph()

        assert ref_grads, "Reference run should have produced gradients for at least one parameter"

        # ---- FSDP backward
        fsdp_model = _build_block_with_known_weights(in_features, hidden, out_features, seed=42)
        fsdp_model.train()
        ttml.fsdp.fully_shard(fsdp_model, replicate=replicate)
        x_fsdp = ttml.autograd.Tensor.from_numpy(input_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, mapper)
        out_fsdp = fsdp_model(x_fsdp)
        loss_fsdp = ttml.ops.unary.mean(out_fsdp)
        loss_fsdp.backward(False)

        fsdp_grads: Dict[str, np.ndarray] = {}
        unmanaged: List[str] = []
        for name, t in fsdp_model.named_parameters():
            if not t.is_grad_initialized():
                continue
            grad_t = t.get_grad_tensor()
            if ttml.fsdp.is_fsdp_managed(t):
                fsdp_grads[name] = _read_fsdp_sharded_to_numpy(grad_t, self.mesh, int(t._fsdp_shard_dim))
            else:
                # Replicated: every rank got the same input, so the grads already match.
                unmanaged.append(name)
                fsdp_grads[name] = _read_replicated_to_numpy(grad_t, self.mesh)
        ttml.autograd.AutoContext.get_instance().reset_graph()

        # Exactly the params named by ``replicate`` stayed replicated; everything else was sharded.
        assert ttml.fsdp.replicated_parameters(fsdp_model) == {p: [p] for p in replicate}
        assert len(unmanaged) == len(replicate), f"unexpectedly unsharded: {unmanaged}"

        assert set(fsdp_grads.keys()) == set(
            ref_grads.keys()
        ), f"FSDP grad keys {sorted(fsdp_grads)} != reference keys {sorted(ref_grads)}"
        for name in ref_grads:
            assert fsdp_grads[name].shape == ref_grads[name].shape, (
                f"Grad shape mismatch for {name}: "
                f"FSDP gathered {fsdp_grads[name].shape} vs reference {ref_grads[name].shape}"
            )
            np.testing.assert_array_equal(fsdp_grads[name], ref_grads[name])

    def test_sync_gradients_averages_replicated_grads(self):
        """With a different batch slice on each rank, ``sync_gradients`` averages a replicated grad."""
        in_features, hidden, out_features = 64, 128, 64
        batch_size, seq_len = 2 * self.mesh.axis_size("fsdp"), 32
        input_np = self._make_input(batch_size, seq_len, in_features, seed=2)

        # ---- Reference: full batch on every device.
        ref_model = _build_block_with_known_weights(in_features, hidden, out_features, seed=42)
        ref_model.train()
        x_ref = ttml.autograd.Tensor.from_numpy(
            input_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, _replicated_mapper()
        )
        ttml.ops.unary.mean(ref_model(x_ref)).backward(False)
        ref_grad = _read_replicated_to_numpy(ref_model.fc1.weight.tensor.get_grad_tensor(), self.mesh)
        ttml.autograd.AutoContext.get_instance().reset_graph()

        # ---- FSDP with fc1.weight replicated, batch sharded over the fsdp axis.
        fsdp_model = _build_block_with_known_weights(in_features, hidden, out_features, seed=42)
        fsdp_model.train()
        ttml.fsdp.fully_shard(fsdp_model, replicate=["fc1.weight"])
        x_fsdp = ttml.autograd.Tensor.from_numpy(
            input_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, self.mesh.axis_mapper("fsdp", tdim=0)
        )
        ttml.ops.unary.mean(fsdp_model(x_fsdp)).backward(False)
        weight = fsdp_model.fc1.weight.tensor
        local_grad = _read_replicated_to_numpy(weight.get_grad_tensor(), self.mesh)  # rank 0's slice only
        ttml.sync_gradients(fsdp_model.parameters())
        synced_grad = _read_replicated_to_numpy(weight.get_grad_tensor(), self.mesh)
        ttml.autograd.AutoContext.get_instance().reset_graph()

        tol = {"rtol": 1e-2, "atol": 1e-2 * float(np.abs(ref_grad).max())}
        assert not np.allclose(local_grad, ref_grad, **tol), "each rank should start with its own slice's grad"
        np.testing.assert_allclose(synced_grad, ref_grad, **tol)


# ---------------------------------------------------------------------------
# A managed parameter that a backward doesn't reach
# ---------------------------------------------------------------------------


class _TwoBranch(AbstractModuleBase):
    """``b`` runs only while ``use_b`` is set, so a backward can leave its weight without a gradient."""

    def __init__(self, features: int) -> None:
        super().__init__()
        self.a = LinearLayer(features, features, has_bias=False)
        self.b = LinearLayer(features, features, has_bias=False)
        self.use_b = True

    def forward(self, x):
        y = self.a(x)
        return self.b(y) if self.use_b else y


@pytest.mark.parametrize(
    "optimizer_config",
    [{"type": "SGD", "lr": 0.1, "momentum": 0.9}, {"type": "AdamW", "lr": 0.01}],
    ids=["sgd_momentum", "adamw"],
)
def test_a_managed_parameter_without_a_gradient_is_resharded(fsdp_mesh, optimizer_config):
    """``backward_post`` swaps the shard back for every managed parameter, also one the backward didn't reach, so the
    optimizer step and the next backward see shard-shaped values. SGD's momentum still moves that parameter."""
    features = 64
    rng = np.random.default_rng(3)
    model = _TwoBranch(features)
    for _, tensor in sorted(model.named_parameters()):
        _set_param_replicated(tensor, rng.standard_normal(tuple(tensor.shape())).astype(np.float32) * 0.1)
    model.train()
    ttml.fsdp.fully_shard(model)
    optimizer = ttml.optimizers.create_optimizer(optimizer_config, model.parameters())
    b_weight = model.b.weight.tensor
    mapper = _replicated_mapper()

    def value_shapes() -> dict:
        native = ttml.autograd.PreferredPrecision.NATIVE
        return {name: tuple(tensor.get_value(native).shape) for name, tensor in model.named_parameters()}

    def backward(*, use_b: bool, seed: int) -> None:
        model.use_b = use_b
        input_np = np.random.default_rng(seed).standard_normal((2, 1, 32, features)).astype(np.float32) * 0.1
        x = ttml.autograd.Tensor.from_numpy(input_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, mapper)
        ttml.ops.unary.mean(model(x)).backward(False)
        ttml.autograd.AutoContext.get_instance().reset_graph()

    shard_shapes = value_shapes()
    b_shard_shape = tuple(b_weight.get_value(ttml.autograd.PreferredPrecision.NATIVE).shape)

    backward(use_b=True, seed=10)
    optimizer.step()
    optimizer.zero_grad()

    backward(use_b=False, seed=11)
    assert not b_weight.is_grad_initialized()
    assert value_shapes() == shard_shapes
    b_before = _read_replicated_to_numpy(b_weight, fsdp_mesh)  # rank 0's shard
    optimizer.step()
    assert value_shapes() == shard_shapes
    b_after = _read_replicated_to_numpy(b_weight, fsdp_mesh)
    if optimizer_config["type"] == "SGD":
        assert not np.array_equal(b_before, b_after), "the momentum of step 1 still moves b"
    else:
        np.testing.assert_array_equal(b_before, b_after)
    optimizer.zero_grad()

    backward(use_b=True, seed=12)
    assert b_weight.is_grad_initialized()
    assert tuple(b_weight.get_grad().shape) == b_shard_shape
    optimizer.step()
    assert value_shapes() == shard_shapes


# ---------------------------------------------------------------------------
# Gradient accumulation
# ---------------------------------------------------------------------------


@pytest.fixture
def count_collectives(monkeypatch):
    """``count_collectives()`` returns the all-gathers and reduce-scatters issued since its previous call."""
    counts = {"all_gather": 0, "reduce_scatter": 0}
    for name in counts:
        original = getattr(ttml.core.distributed, name)

        def counted(*args, _name=name, _original=original, **kwargs):
            counts[_name] += 1
            return _original(*args, **kwargs)

        monkeypatch.setattr(ttml.core.distributed, name, counted)

    def take() -> dict:
        taken = dict(counts)
        counts.update(dict.fromkeys(counts, 0))
        return taken

    return take


def _seeded(model: AbstractModuleBase, seed: int) -> AbstractModuleBase:
    """``model`` with seeded replicated weights, the same in every process."""
    rng = np.random.default_rng(seed)
    for _, tensor in sorted(model.named_parameters()):
        _set_param_replicated(tensor, rng.standard_normal(tuple(tensor.shape())).astype(np.float32) * 0.1)
    return model


def _managed_count(model: AbstractModuleBase) -> int:
    """How many parameters the ``fully_shard`` wrappers under ``model`` shard."""
    modules = [module for _, module in model.named_modules() if ttml.fsdp._is_fsdp_wrapped_module(module)]
    return sum(len(module._fsdp_state.managed) for module in modules)


def _mean_loss(model: AbstractModuleBase, features: int, seed: int):
    """Forward on a seeded batch; returns the output's mean."""
    input_np = np.random.default_rng(seed).standard_normal((2, 1, 32, features)).astype(np.float32) * 0.1
    x = ttml.autograd.Tensor.from_numpy(input_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, _replicated_mapper())
    return ttml.ops.unary.mean(model(x))


def _mean_backward(model: AbstractModuleBase, features: int, seed: int) -> None:
    """One micro-batch: forward on a seeded batch, backward of the output's mean."""
    _mean_loss(model, features, seed).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()


def test_accumulated_gradients_stay_sharded(fsdp_mesh, count_collectives):
    """A second micro-batch issues the first one's collectives: the gradient shard the first left is set aside and added
    to the new reduce-scattered one, not all-gathered (three all-gathers per parameter before)."""
    features = 64
    model = _seeded(_TinyModel(features, 128, features, num_blocks=2), seed=20)
    model.train()
    for block in model.blocks:
        ttml.fsdp.fully_shard(block)
    ttml.fsdp.fully_shard(model)
    managed = _managed_count(model)
    assert managed == 9  # four per block and the root's head

    count_collectives()
    _mean_backward(model, features, seed=21)
    first = count_collectives()
    grad_shapes = {name: tuple(tensor.get_grad().shape) for name, tensor in model.named_parameters()}
    _mean_backward(model, features, seed=22)
    second = count_collectives()

    assert first == second == {"all_gather": 2 * managed, "reduce_scatter": managed}
    assert {name: tuple(tensor.get_grad().shape) for name, tensor in model.named_parameters()} == grad_shapes


def test_a_parameter_a_micro_batch_does_not_reach_keeps_its_gradient(fsdp_mesh):
    """``backward_pre`` sets every accumulated shard aside, so one the next backward doesn't reach is put back as it
    was, while the others add the new gradient."""
    features = 64
    model = _seeded(_TwoBranch(features), seed=23)
    model.train()
    ttml.fsdp.fully_shard(model)

    def gradient(tensor) -> np.ndarray:
        return _read_fsdp_sharded_to_numpy(tensor.get_grad_tensor(), fsdp_mesh, int(tensor._fsdp_shard_dim))

    a_weight, b_weight = model.a.weight.tensor, model.b.weight.tensor
    _mean_backward(model, features, seed=24)
    a_first, b_first = gradient(a_weight), gradient(b_weight)
    model.use_b = False
    _mean_backward(model, features, seed=25)

    np.testing.assert_array_equal(gradient(b_weight), b_first)
    assert not np.array_equal(gradient(a_weight), a_first)


def _gradients(model: AbstractModuleBase, mesh) -> Dict[str, np.ndarray]:
    """Every parameter's full gradient: gathered from the shards, or read on one device if the parameter is replicated."""
    return {
        name: (
            _read_fsdp_sharded_to_numpy(tensor.get_grad_tensor(), mesh, int(tensor._fsdp_shard_dim))
            if ttml.fsdp.is_fsdp_managed(tensor)
            else _read_replicated_to_numpy(tensor.get_grad_tensor(), mesh)
        )
        for name, tensor in model.named_parameters()
    }


def _assert_same_gradients(actual: Dict[str, np.ndarray], expected: Dict[str, np.ndarray]) -> None:
    assert actual.keys() == expected.keys()
    for name, values in expected.items():
        np.testing.assert_array_equal(actual[name], values, err_msg=name)


class _RaisesBetween(AbstractModuleBase):
    """``b(a(x))`` with a backward hook between the two that raises once ``raise_in_backward`` is set: that backward
    stops after ``b``'s closures, before ``a``'s and the wrapper's ``backward_post``."""

    def __init__(self, features: int) -> None:
        super().__init__()
        self.a = LinearLayer(features, features, has_bias=False)
        self.b = LinearLayer(features, features, has_bias=False)
        self.raise_in_backward = False

    def forward(self, x):
        return self.b(ttml.autograd.callback(self.a(x), self._hook))

    def _hook(self) -> None:
        if self.raise_in_backward:
            self.raise_in_backward = False
            raise RuntimeError("backward interrupted")


def test_a_backward_that_raises_leaves_nothing_for_the_next_one(fsdp_mesh, expect_error):
    """The raising backward set the first micro-batch's shards aside and never added them back. The next forward drops
    them and clears the in-backward flag, so after ``zero_grad()`` a micro-batch gets the gradients a fresh model gets,
    bit for bit."""
    features = 64

    def wrapped() -> _RaisesBetween:
        model = _seeded(_RaisesBetween(features), seed=50)
        model.train()
        ttml.fsdp.fully_shard(model)
        return model

    fresh = wrapped()
    _mean_backward(fresh, features, seed=53)

    model = wrapped()
    optimizer = ttml.optimizers.create_optimizer({"type": "SGD", "lr": 0.1}, model.parameters())
    _mean_backward(model, features, seed=51)
    model.raise_in_backward = True
    with expect_error(RuntimeError, "backward interrupted"):
        _mean_backward(model, features, seed=52)
    context = ttml.autograd.AutoContext.get_instance()
    context.reset_graph()
    assert not context.is_backward_in_progress()
    optimizer.zero_grad()
    loss = _mean_loss(model, features, seed=53)
    assert not model._fsdp_state._in_backward and not model._fsdp_state._accumulated
    loss.backward(False)
    context.reset_graph()

    _assert_same_gradients(_gradients(model, fsdp_mesh), _gradients(fresh, fsdp_mesh))
    assert not model._fsdp_state._in_backward and not model._fsdp_state._accumulated


class _TwoOutputs(AbstractModuleBase):
    """Returns ``(a(x), b(x))``: its wrapper's ``backward_pre`` fires once per output."""

    def __init__(self, features: int) -> None:
        super().__init__()
        self.a = LinearLayer(features, features, has_bias=False)
        self.b = LinearLayer(features, features, has_bias=False)

    def forward(self, x):
        return self.a(x), self.b(x)


class _SumOfTwoOutputs(AbstractModuleBase):
    def __init__(self, features: int) -> None:
        super().__init__()
        self.pair = _TwoOutputs(features)
        self.head = LinearLayer(features, features, has_bias=False)

    def forward(self, x):
        first, second = self.pair(x)
        return self.head(first + second)


@pytest.mark.parametrize("micro_batches", [1, 2])
def test_a_module_with_two_outputs_matches_the_model_without_fsdp(fsdp_mesh, micro_batches):
    """Shards are set aside at the first output's ``backward_pre`` only, so the second leaves the gradient the first
    output's closures built alone. Every device gets the same batch, so the gradients equal the model's without FSDP."""
    features = 64
    gradients = {}
    for use_fsdp in (False, True):
        model = _seeded(_SumOfTwoOutputs(features), seed=60)
        model.train()
        if use_fsdp:
            ttml.fsdp.fully_shard(model.pair)
            ttml.fsdp.fully_shard(model)
        for micro_batch in range(micro_batches):
            _mean_backward(model, features, seed=61 + micro_batch)
        gradients[use_fsdp] = _gradients(model, fsdp_mesh)

    _assert_same_gradients(gradients[True], gradients[False])


# ---------------------------------------------------------------------------
# Gradient checkpointing (memory-efficient runner)
# ---------------------------------------------------------------------------


class _RunnerBlock(_TinyBlock):
    """``_TinyBlock`` taking ``(x, mask)``, as ``ttml.models.memory_efficient_runner`` calls a block, and counting its
    forwards."""

    def __init__(self, in_features: int, hidden: int, out_features: int) -> None:
        super().__init__(in_features, hidden, out_features)
        self.forwards = 0

    def forward(self, x, mask=None):
        self.forwards += 1
        return super().forward(x)


class _CheckpointedModel(AbstractModuleBase):
    """Blocks run through the memory-efficient runner while ``memory_efficient`` is set, as the transformer models run
    them under ``runner_type: memory_efficient``, and a head the root wrapper owns."""

    def __init__(self, features: int, num_blocks: int = 2) -> None:
        super().__init__()
        self.blocks = ModuleList([_RunnerBlock(features, 2 * features, features) for _ in range(num_blocks)])
        self.head = LinearLayer(features, features, has_bias=False)
        self.memory_efficient = True

    def forward(self, x):
        for block in self.blocks:
            x = ttml.models.memory_efficient_runner(block, x, None) if self.memory_efficient else block(x, None)
        return self.head(x)


def _checkpointed_model(features: int, *, memory_efficient: bool) -> _CheckpointedModel:
    model = _seeded(_CheckpointedModel(features), seed=40)
    model.memory_efficient = memory_efficient
    model.train()
    for block in model.blocks:
        ttml.fsdp.fully_shard(block)
    ttml.fsdp.fully_shard(model)
    return model


def test_memory_efficient_runner_gathers_each_weight_twice_per_micro_batch(fsdp_mesh, count_collectives):
    """Each block runs its forward twice per micro-batch, the second time as the recompute in the backward, which keeps
    the weights it gathered for the block's backward that follows. Every backward leaves the weights sharded for the
    optimizer and no shard set aside."""
    features = 64
    model = _checkpointed_model(features, memory_efficient=True)
    managed = _managed_count(model)
    native = ttml.autograd.PreferredPrecision.NATIVE
    shard_shapes = {name: tuple(tensor.get_value(native).shape) for name, tensor in model.named_parameters()}
    states = [module._fsdp_state for _, module in model.named_modules() if ttml.fsdp._is_fsdp_wrapped_module(module)]

    count_collectives()
    for micro_batch in range(2):
        forwards = sum(block.forwards for block in model.blocks)
        _mean_backward(model, features, seed=41 + micro_batch)

        assert sum(block.forwards for block in model.blocks) - forwards == 2 * len(model.blocks)
        assert count_collectives() == {"all_gather": 2 * managed, "reduce_scatter": managed}, micro_batch
        assert {
            name: tuple(tensor.get_value(native).shape) for name, tensor in model.named_parameters()
        } == shard_shapes
        assert not any(state._accumulated for state in states)
    assert not ttml.autograd.AutoContext.get_instance().is_backward_in_progress()


def test_memory_efficient_runner_matches_the_default_runner(fsdp_mesh):
    """The recompute runs the same ops on the same gathered weights: over two micro-batches, the same losses and
    accumulated gradients, bit for bit."""
    features = 64
    inputs = [
        np.random.default_rng(42 + i).standard_normal((2, 1, 32, features)).astype(np.float32) * 0.1 for i in (0, 1)
    ]
    losses, gradients = {}, {}
    for memory_efficient in (False, True):
        model = _checkpointed_model(features, memory_efficient=memory_efficient)
        losses[memory_efficient] = []
        for input_np in inputs:
            x = ttml.autograd.Tensor.from_numpy(
                input_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, _replicated_mapper()
            )
            loss = ttml.ops.unary.mean(model(x))
            losses[memory_efficient].append(_read_replicated_to_numpy(loss, fsdp_mesh))
            loss.backward(False)
            ttml.autograd.AutoContext.get_instance().reset_graph()
        gradients[memory_efficient] = _gradients(model, fsdp_mesh)

    for micro_batch, (actual, expected) in enumerate(zip(losses[True], losses[False])):
        np.testing.assert_array_equal(actual, expected, err_msg=f"loss of micro-batch {micro_batch}")
    _assert_same_gradients(gradients[True], gradients[False])


# ---------------------------------------------------------------------------
# fused_linear: linear layers gather their sharded weight inside the forward matmul
# ---------------------------------------------------------------------------


class _DirectWeightReader(AbstractModuleBase):
    """Reads a linear layer's weight itself instead of calling the layer, the way a fused MLP op does."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.fc = LinearLayer(in_features, out_features, has_bias=False)

    def forward(self, x):
        return ttml.ops.linear.linear(x, self.fc.weight.tensor, None)


class _LayerThenDirectWeightReader(AbstractModuleBase):
    """A layer called the normal way, then a direct read: the first weight's gradient depends on the weight the
    reader's backward sees."""

    def __init__(self) -> None:
        super().__init__()
        self.first = LinearLayer(64, 64, has_bias=False)
        self.reader = _DirectWeightReader(64, 128)

    def forward(self, x):
        return self.reader(self.first(x))


class TestFSDPFusedLinear:
    """``fully_shard(fused_linear=True)`` against the same model with the weights gathered before the forward.

    The fused forward runs another matmul kernel than ``ttnn.linear``, so outputs and gradients are compared
    by relative L2 instead of bit for bit.
    """

    TOLERANCE = 1e-2

    @pytest.fixture(autouse=True)
    def _setup(self, fsdp_mesh):
        self.mesh = fsdp_mesh
        ttml.autograd.AutoContext.get_instance().set_seed(0)
        np.random.seed(0)

    @staticmethod
    def _make_input(features: int, *, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.standard_normal((2, 1, 32, features)).astype(np.float32) * 0.1

    def _forward(self, model, input_np: np.ndarray):
        x = ttml.autograd.Tensor.from_numpy(input_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, _replicated_mapper())
        return model(x)

    def _forward_per_rank(self, model, input_np: np.ndarray):
        """Another slice of ``input_np`` along dim 0 on every device of the FSDP axis."""
        mapper = self.mesh.axis_mapper("fsdp", tdim=0)
        x = ttml.autograd.Tensor.from_numpy(input_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, mapper)
        return model(x)

    def test_off_by_default(self):
        block = _build_block_with_known_weights(64, 128, 64)
        ttml.fsdp.fully_shard(block)
        assert ttml.fsdp.fused_linear_parameters(block) == []

    def test_marks_the_linear_weights(self):
        block = _build_block_with_known_weights(64, 128, 64)
        ttml.fsdp.fully_shard(block, fused_linear=True)
        assert ttml.fsdp.fused_linear_parameters(block) == ["fc1.weight", "fc2.weight"]

    def test_marks_weights_sharded_along_their_input_features(self):
        # fc1.weight is [48, 64]: 24 rows per device are not whole tiles, so it is sharded along its columns and
        # gathered along those. fc2.weight is [64, 48]: 32 rows per device.
        block = _build_block_with_known_weights(64, 48, 64)
        ttml.fsdp.fully_shard(block, fused_linear=True)
        assert block.fc1.weight._fsdp_shard_dim == 3
        assert block.fc1.weight._fsdp_fused_dim == -1
        assert block.fc2.weight._fsdp_shard_dim == 2
        assert block.fc2.weight._fsdp_fused_dim == -2
        assert ttml.fsdp.fused_linear_parameters(block) == ["fc1.weight", "fc2.weight"]

    def test_skips_tied_weights(self):
        model = _TiedPair(64)
        ttml.fsdp.fully_shard(model, fused_linear=True)
        assert ttml.fsdp.fused_linear_parameters(model) == []

    def test_nested_wrappers_report_their_own_weights(self):
        model = _TinyModel(64, 128, 64, num_blocks=2)
        for block in model.blocks:
            ttml.fsdp.fully_shard(block, fused_linear=True)
        ttml.fsdp.fully_shard(model, fused_linear=True)
        assert ttml.fsdp.fused_linear_parameters(model) == [
            "blocks.0.fc1.weight",
            "blocks.0.fc2.weight",
            "blocks.1.fc1.weight",
            "blocks.1.fc2.weight",
            "head.weight",
        ]

    @pytest.mark.parametrize("hidden", [128, 48], ids=["output_features", "input_and_output_features"])
    def test_forward_matches_gathered_forward(self, hidden):
        input_np = self._make_input(64, seed=0)

        gathered_model = _build_block_with_known_weights(64, hidden, 64, seed=42)
        gathered_model.eval()
        ttml.fsdp.fully_shard(gathered_model)
        expected = _read_replicated_to_numpy(self._forward(gathered_model, input_np), self.mesh)
        ttml.autograd.AutoContext.get_instance().reset_graph()

        fused_model = _build_block_with_known_weights(64, hidden, 64, seed=42)
        fused_model.eval()
        ttml.fsdp.fully_shard(fused_model, fused_linear=True)
        actual = _read_replicated_to_numpy(self._forward(fused_model, input_np), self.mesh)
        ttml.autograd.AutoContext.get_instance().reset_graph()

        assert actual.shape == expected.shape
        assert relative_l2(actual, expected) < self.TOLERANCE

    def test_forward_leaves_the_fused_weights_sharded(self, monkeypatch):
        """Only the two biases are all-gathered; both weights go through ``sharded_weight_linear`` as shards."""
        hidden = 128
        axis_size = self.mesh.axis_size("fsdp")
        block = _build_block_with_known_weights(64, hidden, 64, seed=42)
        block.eval()
        ttml.fsdp.fully_shard(block, fused_linear=True)

        gathers = []
        real_all_gather = ttml.core.distributed.all_gather
        monkeypatch.setattr(
            ttml.core.distributed, "all_gather", lambda *args: gathers.append(args) or real_all_gather(*args)
        )
        fused_weight_rows = []
        real_sharded_weight_linear = ttml.ops.linear.sharded_weight_linear

        def counting_sharded_weight_linear(x, weight, bias, cluster_axis, dim):
            fused_weight_rows.append(weight.shape()[2])
            return real_sharded_weight_linear(x, weight, bias, cluster_axis, dim)

        monkeypatch.setattr(ttml.ops.linear, "sharded_weight_linear", counting_sharded_weight_linear)

        self._forward(block, self._make_input(64, seed=0))
        ttml.autograd.AutoContext.get_instance().reset_graph()

        assert len(gathers) == 2
        assert fused_weight_rows == [hidden // axis_size, 64 // axis_size]
        assert block.fc1.weight.peek_tensor().shape()[2] == hidden // axis_size

    def test_backward_matches_gathered_backward(self):
        input_np = self._make_input(64, seed=1)

        def grads(fused_linear: bool) -> Dict[str, np.ndarray]:
            model = _build_block_with_known_weights(64, 128, 64, seed=42)
            model.train()
            ttml.fsdp.fully_shard(model, fused_linear=fused_linear)
            ttml.ops.unary.mean(self._forward(model, input_np)).backward(False)
            out = {}
            for name, t in model.named_parameters():
                assert t.is_grad_initialized(), name
                out[name] = _read_fsdp_sharded_to_numpy(t.get_grad_tensor(), self.mesh, int(t._fsdp_shard_dim))
            ttml.autograd.AutoContext.get_instance().reset_graph()
            return out

        expected = grads(fused_linear=False)
        actual = grads(fused_linear=True)
        assert set(actual) == set(expected)
        for name in expected:
            assert actual[name].shape == expected[name].shape, name
            assert relative_l2(actual[name], expected[name]) < self.TOLERANCE, name

    @pytest.mark.parametrize("hidden", [128, 48], ids=["output_features", "input_and_output_features"])
    def test_backward_averages_the_gradients_of_the_fsdp_ranks(self, hidden):
        """Every FSDP rank gets another batch, so each gradient shard has to be the slice of the mean of the ranks'
        gradients. With the same batch on every rank, a backward that kept each rank's own slice would pass too."""
        axis_size = self.mesh.axis_size("fsdp")
        rng = np.random.default_rng(1)
        input_np = rng.standard_normal((2 * axis_size, 1, 32, 64)).astype(np.float32) * 0.1
        # Another mean on every rank: the ranks' weight gradients then differ by far more than the tolerance.
        input_np += np.linspace(0.25, 0.75, axis_size, dtype=np.float32).repeat(2).reshape(-1, 1, 1, 1)

        # The reference is the same block without FSDP: every device computes the whole gradient of its own batch.
        reference = _build_block_with_known_weights(64, hidden, 64, seed=42)
        reference.train()
        ttml.ops.unary.mean(self._forward_per_rank(reference, input_np)).backward(False)
        expected = {}
        for name, t in reference.named_parameters():
            expected[name], first_rank_off_the_mean = _read_mean_over_devices(t.get_grad_tensor(), self.mesh)
            if name.endswith("weight"):
                assert first_rank_off_the_mean > 10 * self.TOLERANCE, name
        ttml.autograd.AutoContext.get_instance().reset_graph()

        model = _build_block_with_known_weights(64, hidden, 64, seed=42)
        model.train()
        ttml.fsdp.fully_shard(model, fused_linear=True)
        assert ttml.fsdp.fused_linear_parameters(model) == ["fc1.weight", "fc2.weight"]
        ttml.ops.unary.mean(self._forward_per_rank(model, input_np)).backward(False)
        actual = {
            name: _read_fsdp_sharded_to_numpy(t.get_grad_tensor(), self.mesh, int(t._fsdp_shard_dim))
            for name, t in model.named_parameters()
        }
        ttml.autograd.AutoContext.get_instance().reset_graph()

        assert set(actual) == set(expected)
        for name in expected:
            assert actual[name].shape == expected[name].shape, name
            assert relative_l2(actual[name], expected[name]) < self.TOLERANCE, name

    def test_backward_leaves_the_fused_weights_sharded(self, monkeypatch):
        """The backward all-gathers the two biases again and neither weight."""
        model = _build_block_with_known_weights(64, 128, 64, seed=42)
        model.train()
        ttml.fsdp.fully_shard(model, fused_linear=True)
        loss = ttml.ops.unary.mean(self._forward(model, self._make_input(64, seed=1)))

        gathered_rows = []
        real_all_gather = ttml.core.distributed.all_gather

        def counting_all_gather(tensor, *args):
            gathered_rows.append(tensor.shape[2])
            return real_all_gather(tensor, *args)

        monkeypatch.setattr(ttml.core.distributed, "all_gather", counting_all_gather)
        loss.backward(False)
        ttml.autograd.AutoContext.get_instance().reset_graph()

        assert gathered_rows == [1, 1]

    def test_two_backwards_accumulate_like_the_gathered_ones(self):
        inputs = [self._make_input(64, seed=1), self._make_input(64, seed=2)]

        def grads(fused_linear: bool) -> Dict[str, np.ndarray]:
            model = _build_block_with_known_weights(64, 128, 64, seed=42)
            model.train()
            ttml.fsdp.fully_shard(model, fused_linear=fused_linear)
            for input_np in inputs:
                ttml.ops.unary.mean(self._forward(model, input_np)).backward(False)
                ttml.autograd.AutoContext.get_instance().reset_graph()
            out = {}
            for name, t in model.named_parameters():
                assert t.is_grad_initialized(), name
                out[name] = _read_fsdp_sharded_to_numpy(t.get_grad_tensor(), self.mesh, int(t._fsdp_shard_dim))
            return out

        expected = grads(fused_linear=False)
        actual = grads(fused_linear=True)
        assert set(actual) == set(expected)
        for name in expected:
            assert actual[name].shape == expected[name].shape, name
            assert relative_l2(actual[name], expected[name]) < self.TOLERANCE, name

    def test_weights_are_shards_again_after_backward(self):
        axis_size = self.mesh.axis_size("fsdp")
        model = _build_block_with_known_weights(64, 128, 64, seed=42)
        model.train()
        ttml.fsdp.fully_shard(model, fused_linear=True)
        ttml.ops.unary.mean(self._forward(model, self._make_input(64, seed=1))).backward(False)
        ttml.autograd.AutoContext.get_instance().reset_graph()
        assert model.fc1.weight.peek_tensor().shape()[2] == 128 // axis_size
        assert model.fc2.weight.peek_tensor().shape()[2] == 64 // axis_size

    def test_a_fused_weight_marked_partial_stays_sharded_through_materialization(self):
        """``mark_partial`` labels the materialized tensor without reading it through ``Parameter.tensor``, which
        would gather a fused weight."""
        with ttml.lazy_init():
            layer = LinearLayer(64, 128, has_bias=False)
        ttml.parallel.mark_partial(layer, "dp")
        ttml.fsdp.fully_shard(layer, fused_linear=True)
        assert ttml.fsdp.fused_linear_parameters(layer) == ["weight"]
        ttml.materialize_module(layer)

        weight = layer.weight.peek_tensor()
        assert ttml.parallel.partial_axes(weight) == frozenset({"dp"})
        assert weight.shape()[2] == 128 // self.mesh.axis_size("fsdp")

    def test_a_direct_read_of_a_fused_weight_gets_the_whole_weight(self):
        """A module that reads ``layer.weight.tensor`` itself must not see the shard."""
        input_np = self._make_input(64, seed=0)
        rng = np.random.default_rng(7)
        weight_np = rng.standard_normal((1, 1, 128, 64)).astype(np.float32) * 0.1

        reference = _DirectWeightReader(64, 128)
        _set_param_replicated(reference.fc.weight.tensor, weight_np)
        reference.eval()
        expected = _read_replicated_to_numpy(self._forward(reference, input_np), self.mesh)
        ttml.autograd.AutoContext.get_instance().reset_graph()

        model = _DirectWeightReader(64, 128)
        _set_param_replicated(model.fc.weight.tensor, weight_np)
        model.eval()
        ttml.fsdp.fully_shard(model, fused_linear=True)
        assert ttml.fsdp.fused_linear_parameters(model) == ["fc.weight"]
        actual = _read_replicated_to_numpy(self._forward(model, input_np), self.mesh)
        ttml.autograd.AutoContext.get_instance().reset_graph()

        np.testing.assert_array_equal(actual, expected)
        # The forward's reshard put the shard back.
        assert model.fc.weight.peek_tensor().shape()[2] == 128 // self.mesh.axis_size("fsdp")

    def test_backward_through_a_direct_read_runs_on_the_whole_weight(self):
        input_np = self._make_input(64, seed=1)
        rng = np.random.default_rng(7)
        first_np = rng.standard_normal((1, 1, 64, 64)).astype(np.float32) * 0.1
        read_np = rng.standard_normal((1, 1, 128, 64)).astype(np.float32) * 0.1

        def grads(fused_linear: bool) -> Dict[str, np.ndarray]:
            model = _LayerThenDirectWeightReader()
            _set_param_replicated(model.first.weight.tensor, first_np)
            _set_param_replicated(model.reader.fc.weight.tensor, read_np)
            model.train()
            ttml.fsdp.fully_shard(model, fused_linear=fused_linear)
            ttml.ops.unary.mean(self._forward(model, input_np)).backward(False)
            out = {}
            for name, t in model.named_parameters():
                out[name] = _read_fsdp_sharded_to_numpy(t.get_grad_tensor(), self.mesh, int(t._fsdp_shard_dim))
            ttml.autograd.AutoContext.get_instance().reset_graph()
            assert model.reader.fc.weight.peek_tensor().shape()[2] == 128 // self.mesh.axis_size("fsdp")
            return out

        expected = grads(fused_linear=False)
        actual = grads(fused_linear=True)
        assert set(actual) == set(expected) and len(expected) == 2
        for name in expected:
            assert relative_l2(actual[name], expected[name]) < self.TOLERANCE, name

    def test_repeated_calls_with_a_direct_read_run_both_backwards_on_the_whole_weight(self):
        input_np = self._make_input(64, seed=1)
        rng = np.random.default_rng(7)
        weight_np = rng.standard_normal((1, 1, 64, 64)).astype(np.float32) * 0.1

        def grads(fused_linear: bool) -> Dict[str, np.ndarray]:
            model = _DirectWeightReader(64, 64)
            _set_param_replicated(model.fc.weight.tensor, weight_np)
            model.train()
            ttml.fsdp.fully_shard(model, fused_linear=fused_linear)
            ttml.ops.unary.mean(model(self._forward(model, input_np))).backward(False)
            out = {}
            for name, t in model.named_parameters():
                out[name] = _read_fsdp_sharded_to_numpy(t.get_grad_tensor(), self.mesh, int(t._fsdp_shard_dim))
            ttml.autograd.AutoContext.get_instance().reset_graph()
            assert model.fc.weight.peek_tensor().shape()[2] == 64 // self.mesh.axis_size("fsdp")
            return out

        expected = grads(fused_linear=False)
        actual = grads(fused_linear=True)
        assert set(actual) == set(expected)
        for name in expected:
            assert relative_l2(actual[name], expected[name]) < self.TOLERANCE, name

    def test_direct_read_of_a_nested_wrappers_fused_weight_is_rejected_before_gathering(self, expect_error):
        input_np = self._make_input(64, seed=1)
        model = _DirectWeightReader(64, 128)
        model.train()
        ttml.fsdp.fully_shard(model.fc, fused_linear=True)
        ttml.fsdp.fully_shard(model, fused_linear=True)

        with expect_error(RuntimeError, "outside its owning"):
            self._forward(model, input_np)
        ttml.autograd.AutoContext.get_instance().reset_graph()
        assert model.fc.weight.peek_tensor().shape()[2] == 128 // self.mesh.axis_size("fsdp")

    def test_fp32_gradient_reduction_reaches_the_fused_weights(self):
        input_np = self._make_input(64, seed=1)

        def grads(fused_linear: bool) -> Dict[str, np.ndarray]:
            model = _build_block_with_known_weights(64, 128, 64, seed=42)
            model.train()
            ttml.fsdp.fully_shard(model, fused_linear=fused_linear, reduce_dtype=ttnn.DataType.FLOAT32)
            ttml.ops.unary.mean(self._forward(model, input_np)).backward(False)
            out = {}
            for name, t in model.named_parameters():
                assert t.get_grad().dtype == ttnn.DataType.FLOAT32, name
                out[name] = _read_fsdp_sharded_to_numpy(t.get_grad_tensor(), self.mesh, int(t._fsdp_shard_dim))
            ttml.autograd.AutoContext.get_instance().reset_graph()
            return out

        expected = grads(fused_linear=False)
        actual = grads(fused_linear=True)
        assert set(actual) == set(expected)
        for name in expected:
            assert relative_l2(actual[name], expected[name]) < self.TOLERANCE, name


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
