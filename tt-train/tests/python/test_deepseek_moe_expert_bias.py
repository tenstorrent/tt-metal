# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek's auxiliary-loss-free expert bias under data parallelism.

``update_expert_biases`` moves each expert's routing bias by the sign of (mean count - its count), from the token
counts the layer accumulated since the last update. Under data parallelism each device routes only its slice of the
batch, so the update must use the counts of the whole batch: then every device makes the same move and the devices
keep one bias.

On the ``[2, 2]`` mesh with axes ``("dp", "fsdp")`` that ``train.py`` builds for HSDP, a ``SparseMoEEP`` at EP size 1
(no expert axis: every device holds every expert) runs forward on a batch sharded over all four devices, so the
devices count different tokens along both axes. After the update the bias is the one computed from the counts of the
whole batch on every device, and both buffers are still labelled replicated. The counts are integers, but their average
over the devices is not, and near the mean its fraction decides the sign of the update: the counts are kept in FP32.
Each device routes ``SEQ`` tokens, enough for counts above 256, past the integers BF16 holds exactly, so counts that
dropped to BF16 anywhere (the sum of a forward, the add or the reset) show.
"""

from __future__ import annotations

import numpy as np
import pytest

import ttnn
import ttml
from tp_block import assert_identical_across_devices, device_slices
from ttml.models.deepseek.moe import update_expert_biases
from ttml.models.deepseek.moe_sparse_ep import SparseMoEEP

pytestmark = [pytest.mark.requires_device, pytest.mark.timeout(1800)]

SEED = 2026
DIM = 64
SEQ = 1024  # tokens per device: counts above 256, which BF16 cannot hold exactly
N_EXPERTS = 8
NATIVE = ttml.autograd.PreferredPrecision.NATIVE  # the counts' own FP32, not the default BF16 copy


class _Cfg:
    """The MoE config fields ``SparseMoEEP`` reads."""

    dim = DIM
    moe_inter_dim = 64
    n_routed_experts = N_EXPERTS
    n_activated_experts = 2
    n_shared_experts = 0
    n_expert_groups = 1
    n_limited_groups = 1
    score_func = "sigmoid"
    route_scale = 1.0
    moe_type = "sparse_ep"
    moe_axis_name = None


def _sharded_placements(value) -> list:
    """The shard placements of a tensor's topology label (none for a replicated tensor)."""
    return [p for p in value.tensor_topology().placements() if isinstance(p, ttnn.PlacementShard)]


def _batch(mesh) -> ttml.autograd.Tensor:
    """``SEQ`` random tokens per device, the batch sharded over every device."""
    ctx = ttml.autograd.AutoContext.get_instance()
    tokens = np.random.default_rng(SEED).standard_normal((mesh.num_devices(), 1, SEQ, DIM), dtype=np.float32)
    batch_mapper = ttml.core.distributed.shard_tensor_to_mesh_mapper(ctx.get_device(), 0, None)
    return ttml.autograd.Tensor.from_numpy(tokens, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, batch_mapper)


def _store(buffer, local: np.ndarray) -> None:
    """Set each device's copy of ``buffer`` to its row of ``local``, keeping the buffer's dtype and replicated label."""
    ctx = ttml.autograd.AutoContext.get_instance()
    stored = buffer.tensor.get_value(NATIVE)
    mapper = ttml.core.distributed.shard_tensor_to_mesh_mapper(ctx.get_device(), 0, None)
    value = ttml.autograd.Tensor.from_numpy(local, ttnn.Layout.TILE, stored.dtype, mapper).get_value(NATIVE)
    value.update_tensor_topology(stored.tensor_topology())
    buffer.tensor.set_value(value)


def test_expert_bias_update_uses_the_counts_of_the_whole_batch(hsdp_mesh):
    ctx = ttml.autograd.AutoContext.get_instance()
    ttml.manual_seed(SEED)  # the C++ generator and ttml.init's, which draws the gate and expert weights
    layer = SparseMoEEP(_Cfg())
    layer(_batch(hsdp_mesh))
    ctx.reset_graph()
    stored = layer._token_counts.tensor.get_value(NATIVE)
    assert stored.dtype == ttnn.DataType.FLOAT32, f"token counts are {stored.dtype} after the forward"
    counts = [copy.reshape(-1) for copy in device_slices(stored)]
    assert max(c.max() for c in counts) > 256, "precondition: counts past the integers BF16 holds exactly"
    for device, c in enumerate(counts):
        assert c.sum() == _Cfg.n_activated_experts * SEQ, f"device {device} counted {c.sum()} expert selections"
    # Precondition: devices 0 and 1 are neighbours along "fsdp", devices 0 and 2 along "dp".
    for other, axis in ((1, "fsdp"), (2, "dp")):
        assert not np.array_equal(counts[0], counts[other]), f"precondition: the {axis} neighbours routed alike"
    # The logging read sums the devices' counts: each routed its own slice here, so the sum is the whole batch's.
    whole_counts = np.sum(counts, axis=0)
    expected_probs = whole_counts * _Cfg.n_activated_experts / whole_counts.sum()
    np.testing.assert_allclose(layer.read_activation_probabilities(), expected_probs, rtol=1e-6)

    coeff = 0.001
    update_expert_biases([layer], coeff)

    bias = assert_identical_across_devices(layer._expert_bias.tensor.get_value(), "the expert bias").reshape(-1)
    # The update from the counts of the whole batch. The counts and their average (quarters here) are exact in FP32,
    # and so are the comparisons with the mean; bf16 holds the step of 0.001 to about 5e-7.
    whole = np.mean(counts, axis=0)
    expected = coeff * np.sign(whole.mean() - whole)
    expected -= expected.mean()
    np.testing.assert_allclose(bias, expected, atol=1e-5)
    reset = layer._token_counts.tensor.get_value(NATIVE)
    assert reset.dtype == ttnn.DataType.FLOAT32, f"token counts are {reset.dtype} after the update"
    assert not any(c.any() for c in device_slices(reset)), "token counts not reset"
    # Both buffers keep their replicated label, not the batch-sharded one of the activations the counts came from:
    # whatever reads one copy as the value (a checkpoint, a gather) reads the bias every device holds.
    for name in ("_expert_bias", "_token_counts"):
        shards = _sharded_placements(getattr(layer, name).tensor.get_value(NATIVE))
        assert not shards, f"{name} is labelled sharded: {shards}"


def test_the_update_compares_averages_bf16_cannot_hold(hsdp_mesh):
    """Each device's counts are integers, but their average is not, and near the mean its fraction decides the sign:
    against a mean of 300, averages of 300.5 and 299.5 must move the bias down and up, while BF16, two apart there,
    rounds both to the mean. Each device's counts are set directly, to even numbers BF16 holds exactly."""
    ttml.manual_seed(SEED)  # the C++ generator and ttml.init's, which draws the gate and expert weights
    layer = SparseMoEEP(_Cfg())
    local = np.full((hsdp_mesh.num_devices(), 1, 1, N_EXPERTS), 300.0, dtype=np.float32)
    local[0, 0, 0] = [302, 298, 300, 302, 298, 300, 302, 298]
    _store(layer._token_counts, local)

    coeff = 0.001
    update_expert_biases([layer], coeff)

    bias = assert_identical_across_devices(layer._expert_bias.tensor.get_value(), "the expert bias").reshape(-1)
    whole = local.mean(axis=0).reshape(-1)  # 300.5, 299.5 and 300 around a mean of 300
    expected = coeff * np.sign(whole.mean() - whole)
    expected -= expected.mean()
    assert np.count_nonzero(expected) == 6, "precondition: six experts off the mean"
    np.testing.assert_allclose(bias, expected, atol=1e-5)


def test_the_layers_share_one_synchronization_of_their_counts(hsdp_mesh, monkeypatch):
    """A model's MoE layers update their biases together: their counts are averaged over the mesh in one
    synchronization rather than one per layer, and each layer moves as it would alone."""
    ctx = ttml.autograd.AutoContext.get_instance()
    ttml.manual_seed(SEED)  # the C++ generator and ttml.init's, which draws the gate and expert weights
    layers = [SparseMoEEP(_Cfg()) for _ in range(2)]
    x = _batch(hsdp_mesh)
    for layer in layers:
        layer(x)
    ctx.reset_graph()
    counts = [
        [copy.reshape(-1) for copy in device_slices(layer._token_counts.tensor.get_value(NATIVE))] for layer in layers
    ]
    assert not np.array_equal(counts[0][0], counts[1][0]), "precondition: the layers routed differently"

    syncs = []
    synchronize = ttml.core.distributed.synchronize_tensor

    def counted(*args, **kwargs):
        syncs.append(args[0].shape)
        return synchronize(*args, **kwargs)

    monkeypatch.setattr(ttml.core.distributed, "synchronize_tensor", counted)
    coeff = 0.001
    update_expert_biases(layers, coeff)
    assert len(syncs) == 1, f"one synchronization for both layers, not {syncs}"

    for i, layer in enumerate(layers):
        bias = assert_identical_across_devices(layer._expert_bias.tensor.get_value(), f"layer {i}'s expert bias")
        whole = np.mean(counts[i], axis=0)
        expected = coeff * np.sign(whole.mean() - whole)
        expected -= expected.mean()
        np.testing.assert_allclose(bias.reshape(-1), expected, atol=1e-5)


def test_the_bias_keeps_moving_where_bf16_rounds_the_step_away(hsdp_mesh):
    """An update moves a bias by about 0.001, while BF16's spacing is 0.0039 from 0.5 up: a BF16 bias stops moving
    there, and an expert whose balance needs a larger bias stays unbalanced. Biases start at +-0.6 and take ten updates
    away from zero; each one moves by the full step."""
    ttml.manual_seed(SEED)  # the C++ generator and ttml.init's, which draws the gate and expert weights
    layer = SparseMoEEP(_Cfg())
    devices = hsdp_mesh.num_devices()
    counts = np.tile(300.0 + 2.0 * np.arange(N_EXPERTS, dtype=np.float32), (devices, 1, 1, 1))  # 0-3 below the mean
    start = np.array([0.6] * 4 + [-0.6] * 4, dtype=np.float32)  # every expert moves away from zero
    _store(layer._expert_bias, np.tile(start, (devices, 1, 1, 1)))
    coeff, steps = 0.001, 10
    for _ in range(steps):
        _store(layer._token_counts, counts)  # each update resets them
        update_expert_biases([layer], coeff)

    stored = layer._expert_bias.tensor.get_value(NATIVE)
    bias = assert_identical_across_devices(stored, "the expert bias").reshape(-1)
    step = coeff * np.sign(counts[0].mean() - counts[0].reshape(-1))
    step -= step.mean()
    np.testing.assert_allclose(bias, start + steps * step, atol=1e-5)
    assert stored.dtype == ttnn.DataType.FLOAT32, f"the expert bias is {stored.dtype}"


def test_an_eval_forward_leaves_the_token_counts_alone(hsdp_mesh):
    """The counts drive the next bias update, so a forward in eval mode (generation, a validation pass) adds none, and
    the same forward in training mode counts every token."""
    ctx = ttml.autograd.AutoContext.get_instance()
    ttml.manual_seed(SEED)  # the C++ generator and ttml.init's, which draws the gate and expert weights
    layer = SparseMoEEP(_Cfg())
    x = _batch(hsdp_mesh)
    layer.eval()
    layer(x)
    ctx.reset_graph()
    counted = device_slices(layer._token_counts.tensor.get_value(NATIVE))
    assert not any(c.any() for c in counted), "a forward in eval mode counted tokens"
    layer.train()
    layer(x)
    ctx.reset_graph()
    for device, c in enumerate(device_slices(layer._token_counts.tensor.get_value(NATIVE))):
        assert c.sum() == _Cfg.n_activated_experts * SEQ, f"device {device} counted {c.sum()} expert selections"
