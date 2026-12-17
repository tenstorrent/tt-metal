# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Tensor-parallel LoRA gradients on a ``[1, 2]`` mesh.

``LoraColumnParallelLinear`` keeps ``lora_A`` replicated and ``lora_B`` sharded on its output rows. The grad that
reaches ``lora_A`` on device ``d`` only carries the output columns of ``d``'s ``lora_B`` shard, so without a sum
across TP each copy is updated with a different partial grad and the copies drift apart after the first step.
``LoraRowParallelLinear`` shards ``lora_A`` and keeps ``lora_B`` replicated; its ``all_reduce`` on ``h`` makes
``lora_B``'s grad identical on every device without a sum. These tests compare every grad against a numpy reference
and check that the column-parallel ``lora_A`` copies stay identical over optimizer steps.
"""

from __future__ import annotations

import numpy as np
import pytest

import ttml
import ttnn
from ttml.modules import AbstractModuleBase, ColumnParallelLinear, LoraBlocks, LoraConfig, LoraModel, RowParallelLinear
from ttml.modules.lora import LoraColumnParallelLinear, LoraRowParallelLinear
from tp_block import assert_identical_across_devices, device_slices, make_adamw, train_step

pytestmark = pytest.mark.requires_device


@pytest.fixture(autouse=True)
def _reset_graph():
    yield
    ttml.autograd.AutoContext.get_instance().reset_graph()


DIM = 64  # 32 rows / cols per device after the 2-way split
SEQ = 32
RANK = 32
NATIVE = ttml.autograd.PreferredPrecision.NATIVE


def _assert_close(got: np.ndarray, ref: np.ndarray, what: str) -> None:
    np.testing.assert_allclose(got, ref, rtol=5e-2, atol=2e-2 * np.abs(ref).max(), err_msg=what)


def _tensor(array: np.ndarray, shard_dim: int | None = None) -> ttml.autograd.Tensor:
    """``array`` on the mesh, sharded on ``shard_dim`` across tp, or replicated."""
    if shard_dim is None:
        return ttml.autograd.Tensor.from_numpy(array, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
    mapper = ttml.mesh().axis_mapper("tp", tdim=shard_dim)
    return ttml.autograd.Tensor.from_numpy(array, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, mapper)


def _lora_config() -> LoraConfig:
    """``alpha = 2 * rank`` so the scaling is 2: a missing scaling, or one applied twice, fails the reference."""
    return LoraConfig(rank=RANK, alpha=2.0 * RANK)


def _set_nonzero_lora_B(layer, shard_dim: int | None) -> None:
    """Replace ``lora_B``'s zero init, which would make ``lora_A``'s grad zero."""
    B = np.random.default_rng(0).uniform(-0.5, 0.5, (1, 1, DIM, RANK)).astype(np.float32)
    layer.lora_B.tensor.set_value(_tensor(B, shard_dim).get_value())


def _column_layer(gather_output: bool) -> LoraColumnParallelLinear:
    base = ColumnParallelLinear(DIM, DIM, has_bias=False, gather_output=gather_output)
    layer = LoraColumnParallelLinear(base, _lora_config())
    _set_nonzero_lora_B(layer, shard_dim=2)
    return layer


def _gathered(value: ttnn.Tensor, dim: int) -> np.ndarray:
    """The per-device slices concatenated on ``dim`` on the host, as a 2D array."""
    return np.concatenate(device_slices(value), axis=dim)[0, 0]


def _replicated(value: ttnn.Tensor, what: str) -> np.ndarray:
    return assert_identical_across_devices(value, what)[0, 0]


def _weighted_mean(out: ttml.autograd.Tensor, shard_dim: int | None) -> tuple[ttml.autograd.Tensor, np.ndarray]:
    """``mean(out * G)`` for a fixed random ``G`` laid out like ``out``, and ``G`` as a 2D array of the full output.

    The weighting makes the upstream grad differ per output column, so the reference depends on which device holds
    which rows of ``lora_B`` / ``W`` and on the gather order."""
    G = _tensor(np.random.default_rng(3).standard_normal((1, 1, SEQ, DIM)).astype(np.float32), shard_dim)
    G_full = _replicated(G.get_value(NATIVE), "G") if shard_dim is None else _gathered(G.get_value(NATIVE), 3)
    return ttml.ops.unary.mean(out * G), G_full


def _reference_grads(x, W, A, B, dY, scaling: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(dA, dB, dx) of ``x @ W^T + scaling * (x @ A^T) @ B^T`` for upstream grad ``dY``, all full 2D arrays."""
    h = x @ A.T
    dh = scaling * dY @ B
    return dh.T @ x, scaling * dY.T @ h, dY @ W + dh @ A


@pytest.mark.parametrize("gather_output", [True, False], ids=["gathered", "sharded_output"])
def test_column_parallel_grads_match_reference(tp_mesh, gather_output):
    layer = _column_layer(gather_output)
    x = _tensor(np.random.default_rng(1).standard_normal((1, 1, SEQ, DIM)).astype(np.float32))
    x.set_requires_grad(True)

    loss, G = _weighted_mean(layer(x), shard_dim=None if gather_output else 3)
    loss.backward(False)
    ttml.sync_gradients(layer.parameters())

    # Reference in float32 from the bf16 values actually on device. A gathered output is replicated, so its mean
    # spans every column; a sharded output's mean only spans the local columns, and backward starts from 1 on each
    # device, so the loss being differentiated is the sum of the per-device means.
    x_ref = _replicated(x.get_value(NATIVE), "input")
    W = _gathered(layer.weight.tensor.get_value(NATIVE), 2)
    A = _replicated(layer.lora_A.tensor.get_value(NATIVE), "lora_A")
    B = _gathered(layer.lora_B.tensor.get_value(NATIVE), 2)
    out_per_mean = DIM if gather_output else DIM // tp_mesh.axis_size("tp")
    ref_dA, ref_dB, ref_dx = _reference_grads(x_ref, W, A, B, G / (SEQ * out_per_mean), layer.scaling)

    _assert_close(_replicated(layer.lora_A.tensor.get_grad(), "lora_A grad"), ref_dA, "lora_A grad")
    _assert_close(_gathered(layer.lora_B.tensor.get_grad(), 2), ref_dB, "lora_B grad")
    _assert_close(_replicated(x.get_grad(), "input grad"), ref_dx, "input grad")

    ttml.autograd.AutoContext.get_instance().reset_graph()


def test_row_parallel_grads_match_reference(tp_mesh):
    base = RowParallelLinear(DIM, DIM, has_bias=False)
    layer = LoraRowParallelLinear(base, _lora_config())
    _set_nonzero_lora_B(layer, shard_dim=None)
    x = _tensor(np.random.default_rng(1).standard_normal((1, 1, SEQ, DIM)).astype(np.float32), shard_dim=3)
    x.set_requires_grad(True)

    # The output is all-reduced, so it is replicated and its mean spans every column.
    loss, G = _weighted_mean(layer(x), shard_dim=None)
    loss.backward(False)

    x_ref = _gathered(x.get_value(NATIVE), 3)
    W = _gathered(layer.weight.tensor.get_value(NATIVE), 3)
    A = _gathered(layer.lora_A.tensor.get_value(NATIVE), 3)
    B = _replicated(layer.lora_B.tensor.get_value(NATIVE), "lora_B")
    ref_dA, ref_dB, ref_dx = _reference_grads(x_ref, W, A, B, G / (SEQ * DIM), layer.scaling)

    _assert_close(_gathered(layer.lora_A.tensor.get_grad(), 3), ref_dA, "lora_A grad")
    _assert_close(_replicated(layer.lora_B.tensor.get_grad(), "lora_B grad"), ref_dB, "lora_B grad")
    _assert_close(_gathered(x.get_grad(), 3), ref_dx, "input grad")

    ttml.autograd.AutoContext.get_instance().reset_graph()


def test_column_parallel_lora_A_stays_replicated_over_steps(tp_mesh):
    layer = _column_layer(gather_output=False)
    opt = make_adamw(layer.parameters())
    A_init = _replicated(layer.lora_A.tensor.get_value(NATIVE), "lora_A before training")

    for step in range(3):
        train_step(layer, opt, DIM)
        A = _replicated(layer.lora_A.tensor.get_value(NATIVE), f"lora_A after step {step + 1}")

    assert not np.array_equal(A, A_init), "lora_A should have been updated"


# A fused [q; k; v] layer of DIM rows. Each device holds its share of every segment, in order: [q_d; k_d; v_d].
SEGMENTS = (32, 16, 16)
ADAPTED = (True, False, True)  # an adapter for q and one for v, as PEFT has them; none for k


def _device_mask(tp: int, adapted: tuple[bool, ...] = ADAPTED, rank: int = RANK) -> np.ndarray:
    """The block-diagonal mask of an adapter per projection, in device row order (each device's rows are its share
    of each segment), built here row by row rather than with the layer's code."""
    slots = sum(adapted)
    rows = []
    for _ in range(tp):
        slot = 0
        for size, is_adapted in zip(SEGMENTS, adapted):
            row = np.zeros(slots * rank, np.float32)
            if is_adapted:
                row[slot * rank : (slot + 1) * rank] = 1.0
                slot += 1
            rows.extend([row] * (size // tp))
    return np.stack(rows)


@pytest.mark.parametrize("gather_output", [True, False], ids=["gathered", "sharded_output"])
@pytest.mark.parametrize(
    ("rank", "adapted"),
    [
        (RANK, ADAPTED),
        (8, ADAPTED),
        (8, (True, False, False)),
    ],
    ids=["r32_two_slots", "r8_two_slots", "r8_single_slot"],
)
def test_column_parallel_adapters_per_projection_match_reference(tp_mesh, gather_output, rank, adapted):
    """``LoraBlocks`` on a fused column-parallel layer: every device lays its rows of ``lora_B`` out block-diagonally,
    so the grads equal those of ``x @ W^T + s * (x @ A^T) @ B_bd^T`` with ``A = [A_q; A_v]`` and ``B_bd`` keeping
    each row's own adapter only, and unadapted rows get no grad."""
    base = ColumnParallelLinear(DIM, DIM, has_bias=False, gather_output=gather_output, fused_segments=SEGMENTS)
    layer = LoraColumnParallelLinear(base, LoraConfig(rank=rank, alpha=2.0 * rank), LoraBlocks(SEGMENTS, adapted))
    B_init = np.random.default_rng(0).uniform(-0.5, 0.5, (1, 1, DIM, rank)).astype(np.float32)
    layer.lora_B.tensor.set_value(_tensor(B_init, shard_dim=2).get_value())
    x = _tensor(np.random.default_rng(1).standard_normal((1, 1, SEQ, DIM)).astype(np.float32))
    x.set_requires_grad(True)

    loss, G = _weighted_mean(layer(x), shard_dim=None if gather_output else 3)
    loss.backward(False)
    ttml.sync_gradients(layer.parameters())

    tp = tp_mesh.axis_size("tp")
    slots = sum(adapted)
    mask = _device_mask(tp, adapted, rank)
    x_ref = _replicated(x.get_value(NATIVE), "input")
    W = _gathered(layer.weight.tensor.get_value(NATIVE), 2)
    A = _replicated(layer.lora_A.tensor.get_value(NATIVE), "lora_A")
    B = _gathered(layer.lora_B.tensor.get_value(NATIVE), 2)
    assert A.shape == (slots * rank, DIM), "premise: lora_A stacks one A per adapted projection"
    B_bd = np.tile(B, (1, slots)) * mask
    out_per_mean = DIM if gather_output else DIM // tp
    ref_dA, ref_dB_bd, ref_dx = _reference_grads(x_ref, W, A, B_bd, G / (SEQ * out_per_mean), layer.scaling)
    ref_dB = (ref_dB_bd * mask).reshape(DIM, slots, rank).sum(axis=1)

    dB = _gathered(layer.lora_B.tensor.get_grad(), 2)
    _assert_close(_replicated(layer.lora_A.tensor.get_grad(), "lora_A grad"), ref_dA, "lora_A grad")
    _assert_close(dB, ref_dB, "lora_B grad")
    _assert_close(_replicated(x.get_grad(), "input grad"), ref_dx, "input grad")
    assert not dB[~mask.any(axis=1)].any(), "unadapted rows get no grad"


def test_column_parallel_adapters_per_projection_need_the_declared_segments(tp_mesh, expect_error):
    """Without matching ``fused_segments`` (or divisible blocks, or on a row-parallel layer) ``LoraBlocks`` refuses."""
    base = ColumnParallelLinear(DIM, DIM, has_bias=False)
    with expect_error(ValueError, "fused_segments"):
        LoraColumnParallelLinear(base, _lora_config(), LoraBlocks(SEGMENTS, ADAPTED))

    # Mismatched explicit fused_segments at tp=2 and at tp=1 (axis_name="dp" has size 1 on the [1, 2] mesh).
    wrong_order = ColumnParallelLinear(DIM, DIM, has_bias=False, fused_segments=(16, 32, 16))
    with expect_error(ValueError, "fused_segments"):
        LoraColumnParallelLinear(wrong_order, _lora_config(), LoraBlocks(SEGMENTS, ADAPTED))
    dp_base = ColumnParallelLinear(DIM, DIM, has_bias=False, axis_name="dp", fused_segments=(16, 32, 16))
    with expect_error(ValueError, "fused_segments"):
        LoraColumnParallelLinear(dp_base, _lora_config(), LoraBlocks(SEGMENTS, ADAPTED))

    # Indivisible block rows at tp=2 and wrong total rows.
    odd_segments = (33, 15, 16)
    odd_base = ColumnParallelLinear(DIM, DIM, has_bias=False)
    odd_base.weight.checkpoint_layout = {"fused": (2, odd_segments)}
    with expect_error(ValueError, "split evenly"):
        LoraColumnParallelLinear(odd_base, _lora_config(), LoraBlocks(odd_segments, ADAPTED))
    with expect_error(ValueError, f"layer of {DIM}"):
        LoraColumnParallelLinear(base, _lora_config(), LoraBlocks((32, 16), (True, False)))

    # target_blocks is rejected on RowParallelLinear.
    class _RowOnly(AbstractModuleBase):
        def __init__(self):
            super().__init__()
            self.out_proj = RowParallelLinear(DIM, DIM, has_bias=False)

    with expect_error(RuntimeError, "target_blocks applies to LinearLayer and ColumnParallelLinear"):
        LoraModel(
            _RowOnly(),
            LoraConfig(
                rank=8,
                alpha=16.0,
                target_modules=[r"out_proj"],
                target_blocks={r"out_proj": LoraBlocks((32, 32), (True, False))},
            ),
        )


def test_deepseek_mlp_tp_lora_forward_backward_and_partial_forward_guard(tp_mesh, expect_error):
    """Under TP, wrapped ``DeepSeekMLP`` matches a float32 NumPy SwiGLU+LoRA reference (forward & backward), keeps
    replicated grads identical across TP ranks, and refuses ``partial_forward``."""
    from ttml.models.deepseek.transformer import DeepSeekMLP

    inter_dim = 2 * DIM
    rank = 8
    mlp = DeepSeekMLP(DIM, inter_dim, tp_axis_name="tp")
    lora = LoraModel(mlp, LoraConfig(rank=rank, alpha=2.0 * rank, target_modules=[r"w1", r"w3", r"w2"]))
    rng = np.random.default_rng(19)
    for proj, out_dim, shard_dim in ((mlp.w1, inter_dim, 2), (mlp.w3, inter_dim, 2), (mlp.w2, DIM, None)):
        b_init = rng.uniform(-0.3, 0.3, (1, 1, out_dim, rank)).astype(np.float32)
        proj.lora_B.tensor.set_value(_tensor(b_init, shard_dim).get_value())

    x = _tensor(rng.standard_normal((1, 1, SEQ, DIM)).astype(np.float32))
    x.set_requires_grad(True)

    with expect_error(NotImplementedError, "partial_forward"):
        mlp.partial_forward(x)

    out = lora(x)
    loss, G = _weighted_mean(out, shard_dim=None)
    loss.backward(False)
    ttml.sync_gradients(lora.parameters())

    # Float32 NumPy reference from the BF16 values actually on device.
    x_ref = _replicated(x.get_value(NATIVE), "input")
    w1, a1, b1 = (
        _gathered(mlp.w1.weight.tensor.get_value(NATIVE), 2),
        _replicated(mlp.w1.lora_A.tensor.get_value(NATIVE), "w1.lora_A"),
        _gathered(mlp.w1.lora_B.tensor.get_value(NATIVE), 2),
    )
    w3, a3, b3 = (
        _gathered(mlp.w3.weight.tensor.get_value(NATIVE), 2),
        _replicated(mlp.w3.lora_A.tensor.get_value(NATIVE), "w3.lora_A"),
        _gathered(mlp.w3.lora_B.tensor.get_value(NATIVE), 2),
    )
    w2, a2, b2 = (
        _gathered(mlp.w2.weight.tensor.get_value(NATIVE), 3),
        _gathered(mlp.w2.lora_A.tensor.get_value(NATIVE), 3),
        _replicated(mlp.w2.lora_B.tensor.get_value(NATIVE), "w2.lora_B"),
    )
    s = mlp.w1.scaling
    g1 = x_ref @ (w1 + s * b1 @ a1).T
    u3 = x_ref @ (w3 + s * b3 @ a3).T
    sig = 1.0 / (1.0 + np.exp(-g1))
    silu_g1 = g1 * sig
    mid = silu_g1 * u3
    ref_out = mid @ (w2 + s * b2 @ a2).T

    dY = G / (SEQ * DIM)
    ref_dA2, ref_dB2, dm = _reference_grads(mid, w2, a2, b2, dY, s)
    dg1 = (dm * u3) * (sig * (1.0 + g1 * (1.0 - sig)))
    du3 = dm * silu_g1
    ref_dA1, ref_dB1, dx1 = _reference_grads(x_ref, w1, a1, b1, dg1, s)
    ref_dA3, ref_dB3, dx3 = _reference_grads(x_ref, w3, a3, b3, du3, s)
    ref_dx = dx1 + dx3

    for got, ref, what in (
        (_replicated(out.get_value(NATIVE), "output"), ref_out, "output"),
        (_replicated(mlp.w1.lora_A.tensor.get_grad(), "w1.lora_A grad"), ref_dA1, "w1.lora_A grad"),
        (_gathered(mlp.w1.lora_B.tensor.get_grad(), 2), ref_dB1, "w1.lora_B grad"),
        (_replicated(mlp.w3.lora_A.tensor.get_grad(), "w3.lora_A grad"), ref_dA3, "w3.lora_A grad"),
        (_gathered(mlp.w3.lora_B.tensor.get_grad(), 2), ref_dB3, "w3.lora_B grad"),
        (_gathered(mlp.w2.lora_A.tensor.get_grad(), 3), ref_dA2, "w2.lora_A grad"),
        (_replicated(mlp.w2.lora_B.tensor.get_grad(), "w2.lora_B grad"), ref_dB2, "w2.lora_B grad"),
        (_replicated(x.get_grad(), "input grad"), ref_dx, "input grad"),
    ):
        assert np.all(np.isfinite(got)), f"{what}: non-finite"
        rel = np.linalg.norm(got - ref) / np.linalg.norm(ref)
        assert rel < 0.06, f"{what}: relative L2 error {rel:.3f} exceeds 0.06"
