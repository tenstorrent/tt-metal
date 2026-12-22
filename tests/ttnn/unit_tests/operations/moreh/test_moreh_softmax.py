# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import inspect
import warnings

import pytest
import torch

import ttnn
from tt_py_test_utils_common.utility_functions import comp_allclose_and_pcc
from tests.ttnn.nightly.unit_tests.operations.moreh.test_moreh_logsoftmax import (
    run_moreh_logsoftmax_backward_test,
    run_moreh_logsoftmax_test,
)
from tests.ttnn.nightly.unit_tests.operations.moreh.test_moreh_softmax import (
    run_moreh_softmax_backward_test,
    run_moreh_softmax_test,
)
from tests.ttnn.nightly.unit_tests.operations.moreh.test_moreh_softmin import (
    run_moreh_softmin_backward_test,
    run_moreh_softmin_test,
)
from tests.ttnn.unit_tests.operations.test_utils import create_ttnn_tilized_tensor, get_compute_kernel_options

pytestmark = pytest.mark.use_module_device

Strategy = ttnn.operations.moreh.SoftmaxOpParallelizationStrategy
BackwardStrategy = ttnn.operations.moreh.SoftmaxBackwardOpParallelizationStrategy

# Each factory with the strategy that forces it.
FACTORIES = [
    ([2, 32, 128], 2, Strategy.SMALL_W, BackwardStrategy.SMALL_W),
    ([2, 32, 128], 2, Strategy.LARGE_W, BackwardStrategy.LARGE_W),
    ([2, 128, 32], 1, Strategy.SMALL_H, BackwardStrategy.SMALL_H),
    ([2, 128, 32], 1, Strategy.LARGE_H, BackwardStrategy.LARGE_H),
    ([15, 32, 32], 0, Strategy.LARGE_C, BackwardStrategy.LARGE_C),
]
FACTORY_IDS = ["w_small", "w_large", "h_small", "h_large", "c_large"]

# (forward helper, backward helper, forward tolerance, backward tolerance)
OPS = [
    (run_moreh_softmax_test, run_moreh_softmax_backward_test, 0.05, 0.05),
    (run_moreh_softmin_test, run_moreh_softmin_backward_test, 0.05, 0.05),
    (run_moreh_logsoftmax_test, run_moreh_logsoftmax_backward_test, 0.1, 0.5),
]
OP_IDS = ["softmax", "softmin", "logsoftmax"]

UNALIGNED = [
    ([1, 1, 10, 74], 3, Strategy.SMALL_W, BackwardStrategy.SMALL_W),
    ([1, 1, 10, 74], 3, Strategy.LARGE_W, BackwardStrategy.LARGE_W),
    ([1, 1, 74, 32], 2, Strategy.SMALL_H, BackwardStrategy.SMALL_H),
    ([1, 1, 74, 32], 2, Strategy.LARGE_H, BackwardStrategy.LARGE_H),
]
UNALIGNED_IDS = ["w_small", "w_large", "h_small", "h_large"]


# Not the nightly helpers: their zero padding hides a broken mask, and they can't pass a provided input_grad.
def run_moreh_softmax_nan_pad_test(shape, dim, strategy, device, provide_output=False):
    torch_input = torch.randint(0, 4, shape).to(torch.bfloat16) + 100
    torch_output = torch.softmax(torch_input, dim)

    # NaN, so an output the op never writes fails.
    tt_output = (
        create_ttnn_tilized_tensor(torch.full(shape, float("nan")), device, ttnn.bfloat16) if provide_output else None
    )
    with pytest.warns(FutureWarning, match="moreh_softmax"):
        result = ttnn.moreh_softmax(
            create_ttnn_tilized_tensor(torch_input, device, ttnn.bfloat16),
            dim,
            output_tensor=tt_output,
            strategy=strategy,
            compute_kernel_config=get_compute_kernel_options(False),
        )
    # Check the provided buffer itself, not the return value.
    actual = ttnn.to_torch(tt_output if provide_output else result)

    # Values are under ~0.04, so atol 0.05 would pass an all-zero output.
    passing, output_pcc = comp_allclose_and_pcc(torch_output, actual, rtol=0.05, atol=0.005)
    assert passing, output_pcc


def run_moreh_softmax_backward_nan_pad_test(shape, dim, strategy, device, provide_output=False):
    torch_input = torch.randint(0, 4, shape).to(torch.bfloat16).requires_grad_(True)
    torch_output_grad = torch.randint(0, 4, shape).to(torch.bfloat16)
    torch_output = torch.softmax(torch_input, dim)
    torch_output.backward(torch_output_grad)

    # NaN, so an input_grad the op never writes fails.
    tt_input_grad = (
        create_ttnn_tilized_tensor(torch.full(shape, float("nan")), device, ttnn.bfloat16) if provide_output else None
    )
    with pytest.warns(FutureWarning, match="moreh_softmax_backward"):
        result = ttnn.moreh_softmax_backward(
            create_ttnn_tilized_tensor(torch_output.detach(), device, ttnn.bfloat16),
            create_ttnn_tilized_tensor(torch_output_grad, device, ttnn.bfloat16),
            dim,
            input_grad_tensor=tt_input_grad,
            strategy=strategy,
            compute_kernel_config=get_compute_kernel_options(False),
        )
    # Check the provided buffer itself, not the return value.
    actual = ttnn.to_torch(tt_input_grad if provide_output else result)

    # Gradients are under ~0.05, so atol 0.05 would pass an all-zero output.
    passing, output_pcc = comp_allclose_and_pcc(torch_input.grad, actual, rtol=0.05, atol=0.005)
    assert passing, output_pcc


@pytest.mark.merge_gate
@pytest.mark.parametrize("op", OPS, ids=OP_IDS)
@pytest.mark.parametrize("factory", FACTORIES, ids=FACTORY_IDS)
def test_moreh_softmax(factory, op, device):
    torch.manual_seed(0)
    shape, dim, strategy, _ = factory
    run_test, _, tol, _ = op
    run_test(
        shape,
        dim,
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        device,
        tol,
        tol,
        True,
        strategy=strategy,
        compute_kernel_options=False,
    )


@pytest.mark.merge_gate
@pytest.mark.parametrize("op", OPS, ids=OP_IDS)
@pytest.mark.parametrize("factory", FACTORIES, ids=FACTORY_IDS)
def test_moreh_softmax_backward(factory, op, device):
    torch.manual_seed(0)
    shape, dim, _, strategy = factory
    _, run_test, _, tol = op
    run_test(
        shape,
        dim,
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        device,
        tol,
        tol,
        True,
        strategy=strategy,
        compute_kernel_options=False,
    )


@pytest.mark.merge_gate
@pytest.mark.parametrize("factory", FACTORIES, ids=FACTORY_IDS)
def test_moreh_softmax_fp32_dest_acc(factory, device):
    torch.manual_seed(0)
    shape, dim, strategy, _ = factory
    run_moreh_softmax_test(
        shape,
        dim,
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        device,
        0.05,
        0.05,
        True,
        strategy=strategy,
        compute_kernel_options=True,
    )


@pytest.mark.merge_gate
@pytest.mark.parametrize("factory", FACTORIES, ids=FACTORY_IDS)
def test_moreh_softmax_backward_fp32_dest_acc(factory, device):
    torch.manual_seed(0)
    shape, dim, _, strategy = factory
    run_moreh_softmax_backward_test(
        shape,
        dim,
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        device,
        0.05,
        0.05,
        True,
        strategy=strategy,
        compute_kernel_options=True,
    )


@pytest.mark.merge_gate
@pytest.mark.parametrize("unaligned", UNALIGNED, ids=UNALIGNED_IDS)
def test_moreh_softmax_unaligned(unaligned, device):
    torch.manual_seed(0)
    shape, dim, strategy, _ = unaligned
    run_moreh_softmax_nan_pad_test(shape, dim, strategy, device)


@pytest.mark.merge_gate
@pytest.mark.parametrize("unaligned", UNALIGNED, ids=UNALIGNED_IDS)
def test_moreh_softmax_backward_unaligned(unaligned, device):
    torch.manual_seed(0)
    shape, dim, _, strategy = unaligned
    run_moreh_softmax_backward_nan_pad_test(shape, dim, strategy, device)


@pytest.mark.merge_gate
@pytest.mark.parametrize(
    "shape",
    [
        [2, 32, 128],
        # Past the small factory's circular-buffer budget, so the op picks the large one.
        [1, 1, 32, 2048],
    ],
    ids=["picks_w_small", "picks_w_large"],
)
def test_moreh_softmax_auto_strategy(shape, device):
    torch.manual_seed(0)
    # No strategy: the op picks the factory.
    run_moreh_softmax_test(
        shape, len(shape) - 1, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, 0.05, 0.05, True, compute_kernel_options=False
    )


@pytest.mark.merge_gate
def test_moreh_softmax_provided_output(device):
    torch.manual_seed(0)
    run_moreh_softmax_nan_pad_test([2, 32, 128], 2, Strategy.SMALL_W, device, provide_output=True)


@pytest.mark.merge_gate
def test_moreh_softmax_backward_provided_output(device):
    torch.manual_seed(0)
    run_moreh_softmax_backward_nan_pad_test([2, 32, 128], 2, BackwardStrategy.SMALL_W, device, provide_output=True)


@pytest.mark.merge_gate
@pytest.mark.parametrize(
    "backward_op",
    [ttnn.moreh_softmax_backward, ttnn.moreh_softmin_backward, ttnn.moreh_logsoftmax_backward],
    ids=OP_IDS,
)
def test_softmax_backward_shape_mismatch(backward_op, device, expect_error):
    torch.manual_seed(0)
    output_shape = [1, 1, 128, 128]
    small_shape = [1, 1, 32, 32]
    dim = len(output_shape) - 1

    tt_output = create_ttnn_tilized_tensor(torch.rand(output_shape), device, ttnn.bfloat16)
    tt_output_grad = create_ttnn_tilized_tensor(torch.rand(output_shape), device, ttnn.bfloat16)
    tt_small = create_ttnn_tilized_tensor(torch.rand(small_shape), device, ttnn.bfloat16)

    with expect_error(RuntimeError, "output_grad shape"):
        backward_op(tt_output, tt_small, dim)
    with expect_error(RuntimeError, "input_grad shape"):
        backward_op(tt_output, tt_output_grad, dim, input_grad_tensor=tt_small)


DEPRECATED_ENTRY_POINTS = [
    "moreh_softmax",
    "moreh_softmin",
    "moreh_logsoftmax",
    "moreh_softmax_backward",
    "moreh_softmin_backward",
    "moreh_logsoftmax_backward",
]


@pytest.mark.merge_gate
@pytest.mark.parametrize("fast_runtime_mode", [True, False])
@pytest.mark.parametrize("name", DEPRECATED_ENTRY_POINTS)
def test_moreh_softmax_deprecation_warning_points_at_caller(name, fast_runtime_mode, device):
    operation = getattr(ttnn, name)
    tensor = create_ttnn_tilized_tensor(torch.rand(1, 1, 32, 32), device, ttnn.bfloat16)
    args = (tensor, tensor, 3) if name.endswith("_backward") else (tensor, 3)
    with ttnn.manage_config("enable_fast_runtime_mode", fast_runtime_mode):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            call_line = inspect.currentframe().f_lineno + 1
            operation(*args)
    deprecations = [
        w for w in record if issubclass(w.category, FutureWarning) and f"ttnn.{name} is deprecated" in str(w.message)
    ]
    assert [(w.filename, w.lineno) for w in deprecations] == [(__file__, call_line)]
