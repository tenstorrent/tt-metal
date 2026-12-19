# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from loguru import logger


import ttnn
from tt_py_test_utils_common.utility_functions import (
    comp_allclose_and_pcc,
)
from tests.ttnn.unit_tests.operations.test_utils import (
    get_compute_kernel_options,
    compute_kernel_options,
    compute_kernel_ids,
    filter_indices,
    filter_indices_with_last_two,
    TILE_HEIGHT,
    TILE_WIDTH,
)

# Module-scoped device: opens once per file instead of once per test case.
pytestmark = pytest.mark.use_module_device


def is_npu_dtype_uint32(data_type):
    return data_type == ttnn.uint32


def is_npu_dtype_float(data_type):
    return data_type == ttnn.float32 or data_type == ttnn.bfloat16


def get_tensors(
    input_shape,
    dim,
    device,
    *,
    with_padding=True,
    use_randint=True,
    keepdim=False,
    npu_dtype=ttnn.bfloat16,
    cpu_dtype=torch.bfloat16,
    int_range=None,
):
    npu_layout = ttnn.TILE_LAYOUT
    output_shape = input_shape.copy()
    if dim is None or dim == []:
        dim = list(range(len(input_shape)))

    if isinstance(dim, int):
        dim = [dim]

    for d in dim:
        output_shape[d] = 1

    if keepdim:
        torch_output_shape = output_shape.copy()
        tt_output_shape = output_shape.copy()
    else:
        torch_output_shape = filter_indices(output_shape, dim)
        tt_output_shape = filter_indices_with_last_two(output_shape, dim)

    if use_randint:
        if int_range is not None:
            int_min, int_max = int_range
        else:
            int_min = 0 if is_npu_dtype_uint32(npu_dtype) else -2
            int_max = 10 if is_npu_dtype_uint32(npu_dtype) else 3
        requires_grad = True if is_npu_dtype_float(npu_dtype) else False
        torch_input = torch.randint(int_min, int_max, input_shape, dtype=cpu_dtype, requires_grad=requires_grad)
        torch_output = torch.randint(int_min, int_max, tt_output_shape, dtype=cpu_dtype)
    else:
        torch_input = torch.rand(input_shape, dtype=cpu_dtype, requires_grad=True)
        torch_output = torch.rand(tt_output_shape, dtype=cpu_dtype)

    if with_padding:
        tt_input = ttnn.Tensor(torch_input, npu_dtype).pad_to_tile(float("nan")).to(npu_layout).to(device)
        tt_output = ttnn.Tensor(torch_output, npu_dtype).pad_to_tile(float("nan")).to(npu_layout).to(device)
    else:
        tt_input = ttnn.Tensor(torch_input, npu_dtype).to(npu_layout).to(device)
        tt_output = ttnn.Tensor(torch_output, npu_dtype).to(npu_layout).to(device)

    return tt_input, tt_output, tt_output_shape, torch_output_shape, torch_input


def get_backward_tensors(
    tt_output_grad_shape,
    torch_output_grad_shape,
    torch_input_grad_shape,
    device,
    *,
    with_padding=True,
    use_randint=True,
    npu_dtype=ttnn.bfloat16,
    cpu_dtype=torch.bfloat16,
    npu_layout=ttnn.TILE_LAYOUT,
):
    if use_randint:
        torch_output_grad = torch.randint(-2, 3, torch_output_grad_shape, dtype=cpu_dtype, requires_grad=True)
        torch_input_grad = torch.randint(-2, 3, torch_input_grad_shape, dtype=cpu_dtype)
    else:
        torch_output_grad = torch.rand(torch_output_grad_shape, dtype=cpu_dtype, requires_grad=True)
        torch_input_grad = torch.rand(torch_input_grad_shape, dtype=cpu_dtype)

    if with_padding:
        tt_output_grad = (
            ttnn.Tensor(torch_output_grad.reshape(tt_output_grad_shape), npu_dtype)
            .pad_to_tile(float("nan"))
            .to(npu_layout)
            .to(device)
        )
        tt_input_grad = ttnn.Tensor(torch_input_grad, npu_dtype).pad_to_tile(float("nan")).to(npu_layout).to(device)
    else:
        tt_output_grad = (
            ttnn.Tensor(torch_output_grad.reshape(tt_output_grad_shape), npu_dtype).to(npu_layout).to(device)
        )
        tt_input_grad = ttnn.Tensor(torch_input_grad, npu_dtype).to(npu_layout).to(device)

    return tt_output_grad, tt_input_grad, torch_output_grad


def moreh_sum(input_shape, dim, keepdim, use_provide_output, compute_kernel_options, device, dtype=ttnn.bfloat16):
    tt_input, tt_output, _, _, torch_input = get_tensors(input_shape, dim, device, keepdim=keepdim, npu_dtype=dtype)
    torch_output = torch.sum(torch_input, dim, keepdim)

    if not use_provide_output:
        tt_output = None

    compute_kernel_config = get_compute_kernel_options(compute_kernel_options)
    tt_output_cpu = ttnn.to_torch(
        ttnn.operations.moreh.sum(
            tt_input,
            dim,
            keepdim=keepdim,
            output=tt_output,
            compute_kernel_config=compute_kernel_config,
        )
    )

    # test for equivalance
    # TODO(Dongjin) : check while changing rtol after enabling fp32_dest_acc_en
    rtol = atol = 0.12
    passing, output_pcc = comp_allclose_and_pcc(
        torch_output if keepdim else torch_output.reshape(-1),
        tt_output_cpu if keepdim else tt_output_cpu.reshape(-1),
        pcc=0.999,
        rtol=rtol,
        atol=atol,
    )

    logger.debug(f"input_shape={input_shape}, dim={dim}, tt_output_shape={tt_output_cpu.shape}")
    logger.debug(f"Out passing={passing}")
    logger.debug(f"Output pcc={output_pcc}")

    return passing


@pytest.mark.parametrize(
    "input_shape",
    (([3, 2, TILE_HEIGHT * 10 - 1, TILE_WIDTH * 10 - 1]),),
    ids=[
        "3, 2, TILE_HEIGHT * 10 - 1, TILE_WIDTH * 10 - 1",
    ],
)
@pytest.mark.parametrize(
    "dim",
    (
        None,
        0,
        1,
        2,
        3,
        [],
        [0, 1],
        [0, 1, 2],
        [0, 1, 2, 3],
        [0, 1, 3],
        [0, 2, 3],
        [1, 2],
        [1, 2, 3],
        [1, 3],
        [2, 3],
    ),
    ids=["None", "0", "1", "2", "3", "[]", "0,1", "0,1,2", "0,1,2,3", "0,1,3", "0,2,3", "1,2", "1,2,3", "1,3", "2,3"],
)
@pytest.mark.parametrize("compute_kernel_options", compute_kernel_options, ids=compute_kernel_ids)
@pytest.mark.parametrize("keepdim", [True, False], ids=["keepdim-true", "keepdim-false"])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.bfloat8_b], ids=["bfloat16", "bfloat8_b"])
def test_moreh_sum(input_shape, dim, keepdim, compute_kernel_options, dtype, device):
    torch.manual_seed(2023)
    if dtype == ttnn.bfloat8_b:
        pytest.skip("bfloat8_b not supported")
    passing = moreh_sum(input_shape, dim, keepdim, True, compute_kernel_options, device, dtype=dtype)
    assert passing


@pytest.mark.parametrize(
    "input_shape",
    (
        ([TILE_HEIGHT, TILE_WIDTH]),
        ([TILE_HEIGHT - 1, TILE_WIDTH - 1]),
        ([2, 3, 2, 4, TILE_HEIGHT * 4, TILE_WIDTH * 4]),
        ([3, 2, 4, TILE_HEIGHT * 4 - 1, TILE_WIDTH * 4 - 1]),
    ),
    ids=[
        "TILE_HEIGHT, TILE_WIDTH",
        "TILE_HEIGHT - 1, TILE_WIDTH - 1",
        "2, 3, 2, 4, TILE_HEIGHT * 4, TILE_WIDTH * 4",
        "3, 2, 4, TILE_HEIGHT * 4 - 1, TILE_WIDTH * 4 - 1",
    ],
)
@pytest.mark.parametrize(
    "dim",
    [0, 1, 2, 3, 4, 5],
    ids=["0", "1", "2", "3", "4", "5"],
)
@pytest.mark.parametrize("use_provide_output", [True, False], ids=["True", "False"])
@pytest.mark.parametrize("keepdim", [True, False], ids=["keepdim-true", "keepdim-false"])
def test_moreh_sum_non_4d(input_shape, dim, keepdim, use_provide_output, device):
    torch.manual_seed(2023)
    input_rank = len(input_shape)
    if dim >= input_rank:
        pytest.skip(f"input dim {dim} exceeds the dims of input tensor {len(input_shape)}.")

    passing = moreh_sum(input_shape, dim, keepdim, use_provide_output, False, device)
    assert passing


@pytest.mark.parametrize(
    "input_shape",
    ([5],),
    ids=["rank-1"],
)
@pytest.mark.parametrize("dim", [None], ids=["None"])
@pytest.mark.parametrize("use_provide_output", [True, False], ids=["provide-output", "allocate-output"])
def test_moreh_sum_rank_1_global(input_shape, dim, use_provide_output, device):
    torch.manual_seed(2023)

    passing = moreh_sum(input_shape, dim, False, use_provide_output, False, device)
    assert passing


@pytest.mark.parametrize(
    "input_shape",
    [
        [4, TILE_HEIGHT * 4, TILE_WIDTH * 4],
    ],
    ids=[
        "4, TILE_HEIGHT * 4, TILE_WIDTH * 4",
    ],
)
@pytest.mark.parametrize(
    "dim",
    (0, 1, 2),
    ids=["0", "1", "2"],
)
def test_moreh_sum_enable_cache(input_shape, dim, device):
    torch.manual_seed(3072)
    # Asserts an absolute cache-entry count, so start from an empty cache: the
    # module-scoped device carries entries over from earlier tests in this file.
    device.clear_program_cache()
    keepdim = [True, False]
    use_provide_output = [True, False]
    for i in range(2):
        passing = moreh_sum(input_shape, dim, keepdim[i], use_provide_output[i], False, device)
        assert passing
    assert device.num_program_cache_entries() == 2


@pytest.mark.parametrize(
    "input_shape",
    (
        [10, TILE_HEIGHT * 12, TILE_WIDTH * 12],
        [10, TILE_HEIGHT * 12 - 10, TILE_WIDTH * 12 - 10],
    ),
    ids=[
        "10, TILE_HEIGHT * 12, TILE_WIDTH * 12",
        "10, TILE_HEIGHT * 12 - 10, TILE_WIDTH * 12 - 10",
    ],
)
@pytest.mark.parametrize(
    "dim",
    (0, 1, 2),
    ids=["dim-n", "dim-h", "dim-w"],
)
@pytest.mark.parametrize("compute_kernel_options", compute_kernel_options, ids=compute_kernel_ids)
def test_moreh_sum_fp32_dest_acc(input_shape, dim, compute_kernel_options, device):
    torch.manual_seed(3072)

    compute_kernel_config = get_compute_kernel_options(compute_kernel_options)

    tt_input, tt_output, _, torch_output_shape, torch_input = get_tensors(
        input_shape, dim, device, use_randint=False, keepdim=True
    )
    torch_input = torch_input.float()
    torch_output = torch.sum(torch_input, dim, True)

    tt_output_cpu = ttnn.to_torch(
        ttnn.operations.moreh.sum(
            tt_input, dim, keepdim=True, output=tt_output, compute_kernel_config=compute_kernel_config
        )
    )

    rtol = atol = 0.1
    passing, output_pcc = comp_allclose_and_pcc(torch_output, tt_output_cpu, pcc=0.999, rtol=rtol, atol=atol)
    logger.debug(f"Out passing={passing}")
    logger.debug(f"Output pcc={output_pcc}")
    logger.debug(f"std={torch.std(torch.abs(torch_output - tt_output_cpu))}")
    logger.debug(f"mean={torch.abs(torch_output - tt_output_cpu).mean()}")

    # TODO: Need to check the accuracy for fp32 mode
    # assert passing


def moreh_sum_backward(
    input_shape, dim, keepdim, use_provide_output, compute_kernel_options, device, dtype=ttnn.bfloat16
):
    torch.manual_seed(2023)

    compute_kernel_config = get_compute_kernel_options(compute_kernel_options)

    tt_input, _, tt_output_shape, torch_output_shape, torch_input = get_tensors(
        input_shape, dim, device, keepdim=keepdim, npu_dtype=dtype
    )
    tt_output_grad, tt_input_grad, torch_output_grad = get_backward_tensors(
        tt_output_shape, torch_output_shape, input_shape, device, npu_dtype=dtype
    )

    if not use_provide_output:
        tt_input_grad = None

    torch_output = torch.sum(torch_input, dim, keepdim)
    torch_output.backward(torch_output_grad)

    tt_input_grad_cpu = ttnn.to_torch(
        ttnn.operations.moreh.sum_backward(
            tt_output_grad,
            input=tt_input,
            dim=dim,
            keepdim=keepdim,
            input_grad=tt_input_grad,
            compute_kernel_config=compute_kernel_config,
        )
    )

    # test for equivalance
    rtol = atol = 0.1
    passing, output_pcc = comp_allclose_and_pcc(torch_input.grad, tt_input_grad_cpu, pcc=0.999, rtol=rtol, atol=atol)

    logger.debug(f"Out passing={passing}")
    logger.debug(f"Output pcc={output_pcc}")

    return passing


@pytest.mark.parametrize(
    "input_shape",
    (([3, 2, TILE_HEIGHT * 10 - 1, TILE_WIDTH * 10 - 1]),),
    ids=[
        "3, 2, TILE_HEIGHT * 10 - 1, TILE_WIDTH * 10 - 1",
    ],
)
@pytest.mark.parametrize(
    "dim",
    [
        None,
        0,
        1,
        2,
        3,
        [0, 1],
        [0, 1, 2],
        [0, 1, 2, 3],
        [0, 1, 3],
        [0, 2, 3],
        [1, 2],
        [1, 2, 3],
        [1, 3],
        [2, 3],
    ],
    ids=["None", "0", "1", "2", "3", "0,1", "0,1,2", "0,1,2,3", "0,1,3", "0,2,3", "1,2", "1,2,3", "1,3", "2,3"],
)
@pytest.mark.parametrize("keepdim", [True, False], ids=["keepdim-true", "keepdim-false"])
@pytest.mark.parametrize("compute_kernel_options", compute_kernel_options, ids=compute_kernel_ids)
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.bfloat8_b], ids=["bfloat16", "bfloat8_b"])
def test_moreh_sum_backward(input_shape, dim, keepdim, compute_kernel_options, dtype, device):
    torch.manual_seed(2023)
    if dtype == ttnn.bfloat8_b:
        pytest.skip("bfloat8_b is not supported")
    passing = moreh_sum_backward(input_shape, dim, keepdim, True, compute_kernel_options, device, dtype=dtype)
    assert passing


@pytest.mark.parametrize("dim", [0, None])
@pytest.mark.parametrize("keepdim", [True, False])
def test_moreh_sum_backward_rank1(dim, keepdim, device):
    passing = moreh_sum_backward([5], dim, keepdim, True, False, device)
    assert passing


@pytest.mark.parametrize(
    "input_shape",
    (([3, 2, TILE_HEIGHT * 10 - 1, TILE_WIDTH * 10 - 1]),),
    ids=[
        "3, 2, TILE_HEIGHT * 10 - 1, TILE_WIDTH * 10 - 1",
    ],
)
@pytest.mark.parametrize(
    "dim",
    (
        None,
        1,
        3,
        [0, 1],
        [0, 2, 3],
        [1, 3],
    ),
    ids=["None", "1", "3", "0,1", "0,2,3", "1,3"],
)
def test_moreh_sum_backward_wo_input_grad(input_shape, dim, device):
    torch.manual_seed(2023)
    passing = moreh_sum_backward(input_shape, dim, True, False, False, device)
    assert passing


@pytest.mark.parametrize(
    "input_shape",
    [
        [4, TILE_HEIGHT * 4, TILE_WIDTH * 4],
    ],
    ids=[
        "4, TILE_HEIGHT * 4, TILE_WIDTH * 4",
    ],
)
@pytest.mark.parametrize(
    "dim",
    [0, 1, 2],
    ids=["0", "1", "2"],
)
def test_moreh_sum_backward_enable_cache(input_shape, dim, device):
    torch.manual_seed(3072)
    # Asserts an absolute cache-entry count, so start from an empty cache: the
    # module-scoped device carries entries over from earlier tests in this file.
    device.clear_program_cache()
    keepdim = [True, False]
    use_provide_output = [True, False]
    num_cache_entires = [2, 2, 2]
    for i in range(2):
        passing = moreh_sum_backward(input_shape, dim, keepdim[i], use_provide_output[i], False, device)
        assert passing
    assert device.num_program_cache_entries() == num_cache_entires[dim]


@pytest.mark.parametrize(
    "input_shape",
    [
        [2, 3, 2, 4, TILE_HEIGHT * 6 - 1, TILE_WIDTH * 6 - 1],
    ],
    ids=[
        "2, 3, 2, 4, TILE_HEIGHT * 6 - 1, TILE_WIDTH * 4 - 1",
    ],
)
@pytest.mark.parametrize(
    "dim",
    [0, 4, 5, [4, 5], [1, 4, 5]],
    ids=["dim-n", "dim-h", "dim-w", "dim-hw", "dim-nhw"],
)
@pytest.mark.parametrize("compute_kernel_options", compute_kernel_options, ids=compute_kernel_ids)
def test_moreh_sum_backward_fp32_dest_acc(input_shape, dim, compute_kernel_options, device):
    torch.manual_seed(2023)

    compute_kernel_config = get_compute_kernel_options(compute_kernel_options)

    tt_input, _, tt_output_shape, torch_output_shape, torch_input = get_tensors(
        input_shape, dim, device, use_randint=False
    )
    tt_output_grad, tt_input_grad, torch_output_grad = get_backward_tensors(
        tt_output_shape, torch_output_shape, input_shape, device, use_randint=False
    )

    # convert torch_input to float32 dtype
    torch_input = torch_input.detach().clone().to(dtype=torch.float32).requires_grad_(True)
    torch_output_grad = torch_output_grad.float()
    torch_output = torch.sum(torch_input, dim)
    torch_output.backward(torch_output_grad)

    tt_input_grad_cpu = ttnn.to_torch(
        ttnn.operations.moreh.sum_backward(
            tt_output_grad,
            input=tt_input,
            dim=dim,
            input_grad=tt_input_grad,
            compute_kernel_config=compute_kernel_config,
        )
    )

    rtol = atol = 0.1
    passing, output_pcc = comp_allclose_and_pcc(torch_input.grad, tt_input_grad_cpu, pcc=0.999, rtol=rtol, atol=atol)
    logger.debug(f"Out passing={passing}")
    logger.debug(f"Output pcc={output_pcc}")
    logger.debug(f"std={torch.std(torch.abs(torch_input.grad- tt_input_grad_cpu))}")
    logger.debug(f"mean={torch.abs(torch_input.grad - tt_input_grad_cpu).mean()}")

    assert passing


@pytest.mark.parametrize(
    "input_shape",
    [
        [TILE_HEIGHT, TILE_WIDTH],
        [3, 1, TILE_HEIGHT - 1, TILE_WIDTH - 1],
        [2, 2, 3, TILE_HEIGHT * 8, TILE_WIDTH * 8],
        [3, TILE_HEIGHT * 20 - 2, TILE_WIDTH * 20 - 2],
        [10, 3, TILE_HEIGHT * 8 - 1, TILE_WIDTH * 8 - 1],
    ],
    ids=[
        "TILE_HEIGHT, TILE_WIDTH",
        "3, 1, TILE_HEIGHT - 1, TILE_WIDTH - 1",
        "2, 2, 3, TILE_HEIGHT * 8, TILE_WIDTH * 8",
        "3, TILE_HEIGHT * 20 - 2, TILE_WIDTH * 20 - 2",
        "10, 3, TILE_HEIGHT * 8 - 1, TILE_WIDTH * 8 - 1",
    ],
)
@pytest.mark.parametrize(
    "dim",
    [-1, -2, 0, 1],
    ids=["dim-w", "dim-h", "dim-b0", "dim-b1"],
)
@pytest.mark.parametrize(
    "data_type",
    [ttnn.int32],
    ids=["int32"],
)
def test_moreh_sum_integer(input_shape, dim, data_type, device):
    if (dim == 0 or dim == 1) and (len(input_shape) - dim <= 2):
        pytest.skip(f"skip sum for batch-dim with this config. {input_shape} and {dim}")

    torch.manual_seed(3072)

    compute_kernel_config = get_compute_kernel_options(True)
    tt_input, tt_output, tt_output_shape, _, torch_input = get_tensors(
        input_shape, dim, device, use_randint=True, keepdim=True, npu_dtype=data_type, cpu_dtype=torch.int64
    )

    normalized_dim = dim if dim >= 0 else len(input_shape) + dim

    torch_output = torch.sum(torch_input, normalized_dim, True)

    tt_output_cpu = ttnn.to_torch(
        ttnn.operations.moreh.sum(
            tt_input, dim=normalized_dim, keepdim=True, output=tt_output, compute_kernel_config=compute_kernel_config
        )
    )

    logger.debug(f"{torch.equal(torch_output, tt_output_cpu)}")

    assert torch.equal(torch_output, tt_output_cpu)


@pytest.mark.parametrize(
    "input_shape",
    [
        [3, 1, TILE_HEIGHT - 1, TILE_WIDTH - 1],
        [2, 2, 3, TILE_HEIGHT * 2, TILE_WIDTH * 2],
    ],
    ids=["3, 1, TILE_HEIGHT - 1, TILE_WIDTH - 1", "2, 2, 3, TILE_HEIGHT * 2, TILE_WIDTH * 2"],
)
@pytest.mark.parametrize(
    "dim",
    [-1, -2, 0],
    ids=["dim-w", "dim-h", "dim-b0"],
)
def test_moreh_sum_large_integer_magnitude(input_shape, dim, device):
    if (dim == 0 or dim == 1) and (len(input_shape) - dim <= 2):
        pytest.skip(f"skip sum for batch-dim with this config. {input_shape} and {dim}")

    torch.manual_seed(3072)

    compute_kernel_config = get_compute_kernel_options(True)
    tt_input, tt_output, tt_output_shape, _, torch_input = get_tensors(
        input_shape,
        dim,
        device,
        use_randint=True,
        keepdim=True,
        npu_dtype=ttnn.int32,
        cpu_dtype=torch.int64,
        int_range=(-(2**24), 2**24),
    )

    normalized_dim = dim if dim >= 0 else len(input_shape) + dim

    torch_output = torch.sum(torch_input, normalized_dim, True)

    tt_output_cpu = ttnn.to_torch(
        ttnn.operations.moreh.sum(
            tt_input, dim=normalized_dim, keepdim=True, output=tt_output, compute_kernel_config=compute_kernel_config
        )
    )

    logger.debug(f"{torch.equal(torch_output, tt_output_cpu)}")

    assert torch.equal(torch_output, tt_output_cpu)


@pytest.mark.parametrize("output_dtype", [ttnn.bfloat16], ids=["bf16_output"])
def test_moreh_sum_int32_rejects_other_output_dtype(device, output_dtype, expect_error):
    # The int32 factories size every buffer from the output dtype, so a bf16 output reads int32 tiles as bf16.
    x = ttnn.from_torch(
        torch.randint(-50, 50, (1, 1, 64, 96), dtype=torch.int32),
        dtype=ttnn.int32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )
    out = ttnn.from_torch(torch.zeros(1, 1, 64, 1), dtype=output_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "must match the input dtype"):
        ttnn.moreh_sum(x, dim=3, keepdim=True, output=out)


INT32_MIN = -(2**31)


def _int32_min_patterns(length, partial_group):
    """Per-line patterns along the reduced axis: (zero the rest of the line, {position: value}).

    Position 0 lands in the first tile (or batch) along the reduced axis, which becomes the
    running accumulator; position `length // 2` lands in a later tile, the incoming operand.
    `partial_group` lists the positions the SFPU within-tile reduction adds into one partial
    sum (the writer kernel then combines the partials).
    """
    later = length // 2
    patterns = [
        (False, {0: INT32_MIN}),  # INT32_MIN on the accumulator side, random rest
        (False, {later: INT32_MIN}),  # INT32_MIN on the incoming side, random rest
        (True, {0: INT32_MIN}),  # INT32_MIN passes through unchanged
        (True, {0: -(2**30), later: -(2**30)}),  # accumulation lands exactly on INT32_MIN
        (True, {0: 2**30, later: 2**30}),  # accumulation wraps to INT32_MIN
        (True, {0: -1, later: INT32_MIN}),  # INT32_MIN + -1 wraps to INT32_MAX
    ]
    if partial_group:
        term = 2**31 // len(partial_group)
        patterns += [
            (True, {i: -term for i in partial_group}),  # within-tile partial lands on INT32_MIN
            (True, {i: term for i in partial_group}),  # within-tile partial wraps to INT32_MIN
        ]
    return patterns


@pytest.mark.parametrize(
    "input_shape, dim, partial_group",
    [
        # moreh_int_sum_h: sfpu_sum_int_col adds rows r, r + 4, ..., r + 28 of a tile.
        ([1, 1, TILE_HEIGHT * 2, TILE_WIDTH * 2], 2, list(range(0, TILE_HEIGHT, 4))),
        # moreh_int_sum_w: sfpu_sum_int_row adds columns c, c + 1, c + 16 and c + 17 of a tile.
        ([1, 1, TILE_HEIGHT * 2, TILE_WIDTH * 2], 3, [0, 1, TILE_WIDTH // 2, TILE_WIDTH // 2 + 1]),
        # moreh_int_sum_nc: tile accumulation only.
        ([2, 1, TILE_HEIGHT, TILE_WIDTH], 0, []),
    ],
    ids=["dim-h", "dim-w", "dim-nc"],
)
def test_moreh_sum_integer_int32_min(input_shape, dim, partial_group, device):
    # INT32_MIN (0x80000000) as either addition operand, and sums that are exactly INT32_MIN,
    # through the within-tile reductions and the tile accumulation (sfpu_add_int) of
    # moreh_int_sum_h/w/nc. The golden is the int64 sum wrapped to int32, so the comparison is
    # exact.
    generator = torch.Generator().manual_seed(3072)
    length = input_shape[dim]
    line_shape = [size for axis, size in enumerate(input_shape) if axis != dim]
    num_lines = 1
    for size in line_shape:
        num_lines *= size

    lines = torch.randint(-(2**24), 2**24, (num_lines, length), dtype=torch.int64, generator=generator)
    for index, (zero_rest, values) in enumerate(_int32_min_patterns(length, partial_group)):
        # Each pattern goes on a line near the start and one near the end, so it lands in
        # different faces of the tile.
        for line in (index, num_lines - 1 - index):
            if zero_rest:
                lines[line].zero_()
            for position, value in values.items():
                lines[line, position] = value

    torch_input = lines.reshape(*line_shape, length).movedim(-1, dim).contiguous()
    torch_output = torch.sum(torch_input, dim, keepdim=True).to(torch.int32)

    tt_input = ttnn.from_torch(torch_input.to(torch.int32), dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)
    tt_output_cpu = ttnn.to_torch(
        ttnn.operations.moreh.sum(
            tt_input, dim=dim, keepdim=True, compute_kernel_config=get_compute_kernel_options(True)
        )
    ).to(torch.int32)

    logger.debug(f"mismatching lanes: {int(torch.ne(torch_output, tt_output_cpu).sum())}")

    assert torch.equal(torch_output, tt_output_cpu)


@pytest.mark.parametrize(
    "input_shape, dim",
    [
        ([1, 1, 32, 0], 3),
        ([1, 1, 0, 32], 2),
        ([2, 0, 32, 32], 1),
        ([0, 2, 32, 32], 0),
        ([2, 0, 32, 32], [0, 1]),
        ([0, 2, 32, 64], [1, 3]),
    ],
    ids=["w", "h", "c", "n", "nc", "keeps_empty_dim"],
)
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.int32], ids=["bf16", "int32"])
@pytest.mark.parametrize("use_provide_output", [False, True], ids=["new_output", "provided_output"])
def test_moreh_sum_empty_dims(device, input_shape, dim, dtype, use_provide_output):
    # The program factories divide by the empty dims; torch returns zeros for a sum over an empty dim.
    torch_dtype = torch.int32 if dtype == ttnn.int32 else torch.bfloat16
    torch_input = torch.ones(input_shape, dtype=torch_dtype)
    torch_output = torch.sum(torch_input, dim, keepdim=True).to(torch_dtype)
    tt_input = ttnn.from_torch(torch_input, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    tt_output = None
    if use_provide_output:
        tt_output = ttnn.from_torch(
            torch.full(torch_output.shape, 7, dtype=torch_dtype), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device
        )
    result = ttnn.operations.moreh.sum(tt_input, dim=dim, keepdim=True, output=tt_output)
    assert list(result.shape) == list(torch_output.shape)
    assert torch.equal(ttnn.to_torch(result).to(torch_dtype), torch_output)


@pytest.mark.parametrize(
    "output_shape, output_dtype, message",
    [
        ([1, 1, 32, 1], ttnn.int32, "must match the input dtype"),
        ([1, 1, 64, 1], ttnn.bfloat16, "must equal output dimension"),
    ],
    ids=["wrong_dtype", "wrong_shape"],
)
def test_moreh_sum_empty_input_still_validated(device, output_shape, output_dtype, message, expect_error):
    # An empty input skips the program, but a provided output must still be checked.
    tt_input = ttnn.from_torch(
        torch.ones([1, 1, 32, 0], dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    tt_output = ttnn.from_torch(torch.zeros(output_shape), dtype=output_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, message):
        ttnn.operations.moreh.sum(tt_input, dim=3, keepdim=True, output=tt_output)
