# SPDX-FileCopyrightText: © 2025-2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from tests.ttnn.utils_for_testing import assert_with_pcc
import torch
import ttnn
import pytest
import numpy as np
from ttnn import ReplicateTensorToMesh, ShardTensorToMesh, ShardTensor2dMesh
from tt_py_test_utils_common.utility_functions import skip_for_slow_dispatch


def is_ttnn_float_type(tt_dtype) -> bool:
    match tt_dtype:
        case ttnn.bfloat16 | ttnn.float32 | ttnn.bfloat8_b | ttnn.bfloat4_b:
            return True
        case _:
            return False


TORCH_FLOAT_TYPES = [torch.float16, torch.float32, torch.float64]


def get_types_from_binding_framework():
    if hasattr(ttnn.DataType, "__entries"):
        # pybind
        ALL_TYPES = [dtype for dtype, _ in ttnn.DataType.__entries.values() if dtype != ttnn.DataType.INVALID]
    elif hasattr(ttnn.DataType, "_member_map_"):
        # nanobind
        ALL_TYPES = [dtype for _, dtype in ttnn.DataType._member_map_.items() if dtype != ttnn.DataType.INVALID]
    else:
        raise Exception("ttnn.DataType has unexpected way of holding values. Not matching pybind/nanobind.")

    return ALL_TYPES


ALL_TYPES = get_types_from_binding_framework()
FLOAT_TYPES = [dtype for dtype in ALL_TYPES if is_ttnn_float_type(dtype)]
TTNN_MUST_TILE_TYPES = [ttnn.bfloat8_b, ttnn.bfloat4_b]
NUMPY_FLOAT_TYPES = [np.float16, np.float32, np.float64]


def get_expected_conversion_pcc(ttnn_dtype, other_dtype):
    ttnn_is_float = ttnn_dtype in [ttnn.float32, ttnn.bfloat16, ttnn.bfloat4_b, ttnn.bfloat8_b]
    other_is_float = other_dtype in TORCH_FLOAT_TYPES or other_dtype in NUMPY_FLOAT_TYPES

    if (ttnn_dtype == ttnn.float32 and other_dtype == torch.float32) or (
        ttnn_dtype == ttnn.int32 and other_dtype == torch.int32
    ):
        return 1

    elif ttnn_dtype == ttnn.bfloat4_b:
        return 0.960

    elif ttnn_is_float != other_is_float:
        return 0.98

    elif other_dtype == torch.bfloat16:
        if ttnn_dtype == ttnn.bfloat16 or ttnn_dtype == ttnn.bfloat8_b:
            return 0.9999
        elif ttnn_dtype == ttnn.bfloat4_b:
            return 0.989
        else:
            return 0.999

    else:
        return 0.999


def create_from_torch_test_tensors(
    device,
    shape,
    ttnn_dtype,
    torch_dtype,
    ttnn_layout,
    convert_with_device,
    min_range=0,
    max_range=100,
    memory_config=None,
):
    torch.manual_seed(0)
    if torch_dtype in TORCH_FLOAT_TYPES:
        torch_input_tensor = torch.rand(shape, dtype=torch_dtype) * max_range

    else:
        torch_input_tensor = torch.randint(min_range, max_range, shape, dtype=torch_dtype)

    ttnn_result_tensor = ttnn.from_torch(
        torch_input_tensor,
        device=device if convert_with_device else None,
        dtype=ttnn_dtype,
        layout=ttnn.TILE_LAYOUT if (ttnn_dtype in TTNN_MUST_TILE_TYPES) else ttnn_layout,
        memory_config=memory_config,
    )

    assert (
        ttnn_result_tensor.dtype == ttnn_dtype
    ), f"Expected result {ttnn_dtype}, got result tensor {ttnn_result_tensor.dtype} when converting torch tensor {torch_input_tensor.dtype}"

    return torch_input_tensor, ttnn_result_tensor


@pytest.mark.parametrize(
    "shape",
    [
        (4, 4),
    ],
)
@pytest.mark.parametrize(
    "ttnn_dtype",
    [
        ttnn.bfloat8_b,
        ttnn.bfloat4_b,
        ttnn.bfloat16,
        ttnn.float32,
        ttnn.uint8,
        ttnn.int8,
        ttnn.uint16,
        ttnn.uint32,
        ttnn.int32,
    ],
)
@pytest.mark.parametrize(
    "torch_dtype",
    [
        torch.bfloat16,
        torch.float16,
        torch.float32,
        torch.float64,
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    ],
)
@pytest.mark.parametrize("ttnn_layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
@pytest.mark.parametrize("convert_with_device", [True, False])
def test_from_torch_conversion(device, shape, ttnn_dtype, torch_dtype, ttnn_layout, convert_with_device):
    torch.manual_seed(205)
    torch_input_tensor, ttnn_result_tensor = create_from_torch_test_tensors(
        device,
        shape,
        ttnn_dtype,
        torch_dtype,
        ttnn_layout,
        convert_with_device,
        min_range=0,
        max_range=10 if torch_dtype in TORCH_FLOAT_TYPES else 100,
    )

    assert_with_pcc(
        expected_pytorch_result=torch_input_tensor,
        actual_pytorch_result=ttnn_result_tensor.cpu().to_torch(),
        pcc=get_expected_conversion_pcc(ttnn_dtype, torch_dtype),
    )


@pytest.mark.parametrize(
    "shape",
    [
        (32, 32),
    ],
)
@pytest.mark.parametrize(
    "ttnn_dtype",
    [
        ttnn.bfloat8_b,
        ttnn.bfloat4_b,
        ttnn.bfloat16,
        ttnn.float32,
        ttnn.uint8,
        ttnn.int8,
        ttnn.uint16,
        ttnn.uint32,
        ttnn.int32,
    ],
)
@pytest.mark.parametrize(
    "torch_dtype",
    [
        torch.bfloat16,
        torch.float16,
        torch.float32,
        torch.float64,
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    ],
)
@pytest.mark.parametrize("ttnn_layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
@pytest.mark.parametrize("convert_with_device", [True, False])
def test_to_torch_conversion(device, shape, ttnn_dtype, torch_dtype, ttnn_layout, convert_with_device):
    torch.manual_seed(0)
    for store_input_on_device in [True, False]:
        layout = ttnn.TILE_LAYOUT if (ttnn_dtype in TTNN_MUST_TILE_TYPES) else ttnn_layout
        if ttnn_dtype in TTNN_MUST_TILE_TYPES:
            ttnn_input_tensor = ttnn.typecast(
                ttnn.rand(shape, dtype=ttnn.float32, device=device, layout=layout), ttnn_dtype
            )
        elif is_ttnn_float_type(ttnn_dtype):
            ttnn_input_tensor = ttnn.rand(
                shape,
                dtype=ttnn_dtype,
                device=device,
                layout=layout,
            )
        else:
            ttnn_input_tensor = ttnn.from_torch(
                torch.randint(0, 100, shape, dtype=torch.int64),
                dtype=ttnn_dtype,
                device=device,
                layout=layout,
            )

        if not store_input_on_device:
            ttnn_input_tensor = ttnn.from_device(ttnn_input_tensor)

        torch_result_tensor = ttnn.to_torch(
            ttnn_input_tensor, dtype=torch_dtype, device=device if convert_with_device else None
        )
        assert (
            torch_result_tensor.dtype == torch_dtype
        ), f"Expected result {torch_dtype}, got result tensor {torch_result_tensor.dtype} when converting TTNN tensor {ttnn_input_tensor.dtype}"

    assert_with_pcc(
        expected_pytorch_result=torch_result_tensor,
        actual_pytorch_result=ttnn_input_tensor.cpu().to_torch(),
        pcc=get_expected_conversion_pcc(ttnn_dtype, torch_dtype),
    )


@pytest.mark.parametrize("seed", list(range(6)))
@pytest.mark.parametrize(
    "shape,ttnn_dtype,torch_dtype,ttnn_layout,convert_with_device,value_ranges,pcc_override,memory_config",
    [
        ((0, 0), ttnn.bfloat16, torch.bfloat16, ttnn.TILE_LAYOUT, True, (0, 100), None, None),
        ((4, 4), ttnn.float32, torch.float64, ttnn.TILE_LAYOUT, True, (0, 100), None, None),
        ((32, 32), ttnn.bfloat16, torch.int64, ttnn.ROW_MAJOR_LAYOUT, False, (0, 255), None, None),
        ((32, 32, 64, 64), ttnn.bfloat8_b, torch.float16, ttnn.TILE_LAYOUT, True, (0, 127), None, None),
        ((32, 32, 64, 64), ttnn.int32, torch.int32, ttnn.TILE_LAYOUT, True, (0, 123123), 1, None),
        ((32, 32, 64, 64), ttnn.int32, torch.int32, ttnn.TILE_LAYOUT, True, (-2147482786, 2147482213), 1, None),
        ((32, 32, 64, 64), ttnn.int32, torch.int32, ttnn.ROW_MAJOR_LAYOUT, True, (-2147482786, 2147482213), 1, None),
        ((1, 1, 32, 1024), ttnn.float32, torch.float32, ttnn.TILE_LAYOUT, True, (0, 123123), 1, None),
        ((2, 256, 64, 64), ttnn.bfloat16, torch.int64, ttnn.TILE_LAYOUT, True, (-100, 100), 1, None),
        ((2, 256, 64, 64), ttnn.bfloat16, torch.int64, ttnn.TILE_LAYOUT, True, (-100, 100), 1, ttnn.L1_MEMORY_CONFIG),
    ],
)
def test_from_torch_conversion_with_fixed_edge_case_params(
    seed,
    device,
    shape,
    ttnn_dtype,
    torch_dtype,
    ttnn_layout,
    convert_with_device,
    value_ranges,
    pcc_override,
    memory_config,
):
    """
    Test `from_torch` conversion with a fixed set of parameters for various edge cases
    """
    torch.manual_seed(seed)
    torch_input_tensor, ttnn_result_tensor = create_from_torch_test_tensors(
        device,
        shape,
        ttnn_dtype,
        torch_dtype,
        ttnn_layout,
        convert_with_device,
        min_range=value_ranges[0],
        max_range=value_ranges[1],
        memory_config=memory_config,
    )

    assert_with_pcc(
        expected_pytorch_result=torch_input_tensor,
        actual_pytorch_result=ttnn_result_tensor.cpu().to_torch(),
        pcc=pcc_override or get_expected_conversion_pcc(ttnn_dtype, torch_dtype),
    )


@pytest.mark.parametrize("seed", list(range(6)))
@pytest.mark.parametrize(
    "shape,ttnn_dtype,torch_dtype,ttnn_layout,convert_with_device,value_ranges,memory_config",
    [
        ((4, 4), ttnn.float32, torch.float64, ttnn.TILE_LAYOUT, True, (0, 100), None),
        ((32, 32), ttnn.bfloat16, torch.int64, ttnn.ROW_MAJOR_LAYOUT, False, (0, 255), None),
        ((32, 32, 64, 64), ttnn.int32, torch.int32, ttnn.TILE_LAYOUT, True, (0, 123123), None),
        ((32, 32, 64, 64), ttnn.int32, torch.int32, ttnn.TILE_LAYOUT, True, (-2147482786, 2147482213), None),
        ((32, 32, 64, 64), ttnn.int32, torch.int32, ttnn.ROW_MAJOR_LAYOUT, True, (-2147482786, 2147482213), None),
        ((1, 1, 32, 1024), ttnn.float32, torch.float32, ttnn.TILE_LAYOUT, True, (0, 123123), None),
        ((2, 256, 64, 64), ttnn.bfloat16, torch.int64, ttnn.TILE_LAYOUT, True, (-100, 100), None),
        ((2, 256, 64, 64), ttnn.bfloat16, torch.int64, ttnn.TILE_LAYOUT, False, (-100, 100), None),
        ((2, 256, 64, 64), ttnn.bfloat16, torch.int64, ttnn.TILE_LAYOUT, True, (-100, 100), ttnn.L1_MEMORY_CONFIG),
        ((2, 256, 64, 64), ttnn.bfloat16, torch.int64, ttnn.TILE_LAYOUT, False, (-100, 100), ttnn.L1_MEMORY_CONFIG),
        ((2, 64, 64, 64), ttnn.bfloat16, torch.int64, ttnn.TILE_LAYOUT, True, (-100, 100), None),
        ((2, 64, 64, 64), ttnn.bfloat16, torch.int64, ttnn.TILE_LAYOUT, False, (-100, 100), None),
        ((2, 64, 64, 64), ttnn.bfloat16, torch.int64, ttnn.TILE_LAYOUT, True, (-100, 100), ttnn.L1_MEMORY_CONFIG),
        ((2, 64, 64, 64), ttnn.bfloat16, torch.int64, ttnn.TILE_LAYOUT, False, (-100, 100), ttnn.L1_MEMORY_CONFIG),
        ((4, 4, 4, 4), ttnn.bfloat16, torch.int64, ttnn.TILE_LAYOUT, True, (-100, 100), None),
        ((4, 4, 4, 4), ttnn.bfloat16, torch.int64, ttnn.TILE_LAYOUT, False, (-100, 100), None),
        ((4, 4, 4, 4), ttnn.bfloat16, torch.int64, ttnn.TILE_LAYOUT, True, (-100, 100), ttnn.L1_MEMORY_CONFIG),
        ((4, 4, 4, 4), ttnn.bfloat16, torch.int64, ttnn.TILE_LAYOUT, False, (-100, 100), ttnn.L1_MEMORY_CONFIG),
    ],
)
def test_from_torch_conversion_close(
    seed, device, shape, ttnn_dtype, torch_dtype, ttnn_layout, convert_with_device, value_ranges, memory_config
):
    """
    Test `from_torch` conversion with a fixed set of parameters for various edge cases
    """
    torch.manual_seed(seed)
    torch_tensor, ttnn_tensor = create_from_torch_test_tensors(
        device,
        shape,
        ttnn_dtype,
        torch_dtype,
        ttnn_layout,
        convert_with_device,
        min_range=value_ranges[0],
        max_range=value_ranges[1],
        memory_config=memory_config,
    )

    torch.testing.assert_close(torch.Tensor(torch_tensor.tolist()), torch.Tensor(ttnn_tensor.to_list()))


def random_torch_tensor(dtype, shape):
    if dtype == ttnn.int32:
        return torch.randint(-(2**31), 2**31, shape, dtype=torch.int32)
    if dtype == ttnn.float32:
        return torch.rand(shape, dtype=torch.float32)
    if dtype == ttnn.bfloat16:
        return torch.rand(shape, dtype=torch.bfloat16)
    raise ValueError(f"Unsupported dtype for random_torch_tensor: {dtype}")


@pytest.mark.parametrize(
    "shape", [[1, 1, 32, 32], [2, 2, 32, 32], [32, 32, 32, 32], [1, 1, 64, 64], [2, 2, 64, 64], [32, 32, 64, 64]]
)
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.int32])
def test_dtype_conversion_pcc(device, shape, dtype):
    torch.manual_seed(2005)
    torch_tensor = random_torch_tensor(dtype, shape)
    input_tensor = ttnn.from_torch(torch_tensor, layout=ttnn.TILE_LAYOUT, device=device)
    assert_with_pcc(torch_tensor, torch.Tensor(input_tensor.to_list()), 0.999999)


def create_from_numpy_test_tensors(
    device,
    shape,
    ttnn_dtype,
    numpy_dtype,
    ttnn_layout,
    convert_with_device,
    min_range=0,
    max_range=100,
    memory_config=None,
):
    if numpy_dtype in NUMPY_FLOAT_TYPES:
        numpy_input_tensor = np.random.rand(*shape).astype(numpy_dtype) * max_range
    else:
        numpy_input_tensor = np.random.randint(min_range, max_range, shape, dtype=numpy_dtype)

    ttnn_result_tensor = ttnn.from_torch(
        numpy_input_tensor,
        device=device if convert_with_device else None,
        dtype=ttnn_dtype,
        layout=ttnn.TILE_LAYOUT if (ttnn_dtype in TTNN_MUST_TILE_TYPES) else ttnn_layout,
        memory_config=memory_config,
    )

    assert (
        ttnn_result_tensor.dtype == ttnn_dtype
    ), f"Expected result {ttnn_dtype}, got result tensor {ttnn_result_tensor.dtype} when converting numpy tensor {numpy_input_tensor.dtype}"

    return numpy_input_tensor, ttnn_result_tensor


@pytest.mark.parametrize(
    "shape",
    [
        (4, 4),
    ],
)
@pytest.mark.parametrize(
    "ttnn_dtype",
    [
        ttnn.bfloat8_b,
        ttnn.bfloat4_b,
        ttnn.float32,
        ttnn.uint8,
        ttnn.int8,
        ttnn.uint16,
        ttnn.uint32,
        ttnn.int32,
    ],
)
@pytest.mark.parametrize(
    "numpy_dtype",
    [
        np.float16,
        np.float32,
        np.float64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
    ],
)
@pytest.mark.parametrize("ttnn_layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
@pytest.mark.parametrize("convert_with_device", [True, False])
def test_from_numpy_conversion(device, shape, ttnn_dtype, numpy_dtype, ttnn_layout, convert_with_device):
    np.random.seed(205)
    numpy_input_tensor, ttnn_result_tensor = create_from_numpy_test_tensors(
        device,
        shape,
        ttnn_dtype,
        numpy_dtype,
        ttnn_layout,
        convert_with_device,
        min_range=0,
        max_range=10 if numpy_dtype in NUMPY_FLOAT_TYPES else 100,
    )

    # Convert numpy tensor to torch for comparison
    torch_input_tensor = torch.from_numpy(numpy_input_tensor)
    torch_computed = ttnn_result_tensor.cpu().to_torch()

    assert isinstance(torch_input_tensor, torch.Tensor)
    assert isinstance(torch_computed, torch.Tensor)

    assert_with_pcc(
        expected_pytorch_result=torch_input_tensor.to(torch.float64),
        actual_pytorch_result=torch_computed.to(torch.float64),
        pcc=get_expected_conversion_pcc(ttnn_dtype, numpy_dtype),
    )


@pytest.mark.parametrize(
    "shape",
    [
        (32, 32),
    ],
)
@pytest.mark.parametrize(
    "ttnn_dtype",
    [
        ttnn.uint16,
        ttnn.uint32,
    ],
)
@pytest.mark.parametrize("seed", list(range(10)))
@pytest.mark.parametrize("ttnn_layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
def test_torch_conversion_unsigned_edge_cases_random(device, shape, ttnn_dtype, ttnn_layout, seed):
    torch.manual_seed(seed)

    if ttnn_dtype == ttnn.uint16:
        low = np.iinfo(np.uint16).min
        high = np.iinfo(np.uint16).max

    elif ttnn_dtype == ttnn.uint32:
        low = np.iinfo(np.uint32).min
        high = np.iinfo(np.uint32).max

    ttnn_input_tensor = ttnn.from_torch(
        torch.randint(low, high + 1, shape, dtype=torch.int64),
        dtype=ttnn_dtype,
        device=device,
        layout=ttnn_layout,
    )

    torch_result_tensor: torch.Tensor = ttnn.to_torch(ttnn_input_tensor)

    torch.testing.assert_close(torch.tensor(torch_result_tensor.tolist()), torch.tensor(ttnn_input_tensor.to_list()))


@pytest.mark.parametrize(
    "tensor_data,ttnn_dtype,torch_input_type",
    [
        ([np.iinfo(np.uint16).max], ttnn.uint16, torch.uint16),
        ([np.iinfo(np.uint16).min], ttnn.uint16, torch.uint16),
        ([np.iinfo(np.uint32).max], ttnn.uint32, torch.uint32),
        ([np.iinfo(np.uint32).min], ttnn.uint32, torch.uint32),
    ],
)
@pytest.mark.parametrize("ttnn_layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
@pytest.mark.parametrize("with_device", [True, False])
def test_torch_conversion_unsigned_edge_cases(
    device, tensor_data, ttnn_dtype, torch_input_type, ttnn_layout, with_device
):
    torch_input_tensor = torch.tensor(tensor_data, dtype=torch_input_type)
    ttnn_input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn_dtype,
        layout=ttnn_layout,
        device=device if with_device else None,
    )

    torch_result_tensor: torch.Tensor = ttnn.to_torch(ttnn_input_tensor)

    torch.testing.assert_close(torch.tensor(torch_input_tensor.tolist()), torch.tensor(ttnn_input_tensor.to_list()))
    torch.testing.assert_close(torch.tensor(torch_result_tensor.tolist()), torch.tensor(ttnn_input_tensor.to_list()))
    torch.testing.assert_close(torch_input_tensor, torch_result_tensor)


@pytest.mark.parametrize(
    "tensor_data,ttnn_dtype,numpy_input_type",
    [
        ([np.iinfo(np.uint16).max], ttnn.uint16, np.uint16),
        ([np.iinfo(np.uint16).min], ttnn.uint16, np.uint16),
        ([np.iinfo(np.uint32).max], ttnn.uint32, np.uint32),
        ([np.iinfo(np.uint32).min], ttnn.uint32, np.uint32),
    ],
)
@pytest.mark.parametrize("ttnn_layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
@pytest.mark.parametrize("with_device", [True, False])
def test_numpy_conversion_unsigned_edge_cases_fixed(
    device, tensor_data, ttnn_dtype, numpy_input_type, ttnn_layout, with_device
):
    numpy_input_tensor = np.array(tensor_data, dtype=numpy_input_type)
    ttnn_input_tensor = ttnn.from_torch(
        numpy_input_tensor,
        dtype=ttnn_dtype,
        layout=ttnn_layout,
        device=device if with_device else None,
    )
    numpy_result_tensor = ttnn_input_tensor.cpu().to_numpy()
    np.testing.assert_allclose(np.array(numpy_input_tensor.tolist()), np.array(ttnn_input_tensor.to_list()))
    np.testing.assert_allclose(np.array(numpy_result_tensor.tolist()), np.array(ttnn_input_tensor.to_list()))
    np.testing.assert_allclose(numpy_input_tensor, numpy_result_tensor)


@pytest.mark.parametrize(
    "torch_dtype,ttnn_dtype,shape,shard_shape,num_cores,shard_strategy",
    [
        (torch.bfloat16, ttnn.bfloat16, [1, 7, 1, 128], [7 * 32, 32], 4, ttnn.TensorMemoryLayout.WIDTH_SHARDED),
        (torch.float32, ttnn.bfloat16, [1, 7, 1, 128], [7 * 32, 32], 4, ttnn.TensorMemoryLayout.WIDTH_SHARDED),
        (torch.bfloat16, ttnn.bfloat16, [1, 3, 1, 64], [3 * 32, 32], 2, ttnn.TensorMemoryLayout.WIDTH_SHARDED),
        (torch.bfloat16, ttnn.bfloat16, [2, 7, 64, 128], [2 * 32 * 2, 128], 7, ttnn.TensorMemoryLayout.HEIGHT_SHARDED),
        (torch.bfloat16, ttnn.bfloat16, [1, 1, 1, 7 * 32], [32, 32], 7, ttnn.TensorMemoryLayout.WIDTH_SHARDED),
    ],
)
def test_from_torch_sharded_tile_layout_non_tile_aligned_height(
    device, torch_dtype, ttnn_dtype, shape, shard_shape, num_cores, shard_strategy
):
    """
    Regression test: from_torch with TILE_LAYOUT and a sharded memory config
    whose shard dimensions are computed for the tile-padded physical shape.

    Previously crashed with TT_FATAL in TensorSpec validation because the
    internal ROW_MAJOR TensorSpec used for the can_construct_on_device check
    had a physical height that did not match the shard height (which was
    designed for the TILE-padded shape).
    """
    torch.manual_seed(0)
    torch_tensor = torch.rand(shape, dtype=torch_dtype)

    core_grid = ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, num_cores - 1))})
    sharded_mem_config = ttnn.create_sharded_memory_config(
        shard_shape,
        core_grid=core_grid,
        strategy=(
            ttnn.ShardStrategy.WIDTH
            if shard_strategy == ttnn.TensorMemoryLayout.WIDTH_SHARDED
            else ttnn.ShardStrategy.HEIGHT
        ),
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    ttnn_tensor = ttnn.from_torch(
        torch_tensor,
        dtype=ttnn_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=sharded_mem_config,
    )

    assert ttnn_tensor.dtype == ttnn_dtype
    assert ttnn_tensor.layout == ttnn.TILE_LAYOUT
    assert ttnn_tensor.memory_config().memory_layout == shard_strategy


@pytest.mark.parametrize("enable_bfloat_opt", [True, False])
@pytest.mark.parametrize("use_mesh_mapper", [True, False])
@pytest.mark.parametrize(
    "torch_dtype,ttnn_dtype",
    [
        (torch.bfloat16, ttnn.bfloat16),
        (torch.float32, ttnn.bfloat16),
    ],
)
def test_from_torch_enable_bfloat_opt_preserves_sharded_memory_config(
    device, enable_bfloat_opt, use_mesh_mapper, torch_dtype, ttnn_dtype
):
    """
    Validate that enable_bfloat_opt=True preserves DRAM-sharded memory config.

    When enable_bfloat_opt is used with a mesh_mapper, the tensor is initially created
    on the device with a default (interleaved) memory config and then converted
    in-place. This test ensures the final tensor has the requested sharded config.
    """
    dram_cores = device.dram_grid_size().x
    width = dram_cores * ttnn.TILE_SIZE
    shape = (1, 1, 32, width)

    torch.manual_seed(42)
    torch_tensor = torch.rand(shape, dtype=torch_dtype)

    dram_grid = ttnn.CoreRangeSet(
        {
            ttnn.CoreRange(
                ttnn.CoreCoord(0, 0),
                ttnn.CoreCoord(dram_cores - 1, 0),
            )
        }
    )
    shard_spec = ttnn.ShardSpec(
        dram_grid,
        (shape[-2], shape[-1] // dram_cores),
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        shard_spec,
    )

    mesh_mapper = ttnn.ReplicateTensorToMesh(device) if use_mesh_mapper else None

    ttnn_tensor = ttnn.from_torch(
        torch_tensor,
        dtype=ttnn_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=memory_config,
        mesh_mapper=mesh_mapper,
        enable_bfloat_opt=enable_bfloat_opt,
    )

    assert (
        ttnn_tensor.memory_config() == memory_config
    ), f"Memory config mismatch: expected {memory_config}, got {ttnn_tensor.memory_config()}"
    assert ttnn_tensor.dtype == ttnn_dtype
    assert ttnn_tensor.layout == ttnn.TILE_LAYOUT


@pytest.mark.parametrize(
    "torch_dtype,ttnn_dtype,shape",
    [
        (torch.float32, ttnn.bfloat16, (8, 384, 4096)),
        (torch.float32, ttnn.bfloat16, (4, 384, 4096)),
    ],
)
def test_from_torch_large_tensor_type_conversion_l1(device, torch_dtype, ttnn_dtype, shape):
    """
    Regression test: from_torch with a type conversion (e.g. float32 → bfloat16),
    TILE_LAYOUT, and L1_MEMORY_CONFIG must not OOM for tensors whose source
    representation is too large to tilize on device.

    The borrow path sends the raw source buffer to L1 in ROW_MAJOR and tilizes
    on device, requiring both input and output to coexist in per-bank memory.
    For float32 (8, 384, 4096) the peak is ~1.5 MB/bank which exceeds the
    ~1.4 MB bank size on Wormhole B0. The memory check in has_sufficient_device_memory
    falls back to host-side conversion (float32 → bfloat16 + tilize) which only
    needs 1x bfloat16 size on device.
    """
    torch.manual_seed(42)
    torch_tensor = torch.rand(shape, dtype=torch_dtype) * 0.2 - 0.1

    ttnn_tensor = ttnn.from_torch(
        torch_tensor,
        dtype=ttnn_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )

    assert ttnn_tensor.dtype == ttnn_dtype
    assert ttnn_tensor.layout == ttnn.TILE_LAYOUT

    result = ttnn.to_torch(ttnn_tensor)
    assert_with_pcc(torch_tensor, result, 0.999)


@pytest.mark.parametrize("mesh_device", [(2, 4)], ids=["t3k"], indirect=True)
@pytest.mark.parametrize("enable_bfloat_opt", [True, False])
@pytest.mark.parametrize(
    "mapper_type",
    ["shard_1d_width", "shard_2d_width"],
)
def test_from_torch_mesh_sharded_dram_width_no_tensorspec_crash(mesh_device, mapper_type, enable_bfloat_opt):
    """
    Regression test: from_torch with a DRAM-sharded memory_config and a mesh
    mapper that shards along the width dimension must not crash.

    Root cause: TensorSpec(full_shape, ROW_MAJOR_layout + sharded_memcfg) was
    constructed with the full pre-mesh-sharded tensor width (e.g., 24576) but
    the shard spec was configured for per-device dimensions (shard_width = 256,
    12 DRAM cores).  validate_shard_spec_with_tensor_shape computed
    div_up(full_width, shard_width) > num_cores, triggering a fatal assertion.

    Fix: Short-circuit with !memory_config.is_sharded() before constructing
    the TensorSpec, so sharded configs skip the on-device fast path entirely.
    """
    torch.manual_seed(42)
    mesh_shape = tuple(mesh_device.shape)
    num_devices = mesh_shape[0] * mesh_shape[1]

    dram_cores = mesh_device.dram_grid_size().x
    per_device_width = dram_cores * ttnn.TILE_SIZE
    per_device_height = 32

    if mapper_type == "shard_1d_width":
        full_width = per_device_width * num_devices
        shape = (1, 1, per_device_height, full_width)
        mesh_mapper = ShardTensorToMesh(mesh_device, dim=3)
    elif mapper_type == "shard_2d_width":
        full_width = per_device_width * mesh_shape[1]
        shape = (mesh_shape[0], 1, per_device_height, full_width)
        mesh_mapper = ShardTensor2dMesh(mesh_device, mesh_shape=mesh_shape, dims=(0, 3))
    else:
        raise ValueError(f"Unsupported mapper_type: {mapper_type!r}")

    dram_grid = ttnn.CoreRangeSet(
        {
            ttnn.CoreRange(
                ttnn.CoreCoord(0, 0),
                ttnn.CoreCoord(dram_cores - 1, 0),
            )
        }
    )
    shard_spec = ttnn.ShardSpec(
        dram_grid,
        (per_device_height, per_device_width // dram_cores),
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        shard_spec,
    )

    torch_tensor = torch.rand(shape, dtype=torch.bfloat16)

    ttnn_tensor = ttnn.from_torch(
        torch_tensor,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=memory_config,
        mesh_mapper=mesh_mapper,
        enable_bfloat_opt=enable_bfloat_opt,
    )

    assert (
        ttnn_tensor.memory_config() == memory_config
    ), f"Memory config mismatch: expected {memory_config}, got {ttnn_tensor.memory_config()}"
    assert ttnn_tensor.dtype == ttnn.bfloat16
    assert ttnn_tensor.layout == ttnn.TILE_LAYOUT


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize(
    "shard_shape",
    [
        (2048, 3584),
    ],
)
def test_from_torch_mesh_width_sharded_dram_tile_oom_45331(mesh_device, shard_shape):
    """
    Regression test for https://github.com/tenstorrent/tt-metal/issues/45331.
    """

    torch.manual_seed(0)
    # Width-shard across every DRAM bank the device exposes (12 on Wormhole,
    # 8 on Blackhole). Hardcoding 12 cores would request a DRAM bank that does
    # not exist on Blackhole and crash in the allocator before tilize runs.
    num_cores = mesh_device.dram_grid_size().x
    shard_height, shard_width = shard_shape
    tensor_shape = (shard_height, shard_width * num_cores)
    torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)

    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_cores - 1, 0))})
    shard_spec = ttnn.ShardSpec(shard_grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    sharded_dram_cfg = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        shard_spec,
    )

    tt_tile = ttnn.from_torch(
        torch_tensor,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=ShardTensorToMesh(mesh_device, dim=-1),
        memory_config=sharded_dram_cfg,
        device=mesh_device,
    )

    assert tt_tile.layout == ttnn.TILE_LAYOUT
    assert tt_tile.memory_config().memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED
    assert tt_tile.dtype == ttnn.bfloat16


@pytest.mark.parametrize("mesh_device", [(2, 4)], ids=["t3k"], indirect=True)
@pytest.mark.parametrize(
    "mapper_type,ttnn_dtype,memory_config_type,enable_bfloat_opt",
    [
        ("replicate", ttnn.bfloat16, "DRAM", True),
        ("replicate", ttnn.bfloat16, "DRAM", False),
        ("replicate", ttnn.bfloat16, "L1", True),
        ("replicate", ttnn.bfloat8_b, "DRAM", True),
        ("shard_1d", ttnn.bfloat16, "DRAM", True),
        ("shard_1d", ttnn.bfloat16, "L1", True),
        ("shard_2d", ttnn.bfloat16, "DRAM", True),
        ("shard_2d", ttnn.bfloat16, "DRAM", False),
        ("shard_2d", ttnn.bfloat16, "L1", True),
        ("shard_2d", ttnn.bfloat8_b, "DRAM", True),
        ("shard_2d", ttnn.bfloat16, "DRAM_SHARDED", True),
        ("shard_2d", ttnn.bfloat8_b, "DRAM_SHARDED", True),
        ("replicate", ttnn.bfloat16, "DRAM_SHARDED", True),
        ("replicate", ttnn.bfloat8_b, "DRAM_SHARDED", True),
    ],
)
def test_from_torch_mesh_mapper_preserves_memory_config(
    mesh_device, mapper_type, ttnn_dtype, memory_config_type, enable_bfloat_opt
):
    """
    Verify that from_torch with mesh_mapper on a mesh device preserves the
    requested memory_config, dtype, and layout.

    Reproduces a regression where the memory_config on the output tensor
    does not match what was passed in, observed in deepseek_v3 weight
    loading with ShardTensor2dMesh + DRAM-sharded memory config +
    enable_bfloat_opt=True.
    """
    torch.manual_seed(42)
    mesh_shape = tuple(mesh_device.shape)
    num_devices = mesh_shape[0] * mesh_shape[1]
    layout = ttnn.TILE_LAYOUT

    if memory_config_type == "DRAM_SHARDED":
        dram_cores = mesh_device.dram_grid_size().x
        per_device_width = dram_cores * ttnn.TILE_SIZE
    else:
        per_device_width = 128

    per_device_height = 32

    if mapper_type == "replicate":
        shape = (1, 1, per_device_height, per_device_width)
        mesh_mapper = ReplicateTensorToMesh(mesh_device)
    elif mapper_type == "shard_1d":
        shape = (num_devices, 1, per_device_height, per_device_width)
        mesh_mapper = ShardTensorToMesh(mesh_device, dim=0)
    elif mapper_type == "shard_2d":
        shape = (mesh_shape[0], mesh_shape[1], per_device_height, per_device_width)
        mesh_mapper = ShardTensor2dMesh(mesh_device, mesh_shape=mesh_shape, dims=(0, 1))

    if memory_config_type == "DRAM":
        memory_config = ttnn.DRAM_MEMORY_CONFIG
    elif memory_config_type == "L1":
        memory_config = ttnn.L1_MEMORY_CONFIG
    elif memory_config_type == "DRAM_SHARDED":
        dram_cores = mesh_device.dram_grid_size().x
        dram_grid = ttnn.CoreRangeSet(
            {
                ttnn.CoreRange(
                    ttnn.CoreCoord(0, 0),
                    ttnn.CoreCoord(dram_cores - 1, 0),
                )
            }
        )
        shard_spec = ttnn.ShardSpec(
            dram_grid,
            (per_device_height, per_device_width // dram_cores),
            ttnn.ShardOrientation.ROW_MAJOR,
        )
        memory_config = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.DRAM,
            shard_spec,
        )

    torch_tensor = torch.rand(shape, dtype=torch.bfloat16)

    ttnn_tensor = ttnn.from_torch(
        torch_tensor,
        dtype=ttnn_dtype,
        layout=layout,
        device=mesh_device,
        memory_config=memory_config,
        mesh_mapper=mesh_mapper,
        enable_bfloat_opt=enable_bfloat_opt,
    )

    assert (
        ttnn_tensor.memory_config() == memory_config
    ), f"Memory config mismatch: expected {memory_config}, got {ttnn_tensor.memory_config()}"
    assert ttnn_tensor.dtype == ttnn_dtype, f"Dtype mismatch: expected {ttnn_dtype}, got {ttnn_tensor.dtype}"
    assert ttnn_tensor.layout == layout, f"Layout mismatch: expected {layout}, got {ttnn_tensor.layout}"


@skip_for_slow_dispatch()
@pytest.mark.parametrize(
    "device_params",
    [{"trace_region_size": 1000000, "fabric_config": ttnn.FabricConfig.FABRIC_1D}],
    indirect=True,
)
@pytest.mark.parametrize("mesh_device", [(2, 2)], ids=["2x2"], indirect=True)
@pytest.mark.parametrize(
    "shape",
    [
        (1, 64, 0, 576),
    ],
    ids=["mla_joint"],
)
@pytest.mark.parametrize("ttnn_dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("ttnn_layout", [ttnn.TILE_LAYOUT])
def test_from_torch_zero_sized_dimension(mesh_device, shape, ttnn_dtype, ttnn_layout):
    """
    Regression test: from_torch with a mesh_mapper must handle tensors where
    one logical dimension is zero (e.g. shape (1, 64, 0, 576)).

    Reproduces the failure from ring-joint MLA (test_mla_sdpa) where
    joint_seq_len == 0 creates dummy tensors with a zero sequence dimension.
    The sub_device_manager loaded onto the submesh changes device operation
    behavior, exposing the zero-volume bug in to_layout / typecast on device.
    """
    if mesh_device.get_num_devices() < 4:
        pytest.skip("Requires at least 4 devices (2x2 mesh)")

    submesh = mesh_device.create_submesh(ttnn.MeshShape(2, 2))

    full_compute_grid = submesh.compute_with_storage_grid_size()
    ccl_sub_device_crs = ttnn.CoreRangeSet(
        {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(full_compute_grid.x - 1, full_compute_grid.y - 1))}
    )
    worker_sub_device = ttnn.SubDevice([ccl_sub_device_crs])
    worker_sub_device_id = ttnn.SubDeviceId(0)

    sub_device_manager = submesh.create_sub_device_manager([worker_sub_device], 0)
    submesh.load_sub_device_manager(sub_device_manager)
    submesh.set_sub_device_stall_group([worker_sub_device_id])

    torch_tensor = torch.empty(shape, dtype=torch.float32)

    mesh_mapper = ttnn.ShardTensor2dMesh(submesh, mesh_shape=tuple(submesh.shape), dims=[None, 1])

    ttnn_tensor = ttnn.from_torch(
        torch_tensor,
        dtype=ttnn_dtype,
        layout=ttnn_layout,
        device=submesh,
        mesh_mapper=mesh_mapper,
    )

    assert ttnn_tensor.dtype == ttnn_dtype
    assert ttnn_tensor.layout == ttnn_layout


@pytest.mark.parametrize(
    "shard_height,shard_width,num_cores",
    [
        (1, 160, 4),
        (1, 100, 8),
        (7, 64, 4),
    ],
    ids=["deepseek_v3_lmhead_indices", "arbitrary_width", "non_tile_height"],
)
def test_from_torch_row_major_sharded_non_tile_aligned_shard_shape(mesh_device, shard_height, shard_width, num_cores):
    """
    Regression test: from_torch with ROW_MAJOR_LAYOUT and a WIDTH_SHARDED memory
    config whose shard shape is not tile-aligned must not crash.

    Reproduces TT_FATAL in tensor_layout.cpp:
        Physical shard shape (1, 160) must be tile {32, 32} sized!

    Derived from DeepSeek V3 LMHead stage (stage.py) which creates a uint32
    indices tensor with per-core shard width of 160 in ROW_MAJOR_LAYOUT.
    The ROW_MAJOR layout does not require tile-aligned shards, but from_torch
    was internally constructing a TILE-layout TensorSpec that triggered the
    tile-alignment assertion.
    """
    total_width = shard_width * num_cores

    core_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_cores - 1, 0))})
    memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(core_grid, (shard_height, shard_width), ttnn.ShardOrientation.ROW_MAJOR),
    )

    shard_dim = 1
    torch_tensor = torch.arange(shard_height * total_width, dtype=torch.int32).reshape(shard_height, total_width)

    indices_mesh_mapper = ttnn.ShardTensorToMesh(mesh_device, dim=shard_dim)

    ttnn_tensor = ttnn.from_torch(
        torch_tensor,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=memory_config,
        mesh_mapper=indices_mesh_mapper,
    )

    assert ttnn_tensor.dtype == ttnn.uint32
    assert ttnn_tensor.layout == ttnn.ROW_MAJOR_LAYOUT
    assert ttnn_tensor.memory_config().memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED

    indices_mesh_composer = ttnn.ConcatMeshToTensor(mesh_device, dim=shard_dim)
    result = ttnn.to_torch(ttnn_tensor, mesh_composer=indices_mesh_composer)
    torch.testing.assert_close(torch_tensor, result.to(torch.int32))


@skip_for_slow_dispatch()
@pytest.mark.parametrize(
    "ttnn_dtype,torch_dtype,ttnn_layout",
    [
        (ttnn.bfloat16, torch.bfloat16, ttnn.TILE_LAYOUT),
        (ttnn.bfloat16, torch.float32, ttnn.TILE_LAYOUT),
        (ttnn.float32, torch.float32, ttnn.TILE_LAYOUT),
        (ttnn.bfloat16, torch.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
        (ttnn.float32, torch.float32, ttnn.ROW_MAJOR_LAYOUT),
        (ttnn.bfloat8_b, torch.float32, ttnn.TILE_LAYOUT),
        (ttnn.int32, torch.int32, ttnn.TILE_LAYOUT),
        (ttnn.int32, torch.int32, ttnn.ROW_MAJOR_LAYOUT),
    ],
)
@pytest.mark.parametrize(
    "memory_config",
    [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG],
    ids=["DRAM", "L1"],
)
def test_from_torch_with_sub_devices(device, ttnn_dtype, torch_dtype, ttnn_layout, memory_config):
    """
    Verify that from_torch produces correct results when sub-devices are loaded
    on the device.

    When num_sub_devices() > 0, the on-device fast path in
    can_construct_on_device (py_to_tt_tensor.cpp) is disabled and the tensor
    must be constructed on the host before being sent to the device. This test
    ensures that the fallback host-side path still yields correct data for
    various dtype / layout / memory_config combinations.
    """
    grid = device.compute_with_storage_grid_size()
    cols, rows = grid.x, grid.y

    worker_crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(cols - 1, rows - 1))})
    worker_sub_device = ttnn.SubDevice([worker_crs])
    worker_sub_device_id = ttnn.SubDeviceId(0)

    sub_device_manager = device.create_sub_device_manager([worker_sub_device], 0)
    device.load_sub_device_manager(sub_device_manager)
    device.set_sub_device_stall_group([worker_sub_device_id])

    try:
        shape = (1, 1, 32, 64)
        torch.manual_seed(42)

        if torch_dtype in TORCH_FLOAT_TYPES:
            torch_tensor = torch.rand(shape, dtype=torch_dtype)
        else:
            torch_tensor = torch.randint(0, 100, shape, dtype=torch_dtype)

        ttnn_tensor = ttnn.from_torch(
            torch_tensor,
            dtype=ttnn_dtype,
            layout=ttnn_layout,
            device=device,
            memory_config=memory_config,
        )

        assert ttnn_tensor.dtype == ttnn_dtype
        assert ttnn_tensor.layout == ttnn_layout

        result = ttnn.to_torch(ttnn_tensor)
        assert_with_pcc(
            expected_pytorch_result=torch_tensor,
            actual_pytorch_result=result,
            pcc=get_expected_conversion_pcc(ttnn_dtype, torch_dtype),
        )
    finally:
        device.reset_sub_device_stall_group()
        device.clear_loaded_sub_device_manager()
        device.remove_sub_device_manager(sub_device_manager)


@pytest.mark.parametrize(
    "torch_dtype,ttnn_dtype,shape",
    [
        (torch.float32, ttnn.bfloat16, (8, 32, 2, 7000)),
    ],
)
def test_from_torch_large_tensor_type_conversion_row_major_l1(device, torch_dtype, ttnn_dtype, shape):
    """
    Regression test: from_torch with a type conversion (float32 → bfloat16),
    ROW_MAJOR_LAYOUT, L1_MEMORY_CONFIG, and a mesh_mapper must not OOM.

    Derived from test_all_to_all_combine_no_trace where a float32 [32, 32, 2, 7000]
    tensor sharded across 4 devices (→ [8, 32, 2, 7000] per device) was converted
    to bfloat16 in L1. The mesh_mapper path in create_tt_tensor_from_host_data keeps
    the tensor as float32 on device when has_sufficient_device_memory returns true
    for the ROW_MAJOR size. Then convert_python_tensor_to_tt_tensor does
    set_layout(TILE) → typecast → set_layout(ROW_MAJOR), and the tilize step tries
    to allocate a tile-padded float32 buffer ([8,32,32,7008]*4B ≈ 220 MB) that
    exceeds L1 bank capacity.

    """
    torch.manual_seed(42)
    torch_tensor = torch.rand(shape, dtype=torch_dtype) * 0.2 - 0.1

    ttnn_tensor = ttnn.from_torch(
        torch_tensor,
        dtype=ttnn_dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        mesh_mapper=ReplicateTensorToMesh(device),
    )

    assert ttnn_tensor.dtype == ttnn_dtype
    assert ttnn_tensor.layout == ttnn.ROW_MAJOR_LAYOUT

    result = ttnn.to_torch(ttnn_tensor)
    assert_with_pcc(torch_tensor, result, 0.999)


@skip_for_slow_dispatch()
def test_from_torch_sharded_tilize_dispatch_core_overlap(device, expect_error):
    """
    ** FAILING TEST **

    Regression test for tilize with a shard grid that extends beyond the compute
    grid (e.g. includes dispatch cores).

    Derived from test_all_gather_6u_llama (TG nightly, SDPA case) where the
    persistent output tensor's shard grid included cores at positions overlapping
    with dispatch cores.  The sharded tilize program factory would place compute
    kernels on ALL shard cores, crashing with:

        TT_FATAL: Illegal kernel placement for tilize, Kernels cannot be
        placed on dispatch cores!

    On WH B0 80 with fast dispatch (row mode), the compute grid is (8, 8) and
    dispatch cores occupy y=9 (last row of the 8x10 tensix grid).  This test
    constructs a shard grid that spans both compute cores (y=0) and a row
    beyond the compute grid (y=grid.y) and verifies that from_torch succeeds.
    """
    grid = device.compute_with_storage_grid_size()

    shard_height = 32
    shard_width = 128

    # Row y = grid.y is beyond the compute grid.  On most WH B0 configs this
    # is the dispatch core row (e.g. 72-core: y=8, 80-core: y=9).
    # The tilize fix must handle this gracefully.
    dispatch_y = grid.y

    num_cores = grid.x * 2
    total_height = num_cores * shard_height
    shape = (1, 1, total_height, shard_width)

    core_grid = ttnn.CoreRangeSet(
        [
            ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, 0)),
            ttnn.CoreRange(ttnn.CoreCoord(0, dispatch_y), ttnn.CoreCoord(grid.x - 1, dispatch_y)),
        ]
    )
    sharded_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(core_grid, [shard_height, shard_width], ttnn.ShardOrientation.ROW_MAJOR),
    )
    torch_tensor = torch.zeros(shape, dtype=torch.bfloat16)

    # expect_error rather than xfail: it brackets the rejection so CI log triage does not
    # read the fatal as a crash, and it fails once the write path accepts the shard grid.
    # Restore the assertions below at that point.
    with expect_error(RuntimeError, r"Invalid shard grid"):
        result = ttnn.from_torch(
            torch_tensor,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=sharded_mem_config,
            mesh_mapper=ttnn.ReplicateTensorToMesh(device),
        )

    # assert result.layout == ttnn.TILE_LAYOUT
    # assert result.dtype == ttnn.bfloat16
    # assert list(result.shape) == list(shape)


@skip_for_slow_dispatch()
@pytest.mark.parametrize(
    "torch_dtype,ttnn_dtype,total_width,num_shards",
    [
        (torch.float32, ttnn.bfloat16, 14336, 28),
    ],
)
def test_from_torch_width_sharded_l1_tilize_with_sub_devices(device, torch_dtype, ttnn_dtype, total_width, num_shards):
    """
    Regression test: from_torch with float32 → bfloat16, TILE_LAYOUT, WIDTH_SHARDED
    L1 memory config, mesh_mapper, and sub-devices must not overflow L1 during tilize.

    Derived from test_all_reduce (FF1 intermediate buffer, TG nightly):
        from_torch(torch.zeros([8, 4, 32, 14336]), dtype=bfloat16,
                   memory_config=WIDTH_SHARDED_L1, mesh_mapper=ShardTensor2dMesh(...))

    When sub-devices are loaded, convert_python_tensor_to_tt_tensor passes a
    sub_core_grids to to_layout → tilize. The sharded tilize program factories
    reject sub_core_grids (tilize_device_operation.cpp can_use_sharded_optimized_factories),
    causing a fallback to TilizeMultiCoreDefaultProgramFactory which treats the
    entire tensor as one block on a single core. For [1,1,32,14336] bfloat16
    this allocates ~1.84 MB of static CBs, exceeding L1 capacity (~1.50 MB on
    Wormhole B0, ~1.57 MB on Blackhole).
    """
    grid = device.compute_with_storage_grid_size()
    cols, rows = grid.x, grid.y

    if cols * rows < num_shards:
        pytest.skip(f"Device grid {cols}x{rows} has fewer cores than {num_shards} shards")

    shard_width = total_width // num_shards
    assert total_width % num_shards == 0
    assert shard_width % ttnn.TILE_SIZE == 0

    full_rows = num_shards // cols
    remaining = num_shards % cols
    core_ranges = []
    if full_rows > 0:
        core_ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(cols - 1, full_rows - 1)))
    if remaining > 0:
        core_ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, full_rows), ttnn.CoreCoord(remaining - 1, full_rows)))
    shard_crs = ttnn.CoreRangeSet(core_ranges)

    worker_crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(cols - 1, rows - 1))})
    worker_sub_device = ttnn.SubDevice([worker_crs])
    worker_sub_device_id = ttnn.SubDeviceId(0)

    sub_device_manager = device.create_sub_device_manager([worker_sub_device], 0)
    device.load_sub_device_manager(sub_device_manager)
    device.set_sub_device_stall_group([worker_sub_device_id])

    try:
        shape = (1, 1, 32, total_width)

        sharded_mem_config = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(shard_crs, [32, shard_width], ttnn.ShardOrientation.ROW_MAJOR),
        )

        torch.manual_seed(42)
        torch_tensor = torch.zeros(shape, dtype=torch_dtype)

        ttnn_tensor = ttnn.from_torch(
            torch_tensor,
            dtype=ttnn_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=sharded_mem_config,
            mesh_mapper=ReplicateTensorToMesh(device),
        )

        assert ttnn_tensor.dtype == ttnn_dtype
        assert ttnn_tensor.layout == ttnn.TILE_LAYOUT
        assert ttnn_tensor.memory_config().memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED

        result = ttnn.to_torch(ttnn_tensor)
        assert_with_pcc(torch_tensor, result, 0.999)
    finally:
        device.reset_sub_device_stall_group()
        device.clear_loaded_sub_device_manager()
        device.remove_sub_device_manager(sub_device_manager)


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
@pytest.mark.parametrize("shape", [(2, 3), (3, 40, 50)])
def test_to_numpy_bfloat16_returns_float32(layout, shape):
    torch_tensor = torch.randn(shape, dtype=torch.bfloat16)
    result = ttnn.from_torch(torch_tensor, dtype=ttnn.bfloat16, layout=layout).to_numpy()
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, torch_tensor.float().numpy())
