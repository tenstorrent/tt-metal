# SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import contextlib
import math
import os
import pathlib
import threading
import uuid
from typing import Callable, Dict, List, Optional, Tuple, Union

import ttnn.decorators
from loguru import logger

import ttnn
from ttnn.operations.golden_common import golden_to_output_dtype


def _validate_file_extension(file_name: pathlib.Path):
    if not str(file_name).endswith(".tensorbin"):
        raise RuntimeError(f"File {file_name} must have .tensorbin extension")


def _golden_function(input_tensor: ttnn.Tensor, slices):
    output_tensor = input_tensor[slices]
    if output_tensor.ndim == 0:
        raise RuntimeError("ttnn.Tensor.__getitem__: cannot return a scalar!")
    return output_tensor


def _host_slice_with_unpad(input_tensor: ttnn.Tensor, begins, ends) -> ttnn.Tensor:
    """Hacky fallback to old `unpad` methods for host based accessing"""

    working_tensor = ttnn.to_layout(input_tensor, ttnn.ROW_MAJOR_LAYOUT).unpad(begins, ends)
    working_tensor = ttnn.view(working_tensor, [e - b for e, b in zip(ends, begins)])
    return ttnn.to_layout(working_tensor, input_tensor.get_layout())


@ttnn.register_python_operation(
    name="ttnn.Tensor.__getitem__",
    is_method=True,
    golden_function=_golden_function,
)
def __getitem__(input_tensor: ttnn.Tensor, slices) -> ttnn.Tensor:
    """
    Mimics PyTorch-style indexing for ttnn.Tensor using ttnn.slice and ttnn.squeeze.
    """

    # Gather some basic info
    input_rank = len(input_tensor.shape)
    shape = input_tensor.shape  # logical shape; the stop clamp below relies on this being logical, not padded

    # 1) Normalize slices into a tuple.
    #    e.g. if user wrote a[3], slices is just int(3), so wrap it into (3,).
    #    or if user wrote a[2:5], slices is slice(2,5).
    if isinstance(slices, (int, slice, type(...))):
        slices = (slices,)
    else:
        # ensure it's a tuple in case user wrote something like a[1, 2:5, ...]
        slices = tuple(slices)

    # 2) Expand any bare Ellipsis into enough slice(None) to fill out to input_rank.
    #    But we have to do this carefully in the presence of other slices.
    #    We'll do it in two passes:
    #      - first copy slices to a “normalized_slices”, remembering where Ellipsis is
    #      - then replace the Ellipsis with however many slice(None) are needed
    normalized_slices = []
    ellipsis_found = False

    for s in slices:
        if s is Ellipsis:
            if ellipsis_found:
                raise ValueError("Only one ellipsis ('...') is allowed in a slice.")
            # We'll deal with actually expanding it after this loop.
            ellipsis_found = True
            normalized_slices.append(Ellipsis)
        else:
            normalized_slices.append(s)

    # If there's exactly one Ellipsis, expand it
    if ellipsis_found:
        ellipsis_index = normalized_slices.index(Ellipsis)
        # Number of slices ignoring the Ellipsis
        num_slices_no_ellipsis = len(normalized_slices) - 1
        # How many dimensions are “missing”
        num_missing = input_rank - num_slices_no_ellipsis
        if num_missing < 0:
            raise IndexError(f"Too many indices for tensor of dimension {input_rank}")

        # Remove the Ellipsis placeholder
        del normalized_slices[ellipsis_index]
        # Insert slice(None) for however many dims are missing
        for _ in range(num_missing):
            normalized_slices.insert(ellipsis_index, slice(None, None, None))

    # If there was no Ellipsis and we still have fewer slices than rank, pad with slice(None)
    while len(normalized_slices) < input_rank:
        normalized_slices.append(slice(None, None, None))

    # Now if we have more slices than the rank, that’s an error
    if len(normalized_slices) > input_rank:
        raise IndexError(f"Too many indices for tensor of dimension {input_rank}")

    # 3) Convert everything into slice objects (including integer indices),
    #    and record which dimensions we’ll need to squeeze out (integer-indexed dims).
    final_slices = []
    singled_out_dims = []  # dims where user gave an integer index

    for dim_idx, s in enumerate(normalized_slices):
        if isinstance(s, int):
            # Negative index => convert as in python: s + size if s < 0
            idx = s if s >= 0 else (s + shape[dim_idx])
            if not 0 <= idx < shape[dim_idx]:
                raise IndexError(
                    f"Index {s} (converted to {idx}) is out of bounds "
                    f"for dimension {dim_idx} of size {shape[dim_idx]}"
                )
            final_slices.append(slice(idx, idx + 1, 1))
            singled_out_dims.append(dim_idx)
        elif isinstance(s, slice):
            # We mimic Python negative slicing for start/stop
            start, stop, step = s.start, s.stop, s.step

            # default values
            if start is None:
                start = 0
            if stop is None:
                stop = shape[dim_idx]
            if step is None:
                step = 1
            elif step == 0:
                raise ValueError("slice step cannot be zero")
            elif step < 0:
                raise ValueError("step must be greater than zero")

            # Normalize start/stop like torch for step > 0: wrap a negative once, then clamp to
            # [0, size] so a stop past the logical size returns data, not tile padding.
            size = shape[dim_idx]
            if start < 0:
                start += size
            start = max(0, min(start, size))
            if stop < 0:
                stop += size
            stop = max(0, min(stop, size))
            # torch yields an empty slice when stop < start; ttnn.slice rejects end < begin, so lift stop to start.
            stop = max(stop, start)

            final_slices.append(slice(start, stop, step))
        else:
            raise TypeError(f"Invalid slice type: {s}")

    # 4) Prepare the lists for ttnn.slice
    slice_start = []
    slice_end = []
    slice_step = []

    for dim_idx, sl in enumerate(final_slices):
        # No further negative indexing needed: we already converted above
        slice_start.append(sl.start)
        slice_end.append(sl.stop)
        slice_step.append(sl.step)

    # 5) Perform the slicing
    if ttnn.is_tensor_storage_on_device(input_tensor):
        output = ttnn.slice(input_tensor, slice_start, slice_end, slice_step)
    else:
        if not all([s == 1 for s in slice_step]):
            raise RuntimeError("Host tensors cannot be accessed with non-unit stride")
        output = _host_slice_with_unpad(input_tensor, slice_start, slice_end)

    # 6) Squeeze out all dimensions that were indexed by an integer.
    #    We do this from left to right, adjusting each subsequent dimension index
    #    or do it from right to left so we don't need to adjust. Either approach works
    #    if we’re careful. The simplest is ascending order with a small counter.
    shift = 0
    for original_dim in sorted(singled_out_dims):
        # after removing 'shift' dims, the current dim is (original_dim - shift)
        squeeze_dim = original_dim - shift
        # Squeeze only if that dim is actually size 1 after slicing
        output = ttnn.squeeze(output, squeeze_dim)
        shift += 1

    return output


def _preprocess_shape(input_shape, shape):
    if isinstance(shape, tuple):
        if not (0 <= shape.count(-1) <= 1):
            raise RuntimeError("Shape cannot have more than 1 elements that is set to -1!")

        volume = math.prod(input_shape)
        new_volume = math.prod(shape)
        if new_volume < 0:
            index_of_negative_1 = shape.index(-1)
            shape = list(shape)
            shape[index_of_negative_1] = volume // (-new_volume)
            shape = tuple(shape)
        shape = ttnn.Shape(shape)
    return shape


def _preprocess_golden_function_inputs(args, kwargs):
    input_tensor, args, kwargs = ttnn.reflection.pop_argument("input_tensor", args, kwargs)
    shape, args, kwargs = ttnn.reflection.pop_argument("shape", args, kwargs)
    shape = _preprocess_shape(input_tensor.shape, shape)
    input_tensor = input_tensor.reshape(input_tensor.padded_shape)
    return (ttnn.to_torch(input_tensor), tuple(shape), *args), kwargs


def _golden_function(input_tensor, shape: Union[ttnn.Shape, Tuple[int, ...]]) -> ttnn.Tensor:
    return input_tensor.reshape(shape).contiguous().clone()


def _postprocess_golden_function_outputs(output, args, kwargs):
    tensor = ttnn.decorators.default_postprocess_golden_function_outputs(output, args, kwargs)

    input_tensor, args, kwargs = ttnn.reflection.pop_argument("input_tensor", args, kwargs)
    shape, args, kwargs = ttnn.reflection.pop_argument("shape", args, kwargs)
    shape = _preprocess_shape(input_tensor.shape, shape)

    if tensor.layout == ttnn.TILE_LAYOUT:
        *_, height, width = shape
        if height % ttnn.TILE_SIZE != 0 or width % ttnn.TILE_SIZE != 0:
            raise RuntimeError(
                "ttnn.reshape: cannot reshape a tensor with TILE_LAYOUT to a shape that is not a multiple of TILE_SIZE on height and width!"
            )

    tensor = ttnn.reshape(tensor, shape)

    return tensor


doc = r"""
reshape(input_tensor: ttnn.Tensor, shape: Union[Shape, Tuple[int, ...]]) -> ttnn.Tensor

Reshape :attr:`input_tensor` into :attr:`shape`.

Args:
    * :attr:`input_tensor`: the input tensor
    * :attr:`shape`: the desired shape.

Example::

    >>> tensor = ttnn.to_device(ttnn.from_torch(torch.zeros((64, 32), dtype=torch.bfloat16)), device)
    >>> output = ttnn.reshape(tensor, (32, 64))
    >>> print(output.shape)
    ttnn.Shape([32, 64])

"""
ttnn.attach_golden_function(ttnn.reshape, golden_function=_golden_function)


def _golden_function_unsqueeze_to_4d(input_tensor):
    # Match Shape.to_rank(4): left-pad the logical shape with 1s up to rank 4.
    shape = list(input_tensor.shape)
    while len(shape) < 4:
        shape.insert(0, 1)
    return input_tensor.reshape(shape)


# TODO(arakhmati): remove this once underlying C++ code can handle non-4D shapes
ttnn.register_python_operation(name="ttnn.unsqueeze_to_4D")(ttnn._ttnn.operations.core.unsqueeze_to_4D)
ttnn.attach_golden_function(ttnn.unsqueeze_to_4D, golden_function=_golden_function_unsqueeze_to_4d)


def _golden_function_from_torch(input_tensor, dtype=None, *, spec=None, layout=None, col_tilize=False, **_):
    if input_tensor is None:
        return None

    import torch

    if col_tilize:
        # Column tilization stores the transposed matrix, so the result has its last two dimensions swapped.
        input_tensor = input_tensor.transpose(-2, -1).contiguous()

    target_dtype = spec.dtype if spec is not None else dtype
    if target_dtype is None:
        return input_tensor

    # Host float-to-uint16 conversion truncates and clamps, unlike PyTorch's direct unsigned cast.
    if isinstance(input_tensor, torch.Tensor) and input_tensor.is_floating_point() and target_dtype == ttnn.uint16:
        return torch.clamp(input_tensor.to(torch.int32), min=0, max=65535).to(torch.uint16)

    if target_dtype == ttnn.fp8_e4m3:
        # Match FP8 storage quantization while keeping the golden exportable as torch.float32.
        return input_tensor.to(torch.float8_e4m3fn).to(torch.float32)

    if target_dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b) or ttnn.is_mx_dtype(target_dtype):
        # Round-trip block floats and MX through host packing so the golden includes their quantization.
        target_layout = spec.layout if spec is not None else layout
        target_layout = target_layout or ttnn.TILE_LAYOUT
        return ttnn.Tensor(tensor=input_tensor, data_type=target_dtype, layout=target_layout).to_torch()

    # Mirror explicit TT dtype conversion so the golden matches values stored by from_torch.
    return input_tensor.to(ttnn.ttnn_dtype_to_torch_dtype(target_dtype))


@ttnn.register_python_operation(name="ttnn.from_torch", golden_function=_golden_function_from_torch)
def from_torch(
    tensor: Optional["torch.Tensor"],
    dtype: Optional[ttnn.DataType] = None,
    *,
    spec: Optional[ttnn.TensorSpec] = None,
    tile: Optional[ttnn.Tile] = None,
    pad_value: Optional[float] = None,
    layout: Optional[ttnn.Layout] = None,
    device: Optional[ttnn.MeshDevice] = None,
    memory_config: Optional[ttnn.MemoryConfig] = None,
    mesh_mapper: Optional[ttnn.CppTensorToMesh | ttnn.ReplicateTensorToMeshWrapper] = None,
    cq_id: Optional[int] = None,
    preserve_nan_values: bool = False,
    col_tilize: bool = False,
    enable_bfloat_opt: bool = False,
) -> Optional[ttnn.Tensor]:
    """
    Converts the `torch.Tensor` tensor into a `ttnn.Tensor`. If `tensor` is `None`, the function returns `None`.

    For bfloat8_b or bfloat4_b format, the function itself is called twice,
    first call runs in bfloat16 format, and calls to_layout to convert from row_major layout to tile layout (for padding purpose in case input
    is not tile padded). Second call runs in desired format and does not call to_layout for bfloat8_b or bfloat4_b as we now convert
    to tile layout during tensor creation (ttnn.Tensor).

    Args:
        tensor (torch.Tensor | None): the input tensor. If `tensor` is `None`, the function returns `None`.
        dtype (ttnn.DataType, optional): the desired `ttnn` data type. Defaults to `None`.

    Keyword Args:
        spec (ttnn.TensorSpec, optional): the desired `ttnn` tensor spec. Defaults to `None`.
        tile (ttnn.Tile, optional): the desired tiling configuration for the tensor. Defaults to `None`.
        pad_value (float, optional): the desired padding value for tiling. Only used if `layout` is `TILE_LAYOUT`. Defaults to `None`.
        layout (ttnn.Layout, optional): the desired `ttnn` layout. Defaults to `ttnn.ROW_MAJOR_LAYOUT`.
        device (ttnn.MeshDevice, optional): the desired `ttnn` device. Defaults to `None`.
        memory_config (ttnn.MemoryConfig, optional): The desired `ttnn` memory configuration. Defaults to `None`.
        mesh_mapper (ttnn.TensorToMesh, optional): The desired `ttnn` mesh mapper. Defaults to `None`.
        cq_id (int, optional): The command queue ID to use. Defaults to `0`.
        col_tilize (bool, optional): If True, transpose the last two dimensions of the tensor in host
            memory (float32) before BFP tile encoding.  In BFP format one exponent byte is shared
            across 16 consecutive datums within a tile face row; transposing before packing redirects
            that sharing onto the column dimension of the original tensor.  The returned tensor has
            shape (..., N, K) instead of (..., K, N).  This transpose is applied to the raw float32
            host data and is unrelated to Tile-level transpose flags (transpose_within_face /
            transpose_of_faces).  Requires dtype bfloat8_b or bfloat4_b, tensor.ndim >= 2, spec=None.
            Defaults to `False`.
        enable_bfloat_opt (bool, optional): If True, use a fast bf4/8 dtype conversion on the device, but with precision loss due to hw rounding rules. Defaults to `False`.

    Returns:
        ttnn.Tensor | None: A `ttnn.Tensor` created from the input `torch.Tensor`, or `None` if `tensor` is `None`.
    """

    if tensor is None:
        return None

    if col_tilize:
        if spec is not None:
            raise RuntimeError("ttnn.from_torch: col_tilize=True is not supported with spec")
        if dtype not in (ttnn.bfloat8_b, ttnn.bfloat4_b):
            raise RuntimeError("ttnn.from_torch: col_tilize=True requires BFP dtype (bfloat8_b or bfloat4_b)")
        if tensor.ndim < 2:
            raise RuntimeError("ttnn.from_torch: col_tilize=True requires tensor.ndim >= 2")
        if layout is not None and layout is not ttnn.TILE_LAYOUT:
            raise RuntimeError("ttnn.from_torch: col_tilize=True requires layout to be None or ttnn.TILE_LAYOUT")

    if spec is not None:
        if spec.shape != tensor.shape:
            raise RuntimeError(
                f"ttnn.from_torch: spec shape {spec.shape} must be the same as tensor shape {tensor.shape}"
            )
        if dtype is not None:
            raise RuntimeError("ttnn.from_torch: dtype must be None when spec is specified")
        if layout is not None:
            raise RuntimeError("ttnn.from_torch: layout must be None when spec is specified")
        if memory_config is not None:
            raise RuntimeError("ttnn.from_torch: memory_config must be None when spec is specified")
        if tile is not None:
            raise RuntimeError("ttnn.from_torch: tile must be None when spec is specified")

        dtype = spec.dtype
        layout = spec.layout
        memory_config = spec.memory_config
        tile = spec.tile

    if memory_config is not None and memory_config.is_sharded():
        if memory_config.shard_spec is None and memory_config.nd_shard_spec is None:
            raise RuntimeError("ttnn.from_torch: Shard spec must not be None for sharded tensors")

    import torch
    import numpy as np

    if isinstance(tensor, np.ndarray):
        # We use bf16 as an intermediate type between types unsupported by ttnn (e.g., int64)
        # and types unsupported by Torch/NumPy (e.g., bfloat8).
        # This allows type conversion: int64 -> bf16 -> bf8/4.
        # NumPy does not support bfloat16, so we use a Torch tensor instead.
        # float32 as an intermediate type is not used due to limited amount of L1 memory.
        tensor = torch.from_numpy(tensor)

    if isinstance(tensor, torch.Tensor) and type(tensor) is not torch.Tensor:
        # nanobind picks its torch importer by type(tensor).__module__ starting with "torch", so a subclass defined
        # elsewhere (ttnn.torch_tracer.TracedTorchTensor, model-side wrappers) is not converted and fails to import.
        tensor = tensor.as_subclass(torch.Tensor)

    # FP8_E4M3 host-side construction is narrowed to float32 input only. The FLOAT32 -> FP8_E4M3
    # path is wired up in transform_buffers via static_cast<float8_e4m3>; other source dtypes
    # either fail at the dlpack importer (torch.float8_e4m3fn, code 10 not yet handled) or hit
    # "FP8_E4M3 cross-type conversion is only supported to/from FLOAT32" deeper in to_dtype.
    # The float32 path is supported for unit tests.
    fp8_target = dtype == ttnn.DataType.FP8_E4M3 or (spec is not None and spec.dtype == ttnn.DataType.FP8_E4M3)
    if fp8_target and tensor.dtype != torch.float32:
        raise RuntimeError(
            f"ttnn.from_torch: source dtype {tensor.dtype} is not supported when target is "
            "ttnn.fp8_e4m3; only float32 input is supported. Cast to torch.float32 first."
        )

    return ttnn.Tensor(
        tensor=tensor,
        data_type=dtype,
        device=device,
        layout=layout,
        mem_config=memory_config,
        tile=tile,
        cq_id=cq_id,
        pad_value=pad_value,
        mesh_mapper=mesh_mapper.unwrap() if isinstance(mesh_mapper, ttnn.ReplicateTensorToMeshWrapper) else mesh_mapper,
        preserve_nan_values=preserve_nan_values,
        col_tilize=col_tilize,
        enable_bfloat_opt=enable_bfloat_opt,
    )


def _golden_function(tensor, dtype=None, *, torch_rank=None, **kwargs):
    if torch_rank is not None:
        while len(tensor.shape) > torch_rank:
            if tensor.shape[0] != 1:
                raise RuntimeError("ttnn: Unable to squeeze to desired rank!")
            tensor = tensor.squeeze(0)
    return tensor.to(dtype) if dtype is not None else tensor


@ttnn.register_python_operation(name="ttnn.to_torch", golden_function=_golden_function)
def to_torch(
    tensor: ttnn.Tensor,
    dtype: Optional["torch.dtype"] = None,
    *,
    torch_rank: Optional[int] = None,
    mesh_composer: Optional[ttnn.CppMeshToTensor] = None,
    device: Optional[ttnn.MeshDevice] = None,
    cq_id: Optional[int] = None,
) -> "torch.Tensor":
    """
    Converts the `ttnn.Tensor` tensor into a `torch.Tensor`. It does not call to_layout for bfloat8_b or bfloat4_b as we now convert
    to tile layout during tensor.to_torch().

    Args:
        tensor (ttnn.Tensor): the input tensor.
        dtype (torch.dtype, optional): the desired `torch` data type of returned tensor. Defaults to `None`.

    Keyword Args:
        torch_rank (int, optional): Desired rank of the `torch.Tensor`. Defaults to `None`.
            Will use `torch.squeeze` operation to remove dimensions until the desired rank is reached. If not possible, the operation will raise an error.
        mesh_composer (ttnn.CppMeshToTensor, optional): The desired `ttnn` mesh composer. Defaults to `None`.
        device (ttnn.MeshDevice, optional): The `ttnn` device of the input tensor. Defaults to `None`.
        cq_id (int, optional): The command queue ID to use. Defaults to `0`.

    Returns:
        torch.Tensor: The converted `torch` tensor.
    """
    import torch

    if tensor.dtype == ttnn.DataType.FP8_E4M3:
        # Torch ≤ 2.7's dlpack importer rejects code 10 (Float8_E4M3FN) and fails deep inside
        # torch with "RuntimeError: Unsupported code 10". Preflight the version so users see a
        # clear actionable message instead.
        torch_major, torch_minor = (int(p) for p in torch.__version__.split("+", 1)[0].split(".")[:2])
        if (torch_major, torch_minor) < (2, 8):
            raise RuntimeError(
                f"ttnn.to_torch: converting an FP8_E4M3 tensor requires torch >= 2.8 (dlpack code 10 support); "
                f"got torch {torch.__version__}. Update torch in your environment."
            )

    if ttnn.is_tensor_storage_on_device(tensor):
        tensor = ttnn.from_device(tensor, queue_id=cq_id)

    tensor = tensor.to_torch(mesh_composer=mesh_composer)

    if torch_rank is not None:
        while len(tensor.shape) > torch_rank:
            if tensor.shape[0] != 1:
                raise RuntimeError("ttnn: Unable to squeeze to desired rank!")
            tensor = tensor.squeeze(0)

    torch_tensor = tensor

    if dtype is not None:
        torch_tensor = torch_tensor.to(dtype=dtype)

    return torch_tensor


def _golden_function(tensor, *args, **kwargs):
    return tensor


ttnn.register_python_operation(
    name="ttnn.to_device",
    golden_function=_golden_function,
)(ttnn._ttnn.operations.core.to_device)


def _golden_function(tensor, *args, **kwargs):
    return tensor


ttnn.register_python_operation(
    name="ttnn.from_device",
    golden_function=_golden_function,
)(ttnn._ttnn.operations.core.from_device)


def _golden_function_allocate_tensor(*args, **kwargs):
    import torch

    # Support both the (tensor_spec, mesh_device) and (shape, dtype, layout, mesh_device, memory_config) overloads.
    first_argument = args[0] if args else kwargs.get("tensor_spec", kwargs.get("shape"))
    if isinstance(first_argument, ttnn.TensorSpec):
        shape, dtype = first_argument.shape, first_argument.dtype
    else:
        shape = first_argument
        dtype = args[1] if len(args) > 1 else kwargs.get("dtype")
    torch_dtype = ttnn.ttnn_dtype_to_torch_dtype(dtype) if dtype is not None else torch.bfloat16
    output = torch.empty(tuple(shape), dtype=torch_dtype)
    # Allocation leaves storage uninitialized, so only shape and dtype are meaningful downstream.
    ttnn.decorators.set_golden_comparison_config(output, method="skip", scope="all")
    return output


ttnn.register_python_operation(
    name="ttnn.allocate_tensor_on_device",
)(ttnn._ttnn.operations.core.allocate_tensor_on_device)
ttnn.register_python_operation(
    name="ttnn.allocate_tensor_on_host",
)(ttnn._ttnn.operations.core.allocate_tensor_on_host)
ttnn.attach_golden_function(ttnn.allocate_tensor_on_device, golden_function=_golden_function_allocate_tensor)
ttnn.attach_golden_function(ttnn.allocate_tensor_on_host, golden_function=_golden_function_allocate_tensor)


def _make_copy_transfer_golden_function(source_name, destination_name):
    """Build a golden for a void host<->device copy that keeps the destination's stored golden in sync.

    Args are resolved by nanobind kwarg name first, falling back to the idiomatic positional order
    (source, destination); both bindings declare source as arg 0 and destination as arg 1.
    """

    def golden_function(*args, _ttnn_global_golden=False, **kwargs):
        # The op returns None, so the golden must also return None to preserve the output contract.
        # Only the global golden path passes tensors that alias the stored golden graph; mutate there.
        if _ttnn_global_golden:
            source = kwargs.get(source_name, args[0] if len(args) > 0 else None)
            destination = kwargs.get(destination_name, args[1] if len(args) > 1 else None)
            if source is None or destination is None:
                raise ValueError(f"copy transfer golden requires {source_name} and {destination_name}")
            destination.copy_(source)
        return None

    golden_function._ttnn_mutates_global_inputs = True
    return golden_function


ttnn.register_python_operation(
    name="ttnn.copy_host_to_device_tensor",
)(ttnn._ttnn.operations.core.copy_host_to_device_tensor)
ttnn.attach_golden_function(
    ttnn.copy_host_to_device_tensor,
    golden_function=_make_copy_transfer_golden_function("host_tensor", "device_tensor"),
)
doc = """
Copies host tensor data into a pre-allocated device tensor, writing only the shards mapped to cores in :attr:`logical_core_filter`.

The device tensor must use a sharded memory layout (height, width, block, or ND sharded). Only shards whose logical core coordinates intersect the filter are written; all other shards remain unchanged on the device.

Args:
    * :attr:`host_tensor`: the ttnn.Tensor on host containing the source data.
    * :attr:`device_tensor`: the ttnn.Tensor already allocated on device with a sharded memory config.
    * :attr:`logical_core_filter`: a ttnn.CoreRangeSet selecting which logical cores' shards to write. An empty set is a no-op.
    * :attr:`cq_id`: the optional ttnn.QueueId command queue to use. Defaults to ``None``.

Note:
    - The device tensor must have a sharded buffer layout (L1 or DRAM sharded).
    - An empty ``logical_core_filter`` is a no-op — no data is transferred.
    - Host and device tensors must have the same shape, dtype, and data layout.

Example:
    >>> dev_tensor = ttnn.allocate_tensor_on_device(shape, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, device, sharded_mem_config)
    >>> filter = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
    >>> ttnn.copy_host_to_device_tensor_partial(host_tensor, dev_tensor, filter)
"""
ttnn.register_python_operation(
    name="ttnn.copy_host_to_device_tensor_partial",
    doc=doc,
)(ttnn._ttnn.operations.core.copy_host_to_device_tensor_partial)
# Per-core partial writes have no safe dense-tensor golden without the device shard mapping.
ttnn.register_python_operation(
    name="ttnn.copy_device_to_host_tensor",
)(ttnn._ttnn.operations.core.copy_device_to_host_tensor)
ttnn.attach_golden_function(
    ttnn.copy_device_to_host_tensor,
    golden_function=_make_copy_transfer_golden_function("device_tensor", "host_tensor"),
)
ttnn.register_python_operation(
    name="ttnn.copy_host_to_device_tensor_regions",
)(ttnn._ttnn.operations.core.copy_host_to_device_tensor_regions)

doc = """
Releases the resources for `ttnn.Tensor` :attr:`tensor` explicitly.

Args:
    tensor (ttnn.Tensor): The tensor whose resources will be released.
    force (bool, optional): Whether to force deallocation, even if the buffer may have multiple references. Defaults to True.
"""

ttnn.register_python_operation(name="ttnn.deallocate", doc=doc)(ttnn._ttnn.operations.core.deallocate)
# deallocate returns None and only releases storage; there is no output value to compare.
ttnn.attach_golden_function(ttnn.deallocate, golden_function=None)


def _golden_function(tensor, *args, **kwargs):
    return tensor


ttnn.attach_golden_function(ttnn.to_memory_config, golden_function=_golden_function)


def _golden_function(tensor, *args, **kwargs):
    return tensor


ttnn.attach_golden_function(ttnn.to_layout, golden_function=_golden_function)


def _golden_function(tensor, dtype, *args, **kwargs):
    return golden_to_output_dtype(tensor, dtype)


ttnn.attach_golden_function(ttnn.to_dtype, golden_function=_golden_function)


def _preprocess_typecast_golden_function_inputs(function_args, function_kwargs):
    """Preserve TT storage metadata required by typecast golden evaluation.
    Records source dtype, host placement, and architecture beside Torch inputs.
    """

    # Default preprocessing erases TT storage, dtype, and device details when it creates a Torch tensor.
    # Retain them so the golden can select the same host or architecture-specific integer conversion.
    input_tensor = function_args[0] if function_args else function_kwargs["input_tensor"]
    golden_args, golden_kwargs = ttnn.decorators.default_preprocess_golden_function_inputs(
        function_args, function_kwargs
    )
    golden_kwargs["_ttnn_input_dtype"] = input_tensor.dtype
    golden_kwargs["_ttnn_is_host"] = not ttnn.is_tensor_storage_on_device(input_tensor)
    arch_name = ttnn.get_arch_name().lower()
    if any("quasar" in os.environ.get(variable, "").lower() for variable in ("ARCH_NAME", "CHIP_ARCH")):
        arch_name = "quasar"
    golden_kwargs["_ttnn_arch_name"] = arch_name
    return golden_args, golden_kwargs


def _typecast_golden_function(
    input_tensor,
    *dtype_args,
    dtype=None,
    input_dtype=None,
    output_dtype=None,
    _ttnn_input_dtype=None,
    _ttnn_is_host=False,
    _ttnn_arch_name=None,
    **_,
):
    import torch

    if output_dtype is None:
        if dtype is not None:
            output_dtype = dtype
        elif len(dtype_args) == 1:
            output_dtype = dtype_args[0]
        elif len(dtype_args) >= 2:
            input_dtype = input_dtype if input_dtype is not None else dtype_args[0]
            output_dtype = dtype_args[1]
    if output_dtype is None:
        raise TypeError("ttnn.typecast golden requires an output dtype")

    # Integer conversion semantics depend on source dtype/placement and target architecture, which can change rounding.
    # Environment markers override runtime detection for simulator paths; other target dtypes need no architecture query.
    input_dtype = _ttnn_input_dtype if _ttnn_input_dtype is not None else input_dtype
    arch_name = _ttnn_arch_name.lower() if _ttnn_arch_name is not None else None
    if any("quasar" in os.environ.get(variable, "").lower() for variable in ("ARCH_NAME", "CHIP_ARCH")):
        arch_name = "quasar"
    elif output_dtype in (ttnn.uint8, ttnn.uint16) and arch_name is None:
        arch_name = ttnn.get_arch_name().lower()

    # Comparison preprocessing supplies source values rather than the cast result.
    # Integer conversion differs across host, Wormhole/Blackhole, and Quasar paths,
    # so apply the matching target conversion here before PCC is evaluated.
    if output_dtype == ttnn.uint8:
        if _ttnn_is_host:
            return torch.clamp(input_tensor.to(torch.int64), min=0, max=255).to(torch.uint8)
        if "quasar" in arch_name and input_tensor.is_floating_point():
            return torch.round(torch.clamp(input_tensor.float(), min=0)).to(torch.uint8)
        converted = torch.trunc(input_tensor.float()) if input_tensor.is_floating_point() else input_tensor
        # Same wrap as the int8 branch below
        return (converted.to(torch.int64) % 256).to(torch.uint8)

    if output_dtype == ttnn.uint16:
        if input_tensor.is_floating_point():
            if _ttnn_is_host or input_dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b):
                converted = torch.trunc(input_tensor.float())
            elif "quasar" in arch_name:
                converted = torch.round(input_tensor.float())
            else:
                converted = torch.trunc(input_tensor.float())
        else:
            converted = input_tensor
        return torch.clamp(converted.to(torch.int64), min=0, max=65535).to(torch.uint16)

    if output_dtype == ttnn.int8:
        converted = torch.trunc(input_tensor.float()) if input_tensor.is_floating_point() else input_tensor
        # Narrowing to int8 wraps modulo 256 rather than saturating
        return ((converted.to(torch.int64) + 128) % 256 - 128).to(torch.int8)

    if output_dtype == ttnn.uint32:
        converted = torch.trunc(input_tensor.float()) if input_tensor.is_floating_point() else input_tensor
        if input_dtype == ttnn.int8:
            # int8 widens to uint32 by sign-extending and reinterpreting so negatives wrap to the
            # top of the range instead of clamping to 0.
            return (converted.to(torch.int64) & 0xFFFFFFFF).to(torch.uint32)
        return torch.clamp(converted.to(torch.int64), min=0, max=2**32 - 1).to(torch.uint32)

    if output_dtype == ttnn.fp8_e4m3:
        return input_tensor.to(torch.float8_e4m3fn).to(torch.float32)

    if output_dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b) or ttnn.is_mx_dtype(output_dtype):
        return ttnn.Tensor(tensor=input_tensor, data_type=output_dtype, layout=ttnn.TILE_LAYOUT).to_torch()

    return input_tensor.to(ttnn.ttnn_dtype_to_torch_dtype(output_dtype))


ttnn.attach_golden_function(
    ttnn.typecast,
    golden_function=_typecast_golden_function,
    preprocess_golden_function_inputs=_preprocess_typecast_golden_function_inputs,
)


def _golden_function(tensor, *args, dtype=None, **kwargs):
    return golden_to_output_dtype(tensor, dtype)


ttnn.attach_golden_function(ttnn.clone, golden_function=_golden_function)


def _golden_function(input_tensor, *args, **kwargs):
    return input_tensor


ttnn.register_python_operation(name="ttnn.reallocate", golden_function=_golden_function)(
    ttnn._ttnn.operations.core.reallocate
)

ttnn.attach_golden_function(ttnn.reallocate, golden_function=_golden_function)


def _golden_function_load_tensor(file_name, *, device=None, **_):
    # Load on host and convert to torch so device-vs-host load consistency is still value-compared.
    host_tensor = ttnn._ttnn.tensor.load_tensor_flatbuffer(str(file_name), None)
    return host_tensor.to_torch()


@ttnn.register_python_operation(name="ttnn.load_tensor", golden_function=_golden_function_load_tensor)
def load_tensor(file_name: Union[str, pathlib.Path], *, device: ttnn.MeshDevice = None) -> ttnn.Tensor:
    """
    Load tensor from a file.

    Args:
        file_name (str | pathlib.Path): the file name.

    Keyword Args:
        device (ttnn.MeshDevice, optional): the device. Defaults to `None`.

    Returns:
        ttnn.Tensor: the loaded tensor.
    """
    file_name = pathlib.Path(file_name)
    _validate_file_extension(file_name)
    if not file_name.exists():
        raise RuntimeError(f"Unable to load the tensor from {file_name}.  The file does not exist.")
    if not file_name.is_file():
        raise RuntimeError(f"Unable to load the tensor from {file_name}.  The file is not a file.")

    return ttnn._ttnn.tensor.load_tensor_flatbuffer(str(file_name), device)


def release_load_staging(device: ttnn.MeshDevice) -> None:
    """Frees the pinned host buffers that ``load_tensor(device=)`` keeps for this device and its submeshes.

    Large device loads read into pinned host buffers that stay allocated until the device is closed,
    so later loads skip pinning. Call this once a model has loaded its weights to give that memory
    back sooner. A later large load allocates and pins new buffers.

    Args:
        device (ttnn.MeshDevice): the device the loads went to, or its parent mesh.
    """
    ttnn._ttnn.tensor.release_load_staging(device)


_READ_AHEAD_CHUNK_BYTES = 8 << 20


def _read_into_page_cache(file_name: str, stop: threading.Event) -> None:
    # A failed read only means the caller's own load reads the file itself, so errors are dropped.
    try:
        fd = os.open(file_name, os.O_RDONLY)
    except OSError:
        return
    try:
        # Sized to the file so a cache of many small files does not allocate a full chunk for each one.
        chunk = memoryview(bytearray(min(_READ_AHEAD_CHUNK_BYTES, os.fstat(fd).st_size)))
        offset = 0
        while not stop.is_set() and (n := os.preadv(fd, [chunk], offset)) > 0:
            offset += n
    except OSError:
        pass
    finally:
        os.close(fd)


@contextlib.contextmanager
def _read_ahead(file_names, *, depth: int = 8):
    """Reads files into the page cache ahead of their use, so storage reads overlap the caller's loads.

    Loading many tensor files one by one leaves storage idle while each file uploads, and the upload
    idle while the next file is read. This keeps up to ``depth`` of the following files reading on
    ``depth`` threads, so a later ``ttnn.load_tensor`` of a file finds it in memory. Reading whole
    files in parallel also suits network storage better than one file at a time.

    The data lives in the kernel's page cache rather than in buffers held here, so it costs no
    memory the kernel cannot reclaim. A file that fails to read or is evicted before use is simply
    read again by the caller's load. Files are copied with preadv because ``posix_fadvise`` with
    ``POSIX_FADV_WILLNEED`` barely filled the cache from cold local NVMe or weka when measured.

    Leaving the context early starts no further reads but waits for each read already in flight to
    return, so no reader thread outlives the context. Each read in flight is one chunk of at most
    8 MiB. A read that stalls in storage delays the exit until it returns, as it would delay the
    caller's own load of that file.

    Args:
        file_names (Sequence[str | pathlib.Path]): the files, in the order they will be loaded. The list is
            taken in full on entry.

    Keyword Args:
        depth (int, optional): how many files to read ahead of the current one. Defaults to 8.

    Yields:
        Iterator[pathlib.Path]: each file name in order, once that file has been read.

    Example:
        >>> with _read_ahead(paths) as files:
        ...     tensors = [ttnn.load_tensor(path, device=device) for path in files]
    """
    from concurrent.futures import ThreadPoolExecutor

    if depth < 1:
        raise ValueError(f"read_ahead depth must be at least 1, got {depth}")
    paths = [pathlib.Path(file_name) for file_name in file_names]
    pool = ThreadPoolExecutor(max_workers=depth, thread_name_prefix="ttnn_read_ahead")
    stop = threading.Event()
    futures = {}
    submitted = 0

    def submit_until(end):
        nonlocal submitted
        while submitted < min(end, len(paths)):
            futures[submitted] = pool.submit(_read_into_page_cache, str(paths[submitted]), stop)
            submitted += 1

    def iterate():
        for i, path in enumerate(paths):
            submit_until(i + 1 + depth)
            futures.pop(i).result()
            yield path

    try:
        # Start reading on entry so any work the caller does before its first load overlaps too.
        submit_until(depth)
        yield iterate()
    finally:
        # On an early exit nobody will load the remaining files, so reads in flight stop at their next chunk.
        stop.set()
        pool.shutdown(wait=True, cancel_futures=True)


# dump_tensor writes to disk and returns None; there is no output value to compare.
@ttnn.register_python_operation(name="ttnn.dump_tensor", golden_function=None)
def dump_tensor(
    file_name: Union[str, pathlib.Path],
    tensor: ttnn.Tensor,
    *,
    mode: ttnn.DumpTensorMode = ttnn.DumpTensorMode.DISTRIBUTED_GATHER,
) -> None:
    """
    Dump tensor to a file.

    Args:
        file_name (str | pathlib.Path): The file name.
        tensor (ttnn.Tensor): the tensor to be dumped.

    Keyword Args:
        mode (ttnn.DumpTensorMode, optional): How host-side distributed tensors are written. Defaults to
            ``DISTRIBUTED_GATHER``.

            * ``DISTRIBUTED_GATHER``: perform a host all-gather, write the full tensor from global rank 0 only,
              and synchronize with barriers. Use this for a single canonical file from a distributed tensor.
            * ``LOCAL``: skip collectives and write the caller's local shard only. In multi-host runs, each process
              must use a distinct ``file_name`` (for example a per-host cache path).

    Returns:
        `None`: tensor saved to a specified file.
    """
    file_name = pathlib.Path(file_name)
    _validate_file_extension(file_name)
    ttnn._ttnn.tensor.dump_tensor_flatbuffer(str(file_name), tensor, mode)


# The check writes nothing and returns None; there is no output value to compare.
@ttnn.register_python_operation(name="ttnn.verify_shards_match_topology", golden_function=None)
def verify_shards_match_topology(tensor: ttnn.Tensor, *, compare_replica_contents: bool = True) -> None:
    """
    Check that a host tensor's topology label describes its shards.

    Every populated shard must sit at a coordinate the label lists and every labelled coordinate must hold a shard
    (or be remote to this host); shards the label calls replicas of each other (mesh coordinates that differ only
    along ``Replicate`` axes) must have the same size and, unless ``compare_replica_contents`` is ``False``, the same
    values (tile padding is not compared). ``dump_tensor`` runs this check before it writes one copy per replica group; it is exposed so that any
    other caller that keeps one copy per group, such as a checkpoint gather that composes a tensor by its label, can
    run it for the same reason.

    Args:
        tensor (ttnn.Tensor): a host tensor (``tensor.cpu()``).

    Keyword Args:
        compare_replica_contents (bool, optional): byte-compare replicas, not only their sizes. Defaults to ``True``.

    Raises:
        RuntimeError: naming the mesh coordinates and the label when the label does not describe the shards.
    """
    ttnn._ttnn.tensor.verify_shards_match_topology(tensor, compare_replica_contents)


def _is_default_tile(tile: ttnn.Tile) -> bool:
    """True for the default 32x32 tile with no transpose (``Tile.__eq__`` compares the shapes only)."""
    return tuple(tile.tile_shape) == (32, 32) and not tile.transpose_within_face and not tile.transpose_of_faces


_as_tensor_cache_repair = True


@contextlib.contextmanager
def as_tensor_cache_repair(enabled: bool):
    """Scopes whether ``ttnn.as_tensor`` regenerates a cache file that exists but fails to load.

    On by default: the file is rewritten from the tensor passed to ``as_tensor``. Wrap a warm-cache
    build, whose tensors are dataless placeholders, in ``with ttnn.as_tensor_cache_repair(False):``
    so a failed load raises instead of overwriting a good cache file with the placeholder's
    contents. The previous setting is restored on exit.
    """
    global _as_tensor_cache_repair
    previous = _as_tensor_cache_repair
    _as_tensor_cache_repair = enabled
    try:
        yield
    finally:
        _as_tensor_cache_repair = previous


def _golden_function_as_tensor(tensor, dtype=None, *, preprocess=None, **kwargs):
    # as_tensor applies the caller's preprocess callback to the Torch input before conversion.
    if preprocess is not None:
        tensor = preprocess(tensor)
    return _golden_function_from_torch(tensor, dtype, **kwargs)


@ttnn.register_python_operation(name="ttnn.as_tensor", golden_function=_golden_function_as_tensor)
def as_tensor(
    tensor: Union["torch.Tensor"],  # TODO: add support for numpy.ndarray and other tensor types
    dtype: Optional[ttnn.DataType] = None,
    *,
    layout: Optional[ttnn.Layout] = ttnn.ROW_MAJOR_LAYOUT,
    device: Optional[ttnn.MeshDevice] = None,
    memory_config: Optional[ttnn.MemoryConfig] = None,
    cache_file_name: Optional[Union[str, pathlib.Path]] = None,
    preprocess: Optional[Callable[[ttnn.Tensor], ttnn.Tensor]] = None,
    mesh_mapper: Optional[ttnn.CppTensorToMesh | ttnn.ReplicateTensorToMeshWrapper] = None,
    cache_dump_mode: ttnn.DumpTensorMode = ttnn.DumpTensorMode.DISTRIBUTED_GATHER,
    tile: Optional[ttnn.Tile] = None,
) -> ttnn.Tensor:
    """
    Converts the `torch.Tensor` tensor into a `ttnn.Tensor`.

    Args:
        tensor (torch.Tensor): the input tensor.
        dtype (ttnn.DataType, optional): The `ttnn` data type.

    Keyword args:
        layout (ttnn.Layout, optional): The `ttnn` layout. Defaults to `ttnn.ROW_MAJOR_LAYOUT`.
        device (ttnn.MeshDevice, optional): The `ttnn` device. Defaults to `None`.
        memory_config (ttnn.MemoryConfig, optional): The `ttnn` memory configuration. Defaults to `None`.
        cache_file_name (str | pathlib.Path, optional): The cache file name. Defaults to `None`.
        preprocess (Callable[[ttnn.Tensor], ttnn.Tensor], optional): The function to preprocess the tensor before serializing/converting to ttnn. Defaults to `None`.
        mesh_mapper (ttnn.CppTensorToMesh, optional): The TensorToMesh to define the mapping from torch to multi-device. Defaults to `None`.

            - For Grayskull, the on-device tilizer will truncate mantissa bits for bfp* formats.
            - For Wormhole, the on-device tilizer will raise a runtime error (RTE) for bfp8 but will truncate for bfp4/2 formats.
        cache_dump_mode (ttnn.DumpTensorMode, optional): How a cache miss writes ``cache_file_name``. Defaults to
            ``ttnn.DumpTensorMode.DISTRIBUTED_GATHER``, a collective that every rank must reach with the same tensor.
            Use ``ttnn.DumpTensorMode.LOCAL`` when ranks own different tensors (e.g. one pipeline stage per rank):
            with ``DISTRIBUTED_GATHER`` their cache misses never pair up and a cold fill deadlocks. ``LOCAL`` writes
            each rank's host-local tensor, so cache files must not be shared between ranks.
        tile (ttnn.Tile, optional): The tile of a TILE layout tensor (e.g. ``ttnn.Tile((32, 32), transpose_tile=True)``),
            passed to ``ttnn.from_torch``. A cached tensor keeps the tile it was saved with, so a caller that varies
            the tile must vary ``cache_file_name`` too. Defaults to `None` (the default tile).

    Returns:
        ttnn.Tensor: The resulting `ttnn` tensor.
    """

    if device is not None and memory_config is None:
        raise RuntimeError("memory_config must be specified when device is specified")

    torch_tensor = tensor
    dtype_name = dtype.name if dtype is not None else "None"
    layout_name = layout.name if layout is not None else "None"

    def torch_to_ttnn(
        tensor: "torch.Tensor",
        dtype: Optional[ttnn.DataType],
        layout: Optional[ttnn.Layout],
        device: Optional[ttnn.MeshDevice],
        memory_config: Optional[ttnn.MemoryConfig],
        mesh_mapper: Optional[ttnn.CppTensorToMesh | ttnn.ReplicateTensorToMeshWrapper],
    ):
        if preprocess:
            tensor = preprocess(tensor)
        return ttnn.from_torch(
            tensor,
            dtype=dtype,
            layout=layout,
            mesh_mapper=mesh_mapper,
            memory_config=memory_config,
            device=device,
            tile=tile,
        )

    if cache_file_name is None:
        return torch_to_ttnn(tensor, dtype, layout, device, memory_config, mesh_mapper)

    def from_torch_and_dump(
        tensor: "torch.Tensor",
        dtype: Optional[ttnn.DataType],
        layout: Optional[ttnn.Layout],
        cache_file_name: str,
        mesh_mapper: Optional[ttnn.CppTensorToMesh | ttnn.ReplicateTensorToMeshWrapper],
    ):
        tensor = torch_to_ttnn(
            tensor=tensor,
            dtype=dtype,
            layout=layout,
            device=None,
            memory_config=memory_config,
            # For fully replicated tensors, cache unsharded tensor, so that it can be loaded on any device.
            mesh_mapper=None if isinstance(mesh_mapper, ttnn.ReplicateTensorToMeshWrapper) else mesh_mapper,
        )
        assert tensor.storage_type() == ttnn.StorageType.HOST, "tensor should be on host"
        logger.debug(
            f"Generating cache for {cache_file_name} of shape {tensor.shape}, dtype {dtype_name}, layout {layout_name}"
        )
        pathlib.Path(cache_file_name).parent.mkdir(parents=True, exist_ok=True)
        if cache_dump_mode == ttnn.DumpTensorMode.LOCAL:
            # Every rank writes its own file here. Publish it with a rename from a temp file unique to this fill, so a
            # concurrent reader or filler never sees a partial file, and a failed dump leaves nothing behind.
            tmp_file_name = f"{cache_file_name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
            try:
                ttnn._ttnn.tensor.dump_tensor_flatbuffer(tmp_file_name, tensor, cache_dump_mode)
                os.replace(tmp_file_name, cache_file_name)
            except BaseException:
                pathlib.Path(tmp_file_name).unlink(missing_ok=True)
                raise
        else:
            ttnn._ttnn.tensor.dump_tensor_flatbuffer(cache_file_name, tensor, cache_dump_mode)
        if device is not None:
            tensor = tensor.to(device, memory_config)
        return tensor

    cache_file_name = f"{cache_file_name}_dtype_{dtype_name}_layout_{layout_name}.tensorbin"
    cache_path = pathlib.Path(cache_file_name)

    if not cache_path.exists() or not cache_path.is_file():
        return from_torch_and_dump(tensor, dtype, layout, cache_file_name, mesh_mapper)

    loaded_from_cache = False
    try:
        tensor = ttnn._ttnn.tensor.load_tensor_flatbuffer(cache_file_name, device=device)
        loaded_from_cache = True
        logger.debug(f"Loaded cache for {cache_file_name} of shape {tensor.shape}")
    except RuntimeError as e:
        if not _as_tensor_cache_repair:
            raise RuntimeError(f"Failed to load cache file {cache_file_name}: {e}. Delete it to regenerate.") from e
        logger.warning(f"Failed to load cache for {cache_file_name}: {e}")
        tensor = from_torch_and_dump(torch_tensor, dtype, layout, cache_file_name, mesh_mapper)

    if loaded_from_cache and device is not None and memory_config is not None:
        # The cache file name does not encode memory_config, so a hit is placed with the memory config the first
        # call stored. Move it to the one this call asked for.
        loaded_memory_config = tensor.memory_config()
        if loaded_memory_config != memory_config:
            logger.debug(f"Moving cache for {cache_file_name} from {loaded_memory_config} to {memory_config}")
            if _is_default_tile(tensor.tile):
                tensor = ttnn.to_memory_config(tensor, memory_config)
            else:
                # ttnn.to_memory_config's device copy writes the default tile: it drops a transposed tile's flags and
                # rejects other tile shapes. So a tensor with another tile is placed again from host.
                tensor = ttnn.from_device(tensor).to(device, memory_config)

    return tensor


__all__ = []
