# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn
from tests.tt_eager.python_api_testing.sweep_tests.generation_funcs import gen_func_with_cast_tt
from tests.ttnn.utils_for_testing import check_with_pcc, start_measuring_time, stop_measuring_time
from models.common.utility_functions import torch_random
from functools import partial

import re

from tests.sweep_framework.sweep_utils.mesh_tensor_utils import (
    get_model_traced_mesh_shape,
    create_mesh_device,
    create_tensor_on_mesh,
    mesh_tensor_to_torch,
    get_mesh_composer,
    reconcile_golden_to_actual,
    dispatch_axis_for_grid,
    shard_grid_bounds,
)
from tests.sweep_framework.master_config_loader_v2 import MasterConfigLoader
from tests.sweep_framework.sweep_utils.op_kwargs_utils import build_op_kwargs
from typing import Optional, Tuple

# Override the default timeout in seconds for hang detection.
# group_norm is computationally intensive, needs longer timeout
TIMEOUT = 300


# Device opened per-vector (see _ensure_vector_device): group_norm runs on an
# 8-wide compute grid (core_grid x=8 -> cores x in [0,7]). Under COL dispatch
# the worker grid is only 7 wide (x in [0,6]), so core x=7 is a dispatch core
# and the op fails with "not on_dispatch_core". These configs need ROW dispatch
# (8 wide). The default fixture's auto-axis defaulted to COL (arg0 is
# interleaved, so there is no shard_spec signal), failing every config.
_CUR_DEVICE = None
_CUR_AXIS = "__uninit__"
_CUR_SHAPE = None


def _close_vector_device():
    global _CUR_DEVICE, _CUR_AXIS, _CUR_SHAPE
    if _CUR_DEVICE is not None:
        try:
            ttnn.close_mesh_device(_CUR_DEVICE)
        except Exception:
            # best-effort teardown; a close failure must not mask the test result
            pass
    _CUR_DEVICE = None
    _CUR_AXIS = "__uninit__"
    _CUR_SHAPE = None


def _ensure_vector_device(axis):
    global _CUR_DEVICE, _CUR_AXIS, _CUR_SHAPE
    shape = get_model_traced_mesh_shape()
    if _CUR_DEVICE is None or axis != _CUR_AXIS or shape != _CUR_SHAPE:
        _close_vector_device()
        _CUR_DEVICE = create_mesh_device(shape, dispatch_core_axis=axis)
        _CUR_AXIS = axis
        _CUR_SHAPE = shape
    return _CUR_DEVICE


def _core_grid_bounds(core_grid):
    """Max (x, y) core index a traced core_grid needs, or (None, None).

    Accepts the raw vector form {"type": "CoreGrid", "value": "ttnn.CoreGrid(x=8, y=8)"},
    a parsed ttnn.CoreGrid, or None. A CoreGrid(x=N, y=M) uses cores
    x in [0, N-1], y in [0, M-1].
    """
    if core_grid is None or core_grid == "__ABSENT__":
        return None, None
    x = y = None
    if isinstance(core_grid, dict):
        s = core_grid.get("value", "")
    else:
        s = str(core_grid)
    mx = re.search(r"x\s*=\s*(\d+)", s)
    my = re.search(r"y\s*=\s*(\d+)", s)
    if mx:
        x = int(mx.group(1)) - 1
    if my:
        y = int(my.group(1)) - 1
    return x, y


def _group_norm_dispatch_axis(core_grid, *mem_configs):
    """Axis that fits the op's compute core_grid and any input shard grid."""
    cx, cy = _core_grid_bounds(core_grid)
    max_x = cx if cx is not None else -1
    max_y = cy if cy is not None else -1
    for mc in mem_configs:
        if mc is None or mc == "__ABSENT__":
            continue
        bx, by = shard_grid_bounds(mc)
        if bx is not None:
            max_x = max(max_x, bx)
        if by is not None:
            max_y = max(max_y, by)
    return dispatch_axis_for_grid(max_x if max_x >= 0 else None, max_y if max_y >= 0 else None)


# Load traced configurations from real model tests (V2 format)
loader = MasterConfigLoader()
# Default: Run exact traced configs from real models with all parameter values in vectors
model_traced_params = loader.get_suite_parameters("group_norm")

# Parameters provided to the test vector generator are defined here.
parameters = {
    # Quick sample test with basic configurations for fast validation
    "model_traced_sample": {
        "input_a_shape": [(1, 1, 1024, 32)],  # Shape: [N, 1, H*W, C] as per ttnn.group_norm docs
        "input_a_dtype": [ttnn.bfloat16],
        "input_a_layout": [ttnn.TILE_LAYOUT],
        "input_a_memory_config": [ttnn.DRAM_MEMORY_CONFIG],
        "output_memory_config": [ttnn.DRAM_MEMORY_CONFIG],
        "num_groups": [8],
        "epsilon": [1e-5],
        "storage_type": ["StorageType::DEVICE"],
    },
}

# Only add model_traced suite if it has valid configurations
if model_traced_params:
    parameters["model_traced"] = model_traced_params


def mesh_device_fixture():
    # Device opened per-vector in run() (see _ensure_vector_device).
    yield (None, "wormhole_b0")
    _close_vector_device()


_DTYPE_BYTES = {
    "BFLOAT16": 2,
    "BFLOAT8_B": 1,
    "BFLOAT4_B": 1,
    "FLOAT32": 4,
    "UINT32": 4,
    "INT32": 4,
    "UINT16": 2,
}


def invalidate_vector(test_vector) -> Tuple[bool, Optional[str]]:
    # A BLOCK_SHARDED group_norm pins its per-core input/output shards in L1, and
    # on top of those the op statically allocates several full-shard-sized compute
    # CBs. For the high-resolution SDXL VAE configs the per-core shard alone is
    # ~320-490 KB, so the shards + CBs exceed N300's ~1.46 MB L1 and the program
    # fails to allocate ("static circular buffers clash with L1 buffers"). These
    # configs ran on larger-memory hardware; they cannot fit a 2-chip N300, so
    # mark them invalid rather than crash. Threshold: per-core shard > 300 KB
    # (measured boundary — 2048x80=320KB/2048x120=480KB fail; 2048x64=256KB and
    # smaller fit).
    mc = test_vector.get("input_a_memory_config")
    if mc is None or mc == "__ABSENT__":
        return False, None

    # input_a_memory_config may be a serialized dict (exported vectors), a
    # ttnn.MemoryConfig object (at generation time), or its string repr. Extract
    # (memory_layout, shard [h, w]) from whichever form we get.
    shape = None
    layout = ""
    if isinstance(mc, dict):
        data = mc.get("data") or mc
        layout = str(data.get("memory_layout", ""))
        ss = data.get("shard_spec") or {}
        if isinstance(ss, dict):
            shape = ss.get("shape")
    else:
        try:
            layout = str(getattr(mc, "memory_layout", ""))
            if getattr(mc, "is_sharded", lambda: False)():
                shape = list(mc.shard_spec.shape)
        except Exception:
            shape = None
        if shape is None:
            s = str(mc)
            layout = s
            m = re.search(r"shape\s*=?\s*[\[(]\s*(\d+)\s*,\s*(\d+)", s)
            if m:
                shape = [int(m.group(1)), int(m.group(2))]

    if "BLOCK_SHARDED" not in layout:
        return False, None
    if not (isinstance(shape, (list, tuple)) and len(shape) >= 2):
        return False, None

    dt = str(test_vector.get("input_a_dtype", "")).rsplit(".", 1)[-1]
    elem = _DTYPE_BYTES.get(dt, 2)
    per_core_bytes = int(shape[0]) * int(shape[1]) * elem
    if per_core_bytes > 300_000:
        return (
            True,
            f"group_norm: per-core shard {list(shape)} ({per_core_bytes} B) exceeds N300 L1 for block-sharded group_norm",
        )
    return False, None


# Keys traced configs record that ttnn.group_norm does not take as arguments.
_NON_OP_KEYS = {
    "inplace",
    "core_grid",
    "input_mask",
    "negative_mask",
    "num_out_blocks",
    "use_welford",
    "dtype",
    "output_layout",
    "reciprocals",
}


def _affine_to_device(torch_affine, C, device, dtype, memory_config, placement, is_mesh_device):
    """Plain (1, 1, 1, C) gamma / beta. A traced channel shard on a mesh axis maps to the last dim."""
    t = torch_affine.reshape(1, 1, 1, C)
    dtype = dtype or ttnn.bfloat16
    layout = ttnn.ROW_MAJOR_LAYOUT if dtype == ttnn.bfloat16 else ttnn.TILE_LAYOUT
    memory_config = memory_config or ttnn.DRAM_MEMORY_CONFIG
    if is_mesh_device and placement:
        placement = dict(placement)
        placement["placement"] = re.sub(
            r"PlacementShard\((?:dim=)?-?\d+\)", "PlacementShard(-1)", str(placement.get("placement", ""))
        )
        return create_tensor_on_mesh(t, device, dtype, layout, memory_config, placement)
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=device, memory_config=memory_config)


def run(
    input_a_shape,
    input_a_dtype,
    input_a_layout,
    input_a_memory_config=None,
    output_memory_config=None,
    num_groups=None,
    epsilon=1e-5,
    storage_type="StorageType::DEVICE",
    # Optional traced arguments. input_mask_*, num_out_blocks and use_welford are recorded by
    # traced configs but are not ttnn.group_norm arguments; they are accepted and ignored.
    input_mask_shape=None,
    input_mask_dtype=None,
    input_mask_memory_config=None,
    weight_shape=None,
    weight_dtype=None,
    weight_memory_config=None,
    bias_shape=None,
    bias_dtype=None,
    bias_memory_config=None,
    inplace=False,
    num_out_blocks=None,
    use_welford=False,
    *,
    device,
    **kwargs,
) -> list:
    torch.manual_seed(0)

    # Open this vector's device with the dispatch axis its compute core_grid
    # needs. core_grid x=8 -> cores x in [0,7] -> ROW (COL is only 7 wide and
    # would put core x=7 on a dispatch core: "not on_dispatch_core").
    _ax = _group_norm_dispatch_axis(kwargs.get("core_grid"), input_a_memory_config)
    device = _ensure_vector_device(_ax)

    # Filter __ABSENT__ sentinels from optional parameters
    def _clean(v):
        return None if v == "__ABSENT__" else v

    weight_shape = _clean(weight_shape)
    weight_dtype = _clean(weight_dtype)
    weight_memory_config = _clean(weight_memory_config)
    bias_shape = _clean(bias_shape)
    bias_dtype = _clean(bias_dtype)
    bias_memory_config = _clean(bias_memory_config)
    output_memory_config = _clean(output_memory_config)
    inplace = False if inplace == "__ABSENT__" else inplace

    input_a_tensor_placement = kwargs.get("input_a_tensor_placement", None)
    weight_tensor_placement = kwargs.get("weight_tensor_placement", None)
    bias_tensor_placement = kwargs.get("bias_tensor_placement", None)
    is_mesh_device = hasattr(device, "get_num_devices")

    # Let memory_config, num_groups, epsilon flow through op_kwargs so they get parsed from dicts.
    op_kwargs = build_op_kwargs(
        kwargs,
        exclude=_NON_OP_KEYS,
        output_memory_config=output_memory_config,
    )

    # Read num_groups and epsilon from op_kwargs (from traced config), falling back to function params
    num_groups = op_kwargs.get("num_groups", num_groups)
    if num_groups is not None:
        num_groups = int(num_groups)
        op_kwargs["num_groups"] = num_groups  # Ensure int type in op_kwargs too
    epsilon = op_kwargs.get("epsilon", epsilon)

    if input_a_memory_config is None:
        input_a_memory_config = ttnn.DRAM_MEMORY_CONFIG

    if num_groups is None:
        return [(False, "Missing num_groups"), 0.0]

    # Handle tuple input_a_shape for sample suite
    shape = tuple(input_a_shape) if isinstance(input_a_shape, (tuple, list)) else input_a_shape

    torch_input_tensor_a = gen_func_with_cast_tt(
        partial(torch_random, low=-1, high=1, dtype=torch.float32), input_a_dtype
    )(shape)

    # ========================================================================================================
    # TENSOR FORMAT CONVERSION - TTNN vs PyTorch
    # ========================================================================================================
    # TTNN group_norm format: [N, 1, H*W, C]
    # PyTorch group_norm format: [N, C, H, W]
    # ========================================================================================================

    # Extract number of channels from input shape (last dimension in both formats)
    C = shape[-1]

    # Create optional weight and bias tensors if provided in traced config
    torch_weight = None
    torch_bias = None
    if weight_shape:
        weight_elements = 1
        for dim in weight_shape:
            weight_elements *= dim
        if weight_elements == C:
            torch_weight = torch.ones(weight_shape, dtype=torch.float32)
    if bias_shape:
        bias_elements = 1
        for dim in bias_shape:
            bias_elements *= dim
        if bias_elements == C:
            torch_bias = torch.zeros(bias_shape, dtype=torch.float32)

    # Convert TTNN format to PyTorch format for golden reference
    if len(shape) == 4 and shape[1] == 1:
        N, _, HW, C = shape
        import math

        H = W = int(math.sqrt(HW))
        if H * W != HW:
            H = HW
            W = 1

        torch_input_reshaped = torch_input_tensor_a.reshape(N, H, W, C).permute(0, 3, 1, 2)

        if torch_weight is not None:
            torch_weight_reshaped = torch_weight.reshape(C)
        else:
            torch_weight_reshaped = None
        if torch_bias is not None:
            torch_bias_reshaped = torch_bias.reshape(C)
        else:
            torch_bias_reshaped = None
    else:
        torch_input_reshaped = torch_input_tensor_a
        torch_weight_reshaped = torch_weight
        torch_bias_reshaped = torch_bias

    # Compute golden reference
    torch_output_tensor = torch.nn.functional.group_norm(
        torch_input_reshaped, num_groups, weight=torch_weight_reshaped, bias=torch_bias_reshaped, eps=epsilon
    )

    # Convert PyTorch output back to TTNN format for comparison
    if len(shape) == 4 and shape[1] == 1:
        torch_output_tensor = torch_output_tensor.permute(0, 2, 3, 1).reshape(shape)

    # Check if storage_type is HOST - if so, don't pass device to from_torch
    is_host = storage_type and "HOST" in str(storage_type)

    # Create input tensor using traced memory config (may be sharded)
    # For sharded configs, create interleaved first then shard
    input_is_sharded = hasattr(input_a_memory_config, "is_sharded") and input_a_memory_config.is_sharded()

    if not is_host:
        if is_mesh_device and input_a_tensor_placement:
            input_tensor_a = create_tensor_on_mesh(
                torch_input_tensor_a,
                device,
                input_a_dtype,
                input_a_layout,
                input_a_memory_config,
                input_a_tensor_placement,
            )
        elif input_is_sharded:
            # Create interleaved first, then shard (from_torch can't directly create sharded)
            input_tensor_a_interleaved = ttnn.from_torch(
                torch_input_tensor_a,
                dtype=input_a_dtype,
                layout=input_a_layout,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            try:
                input_tensor_a = ttnn.interleaved_to_sharded(input_tensor_a_interleaved, input_a_memory_config)
            except RuntimeError:
                # If sharding fails, fall back to interleaved
                input_tensor_a = input_tensor_a_interleaved
                input_is_sharded = False
        else:
            input_tensor_a = ttnn.from_torch(
                torch_input_tensor_a,
                dtype=input_a_dtype,
                layout=input_a_layout,
                device=device,
                memory_config=input_a_memory_config,
            )
    else:
        input_tensor_a = ttnn.from_torch(torch_input_tensor_a, dtype=input_a_dtype, layout=input_a_layout)

    # ttnn.group_norm takes plain per-channel gamma / beta of shape (1, 1, 1, C).
    weight_tensor = None
    bias_tensor = None
    if torch_weight is not None and not is_host:
        weight_tensor = _affine_to_device(
            torch_weight, C, device, weight_dtype, weight_memory_config, weight_tensor_placement, is_mesh_device
        )
    if torch_bias is not None and not is_host:
        bias_tensor = _affine_to_device(
            torch_bias, C, device, bias_dtype, bias_memory_config, bias_tensor_placement, is_mesh_device
        )

    start_time = start_measuring_time()

    # inplace groupnorm is only supported for sharded tensors
    actual_inplace = inplace and input_is_sharded

    # Build group_norm arguments. Pass epsilon explicitly: when omitted the op
    # uses its C++ default and the trace records no epsilon arg, while the master
    # always records the traced epsilon (an extra_key diff).
    group_norm_kwargs = {
        "inplace": actual_inplace,
        "memory_config": output_memory_config,
        "epsilon": epsilon,
    }
    if weight_tensor is not None:
        group_norm_kwargs["weight"] = weight_tensor
    if bias_tensor is not None:
        group_norm_kwargs["bias"] = bias_tensor

    # Merge op_kwargs but don't overwrite explicitly set params
    for k, v in op_kwargs.items():
        if k not in group_norm_kwargs:
            group_norm_kwargs[k] = v

    output_tensor = ttnn.group_norm(input_tensor_a, **group_norm_kwargs)
    mesh_composer = get_mesh_composer(device, input_a_tensor_placement) if is_mesh_device else None
    output_tensor = mesh_tensor_to_torch(output_tensor, device if is_mesh_device else None, mesh_composer=mesh_composer)
    e2e_perf = stop_measuring_time(start_time)

    if is_mesh_device:
        torch_output_tensor = reconcile_golden_to_actual(torch_output_tensor, output_tensor, input_a_tensor_placement)
    pcc = check_with_pcc(torch_output_tensor, output_tensor, 0.999)

    return [pcc, e2e_perf]
