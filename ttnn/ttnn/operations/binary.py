# SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from typing import List, Union, Optional

import sys

import ttnn
from ttnn.operations import integer_golden
from ttnn.operations.golden_common import golden_to_output_dtype, make_aliasing_preprocess, with_binary_activations

__all__ = []

# Scalar BF16 add follows the device test contract of at most one ULP.
_DEGENERATE_SCALAR_ADD_ULP_THRESHOLD = 1
# Other low-precision scalar arithmetic uses the empirically validated three-ULP
# degenerate-output bound shared with squared_difference.
_DEGENERATE_SCALAR_ARITHMETIC_ULP_THRESHOLD = 3

_preprocess_binary_argument_aliases = make_aliasing_preprocess(
    {
        "input_a": "input_tensor_a",
        "input_b": "input_tensor_b",
        "value": "input_tensor_b",
    }
)


def _preprocess_binary_golden_function_inputs(function_args, function_kwargs):
    """Normalize binary golden arguments and retain TT dtype metadata.
    Records aliases so global comparison can reconstruct canonical keyword names.
    """

    function_args = tuple(function_args)
    original_kwargs = function_kwargs
    golden_args, golden_kwargs = _preprocess_binary_argument_aliases(function_args, function_kwargs)

    input_tensor_a = (
        function_args[0] if function_args else original_kwargs.get("input_tensor_a", original_kwargs.get("input_a"))
    )
    input_tensor_b = (
        function_args[1]
        if len(function_args) > 1
        else original_kwargs.get(
            "input_tensor_b",
            original_kwargs.get("input_b", original_kwargs.get("value")),
        )
    )
    output_tensor = original_kwargs.get("output_tensor")
    golden_kwargs["_ttnn_input_tensor_a_dtype"] = getattr(input_tensor_a, "dtype", None)
    golden_kwargs["_ttnn_input_tensor_b_dtype"] = getattr(input_tensor_b, "dtype", None)
    golden_kwargs["_ttnn_output_tensor_dtype"] = getattr(output_tensor, "dtype", None)
    return golden_args, golden_kwargs


def _is_scalar_like(value):
    """Whether an operand contributes no per-element variation, so PCC against it can degenerate.
    A Python number and a 0-d tensor behave the same way here."""

    return not hasattr(value, "shape") or getattr(value, "ndim", 1) == 0


def _set_binary_scalar_comparison_config(
    output_tensor,
    *,
    has_scalar_operand,
    ulp_threshold,
    _ttnn_input_tensor_a_dtype=None,
    _ttnn_input_tensor_b_dtype=None,
    _ttnn_output_tensor_dtype=None,
):
    """Configure scalar binary comparisons for low-precision output contracts.
    Selects BF8 allclose tolerances or a degenerate-case ULP threshold.
    """

    import torch

    # A scalar first operand has no dtype of its own, so the tensor's arrives as b. Only consult
    # b in that case: widening the block-float tolerance for tensor-tensor calls would loosen
    # comparisons that are correct today.
    block_float = _ttnn_input_tensor_a_dtype == ttnn.bfloat8_b or _ttnn_output_tensor_dtype == ttnn.bfloat8_b
    if _ttnn_input_tensor_a_dtype is None and _ttnn_input_tensor_b_dtype == ttnn.bfloat8_b:
        block_float = True
    if block_float:
        # BF8 scalar and output-buffer results use block quantization, so BF16 ULP is not meaningful.
        # Keep PCC for normal outputs and use the suite's direct tolerance only when PCC is degenerate.
        ttnn.decorators.set_golden_comparison_config(
            output_tensor, method="allclose", scope="degenerate", rtol=0.4, atol=0.35
        )
    elif has_scalar_operand and output_tensor.dtype in (
        torch.bfloat16,
        torch.float16,
    ):
        ttnn.decorators.set_golden_comparison_config(
            output_tensor, method="ulp", scope="degenerate", ulp_threshold=ulp_threshold
        )
    return output_tensor


def _copy_inplace_golden_result(input_tensor_a, output_tensor):
    """Copy a computed golden result back to its caller-visible input alias.
    Propagates or clears the attached comparison policy with the result.
    """

    # Positional in-place operations mutate the first operand even though their host arithmetic is out of place.
    # Copy the computed value and its comparison contract back so the global golden follows the caller-visible alias.
    input_tensor_a.copy_(output_tensor)
    comparison_config = getattr(output_tensor, "_ttnn_comparison_config", None)
    if comparison_config is not None:
        input_tensor_a._ttnn_comparison_config = comparison_config
    elif hasattr(input_tensor_a, "_ttnn_comparison_config"):
        del input_tensor_a._ttnn_comparison_config
    return input_tensor_a


def _make_inplace_golden_function(golden_function):
    """Wrap an out-of-place binary golden for its positional in-place form.
    The global golden of the mutated first operand must follow the caller-visible alias.
    """

    def inplace_golden_function(input_tensor_a, input_tensor_b, *args, _ttnn_global_golden=False, **kwargs):
        output_tensor = golden_function(input_tensor_a, input_tensor_b, *args, **kwargs)
        return _copy_inplace_golden_result(input_tensor_a, output_tensor) if _ttnn_global_golden else output_tensor

    inplace_golden_function._ttnn_mutates_global_inputs = True
    return inplace_golden_function


# The scalar overloads take std::variant<uint32_t, int32_t, float>, so a Python int outside the
# union of the two integer arms is bound as a float and carries their promotion with it.
_SCALAR_INT_ARM_RANGE = (-(1 << 31), 1 << 32)


def _promotable_integer_dtypes():
    """The dtypes whose bits binary_ng would otherwise reinterpret as float. Built lazily because
    ttnn forbids importing torch at module scope, and tolerant of a Torch without uint32."""
    import torch

    return {dtype for dtype in (torch.int32, getattr(torch, "uint32", None)) if dtype is not None}


def _eight_bit_dtypes():
    """Dtypes that wrap in an integer lane on device. Built lazily for the same reason."""
    import torch

    return {torch.int8, torch.uint8}


def _has_float_scalar(input_tensor_a, input_tensor_b):
    """Whether either operand is a scalar the kernel receives on the float arm of its variant.
    That is the scalar's binding, not its value: 2.0 counts and 2 does not, matching the device,
    which keys promotion off the type so an output dtype never depends on a runtime value. An
    integer too wide for both integer arms is bound as a float and so counts as well.

    A 0-d tensor's dtype answers this question even though it does not set the arithmetic width
    -- see _tensor_operand, which keys that off the shaped operand instead."""

    def is_float_scalar(value):
        if not _is_scalar_like(value):
            return False
        dtype = getattr(value, "dtype", None)
        if dtype is not None:
            return dtype.is_floating_point
        if isinstance(value, bool):
            return False
        low, high = _SCALAR_INT_ARM_RANGE
        return isinstance(value, float) or not low <= value < high

    return is_float_scalar(input_tensor_a) or is_float_scalar(input_tensor_b)


def _as_device_scalar(value):
    """A scalar as the kernel receives it. An integer too wide for both integer arms is bound as a
    float, and float32 is spaced 256 apart around 2**31, so the integers just below -2**31 reach
    the kernel rounded to -2**31 -- far enough that the unrounded value wraps to the opposite end
    of the range. Ops that promote get this rounding for free by casting the operand; the ones
    that stay on the integer path have to apply it themselves."""
    import torch

    if isinstance(value, bool) or not isinstance(value, int):
        return value

    low, high = _SCALAR_INT_ARM_RANGE
    if low <= value < high:
        return value

    return int(torch.tensor(value, dtype=torch.float32).item())


def _integer_path_scalars(input_tensor_a, input_tensor_b):
    """Both operands with any float-bound integer scalar rounded as the binding rounds it."""
    return _as_device_scalar(input_tensor_a), _as_device_scalar(input_tensor_b)


def _integral_float_scalars_as_int(input_tensor_a, input_tensor_b, tensor_dtypes=None):
    """Integral float scalars against an integer tensor, converted to the integers the device packs. The tensor is
    32-bit unless tensor_dtypes names other dtypes. Without this, Torch promotes the arithmetic to float32. That
    changes the dtype, loses exactness and skips the wrap an 8-bit lane applies between activations.
    """
    import torch

    if tensor_dtypes is None:
        tensor_dtypes = _promotable_integer_dtypes()
    tensor_operand = _tensor_operand(input_tensor_a, input_tensor_b)
    if not torch.is_tensor(tensor_operand) or tensor_operand.dtype not in tensor_dtypes:
        return input_tensor_a, input_tensor_b

    # The binding receives a Python float as a C++ float, so the device sees it rounded to float32.
    def as_int(value):
        if not isinstance(value, float):
            return value
        bound = torch.tensor(value, dtype=torch.float32).item()
        return int(bound) if bound.is_integer() else value

    return as_int(input_tensor_a), as_int(input_tensor_b)


def _apply_binary_output_dtype(output_tensor, dtype, output_tensor_dtype):
    """Model the stored output dtype selected by dtype or a preallocated output tensor."""
    return golden_to_output_dtype(output_tensor, dtype if dtype is not None else output_tensor_dtype)


def _with_binary_output_dtype(golden_function):
    """Wrap a binary golden computed in its operand dtype so it returns the stored output dtype.
    Register it with _preprocess_binary_golden_function_inputs, which records a preallocated output's dtype.
    """

    def golden_function_with_output_dtype(*args, dtype=None, _ttnn_output_tensor_dtype=None, **kwargs):
        output_tensor = golden_function(*args, _ttnn_output_tensor_dtype=_ttnn_output_tensor_dtype, **kwargs)
        stored_output = _apply_binary_output_dtype(output_tensor, dtype, _ttnn_output_tensor_dtype)
        # The conversion returns a new tensor, which would drop a comparison policy the golden attached.
        return ttnn.decorators._copy_golden_comparison_config(output_tensor, stored_output)

    return golden_function_with_output_dtype


def _promoted_for_float_scalar(input_tensor_a, input_tensor_b):
    """The operands as multiply and divide compute them. A float scalar against a 32-bit integer
    tensor promotes that tensor to float32 on device; the other ops reject the call instead, so
    this is scoped to the two that promote. Resolving it before activations run also stops them
    materializing the scalar into the integer dtype, which would truncate it first."""
    import torch

    promotable = _promotable_integer_dtypes()
    tensor_operand = _tensor_operand(input_tensor_a, input_tensor_b)
    if not torch.is_tensor(tensor_operand) or tensor_operand.dtype not in promotable:
        return input_tensor_a, input_tensor_b
    if not _has_float_scalar(input_tensor_a, input_tensor_b):
        return input_tensor_a, input_tensor_b

    return tuple(
        operand.to(torch.float32) if torch.is_tensor(operand) and operand.dtype in promotable else operand
        for operand in (input_tensor_a, input_tensor_b)
    )


def _tensor_operand(input_tensor_a, input_tensor_b):
    """The operand whose dtype the arithmetic runs in. Scalar-first overloads put a Python number
    in operand a, so dtype-dependent branches must key off this rather than the argument position.
    Scalar-likeness decides it, not tensor-ness: a 0-d tensor paired with a shaped one does not set
    the width, and treating it as the reference skips the unsigned path its partner needs. When
    neither operand is shaped, operand a still has to win -- a 0-d tensor there carries the only
    dtype available, and returning the Python number instead leaves callers dereferencing .dtype
    on an int."""

    if _is_scalar_like(input_tensor_a) and not _is_scalar_like(input_tensor_b):
        return input_tensor_b
    return input_tensor_a


def _matched_operands(input_tensor_a, input_tensor_b, reference):
    """The operands in the caller's argument order, with a scalar first operand materialized.
    integer_golden keys the unsigned width off operand a's dtype, so a scalar there has to
    become a tensor of that width -- a 0-d tensor included, since its own dtype is not the one
    the arithmetic runs in. Operand b is handed over untouched: integer_golden masks a scalar b
    to that width itself, which a plain dtype conversion would reject once it leaves the range."""

    if not _is_scalar_like(input_tensor_a):
        return input_tensor_a, input_tensor_b
    return integer_golden.as_unsigned_tensor(input_tensor_a, reference.dtype), input_tensor_b


def apply_activations(tensor, activations, reference_tensor=None):
    import torch

    if activations and not torch.is_tensor(tensor):
        tensor = torch.as_tensor(
            tensor,
            dtype=getattr(reference_tensor, "dtype", None),
            device=getattr(reference_tensor, "device", None),
        )

    def compare_zero(value, torch_function):
        """Compare tensor values with zero using dtype-compatible semantics.
        Widens unsupported unsigned Torch dtypes before applying the comparison.
        """

        if integer_golden.is_unsigned_dtype(value.dtype):
            return integer_golden.compare(value, 0, torch_function)
        return torch_function(value, 0)

    act_func_map = {
        ttnn.UnaryOpType.RELU: torch.nn.functional.relu,
        ttnn.UnaryOpType.SILU: torch.nn.functional.silu,
        ttnn.UnaryOpType.MISH: torch.nn.functional.mish,
        ttnn.UnaryOpType.SIGMOID: torch.nn.functional.sigmoid,
        ttnn.UnaryOpType.TANH: torch.nn.functional.tanh,
        ttnn.UnaryOpType.LOG: torch.log,
        ttnn.UnaryOpType.SOFTPLUS: torch.nn.functional.softplus,
        ttnn.UnaryOpType.GELU: torch.nn.functional.gelu,
        ttnn.UnaryOpType.GELU_TANH: lambda x: torch.nn.functional.gelu(x, approximate="tanh"),
        ttnn.UnaryOpType.SQRT: torch.sqrt,
        ttnn.UnaryOpType.EXP: torch.exp,
        ttnn.UnaryOpType.RECIP: torch.reciprocal,
        ttnn.UnaryOpType.EQZ: lambda x: x == 0,
        ttnn.UnaryOpType.NEZ: lambda x: x != 0,
        ttnn.UnaryOpType.GTZ: lambda x: compare_zero(x, torch.gt),
        ttnn.UnaryOpType.LTZ: lambda x: compare_zero(x, torch.lt),
        ttnn.UnaryOpType.GEZ: lambda x: compare_zero(x, torch.ge),
        ttnn.UnaryOpType.LEZ: lambda x: compare_zero(x, torch.le),
        ttnn.UnaryOpType.SQUARE: lambda x: (
            integer_golden.binary(x, x, torch.mul) if integer_golden.is_unsigned_dtype(x.dtype) else torch.square(x)
        ),
    }

    # 8-bit operands compute in a wider lane on device and the lane is wrapped to the operand dtype between
    # activations. Torch wraps each step of an 8-bit tensor the same way, so a cast to an integer dtype goes back to
    # that dtype and the later steps wrap as the device does.
    eight_bit_dtype = tensor.dtype if torch.is_tensor(tensor) and tensor.dtype in (torch.int8, torch.uint8) else None

    if activations is not None:
        for activation in activations:
            # The API accepts either a bare enum or a parameter descriptor for fused activations.
            # Normalize both forms before dispatching so comparison goldens match device-side overloads.
            activation_type = getattr(activation, "op_type", activation)
            dtype_before_activation = tensor.dtype
            if activation_type == ttnn.UnaryOpType.TYPECAST:
                params = getattr(activation, "params", ())
                if len(params) < 2:
                    raise ValueError(f"{activation_type} requires source and target dtype parameters")
                tensor = ttnn.get_golden_function(ttnn.typecast)(
                    tensor, ttnn.DataType(int(params[0])), ttnn.DataType(int(params[1]))
                )
                if eight_bit_dtype is not None and not tensor.dtype.is_floating_point:
                    tensor = tensor.to(eight_bit_dtype)
            elif activation_type == ttnn.UnaryOpType.NEG:
                tensor = (
                    integer_golden.binary(tensor, 0, lambda value, _: -value)
                    if integer_golden.is_unsigned_dtype(tensor.dtype)
                    else torch.neg(tensor)
                )
            elif activation_type in (ttnn.UnaryOpType.POWER, ttnn.UnaryOpType.POWER_ITERATIVE):
                params = getattr(activation, "params", ())
                if not params:
                    raise ValueError(f"{activation_type} requires an exponent parameter")
                # Both device power variants have the same mathematical host reference; iterative
                # execution affects implementation accuracy, not the golden function's definition.
                tensor = (
                    integer_golden.power(tensor, params[0])
                    if integer_golden.is_unsigned_dtype(tensor.dtype)
                    else torch.pow(tensor, params[0])
                )
            elif activation_type == ttnn.UnaryOpType.RELU_MAX:
                params = getattr(activation, "params", ())
                if not params:
                    raise ValueError(f"{activation_type} requires a maximum parameter")
                tensor = (
                    integer_golden.clamp(tensor, min_value=0, max_value=params[0])
                    if integer_golden.is_unsigned_dtype(tensor.dtype)
                    else torch.clamp(tensor, min=0, max=params[0])
                )
            else:
                activation_function = act_func_map[activation_type]
                tensor = activation_function(tensor)
                if tensor.dtype == torch.bool:
                    # Torch comparisons return bool. The device keeps 0 and 1 in the operand dtype, which matters
                    # to what follows: bool + bool is a logical or, and bool has no neg or subtract.
                    tensor = tensor.to(dtype_before_activation)
    return tensor


def _golden_function_add(
    input_tensor_a,
    input_tensor_b,
    *args,
    activations=None,
    input_tensor_a_activations=None,
    input_tensor_b_activations=None,
    dtype=None,
    _ttnn_input_tensor_a_dtype=None,
    _ttnn_input_tensor_b_dtype=None,
    _ttnn_output_tensor_dtype=None,
    **kwargs,
):
    # Binary kernels apply operand activations before the elementwise operation and
    # result activations afterward. Mirror that order in comparison-mode goldens.
    # Captured before activations, which materialize a scalar operand into a tensor.
    has_scalar_operand = _is_scalar_like(input_tensor_a) or _is_scalar_like(input_tensor_b)
    input_tensor_a, input_tensor_b = _integral_float_scalars_as_int(
        input_tensor_a, input_tensor_b, _promotable_integer_dtypes() | _eight_bit_dtypes()
    )
    input_tensor_a, input_tensor_b = _integer_path_scalars(input_tensor_a, input_tensor_b)
    input_tensor_a = apply_activations(input_tensor_a, input_tensor_a_activations, input_tensor_b)
    input_tensor_b = apply_activations(input_tensor_b, input_tensor_b_activations, input_tensor_a)
    tensor_operand = _tensor_operand(input_tensor_a, input_tensor_b)
    if integer_golden.is_unsigned_dtype(tensor_operand.dtype):
        # PyTorch lacks unsigned arithmetic kernels; widen and restore TT wraparound.
        wide_a, wide_b = _matched_operands(input_tensor_a, input_tensor_b, tensor_operand)
        output_tensor = integer_golden.binary(wide_a, wide_b, lambda a, b: a + b)
    else:
        output_tensor = input_tensor_a + input_tensor_b
    output_tensor = apply_activations(output_tensor, activations)
    output_tensor = _apply_binary_output_dtype(output_tensor, dtype, _ttnn_output_tensor_dtype)
    return _set_binary_scalar_comparison_config(
        output_tensor,
        has_scalar_operand=has_scalar_operand,
        ulp_threshold=_DEGENERATE_SCALAR_ADD_ULP_THRESHOLD,
        _ttnn_input_tensor_a_dtype=_ttnn_input_tensor_a_dtype,
        _ttnn_input_tensor_b_dtype=_ttnn_input_tensor_b_dtype,
        _ttnn_output_tensor_dtype=_ttnn_output_tensor_dtype,
    )


ttnn.attach_golden_function(
    ttnn.add,
    golden_function=_golden_function_add,
    preprocess_golden_function_inputs=_preprocess_binary_golden_function_inputs,
)
ttnn.attach_golden_function(
    ttnn.add_,
    golden_function=_make_inplace_golden_function(_golden_function_add),
    preprocess_golden_function_inputs=_preprocess_binary_golden_function_inputs,
)


def _golden_function_subtract(
    input_tensor_a,
    input_tensor_b,
    *args,
    activations=None,
    input_tensor_a_activations=None,
    input_tensor_b_activations=None,
    dtype=None,
    _ttnn_input_tensor_a_dtype=None,
    _ttnn_input_tensor_b_dtype=None,
    _ttnn_output_tensor_dtype=None,
    **kwargs,
):
    # Captured before activations, which materialize a scalar operand into a tensor.
    has_scalar_operand = _is_scalar_like(input_tensor_a) or _is_scalar_like(input_tensor_b)
    input_tensor_a, input_tensor_b = _integral_float_scalars_as_int(
        input_tensor_a, input_tensor_b, _promotable_integer_dtypes() | _eight_bit_dtypes()
    )
    input_tensor_a, input_tensor_b = _integer_path_scalars(input_tensor_a, input_tensor_b)
    input_tensor_a = apply_activations(input_tensor_a, input_tensor_a_activations, input_tensor_b)
    input_tensor_b = apply_activations(input_tensor_b, input_tensor_b_activations, input_tensor_a)
    tensor_operand = _tensor_operand(input_tensor_a, input_tensor_b)
    if integer_golden.is_unsigned_dtype(tensor_operand.dtype):
        # PyTorch lacks unsigned arithmetic kernels; widen and restore TT wraparound.
        wide_a, wide_b = _matched_operands(input_tensor_a, input_tensor_b, tensor_operand)
        output_tensor = integer_golden.binary(wide_a, wide_b, lambda a, b: a - b)
    else:
        output_tensor = input_tensor_a - input_tensor_b
    output_tensor = apply_activations(output_tensor, activations)
    output_tensor = _apply_binary_output_dtype(output_tensor, dtype, _ttnn_output_tensor_dtype)
    return _set_binary_scalar_comparison_config(
        output_tensor,
        has_scalar_operand=has_scalar_operand,
        ulp_threshold=_DEGENERATE_SCALAR_ARITHMETIC_ULP_THRESHOLD,
        _ttnn_input_tensor_a_dtype=_ttnn_input_tensor_a_dtype,
        _ttnn_input_tensor_b_dtype=_ttnn_input_tensor_b_dtype,
        _ttnn_output_tensor_dtype=_ttnn_output_tensor_dtype,
    )


ttnn.attach_golden_function(
    ttnn.subtract,
    golden_function=_golden_function_subtract,
    preprocess_golden_function_inputs=_preprocess_binary_golden_function_inputs,
)
ttnn.attach_golden_function(
    ttnn.subtract_,
    golden_function=_make_inplace_golden_function(_golden_function_subtract),
    preprocess_golden_function_inputs=_preprocess_binary_golden_function_inputs,
)


def _golden_function_rsub(
    input_tensor_a,
    input_tensor_b,
    *args,
    activations=None,
    input_tensor_a_activations=None,
    input_tensor_b_activations=None,
    dtype=None,
    _ttnn_input_tensor_a_dtype=None,
    _ttnn_input_tensor_b_dtype=None,
    _ttnn_output_tensor_dtype=None,
    **kwargs,
):
    # Captured before activations, which materialize a scalar operand into a tensor.
    has_scalar_operand = _is_scalar_like(input_tensor_a) or _is_scalar_like(input_tensor_b)
    input_tensor_a, input_tensor_b = _integral_float_scalars_as_int(input_tensor_a, input_tensor_b)
    input_tensor_a, input_tensor_b = _integer_path_scalars(input_tensor_a, input_tensor_b)
    input_tensor_a = apply_activations(input_tensor_a, input_tensor_a_activations, input_tensor_b)
    input_tensor_b = apply_activations(input_tensor_b, input_tensor_b_activations, input_tensor_a)
    tensor_operand = _tensor_operand(input_tensor_a, input_tensor_b)
    if integer_golden.is_unsigned_dtype(tensor_operand.dtype):
        # PyTorch lacks unsigned arithmetic kernels; widen and restore TT wraparound.
        wide_a, wide_b = _matched_operands(input_tensor_a, input_tensor_b, tensor_operand)
        output_tensor = integer_golden.binary(wide_a, wide_b, lambda a, b: b - a)
    else:
        output_tensor = input_tensor_b - input_tensor_a
    output_tensor = apply_activations(output_tensor, activations)
    output_tensor = _apply_binary_output_dtype(output_tensor, dtype, _ttnn_output_tensor_dtype)
    return _set_binary_scalar_comparison_config(
        output_tensor,
        has_scalar_operand=has_scalar_operand,
        ulp_threshold=_DEGENERATE_SCALAR_ARITHMETIC_ULP_THRESHOLD,
        _ttnn_input_tensor_a_dtype=_ttnn_input_tensor_a_dtype,
        _ttnn_input_tensor_b_dtype=_ttnn_input_tensor_b_dtype,
        _ttnn_output_tensor_dtype=_ttnn_output_tensor_dtype,
    )


ttnn.attach_golden_function(
    ttnn.rsub,
    golden_function=_golden_function_rsub,
    preprocess_golden_function_inputs=_preprocess_binary_golden_function_inputs,
)
ttnn.attach_golden_function(
    ttnn.rsub_,
    golden_function=_make_inplace_golden_function(_golden_function_rsub),
    preprocess_golden_function_inputs=_preprocess_binary_golden_function_inputs,
)


def _golden_function_multiply(
    input_tensor_a,
    input_tensor_b,
    *args,
    activations=None,
    input_tensor_a_activations=None,
    input_tensor_b_activations=None,
    dtype=None,
    _ttnn_input_tensor_a_dtype=None,
    _ttnn_input_tensor_b_dtype=None,
    _ttnn_output_tensor_dtype=None,
    **kwargs,
):
    # Captured before activations, which materialize a scalar operand into a tensor.
    has_scalar_operand = _is_scalar_like(input_tensor_a) or _is_scalar_like(input_tensor_b)
    input_tensor_a, input_tensor_b = _integral_float_scalars_as_int(input_tensor_a, input_tensor_b, _eight_bit_dtypes())
    input_tensor_a, input_tensor_b = _promoted_for_float_scalar(input_tensor_a, input_tensor_b)
    input_tensor_a = apply_activations(input_tensor_a, input_tensor_a_activations, input_tensor_b)
    input_tensor_b = apply_activations(input_tensor_b, input_tensor_b_activations, input_tensor_a)
    tensor_operand = _tensor_operand(input_tensor_a, input_tensor_b)
    if integer_golden.is_unsigned_dtype(tensor_operand.dtype):
        # PyTorch lacks unsigned arithmetic kernels; widen and restore TT wraparound.
        wide_a, wide_b = _matched_operands(input_tensor_a, input_tensor_b, tensor_operand)
        output_tensor = integer_golden.binary(wide_a, wide_b, lambda a, b: a * b)
    else:
        output_tensor = input_tensor_a * input_tensor_b
    output_tensor = apply_activations(output_tensor, activations)
    output_tensor = _apply_binary_output_dtype(output_tensor, dtype, _ttnn_output_tensor_dtype)
    return _set_binary_scalar_comparison_config(
        output_tensor,
        has_scalar_operand=has_scalar_operand,
        ulp_threshold=_DEGENERATE_SCALAR_ARITHMETIC_ULP_THRESHOLD,
        _ttnn_input_tensor_a_dtype=_ttnn_input_tensor_a_dtype,
        _ttnn_input_tensor_b_dtype=_ttnn_input_tensor_b_dtype,
        _ttnn_output_tensor_dtype=_ttnn_output_tensor_dtype,
    )


ttnn.attach_golden_function(
    ttnn.multiply,
    golden_function=_golden_function_multiply,
    preprocess_golden_function_inputs=_preprocess_binary_golden_function_inputs,
)
ttnn.attach_golden_function(
    ttnn.multiply_,
    golden_function=_make_inplace_golden_function(_golden_function_multiply),
    preprocess_golden_function_inputs=_preprocess_binary_golden_function_inputs,
)


def _golden_function(input_tensor_a, input_tensor_b, *args, **kwargs):
    import torch

    return torch.eq(input_tensor_a, input_tensor_b)


ttnn.attach_golden_function(
    ttnn.eq,
    golden_function=_with_binary_output_dtype(with_binary_activations(_golden_function)),
    preprocess_golden_function_inputs=_preprocess_binary_golden_function_inputs,
)


def _golden_function(input_tensor_a, input_tensor_b, *args, **kwargs):
    import torch

    return torch.ne(input_tensor_a, input_tensor_b)


ttnn.attach_golden_function(
    ttnn.ne,
    golden_function=_with_binary_output_dtype(with_binary_activations(_golden_function)),
    preprocess_golden_function_inputs=_preprocess_binary_golden_function_inputs,
)


def _golden_function(input_tensor_a, input_tensor_b, *args, **kwargs):
    import torch

    if integer_golden.is_unsigned_dtype(input_tensor_a.dtype):
        # Compare widened unsigned values because PyTorch has no UInt16/UInt32 kernel.
        return integer_golden.compare(input_tensor_a, input_tensor_b, torch.gt)
    return torch.gt(input_tensor_a, input_tensor_b)


ttnn.attach_golden_function(
    ttnn.gt,
    golden_function=_with_binary_output_dtype(with_binary_activations(_golden_function)),
    preprocess_golden_function_inputs=_preprocess_binary_golden_function_inputs,
)


def _golden_function(input_tensor_a, input_tensor_b, *args, **kwargs):
    import torch

    if integer_golden.is_unsigned_dtype(input_tensor_a.dtype):
        # Compare widened unsigned values because PyTorch has no UInt16/UInt32 kernel.
        return integer_golden.compare(input_tensor_a, input_tensor_b, torch.ge)
    return torch.ge(input_tensor_a, input_tensor_b)


ttnn.attach_golden_function(
    ttnn.ge,
    golden_function=_with_binary_output_dtype(with_binary_activations(_golden_function)),
    preprocess_golden_function_inputs=_preprocess_binary_golden_function_inputs,
)


def _golden_function(input_tensor_a, input_tensor_b, *args, **kwargs):
    import torch

    if integer_golden.is_unsigned_dtype(input_tensor_a.dtype):
        # Compare widened unsigned values because PyTorch has no UInt16/UInt32 kernel.
        return integer_golden.compare(input_tensor_a, input_tensor_b, torch.lt)
    return torch.lt(input_tensor_a, input_tensor_b)


ttnn.attach_golden_function(
    ttnn.lt,
    golden_function=_with_binary_output_dtype(with_binary_activations(_golden_function)),
    preprocess_golden_function_inputs=_preprocess_binary_golden_function_inputs,
)


def _golden_function(input_tensor_a, input_tensor_b, *args, **kwargs):
    import torch

    if integer_golden.is_unsigned_dtype(input_tensor_a.dtype):
        # Compare widened unsigned values because PyTorch has no UInt16/UInt32 kernel.
        return integer_golden.compare(input_tensor_a, input_tensor_b, torch.le)
    return torch.le(input_tensor_a, input_tensor_b)


ttnn.attach_golden_function(
    ttnn.le,
    golden_function=_with_binary_output_dtype(with_binary_activations(_golden_function)),
    preprocess_golden_function_inputs=_preprocess_binary_golden_function_inputs,
)


def _golden_function(input_tensor_a, input_tensor_b, *args, **kwargs):
    import torch

    if integer_golden.is_unsigned_dtype(input_tensor_a.dtype):
        # Preserve in-place golden state while evaluating unsupported unsigned logic.
        input_tensor_a.copy_(integer_golden.logical(input_tensor_a, input_tensor_b, torch.logical_and))
        return input_tensor_a
    return input_tensor_a.logical_and_(input_tensor_b)


ttnn.attach_golden_function(
    ttnn.logical_and_, golden_function=with_binary_activations(_golden_function, mutates_first_operand=True)
)


def _golden_function(input_tensor_a, input_tensor_b, *args, **kwargs):
    import torch

    if integer_golden.is_unsigned_dtype(input_tensor_a.dtype):
        # Preserve in-place golden state while evaluating unsupported unsigned logic.
        input_tensor_a.copy_(integer_golden.logical(input_tensor_a, input_tensor_b, torch.logical_or))
        return input_tensor_a
    return input_tensor_a.logical_or_(input_tensor_b)


ttnn.attach_golden_function(
    ttnn.logical_or_, golden_function=with_binary_activations(_golden_function, mutates_first_operand=True)
)


def _golden_function(input_tensor_a, input_tensor_b, *args, **kwargs):
    import torch

    if integer_golden.is_unsigned_dtype(input_tensor_a.dtype):
        # Preserve in-place golden state while evaluating unsupported unsigned logic.
        input_tensor_a.copy_(integer_golden.logical(input_tensor_a, input_tensor_b, torch.logical_xor))
        return input_tensor_a
    return input_tensor_a.logical_xor_(input_tensor_b)


ttnn.attach_golden_function(
    ttnn.logical_xor_, golden_function=with_binary_activations(_golden_function, mutates_first_operand=True)
)


def _golden_function(input_tensor_a, input_tensor_b, *args, **kwargs):
    import torch

    return torch.ldexp(input_tensor_a, input_tensor_b)


ttnn.attach_golden_function(
    ttnn.ldexp,
    golden_function=_with_binary_output_dtype(with_binary_activations(_golden_function)),
    preprocess_golden_function_inputs=_preprocess_binary_golden_function_inputs,
)
ttnn.attach_golden_function(
    ttnn.ldexp_, golden_function=_make_inplace_golden_function(with_binary_activations(_golden_function))
)


def _golden_function(input_tensor_a, input_tensor_b, *args, **kwargs):
    import torch

    return torch.logaddexp(input_tensor_a, input_tensor_b)


ttnn.attach_golden_function(
    ttnn.logaddexp,
    golden_function=_with_binary_output_dtype(with_binary_activations(_golden_function)),
    preprocess_golden_function_inputs=_preprocess_binary_golden_function_inputs,
)
ttnn.attach_golden_function(
    ttnn.logaddexp_, golden_function=_make_inplace_golden_function(with_binary_activations(_golden_function))
)


def _golden_function(input_tensor_a, input_tensor_b, *args, **kwargs):
    import torch

    return torch.logaddexp2(input_tensor_a, input_tensor_b)


ttnn.attach_golden_function(
    ttnn.logaddexp2,
    golden_function=_with_binary_output_dtype(with_binary_activations(_golden_function)),
    preprocess_golden_function_inputs=_preprocess_binary_golden_function_inputs,
)
ttnn.attach_golden_function(
    ttnn.logaddexp2_, golden_function=_make_inplace_golden_function(with_binary_activations(_golden_function))
)


def _golden_function_divide(
    input_tensor_a,
    input_tensor_b,
    *args,
    rounding_mode=None,
    fast_and_approximate_mode=False,
    activations=None,
    input_tensor_a_activations=None,
    input_tensor_b_activations=None,
    dtype=None,
    _ttnn_input_tensor_a_dtype=None,
    _ttnn_input_tensor_b_dtype=None,
    _ttnn_output_tensor_dtype=None,
    **kwargs,
):
    import torch

    # Both captured before activations, which materialize a scalar operand into a tensor of the
    # other operand's dtype -- that erases the scalar's own type, and with it the promotion a
    # float scalar forces on an INT32 tensor.
    has_scalar_operand = _is_scalar_like(input_tensor_a) or _is_scalar_like(input_tensor_b)
    input_tensor_a, input_tensor_b = _promoted_for_float_scalar(input_tensor_a, input_tensor_b)
    input_tensor_a = apply_activations(input_tensor_a, input_tensor_a_activations, input_tensor_b)
    input_tensor_b = apply_activations(input_tensor_b, input_tensor_b_activations, input_tensor_a)
    tensor_operand = _tensor_operand(input_tensor_a, input_tensor_b)

    if args and rounding_mode is None:
        # Direct golden callers may pass rounding_mode as the third positional argument.
        # Normalize it here so their reference follows the same trunc/floor path as the device call.
        rounding_mode = args[0]

    # The promotion above already moved a float-scalar division off INT32, so reaching here means
    # both operands are integral and the quotient is exact.
    if tensor_operand.dtype == torch.int32 and rounding_mode in ("trunc", "floor"):
        # Widen integer division so the golden does not take the float32 quotient path.
        wide_a, wide_b = (
            operand.to(torch.int64) if torch.is_tensor(operand) else operand
            for operand in (input_tensor_a, input_tensor_b)
        )
        output_tensor = torch.div(wide_a, wide_b, rounding_mode=rounding_mode).to(torch.int32)
    else:
        output_tensor = torch.divide(input_tensor_a, input_tensor_b, rounding_mode=rounding_mode)
    output_tensor = apply_activations(output_tensor, activations)
    output_tensor = _apply_binary_output_dtype(output_tensor, dtype, _ttnn_output_tensor_dtype)
    if (
        tensor_operand.dtype == torch.bfloat16
        and fast_and_approximate_mode
        and rounding_mode is None
        and bool(torch.any(input_tensor_b == 0) if torch.is_tensor(input_tensor_b) else input_tensor_b == 0)
    ):
        # Fast BF16 division by zero is intentionally outside the operation's numerical contract.
        # Preserve its global golden state, but do not fail before the caller's existing skip is reached.
        ttnn.decorators.set_golden_comparison_config(output_tensor, method="skip", scope="all")
        return output_tensor
    return _set_binary_scalar_comparison_config(
        output_tensor,
        has_scalar_operand=has_scalar_operand,
        ulp_threshold=_DEGENERATE_SCALAR_ARITHMETIC_ULP_THRESHOLD,
        _ttnn_input_tensor_a_dtype=_ttnn_input_tensor_a_dtype,
        _ttnn_input_tensor_b_dtype=_ttnn_input_tensor_b_dtype,
        _ttnn_output_tensor_dtype=_ttnn_output_tensor_dtype,
    )


ttnn.attach_golden_function(
    ttnn.divide,
    golden_function=_golden_function_divide,
    preprocess_golden_function_inputs=_preprocess_binary_golden_function_inputs,
)
ttnn.attach_golden_function(
    ttnn.divide_,
    golden_function=_make_inplace_golden_function(_golden_function_divide),
    preprocess_golden_function_inputs=_preprocess_binary_golden_function_inputs,
)


def _golden_function_assign(
    input_tensor=None,
    *args,
    memory_config=None,
    dtype=None,
    output_tensor=None,
    input_a=None,
    input_b=None,
    **kwargs,
):
    # Accommodate both nanobind overloads while preserving their public argument names.
    source_tensor = input_tensor if input_tensor is not None else input_a
    if source_tensor is None:
        raise TypeError("ttnn.assign golden requires input_tensor or input_a")
    if args and input_b is None:
        input_b = args[0]

    if dtype is not None:
        typecast_golden_function = ttnn.get_golden_function(ttnn.typecast)
        return typecast_golden_function(source_tensor, output_dtype=dtype)

    # The destination overload casts to input_b's storage dtype.
    return source_tensor.to(input_b.dtype) if input_b is not None else source_tensor.clone()


ttnn.attach_golden_function(ttnn.assign, golden_function=_golden_function_assign)


def _golden_function(a, b, *args, fast_and_approximate_mode=False, **kwargs):
    import torch

    output_tensor = torch.nn.functional.gelu(torch.add(a, b))
    if fast_and_approximate_mode:
        # The device runs the lookup-table gelu here, which is deliberately outside the accurate
        # reference's numerical contract, so comparing it against torch would always fail.
        ttnn.decorators.set_golden_comparison_config(output_tensor, method="skip", scope="all")
    return output_tensor


# The scalar overload runs on the unary path, which accepts activations but never applies them.
_golden_function_bias_gelu = with_binary_activations(_golden_function, scalar_overload_applies=False)

ttnn.attach_golden_function(
    ttnn.bias_gelu,
    golden_function=_with_binary_output_dtype(_golden_function_bias_gelu),
    preprocess_golden_function_inputs=_preprocess_binary_golden_function_inputs,
)
ttnn.attach_golden_function(ttnn.bias_gelu_, golden_function=_make_inplace_golden_function(_golden_function_bias_gelu))


def _golden_function_squared_difference(
    input_tensor_a,
    input_tensor_b,
    *args,
    activations=None,
    input_tensor_a_activations=None,
    input_tensor_b_activations=None,
    dtype=None,
    _ttnn_input_tensor_a_dtype=None,
    _ttnn_output_tensor_dtype=None,
    **kwargs,
):
    import torch

    input_tensor_a, input_tensor_b = _integral_float_scalars_as_int(input_tensor_a, input_tensor_b)
    input_tensor_a, input_tensor_b = _integer_path_scalars(input_tensor_a, input_tensor_b)
    input_tensor_a = apply_activations(input_tensor_a, input_tensor_a_activations, input_tensor_b)
    input_tensor_b = apply_activations(input_tensor_b, input_tensor_b_activations, input_tensor_a)
    tensor_operand = _tensor_operand(input_tensor_a, input_tensor_b)
    if integer_golden.is_unsigned_dtype(tensor_operand.dtype):
        # Widen unsigned subtraction and square before restoring TTNN wraparound.
        wide_a, wide_b = _matched_operands(input_tensor_a, input_tensor_b, tensor_operand)
        output_tensor = integer_golden.binary(wide_a, wide_b, lambda a, b: torch.square(torch.sub(a, b)))
    else:
        output_tensor = torch_squared_difference(input_tensor_a, input_tensor_b)
    output_tensor = apply_activations(output_tensor, activations)
    output_tensor = _apply_binary_output_dtype(output_tensor, dtype, _ttnn_output_tensor_dtype)
    # Singleton low-precision squared-difference results are validated to three ULP.
    # Mark this golden explicitly instead of weakening all constant-tensor comparisons.
    if _ttnn_input_tensor_a_dtype == ttnn.bfloat8_b or _ttnn_output_tensor_dtype == ttnn.bfloat8_b:
        ttnn.decorators.set_golden_comparison_config(
            output_tensor, method="allclose", scope="degenerate", rtol=0.4, atol=0.35
        )
    elif output_tensor.dtype in (torch.bfloat16, torch.float16):
        ttnn.decorators.set_golden_comparison_config(
            output_tensor,
            method="ulp",
            scope="degenerate",
            ulp_threshold=_DEGENERATE_SCALAR_ARITHMETIC_ULP_THRESHOLD,
        )
    return output_tensor


ttnn.attach_golden_function(
    ttnn.squared_difference,
    golden_function=_golden_function_squared_difference,
    preprocess_golden_function_inputs=_preprocess_binary_golden_function_inputs,
)
ttnn.attach_golden_function(
    ttnn.squared_difference_,
    golden_function=_make_inplace_golden_function(_golden_function_squared_difference),
    preprocess_golden_function_inputs=_preprocess_binary_golden_function_inputs,
)


def _golden_function_addalpha(input_tensor_a, input_tensor_b, alpha, *args, **kwargs):
    import torch

    return torch.add(input_tensor_a, input_tensor_b, alpha=alpha)


ttnn.attach_golden_function(ttnn.addalpha, golden_function=_golden_function_addalpha)


def _golden_function_subalpha(input_tensor_a, input_tensor_b, alpha, *args, **kwargs):
    import torch

    return torch.sub(input_tensor_a, input_tensor_b, alpha=alpha)


ttnn.attach_golden_function(ttnn.subalpha, golden_function=_golden_function_subalpha)


def _golden_function_xlogy(input_tensor_a, input_tensor_b, *args, **kwargs):
    import torch

    return torch.xlogy(input_tensor_a, input_tensor_b)


ttnn.attach_golden_function(
    ttnn.xlogy,
    golden_function=_with_binary_output_dtype(with_binary_activations(_golden_function_xlogy)),
    preprocess_golden_function_inputs=_preprocess_binary_golden_function_inputs,
)


def _golden_function_hypot(input_tensor_a, input_tensor_b, *args, **kwargs):
    import torch

    return torch.hypot(input_tensor_a, input_tensor_b)


ttnn.attach_golden_function(ttnn.hypot, golden_function=_golden_function_hypot)


def _golden_function_situ_glu(gate, up, beta1, beta2, *args, **kwargs):
    import torch

    g = gate.to(torch.float32)
    u = up.to(torch.float32)
    situ_a = beta1 * torch.tanh(g / beta1) * torch.sigmoid(g)
    up_half = beta2 * torch.tanh(u / beta2)
    # Stays fp32, like the other goldens here: rounding it to the input dtype would make a ULP
    # comparison measure the golden's own rounding as much as the kernel's error.
    return situ_a * up_half


ttnn.attach_golden_function(ttnn.situ_glu, golden_function=_golden_function_situ_glu)


def _golden_function_clamped_silu_glu(gate, up, limit, *args, **kwargs):
    import torch

    gate_c = torch.clamp(gate.to(torch.float32), max=limit)
    up_c = torch.clamp(up.to(torch.float32), min=-limit, max=limit)
    # fp32: rounding to the input dtype would make a ULP comparison measure the golden's rounding.
    return torch.nn.functional.silu(gate_c) * up_c


ttnn.attach_golden_function(ttnn.clamped_silu_glu, golden_function=_golden_function_clamped_silu_glu)


def _make_extremum_golden(torch_name):
    def golden_function(
        input_tensor_a,
        input_tensor_b,
        *args,
        activations=None,
        input_tensor_a_activations=None,
        input_tensor_b_activations=None,
        **kwargs,
    ):
        import torch

        torch_function = getattr(torch, torch_name)
        if not torch.is_tensor(input_tensor_b):
            # The scalar overload runs on the unary path, which accepts activations but never applies them.
            activations = input_tensor_a_activations = input_tensor_b_activations = None
        # The tensor overload shares the binary kernel contract: operand activations first, result activations last.
        input_tensor_a = apply_activations(input_tensor_a, input_tensor_a_activations, input_tensor_b)
        input_tensor_b = apply_activations(input_tensor_b, input_tensor_b_activations, input_tensor_a)
        if integer_golden.is_unsigned_dtype(input_tensor_a.dtype):
            # Evaluate unsupported unsigned min/max in int64 and restore the input dtype.
            output_tensor = integer_golden.binary(input_tensor_a, input_tensor_b, torch_function)
        else:
            if not torch.is_tensor(input_tensor_b):
                # PyTorch min/max requires two tensors even though TTNN accepts a scalar operand.
                input_tensor_b = torch.tensor(input_tensor_b, dtype=input_tensor_a.dtype, device=input_tensor_a.device)
            output_tensor = torch_function(input_tensor_a, input_tensor_b)
        return apply_activations(output_tensor, activations)

    return golden_function


ttnn.attach_golden_function(
    ttnn.maximum,
    golden_function=_with_binary_output_dtype(_make_extremum_golden("maximum")),
    preprocess_golden_function_inputs=_preprocess_binary_golden_function_inputs,
)

ttnn.attach_golden_function(
    ttnn.minimum,
    golden_function=_with_binary_output_dtype(_make_extremum_golden("minimum")),
    preprocess_golden_function_inputs=_preprocess_binary_golden_function_inputs,
)


def _golden_function_logical_xor(input_tensor_a, input_tensor_b, *args, **kwargs):
    import torch

    if integer_golden.is_unsigned_dtype(input_tensor_a.dtype):
        # Convert unsigned operands to truth values before applying host logical kernels.
        return integer_golden.logical(input_tensor_a, input_tensor_b, torch.logical_xor)
    return torch.logical_xor(input_tensor_a, input_tensor_b)


ttnn.attach_golden_function(
    ttnn.logical_xor,
    golden_function=_with_binary_output_dtype(with_binary_activations(_golden_function_logical_xor)),
    preprocess_golden_function_inputs=_preprocess_binary_golden_function_inputs,
)


def _golden_function_logical_and(input_tensor_a, input_tensor_b, *args, **kwargs):
    import torch

    if integer_golden.is_unsigned_dtype(input_tensor_a.dtype):
        # Convert unsigned operands to truth values before applying host logical kernels.
        return integer_golden.logical(input_tensor_a, input_tensor_b, torch.logical_and)
    return torch.logical_and(input_tensor_a, input_tensor_b)


ttnn.attach_golden_function(
    ttnn.logical_and,
    golden_function=_with_binary_output_dtype(with_binary_activations(_golden_function_logical_and)),
    preprocess_golden_function_inputs=_preprocess_binary_golden_function_inputs,
)


def _golden_function_logical_or(input_tensor_a, input_tensor_b, *args, **kwargs):
    import torch

    if integer_golden.is_unsigned_dtype(input_tensor_a.dtype):
        # Convert unsigned operands to truth values before applying host logical kernels.
        return integer_golden.logical(input_tensor_a, input_tensor_b, torch.logical_or)
    return torch.logical_or(input_tensor_a, input_tensor_b)


ttnn.attach_golden_function(
    ttnn.logical_or,
    golden_function=_with_binary_output_dtype(with_binary_activations(_golden_function_logical_or)),
    preprocess_golden_function_inputs=_preprocess_binary_golden_function_inputs,
)


def _golden_function_atan2(input_tensor_a, input_tensor_b, *args, **kwargs):
    import torch

    return torch.atan2(input_tensor_a, input_tensor_b)


ttnn.attach_golden_function(ttnn.atan2, golden_function=_golden_function_atan2)


def _golden_function_nextafter(input_tensor_a, input_tensor_b, *args, **kwargs):
    import torch

    return torch.nextafter(input_tensor_a, input_tensor_b)


ttnn.attach_golden_function(ttnn.nextafter, golden_function=_golden_function_nextafter)


def _golden_function_isclose(input_tensor_a, input_tensor_b, *args, rtol=1e-05, atol=1e-08, equal_nan=False, **kwargs):
    import torch

    if torch.is_tensor(input_tensor_b) and torch.int32 in (input_tensor_a.dtype, input_tensor_b.dtype):
        # Binary-ng evaluates INT32 isclose through FLOAT32, including mixed INT32/BF16 inputs.
        # Match that promotion explicitly instead of relying on PyTorch's BF16 common dtype.
        input_tensor_a = input_tensor_a.to(torch.float32)
        input_tensor_b = input_tensor_b.to(torch.float32)
    elif torch.is_tensor(input_tensor_b) and input_tensor_a.dtype != input_tensor_b.dtype:
        common_dtype = torch.promote_types(input_tensor_a.dtype, input_tensor_b.dtype)
        input_tensor_a = input_tensor_a.to(common_dtype)
        input_tensor_b = input_tensor_b.to(common_dtype)
    return torch.isclose(input_tensor_a, input_tensor_b, rtol=rtol, atol=atol, equal_nan=equal_nan)


ttnn.attach_golden_function(ttnn.isclose, golden_function=_golden_function_isclose)


# Public ttnn.divide is aliased to ttnn.div after operation modules load.
# Reuse the same scalar, output-buffer, and special-value contract on the surviving operation object.
ttnn.attach_golden_function(
    ttnn.div,
    golden_function=_golden_function_divide,
    preprocess_golden_function_inputs=_preprocess_binary_golden_function_inputs,
)


def _golden_function_div_no_nan(input_tensor_a, input_tensor_b, *args, **kwargs):
    import torch

    if isinstance(input_tensor_b, float):
        if input_tensor_b == 0:
            return torch.zeros_like(input_tensor_a)
        else:
            return input_tensor_a / input_tensor_b
    else:
        return torch.where(input_tensor_b == 0, 0, input_tensor_a / input_tensor_b)


ttnn.attach_golden_function(ttnn.div_no_nan, golden_function=_golden_function_div_no_nan)


def _golden_function_floor_div(input_tensor_a, input_tensor_b, *args, **kwargs):
    import torch

    return torch.floor_divide(input_tensor_a, input_tensor_b)


ttnn.attach_golden_function(ttnn.floor_div, golden_function=_golden_function_floor_div)


def _golden_function_remainder(
    input_tensor_a,
    input_tensor_b,
    *args,
    device=None,
    activations=None,
    input_tensor_a_activations=None,
    input_tensor_b_activations=None,
    **kwargs,
):
    import torch

    # Remainder follows the same operand-before/result-after activation ordering as binary-ng.
    # Applying it here also preserves unsigned widening before restoring TTNN wraparound.
    input_tensor_a = apply_activations(input_tensor_a, input_tensor_a_activations)
    input_tensor_b = apply_activations(input_tensor_b, input_tensor_b_activations, input_tensor_a)
    input_dtype = input_tensor_a.dtype
    if integer_golden.is_unsigned_dtype(input_dtype):
        result = integer_golden.binary(input_tensor_a, input_tensor_b, torch.remainder)
        return apply_activations(result, activations)
    if not torch.is_tensor(input_tensor_b):
        if input_dtype == torch.bfloat16:
            input_tensor_a = input_tensor_a.float()

    result = torch.remainder(input_tensor_a, input_tensor_b)

    if input_dtype == torch.bfloat16:
        result = result.bfloat16()
    result = apply_activations(result, activations)
    if input_dtype == torch.bfloat16 and not torch.is_tensor(input_tensor_b):
        # Tiny scalar divisors are accepted by absolute error, while zero divisors may encode
        # the same undefined positions as NaN or infinity depending on the device path.
        ttnn.decorators.set_golden_comparison_config(
            result, method="allclose", scope="all", rtol=0.0, atol=0.001, nonfinite="mask"
        )
    return result


ttnn.attach_golden_function(
    ttnn.remainder,
    golden_function=_with_binary_output_dtype(_golden_function_remainder),
    preprocess_golden_function_inputs=_preprocess_binary_golden_function_inputs,
)


def _golden_function_fmod(input_tensor_a, input_tensor_b, *args, device=None, **kwargs):
    import torch

    # Comparison-mode golden calls do not provide the unused device argument.
    input_dtype = input_tensor_a.dtype
    if not torch.is_tensor(input_tensor_b):
        if input_dtype == torch.bfloat16:
            input_tensor_a = input_tensor_a.float()
        result = torch.fmod(input_tensor_a, input_tensor_b)
        if input_dtype == torch.bfloat16:
            result = result.bfloat16()
    else:
        result = torch.fmod(input_tensor_a, input_tensor_b)

    if input_dtype == torch.bfloat16 and not torch.is_tensor(input_tensor_b):
        # Scalar BF16 fmod has the same tiny-divisor and zero-divisor contract as remainder.
        # Use direct absolute error and compare only the placement of nonfinite results.
        ttnn.decorators.set_golden_comparison_config(
            result, method="allclose", scope="all", rtol=0.0, atol=0.001, nonfinite="mask"
        )
    return result


ttnn.attach_golden_function(ttnn.fmod, golden_function=_golden_function_fmod)


def torch_squared_difference(x, y, *args, **kwargs):
    import torch

    return torch.square(torch.sub(x, y))


def _golden_function_outer(input_tensor_a, input_tensor_b, *args, _ttnn_input_tensor_a_dtype=None, **kwargs):
    import torch

    if input_tensor_a.dim() == 1 and input_tensor_b.dim() == 1:
        result = torch.outer(input_tensor_a, input_tensor_b)
    else:
        result = torch.einsum("...i,...j->...ij", input_tensor_a, input_tensor_b)
    if _ttnn_input_tensor_a_dtype == ttnn.bfloat8_b:
        # A one-element BF8 outer product carries block-float quantization for which PCC is undefined.
        # Retain PCC elsewhere and use the operation's scalar-output tolerance only in that case.
        ttnn.decorators.set_golden_comparison_config(result, method="allclose", scope="degenerate", rtol=0.05, atol=2.0)
    return result


ttnn.attach_golden_function(
    ttnn.outer,
    golden_function=_golden_function_outer,
    preprocess_golden_function_inputs=_preprocess_binary_golden_function_inputs,
)


def _golden_function_polyval(input_tensor_a, coeffs, *args, **kwargs):
    result = 0.0
    for coeff in coeffs:
        result = result * input_tensor_a + coeff
    return result


ttnn.attach_golden_function(ttnn.polyval, golden_function=_golden_function_polyval)


def _golden_function_gt_(input_tensor_a, input_tensor_b, *args, **kwargs):
    import torch

    if integer_golden.is_unsigned_dtype(input_tensor_a.dtype):
        # Preserve in-place golden state while comparing widened unsigned values.
        input_tensor_a.copy_(integer_golden.compare(input_tensor_a, input_tensor_b, torch.gt))
        return input_tensor_a
    return input_tensor_a.gt_(input_tensor_b)


ttnn.attach_golden_function(
    ttnn.gt_, golden_function=with_binary_activations(_golden_function_gt_, mutates_first_operand=True)
)


def _golden_function_le_(input_tensor_a, input_tensor_b, *args, **kwargs):
    import torch

    if integer_golden.is_unsigned_dtype(input_tensor_a.dtype):
        # Preserve in-place golden state while comparing widened unsigned values.
        input_tensor_a.copy_(integer_golden.compare(input_tensor_a, input_tensor_b, torch.le))
        return input_tensor_a
    return input_tensor_a.le_(input_tensor_b)


ttnn.attach_golden_function(
    ttnn.le_, golden_function=with_binary_activations(_golden_function_le_, mutates_first_operand=True)
)


def _golden_function_lt_(input_tensor_a, input_tensor_b, *args, **kwargs):
    import torch

    if integer_golden.is_unsigned_dtype(input_tensor_a.dtype):
        # Preserve in-place golden state while comparing widened unsigned values.
        input_tensor_a.copy_(integer_golden.compare(input_tensor_a, input_tensor_b, torch.lt))
        return input_tensor_a
    return input_tensor_a.lt_(input_tensor_b)


ttnn.attach_golden_function(
    ttnn.lt_, golden_function=with_binary_activations(_golden_function_lt_, mutates_first_operand=True)
)


def _golden_function_ge_(input_tensor_a, input_tensor_b, *args, **kwargs):
    import torch

    if integer_golden.is_unsigned_dtype(input_tensor_a.dtype):
        # Preserve in-place golden state while comparing widened unsigned values.
        input_tensor_a.copy_(integer_golden.compare(input_tensor_a, input_tensor_b, torch.ge))
        return input_tensor_a
    return input_tensor_a.ge_(input_tensor_b)


ttnn.attach_golden_function(
    ttnn.ge_, golden_function=with_binary_activations(_golden_function_ge_, mutates_first_operand=True)
)


def _golden_function_eq_(input_tensor_a, input_tensor_b, *args, **kwargs):
    import torch

    return input_tensor_a.eq_(input_tensor_b)


ttnn.attach_golden_function(
    ttnn.eq_, golden_function=with_binary_activations(_golden_function_eq_, mutates_first_operand=True)
)


def _golden_function_ne_(input_tensor_a, input_tensor_b, *args, **kwargs):
    import torch

    return input_tensor_a.ne_(input_tensor_b)


ttnn.attach_golden_function(
    ttnn.ne_, golden_function=with_binary_activations(_golden_function_ne_, mutates_first_operand=True)
)


def _golden_function_gcd(input_tensor_a, input_tensor_b, *args, **kwargs):
    import torch

    return torch.gcd(input_tensor_a, input_tensor_b)


ttnn.attach_golden_function(
    ttnn.gcd,
    golden_function=_with_binary_output_dtype(with_binary_activations(_golden_function_gcd)),
    preprocess_golden_function_inputs=_preprocess_binary_golden_function_inputs,
)


def _golden_function_lcm(input_tensor_a, input_tensor_b, *args, **kwargs):
    import torch

    return torch.lcm(input_tensor_a, input_tensor_b)


ttnn.attach_golden_function(
    ttnn.lcm,
    golden_function=_with_binary_output_dtype(with_binary_activations(_golden_function_lcm)),
    preprocess_golden_function_inputs=_preprocess_binary_golden_function_inputs,
)


def _golden_function_prelu(input_tensor_a, input_tensor_b, *args, **kwargs):
    import torch

    if not torch.is_tensor(input_tensor_b):
        input_tensor_b = torch.tensor(input_tensor_b, dtype=input_tensor_a.dtype)

    return torch.nn.functional.prelu(input_tensor_a, weight=input_tensor_b)


ttnn.attach_golden_function(ttnn.prelu, golden_function=_golden_function_prelu)


def _golden_function_logical_right_shift(input_tensor_a, shift_amt, *args, **kwargs):
    import torch

    if integer_golden.is_unsigned_dtype(input_tensor_a.dtype):
        # Unsigned right shift uses widened non-negative values and dtype-width masking.
        return integer_golden.shift(input_tensor_a, shift_amt, torch.bitwise_right_shift)
    t1_uint = input_tensor_a.to(torch.int64) & 0xFFFFFFFF
    result = (t1_uint >> shift_amt).to(torch.int32)
    return result


ttnn.attach_golden_function(
    ttnn.logical_right_shift, golden_function=with_binary_activations(_golden_function_logical_right_shift)
)

__all__ = []
