# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn


def make_aliasing_preprocess(argument_aliases):
    """Return a golden input preprocess that renames keyword aliases to their canonical golden parameter names.
    It records the aliases so global comparison applies the same renaming to its cached inputs.
    """

    def preprocess_golden_function_inputs(function_args, function_kwargs):
        golden_args, golden_kwargs = ttnn.decorators.default_preprocess_golden_function_inputs(
            function_args, function_kwargs
        )
        for alias, canonical_name in argument_aliases.items():
            if alias in golden_kwargs and canonical_name not in golden_kwargs:
                golden_kwargs[canonical_name] = golden_kwargs.pop(alias)
        golden_kwargs["_ttnn_golden_argument_aliases"] = argument_aliases
        return golden_args, golden_kwargs

    return preprocess_golden_function_inputs


def golden_to_output_dtype(tensor, dtype):
    """Return the values TTNN stores for a golden result written in the requested output dtype."""

    import torch

    if dtype is None or not isinstance(tensor, torch.Tensor):
        return tensor
    if dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b):
        # Block floats share one exponent per 16 values, so small values beside large ones lose precision;
        # round-trip through host packing to model the stored values.
        return ttnn.Tensor(tensor=tensor.contiguous(), data_type=dtype, layout=ttnn.TILE_LAYOUT).to_torch()
    return tensor.to(ttnn.ttnn_dtype_to_torch_dtype(dtype))


def with_binary_activations(golden_function, *, scalar_overload_applies=True, mutates_first_operand=False):
    """Wrap a binary golden so it applies fused activations in the binary kernels' order: operand activations,
    then the operation, then result activations. Wrap it before the stored output dtype is applied.

    Set scalar_overload_applies=False if the device accepts activations with a scalar second operand but ignores
    them. Set mutates_first_operand=True if the golden writes its result into the first operand.
    """

    def golden_function_with_activations(
        input_tensor_a,
        input_tensor_b,
        *args,
        activations=None,
        input_tensor_a_activations=None,
        input_tensor_b_activations=None,
        **kwargs,
    ):
        import torch

        # Looked up on use: importing the binary module here would run it again and replace later registrations.
        apply_activations = ttnn.operations.binary.apply_activations

        if not scalar_overload_applies and not torch.is_tensor(input_tensor_b):
            activations = input_tensor_a_activations = input_tensor_b_activations = None

        operand_a = apply_activations(input_tensor_a, input_tensor_a_activations, input_tensor_b)
        operand_b = apply_activations(input_tensor_b, input_tensor_b_activations, operand_a)
        output_tensor = golden_function(operand_a, operand_b, *args, **kwargs)
        if activations:
            result = output_tensor
            if result.dtype == torch.bool:
                # The device keeps relational and logical results as 0 and 1 in the operand dtype.
                result = result.to(operand_a.dtype if torch.is_tensor(operand_a) else operand_b.dtype)
            result = apply_activations(result, activations)
            output_tensor = ttnn.decorators._copy_golden_comparison_config(output_tensor, result)
        if mutates_first_operand and output_tensor is not input_tensor_a:
            # An activation returned a new tensor, so write the result back to the caller's operand.
            input_tensor_a.copy_(output_tensor)
            return input_tensor_a
        return output_tensor

    return golden_function_with_activations


def golden_compute_gradients(output, inputs, grad_output):
    """Compute ordered gradients, preserving None for inputs unused by the output."""

    import torch

    return list(torch.autograd.grad(output, inputs, grad_outputs=grad_output, allow_unused=True))


def golden_prepare_grad_inputs(*inputs):
    """Enable autograd for golden inputs without detaching an existing graph."""

    prepared_inputs = []
    for input_tensor in inputs:
        if not input_tensor.requires_grad:
            input_tensor.requires_grad_(True)
        prepared_inputs.append(input_tensor)
    return tuple(prepared_inputs)


def golden_pack_complex_gradient(gradient):
    """Pack a complex gradient as concatenated real and imaginary halves."""

    if gradient is None:
        return None

    import torch

    return torch.cat((torch.real(gradient), torch.imag(gradient)), dim=-1)


def golden_select_optional_outputs(values, required):
    """Preserve optional output positions, using None for unrequested values.
    A required of None requests every output.
    """

    if required is None:
        return values
    if len(values) != len(required):
        raise ValueError("Output values and requirements must have equal length")

    return [value if is_required else None for value, is_required in zip(values, required)]
