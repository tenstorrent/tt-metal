# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Golden functions of binary ops must apply fused activations the way the device does.
A golden that drops them makes comparison mode report a mismatch for a correct device result."""

import pytest
import torch

import ttnn

pytestmark = pytest.mark.use_module_device

SHAPE = (1, 1, 32, 32)

FLOAT_OPS = ["pow", "xlogy", "ldexp", "logaddexp", "logaddexp2", "bias_gelu"]
RELATIONAL_OPS = ["eq", "ne", "gt", "ge", "lt", "le"]
LOGICAL_OPS = ["logical_and", "logical_or", "logical_xor"]
SHIFT_AND_BITWISE_OPS = [
    "bitwise_and",
    "bitwise_or",
    "bitwise_xor",
    "bitwise_left_shift",
    "bitwise_right_shift",
    "logical_left_shift",
    "logical_right_shift",
]
INTEGER_OPS = ["gcd", "lcm"] + SHIFT_AND_BITWISE_OPS
INPLACE_OPS = [f"{name}_" for name in ["ldexp", "logaddexp", "logaddexp2", "bias_gelu"] + RELATIONAL_OPS + LOGICAL_OPS]

SLOTS = ["input_tensor_a_activations", "input_tensor_b_activations", "activations"]


def _inputs(op_name):
    generator = torch.Generator().manual_seed(0)
    if op_name in INTEGER_OPS:
        a = torch.randint(0, 7, SHAPE, dtype=torch.int32, generator=generator)
        b = torch.randint(0, 4, SHAPE, dtype=torch.int32, generator=generator)
        return a, b
    # Half-integer steps are exact and repeat often enough for eq and ne to see both outcomes.
    a = torch.randint(-4, 5, SHAPE, generator=generator) * 0.5
    b = torch.randint(-4, 5, SHAPE, generator=generator) * 0.5
    if op_name in ("pow", "xlogy"):
        return a.abs() + 0.5, b.abs() + 0.5
    return a, b


def _activation_kwargs(op_name, slot):
    if slot == "activations":
        # NEG also needs the relational and logical results as numbers rather than as bool.
        activation = ttnn.UnaryOpType.NEG
    elif op_name in FLOAT_OPS + RELATIONAL_OPS or op_name.rstrip("_") in FLOAT_OPS + RELATIONAL_OPS:
        activation = ttnn.UnaryOpType.SQUARE
    else:
        activation = ttnn.UnaryOpType.EQZ
    return {slot: [ttnn.UnaryWithParam(activation)]}


def _to_device(tensor, device):
    return ttnn.from_torch(tensor, layout=ttnn.TILE_LAYOUT, device=device)


def _assert_golden_matches(golden, golden_without_activation, output):
    # Relational and logical goldens return bool, while the device stores 0 and 1 in the operand dtype.
    golden, golden_without_activation = golden.to(output.dtype), golden_without_activation.to(output.dtype)
    # Guards against inputs for which the activation makes no difference.
    assert not torch.allclose(golden, golden_without_activation, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(output, golden, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("slot", SLOTS)
@pytest.mark.parametrize("op_name", FLOAT_OPS + RELATIONAL_OPS + LOGICAL_OPS + INTEGER_OPS)
def test_binary_golden_applies_activations(device, op_name, slot):
    op = getattr(ttnn, op_name)
    golden_function = ttnn.get_golden_function(op)
    a, b = _inputs(op_name)
    kwargs = _activation_kwargs(op_name, slot)

    output = ttnn.to_torch(op(_to_device(a, device), _to_device(b, device), **kwargs))

    golden = golden_function(a.clone(), b.clone(), **kwargs)
    _assert_golden_matches(golden, golden_function(a.clone(), b.clone()), output)


@pytest.mark.parametrize("slot", SLOTS)
@pytest.mark.parametrize("op_name", INPLACE_OPS)
def test_inplace_binary_golden_applies_activations(device, op_name, slot):
    op = getattr(ttnn, op_name)
    golden_function = ttnn.get_golden_function(op)
    a, b = _inputs(op_name)
    kwargs = _activation_kwargs(op_name, slot)

    input_tensor = _to_device(a, device)
    op(input_tensor, _to_device(b, device), **kwargs)

    golden = golden_function(a.clone(), b.clone(), **kwargs)
    _assert_golden_matches(golden, golden_function(a.clone(), b.clone()), ttnn.to_torch(input_tensor))


@pytest.mark.parametrize("slot", SLOTS)
@pytest.mark.parametrize("op_name", RELATIONAL_OPS + LOGICAL_OPS)
def test_inplace_golden_writes_activated_result_to_first_operand(op_name, slot):
    """Global comparison follows the first operand, so the result must reach that tensor."""
    a, b = _inputs(op_name)
    kwargs = _activation_kwargs(op_name, slot)
    expected = ttnn.get_golden_function(getattr(ttnn, op_name))(a, b, **kwargs)

    first_operand = a.clone()
    golden = ttnn.get_golden_function(getattr(ttnn, f"{op_name}_"))(first_operand, b, **kwargs)

    assert golden is first_operand
    assert torch.equal(first_operand, expected.to(a.dtype))


@pytest.mark.parametrize("slot", SLOTS)
@pytest.mark.parametrize("op_name", ["xlogy"] + RELATIONAL_OPS + SHIFT_AND_BITWISE_OPS)
def test_binary_golden_applies_activations_with_scalar(device, op_name, slot):
    op = getattr(ttnn, op_name)
    golden_function = ttnn.get_golden_function(op)
    a, _ = _inputs(op_name)
    scalar = 2 if op_name in INTEGER_OPS else 1.5
    kwargs = _activation_kwargs(op_name, slot)

    output = ttnn.to_torch(op(_to_device(a, device), scalar, **kwargs))

    golden = golden_function(a, scalar, **kwargs)
    _assert_golden_matches(golden, golden_function(a, scalar), output)


@pytest.mark.parametrize("slot", SLOTS)
def test_bias_gelu_scalar_ignores_activations(device, slot):
    """The scalar overload accepts activations but the device never applies them, so the golden must not either."""
    a, _ = _inputs("bias_gelu")
    kwargs = _activation_kwargs("bias_gelu", slot)

    output = ttnn.to_torch(ttnn.bias_gelu(_to_device(a, device), 1.5, **kwargs))

    golden = ttnn.get_golden_function(ttnn.bias_gelu)(a, 1.5, **kwargs)
    torch.testing.assert_close(output, golden, rtol=1e-2, atol=1e-2)


def test_compare_with_zero_activation_golden_keeps_operand_dtype(device):
    """EQZ on both operands of add gives 0, 1 or 2. A bool intermediate would turn the sum into a logical or."""
    a = torch.tensor([0.0, 0.0, 1.0, 1.0]).reshape(1, 1, 1, 4)
    b = torch.tensor([0.0, 1.0, 0.0, 1.0]).reshape(1, 1, 1, 4)
    eqz = [ttnn.UnaryWithParam(ttnn.UnaryOpType.EQZ)]
    kwargs = {"input_tensor_a_activations": eqz, "input_tensor_b_activations": eqz}

    output = ttnn.to_torch(ttnn.add(_to_device(a, device), _to_device(b, device), **kwargs))
    golden = ttnn.get_golden_function(ttnn.add)(a, b, **kwargs)

    assert torch.equal(output, torch.tensor([2.0, 1.0, 1.0, 0.0]).reshape(1, 1, 1, 4))
    assert golden.dtype == output.dtype
    assert torch.equal(golden, output)


@pytest.mark.parametrize("slot", SLOTS)
def test_pow_scalar_base_golden_applies_activations(device, slot):
    """pow also takes a scalar base with a tensor exponent, and that overload applies activations too."""
    exponent = torch.randint(0, 4, SHAPE, generator=torch.Generator().manual_seed(0)).float()
    kwargs = _activation_kwargs("pow", slot)
    golden_function = ttnn.get_golden_function(ttnn.pow)

    output = ttnn.to_torch(ttnn.pow(1.5, _to_device(exponent, device), **kwargs))

    _assert_golden_matches(golden_function(1.5, exponent, **kwargs), golden_function(1.5, exponent), output)
