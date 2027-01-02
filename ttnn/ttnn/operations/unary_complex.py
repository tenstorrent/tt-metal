# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn

__all__ = []


def _golden_function(input_tensor_a, *args, **kwargs):
    import torch

    return torch.real(input_tensor_a)


ttnn.attach_golden_function(ttnn.real, golden_function=_golden_function)


def _golden_function(input_tensor_a, *args, **kwargs):
    import torch

    return torch.imag(input_tensor_a)


ttnn.attach_golden_function(ttnn.imag, golden_function=_golden_function)


def _golden_function(input_tensor_a, *args, **kwargs):
    import torch

    return torch.angle(input_tensor_a)


ttnn.attach_golden_function(ttnn.angle, golden_function=_golden_function)


def _golden_function(input_tensor_a, *args, **kwargs):
    import torch

    # ttnn.is_imag is eqz(real part): true where the value is purely imaginary.
    return torch.real(input_tensor_a) == 0


ttnn.attach_golden_function(ttnn.is_imag, golden_function=_golden_function)


def _golden_function(input_tensor_a, *args, **kwargs):
    import torch

    # ttnn.is_real is eqz(imag part): true where the value is purely real.
    return torch.isreal(input_tensor_a)


ttnn.attach_golden_function(ttnn.is_real, golden_function=_golden_function)


def _golden_function(input_tensor_a, *args, **kwargs):
    import torch

    return torch.abs(input_tensor_a)


ttnn.attach_golden_function(ttnn.abs, golden_function=_golden_function)


def _golden_function(input_tensor_a, *args, **kwargs):
    import torch

    return torch.conj(input_tensor_a)


ttnn.attach_golden_function(ttnn.conj, golden_function=_golden_function)


def _golden_function(input_tensor_a, *args, **kwargs):
    import torch

    # The ComplexTensor stores radius in its real component and angle in its imaginary component.
    return torch.polar(input_tensor_a.real, input_tensor_a.imag)


ttnn.attach_golden_function(ttnn.polar, golden_function=_golden_function)


def _golden_function(input_tensor_a, *args, **kwargs):
    import torch

    # Keep reciprocal's signed infinities and NaNs intact when complex registrations are loaded last.
    # Replacing them with finite extrema would undo the real unary golden's special-value contract.
    return torch.reciprocal(input_tensor_a)


ttnn.attach_golden_function(ttnn.reciprocal, golden_function=_golden_function)


def _golden_function_complex_tensor(real, imag, *args, **kwargs):
    import torch

    # The op returns a ComplexTensor wrapping (real, imag); the golden is the equivalent complex-valued tensor.
    # torch.complex requires matching float16, float32, or float64 components.
    if real.dtype != imag.dtype or real.dtype not in (torch.float16, torch.float32, torch.float64):
        dtype = torch.float64 if torch.float64 in (real.dtype, imag.dtype) else torch.float32
        real = real.to(dtype)
        imag = imag.to(dtype)
    return torch.complex(real, imag)


ttnn.attach_golden_function(ttnn.complex_tensor, golden_function=_golden_function_complex_tensor)


__all__ = []
