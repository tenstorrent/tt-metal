# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from typing import List, Union, Optional

import sys

import ttnn
from ttnn.operations.golden_common import golden_select_optional_outputs


__all__ = []


def _golden_function(grad_tensor, input_tensor, tensor1_tensor, tensor2_tensor, value, *args, **kwargs):
    import torch

    input_tensor.retain_grad()
    tensor1_tensor.retain_grad()
    tensor2_tensor.retain_grad()

    pyt_y = torch.addcmul(input_tensor, tensor1_tensor, tensor2_tensor, value=value)

    pyt_y.backward(gradient=grad_tensor)

    golden_tensor = [input_tensor.grad, tensor1_tensor.grad, tensor2_tensor.grad]
    return golden_select_optional_outputs(golden_tensor, kwargs.get("are_required_outputs"))


ttnn.attach_golden_function(ttnn.addcmul_bw, golden_function=_golden_function)


def _golden_function(grad_tensor, input_tensor, tensor1_tensor, tensor2_tensor, value, *args, **kwargs):
    import torch

    input_tensor.retain_grad()
    tensor1_tensor.retain_grad()
    tensor2_tensor.retain_grad()

    pyt_y = torch.addcdiv(input_tensor, tensor1_tensor, tensor2_tensor, value=value)

    pyt_y.backward(gradient=grad_tensor)

    golden_tensor = [input_tensor.grad, tensor1_tensor.grad, tensor2_tensor.grad]
    return golden_select_optional_outputs(golden_tensor, kwargs.get("are_required_outputs"))


ttnn.attach_golden_function(ttnn.addcdiv_bw, golden_function=_golden_function)


def _golden_function(grad_tensor, input_tensor_a, input_tensor_b, input_tensor_c=None, *args, scalar=None, **kwargs):
    import torch

    # The public overloads pass the weight either as input_tensor_c or as scalar.
    input_tensor, end_tensor = input_tensor_a, input_tensor_b
    weight = input_tensor_c if input_tensor_c is not None else scalar
    pyt_y = torch.lerp(input_tensor, end_tensor, weight)
    if isinstance(weight, (float, int)):
        input_tensor.retain_grad()
        end_tensor.retain_grad()
        pyt_y.backward(gradient=grad_tensor)
        golden_tensor = [input_tensor.grad, end_tensor.grad]
        return golden_select_optional_outputs(golden_tensor, kwargs.get("are_required_outputs"))
    input_tensor.retain_grad()
    end_tensor.retain_grad()
    weight.retain_grad()
    pyt_y.backward(gradient=grad_tensor)
    golden_tensor = [input_tensor.grad, end_tensor.grad, weight.grad]
    return golden_select_optional_outputs(golden_tensor, kwargs.get("are_required_outputs"))


ttnn.attach_golden_function(ttnn.lerp_bw, golden_function=_golden_function)


def _golden_function(grad_tensor, input_tensor_a, input_tensor_b, input_tensor_c, *args, **kwargs):
    import torch

    input_tensor_b.retain_grad()
    input_tensor_c.retain_grad()

    # TTNN predicates are 0/1 floating-point tensors, while torch.where requires a boolean condition.
    pyt_y = torch.where(input_tensor_a != 0, input_tensor_b, input_tensor_c)

    pyt_y.backward(gradient=grad_tensor)

    golden_tensor = [input_tensor_b.grad, input_tensor_c.grad]
    return golden_select_optional_outputs(golden_tensor, kwargs.get("are_required_outputs"))


ttnn.attach_golden_function(ttnn.where_bw, golden_function=_golden_function)

__all__ = []
