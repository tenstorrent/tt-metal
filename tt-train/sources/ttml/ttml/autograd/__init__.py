# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""TTML Autograd package.

This package provides autograd functionality for TTML, including:
- C++ autograd classes (Tensor, AutoContext, GradMode, etc.)
- Python custom function support (Function, FunctionContext)

The API follows PyTorch's torch.autograd.Function pattern:

Example usage:
    import ttml
    import ttnn

    # Define custom operation
    class Scale(ttml.autograd.Function):
        @staticmethod
        def forward(ctx, input, scale):
            ctx.save_for_backward(input)
            ctx.scale = scale  # Save scalars as attributes
            output = ttnn.multiply(input.get_value(), scale)
            return ttml.autograd.create_tensor(output, requires_grad=True)

        @staticmethod
        def backward(ctx, grad_output):
            # Return gradient w.r.t. input
            grad = ttnn.multiply(grad_output, ctx.scale)
            return ttml.autograd.create_tensor(grad, requires_grad=False)

    # Use custom operation
    x = ttml.autograd.Tensor.from_numpy(np.array([[1, 2], [3, 4]], dtype=np.float32))
    y = Scale.apply(x, 2.0)
    y.backward()  # Gradients flow to x
"""

# Import Python implementations first
from .function import Function, FunctionContext, get_links
from .numpy_assign import ShapeMismatchError, assign_numpy

# Import C++ bindings from _ttml.autograd
# Note: _ttml is a top-level module, not a subpackage of ttml
try:
    import _ttml

    _cpp_autograd = _ttml.autograd

    # Re-export C++ classes and enums
    AutoContext = _cpp_autograd.AutoContext
    AutocastTensor = _cpp_autograd.AutocastTensor
    ContextParallelConfig = _cpp_autograd.ContextParallelConfig
    CpSharding = _cpp_autograd.CpSharding
    DistributedConfig = _cpp_autograd.DistributedConfig
    GradMode = _cpp_autograd.GradMode
    Graph = _cpp_autograd.Graph
    GraphNode = _cpp_autograd.GraphNode
    NodeId = _cpp_autograd.NodeId
    ParallelismContext = _cpp_autograd.ParallelismContext
    PreferredPrecision = _cpp_autograd.PreferredPrecision
    Tensor = _cpp_autograd.Tensor
    create_tensor = _cpp_autograd.create_tensor
    read_cp_config = _cpp_autograd.read_cp_config
    callback = _cpp_autograd.callback

except ImportError:
    # C++ bindings not available yet (e.g., during build)
    pass

__all__ = [
    # Python classes
    "Function",
    "FunctionContext",
    "get_links",
    "assign_numpy",
    "ShapeMismatchError",
    # C++ classes and enums (available after build)
    "AutoContext",
    "AutocastTensor",
    "ContextParallelConfig",
    "CpSharding",
    "DistributedConfig",
    "GradMode",
    "Graph",
    "GraphNode",
    "NodeId",
    "ParallelismContext",
    "PreferredPrecision",
    "Tensor",
    "callback",
    "create_tensor",
    "read_cp_config",
]
