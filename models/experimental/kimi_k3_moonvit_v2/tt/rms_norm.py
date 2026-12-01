# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""RMSNorm with a weight and no bias: `nn.RMSNorm` in the reference."""

from __future__ import annotations

import torch

import ttnn

from .module import Module, Parameter


class RMSNorm(Module):
    """`ttnn.rms_norm` outputs the input's dtype. With an `output_dtype` other than the input's, the norm runs
    as `ttnn.experimental.dit_fused_distributed_rmsnorm` without a cluster axis, which normalizes each chip's
    rows locally and packs the result in `output_dtype`, in place of `ttnn.rms_norm` and a `ttnn.typecast`:
    the encoder norms read the fp32 residual stream and hand bf16 to the matmuls after them.
    `memory_config` is the output's."""

    def __init__(
        self,
        dim: int,
        *,
        eps: float,
        mesh_device: ttnn.MeshDevice,
        compute_kernel_config,
        memory_config: ttnn.MemoryConfig,
        output_dtype: ttnn.DataType | None = None,
    ) -> None:
        super().__init__()
        self.mesh_device = mesh_device
        self.memory_config = memory_config
        self.eps = eps
        self.compute_kernel_config = compute_kernel_config
        self.output_dtype = output_dtype
        self.weight = Parameter(shape=(1, dim), device=mesh_device)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        if "weight" in state:
            state["weight"] = state["weight"].reshape(1, -1)

    def forward(self, x: ttnn.Tensor) -> ttnn.Tensor:
        if self.output_dtype is None or x.dtype == self.output_dtype:
            return ttnn.rms_norm(
                x,
                epsilon=self.eps,
                weight=self.weight.data,
                compute_kernel_config=self.compute_kernel_config,
                memory_config=self.memory_config,
            )
        else:
            return ttnn.experimental.dit_fused_distributed_rmsnorm(
                x,
                None,  # cluster_axis: each chip normalizes its own rows, with no gather
                self.mesh_device,
                [],  # no semaphores without a gather
                topology=ttnn.Topology.Linear,
                epsilon=self.eps,
                weight=self.weight.data,
                dtype=self.output_dtype,
                memory_config=self.memory_config,
                compute_kernel_config=self.compute_kernel_config,
            )
