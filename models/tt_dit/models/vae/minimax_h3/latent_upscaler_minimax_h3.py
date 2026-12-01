# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The learned latent upscaler of the two-pass workflow (the 2D conv file) on the mesh.

The net is a plain conv net over frames: conv_in, 12 residual blocks at the input size, one bilinear resize of the
640-channel features, 12 blocks at the target size, norm, SiLU, conv_out; after every second block a 5-frame conv
mixes neighbouring frames. Frames are spread over mesh axis 1 and rows over mesh axis 0, so a chip holds
``(1, T/8, H/4, W, C)`` and takes only a thin halo from its neighbours: one row for a 3x3 conv, two frames for the
conv over frames. The scale embedding is a constant of the request's sizes, so it is folded into each block's second
norm at load, and the depthwise and 1x1x1 convs over frames into one dense 5x1x1 conv.
"""

from __future__ import annotations

import math

import torch

import ttnn

from ....layers.module import Module, Parameter
from ....utils.tensor import local_device_to_torch
from .encoder_minimax_h3 import MiniMaxH3DistributedFrameGroupNorm

CHANNELS = 640
NORM_EPS = 1e-5  # the file's GroupNorm(32, C) default; the H3 VAE's own norms use 1e-6
BLOCKING = (64, 128, 1, 8, 4)  # C_in, C_out, T, H, W blocks of every 640 -> 640 conv


class ZeroPadConv(Module):
    """``conv3d`` with zero padding at the frame's edge and a halo from the neighbour chips inside it.

    Kernel ``(1, 3, 3)`` takes one row from the row neighbours (mesh axis 0); kernel ``(5, 1, 1)`` two frames from
    the column neighbours (mesh axis 1). Columns are whole on a chip, so the conv pads them itself.
    """

    def __init__(self, c_in, c_out, kernel, *, mesh_device, ccl_manager, dtype, blocking=BLOCKING):
        super().__init__()
        self.kernel, self.c_out, self.dtype = tuple(kernel), c_out, dtype
        self.mesh_device, self.ccl_manager = mesh_device, ccl_manager
        c_in_block, c_out_block, t_block, h_block, w_block = blocking
        self.config = ttnn.Conv3dConfig(
            weights_dtype=dtype,
            output_layout=ttnn.ROW_MAJOR_LAYOUT,
            T_out_block=t_block,
            W_out_block=w_block,
            H_out_block=h_block,
            C_out_block=c_out_block,
            C_in_block=c_in_block,
            compute_with_storage_grid_size=mesh_device.compute_with_storage_grid_size(),
        )
        self.compute = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4 if dtype == ttnn.float32 else ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        rows = math.prod(self.kernel) * c_in
        self.weight = Parameter(total_shape=[rows, c_out], device=mesh_device, pad_value=0, dtype=dtype)
        self.bias = Parameter(total_shape=[1, c_out], device=mesh_device, pad_value=0, dtype=dtype)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        weight = ttnn.from_torch(state["weight"], dtype=self.dtype, pad_value=0)
        prepared = ttnn.experimental.prepare_conv3d_weights(
            weight_tensor=weight, C_in_block=self.config.C_in_block, device=self.mesh_device
        )
        state["weight"] = local_device_to_torch(prepared)
        state["bias"] = state["bias"].reshape(1, -1)

    def halo(self, x: ttnn.Tensor) -> ttnn.Tensor:
        dim, axis, pad = (1, 1, self.kernel[0] // 2) if self.kernel[0] > 1 else (2, 0, self.kernel[1] // 2)
        return self.ccl_manager.neighbor_pad(
            x,
            dims=[dim],
            pad_left=[pad],
            pad_right=[pad],
            padding_mode="zeros",
            axes=[axis],
            neighbor_sems=[self.ccl_manager.get_np_ping_pong_semaphore(axis)],
            num_links=[1],
        )

    def conv(self, x: ttnn.Tensor) -> ttnn.Tensor:
        return ttnn.experimental.conv3d(
            input_tensor=x,
            weight_tensor=self.weight.data,
            bias_tensor=self.bias.data,
            config=self.config,
            output_channels=self.c_out,
            kernel_size=self.kernel,
            stride=(1, 1, 1),
            padding=(0, 0, self.kernel[2] // 2),
            padding_mode="zeros",
            dtype=self.dtype,
            compute_kernel_config=self.compute,
        )

    def forward(self, x: ttnn.Tensor) -> ttnn.Tensor:
        return self.conv(self.halo(x))


def frame_norm(shape, *, mesh_device, ccl_manager, dtype):
    """GroupNorm(32, 640) per frame over the rows of all four chips of a mesh column; ``shape`` is a chip's (T, H, W)."""
    norm = MiniMaxH3DistributedFrameGroupNorm(
        CHANNELS,
        num_frames=shape[0],
        height=shape[1],
        width=shape[2],
        mesh_device=mesh_device,
        spatial_factor=tuple(mesh_device.shape)[0],
        cluster_axis=0,
        ccl_manager=ccl_manager,
        dtype=dtype,
    )
    norm.eps = NORM_EPS
    return norm


class Block(Module):
    """One residual block: norm, SiLU, conv 3x3, norm (the scale embedding folded in), SiLU, conv 3x3."""

    def __init__(self, shape, **kw):
        super().__init__()
        conv_kw = {k: kw[k] for k in ("mesh_device", "ccl_manager", "dtype")}
        self.norm1 = frame_norm(shape, **conv_kw)
        self.conv1 = ZeroPadConv(CHANNELS, CHANNELS, (1, 3, 3), **kw)
        self.norm2 = frame_norm(shape, **conv_kw)
        self.conv2 = ZeroPadConv(CHANNELS, CHANNELS, (1, 3, 3), **kw)

    def forward(self, x: ttnn.Tensor) -> ttnn.Tensor:
        h = self.conv1(self.norm1(x, fuse_silu=True))
        return ttnn.add(x, self.conv2(self.norm2(h, fuse_silu=True)))


class Temporal(Module):
    """The conv over frames: norm, SiLU, one dense 5x1x1 conv (the file's depthwise and 1x1x1 convs folded)."""

    def __init__(self, shape, **kw):
        super().__init__()
        self.norm = frame_norm(shape, **{k: kw[k] for k in ("mesh_device", "ccl_manager", "dtype")})
        self.conv = ZeroPadConv(CHANNELS, CHANNELS, (5, 1, 1), **kw)

    def forward(self, x: ttnn.Tensor) -> ttnn.Tensor:
        return ttnn.add(x, self.conv(self.norm(x, fuse_silu=True)))
