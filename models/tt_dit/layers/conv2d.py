# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import torch

import ttnn

from ..parallel.config import vae_all_gather
from ..parallel.manager import CCLManager
from ..utils.scratch_off import off
from .module import Module, Parameter

if TYPE_CHECKING:
    from collections.abc import Sequence

    from typing_extensions import Self


# TODO: Add support for coll and row parallel conv2d
class Conv2d(Module):
    """
    Conv2d with support for tensor parallelism. Data and Sequence Parallelism TBD.

    """

    compute_config = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )

    # Keep each conv's halo/reader config tensors in DRAM instead of L1_SMALL. They stay allocated
    # with every cached program, so a model that runs many input sizes fills L1_SMALL without it.
    config_tensors_in_dram: bool = False

    # The shard scheme, or None to let conv2d pick it per input size from its L1 estimate. With a
    # fixed scheme one prepared set serves every input size, unless the conv folds its stride or its
    # input channels are not whole tiles (see forward).
    shard_layout: ttnn.TensorMemoryLayout | None = None

    # The largest output area, in pixels over the whole batch, that one DRAM width slice may cover, or
    # None. When set, an input size missing from the slice table is cut into as few width slices of
    # whole tile columns as keep each within this area, and into at least two (unless the output is
    # one tile wide; a slice is at least one tile wide). The conv then takes the sliced path at
    # every size, so the slicing kernels, which compile per channel count, compile at the first size.
    # Without it, conv2d picks the slicing per call and leaves a conv that fits L1 unsliced. For a
    # height-sharded conv the area also counts halo rows, see _width_slices.
    dram_slice_area: int | None = None

    # The output size (height, width) of fixed 2D DRAM slices, or None. When set, conv2d cuts the output into slices
    # of this size, the last along each axis shifted back to the edge, so every slice of every input size has the same
    # shape and the conv adds no program-cache entries at a new size (see ttnn.Conv2dSliceConfig.slice_height). The
    # slice table and dram_slice_area then do not apply. Needs an interleaved row-major input; the width is whole
    # tiles. Slices along an axis overlap where the output is not a whole number of them, which is computed twice.
    fixed_slice_hw: tuple[int, int] | None = None

    # Mesh shape -> (input height, input width, in channels, out channels) -> number of DRAM width
    # slices; 1 runs the conv on the whole input in L1. A shape missing here gets no slice config,
    # so ttnn picks the slicing from the L1 free at call time. Models can extend the table for their
    # own convs with configure_conv2d.
    slice_params = {
        (1, 4): {
            (512, 512, 512, 64): 16,
            (128, 128, 16, 512): 4,  # max = ceil(128/32) = 4 for TILE DRAM_WIDTH
            (128, 128, 512, 512): 4,
            (256, 256, 512, 512): 8,
            (512, 512, 512, 512): 16,
            (512, 512, 512, 256): 16,
            (512, 512, 256, 256): 4,
            (512, 512, 128, 3): 4,
            (1024, 1024, 256, 256): 16,
            (1024, 1024, 256, 128): 16,
            (1024, 1024, 128, 128): 16,
            (1024, 1024, 128, 3): 8,
            (128, 128, 16, 16): 1,
            (128, 128, 16, 384): 1,
            (128, 128, 384, 384): 1,
            (256, 256, 192, 384): 2,
            (256, 256, 384, 192): 2,
            (256, 256, 384, 384): 4,
            (512, 512, 192, 192): 4,
            (512, 512, 384, 192): 8,
            (1024, 1024, 96, 3): 8,
            (1024, 1024, 96, 96): 8,
            (1024, 1024, 192, 96): 16,
            (128, 128, 32, 512): 1,
            # Flux2 VAE shapes for 2048x2048, 4096x4096, 8192x8192
            (256, 256, 32, 512): 4,
            (512, 512, 32, 512): 8,
            (1024, 1024, 32, 512): 16,
            (1024, 1024, 512, 512): 32,
            (1024, 1024, 512, 256): 32,
            (2048, 2048, 256, 256): 64,
            (2048, 2048, 256, 128): 64,
            (2048, 2048, 128, 128): 64,
            (2048, 2048, 128, 3): 32,
            (2048, 2048, 512, 512): 64,
            (2048, 2048, 512, 256): 64,
            (4096, 4096, 512, 512): 128,
            (4096, 4096, 512, 256): 128,
            (4096, 4096, 256, 256): 128,
            (4096, 4096, 256, 128): 128,
            (4096, 4096, 128, 128): 128,
            (4096, 4096, 128, 3): 64,
            (8192, 8192, 256, 256): 256,
            (8192, 8192, 256, 128): 256,
            (8192, 8192, 128, 128): 256,
            (8192, 8192, 128, 3): 128,
            (64, 64, 48, 1024): 2,
            (64, 64, 1024, 1024): 2,
            (128, 128, 1024, 1024): 4,
            (256, 256, 1024, 1024): 8,
            (256, 256, 1024, 512): 8,
            (512, 512, 256, 12): 4,
        },
        (1, 8): {
            (512, 512, 512, 64): 16,
            (128, 128, 16, 512): 8,
            (128, 128, 512, 512): 4,
            (256, 256, 512, 512): 8,
            (512, 512, 512, 512): 16,
            (512, 512, 512, 256): 16,
            (512, 512, 256, 256): 4,
            (1024, 1024, 256, 256): 16,
            (1024, 1024, 256, 128): 16,
            (1024, 1024, 128, 128): 16,
            (1024, 1024, 128, 3): 8,
            (128, 128, 16, 16): 1,
            (128, 128, 16, 384): 1,
            (128, 128, 384, 384): 1,
            (256, 256, 192, 384): 2,
            (256, 256, 384, 192): 2,
            (256, 256, 384, 384): 4,
            (512, 512, 192, 192): 4,
            (512, 512, 384, 192): 8,
            (1024, 1024, 96, 3): 8,
            (1024, 1024, 96, 96): 8,
            (1024, 1024, 192, 96): 16,
            (128, 128, 32, 512): 1,
            # Flux2 VAE shapes for 2048x2048, 4096x4096, 8192x8192
            (256, 256, 32, 512): 4,
            (512, 512, 32, 512): 8,
            (1024, 1024, 32, 512): 16,
            (1024, 1024, 512, 512): 32,
            (1024, 1024, 512, 256): 32,
            (2048, 2048, 256, 256): 64,
            (2048, 2048, 256, 128): 64,
            (2048, 2048, 128, 128): 64,
            (2048, 2048, 128, 3): 32,
            (2048, 2048, 512, 512): 64,
            (2048, 2048, 512, 256): 64,
            (4096, 4096, 512, 512): 128,
            (4096, 4096, 512, 256): 128,
            (4096, 4096, 256, 256): 128,
            (4096, 4096, 256, 128): 128,
            (4096, 4096, 128, 128): 128,
            (4096, 4096, 128, 3): 64,
            (8192, 8192, 256, 256): 256,
            (8192, 8192, 256, 128): 256,
            (8192, 8192, 128, 128): 256,
            (8192, 8192, 128, 3): 128,
        },
        (4, 4): {
            (512, 512, 512, 64): 16,
            (128, 128, 16, 512): 4,  # max = ceil(128/32) = 4 for TILE DRAM_WIDTH
            (128, 128, 512, 512): 4,
            (256, 256, 512, 512): 8,
            (512, 512, 512, 512): 16,
            (512, 512, 512, 256): 16,
            (512, 512, 256, 256): 4,
            (512, 512, 128, 3): 4,
            (1024, 1024, 256, 256): 16,
            (1024, 1024, 256, 128): 16,
            (1024, 1024, 128, 128): 16,
            (1024, 1024, 128, 3): 8,
            (128, 128, 16, 16): 1,
            (128, 128, 16, 384): 1,
            (128, 128, 384, 384): 1,
            (256, 256, 192, 384): 2,
            (256, 256, 384, 192): 2,
            (256, 256, 384, 384): 4,
            (512, 512, 192, 192): 4,
            (512, 512, 384, 192): 8,
            (1024, 1024, 96, 3): 8,
            (1024, 1024, 96, 96): 8,
            (1024, 1024, 192, 96): 16,
            (128, 128, 32, 512): 1,
            # Flux2 VAE shapes for 2048x2048, 4096x4096, 8192x8192
            (256, 256, 32, 512): 4,
            (512, 512, 32, 512): 8,
            (1024, 1024, 32, 512): 16,
            (1024, 1024, 512, 512): 32,
            (1024, 1024, 512, 256): 32,
            (2048, 2048, 256, 256): 64,
            (2048, 2048, 256, 128): 64,
            (2048, 2048, 128, 128): 64,
            (2048, 2048, 128, 3): 32,
            (2048, 2048, 512, 512): 64,
            (2048, 2048, 512, 256): 64,
            (4096, 4096, 512, 512): 128,
            (4096, 4096, 512, 256): 128,
            (4096, 4096, 256, 256): 128,
            (4096, 4096, 256, 128): 128,
            (4096, 4096, 128, 128): 128,
            (4096, 4096, 128, 3): 64,
            (8192, 8192, 256, 256): 256,
            (8192, 8192, 256, 128): 256,
            (8192, 8192, 128, 128): 256,
            (8192, 8192, 128, 3): 128,
            (64, 64, 48, 1024): 2,
            (64, 64, 1024, 1024): 2,
            (128, 128, 1024, 1024): 4,
            (256, 256, 1024, 1024): 8,
            (256, 256, 1024, 512): 8,
            (512, 512, 256, 12): 4,
        },
        (2, 4): {
            (128, 128, 16, 512): 4,  # max = ceil(128/32) = 4 for TILE DRAM_WIDTH
            (128, 128, 512, 512): 4,
            (256, 256, 512, 512): 8,
            (512, 512, 512, 512): 16,
            (512, 512, 512, 256): 16,
            (512, 512, 256, 256): 4,
            (512, 512, 128, 3): 4,
            (1024, 1024, 256, 256): 16,
            (1024, 1024, 256, 128): 16,
            (1024, 1024, 128, 128): 16,
            (1024, 1024, 128, 3): 8,
            (128, 128, 16, 16): 1,
            (128, 128, 16, 384): 1,
            (128, 128, 384, 384): 1,
            (256, 256, 192, 384): 2,
            (256, 256, 384, 192): 2,
            (256, 256, 384, 384): 4,
            (512, 512, 192, 192): 4,
            (512, 512, 384, 192): 8,
            (1024, 1024, 96, 3): 8,
            (1024, 1024, 96, 96): 8,
            (1024, 1024, 192, 96): 16,
            (128, 128, 32, 512): 1,
            # Flux2 VAE shapes for 2048x2048, 4096x4096, 8192x8192
            (256, 256, 32, 512): 4,
            (512, 512, 32, 512): 8,
            (1024, 1024, 32, 512): 16,
            (1024, 1024, 512, 512): 32,
            (1024, 1024, 512, 256): 32,
            (2048, 2048, 256, 256): 64,
            (2048, 2048, 256, 128): 64,
            (2048, 2048, 128, 128): 64,
            (2048, 2048, 128, 3): 32,
            (2048, 2048, 512, 512): 64,
            (2048, 2048, 512, 256): 64,
            (4096, 4096, 512, 512): 128,
            (4096, 4096, 512, 256): 128,
            (4096, 4096, 256, 256): 128,
            (4096, 4096, 256, 128): 128,
            (4096, 4096, 128, 128): 128,
            (4096, 4096, 128, 3): 64,
            (8192, 8192, 256, 256): 256,
            (8192, 8192, 256, 128): 256,
            (8192, 8192, 128, 128): 256,
            (8192, 8192, 128, 3): 128,
            (64, 64, 48, 1024): 2,
            (64, 64, 1024, 1024): 2,
            (128, 128, 1024, 1024): 4,
            (256, 256, 1024, 1024): 8,
            (256, 256, 1024, 512): 8,
            (512, 512, 256, 12): 4,
        },
    }
    slice_default = {
        (512, 512, 512, 64): 16,
        (128, 128, 16, 512): 4,  # max = ceil(128/32) = 4 for TILE DRAM_WIDTH
        (128, 128, 512, 512): 4,
        (256, 256, 512, 512): 8,
        (512, 512, 512, 512): 16,
        (512, 512, 512, 256): 16,
        (512, 512, 256, 256): 4,
        (512, 512, 128, 3): 4,
        (1024, 1024, 256, 256): 16,
        (1024, 1024, 256, 128): 16,
        (1024, 1024, 128, 128): 16,
        (1024, 1024, 128, 3): 8,
        (128, 128, 16, 16): 1,
        (128, 128, 16, 384): 1,
        (128, 128, 384, 384): 1,
        (256, 256, 192, 384): 2,
        (256, 256, 384, 192): 2,
        (256, 256, 384, 384): 4,
        (512, 512, 192, 192): 4,
        (512, 512, 384, 192): 8,
        (1024, 1024, 96, 3): 8,
        (1024, 1024, 96, 96): 8,
        (1024, 1024, 192, 96): 16,
        (128, 128, 32, 512): 1,
        # Flux2 VAE shapes for 2048x2048, 4096x4096, 8192x8192
        (256, 256, 32, 512): 4,
        (512, 512, 32, 512): 8,
        (1024, 1024, 32, 512): 16,
        (1024, 1024, 512, 512): 32,
        (1024, 1024, 512, 256): 32,
        (2048, 2048, 256, 256): 64,
        (2048, 2048, 256, 128): 64,
        (2048, 2048, 128, 128): 64,
        (2048, 2048, 128, 3): 32,
        (2048, 2048, 512, 512): 64,
        (2048, 2048, 512, 256): 64,
        (4096, 4096, 512, 512): 128,
        (4096, 4096, 512, 256): 128,
        (4096, 4096, 256, 256): 128,
        (4096, 4096, 256, 128): 128,
        (4096, 4096, 128, 128): 128,
        (4096, 4096, 128, 3): 64,
        (8192, 8192, 256, 256): 256,
        (8192, 8192, 256, 128): 256,
        (8192, 8192, 128, 128): 256,
        (8192, 8192, 128, 3): 128,
        (64, 64, 48, 1024): 2,
        (64, 64, 1024, 1024): 2,
        (128, 128, 1024, 1024): 4,
        (256, 256, 1024, 1024): 8,
        (256, 256, 1024, 512): 8,
        (512, 512, 256, 12): 4,
        # FIBO VAE entries (z_dim=48, decoder_base_dim=256, dims=[1024,1024,1024,512,256])
        # Spatial dims: conv_in @ (h,w), then 3 upsamples to (2h,2w), (4h,4w), (8h,8w)
        # 1MP tier - 1152x768 (latent 48x72)
        (48, 72, 48, 1024): 2,  # conv_in
        (48, 72, 1024, 1024): 2,  # mid_block, up_block 0
        (96, 144, 1024, 1024): 4,  # up_block 1
        (192, 288, 1024, 1024): 8,  # up_block 2 resnets
        (192, 288, 1024, 512): 8,  # up_block 2 channel transition
        (192, 288, 512, 512): 8,  # up_block 2 conv2 after transition
        (384, 576, 512, 512): 16,  # up_block 3 resnets
        (384, 576, 512, 256): 16,  # up_block 3 channel transition
        (384, 576, 256, 256): 8,  # up_block 3 resnets
        (384, 576, 256, 12): 8,  # conv_out (patch_size=2, 3*4=12)
        # 1MP tier - 1024x768 (latent 48x64)
        (48, 64, 48, 1024): 2,
        (48, 64, 1024, 1024): 2,
        (96, 128, 1024, 1024): 4,
        (192, 256, 1024, 1024): 8,
        (192, 256, 1024, 512): 8,
        (192, 256, 512, 512): 8,  # up_block 2 conv2 after transition
        (384, 512, 512, 512): 16,
        (384, 512, 512, 256): 16,
        (384, 512, 256, 256): 8,
        (384, 512, 256, 12): 8,
        # 1MP tier - 960x768 (latent 48x60)
        (48, 60, 48, 1024): 2,
        (48, 60, 1024, 1024): 2,
        (96, 120, 1024, 1024): 4,
        (192, 240, 1024, 1024): 8,
        (192, 240, 1024, 512): 8,
        (192, 240, 512, 512): 8,  # up_block 2 conv2 after transition
        (384, 480, 512, 512): 8,  # reduced from 16 (max 15 for this dim)
        (384, 480, 512, 256): 8,
        (384, 480, 256, 256): 8,
        (384, 480, 256, 12): 8,
        # 1MP tier - 1024x576 (latent 36x64)
        (36, 64, 48, 1024): 2,
        (36, 64, 1024, 1024): 2,
        (72, 128, 1024, 1024): 4,
        (144, 256, 1024, 1024): 8,
        (144, 256, 1024, 512): 8,
        (144, 256, 512, 512): 8,  # up_block 2 conv2 after transition
        (288, 512, 512, 512): 16,
        (288, 512, 512, 256): 16,
        (288, 512, 256, 256): 8,
        (288, 512, 256, 12): 8,
    }

    # TODO: Allow weight initialization?
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: Sequence[int] | int,
        stride: Sequence[int] | int = 1,
        padding: Sequence[int] | int = 0,
        dilation: Sequence[int] | int = 1,
        mesh_device: ttnn.MeshDevice,
        in_mesh_axis: int | None = None,
        out_mesh_axis: int | None = None,
        ccl_manager: CCLManager | None = None,
        use_barrier: bool = True,
    ) -> None:
        """
        Initialize the Conv2d layer. Set mesh_axis to None to disable mesh parallelism. Only TP is supported currently.

        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            kernel_size: Size of the kernel.
            stride: Stride of the convolution.
            padding: Padding of the convolution.
            dilation: Dilation of the convolution.
            mesh_device: Mesh device to use.
            in_mesh_axis: Axis to shard input channels across mesh devices.
            out_mesh_axis: Axis to shard output channels across mesh devices.
            ccl_manager: CCL manager to use.
            torch_ref: Reference to the torch layer. Parameters from this will be used to initialize the layer

        The arguments in_mesh_axis and out_mesh_axis control how weights and biases are sharded
        across the mesh devices and how the input and output tensors are sharded.
        """
        super().__init__()

        if in_mesh_axis is not None:
            if out_mesh_axis is not None:
                msg = "only one of in_mesh_axis and out_mesh_axis can be set"
                raise ValueError(msg)

            if ccl_manager is None:
                msg = "ccl_manager must be provided if in_mesh_axis is not None"
                raise ValueError(msg)

        in_mesh_axis_size = mesh_device.shape[in_mesh_axis] if in_mesh_axis is not None else 1
        out_mesh_axis_size = mesh_device.shape[out_mesh_axis] if out_mesh_axis is not None else 1

        kernel_size = (kernel_size,) * 2 if isinstance(kernel_size, int) else tuple(kernel_size)
        stride = (stride,) * 2 if isinstance(stride, int) else tuple(stride)
        padding = (padding,) * 2 if isinstance(padding, int) else tuple(padding)
        dilation = (dilation,) * 2 if isinstance(dilation, int) else tuple(dilation)

        assert dilation == (1, 1), "dilation other than 1 is not supported"

        self.weight = Parameter(
            total_shape=[out_channels, in_channels, *kernel_size],
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            mesh_axes=[out_mesh_axis, in_mesh_axis, None, None],
            on_host=True,
        )

        self.bias = Parameter(
            total_shape=[in_mesh_axis_size, 1, 1, out_channels],
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            mesh_axes=[in_mesh_axis, None, None, out_mesh_axis],
            on_host=True,
        )

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.mesh_device = mesh_device
        self.out_mesh_axis = out_mesh_axis
        self.in_mesh_axis = in_mesh_axis
        self.in_mesh_axis_size = in_mesh_axis_size
        self.out_mesh_axis_size = out_mesh_axis_size
        self.ccl_manager = ccl_manager
        self.use_barrier = use_barrier

        # (batch, height, width, num_slices) -> device (weight, bias) prepared for that input.
        self._prepared: dict[tuple, tuple[ttnn.Tensor, ttnn.Tensor | None]] = {}

    @classmethod
    def from_torch(
        cls,
        torch_ref: torch.nn.Conv2d,
        *,
        mesh_device: ttnn.MeshDevice,
        in_mesh_axis: int | None = None,
        out_mesh_axis: int | None = None,
        ccl_manager: CCLManager | None,
    ) -> Self:
        assert not isinstance(torch_ref.padding, str)

        model = cls(
            in_channels=torch_ref.in_channels,
            out_channels=torch_ref.out_channels,
            kernel_size=torch_ref.kernel_size,
            stride=torch_ref.stride,
            padding=torch_ref.padding,
            dilation=torch_ref.dilation,
            mesh_device=mesh_device,
            out_mesh_axis=out_mesh_axis,
            in_mesh_axis=in_mesh_axis,
            ccl_manager=ccl_manager,
        )

        model.load_torch_state_dict(torch_ref.state_dict())

        return model

    def _release_prepared(self) -> None:
        for weight, bias in self._prepared.values():
            ttnn.deallocate(weight)
            if bias is not None:
                ttnn.deallocate(bias)
        self._prepared.clear()

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        self._release_prepared()

        bias = state.pop("bias", None)
        if bias is not None:
            (out_dim,) = bias.shape
            bias = bias.reshape([1, 1, 1, out_dim])
            bias_zeros = torch.zeros([self.in_mesh_axis_size - 1, 1, 1, out_dim])
            state["bias"] = torch.cat([bias, bias_zeros])

    def deallocate_weights(self) -> None:
        self._release_prepared()
        super().deallocate_weights()

    def _width_slices(self, b: int, h: int, w: int) -> int:
        """The number of DRAM width slices dram_slice_area gives b images of height h and width w."""
        if len(self.padding) == 4:
            top, bottom, left, right = self.padding
        else:
            (top, left), (bottom, right) = self.padding, self.padding
        out_h = (h + top + bottom - self.kernel_size[0]) // self.stride[0] + 1
        out_w = (w + left + right - self.kernel_size[1]) // self.stride[1] + 1
        tiles = -(-out_w // ttnn.TILE_SIZE)
        # A slice holds its columns of every image in the batch.
        rows = b * out_h
        if self.shard_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED:
            # Each core of a height-sharded conv gets its share plus kernel_height - 1 input rows of
            # halo, each as wide as the slice, and holds its input shard until the halo op is done, so
            # its peak is about twice its share plus the halo. Per pixel of share that is half a halo
            # row per core, and a wide, short slice needs more L1 than its area says.
            grid = self.mesh_device.compute_with_storage_grid_size()
            rows += (self.kernel_size[0] - 1) * grid.x * grid.y // 2
        tiles_per_slice = max(1, self.dram_slice_area // (rows * ttnn.TILE_SIZE))
        return min(tiles, max(2, -(-tiles // tiles_per_slice)))

    def forward(
        self, x: ttnn.Tensor, /, *, use_persistent_buffer: bool = True, flat_output: bool = False
    ) -> ttnn.Tensor:
        """Forward pass of the Conv2d layer with support for tensor parallelism.

        Args:
            x: Input tensor with shape (batch, height, width, channels).
            flat_output: Return the output flat per image, of shape (batch, 1, out_height * out_width,
                out_channels). For one image that is conv2d's output as it comes, while making it
                (1, out_height, out_width, out_channels) moves data in a tiled output whose width is
                not whole tiles.

        Returns:
            Output tensor with shape (batch, out_height, out_width, out_channels), or the flat shape
            with flat_output.

        Tensor sharding behavior:

        **No parallelism (in_mesh_axis=None, out_mesh_axis=None):**
            - Input is replicated
            - Output is replicated

        **Input channel parallelism (in_mesh_axis is set, out_mesh_axis=None):**
            - Input: sharded on channel dimension along in_mesh_axis
            - Output: sharded on channel dimension along in_mesh_axis

        **Output channel parallelism (in_mesh_axis=None, out_mesh_axis is set):**
            - Input can be either:
                - replicated, or
                - sharded on channel dimension along out_mesh_axis
            - Output: sharded on channel dimension along out_mesh_axis
        """
        b, h, w, c = x.shape

        # allow sharded input for output parallelism
        if (
            self.in_mesh_axis is None
            and self.out_mesh_axis_size != 1
            and c == self.in_channels // self.out_mesh_axis_size
        ):
            x = vae_all_gather(self.ccl_manager, x, cluster_axis=self.out_mesh_axis, use_barrier=self.use_barrier)
        else:
            expected_c = self.in_channels // self.in_mesh_axis_size
            if c != expected_c:
                msg = f"expected input channel dimension to be {expected_c}, but got {c}"
                raise ValueError(msg)

        fixed = self.fixed_slice_hw is not None
        if fixed:
            # Fixed slices read a row-major input; the channel gather above leaves it tiled. Fixed slices are
            # size-free, so the untilize is too.
            if x.layout != ttnn.ROW_MAJOR_LAYOUT:
                x = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT, runtime_shapes=not off("vae_runtime_shapes"))
            num_slices, area_sliced = None, False
            slice_config = ttnn.Conv2dSliceConfig(
                slice_height=self.fixed_slice_hw[0], slice_width=self.fixed_slice_hw[1]
            )
        else:
            slice_params = self.slice_params.get(tuple(self.mesh_device.shape), self.slice_default)
            num_slices = slice_params.get((h, w, self.in_channels, self.out_channels))
            area_sliced = num_slices is None and self.dram_slice_area is not None
            if area_sliced:
                num_slices = self._width_slices(b, h, w)
            slice_config = (
                ttnn.Conv2dSliceConfig(num_slices=num_slices, slice_type=ttnn.Conv2dDRAMSliceWidth)
                if num_slices is not None
                else None
            )

        in_channels = self.in_channels // self.in_mesh_axis_size
        out_channels = self.weight.data.shape[0]
        conv_config = ttnn.Conv2dConfig(
            act_block_h_override=32,
            weights_dtype=self.weight.dtype,
            config_tensors_in_dram=self.config_tensors_in_dram,
            shard_layout=self.shard_layout,
        )

        # The prepared layout depends on the shard scheme and the slice config. The input size reaches
        # it through conv2d's per-size pick of the scheme, through kernel-stride folding (stride equal
        # to the kernel, decided by whether the size divides by the stride) and, for channel counts
        # that are not whole tiles, through the channel alignment the per-size DRAM slicing sets. A
        # sharded input sets the scheme itself, from a shard spec that follows the size. So a fixed
        # scheme makes the key size-free only for an interleaved input and without those two. The
        # input layout and dtype also reach prepare_conv_weights but are not in the key: this assumes
        # each Conv2d instance always gets inputs with the same memory config, layout and dtype.
        # Fixed slices have the same shape at every size, so conv2d picks the same scheme and channel
        # alignment for them at every size, a scheme of its own included.
        may_fold = self.stride == self.kernel_size and self.stride != (1, 1)
        size_free = (
            not x.is_sharded()
            and not may_fold
            and (fixed or (self.shard_layout is not None and in_channels % ttnn.TILE_SIZE == 0))
        )
        # The slice count dram_slice_area gives follows the size, so it stays out of the key, as the
        # count conv2d picks itself does. With a fixed scheme and an interleaved input the count only
        # sets how many cores share the rows, which the prepared weights do not depend on.
        # With fixed slices every slice has the same shape at every size, so the prepared layout is one too.
        key_slices = ("fixed", *self.fixed_slice_hw) if fixed else None if area_sliced else num_slices
        prepared_key = (key_slices,) if size_free else (b, h, w, key_slices)
        prepared_weight, prepared_bias = self._prepared.get(prepared_key, (None, None))
        if prepared_weight is None:
            base_kwargs = {
                "in_channels": in_channels,
                "out_channels": out_channels,
                "batch_size": b,
                "input_height": h,
                "input_width": w,
                "kernel_size": self.kernel_size,
                "stride": self.stride,
                "padding": self.padding,
                "dilation": self.dilation,
                "groups": 1,
                "device": self.mesh_device,
                "conv_config": conv_config,
            }
            prepared_weight = ttnn.prepare_conv_weights(
                weight_tensor=self.weight.data,
                weights_format="OIHW",
                input_memory_config=x.memory_config(),
                input_layout=x.get_layout(),
                has_bias=self.bias is not None,
                input_dtype=x.dtype,
                slice_config=slice_config,
                **base_kwargs,
            )
            prepared_weight = ttnn.to_device(prepared_weight, self.mesh_device)
            if self.bias is not None:
                prepared_bias = ttnn.prepare_conv_bias(
                    bias_tensor=self.bias.data,
                    input_memory_config=x.memory_config(),
                    input_layout=x.get_layout(),
                    input_dtype=x.dtype,
                    **base_kwargs,
                )
                prepared_bias = ttnn.to_device(prepared_bias, self.mesh_device)

        try:
            x, (out_height, out_width), (prepared_weight, prepared_bias) = ttnn.conv2d(
                input_tensor=x,
                weight_tensor=prepared_weight,
                bias_tensor=prepared_bias,
                in_channels=in_channels,
                out_channels=out_channels,
                device=self.mesh_device,
                kernel_size=self.kernel_size,
                stride=self.stride,
                padding=self.padding,
                batch_size=b,
                input_height=h,
                input_width=w,
                conv_config=conv_config,
                compute_config=self.compute_config,
                slice_config=slice_config,
                return_output_dim=True,
                return_weights_and_bias=True,
            )
        except RuntimeError as e:
            m = re.search(r"Out of Memory: (.*)", str(e))
            if m is None:
                raise

            msg = (
                f"conv2d out of memory with (height, width, in_channels, out_channels) = "
                f"{(h, w, self.in_channels, self.out_channels)} and mesh_shape = "
                f"{tuple(self.mesh_device.shape)}: {m.group(1)}"
            )
            raise RuntimeError(msg) from e
        self._prepared[prepared_key] = (prepared_weight, prepared_bias)

        if flat_output:
            # conv2d returns (1, 1, batch * out_height * out_width, out_channels).
            x = ttnn.reshape(x, (b, 1, out_height * out_width, -1))
        else:
            x = ttnn.reshape(x, (b, out_height, out_width, -1))

        if self.in_mesh_axis is not None:
            x = self.ccl_manager.reduce_scatter(
                x, dim=-1, mesh_axis=self.in_mesh_axis, use_persistent_buffer=use_persistent_buffer
            )

        return x


def warm_dram_slice_flatten(mesh_device: ttnn.MeshDevice, dtype: ttnn.DataType = ttnn.bfloat16) -> None:
    """Run, on a tiny tensor, the tiled reshape that ends conv2d's DRAM-sliced path.

    With two or more slices conv2d writes a tiled [N, H, W, C] output and flattens it, which is a tiled reshape
    whenever W is not whole tiles. Its kernels do not depend on the shape, but a model warmed at a size whose
    widths are whole tiles never runs it, so they would compile at the first new size that does. Calling this
    during warm-up compiles them there. One call per output dtype and buffer type: the binaries take the tile and
    element size and the accessors' memory layout as compile-time args. This one covers bfloat16 in DRAM."""
    x = ttnn.from_torch(
        torch.zeros(1, 2, 40, ttnn.TILE_SIZE),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    y = ttnn.reshape(x, (1, 1, 80, ttnn.TILE_SIZE))
    ttnn.deallocate(y)
    ttnn.deallocate(x)


def warm_fixed_slice_flatten(
    mesh_device: ttnn.MeshDevice, channels: Sequence[int], dtype: ttnn.DataType = ttnn.bfloat16
) -> None:
    """Build, on small tensors, the program-cache entries of the flatten that ends conv2d's path with fixed 2D slices
    (Conv2d.fixed_slice_hw), for each output channel count in ``channels``.

    With fixed slices the flatten is a tiled reshape that serves every shape with the same channel count, but it runs
    only where the width is not whole tiles, so a model warmed at a size whose widths are whole tiles would build its
    entries at the first new size. This one covers bfloat16 in DRAM."""
    for c in dict.fromkeys(channels):
        # 128 rows of 40 pixels: not whole tiles.
        x = ttnn.from_torch(
            torch.zeros(1, 128, 40, c),
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        y = ttnn.reshape(x, (1, 1, 128 * 40, c), reshape_tile_mode=ttnn.TileReshapeMapMode.RUNTIME_SHAPES)
        ttnn.deallocate(y)
        ttnn.deallocate(x)


def configure_conv2d(
    module: Module,
    *,
    slice_params: dict[tuple[int, ...], dict[tuple[int, int, int, int], int]] | None = None,
    config_tensors_in_dram: bool | None = None,
    shard_layout: ttnn.TensorMemoryLayout | None = None,
    dram_slice_area: int | None = None,
    fixed_slice_hw: tuple[int, int] | None = None,
) -> None:
    """Configure every Conv2d in ``module``'s tree.

    ``slice_params`` (same layout as ``Conv2d.slice_params``) is added on top of the shared table for
    each mesh shape it names, for these instances only. ``config_tensors_in_dram``, ``shard_layout``,
    ``dram_slice_area`` and ``fixed_slice_hw`` override the class defaults for them; ``fixed_slice_hw``
    of (0, 0) turns fixed slices off.
    """
    if isinstance(module, Conv2d):
        if slice_params is not None:
            table = dict(Conv2d.slice_params)
            for mesh_shape, entries in slice_params.items():
                table[mesh_shape] = {**Conv2d.slice_params.get(mesh_shape, Conv2d.slice_default), **entries}
            module.slice_params = table
        if config_tensors_in_dram is not None:
            module.config_tensors_in_dram = config_tensors_in_dram
        if shard_layout is not None and shard_layout != module.shard_layout:
            module._release_prepared()
            module.shard_layout = shard_layout
        if dram_slice_area is not None and dram_slice_area != module.dram_slice_area:
            module._release_prepared()
            module.dram_slice_area = dram_slice_area
        if fixed_slice_hw is not None:
            fixed = None if tuple(fixed_slice_hw) == (0, 0) else tuple(fixed_slice_hw)
            if fixed != module.fixed_slice_hw:
                module._release_prepared()
                module.fixed_slice_hw = fixed
    for _, child in module.named_children():
        configure_conv2d(
            child,
            slice_params=slice_params,
            config_tensors_in_dram=config_tensors_in_dram,
            shard_layout=shard_layout,
            dram_slice_area=dram_slice_area,
            fixed_slice_hw=fixed_slice_hw,
        )
