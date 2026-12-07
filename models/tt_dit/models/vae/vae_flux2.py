# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING

import torch

import ttnn

from ...layers.conv2d import configure_conv2d, fixed_slice_output_channels, warm_fixed_slice_flatten
from ...layers.linear import Linear
from ...layers.module import Module, ModuleList, Parameter
from ...parallel.config import Flux2VaeParallelConfig
from ...parallel.manager import CCLManager
from ...utils import tensor
from ...utils.substate import pop_substate, rename_substate
from ...utils.tracing import traced_function
from .vae import (
    ImagePadding,
    VaeContext,
    VaeConv2d,
    VaeDownBlock,
    VaeMidBlock,
    VaeNormDescGroup,
    VaeUpBlock,
    _norm,
    _norm_forward,
    fold_quant_conv_mean,
    warm_token_gather,
    warm_zero_padding,
    zero_padding,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence


def _padding_masks(
    ctx: VaeContext, real_hw: tuple[int, int], padded_hw: tuple[int, int], levels: int
) -> tuple[ttnn.Tensor, ...]:
    """Return the masks of the real pixels of latents of size `real_hw`
    extended to `padded_hw`, at `levels` resolutions doubling from the
    latent's (see Flux2VaeDecoder.padding_masks)."""
    (height, width), (padded_h, padded_w) = real_hw, padded_hw
    # Only the latent's mask is uploaded, [1, local H, local W, 32] per
    # device in row major, the 32 channels alike. Each resolution's mask is
    # the previous one's nearest upsample, as each local block of the image
    # doubles, so the larger ones are built on the device; host-built tiled
    # masks of [H * W, 1] move 32 times their size per device, about 2 s at
    # 3600x4640 on a 4x8 mesh. Every op serves every size with one program.
    image = torch.arange(padded_h)[:, None] < height
    image = image & (torch.arange(padded_w)[None, :] < width)
    mask = tensor.from_torch(
        image[None, :, :, None].expand(1, padded_h, padded_w, ttnn.TILE_SIZE).to(torch.bfloat16),
        device=ctx.device,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_axes=(None, ctx.h_mesh_axis, ctx.w_mesh_axis, None),
    )
    masks = []
    for level in range(levels):
        if level > 0:
            previous = mask
            mask = ttnn.upsample(previous, scale_factor=2, runtime_shapes=True)
            ttnn.deallocate(previous)
        n, local_h, local_w, c = mask.shape
        flat = ttnn.reshape(mask, (n, 1, local_h * local_w, c))
        flat = ttnn.to_layout(flat, ttnn.TILE_LAYOUT, runtime_shapes=True)
        # [1, 1, H * W, 1] over the same tiles: where broadcasts its first
        # column, which the other 31 equal.
        masks.append(ttnn.reshape(flat, (n, 1, local_h * local_w, 1), flat.padded_shape))
    ttnn.deallocate(mask)
    return tuple(masks)


# https://github.com/black-forest-labs/flux2/blob/6bb103559da75b67d75bf77cebba0027ba412ebc/src/flux2/autoencoder.py#L271
class Flux2VaeDecoder(Module):
    _PATCH_SIZE = 2

    # The output size per chip (height, width) of the fixed 2D slices of the
    # convs at each resolution, from the latent's (1/8 of the image) to the
    # image's, or None for conv2d's own slicing, which adds program-cache
    # entries at every new image size. See Conv2d.fixed_slice_hw.
    fixed_slice_hw_per_level: tuple[tuple[int, int], ...] | None = ((32, 32), (32, 64), (64, 64), (128, 128))

    def __init__(
        self,
        *,
        out_channels: int = 3,
        block_out_channels: Sequence[int] = (128, 256, 512, 512),
        layers_per_block: int = 2,
        z_channels: int = 32,
        parallel_config: Flux2VaeParallelConfig,
        device: ttnn.MeshDevice,
        ccl_manager: CCLManager | None,
        use_conv3d: bool = False,
        local_query_attention: bool = False,
    ) -> None:
        super().__init__()

        ctx = VaeContext(
            tp_axis=parallel_config.tp_parallel.mesh_axis if parallel_config.tp_parallel is not None else None,
            device=device,
            ccl_manager=ccl_manager,
            h_mesh_axis=parallel_config.h_parallel.mesh_axis if parallel_config.h_parallel is not None else None,
            h_factor=parallel_config.h_parallel.factor if parallel_config.h_parallel is not None else 1,
            w_mesh_axis=parallel_config.w_parallel.mesh_axis if parallel_config.w_parallel is not None else None,
            w_factor=parallel_config.w_parallel.factor if parallel_config.w_parallel is not None else 1,
            use_conv3d=use_conv3d,
            local_query_attention=local_query_attention,
            # Layout conversions and row-major upsamples serve every image size
            # after warming one.
            runtime_shapes=True,
        )

        if ctx.tp_axis is not None and ctx.ccl_manager is None:
            msg = "ccl_manager must be provided if tensor parallelism is used"
            raise ValueError(msg)

        channel_counts = [block_out_channels[-1], *block_out_channels[::-1]]
        eps = 1e-6

        # Its rows follow the image size, so with runtime_shapes it takes one
        # matmul config for every row count. Otherwise the 1D kernel at up to
        # 128 rows per chip (256x256 on a 2x4 mesh) and the blocks picked by
        # the rows each compile a program of their own.
        self.post_quant_conv = Linear(
            z_channels, z_channels, mesh_device=ctx.device, row_independent_matmul_config=ctx.runtime_shapes
        )
        self.conv_in = VaeConv2d(z_channels, channel_counts[0], kernel_size=3, padding=1, ctx=ctx)

        # A K chunk of 64 keeps the SDPA's second program, with its doubled Q
        # buffer, in the L1 that the pipeline leaves on a T3000, where sizes up
        # to the pixel budget reach it (VaeAttention.warm_sdpa).
        self.mid_block = VaeMidBlock(
            num_channels=channel_counts[0],
            norm=VaeNormDescGroup(num_groups=32, eps=eps),
            ctx=ctx,
            sdpa_k_chunk_size=64,
        )

        self.up_blocks = ModuleList(
            VaeUpBlock(
                in_channels=ch_in,
                out_channels=ch_out,
                upsample=i != len(channel_counts) - 2,
                num_layers=layers_per_block + 1,
                norm=VaeNormDescGroup(num_groups=32, eps=eps),
                ctx=ctx,
            )
            for i, (ch_in, ch_out) in enumerate(itertools.pairwise(channel_counts))
        )

        self.conv_norm_out = _norm(
            VaeNormDescGroup(num_groups=32, eps=1e-6),
            num_channels=channel_counts[-1],
            ctx=ctx,
            activation_fn="silu",
        )
        self.conv_out = VaeConv2d(
            channel_counts[-1], out_channels, kernel_size=3, padding=1, tensor_parallel=False, ctx=ctx
        )

        bn_size = self._PATCH_SIZE**2 * z_channels
        self.bn_running_mean = Parameter(total_shape=[bn_size], device=ctx.device)
        self.bn_running_var = Parameter(total_shape=[bn_size], device=ctx.device)
        self.bn_eps = 1e-4
        # The latent normalization's mean and standard deviation on the host,
        # read once.
        self._bn_host: tuple[torch.Tensor, torch.Tensor] | None = None

        self._ctx = ctx

        # The pipeline traces the decoder at every image size, and each keeps its own conv config
        # tensors, which would not fit in L1_SMALL.
        configure_conv2d(self, config_tensors_in_dram=True)
        # Every conv uses fixed 2D slices. Each conv then runs as slices of one
        # output size per level at every image size, and adds no program-cache
        # entries at a new size. Their flatten's entries are built here, one per
        # channel count, as the warm size never runs it. The conv3d path has no
        # slices: its program serves every size as it is.
        if self.fixed_slice_hw_per_level is not None and not use_conv3d:
            for level, modules in enumerate(self._conv_levels()):
                for module in modules:
                    configure_conv2d(module, fixed_slice_hw=self.fixed_slice_hw_per_level[level])
            warm_fixed_slice_flatten(ctx.device, fixed_slice_output_channels(self))
        # Warm the mid block's token gather where the token rows per chip are
        # not whole tiles, which the warm size (1024x1024) does not have.
        warm_token_gather(ctx, channel_counts[0])
        warm_zero_padding(ctx)
        # And padding_masks' programs, which a warm size that splits evenly
        # over the devices does not run. Upsample's program serves every size
        # with more rows per device than the grid has cores; this one has two
        # rows of that many pixels.
        if ctx.h_factor > 1 or ctx.w_factor > 1:
            grid = ctx.device.compute_with_storage_grid_size()
            width = ctx.w_factor * grid.x * grid.y + 1
            for mask in self.padding_masks(height=ctx.h_factor + 1, width=width):
                ttnn.deallocate(mask)

    def attention_tokens(self, image_size: tuple[int, int]) -> int:
        """Return the tokens per device of the mid block's attention for an
        image of size (height, width)."""
        scale = 2 ** (len(self._conv_levels()) - 1)
        h, w = image_size
        return math.ceil(h / scale / self._ctx.h_factor) * math.ceil(w / scale / self._ctx.w_factor)

    def warm_sdpa(self, image_sizes: Iterable[tuple[int, int]]) -> None:
        """Build the mid block's attention programs that images of the given
        sizes (height, width) reach; see VaeAttention.warm_sdpa."""
        tokens = max(self.attention_tokens(size) for size in image_sizes)
        for attention in self.mid_block.attentions:
            attention.warm_sdpa(tokens)

    def _conv_levels(self) -> list[list[Module]]:
        """Return the modules holding the convs at each resolution, from the
        latent's to the image's. Each up block's resnets run at the resolution
        its upsampler leaves, which the next block's resnets share."""
        levels: list[list[Module]] = [[self.conv_in, self.mid_block]]
        for block in self.up_blocks:
            levels[-1].append(block.resnets)
            if block.upsampler is not None:
                levels.append([block.upsampler])
        levels[-1].append(self.conv_out)
        return levels

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        # remove encoder state
        pop_substate(state, "encoder")
        pop_substate(state, "quant_conv")

        if "post_quant_conv.weight" in state:
            state["post_quant_conv.weight"] = state["post_quant_conv.weight"].squeeze(2, 3)

        if "bn.running_mean" in state:
            state["bn_running_mean"] = state.pop("bn.running_mean")
        if "bn.running_var" in state:
            state["bn_running_var"] = state.pop("bn.running_var")
        state.pop("bn.num_batches_tracked", None)
        # New statistics replace the ones read to the host.
        self._bn_host = None

        rename_substate(state, "decoder", "")

    def preprocess_and_unpatchify(self, z: torch.Tensor, *, height: int, width: int) -> ttnn.Tensor:
        """Undo the latent normalization and the patchify of all tokens, [N, (H
        / P) * (W / P), C * P * P], on the host, and upload the result split
        over the H and W mesh axes, [N, H / h_factor, W / w_factor, C] per
        device, row major. On the device this was a layout conversion, a permute
        and a mesh partition per axis, a program per image size each, for about
        1 MB at 1024x1024; the transfers cost a few ms instead.

        Where H or W does not split over its devices, the latents are extended
        with zeros to the next multiple; pass `padding_masks` and
        `padded_to_real_ratio` to `forward`, and crop the decoded image back."""
        p = self._PATCH_SIZE
        assert height % p == 0 and width % p == 0, f"{height}x{width} is not whole patches"
        if self._bn_host is None:
            replicated = (None,)
            mean = tensor.to_torch(self.bn_running_mean.data, mesh_axes=replicated).float()
            var = tensor.to_torch(self.bn_running_var.data, mesh_axes=replicated).float()
            self._bn_host = (mean, torch.sqrt(var + self.bn_eps))
        mean, std = self._bn_host
        z = z.float() * std + mean
        z = z.reshape(z.shape[0], height // p, width // p, -1, p, p).permute(0, 1, 4, 2, 5, 3)
        # The latent is converted to bfloat16 here already, since from_torch
        # converts other dtypes on the device, at a program per shape.
        z = z.reshape(z.shape[0], height, width, -1).to(torch.bfloat16)
        pad_h, pad_w = -height % self._ctx.h_factor, -width % self._ctx.w_factor
        z = torch.nn.functional.pad(z, (0, 0, 0, pad_w, 0, pad_h))
        # The tensor stays row major, since the decoder flattens it before
        # tilizing (see forward).
        return tensor.from_torch(
            z,
            device=self._ctx.device,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_axes=(None, self._ctx.h_mesh_axis, self._ctx.w_mesh_axis, None),
        )

    def padding_masks(self, *, height: int, width: int) -> tuple[ttnn.Tensor, ...] | None:
        """Return the masks of the real pixels at each resolution, from the
        latent's to the image's, for latents of size `height` x `width` that
        `preprocess_and_unpatchify` extends to split over the devices. Each mask
        is [1, 1, H * W, 1] per device, with the local (H, W), and holds one
        where the pixel is in the image and zero in the padding (see
        `zero_padding`). Return None where nothing is extended."""
        h_factor, w_factor = self._ctx.h_factor, self._ctx.w_factor
        padded_h, padded_w = -(-height // h_factor) * h_factor, -(-width // w_factor) * w_factor
        if (padded_h, padded_w) == (height, width):
            return None
        return _padding_masks(self._ctx, (height, width), (padded_h, padded_w), len(self.up_blocks))

    def padded_to_real_ratio(self, *, height: int, width: int) -> float:
        """Return the pixel count of latents of size `height` x `width` as
        `preprocess_and_unpatchify` extends them, over the real one. It is the
        same at every resolution, and 1 where nothing is extended."""
        h_factor, w_factor = self._ctx.h_factor, self._ctx.w_factor
        padded_h, padded_w = -(-height // h_factor) * h_factor, -(-width // w_factor) * w_factor
        return (padded_h * padded_w) / (height * width)

    @traced_function(device=lambda self: self._ctx.device, clone_prep_inputs=False)
    def forward(
        self, z: ttnn.Tensor, /, masks: tuple[ttnn.Tensor, ...] | None = None, padded_to_real_ratio: float = 1.0
    ) -> ttnn.Tensor:
        # Input arrives from preprocess_and_unpatchify in row major, [N, H, W,
        # C] split over the H and W axes where the VAE has them. The tiled
        # activations stay flat, [N, 1, H * W, C], and are made 4D only in row
        # major (see VaeConv2d.forward). A tiled reshape between the two moves
        # data whenever the local W is not whole tiles.
        n, h, w, c = z.shape
        hw = (h, w)
        # Tilizing the flat tensor pads only at its end, not per row of latents.
        z = ttnn.to_layout(ttnn.reshape(z, (n, 1, h * w, c)), ttnn.TILE_LAYOUT, runtime_shapes=self._ctx.runtime_shapes)
        # post_quant_conv is a per-position Linear, and the conv pyramid below
        # exchanges halos.
        z = self.post_quant_conv.forward(z)

        # `masks` (see padding_masks) holds one per resolution, for the padding
        # past the image's edge, and `padded_to_real_ratio` (see that method)
        # lets the group norms leave the padding out.
        def padding(level: int) -> ImagePadding | None:
            return ImagePadding(masks[level], padded_to_real_ratio) if masks is not None else None

        z = self.conv_in.forward(zero_padding(z, padding(0)), hw)
        z = self.mid_block.forward(z, hw, padding(0))

        for level, block in enumerate(self.up_blocks):
            z = block.forward(z, hw, padding(level))
            hw = block.output_hw(hw)

        last = padding(len(self.up_blocks) - 1)
        z = _norm_forward(self.conv_norm_out, zero_padding(z, last), last)
        z = zero_padding(z, last)

        if self._ctx.ccl_manager is not None and self._ctx.tp_axis is not None:
            z = self._ctx.ccl_manager.all_gather(z, dim=-1, mesh_axis=self._ctx.tp_axis, use_hyperparams=True)

        # The image stays split over the H and W axes, and the host assembles it
        # (see output_concat_dims), which saves gathering it on the device, at a
        # program per image size. It stays flat too, as [N, 1, H * W, C] tiled;
        # flat_to_row_major with output_hw makes it [N, H, W, C].
        return self.conv_out.forward(z, hw)

    @property
    def runtime_shapes(self) -> bool:
        """Return whether the decoder's layout conversions and row-major
        upsamples use one program for every image size. The pipeline's
        float_to_uint8 follows this setting."""
        return self._ctx.runtime_shapes

    def output_hw(self, hw: tuple[int, int]) -> tuple[int, int]:
        """Return the local (H, W) of the image decoded from latents of local
        size `hw`."""
        for block in self.up_blocks:
            hw = block.output_hw(hw)
        return hw

    def output_concat_dims(self) -> list[int | None]:
        """Return, per mesh axis, the dimension of the [N, H, W, C] output that
        its shards are split along, or None where the output is not split. These
        are the concat_dims of fast_device_to_host."""
        dims: list[int | None] = [None] * len(tuple(self._ctx.device.shape))
        if self._ctx.h_factor > 1 and self._ctx.h_mesh_axis is not None:
            dims[self._ctx.h_mesh_axis] = 1
        if self._ctx.w_factor > 1 and self._ctx.w_mesh_axis is not None:
            dims[self._ctx.w_mesh_axis] = 2
        return dims


# https://github.com/black-forest-labs/flux2/blob/6bb103559da75b67d75bf77cebba0027ba412ebc/src/flux2/autoencoder.py#L189
class Flux2VaeEncoder(Module):
    """The FLUX.2 VAE encoder, producing the mean of the latent distribution."""

    # The output size per chip (height, width) of the fixed 2D slices of the
    # convs at each resolution, from the image's to the latent's (1/8 of the
    # image), or None for conv2d's own slicing. The values are the decoder's, in
    # the order of the resolutions. See Conv2d.fixed_slice_hw.
    fixed_slice_hw_per_level: tuple[tuple[int, int], ...] | None = ((128, 128), (64, 64), (32, 64), (32, 32))

    def __init__(
        self,
        *,
        in_channels: int = 3,
        block_out_channels: Sequence[int] = (128, 256, 512, 512),
        layers_per_block: int = 2,
        z_channels: int = 32,
        parallel_config: Flux2VaeParallelConfig,
        device: ttnn.MeshDevice,
        ccl_manager: CCLManager | None,
        group_norm_max_block_rows: int | None = None,
    ) -> None:
        super().__init__()

        ctx = VaeContext(
            tp_axis=parallel_config.tp_parallel.mesh_axis if parallel_config.tp_parallel is not None else None,
            device=device,
            ccl_manager=ccl_manager,
            h_mesh_axis=parallel_config.h_parallel.mesh_axis if parallel_config.h_parallel is not None else None,
            h_factor=parallel_config.h_parallel.factor if parallel_config.h_parallel is not None else 1,
            w_mesh_axis=parallel_config.w_parallel.mesh_axis if parallel_config.w_parallel is not None else None,
            w_factor=parallel_config.w_parallel.factor if parallel_config.w_parallel is not None else 1,
            group_norm_max_block_rows=group_norm_max_block_rows,
            # As in the decoder, the layout conversions and halo exchanges serve
            # every image size after warming one.
            runtime_shapes=True,
        )

        if ctx.tp_axis is not None and ctx.ccl_manager is None:
            msg = "ccl_manager must be provided if tensor parallelism is used"
            raise ValueError(msg)

        channel_counts = [block_out_channels[0], *block_out_channels]
        norm = VaeNormDescGroup(num_groups=32, eps=1e-6)

        self.conv_in = VaeConv2d(in_channels, channel_counts[0], kernel_size=3, padding=1, ctx=ctx)

        self.down_blocks = ModuleList(
            VaeDownBlock(
                in_channels=ch_in,
                out_channels=ch_out,
                num_layers=layers_per_block,
                downsample=i != len(channel_counts) - 2,
                norm=norm,
                ctx=ctx,
            )
            for i, (ch_in, ch_out) in enumerate(itertools.pairwise(channel_counts))
        )

        # A Q chunk of 64 halves the Q buffer that the SDPA's second program
        # doubles, which it reaches where a chip holds all of the image's
        # tokens, as in FLUX 3 Image Klein's encode. A smaller K chunk would do
        # the same, but doubles the encoder's error.
        self.mid_block = VaeMidBlock(num_channels=channel_counts[-1], norm=norm, ctx=ctx, sdpa_q_chunk_size=64)

        self.conv_norm_out = _norm(norm, num_channels=channel_counts[-1], ctx=ctx, activation_fn="silu")
        # The quant_conv mean half is folded into conv_out, which then has z_channels outputs, too few
        # to split across devices.
        self.conv_out = VaeConv2d(
            channel_counts[-1], z_channels, kernel_size=3, padding=1, tensor_parallel=False, ctx=ctx
        )

        self._z_channels = z_channels
        self._ctx = ctx

        configure_conv2d(self, config_tensors_in_dram=True)
        # Every conv uses fixed 2D slices, as in the decoder, so the convs add
        # no program-cache entries at a new image size. This also warms what the
        # warm size does not run, namely the slices' flatten and the mid block's
        # token gather where the token rows per chip are not whole tiles.
        if self.fixed_slice_hw_per_level is not None:
            for level, modules in enumerate(self._conv_levels()):
                for module in modules:
                    configure_conv2d(module, fixed_slice_hw=self.fixed_slice_hw_per_level[level])
            warm_fixed_slice_flatten(ctx.device, fixed_slice_output_channels(self))
        warm_token_gather(ctx, channel_counts[-1])
        warm_zero_padding(ctx)
        # And padding_masks' programs, as in Flux2VaeDecoder.__init__.
        if ctx.h_factor > 1 or ctx.w_factor > 1:
            grid = ctx.device.compute_with_storage_grid_size()
            scale = self._downsampling()
            height, width = (ctx.h_factor + 1) * scale, (ctx.w_factor * grid.x * grid.y + 1) * scale
            for mask in self.padding_masks(height=height, width=width):
                ttnn.deallocate(mask)

    def _downsampling(self) -> int:
        """Return the factor by which the encoder shrinks each side of the image."""
        return 2 ** sum(block.downsampler is not None for block in self.down_blocks)

    def input_multiples(self) -> tuple[int, int]:
        """Return the multiples (height, width) that an image's size must be
        to split over the devices at every resolution. Extend an image with
        zero rows and columns to them, pass `padding_masks` and
        `padded_to_real_ratio` to `forward`, and crop the latents back."""
        scale = self._downsampling()
        return self._ctx.h_factor * scale, self._ctx.w_factor * scale

    def _padded_size(self, height: int, width: int) -> tuple[int, int]:
        multiple_h, multiple_w = self.input_multiples()
        return -(-height // multiple_h) * multiple_h, -(-width // multiple_w) * multiple_w

    def padding_masks(self, *, height: int, width: int) -> tuple[ttnn.Tensor, ...] | None:
        """Return the masks of the real pixels at each resolution, from the
        image's to the latent's, for an image of size `height` x `width`
        extended to `input_multiples`, as in Flux2VaeDecoder.padding_masks.
        Return None where nothing is extended."""
        padded_h, padded_w = self._padded_size(height, width)
        if (padded_h, padded_w) == (height, width):
            return None
        scale = self._downsampling()
        assert height % scale == 0 and width % scale == 0, f"{height}x{width} is not whole latent pixels"
        masks = _padding_masks(
            self._ctx, (height // scale, width // scale), (padded_h // scale, padded_w // scale), len(self.down_blocks)
        )
        return masks[::-1]

    def padded_to_real_ratio(self, *, height: int, width: int) -> float:
        """Return the pixel count of an image of size `height` x `width`
        extended to `input_multiples`, over the real one. It is the same at
        every resolution, and 1 where nothing is extended."""
        padded_h, padded_w = self._padded_size(height, width)
        return (padded_h * padded_w) / (height * width)

    def warm_sdpa(self, image_sizes: Iterable[tuple[int, int]]) -> None:
        """Build the mid block's attention programs that images of the given
        sizes (height, width) reach; see VaeAttention.warm_sdpa."""
        scale = 2 ** (len(self._conv_levels()) - 1)
        tokens = max(
            math.ceil(h / scale / self._ctx.h_factor) * math.ceil(w / scale / self._ctx.w_factor)
            for h, w in image_sizes
        )
        for attention in self.mid_block.attentions:
            attention.warm_sdpa(tokens)

    def _conv_levels(self) -> list[list[Module]]:
        """Return the modules holding the convs at each resolution, from the
        image's to the latent's. Each down block's resnets run at the resolution
        the previous block's downsampler leaves, and a downsampler's conv at the
        one it makes."""
        levels: list[list[Module]] = [[self.conv_in]]
        for block in self.down_blocks:
            levels[-1].append(block.resnets)
            if block.downsampler is not None:
                levels.append([block.downsampler])
        levels[-1].extend([self.mid_block, self.conv_out])
        return levels

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        pop_substate(state, "decoder")
        pop_substate(state, "post_quant_conv")
        pop_substate(state, "bn")
        rename_substate(state, "encoder", "")

        for block in range(len(self.down_blocks)):
            rename_substate(state, f"down_blocks.{block}.downsamplers.0", f"down_blocks.{block}.downsampler")

        fold_quant_conv_mean(
            state, conv_out_prefix="conv_out.", quant_conv_prefix="quant_conv.", latent_channels=self._z_channels
        )

    def forward(
        self, x: ttnn.Tensor, /, masks: tuple[ttnn.Tensor, ...] | None = None, padded_to_real_ratio: float = 1.0
    ) -> ttnn.Tensor:
        """Encode an image into the mean of its latent distribution.

        Args:
            x: Image of shape (B, H, W, C) with values in [-1, 1], spatially sharded, in row-major
                layout, extended with zeros to `input_multiples` where it does not split.
            masks: `padding_masks` of the image, where it is extended.
            padded_to_real_ratio: `padded_to_real_ratio` of the image.

        Returns:
            The latent mean, flat and tiled as (B, 1, H / 8 * W / 8, z_channels),
            split over the H and W axes like the input; flat_to_row_major with
            output_hw makes it (B, H / 8, W / 8, z_channels).
        """
        # The tiled activations stay flat, as in Flux2VaeDecoder.forward.
        _, h, w, _ = x.shape
        hw = (h, w)

        def padding(level: int) -> ImagePadding | None:
            return ImagePadding(masks[level], padded_to_real_ratio) if masks is not None else None

        # The input's padding is zero from the host.
        x = self.conv_in.forward(x, hw)

        for level, block in enumerate(self.down_blocks):
            x = block.forward(x, hw, padding(level))
            hw = block.output_hw(hw)

        last = padding(len(self.down_blocks) - 1)
        x = self.mid_block.forward(x, hw, last)

        x = _norm_forward(self.conv_norm_out, zero_padding(x, last), last)
        x = zero_padding(x, last)

        if self._ctx.ccl_manager is not None and self._ctx.tp_axis is not None:
            x = self._ctx.ccl_manager.all_gather(x, dim=-1, mesh_axis=self._ctx.tp_axis, use_hyperparams=True)

        # The latents stay split over the H and W axes for the host to assemble
        # (see output_concat_dims), which on a single host saves gathering them
        # on the device, at a program per image size.
        return self.conv_out.forward(x, hw)

    @property
    def runtime_shapes(self) -> bool:
        """Return whether the encoder's layout conversions and halo exchanges
        use one program for every image size. The pipeline's flat_to_row_major
        of the latents follows this setting."""
        return self._ctx.runtime_shapes

    def output_hw(self, hw: tuple[int, int]) -> tuple[int, int]:
        """Return the local (H, W) of the latents of an image of local size
        `hw`."""
        for block in self.down_blocks:
            hw = block.output_hw(hw)
        return hw

    def output_concat_dims(self) -> list[int | None]:
        """Return, per mesh axis, the dimension of the [N, H, W, C] output that
        its shards are split along, or None where the output is not split. These
        are the concat_dims of fast_device_to_host."""
        dims: list[int | None] = [None] * len(tuple(self._ctx.device.shape))
        if self._ctx.h_factor > 1 and self._ctx.h_mesh_axis is not None:
            dims[self._ctx.h_mesh_axis] = 1
        if self._ctx.w_factor > 1 and self._ctx.w_mesh_axis is not None:
            dims[self._ctx.w_mesh_axis] = 2
        return dims
