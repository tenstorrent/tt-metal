# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import itertools
from dataclasses import replace
from typing import TYPE_CHECKING

import ttnn

from ...layers.conv2d import configure_conv2d
from ...layers.linear import Linear
from ...layers.module import Module, ModuleList, Parameter
from ...parallel.config import Flux2VaeParallelConfig
from ...parallel.manager import CCLManager
from ...utils.substate import pop_substate, rename_substate
from ...utils.tracing import traced_function
from .vae import (
    VaeContext,
    VaeConv2d,
    VaeDownBlock,
    VaeMidBlock,
    VaeNormDescGroup,
    VaeUpBlock,
    _all_gather_hw,
    _norm,
    build_padding,
    fold_quant_conv_mean,
    zero_padding,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import torch


def _spatial_presets(ctx: VaeContext) -> tuple[VaeContext, VaeContext]:
    """The spatial sharding of ``ctx`` (tall) and the same with H and W swapped (wide)."""
    wide = replace(
        ctx, h_mesh_axis=ctx.w_mesh_axis, h_factor=ctx.w_factor, w_mesh_axis=ctx.h_mesh_axis, w_factor=ctx.h_factor
    )
    return replace(ctx), wide


def _use_spatial(ctx: VaeContext, preset: VaeContext) -> None:
    """Copy the spatial fields of ``preset`` into ``ctx``, which the blocks read at call time."""
    ctx.h_mesh_axis = preset.h_mesh_axis
    ctx.h_factor = preset.h_factor
    ctx.w_mesh_axis = preset.w_mesh_axis
    ctx.w_factor = preset.w_factor


def _set_padding(
    ctx: VaeContext,
    *,
    num_levels: int,
    height: int,
    width: int,
    real_height: int,
    real_width: int,
    mask_always: bool,
) -> None:
    """Build ``ctx.padding`` for an input of ``height`` x ``width`` pixels whose top-left ``real_height`` x
    ``real_width`` are real, with masks at ``num_levels`` resolutions, each twice the previous, and the
    attention key padding at the input's."""
    assert ctx.h_factor > 1 or ctx.w_factor > 1, "padding needs the fused group norm of a spatial split"
    _clear_padding(ctx)
    ctx.padding = build_padding(
        ctx,
        height=height,
        width=width,
        real_height=real_height,
        real_width=real_width,
        scales=[2**i for i in range(num_levels)],
        attention_scales=[1],
        mask_always=mask_always,
    )


def _clear_padding(ctx: VaeContext) -> None:
    if ctx.padding is not None:
        ctx.padding.deallocate()
        ctx.padding = None


# https://github.com/black-forest-labs/flux2/blob/6bb103559da75b67d75bf77cebba0027ba412ebc/src/flux2/autoencoder.py#L271
class Flux2VaeDecoder(Module):
    """The FLUX.2 VAE decoder.

    Its blocks share one ``VaeContext``. ``tall_context`` is the spatial sharding of
    ``parallel_config`` and ``wide_context`` the same with H and W swapped; ``use_context`` copies
    the spatial fields of either into the shared context, and every block reads them at call time.
    The caller picks one per decode, e.g. to shard whichever side of the image divides evenly.

    ``set_padding`` makes a decode leave zero padding at the bottom and right of its latent out of the math
    (see ``VaePadding``); with ``transposable`` (conv3d), ``use_transposed_kernels`` decodes a transposed
    latent with the programs of the untransposed shape.
    """

    _PATCH_SIZE = 2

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
        transposable: bool = False,
    ) -> None:
        super().__init__()

        if transposable and not use_conv3d:
            msg = "transposable needs use_conv3d"
            raise ValueError(msg)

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
            transposable=transposable,
        )

        if ctx.tp_axis is not None and ctx.ccl_manager is None:
            msg = "ccl_manager must be provided if tensor parallelism is used"
            raise ValueError(msg)

        channel_counts = [block_out_channels[-1], *block_out_channels[::-1]]
        eps = 1e-6

        self.post_quant_conv = Linear(z_channels, z_channels, mesh_device=ctx.device)
        self.conv_in = VaeConv2d(z_channels, channel_counts[0], kernel_size=3, padding=1, ctx=ctx)

        self.mid_block = VaeMidBlock(
            num_channels=channel_counts[0],
            norm=VaeNormDescGroup(num_groups=32, eps=eps),
            ctx=ctx,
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

        self._ctx = ctx
        self.tall_context, self.wide_context = _spatial_presets(ctx)

        # The pipeline traces the decoder at every image size, and each keeps its own conv config
        # tensors, which would not fit in L1_SMALL.
        configure_conv2d(self, config_tensors_in_dram=True)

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

        rename_substate(state, "decoder", "")

    def use_context(self, preset: VaeContext) -> None:
        """Make ``preset`` (``tall_context`` or ``wide_context``) the spatial sharding of later calls.

        Eager only: a trace captured under one context must not be replayed under the other.
        """
        _use_spatial(self._ctx, preset)

    def use_transposed_kernels(self, transposed: bool) -> None:
        """Run later calls with every conv kernel's rows and columns swapped, for a transposed latent: the
        output is the transpose of the untransposed latent's. Eager only, like ``use_context``."""
        assert not transposed or self._ctx.transposable, "the decoder was built without transposable"
        self._ctx.transposed = transposed

    def set_padding(
        self, *, height: int, width: int, real_height: int, real_width: int, mask_always: bool = False
    ) -> None:
        """Make the next ``forward`` decode a latent of ``height`` x ``width`` pixels whose top-left
        ``real_height`` x ``real_width`` are real and the rest zero padding, as an unpadded latent of the real
        size would be decoded; the caller crops. The masks are built on the device for every level from index
        counts compared against the real size, so no program depends on it. ``mask_always`` masks also without
        padding, as a warm-up must. Eager only; ``clear_padding`` frees them."""
        num_upsamples = sum(block.upsampler is not None for block in self.up_blocks)
        _set_padding(
            self._ctx,
            num_levels=num_upsamples + 1,
            height=height,
            width=width,
            real_height=real_height,
            real_width=real_width,
            mask_always=mask_always,
        )

    def clear_padding(self) -> None:
        _clear_padding(self._ctx)

    def _inv_normalize(self, z: ttnn.Tensor) -> ttnn.Tensor:
        s = ttnn.sqrt(self.bn_running_var.data + self.bn_eps)
        m = self.bn_running_mean.data
        return z * s + m

    def preprocess_and_unpatchify(self, z: ttnn.Tensor, *, height: int, width: int) -> ttnn.Tensor:
        # N, (H / P) * (W / P), C * P * P -> N, H/h_factor, W, C
        # Input may be H-sharded (h_factor rows per device) or fully replicated.
        # W-sharding is applied by the caller after this call, once the spatial layout
        # is restored (H/W are interleaved in patchified tokens so W can't be split here).
        p = self._PATCH_SIZE
        assert (
            height % (p * self._ctx.h_factor) == 0
        ), f"height {height} must be divisible by patch {p} * h_factor {self._ctx.h_factor}"
        assert (
            width % (p * self._ctx.w_factor) == 0
        ), f"width {width} must be divisible by patch {p} * w_factor {self._ctx.w_factor}"
        height_local = height // self._ctx.h_factor

        z = self._inv_normalize(z)
        z = ttnn.to_layout(z, ttnn.ROW_MAJOR_LAYOUT)
        z = z.reshape([z.shape[0], height_local // p, width // p, -1, p, p])
        z = ttnn.permute(z, [0, 1, 4, 2, 5, 3])
        z = z.reshape([z.shape[0], height_local, width, -1])
        z = ttnn.to_layout(z, ttnn.TILE_LAYOUT)
        return z

    @traced_function(device=lambda self: self._ctx.device, clone_prep_inputs=False)
    def forward(self, z: ttnn.Tensor, /) -> ttnn.Tensor:
        # Input arrives H-sharded when SP is active (preprocess_and_unpatchify uses per-device
        # H), or replicated when SP is off — both cases work for post_quant_conv (per-position
        # Linear) and the SP-aware conv pyramid below.
        z = self.post_quant_conv.forward(z)

        z = self.conv_in.forward(zero_padding(self._ctx, z))
        z = self.mid_block.forward(z)

        for block in self.up_blocks:
            z = block.forward(z)

        z = self.conv_norm_out.forward(zero_padding(self._ctx, z))

        if self._ctx.ccl_manager is not None and self._ctx.tp_axis is not None:
            z = self._ctx.ccl_manager.all_gather(z, dim=-1, mesh_axis=self._ctx.tp_axis, use_hyperparams=True)

        z = self.conv_out.forward(zero_padding(self._ctx, z))
        return _all_gather_hw(self._ctx, z)


# https://github.com/black-forest-labs/flux2/blob/6bb103559da75b67d75bf77cebba0027ba412ebc/src/flux2/autoencoder.py#L189
class Flux2VaeEncoder(Module):
    """The FLUX.2 VAE encoder, producing the mean of the latent distribution.

    ``tall_context``, ``wide_context`` and ``use_context`` are the decoder's. A stride-2 downsample needs an
    even band per chip; before one that would get an odd band, ``forward`` gathers the activation and runs the
    remaining layers with no spatial split, then restores the context. ``conv3d_blockings`` becomes the
    context's ``VaeContext.conv3d_blockings``.

    ``set_padding`` makes an encode leave zero padding at the bottom and right of its image out of the math,
    as the decoder's does; a padded image must give every chip an even band at every downsample, since the
    masks are keyed on the split shapes. With ``transposable`` (conv3d), ``use_transposed_kernels`` encodes a
    transposed image with the programs of the untransposed shape.
    """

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
        use_conv3d: bool = False,
        group_norm_max_block_rows: int | None = None,
        conv3d_blockings: Mapping[tuple, tuple[int, int, int, int, int]] | None = None,
        transposable: bool = False,
    ) -> None:
        super().__init__()

        if transposable and not use_conv3d:
            msg = "transposable needs use_conv3d"
            raise ValueError(msg)

        ctx = VaeContext(
            tp_axis=parallel_config.tp_parallel.mesh_axis if parallel_config.tp_parallel is not None else None,
            device=device,
            ccl_manager=ccl_manager,
            h_mesh_axis=parallel_config.h_parallel.mesh_axis if parallel_config.h_parallel is not None else None,
            h_factor=parallel_config.h_parallel.factor if parallel_config.h_parallel is not None else 1,
            w_mesh_axis=parallel_config.w_parallel.mesh_axis if parallel_config.w_parallel is not None else None,
            w_factor=parallel_config.w_parallel.factor if parallel_config.w_parallel is not None else 1,
            use_conv3d=use_conv3d,
            group_norm_max_block_rows=group_norm_max_block_rows,
            conv3d_blockings=dict(conv3d_blockings or {}),
            transposable=transposable,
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

        self.mid_block = VaeMidBlock(num_channels=channel_counts[-1], norm=norm, ctx=ctx)

        self.conv_norm_out = _norm(norm, num_channels=channel_counts[-1], ctx=ctx, activation_fn="silu")
        # The quant_conv mean half is folded into conv_out, which then has z_channels outputs, too few
        # to split across devices.
        self.conv_out = VaeConv2d(
            channel_counts[-1], z_channels, kernel_size=3, padding=1, tensor_parallel=False, ctx=ctx
        )

        self._z_channels = z_channels
        self._ctx = ctx
        self.tall_context, self.wide_context = _spatial_presets(ctx)

        configure_conv2d(self, config_tensors_in_dram=True)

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

    def use_context(self, preset: VaeContext) -> None:
        """Make ``preset`` (``tall_context`` or ``wide_context``) the spatial sharding of later calls."""
        _use_spatial(self._ctx, preset)

    def use_transposed_kernels(self, transposed: bool) -> None:
        """Run later calls with every conv kernel's rows and columns swapped, for a transposed image: the
        latent is the transpose of the untransposed image's. Eager only, like ``use_context``."""
        assert not transposed or self._ctx.transposable, "the encoder was built without transposable"
        self._ctx.transposed = transposed

    def set_padding(
        self, *, height: int, width: int, real_height: int, real_width: int, mask_always: bool = False
    ) -> None:
        """Make the next ``forward`` encode an image whose latent is ``height`` x ``width`` and whose top-left
        ``real_height`` x ``real_width`` latent pixels are real, the rest zero padding, as an unpadded image of
        the real size would be encoded; the caller crops the latent. As ``Flux2VaeDecoder.set_padding``, with
        the masks at every level from the latent up to the image."""
        num_downsamples = sum(block.downsampler is not None for block in self.down_blocks)
        _set_padding(
            self._ctx,
            num_levels=num_downsamples + 1,
            height=height,
            width=width,
            real_height=real_height,
            real_width=real_width,
            mask_always=mask_always,
        )

    def clear_padding(self) -> None:
        _clear_padding(self._ctx)

    def forward(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """Encode an image into the mean of its latent distribution.

        Args:
            x: Image of shape (B, H, W, C) with values in [-1, 1], spatially sharded, in row-major
                layout.

        Returns:
            The latent mean of shape (B, H / 8, W / 8, z_channels), replicated.
        """
        preset = replace(self._ctx)
        try:
            x = self.conv_in.forward(zero_padding(self._ctx, x))

            for block in self.down_blocks:
                for resnet in block.resnets:
                    x = resnet.forward(x)
                if block.downsampler is not None:
                    x = self._unsplit_if_odd_band(x)
                    x = block.downsampler.forward(x)

            x = self.mid_block.forward(x)

            x = self.conv_norm_out.forward(zero_padding(self._ctx, x))

            if self._ctx.ccl_manager is not None and self._ctx.tp_axis is not None:
                x = self._ctx.ccl_manager.all_gather(x, dim=-1, mesh_axis=self._ctx.tp_axis, use_hyperparams=True)

            x = self.conv_out.forward(zero_padding(self._ctx, x))
            return _all_gather_hw(self._ctx, x)
        finally:
            _use_spatial(self._ctx, preset)

    def _unsplit_if_odd_band(self, x: ttnn.Tensor) -> ttnn.Tensor:
        ctx = self._ctx
        if (ctx.h_factor > 1 and x.shape[1] % 2) or (ctx.w_factor > 1 and x.shape[2] % 2):
            assert ctx.padding is None, "a padded image must keep an even band at every downsample"
            x = _all_gather_hw(ctx, x)
            _use_spatial(ctx, replace(ctx, h_mesh_axis=None, h_factor=1, w_mesh_axis=None, w_factor=1))
        return x
