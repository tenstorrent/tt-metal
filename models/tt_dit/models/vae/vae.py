# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import torch

import ttnn
from models.common.utility_functions import is_blackhole
from models.tt_dit.layers.conv2d import Conv2d
from models.tt_dit.layers.linear import ColParallelLinear, RowParallelLinear, _apply_activation_fn
from models.tt_dit.layers.module import Module, ModuleList, Parameter
from models.tt_dit.layers.normalization import DistributedGroupNorm, DistributedRMSNorm, GroupNorm, RMSNorm
from models.tt_dit.parallel.config import vae_all_gather
from models.tt_dit.parallel.manager import AG_LARGE_ROWS, CCLManager
from models.tt_dit.utils import tensor
from models.tt_dit.utils.conv3d import ALIGNMENT, aligned_channels, get_conv3d_config
from models.tt_dit.utils.substate import rename_substate
from models.tt_dit.utils.tensor import local_device_to_torch


@dataclass(frozen=True)
class VaeContext:
    """Runtime context for VAE blocks.

    Channel tensor-parallelism is configured via ``tp_axis`` (None disables).
    Spatial parallelism shards the activation on H and/or W:
      * ``h_factor > 1`` shards H across ``h_mesh_axis``.
      * ``w_factor > 1`` shards W across ``w_mesh_axis``.
    Both default to ``factor=1`` (disabled) so existing TP-only callers are unchanged.
    The H/W mesh axes must differ from ``tp_axis``.
    """

    device: ttnn.MeshDevice
    tp_axis: int | None
    ccl_manager: CCLManager | None
    h_mesh_axis: int | None = None
    h_factor: int = 1
    w_mesh_axis: int | None = None
    w_factor: int = 1
    use_conv3d: bool = False
    # VaeAttention always attends from each device's own tokens; this also
    # splits them over tp_axis where even.
    local_query_attention: bool = False
    group_norm_max_block_rows: int | None = None
    # Layout conversions of interleaved bfloat16 and float32 activations,
    # row-major upsamples and the convs' halo exchange use one program for every
    # image size (`runtime_shapes=True` of `ttnn.to_layout`, `ttnn.upsample` and
    # `ttnn.experimental.neighbor_pad_async`), at more host time per call.
    # Sharded and other activations keep a program per size.
    runtime_shapes: bool = False


@dataclass(frozen=True)
class VaeNormDescRms:
    eps: float


@dataclass(frozen=True)
class VaeNormDescGroup:
    eps: float
    num_groups: int


VaeNormDesc = VaeNormDescRms | VaeNormDescGroup


# ---------------------------------------------------------------------------
# Spatial-parallel helpers (no-op when h_factor == w_factor == 1)
# ---------------------------------------------------------------------------


def _all_gather_hw(ctx: VaeContext, x: ttnn.Tensor) -> ttnn.Tensor:
    """All-gather H then W to reconstruct full spatial: [N, H/h, W/w, C] → [N, H, W, C].

    Returns TILE_LAYOUT (the gather kernel requires it). No-op when both factors are 1.
    """
    if ctx.h_factor <= 1 and ctx.w_factor <= 1:
        return x
    assert ctx.ccl_manager is not None
    if x.layout != ttnn.TILE_LAYOUT:
        x = ttnn.to_layout(x, ttnn.TILE_LAYOUT, runtime_shapes=ctx.runtime_shapes)
    if ctx.h_factor > 1:
        x = ctx.ccl_manager.all_gather(x, dim=1, mesh_axis=ctx.h_mesh_axis, use_hyperparams=True)
    if ctx.w_factor > 1:
        x = ctx.ccl_manager.all_gather(x, dim=2, mesh_axis=ctx.w_mesh_axis, use_hyperparams=True)
    return x


@dataclass(frozen=True)
class ImagePadding:
    """The padding a decoder or encoder adds where an image does not split over
    its devices (see Flux2VaeDecoder.padding_masks), at one resolution. `mask`,
    [1, 1, H * W, 1] per device with the local (H, W), is one at the image's
    pixels and zero in the padding. `padded_to_real_ratio` is the padded image's
    pixel count over the real image's, the same at every resolution."""

    mask: ttnn.Tensor
    padded_to_real_ratio: float


def zero_padding(x: ttnn.Tensor, padding: ImagePadding | None) -> ttnn.Tensor:
    """Return `x`, flat [N, 1, H * W, C], with the padding rows set to zero.
    Every conv then reads zeros past the image's edge, as with no padding, and
    the group norms leave the zeros out of their statistics (see
    `_VaeSpatialGroupNorm.forward`). `where` serves every size and channel count
    with one program, and also clears padding that is not finite.

    The mid-block attention's zero keys still take a share of every softmax.
    Removing them from diffusers' decoder in float32 changes the image by about
    0.01 of a level RMS (87.6 dB PSNR) at 15% padding, against 32 dB for the
    group norms' share."""
    return x if padding is None else ttnn.where(padding.mask, x, 0.0)


def _norm_forward(norm: Module, x: ttnn.Tensor, padding: ImagePadding | None) -> ttnn.Tensor:
    """Run `norm` on `x`, whose padding rows are zero. Only the group norms over
    the split image keep spatial statistics, so only they take the padding."""
    if padding is not None and isinstance(norm, _VaeSpatialGroupNorm):
        return norm.forward(x, padded_to_real_ratio=padding.padded_to_real_ratio)
    assert padding is None or not isinstance(
        norm, (GroupNorm, DistributedGroupNorm)
    ), "a group norm over a padded image must leave the padding out"
    return norm.forward(x)


def warm_zero_padding(ctx: VaeContext) -> None:
    """Run `zero_padding` once, so that its program, which serves every size and
    channel count, is not built at the first size whose latents need padding."""
    if ctx.h_factor <= 1 and ctx.w_factor <= 1:
        return
    replicate = ttnn.ReplicateTensorToMesh(ctx.device)
    x = ttnn.from_torch(
        torch.zeros(1, 1, ttnn.TILE_SIZE, ttnn.TILE_SIZE),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=ctx.device,
        mesh_mapper=replicate,
    )
    mask = ttnn.from_torch(
        torch.ones(1, 1, ttnn.TILE_SIZE, 1),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=ctx.device,
        mesh_mapper=replicate,
    )
    ttnn.deallocate(zero_padding(x, ImagePadding(mask, 1.0)))
    ttnn.deallocate(mask)
    ttnn.deallocate(x)


def _all_gather_tokens(ctx: VaeContext, x: ttnn.Tensor) -> ttnn.Tensor:
    """All-gather a token sequence [N, 1, T, C] over the H and W axes into
    [N, 1, T * h * w, C], in mesh order rather than image order. It does
    nothing when both factors are 1."""
    if ctx.h_factor <= 1 and ctx.w_factor <= 1:
        return x
    assert ctx.ccl_manager is not None
    # T follows the image size, and CCLManager's hyperparameters, whose worker
    # count is compiled into the gather's kernels, change at T = 512, within
    # FLUX.2's size range on a BH Galaxy. A VAE with runtime_shapes uses the
    # large-row ones at every T; the others keep choosing by T.
    rows = AG_LARGE_ROWS if ctx.runtime_shapes else None
    gather = dict(dim=2, use_hyperparams=True, hyperparam_rows=rows)
    if ctx.h_factor > 1:
        x = ctx.ccl_manager.all_gather(x, mesh_axis=ctx.h_mesh_axis, **gather)
    if ctx.w_factor > 1:
        x = ctx.ccl_manager.all_gather(x, mesh_axis=ctx.w_mesh_axis, **gather)
    return x


def warm_token_gather(ctx: VaeContext, channels: int) -> None:
    """Gather a token count per chip that is not whole tiles once, as
    _all_gather_tokens does.

    ttnn gathers such rows through all_broadcast and a row-shift concat, whose
    programs take the row count at run time, but a model warmed at a size whose
    token rows are whole tiles never runs them, so their kernels would compile
    at the first size that is not. Calling this during warm-up compiles them
    there. The gathers over the H and W axes are separate programs, so the count
    is odd. Multiplied by a power-of-two H factor up to 16, the count is still
    not whole tiles, so both gathers follow that path."""
    if ctx.h_factor <= 1 and ctx.w_factor <= 1:
        return
    x = ttnn.from_torch(
        torch.zeros(1, 1, ttnn.TILE_SIZE + 1, channels),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=ctx.device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(ctx.device),
    )
    ttnn.deallocate(_all_gather_tokens(ctx, x))
    ttnn.deallocate(x)


def _get_neighbor_pad_num_links(ccl_manager: CCLManager, input_tensor: ttnn.Tensor, dim: int) -> int:
    """Cap links at the product of dimensions above ``dim`` (kernel constraint)."""
    upper_dims = 1
    for i in range(dim):
        upper_dims *= input_tensor.shape[i]
    return min(upper_dims, ccl_manager.num_links)


class VaeRmsNorm(Module):
    def __init__(self, num_channels: int, *, eps: float, ctx: VaeContext, activation_fn: str | None = None) -> None:
        super().__init__()

        # Neither RMSNorm path here fuses an activation, so it always runs as a separate op.
        self.activation_fn = activation_fn

        tp_axis_size = ctx.device.shape[ctx.tp_axis] if ctx.tp_axis is not None else 1

        # https://github.com/tenstorrent/tt-metal/issues/31216
        self._use_rms_workaround = num_channels % (tp_axis_size * 32) != 0

        if self._use_rms_workaround:
            self.gamma = Parameter(total_shape=[num_channels], mesh_axes=[ctx.tp_axis], device=ctx.device)
        else:
            self.inner = (
                DistributedRMSNorm(
                    num_channels,
                    norm_eps=eps,
                    bias=False,
                    mesh_axis=ctx.tp_axis,
                    mesh_device=ctx.device,
                    ccl_manager=ctx.ccl_manager,
                )
                if tp_axis_size != 1
                else RMSNorm(
                    num_channels,
                    norm_eps=eps,
                    bias=False,
                    mesh_device=ctx.device,
                )
            )

        self._eps = eps
        self._tp_axis = ctx.tp_axis
        self._ccl_manager = ctx.ccl_manager
        self._device = ctx.device
        self._tp_axis_size = tp_axis_size

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        if "gamma" in state:
            if self._use_rms_workaround:
                state["gamma"] = state["gamma"].reshape([-1])
            else:
                state["inner.weight"] = state.pop("gamma").reshape([-1])

    def forward(self, x: ttnn.Tensor) -> ttnn.Tensor:
        if not self._use_rms_workaround:
            # Both norms take the 4D tensor as is. Flattening it would be a costly tiled reshape
            # whenever w is not a multiple of the tile size.
            return _apply_activation_fn(self.inner.forward(x), self.activation_fn)

        norm = ttnn.mean(ttnn.pow(x, 2), dim=-1, keepdim=True)

        if self._tp_axis_size != 1:
            assert self._ccl_manager is not None

            n = self._tp_axis_size
            tensor_rank = len(x.shape)
            # repeat the tensor since we do not have an all-reduce op yet
            norm = ttnn.repeat(norm, [1] * (tensor_rank - 1) + [n])
            norm = self._ccl_manager.reduce_scatter(norm, dim=3, mesh_axis=self._tp_axis)
            norm = norm * (1 / n)

        norm = ttnn.rsqrt(norm + self._eps)
        return _apply_activation_fn(x * (norm * self.gamma.data), self.activation_fn)


class _VaeConv2dConv3d(Module):
    """Conv2d implemented via conv3d with T=1. SP-aware (receives pre-padded input from VaeConv2d), with
    channel TP as in ``Conv2d``: ``out_mesh_axis`` shards the output channels and gathers a channel-sharded
    input; ``in_mesh_axis`` shards the input channels and reduce-scatters the partial sums on the output
    channels. Each device stores its weight in the prepared conv3d format ([k*k*C_in, C_out] of its shard).
    Output channels that are not whole tiles are computed as whole tiles, with zero weights and bias, and
    dropped by a view, so that no layer copies the output to remove them.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int,
        stride: int,
        padding: tuple[int, int, int, int],
        in_mesh_axis: int | None = None,
        out_mesh_axis: int | None = None,
        ctx: VaeContext,
    ) -> None:
        super().__init__()

        assert in_mesh_axis is None or out_mesh_axis is None
        in_mesh_axis_size = ctx.device.shape[in_mesh_axis] if in_mesh_axis is not None else 1
        out_mesh_axis_size = ctx.device.shape[out_mesh_axis] if out_mesh_axis is not None else 1
        assert (
            in_mesh_axis_size == 1 or in_channels % (in_mesh_axis_size * ALIGNMENT) == 0
        ), f"{in_channels} input channels do not split into tile-aligned shards over {in_mesh_axis_size} devices"
        assert (
            out_mesh_axis_size == 1 or out_channels % (out_mesh_axis_size * ALIGNMENT) == 0
        ), f"{out_channels} output channels do not split into tile-aligned shards over {out_mesh_axis_size} devices"

        self._in_channels = in_channels
        self._aligned_in_channels = aligned_channels(in_channels)
        self._local_in_channels = self._aligned_in_channels // in_mesh_axis_size
        self.out_channels = out_channels
        self._local_out_channels = out_channels // out_mesh_axis_size
        self._conv_out_channels = aligned_channels(self._local_out_channels)
        self._in_mesh_axis = in_mesh_axis
        self._in_mesh_axis_size = in_mesh_axis_size
        self._out_mesh_axis = out_mesh_axis
        self._out_mesh_axis_size = out_mesh_axis_size
        self._kernel_3d = (1, kernel_size, kernel_size)
        self._stride_3d = (1, stride, stride)
        self._ctx = ctx

        # conv3d pads symmetrically, so asymmetric padding is applied to the input instead.
        top, bottom, left, right = padding
        if top == bottom and left == right:
            self._input_padding = None
            self._padding_3d = (0, top, left)
        else:
            self._input_padding = [(0, 0), (top, bottom), (left, right), (0, 0)]
            self._padding_3d = (0, 0, 0)

        # The blocking is looked up without the image size (H = W = 0), so the conv3d program is the same at
        # every size. It is keyed on the logical output channels.
        self.conv_config = get_conv3d_config(
            self._local_in_channels,
            self._local_out_channels,
            self._kernel_3d,
            ttnn.bfloat16,
            grid_size=ctx.device.compute_with_storage_grid_size(),
            h_factor=ctx.h_factor,
            w_factor=ctx.w_factor,
            T=1,
            H=0,
            W=0,
        )

        d = kernel_size * kernel_size * self._local_in_channels
        self.weight = Parameter(
            total_shape=[in_mesh_axis_size * d, self._conv_out_channels * out_mesh_axis_size],
            mesh_axes=[in_mesh_axis, out_mesh_axis],
            device=ctx.device,
            pad_value=0,
        )
        # Under input-channel TP every device adds its bias to a partial sum, so only the first holds it.
        self.bias = Parameter(
            total_shape=[in_mesh_axis_size, self._conv_out_channels * out_mesh_axis_size],
            mesh_axes=[in_mesh_axis, out_mesh_axis],
            device=ctx.device,
            pad_value=0,
        )

        self.compute_kernel_config = ttnn.init_device_compute_kernel_config(
            ctx.device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4 if is_blackhole() else ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        extra_out = self._conv_out_channels - self._local_out_channels
        if "weight" in state:
            w = state["weight"]
            if w.dim() == 2:
                w = w.reshape(w.shape[0], w.shape[1], 1, 1)
            w = torch.nn.functional.pad(w, (0, 0, 0, 0, 0, self._aligned_in_channels - w.shape[1], 0, extra_out))
            state["weight"] = torch.cat(
                [
                    local_device_to_torch(
                        ttnn.experimental.prepare_conv3d_weights(
                            weight_tensor=ttnn.from_torch(shard.unsqueeze(2), dtype=ttnn.bfloat16),
                            C_in_block=self.conv_config.C_in_block,
                            device=self._ctx.device,
                        )
                    )
                    for shard in w.chunk(self._in_mesh_axis_size, dim=1)
                ]
            )
        if "bias" in state:
            bias = torch.nn.functional.pad(state["bias"].reshape(1, -1), (0, extra_out))
            state["bias"] = torch.cat([bias, bias.new_zeros(self._in_mesh_axis_size - 1, bias.shape[1])])

    def forward(self, x: ttnn.Tensor, *, flat_output: bool = False) -> ttnn.Tensor:
        """``x`` is [N, H, W, C]. The output is [N, H_out, W_out, C_out], or [N, 1, H_out * W_out, C_out] with
        ``flat_output``, tiled. Every reshape is of a row-major tensor, where it is a view: a tiled reshape
        moves data whenever W is not whole tiles, at a program per size."""
        runtime_shapes = self._ctx.runtime_shapes
        n, h, w, c = x.shape
        if self._out_mesh_axis_size != 1 and c == self._in_channels // self._out_mesh_axis_size:
            # Gathered flat; see Conv2d.forward.
            if x.layout != ttnn.ROW_MAJOR_LAYOUT:
                x = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT, runtime_shapes=runtime_shapes)
            x = ttnn.reshape(x, (n, 1, h * w, c))
            x = vae_all_gather(self._ctx.ccl_manager, x, cluster_axis=self._out_mesh_axis, reshape=False)
            x = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT, runtime_shapes=runtime_shapes)
            x = ttnn.reshape(x, (n, h, w, -1))

        if x.layout != ttnn.ROW_MAJOR_LAYOUT:
            x = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT, runtime_shapes=runtime_shapes)

        if self._input_padding is not None:
            x = ttnn.pad(x, self._input_padding, value=0.0)

        if x.shape[-1] != self._local_in_channels:
            x = tensor.pad_single(x, dim=-1, back=self._local_in_channels - x.shape[-1])

        n, h, w, c = x.shape
        x = ttnn.reshape(x, (n, 1, h, w, c))

        x = ttnn.experimental.conv3d(
            input_tensor=x,
            weight_tensor=self.weight.data,
            bias_tensor=self.bias.data,
            device=self._ctx.device,
            config=self.conv_config,
            output_channels=self._conv_out_channels,
            kernel_size=self._kernel_3d,
            stride=self._stride_3d,
            padding=self._padding_3d,
            padding_mode="zeros",
            dtype=ttnn.bfloat16,
            compute_kernel_config=self.compute_kernel_config,
        )

        _, _, h_out, w_out, c_out = x.shape
        shape = (n, 1, h_out * w_out, c_out) if flat_output else (n, h_out, w_out, c_out)
        x = ttnn.to_layout(ttnn.reshape(x, shape), ttnn.TILE_LAYOUT, runtime_shapes=runtime_shapes)
        if self._local_out_channels != c_out:
            # The logical channels over the same tiles.
            x = ttnn.reshape(x, (*shape[:-1], self._local_out_channels), x.padded_shape)

        if self._in_mesh_axis is not None:
            x = self._ctx.ccl_manager.reduce_scatter(
                x, dim=-1, mesh_axis=self._in_mesh_axis, use_persistent_buffer=False
            )

        return x


class VaeConv2d(Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int,
        stride: int = 1,
        padding: int | Sequence[int] = 0,
        tensor_parallel: bool = True,
        ctx: VaeContext,
    ) -> None:
        super().__init__()

        # Shard bigger dimension to minimize communication. If both are equal, shard rows to
        # minimize memory requirements.
        out_is_greater = out_channels > in_channels

        top, bottom, left, right = (padding,) * 4 if isinstance(padding, int) else padding
        self._kernel_size, self._stride, self._padding = kernel_size, stride, (top, bottom, left, right)

        # SP halo: on a sharded axis the conv's own padding becomes 0 and a neighbor_pad halo
        # exchange supplies the missing rows/cols from adjacent devices, and zeros at the edges of
        # the image. Channel TP (in_mesh_axis / out_mesh_axis) is orthogonal — runs on a different
        # mesh axis.
        self._h_sharded = ctx.h_factor > 1 and (top > 0 or bottom > 0)
        self._w_sharded = ctx.w_factor > 1 and (left > 0 or right > 0)
        self._needs_neighbor_pad = self._h_sharded or self._w_sharded

        if self._h_sharded:
            self._h_halo = (top, bottom)
            top = bottom = 0
        if self._w_sharded:
            self._w_halo = (left, right)
            left = right = 0

        in_mesh_axis = ctx.tp_axis if tensor_parallel and not out_is_greater else None
        out_mesh_axis = ctx.tp_axis if tensor_parallel and out_is_greater else None
        self._use_conv3d = ctx.use_conv3d

        if self._use_conv3d:
            self.inner = _VaeConv2dConv3d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=(top, bottom, left, right),
                in_mesh_axis=in_mesh_axis,
                out_mesh_axis=out_mesh_axis,
                ctx=ctx,
            )
        else:
            self.inner = Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=(top, bottom, left, right),
                mesh_device=ctx.device,
                in_mesh_axis=in_mesh_axis,
                out_mesh_axis=out_mesh_axis,
                ccl_manager=ctx.ccl_manager,
            )
        self._ctx = ctx

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        rename_substate(state, "", "inner")

    def output_hw(self, hw: tuple[int, int]) -> tuple[int, int]:
        """Return the local height and width of the output for an input of local
        size `hw`."""
        top, bottom, left, right = self._padding
        k, s = self._kernel_size, self._stride
        return (hw[0] + top + bottom - k) // s + 1, (hw[1] + left + right - k) // s + 1

    def forward(self, x: ttnn.Tensor, hw: tuple[int, int] | None = None) -> ttnn.Tensor:
        """Without `hw`, `x` and the output are [N, H, W, C]. With `hw`, the
        local (H, W), `x` is [N, 1, H * W, C] or [N, H, W, C] and the output is
        [N, 1, H_out * W_out, C]. The images are made 4D only in row major,
        where that is a view, while a tiled reshape moves data whenever W is not
        whole tiles."""
        if hw is not None:
            if x.layout != ttnn.ROW_MAJOR_LAYOUT:
                x = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT, runtime_shapes=self._ctx.runtime_shapes)
            x = ttnn.reshape(x, (x.shape[0], hw[0], hw[1], x.shape[-1]))

        if self._needs_neighbor_pad:
            ccl = self._ctx.ccl_manager
            assert ccl is not None
            # neighbor_pad_async requires ROW_MAJOR; conv handles either layout.
            if x.layout != ttnn.ROW_MAJOR_LAYOUT:
                x = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT, runtime_shapes=self._ctx.runtime_shapes)
            # Unsqueeze to matches the neighbor_pad kernel's expected rank for HW exchange. dims
            # shift up by 1.
            x = ttnn.unsqueeze(x, 0)  # [1, N, H_local, W_local, C]
            dims, pad_left, pad_right, axes, sems, links = [], [], [], [], [], []
            if self._h_sharded:
                dims.append(2)
                pad_left.append(self._h_halo[0])
                pad_right.append(self._h_halo[1])
                axes.append(self._ctx.h_mesh_axis)
                sems.append(ccl.get_np_ping_pong_semaphore(self._ctx.h_mesh_axis))
                links.append(_get_neighbor_pad_num_links(ccl, x, 2))
            if self._w_sharded:
                dims.append(3)
                pad_left.append(self._w_halo[0])
                pad_right.append(self._w_halo[1])
                axes.append(self._ctx.w_mesh_axis)
                sems.append(ccl.get_np_ping_pong_semaphore(self._ctx.w_mesh_axis))
                links.append(_get_neighbor_pad_num_links(ccl, x, 3))
            x = ccl.neighbor_pad(
                x,
                dims=dims,
                pad_left=pad_left,
                pad_right=pad_right,
                padding_mode="zeros",
                axes=axes,
                neighbor_sems=sems,
                num_links=links,
                runtime_shapes=self._ctx.runtime_shapes,
            )
            x = ttnn.squeeze(x, 0)  # back to [N, H_local+pad, W_local+pad, C]

        if self._use_conv3d:
            return self.inner.forward(x, flat_output=hw is not None)
        return self.inner.forward(x, use_persistent_buffer=False, flat_output=hw is not None)


def flat_to_row_major(x: ttnn.Tensor, hw: tuple[int, int], *, runtime_shapes: bool = False) -> ttnn.Tensor:
    """Convert a flat tiled [N, 1, H * W, C] tensor to row major [N, H, W, C],
    where `hw` is (H, W). The untilize is of the flat tensor and the reshape a
    view, so neither depends on whether W is whole tiles. With `runtime_shapes`,
    the untilize serves every size with one program."""
    x = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT, runtime_shapes=runtime_shapes)
    return ttnn.reshape(x, (x.shape[0], hw[0], hw[1], x.shape[-1]))


class VaeUpsampler(Module):
    # SP-safe by composition: nearest-neighbor upsample is per-device (each pixel → 2x2 block),
    # so a sharded [N, H/h, W/w, C] input becomes a sharded [N, 2H/h, 2W/w, C] output with
    # the same shard layout. The downstream VaeConv2d already handles SP neighbor-padding.
    def __init__(self, *, in_channels: int, out_channels: int, ctx: VaeContext) -> None:
        super().__init__()
        self.conv = VaeConv2d(in_channels, out_channels, kernel_size=3, padding=1, ctx=ctx)
        self._runtime_shapes = ctx.runtime_shapes

    def forward(
        self, x: ttnn.Tensor, hw: tuple[int, int] | None = None, padding: ImagePadding | None = None
    ) -> ttnn.Tensor:
        """With `hw` (see VaeConv2d.forward), `x` is flat, and the upsampled
        image stays in row major for the conv, which wants row major anyway.
        `padding` is the input's."""
        x = zero_padding(x, padding)
        if hw is None:
            x = tensor.upsample(x, scale_factor=2, runtime_shapes=self._runtime_shapes)
            return self.conv.forward(x)
        if x.layout != ttnn.ROW_MAJOR_LAYOUT:
            x = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT, runtime_shapes=self._runtime_shapes)
        x = ttnn.reshape(x, (x.shape[0], hw[0], hw[1], x.shape[-1]))
        x = ttnn.upsample(x, scale_factor=2, runtime_shapes=self._runtime_shapes)
        return self.conv.forward(x, (2 * hw[0], 2 * hw[1]))


class VaeResnetBlock(Module):
    def __init__(self, *, in_channels: int, out_channels: int, norm: VaeNormDesc, ctx: VaeContext) -> None:
        super().__init__()

        self.norm1 = _norm(norm, num_channels=in_channels, ctx=ctx, activation_fn="silu")
        self.conv1 = VaeConv2d(in_channels, out_channels, kernel_size=3, padding=1, ctx=ctx)
        self.norm2 = _norm(norm, num_channels=out_channels, ctx=ctx, activation_fn="silu")
        self.conv2 = VaeConv2d(out_channels, out_channels, kernel_size=3, padding=1, ctx=ctx)

        self.conv_shortcut = (
            RowParallelLinear(
                in_channels,
                out_channels,
                mesh_axis=ctx.tp_axis,
                mesh_device=ctx.device,
                ccl_manager=ctx.ccl_manager,
            )
            if in_channels != out_channels
            else None
        )

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        if "conv_shortcut.weight" in state:
            state["conv_shortcut.weight"] = state["conv_shortcut.weight"].squeeze(2, 3)

    def forward(
        self, x: ttnn.Tensor, hw: tuple[int, int] | None = None, padding: ImagePadding | None = None
    ) -> ttnn.Tensor:
        """With `hw`, the local (H, W), `x` and the output are flat, [N, 1, H *
        W, C] (see VaeConv2d.forward); without it, [N, H, W, C]. With `padding`
        (see `zero_padding`), the padding rows are zero in what each norm and
        conv reads; they are not in the output."""
        h = zero_padding(x, padding)

        h = _norm_forward(self.norm1, h, padding)
        h = self.conv1.forward(zero_padding(h, padding), hw)

        h = _norm_forward(self.norm2, zero_padding(h, padding), padding)
        h = self.conv2.forward(zero_padding(h, padding), hw)

        if self.conv_shortcut is not None:
            x = self.conv_shortcut.forward(x, use_persistent_buffer=False)

        return x + h


class VaeAttention(Module):
    # SDPA chunk sizes keyed by (is_blackhole, num_channels).
    # Resolution priority: map > constructor args > default.
    sdpa_chunk_size_map: Mapping[tuple[bool, int], tuple[int, int]] = MappingProxyType(
        {
            (False, 640): (64, 64),
            (True, 640): (64, 64),
            (False, 1024): (64, 64),
            (True, 1024): (64, 64),
        }
    )
    default_sdpa_chunk_size: tuple[int, int] = (128, 128)

    def __init__(
        self,
        *,
        num_channels: int,
        norm: VaeNormDesc,
        ctx: VaeContext,
        q_chunk_size: int | None = None,
        k_chunk_size: int | None = None,
    ) -> None:
        super().__init__()

        if ctx.tp_axis is not None:
            assert ctx.ccl_manager is not None

        # The token count follows the image size, so with runtime_shapes the
        # projections take one matmul config for every row count where
        # _ROW_INDEPENDENT_CONFIGS has their shape.
        linear_args = dict(
            mesh_axis=ctx.tp_axis,
            mesh_device=ctx.device,
            ccl_manager=ctx.ccl_manager,
            row_independent_matmul_config=ctx.runtime_shapes,
        )

        # The norm runs on the local spatial shard before the H+W all-gather, so
        # a group norm takes the fused distributed path like the other VAE
        # norms.
        self.norm = _norm(norm, num_channels=num_channels, ctx=ctx)
        # Fused QKV: one ColParallelLinear with chunks=3 replaces three RowParallelLinear+RS+AG
        # round-trips. Each output is fractured on out_dim (channels) and gets AG'd before SDPA.
        self.to_qkv = ColParallelLinear(num_channels, 3 * num_channels, chunks=3, **linear_args)
        self.to_out = ColParallelLinear(num_channels, num_channels, **linear_args)

        tp_factor = ctx.device.shape[ctx.tp_axis] if ctx.tp_axis is not None else 1
        self._tp_factor = tp_factor
        resolved_q_chunk, resolved_k_chunk = self.sdpa_chunk_size_map.get(
            (is_blackhole(), num_channels),
            (
                q_chunk_size if q_chunk_size is not None else self.default_sdpa_chunk_size[0],
                k_chunk_size if k_chunk_size is not None else self.default_sdpa_chunk_size[1],
            ),
        )

        grid_size = ctx.device.compute_with_storage_grid_size()
        self._sdpa_program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=grid_size,
            q_chunk_size=resolved_q_chunk,
            k_chunk_size=resolved_k_chunk,
        )
        self._sdpa_compute_kernel_config = ttnn.init_device_compute_kernel_config(
            ctx.device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
        )
        self._mm_compute_kernel_config = ttnn.init_device_compute_kernel_config(
            ctx.device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=True,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )

        self._tp_axis = ctx.tp_axis
        self._ccl_manager = ctx.ccl_manager
        self._ctx = ctx
        self._num_channels = num_channels

    def warm_sdpa(self, max_tokens: int) -> None:
        """Run the attention's SDPA once at each of its programs that up to
        ``max_tokens`` tokens per chip reach.

        With runtime_seq_len the SDPA serves every token count from one program,
        except that its Q circular buffer is doubled once a core gets more than
        one Q chunk, which takes a second program. A model warmed at a size on
        one side of that would build the other at the first size on the far
        side; this builds each side the token counts reach, with one K chunk. It
        builds only those, as the doubled buffer may not fit beside whatever
        else holds L1.
        """
        grid = self._sdpa_program_config.compute_with_storage_grid_size
        q_chunk = self._sdpa_program_config.q_chunk_size
        k_chunk = self._sdpa_program_config.k_chunk_size
        one_chunk_per_core = grid.x * grid.y * q_chunk
        for q_rows in (q_chunk, one_chunk_per_core + 1) if max_tokens > one_chunk_per_core else (q_chunk,):

            def upload(rows: int) -> ttnn.Tensor:
                return ttnn.from_torch(
                    torch.zeros(1, 1, rows, self._num_channels),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=self._ctx.device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(self._ctx.device),
                )

            q, k, v = upload(q_rows), upload(k_chunk), upload(k_chunk)
            out = ttnn.transformer.scaled_dot_product_attention(
                q,
                k,
                v,
                is_causal=False,
                program_config=self._sdpa_program_config,
                compute_kernel_config=self._sdpa_compute_kernel_config,
                runtime_seq_len=True,
            )
            for t in (out, q, k, v):
                ttnn.deallocate(t)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        rename_substate(state, "to_out.0", "to_out")
        rename_substate(state, "group_norm", "norm")

        # Merge per-tensor to_q/to_k/to_v into a fused to_qkv with per-device Q|K|V interleaving,
        # so that splitting the output dim on tp_axis gives each device a contiguous Q chunk,
        # K chunk, V chunk that ColParallelLinear.chunks=3 can return as three tensors.
        q_w = state.pop("to_q.weight", None)
        k_w = state.pop("to_k.weight", None)
        v_w = state.pop("to_v.weight", None)
        if q_w is not None and k_w is not None and v_w is not None:
            state["to_qkv.weight"] = self._merge_qkv(q_w, k_w, v_w)

        q_b = state.pop("to_q.bias", None)
        k_b = state.pop("to_k.bias", None)
        v_b = state.pop("to_v.bias", None)
        if q_b is not None and k_b is not None and v_b is not None:
            state["to_qkv.bias"] = self._merge_qkv(q_b, k_b, v_b)

    def _merge_qkv(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Merge three [out, in] (or [out]) tensors into [3*out, in] (or [3*out]) with
        per-device Q|K|V interleaving on the output dim."""
        is_1d = q.dim() == 1
        if is_1d:
            q = q.unsqueeze(-1)
            k = k.unsqueeze(-1)
            v = v.unsqueeze(-1)
        out, inn = q.shape
        n_dev = self._tp_factor
        assert out % n_dev == 0, f"out_features {out} must be divisible by tp_factor {n_dev}"
        head_dim = out // n_dev

        # [out, in] → [n_dev, head_dim, in]
        q = q.reshape(n_dev, head_dim, inn)
        k = k.reshape(n_dev, head_dim, inn)
        v = v.reshape(n_dev, head_dim, inn)

        # Stack Q|K|V per device: [n_dev, 3, head_dim, in] → [3*out, in]
        qkv = torch.stack([q, k, v], dim=1).reshape(n_dev * 3 * head_dim, inn)

        return qkv.squeeze(-1) if is_1d else qkv

    def forward(self, x: ttnn.Tensor, padding: ImagePadding | None = None) -> ttnn.Tensor:
        """With `padding` (see `zero_padding`), the padding tokens are zero in
        the norm's input and as keys and values. As keys they still take part in
        the softmax with a score of zero."""
        identity = x  # [N, H/h, W/w, C/tp] when SP+TP active

        x = _norm_forward(self.norm, zero_padding(x, padding), padding)

        n, h, w, _ = x.shape  # the local spatial extent when SP is active

        # convert to 1d sequence and insert head dimension; there is only one head
        x = x.reshape([n, 1, h * w, -1])

        # ColParallelLinear expects replicated input on K. AG manually here (rather than
        # passing parallel_config and letting the linear gather) because on Ring topology
        # that would route through all_gather_minimal_matmul_async, whose K_block_size
        # constraint VAE mid-block shapes (e.g. K=512 / tp=8 → 2 tiles) don't satisfy.
        if self._ccl_manager is not None:
            x = self._ccl_manager.all_gather(x, dim=-1, mesh_axis=self._tp_axis, use_hyperparams=True)

        # Fused QKV matmul (1 kernel) returns three TP-fractured outputs.
        q, k, v = self.to_qkv.forward(x, compute_kernel_config=self._mm_compute_kernel_config)

        # AG each to full channels per device (single-head SDPA needs full head_dim = C).
        if self._ccl_manager is not None:
            q = self._ccl_manager.all_gather(q, dim=-1, mesh_axis=self._tp_axis, use_hyperparams=True)
            k = self._ccl_manager.all_gather(k, dim=-1, mesh_axis=self._tp_axis, use_hyperparams=True)
            v = self._ccl_manager.all_gather(v, dim=-1, mesh_axis=self._tp_axis, use_hyperparams=True)

        del x

        # Each device attends from its own tokens to all of them, so only K and
        # V are gathered, as token rows. The attention does not depend on the
        # order of the keys, and gathering rows keeps the gather's program
        # independent of the image size.
        k = _all_gather_tokens(self._ctx, zero_padding(k, padding))
        v = _all_gather_tokens(self._ctx, zero_padding(v, padding))

        # With local_query_attention, the tensor-parallel devices, which hold
        # the same tokens, also split the queries between them and gather the
        # result.
        program_config = self._sdpa_program_config
        tp_split = self._ctx.local_query_attention and self._tp_factor > 1 and (h * w) % (32 * self._tp_factor) == 0
        if tp_split:
            q = ttnn.to_layout(q, ttnn.ROW_MAJOR_LAYOUT)
            q = ttnn.mesh_partition(q, dim=2, cluster_axis=self._tp_axis, memory_config=q.memory_config())
            q = ttnn.to_layout(q, ttnn.TILE_LAYOUT)
            rows = q.shape[2]
            if rows % program_config.q_chunk_size:
                program_config = ttnn.SDPAProgramConfig(
                    compute_with_storage_grid_size=program_config.compute_with_storage_grid_size,
                    q_chunk_size=max(d for d in range(32, program_config.q_chunk_size + 1, 32) if rows % d == 0),
                    k_chunk_size=program_config.k_chunk_size,
                    exp_approx_mode=program_config.exp_approx_mode,
                )

        # The token counts change with the image size; with runtime_seq_len a
        # new size builds its program from the compiled kernels.
        x = ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=False,
            program_config=program_config,
            compute_kernel_config=self._sdpa_compute_kernel_config,
            runtime_seq_len=True,
        )

        if tp_split:
            x = self._ccl_manager.all_gather(x, dim=2, mesh_axis=self._tp_axis, use_hyperparams=True)

        x = self.to_out.forward(x, compute_kernel_config=self._mm_compute_kernel_config)

        # convert back to 2d
        x = x.reshape([n, h, w, -1])

        return x + identity


class VaeMidBlock(Module):
    def __init__(
        self,
        *,
        num_channels: int,
        num_layers: int = 1,
        norm: VaeNormDesc,
        ctx: VaeContext,
        sdpa_q_chunk_size: int | None = None,
        sdpa_k_chunk_size: int | None = None,
    ) -> None:
        super().__init__()

        self.resnets = ModuleList(
            VaeResnetBlock(in_channels=num_channels, out_channels=num_channels, norm=norm, ctx=ctx)
            for _ in range(num_layers + 1)
        )
        self.attentions = ModuleList(
            VaeAttention(
                num_channels=num_channels,
                norm=norm,
                ctx=ctx,
                q_chunk_size=sdpa_q_chunk_size,
                k_chunk_size=sdpa_k_chunk_size,
            )
            for _ in range(num_layers)
        )

        self._num_layers = num_layers

    def forward(
        self, x: ttnn.Tensor, hw: tuple[int, int] | None = None, padding: ImagePadding | None = None
    ) -> ttnn.Tensor:
        """`hw` and `padding` are as in VaeResnetBlock.forward; the attention
        works on H * W tokens either way."""
        for i in range(self._num_layers + 1):
            x = self.resnets[i].forward(x, hw, padding)
            if i < self._num_layers:
                x = self.attentions[i].forward(x, padding)

        return x


class VaeUpBlock(Module):
    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        upsampler_out_channels: int | None = None,
        num_layers: int,
        upsample: bool,
        norm: VaeNormDesc,
        ctx: VaeContext,
    ) -> None:
        super().__init__()

        self.resnets = ModuleList(
            VaeResnetBlock(
                in_channels=in_channels if i == 0 else out_channels,
                out_channels=out_channels,
                norm=norm,
                ctx=ctx,
            )
            for i in range(num_layers)
        )

        self.upsampler = (
            VaeUpsampler(in_channels=out_channels, out_channels=upsampler_out_channels or out_channels, ctx=ctx)
            if upsample
            else None
        )

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        rename_substate(state, "upsamplers.0", "upsampler")

    def output_hw(self, hw: tuple[int, int]) -> tuple[int, int]:
        """Return the local height and width of the output for an input of local
        size `hw`."""
        return (2 * hw[0], 2 * hw[1]) if self.upsampler is not None else hw

    def forward(
        self, x: ttnn.Tensor, hw: tuple[int, int] | None = None, padding: ImagePadding | None = None
    ) -> ttnn.Tensor:
        """`hw` and `padding` are as in VaeResnetBlock.forward."""
        for block in self.resnets:
            x = block.forward(x, hw, padding)

        if self.upsampler is not None:
            x = self.upsampler.forward(x, hw, padding)

        return x


class VaeDownsampler(Module):
    def __init__(self, *, num_channels: int, ctx: VaeContext) -> None:
        super().__init__()
        self.conv = VaeConv2d(num_channels, num_channels, kernel_size=3, stride=2, padding=(0, 1, 0, 1), ctx=ctx)

    def forward(
        self, x: ttnn.Tensor, hw: tuple[int, int] | None = None, padding: ImagePadding | None = None
    ) -> ttnn.Tensor:
        """`hw` is as in VaeConv2d.forward, and `padding` is the input's. The
        conv's bottom and right padding past the image's edge reads the zeroed
        padding rows."""
        return self.conv.forward(zero_padding(x, padding), hw)


class VaeDownBlock(Module):
    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        num_layers: int,
        downsample: bool,
        norm: VaeNormDesc,
        ctx: VaeContext,
    ) -> None:
        super().__init__()

        self.resnets = ModuleList(
            VaeResnetBlock(
                in_channels=in_channels if i == 0 else out_channels,
                out_channels=out_channels,
                norm=norm,
                ctx=ctx,
            )
            for i in range(num_layers)
        )

        self.downsampler = VaeDownsampler(num_channels=out_channels, ctx=ctx) if downsample else None

    def output_hw(self, hw: tuple[int, int]) -> tuple[int, int]:
        """Return the local height and width of the output for an input of local
        size `hw`."""
        return self.downsampler.conv.output_hw(hw) if self.downsampler is not None else hw

    def forward(
        self, x: ttnn.Tensor, hw: tuple[int, int] | None = None, padding: ImagePadding | None = None
    ) -> ttnn.Tensor:
        """`hw` and `padding` are as in VaeResnetBlock.forward."""
        for block in self.resnets:
            x = block.forward(x, hw, padding)

        if self.downsampler is not None:
            x = self.downsampler.forward(x, hw, padding)

        return x


class _VaeSpatialGroupNorm(Module):
    """GroupNorm for spatially sharded VAE activations.

    ``DistributedGroupNorm`` exchanges Welford stats over the sharded spatial
    mesh axes (H and W if both are sharded), so activations stay sharded
    throughout.

    Channel TP is preserved via ``mesh_axis=ctx.tp_axis``. HiFi4 matches Wan/Mochi norms.
    """

    def __init__(
        self,
        num_groups: int,
        num_channels: int,
        *,
        eps: float,
        ctx: VaeContext,
        activation_fn: str | None = None,
    ) -> None:
        super().__init__()
        self._runtime_shapes = ctx.runtime_shapes
        h_sp = ctx.h_factor > 1
        w_sp = ctx.w_factor > 1
        cluster_axis = ctx.h_mesh_axis if h_sp else ctx.w_mesh_axis
        self.inner = DistributedGroupNorm(
            num_groups=num_groups,
            num_channels=num_channels,
            eps=eps,
            mesh_axis=ctx.tp_axis,
            mesh_device=ctx.device,
            cluster_axis=cluster_axis,
            second_cluster_axis=ctx.w_mesh_axis if h_sp and w_sp else None,
            ccl_manager=ctx.ccl_manager,
            activation_fn=activation_fn,
        )
        self._compute_kernel_config = ttnn.init_device_compute_kernel_config(
            ctx.device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        rename_substate(state, "", "inner")

    def forward(self, x: ttnn.Tensor, *, padded_to_real_ratio: float = 1.0) -> ttnn.Tensor:
        """`padded_to_real_ratio` (see ImagePadding) is for an image extended
        with zeros to split over the devices; the statistics then leave the
        zeros out."""
        if x.layout != ttnn.TILE_LAYOUT:
            x = ttnn.to_layout(x, ttnn.TILE_LAYOUT, runtime_shapes=self._runtime_shapes)

        return self.inner.forward(
            x, compute_kernel_config=self._compute_kernel_config, padded_to_real_ratio=padded_to_real_ratio
        )


def _norm(
    norm: VaeNormDesc,
    num_channels: int,
    *,
    ctx: VaeContext,
    activation_fn: str | None = None,
) -> GroupNorm | _VaeSpatialGroupNorm | VaeRmsNorm:
    """Build the norm module.

    ``activation_fn`` is applied after the norm; the module folds it into the fused GN op
    when that path is used and runs it separately otherwise. Callers just call ``forward``.
    """
    if isinstance(norm, VaeNormDescGroup):
        # With SP active, the norm is a fused DistributedGroupNorm, which
        # exchanges its stats over the sharded spatial axes.
        if ctx.h_factor > 1 or ctx.w_factor > 1:
            return _VaeSpatialGroupNorm(
                num_groups=norm.num_groups,
                num_channels=num_channels,
                eps=norm.eps,
                ctx=ctx,
                activation_fn=activation_fn,
            )
        return GroupNorm(
            num_groups=norm.num_groups,
            num_channels=num_channels,
            eps=norm.eps,
            mesh_axis=ctx.tp_axis,
            mesh_device=ctx.device,
            activation_fn=activation_fn,
            max_block_rows=ctx.group_norm_max_block_rows,
        )
    if isinstance(norm, VaeNormDescRms):
        # VaeRmsNorm normalizes per spatial position over the channel dim → SP-safe as-is.
        return VaeRmsNorm(num_channels=num_channels, eps=norm.eps, ctx=ctx, activation_fn=activation_fn)

    msg = f"invalid VaeNormDesc: {norm}"
    raise ValueError(msg)


def fold_quant_conv_mean(
    state: dict[str, torch.Tensor],
    *,
    conv_out_prefix: str,
    quant_conv_prefix: str,
    latent_channels: int,
) -> None:
    """Fold the mean half of a KL VAE's 1x1 ``quant_conv`` into the encoder's ``conv_out``.

    The encoder then returns the mean of the latent distribution directly. ``quant_conv`` is
    removed from ``state``.
    """
    quant_weight = state.pop(f"{quant_conv_prefix}weight").flatten(1).float()[:latent_channels]
    quant_bias = state.pop(f"{quant_conv_prefix}bias").float()[:latent_channels]
    out_weight = state[f"{conv_out_prefix}weight"].float()
    out_bias = state[f"{conv_out_prefix}bias"].float()
    state[f"{conv_out_prefix}weight"] = torch.einsum("oq,qihw->oihw", quant_weight, out_weight)
    state[f"{conv_out_prefix}bias"] = quant_weight @ out_bias + quant_bias
