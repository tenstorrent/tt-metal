# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

import torch

import ttnn
from models.common.utility_functions import is_blackhole
from models.tt_dit.layers.conv2d import Conv2d
from models.tt_dit.layers.linear import ColParallelLinear, RowParallelLinear, _apply_activation_fn
from models.tt_dit.layers.module import Module, ModuleList, Parameter
from models.tt_dit.layers.normalization import (
    DistributedGroupNorm,
    DistributedRMSNorm,
    GroupNorm,
    RMSNorm,
    dram_group_norm_core_grid,
)
from models.tt_dit.parallel.config import vae_all_gather
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.utils import tensor
from models.tt_dit.utils.conv3d import ALIGNMENT, aligned_channels, get_conv3d_config
from models.tt_dit.utils.substate import rename_substate


@dataclass
class VaeKeyPadding:
    """The extension of a flat attention's q, k and v, [1, 1, H * W, TILE_SIZE] each, that keeps padding
    tokens out as keys: q gets ones, k a bias of ``PADDING_KEY_BIAS`` per column at a padding token and zero
    elsewhere, v zeros. A padding key then scores ``TILE_SIZE * PADDING_KEY_BIAS / sqrt(channels)`` lower
    than it would, and its softmax weight is zero; a real key scores as before."""

    query: ttnn.Tensor
    key: ttnn.Tensor
    value: ttnn.Tensor


@dataclass
class VaePadding:
    """Zero padding at the bottom and right of an image beyond its real extent, for one call.

    ``masks`` maps the local (H, W) of an activation to its [1, H, W, 1] mask, one where the pixel is real
    and zero in the padding; ``zero_padding`` applies it before every conv and norm, so a conv reads zeros past
    the real edge and a norm sums zeros. ``padded_to_real_ratio``, the padded / real pixel count of every
    level, keeps the zeros out of the group norm statistics. ``keys`` maps the full (H, W) of an attention to
    its ``VaeKeyPadding``. Both empty for an image without padding.
    """

    masks: dict[tuple[int, int], ttnn.Tensor]
    keys: dict[tuple[int, int], VaeKeyPadding]
    padded_to_real_ratio: float

    def deallocate(self) -> None:
        for mask in self.masks.values():
            ttnn.deallocate(mask)
        for keys in self.keys.values():
            for t in (keys.query, keys.key, keys.value):
                ttnn.deallocate(t)


@dataclass
class VaeContext:
    """Runtime context for VAE blocks.

    Channel tensor-parallelism is configured via ``tp_axis`` (None disables).
    Spatial parallelism shards the activation on H and/or W:
      * ``h_factor > 1`` shards H across ``h_mesh_axis``.
      * ``w_factor > 1`` shards W across ``w_mesh_axis``.
    Both default to ``factor=1`` (disabled) so existing TP-only callers are unchanged.
    The H/W mesh axes must differ from ``tp_axis``.

    Not frozen: a model may switch the spatial fields of the context its blocks share between calls
    (see ``Flux2VaeDecoder.use_context`` and ``Flux2VaeEncoder.forward``), so blocks read them at call time.
    """

    device: ttnn.MeshDevice
    tp_axis: int | None
    ccl_manager: CCLManager | None
    h_mesh_axis: int | None = None
    h_factor: int = 1
    w_mesh_axis: int | None = None
    w_factor: int = 1
    use_conv3d: bool = False
    # VaeAttention computes only each device's own query rows (its H/W partition, split over tp_axis where even).
    local_query_attention: bool = False
    group_norm_max_block_rows: int | None = None
    # conv3d blockings of this model, looked up before the shared tables: (h_factor, w_factor, C_in, C_out,
    # kernel) -> (C_in_block, C_out_block, T_out_block, H_out_block, W_out_block), with each device's channels.
    conv3d_blockings: Mapping[tuple, tuple[int, int, int, int, int]] = field(default_factory=dict)
    # conv3d only: every conv also holds its kernel with rows and columns swapped, so the transpose of an image
    # runs the same programs: conv(xᵀ, kᵀ) = conv(x, k)ᵀ. ``transposed`` selects that kernel at call time.
    transposable: bool = False
    transposed: bool = False
    # The zero padding of the current call, read at call time (see ``build_padding``).
    padding: VaePadding | None = None
    # Each device's position along a mesh axis, by axis, for the padding masks; built on first use.
    mesh_positions: dict[int, ttnn.Tensor] | None = None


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
        x = ttnn.to_layout(x, ttnn.TILE_LAYOUT)
    if ctx.h_factor > 1:
        x = ctx.ccl_manager.all_gather(x, dim=1, mesh_axis=ctx.h_mesh_axis, use_hyperparams=True)
    if ctx.w_factor > 1:
        x = ctx.ccl_manager.all_gather(x, dim=2, mesh_axis=ctx.w_mesh_axis, use_hyperparams=True)
    return x


# A padding key's bias per extension column; with TILE_SIZE columns and at most 1024 channels its scaled score
# is at least 1000 lower than a real key's, so its softmax weight underflows to zero.
PADDING_KEY_BIAS = -1000.0


def zero_padding(ctx: VaeContext, x: ttnn.Tensor) -> ttnn.Tensor:
    """``x`` [N, H, W, C] with the padding of ``ctx.padding`` set to zero; ``x`` itself without padding."""
    if ctx.padding is None:
        return x
    mask = ctx.padding.masks.get((x.shape[1], x.shape[2]))
    return x if mask is None else ttnn.multiply(x, mask)


def _mesh_positions(ctx: VaeContext, mesh_axis: int) -> ttnn.Tensor:
    """[1, 1, 1, 1] float32 holding each device's position along ``mesh_axis``, uploaded once per context."""
    if ctx.mesh_positions is None:
        ctx.mesh_positions = {}
    if mesh_axis not in ctx.mesh_positions:
        factor = ctx.device.shape[mesh_axis]
        ctx.mesh_positions[mesh_axis] = tensor.from_torch(
            torch.arange(factor, dtype=torch.float32).reshape(1, factor, 1, 1),
            device=ctx.device,
            dtype=ttnn.float32,
            mesh_axes=[None, mesh_axis, None, None],
        )
    return ctx.mesh_positions[mesh_axis]


def _real_indices(ctx: VaeContext, size: int, real: int, *, dim: int, mesh_axis: int | None) -> ttnn.Tensor:
    """[1, size, 1, 1] (``dim`` 1) or [1, 1, size, 1] (``dim`` 2) bfloat16, one at the first ``real`` global
    indices and zero after them, the local part of ``size`` split over ``mesh_axis``. Built on the device from
    an index count, so nothing is uploaded per call and ``real`` is a runtime scalar of the compare."""
    factor = ctx.device.shape[mesh_axis] if mesh_axis is not None else 1
    local = size // factor
    shape = [1, 1, 1, 1]
    shape[dim] = local
    index = ttnn.cumsum(tensor.full(shape, 1.0, dtype=ttnn.float32, device=ctx.device), dim)
    if factor > 1:
        index = ttnn.add(index, ttnn.multiply(_mesh_positions(ctx, mesh_axis), float(local)))
    # index counts from 1, so an index i is real when i <= real.
    return ttnn.typecast(ttnn.le(index, float(real)), ttnn.bfloat16)


def _real_mask(
    ctx: VaeContext, height: int, width: int, real_height: int, real_width: int, *, split: bool
) -> ttnn.Tensor:
    """[1, H, W, 1] bfloat16, one on the real pixels; local to each device's split when ``split``."""
    h_axis = ctx.h_mesh_axis if split and ctx.h_factor > 1 else None
    w_axis = ctx.w_mesh_axis if split and ctx.w_factor > 1 else None
    rows = _real_indices(ctx, height, real_height, dim=1, mesh_axis=h_axis)
    cols = _real_indices(ctx, width, real_width, dim=2, mesh_axis=w_axis)
    mask = ttnn.multiply(rows, cols)
    ttnn.deallocate(rows)
    ttnn.deallocate(cols)
    return mask


def build_padding(
    ctx: VaeContext,
    *,
    height: int,
    width: int,
    real_height: int,
    real_width: int,
    scales: Sequence[int],
    attention_scales: Sequence[int],
    mask_always: bool = False,
) -> VaePadding:
    """The ``VaePadding`` of an input of ``height`` x ``width`` pixels whose top-left ``real_height`` x
    ``real_width`` are real, at every resolution ``scales`` times the input's, and the attention key padding at
    ``attention_scales``. Without padding, ``mask_always`` still builds them, as a warm-up must; otherwise an
    image without padding runs the same ops as with no ``VaePadding``."""
    assert 0 < real_height <= height and 0 < real_width <= width
    masks = {}
    keys = {}
    if (real_height, real_width) == (height, width) and not mask_always:
        return VaePadding(masks=masks, keys=keys, padded_to_real_ratio=1.0)
    for s in scales:
        local = (height * s // ctx.h_factor, width * s // ctx.w_factor)
        masks[local] = _real_mask(ctx, height * s, width * s, real_height * s, real_width * s, split=True)
    for s in attention_scales:
        h, w = height * s, width * s
        mask = _real_mask(ctx, h, w, real_height * s, real_width * s, split=False)
        columns = tensor.full([1, 1, 1, ttnn.TILE_SIZE], 1.0, device=ctx.device)
        bias = ttnn.multiply(ttnn.multiply(ttnn.subtract(mask, 1.0), -PADDING_KEY_BIAS), columns)
        ttnn.deallocate(mask)
        ttnn.deallocate(columns)
        key = ttnn.reshape(bias, [1, 1, h * w, ttnn.TILE_SIZE])
        keys[(h, w)] = VaeKeyPadding(
            query=tensor.full([1, 1, h * w, ttnn.TILE_SIZE], 1.0, device=ctx.device),
            key=key,
            value=tensor.full([1, 1, h * w, ttnn.TILE_SIZE], 0.0, device=ctx.device),
        )
    return VaePadding(masks=masks, keys=keys, padded_to_real_ratio=(height * width) / (real_height * real_width))


def _partition_hw(ctx: VaeContext, x: ttnn.Tensor) -> ttnn.Tensor:
    """Partition full spatial back to sharded: [N, H, W, C] → [N, H/h, W/w, C].

    Restores the input layout (mesh_partition requires ROW_MAJOR internally).
    No-op when both factors are 1.
    """
    if ctx.h_factor <= 1 and ctx.w_factor <= 1:
        return x
    original_layout = x.layout
    if x.layout != ttnn.ROW_MAJOR_LAYOUT:
        x = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
    if ctx.h_factor > 1:
        x = ttnn.mesh_partition(x, dim=1, cluster_axis=ctx.h_mesh_axis, memory_config=x.memory_config())
    if ctx.w_factor > 1:
        x = ttnn.mesh_partition(x, dim=2, cluster_axis=ctx.w_mesh_axis, memory_config=x.memory_config())
    if original_layout != ttnn.ROW_MAJOR_LAYOUT:
        x = ttnn.to_layout(x, original_layout)
    return x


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


def _prepare_conv3d_weight(weight: torch.Tensor, *, c_in_block: int) -> torch.Tensor:
    """``ttnn.experimental.prepare_conv3d_weights`` in torch, for a kernel depth of 1 and channels already
    aligned: [C_out, C_in, kH, kW] -> [kH * kW * C_in, C_out], rows ordered (C_in block, kH, kW, channel
    in block)."""
    c_out, c_in, kh, kw = weight.shape
    weight = weight.permute(2, 3, 1, 0).reshape(kh, kw, c_in // c_in_block, c_in_block, c_out)
    return weight.permute(2, 0, 1, 3, 4).reshape(-1, c_out)


class _VaeConv2dConv3d(Module):
    """Conv2d implemented via conv3d with T=1. SP-aware (receives pre-padded input from VaeConv2d), with
    channel TP as in ``Conv2d``: ``out_mesh_axis`` shards the output channels and gathers a channel-sharded
    input; ``in_mesh_axis`` shards the input channels and reduce-scatters the partial sums on the output
    channels. Each device stores its weight in the prepared conv3d format ([k*k*C_in, C_out] of its shard).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int,
        stride: int,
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

        self._in_channels = in_channels
        self._aligned_in_channels = aligned_channels(in_channels)
        self._local_in_channels = self._aligned_in_channels // in_mesh_axis_size
        self._local_out_channels = out_channels // out_mesh_axis_size
        self._in_mesh_axis = in_mesh_axis
        self._in_mesh_axis_size = in_mesh_axis_size
        self._out_mesh_axis = out_mesh_axis
        self._out_mesh_axis_size = out_mesh_axis_size
        self._kernel_3d = (1, kernel_size, kernel_size)
        self._stride_3d = (1, stride, stride)
        self._ctx = ctx
        self._transposable = ctx.transposable and kernel_size > 1

        # The weight is prepared for the C_in_block of this blocking; others must keep it.
        self.conv_config = self._lookup_conv_config(ctx.h_factor, ctx.w_factor)
        self._conv_configs = {(ctx.h_factor, ctx.w_factor): self.conv_config}

        d = kernel_size * kernel_size * self._local_in_channels
        self.weight = Parameter(
            total_shape=[in_mesh_axis_size * d, out_channels],
            mesh_axes=[in_mesh_axis, out_mesh_axis],
            device=ctx.device,
            pad_value=0,
        )
        if self._transposable:
            self.weight_t = Parameter(
                total_shape=[in_mesh_axis_size * d, out_channels],
                mesh_axes=[in_mesh_axis, out_mesh_axis],
                device=ctx.device,
                pad_value=0,
            )
        # Under input-channel TP every device adds its bias to a partial sum, so only the first holds it.
        self.bias = Parameter(
            total_shape=[in_mesh_axis_size, out_channels],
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

    def _lookup_conv_config(self, h_factor: int, w_factor: int) -> ttnn.Conv3dConfig:
        grid_size = self._ctx.device.compute_with_storage_grid_size()
        blocking = self._ctx.conv3d_blockings.get(
            (h_factor, w_factor, self._local_in_channels, self._local_out_channels, self._kernel_3d)
        )
        if blocking is not None:
            C_in_block, C_out_block, T_out_block, H_out_block, W_out_block = blocking
            return ttnn.Conv3dConfig(
                weights_dtype=ttnn.bfloat16,
                output_layout=ttnn.ROW_MAJOR_LAYOUT,
                T_out_block=T_out_block,
                W_out_block=W_out_block,
                H_out_block=H_out_block,
                C_out_block=C_out_block,
                C_in_block=C_in_block,
                compute_with_storage_grid_size=grid_size,
            )
        return get_conv3d_config(
            self._local_in_channels,
            self._local_out_channels,
            self._kernel_3d,
            ttnn.bfloat16,
            grid_size=grid_size,
            h_factor=h_factor,
            w_factor=w_factor,
            T=1,
            H=0,
            W=0,
        )

    def _conv_config(self) -> ttnn.Conv3dConfig:
        key = (self._ctx.h_factor, self._ctx.w_factor)
        config = self._conv_configs.get(key)
        if config is None:
            config = self._lookup_conv_config(*key)
            assert config.C_in_block == self.conv_config.C_in_block, (
                f"blocking for h_factor, w_factor = {key} has C_in_block {config.C_in_block}, the weight was "
                f"prepared for {self.conv_config.C_in_block}"
            )
            self._conv_configs[key] = config
        return config

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        if "weight" in state:
            w = state["weight"]
            if w.dim() == 2:
                w = w.reshape(w.shape[0], w.shape[1], 1, 1)
            w = torch.nn.functional.pad(w, (0, 0, 0, 0, 0, self._aligned_in_channels - w.shape[1]))
            kernels = {"weight": w, "weight_t": w.transpose(2, 3)} if self._transposable else {"weight": w}
            for name, kernel in kernels.items():
                state[name] = torch.cat(
                    [
                        _prepare_conv3d_weight(shard, c_in_block=self.conv_config.C_in_block)
                        for shard in kernel.chunk(self._in_mesh_axis_size, dim=1)
                    ]
                )
        if "bias" in state:
            bias = state["bias"].reshape(1, -1)
            state["bias"] = torch.cat([bias, bias.new_zeros(self._in_mesh_axis_size - 1, bias.shape[1])])

    def forward(self, x: ttnn.Tensor, *, padding: tuple[int, int, int, int]) -> ttnn.Tensor:
        """``padding`` is (top, bottom, left, right), the conv's own padding for this call."""
        if self._out_mesh_axis_size != 1 and x.shape[-1] == self._in_channels // self._out_mesh_axis_size:
            x = vae_all_gather(self._ctx.ccl_manager, x, cluster_axis=self._out_mesh_axis)

        if x.layout != ttnn.ROW_MAJOR_LAYOUT:
            x = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)

        # conv3d pads symmetrically, so asymmetric padding is applied to the input instead.
        top, bottom, left, right = padding
        if top == bottom and left == right:
            padding_3d = (0, top, left)
        else:
            x = ttnn.pad(x, [(0, 0), (top, bottom), (left, right), (0, 0)], value=0.0)
            padding_3d = (0, 0, 0)

        if x.shape[-1] != self._local_in_channels:
            x = tensor.pad_single(x, dim=-1, back=self._local_in_channels - x.shape[-1])

        n, h, w, c = x.shape
        x = ttnn.reshape(x, (n, 1, h, w, c))

        weight = self.weight_t if self._transposable and self._ctx.transposed else self.weight
        x = ttnn.experimental.conv3d(
            input_tensor=x,
            weight_tensor=weight.data,
            bias_tensor=self.bias.data,
            device=self._ctx.device,
            config=self._conv_config(),
            output_channels=self._local_out_channels,
            kernel_size=self._kernel_3d,
            stride=self._stride_3d,
            padding=padding_3d,
            padding_mode="zeros",
            dtype=ttnn.bfloat16,
            compute_kernel_config=self.compute_kernel_config,
        )

        # [N, 1, H_out, W_out, C_out] → [N, H_out, W_out, C_out]
        # Tile-aligned channels: reshape is metadata-only (free). Non-aligned (e.g. C=3):
        # fall back to indexing which gathers into a fresh contiguous buffer.
        if self._local_out_channels % 32 == 0:
            _, _, h2, w2, c2 = x.shape
            x = ttnn.reshape(x, (n, h2, w2, c2))
        else:
            x = x[:, 0, :, :, :]

        x = ttnn.to_layout(x, ttnn.TILE_LAYOUT)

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

        self._padding = (padding,) * 4 if isinstance(padding, int) else tuple(padding)
        self._ctx = ctx
        conv_padding, _, _ = self._spatial_padding()

        in_mesh_axis = ctx.tp_axis if tensor_parallel and not out_is_greater else None
        out_mesh_axis = ctx.tp_axis if tensor_parallel and out_is_greater else None
        self._use_conv3d = ctx.use_conv3d

        if self._use_conv3d:
            self.inner = _VaeConv2dConv3d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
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
                padding=conv_padding,
                mesh_device=ctx.device,
                in_mesh_axis=in_mesh_axis,
                out_mesh_axis=out_mesh_axis,
                ccl_manager=ctx.ccl_manager,
            )

    @property
    def padding(self) -> tuple[int, int, int, int]:
        """The (top, bottom, left, right) padding of the whole image, before any halo split."""
        return self._padding

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        rename_substate(state, "", "inner")

    def _spatial_padding(
        self,
    ) -> tuple[tuple[int, int, int, int], tuple[int, int] | None, tuple[int, int] | None]:
        """The conv's own padding and the H and W halos under the active context.

        SP halo: on a sharded axis the conv's own padding becomes 0 and a neighbor_pad halo exchange
        supplies the missing rows/cols from adjacent devices, and zeros at the edges of the image.
        Channel TP (in_mesh_axis / out_mesh_axis) is orthogonal — runs on a different mesh axis.
        """
        top, bottom, left, right = self._padding
        h_halo = w_halo = None
        if self._ctx.h_factor > 1 and (top > 0 or bottom > 0):
            h_halo = (top, bottom)
            top = bottom = 0
        if self._ctx.w_factor > 1 and (left > 0 or right > 0):
            w_halo = (left, right)
            left = right = 0
        return (top, bottom, left, right), h_halo, w_halo

    def forward(self, x: ttnn.Tensor) -> ttnn.Tensor:
        if self._use_conv3d and self._ctx.transposed:
            top, bottom, left, right = self._padding
            assert (top, bottom) == (left, right), f"padding {self._padding} is not its own transpose"
        conv_padding, h_halo, w_halo = self._spatial_padding()
        if h_halo is not None or w_halo is not None:
            ccl = self._ctx.ccl_manager
            assert ccl is not None
            # neighbor_pad_async requires ROW_MAJOR; conv handles either layout.
            if x.layout != ttnn.ROW_MAJOR_LAYOUT:
                x = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
            # Unsqueeze to matches the neighbor_pad kernel's expected rank for HW exchange. dims
            # shift up by 1.
            x = ttnn.unsqueeze(x, 0)  # [1, N, H_local, W_local, C]
            dims, pad_left, pad_right, axes, sems, links = [], [], [], [], [], []
            if h_halo is not None:
                dims.append(2)
                pad_left.append(h_halo[0])
                pad_right.append(h_halo[1])
                axes.append(self._ctx.h_mesh_axis)
                sems.append(ccl.get_np_ping_pong_semaphore(self._ctx.h_mesh_axis))
                links.append(_get_neighbor_pad_num_links(ccl, x, 2))
            if w_halo is not None:
                dims.append(3)
                pad_left.append(w_halo[0])
                pad_right.append(w_halo[1])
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
            )
            x = ttnn.squeeze(x, 0)  # back to [N, H_local+pad, W_local+pad, C]

        if self._use_conv3d:
            return self.inner.forward(x, padding=conv_padding)
        self.inner.padding = conv_padding
        return self.inner.forward(x, use_persistent_buffer=False)


class VaeUpsampler(Module):
    # SP-safe by composition: nearest-neighbor upsample is per-device (each pixel → 2x2 block),
    # so a sharded [N, H/h, W/w, C] input becomes a sharded [N, 2H/h, 2W/w, C] output with
    # the same shard layout. The downstream VaeConv2d already handles SP neighbor-padding.
    def __init__(self, *, in_channels: int, out_channels: int, ctx: VaeContext) -> None:
        super().__init__()
        self.conv = VaeConv2d(in_channels, out_channels, kernel_size=3, padding=1, ctx=ctx)
        self._ctx = ctx

    def forward(self, x: ttnn.Tensor) -> ttnn.Tensor:
        # The padding of the upsampled image is the upsampled padding, zero as well.
        x = tensor.upsample(zero_padding(self._ctx, x), scale_factor=2)
        return self.conv.forward(x)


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
        self._ctx = ctx

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        if "conv_shortcut.weight" in state:
            state["conv_shortcut.weight"] = state["conv_shortcut.weight"].squeeze(2, 3)

    def forward(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """With ``ctx.padding``, the padding is zero in what each norm and conv reads, not in the output."""
        ctx = self._ctx
        h = zero_padding(ctx, x)

        h = self.norm1.forward(h)
        h = self.conv1.forward(zero_padding(ctx, h))

        h = self.norm2.forward(zero_padding(ctx, h))
        h = self.conv2.forward(zero_padding(ctx, h))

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

        linear_args = dict(mesh_axis=ctx.tp_axis, mesh_device=ctx.device, ccl_manager=ctx.ccl_manager)

        # The norm runs on the local spatial shard before the H+W all-gather, so a group norm takes the fused
        # distributed path like the other VAE norms.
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

    def forward(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """With ``ctx.padding``, the padding is zero in the norm's input and left out as keys (``VaeKeyPadding``)."""
        identity = x  # [N, H/h, W/w, C/tp] when SP+TP active; identity captured pre-AG

        x = self.norm.forward(zero_padding(self._ctx, x))

        # SDPA over the full spatial extent → AG H+W once (no-op when SP inactive).
        x = _all_gather_hw(self._ctx, x)

        n, h, w, _ = x.shape  # h, w are full-spatial after AG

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

        program_config = self._sdpa_program_config
        h_local = h // self._ctx.h_factor
        w_local = w // self._ctx.w_factor
        local_rows = h_local * w_local
        spatially_sharded = self._ctx.h_factor > 1 or self._ctx.w_factor > 1
        tp_split = self._tp_factor > 1 and local_rows % self._tp_factor == 0 and local_rows // self._tp_factor % 32 == 0
        local = self._ctx.local_query_attention and (tp_split or (spatially_sharded and local_rows % 32 == 0))
        if local:
            q = ttnn.to_layout(q, ttnn.ROW_MAJOR_LAYOUT)
            if spatially_sharded:
                # On the 4-D tensor: a contiguous part of the flattened sequence is an H band, never a W band.
                q = _partition_hw(self._ctx, q.reshape([n, h, w, -1]))
                q = q.reshape([n, 1, local_rows, -1])
            if tp_split:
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

        key_padding = None if self._ctx.padding is None else self._ctx.padding.keys.get((h, w))
        channels = q.shape[-1]
        scale = None
        if key_padding is not None:
            assert not local, "key padding needs the full query"
            q = ttnn.concat([q, key_padding.query], dim=-1)
            k = ttnn.concat([k, key_padding.key], dim=-1)
            v = ttnn.concat([v, key_padding.value], dim=-1)
            scale = 1.0 / math.sqrt(channels)

        x = ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=False,
            scale=scale,
            program_config=program_config,
            compute_kernel_config=self._sdpa_compute_kernel_config,
        )
        if key_padding is not None:
            x = x[:, :, :, :channels]

        if local:
            if tp_split:
                x = self._ccl_manager.all_gather(x, dim=2, mesh_axis=self._tp_axis, use_hyperparams=True)
            x = self.to_out.forward(x, compute_kernel_config=self._mm_compute_kernel_config)
            return x.reshape([n, h_local, w_local, -1]) + identity

        x = self.to_out.forward(x, compute_kernel_config=self._mm_compute_kernel_config)

        # convert back to 2d
        x = x.reshape([n, h, w, -1])

        # Re-partition H+W back to local so the residual add aligns with identity (no-op when SP inactive).
        x = _partition_hw(self._ctx, x)

        return x + identity


class VaeMidBlock(Module):
    def __init__(
        self,
        *,
        num_channels: int,
        num_layers: int = 1,
        norm: VaeNormDesc,
        ctx: VaeContext,
    ) -> None:
        super().__init__()

        self.resnets = ModuleList(
            VaeResnetBlock(in_channels=num_channels, out_channels=num_channels, norm=norm, ctx=ctx)
            for _ in range(num_layers + 1)
        )
        self.attentions = ModuleList(
            VaeAttention(num_channels=num_channels, norm=norm, ctx=ctx) for _ in range(num_layers)
        )

        self._num_layers = num_layers

    def forward(self, x: ttnn.Tensor) -> ttnn.Tensor:
        for i in range(self._num_layers + 1):
            x = self.resnets[i].forward(x)
            if i < self._num_layers:
                x = self.attentions[i].forward(x)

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

    def forward(self, x: ttnn.Tensor) -> ttnn.Tensor:
        for block in self.resnets:
            x = block.forward(x)

        if self.upsampler is not None:
            x = self.upsampler.forward(x)

        return x


class VaeDownsampler(Module):
    def __init__(self, *, num_channels: int, ctx: VaeContext) -> None:
        super().__init__()
        self.conv = VaeConv2d(num_channels, num_channels, kernel_size=3, stride=2, padding=(0, 1, 0, 1), ctx=ctx)
        self._ctx = ctx

    def forward(self, x: ttnn.Tensor) -> ttnn.Tensor:
        return self.conv.forward(zero_padding(self._ctx, x))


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

    def forward(self, x: ttnn.Tensor) -> ttnn.Tensor:
        for block in self.resnets:
            x = block.forward(x)

        if self.downsampler is not None:
            x = self.downsampler.forward(x)

        return x


class _VaeSpatialGroupNorm(Module):
    """GroupNorm for spatially sharded VAE activations.

    ``DistributedGroupNorm`` all-gathers Welford stats on one mesh axis (H if H is
    sharded, otherwise W). Activations stay sharded on that axis. If both H and W
    are sharded, activations are all-gathered on the *other* spatial dim only so the
    fused stats reduction still sees the full spatial extent, then re-partitioned.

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
        h_sp = ctx.h_factor > 1
        w_sp = ctx.w_factor > 1
        # Stats AG prefers H when both are sharded (matches Flux2 H+TP).
        cluster_axis = ctx.h_mesh_axis if h_sp else ctx.w_mesh_axis
        # 2-D SP: gather the non-cluster spatial dim of the activations, not both.
        self._gather_w = h_sp and w_sp
        # Both fixed at construction: a context switch must keep the set of sharded mesh axes, as
        # swapping H and W sharding on one axis does, or drop the spatial split altogether.
        self.inner = DistributedGroupNorm(
            num_groups=num_groups,
            num_channels=num_channels,
            eps=eps,
            mesh_axis=ctx.tp_axis,
            mesh_device=ctx.device,
            cluster_axis=cluster_axis,
            ccl_manager=ctx.ccl_manager,
            activation_fn=activation_fn,
        )
        self._ctx = ctx
        self._gathered_core_grids: dict[tuple[int, int], ttnn.CoreGrid] = {}
        self._compute_kernel_config = ttnn.init_device_compute_kernel_config(
            ctx.device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        rename_substate(state, "", "inner")

    def forward(self, x: ttnn.Tensor) -> ttnn.Tensor:
        if x.layout != ttnn.TILE_LAYOUT:
            x = ttnn.to_layout(x, ttnn.TILE_LAYOUT)

        split = self._ctx.h_factor > 1 or self._ctx.w_factor > 1
        gather_w = self._gather_w and split
        if gather_w:
            assert self._ctx.ccl_manager is not None
            x = self._ctx.ccl_manager.all_gather(x, dim=2, mesh_axis=self._ctx.w_mesh_axis, use_hyperparams=True)

        ratio = 1.0 if self._ctx.padding is None else self._ctx.padding.padded_to_real_ratio
        # With no split every chip holds the same activation; the fused op merges identical stats exactly.
        if x.shape[1] * x.shape[2] % ttnn.TILE_SIZE == 0:
            x = self.inner.forward(x, compute_kernel_config=self._compute_kernel_config, padded_to_real_ratio=ratio)
        else:
            assert ratio == 1.0, "padded_to_real_ratio needs the fused group norm (whole tiles per device)"
            x = self._forward_gathered(x) if split else self._masked_group_norm(x)

        if gather_w:
            original_layout = x.layout
            if x.layout != ttnn.ROW_MAJOR_LAYOUT:
                x = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
            x = ttnn.mesh_partition(x, dim=2, cluster_axis=self._ctx.w_mesh_axis, memory_config=x.memory_config())
            if original_layout != ttnn.ROW_MAJOR_LAYOUT:
                x = ttnn.to_layout(x, original_layout)

        return x

    def _forward_gathered(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """The fused distributed GroupNorm has no row mask and rejects non-tile-aligned per-chip rows, so those shapes
        gather the sharded spatial axis and run the plain masked ``ttnn.group_norm``; remove this branch when the
        fused op accepts such rows."""
        inner = self.inner
        dim = 1 if self._ctx.h_factor > 1 else 2
        x = self._ctx.ccl_manager.all_gather(x, dim=dim, mesh_axis=inner.cluster_axis, use_hyperparams=True)
        x = self._masked_group_norm(x)
        x = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
        x = ttnn.mesh_partition(x, dim=dim, cluster_axis=inner.cluster_axis, memory_config=x.memory_config())
        return ttnn.to_layout(x, ttnn.TILE_LAYOUT)

    def _masked_group_norm(self, x: ttnn.Tensor) -> ttnn.Tensor:
        inner = self.inner
        n, h, w, c = x.shape
        core_grid = self._gathered_core_grids.get((n, h * w))
        if core_grid is None:
            core_grid = dram_group_norm_core_grid(
                inner.core_grid,
                num_channels=inner.num_padded_channels,
                num_groups=inner.num_padded_groups,
                num_virtual_cols=ttnn.operations.normalization.dram_group_norm_virtual_columns(
                    inner.core_grid, inner.num_padded_channels, inner.num_padded_groups
                ),
                nhw=n * math.ceil(h * w / ttnn.TILE_SIZE) * ttnn.TILE_SIZE,
                num_batches=n,
            )
            self._gathered_core_grids[(n, h * w)] = core_grid

        x = ttnn.group_norm(
            x.reshape([n, 1, h * w, c]),
            num_groups=inner.num_padded_groups,
            weight=inner.weight.data,
            bias=inner.bias.data,
            epsilon=inner.eps,
            core_grid=core_grid,
            inplace=False,
            num_out_blocks=-1,
            output_layout=ttnn.TILE_LAYOUT,
            compute_kernel_config=self._compute_kernel_config,
        )
        return _apply_activation_fn(x.reshape([n, h, w, c]), inner.fused_activation or inner.activation_fn)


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
        # SP-active: fused DistributedGroupNorm (stats AG on one spatial axis).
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
