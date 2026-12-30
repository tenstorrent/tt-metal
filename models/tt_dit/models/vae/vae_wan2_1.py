# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
import os
from collections.abc import Iterator
from typing import TYPE_CHECKING

import torch
from diffusers.models import AutoencoderKLWan
from loguru import logger

import ttnn
from models.common.utility_functions import is_blackhole

from ...layers.linear import Linear
from ...layers.module import Module, ModuleList, Parameter, UnregisteredModule
from ...layers.normalization import RMSNorm
from ...parallel.config import VaeHWParallelConfig
from ...parallel.manager import AG_LARGE_ROWS, CCLManager
from ...utils import tensor
from ...utils.conv3d import (
    ConvDims,
    _ntuple,
    aligned_channels,
    compute_decoder_dims,
    compute_encoder_dims,
    conv3d_blocking_hash,
    conv_pad_height,
    conv_pad_in_channels,
    conv_pad_width,
    count_convs,
    get_conv3d_config,
)
from ...utils.substate import pop_substate, rename_substate
from ...utils.tensor import (
    fast_device_to_host,
    float_to_uint8,
    float_to_unit_range,
    local_device_to_torch,
    typed_tensor,
    typed_tensor_2dshard,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

CACHE_T = 2

# Row capacity per chip for the local RMS norm with runtime_shape. Without a cluster axis, the norm uses
# the capacity only to size its worker count, which is the whole grid for any large capacity. So the
# value is just an upper bound on the rows, far above any video.
_RMS_NORM_ROW_CAPACITY = 1 << 24


def set_runtime_shape(module: Module, runtime_shape: bool) -> None:
    """Sets `runtime_shape` on `module` and all its submodules. If set, the VAE runs all video sizes and
    frame counts with one program per op. The convs, halo exchanges, layout conversions, norms, and the
    slices and concats of the frame caches take the sizes at run time, at the cost of more host time per
    call. The halo exchanges and width masks keep no buffers per size."""
    module.runtime_shape = runtime_shape
    if isinstance(module, Linear):
        # Use one matmul config for all row counts.
        module._row_independent_matmul_config = runtime_shape
    for _, child in module.named_children():
        set_runtime_shape(child, runtime_shape)


def _runtime_shape(module: Module) -> bool:
    return getattr(module, "runtime_shape", False)


def _to_layout(x: ttnn.Tensor, layout: ttnn.Layout, *, runtime_shape: bool) -> ttnn.Tensor:
    """`ttnn.to_layout`. With runtime_shape, uses the conversions that take the row count at run time.
    These support up to rank 4, so a [B, T, H, W, C] tensor is converted as [B * T, H, W, C], which is a
    view in both layouts."""
    if not runtime_shape or len(x.shape) <= 4:
        return ttnn.to_layout(x, layout, runtime_rows=runtime_shape)
    shape, padded = tuple(x.shape), tuple(x.padded_shape)
    # Pass the padded shape too: a conv output's row-major channels can be padded, and a reshape with only
    # the logical shape would read its pages at the logical width.
    lead = math.prod(shape[:-3])
    assert lead == math.prod(padded[:-3]), f"padding above dim -3 in {padded}"
    x = ttnn.reshape(x, (lead, *shape[-3:]), (lead, *padded[-3:]))
    x = ttnn.to_layout(x, layout, runtime_rows=True)
    return ttnn.reshape(x, shape, (*shape[:-3], *tuple(x.padded_shape)[-3:]))


def _frames(x_BTHWC: ttnn.Tensor, start: int, end: int, *, runtime_shape: bool) -> ttnn.Tensor:
    """Returns frames `start` to `end` of `x_BTHWC`, or `x_BTHWC` itself if that is all frames."""
    B, T, H, W, C = x_BTHWC.shape
    if start == 0 and end == T:
        return x_BTHWC
    return ttnn.slice(x_BTHWC, [0, start, 0, 0, 0], [B, end, H, W, C], runtime_rows=runtime_shape)


def _next_cache(x_BTHWC: ttnn.Tensor, cache_BTHWC, *, runtime_shape: bool) -> ttnn.Tensor:
    """Returns the frames a causal conv keeps for the next chunk: the last CACHE_T frames of `x_BTHWC`.
    If `x_BTHWC` has fewer, the last frame of the current cache is prepended."""
    T = x_BTHWC.shape[1]
    next_cache = _frames(x_BTHWC, max(T - CACHE_T, 0), T, runtime_shape=runtime_shape)
    if next_cache.shape[1] < 2 and cache_BTHWC is not None:
        T_cache = cache_BTHWC.shape[1]
        last = _frames(cache_BTHWC, T_cache - 1, T_cache, runtime_shape=runtime_shape)
        next_cache = ttnn.concat([last, next_cache], dim=1, runtime_rows=runtime_shape)
    return next_cache


def _concat_frames(frames: list[ttnn.Tensor], *, runtime_shape: bool) -> ttnn.Tensor:
    """Concatenates [B, T, H, W, C] tensors along T. With runtime_shape, it joins two tensors at a time,
    because the concat program depends on the number of inputs; this way one program serves any count.
    Each join copies the earlier frames again, so this is only suitable for a few small tensors, such as
    the encoder's latents."""
    if not runtime_shape:
        return frames[0] if len(frames) == 1 else ttnn.concat(frames, dim=1)
    out = frames[0]
    for frame in frames[1:]:
        out = ttnn.concat([out, frame], dim=1, runtime_rows=True)
    return out


def _channels_to_frames(x_BTHWU: ttnn.Tensor, *, runtime_shape: bool) -> ttnn.Tensor:
    """Converts [B, T, H, W, 2C] to [B, 2T, H, W, C], where frame 2t + s is channels sC to (s + 1)C of
    frame t. This is the frame doubling of the temporal upsample. With runtime_shape, it slices each half
    and joins the halves with concats, which take the sizes at run time. A reshape and permute would build
    programs per size."""
    B, T, H, W, U = x_BTHWU.shape
    C = U // 2
    if not runtime_shape:
        x_BTHW2C = ttnn.reshape(x_BTHWU, (B, T, H, W, 2, C))
        x_BT2HWC = ttnn.permute(x_BTHW2C, (0, 1, 4, 2, 3, 5))
        return ttnn.reshape(x_BT2HWC, (B, T * 2, H, W, C))
    halves = [
        ttnn.slice(x_BTHWU, [0, t, 0, 0, s * C], [B, t + 1, H, W, (s + 1) * C], runtime_rows=True)
        for t in range(T)
        for s in range(2)
    ]
    return _concat_frames(halves, runtime_shape=True)


def _rms_norm(norm: RMSNorm, x: ttnn.Tensor, compute_kernel_config, *, runtime_shape: bool) -> ttnn.Tensor:
    """`norm(x)`. With runtime_shape, uses the norm program that serves all row counts. That program has
    no fused activation, so a fused SiLU runs separately afterwards. It takes only tile layout, so a
    row-major `x` is tilized first and the result untilized."""
    if not runtime_shape:
        return norm(x, compute_kernel_config=compute_kernel_config)
    activation = norm.fused_activation
    assert activation in (None, ttnn.UnaryOpType.SILU), f"unsupported fused activation {activation}"
    row_major = x.layout == ttnn.ROW_MAJOR_LAYOUT
    if row_major:
        x = _to_layout(x, ttnn.TILE_LAYOUT, runtime_shape=True)
    norm.fused_activation = None
    try:
        x = norm(x, compute_kernel_config=compute_kernel_config, folded_row_capacity=_RMS_NORM_ROW_CAPACITY)
    finally:
        norm.fused_activation = activation
    if activation is not None:
        # A SiLU fused into an `add` of zero gives the same bits. The program of `ttnn.silu` on a DRAM
        # tensor depends on its pages per core, and binary programs don't key on the row count.
        x = ttnn.add(x, 0.0, input_tensor_a_activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU)])
    return _to_layout(x, ttnn.ROW_MAJOR_LAYOUT, runtime_shape=True) if row_major else x


def _fused_logical_h(
    x_BTHWC: ttnn.Tensor,
    logical_h: int,
    h_pad_needed: bool,
    parallel_config: VaeHWParallelConfig,
    *,
    runtime_shape: bool,
) -> int:
    """Returns the `logical_h` for a conv's halo exchange: the image height if the devices' total rows
    exceed it (the extra rows are padding), else 0. With runtime_shape, it is always set, capped at the
    total rows, so all sizes use the halo program that handles padding rows. Otherwise that program would
    be built at the first size that has padding."""
    rows = x_BTHWC.shape[2] * parallel_config.height_parallel.factor
    if not h_pad_needed:
        return 0
    if runtime_shape:
        return min(logical_h, rows)
    return logical_h if rows > logical_h else 0


def _fused_logical_w(
    x_BTHWC: ttnn.Tensor,
    logical_w: int,
    h_pad_needed: bool,
    w_pad_needed: bool,
    parallel_config: VaeHWParallelConfig,
    *,
    runtime_shape: bool,
) -> int:
    """Returns the `logical_w` for a conv's halo exchange, or 0 if the halo doesn't mask the width.
    With runtime_shape, a 2D halo zeros the columns past the image width itself, capped at the total
    columns, which saves building a width mask per size. Otherwise the conv multiplies by the mask
    from `_get_w_mask` before the halo."""
    if not (runtime_shape and h_pad_needed and w_pad_needed) or logical_w == 0:
        return 0
    return min(logical_w, x_BTHWC.shape[3] * parallel_config.width_parallel.factor)


def _halo(ccl_manager: CCLManager, x_BTHWC: ttnn.Tensor, *, runtime_shape: bool, **kwargs: object) -> ttnn.Tensor:
    """Halo exchange of a conv. Writes into persistent buffers kept per shape, or, with runtime_shape,
    into a new output with one program for all sizes."""
    if runtime_shape:
        return ccl_manager.neighbor_pad(x_BTHWC, runtime_shape=True, **kwargs)
    return ccl_manager.neighbor_pad_persistent_buffer(x_BTHWC, **kwargs)


def _get_w_mask(cache, x_BTHWC, logical_w, parallel_config, mesh_device, dtype):
    """
    Return a cached mask that zeros width-padding columns beyond logical_w. With runtime_shape, the
    decoder and encoder free the masks after each call (see `_clear_w_masks`).
    """
    sharded_w = x_BTHWC.shape[3]
    key = (sharded_w, logical_w)
    if key not in cache:
        padded_w = sharded_w * parallel_config.width_parallel.factor
        mask = torch.ones(1, 1, 1, padded_w, 1)
        mask[:, :, :, logical_w:, :] = 0.0
        cache[key] = typed_tensor(
            mask,
            device=mesh_device,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_axis=parallel_config.width_parallel.mesh_axis,
            shard_dim=3,
            dtype=dtype,
        )
    return cache[key]


def _clear_w_masks(module: Module) -> None:
    """Frees the width masks of `module` and all its submodules."""
    cache = getattr(module, "_w_mask_cache", None)
    if cache is not None:
        cache.clear()
    for _, child in module.named_children():
        _clear_w_masks(child)


def conv3d_to_linear_weight(state):
    weight = state["weight"]
    out_c, in_c, kt, kh, kw = weight.shape
    assert kt == kh == kw == 1
    weight = weight.reshape(out_c, in_c)
    padded_out_c = aligned_channels(out_c)
    padded_in_c = aligned_channels(in_c)
    weight = torch.nn.functional.pad(weight, (0, padded_in_c - in_c, 0, padded_out_c - out_c))
    bias = state["bias"]
    bias = torch.nn.functional.pad(bias, (0, padded_out_c - out_c))
    state["weight"] = weight
    state["bias"] = bias
    return state


class WanAttentionBlock(Module):
    def __init__(
        self,
        *,
        dim: int,
        mesh_device: ttnn.MeshDevice,
        parallel_config: VaeHWParallelConfig,
        ccl_manager: CCLManager,
        dtype: ttnn.DataType = ttnn.bfloat16,
        sdpa_t_fracture_w_only: bool = False,
    ) -> None:
        super().__init__()

        self.dim = dim
        self.mesh_device = mesh_device
        self.parallel_config = parallel_config
        self.ccl_manager = ccl_manager
        self.sdpa_t_fracture_w_only = sdpa_t_fracture_w_only

        self.norm = RMSNorm(
            embedding_dim=dim,
            norm_eps=1e-12,
            norm_elementwise_affine=True,
            bias=False,
            mesh_device=mesh_device,
            dtype=dtype,
        )
        self.to_qkv = Linear(
            in_features=dim,
            out_features=dim * 3,
            mesh_device=mesh_device,
            dtype=dtype,
        )
        self.proj = Linear(
            in_features=dim,
            out_features=dim,
            mesh_device=mesh_device,
            dtype=dtype,
        )
        # The runtime-shape path gives Q, K and V one more tile of head dim, which keeps the padding
        # tokens out of the softmax (_forward_runtime_shape). Its linears are built from to_qkv and
        # proj at its first call and after new weights, and _key_bias writes the padding keys' column.
        self._dim = dim
        masked_dim = dim + ttnn.TILE_SIZE
        linear = dict(mesh_device=mesh_device, dtype=dtype, row_independent_matmul_config=True)
        self._masked_to_qkv = UnregisteredModule(Linear(in_features=dim, out_features=3 * masked_dim, **linear))
        self._masked_proj = UnregisteredModule(Linear(in_features=masked_dim, out_features=dim, **linear))
        self._key_bias = UnregisteredModule(
            Linear(in_features=ttnn.TILE_SIZE, out_features=masked_dim, bias=False, **linear)
        )
        self._masked_linears_source: ttnn.Tensor | None = None

        self.sdpa_compute_kernel_config = ttnn.init_device_compute_kernel_config(
            self.mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
        )
        self.sdpa_program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=self.mesh_device.compute_with_storage_grid_size(),
            q_chunk_size=32,
            k_chunk_size=256,
            exp_approx_mode=False,  # NOTE: False is more correct
        )
        self.hifi4_compute_kernel_config = ttnn.init_device_compute_kernel_config(
            self.mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self.mm_compute_kernel_config = ttnn.init_device_compute_kernel_config(
            self.mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
            packer_l1_acc=True,
        )
        device_grid = self.mesh_device.compute_with_storage_grid_size()
        self.core_grid = ttnn.CoreGrid(x=device_grid.x, y=device_grid.y)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        def permute_conv2d_weights(weight):
            out_c, in_c, kh, kw = weight.shape
            assert kh == kw == 1
            weight = weight.permute(0, 2, 3, 1).reshape(out_c, in_c)
            return weight

        if "to_qkv.weight" in state:
            state["to_qkv.weight"] = permute_conv2d_weights(state["to_qkv.weight"])

        if "proj.weight" in state:
            state["proj.weight"] = permute_conv2d_weights(state["proj.weight"])

        if "norm.gamma" in state:
            state["norm.weight"] = state.pop("norm.gamma").squeeze()

    def _load_masked_linears(self) -> None:
        """Loads the runtime-shape path's linears. Each of Q, K and V gets a tile of extra features: zero
        but for Q's first, which is 1. The key bias writes -1e4 into that feature of each padding key, so
        every padding score is -1e4, and the softmax gives the padding keys a weight of zero. The real
        scores are unchanged, as the real keys' extra features are zero."""
        dim, tile = self._dim, ttnn.TILE_SIZE
        qkv_weight = tensor.to_torch(self.to_qkv.weight.data, mesh_axes=[None, None]).float().T  # [3 dim, dim]
        qkv_bias = tensor.to_torch(self.to_qkv.bias.data, mesh_axes=[None, None]).float().reshape(-1)
        weights, biases = [], []
        for i, (w, b) in enumerate(zip(qkv_weight.split(dim), qkv_bias.split(dim))):
            extra = torch.zeros(tile)
            if i == 0:
                extra[0] = 1.0
            weights.append(torch.cat([w, torch.zeros(tile, dim)]))
            biases.append(torch.cat([b, extra]))
        self._masked_to_qkv.load_torch_state_dict({"weight": torch.cat(weights), "bias": torch.cat(biases)})
        proj_weight = tensor.to_torch(self.proj.weight.data, mesh_axes=[None, None]).float().T  # [dim, dim]
        proj_bias = tensor.to_torch(self.proj.bias.data, mesh_axes=[None, None]).float().reshape(-1)
        self._masked_proj.load_torch_state_dict(
            {"weight": torch.cat([proj_weight, torch.zeros(dim, tile)], dim=1), "bias": proj_bias}
        )
        key_bias = torch.zeros(dim + tile, tile)
        key_bias[dim, 0] = -1e4
        self._key_bias.load_torch_state_dict({"weight": key_bias})
        self._masked_linears_source = self.to_qkv.weight.data

    def forward(self, x_BTHWC: ttnn.Tensor, logical_h: int, logical_w: int = 0) -> ttnn.Tensor:
        """
        x_BTHWC: (B, T, H, W, C) fractured on H and W, TILE layout

        returns: (B, T, H, W, C) fractured on H and W, TILE layout
        """
        assert len(x_BTHWC.shape) == 5
        assert x_BTHWC.layout == ttnn.TILE_LAYOUT
        if _runtime_shape(self):
            return self._forward_runtime_shape(x_BTHWC, logical_h, logical_w)
        residual_BTHWC = x_BTHWC

        # Gather height and width for replicated attention
        if self.parallel_config.height_parallel.factor > 1:
            x_BTHWC = self.ccl_manager.all_gather_persistent_buffer(
                x_BTHWC, dim=2, mesh_axis=self.parallel_config.height_parallel.mesh_axis
            )
        if self.parallel_config.width_parallel.factor > 1:
            x_BTHWC = self.ccl_manager.all_gather_persistent_buffer(
                x_BTHWC, dim=3, mesh_axis=self.parallel_config.width_parallel.mesh_axis
            )

        x_BTHWC = ttnn.to_layout(x_BTHWC, ttnn.ROW_MAJOR_LAYOUT)

        padded_h = x_BTHWC.shape[2]
        padded_w = x_BTHWC.shape[3]
        # Use > (not !=) to only slice when there are EXCESS padding (decoder upsample
        # amplifies mesh_partition padding). The encoder's 1::2 downsampling creates a deficit
        # (shape * factor < logical) which must NOT trigger slicing.
        if padded_h > logical_h:
            x_BTHWC = x_BTHWC[:, :, :logical_h, :, :]
        if logical_w > 0 and padded_w > logical_w:
            x_BTHWC = x_BTHWC[:, :, :, :logical_w, :]
        B, T, H, W, C = x_BTHWC.shape
        x_TNC = ttnn.reshape(x_BTHWC, (B * T, H * W, C))

        # Split T (batch) across devices to reduce redundant SDPA compute.
        # SDPA batch elements are independent, so they can be trivially partitioned.
        # When sdpa_t_fracture_w_only=True, fracture only on the W axis (fewer devices,
        # but avoids conflicts with H-axis sharding on some mesh/shape combinations).
        # Default (False) fractures across all devices (H x W axes) for maximum parallelism.
        h_axis = self.parallel_config.height_parallel.mesh_axis
        h_devices = self.parallel_config.height_parallel.factor
        w_axis = self.parallel_config.width_parallel.mesh_axis
        w_devices = self.parallel_config.width_parallel.factor
        w_only = self.sdpa_t_fracture_w_only
        fracture_devices = w_devices if w_only else h_devices * w_devices
        BT = B * T
        split_t = fracture_devices > 1 and T > 1
        if split_t:
            padded_BT = ((BT + fracture_devices - 1) // fracture_devices) * fracture_devices
            if padded_BT > BT:
                x_TNC = ttnn.pad(x_TNC, [(0, padded_BT - BT), (0, 0), (0, 0)], value=0.0)
            if w_only:
                x_TNC = ttnn.mesh_partition(x_TNC, dim=0, cluster_axis=w_axis)
            else:
                x_TNC = ttnn.mesh_partition(x_TNC, dim=0)

        x_TNC = ttnn.to_layout(x_TNC, ttnn.TILE_LAYOUT)
        x_TNC = self.norm(x_TNC, compute_kernel_config=self.hifi4_compute_kernel_config)
        default_block_size = (2, 2, 2) if x_TNC.dtype == ttnn.float32 else (8, 8, 8)
        x_TND = self.to_qkv(
            x_TNC, compute_kernel_config=self.mm_compute_kernel_config, default_block_size=default_block_size
        )
        q_THNC, k_THNC, v_THNC = ttnn.transformer.split_query_key_value_and_split_heads(
            x_TND, num_heads=1, transpose_key=False
        )
        out_THNC = ttnn.transformer.scaled_dot_product_attention(
            ttnn.typecast(q_THNC, ttnn.bfloat16) if q_THNC.dtype != ttnn.bfloat16 else q_THNC,
            ttnn.typecast(k_THNC, ttnn.bfloat16) if k_THNC.dtype != ttnn.bfloat16 else k_THNC,
            ttnn.typecast(v_THNC, ttnn.bfloat16) if v_THNC.dtype != ttnn.bfloat16 else v_THNC,
            is_causal=False,
            program_config=self.sdpa_program_config,
            compute_kernel_config=self.sdpa_compute_kernel_config,
        )
        out_THNC = ttnn.typecast(out_THNC, q_THNC.dtype) if out_THNC.dtype != q_THNC.dtype else out_THNC
        out_TNC = ttnn.transformer.concatenate_heads(out_THNC)
        out_TND = self.proj(
            out_TNC, compute_kernel_config=self.mm_compute_kernel_config, default_block_size=default_block_size
        )

        # Gather T back before layout conversion (all-gather requires TILE)
        if split_t:
            out_TND = self.ccl_manager.all_gather_persistent_buffer(out_TND, dim=0, mesh_axis=w_axis)
            if not w_only:
                out_TND = self.ccl_manager.all_gather_persistent_buffer(out_TND, dim=0, mesh_axis=h_axis)
            if padded_BT > BT:
                out_TND = out_TND[:BT, :, :]

        out_TND = ttnn.to_layout(out_TND, ttnn.ROW_MAJOR_LAYOUT)

        needs_h_repad = padded_h > logical_h
        needs_w_repad = logical_w > 0 and padded_w > logical_w

        if needs_h_repad or needs_w_repad:
            # Re-pad spatial dims to match the gathered (pre-slice) shape so
            # mesh_partition can evenly split H and W back to devices.
            # Use 4D form (BT, H, W, C) so H and W pads are independent.
            out_THWC = ttnn.reshape(out_TND, (B * T, H, W, C))
            if needs_w_repad:
                out_THWC = ttnn.pad(out_THWC, [(0, 0), (0, 0), (0, padded_w - W), (0, 0)], value=0.0)
            if needs_h_repad:
                out_THWC = ttnn.pad(out_THWC, [(0, 0), (0, padded_h - H), (0, 0), (0, 0)], value=0.0)
            H_final = out_THWC.shape[1]
            W_final = out_THWC.shape[2]
            out_BTHWC = ttnn.reshape(out_THWC, (B, T, H_final, W_final, C))
        else:
            out_BTHWC = ttnn.reshape(out_TND, (B, T, H, W, C))

        # Scatter height and width
        if self.parallel_config.height_parallel.factor > 1:
            out_BTHWC = ttnn.mesh_partition(
                out_BTHWC, dim=2, cluster_axis=self.parallel_config.height_parallel.mesh_axis
            )
        if self.parallel_config.width_parallel.factor > 1:
            out_BTHWC = ttnn.mesh_partition(
                out_BTHWC, dim=3, cluster_axis=self.parallel_config.width_parallel.mesh_axis
            )

        out_BTHWC = ttnn.to_layout(out_BTHWC, ttnn.TILE_LAYOUT)
        return ttnn.add(out_BTHWC, residual_BTHWC)

    def _forward_runtime_shape(self, x_BTHWC: ttnn.Tensor, logical_h: int, logical_w: int) -> ttnn.Tensor:
        """`forward` with one program per op for all sizes. Attends within each frame, one frame at a
        time. Each device attends from its own tokens to all tokens, so only K and V are gathered, as
        token rows in mesh order. The order of the keys does not affect the result. Q, K and V carry an
        extra tile of features that gives every padding key a score of -1e4, so the padding tokens get no
        weight in the softmax (_load_masked_linears)."""
        B, T, h, w, C = x_BTHWC.shape
        assert B == 1, f"runtime_shape attention takes a batch of one, got B={B}"
        if self._masked_linears_source is not self.to_qkv.weight.data:
            self._load_masked_linears()
        padding = self._padding_indicator(h, w, logical_h, logical_w)
        if T == 1:
            return self._attend_frame(x_BTHWC, padding)
        # The frames are split and joined in row-major layout: there slice and concat key only on the row
        # width, while their TILE programs for a frame of [B, T, H, W, C] key on H.
        x_rm = _to_layout(x_BTHWC, ttnn.ROW_MAJOR_LAYOUT, runtime_shape=True)
        frames = []
        for t in range(T):
            frame = _to_layout(_frames(x_rm, t, t + 1, runtime_shape=True), ttnn.TILE_LAYOUT, runtime_shape=True)
            frame = self._attend_frame(frame, padding)
            frames.append(_to_layout(frame, ttnn.ROW_MAJOR_LAYOUT, runtime_shape=True))
        return _to_layout(_concat_frames(frames, runtime_shape=True), ttnn.TILE_LAYOUT, runtime_shape=True)

    def _attend_frame(self, x_BTHWC: ttnn.Tensor, padding: ttnn.Tensor) -> ttnn.Tensor:
        """The attention of `_forward_runtime_shape` for one frame [1, 1, h, w, C]."""
        B, T, h, w, C = x_BTHWC.shape
        rows = ttnn.TileReshapeMapMode.RUNTIME_ROWS
        x_11NC = ttnn.reshape(x_BTHWC, (1, 1, h * w, C), reshape_tile_mode=rows)
        x_11NC = _rms_norm(self.norm, x_11NC, self.hifi4_compute_kernel_config, runtime_shape=True)
        qkv_11ND = self._masked_to_qkv(x_11NC, compute_kernel_config=self.mm_compute_kernel_config)
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            qkv_11ND, num_heads=1, num_kv_heads=1, transpose_k_heads=False, runtime_rows=True
        )
        dtype = q.dtype
        if dtype != ttnn.bfloat16:
            q, k, v = (ttnn.typecast(t, ttnn.bfloat16, runtime_rows=True) for t in (q, k, v))

        k = ttnn.add(k, self._key_bias(padding, compute_kernel_config=self.mm_compute_kernel_config, dtype=k.dtype))
        for parallel in (self.parallel_config.height_parallel, self.parallel_config.width_parallel):
            if parallel.factor > 1:
                gather = dict(
                    dim=2,
                    mesh_axis=parallel.mesh_axis,
                    use_hyperparams=True,
                    hyperparam_rows=AG_LARGE_ROWS,
                    runtime_rows=True,
                )
                k = self.ccl_manager.all_gather(k, **gather)
                v = self.ccl_manager.all_gather(v, **gather)

        out_11NC = ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=False,
            # The scale of the real head dim; the extra features don't change the real scores.
            scale=self._dim**-0.5,
            program_config=self.sdpa_program_config,
            compute_kernel_config=self.sdpa_compute_kernel_config,
            runtime_seq_len=True,
        )
        if dtype != ttnn.bfloat16:
            out_11NC = ttnn.typecast(out_11NC, dtype, runtime_rows=True)
        # The extra output features are zero, and so are their weights in _masked_proj.
        out_11NC = self._masked_proj(out_11NC, compute_kernel_config=self.mm_compute_kernel_config)
        out_BTHWC = ttnn.reshape(out_11NC, (B, T, h, w, C), reshape_tile_mode=rows)
        return ttnn.add(out_BTHWC, x_BTHWC)

    def _padding_indicator(self, h: int, w: int, logical_h: int, logical_w: int) -> ttnn.Tensor:
        """Returns a [1, 1, h * w, 32] tensor per device whose first column is 1 for padding tokens and 0 for
        tokens inside the image, and whose other columns are 0. It is uploaded from the host on every call,
        even if no device has padding, so that the masking runs at every size and its program is built at
        the first size."""
        hp, wp = self.parallel_config.height_parallel, self.parallel_config.width_parallel
        if logical_w == 0:
            logical_w = w * wp.factor
        mesh_shape = tuple(self.mesh_device.shape)
        padding = torch.zeros(*mesh_shape, h, w, ttnn.TILE_SIZE)
        padding[..., 0] = 1
        for i0 in range(mesh_shape[0]):
            for i1 in range(mesh_shape[1]):
                coord = (i0, i1)
                h0 = coord[hp.mesh_axis] * h if hp.factor > 1 else 0
                w0 = coord[wp.mesh_axis] * w if wp.factor > 1 else 0
                padding[i0, i1, : max(0, min(h, logical_h - h0)), : max(0, min(w, logical_w - w0)), 0] = 0
        padding = ttnn.from_torch(
            padding.reshape(*mesh_shape, h * w, ttnn.TILE_SIZE),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh_device, mesh_shape=mesh_shape, dims=(0, 1)),
        )
        return ttnn.to_device(padding, self.mesh_device)


class WanCausalConv3d(Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: Sequence[int] | int,
        stride: Sequence[int] | int = 1,
        padding: Sequence[int] | int = 0,
        mesh_device: ttnn.MeshDevice,
        parallel_config: VaeHWParallelConfig,
        ccl_manager: CCLManager,
        dtype: ttnn.DataType = ttnn.bfloat16,
        conv_dims: ConvDims = ConvDims(),
    ) -> None:
        super().__init__()

        self.unpadded_in_channels = in_channels
        self.in_channels = aligned_channels(in_channels)
        if self.in_channels != self.unpadded_in_channels:
            logger.warning(f"Padding in_channels from {self.unpadded_in_channels} to {self.in_channels}")
        self.out_channels = out_channels

        self.kernel_size = _ntuple(kernel_size, 3)
        self.stride = _ntuple(stride, 3)
        self.mesh_device = mesh_device
        self.ccl_manager = ccl_manager
        self.parallel_config = parallel_config
        self.dtype = dtype

        padding = _ntuple(padding, 3)
        external_padding = list(padding)
        internal_padding = list(padding)
        # t padding is handled explicitly and depends on the cache.
        external_padding[0] = 2 * padding[0]
        internal_padding[0] = 0
        # HW padding may be handled by the halo CCL if the model is parallelized
        if self.parallel_config.height_parallel.factor > 1:
            external_padding[1] = padding[1]
            internal_padding[1] = 0
        if self.parallel_config.width_parallel.factor > 1:
            external_padding[2] = padding[2]
            internal_padding[2] = 0
        self.external_padding = tuple(external_padding)
        self.internal_padding = tuple(internal_padding)

        self.conv_config = get_conv3d_config(
            self.in_channels,
            self.out_channels,
            self.kernel_size,
            dtype,
            grid_size=self.mesh_device.compute_with_storage_grid_size(),
            h_factor=self.parallel_config.height_parallel.factor,
            w_factor=self.parallel_config.width_parallel.factor,
            T=conv_dims.T,
            H=conv_dims.H,
            W=conv_dims.W,
        )
        logger.debug(f"Loaded conv_config: {self.conv_config}")

        self.compute_kernel_config = ttnn.init_device_compute_kernel_config(
            self.mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4
            if dtype == ttnn.float32
            else ttnn.MathFidelity.HiFi2,  # Do not use HiFi3/4 with bf16 data type and fp32_dest_acc on WH due to accuracy issues.
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )

        d = self.kernel_size[0] * self.kernel_size[1] * self.kernel_size[2] * self.in_channels
        self.weight = Parameter(
            total_shape=[d, self.out_channels],
            device=mesh_device,
            pad_value=0,
            dtype=dtype,
        )
        self.bias = Parameter(total_shape=[1, self.out_channels], device=mesh_device, pad_value=0, dtype=dtype)

        self._w_mask_cache: dict[tuple, ttnn.Tensor] = {}

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        if "weight" in state:
            weight_tt = ttnn.from_torch(state["weight"], dtype=self.dtype, pad_value=0)
            prepared = ttnn.experimental.prepare_conv3d_weights(
                weight_tensor=weight_tt, C_in_block=self.conv_config.C_in_block, device=self.mesh_device
            )
            state["weight"] = local_device_to_torch(prepared)
        if "bias" in state:
            state["bias"] = state["bias"].reshape(1, -1)

    def forward(
        self,
        x_BTHWC: ttnn.Tensor,
        logical_h: int,
        cache_x_BTHWC: ttnn.Tensor | None = None,
        logical_w: int = 0,
    ) -> ttnn.Tensor:
        """
        x_BTHWC: (B, T, H, W, C) fractured on H and W, ROW_MAJOR layout
        cache_x_BTHWC: (B, T1, H, W, C) fractured on H and W

        returns: (B, T, H, W, C) fractured on H and W, ROW_MAJOR layout
        """
        assert x_BTHWC.layout == ttnn.ROW_MAJOR_LAYOUT, f"WanCausalConv3d expects ROW_MAJOR input, got {x_BTHWC.layout}"
        runtime_shape = _runtime_shape(self)
        # NOTE: T padding is handled explicitly and depends on the cache
        t_front_padding = self.external_padding[0]
        if cache_x_BTHWC is not None and t_front_padding > 0:
            # concat on T
            x_BTHWC = ttnn.concat([cache_x_BTHWC, x_BTHWC], dim=1, runtime_rows=runtime_shape)
            t_front_padding -= cache_x_BTHWC.shape[1]
        # Halo exchange (height and/or width padding)
        # Masking (zero rows at/beyond logical_h) is fused into neighbor_pad via logical_h parameter,
        # eliminating a separate mul-mask op. The local-copy kernel writes MEM_ZEROS_BASE for masked rows
        # while still draining the CB, so the 2-phase pipeline (H then W) correctly propagates zeros.
        # This is valid for linear H topology: the last device (which has padded rows) is is_last_device
        # and never sends those rows via H fabric; phase-2 W exchange reads from the already-zeroed output.
        # With runtime_shape and a 2D halo, neighbor_pad masks the width the same way via logical_w.
        # Otherwise a pre-conv mul-mask zeros width-padding columns before the halo exchange.
        h_pad_needed = self.external_padding[1] > 0 and self.parallel_config.height_parallel.factor > 1
        w_pad_needed = self.external_padding[2] > 0 and self.parallel_config.width_parallel.factor > 1
        fused_logical_w = _fused_logical_w(
            x_BTHWC, logical_w, h_pad_needed, w_pad_needed, self.parallel_config, runtime_shape=runtime_shape
        )

        # Width pre-conv masking: zero padding columns so neighbor_pad doesn't propagate non-zero padding.
        # With runtime_shape a conv one column wide skips it: its padding columns only reach padding
        # columns, and the next conv that reads across columns masks them in its halo.
        if (
            logical_w > 0
            and fused_logical_w == 0
            and not (runtime_shape and self.kernel_size[2] == 1)
            and self.parallel_config.width_parallel.factor > 1
            and x_BTHWC.shape[3] * self.parallel_config.width_parallel.factor > logical_w
        ):
            x_BTHWC = ttnn.mul(
                x_BTHWC,
                _get_w_mask(self._w_mask_cache, x_BTHWC, logical_w, self.parallel_config, self.mesh_device, self.dtype),
            )

        # T-front causal zero padding: fuse into neighbor_pad when h_pad_needed (avoids a
        # separate reshape+pad+reshape and an intermediate tensor allocation).
        # Fall back to standalone ttnn.pad when there is no H halo exchange to piggyback on.
        fuse_t_front_pad = t_front_padding > 0 and h_pad_needed
        if t_front_padding > 0 and not fuse_t_front_pad:
            B, T, H, W, C = x_BTHWC.shape
            x_BTNC = ttnn.reshape(x_BTHWC, (B, T, H * W, C))
            x_BTNC = ttnn.pad(x_BTNC, [(0, 0), (t_front_padding, 0), (0, 0), (0, 0)], value=0.0)
            x_BTHWC = ttnn.reshape(x_BTNC, (B, T + t_front_padding, H, W, C))

        if h_pad_needed or w_pad_needed:
            dims, pad_left, pad_right = [], [], []
            axes, neighbor_sems, links = [], [], []
            if h_pad_needed:
                dims.append(2)
                pad_left.append(self.external_padding[1])
                pad_right.append(self.external_padding[1])
                axes.append(self.parallel_config.height_parallel.mesh_axis)
                neighbor_sems.append(
                    self.ccl_manager.get_np_ping_pong_semaphore(self.parallel_config.height_parallel.mesh_axis)
                )
                links.append(get_neighbor_pad_num_links(self.ccl_manager, x_BTHWC, 2))
            if w_pad_needed:
                dims.append(3)
                pad_left.append(self.external_padding[2])
                pad_right.append(self.external_padding[2])
                axes.append(self.parallel_config.width_parallel.mesh_axis)
                neighbor_sems.append(
                    self.ccl_manager.get_np_ping_pong_semaphore(self.parallel_config.width_parallel.mesh_axis)
                )
                links.append(get_neighbor_pad_num_links(self.ccl_manager, x_BTHWC, 3))

            fused_logical_h = _fused_logical_h(
                x_BTHWC, logical_h, h_pad_needed, self.parallel_config, runtime_shape=runtime_shape
            )
            x_BTHWC = _halo(
                self.ccl_manager,
                x_BTHWC,
                runtime_shape=runtime_shape,
                dims=dims,
                pad_left=pad_left,
                pad_right=pad_right,
                padding_mode="zeros",
                axes=axes,
                neighbor_sems=neighbor_sems,
                num_links=links,
                logical_h=fused_logical_h,
                t_front_pad=t_front_padding if fuse_t_front_pad else 0,
                **({"logical_w": fused_logical_w} if fused_logical_w else {}),
            )

        x_BTHWC = ttnn.experimental.conv3d(
            input_tensor=x_BTHWC,
            weight_tensor=self.weight.data,
            bias_tensor=self.bias.data,
            device=self.mesh_device,
            config=self.conv_config,
            output_channels=self.out_channels,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.internal_padding,
            padding_mode="zeros",
            dtype=self.dtype,
            compute_kernel_config=self.compute_kernel_config,
            runtime_shape=runtime_shape,
        )

        return x_BTHWC


class WanResidualBlock(Module):
    def __init__(
        self,
        *,
        in_dim: int,
        out_dim: int,
        mesh_device: ttnn.MeshDevice,
        parallel_config: VaeHWParallelConfig,
        ccl_manager: CCLManager,
        dtype: ttnn.DataType = ttnn.bfloat16,
        conv_dims: ConvDims = ConvDims(),
    ) -> None:
        super().__init__()

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.mesh_device = mesh_device

        self.norm1 = RMSNorm(
            embedding_dim=in_dim,
            norm_eps=1e-12,
            norm_elementwise_affine=True,
            bias=False,
            mesh_device=mesh_device,
            dtype=dtype,
            fused_activation=ttnn.UnaryOpType.SILU,
        )
        self.conv1 = WanCausalConv3d(
            in_channels=in_dim,
            out_channels=out_dim,
            kernel_size=3,
            padding=1,
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            parallel_config=parallel_config,
            dtype=dtype,
            conv_dims=conv_dims,
        )
        self.norm2 = RMSNorm(
            embedding_dim=out_dim,
            norm_eps=1e-12,
            norm_elementwise_affine=True,
            bias=False,
            mesh_device=mesh_device,
            dtype=dtype,
            fused_activation=ttnn.UnaryOpType.SILU,
        )
        self.conv2 = WanCausalConv3d(
            in_channels=out_dim,
            out_channels=out_dim,
            kernel_size=3,
            padding=1,
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            parallel_config=parallel_config,
            dtype=dtype,
            conv_dims=conv_dims,
        )

        if in_dim != out_dim:
            self.conv_shortcut = Linear(
                in_features=in_dim,
                out_features=out_dim,
                mesh_device=mesh_device,
                dtype=dtype,
            )
        else:
            self.conv_shortcut = None

        self.matmul_compute_kernel_config = ttnn.init_device_compute_kernel_config(
            self.mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4
            if (is_blackhole() or dtype == ttnn.float32)
            else ttnn.MathFidelity.HiFi2,  # Do not use HiFi3/4 with fp32_dest_acc on WH due to accuracy issues.
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        self.norm_compute_kernel_config = ttnn.init_device_compute_kernel_config(
            self.mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        device_grid = self.mesh_device.compute_with_storage_grid_size()
        self.core_grid = ttnn.CoreGrid(x=device_grid.x, y=device_grid.y)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        if "norm1.gamma" in state:
            state["norm1.weight"] = state.pop("norm1.gamma").squeeze()

        if "norm2.gamma" in state:
            state["norm2.weight"] = state.pop("norm2.gamma").squeeze()

        def conv_1d_to_matmul_weight(weight):
            out_c, in_c, kt, kh, kw = weight.shape
            assert kt == kh == kw == 1
            weight = weight.reshape(out_c, in_c)
            return weight

        if "conv_shortcut.weight" in state:
            state["conv_shortcut.weight"] = conv_1d_to_matmul_weight(state["conv_shortcut.weight"])

    def forward(
        self,
        x_BTHWC: ttnn.Tensor,
        logical_h: int,
        feat_cache: list[ttnn.Tensor] | None = None,
        feat_idx: list[int] = [0],
        logical_w: int = 0,
    ) -> ttnn.Tensor:
        assert x_BTHWC.layout == ttnn.TILE_LAYOUT, f"WanResidualBlock expects TILE input, got {x_BTHWC.layout}"
        runtime_shape = _runtime_shape(self)
        h_tile_BTHWC = (
            self.conv_shortcut(x_BTHWC, compute_kernel_config=self.matmul_compute_kernel_config)
            if self.conv_shortcut is not None
            else x_BTHWC
        )
        x_norm_silu_tile_BTHWC = _rms_norm(
            self.norm1, x_BTHWC, self.norm_compute_kernel_config, runtime_shape=runtime_shape
        )
        x_BTHWC = _to_layout(x_norm_silu_tile_BTHWC, ttnn.ROW_MAJOR_LAYOUT, runtime_shape=runtime_shape)

        # Cached conv
        if feat_cache is not None:
            # Prepare to cache the current activation for future use
            idx = feat_idx[0]
            cache_x_BTHWC = _next_cache(x_BTHWC, feat_cache[idx], runtime_shape=runtime_shape)

            x_conv_BTHWC = self.conv1(x_BTHWC, logical_h, feat_cache[idx], logical_w=logical_w)
            # NOTE: Should deallocate feat_cache[idx] after it's reassigned
            feat_cache[idx] = cache_x_BTHWC
            feat_idx[0] += 1
        else:
            x_conv_BTHWC = self.conv1(x_BTHWC, logical_h, logical_w=logical_w)

        x_BTHWC = _rms_norm(self.norm2, x_conv_BTHWC, self.norm_compute_kernel_config, runtime_shape=runtime_shape)

        # Cached conv
        if feat_cache is not None:
            # Prepare to cache the current activation for future use
            idx = feat_idx[0]
            cache_x_BTHWC = _next_cache(x_BTHWC, feat_cache[idx], runtime_shape=runtime_shape)

            x_conv_BTHWC = self.conv2(x_BTHWC, logical_h, feat_cache[idx], logical_w=logical_w)
            # NOTE: Should deallocate feat_cache[idx] after it's reassigned
            feat_cache[idx] = cache_x_BTHWC
            feat_idx[0] += 1
        else:
            x_conv_BTHWC = self.conv2(x_BTHWC, logical_h, logical_w=logical_w)

        # Add residual
        x_tile_BTHWC = _to_layout(x_conv_BTHWC, ttnn.TILE_LAYOUT, runtime_shape=runtime_shape)
        x_tile_BTHWC = ttnn.add(h_tile_BTHWC, x_tile_BTHWC)
        return x_tile_BTHWC


class WanMidBlock(Module):
    def __init__(
        self,
        *,
        dim: int,
        num_layers: int = 1,
        mesh_device: ttnn.MeshDevice,
        parallel_config: VaeHWParallelConfig,
        ccl_manager: CCLManager,
        dtype: ttnn.DataType = ttnn.bfloat16,
        sdpa_t_fracture_w_only: bool = False,
        conv_dims: ConvDims = ConvDims(),
    ) -> None:
        super().__init__()

        self.dim = dim
        self.mesh_device = mesh_device
        resnets = ModuleList()
        attentions = ModuleList()

        resnets.append(
            WanResidualBlock(
                in_dim=dim,
                out_dim=dim,
                mesh_device=mesh_device,
                ccl_manager=ccl_manager,
                parallel_config=parallel_config,
                dtype=dtype,
                conv_dims=conv_dims,
            )
        )

        for _ in range(num_layers):
            attentions.append(
                WanAttentionBlock(
                    dim=dim,
                    mesh_device=mesh_device,
                    ccl_manager=ccl_manager,
                    parallel_config=parallel_config,
                    dtype=dtype,
                    sdpa_t_fracture_w_only=sdpa_t_fracture_w_only,
                )
            )
            resnets.append(
                WanResidualBlock(
                    in_dim=dim,
                    out_dim=dim,
                    mesh_device=mesh_device,
                    ccl_manager=ccl_manager,
                    parallel_config=parallel_config,
                    dtype=dtype,
                    conv_dims=conv_dims,
                )
            )

        self.resnets = resnets
        self.attentions = attentions

    def forward(
        self,
        x_BTHWC: ttnn.Tensor,
        logical_h: int,
        feat_cache: list[ttnn.Tensor] | None = None,
        feat_idx: list[int] = [0],
        logical_w: int = 0,
    ) -> ttnn.Tensor:
        assert x_BTHWC.layout == ttnn.TILE_LAYOUT, f"WanMidBlock expects TILE input, got {x_BTHWC.layout}"
        x_res_BTHWC = self.resnets[0](x_BTHWC, logical_h, feat_cache, feat_idx, logical_w=logical_w)
        x_BTHWC = x_res_BTHWC
        for i in range(len(self.attentions)):
            x_attn_BTHWC = self.attentions[i](x_BTHWC, logical_h, logical_w=logical_w)
            x_BTHWC = self.resnets[i + 1](x_attn_BTHWC, logical_h, feat_cache, feat_idx, logical_w=logical_w)
        return x_BTHWC


class WanConv2d(Module):
    """
    A conv2d implemented with conv3d.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: Sequence[int] | int,
        stride: Sequence[int] | int = 1,
        padding: Sequence[int] | int = 0,
        mesh_device: ttnn.MeshDevice,
        parallel_config: VaeHWParallelConfig,
        ccl_manager: CCLManager,
        dtype: ttnn.DataType = ttnn.bfloat16,
        conv_dims: ConvDims = ConvDims(),
    ) -> None:
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels

        self.kernel_size = _ntuple(kernel_size, 3)
        self.stride = _ntuple(stride, 3)
        self.mesh_device = mesh_device
        self.ccl_manager = ccl_manager
        self.parallel_config = parallel_config
        self.dtype = dtype

        padding = _ntuple(padding, 3)
        external_padding = list(padding)
        internal_padding = list(padding)
        # t padding is handled explicitly and depends on the cache.
        external_padding[0] = 2 * padding[0]
        internal_padding[0] = 0
        # HW padding may be handled by the halo CCL if the model is parallelized
        if self.parallel_config.height_parallel.factor > 1:
            external_padding[1] = padding[1]
            internal_padding[1] = 0
        if self.parallel_config.width_parallel.factor > 1:
            external_padding[2] = padding[2]
            internal_padding[2] = 0
        self.external_padding = tuple(external_padding)
        self.internal_padding = tuple(internal_padding)

        self.conv_config = get_conv3d_config(
            self.in_channels,
            self.out_channels,
            self.kernel_size,
            dtype,
            grid_size=self.mesh_device.compute_with_storage_grid_size(),
            h_factor=self.parallel_config.height_parallel.factor,
            w_factor=self.parallel_config.width_parallel.factor,
            T=conv_dims.T,
            H=conv_dims.H,
            W=conv_dims.W,
        )
        logger.debug(f"Loaded conv_config: {self.conv_config}")

        self.compute_kernel_config = ttnn.init_device_compute_kernel_config(
            self.mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4
            if dtype == ttnn.float32
            else ttnn.MathFidelity.HiFi2,  # Do not use HiFi3/4 with bf16 data type and fp32_dest_acc on WH due to accuracy issues.
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )

        d = self.kernel_size[0] * self.kernel_size[1] * self.kernel_size[2] * self.in_channels
        self.weight = Parameter(
            total_shape=[d, self.out_channels],
            device=mesh_device,
            pad_value=0,
            dtype=dtype,
        )
        self.bias = Parameter(
            total_shape=[1, self.out_channels],
            device=mesh_device,
            pad_value=0,
            dtype=dtype,
        )

        self._w_mask_cache: dict[tuple, ttnn.Tensor] = {}

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        if "weight" in state:
            weight_tt = ttnn.from_torch(state["weight"].unsqueeze(2), dtype=self.dtype, pad_value=0)
            prepared = ttnn.experimental.prepare_conv3d_weights(
                weight_tensor=weight_tt, C_in_block=self.conv_config.C_in_block, device=self.mesh_device
            )
            state["weight"] = local_device_to_torch(prepared)
        if "bias" in state:
            state["bias"] = state["bias"].reshape(1, -1)

    def forward(self, x_BTHWC: ttnn.Tensor, logical_h: int, logical_w: int = 0) -> ttnn.Tensor:
        assert x_BTHWC.layout == ttnn.ROW_MAJOR_LAYOUT, f"WanConv2d expects ROW_MAJOR input, got {x_BTHWC.layout}"
        runtime_shape = _runtime_shape(self)

        # Halo exchange (height and/or width padding)
        # Masking fused into neighbor_pad via logical_h (see WanCausalConv3d.forward for details).
        # With runtime_shape and a 2D halo, the width is masked there via logical_w too. Otherwise a
        # pre-conv mul-mask zeros width-padding columns.
        h_pad_needed = self.external_padding[1] > 0 and self.parallel_config.height_parallel.factor > 1
        w_pad_needed = self.external_padding[2] > 0 and self.parallel_config.width_parallel.factor > 1
        fused_logical_w = _fused_logical_w(
            x_BTHWC, logical_w, h_pad_needed, w_pad_needed, self.parallel_config, runtime_shape=runtime_shape
        )

        # Width pre-conv masking: zero padding columns so neighbor_pad doesn't propagate non-zero padding.
        # A conv one column wide skips it with runtime_shape, as in WanCausalConv3d.forward.
        if (
            logical_w > 0
            and fused_logical_w == 0
            and not (runtime_shape and self.kernel_size[2] == 1)
            and self.parallel_config.width_parallel.factor > 1
            and x_BTHWC.shape[3] * self.parallel_config.width_parallel.factor > logical_w
        ):
            x_BTHWC = ttnn.mul(
                x_BTHWC,
                _get_w_mask(self._w_mask_cache, x_BTHWC, logical_w, self.parallel_config, self.mesh_device, self.dtype),
            )

        if h_pad_needed or w_pad_needed:
            dims, pad_left, pad_right = [], [], []
            axes, neighbor_sems, links = [], [], []
            if h_pad_needed:
                dims.append(2)
                pad_left.append(self.external_padding[1])
                pad_right.append(self.external_padding[1])
                axes.append(self.parallel_config.height_parallel.mesh_axis)
                neighbor_sems.append(
                    self.ccl_manager.get_np_ping_pong_semaphore(self.parallel_config.height_parallel.mesh_axis)
                )
                links.append(get_neighbor_pad_num_links(self.ccl_manager, x_BTHWC, 2))
            if w_pad_needed:
                dims.append(3)
                pad_left.append(self.external_padding[2])
                pad_right.append(self.external_padding[2])
                axes.append(self.parallel_config.width_parallel.mesh_axis)
                neighbor_sems.append(
                    self.ccl_manager.get_np_ping_pong_semaphore(self.parallel_config.width_parallel.mesh_axis)
                )
                links.append(get_neighbor_pad_num_links(self.ccl_manager, x_BTHWC, 3))

            fused_logical_h = _fused_logical_h(
                x_BTHWC, logical_h, h_pad_needed, self.parallel_config, runtime_shape=runtime_shape
            )
            x_BTHWC = _halo(
                self.ccl_manager,
                x_BTHWC,
                runtime_shape=runtime_shape,
                dims=dims,
                pad_left=pad_left,
                pad_right=pad_right,
                padding_mode="zeros",
                axes=axes,
                neighbor_sems=neighbor_sems,
                num_links=links,
                logical_h=fused_logical_h,
                **({"logical_w": fused_logical_w} if fused_logical_w else {}),
            )

        x_BTHWC = ttnn.experimental.conv3d(
            input_tensor=x_BTHWC,
            weight_tensor=self.weight.data,
            bias_tensor=self.bias.data,
            device=self.mesh_device,
            config=self.conv_config,
            output_channels=self.out_channels,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.internal_padding,
            padding_mode="zeros",
            dtype=self.dtype,
            compute_kernel_config=self.compute_kernel_config,
            runtime_shape=runtime_shape,
        )

        return x_BTHWC


class WanResample(Module):
    def __init__(
        self,
        *,
        dim: int,
        mode: str,
        resample_out_dim: int | None = None,
        mesh_device: ttnn.MeshDevice,
        parallel_config: VaeHWParallelConfig,
        ccl_manager: CCLManager,
        dtype: ttnn.DataType = ttnn.bfloat16,
        tconv_dims: ConvDims = ConvDims(),
        spatial_dims: ConvDims = ConvDims(),
    ) -> None:
        super().__init__()

        self.dim = dim
        self.mode = mode
        self.mesh_device = mesh_device
        resample_out_dim = resample_out_dim or (dim // 2 if "upsample" in mode else dim)

        assert mode in ["upsample2d", "upsample3d", "downsample2d", "downsample3d"]

        # Spatial conv operates after upsample (at upsampled resolution)
        self.conv = WanConv2d(
            in_channels=dim,
            out_channels=resample_out_dim,
            kernel_size=(1, 3, 3),
            padding=(0, 1, 1),
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            parallel_config=parallel_config,
            dtype=dtype,
            conv_dims=spatial_dims,
        )

        self.is_upsample = "upsample" in mode
        self.is_3d = "3d" in mode

        if self.is_3d:
            # Time conv operates before spatial upsample (at current resolution)
            self.time_conv = WanCausalConv3d(
                in_channels=dim,
                out_channels=dim * 2 if self.is_upsample else dim,
                kernel_size=(3, 1, 1),
                padding=(1, 0, 0) if self.is_upsample else (0, 0, 0),
                stride=(1, 1, 1) if self.is_upsample else (2, 1, 1),
                mesh_device=mesh_device,
                ccl_manager=ccl_manager,
                parallel_config=parallel_config,
                dtype=dtype,
                conv_dims=tconv_dims,
            )

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        rename_substate(state, "resample.1", "conv")

    def forward(
        self,
        x_BTHWC,
        logical_h,
        feat_cache: list[ttnn.Tensor] | None = None,
        feat_idx: list[int] = [0],
        logical_w: int = 0,
    ) -> tuple[ttnn.Tensor, int, int]:
        assert x_BTHWC.layout == ttnn.ROW_MAJOR_LAYOUT, f"WanResample expects ROW_MAJOR input, got {x_BTHWC.layout}"
        runtime_shape = _runtime_shape(self)
        B, T, H, W, C = x_BTHWC.shape
        if self.is_3d and self.is_upsample:  # upsample3d
            if feat_cache is not None:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    feat_idx[0] += 1
                    if T > 2:
                        # Frame 0 passes through; frames 1+ get time_conv + temporal doubling
                        x_first = _frames(x_BTHWC, 0, 1, runtime_shape=runtime_shape)
                        x_rest = _frames(x_BTHWC, 1, T, runtime_shape=runtime_shape)
                        x_time_rest = self.time_conv(x_rest, logical_h, logical_w=logical_w)
                        x_rest_doubled = _channels_to_frames(x_time_rest, runtime_shape=runtime_shape)
                        x_BTHWC = ttnn.concat([x_first, x_rest_doubled], dim=1, runtime_rows=runtime_shape)
                        # Cache last CACHE_T frames from x_rest for the next chunk.
                        # Zero-pad the front if fewer than CACHE_T frames available.
                        cache_start = max(x_rest.shape[1] - CACHE_T, 0)
                        cache_x = _frames(x_rest, cache_start, x_rest.shape[1], runtime_shape=runtime_shape)
                        if cache_x.shape[1] < CACHE_T:
                            pad_t = CACHE_T - cache_x.shape[1]
                            cache_x_BNC = ttnn.reshape(cache_x, (B, cache_x.shape[1], H * W, C))
                            cache_x_BNC = ttnn.pad(cache_x_BNC, [(0, 0), (pad_t, 0), (0, 0), (0, 0)], value=0.0)
                            cache_x = ttnn.reshape(cache_x_BNC, (B, CACHE_T, H, W, C))
                        feat_cache[idx] = cache_x
                    else:
                        feat_cache[idx] = "Rep"
                else:
                    is_rep = isinstance(feat_cache[idx], str) and feat_cache[idx] == "Rep"
                    assert not (
                        isinstance(feat_cache[idx], str) and not is_rep
                    ), "If feat_cache[idx] is a string, it must be 'Rep'"
                    cache_x_BTHWC = _next_cache(
                        x_BTHWC, None if is_rep else feat_cache[idx], runtime_shape=runtime_shape
                    )

                    if cache_x_BTHWC.shape[1] < 2 and feat_cache[idx] is not None and is_rep:
                        # When feat_cache[idx] is "Rep", we need to pad the cache_x_BTHWC with zeros
                        # Padding only works on the lowest 3 dims
                        cache_x_B1NC = ttnn.reshape(cache_x_BTHWC, (B, 1, H * W, C))
                        cache_x_BTNC = ttnn.pad(cache_x_B1NC, [(0, 0), (1, 0), (0, 0), (0, 0)], value=0.0)
                        cache_x_BTHWC = ttnn.reshape(cache_x_BTNC, (B, 2, H, W, C))

                    if is_rep:
                        x_time_BTHWU = self.time_conv(x_BTHWC, logical_h, logical_w=logical_w)
                    else:
                        x_time_BTHWU = self.time_conv(x_BTHWC, logical_h, feat_cache[idx], logical_w=logical_w)
                    x_BTHWU = x_time_BTHWU
                    feat_cache[idx] = cache_x_BTHWC
                    feat_idx[0] += 1

                    x_BTHWC = _channels_to_frames(x_BTHWU, runtime_shape=runtime_shape)
            else:
                # NOTE: This else section was written with the sole objective of
                # of getting our model to match the reference  model (i.e. huggingface's
                # WanResample module)'s behavior in
                # test_vae_wan2_1.py::test_wan_resample when feat_cache is None
                # and for T = 1, 2, 4.
                #
                # It's very possible that the overall algorithm  may be incorrect for other edge
                # cases not tested. It may also be we deliberately break compatibility against reference
                # models for performance purposes. This needs to be audited.
                #
                # Claude was not able to reference this piece of code to any pat of the WanResample
                # code from hugging face's models, but the results pass for the test cases.
                #
                # TODO: Does the comment below 1) make sense? 2) convey the correct intention?
                # I don't know. Why should we try to replicate the cached path for feat_cache = None?
                # Replicate cached path's "Rep" boundary behavior:
                # - Frame 0: output directly (no time_conv), like when feat_cache is None → "Rep"
                # - Frames 1..T-1: time_conv with zero-padded boundary
                # This gives contexts: frame 1 = [0,0,x_1], frame 2 = [0,x_1,x_2], frame t≥3 = [x_{t-2},x_{t-1},x_t]
                # which matches the cached path exactly.
                x_first = _frames(x_BTHWC, 0, 1, runtime_shape=runtime_shape)  # frame 0: identity (T=1)
                if T > 2:
                    x_rest = _frames(x_BTHWC, 1, T, runtime_shape=runtime_shape)  # frames 1..T-1
                    x_time_rest = self.time_conv(
                        x_rest, logical_h, logical_w=logical_w
                    )  # zero-padded: context [0,0,x_1], [0,x_1,x_2], ...
                    # 2*(T-1) frames
                    x_rest_doubled = _channels_to_frames(x_time_rest, runtime_shape=runtime_shape)
                    # 1 + 2*(T-1) = 2*T-1 frames
                    x_BTHWC = ttnn.concat([x_first, x_rest_doubled], dim=1, runtime_rows=runtime_shape)
                # If T=1: x_BTHWC = x_first (unchanged), no temporal doubling, same as cached "Rep" path

        if self.is_upsample:
            T2 = x_BTHWC.shape[1]
            x_NHWC = ttnn.reshape(x_BTHWC, (B * T2, H, W, C))
            x_upsamped_NHWC = ttnn.upsample(x_NHWC, scale_factor=2, runtime_shape=runtime_shape)
            logical_h *= 2
            if logical_w > 0:
                logical_w *= 2
            H2, W2 = x_upsamped_NHWC.shape[1], x_upsamped_NHWC.shape[2]
            x_BTHWC = ttnn.reshape(x_upsamped_NHWC, (B, T2, H2, W2, C))
            x_conv_BTHWC = self.conv(x_BTHWC, logical_h, logical_w=logical_w)
        else:
            x_conv_BTHWC = self.conv(x_BTHWC, logical_h, logical_w=logical_w)
            # 2x2 strided convolution output to support patched conv, with only right and bottom padding
            if runtime_shape:
                B_, T_, H_, W_, C_ = x_conv_BTHWC.shape
                x_conv_BTHWC = ttnn.slice(
                    x_conv_BTHWC, [0, 0, 1, 1, 0], [B_, T_, H_, W_, C_], [1, 1, 2, 2, 1], runtime_rows=True
                )
            else:
                x_conv_BTHWC = x_conv_BTHWC[:, :, 1::2, 1::2, :]
            logical_h //= 2
            if logical_w > 0:
                logical_w //= 2

        # Handle downsample3d
        if self.is_3d and not self.is_upsample:
            if feat_cache is not None:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    # Nothing modifies the activation in place, so with runtime_shape the cache keeps a
                    # reference instead of a clone, which would need a program per size.
                    feat_cache[idx] = x_conv_BTHWC if runtime_shape else ttnn.clone(x_conv_BTHWC)
                    feat_idx[0] += 1
                else:
                    T_conv = x_conv_BTHWC.shape[1]
                    T_cache = feat_cache[idx].shape[1]
                    if runtime_shape:
                        cache_x_BTHWC = _frames(x_conv_BTHWC, T_conv - 1, T_conv, runtime_shape=True)
                    else:
                        cache_x_BTHWC = ttnn.clone(x_conv_BTHWC[:, -1:, :, :, :])
                    x_conv_BTHWC = self.time_conv(
                        ttnn.concat(
                            [_frames(feat_cache[idx], T_cache - 1, T_cache, runtime_shape=runtime_shape), x_conv_BTHWC],
                            dim=1,
                            runtime_rows=runtime_shape,
                        ),
                        logical_h,
                        logical_w=logical_w,
                    )
                    feat_cache[idx] = cache_x_BTHWC
                    feat_idx[0] += 1
            else:
                # Full-T mode: the whole clip is encoded in one pass, so there is no feat_cache
                # to carry temporal context across chunks. Reproduce the cached path's arithmetic
                # in a single call: frame 0 passes through untouched (the cached path only stores
                # it and returns x unchanged on the first iteration), and frames 1..T-1 go through
                # the strided temporal conv with frame 0 supplying the real context frame -- the
                # same tensor the cached path would have prepended from feat_cache.
                #   cached : time_conv(concat([cache_last, chunk]))  -> len(chunk) // 2 per chunk
                #   full-T : time_conv(concat([frame0,     rest ]))  -> (T - 1) // 2 in one go
                # Without this branch the temporal conv never ran and latent T stayed at pixel T.
                T_conv = x_conv_BTHWC.shape[1]
                if T_conv > 2:
                    x_first_BTHWC = _frames(x_conv_BTHWC, 0, 1, runtime_shape=runtime_shape)
                    x_time_BTHWC = self.time_conv(x_conv_BTHWC, logical_h, logical_w=logical_w)
                    x_conv_BTHWC = ttnn.concat([x_first_BTHWC, x_time_BTHWC], dim=1, runtime_rows=runtime_shape)

        return x_conv_BTHWC, logical_h, logical_w


class WanUpBlock(Module):
    def __init__(
        self,
        *,
        in_dim: int,
        out_dim: int,
        num_res_blocks: int,
        upsample_mode: str | None = None,
        mesh_device: ttnn.MeshDevice,
        parallel_config: VaeHWParallelConfig,
        ccl_manager: CCLManager,
        dtype: ttnn.DataType = ttnn.bfloat16,
        res_dims: ConvDims = ConvDims(),
        tconv_dims: ConvDims = ConvDims(),
        spatial_dims: ConvDims = ConvDims(),
    ) -> None:
        super().__init__()

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_res_blocks = num_res_blocks
        self.upsample_mode = upsample_mode
        self.mesh_device = mesh_device
        self.ccl_manager = ccl_manager
        self.parallel_config = parallel_config

        assert upsample_mode in ["upsample2d", "upsample3d"] or upsample_mode is None

        resnets = ModuleList()
        current_dim = in_dim
        for _ in range(num_res_blocks + 1):
            resnets.append(
                WanResidualBlock(
                    in_dim=current_dim,
                    out_dim=out_dim,
                    mesh_device=mesh_device,
                    ccl_manager=ccl_manager,
                    parallel_config=parallel_config,
                    dtype=dtype,
                    conv_dims=res_dims,
                )
            )
            current_dim = out_dim
        self.resnets = resnets

        self.upsamplers = None
        if upsample_mode is not None:
            self.upsamplers = WanResample(
                dim=out_dim,
                mode=upsample_mode,
                mesh_device=mesh_device,
                ccl_manager=ccl_manager,
                parallel_config=parallel_config,
                dtype=dtype,
                tconv_dims=tconv_dims,
                spatial_dims=spatial_dims,
            )

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        rename_substate(state, "upsamplers.0", "upsamplers")

    def forward(
        self,
        x_BTHWC: ttnn.Tensor,
        logical_h: int,
        feat_cache: list[ttnn.Tensor] | None = None,
        feat_idx: list[int] = [0],
        logical_w: int = 0,
    ) -> tuple[ttnn.Tensor, int, int]:
        for resnet in self.resnets:
            x_res_BTHWC = resnet(x_BTHWC, logical_h, feat_cache, feat_idx, logical_w=logical_w)
            x_BTHWC = x_res_BTHWC
        if self.upsamplers is not None:
            runtime_shape = _runtime_shape(self)
            x_BTHWC = _to_layout(x_BTHWC, ttnn.ROW_MAJOR_LAYOUT, runtime_shape=runtime_shape)
            x_upsampled_BTHWC, logical_h, logical_w = self.upsamplers(
                x_BTHWC,
                logical_h,
                feat_cache,
                feat_idx,
                logical_w=logical_w,
            )
            x_BTHWC = _to_layout(x_upsampled_BTHWC, ttnn.TILE_LAYOUT, runtime_shape=runtime_shape)
        return x_BTHWC, logical_h, logical_w


class WanDecoder3d(Module):
    def __init__(
        self,
        *,
        dim: int = 128,
        z_dim: int = 4,
        dim_mult: Sequence[int] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        attn_scales=(),
        temperal_upsample: Sequence[bool] = (False, True, True),
        out_channels: int = 3,
        is_residual: bool = False,
        mesh_device: ttnn.MeshDevice,
        parallel_config: VaeHWParallelConfig,
        ccl_manager: CCLManager,
        dtype: ttnn.DataType = ttnn.bfloat16,
        sdpa_t_fracture_w_only: bool = False,
        height: int = 0,
        width: int = 0,
        t_chunk_size: int | None = None,
        cached: bool = False,
    ) -> None:
        super().__init__()

        assert not is_residual, "is_residual is not supported"
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_upsample = temperal_upsample
        self.mesh_device = mesh_device
        self.ccl_manager = ccl_manager
        self.parallel_config = parallel_config

        # channel counts per stage: [latent, up0, up1, up2, up3]
        channel_dims = [dim * u for u in [dim_mult[-1]] + dim_mult[::-1]]

        h_factor = parallel_config.height_parallel.factor
        w_factor = parallel_config.width_parallel.factor
        stage_hw, stage_t = compute_decoder_dims(
            height,
            width,
            h_factor,
            w_factor,
            t_chunk_size,
            temperal_upsample=temperal_upsample,
            num_stages=len(dim_mult) - 1,
            cached=cached,
        )

        # init block
        lat_h, lat_w = stage_hw[0]
        lat_dims = ConvDims(stage_t[0].T_res, lat_h, lat_w)
        self.conv_in = WanCausalConv3d(
            z_dim,
            channel_dims[0],
            kernel_size=3,
            padding=1,
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            parallel_config=parallel_config,
            dtype=dtype,
            conv_dims=lat_dims,
        )

        # middle blocks
        self.mid_block = WanMidBlock(
            dim=channel_dims[0],
            num_layers=1,
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            parallel_config=parallel_config,
            dtype=dtype,
            sdpa_t_fracture_w_only=sdpa_t_fracture_w_only,
            conv_dims=lat_dims,
        )

        # upsample blocks
        self.up_blocks = ModuleList()
        for i, (in_dim, out_dim) in enumerate(zip(channel_dims[:-1], channel_dims[1:])):
            # residual (+attention) blocks
            if i > 0 and not is_residual:
                # wan vae 2.1
                in_dim = in_dim // 2

            # determine if we need upsampling
            up_flag = i != len(dim_mult) - 1
            # determine upsampling mode, if not upsampling, set to None
            upsample_mode = None
            if up_flag and temperal_upsample[i]:
                upsample_mode = "upsample3d"
            elif up_flag:
                upsample_mode = "upsample2d"

            stage_h, stage_w = stage_hw[i]
            next_h, next_w = stage_hw[i + 1] if up_flag else (0, 0)
            T_res, T_tconv, T_spatial = stage_t[i]

            # Create and add the upsampling block
            # NOTE: Different codepath if is_residual. Not implemented yet.
            up_block = WanUpBlock(
                in_dim=in_dim,
                out_dim=out_dim,
                num_res_blocks=num_res_blocks,
                upsample_mode=upsample_mode,
                mesh_device=mesh_device,
                ccl_manager=ccl_manager,
                parallel_config=parallel_config,
                dtype=dtype,
                res_dims=ConvDims(T_res, stage_h, stage_w),
                tconv_dims=ConvDims(T_tconv, stage_h, stage_w),
                spatial_dims=ConvDims(T_spatial, next_h, next_w),
            )
            self.up_blocks.append(up_block)

        # output blocks
        full_h, full_w = stage_hw[-1]
        self.norm_out = RMSNorm(
            embedding_dim=out_dim,
            norm_eps=1e-12,
            norm_elementwise_affine=True,
            bias=False,
            mesh_device=mesh_device,
            dtype=dtype,
            fused_activation=ttnn.UnaryOpType.SILU,
        )
        self.conv_out = WanCausalConv3d(
            out_dim,
            out_channels,
            kernel_size=3,
            padding=1,
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            parallel_config=parallel_config,
            dtype=dtype,
            conv_dims=ConvDims(stage_t[-1].T_res, full_h, full_w),
        )

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        if "norm_out.gamma" in state:
            state["norm_out.weight"] = state.pop("norm_out.gamma").squeeze()

    def forward(
        self,
        x_BTHWC: ttnn.Tensor,
        logical_h: int,
        feat_cache: list[ttnn.Tensor] | None = None,
        feat_idx: list[int] = [0],
        first_chunk: bool = False,
        logical_w: int = 0,
    ) -> tuple[ttnn.Tensor, int, int]:
        # NOTE: first_chunk is not used. It would be needed for WanResidualUpBlock.
        runtime_shape = _runtime_shape(self)
        ## conv1
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x_BTHWC = _next_cache(x_BTHWC, feat_cache[idx], runtime_shape=runtime_shape)
            x_BTHWC = self.conv_in(x_BTHWC, logical_h, feat_cache[idx], logical_w=logical_w)
            feat_cache[idx] = cache_x_BTHWC
            feat_idx[0] += 1
        else:
            x_BTHWC = self.conv_in(x_BTHWC, logical_h, logical_w=logical_w)

        x_BTHWC = _to_layout(x_BTHWC, ttnn.TILE_LAYOUT, runtime_shape=runtime_shape)

        ## middle
        x_BTHWC = self.mid_block(x_BTHWC, logical_h, feat_cache, feat_idx, logical_w=logical_w)

        ## upsamples
        for _, up_block in enumerate(self.up_blocks):
            x_BTHWC, logical_h, logical_w = up_block(x_BTHWC, logical_h, feat_cache, feat_idx, logical_w=logical_w)

        ## head
        x_norm_tile_BTHWC = _rms_norm(self.norm_out, x_BTHWC, None, runtime_shape=runtime_shape)
        x_BTHWC = _to_layout(x_norm_tile_BTHWC, ttnn.ROW_MAJOR_LAYOUT, runtime_shape=runtime_shape)

        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x_BTHWC = _next_cache(x_BTHWC, feat_cache[idx], runtime_shape=runtime_shape)
            x_BTHWC = self.conv_out(x_BTHWC, logical_h, feat_cache[idx], logical_w=logical_w)
            feat_cache[idx] = cache_x_BTHWC
            feat_idx[0] += 1
        else:
            x_BTHWC = self.conv_out(x_BTHWC, logical_h, logical_w=logical_w)
        return x_BTHWC, logical_h, logical_w


class WanDecoder(Module):
    def __init__(
        self,
        *,
        base_dim: int = 96,
        decoder_base_dim: int | None = None,
        z_dim: int = 16,
        dim_mult: Sequence[int] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        attn_scales=(),
        temperal_downsample: Sequence[bool] = (False, True, True),
        latents_mean: Sequence[float] = (
            -0.7571,
            -0.7089,
            -0.9113,
            0.1075,
            -0.1745,
            0.9653,
            -0.1517,
            1.5508,
            0.4134,
            -0.0715,
            0.5517,
            -0.3632,
            -0.1922,
            -0.9497,
            0.2503,
            -0.2921,
        ),
        latents_std: Sequence[float] = (
            2.8184,
            1.4541,
            2.3275,
            2.6558,
            1.2196,
            1.7708,
            2.6052,
            2.0743,
            3.2687,
            2.1526,
            2.8652,
            1.5579,
            1.6382,
            1.1253,
            2.8251,
            1.9160,
        ),
        is_residual: bool = False,
        in_channels: int = 3,
        out_channels: int = 3,
        mesh_device: ttnn.MeshDevice,
        parallel_config: VaeHWParallelConfig,
        ccl_manager: CCLManager,
        dtype: ttnn.DataType = ttnn.bfloat16,
        sdpa_t_fracture_w_only: bool = False,
        height: int = 0,
        width: int = 0,
        t_chunk_size: int | None = None,
        cached: bool = False,
    ) -> None:
        super().__init__()

        assert not is_residual, "is_residual is not supported"
        self.z_dim = z_dim
        self.temperal_upsample = temperal_downsample[::-1]
        self.out_channels = out_channels
        decoder_base_dim = decoder_base_dim or base_dim

        self.mesh_device = mesh_device
        self.ccl_manager = ccl_manager
        self.parallel_config = parallel_config
        self.dtype = dtype

        # Linear for post_quant_conv
        self.post_quant_conv = Linear(
            in_features=aligned_channels(z_dim),
            out_features=aligned_channels(z_dim),
            mesh_device=mesh_device,
            dtype=dtype,
        )

        self.decoder = WanDecoder3d(
            dim=decoder_base_dim,
            z_dim=z_dim,
            dim_mult=dim_mult,
            num_res_blocks=num_res_blocks,
            attn_scales=attn_scales,
            temperal_upsample=self.temperal_upsample,
            out_channels=out_channels,
            is_residual=is_residual,
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            parallel_config=parallel_config,
            dtype=dtype,
            sdpa_t_fracture_w_only=sdpa_t_fracture_w_only,
            height=height,
            width=width,
            t_chunk_size=t_chunk_size,
            cached=cached,
        )

        self.cached_conv_count = count_convs(self.decoder)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        if "post_quant_conv.weight" in state and "post_quant_conv.bias" in state:
            state_sub = conv3d_to_linear_weight(pop_substate(state, "post_quant_conv"))
            state["post_quant_conv.weight"] = state_sub["weight"]
            state["post_quant_conv.bias"] = state_sub["bias"]

        pop_substate(state, "encoder")
        pop_substate(state, "quant_conv")

    def clear_cache(self):
        self._conv_idx = [0]
        self._feat_cache = [None] * self.cached_conv_count

    def prepare_input(self, latents):
        tt_latents_BTHWC = latents.permute(0, 2, 3, 4, 1)
        tt_latents_BTHWC = conv_pad_in_channels(tt_latents_BTHWC)
        tt_latents_BTHWC, logical_h = conv_pad_height(tt_latents_BTHWC, self.parallel_config.height_parallel.factor)
        tt_latents_BTHWC, logical_w = conv_pad_width(tt_latents_BTHWC, self.parallel_config.width_parallel.factor)
        return tt_latents_BTHWC, logical_h, logical_w

    def forward(
        self,
        z_BTHWC: ttnn.Tensor,
        logical_h: int,
        t_chunk_size: int | None = 1,
        logical_w: int = 0,
    ) -> tuple[ttnn.Tensor, int, int]:
        """
        t_chunk_size controls how the T dimension is processed:
            None  – full-T single pass, no caching (fastest, most memory)
            1     – one frame at a time with caching (slowest, least memory)
            N > 1 – N frames at a time with caching between chunks

        Returns the video as (B, C, T, H, W). With runtime_shape, returns (B, T, H, W, C), joined from
        the chunks of `forward_chunks`. Callers of `forward_chunks` read each chunk instead, so that no
        join builds programs.
        """
        assert t_chunk_size is None or t_chunk_size >= 1, f"t_chunk_size must be None or >= 1, got {t_chunk_size}"
        runtime_shape = _runtime_shape(self)
        B, T, H, W, C = z_BTHWC.shape
        if logical_w == 0:
            logical_w = W

        self.clear_cache()
        z_tile_BTHWC = _to_layout(z_BTHWC, ttnn.TILE_LAYOUT, runtime_shape=runtime_shape)
        x_tile_BTHWC = self.post_quant_conv(z_tile_BTHWC)
        x_BTHWC = _to_layout(x_tile_BTHWC, ttnn.ROW_MAJOR_LAYOUT, runtime_shape=runtime_shape)

        if runtime_shape:
            chunks = list(self.forward_chunks(z_BTHWC, logical_h, t_chunk_size=t_chunk_size, logical_w=logical_w))
            _, new_logical_h, new_logical_w = chunks[-1]
            output_BTHWC = _concat_frames([chunk for chunk, _, _ in chunks], runtime_shape=True)
            return (output_BTHWC, new_logical_h, new_logical_w)

        if t_chunk_size is None or t_chunk_size >= T:
            # No-cache full-T single-pass mode
            out_BTHWC, new_logical_h, new_logical_w = self.decoder(
                x_BTHWC,
                logical_h,
                feat_cache=None,
                feat_idx=None,
                logical_w=logical_w,
            )
            output_BCTHW = ttnn.permute(out_BTHWC, (0, 4, 1, 2, 3))
        else:
            output_BCTHW = None
            # Process frame 0 on its own first, then the remaining frames in groups of
            # t_chunk_size. This mirrors the reference decode loop (which feeds frame 0
            # alone with first_chunk=True before the rest) and the WanEncoder chunking.
            # It keeps every upsample3d "first chunk" (cache-empty) invocation at T=1, so
            # the temporal-doubling boundary matches frame-by-frame decoding for any
            # t_chunk_size. Feeding a T>1 first chunk would instead hit the "Rep" branch
            # and skip doubling the non-boundary frames, dropping output frames.
            chunk_bounds = [(0, 1)] + [(s, min(s + t_chunk_size, T)) for s in range(1, T, t_chunk_size)]
            for chunk_idx, (t_start, t_end) in enumerate(chunk_bounds):
                self._conv_idx = [0]
                out_BTHWC, new_logical_h, new_logical_w = self.decoder(
                    x_BTHWC[:, t_start:t_end, :, :, :],
                    logical_h,
                    feat_cache=self._feat_cache,
                    feat_idx=self._conv_idx,
                    logical_w=logical_w,
                )
                out_BCTHW = ttnn.permute(out_BTHWC, (0, 4, 1, 2, 3))
                if output_BCTHW is None:
                    output_BCTHW = out_BCTHW
                else:
                    output_BCTHW = ttnn.concat([output_BCTHW, out_BCTHW], dim=2)
            self.clear_cache()

        output_tile_BCTHW = ttnn.to_layout(output_BCTHW, ttnn.TILE_LAYOUT)
        output_BCTHW = ttnn.clamp(output_tile_BCTHW, min=-1.0, max=1.0)
        output_BCTHW = ttnn.to_layout(output_BCTHW, ttnn.ROW_MAJOR_LAYOUT)
        return (output_BCTHW, new_logical_h, new_logical_w)

    def forward_chunks(
        self, z_BTHWC: ttnn.Tensor, logical_h: int, *, t_chunk_size: int | None = 1, logical_w: int = 0
    ) -> Iterator[tuple[ttnn.Tensor, int, int]]:
        """`forward` with runtime_shape, one chunk of frames at a time. Yields each chunk's video as
        (B, T, H, W, C), clamped, with the logical height and width. A chunk's tensor stays valid while
        the next chunk decodes."""
        assert _runtime_shape(self), "forward_chunks needs runtime_shape"
        T, W = z_BTHWC.shape[1], z_BTHWC.shape[3]
        if logical_w == 0:
            logical_w = W

        self.clear_cache()
        z_tile_BTHWC = _to_layout(z_BTHWC, ttnn.TILE_LAYOUT, runtime_shape=True)
        x_tile_BTHWC = self.post_quant_conv(z_tile_BTHWC)
        x_BTHWC = _to_layout(x_tile_BTHWC, ttnn.ROW_MAJOR_LAYOUT, runtime_shape=True)
        if t_chunk_size is None:
            chunk_bounds = [(0, T)]
        else:
            # Frame 0 first, as in `forward`, also when the chunk size covers all frames: an uncached
            # pass over T == 2 frames doesn't double frame 1 in the upsamplers.
            chunk_bounds = [(0, 1)] + [(s, min(s + t_chunk_size, T)) for s in range(1, T, t_chunk_size)]
        for t_start, t_end in chunk_bounds:
            cached = len(chunk_bounds) > 1
            self._conv_idx = [0]
            out_BTHWC, new_logical_h, new_logical_w = self.decoder(
                _frames(x_BTHWC, t_start, t_end, runtime_shape=True),
                logical_h,
                feat_cache=self._feat_cache if cached else None,
                feat_idx=self._conv_idx if cached else None,
                logical_w=logical_w,
            )
            out_BTHWC = _to_layout(out_BTHWC, ttnn.TILE_LAYOUT, runtime_shape=True)
            out_BTHWC = ttnn.clamp(out_BTHWC, min=-1.0, max=1.0)
            yield _to_layout(out_BTHWC, ttnn.ROW_MAJOR_LAYOUT, runtime_shape=True), new_logical_h, new_logical_w
        self.clear_cache()
        _clear_w_masks(self)


class WanEncoder3D(Module):
    def __init__(
        self,
        in_channels: int = 3,
        dim=128,
        z_dim=4,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        attn_scales=[],
        temperal_downsample=[True, True, False],
        is_residual: bool = False,  # wan 2.2 vae use a residual downblock
        mesh_device=None,
        ccl_manager=None,
        parallel_config=None,
        dtype: ttnn.DataType = ttnn.bfloat16,
        height: int = 0,
        width: int = 0,
        encoder_t_chunk_size: int | None = None,
    ) -> None:
        super().__init__()

        assert not is_residual, "is_residual is not supported"
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_downsample = temperal_downsample
        self.mesh_device = mesh_device
        self.ccl_manager = ccl_manager
        self.parallel_config = parallel_config

        num_stages = len(dim_mult) - 1
        h_factor = parallel_config.height_parallel.factor
        w_factor = parallel_config.width_parallel.factor
        stage_hw, stage_t = compute_encoder_dims(
            height,
            width,
            h_factor,
            w_factor,
            encoder_t_chunk_size,
            temperal_downsample=temperal_downsample,
            num_stages=num_stages,
        )

        # dimensions
        dims = [dim * u for u in [1] + dim_mult]
        scale = 1.0

        # init block
        full_h, full_w = stage_hw[0]
        self.conv_in = WanCausalConv3d(
            in_channels,
            dims[0],
            kernel_size=3,
            padding=1,
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            parallel_config=parallel_config,
            dtype=dtype,
            conv_dims=ConvDims(stage_t[0].T_res, full_h, full_w),
        )

        # downsample blocks.
        self.down_blocks = ModuleList()
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            stage_h, stage_w = stage_hw[i]
            res_dims = ConvDims(stage_t[i].T_res, stage_h, stage_w)

            for _ in range(num_res_blocks):
                self.down_blocks.append(
                    WanResidualBlock(
                        in_dim=in_dim,
                        out_dim=out_dim,
                        mesh_device=mesh_device,
                        ccl_manager=ccl_manager,
                        parallel_config=parallel_config,
                        dtype=dtype,
                        conv_dims=res_dims,
                    )
                )
                if scale in attn_scales:
                    self.down_blocks.append(
                        WanAttentionBlock(
                            dim=out_dim,
                            mesh_device=mesh_device,
                            ccl_manager=ccl_manager,
                            parallel_config=parallel_config,
                            dtype=dtype,
                        )
                    )
                in_dim = out_dim

            # downsample block
            if i != len(dim_mult) - 1:
                mode = "downsample3d" if temperal_downsample[i] else "downsample2d"
                next_h, next_w = stage_hw[i + 1]
                self.down_blocks.append(
                    WanResample(
                        dim=out_dim,
                        mode=mode,
                        mesh_device=mesh_device,
                        ccl_manager=ccl_manager,
                        parallel_config=parallel_config,
                        dtype=dtype,
                        tconv_dims=ConvDims(stage_t[i].T_tconv, next_h, next_w),
                        spatial_dims=ConvDims(stage_t[i].T_spatial, stage_h, stage_w),
                    )
                )
                scale /= 2.0

        # middle blocks
        lat_h, lat_w = stage_hw[-1]
        lat_dims = ConvDims(stage_t[-1].T_res, lat_h, lat_w)
        self.mid_block = WanMidBlock(
            dim=out_dim,
            num_layers=1,
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            parallel_config=parallel_config,
            dtype=dtype,
            conv_dims=lat_dims,
        )

        # output blocks
        self.norm_out = RMSNorm(
            embedding_dim=out_dim,
            norm_eps=1e-12,
            norm_elementwise_affine=True,
            bias=False,
            mesh_device=mesh_device,
            dtype=dtype,
            fused_activation=ttnn.UnaryOpType.SILU,
        )
        self.conv_out = WanCausalConv3d(
            out_dim,
            z_dim,
            kernel_size=3,
            padding=1,
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            parallel_config=parallel_config,
            dtype=dtype,
            conv_dims=lat_dims,
        )

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        if "norm_out.gamma" in state:
            state["norm_out.weight"] = state.pop("norm_out.gamma").squeeze()

    def forward(
        self,
        x_BTHWC: ttnn.Tensor,
        logical_h: int,
        feat_cache: list[ttnn.Tensor] | None = None,
        feat_idx: list[int] = [0],
        logical_w: int = 0,
    ) -> tuple[ttnn.Tensor, int, int]:
        runtime_shape = _runtime_shape(self)
        ## conv1
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x_BTHWC = _next_cache(x_BTHWC, feat_cache[idx], runtime_shape=runtime_shape)
            x_BTHWC = self.conv_in(x_BTHWC, logical_h, feat_cache[idx], logical_w=logical_w)
            feat_cache[idx] = cache_x_BTHWC
            feat_idx[0] += 1
        else:
            x_BTHWC = self.conv_in(x_BTHWC, logical_h, logical_w=logical_w)

        x_BTHWC = _to_layout(x_BTHWC, ttnn.TILE_LAYOUT, runtime_shape=runtime_shape)

        ## downsamples
        for _, down_block in enumerate(self.down_blocks):
            if isinstance(down_block, WanResample):
                x_BTHWC = _to_layout(x_BTHWC, ttnn.ROW_MAJOR_LAYOUT, runtime_shape=runtime_shape)
                x_BTHWC, logical_h, logical_w = down_block(
                    x_BTHWC,
                    logical_h,
                    feat_cache,
                    feat_idx,
                    logical_w=logical_w,
                )
                x_BTHWC = _to_layout(x_BTHWC, ttnn.TILE_LAYOUT, runtime_shape=runtime_shape)
            elif isinstance(down_block, WanResidualBlock):
                x_BTHWC = down_block(x_BTHWC, logical_h, feat_cache, feat_idx, logical_w=logical_w)
            elif isinstance(down_block, WanAttentionBlock):
                x_BTHWC = down_block(x_BTHWC, logical_h, logical_w=logical_w)
            else:
                raise ValueError(f"Unsupported downblock type: {type(down_block)}")

        ## middle
        x_BTHWC = self.mid_block(x_BTHWC, logical_h, feat_cache, feat_idx, logical_w=logical_w)

        ## head
        x_silu_tile_BTHWC = _rms_norm(self.norm_out, x_BTHWC, None, runtime_shape=runtime_shape)
        x_BTHWC = _to_layout(x_silu_tile_BTHWC, ttnn.ROW_MAJOR_LAYOUT, runtime_shape=runtime_shape)

        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x_BTHWC = _next_cache(x_BTHWC, feat_cache[idx], runtime_shape=runtime_shape)
            x_BTHWC = self.conv_out(x_BTHWC, logical_h, feat_cache[idx], logical_w=logical_w)
            feat_cache[idx] = cache_x_BTHWC
            feat_idx[0] += 1
        else:
            x_BTHWC = self.conv_out(x_BTHWC, logical_h, logical_w=logical_w)
        return x_BTHWC, logical_h, logical_w


class WanEncoder(Module):
    def __init__(
        self,
        base_dim=96,
        in_channels: int = 3,
        z_dim=16,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        attn_scales=[],
        temperal_downsample=[False, True, True],
        is_residual: bool = False,
        mesh_device=None,
        ccl_manager=None,
        parallel_config=None,
        dtype: ttnn.DataType = ttnn.bfloat16,
        height: int = 0,
        width: int = 0,
        encoder_t_chunk_size: int | None = None,
        latents_mean: Sequence[float] | None = None,
        latents_std: Sequence[float] | None = None,
    ) -> None:
        super().__init__()

        self.z_dim = z_dim
        self.out_channels = z_dim * 2  # Mean and logvar

        if (latents_mean is None) != (latents_std is None):
            raise ValueError("latents_mean and latents_std must be given together")
        if latents_mean is not None:
            if len(latents_mean) != z_dim or len(latents_std) != z_dim:
                raise ValueError(
                    f"latents_mean/latents_std must have z_dim={z_dim} entries, "
                    f"got {len(latents_mean)}/{len(latents_std)}"
                )
            self._latents_mean = torch.tensor(latents_mean, dtype=torch.float32)
            self._latents_inv_std = 1.0 / torch.tensor(latents_std, dtype=torch.float32)
        else:
            self._latents_mean = None
            self._latents_inv_std = None

        self.encoder = WanEncoder3D(
            in_channels=in_channels,
            dim=base_dim,
            z_dim=self.out_channels,
            dim_mult=dim_mult,
            num_res_blocks=num_res_blocks,
            attn_scales=attn_scales,
            temperal_downsample=temperal_downsample,
            is_residual=is_residual,
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            parallel_config=parallel_config,
            dtype=dtype,
            height=height,
            width=width,
            encoder_t_chunk_size=encoder_t_chunk_size,
        )
        # Linear for quant_conv
        self.quant_conv = Linear(
            in_features=aligned_channels(self.out_channels),
            out_features=aligned_channels(self.out_channels),
            mesh_device=mesh_device,
            dtype=dtype,
        )
        self.cached_conv_count = count_convs(self.encoder)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        if "quant_conv.weight" in state and "quant_conv.bias" in state:
            state_sub = conv3d_to_linear_weight(pop_substate(state, "quant_conv"))
            weight, bias = state_sub["weight"], state_sub["bias"]
            if self._latents_mean is not None:
                weight, bias = self._fold_latent_norm(weight, bias)
            state["quant_conv.weight"] = weight
            state["quant_conv.bias"] = bias

        pop_substate(state, "decoder")
        pop_substate(state, "post_quant_conv")

    def _fold_latent_norm(self, weight: torch.Tensor, bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Fold ``(z - latents_mean) / latents_std`` into quant_conv.

        Both are per-output-channel affines on the same axis, so the composition is another
        affine and the encoder can emit normalized latents directly. Only the first ``z_dim``
        output rows are touched: the rest carry the logvar, which forward discards.

        ``weight`` is (padded_out, padded_in) here, before Linear transposes it.
        """
        scale = torch.ones(weight.shape[0], dtype=weight.dtype)
        shift = torch.zeros(bias.shape[0], dtype=bias.dtype)
        scale[: self.z_dim] = self._latents_inv_std.to(weight.dtype)
        shift[: self.z_dim] = (-self._latents_mean * self._latents_inv_std).to(bias.dtype)
        return weight * scale[:, None], bias * scale + shift

    def clear_cache(self):
        self._conv_idx = [0]
        self._feat_cache = [None] * self.cached_conv_count

    def forward(
        self,
        x_BTHWC: ttnn.Tensor,
        logical_h: int,
        encoder_t_chunk_size: int | None = 4,
        logical_w: int = 0,
    ) -> tuple[ttnn.Tensor, int, int]:
        """
        encoder_t_chunk_size controls how the T dimension is processed:
            chunk_size => None  - single pass over all T frames, no feat_cache (fastest, most
                                  memory). Temporal downsamples take their context frame
                                  straight from frame 0 instead of the cache, which is
                                  numerically equivalent to the chunked path.
            chunk_size => N     - process frame 0 alone, then cache it, then process in chunks consisting
                                  of (N - 1) frames from the input plus 1 from the cache; trailing
                                  (T-1) % N frames are dropped. This behavior is intended to match
                                  the reference  WAN encoder behavior.

        Returns the latents as (B, z_dim, T, H, W). With runtime_shape, returns (B, T, H, W, C) with all
        of quant_conv's padded channels. This skips a permute and a slice whose programs depend on the
        size; the caller permutes and trims on the host instead.
        """
        assert (
            encoder_t_chunk_size is None or encoder_t_chunk_size >= 4
        ), f"encoder_t_chunk_size must be None or >= 4, got {encoder_t_chunk_size}"
        runtime_shape = _runtime_shape(self)
        B, T, H, W, C = x_BTHWC.shape
        if logical_w == 0:
            logical_w = W
        logger.info(f"WanEncoder.forward: T={T}, encoder_t_chunk_size={encoder_t_chunk_size}")

        if encoder_t_chunk_size is None:
            output_BTHWC, new_logical_h, new_logical_w = self.encoder(
                x_BTHWC,
                logical_h,
                feat_cache=None,
                feat_idx=None,
                logical_w=logical_w,
            )
        else:
            self.clear_cache()
            output_BTHWC = None

            # Frame 0 alone (required by downsample3d cache initialization)
            self._conv_idx = [0]
            out_BTHWC, new_logical_h, new_logical_w = self.encoder(
                _frames(x_BTHWC, 0, 1, runtime_shape=runtime_shape),
                logical_h,
                feat_cache=self._feat_cache,
                feat_idx=self._conv_idx,
                logical_w=logical_w,
            )
            outputs = [out_BTHWC]

            # The intent here was to match the reference _encode loop in diffusers.AutoencoderKLWan.: frame 0 is
            # processed alone and cached (above), then iterate over groups of encoder_t_chunk_size (with 1 frame
            # in the chunk coming from the cache each time). Any trailing (T - 1) % chunk frames are dropped, because the
            # stride-2 downsample3d time_conv cannot form a valid temporal window from a partial tail.
            # NOTE: This change was proposed by Claude, so feel free to double check the validity. Also
            # if we no longer intend to match exactly the reference behavior we should revisit this algorithm.
            num_chunks = (T - 1) // encoder_t_chunk_size
            dropped = (T - 1) - num_chunks * encoder_t_chunk_size
            if dropped:
                logger.warning(
                    f"WanEncoder.forward: T={T} is not equal to 1 + k * encoder_t_chunk_size, where k is an integer representing a whole number of chunks (encoder_t_chunk_size={encoder_t_chunk_size})); "
                    f"dropping (T - 1) % encoder_t_chunk_size = {dropped} trailing frame(s)"
                )

            for i in range(num_chunks):
                self._conv_idx = [0]
                t_start = 1 + i * encoder_t_chunk_size
                t_end = t_start + encoder_t_chunk_size
                out_BTHWC, new_logical_h, new_logical_w = self.encoder(
                    _frames(x_BTHWC, t_start, t_end, runtime_shape=runtime_shape),
                    logical_h,
                    feat_cache=self._feat_cache,
                    feat_idx=self._conv_idx,
                    logical_w=logical_w,
                )
                if runtime_shape:
                    outputs.append(out_BTHWC)
                else:
                    outputs = [ttnn.concat([*outputs, out_BTHWC], dim=1)]

            self.clear_cache()
            output_BTHWC = _concat_frames(outputs, runtime_shape=runtime_shape)

        output_tile_BTHWC = _to_layout(output_BTHWC, ttnn.TILE_LAYOUT, runtime_shape=runtime_shape)
        output_tile_BTHWC = self.quant_conv(output_tile_BTHWC)
        output_BTHWC = _to_layout(output_tile_BTHWC, ttnn.ROW_MAJOR_LAYOUT, runtime_shape=runtime_shape)
        if runtime_shape:
            _clear_w_masks(self)
            return (output_BTHWC, new_logical_h, new_logical_w)
        # Permute to channel second expected by torch
        output_BCTHW = ttnn.permute(output_BTHWC, (0, 4, 1, 2, 3))
        # Trim padding on output channels. Already normalized by latents_mean/std when
        # those were given to __init__, since quant_conv absorbed them.
        output_BCTHW = output_BCTHW[:, : self.z_dim, :, :, :]  # Get the mean
        return (output_BCTHW, new_logical_h, new_logical_w)


def get_neighbor_pad_num_links(ccl_manager, input_tensor, dim):
    """
    Neighbor pad can use no more links than the product of the upper dimensions of the input tensor.
    """
    upper_dims = 1
    for i in range(dim):
        upper_dims *= input_tensor.shape[i]
    return min(upper_dims, ccl_manager.num_links)


class WanVAEDecoderAdapter:
    """Torch-in (BCTHW), torch-out (output_type-dependent) VAE decoder for the Wan VAE.

    Applies per-channel mean/std denormalize, runs the TT-NN decoder, and transfers the result to
    host with output_type-aware pre-fn / permute. The caller loads ``decoder`` with
    ``decoder_spec`` before ``decode``.
    """

    def __init__(
        self,
        *,
        checkpoint_name: str,
        parallel_config: VaeHWParallelConfig,
        ccl_manager: CCLManager,
        height: int,
        width: int,
        num_frames: int,
        vae_t_chunk_size: int | None,
        vae_dtype: ttnn.DataType = ttnn.bfloat16,
        sdpa_t_fracture_w_only: bool = False,
    ) -> None:
        self.device = ccl_manager.mesh_device
        self._parallel_config = parallel_config
        self._ccl_manager = ccl_manager
        self._checkpoint_name = checkpoint_name
        self._t_chunk_size = vae_t_chunk_size

        self._torch_vae = AutoencoderKLWan.from_pretrained(checkpoint_name, subfolder="vae", trust_remote_code=True)

        full_latent_T = (num_frames - 1) // 4 + 1
        decoder_t_chunk_size = full_latent_T if vae_t_chunk_size is None else vae_t_chunk_size

        self._decoder = WanDecoder(
            base_dim=self._torch_vae.config.base_dim,
            z_dim=self._torch_vae.config.z_dim,
            dim_mult=self._torch_vae.config.dim_mult,
            num_res_blocks=self._torch_vae.config.num_res_blocks,
            attn_scales=self._torch_vae.config.attn_scales,
            temperal_downsample=self._torch_vae.config.temperal_downsample,
            out_channels=self._torch_vae.config.out_channels,
            is_residual=self._torch_vae.config.is_residual,
            mesh_device=self.device,
            ccl_manager=ccl_manager,
            parallel_config=parallel_config,
            dtype=vae_dtype,
            sdpa_t_fracture_w_only=sdpa_t_fracture_w_only,
            height=height,
            width=width,
            t_chunk_size=decoder_t_chunk_size,
            cached=(vae_t_chunk_size is not None),
        )

        self._latents_mean = torch.tensor(self._torch_vae.config.latents_mean, dtype=self._torch_vae.dtype).view(
            1, self._torch_vae.config.z_dim, 1, 1, 1
        )
        self._latents_std = torch.tensor(self._torch_vae.config.latents_std, dtype=self._torch_vae.dtype).view(
            1, self._torch_vae.config.z_dim, 1, 1, 1
        )

    @property
    def config(self):
        return self._torch_vae.config

    @property
    def dtype(self):
        return self._torch_vae.dtype

    @property
    def decoder(self) -> WanDecoder:
        return self._decoder

    def torch_state_dict(self) -> dict[str, torch.Tensor]:
        return self._torch_vae.state_dict()

    @property
    def decoder_spec(self) -> dict:
        blocking_key = conv3d_blocking_hash(self._decoder)
        return {
            "model_name": os.path.basename(self._checkpoint_name),
            "subfolder": f"vae_{blocking_key}" if blocking_key else "vae",
            "parallel_config": self._parallel_config,
            "mesh_shape": tuple(self.device.shape),
            "mesh_device": self.device,
            "get_torch_state_dict": lambda: self._torch_vae.state_dict(),
        }

    @torch.no_grad()
    def decode(self, latents: torch.Tensor, *, output_type: str) -> torch.Tensor:
        latents = latents.to(self._torch_vae.dtype)
        latents = latents * self._latents_std + self._latents_mean

        tt_latents_BTHWC, logical_h, logical_w = self._decoder.prepare_input(latents)
        runtime_shape = _runtime_shape(self._decoder)
        tt_latents_BTHWC = typed_tensor_2dshard(
            tt_latents_BTHWC,
            self.device,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            shard_mapping={
                self._parallel_config.height_parallel.mesh_axis: 2,
                self._parallel_config.width_parallel.mesh_axis: 3,
            },
            dtype=self._decoder.dtype,
            # Convert on the host: the conversion to the decoder's dtype on the device would build
            # programs per size.
            on_host=runtime_shape,
        )
        if runtime_shape:
            tt_latents_BTHWC = ttnn.to_device(tt_latents_BTHWC, self.device)
            chunks = self._decoder.forward_chunks(
                tt_latents_BTHWC, logical_h, t_chunk_size=self._t_chunk_size, logical_w=logical_w
            )
            # The decoder yields (B, T, H, W, C) chunks. Convert each chunk on the device as it arrives,
            # and read them all once the last one is queued. Reading after each chunk would leave the
            # device idle during the read.
            converted = [(*self._video_for_host(chunk, output_type=output_type), h, w) for chunk, h, w in chunks]
            video_torch = torch.cat(
                [self._video_to_host(*args, output_type=output_type) for args in converted],
                dim=1 if output_type in ("np", "uint8") else 2,
            )
            ttnn.deallocate(tt_latents_BTHWC)
            return video_torch

        tt_video_BCTHW, new_logical_h, new_logical_w = self._decoder(
            tt_latents_BTHWC, logical_h, t_chunk_size=self._t_chunk_size, logical_w=logical_w
        )

        concat_dims = [None, None]
        concat_dims[self._parallel_config.height_parallel.mesh_axis] = 3
        concat_dims[self._parallel_config.width_parallel.mesh_axis] = 4
        d2h_permute = (0, 2, 3, 4, 1) if output_type in ("np", "uint8") else None

        if output_type == "uint8":
            pre_fn = float_to_uint8
        elif output_type == "np":
            pre_fn = float_to_unit_range
        else:
            pre_fn = None

        video_torch = fast_device_to_host(
            tt_video_BCTHW,
            self.device,
            concat_dims,
            ccl_manager=self._ccl_manager,
            pre_transfer_fn=pre_fn,
            permute=d2h_permute,
        )

        if d2h_permute is not None:
            # Output is (B, T, H, W, C) — trim height and width.
            return video_torch[:, :, :new_logical_h, :new_logical_w, :]
        # Output is (B, C, T, H, W) — trim height and width.
        return video_torch[:, :, :, :new_logical_h, :new_logical_w]

    def _video_to_host_btwhc(
        self, tt_video_BTHWC: ttnn.Tensor, logical_h: int, logical_w: int, *, output_type: str
    ) -> torch.Tensor:
        """Transfers a (B, T, H, W, C) video to the host for `decode`, using conversions that take the
        size at run time."""
        tt_video, B, T = self._video_for_host(tt_video_BTHWC, output_type=output_type)
        return self._video_to_host(tt_video, B, T, logical_h, logical_w, output_type=output_type)

    def _video_for_host(self, tt_video_BTHWC: ttnn.Tensor, *, output_type: str) -> tuple[ttnn.Tensor, int, int]:
        """Converts a (B, T, H, W, C) video for `output_type` on the device, using conversions that take
        the size at run time. These support up to rank 4, so it returns (B * T, H, W, C), plus B and T."""
        B, T, H, W, C = tt_video_BTHWC.shape
        padded = tuple(tt_video_BTHWC.padded_shape)
        tt_video = ttnn.reshape(tt_video_BTHWC, (B * T, H, W, C), (B * T, *padded[-3:]))
        if output_type == "uint8":
            tt_video = float_to_uint8(tt_video, runtime_shape=True)
        elif output_type == "np":
            tt_video = float_to_unit_range(tt_video, runtime_shape=True)
        return tt_video, B, T

    def _video_to_host(
        self, tt_video: ttnn.Tensor, B: int, T: int, logical_h: int, logical_w: int, *, output_type: str
    ) -> torch.Tensor:
        """Reads a video converted by `_video_for_host` to the host. Returns (B, T, H, W, C), or
        (B, C, T, H, W) for output types other than np and uint8."""
        concat_dims = [None, None]
        concat_dims[self._parallel_config.height_parallel.mesh_axis] = 1
        concat_dims[self._parallel_config.width_parallel.mesh_axis] = 2
        video_torch = fast_device_to_host(tt_video, self.device, concat_dims, ccl_manager=self._ccl_manager)
        video_torch = video_torch.reshape(B, T, *video_torch.shape[1:])[:, :, :logical_h, :logical_w, :]
        if output_type in ("np", "uint8"):
            return video_torch
        return video_torch.permute(0, 4, 1, 2, 3)
