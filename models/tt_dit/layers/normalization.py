# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from typing import ClassVar

import torch

import ttnn

from .linear import _apply_activation_fn
from .module import Module, Parameter

# Activations the fused distributed GroupNorm op can absorb into its output stage.
# Anything else is applied as a separate op, exactly like Linear's unfused activations.
_FUSABLE_GROUP_NORM_ACTIVATIONS = frozenset({"silu"})


class RMSNorm(Module):
    def __init__(
        self,
        embedding_dim,
        norm_eps=1e-5,
        norm_elementwise_affine=True,
        bias=True,
        mesh_device=None,
        dtype=ttnn.bfloat16,
        fused_activation=None,
    ):
        super().__init__()

        # https://github.com/tenstorrent/tt-metal/issues/31216
        assert embedding_dim % 32 == 0, "embedding_dim must be divisible by tile size"

        self.embedding_dim = embedding_dim
        self.norm_eps = norm_eps
        self.norm_elementwise_affine = norm_elementwise_affine
        self.mesh_device = mesh_device
        self.use_bias = norm_elementwise_affine and bias
        self.fused_activation = fused_activation

        if norm_elementwise_affine:
            self.weight = Parameter(total_shape=[1, embedding_dim], device=mesh_device, dtype=dtype)
            self.bias = Parameter(total_shape=[1, embedding_dim], device=mesh_device, dtype=dtype) if bias else None
        else:
            self.weight = None
            self.bias = None

    def forward(
        self,
        x: ttnn.Tensor,
        *,
        compute_kernel_config=None,
        program_config: ttnn.LayerNormDefaultProgramConfig | ttnn.LayerNormShardedMultiCoreProgramConfig | None = None,
        row_capacity: int | None = None,
    ) -> ttnn.Tensor:
        """`row_capacity` (largest row count of dim -2, a multiple of 32) selects a program that serves every
        row count up to it; its result is close to, not bit-identical with, the default one."""
        if row_capacity is not None:
            if program_config is not None:
                msg = "row_capacity takes no program_config"
                raise ValueError(msg)
            return self._forward_row_capacity(x, compute_kernel_config, row_capacity)
        return ttnn.experimental.dit_rms_norm_unary_fused(
            x,
            weight=self.weight.data if self.weight is not None else None,
            bias=self.bias.data if self.bias is not None else None,
            epsilon=self.norm_eps,
            program_config=program_config,
            compute_kernel_config=compute_kernel_config,
            activation=self.fused_activation,
        )

    def _forward_row_capacity(self, x: ttnn.Tensor, compute_kernel_config, row_capacity: int) -> ttnn.Tensor:
        if self.bias is not None or self.fused_activation is not None:
            msg = "row_capacity supports neither a bias nor a fused activation"
            raise ValueError(msg)
        shape = list(x.shape)
        folded = [1, math.prod(shape[:-2]), *shape[-2:]]
        # The fused distributed RMSNorm without a cluster axis normalizes each [1, batch, N, C] row locally.
        x = ttnn.experimental.dit_fused_distributed_rmsnorm(
            x if shape == folded else ttnn.reshape(x, folded),
            None,
            self.mesh_device,
            [],
            topology=ttnn.Topology.Linear,
            epsilon=self.norm_eps,
            weight=self.weight.data if self.weight is not None else None,
            compute_kernel_config=compute_kernel_config,
            row_capacity=row_capacity * folded[1],
        )
        return x if shape == folded else ttnn.reshape(x, shape)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        if "weight" in state:
            state["weight"] = state["weight"].unsqueeze(0)

        if "bias" in state:
            state["bias"] = state["bias"].unsqueeze(0)


class LayerNorm(Module):
    def __init__(
        self,
        embedding_dim,
        norm_eps=1e-5,
        norm_elementwise_affine=True,
        bias=True,
        mesh_device=None,
        use_row_major_workaround=False,  # Issue #20789
    ):
        super().__init__()

        assert embedding_dim % 32 == 0, "embedding_dim must be divisible by tile size"

        self.embedding_dim = embedding_dim
        self.norm_eps = norm_eps
        self.norm_elementwise_affine = norm_elementwise_affine
        self.mesh_device = mesh_device
        self.use_bias = norm_elementwise_affine and bias
        self.use_row_major_workaround = use_row_major_workaround

        self.compute_kernel_config = ttnn.init_device_compute_kernel_config(
            self.mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )

        shape = [embedding_dim // 32, 32] if use_row_major_workaround else [1, embedding_dim]
        layout = ttnn.ROW_MAJOR_LAYOUT if self.use_row_major_workaround else ttnn.TILE_LAYOUT

        self.weight = (
            Parameter(total_shape=shape, layout=layout, device=mesh_device)
            if norm_elementwise_affine or self.use_row_major_workaround
            else None
        )
        self.bias = Parameter(total_shape=shape, layout=layout, device=mesh_device) if self.use_bias else None
        self._reciprocals: ttnn.Tensor | None = None

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        weight = state.pop("weight", None)
        bias = state.pop("bias", None)

        # When using the row-major workaround, ensure that dummy weight/bias are created
        if self.use_row_major_workaround:
            assert self.norm_elementwise_affine == (weight is not None)
            assert self.use_bias == (bias is not None)

            if weight is None:
                weight = torch.ones(self.embedding_dim)
            if self.use_bias and bias is None:
                bias = torch.zeros(self.embedding_dim)

        if weight is not None:
            state["weight"] = weight.reshape(-1, 32) if self.use_row_major_workaround else weight.unsqueeze(0)

        if bias is not None:
            state["bias"] = bias.reshape(-1, 32) if self.use_row_major_workaround else bias.unsqueeze(0)

    def forward(self, x: ttnn.Tensor, *, row_capacity: int | None = None) -> ttnn.Tensor:
        """`row_capacity` (largest row count of dim -2, a multiple of 32) selects a program that serves every
        row count up to it; its result is close to, not bit-identical with, the default one."""
        if row_capacity is not None:
            return self._forward_row_capacity(x, row_capacity)
        return ttnn.layer_norm(
            x,
            weight=self.weight.data if self.weight is not None else None,
            bias=self.bias.data if self.bias is not None else None,
            epsilon=self.norm_eps,
            compute_kernel_config=self.compute_kernel_config,
        )

    def _forward_row_capacity(self, x: ttnn.Tensor, row_capacity: int) -> ttnn.Tensor:
        if self.use_row_major_workaround:
            msg = "row_capacity does not support the row-major workaround"
            raise ValueError(msg)
        shape = list(x.shape)
        folded = [1, math.prod(shape[:-2]), *shape[-2:]]
        if self._reciprocals is None:
            # [1/1 .. 1/width], which the fused op's Welford update reads instead of dividing per sample.
            recip = torch.tensor([1.0 / (i + 1) for i in range(self.embedding_dim)]).reshape(1, 1, 1, -1)
            self._reciprocals = ttnn.from_torch(
                recip,
                dtype=ttnn.float32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.mesh_device,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
            )
        # The fused distributed LayerNorm without a cluster axis normalizes each [1, batch, N, C] row locally.
        x = ttnn.experimental.dit_fused_distributed_layernorm(
            x if shape == folded else ttnn.reshape(x, folded),
            None,
            self.mesh_device,
            [],
            topology=ttnn.Topology.Linear,
            epsilon=self.norm_eps,
            weight=self.weight.data if self.weight is not None else None,
            bias=self.bias.data if self.bias is not None else None,
            compute_kernel_config=self.compute_kernel_config,
            reciprocals=self._reciprocals,
            row_capacity=row_capacity * folded[1],
        )
        return x if shape == folded else ttnn.reshape(x, shape)


class DistributedRMSNorm(Module):
    """
    Implements RMSNorm on an activation sharded on the reduction dimension.
    """

    def __init__(
        self,
        embedding_dim,
        norm_eps=1e-5,
        norm_elementwise_affine=True,
        bias=False,
        mesh_axis=0,
        mesh_device=None,
        ccl_manager=None,
        row_capacity=None,
    ):
        super().__init__()

        assert not bias, "bias is not supported for DistributedRMSNorm"
        self.embedding_dim = embedding_dim
        self.norm_eps = norm_eps
        self.norm_elementwise_affine = norm_elementwise_affine
        self.mesh_axis = mesh_axis
        self.mesh_device = mesh_device
        self.ccl_manager = ccl_manager
        self.mesh_width = tuple(mesh_device.shape)[mesh_axis]
        self.TILE_SIZE = 32
        # Largest per-device row count (batch * N, multiple of 32) one cached program and stats pool
        # serve; None keeps one per row count.
        self.row_capacity = row_capacity

        self.compute_kernel_config = ttnn.init_device_compute_kernel_config(
            self.mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )

        n = self.TILE_SIZE * self.mesh_width

        # https://github.com/tenstorrent/tt-metal/issues/31216
        assert embedding_dim % n == 0, "embedding_dim must be divisible by tile size times mesh width"

        self.weight = (
            Parameter(
                total_shape=[1, embedding_dim],
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                mesh_axes=[None, mesh_axis],
            )
            if norm_elementwise_affine
            else None
        )

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        if "weight" in state:
            state["weight"] = state["weight"].reshape(1, self.embedding_dim)

    def forward(
        self,
        x: ttnn.Tensor,
        num_heads_per_device=1,
        compute_kernel_config=None,
        rope_cos=None,
        rope_sin=None,
        trans_mat=None,
        dtype=None,
        dynamic_weight=None,
        dynamic_bias=None,
        per_head_norm=False,
        dynamic_weight_includes_static=False,
        dynamic_tile_row_map=None,
        row_capacity=None,
    ) -> ttnn.Tensor:
        # per_head_norm selects the normalization semantics when the activation is
        # head-split (num_heads_per_device > 1):
        #   True  -> RMSNorm INDEPENDENTLY over each head's head_dim (per-head QK-norm, e.g.
        #            Ideogram4). No cross-device all-gather (each head is device-local).
        #   False -> one RMSNorm over the FULL per-device row, then reshape to heads
        #            (WAN2.2 / LTX "norm before splitting heads").
        # The two are NOT equivalent. Default is whole-row (False); per-head models must opt
        # in with per_head_norm=True at the call site (e.g. the Ideogram4 QK-norm).
        expected_dim = self.embedding_dim // self.mesh_width
        if x.shape[-1] != expected_dim:
            msg = (
                f"last dimension of input tensor with shape {tuple(x.shape)} should match "
                f"embedding_dim / mesh_width = {expected_dim}"
            )
            raise ValueError(msg)

        # Effective affine weight: the static per-channel weight, optionally modulated by a
        # per-sample dynamic weight (e.g. an adaLN (1 + scale) factor), unless the caller already
        # folded the static weight into it (`dynamic_weight_includes_static`). Folding it in here
        # applies the modulation inside the fused op (fp32 internals) and removes the separate
        # elementwise scale op the caller would otherwise need. RMSNorm has no bias term.
        weight = self.weight.data if self.weight is not None else None
        if dynamic_weight is not None:
            if weight is None or dynamic_weight_includes_static:
                weight = dynamic_weight
            else:
                weight = ttnn.multiply(weight, dynamic_weight)
        weight_key = (weight.shape[-1], weight.dtype) if weight is not None else None
        if row_capacity is None:
            row_capacity = self.row_capacity
        # Folded per-device rows (batch * N, tile-padded) the stats buffer is sized for: the stats geometry
        # follows the padded tile rows, so an unpinned call keys on those, not on the logical rows.
        capacity = row_capacity if row_capacity is not None else x.padded_shape[-3] * x.padded_shape[-2]

        # dynamic_bias is the additive half of an adaLN modulation (the `shift`), folded into the same
        # fused op as the scale so the caller needs no separate elementwise add. The device op accepts
        # a per-token bias of shape [.., N, H] alongside a per-token weight; it requires a weight
        # whenever a bias is given. Unlike the weight it does not reach create_stats_buffer, because
        # only the weight can change the stats scratch geometry -- hence it is absent from the cache key.
        if dynamic_bias is not None and weight is None:
            msg = "dynamic_bias requires a weight: pass dynamic_weight or build the norm with affine=True"
            raise ValueError(msg)

        extra = {} if dynamic_tile_row_map is None else {"affine_tile_row_map": dynamic_tile_row_map}

        # Fused distributed RMSNorm device op (PRE sum-of-squares + fabric ring AG + POST
        # normalize, with optional fused RoPE / per-head norm).
        return ttnn.experimental.dit_fused_distributed_rmsnorm(
            x,
            self.mesh_axis,
            self.mesh_device,
            self.ccl_manager.get_ag_ping_pong_semaphore(self.mesh_axis),
            topology=self.ccl_manager.topology,
            persistent_output_buffer=self.ccl_manager.get_fused_norm_stats_buffer(
                # Everything that changes the stats-buffer geometry (width, row capacity, heads per
                # device, RoPE and weight presence/width), so modules never share a mismatched buffer.
                # A pinned capacity and a bare row count of the same size take different worker splits
                # (the op keys its program on both), so row_capacity itself sits next to the capacity.
                # per_head_norm changes the stats geometry (per-head reduces locally -> no
                # all-gather scratch), so it MUST be part of the key and forwarded to
                # create_stats_buffer (which returns None for the per-head/local path).
                (
                    "rms",
                    x.shape[-1],
                    row_capacity,
                    capacity,
                    num_heads_per_device,
                    per_head_norm,
                    rope_cos is not None,
                    weight_key,
                ),
                lambda: ttnn.experimental.dit_fused_distributed_rmsnorm_create_stats_buffer(
                    x,
                    self.mesh_axis,
                    self.mesh_device,
                    num_heads_per_device=num_heads_per_device,
                    per_head_norm=per_head_norm,
                    num_links=self.ccl_manager.num_links,
                    weight=weight,
                    transformation_mat=trans_mat,
                    rope_cos=rope_cos,
                    rope_sin=rope_sin,
                    row_capacity=row_capacity,
                ),
            ),
            epsilon=self.norm_eps,
            num_heads_per_device=num_heads_per_device,
            per_head_norm=per_head_norm,
            weight=weight,
            bias=dynamic_bias,
            compute_kernel_config=compute_kernel_config or self.compute_kernel_config,
            num_preferred_links=self.ccl_manager.num_links,  # must match create_stats_buffer above
            transformation_mat=trans_mat,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            dtype=dtype,
            row_capacity=row_capacity,
            **extra,
        )


class DistributedLayerNorm(Module):
    """
    Implements LayerNorm on an activation sharded on the reduction dimension.
    """

    # The fused-op reciprocal LUT depends only on (device, width_per_device), so it is shared
    # across DistributedLayerNorm instances of the same shape instead of each allocating its own.
    _fused_ln_recip_cache: ClassVar[dict[tuple[int, int], "ttnn.Tensor"]] = {}

    def __init__(
        self,
        embedding_dim,
        norm_eps=1e-5,
        norm_elementwise_affine=True,
        bias=True,
        mesh_axis=0,
        mesh_device=None,
        ccl_manager=None,
        row_capacity: int | None = None,
    ):
        super().__init__()

        self.embedding_dim = embedding_dim
        self.norm_eps = norm_eps
        self.norm_elementwise_affine = norm_elementwise_affine
        self.use_bias = norm_elementwise_affine and bias
        self.mesh_axis = mesh_axis
        self.mesh_device = mesh_device
        self.ccl_manager = ccl_manager
        self.mesh_width = tuple(mesh_device.shape)[mesh_axis]
        self.TILE_SIZE = 32
        # Largest per-device row count (batch * N, multiple of 32) one cached
        # program and stats buffer serve; None keeps one per input shape.
        self.row_capacity = row_capacity

        self.compute_kernel_config = ttnn.init_device_compute_kernel_config(
            self.mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )

        n = self.TILE_SIZE * self.mesh_width
        assert embedding_dim % n == 0, "embedding_dim must be divisible by tile size times mesh width"

        # Static affine weight/bias are TILE [1, embedding_dim] sharded on the reduction axis —
        # the broadcast layout the fused dit_fused_distributed_rmsnorm op consumes (per-device
        # [1, H/mesh_width]). adaLN passes dynamic weight/bias at forward instead.
        self.weight = (
            Parameter(
                total_shape=[1, embedding_dim], layout=ttnn.TILE_LAYOUT, mesh_axes=[None, mesh_axis], device=mesh_device
            )
            if self.norm_elementwise_affine
            else None
        )
        self.bias = (
            Parameter(
                total_shape=[1, embedding_dim], layout=ttnn.TILE_LAYOUT, mesh_axes=[None, mesh_axis], device=mesh_device
            )
            if self.use_bias
            else None
        )

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        weight = state.pop("weight", None)
        bias = state.pop("bias", None)
        assert (weight is not None) == self.norm_elementwise_affine
        assert (bias is not None) == self.use_bias

        # TILE [1, embedding_dim] sharded on the reduction axis (matches DistributedRMSNorm).
        if self.norm_elementwise_affine:
            state["weight"] = weight.reshape(1, self.embedding_dim)

        if self.use_bias:
            state["bias"] = bias.reshape(1, self.embedding_dim)

    def _ensure_fused_ln_recip(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """Lazy-allocate the row-major fp32 reciprocal LUT the fused op consumes.

        The fused op's reader NoC-reads a ROW_MAJOR [1,1,1,width_per_device] DRAM tensor
        holding [1/1..1/width] (replicated per device). Cached per (device, width).
        """
        width = self.embedding_dim // self.mesh_width
        key = (self.mesh_device.id(), width)
        cached = DistributedLayerNorm._fused_ln_recip_cache.get(key)
        if cached is not None:
            return cached
        recip = torch.tensor([1.0 / (i + 1) for i in range(width)], dtype=torch.float32).reshape(1, 1, 1, width)
        tensor = ttnn.from_torch(
            recip,
            dtype=ttnn.float32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh_device,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
        )
        DistributedLayerNorm._fused_ln_recip_cache[key] = tensor
        return tensor

    def forward(
        self, x: ttnn.Tensor, dynamic_weight=None, dynamic_bias=None, compute_kernel_config=None, dtype=None
    ) -> ttnn.Tensor:
        assert (dynamic_weight is None) == (
            dynamic_bias is None
        ), "dynamic_weight and dynamic_bias must be either both provided or both None"
        if dynamic_weight is not None:
            assert (
                not self.norm_elementwise_affine
            ), "Module must not have weight and bias parameters when dynamic_weight and dynamic_bias are provided"
            weight = dynamic_weight
            bias = dynamic_bias
        else:
            weight = self.weight.data if self.weight is not None else None
            bias = self.bias.data if self.bias is not None else None

        # A pinned capacity sizes the stats buffer, so every row count up to it
        # shares one; the input's width is in the key because it sets the stats
        # geometry too.
        row_capacity = self.row_capacity
        stats_key = ("ln", x.shape[-1], row_capacity) if row_capacity is not None else ("ln", tuple(x.shape))

        # Fused Welford LayerNorm device op. weight/bias (static or adaLN, bf16 or fp32) are
        # consumed natively in-op — fp32 affine keeps the modulation precision adaLN needs.
        return ttnn.experimental.dit_fused_distributed_layernorm(
            x,
            self.mesh_axis,
            self.mesh_device,
            self.ccl_manager.get_ag_ping_pong_semaphore(self.mesh_axis),
            topology=self.ccl_manager.topology,
            persistent_output_buffer=self.ccl_manager.get_fused_norm_stats_buffer(
                stats_key,
                lambda: ttnn.experimental.dit_fused_distributed_layernorm_create_stats_buffer(
                    x,
                    self.mesh_axis,
                    self.mesh_device,
                    num_links=self.ccl_manager.num_links,
                    row_capacity=row_capacity,
                ),
            ),
            epsilon=self.norm_eps,
            weight=weight,
            bias=bias,
            compute_kernel_config=compute_kernel_config or self.compute_kernel_config,
            num_preferred_links=self.ccl_manager.num_links,  # must match create_stats_buffer above
            dtype=dtype,
            reciprocals=self._ensure_fused_ln_recip(x),
            row_capacity=row_capacity,
        )


def dram_group_norm_core_grid(
    max_grid: ttnn.CoreGrid,
    *,
    num_channels: int,
    num_groups: int,
    num_virtual_cols: int,
    nhw: int,
    num_batches: int = 1,
) -> ttnn.CoreGrid | None:
    """Largest valid DRAM ``ttnn.group_norm`` core grid within ``max_grid``, or None if there is none.

    The op splits the channels of each core-grid row over ``num_virtual_cols`` cores, so a row of
    grid_x cores holds grid_x // num_virtual_cols virtual rows, and it splits Ht = nhw / 32 evenly
    over all (grid_x // num_virtual_cols) * grid_y virtual rows (``validate_dram_grid`` in
    groupnorm.cpp). A fixed grid is therefore not valid for every input: with 8 virtual columns an
    8x8 grid has 8 virtual rows, which does not divide Ht = 507.

    Unlike the op's own ``find_expected_dram_grid``, only grid widths that keep ``num_virtual_cols``
    are considered, because the weight, bias and mask are laid out for it. Grids with no idle
    columns (grid_x a multiple of ``num_virtual_cols``) rank first, then grids with more virtual
    rows (more cores working), then wider grids.
    """
    ht = nhw // ttnn.TILE_SIZE
    best = None
    best_rank = None
    for gx in range(1, max_grid.x + 1):
        width = ttnn.CoreGrid(x=gx, y=1)
        nvc = ttnn.operations.normalization.dram_group_norm_virtual_columns(width, num_channels, num_groups)
        if nvc != num_virtual_cols:
            continue
        virtual_rows_per_grid_row = gx // num_virtual_cols
        if virtual_rows_per_grid_row == 0:
            continue
        for gy in range(1, max_grid.y + 1):
            num_virtual_rows = virtual_rows_per_grid_row * gy
            if num_virtual_rows > ht or ht % num_virtual_rows != 0:
                continue
            # Every batch must contribute the same number of rows to each multicast group.
            if num_virtual_rows >= num_batches and num_virtual_rows % num_batches != 0:
                continue
            no_idle_columns = gx % num_virtual_cols == 0
            rank = (no_idle_columns, num_virtual_rows, gx)
            if best_rank is None or rank > best_rank:
                best, best_rank = ttnn.CoreGrid(x=gx, y=gy), rank
    return best


def bounded_group_norm_out_blocks(norm: GroupNorm, batch: int, spatial: int, channels: int, max_block_rows: int) -> int:
    """num_out_blocks for ``norm`` on a [batch, spatial, channels] input: -1 (the op's auto choice) unless that leaves
    more than ``max_block_rows`` tile rows per block, else the smallest divisor of the per-core block height that
    does not."""
    grid = norm._op_core_grid(batch, spatial)
    virtual_rows = (grid.x // norm.num_virtual_cols) * grid.y
    block_h = batch * math.ceil(spatial / ttnn.TILE_SIZE) // virtual_rows
    target = max(
        1, spatial * channels // (256 * 256 * (grid.x // norm.num_virtual_cols) * norm.num_virtual_cols * grid.y)
    )
    auto = 1
    while auto < target and auto < 256:
        auto <<= 1
    if block_h <= max_block_rows * auto:
        return -1
    low = max(auto, ttnn.core.divup(block_h, max_block_rows))
    return next(d for d in range(low, block_h + 1) if block_h % d == 0)


"""
Groupnorm that supports data parallel computation.
The number of channels and groups will be updated to match the distribution of the data across the mesh.
Set mesh_axis to None to disable data parallelism.
"""


class GroupNorm(Module):
    default_num_out_blocks = {
        # (Batch, Height, Width, Channels): num_out_blocks
    }  # overrides the num_out_blocks computed from the input shape.

    def __init__(
        self,
        num_channels: int,
        num_groups: int,
        *,
        eps: float = 1e-5,
        mesh_device: ttnn.MeshDevice,
        mesh_axis: int | None = None,
        core_grid: ttnn.CoreGrid | None = None,
        activation_fn: str | None = None,
        max_block_rows: int | None = None,
    ) -> None:
        """
        Args:
            num_channels: Number of channels in the input tensor.
            num_groups: Number of groups.
            eps: Epsilon value for numerical stability.
            mesh_device: The device to use.
            mesh_axis: The mesh axis to use for sharding.
            core_grid: The largest core grid to use. Inputs whose height this grid does not
                evenly divide run on the largest valid grid inside it.
            num_out_blocks: The number of output blocks to use.
            activation_fn: Applied after the norm. ``ttnn.group_norm`` cannot fuse one, so it
                always runs as a separate op here.
            max_block_rows: When set, the automatic num_out_blocks is raised so that no output block
                holds more tile rows than this (bounds the op's L1 circular buffers).
        """
        super().__init__()

        self.activation_fn = activation_fn
        self.max_block_rows = max_block_rows
        self.eps = eps
        self.mesh_device = mesh_device
        self.mesh_axis = mesh_axis
        self.num_devices = tuple(mesh_device.shape)[mesh_axis] if mesh_axis is not None else 1
        self.core_grid = core_grid or ttnn.CoreGrid(x=8, y=8)  # mesh_device.core_grid # Issue on 6U 8x9 grid

        assert num_channels % num_groups == 0, "num_channels must be divisible by num_groups"
        assert num_groups % self.num_devices == 0, "num_groups must be divisible by num_devices"

        num_local_channels = num_channels // self.num_devices
        num_padded_channels = math.ceil(num_local_channels / 32) * 32

        assert num_padded_channels % num_local_channels == 0, "padded channels must be divisible by channels"

        num_padded_groups = num_groups // self.num_devices * num_padded_channels // num_local_channels

        # The op derives num_virtual_cols from the width of the grid it runs on, which is
        # self.core_grid or a grid inside it, so the weight, bias and mask are laid out for that
        # width; forward() only picks grids that keep this value. For any grid at least 8 wide this
        # equals the value derived from the full device grid.
        self.num_virtual_cols = ttnn.operations.normalization.dram_group_norm_virtual_columns(
            self.core_grid, num_padded_channels, num_padded_groups
        )
        # (max grid x, max grid y, batch size, H*W) -> the grid the op runs on.
        self._op_core_grids: dict[tuple[int, int, int, int], ttnn.CoreGrid] = {}

        weight_shape = [
            self.num_devices,
            1,
            math.ceil(num_padded_channels // self.num_virtual_cols / 32) * self.num_virtual_cols,
            32,
        ]
        block_wt = ttnn.operations.normalization.find_max_tile_span(
            num_padded_channels, num_padded_channels // num_padded_groups, 32
        )
        mask_shape = [1, num_padded_groups, 32, 32 * block_wt]

        self.weight = Parameter(
            total_shape=weight_shape,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_axes=[mesh_axis, None, None, None],
            device=self.mesh_device,
        )
        self.bias = Parameter(
            total_shape=weight_shape,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_axes=[mesh_axis, None, None, None],
            device=self.mesh_device,
        )
        self.mask = Parameter(total_shape=mask_shape, device=self.mesh_device)

        self.num_local_channels = num_local_channels
        self.num_padded_channels = num_padded_channels
        self.num_padded_groups = num_padded_groups

    @classmethod
    def from_torch(
        cls,
        torch_ref: torch.nn.GroupNorm,
        *,
        mesh_device: ttnn.MeshDevice,
        mesh_axis: int | None = None,
        core_grid: ttnn.CoreGrid | None = None,
    ) -> GroupNorm:
        module = cls(
            num_channels=torch_ref.num_channels,
            num_groups=torch_ref.num_groups,
            eps=torch_ref.eps,
            mesh_device=mesh_device,
            mesh_axis=mesh_axis,
            core_grid=core_grid,
        )

        module.load_torch_state_dict(torch_ref.state_dict())
        return module

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        if "weight" in state:
            state["weight"] = self._prepare_param(state["weight"])
        if "bias" in state:
            state["bias"] = self._prepare_param(state["bias"])

        input_mask = ttnn.create_group_norm_input_mask(
            self.num_padded_channels, self.num_padded_groups, self.num_virtual_cols
        )
        state["mask"] = ttnn.to_torch(input_mask)

    def _prepare_param(self, param: torch.Tensor) -> torch.Tensor:
        expected_shape = (self.num_local_channels * self.num_devices,)
        assert param.shape == expected_shape, f"expected shape {expected_shape}, got {param.shape}"

        padding = self.num_padded_channels - self.num_local_channels
        params = [torch.nn.functional.pad(t, (0, padding)) for t in param.chunk(self.num_devices)]

        torch_sharded_lst = [
            ttnn.create_group_norm_weight_bias_rm(t, self.num_padded_channels, self.num_virtual_cols) for t in params
        ]
        return torch.cat(torch_sharded_lst, dim=0)

    def _op_core_grid(self, batch_size: int, spatial_size: int) -> ttnn.CoreGrid:
        """The grid the op runs on: the largest valid grid within self.core_grid for this input.

        self.core_grid is an upper bound that callers may narrow between calls, so it is part of
        the cache key.
        """
        key = (self.core_grid.x, self.core_grid.y, batch_size, spatial_size)
        op_core_grid = self._op_core_grids.get(key)
        if op_core_grid is None:
            op_core_grid = dram_group_norm_core_grid(
                self.core_grid,
                num_channels=self.num_padded_channels,
                num_groups=self.num_padded_groups,
                num_virtual_cols=self.num_virtual_cols,
                nhw=batch_size * math.ceil(spatial_size / ttnn.TILE_SIZE) * ttnn.TILE_SIZE,
                num_batches=batch_size,
            )
            if op_core_grid is None:
                raise ValueError(
                    f"GroupNorm: no core grid within {self.core_grid} with num_virtual_cols={self.num_virtual_cols} "
                    f"fits batch={batch_size}, H*W={spatial_size}, channels={self.num_padded_channels}"
                )
            self._op_core_grids[key] = op_core_grid
        return op_core_grid

    def forward(self, x: ttnn.Tensor, num_out_blocks=-1, compute_kernel_config=None) -> ttnn.Tensor:
        batch_size, height, width, channels = x.shape
        if num_out_blocks == -1 and self.max_block_rows is not None:
            num_out_blocks = bounded_group_norm_out_blocks(
                self, batch_size, height * width, channels, self.max_block_rows
            )
        x = x.reshape([batch_size, 1, width * height, channels])
        kwargs = dict(
            weight=self.weight.data,
            bias=self.bias.data,
            input_mask=self.mask.data,
            num_groups=self.num_padded_groups,
            epsilon=self.eps,
            core_grid=self._op_core_grid(batch_size, height * width),
            inplace=False,
            num_out_blocks=num_out_blocks,
            output_layout=ttnn.TILE_LAYOUT,
        )
        if compute_kernel_config is not None:
            kwargs["compute_kernel_config"] = compute_kernel_config
        x = ttnn.group_norm(x, **kwargs)
        x = x.reshape([batch_size, height, width, channels])

        return _apply_activation_fn(x, self.activation_fn)


class DistributedGroupNorm(Module):
    """GroupNorm with optional spatial stats all-gather on ``cluster_axis``.

    ``cluster_axis=None``: local ``GroupNorm`` (including channel ``mesh_axis`` TP).
    ``cluster_axis=int``: fused ``dit_fused_distributed_groupnorm``
    (PRE → fabric AG on that axis → POST). γ/β and the input mask use the same
    DRAM-packed row-major GroupNorm layout as ``ttnn.group_norm``, with
    ``num_virtual_cols == 1``. Optional ``mesh_axis`` still shards channels
    (whole groups per device); orthogonal to ``cluster_axis``. Per-device
    channel count must be divisible by 32.

    ``second_cluster_axis``: the input is also sharded spatially on this mesh axis. The op
    then merges the stats over both axes, so the activations need no gather.

    ``activation_fn`` (e.g. ``"silu"``) is applied after the norm. On the distributed path it
    is folded into the op's output stage, removing the separate activation op's full-tensor
    DRAM read/write; otherwise it runs as a separate op. Either way the caller gets
    ``activation(group_norm(x))`` and does not need to know which happened.
    """

    def __init__(
        self,
        num_channels: int,
        num_groups: int,
        *,
        eps: float = 1e-5,
        mesh_device: ttnn.MeshDevice,
        cluster_axis: int | None = None,
        mesh_axis: int | None = None,
        ccl_manager=None,
        core_grid: ttnn.CoreGrid | None = None,
        activation_fn: str | None = None,
        second_cluster_axis: int | None = None,
    ) -> None:
        super().__init__()

        assert num_channels % num_groups == 0, "num_channels must be divisible by num_groups"
        assert num_channels % 32 == 0, "num_channels must be divisible by tile size (fused v1)"
        assert second_cluster_axis is None or (
            cluster_axis is not None and second_cluster_axis != cluster_axis
        ), "second_cluster_axis needs cluster_axis and must differ from it"
        assert mesh_axis is None or mesh_axis not in (
            cluster_axis,
            second_cluster_axis,
        ), "the channel axis (mesh_axis) cannot also be a spatial axis whose stats are exchanged"

        # Consume the activation into the op when the fused path can absorb it; whatever is
        # left in self.activation_fn is applied separately by forward().
        self.activation_fn = activation_fn
        self.fused_activation = None
        if cluster_axis is not None and activation_fn in _FUSABLE_GROUP_NORM_ACTIVATIONS:
            self.fused_activation = activation_fn
            self.activation_fn = None

        self.num_channels = num_channels
        self.num_groups = num_groups
        self.eps = eps
        self.mesh_device = mesh_device
        self.cluster_axis = cluster_axis
        self.mesh_axis = mesh_axis
        self.ccl_manager = ccl_manager
        self.core_grid = core_grid or ttnn.CoreGrid(x=8, y=8)

        self.channel_devices = tuple(mesh_device.shape)[mesh_axis] if mesh_axis is not None else 1
        self.cluster_size = tuple(mesh_device.shape)[cluster_axis] if cluster_axis is not None else 1
        # A second axis of width 1 needs no exchange.
        if second_cluster_axis is not None and tuple(mesh_device.shape)[second_cluster_axis] == 1:
            second_cluster_axis = None
        # The op exchanges over cluster_axis first and needs it wider than 1.
        if second_cluster_axis is not None and self.cluster_size == 1:
            cluster_axis, second_cluster_axis = second_cluster_axis, None
            self.cluster_axis = cluster_axis
            self.cluster_size = tuple(mesh_device.shape)[cluster_axis]
        self.second_cluster_axis = second_cluster_axis
        assert num_groups % self.channel_devices == 0, "num_groups must be divisible by channel mesh width"

        if cluster_axis is not None and self.cluster_size > 1:
            assert ccl_manager is not None, "ccl_manager is required when cluster_axis width > 1"

        self.num_local_channels = num_channels // self.channel_devices
        self.num_local_groups = num_groups // self.channel_devices

        if cluster_axis is not None:
            assert (
                self.num_local_channels % 32 == 0
            ), f"fused path requires per-device C % 32 == 0, got {self.num_local_channels}"
            assert core_grid is None, (
                "core_grid is not supported on the fused path (cluster_axis is not None): "
                "dit_fused_distributed_groupnorm always uses the full compute grid"
            )

        if cluster_axis is None:
            # Existing GroupNorm path (packed γ/β/mask, channel TP).
            self.inner = GroupNorm(
                num_channels=num_channels,
                num_groups=num_groups,
                eps=eps,
                mesh_device=mesh_device,
                mesh_axis=mesh_axis,
                core_grid=self.core_grid,
            )
            self.weight = None
            self.bias = None
        else:
            # Fused path: reuses the welford GroupNorm kernels, so γ/β/mask are prepped exactly
            # like ttnn.group_norm (DRAM-packed RM γ/β + input_mask), but with a single worker
            # core per device (num_virtual_cols == 1).
            self.inner = None
            num_padded_channels = math.ceil(self.num_local_channels / 32) * 32
            assert num_padded_channels % self.num_local_channels == 0, "padded channels must divide channels"
            num_padded_groups = self.num_local_groups * (num_padded_channels // self.num_local_channels)
            self.num_virtual_cols = 1
            self.num_padded_channels = num_padded_channels
            self.num_padded_groups = num_padded_groups

            weight_shape = [
                self.channel_devices,
                1,
                math.ceil(num_padded_channels // self.num_virtual_cols / 32) * self.num_virtual_cols,
                32,
            ]
            block_wt = ttnn.operations.normalization.find_max_tile_span(
                num_padded_channels, num_padded_channels // num_padded_groups, 32
            )
            mask_shape = [1, num_padded_groups, 32, 32 * block_wt]

            self.weight = Parameter(
                total_shape=weight_shape,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_axes=[mesh_axis, None, None, None],
                device=mesh_device,
            )
            self.bias = Parameter(
                total_shape=weight_shape,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_axes=[mesh_axis, None, None, None],
                device=mesh_device,
            )
            self.mask = Parameter(total_shape=mask_shape, device=mesh_device)

    @classmethod
    def from_torch(
        cls,
        torch_ref: torch.nn.GroupNorm,
        *,
        mesh_device: ttnn.MeshDevice,
        cluster_axis: int | None = None,
        mesh_axis: int | None = None,
        ccl_manager=None,
        core_grid: ttnn.CoreGrid | None = None,
        activation_fn: str | None = None,
        second_cluster_axis: int | None = None,
    ) -> DistributedGroupNorm:
        module = cls(
            num_channels=torch_ref.num_channels,
            num_groups=torch_ref.num_groups,
            eps=torch_ref.eps,
            mesh_device=mesh_device,
            cluster_axis=cluster_axis,
            mesh_axis=mesh_axis,
            ccl_manager=ccl_manager,
            core_grid=core_grid,
            activation_fn=activation_fn,
            second_cluster_axis=second_cluster_axis,
        )
        module.load_torch_state_dict(torch_ref.state_dict())
        return module

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        if self.inner is not None:
            renamed = {f"inner.{k}": v for k, v in list(state.items())}
            state.clear()
            state.update(renamed)
            return
        if "weight" in state:
            state["weight"] = self._prepare_param(state["weight"])
        if "bias" in state:
            state["bias"] = self._prepare_param(state["bias"])
        input_mask = ttnn.create_group_norm_input_mask(
            self.num_padded_channels, self.num_padded_groups, self.num_virtual_cols
        )
        state["mask"] = ttnn.to_torch(input_mask)

    def _prepare_param(self, param: torch.Tensor) -> torch.Tensor:
        expected_shape = (self.num_local_channels * self.channel_devices,)
        assert param.shape == expected_shape, f"expected shape {expected_shape}, got {param.shape}"
        padding = self.num_padded_channels - self.num_local_channels
        params = [torch.nn.functional.pad(t, (0, padding)) for t in param.chunk(self.channel_devices)]
        torch_sharded_lst = [
            ttnn.create_group_norm_weight_bias_rm(t, self.num_padded_channels, self.num_virtual_cols) for t in params
        ]
        return torch.cat(torch_sharded_lst, dim=0)

    def forward(
        self, x: ttnn.Tensor, num_out_blocks=-1, compute_kernel_config=None, *, padded_to_real_ratio: float = 1.0
    ) -> ttnn.Tensor:
        """`padded_to_real_ratio` is for input whose spatial extent the caller
        padded with zeros: the padded / real element count over the whole mesh.
        The statistics then leave the zeros out. It needs the fused path."""
        if self.inner is not None:
            assert padded_to_real_ratio == 1.0, "padded_to_real_ratio needs the fused path (cluster_axis is not None)"
            out = self.inner.forward(x, num_out_blocks=num_out_blocks, compute_kernel_config=compute_kernel_config)
            return _apply_activation_fn(out, self.activation_fn)

        assert num_out_blocks == -1, (
            "num_out_blocks is not supported on the fused path (cluster_axis is not None): "
            "dit_fused_distributed_groupnorm derives its own block split"
        )

        batch_size, height, width, channels = x.shape
        assert (
            channels == self.num_local_channels
        ), f"last dim {channels} != num_local_channels {self.num_local_channels}"
        x4 = x.reshape([batch_size, 1, width * height, channels])

        semaphores = self.ccl_manager.get_ag_ping_pong_semaphore(self.cluster_axis) if self.cluster_size > 1 else []
        if self.second_cluster_axis is not None:
            # Peers on the second axis increment semaphore [1]. Taking it from
            # that axis's own pool keeps every semaphore in step with the ops of
            # the only devices that touch it.
            semaphores = [semaphores[0], self.ccl_manager.get_ag_ping_pong_semaphore(self.second_cluster_axis)[0]]
        persistent = None
        if self.cluster_size > 1:
            # The stats geometry follows the channels, the groups and the mesh
            # axes, not H * W, so a new image size reuses the buffer. The fused
            # activation does not change it either (it is applied after the AG,
            # on the output tile), so it is deliberately NOT part of the key.
            persistent = self.ccl_manager.get_fused_norm_stats_buffer(
                ("gn", channels, self.num_padded_groups, self.cluster_axis, self.second_cluster_axis),
                lambda: ttnn.experimental.dit_fused_distributed_groupnorm_create_stats_buffer(
                    x4,
                    self.num_padded_groups,
                    self.cluster_axis,
                    self.mesh_device,
                    second_cluster_axis=self.second_cluster_axis,
                ),
            )

        # Mirror GroupNorm.forward kwargs; cluster_axis / mesh / semaphore / topology
        # are the only distributed additions.
        out = ttnn.experimental.dit_fused_distributed_groupnorm(
            x4,
            num_groups=self.num_padded_groups,
            epsilon=self.eps,
            cluster_axis=self.cluster_axis,
            mesh_device=self.mesh_device,
            multi_device_global_semaphore=semaphores,
            topology=self.ccl_manager.topology if self.ccl_manager is not None else ttnn.Topology.Linear,
            input_mask=self.mask.data,
            weight=self.weight.data,
            bias=self.bias.data,
            persistent_output_buffer=persistent,
            compute_kernel_config=compute_kernel_config,
            activation=self.fused_activation,
            # The op exchanges over the second axis with the second of the two
            # semaphores.
            second_cluster_axis=self.second_cluster_axis,
            padded_to_real_ratio=padded_to_real_ratio,
        )
        out = out.reshape([batch_size, height, width, channels])
        # No-op when the activation was consumed into the op above.
        return _apply_activation_fn(out, self.activation_fn)


class GroupNorm3D(Module):
    """``torch.nn.GroupNorm(num_groups, num_channels)`` on a 5D BTHWC tensor, dims=3
    semantics (statistics pool over ``channels-in-group x T x H x W`` per batch).

    Routes through the DRAM-interleaved ``ttnn.group_norm``. The grid is pinned at
    construction from ``input_nhw``/``num_batches`` via
    ``determine_expected_group_norm_dram_grid_size`` (uniform multicast groups; avoids
    the mcast deadlock at small spatial sizes), so gamma/beta are static
    ``Parameter``s and round-trip through ``Module.save``/``load``.
    """

    def __init__(
        self,
        num_channels: int,
        num_groups: int,
        *,
        input_nhw: int,
        num_batches: int = 1,
        eps: float = 1e-5,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.bfloat16,
        use_welford: bool = True,
    ) -> None:
        super().__init__()
        assert num_channels % 32 == 0, "num_channels must be divisible by tile size"
        assert num_channels % num_groups == 0, "num_channels must be divisible by num_groups"

        self.num_channels = num_channels
        self.num_groups = num_groups
        self.eps = eps
        self.mesh_device = mesh_device
        self.dtype = dtype
        # Welford avoids the (E[x^2]-E[x]^2) precision loss when groups have nonzero mean.
        self.use_welford = use_welford
        self.input_nhw = input_nhw
        self.num_batches = num_batches

        self.core_grid = ttnn.determine_expected_group_norm_dram_grid_size(
            device=mesh_device,
            num_channels=num_channels,
            num_groups=num_groups,
            input_nhw=input_nhw,
            num_batches=num_batches,
        )
        self.num_virtual_cols = ttnn.operations.normalization.dram_group_norm_virtual_columns(
            self.core_grid, num_channels, num_groups
        )

        weight_shape = [1, 1, math.ceil(num_channels // self.num_virtual_cols / 32) * self.num_virtual_cols, 32]

        self.weight = Parameter(total_shape=weight_shape, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=dtype, device=mesh_device)
        self.bias = Parameter(total_shape=weight_shape, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=dtype, device=mesh_device)

    @classmethod
    def from_torch(
        cls,
        torch_ref: torch.nn.GroupNorm,
        *,
        input_nhw: int,
        num_batches: int = 1,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.bfloat16,
    ) -> GroupNorm3D:
        module = cls(
            num_channels=torch_ref.num_channels,
            num_groups=torch_ref.num_groups,
            input_nhw=input_nhw,
            num_batches=num_batches,
            eps=torch_ref.eps,
            mesh_device=mesh_device,
            dtype=dtype,
        )
        module.load_torch_state_dict(torch_ref.state_dict())
        return module

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        if "weight" in state:
            state["weight"] = ttnn.create_group_norm_weight_bias_rm(
                state["weight"], self.num_channels, self.num_virtual_cols
            )
        if "bias" in state:
            state["bias"] = ttnn.create_group_norm_weight_bias_rm(
                state["bias"], self.num_channels, self.num_virtual_cols
            )

    def forward(self, x_BTHWC: ttnn.Tensor) -> ttnn.Tensor:
        B, T, H, W, C = x_BTHWC.shape
        # dims=3: pool over (channels-in-group, T, H, W) — frames share one group statistic.
        THW = T * H * W
        assert B == self.num_batches and B * THW == self.input_nhw, (
            f"GroupNorm3D built for input_nhw={self.input_nhw}, num_batches={self.num_batches}; "
            f"got B={B}, T*H*W={THW}"
        )

        if x_BTHWC.layout != ttnn.ROW_MAJOR_LAYOUT:
            x_BTHWC = ttnn.to_layout(x_BTHWC, ttnn.ROW_MAJOR_LAYOUT)
        x = ttnn.tilize_with_zero_padding(ttnn.reshape(x_BTHWC, (B, 1, THW, C)), use_multicore=True)

        out = ttnn.group_norm(
            x,
            num_groups=self.num_groups,
            # -1 = built-in chunk heuristic. Default 1 (with pinned core_grid) overflows L1
            # at large gathered spatial.
            num_out_blocks=-1,
            weight=self.weight.data,
            bias=self.bias.data,
            epsilon=self.eps,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            output_layout=ttnn.TILE_LAYOUT,
            core_grid=self.core_grid,
            inplace=False,
            use_welford=self.use_welford,
        )

        out = ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)
        return ttnn.reshape(out, (B, T, H, W, C))
