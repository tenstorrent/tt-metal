# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""
Initialization and configuration helpers for MoE testing.

This module provides shared helper functions used across MoE tests including:
- Mesh configuration extraction (MeshConfig, extract_mesh_config)
- Configuration computation (compute_constants)
- Test input generation (initialize_test_inputs)
- Fabric configuration helpers (create_fabric_router_config)
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from loguru import logger
from tqdm import tqdm

import ttnn
from models.common.utility_functions import is_blackhole

# Fabric packet payload limits (conservative round values below hardware maximums).
MAX_PAYLOAD_SIZE_BH = 14 * 1024  # Blackhole hardware max ~15232 B
MAX_PAYLOAD_SIZE_WH = 7 * 1024  # Wormhole hardware max ~7616 B
FABRIC_ROUTING_INFO_BYTES = 64


def get_max_payload_size() -> int:
    """Return the arch-appropriate fabric payload size. Deferred to avoid probing hardware at import time."""
    return (MAX_PAYLOAD_SIZE_BH if is_blackhole() else MAX_PAYLOAD_SIZE_WH) + FABRIC_ROUTING_INFO_BYTES


@dataclass
class MeshConfig:
    """Mesh configuration extracted from mesh_device."""

    sp_axis: int
    dispatch_group_size: int
    num_dispatch_groups: int

    @property
    def tp_axis(self) -> int:
        return 1 - self.sp_axis


def extract_mesh_config(mesh_device, sp_axis: int = 0) -> MeshConfig:
    """
    Extract dispatch configuration from mesh device shape.

    The dispatch groups run along `sp_axis` (sequence parallel), one group per index of the other
    (TP / EP) axis:
      - dispatch_group_size = mesh extent along sp_axis
      - num_dispatch_groups = mesh extent along the other axis
    """
    assert sp_axis in (0, 1), f"sp_axis must be 0 or 1, got {sp_axis}"
    return MeshConfig(
        sp_axis=sp_axis,
        dispatch_group_size=mesh_device.shape[sp_axis],
        num_dispatch_groups=mesh_device.shape[1 - sp_axis],
    )


def ep_mesh_dims(sp_axis: int = 0) -> tuple[int, int]:
    """ShardTensor2dMesh / MeshComposerConfig dims for a tensor laid out (group, chip, ...).

    The chip-within-group dim goes on the SP mesh axis and the group dim on the other axis:
    (1, 0) for sp_axis=0, (0, 1) for sp_axis=1.
    """
    assert sp_axis in (0, 1), f"sp_axis must be 0 or 1, got {sp_axis}"
    return (1, 0) if sp_axis == 0 else (0, 1)


def mesh_shard_dims(dim: int, axis: int) -> tuple:
    """ShardTensor2dMesh dims that shard tensor dim ``dim`` over mesh axis ``axis`` and replicate over
    the other axis: (None, dim) for axis=1, (dim, None) for axis=0."""
    assert axis in (0, 1), f"axis must be 0 or 1, got {axis}"
    return (None, dim) if axis == 1 else (dim, None)


class ExpertMapping:
    """
    Encapsulates expert-to-device mapping logic for MoE weight distribution.

    All methods in this class must stay in sync - they implement the same underlying
    mapping between global expert indices and mesh device positions:

    - `get_global_expert_idx()`: Computes global expert index from (group, chip, local_expert)
    - `gather_weights_for_mesh_distribution()`: Gathers weights in mesh order using the above
    - `create_dispatch_table()`: Creates runtime dispatch table for token routing
    - `create_global_expert_idx_table()`: Builds a (group, chip, local_expert) -> global expert id lookup tensor
    - `get_weights_mesh_mapper()`: Returns mesh mapper with dims=(0, 1) for weight distribution

    The default layout is column-major: experts 0..N are placed in group 0, then N+1..2N in group 1, etc.
    Within each group, experts are distributed across chips sequentially.
    """

    @staticmethod
    def local_expert_count(num_routed_experts: int, num_devices: int) -> int:
        """Number of routed experts per chip when the mesh holds one copy of each expert."""
        count, remainder = divmod(num_routed_experts, num_devices)
        if remainder:
            raise ValueError(f"{num_routed_experts} routed experts do not divide over {num_devices} chips")
        return count

    @staticmethod
    def get_global_expert_idx(
        group: int,
        chip: int,
        local_expert: int,
        experts_per_chip: int,
        dispatch_group_size: int,
        num_dispatch_groups: int,
        is_col_major: bool = True,
    ) -> int:
        """
        Get global expert index for a given (group, chip, local_expert) position.

        Args:
            group: Dispatch group index (the mesh coordinate off the SP axis)
            chip: Chip index within dispatch group (the mesh coordinate along the SP axis)
            local_expert: Local expert index on the chip
            experts_per_chip: Number of experts per chip
            dispatch_group_size: Number of chips per dispatch group (mesh extent along the SP axis)
            num_dispatch_groups: Number of dispatch groups (mesh extent off the SP axis)
            is_col_major: If True, column-major (group-first): experts 0-N in group 0
                         If False, row-major (chip-first): experts interleaved across groups

        Returns:
            Global expert index
        """
        if is_col_major:
            device_idx = group * dispatch_group_size + chip
        else:
            device_idx = chip * num_dispatch_groups + group
        return device_idx * experts_per_chip + local_expert

    @staticmethod
    def compute_linearized_mesh_coord(
        logical_chip_id: int,
        dispatch_group_idx: int,
        num_dispatch_groups: int,
    ) -> int:
        """
        Convert logical chip ID to linearized mesh coordinate.

        The linearized coord encodes both the chip and dispatch group:
        linearized = logical_chip * num_dispatch_groups + dispatch_group_idx

        TorchCombineModule extracts:
        - dispatch_group = linearized % num_dispatch_groups
        - logical_chip = linearized // num_dispatch_groups

        Args:
            logical_chip_id: Chip index within dispatch group (corresponds to mesh row)
            dispatch_group_idx: Dispatch group index (corresponds to mesh column)
            num_dispatch_groups: Number of dispatch groups (mesh columns)

        Returns:
            Linearized mesh coordinate
        """
        return logical_chip_id * num_dispatch_groups + dispatch_group_idx

    @staticmethod
    def metadata_source_for_sp_axis(
        metadata: torch.Tensor,
        num_dispatch_groups: int,
        dispatch_group_size: int,
        sp_axis: int,
    ) -> torch.Tensor:
        """
        Re-encode the source field (metadata[..., 0]) of reference dispatch metadata as the device does.

        The reference writes `compute_linearized_mesh_coord`, which is the device's row-major mesh index
        only when SP runs along mesh rows. The dispatch op writes, and the combine op reads, the row-major
        index, so at sp_axis=1 (chip on the column, group on the row) it is group * dispatch_group_size +
        chip. Unfilled slots (negative) are left as they are. Returns `metadata` itself at sp_axis=0.
        """
        if sp_axis == 0:
            return metadata
        src = metadata[..., 0]
        chip, group = src // num_dispatch_groups, src % num_dispatch_groups
        out = metadata.clone()
        out[..., 0] = torch.where(src >= 0, group * dispatch_group_size + chip, src)
        return out

    @staticmethod
    def gather_weights_for_mesh_distribution(
        torch_weights: Sequence[dict],
        local_expert_idx: int,
        mesh_rows: int,
        mesh_cols: int,
        experts_per_chip: int,
        is_col_major: bool = True,
        sp_axis: int = 0,
    ) -> tuple[list, list, list]:
        """
        Gather gate/up/down weights for a local expert, ordered for mesh distribution.

        Uses row-major iteration (for row: for col:) to match `get_weights_mesh_mapper()`.
        The returned lists are ordered so that after stacking and reshaping to
        (mesh_rows, mesh_cols, ...), position [row, col] contains weights for the device
        at mesh position (row, col).

        Args:
            torch_weights: List of weight dicts indexed by global expert ID
            local_expert_idx: Local expert index on each chip (0 to experts_per_chip-1)
            mesh_rows: Number of mesh rows
            mesh_cols: Number of mesh cols
            experts_per_chip: Number of experts per chip
            is_col_major: Expert ordering (True=column-major, False=row-major)
            sp_axis: Mesh axis the dispatch groups run along. At 0 the chip within a group is the
                mesh row and the group is the column; at 1 they swap.

        Returns:
            (gate_weights, up_weights, down_weights) - each a list of tensors in mesh order
        """
        assert sp_axis in (0, 1), f"sp_axis must be 0 or 1, got {sp_axis}"
        gate_weights = []
        up_weights = []
        down_weights = []

        dispatch_group_size, num_dispatch_groups = (mesh_rows, mesh_cols) if sp_axis == 0 else (mesh_cols, mesh_rows)
        # Row-major iteration matches mesh mapper dims=(0, 1)
        for row in range(mesh_rows):
            for col in range(mesh_cols):
                group, chip = (col, row) if sp_axis == 0 else (row, col)
                global_idx = ExpertMapping.get_global_expert_idx(
                    group=group,
                    chip=chip,
                    local_expert=local_expert_idx,
                    experts_per_chip=experts_per_chip,
                    dispatch_group_size=dispatch_group_size,
                    num_dispatch_groups=num_dispatch_groups,
                    is_col_major=is_col_major,
                )
                expert = torch_weights[global_idx]
                gate_weights.append(expert["gate_proj"])
                up_weights.append(expert["up_proj"])
                down_weights.append(expert["down_proj"])

        return gate_weights, up_weights, down_weights

    @staticmethod
    def create_dispatch_table(
        num_routed_experts: int,
        dispatch_group_size: int,
        num_dispatch_groups: int = 1,
    ) -> torch.Tensor:
        """
        Create expert dispatch table mapping experts to destination chips in dispatch axis.

        This table translates expert ID to logical location of the expert in the dispatch axis.
        -1 means the expert is not present in that dispatch group and should be ignored.

        Each group owns a contiguous range of experts. Within that range,
        chip_id = (expert_id - group_start) // experts_per_chip, where
        experts_per_chip = num_routed_experts // (num_dispatch_groups * dispatch_group_size).

        Args:
            num_routed_experts: Total number of routed experts
            dispatch_group_size: Number of chips in each dispatch group
            num_dispatch_groups: Number of parallel dispatch groups

        Returns:
            expert_dispatch_table: Shape (num_dispatch_groups, num_routed_experts + 1)
                Values are logical chip IDs (0 to dispatch_group_size-1) or -1 if not present.
                The trailing sentinel column (index num_routed_experts) is always -1: padding-aware
                routing sentinel-marks padded tokens with expert id == num_routed_experts, so the
                dispatch reader's unguarded table[idx] lookup maps them to -1 (skip). masked_bincount
                only reads indices < num_routed_experts, so the extra column is harmless there.

        Example:
            # num_chips=8, dispatch_group_size=4, num_dispatch_groups=2, num_routed_experts=16
            # experts_per_group = 16/2 = 8, experts_per_chip = 8/4 = 2
            # Group 0 handles experts 0-7, Group 1 handles experts 8-15
            # chip_id = local_expert_id // 2 (local within each group)
            expert_dispatch_table = [
                [ 0, 0, 1, 1,  2, 2, 3, 3, -1,-1,-1,-1, -1,-1,-1,-1, -1], # group 0: experts 0-7 -> chips 0-3
                [-1,-1,-1,-1, -1,-1,-1,-1,  0, 0, 1, 1,  2, 2, 3, 3, -1], # group 1: experts 8-15 -> chips 0-3
            ]
        """
        # Each dispatch group handles a subset of experts, distributed across chips
        experts_per_group = num_routed_experts // num_dispatch_groups
        experts_per_chip = experts_per_group // dispatch_group_size  # Experts per chip within each group

        # Width is num_routed_experts + 1: the extra trailing column is the padding sentinel
        # (always -1). Padded tokens carry expert id == num_routed_experts and the dispatch reader
        # looks them up unguarded, so they map to -1 and are skipped.
        table = torch.full((num_dispatch_groups, num_routed_experts + 1), -1, dtype=torch.int32)
        for group in range(num_dispatch_groups):
            group_start = group * experts_per_group
            group_end = group_start + experts_per_group
            for expert_id in range(group_start, group_end):
                # Use local expert ID within the group to compute chip mapping
                local_expert_id = expert_id - group_start
                chip_id = local_expert_id // experts_per_chip
                table[group, expert_id] = chip_id

        logger.debug(f"[ExpertMapping.create_dispatch_table] OUTPUT: table.shape={table.shape}")
        return table

    @staticmethod
    def create_global_expert_idx_table(
        experts_per_chip: int,
        dispatch_group_size: int,
        num_dispatch_groups: int,
        is_col_major: bool = True,
    ) -> torch.Tensor:
        """
        Build a lookup tensor mapping mesh position (group, chip, local_expert) to
        global expert index, using `get_global_expert_idx` as the source of truth.

        Args:
            experts_per_chip: Number of experts per chip
            dispatch_group_size: Number of chips per dispatch group (mesh rows)
            num_dispatch_groups: Number of dispatch groups (mesh columns)
            is_col_major: Expert ordering (True=column-major, False=row-major)

        Returns:
            Tensor of shape (num_dispatch_groups, dispatch_group_size, experts_per_chip)
            where table[g, c, e] is the global expert id assigned to local_expert e
            on chip c of dispatch group g.
        """
        table = torch.zeros(
            (num_dispatch_groups, dispatch_group_size, experts_per_chip),
            dtype=torch.int32,
        )
        for group in range(num_dispatch_groups):
            for chip in range(dispatch_group_size):
                for local_expert in range(experts_per_chip):
                    table[group, chip, local_expert] = ExpertMapping.get_global_expert_idx(
                        group=group,
                        chip=chip,
                        local_expert=local_expert,
                        experts_per_chip=experts_per_chip,
                        dispatch_group_size=dispatch_group_size,
                        num_dispatch_groups=num_dispatch_groups,
                        is_col_major=is_col_major,
                    )

        logger.debug(f"[ExpertMapping.create_global_expert_idx_table] OUTPUT: table.shape={table.shape}")
        return table

    @staticmethod
    def get_weights_mesh_mapper(mesh_device):
        """
        Create mesh mapper for routed expert weight tensors.

        Each device gets its own unique expert weights, sharded across both mesh dimensions.
        The input tensor should have shape (mesh_rows, mesh_cols, in_features, out_features).

        This mapper uses dims=(0, 1) which means:
        - Tensor dim 0 is sharded across mesh rows
        - Tensor dim 1 is sharded across mesh cols
        - Device at mesh[row, col] receives tensor[row, col, :, :]

        Args:
            mesh_device: TTNN mesh device

        Returns:
            ShardTensor2dMesh mapper configured for routed expert weights
        """
        return ttnn.ShardTensor2dMesh(
            mesh_device,
            mesh_shape=mesh_device.shape,
            dims=(0, 1),  # Shard dim 0 across mesh rows, dim 1 across mesh cols
        )


def get_gate_outputs(
    indices: torch.Tensor,
    dispatch_group_size: int,
    num_routed_experts: int,
    experts_per_chip: int,
    seq_len_per_chip: int,
    num_experts_per_tok: int,
    expert_dispatch_table: torch.Tensor = None,
) -> tuple:
    """
    Compute dispatch offsets and token counts from router indices.

    This processes the gate/router output indices to determine:
    1. Where each token should be written in the dispatch buffer (offsets)
    2. How many tokens each expert receives (counter)

    All outputs are in sparse format per dispatch group: experts not belonging
    to a group are zeroed out.

    Args:
        indices: Expert indices tensor (dispatch_group_size, seq_len_per_chip, num_experts_per_tok).
            An entry equal to num_routed_experts marks a padded token and is not counted.
        dispatch_group_size: Number of chips in each dispatch group
        num_routed_experts: Total number of routed experts across all chips
        experts_per_chip: Number of experts per chip
        seq_len_per_chip: Sequence length per chip
        num_experts_per_tok: Number of experts each token routes to
        expert_dispatch_table: Expert to chip mapping table
            Shape: (num_dispatch_groups, num_routed_experts) or, with padding awareness,
            (num_dispatch_groups, num_routed_experts + 1) where the trailing sentinel column
            (index num_routed_experts, always -1) is ignored here. If None, computed internally.

    Returns:
        expert_offsets: Base offset for each expert from each chip (sparse per group)
            Shape: (num_dispatch_groups, dispatch_group_size, num_routed_experts)
        expert_token_counts: Total tokens per expert (sparse per group, replicated across dispatch_group_size)
            Shape: (num_dispatch_groups, dispatch_group_size, num_routed_experts)
        expert_region_offsets: Expert region component of expert_offsets — identical across
            the dispatch_group_size dimension. Equals expert_offsets minus the
            per-source-device local offset.
            Shape: (num_dispatch_groups, dispatch_group_size, num_routed_experts)
        expert_counter: Per-chip token counts for each expert (sparse per group).
            Shape: (num_dispatch_groups, dispatch_group_size, num_routed_experts)
    """
    num_dispatch_groups = num_routed_experts // experts_per_chip // dispatch_group_size

    # Build dispatch table if not provided
    if expert_dispatch_table is None:
        expert_dispatch_table = ExpertMapping.create_dispatch_table(
            num_routed_experts=num_routed_experts,
            dispatch_group_size=dispatch_group_size,
            num_dispatch_groups=num_dispatch_groups,
        )

    # Drop the padding sentinel column (index num_routed_experts, always -1) if present, so the
    # rest of the body operates at width num_routed_experts and matches expert_counter_dense.
    expert_dispatch_table = expert_dispatch_table[:, :num_routed_experts]

    # Count tokens per expert per chip (dense)
    expert_counter_dense = torch.zeros((dispatch_group_size, num_routed_experts), dtype=torch.int32)
    for chip in range(dispatch_group_size):
        for token in range(seq_len_per_chip):
            for topk_idx in range(num_experts_per_tok):
                routed_expert = indices[chip, token, topk_idx]
                # num_routed_experts marks a padded token, which goes to no expert.
                if routed_expert != num_routed_experts:
                    expert_counter_dense[chip, routed_expert] += 1

    # Create group masks from dispatch table: (num_dispatch_groups, 1, num_routed_experts)
    group_masks = (expert_dispatch_table >= 0).unsqueeze(1).to(torch.int32)

    # Sparse expert_counter: (num_dispatch_groups, dispatch_group_size, num_routed_experts)
    expert_counter = expert_counter_dense.unsqueeze(0).expand(num_dispatch_groups, -1, -1) * group_masks

    # Cumsum along dispatch_group_size (dim=1) per group
    cum_sum = torch.cumsum(expert_counter, dim=1)
    local_expert_offsets = torch.cat(
        [torch.zeros((num_dispatch_groups, 1, num_routed_experts), dtype=torch.int32), cum_sum[:, :-1, :]], dim=1
    )

    # Token counts: last row of cumsum, replicated across dispatch_group_size
    expert_token_counts = cum_sum[:, -1:, :].expand(-1, dispatch_group_size, -1).contiguous()

    # Partial cumsum along expert dimension (dim=-1)
    # Split num_routed_experts into (num_chips, experts_per_chip), cumsum within each chip
    # Pad each expert's count to TILE_SIZE so each expert starts at a tile boundary in the dispatch buffer
    aligned_token_counts = ((expert_token_counts + ttnn.TILE_SIZE - 1) // ttnn.TILE_SIZE) * ttnn.TILE_SIZE
    global_expert_offsets = torch.reshape(
        aligned_token_counts,
        (num_dispatch_groups, dispatch_group_size, num_routed_experts // experts_per_chip, experts_per_chip),
    )
    global_expert_offsets = torch.cumsum(global_expert_offsets, dim=-1)
    global_expert_offsets = torch.cat(
        [
            torch.zeros(
                (num_dispatch_groups, dispatch_group_size, num_routed_experts // experts_per_chip, 1), dtype=torch.int32
            ),
            global_expert_offsets[:, :, :, :-1],
        ],
        dim=-1,
    )
    global_expert_offsets = torch.reshape(
        global_expert_offsets,
        (num_dispatch_groups, dispatch_group_size, num_routed_experts),
    )
    # Snapshot expert region component (shared across source devices) before adding local offsets
    expert_region_offsets = global_expert_offsets.clone()
    global_expert_offsets += local_expert_offsets

    logger.debug(f"[get_gate_outputs] OUTPUT SHAPES:")
    logger.debug(f"  expert_counter.shape={expert_counter.shape}")
    logger.debug(f"  local_expert_offsets.shape={local_expert_offsets.shape}")
    logger.debug(f"  global_expert_offsets.shape={global_expert_offsets.shape}")
    logger.debug(f"  expert_region_offsets.shape={expert_region_offsets.shape}")
    logger.debug(f"  expert_token_counts.shape={expert_token_counts.shape}")
    return global_expert_offsets, expert_token_counts, expert_region_offsets, expert_counter


def compute_constants(
    seq_len_per_chip,
    num_routed_experts,
    num_experts_per_tok,
    num_devices,
    dispatch_group_size,
    dispatch_buffer_capacity_factor,
    experts_per_chip_override: int | None = None,
):
    """
    Compute derived constants for MoE configuration.

    Args:
        seq_len_per_chip: Sequence length per chip
        num_routed_experts: Total number of routed experts across all chips
        num_experts_per_tok: Number of experts each token is routed to
        num_devices: Number of devices across which experts are distributed
        dispatch_group_size: Number of devices in each dispatch group
        dispatch_buffer_capacity_factor: Multiplier for the flat dispatch
            buffer; callers must pick the smallest integer such that
            dgs*seq*factor is not smaller than the theoretical worst-case
            raw token count. The returned buffer also reserves the tile
            padding required by each local expert region.
        experts_per_chip_override: If not None, bypass the
            num_routed_experts // num_devices derivation and use this value.
            Required when simulating one Galaxy column on a single-column LB
            mesh: the table indexes 256 global expert IDs but only 8 of them
            physically live on each chip (not 256/8=32).

    Returns:
        experts_per_chip: Number of experts per chip
        metadata_len: Length of metadata per token
        max_dispatch_buffer_token_size: Total token capacity of the dispatch buffer
        max_dispatched_tokens_per_expert: Maximum tokens per expert
    """
    assert (
        seq_len_per_chip % ttnn.TILE_SIZE == 0
    ), f"seq_len_per_chip ({seq_len_per_chip}) must be a multiple of TILE_SIZE ({ttnn.TILE_SIZE})"
    assert dispatch_buffer_capacity_factor > 0, "dispatch_buffer_capacity_factor must be positive"

    if experts_per_chip_override is not None:
        assert (
            experts_per_chip_override > 0
        ), f"experts_per_chip_override must be positive, got {experts_per_chip_override}"
        experts_per_chip = experts_per_chip_override
    else:
        experts_per_chip = ExpertMapping.local_expert_count(num_routed_experts, num_devices)
    metadata_len = 3  # chip, token, topk_idx
    # TODO: For now, we are ignoring the num_experts_per_tok, but it will be needed once
    # we support replicated experts (See Issue #41293)
    max_dispatched_tokens_per_expert = dispatch_group_size * seq_len_per_chip
    raw_dispatch_buffer_token_capacity = max_dispatched_tokens_per_expert * dispatch_buffer_capacity_factor

    # `offset_cumsum` lays out each nonempty local expert in a TILE_SIZE-aligned
    # region. With a raw capacity of B tokens spread across E local experts,
    # the alignment overhead is at most (min(B, E) - 1) complete tiles: reserve
    # it here so dispatch, the routed FFN, and combine share a safe buffer size.
    max_active_local_experts = min(raw_dispatch_buffer_token_capacity, experts_per_chip)
    max_dispatch_buffer_token_size = raw_dispatch_buffer_token_capacity + ttnn.TILE_SIZE * (
        max_active_local_experts - 1
    )

    return experts_per_chip, metadata_len, max_dispatch_buffer_token_size, max_dispatched_tokens_per_expert


def initialize_test_inputs(
    dispatch_group_size: int,
    seq_len_per_chip: int,
    emb_dim: int,
    num_routed_experts: int,
    num_experts_per_tok: int,
    max_dispatched_tokens_per_expert: int,
    validate: bool = True,
    num_dispatch_groups: int = 1,
    skip_x_initialization: bool = False,
    seed: int = None,
):
    """
    Initialize test inputs (x, weights, indices) with random data.

    Args:
        dispatch_group_size: Number of chips in each dispatch group
        seq_len_per_chip: Sequence length per chip
        emb_dim: Embedding dimension
        num_routed_experts: Total number of routed experts across all chips
        num_experts_per_tok: Number of experts each token is routed to
        max_dispatched_tokens_per_expert: Maximum number of tokens per expert
        validate: Whether to validate expert activations
        num_dispatch_groups: Number of parallel dispatch groups

    Returns:
        x: Input tensor (dispatch_group_size, seq_len_per_chip, emb_dim)
        weights: Router weights (num_dispatch_groups, dispatch_group_size, seq_len_per_chip, num_experts_per_tok)
        indices: Expert indices (dispatch_group_size, seq_len_per_chip, num_experts_per_tok)
    """

    if seed is not None:
        torch.manual_seed(seed)

    input_shape = (dispatch_group_size, seq_len_per_chip, emb_dim)
    x = torch.randn(input_shape, dtype=torch.bfloat16) if not skip_x_initialization else None

    weights_shape = (dispatch_group_size, seq_len_per_chip, num_experts_per_tok)
    indices_shape = (dispatch_group_size, seq_len_per_chip, num_experts_per_tok)

    weights = torch.randn(weights_shape, dtype=torch.bfloat16)
    weights = torch.sigmoid(weights.float()).to(torch.bfloat16)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    indices = torch.randint(0, num_routed_experts, indices_shape, dtype=torch.int32)

    # Validate expert activations
    if validate:
        expert_activations = torch.zeros((num_routed_experts,), dtype=torch.int32)
        for c in range(indices.shape[0]):
            for t in range(indices.shape[1]):
                for k in range(indices.shape[2]):
                    expert_activations[indices[c, t, k]] += 1
        checksum = expert_activations.sum().item()
        logger.debug(f"{expert_activations.shape=}")
        assert (
            checksum == dispatch_group_size * seq_len_per_chip * num_experts_per_tok
        ), f"Expected checksum {dispatch_group_size * seq_len_per_chip * num_experts_per_tok}, got {checksum}"
        assert (
            expert_activations.max().item() <= max_dispatched_tokens_per_expert
        ), f"Expected max activations per expert to be <= {max_dispatched_tokens_per_expert}, got {expert_activations.max().item()}"

    logger.debug(f"[initialize_test_inputs] OUTPUT SHAPES:")
    logger.debug(f"  x.shape={x.shape if x is not None else None}")
    logger.debug(f"  weights.shape={weights.shape}")
    logger.debug(f"  indices.shape={indices.shape}")
    return x, weights, indices


def create_fabric_router_config(max_payload_size):
    """
    Helper to create FabricRouterConfig with custom max payload size.

    Args:
        max_payload_size: Maximum packet payload size in bytes

    Returns:
        FabricRouterConfig configured with the specified payload size
    """
    config = ttnn._ttnn.fabric.FabricRouterConfig()
    config.max_packet_payload_size_bytes = max_payload_size
    return config


def get_ep_mesh_mapper(mesh_device, sp_axis: int = 0):
    """
    Create mesh mapper for expert-parallel tensors laid out (num_dispatch_groups, dispatch_group_size, ...).

    Shards tensor dim 1 (dispatch_group_size) across the SP mesh axis and
    tensor dim 0 (num_dispatch_groups) across the other axis.
    """
    return ttnn.ShardTensor2dMesh(
        mesh_device,
        mesh_shape=mesh_device.shape,
        dims=ep_mesh_dims(sp_axis),
    )


def get_tp_mesh_composer(mesh_device, sp_axis: int = 0):
    """
    Create mesh composer for TP sharded tensors: sequence over the SP axis, embedding dim over the TP axis.
    """
    return ttnn.create_mesh_composer(
        mesh_device,
        ttnn.MeshComposerConfig(
            dims=[0, -1] if sp_axis == 0 else [-1, 0],
        ),
    )


def get_sp_mesh_composer(mesh_device, sp_axis: int = 0, concat_dim: int = 0):
    """
    Create mesh composer for tensors replicated across the TP axis.

    Composes along the SP axis only, concatenating the SP shards on tensor dim ``concat_dim`` and taking
    TP index 0 (the override shape spans the SP axis, so only one TP replica is read back).
    Use for gate outputs that are replicated across TP after all_reduce_async
    (e.g., logits, topk_indices, topk_weights), or with concat_dim=2 for a TP-replicated KV cache.
    """
    assert sp_axis in (0, 1), f"sp_axis must be 0 or 1, got {sp_axis}"
    # The size-1 TP axis concatenates nothing; it only needs a dim distinct from concat_dim.
    dims = [1 if concat_dim == 0 else 0] * 2
    dims[sp_axis] = concat_dim
    override = [1, 1]
    override[sp_axis] = mesh_device.shape[sp_axis]
    return ttnn.create_mesh_composer(mesh_device, ttnn.MeshComposerConfig(dims, ttnn.MeshShape(*override)))


def get_ep_mesh_composer(mesh_device, sp_axis: int = 0):
    """
    Create mesh composer for expert-parallel tensors.

    Composes tensor dim 1 from the SP mesh axis (dispatch_group_size),
    tensor dim 0 from the other axis (num_dispatch_groups).
    """
    return ttnn.create_mesh_composer(
        mesh_device,
        ttnn.MeshComposerConfig(dims=list(ep_mesh_dims(sp_axis))),
    )


def create_gate_weights(
    num_routed_experts: int,
    emb_dim: int,
    dtype: torch.dtype = torch.bfloat16,
    seed: int | None = None,
) -> dict:
    """
    Create random gate weights with proper scaling for stable sigmoid routing.

    Args:
        seed: When provided, weights are drawn from a local ``torch.Generator``
            seeded with this value, making the output a pure function of
            ``(num_routed_experts, emb_dim, dtype, seed)`` and independent of the
            global RNG state / call order. This is required when the result is
            persisted to a shape-keyed weight cache so that the cached tensor
            always matches the in-memory reference (see TtMoe cache builders).

    Returns dict matching MoEGate format:
        "weight": (n_routed_experts, dim)
        "e_score_correction_bias": (n_routed_experts,)
    """

    gen = torch.Generator().manual_seed(seed) if seed is not None else None
    weight = torch.randn(num_routed_experts, emb_dim, dtype=dtype, generator=gen)
    scale = 1.0 / (emb_dim**0.5)  # kaiming-like scale
    weight = weight * scale
    return {
        "weight": weight,
        "e_score_correction_bias": torch.randn(num_routed_experts, dtype=dtype, generator=gen) * 0.01,
    }


def create_torch_expert_weights(
    num_experts: int,
    emb_dim: int,
    hidden_dim: int,
    seed: int | None = None,
) -> list[dict]:
    """
    Create random weights for torch experts.

    Args:
        num_experts: Number of experts to create weights for
        emb_dim: Embedding dimension
        hidden_dim: Hidden/intermediate dimension
        seed: When provided, weights are drawn from a local ``torch.Generator``
            seeded with this value, making the output independent of the global
            RNG state / call order (required for stable shape-keyed weight caches).

    Returns:
        List of dicts with gate_proj, up_proj, down_proj per expert
    """
    gen = torch.Generator().manual_seed(seed) if seed is not None else None
    weights_list = []
    for _ in tqdm(range(num_experts), desc="Creating expert weights"):
        weights = {
            "gate_proj": torch.randn(hidden_dim, emb_dim, dtype=torch.float32, generator=gen) * 0.02,
            "up_proj": torch.randn(hidden_dim, emb_dim, dtype=torch.float32, generator=gen) * 0.02,
            "down_proj": torch.randn(emb_dim, hidden_dim, dtype=torch.float32, generator=gen) * 0.02,
        }
        weights_list.append(weights)
    return weights_list


def create_shared_expert_weights(
    emb_dim: int,
    hidden_dim: int,
    seed: int | None = None,
) -> dict:
    """
    Create random weights for shared expert in HF format.

    Args:
        emb_dim: Embedding dimension
        hidden_dim: Hidden/intermediate dimension
        seed: When provided, weights are drawn from a local ``torch.Generator``
            seeded with this value, making the output independent of the global
            RNG state / call order (required for stable shape-keyed weight caches).

    Returns:
        Dict with gate_proj, up_proj, down_proj in HF format (out_features, in_features)
    """
    gen = torch.Generator().manual_seed(seed) if seed is not None else None
    return {
        "gate_proj": torch.randn(hidden_dim, emb_dim, dtype=torch.float32, generator=gen) * 0.02,
        "up_proj": torch.randn(hidden_dim, emb_dim, dtype=torch.float32, generator=gen) * 0.02,
        "down_proj": torch.randn(emb_dim, hidden_dim, dtype=torch.float32, generator=gen) * 0.02,
    }


def create_latent_weights(
    emb_dim: int,
    routed_emb_dim: int,
    seed: int | None = None,
) -> dict:
    """
    Create random LatentMoE projection weights: emb_dim -> latent before dispatch, latent -> emb_dim
    after the reduce.

    Args:
        emb_dim: Model embedding dimension
        routed_emb_dim: Latent (routed-side) dimension the experts run at
        seed: When provided, weights are drawn from a local ``torch.Generator``
            seeded with this value, making the output independent of the global
            RNG state / call order (required for stable shape-keyed weight caches).

    Returns:
        Dict with down_proj (routed_emb_dim, emb_dim) and up_proj (emb_dim, routed_emb_dim) in HF
        format, plus norm (routed_emb_dim,). The norm gamma is drawn around 1.0 rather than set to
        ones, so a dropped or mis-sharded norm weight cannot pass as identity.
    """
    gen = torch.Generator().manual_seed(seed) if seed is not None else None
    return {
        "down_proj": torch.randn(routed_emb_dim, emb_dim, dtype=torch.float32, generator=gen) * 0.02,
        "up_proj": torch.randn(emb_dim, routed_emb_dim, dtype=torch.float32, generator=gen) * 0.02,
        "norm": 1.0 + torch.randn(routed_emb_dim, dtype=torch.float32, generator=gen) * 0.02,
    }
