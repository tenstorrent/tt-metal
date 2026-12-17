# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""
Initialization and configuration helpers for MoE testing.

This module provides shared helper functions used across MoE tests including:
- Mesh configuration extraction (MeshConfig, extract_mesh_config)
- Configuration computation (compute_constants)
- Test input generation (initialize_test_inputs, initialize_predictable_test_inputs)
- Fabric configuration helpers (create_fabric_router_config)
"""

from dataclasses import dataclass

import torch
from loguru import logger
from tqdm import tqdm

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology

# Fabric packet payload limits (conservative round values below hardware maximums).
MAX_PAYLOAD_SIZE_BH = 14 * 1024  # Blackhole hardware max ~15232 B
MAX_PAYLOAD_SIZE_WH = 7 * 1024  # Wormhole hardware max ~7616 B
CMB_FABRIC2D_ROUTING_INFO_BYTES = 64


def get_max_payload_size() -> int:
    """Return the arch-appropriate fabric payload size. Deferred to avoid probing hardware at import time."""
    return (MAX_PAYLOAD_SIZE_BH if is_blackhole() else MAX_PAYLOAD_SIZE_WH) + CMB_FABRIC2D_ROUTING_INFO_BYTES


def combine_overlap_payload_size(routed_emb_dim: int) -> int:
    """The fabric payload the routed expert / combine_fabric2d overlap needs: combine_fabric2d sends a bfloat16
    token that does not fit one packet as two halves, the routing tail riding on the second."""
    return routed_emb_dim + CMB_FABRIC2D_ROUTING_INFO_BYTES


def dispatch_fabric2d_packet_bytes(routed_emb_dim: int) -> int:
    """The fabric payload dispatch_fabric2d needs to send a whole bfloat16 token, padded to the 64 B DRAM
    alignment, with its routing tail in one packet."""
    token_page_bytes = -(-routed_emb_dim * 2 // 64) * 64
    return token_page_bytes + CMB_FABRIC2D_ROUTING_INFO_BYTES


def dispatch_fabric2d_min_payload_bytes(routed_emb_dim: int) -> int:
    """The smallest fabric payload dispatch_fabric2d runs with. Below dispatch_fabric2d_packet_bytes it sends each
    token as two packets, split at the 64 B-aligned half (first_packet_bytes in the kernel interface), the routing
    tail riding on the second."""
    token_page_bytes = -(-routed_emb_dim * 2 // 64) * 64
    first_packet = (token_page_bytes // 2) & ~63
    return max(first_packet, token_page_bytes - first_packet + CMB_FABRIC2D_ROUTING_INFO_BYTES)


def routed_expert_combine_overlap_enabled(model_cfg) -> bool:
    """Whether the model opts into TtMoe's routed expert / combine_fabric2d overlap. Off unless the config names
    ROUTED_EXPERT_COMBINE_OVERLAP = True (Kimi K2.7, GLM 5.3 and Mistral Small 4 today)."""
    return getattr(model_cfg, "ROUTED_EXPERT_COMBINE_OVERLAP", False)


def routed_expert_combine_overlap_arg(model_cfg):
    """TtMoe's overlap_routed_expert_with_combine for ``model_cfg``: None (on wherever it fits) for a model that
    opts in, False (the separate ops) for every other. Every TtMoe builder passes this, tests included, so a model
    is measured the way it runs."""
    return None if routed_expert_combine_overlap_enabled(model_cfg) else False


def moe_fabric2d_transport_enabled(model_cfg) -> bool:
    """Whether the model opts into TtMoe's fabric2d transport (dispatch_fabric2d / combine_fabric2d). Off unless the
    config names MOE_FABRIC2D_TRANSPORT = True (Kimi K2.7 and GLM 5.3 today)."""
    return getattr(model_cfg, "MOE_FABRIC2D_TRANSPORT", False)


def moe_fabric2d_split_tokens(model_cfg) -> bool:
    """Whether a model on the fabric2d transport opens its mesh with only the payload a split token needs, so
    dispatch_fabric2d sends each token as two half-size packets. Off unless the config names
    MOE_FABRIC2D_SPLIT_TOKENS = True; no config does today.

    Meant as a mitigation for the Blackhole fabric router hangs in #64573 (hangs #1 and #3), where routers writing
    a whole ~12 KB GLM 5.3 token into DRAM on NOC1 wedged the DRAM endpoint. Splitting costs dispatch_fabric2d
    ~2.5% at the GLM width and the GLM 5.3 prefill ~0-0.5% end to end."""
    return getattr(model_cfg, "MOE_FABRIC2D_SPLIT_TOKENS", False)


def moe_transport_arg(model_cfg):
    """TtMoe's moe_transport for ``model_cfg``: None (fabric2d wherever it fits) for a model that opts in, "direct"
    for every other."""
    return None if moe_fabric2d_transport_enabled(model_cfg) else "direct"


def moe_fabric_payload_size(model_cfg) -> int:
    """The fabric payload to open a mesh with for a model whose MoE is TtMoe.

    On Blackhole a model that opts into the overlap (routed_expert_combine_overlap_enabled) overlaps the routed
    expert with combine_fabric2d, so the mesh needs room for half a bf16 token plus combine's routing tail, and one
    that opts into the fabric2d transport (moe_fabric2d_transport_enabled) needs room for a whole routed token,
    which dispatch_fabric2d then sends in one packet, or for half of one if the model also opts into
    moe_fabric2d_split_tokens, in which case it sends two. Everywhere else the model's own FABRIC_PAYLOAD_SIZE stands. TtMoe
    reads the payload back to decide whether to use either, so a mesh opened any other way simply runs without
    them. No larger than needed: a larger max packet can leave the fabric routers fewer buffer slots, which every
    fabric op pays for. Deferred to avoid probing hardware at import time.
    """
    payload = model_cfg.FABRIC_PAYLOAD_SIZE
    if not is_blackhole():
        return payload
    if routed_expert_combine_overlap_enabled(model_cfg):
        payload = max(payload, combine_overlap_payload_size(model_cfg.EMB_SIZE))
    if moe_fabric2d_transport_enabled(model_cfg):
        routed_emb_dim = getattr(model_cfg, "ROUTED_EXPERT_HIDDEN_SIZE", None) or model_cfg.EMB_SIZE
        if moe_fabric2d_split_tokens(model_cfg):
            payload = max(payload, dispatch_fabric2d_min_payload_bytes(routed_emb_dim))
        else:
            payload = max(payload, dispatch_fabric2d_packet_bytes(routed_emb_dim))
    return payload


# Values of TtMoe's moe_transport: dispatch and combine (TtDispatchModule, TtCombineModule), or dispatch_fabric2d
# and combine_fabric2d (TtDispatch2dModule, TtCombine2dModule).
MOE_TRANSPORTS = ("direct", "fabric2d")
# Largest top-k dispatch_fabric2d accepts (validated in dispatch_fabric2d_device_operation.cpp).
# combine_fabric2d has no such limit.
DISPATCH_FABRIC2D_MAX_TOPK = 16


def fabric2d_setup_error(
    mesh_device, cluster_axis: int, emb_dim: int, op: str, num_experts_per_tok: int | None = None
) -> str | None:
    """Why `op` ("dispatch" or "combine", for dispatch_fabric2d or combine_fabric2d) cannot run on this mesh and
    fabric, or None if it can.

    Both ops send bf16 tokens one hop at a time around a ring on `cluster_axis`, and both check the ring size and
    the packet size when they launch. dispatch_fabric2d sends a whole token in one packet; combine_fabric2d splits
    one that does not fit into two halves. Whether the fabric came up with the ring wired needs a device tensor,
    so axis_wired_into_ring checks that separately. `num_experts_per_tok` is checked for dispatch only.
    """
    if op not in ("dispatch", "combine"):
        raise ValueError(f"op must be 'dispatch' or 'combine', got {op!r}")
    if op == "dispatch" and num_experts_per_tok is not None and num_experts_per_tok > DISPATCH_FABRIC2D_MAX_TOPK:
        return (
            f"dispatch_fabric2d supports top-k up to {DISPATCH_FABRIC2D_MAX_TOPK}, "
            f"got num_experts_per_tok={num_experts_per_tok}"
        )
    extent = mesh_device.shape[cluster_axis]
    # Even, because the ops split the traffic to the opposite chip across both directions.
    if extent < 4 or extent % 2 != 0:
        return (
            f"fabric2d dispatch/combine need an even ring of at least 4 chips on cluster_axis {cluster_axis}, "
            f"got {extent}"
        )
    fabric_config = ttnn.get_fabric_config(mesh_device)
    # FABRIC_1D_RING wraps axis 0 too, but the ops build 2D fabric routes, so it does not work.
    wraps = (
        fabric_config != ttnn.FabricConfig.FABRIC_1D_RING
        and per_axis_topology(fabric_config)[cluster_axis] == ttnn.Topology.Ring
    )
    if not wraps:
        return (
            f"fabric2d dispatch/combine need a 2D fabric that wraps cluster_axis {cluster_axis} into a ring, "
            f"got {fabric_config}"
        )
    if op == "dispatch":
        packet_bytes = dispatch_fabric2d_min_payload_bytes(emb_dim)
        what = f"dispatch_fabric2d sends a {emb_dim}-wide bf16 token as two halves at most"
    else:
        packet_bytes = combine_overlap_payload_size(emb_dim)
        what = f"combine_fabric2d sends a {emb_dim}-wide bf16 token as two halves at most"
    max_payload = ttnn.get_tt_fabric_max_payload_size_bytes()
    if max_payload < packet_bytes:
        return (
            f"{what}, the last with a {CMB_FABRIC2D_ROUTING_INFO_BYTES} B routing tail ({packet_bytes} B), but "
            f"the fabric max payload is {max_payload} B. Open the mesh with moe_fabric_payload_size for a model "
            f"that opts in, or raise it with create_fabric_router_config(max_payload_size=...) in device_params."
        )
    return None


def check_fabric2d_setup(
    mesh_device, cluster_axis: int, emb_dim: int, op: str, num_experts_per_tok: int | None = None
) -> None:
    """Raise ValueError if `op` cannot run on this mesh and fabric; see fabric2d_setup_error."""
    error = fabric2d_setup_error(mesh_device, cluster_axis, emb_dim, op, num_experts_per_tok)
    if error is not None:
        raise ValueError(error)


def axis_wired_into_ring(tensor, cluster_axis: int) -> bool:
    """Whether the fabric wired `cluster_axis` of the mesh `tensor` lives on into a ring.

    The fabric config alone does not say: auto-discovery falls back TORUS_XY -> TORUS_Y -> TORUS_X -> MESH behind a
    log warning when a wrap link is missing, and get_fabric_config() still reports the request. get_usable_topology
    keeps Ring exactly when the closing link of every line along the axis is wired, the check dispatch_fabric2d
    makes when it launches. combine_fabric2d does not check, and runs on such an axis unchecked.
    """
    return ttnn.get_usable_topology(tensor, ttnn.Topology.Ring, cluster_axis) == ttnn.Topology.Ring


def check_axis_wired_into_ring(tensor, cluster_axis: int) -> None:
    """Raise ValueError unless axis_wired_into_ring."""
    if not axis_wired_into_ring(tensor, cluster_axis):
        raise ValueError(
            f"fabric2d dispatch/combine need cluster_axis {cluster_axis} wired into a ring, but the fabric "
            f"{ttnn.get_fabric_config(tensor.device())} came up without a wrap link on that axis; "
            "check the wrap cabling"
        )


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
        torch_weights: list[dict],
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
                gate_weights.append(torch_weights[global_idx]["gate_proj"])
                up_weights.append(torch_weights[global_idx]["up_proj"])
                down_weights.append(torch_weights[global_idx]["down_proj"])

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

        The chip mapping uses the same formula as the kernel: chip_id = expert_id // experts_per_chip
        where experts_per_chip = num_routed_experts // dispatch_group_size.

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
                [ 0, 0, 1, 1,  2, 2, 3, 3, -1,-1,-1,-1, -1,-1,-1,-1], # group 0: experts 0-7 -> chips 0-3
                [-1,-1,-1,-1, -1,-1,-1,-1,  0, 0, 1, 1,  2, 2, 3, 3], # group 1: experts 8-15 -> chips 0-3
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
    emb_dim: int | None = None,
    fp8_scaled_input: bool = False,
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
        emb_dim: Embedding (hidden) dimension. Only required when fp8_scaled_input
            is True, to size the per-token fp32 scale tail in the metadata.
        fp8_scaled_input: If True, each token appends its emb_dim/128 fp32 scales
            (bit-cast int32) after the 3 routing fields, growing metadata_len.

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
    if fp8_scaled_input:
        # Each token appends its emb_dim/128 fp32 scales (bit-cast int32) after the 3 routing fields.
        assert emb_dim is not None, "emb_dim is required when fp8_scaled_input is True"
        metadata_len += emb_dim // 128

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


def initialize_predictable_test_inputs(
    dispatch_group_size: int,
    seq_len_per_chip: int,
    emb_dim: int,
    num_routed_experts: int,
    num_experts_per_tok: int,
    max_dispatched_tokens_per_expert: int,
    num_dispatch_groups: int = 1,
):
    """
    Initialize test inputs with predictable patterns for debugging.

    Pattern:
    - x: Simple sequential values starting from 0.0
    - weights: Sequential values per dispatch group
      - Group 0: [1, 2, 3, 4], Group 1: [5, 6, 7, 8], etc. (for num_experts_per_tok=4)
    - indices: Round-robin pattern cycling through experts

    This makes it easy to verify writes:
    - Token 0 -> experts [0, 1, 2, 3]
    - Token 1 -> experts [4, 5, 6, 7]
    - Token 2 -> experts [8, 9, 10, 11]
    - etc.

    Args:
        dispatch_group_size: Number of chips in each dispatch group
        seq_len_per_chip: Sequence length per chip
        emb_dim: Embedding dimension
        num_routed_experts: Total number of routed experts across all chips
        num_experts_per_tok: Number of experts each token is routed to
        max_dispatched_tokens_per_expert: Maximum number of tokens per expert (unused but kept for signature consistency)
        num_dispatch_groups: Number of parallel dispatch groups

    Returns:
        x: Input tensor (dispatch_group_size, seq_len_per_chip, emb_dim)
        weights: Router weights (num_dispatch_groups, dispatch_group_size, seq_len_per_chip, num_experts_per_tok)
        indices: Expert indices (dispatch_group_size, seq_len_per_chip, num_experts_per_tok)
    """
    input_shape = (dispatch_group_size, seq_len_per_chip, emb_dim)
    # Fill with sequential values: 0.0, 1.0, 2.0, ...
    x = torch.arange(dispatch_group_size * seq_len_per_chip * emb_dim, dtype=torch.float32).reshape(input_shape)
    x = x.to(torch.bfloat16)

    weights_shape = (dispatch_group_size, seq_len_per_chip, num_experts_per_tok)
    indices_shape = (dispatch_group_size, seq_len_per_chip, num_experts_per_tok)

    # Predictable weights: group 0 = [1,2,3,4], group 1 = [5,6,7,8], etc.
    weights = torch.zeros(weights_shape, dtype=torch.bfloat16)

    for k in range(num_experts_per_tok):
        weights[:, :, k] = float(num_experts_per_tok + k + 1)
    weights = weights / weights.sum(dim=-1, keepdim=True)  # Normalize so topk sums to 1

    # Round-robin indices pattern
    indices = torch.zeros(indices_shape, dtype=torch.int32)
    expert_idx = 0
    for chip in range(dispatch_group_size):
        for token in range(seq_len_per_chip):
            for k in range(num_experts_per_tok):
                if chip % 2 == 0:
                    indices[chip, token, k] = max(
                        0, expert_idx % (num_routed_experts) - 1
                    )  # max (0, x -1) to create a of unequal distribution
                else:
                    indices[chip, token, k] = (
                        num_routed_experts - 1 - (expert_idx % num_routed_experts)
                    )  # reverse order
                expert_idx += 1

    logger.debug(f"[initialize_predictable_test_inputs] OUTPUT SHAPES:")
    logger.debug(f"  x.shape={x.shape}")
    logger.debug(f"  weights.shape={weights.shape}")
    logger.debug(f"  indices.shape={indices.shape}")
    return x, weights, indices


def load_captured_routing(
    dispatch_group_size: int,
    seq_len_per_chip: int,
    num_routed_experts: int,
    num_experts_per_tok: int,
    layer: int,
    col: int,
    model: str,
    captured_indices_path: str = None,
):
    """Load real captured Galaxy gate indices, remapped to run one Galaxy column on LB 8x1.

    What the capture contains
    -------------------------
    `expert_routing.safetensors[expert_ids_layer_<L>]` holds one tensor per MoE layer
    of shape `(total_tokens=<chunk>, top_k=num_experts_per_tok)` int32, with values in `[0, num_routed_experts)`.
    Those are **Galaxy-global expert IDs**. We `view` it into the worker's expected
    `(dispatch_group_size=8, seq_len_per_chip=640, top_k=num_experts_per_tok)` layout.

    Galaxy 8x4 owns num_routed_experts experts split across 4 dispatch columns × 8 chips:

        offset = num_routed_experts / 4
        col 0:  expert IDs [  0,  offset), num_routed_experts/32 experts per chip (chip 0 = ids [0, num_routed_experts/32), chip 1 = [num_routed_experts/32, 2*num_routed_experts/32), ...)
        col 1:  expert IDs [ offset, 2*offset)
        col 2:  expert IDs [2*offset, 3*offset)
        col 3:  expert IDs [3*offset, 4*offset)

    LB 8x1 has only one column, 8 chips, num_routed_experts/32 experts/chip = num_routed_experts/4 physical experts.
    The LB combine kernel hard-codes `first_expert_id=0`, so every expert ID it
    sees in metadata must fit in `[0, num_routed_experts_per_col)` or be a
    skip-sentinel — anything in `[num_routed_experts_per_col, num_routed_experts)` would index past the per-chip
    `expert_token_counts` array and silently corrupt outputs.

    The remap
    ---------
    For a chosen Galaxy column `k`, we transform every captured value `v`:

        in-col routes (v in [k*num_routed_experts_per_col, (k+1)*num_routed_experts_per_col))   →  v - k*num_routed_experts_per_col      (shifts into [0, num_routed_experts_per_col))
        out-of-col routes (everything else)     →  num_routed_experts - 1           (sentinel)

    We then build the dispatch table.  `ExpertMapping.create_dispatch_table(num_routed_experts, 8, 4)`
    returns the full Galaxy 4-row table of shape `(4, num_routed_experts)`; we slice `[0:1]` to get a
    `(1, num_routed_experts)` tensor — one row, to match LB's single-col mesh.  The slice's contents:

        table[0,  0..num_routed_experts_per_col-1]   = [0,0,0,0,0,0,0,0, 1,1,...,1, ..., 7,7,7,7,7,7,7,7]   (chip ids 0..7, experts_per_chip = num_routed_experts/32 per chip)
        table[0, num_routed_experts_per_col..num_routed_experts-1]  = -1                                                    (kernel reads -1 → skip)
        table[0, num_routed_experts-1]      = -1                                                    (== sentinel target)

    The chip-assignment function `chip_id = local_id // experts_per_chip` is identical across every
    Galaxy column's row, so using row 0 against remapped (in-col-shifted) indices
    routes each expert to the same chip Galaxy would have:

        Galaxy expert 135 (col 2 local 7)  →  Galaxy table[2, 135] = chip 0
        After remap:        value becomes 7  →  LB table[0,   7]   = chip 0   (match)

    Out-of-col routes (sentinel num_routed_experts-1) hit `table[0, num_routed_experts-1] = -1` and the kernel skips
    them — preserving Galaxy col k's true per-col routing share 1:1 with no spurious
    work on the other X globals.

    Worked example: captured column k = 2
    -------------------------------------
    Symbols: E = experts_per_col = num_routed_experts // 4; G = dispatch_group_size = 8
    (chips per column); experts_per_chip = E // G (8 for dsv3, 12 for kimi26);
    sentinel = num_routed_experts - 1. Column k owns global IDs [k*E, (k+1)*E); the remap
    shifts an in-col pick v to v - k*E and sends everything else to the sentinel. Its chip
    is then (v - k*E) // experts_per_chip.

    dsv3 (num_routed_experts=256 → E=64, sentinel=255), one token's 8 picks::

        raw   :  [138, 147,  79,  30, 150, 120,  72, 154]
        in-col:  [ ✓,   ✓,   ✗,   ✗,   ✓,   ✗,   ✗,   ✓ ]    (col 2 range = [128, 192))
        remap :  [ 10,  19, 255, 255,  22, 255, 255,  26]    (out-of-col → sentinel 255)
        route :  [ch1, ch2, skip, skip, ch2, skip, skip, ch3]   (chip_id = remap_value // 8)

    kimi26 (num_routed_experts=384 → E=96, experts_per_chip=12, sentinel=383) is the same
    mechanic with a wider column: col 2 range = [192, 288); in-col pick 200 → 200-192 = 8
    → 8 // 12 = chip 0; out-of-col pick 138 → sentinel 383 → skip.

    Verification — Galaxy would have routed the dsv3 picks the same way via its own col-2 row::

        table[2, 138] = (138 - 128)//8 = chip 1   (same as our remapped 10 // 8)
        table[2, 147] = (147 - 128)//8 = chip 2   (same as our remapped 19 // 8)
        table[2,  79] = -1                         (col 1, Galaxy col 2 also skips)
        ...

    Args (beyond the existing shape/config args)
    ---------------------------------------------
        layer:                  int, MoE layer index (e.g. 27)
        col:                    int, Galaxy column [0, 4) to simulate
        model:                  str, model name ("dsv3", "kimi26", "glm53"); selects the per-model
                                capture file when captured_indices_path is unset
        captured_indices_path:  path to the capture safetensors; if falsy, falls back to
                                CODE_DEBUG_5K_CHUNKED / "expert_routing_MODELNAME.safetensors"

    Returns
    -------
    (indices, expert_dispatch_table) where:
        indices                 (dispatch_group_size, seq_len_per_chip, num_experts_per_tok)
                                int32, values in [0, experts_per_col) ∪ {num_routed_experts-1}.
        expert_dispatch_table   (1, num_routed_experts) int32 — col 0's row of the Galaxy 4-col
                                table, with chip IDs [0, 8) for [0, experts_per_col) and -1 elsewhere.
    """
    from pathlib import Path

    GALAXY_NUM_DISPATCH_GROUPS = 4

    if not 0 <= col < GALAXY_NUM_DISPATCH_GROUPS:
        raise ValueError(f"col must be in [0, {GALAXY_NUM_DISPATCH_GROUPS}), got {col}")

    if captured_indices_path:
        path = Path(captured_indices_path)
        # Capture file must be named expert_routing_<model>.safetensors; model comes from the
        # test_dispatch_combine_perf parametrization.
        expected = f"expert_routing_{model}.safetensors"
        if path.name != expected:
            raise ValueError(
                f"TT_DS_USE_CAPTURED_INDICES={path} does not match model={model!r} "
                f"(expected a file named {expected!r}). Point at the matching capture, "
                f"or unset the env var to use the per-model default."
            )
    else:
        # Lazy import: transformer_helpers imports from this module in places.
        from models.demos.deepseek_v3_d_p.utils.transformer_helpers import CODE_DEBUG_5K_CHUNKED

        # "kimi26" not "kimi27": https://github.com/tenstorrent/tt-metal/issues/54972
        if model not in {"dsv3", "kimi26", "glm53"}:
            raise ValueError(f"Unknown model {model!r}; expected one of dsv3, kimi26, glm53")

        # Keep naming in this convention in order for other models to be consistent.
        path = CODE_DEBUG_5K_CHUNKED / f"expert_routing_{model}.safetensors"
    if not path.exists():
        raise FileNotFoundError(
            f"Captured indices file not found at {path} (set TT_DS_USE_CAPTURED_INDICES to override)"
        )

    from safetensors import safe_open

    key = f"expert_ids_layer_{layer}"
    with safe_open(str(path), framework="pt") as f:
        available = list(f.keys())
        if key not in available:
            raise KeyError(f"Layer key {key!r} not in {path}. Available keys (first 5): {available[:5]}")
        flat = f.get_tensor(key)

    expected_numel = dispatch_group_size * seq_len_per_chip * num_experts_per_tok
    if flat.numel() != expected_numel:
        raise ValueError(
            f"Captured indices for layer {layer} have shape={tuple(flat.shape)} numel={flat.numel()}; "
            f"worker expects {expected_numel} "
            f"(dispatch_group_size={dispatch_group_size}, seq_len_per_chip={seq_len_per_chip}, "
            f"num_experts_per_tok={num_experts_per_tok})"
        )
    indices = flat.view(dispatch_group_size, seq_len_per_chip, num_experts_per_tok).to(torch.int32).contiguous()
    max_idx = int(indices.max().item())
    if max_idx >= num_routed_experts:
        raise ValueError(f"Captured indices contain expert ID {max_idx} >= num_routed_experts={num_routed_experts}")

    # Remap captured Galaxy-global expert IDs [0, num_routed_experts) → LB-local
    # [0, experts_per_col) ∪ {sentinel}. LB's combine kernel uses first_expert_id=0 on a
    # single-col mesh, so metadata expert IDs must fit in [0, num_routed_experts_per_col).
    # In-col routings get shifted to [0, experts_per_col); out-of-col routings get the
    # sentinel num_routed_experts-1 — the last dispatch-table column, which is always -1 in
    # col 0's table (it is above experts_per_col) → kernel skips, preserving the per-col
    # routing share 1:1 with Galaxy col k. It is model-dependent.
    experts_per_col = num_routed_experts // GALAXY_NUM_DISPATCH_GROUPS
    SENTINEL = num_routed_experts - 1
    in_col_mask = (indices >= col * experts_per_col) & (indices < (col + 1) * experts_per_col)
    in_col_share = in_col_mask.float().mean().item() * 100.0
    indices = torch.where(
        in_col_mask,
        indices - col * experts_per_col,
        torch.tensor(SENTINEL, dtype=indices.dtype),
    ).contiguous()

    # Always use col 0's row of the (4, num_routed_experts) Galaxy dispatch table — chip IDs [0, 8) for
    # experts [0, num_routed_experts_per_col), and -1 for [num_routed_experts_per_col, num_routed_experts). Combined with the remap above, this routes
    # in-col indices correctly and skips out-of-col (sentinel) ones.
    galaxy_table = ExpertMapping.create_dispatch_table(
        num_routed_experts=num_routed_experts,
        dispatch_group_size=dispatch_group_size,
        num_dispatch_groups=GALAXY_NUM_DISPATCH_GROUPS,
    )
    expert_dispatch_table = galaxy_table[0:1].contiguous()

    logger.info(
        f"[captured_routing] layer={layer} col={col} src={path}: "
        f"indices.shape={tuple(indices.shape)} in-col share={in_col_share:.1f}% "
        f"(remapped to [0, {experts_per_col}) ∪ {{{SENTINEL}}})  "
        f"expert_dispatch_table.shape={tuple(expert_dispatch_table.shape)}"
    )
    return indices, expert_dispatch_table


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


def get_dispatch_input_mesh_mapper(mesh_device, sp_axis: int):
    """
    Create mesh mapper for dispatch input tensors (x, weights, indices).

    These tensors are sharded across the SP axis and replicated across EP ranks: tensor dim 0
    (dispatch_group_size) goes on mesh axis `sp_axis`.

    Args:
        mesh_device: TTNN mesh device
        sp_axis: Sequence parallel axis (0 or 1)

    Returns:
        ShardTensor2dMesh mapper configured for dispatch inputs
    """
    return ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=mesh_device.shape, dims=mesh_shard_dims(0, sp_axis))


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


def get_expert_token_counts_mesh_mapper(mesh_device, sp_axis: int = 0):
    """
    Create mesh mapper for expert_token_counts tensor.

    Shape: [num_dispatch_groups, dispatch_group_size, num_routed_experts]

    Shards dimension 1 (dispatch_group_size) across the SP mesh axis and
    dimension 0 (num_dispatch_groups) across the other axis.
    Each device receives [1, 1, num_routed_experts].
    """
    return get_ep_mesh_mapper(mesh_device, sp_axis)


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


# HF key template for the MoE gate, per checkpoint family. ``{layer_idx}`` is substituted.
#
# DeepSeek-V3 and Kimi-K2.6/K2.7 nest the router under ``mlp.gate``. Kimi-K3 renames the MoE module
# to ``block_sparse_moe`` AND lives under a ``language_model.`` prefix (it is a multimodal
# checkpoint), so it needs its own template rather than a tweak to the default.
GATE_KEY_PREFIX_DEEPSEEK = "model.layers.{layer_idx}.mlp.gate."
GATE_KEY_PREFIX_KIMI_K3 = "language_model.model.layers.{layer_idx}.block_sparse_moe.gate."


def load_gate_weights_from_hf(
    model_id: str,
    layer_idx: int,
    dtype: torch.dtype = torch.bfloat16,
    key_prefix_template: str = GATE_KEY_PREFIX_DEEPSEEK,
) -> dict:
    """
    Load MoE gate (router) weights from a HuggingFace checkpoint.

    Only the gate is read, through a prefix-filtered ``safe_open``, so this is cheap even against a
    multi-terabyte checkpoint (Kimi-K3's gate is ~12.8 MB out of 1.5 TB) and it never touches the
    dequantization path -- the router is not in a quantized group in any supported checkpoint.

    Args:
        model_id: HuggingFace model ID or local checkpoint path
        layer_idx: Transformer layer index (must be an MoE layer, i.e. >= 3 for DeepSeek-V3)
        dtype: Target dtype for the returned weight AND for ``e_score_correction_bias``. The
            checkpoints store the bias as fp32, but it is downcast here on purpose: the device gate
            (``moe_grouped_topk``) requires a bf16 bias, so keeping it wider
            on the host would only put the reference and the device on different precisions at the
            top-k tie-break.
        key_prefix_template: HF key prefix with a ``{layer_idx}`` placeholder. Defaults to the
            DeepSeek/Kimi-K2.x layout; pass ``GATE_KEY_PREFIX_KIMI_K3`` for Kimi-K3.

    Returns dict matching MoEGate / ``create_gate_weights`` format:
        "weight": (n_routed_experts, dim) — HF convention
        "e_score_correction_bias": (n_routed_experts,)

    Raises:
        FileNotFoundError: If checkpoint files cannot be found
        KeyError: If the expected gate keys are missing (e.g. non-MoE layer)
    """
    from models.tt_transformers.tt.load_checkpoints import load_hf_state_dict_filtered

    prefix = key_prefix_template.format(layer_idx=layer_idx)
    state_dict = load_hf_state_dict_filtered(model_id, [prefix])

    weight_key = f"{prefix}weight"
    bias_key = f"{prefix}e_score_correction_bias"

    if weight_key not in state_dict:
        raise KeyError(f"Gate weight not found at {weight_key}. Layer {layer_idx} may not be an MoE layer.")
    if bias_key not in state_dict:
        raise KeyError(f"Gate bias not found at {bias_key}. Layer {layer_idx} may not be an MoE layer.")

    gate_weight = state_dict[weight_key].to(dtype)
    gate_bias = state_dict[bias_key].to(dtype)

    logger.info(
        f"Loaded gate weights from {model_id} layer {layer_idx}: weight={gate_weight.shape}, bias={gate_bias.shape}"
    )
    return {
        "weight": gate_weight,
        "e_score_correction_bias": gate_bias,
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


def create_sparse_combine_output(
    num_chips: int,
    seq_len: int,
    topk: int,
    emb_dim: int,
    sparsity: float = 0.75,
) -> torch.Tensor:
    """
    Create synthetic sparse combine output for testing.

    In real MoE, combine output is sparse because each chip only has valid data
    for tokens routed to its local experts. This function simulates that sparsity.

    Args:
        num_chips: Number of chips in the reduction group
        seq_len: Sequence length per chip
        topk: Number of expert slots per token
        emb_dim: Embedding dimension
        sparsity: Fraction of positions that are zero (default 0.75)

    Returns:
        Sparse tensor of shape [num_chips, seq_len, topk, emb_dim]
    """

    # Create random data
    data = torch.randn(num_chips, seq_len, topk, emb_dim, dtype=torch.bfloat16)

    # Apply sparsity mask (zero out random positions in topk dimension)
    mask = torch.rand(num_chips, seq_len, topk, 1) > sparsity
    data = data * mask.to(torch.bfloat16)

    return data
