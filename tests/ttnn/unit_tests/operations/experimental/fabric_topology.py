# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Fabric link count and per-axis topology used by attn-res unit tests. Source: models/demos/deepseek_v3_d_p/tt/tt_ccl.py."""

from typing import Optional

from loguru import logger

import ttnn

# Per-axis CCL topology, indexed by mesh axis: dim 0 = rows = "Y", dim 1 = cols = "X". SP and TP can sit on
# either axis, so callers pick their entry with [sp_axis] / [tp_axis] (see resolve_per_axis_topology).
# A torus fabric physically wraps a given axis; Ring is only valid on a wrapped axis (otherwise the
# collective hangs forever on a wrap link the fabric does not service — get_usable_topology() keeps
# Ring because the coords span the axis). Reading the *active* fabric config keeps the returned
# topology consistent with whatever was opened, so a (descriptor, fabric, topology) mismatch can't
# silently ask Ring on an unwrapped axis.
_FABRIC_PER_AXIS_TOPOLOGY = {
    # fabric_config: (dim 0 / Y topology, dim 1 / X topology)
    ttnn.FabricConfig.FABRIC_2D_TORUS_X: (ttnn.Topology.Linear, ttnn.Topology.Ring),
    ttnn.FabricConfig.FABRIC_2D_TORUS_Y: (ttnn.Topology.Ring, ttnn.Topology.Linear),
    ttnn.FabricConfig.FABRIC_2D_TORUS_XY: (ttnn.Topology.Ring, ttnn.Topology.Ring),
    ttnn.FabricConfig.FABRIC_1D_RING: (ttnn.Topology.Ring, ttnn.Topology.Linear),
}


def per_axis_topology(
    fabric_config: Optional[ttnn.FabricConfig] = None,
    *,
    mesh_device: Optional[ttnn.MeshDevice] = None,
) -> tuple[ttnn.Topology, ttnn.Topology]:
    """Return the per-axis CCL topology ``(dim0_topology, dim1_topology)`` for the fabric.

    Entry ``i`` drives cluster_axis=i collectives (0 = rows / Y, 1 = cols / X), so the SP and TP
    topologies are ``result[sp_axis]`` and ``result[tp_axis]``. Ring is returned only for an axis the
    fabric physically wraps; every other axis is Linear. When ``fabric_config`` is None the fabric
    opened for ``mesh_device`` is queried so the result always matches it; one of the two must be given.
    """
    if fabric_config is None:
        if mesh_device is None:
            raise ValueError("per_axis_topology needs fabric_config or mesh_device")
        fabric_config = ttnn.get_fabric_config(mesh_device)
    mapped = _FABRIC_PER_AXIS_TOPOLOGY.get(fabric_config)
    if mapped is not None:
        return mapped
    # Unknown fabric → all-Linear. If the fabric name looks ring/torus-capable, this means a wrap-
    # capable fabric was opened but has no per-axis mapping here: collectives would silently run
    # all-Linear (correct but no ring speedup, and a likely sign the mapping needs updating). Warn
    # loudly rather than degrade silently.
    name = getattr(fabric_config, "name", str(fabric_config))
    if "TORUS" in name.upper() or "RING" in name.upper():
        logger.warning(
            f"per_axis_topology: fabric {name} is ring/torus-capable but has no entry in "
            "_FABRIC_PER_AXIS_TOPOLOGY; defaulting to (Linear, Linear) so no axis will ring. "
            "Add it to the mapping if a ring topology is intended."
        )
    return (ttnn.Topology.Linear, ttnn.Topology.Linear)


# =============================================================================
# Device name / link count helpers (copied from models/demos/deepseek_v3_d_p/tt/tt_ccl.py
# to avoid importing from tt_transformers)
# =============================================================================


def _determine_device_name(mesh_device: ttnn.MeshDevice) -> str:
    """Determine device name based on number of devices and architecture."""
    num_devices = mesh_device.get_num_devices() if mesh_device else 0
    arch_name = ttnn.get_arch_name()
    dram_grid_size = mesh_device.dram_grid_size() if mesh_device else None

    if num_devices == 0:
        return "CPU"

    if "blackhole" in arch_name:
        dict_device_names = {
            1: "P100" if dram_grid_size and dram_grid_size.x == 7 else "P150",
            2: "P300",
            4: "P150x4",
            8: "P150x8",
            # Only a Galaxy carved into 4x4 stages has 16 Blackhole chips in one mesh.
            16: "BHGLX_4x4",
            32: "BHGLX",
        }
    elif "wormhole_b0" in arch_name:
        dict_device_names = {
            1: "N150",
            2: "N300",
            4: "N150x4",
            8: "T3K",
            32: "TG",
        }
    else:
        raise ValueError(f"Unsupported architecture: {arch_name}")

    if num_devices in dict_device_names:
        return dict_device_names[num_devices]
    raise ValueError(f"Unsupported number of devices: {num_devices} for {arch_name}")


def get_num_links(mesh_device: ttnn.MeshDevice, cluster_axis: int | None = None) -> int:
    """
    Get the number of available Ethernet links for CCL operations.

    Args:
        mesh_device: The mesh device to query.
        cluster_axis: Optional cluster axis to query links for.
            - 0: vertical axis (North-South).
            - 1: horizontal axis (East-West).
            - None: minimum across all axes.

    Returns:
        int: The number of available links.
    """
    device_name = _determine_device_name(mesh_device)
    link_dict = {
        "P100": (0, 0),
        "P150": (0, 0),
        "N150": (0, 0),
        "N300": (1, 1),
        "T3K": (1, 1),
        "P150x4": (2, 2),
        "P150x8": (2, 2),
        "P300": (2, 2),
        "BHGLX": (2, 2),  # NOTE: Possible increase to 4 when it's enabled
        "BHGLX_4x4": (2, 2),  # a stage keeps the Galaxy's links on both axes
        "TG": (4, 4),
        "N150x4": (1, 1),
    }
    device_links = link_dict[device_name]
    if cluster_axis is None:
        return min(device_links)
    if cluster_axis in (0, 1):
        # The table is what the box is cabled for; a carved stage or a degraded cable can leave
        # an axis fewer live links, and asking a collective for one more than a hop has fails it.
        live = _live_links_on_axis(mesh_device, cluster_axis)
        return device_links[cluster_axis] if live is None else min(device_links[cluster_axis], live)
    return min(device_links)


def _fabric_wraps_axis(fabric_config, cluster_axis: int) -> bool:
    """Whether `fabric_config` closes mesh axis `cluster_axis` into a ring (axis 0 is Y, axis 1 is X)."""
    wrapped = {
        ttnn.FabricConfig.FABRIC_2D_TORUS_X: (1,),
        ttnn.FabricConfig.FABRIC_2D_TORUS_Y: (0,),
        ttnn.FabricConfig.FABRIC_2D_TORUS_XY: (0, 1),
    }
    return cluster_axis in wrapped.get(fabric_config, ())


def _live_links_on_axis(mesh_device: ttnn.MeshDevice, cluster_axis: int) -> int | None:
    """The fewest fabric links any hop along `cluster_axis` forwards on, or None where the
    fabric is not up to ask. On an axis the fabric wraps, the last-to-first hop counts when
    the two chips are physical neighbours (a submesh of a longer ring has no such hop). A hop
    with no live link counts as 0."""
    shape = tuple(mesh_device.shape)
    if len(shape) != 2 or shape[cluster_axis] < 2:
        return None
    wrapped = shape[cluster_axis] > 2 and _fabric_wraps_axis(ttnn.get_fabric_config(mesh_device), cluster_axis)
    try:
        fewest = None
        for row in range(shape[0]):
            for col in range(shape[1]):
                src = [row, col]
                dst = list(src)
                dst[cluster_axis] += 1
                if dst[cluster_axis] == shape[cluster_axis]:
                    if not wrapped:
                        continue
                    dst[cluster_axis] = 0
                    # Across a physical wrap the first hop keeps the direction of the line's own forward hop.
                    after_dst = list(dst)
                    after_dst[cluster_axis] = 1
                    src_node, dst_node, after_node = (
                        mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(coord)) for coord in (src, dst, after_dst)
                    )
                    wrap_direction = ttnn.get_eth_forwarding_direction(mesh_device, src_node, dst_node)
                    if wrap_direction is None or wrap_direction != ttnn.get_eth_forwarding_direction(
                        mesh_device, dst_node, after_node
                    ):
                        continue
                src_node = mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(src))
                dst_node = mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(dst))
                count = len(ttnn.get_forwarding_link_indices(mesh_device, src_node, dst_node))
                fewest = count if fewest is None else min(fewest, count)
        return fewest
    except RuntimeError:
        return None
