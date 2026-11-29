# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Cluster-capability helpers for all_gather_rms_norm golden tests.

Kept free of any op import so conftest.py can use it before the op exists.
- system_mesh_shape / wrap_axes / topology_feasible: collection-time pruning
  of (topology, cluster_axis) cells this cluster cannot exercise.
- FABRIC_CONFIG: every mesh in this suite opens with FABRIC_2D_TORUS_XY.
- registry_mesh: the mesh a registry cell (topology, cluster_axis) runs on: the system mesh on a torus system, the
  box's snake ring (1 x N / N x 1) on a box without wrap links, so the 4-device ring runs in the registry too.
- ring_mock_meshes: the snake-ring stand-in for a Galaxy torus axis on a
  box without wrap links (test_ring_mock.py, and the perf cases' 4-chip ring).
- resolve_pinned_mesh: where a case that pins its own mesh shape (the
  LOOSE_CASES perf cases, via extras) runs on this cluster, if anywhere.
"""

from __future__ import annotations

import functools
import os
import re

import ttnn

# One fabric config for the whole suite: FABRIC_2D_TORUS_XY is the Galaxy
# deployment profile. Linear runs under it on any box (a line is valid under a
# torus config); Ring additionally needs the physical wrap link (wrap_axes()).
FABRIC_CONFIG = ttnn.FabricConfig.FABRIC_2D_TORUS_XY


@functools.lru_cache(maxsize=1)
def system_mesh_shape():
    """(rows, cols) of the live system mesh, read without opening a device."""
    shape = ttnn._ttnn.multi_device.SystemMeshDescriptor().shape()
    return tuple(shape[i] for i in range(shape.dims()))


# Known torus-wired systems when no mesh-graph descriptor is pinned. A BH or
# WH Galaxy has wrap links on both axes; QuietBox / LoudBox / T3K do not.
_KNOWN_WRAP_AXES = {
    (8, 4): (0, 1),
    (4, 8): (0, 1),
}


@functools.lru_cache(maxsize=1)
def wrap_axes():
    """Mesh axes whose ends are physically linked (usable as a torus ring).

    Read from the mesh-graph descriptor pinned via TT_MESH_GRAPH_DESC_PATH
    (`dim_types: [ ..., RING ]`) when set, else from _KNOWN_WRAP_AXES.
    """
    path = os.environ.get("TT_MESH_GRAPH_DESC_PATH")
    if path and os.path.exists(path):
        text = open(path).read()
        m = re.search(r"device_topology\s*\{[^}]*dim_types:\s*\[([^\]]*)\]", text)
        if not m:
            return ()
        kinds = [k.strip() for k in m.group(1).split(",")]
        return tuple(i for i, k in enumerate(kinds) if k == "RING")
    return _KNOWN_WRAP_AXES.get(system_mesh_shape(), ())


def topology_feasible(topology, cluster_axis, mesh_shape=None):
    """None if this cluster can run the (topology, cluster_axis) cell, else why not.

    A cell is emitted only if it exercises a DISTINCT topology on this
    cluster: a 2-device ring is the same link pair as a 2-device line.
    """
    rows, cols = mesh_shape or system_mesh_shape()
    size = (rows, cols)[cluster_axis]
    if size < 2:
        return f"cluster_axis={cluster_axis} has size {size}; nothing to reduce"
    if topology == ttnn.Topology.Ring:
        if size < 3:
            return f"cluster_axis={cluster_axis} has size {size}; a 2-device ring is the line"
        if cluster_axis not in wrap_axes():
            return f"cluster_axis={cluster_axis} has no wrap link on this cluster"
    return None


def ring_mock_meshes():
    """Ring stand-ins on a cluster WITHOUT wrap links: [(mesh_shape, cluster_axis)].

    A Galaxy has real per-axis rings. A box without wrap links can still close
    a ring over ALL its devices: an R x C grid with an even side has a
    Hamiltonian snake cycle, and opening the mesh as 1 x RC (or RC x 1) under
    FABRIC_2D_TORUS_XY maps onto it (a QuietBox 2x2 is physically a 4-cycle).
    """
    rows, cols = system_mesh_shape()
    if wrap_axes() or rows < 2 or cols < 2 or (rows % 2 and cols % 2):
        return []
    n = rows * cols
    return [((1, n), 1), ((n, 1), 0)]


def registry_mesh(topology, cluster_axis):
    """(mesh shape to open, None) for a registry cell, or (None, why it cannot run here).

    A torus system (a Galaxy: wrap links on both axes) runs the cell on its system mesh: a real ring of 8 along
    axis 0 and of 4 along axis 1, or a line for Linear. A box WITHOUT wrap links (a QuietBox 2x2) is physically a
    4-cycle: its cells run on the snake ring opened as 1 x N (cluster_axis 1) or N x 1 (cluster_axis 0) under
    FABRIC_2D_TORUS_XY, for BOTH topologies, so every cell is a 4-device group (the size of a Galaxy TP axis, the
    group the production models run) and Ring is exercised, not pruned. A box with no snake cycle (odd x odd) falls
    back to its system mesh and whatever topology_feasible allows there.
    """
    system = system_mesh_shape()
    if not wrap_axes():
        for shape, axis in ring_mock_meshes():
            if axis == cluster_axis:
                return shape, None
    why = topology_feasible(topology, cluster_axis, system)
    return (system, None) if why is None else (None, why)


def resolve_pinned_mesh(mesh_shape, topology, cluster_axis):
    """(mesh shape to open, None) for a case that pins its own mesh shape, or (None, why it cannot run).

    The pin names a GROUP: G = mesh_shape[cluster_axis] devices along cluster_axis
    under `topology`. The system mesh serves it when it already has such a
    group (a Galaxy's TP axis is a real ring of 4); otherwise the pin must be
    one of this cluster's ring stand-ins (ring_mock_meshes: the box's snake
    ring opened as 1 x N or N x 1), as on a QuietBox 2.
    """
    mesh_shape = tuple(mesh_shape)
    system = system_mesh_shape()
    if system[cluster_axis] == mesh_shape[cluster_axis] and topology_feasible(topology, cluster_axis, system) is None:
        return system, None
    for shape, axis in ring_mock_meshes():
        if mesh_shape == shape and cluster_axis == axis:
            return mesh_shape, None
    return None, (
        f"no group of {mesh_shape[cluster_axis]} along cluster_axis={cluster_axis} under {topology}: "
        f"system mesh {system} lacks one and {mesh_shape} is not a ring this cluster can close"
    )
