// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <functional>

#include "fabric_graph_types.hpp"
#include "tt_metal/fabric/axis_route_topology.hpp"

namespace tt::tt_fabric::graph {

// How the routing lays out one axis (0 = Y, 1 = X) of a mesh; never null for a 2D mesh. On device:
// ControlPlane::axis_topology.
using AxisTopology = std::function<const AxisRouteTopology*(MeshId, int axis)>;

// Fills in graph.rings: the cycles routes go around, which bubble flow control has to break. The routing says which
// rows (or columns) form each cycle; this finds the routers along it, on every line, plane and VC, in both directions.
// On a plane where a router along it is missing (a chord with fewer links than the others), the cycle is open: no ring
// there, and a warning.
void add_rings(LogicalGraph& graph, const MeshGraph& mesh_graph, const AxisTopology& axis_topology);

}  // namespace tt::tt_fabric::graph
