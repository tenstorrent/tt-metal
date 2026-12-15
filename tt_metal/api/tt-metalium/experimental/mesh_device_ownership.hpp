// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/mesh/multihost/distributed_context.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>

namespace tt::tt_metal {

namespace distributed {
class MeshDevice;
}  // namespace distributed

namespace experimental {

// EXPERIMENTAL: this declaration may change or be removed without notice and carries no stability guarantee.

/// @return The MPI rank that drives the device at `coord`. Coordinates are local to `mesh_device`, so a submesh is
/// addressed from its own origin. Every rank can ask about every coordinate, including devices other ranks drive and
/// meshes this rank drives no device of: the answer comes from this process's control plane, with no communication.
/// Throws if `coord` has the wrong number of dimensions or lies outside the mesh shape, or if the topology mapper has
/// not mapped the coordinate's chip to a chip of the physical system.
///
/// The rank is in the world communicator that the mesh's MetalEnv retained when the MetalEnv was constructed: the
/// current world (DistributedContext::get_current_world()) at that time. It is not a rank in a per-mesh or compute-only
/// communicator, which can number ranks differently. The control plane records each chip's rank from the current world
/// when it initializes, which is after the MetalEnv is constructed (lazily, and again if the fabric config changes). So
/// callers must keep the same rank numbering in the current world from constructing the MetalEnv until its first mesh
/// is open. Installing another current world after that does not change the answer. Throws in a job split into
/// sub-contexts (TT_RUN_SUBCONTEXT_ID).
distributed::multihost::Rank get_owner_rank(
    const distributed::MeshDevice& mesh_device, const distributed::MeshCoordinate& coord);

}  // namespace experimental

}  // namespace tt::tt_metal
