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
/// Throws if `coord` has the wrong number of dimensions or lies outside the mesh shape.
///
/// In a job that is not split into sub-contexts, the rank can be used as is in the current communicator
/// (DistributedContext::get_current_world()); in a split job (TT_RUN_SUBCONTEXT_ID) it is not translated to that
/// communicator's ranks (see the TODO in MeshDeviceImpl::coowner_context).
distributed::multihost::Rank get_owner_rank(
    const distributed::MeshDevice& mesh_device, const distributed::MeshCoordinate& coord);

}  // namespace experimental

}  // namespace tt::tt_metal
