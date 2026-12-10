// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <string>
#include <vector>

#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"

namespace tt {
class Cluster;
}  // namespace tt

namespace tt::tt_fabric {
class ControlPlane;
class FabricBuilderContext;
class FabricContext;
class MeshGraph;
}  // namespace tt::tt_fabric

// The top-level manifest blocks' descriptions.

namespace tt::tt_fabric::manifest {

// Information the manifest needs beyond the per-router builders.
struct FabricManifestContext {
    const ControlPlane& control_plane;
    const tt::Cluster& cluster;
    // The HAL and the packet header.
    const FabricContext& fabric_context;
    // The stream assignment, the router config and the published chips.
    const FabricBuilderContext& builder_context;
};

// The manifest context of the fabric `fabric_context` runs. Fails unless its routers have been built.
FabricManifestContext get_fabric_manifest_context(const FabricContext& fabric_context);

// Describes the whole manifest for this rank, at write time: the run, the fabric, the arch, and every mesh with its
// chips, taking each local chip's local part from the published chips.
ManifestFacts describe_manifest(const FabricManifestContext& manifest_context, const std::string& run_id);

// Describes this process and the build it runs.
RunInfo describe_run(const FabricManifestContext& manifest_context, const std::string& run_id);

// Describes the fabric settings this run asked for, and what FabricContext derived from them.
FabricInfo describe_fabric(const FabricManifestContext& manifest_context);

// Describes the L1 areas and registers the architecture fixes on every router core.
Arch describe_arch(const FabricManifestContext& manifest_context);

// Describes every mesh in the mesh graph and its chips (fabric_manifest_describe_topology.cpp).
std::vector<Mesh> describe_meshes(const FabricManifestContext& manifest_context);

// Which axes of `mesh_id` MeshGraph wrapped.
MeshTorus describe_mesh_torus(const MeshGraph& mesh_graph, MeshId mesh_id);

}  // namespace tt::tt_fabric::manifest
