// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>
#include <vector>

#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"

// The rules a manifest sets for itself, which a reader of its facts relies on: its references resolve, its per-ERISC
// lists line up, and each derived value follows its definition. Rules about how fabric behaves are fabric's to check,
// and the format's structure is the reader's.
namespace tt::tt_fabric::manifest {

// One rule a manifest breaks.
struct ManifestViolation {
    // The JSON pointer of the part that breaks it, where the PER_ROUTER layout holds it, e.g.
    // "/meshes/M0/chips/C0/routers/E0/link/peer".
    std::string path;
    std::string message;
};

// Every rule `facts` breaks, in the order the manifest holds the parts. Empty for a valid manifest.
std::vector<ManifestViolation> validate_manifest(const ManifestFacts& facts);

}  // namespace tt::tt_fabric::manifest
