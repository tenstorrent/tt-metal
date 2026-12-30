// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/discovery/system_mesh.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>

namespace tt::tt_metal::examples {

// Exit code that means "this machine can't run this example". The pytest reports it as a skip; the T3K CI script
// treats it as a failure, since a T3K is always 2x4.
inline constexpr int SKIP_EXIT_CODE = 77;

// Call before opening the mesh (opening a mesh larger than the system fails), and after any fabric setup (this reads
// the system mesh, which fixes the fabric config). Prints one line and exits with SKIP_EXIT_CODE unless the system mesh
// can hold `mesh_shape` the way MeshDevice::create places it and, when `arch` is given, the devices are that arch.
inline void require_hardware(const distributed::MeshShape& mesh_shape, std::optional<tt::ARCH> arch = std::nullopt) {
    const distributed::MeshShape& system_shape = distributed::SystemMesh::instance().shape();
    const tt::ARCH system_arch = hal::get_arch();

    std::vector<uint32_t> needed(mesh_shape.cbegin(), mesh_shape.cend());
    bool fits = false;
    if (mesh_shape.is_line_topology()) {
        // A line is laid out as a snake through a 2-D system mesh, so only the device count matters.
        fits = system_shape.dims() == 2 && mesh_shape.mesh_size() <= system_shape.mesh_size();
    } else if (mesh_shape.dims() == system_shape.dims()) {
        // Only 2-D meshes may be placed rotated.
        const size_t orientations = system_shape.dims() == 2 ? 2 : 1;
        for (size_t rotation = 0; rotation < orientations && !fits; ++rotation) {
            fits = true;
            for (size_t i = 0; i < needed.size(); ++i) {
                fits = fits && needed[i] <= system_shape[i];
            }
            std::rotate(needed.begin(), needed.begin() + 1, needed.end());
        }
    }
    if (fits && (!arch.has_value() || *arch == system_arch)) {
        return;
    }

    auto to_string = [](const distributed::MeshShape& shape) {
        std::string s;
        for (size_t i = 0; i < shape.dims(); ++i) {
            s += (i == 0 ? "" : "x") + std::to_string(shape[i]);
        }
        return s;
    };
    const std::string needed_arch = arch.has_value() ? tt::arch_to_str(*arch) + " " : "";
    std::cout << "This example needs a " << to_string(mesh_shape) << " " << needed_arch << "mesh; found a "
              << to_string(system_shape) << " " << tt::arch_to_str(system_arch) << " mesh. Skipping." << std::endl;
    std::exit(SKIP_EXIT_CODE);
}

}  // namespace tt::tt_metal::examples
