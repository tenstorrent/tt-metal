// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

namespace tt::tt_metal {

// Builds a Program from a ProgramSpec without compiling it.
Program BuildProgramFromSpec(
    distributed::MeshDevice& mesh_device, const distributed::MeshCoordinateRange& devices, const ProgramSpec& spec);

}  // namespace tt::tt_metal
