// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

#include <tt-metalium/program.hpp>
#include <tt-metalium/program_descriptors.hpp>

#include "ttnn/distributed/types.hpp"
#include "aten_typecast_device_operation_types.hpp"

namespace ttnn::operations::aten_typecast {

// The torch dtype names the op accepts for src and dst, and torch-tt's holder of each (DTYPES / HOLDER).
// is_known_dtype is false for any other name; holder_of requires a known name.
bool is_known_dtype(std::string_view name);
tt::tt_metal::DataType holder_of(std::string_view name);

// The (src, dst) -> recipe table of the Python descriptor (_recipe_name), for two known names.
uint32_t select_recipe(std::string_view src, std::string_view dst);

// The recipe names in id order ("copy", "rne_bf16", ...): the compute kernel's named args "recipe_<name>".
std::string_view recipe_name(uint32_t recipe);

// reader -> cb INPUT_TILES -> compute (recipe in DEST) -> cb OUTPUT_TILES -> writer, over the plan's cores.
struct AtenTypecastProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const AtenTypecastParams& attrs, const AtenTypecastInputs& t, Tensor& output);

    // Rewrites the common address slots (reader X_ADDR, writer OUT_ADDR); every other slot is pinned by the key.
    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const AtenTypecastParams& attrs,
        const AtenTypecastInputs& t,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

}  // namespace ttnn::operations::aten_typecast
