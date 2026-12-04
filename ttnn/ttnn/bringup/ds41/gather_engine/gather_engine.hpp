// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"
#include "device/gather_engine_device_operation_types.hpp"

namespace ttnn::operations::bringup::ds41::gather_engine {

// The plan of one engine instance (made once): kind (0 engine, 1 signal), the mesh shape, the kind's constants, groups
// (ENGINE: per chip its ports) and global semaphore addresses (device/gather_engine_device_operation_types.hpp).
std::shared_ptr<const EnginePlan> gather_engine_plan(
    uint32_t kind,
    uint32_t rows,
    uint32_t cols,
    const std::vector<uint32_t>& consts,
    const std::vector<std::vector<uint32_t>>& groups,
    const std::vector<uint32_t>& sems);

// One launch: ENGINE io [table] values [mode, gen, ready mask, upto, drained slots (mask), tag, pieces, oob]; SIGNAL io
// [any tensor on the mesh] values [control word]. In place; returns io[0]. ``mesh_program`` (OP.1): ENGINE as one
// program over the mesh with per-device runtime args (false: a program a chip, as before; SIGNAL is one either way).
Tensor gather_engine(
    const std::vector<Tensor>& io,
    const std::shared_ptr<const EnginePlan>& plan,
    const std::vector<uint32_t>& values,
    bool mesh_program = false);

}  // namespace ttnn::operations::bringup::ds41::gather_engine
