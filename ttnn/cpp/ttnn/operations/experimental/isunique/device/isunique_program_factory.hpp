// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "isunique_device_operation_types.hpp"

#include <tt-metalium/workload/legacy/program_descriptors.hpp>

namespace ttnn::experimental::prim {

struct IsUniqueProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(const IsUniqueParams&, const IsUniqueInputs&, Tensor&);
};

}  // namespace ttnn::experimental::prim
