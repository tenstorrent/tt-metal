// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

#include "ttnn/operations/ccl/ccl_host_datastructures.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::prim {

// Semaphore addresses are hashed: callers keep one pair for the model's lifetime.
struct CopyExpertSlotsParams {
    uint32_t num_links;
    ttnn::ccl::Topology topology;
    uint32_t ready_semaphore_address;
    uint32_t done_semaphore_address;
};

struct CopyExpertSlotsInputs {
    Tensor copies;
    std::vector<Tensor> slots;
};

}  // namespace ttnn::experimental::prim
