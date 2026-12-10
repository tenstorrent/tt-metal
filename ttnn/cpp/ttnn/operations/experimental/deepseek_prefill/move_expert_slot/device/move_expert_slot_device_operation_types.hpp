// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <tuple>

#include "ttnn/distributed/types.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::prim {

// Semaphore addresses are hashed: callers keep one pair for the model's lifetime.
struct MoveExpertSlotParams {
    ttnn::MeshCoordinate src_coord;
    ttnn::MeshCoordinate dst_coord;
    uint32_t num_links;
    uint32_t ready_semaphore_address;
    uint32_t done_semaphore_address;

    // MeshCoordinate has no default constructor, so list fields for reflection.
    static constexpr auto attribute_names = std::forward_as_tuple(
        "src_coord", "dst_coord", "num_links", "ready_semaphore_address", "done_semaphore_address");
    auto attribute_values() const {
        return std::forward_as_tuple(src_coord, dst_coord, num_links, ready_semaphore_address, done_semaphore_address);
    }
};

struct MoveExpertSlotInputs {
    Tensor src;
    Tensor dst;
};

}  // namespace ttnn::experimental::prim
