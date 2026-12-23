// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdint.h>

namespace flash_pairs {
// One bitmap word per stripe. Owners follow the row-major 8 x 4 mesh.
constexpr uint32_t stripe = 32;
constexpr uint32_t slab = stripe * 32;

constexpr uint32_t stride(uint32_t capacity) { return ((capacity + slab - 1) / slab) * stripe; }

constexpr uint32_t absolute_row(uint32_t chip, uint32_t local) {
    return (local / stripe) * slab + chip * stripe + local % stripe;
}

constexpr uint32_t gathered_row(uint32_t row, uint32_t slot_stride) {
    return (row % slab / stripe) * slot_stride + (row / slab) * stripe + row % stripe;
}
}  // namespace flash_pairs
