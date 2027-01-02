// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/access_validity.h"

namespace local_mem::detail {

// Returns whether the `count` units at unit `offset` lie inside a region of `size` units. An empty range is Valid.
constexpr AccessValidity check_region_range(uint64_t offset, uint64_t count, uint64_t size) {
    return count == 0 || offset + count <= size ? AccessValidity::Valid : AccessValidity::Invalid;
}

}  // namespace local_mem::detail
