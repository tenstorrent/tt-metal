// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdint.h>

// Index in units of one head's tile row for physical [batch, groups, sequence, packing * head_dim].
constexpr uint32_t head_row(uint32_t head, uint32_t row, uint32_t height, uint32_t packing) {
    return (head / packing * height + row) * packing + head % packing;
}
