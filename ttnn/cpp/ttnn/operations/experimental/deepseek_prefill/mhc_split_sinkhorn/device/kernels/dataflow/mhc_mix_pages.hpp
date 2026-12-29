// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

constexpr uint32_t packed_stream_page(uint32_t row, uint32_t streams, uint32_t stream, uint32_t columns, uint32_t col) {
    return (row * streams + stream) * columns + col;
}
