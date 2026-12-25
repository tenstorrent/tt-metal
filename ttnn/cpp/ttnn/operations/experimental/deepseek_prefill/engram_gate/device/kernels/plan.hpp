// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace engram {
constexpr uint32_t streams = 4, rows = 5, columns = 160, groups = 5;
constexpr uint32_t block = columns / groups;
constexpr uint32_t parts = streams * groups;
constexpr uint32_t page = 32 * 32 * 4;
constexpr uint32_t cb_h = 0, cb_k = 1, cb_w = 2, cb_soa = 3, cb_part = 4;
constexpr uint32_t cb_acc = 16, cb_soa_out = 17, cb_fin = 18, cb_stage = 19;
constexpr uint32_t ready = 0;
}  // namespace engram
