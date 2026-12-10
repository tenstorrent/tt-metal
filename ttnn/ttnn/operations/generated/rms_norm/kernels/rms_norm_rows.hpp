// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// rms_norm: how a cluster's tile-rows are dealt to its C NEOs. The reader, the compute kernel and the writer
// must agree on it exactly (every thread of a kernel takes the same number of entries from a STRIDED ring), so
// it is written once, here.
//
// The cluster owns `num_rows` tile-rows starting at `row_start`. The unit dealt is `rows_per_unit` consecutive
// tile-rows (host knob ROWS_PER_UNIT). Round k gives NEO t the local unit k*C + t. A row index that falls past
// the cluster's rows (only in the last round) is replaced by the cluster's last row: that NEO recomputes a real
// row and the writer stores it again with the same bytes, so every NEO runs the same number of rows.

#pragma once

#include <cstdint>

namespace rms_norm_rows {

// Rounds every NEO of the cluster runs, the padded last round included.
constexpr inline uint32_t rounds(uint32_t num_rows, uint32_t C, uint32_t rows_per_unit) {
    const uint32_t units = (num_rows + rows_per_unit - 1) / rows_per_unit;
    return (units + C - 1) / C;
}

// The tensor tile-row that NEO `neo` handles as row `i` of its unit in round `round`.
constexpr inline uint32_t row_of(
    uint32_t row_start, uint32_t num_rows, uint32_t C, uint32_t rows_per_unit, uint32_t neo, uint32_t round,
    uint32_t i) {
    const uint32_t local = (round * C + neo) * rows_per_unit + i;
    return row_start + (local < num_rows ? local : num_rows - 1);
}

}  // namespace rms_norm_rows
