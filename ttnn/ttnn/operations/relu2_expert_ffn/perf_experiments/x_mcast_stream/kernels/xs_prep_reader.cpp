// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Prep core reader (NCRISC / NoC0): row-major x row segments of each owned round -> cb_x_rm. Identical to the
// op's prep branch (relu2_expert_ffn_reader.cpp IS_PREP), same for every variant.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "xs_common.hpp"

using namespace xs;

void kernel_main() {
    constexpr auto x_args = TensorAccessorArgs<0>();
    Table table;
    table.load();
    const uint32_t q = get_arg_val<uint32_t>(0);
    const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), ROW_BYTES);
    CircularBuffer cb_x_rm(cb_x_rm_id);
    uint32_t round = 0;
    for (uint32_t e = 0; e < N_EXPERTS; ++e) {
        const uint32_t m_e = table.row_tiles(e);
        const uint32_t n_chunks = table.chunks(e);
        for (uint32_t c = 0; c < n_chunks; ++c) {
            const uint32_t m_left = m_e - c * M_BLK;
            const uint32_t m_t = m_left < M_BLK ? m_left : M_BLK;
            const uint32_t row0 = table.off[e] + c * M_BLK * TILE_ROWS;
            for (uint32_t b = 0; b < NKB; ++b, ++round) {
                if (round % N_PREP != q) {
                    continue;
                }
                cb_x_rm.reserve_back(XBLK);
                const uint32_t l1 = cb_x_rm.get_write_ptr();
                for (uint32_t r = 0; r < m_t * TILE_ROWS; ++r) {
                    noc_async_read(x_acc.get_noc_addr(row0 + r, b * SEG_BYTES), l1 + r * SEG_BYTES, SEG_BYTES);
                }
                noc_async_read_barrier();
                cb_x_rm.push_back(XBLK);
            }
        }
    }
}
