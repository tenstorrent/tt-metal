// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Hub 0 NCRISC (NoC1): root of the norms' global sums (kernels/decode/root_n.cpp): one word per row and stream core; a word that is not
// EMPTY has arrived. The compute kernel turns the tile into 1 / rms, multicast to both strips. 32 rows: the tiles are the decode program's, and
// so is the way they are left: the words of a core's last row, which arrive last, empty, 0 in the columns of no core.
#include "api/dataflow/dataflow_api.h"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/draft/common.hpp"
void kernel_main() {
    constexpr uint32_t EMPTY = 0xFFFFFFFF;
    const uint32_t n = get_arg_val<uint32_t>(0), sum = get_arg_val<uint32_t>(1);
    uint64_t rect[2];
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t a = 2 + 4 * i;
        rect[i] = get_noc_multicast_addr(get_arg_val<uint32_t>(a), get_arg_val<uint32_t>(a + 1), get_arg_val<uint32_t>(a + 2), get_arg_val<uint32_t>(a + 3), 0);
    }
    uint32_t k = d::counted(d::launch(), n - STAGE_A, 1);
    for (uint32_t it = 0; it < n; ++it) {
        const uint32_t tile = sum + (it & 1) * d::TB32;
        auto at = [&](uint32_t r, uint32_t c) { return d::at(tile + d::cell(r, c / 16, 4) + c % 16 * 4); };
        for (uint32_t r = d::TWO ? ROWS - 1 : 0; r < ROWS; ++r) {
            for (uint32_t c = 0; c < d::STREAMS; ++c) {
                while (*at(r, c) == EMPTY) {
                    invalidate_l1_cache();
                }
            }
            for (uint32_t c = d::STREAMS; !d::TWO && c < 32; ++c) {  // no core's: 0 for the row sum only
                *at(r, c) = 0;
            }
        }
        while (*at(ROWS - 1, 31) != 0) {  // the zeros are in L1 before the unpacker is told
            invalidate_l1_cache();
        }
        d::push(d::T_EV);
        cb_wait_front(d::INV_OUT, 1);
        for (uint32_t r = d::TWO ? ROWS - 1 : 0; r < ROWS; ++r) {
            for (uint32_t c = 0; c < (d::TWO ? d::STREAMS : 32); ++c) {  // the whole tile: the next program's rows may be as many or not
                *at(r, c) = EMPTY;
            }
        }
        const uint32_t src = get_read_ptr(d::INV_OUT), dst = d::addr(d::INV) + (it & 1) * d::TB32, f = SYNC + 16 * d::F_INV;
        noc_async_writes_flushed();
        *d::word(d::F_INV) = ++k;
        for (uint32_t r = 0; r < 2; ++r) {
            noc_async_write_multicast(src, rect[r] | dst, d::cell(ROWS - 1, 0, 4) + 64, 30);
            noc_semaphore_set_multicast(f, rect[r] | f, 30);
        }
        noc_async_writes_flushed();
        cb_pop_front(d::INV_OUT, 1);
    }
    noc_async_full_barrier();
}
