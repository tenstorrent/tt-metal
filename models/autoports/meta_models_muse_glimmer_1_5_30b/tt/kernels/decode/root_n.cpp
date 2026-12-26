// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Hub 0 NCRISC (NoC1): root of the norms' global sums. Every stream core writes its row sums into its own column of the SUM
// tile, row by row on one path: when the word of the last row is not EMPTY, all of them have arrived. The compute kernel turns the
// tile into 1 / rms, multicast to both strips and the prep cores.
#include "api/dataflow/dataflow_api.h"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/decode/common.hpp"
void kernel_main() {
    uint32_t a = 0;
    const uint32_t sync = get_arg_val<uint32_t>(a++), n = get_arg_val<uint32_t>(a++), sum = get_arg_val<uint32_t>(a++);
    uint64_t rect[3];  // the two strips, the prep cores
    for (auto& r : rect) {
        const uint32_t x0 = get_arg_val<uint32_t>(a++), y0 = get_arg_val<uint32_t>(a++);
        const uint32_t x1 = get_arg_val<uint32_t>(a++), y1 = get_arg_val<uint32_t>(a++);
        r = get_noc_multicast_addr(x0, y0, x1, y1, 0);
    }
    volatile tt_l1_ptr uint32_t* st = d::word(sync, d::STATE);
    uint32_t k = st[0];
    const uint32_t inv = A_INV;
    d::check(d::INV, A_INV);
    for (uint32_t it = 0; it < n; ++it) {
        const uint32_t tile = sum + (it & 1) * d::TB32;
        auto last = [&](uint32_t c) {
            return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile + d::in_tile(NV - 1, c / 16, 4) + c % 16 * 4);
        };
        for (uint32_t c = 0; c < d::STREAMS; ++c) {
            while (*last(c) == d::EMPTY) {
                invalidate_l1_cache();
            }
        }
        d::mark_layer(it / 4);
        d::mark(sync, 2 * (it % 4));
        cb_reserve_back(d::T_SUM, 1);
        cb_push_back(d::T_SUM, 1);
        cb_wait_front(d::INV_OUT, 1);
        for (uint32_t c = 0; c < d::STREAMS; ++c) {
            *last(c) = d::EMPTY;
        }
        // column 0 only: the left faces' valid rows. CB INV holds two tiles, used in turn
        const uint32_t src = get_read_ptr(d::INV_OUT), dst = inv + (it & 1) * d::TB32;
        ++k;
        *d::word(sync, d::F_INV) = k;
        const uint32_t f = sync + 16 * d::F_INV;
        for (uint32_t r = 0; r < 3; ++r) {
            noc_async_write_multicast(src, rect[r] | dst, d::in_tile(NV - 1, 0, 4) + 64, r < 2 ? 30 : 16);
            noc_semaphore_set_multicast(f, rect[r] | f, r < 2 ? 30 : 16);
        }
        noc_async_writes_flushed();
        d::mark(sync, 2 * (it % 4) + 1);
        cb_pop_front(d::INV_OUT, 1);
    }
    noc_async_full_barrier();
    st[0] = k;
}
