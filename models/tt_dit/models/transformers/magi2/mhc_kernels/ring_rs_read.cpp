// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a70 ring_rs split sender (MAGI2_R2_RS_SPLIT=1), reader half: the other RISC of a sender core waits for an item's
// done count (every work core wrote its tiles), clears it, and reads the link's ring buffer pages of the item into
// CB 0 (RC_SEND_K pages per batch, the batches ring_rs_send.cpp with RS_SPLIT pops), so DRAM reads and fabric
// writes overlap. Same args as ring_rs_send.cpp (fabric args ignored).

#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "ring_rs_sched.hpp"

void kernel_main() {
    constexpr auto buf_args = TensorAccessorArgs<2>();
    constexpr uint32_t PAGE = 32 * 32 * 2 * RC_DT;
    constexpr uint32_t K = RC_SEND_K;
    constexpr uint32_t S = RC_S, L = RC_LW;
    const uint32_t l = get_arg_val<uint32_t>(0);
    const uint32_t dir = get_arg_val<uint32_t>(1);
    const auto buf = TensorAccessor(buf_args, get_common_arg_val<uint32_t>(0), PAGE);
    const uint32_t r = get_common_arg_val<uint32_t>(4);
    volatile tt_l1_ptr uint32_t* done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_common_arg_val<uint32_t>(5));
    Noc noc;
    CircularBuffer cbs(0);
    const uint32_t cb_lim = get_local_cb_interface(0).fifo_limit, cb_size = get_local_cb_interface(0).fifo_size;
    uint32_t idx = 0;
    for (uint32_t i = 0; i < S * 2 * RC_C; ++i) {
        const ring_rs::Item it = ring_rs::item<S, RC_C, RC_TS, RC_HL>(r, i);
        if (it.k == S - 1 || (it.p < RC_C ? 0u : 1u) != dir) {
            continue;
        }
        do {
            invalidate_l1_cache();
        } while (done[idx] < RC_NC);
        done[idx] = 0;
        ++idx;
        const uint32_t n = it.m > l ? (it.m - l + L - 1) / L : 0;
        for (uint32_t j0 = 0; j0 < n; j0 += K) {
            const uint32_t nb = n - j0 < K ? n - j0 : K;
            cbs.reserve_back(nb);
            const uint32_t dst0 = cbs.get_write_ptr();
            for (uint32_t q = 0; q < nb; ++q) {
                uint32_t dst = dst0 + q * PAGE;
                if (dst >= cb_lim) {
                    dst -= cb_size;
                }
                const uint32_t tt = ring_rs::token_tile<IX_T, RC_TS>(it, l + (j0 + q) * L);
                noc.async_read(buf, CoreLocalMem<uint32_t>(dst), PAGE, {.page_id = tt}, {});
            }
            noc.async_read_barrier();
            cbs.push_back(nb);
        }
    }
}
