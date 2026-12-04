// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a70 ring_x split sender (MAGI2_R2_RING_SPLIT=1), reader half: the other RISC of a sender core reads the pages the
// sender (ring_x_send.cpp with SEND_SPLIT) passes on into CB 0, in batches of up to SEND_K pages per item (the same
// batches the sender pops), so DRAM reads and fabric writes run at the same time instead of in turn on one RISC.
// A forwarded shard is read once READY reaches its hop. Same compile-time / runtime args as ring_x_send.cpp (the
// fabric connection args are ignored); common runtime args: 0 x_local, 1 x_all.

#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t MAX_ITEMS = 16;
}

void kernel_main() {
    constexpr uint32_t PAGES = get_compile_time_arg_val(0);
    constexpr uint32_t QS = get_compile_time_arg_val(1);
    constexpr uint32_t NP = get_compile_time_arg_val(2);
    constexpr uint32_t PR = get_compile_time_arg_val(3);
    constexpr uint32_t ROW_BYTES = get_compile_time_arg_val(4);
    constexpr uint32_t L = get_compile_time_arg_val(5);
    constexpr uint32_t READY_SEM = get_compile_time_arg_val(6);
    constexpr auto xl_args = TensorAccessorArgs<7>();
    constexpr auto xa_args = TensorAccessorArgs<xl_args.next_compile_time_args_offset()>();
    constexpr uint32_t PAGE_BYTES = PR * ROW_BYTES;
    constexpr uint32_t K = SEND_K;

    size_t arg = 0;
    const uint32_t l = get_arg_val<uint32_t>(arg++);
    const uint32_t n_items = get_arg_val<uint32_t>(arg++);
    if (n_items == 0 || (RDIAG & 2)) {
        return;
    }
    const auto xl = TensorAccessor(xl_args, get_common_arg_val<uint32_t>(0), ROW_BYTES);
    const auto xa = TensorAccessor(xa_args, get_common_arg_val<uint32_t>(1), PAGE_BYTES);
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(READY_SEM));
    Noc noc;
    CircularBuffer cbs(0);
    const uint32_t cb_lim = get_local_cb_interface(0).fifo_limit, cb_size = get_local_cb_interface(0).fifo_size;

    for (uint32_t i = 0; i < n_items; ++i) {
        const uint32_t t = get_arg_val<uint32_t>(2 + 4 * i);
        const uint32_t kind = get_arg_val<uint32_t>(3 + 4 * i);
        const bool own = get_arg_val<uint32_t>(4 + 4 * i) != 0;
        const uint32_t need = get_arg_val<uint32_t>(5 + 4 * i);
        if (need > 0) {
            do {
                invalidate_l1_cache();
            } while (*ready < need);
        }
        const uint32_t q0 = kind == 2 ? PAGES / 2 : 0;
        const uint32_t q1 = kind == 1 ? PAGES / 2 : PAGES;
        const uint32_t first = q0 + ((l + L - (q0 % L)) % L);
        const uint32_t n = first < q1 ? (q1 - first + L - 1) / L : 0;
        for (uint32_t j0 = 0; j0 < n; j0 += K) {
            const uint32_t nb = n - j0 < K ? n - j0 : K;
            cbs.reserve_back(nb);
            const uint32_t dst0 = cbs.get_write_ptr();
            for (uint32_t b = 0; b < nb; ++b) {
                const uint32_t q = first + (j0 + b) * L;
                uint32_t dst = dst0 + b * PAGE_BYTES;  // (a short batch earlier: the batch may wrap)
                if (dst >= cb_lim) {
                    dst -= cb_size;
                }
                if (own) {
                    for (uint32_t k = 0; k < PR; ++k) {
                        noc.async_read(xl, CoreLocalMem<uint32_t>(dst + k * ROW_BYTES), ROW_BYTES,
                                       {.page_id = q * PR + k}, {});
                    }
                } else {
                    const uint32_t h = q / QS, qq = q - h * QS;
                    noc.async_read(xa, CoreLocalMem<uint32_t>(dst), PAGE_BYTES, {.page_id = h * NP + t * QS + qq}, {});
                }
            }
            noc.async_read_barrier();
            cbs.push_back(nb);
        }
    }
}
