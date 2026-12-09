// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Exact skinny matmul (DSV41_XMM), in1 stream (NCRISC). The core's NT output columns n0 .. n0 + NT - 1 (a column past
// the matrix re-reads the last valid one; its output is dropped) are streamed as chunks of KC K rows x NT tiles into a
// ring of RING chunks, D chunks in flight (one NoC transaction id per chunk, so the compute starts on a chunk while the
// following ones are still being read).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t cb_in1 = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr uint32_t KC = get_compile_time_arg_val(2);
    constexpr uint32_t NT = get_compile_time_arg_val(3);
    constexpr uint32_t NTILES = get_compile_time_arg_val(4);  // column tiles of in1 (page stride of a K row)
    constexpr uint32_t TB = get_compile_time_arg_val(5);      // in1 page (tile) bytes
    constexpr uint32_t D = get_compile_time_arg_val(6);       // chunks in flight (<= 14)
    constexpr uint32_t RING = get_compile_time_arg_val(7);    // chunks in the ring (>= D + 1)
    constexpr auto w_args = TensorAccessorArgs<8>();
    constexpr uint32_t CH = KC * NT;
    constexpr uint32_t CHB = CH * TB;
    constexpr uint32_t NCH = KT / KC;
    static_assert(D >= 1 && D <= 14 && RING >= D + 1);

    const uint32_t n0 = get_arg_val<uint32_t>(0);
    const uint32_t nvalid = get_arg_val<uint32_t>(1);
    if (nvalid == 0) {
        return;
    }
    const auto w_acc = TensorAccessor(w_args, get_common_arg_val<uint32_t>(0), TB);
    experimental::CB cbw(cb_in1);
    const uint32_t base = cbw.get_write_ptr();
    uint32_t col[NT];
    for (uint32_t j = 0; j < NT; ++j) {
        col[j] = n0 + (j < nvalid ? j : nvalid - 1);
    }
    uint32_t pushed = 0;
    for (uint32_t c = 0; c < NCH; ++c) {
        // slot c % RING is free once chunk c - RING was popped: with (c - pushed) chunks in flight, D + 1 <= RING free
        // chunks suffice
        cbw.reserve_back((c - pushed + 1) * CH);
        noc_async_read_set_trid(1 + (c % D));
        uint32_t dst = base + (c % RING) * CHB;
        for (uint32_t k = 0; k < KC; ++k) {
            const uint32_t row = (c * KC + k) * NTILES;
            for (uint32_t j = 0; j < NT; ++j) {
                noc_async_read(w_acc.get_noc_addr(row + col[j]), dst, TB);
                dst += TB;
            }
        }
        if (c + 1 >= D) {
            noc_async_read_barrier_with_trid(1 + (pushed % D));
            cbw.push_back(CH);
            ++pushed;
        }
    }
    while (pushed < NCH) {
        noc_async_read_barrier_with_trid(1 + (pushed % D));
        cbw.push_back(CH);
        ++pushed;
    }
    noc_async_read_set_trid(0);
}
