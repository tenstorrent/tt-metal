// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

static inline void split_range(uint32_t total, uint32_t parts, uint32_t idx, uint32_t& start, uint32_t& len) {
    const uint32_t base = total / parts;
    const uint32_t extra = total % parts;
    len = base + (idx < extra ? 1u : 0u);
    start = idx * base + (idx < extra ? idx : extra);
}

void kernel_main() {
    const uint32_t b_addr = get_arg_val<uint32_t>(0);
    const uint32_t block_start = get_arg_val<uint32_t>(1);
    const uint32_t num_blocks = get_arg_val<uint32_t>(2);

    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t Nt = get_compile_time_arg_val(2);
    constexpr uint32_t Kb = get_compile_time_arg_val(4);
    constexpr uint32_t Nb = get_compile_time_arg_val(5);
    constexpr uint32_t NB = get_compile_time_arg_val(6);
    constexpr uint32_t m_blocks = get_compile_time_arg_val(7);
    constexpr uint32_t n_blocks = get_compile_time_arg_val(8);

    constexpr uint32_t d1 = get_compile_time_arg_val(10);
    constexpr uint32_t d2 = get_compile_time_arg_val(11);
    constexpr uint32_t d3 = get_compile_time_arg_val(12);
    constexpr uint32_t sb0 = get_compile_time_arg_val(13);
    constexpr uint32_t sb1 = get_compile_time_arg_val(14);
    constexpr uint32_t sb2 = get_compile_time_arg_val(15);
    constexpr uint32_t sb3 = get_compile_time_arg_val(16);

    constexpr auto ba = TensorAccessorArgs<17>();
    const auto bs = TensorAccessor(ba, b_addr);

    constexpr uint32_t W_SLOT = NB * Kb * Nb;
    const uint32_t wb = get_local_cb_interface(1).fifo_page_size;
    Noc noc;
    DataflowBuffer cw(1);

    const uint32_t mn_blocks = m_blocks * n_blocks;
    for (uint32_t bi = block_start; bi < block_start + num_blocks; ++bi) {
        const uint32_t batch = bi / mn_blocks;
        const uint32_t rem = bi - batch * mn_blocks;
        const uint32_t mb_idx = rem / n_blocks;
        const uint32_t nb_idx = rem - mb_idx * n_blocks;

        uint32_t n0 = 0, nb = 0;
        split_range(Nt, n_blocks, nb_idx, n0, nb);

        uint32_t tmp = batch;
        const uint32_t i3 = tmp % d3;
        tmp /= d3;
        const uint32_t i2 = tmp % d2;
        tmp /= d2;
        const uint32_t i1 = tmp % d1;
        const uint32_t i0 = tmp / d1;

        const uint32_t bb_idx = i0 * sb0 + i1 * sb1 + i2 * sb2 + i3 * sb3;
        const uint32_t b_batch_base = bb_idx * NB * Kt * Nt;

        for (uint32_t k0 = 0; k0 < Kt; k0 += Kb) {
            const uint32_t kb = (Kt - k0) < Kb ? (Kt - k0) : Kb;
            cw.reserve_back(W_SLOT);
            for (uint32_t j = 0; j < NB; ++j) {
                for (uint32_t kt = 0; kt < kb; ++kt) {
                    const uint32_t src_row = b_batch_base + (j * Kt + k0 + kt) * Nt + n0;
                    const uint32_t dst_base = (j * kb + kt) * nb;
                    for (uint32_t n = 0; n < nb; ++n) {
                        noc.async_read(bs, cw, wb, {.page_id = src_row + n}, {.offset_bytes = (dst_base + n) * wb});
                    }
                }
            }
            noc.async_read_barrier();
            cw.push_back(W_SLOT);
        }
    }
}
