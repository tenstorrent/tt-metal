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
    const uint32_t a_addr = get_arg_val<uint32_t>(0);
    const uint32_t o_addr = get_arg_val<uint32_t>(1);
    const uint32_t bi_addr = get_arg_val<uint32_t>(2);
    const uint32_t re_addr = get_arg_val<uint32_t>(3);
    const uint32_t block_start = get_arg_val<uint32_t>(4);
    const uint32_t num_blocks = get_arg_val<uint32_t>(5);

    constexpr uint32_t Mt = get_compile_time_arg_val(0);
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t Nt = get_compile_time_arg_val(2);
    constexpr uint32_t Mb = get_compile_time_arg_val(3);
    constexpr uint32_t Kb = get_compile_time_arg_val(4);
    constexpr uint32_t Nb = get_compile_time_arg_val(5);
    constexpr uint32_t m_blocks = get_compile_time_arg_val(6);
    constexpr uint32_t n_blocks = get_compile_time_arg_val(7);

    constexpr uint32_t d1 = get_compile_time_arg_val(9);
    constexpr uint32_t d2 = get_compile_time_arg_val(10);
    constexpr uint32_t d3 = get_compile_time_arg_val(11);
    constexpr uint32_t sa0 = get_compile_time_arg_val(12);
    constexpr uint32_t sa1 = get_compile_time_arg_val(13);
    constexpr uint32_t sa2 = get_compile_time_arg_val(14);
    constexpr uint32_t sa3 = get_compile_time_arg_val(15);
    constexpr uint32_t sbi0 = get_compile_time_arg_val(16);
    constexpr uint32_t sbi1 = get_compile_time_arg_val(17);
    constexpr uint32_t sbi2 = get_compile_time_arg_val(18);
    constexpr uint32_t sbi3 = get_compile_time_arg_val(19);

    constexpr auto aa = TensorAccessorArgs<20>();
    constexpr auto oa = TensorAccessorArgs<aa.next_compile_time_args_offset()>();
    const auto as = TensorAccessor(aa, a_addr);
    const auto os = TensorAccessor(oa, o_addr);

#if HAS_BIAS
    constexpr auto bia = TensorAccessorArgs<oa.next_compile_time_args_offset()>();
    const auto bis = TensorAccessor(bia, bi_addr);
    constexpr uint32_t next_off = bia.next_compile_time_args_offset();
#else
    (void)bi_addr;
    (void)sbi0;
    (void)sbi1;
    (void)sbi2;
    (void)sbi3;
    constexpr uint32_t next_off = oa.next_compile_time_args_offset();
#endif

#if HAS_RESID
    constexpr auto rea = TensorAccessorArgs<next_off>();
    const auto res = TensorAccessor(rea, re_addr);
#else
    (void)re_addr;
#endif

    const uint32_t ab = get_local_cb_interface(0).fifo_page_size;
    const uint32_t ob = get_local_cb_interface(16).fifo_page_size;
    Noc noc;
    DataflowBuffer ca(0);
    DataflowBuffer co(16);
#if HAS_BIAS
    DataflowBuffer cb_bi(3);
#endif
#if HAS_RESID
    DataflowBuffer cb_re(10);
#endif

    const uint32_t mn_blocks = m_blocks * n_blocks;
    for (uint32_t bi = block_start; bi < block_start + num_blocks; ++bi) {
        const uint32_t batch = bi / mn_blocks;
        const uint32_t rem = bi - batch * mn_blocks;
        const uint32_t mb_idx = rem / n_blocks;
        const uint32_t nb_idx = rem - mb_idx * n_blocks;

        uint32_t m0 = 0, mb = 0;
        uint32_t n0 = 0, nb = 0;
        split_range(Mt, m_blocks, mb_idx, m0, mb);
        split_range(Nt, n_blocks, nb_idx, n0, nb);

        uint32_t tmp = batch;
        const uint32_t i3 = tmp % d3;
        tmp /= d3;
        const uint32_t i2 = tmp % d2;
        tmp /= d2;
        const uint32_t i1 = tmp % d1;
        const uint32_t i0 = tmp / d1;

        const uint32_t ba_idx = i0 * sa0 + i1 * sa1 + i2 * sa2 + i3 * sa3;
        const uint32_t a_batch_base = ba_idx * Mt * Kt;

#if HAS_BIAS
        const uint32_t bbi_idx = i0 * sbi0 + i1 * sbi1 + i2 * sbi2 + i3 * sbi3;
        cb_bi.reserve_back(Nb);
        for (uint32_t n = 0; n < nb; ++n) {
            noc.async_read(bis, cb_bi, ab, {.page_id = bbi_idx * Nt + n0 + n}, {.offset_bytes = n * ab});
        }
        noc.async_read_barrier();
        cb_bi.push_back(Nb);
#endif

#if NEED_ACC
        // Stream A across all K-blocks in parallel with Reader streaming B on the other NoC.
        for (uint32_t k0 = 0; k0 < Kt; k0 += Kb) {
            const uint32_t kb = (Kt - k0) < Kb ? (Kt - k0) : Kb;
            for (uint32_t m = 0; m < mb; ++m) {
                const uint32_t a_row_base = a_batch_base + (m0 + m) * Kt + k0;
                ca.reserve_back(Kb);
                for (uint32_t kt = 0; kt < kb; ++kt) {
                    noc.async_read(as, ca, ab, {.page_id = a_row_base + kt}, {.offset_bytes = kt * ab});
                }
                noc.async_read_barrier();
                ca.push_back(Kb);
            }
        }

#if DIRECT_L1_ACC
        // Compute accumulated the entire (mb x nb) output directly into cb_o (fixed Mb*Nb slot).
        co.wait_front(Mb * Nb);
        for (uint32_t m = 0; m < mb; ++m) {
            const uint32_t out_row_base = (batch * Mt + m0 + m) * Nt + n0;
            for (uint32_t n = 0; n < nb; ++n) {
                noc.async_write(
                    co, os, ob, {.offset_bytes = (m * nb + n) * ob}, {.page_id = out_row_base + n});
            }
        }
        noc.async_writes_flushed();
        co.pop_front(Mb * Nb);
#else
        // Epilogue pass: stream optional residual per row and write cb_o rows to DRAM.
        for (uint32_t m = 0; m < mb; ++m) {
#if HAS_RESID
            const uint32_t r_row_base = (batch * Mt + m0 + m) * Nt + n0;
            cb_re.reserve_back(Nb);
            for (uint32_t n = 0; n < nb; ++n) {
                noc.async_read(res, cb_re, ab, {.page_id = r_row_base + n}, {.offset_bytes = n * ab});
            }
            noc.async_read_barrier();
            cb_re.push_back(Nb);
#endif
            const uint32_t out_row_base = (batch * Mt + m0 + m) * Nt + n0;
            co.wait_front(Nb);
            for (uint32_t n = 0; n < nb; ++n) {
                noc.async_write(co, os, ob, {.offset_bytes = n * ob}, {.page_id = out_row_base + n});
            }
            noc.async_writes_flushed();
            co.pop_front(Nb);
        }
#endif

#else
        // Single K-block (Kt <= Kb): pipeline A (+ optional residual) prefetch for row m with O writeback of row m - 1.
        for (uint32_t m = 0; m < mb; ++m) {
            const uint32_t a_row_base = a_batch_base + (m0 + m) * Kt;
            ca.reserve_back(Kb);
            for (uint32_t kt = 0; kt < Kt; ++kt) {
                noc.async_read(as, ca, ab, {.page_id = a_row_base + kt}, {.offset_bytes = kt * ab});
            }
            noc.async_read_barrier();
            ca.push_back(Kb);

#if HAS_RESID
            const uint32_t r_row_base = (batch * Mt + m0 + m) * Nt + n0;
            cb_re.reserve_back(Nb);
            for (uint32_t n = 0; n < nb; ++n) {
                noc.async_read(res, cb_re, ab, {.page_id = r_row_base + n}, {.offset_bytes = n * ab});
            }
            noc.async_read_barrier();
            cb_re.push_back(Nb);
#endif

            if (m > 0) {
                const uint32_t prev_row_base = (batch * Mt + m0 + m - 1) * Nt + n0;
                co.wait_front(Nb);
                for (uint32_t n = 0; n < nb; ++n) {
                    noc.async_write(co, os, ob, {.offset_bytes = n * ob}, {.page_id = prev_row_base + n});
                }
                noc.async_writes_flushed();
                co.pop_front(Nb);
            }
        }
        {
            const uint32_t last_row_base = (batch * Mt + m0 + mb - 1) * Nt + n0;
            co.wait_front(Nb);
            for (uint32_t n = 0; n < nb; ++n) {
                noc.async_write(co, os, ob, {.offset_bytes = n * ob}, {.page_id = last_row_base + n});
            }
            noc.async_writes_flushed();
            co.pop_front(Nb);
        }
#endif
    }
    noc.async_write_barrier();
}
