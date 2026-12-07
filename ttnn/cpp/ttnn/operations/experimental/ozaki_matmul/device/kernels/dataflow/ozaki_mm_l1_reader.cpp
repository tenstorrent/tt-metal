// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t a_addr = get_arg_val<uint32_t>(0);
    const uint32_t b_addr = get_arg_val<uint32_t>(1);
    const uint32_t bi_addr = get_arg_val<uint32_t>(2);
    const uint32_t re_addr = get_arg_val<uint32_t>(3);
    const uint32_t row0 = get_arg_val<uint32_t>(4);
    const uint32_t nrows = get_arg_val<uint32_t>(5);
    const uint32_t col0 = get_arg_val<uint32_t>(6);
    const uint32_t nt = get_arg_val<uint32_t>(7);
#if USE_KSPLIT
    const uint32_t kmem = get_arg_val<uint32_t>(8);
    const uint32_t ngm = get_arg_val<uint32_t>(9);
#endif

    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t NA = get_compile_time_arg_val(2);
    constexpr uint32_t NB = get_compile_time_arg_val(3);
    constexpr uint32_t KS = get_compile_time_arg_val(4);

    constexpr auto aa = TensorAccessorArgs<5>();
    constexpr auto ba = TensorAccessorArgs<aa.next_compile_time_args_offset()>();
    const auto as = TensorAccessor(aa, a_addr);
    const auto bs = TensorAccessor(ba, b_addr);

#if HAS_BIAS
    constexpr auto bia = TensorAccessorArgs<ba.next_compile_time_args_offset()>();
    const auto bis = TensorAccessor(bia, bi_addr);
    constexpr uint32_t next_off = bia.next_compile_time_args_offset();
#else
    (void)bi_addr;
    constexpr uint32_t next_off = ba.next_compile_time_args_offset();
#endif

#if HAS_RESID
    constexpr auto rea = TensorAccessorArgs<next_off>();
    const auto res = TensorAccessor(rea, re_addr);
#else
    (void)re_addr;
#endif

    const uint32_t ab = get_local_cb_interface(0).fifo_page_size;
    const uint32_t wb = get_local_cb_interface(1).fifo_page_size;
    Noc noc;
    DataflowBuffer ca(0);
    DataflowBuffer cw(1);
#if USE_KSPLIT
    DataflowBuffer cs(2);
    const uint32_t free_sem_addr = get_semaphore(0);
    volatile tt_l1_ptr uint32_t* data_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
#endif
#if HAS_BIAS
    DataflowBuffer cb_bi(3);
#endif
#if HAS_RESID
    DataflowBuffer cb_re(10);
#endif

    // Prologue: load distinct B slices for columns [col0, col0 + nt) into L1 once.
    const uint32_t w_tiles = NB * Kt * nt;
    cw.reserve_back(w_tiles);
    for (uint32_t j = 0; j < NB; ++j) {
        for (uint32_t kt = 0; kt < Kt; ++kt) {
            const uint32_t src_row = (j * Kt + kt) * Nt + col0;
            const uint32_t dst_base = (j * Kt + kt) * nt;
            for (uint32_t n = 0; n < nt; ++n) {
                noc.async_read(bs, cw, wb, {.page_id = src_row + n}, {.offset_bytes = (dst_base + n) * wb});
            }
        }
    }
    noc.async_read_barrier();
    cw.push_back(w_tiles);

#if HAS_BIAS
    cb_bi.reserve_back(nt);
    for (uint32_t n = 0; n < nt; ++n) {
        noc.async_read(bis, cb_bi, ab, {.page_id = col0 + n}, {.offset_bytes = n * ab});
    }
    noc.async_read_barrier();
    cb_bi.push_back(nt);
#endif

#if USE_KSPLIT
    const uint32_t kt0 = kmem * KS;
#else
    constexpr uint32_t kt0 = 0;
#endif

    for (uint32_t ri = 0; ri < nrows; ++ri) {
        const uint32_t row = row0 + ri;
        ca.reserve_back(KS);
        for (uint32_t kt = 0; kt < KS; ++kt) {
            noc.async_read(as, ca, ab, {.page_id = row * Kt + kt0 + kt}, {.offset_bytes = kt * ab});
        }
        noc.async_read_barrier();
        ca.push_back(KS);

#if USE_KSPLIT
        // Reserve a gathered-slice slot, notify all row-group members, and wait for their slices to arrive.
        cs.reserve_back(NA * Kt);
        for (uint32_t d = 0; d < ngm; ++d) {
            noc_semaphore_inc(
                get_noc_addr(get_arg_val<uint32_t>(10 + 2 * d), get_arg_val<uint32_t>(11 + 2 * d), free_sem_addr), 1);
        }
        noc_semaphore_wait_min(data_sem, ngm * (ri + 1));
        cs.push_back(NA * Kt);
#endif

#if HAS_RESID
        cb_re.reserve_back(nt);
        for (uint32_t n = 0; n < nt; ++n) {
            noc.async_read(res, cb_re, ab, {.page_id = row * Nt + col0 + n}, {.offset_bytes = n * ab});
        }
        noc.async_read_barrier();
        cb_re.push_back(nt);
#endif
    }
}
