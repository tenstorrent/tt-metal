// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t o_addr = get_arg_val<uint32_t>(0);
    const uint32_t row0 = get_arg_val<uint32_t>(1);
    const uint32_t nrows = get_arg_val<uint32_t>(2);
    const uint32_t col0 = get_arg_val<uint32_t>(3);
    const uint32_t nt = get_arg_val<uint32_t>(4);

    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t NA = get_compile_time_arg_val(2);
    constexpr uint32_t KS = get_compile_time_arg_val(3);
    constexpr auto oa = TensorAccessorArgs<4>();
    const auto os = TensorAccessor(oa, o_addr);

    const uint32_t ob = get_local_cb_interface(16).fifo_page_size;
    Noc noc;
    DataflowBuffer co(16);

#if USE_KSPLIT
    const uint32_t kmem = get_arg_val<uint32_t>(5);
    const uint32_t ngm = get_arg_val<uint32_t>(6);
    volatile tt_l1_ptr uint32_t* free_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    const uint32_t data_sem_addr = get_semaphore(1);
    DataflowBuffer cx(11);
    const uint32_t sb = get_local_cb_interface(2).fifo_page_size;
    // Immutable L1 base address of cb_s (CB 2), identical on every core in the row-group.
    const uint32_t cs_base = get_local_cb_interface(2).fifo_limit - get_local_cb_interface(2).fifo_size;
    const uint32_t slot_bytes = NA * Kt * sb;
#else
    (void)Kt;
    (void)NA;
    (void)KS;
#endif

    for (uint32_t ri = 0; ri < nrows; ++ri) {
        const uint32_t row = row0 + ri;
#if USE_KSPLIT
        cx.wait_front(NA * KS);
        const uint32_t src = get_read_ptr(11);
        noc_semaphore_wait_min(free_sem, ngm * (ri + 1));
        const uint32_t slot = cs_base + (ri & 1u) * slot_bytes;
        for (uint32_t d = 0; d < ngm; ++d) {
            const uint32_t dx = get_arg_val<uint32_t>(7 + 2 * d);
            const uint32_t dy = get_arg_val<uint32_t>(8 + 2 * d);
            for (uint32_t k = 0; k < NA; ++k) {
                noc_async_write(
                    src + k * KS * sb, get_noc_addr(dx, dy, slot + (k * Kt + kmem * KS) * sb), KS * sb);
            }
        }
        noc_async_write_barrier();
        for (uint32_t d = 0; d < ngm; ++d) {
            noc_semaphore_inc(
                get_noc_addr(get_arg_val<uint32_t>(7 + 2 * d), get_arg_val<uint32_t>(8 + 2 * d), data_sem_addr), 1);
        }
        cx.pop_front(NA * KS);
#endif

        co.wait_front(nt);
        for (uint32_t n = 0; n < nt; ++n) {
            noc.async_write(co, os, ob, {.offset_bytes = n * ob}, {.page_id = row * Nt + col0 + n});
        }
        noc.async_writes_flushed();
        co.pop_front(nt);
    }
    noc.async_write_barrier();
}
