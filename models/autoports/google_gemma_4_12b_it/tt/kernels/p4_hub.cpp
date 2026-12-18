// SPDX-License-Identifier: Apache-2.0
// Post-attention hub F (BRISC): reads the attention rows [32, KTO tiles] into its cb_a and multicasts them to the
// worker rectangle (F sits outside it), then tells the fabric RISC it may announce readiness to the peer chip
// (the peer then writes its partials into F's cb_a). For each all-reduce round it waits until the peer's
// partials have landed and signals the workers (sem_rem = round).
//
// Compile-time args: cb_a, KTO, sem_in0, sem_rd, sem_rem, sem_go, NPK (packets per all-reduce), NROUNDS,
//                    then TensorAccessor args of the attention tensor
// Runtime args: attn_addr, mx0, my0, mx1, my1, n_rect, prof_addr, prof_row (0, 0 without P4_PROF), ready_addr
// (global ready semaphore, 0: no chip alignment)
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

constexpr uint32_t cb_a = get_compile_time_arg_val(0);
constexpr uint32_t KTO = get_compile_time_arg_val(1);
constexpr uint32_t sem_in0_id = get_compile_time_arg_val(2);
constexpr uint32_t sem_rd_id = get_compile_time_arg_val(3);
constexpr uint32_t sem_rem_id = get_compile_time_arg_val(4);
constexpr uint32_t sem_go_id = get_compile_time_arg_val(5);
constexpr uint32_t NPK = get_compile_time_arg_val(6);
constexpr uint32_t NROUNDS = get_compile_time_arg_val(7);
constexpr uint32_t TH = get_compile_time_arg_val(9);
constexpr uint32_t T16 = TH * 64;
constexpr uint32_t cb_prof = get_compile_time_arg_val(8);
#ifdef P4_PROF
#define STAMP(i) prof[i] = get_timestamp_32b()
#else
#define STAMP(i)
#endif

FORCE_INLINE uint64_t mcast_addr(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t addr) {
    if (noc_index == 0) {
        return get_noc_multicast_addr(x0, y0, x1, y1, addr);
    }
    return get_noc_multicast_addr(x1, y1, x0, y0, addr);
}

void kernel_main() {
    uint32_t a = 0;
    const uint32_t attn_addr = get_arg_val<uint32_t>(a++);
    const uint32_t mx0 = get_arg_val<uint32_t>(a++);
    const uint32_t my0 = get_arg_val<uint32_t>(a++);
    const uint32_t mx1 = get_arg_val<uint32_t>(a++);
    const uint32_t my1 = get_arg_val<uint32_t>(a++);
    const uint32_t n_rect = get_arg_val<uint32_t>(a++);
    constexpr auto attn_args = TensorAccessorArgs<10>();
    const auto attn = TensorAccessor(attn_args, attn_addr, 2048);

#ifdef P4_PROF
    volatile tt_l1_ptr uint32_t* prof = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_prof));
#endif
    STAMP(0);
    const uint32_t a_base = get_write_ptr(cb_a);
    for (uint32_t t = 0; t < KTO; ++t) {
        // a [TH,32] tile is face 0 rows 0..TH-1 then face 1 rows 0..TH-1 of the [32,32] tile
        const uint64_t src = attn.get_noc_addr(t);
        if constexpr (TH == 32) {
            noc_async_read(src, a_base + t * T16, T16);
        } else {
            noc_async_read(src, a_base + t * T16, TH * 32);
            noc_async_read(src + 512, a_base + t * T16 + TH * 32, TH * 32);
        }
    }
    noc_async_read_barrier();
    STAMP(1);
    noc_async_write_multicast(a_base, mcast_addr(mx0, my0, mx1, my1, a_base), KTO * T16, n_rect);
    const uint32_t ready_addr = get_arg_val<uint32_t>(8);
    volatile tt_l1_ptr uint32_t* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_go_id));
    if (ready_addr != 0) {
        // align the chips: cb_a is free once the multicast left, let the fabric RISC announce readiness, and release
        // the workers' O stage only when the peer's readiness arrived (both chips are in this program)
        noc_async_write_barrier();
        *go = 1;
        volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
        noc_semaphore_wait_min(ready, 1);
    }
    const uint32_t sem_in0 = get_semaphore(sem_in0_id);
    volatile tt_l1_ptr uint32_t* sem_in0_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_in0);
    *sem_in0_ptr = 1;
    noc_semaphore_set_multicast(sem_in0, mcast_addr(mx0, my0, mx1, my1, sem_in0), n_rect);
    noc_async_write_barrier();
    STAMP(2);
    // cb_a is free now: let the fabric RISC announce readiness
    *go = 1;

    volatile tt_l1_ptr uint32_t* rd = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_rd_id));
    const uint32_t sem_rem = get_semaphore(sem_rem_id);
    volatile tt_l1_ptr uint32_t* rem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_rem);
    for (uint32_t r = 1; r <= NROUNDS; ++r) {
        noc_semaphore_wait_min(rd, r * NPK);
        STAMP(2 + r);
        *rem = r;
        noc_semaphore_set_multicast(sem_rem, mcast_addr(mx0, my0, mx1, my1, sem_rem), n_rect);
        noc_async_write_barrier();
    }
#ifdef P4_PROF
    {
        constexpr auto prof_args = TensorAccessorArgs<attn_args.next_compile_time_args_offset()>();
        const auto prof_t = TensorAccessor(prof_args, get_arg_val<uint32_t>(6), 256);
        volatile tt_l1_ptr uint32_t* done = prof + 63;
        while (*done != 0xabcd1234u) {
            invalidate_l1_cache();
        }
        *done = 0;
        noc_async_write(get_write_ptr(cb_prof), prof_t.get_noc_addr(get_arg_val<uint32_t>(7)), 256);
        noc_async_write_barrier();
    }
#endif
}
