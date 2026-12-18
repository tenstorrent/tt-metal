// SPDX-License-Identifier: Apache-2.0
// Post-attention reducer R (BRISC). Workers write their sum-of-squares partial (rows < B of face 0) into slot
// round*NW + w of R's cb_x (R sits outside the worker rectangle) and bump sem_rp. Per round R exposes the NW
// slots to its compute, then multicasts the resulting rinv tile into every worker's cb_rinv and sets
// sem_rinv = round.
// Compile-time args: cb_x, cb_rinv, sem_rp, sem_rinv, NW, NROUNDS
// Runtime args: mx0, my0, mx1, my1, n_rect
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

constexpr uint32_t cb_x = get_compile_time_arg_val(0);
constexpr uint32_t cb_rinv = get_compile_time_arg_val(1);
constexpr uint32_t sem_rp_id = get_compile_time_arg_val(2);
constexpr uint32_t sem_rinv_id = get_compile_time_arg_val(3);
constexpr uint32_t NW = get_compile_time_arg_val(4);
constexpr uint32_t NROUNDS = get_compile_time_arg_val(5);
constexpr uint32_t cb_prof = get_compile_time_arg_val(6);
constexpr uint32_t sem_rg_id = get_compile_time_arg_val(7);
constexpr uint32_t T16 = 2048, T32 = 4096;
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
    const uint32_t mx0 = get_arg_val<uint32_t>(a++);
    const uint32_t my0 = get_arg_val<uint32_t>(a++);
    const uint32_t mx1 = get_arg_val<uint32_t>(a++);
    const uint32_t my1 = get_arg_val<uint32_t>(a++);
    const uint32_t n_rect = get_arg_val<uint32_t>(a++);
    const uint32_t gx = get_arg_val<uint32_t>(a++);
    const uint32_t gy = get_arg_val<uint32_t>(a++);

#ifdef P4_PROF
    volatile tt_l1_ptr uint32_t* prof = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_prof));
#endif
    STAMP(0);
    // zero the slots once: workers only write rows < B of face 0
    const uint32_t x_base = get_write_ptr(cb_x);
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < NROUNDS * NW * T16; off += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, x_base + off, MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();

    volatile tt_l1_ptr uint32_t* rp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_rp_id));
    const uint32_t sem_rinv = get_semaphore(sem_rinv_id);
    volatile tt_l1_ptr uint32_t* rinv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_rinv);
    for (uint32_t r = 1; r <= NROUNDS; ++r) {
        cb_reserve_back(cb_x, NW);
        noc_semaphore_wait_min(rp, r * NW);
        STAMP(3 * r - 2);
        cb_push_back(cb_x, NW);
        cb_wait_front(cb_rinv, 1);
        STAMP(3 * r - 1);
        const uint32_t src = get_read_ptr(cb_rinv);
        noc_async_write_multicast(src, mcast_addr(mx0, my0, mx1, my1, src), T32, n_rect);
        *rinv = r;
        noc_semaphore_set_multicast(sem_rinv, mcast_addr(mx0, my0, mx1, my1, sem_rinv), n_rect);
        noc_async_write_barrier();
        cb_pop_front(cb_rinv, 1);
        if (r == 2) {
            noc_semaphore_inc(get_noc_addr(gx, gy, get_semaphore(sem_rg_id)), 1);
        }
        STAMP(3 * r);
    }
#ifdef P4_PROF
    {
        constexpr auto prof_args = TensorAccessorArgs<8>();
        const auto prof_t = TensorAccessor(prof_args, get_arg_val<uint32_t>(7), 256);
        noc_async_write(get_write_ptr(cb_prof), prof_t.get_noc_addr(get_arg_val<uint32_t>(8)), 256);
        noc_async_write_barrier();
    }
#endif
}
