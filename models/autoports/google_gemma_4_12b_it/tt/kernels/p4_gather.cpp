// SPDX-License-Identifier: Apache-2.0
// Post-attention gather hub G (BRISC), outside the worker rectangle. Workers write their x1 tiles into G's cb_x and
// their h tiles into G's cb_a ([TH, 32] tiles), then bump sem_xg / sem_hg. G
// multicasts each assembled buffer once to the rectangle (same addresses) and sets sem_x / sem_h = 1 there.
// (24 concurrent worker multicasts into the same rectangle measured 7-13x slower than gather + one multicast.)
// Compile-time args: cb_a, cb_x, sem_xg, sem_hg, sem_x, sem_h, NW, PROF slot
// Runtime args: mx0, my0, mx1, my1, n_rect [, prof_addr]
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

constexpr uint32_t cb_a = get_compile_time_arg_val(0);
constexpr uint32_t cb_x = get_compile_time_arg_val(1);
constexpr uint32_t sem_xg_id = get_compile_time_arg_val(2);
constexpr uint32_t sem_hg_id = get_compile_time_arg_val(3);
constexpr uint32_t sem_x_id = get_compile_time_arg_val(4);
constexpr uint32_t sem_h_id = get_compile_time_arg_val(5);
constexpr uint32_t NW = get_compile_time_arg_val(6);
constexpr uint32_t cb_prof = get_compile_time_arg_val(7);
constexpr uint32_t sem_rg_id = get_compile_time_arg_val(8);  // R -> G: rinv round 2 multicast done
constexpr uint32_t TH = get_compile_time_arg_val(9);
constexpr uint32_t T16 = TH * 64, KTX = 120, KTH = 240;
// ROLE 0 (BRISC, NOC1): first half of each buffer, then the semaphore multicast once both halves landed.
// ROLE 1 (NCRISC, NOC0): second half of each buffer, then sets the local sem_gh to the round (1: x, 2: h).
// One multicast per NoC: the two halves travel on separate links (one NoC's multicast measured ~24 GB/s).
// ROLE 2 (BRISC alone, default): the whole buffer on one NoC. The split (GEMMA4_P4_GSPLIT=1, -0.2 ms/step) hung once
// served (val22, 2026-12-19: chip 1's NCRISC half stuck in noc_cmd_buf_ready mid-multicast, ~22M P4 runs in).
constexpr uint32_t ROLE = get_compile_time_arg_val(10);
constexpr uint32_t sem_gh_id = get_compile_time_arg_val(11);
#ifdef P4_PROF
#define STAMP(i)                       \
    if constexpr (ROLE != 1) {         \
        prof[i] = get_timestamp_32b(); \
    }
#else
#define STAMP(i)
#endif

FORCE_INLINE uint64_t mcast_addr(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t addr) {
    if (noc_index == 0) {
        return get_noc_multicast_addr(x0, y0, x1, y1, addr);
    }
    return get_noc_multicast_addr(x1, y1, x0, y0, addr);
}

FORCE_INLINE void bcast(
    uint32_t src, uint32_t bytes, uint32_t sem_id, uint64_t mc_data, uint64_t mc_sem, uint32_t n, uint32_t round) {
    const uint32_t half = ROLE == 2 ? bytes : bytes / 2;
    volatile tt_l1_ptr uint32_t* gh = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_gh_id));
    if constexpr (ROLE == 1) {
        noc_async_write_multicast(src + half, mc_data + half, bytes - half, n);
        noc_async_write_barrier();
        *gh = round;
        return;
    }
    noc_async_write_multicast(src, mc_data, half, n);
    noc_async_write_barrier();
    if constexpr (ROLE == 0) {
        noc_semaphore_wait_min(gh, round);
    }
    const uint32_t s = get_semaphore(sem_id);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s) = 1;
    noc_semaphore_set_multicast(s, mc_sem, n);
    noc_async_write_barrier();
}

void kernel_main() {
    uint32_t a = 0;
    const uint32_t mx0 = get_arg_val<uint32_t>(a++);
    const uint32_t my0 = get_arg_val<uint32_t>(a++);
    const uint32_t mx1 = get_arg_val<uint32_t>(a++);
    const uint32_t my1 = get_arg_val<uint32_t>(a++);
    const uint32_t n_rect = get_arg_val<uint32_t>(a++);
    const uint32_t a_base = get_write_ptr(cb_a);
    const uint32_t x_base = get_write_ptr(cb_x);
#ifdef P4_PROF
    volatile tt_l1_ptr uint32_t* prof = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_prof));
#endif
    STAMP(0);

    STAMP(1);

    volatile tt_l1_ptr uint32_t* xg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_xg_id));
    noc_semaphore_wait_min(xg, NW);
    // let the reducer's small rinv multicast go first: concurrent multicasts to the rectangle serialize and
    // gate/up needs rinv2 after its first column pair, x1 before its first tile
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_rg_id)), 1);
    STAMP(2);
    bcast(
        x_base,
        KTX * T16,
        sem_x_id,
        mcast_addr(mx0, my0, mx1, my1, x_base),
        mcast_addr(mx0, my0, mx1, my1, get_semaphore(sem_x_id)),
        n_rect,
        1);

    STAMP(3);
    volatile tt_l1_ptr uint32_t* hg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_hg_id));
    noc_semaphore_wait_min(hg, NW);
    STAMP(4);
    bcast(
        a_base,
        KTH * T16,
        sem_h_id,
        mcast_addr(mx0, my0, mx1, my1, a_base),
        mcast_addr(mx0, my0, mx1, my1, get_semaphore(sem_h_id)),
        n_rect,
        2);
    STAMP(5);
#ifdef P4_PROF
    if constexpr (ROLE != 1) {
        constexpr auto prof_args = TensorAccessorArgs<12>();
        const auto prof_t = TensorAccessor(prof_args, get_arg_val<uint32_t>(5), 256);
        noc_async_write(get_write_ptr(cb_prof), prof_t.get_noc_addr(get_arg_val<uint32_t>(6)), 256);
        noc_async_write_barrier();
    }
#endif
}
