// SPDX-License-Identifier: Apache-2.0
// Prefill matmul, activation multicast and output writer. The sender core's weight reader (pmm_in1.cpp) stages each
// [MB x BW] activation block (bf16 tiles, row-major) in CB_XS; this kernel multicasts it (loopback) to every core of
// the grid rectangle, into the same CB_IN0 slot
// (all cores walk CB_IN0 identically). After each M block the core writes its output tiles: compute pushes them in
// subblock order (SH x SW subblocks, row-major over the [MB x PN] block); tile (r, j) goes to row m0 + r, column
// n = bank + 8 * (j0 + j), only for j < nvalid.
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t CB_IN0 = 0;
constexpr uint32_t CB_OUT = 4;
constexpr uint32_t CB_XS = 2;
constexpr uint32_t MB = get_named_compile_time_arg_val("mb");
constexpr uint32_t BW = get_named_compile_time_arg_val("bw");
constexpr uint32_t NKB = get_named_compile_time_arg_val("nkb");
constexpr uint32_t NMB = get_named_compile_time_arg_val("nmb");
constexpr uint32_t KT = get_named_compile_time_arg_val("kt");
constexpr uint32_t NT = get_named_compile_time_arg_val("nt");
constexpr uint32_t PN = get_named_compile_time_arg_val("pn");
constexpr uint32_t SH = get_named_compile_time_arg_val("sh");
constexpr uint32_t SW = get_named_compile_time_arg_val("sw");
constexpr uint32_t NDESTS = get_named_compile_time_arg_val("n_dests");  // multicast rectangle cores other than self
constexpr uint32_t NREADY = get_named_compile_time_arg_val("n_ready");  // compute cores other than the sender
constexpr uint32_t ATB = 2048;  // bf16 tile
constexpr uint32_t BLK = MB * BW;

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    uint32_t a = 0;
    const uint32_t is_sender = get_arg_val<uint32_t>(a++);
    const uint32_t sx = get_arg_val<uint32_t>(a++);
    const uint32_t sy = get_arg_val<uint32_t>(a++);
    const uint32_t x0 = get_arg_val<uint32_t>(a++);
    const uint32_t y0 = get_arg_val<uint32_t>(a++);
    const uint32_t x1 = get_arg_val<uint32_t>(a++);
    const uint32_t y1 = get_arg_val<uint32_t>(a++);
    const uint32_t bank = get_arg_val<uint32_t>(a++);
    const uint32_t j0 = get_arg_val<uint32_t>(a++);
    const uint32_t nvalid = get_arg_val<uint32_t>(a++);

    const InterleavedAddrGen<true> og = {.bank_base_address = out_addr, .page_size = ATB};
    const uint32_t ready_addr = get_semaphore(0);
    const uint32_t valid_addr = get_semaphore(1);
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
    volatile tt_l1_ptr uint32_t* valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_addr);
    const uint64_t sender_ready = get_noc_addr(sx, sy, ready_addr);
    // NOC1 multicast takes the rectangle's corners in its own direction (start = larger coordinates)
    const uint64_t mc_data_base =
        noc_index == 1 ? get_noc_multicast_addr(x1, y1, x0, y0, 0) : get_noc_multicast_addr(x0, y0, x1, y1, 0);
    const uint64_t mc_valid = noc_index == 1 ? get_noc_multicast_addr(x1, y1, x0, y0, valid_addr)
                                             : get_noc_multicast_addr(x0, y0, x1, y1, valid_addr);

    for (uint32_t mb = 0; mb < NMB; ++mb) {
        for (uint32_t kb = 0; kb < NKB; ++kb) {
            cb_reserve_back(CB_IN0, BLK);
            const uint32_t l1 = get_write_ptr(CB_IN0);
#ifdef PMM_ABLATE_X
            if (is_sender) {
                cb_wait_front(CB_XS, BLK);
                cb_pop_front(CB_XS, BLK);
            }
            if (false) {
#else
            if (is_sender) {
#endif
                cb_wait_front(CB_XS, BLK);
                const uint32_t src = get_read_ptr(CB_XS);
                if constexpr (NDESTS > 0) {
                    noc_semaphore_wait(ready, NREADY);
                    noc_semaphore_set(ready, 0);
                }
                noc_async_write_multicast_loopback_src(src, mc_data_base | l1, BLK * ATB, NDESTS + 1, true);
                if constexpr (NDESTS > 0) {
                    *valid = 1;
                    noc_semaphore_set_multicast(valid_addr, mc_valid, NDESTS);
                }
                noc_async_write_barrier();
                cb_pop_front(CB_XS, BLK);
            } else
#ifdef PMM_ABLATE_X
                if (false)
#endif
            {
                noc_semaphore_set(valid, 0);
                noc_semaphore_inc(sender_ready, 1);
                noc_semaphore_wait(valid, 1);
            }
            cb_push_back(CB_IN0, BLK);
        }
        // output tiles of this M block
        for (uint32_t sb_r = 0; sb_r < MB / SH; ++sb_r) {
            for (uint32_t sb_c = 0; sb_c < PN / SW; ++sb_c) {
                cb_wait_front(CB_OUT, SH * SW);
                uint32_t rd = get_read_ptr(CB_OUT);
                for (uint32_t r = 0; r < SH; ++r) {
                    const uint32_t m = mb * MB + sb_r * SH + r;
                    for (uint32_t c = 0; c < SW; ++c) {
                        const uint32_t j = sb_c * SW + c;
                        if (j < nvalid) {
                            noc_async_write_tile(m * NT + bank + 8 * (j0 + j), og, rd);
                        }
                        rd += ATB;
                    }
                }
                noc_async_write_barrier();
                cb_pop_front(CB_OUT, SH * SW);
            }
        }
    }
}
