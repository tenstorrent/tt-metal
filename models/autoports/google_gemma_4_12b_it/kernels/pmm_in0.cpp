// SPDX-License-Identifier: Apache-2.0
// Prefill matmul, activation multicast and output writer (compute cores, BRISC). Activation block g (M block x K
// block, [MB x BW] bf16 tiles, row-major) is multicast by sender g % NS: its in1 kernel (pmm_wrecv.cpp) has staged
// the block in CB_XS; once every other compute core has credited it (ready semaphore on the sender, counted) it
// multicasts the block (loopback) into CB_IN0 slot g % S on every core of the grid rectangle, then sets that slot's
// valid word to g + 1 (linked, so it lands after the data). A core credits block g + A as soon as slot (g + A) % S
// is free (A = S - 2 blocks ahead), before it waits for block g, so the multicasts of A + 1 blocks by different
// senders overlap. Rotating senders spread the activation reads and multicasts over NS cores.
// After each M block the core writes its output tiles: compute pushes them in subblock order (SH x SW subblocks,
// row-major over the [MB x PN] block); tile (r, j) goes to row m0 + r, column n = bank + 8 * (j0 + j), j < nvalid.
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t CB_IN0 = 0;
constexpr uint32_t CB_XS = 2;
constexpr uint32_t CB_OUT = 4;
constexpr uint32_t MB = get_named_compile_time_arg_val("mb");
constexpr uint32_t BW = get_named_compile_time_arg_val("bw");
constexpr uint32_t NKB = get_named_compile_time_arg_val("nkb");
constexpr uint32_t NMB = get_named_compile_time_arg_val("nmb");
constexpr uint32_t NT = get_named_compile_time_arg_val("nt");
constexpr uint32_t PN = get_named_compile_time_arg_val("pn");
constexpr uint32_t SH = get_named_compile_time_arg_val("sh");
constexpr uint32_t SW = get_named_compile_time_arg_val("sw");
constexpr uint32_t NDESTS = get_named_compile_time_arg_val("n_dests");  // multicast rectangle cores other than self
constexpr uint32_t NREADY = get_named_compile_time_arg_val("n_ready");  // compute cores other than the sender
constexpr uint32_t NS = get_named_compile_time_arg_val("n_senders");
constexpr uint32_t ATB = 2048;  // bf16 tile
constexpr uint32_t BLK = MB * BW;
constexpr uint32_t S = get_named_compile_time_arg_val("in0_slots");
#ifdef PMM_IN0_NOAHEAD
constexpr uint32_t A = 0;  // probe: credit a block only once its slot is reserved
#else
constexpr uint32_t A = S - 2;  // credit-ahead distance
#endif
static_assert(S >= 3 && S <= 4, "in0 slots");
constexpr uint32_t SEM_READY = 0;
constexpr uint32_t SEM_TOKEN = 1;   // multicast turn: the previous block's sender hands it on after its acks
constexpr uint32_t SEM_VSRC = 4;    // sender's local copy of the valid word it multicasts
constexpr uint32_t SEM_VALID0 = 5;  // valid word of slot i: semaphore 5 + i

void kernel_main() {
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    uint32_t a = 0;
    const uint32_t my_s = get_arg_val<uint32_t>(a++);  // sender index, NS if not a sender
    const uint32_t x0 = get_arg_val<uint32_t>(a++);
    const uint32_t y0 = get_arg_val<uint32_t>(a++);
    const uint32_t x1 = get_arg_val<uint32_t>(a++);
    const uint32_t y1 = get_arg_val<uint32_t>(a++);
    const uint32_t bank = get_arg_val<uint32_t>(a++);
    const uint32_t j0 = get_arg_val<uint32_t>(a++);
    const uint32_t nvalid = get_arg_val<uint32_t>(a++);
    uint32_t sxy[NS][2];
    for (uint32_t s = 0; s < NS; ++s) {
        sxy[s][0] = get_arg_val<uint32_t>(a++);
        sxy[s][1] = get_arg_val<uint32_t>(a++);
    }

    const InterleavedAddrGen<true> og = {.bank_base_address = out_addr, .page_size = ATB};
    const uint32_t ready_addr = get_semaphore(SEM_READY);
    const uint32_t vsrc_addr = get_semaphore(SEM_VSRC);
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
    volatile tt_l1_ptr uint32_t* vsrc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(vsrc_addr);
    // NOC1 multicast takes the rectangle's corners in its own direction (start = larger coordinates)
    const uint64_t mc_data_base =
        noc_index == 1 ? get_noc_multicast_addr(x1, y1, x0, y0, 0) : get_noc_multicast_addr(x0, y0, x1, y1, 0);

    constexpr uint32_t G = NMB * NKB;
    // credit block c to its sender (a core does not credit its own blocks)
    auto credit = [&](uint32_t c) {
        const uint32_t cs = c % NS;
        if (c < G && cs != my_s) {
            noc_semaphore_inc(get_noc_addr(sxy[cs][0], sxy[cs][1], ready_addr), 1);
        }
    };
#ifndef PMM_ABLATE_X
    for (uint32_t c = 0; c < A; ++c) {
        credit(c);
    }
#endif
    // Multicasts of different senders into the same rectangle must not be in flight together (NOC multicast
    // deadlock): block g's sender waits for the turn token from block g - 1's sender, sent after that multicast's
    // acks. The sender of block 0 starts with the token.
    volatile tt_l1_ptr uint32_t* token = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_TOKEN));
    if (my_s == 0) {
        *token = 1;
    }
    uint32_t g = 0, own = 0, s = 0, slot = 0;
    for (uint32_t mb = 0; mb < NMB; ++mb) {
        for (uint32_t kb = 0; kb < NKB; ++kb, ++g, s = s + 1 == NS ? 0 : s + 1, slot = slot + 1 == S ? 0 : slot + 1) {
            // slots g .. g + A free (slot of g + A last held block g - 2)
            cb_reserve_back(CB_IN0, (A + 1) * BLK);
            const uint32_t l1 = get_write_ptr(CB_IN0);
            const uint32_t valid_addr = get_semaphore(SEM_VALID0 + slot);
#ifndef PMM_ABLATE_X
            credit(g + A);
#endif
            if (s == my_s) {
                cb_wait_front(CB_XS, BLK);
#ifndef PMM_ABLATE_X
                ++own;
#ifndef PMM_NO_TOKEN
                noc_semaphore_wait_min(token, own);
#endif
                noc_semaphore_wait_min(ready, NREADY * own);
                noc_async_write_multicast_loopback_src(
                    get_read_ptr(CB_XS), mc_data_base | l1, BLK * ATB, NDESTS + 1, true);
                *vsrc = g + 1;
                // loopback like the data it is linked to (same destination set)
                const uint64_t mc_valid = noc_index == 1 ? get_noc_multicast_addr(x1, y1, x0, y0, valid_addr)
                                                         : get_noc_multicast_addr(x0, y0, x1, y1, valid_addr);
                noc_semaphore_set_multicast_loopback_src(vsrc_addr, mc_valid, NDESTS + 1);
                noc_async_write_barrier();
                if (g + 1 < G) {
                    const uint32_t ns = s + 1 == NS ? 0 : s + 1;
                    if (ns == my_s) {
                        *token = *token + 1;
                    } else {
                        noc_semaphore_inc(get_noc_addr(sxy[ns][0], sxy[ns][1], get_semaphore(SEM_TOKEN)), 1);
                    }
                }
#endif
                cb_pop_front(CB_XS, BLK);
            } else {
#ifndef PMM_ABLATE_X
                noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_addr), g + 1);
#endif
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
    noc_async_atomic_barrier();
}
