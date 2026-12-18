// SPDX-License-Identifier: Apache-2.0
// Prefill matmul, weight reader-forwarder (16 bank-adjacent cores, NOC0). Reader o owns a contiguous range of the
// columns of one DRAM bank (n = bank + 8 * (j0 + c)) and feeds NRECV compute cores: receiver i gets columns
// c in [i * PN, i * PN + ncols_i). Per block g (M block x K block) the reader reads, for each receiver, BW rows of
// ncols_i tiles (one contiguous run per row) into a staging slot laid out [BW x PN] (the compute kernel's in1 block),
// then, once every receiver has reserved CB_IN1 space for block g (credit semaphore), writes each unit to its
// receiver's CB_IN1 slot g % S and increments the receiver's valid semaphore. NST blocks are read ahead.
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t CB_IN1 = 1;
constexpr uint32_t CB_STG = 6;
constexpr uint32_t BW = get_named_compile_time_arg_val("bw");
constexpr uint32_t NKB = get_named_compile_time_arg_val("nkb");
constexpr uint32_t NMB = get_named_compile_time_arg_val("nmb");
constexpr uint32_t PN = get_named_compile_time_arg_val("pn");
constexpr uint32_t PER_BANK = get_named_compile_time_arg_val("per_bank");
constexpr uint32_t WTB = get_named_compile_time_arg_val("w_tile_bytes");
constexpr uint32_t S = get_named_compile_time_arg_val("in1_slots");
constexpr uint32_t NST = get_named_compile_time_arg_val("stage_blocks");
constexpr uint32_t MAXR = get_named_compile_time_arg_val("max_recv");
constexpr uint32_t UNITB = BW * PN * WTB;
constexpr uint32_t SEM_CREDIT = 2;
constexpr uint32_t SEM_WVALID = 3;

void kernel_main() {
    const uint32_t w_addr = get_common_arg_val<uint32_t>(0);
    uint32_t a = 0;
    const uint32_t bank = get_arg_val<uint32_t>(a++);
    const uint32_t j0 = get_arg_val<uint32_t>(a++);
    const uint32_t nrecv = get_arg_val<uint32_t>(a++);
    uint32_t rx[MAXR], ry[MAXR], rn[MAXR];
    for (uint32_t i = 0; i < nrecv; ++i) {
        rx[i] = get_arg_val<uint32_t>(a++);
        ry[i] = get_arg_val<uint32_t>(a++);
        rn[i] = get_arg_val<uint32_t>(a++);
    }
    if (nrecv == 0) {
        return;
    }
    const uint32_t stg = get_write_ptr(CB_STG);
    const uint32_t in1_base = get_write_ptr(CB_IN1);  // same address on every core of the program
    const uint32_t blkb = nrecv * UNITB;
    volatile tt_l1_ptr uint32_t* credit = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_CREDIT));
    const uint32_t wvalid_addr = get_semaphore(SEM_WVALID);
    const uint64_t bank_base = get_noc_addr_from_bank_id<true>(bank, 0);
    constexpr uint32_t G = NMB * NKB;

    auto issue = [&](uint32_t g) {
#ifdef PMM_ABLATE_W
        return;
#endif
        const uint32_t slot = g % NST;
        const uint32_t kb = g % NKB;
        uint32_t l1 = stg + slot * blkb;
        for (uint32_t i = 0; i < nrecv; ++i) {
            const uint32_t run = rn[i] * WTB;
            noc_async_read_one_packet_set_state<true>(bank_base, run, 0);
            noc_async_read_set_trid(slot + 1);  // the _with_trid read takes its id from the command buffer
            uint32_t dst = l1;
            for (uint32_t kk = 0; kk < BW; ++kk) {
                const uint32_t k = kb * BW + kk;
                noc_async_read_one_packet_with_state_with_trid(
                    (uint32_t)bank_base, w_addr + (k * PER_BANK + j0 + i * PN) * WTB, dst, slot + 1);
                dst += PN * WTB;
            }
            l1 += UNITB;
        }
    };

    for (uint32_t g = 0; g < NST && g < G; ++g) {
        issue(g);
    }
    for (uint32_t g = 0; g < G; ++g) {
        const uint32_t slot = g % NST;
        noc_async_read_barrier_with_trid(slot + 1);
        noc_semaphore_wait_min(credit, nrecv * (g + 1));
        const uint32_t dst = in1_base + (g % S) * UNITB;
        uint32_t src = stg + slot * blkb;
#ifndef PMM_ABLATE_FWD
        for (uint32_t i = 0; i < nrecv; ++i) {
            noc_async_write(src, get_noc_addr(rx[i], ry[i], dst), UNITB);
            src += UNITB;
        }
#endif
        noc_async_write_barrier();
        for (uint32_t i = 0; i < nrecv; ++i) {
            noc_semaphore_inc(get_noc_addr(rx[i], ry[i], wvalid_addr), 1);
        }
        if (g + NST < G) {
            issue(g + NST);
        }
    }
    noc_async_read_barrier();
    noc_async_atomic_barrier();
}
