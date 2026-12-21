// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// X4 decoupled reduce-scatter worker, reader (xrd_common.h): per packet the bank pair of this die's partial P_k into
// cb_p and, from stage 1 on, the pair of the received R_{k-1} into cb_r once it has arrived (one 4 KB read each). DEPTH packets of reads in
// flight (one transaction id each), pushed to the compute in order.
// Runtime args: 0 P address (stacked [4 S, Nb]), 1 R address (stacked [3 S, Nb]), 2 arrival counter (this core's
// GlobalSemaphore, raised by the neighbour's same worker).
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#define XRD_DATAFLOW
#include "xrd_common.h"
#include "amm_rd1.h"  // KRN: NoC1 DRAM reads <= 1 KiB per command (snd0 can put this reader on NoC1)

using namespace xrd;
#ifdef XRD_DBG_NOARR  // debug only: do not wait for arrivals (wrong results; isolates a hang)
constexpr bool XRD_DBG_NOARR_V = true;
#else
constexpr bool XRD_DBG_NOARR_V = false;
#endif

void kernel_main() {
    const uint32_t p_addr = get_arg_val<uint32_t>(0);
    const uint32_t r_addr = get_arg_val<uint32_t>(1);
    volatile tt_l1_ptr uint32_t* arr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(2));
    // finisher (FIN && SPLIT): every arrival lands on the worker's counter (no fabric atomic targets this core); the
    // finisher polls it with NoC reads into a local word (runtime args 3 / 4 / 5: worker NoC x, y, counter address)
    // and tells the worker it is done (its semaphore SEM_WRITTEN + 1) so the worker resets the counter only then
    constexpr bool REMOTE = FIN && SPLIT;
    uint64_t arr_src = 0;
    if constexpr (REMOTE) {
        arr_src = get_noc_addr(get_arg_val<uint32_t>(3), get_arg_val<uint32_t>(4), get_arg_val<uint32_t>(2));
        arr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_WRITTEN + 1));
        *arr = 0;
    }
    auto arr_poll = [&](uint32_t need) {
        if constexpr (REMOTE) {
            while (*arr < need) {
                noc_async_read(arr_src, reinterpret_cast<uint32_t>(arr), 4);
                noc_async_read_barrier();
            }
        } else {
            while (*arr < need) {
            }
        }
    };
    volatile tt_l1_ptr uint32_t* wr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_WRITTEN));
    // per-bank NoC address of each buffer's base: a page is then one add (no bank-table lookups per read)
    uint64_t pb[8], rb[8];
    for (uint32_t b = 0; b < 8; ++b) {
        pb[b] = get_noc_addr_from_bank_id<true>(b, p_addr, noc_index);
        rb[b] = get_noc_addr_from_bank_id<true>(b, r_addr, noc_index);
    }
#ifdef XRD_RD_VC
    // HANG2 (DESIGN.md 2.108, X9-4 A / B only): every read of this kernel on static request VC XRD_RD_VC (dedicated NoC:
    // a plain read keeps the command buffer's NOC_CTRL), restored to the firmware's VC 1 at the end (as wstream.cpp)
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_CTRL,
                          NOC_CMD_CPY | NOC_CMD_RD | NOC_CMD_RESP_MARKED | NOC_CMD_VC_STATIC |
                              NOC_CMD_STATIC_VC(XRD_RD_VC));
#endif
    const uint32_t pbase = get_write_ptr(CB_P);  // fresh program: the CBs' bases
    const uint32_t rbase = get_write_ptr(CB_R);
    constexpr uint32_t GB = B * PKT;          // bytes of a group in a CB
    constexpr uint32_t NG = NSP / B;          // groups the CBs hold
    constexpr uint32_t DG = DEPTH / B ? DEPTH / B : 1;  // groups of reads in flight
    static_assert(NSP % B == 0 && DG <= NG && DG <= 15, "whole groups in the CBs, one trid per group in flight");

    uint32_t ig = 0, pg = 0;          // groups issued / pushed (all stages)
    uint32_t itrid = 1, rtrid = 1;    // next trid to issue, oldest in flight
    uint32_t has_r = 0;               // in-flight groups carrying R pairs (stage >= 1): one bit per trid
    uint32_t jr = 0, pr = 0;          // groups issued into / pushed to cb_r
    [[maybe_unused]] uint32_t w_cb = 0, w_rd = 0, w_arr = 0;  // XRD_ACCT: cycles blocked on CB space, reads, arrivals
    auto retire_one = [&]() {
        XWAIT(w_rd, noc_async_read_barrier_with_trid(rtrid));
        cb_push_back(CB_P, 2 * B);
        if (has_r & (1u << rtrid)) {
            cb_push_back(CB_R, 2 * B);
            ++pr;
        }
        ++pg;
        rtrid = rtrid == 15 ? 1 : rtrid + 1;
    };
    auto publish = [&]() {
        while (pg < ig) {
            retire_one();
        }
    };
    for (uint32_t k = K0; k < K1; ++k) {
#ifndef XRD_DBG_NOWR
        if (*wr < NWR * (k + 1)) {
            publish();
            DeviceZoneScopedN("XR_WRITTEN");
            while (*wr < NWR * (k + 1)) {
            }
        }
#endif
        DeviceTimestampedData("XR_ST", k);  // stage k: P_k is in DRAM
        const uint32_t pph = RS_OFF + k * PHP;
        const uint32_t rph = RS_OFF + (k - 1) * PHP;  // k >= 1
        Cur cur;
        cur.set();
        for (uint32_t i = 0; i < N; i += B) {
            if (k > 0 && !XRD_DBG_NOARR_V) {
                const uint32_t need = (k - ARR0) * N + i + B;  // the group's last pair has arrived
                if (*arr < need) {
                    // publish what has been read: the compute and sender keep the neighbours' streams going
                    publish();
                    XWAIT(w_arr, arr_poll(need))
                }
            }
#ifdef XRD_DELAY
            riscv_wait(XRD_DELAY * B);  // slack probe (host AMM_XRD_RD_DELAY): cycles added per packet on this RISC
#endif
            XWAIT(w_cb, cb_reserve_back(CB_P, 2 * B * (ig - pg + 1)));
            uint32_t pslot = pbase + (ig % NG) * GB;
            noc_async_read_set_trid(itrid);
            if (k > 0) {
                XWAIT(w_cb, cb_reserve_back(CB_R, 2 * B * (jr - pr + 1)));
            }
            Cur c2 = cur;
            for (uint32_t b = 0; b < B; ++b, pslot += PKT) {
                const uint32_t q = pph + c2.pg();
                amm_dram_read(pb[q & 7] + (q >> 3) * TB, pslot, PKT);  // one 4 KB read (NoC1: 1 KiB pieces)
                c2.adv();
            }
            if (k > 0) {
                uint32_t rslot = rbase + (jr % NG) * GB;
                for (uint32_t b = 0; b < B; ++b, rslot += PKT) {
                    const uint32_t q = rph + cur.pg();
                    amm_dram_read(rb[q & 7] + (q >> 3) * TB, rslot, PKT);
                    cur.adv();
                }
                ++jr;
                has_r |= 1u << itrid;
            } else {
                cur = c2;
                has_r &= ~(1u << itrid);
            }
            noc_async_read_set_trid(0);
            itrid = itrid == 15 ? 1 : itrid + 1;
            ++ig;
            if (ig - pg >= DG) {
                retire_one();
            }
        }
#ifdef XRD_ACCT
        DeviceTimestampedData("XR_W_CB", w_cb);
        DeviceTimestampedData("XR_W_RD", w_rd);
        DeviceTimestampedData("XR_W_ARR", w_arr);
        w_cb = w_rd = w_arr = 0;
#endif
    }
    publish();
    // the writers raise WRITTEN after every phase (NST NWR in all) on workers and finishers alike: a worker that stops
    // before the last stage waits for the rest first, or the next program would start from a stale count
#ifndef XRD_DBG_NOWR
    while (*wr < NWR * NST) {
    }
#endif
    // every arrival of this call has been read (the neighbour sends (NST - 1) N packets to this worker's counter); the
    // WRITTEN signals of every phase have come: reset both for the next program using these words
    if constexpr (REMOTE) {
        // done with the worker's counter: one increment of the worker's SEM_WRITTEN + 1
        noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(3), get_arg_val<uint32_t>(4),
                                       get_semaphore(SEM_WRITTEN + 1)), 1);
        noc_async_atomic_barrier();
        *arr = 0;
    } else {
        if constexpr (SPLIT) {
            // the finisher reads this counter up to all (NST - 1) N arrivals: wait for them and for its done signal
            volatile tt_l1_ptr uint32_t* done =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_WRITTEN + 1));
            while (*arr < (NST - 1) * N) {
            }
            while (*done < 1) {
            }
            *done = 0;
        }
        *arr = 0;
    }
    *wr = 0;
#ifdef XRD_RD_VC
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_CTRL,
                          NOC_CMD_CPY | NOC_CMD_RD | NOC_CMD_RESP_MARKED | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(1));
#endif
}
