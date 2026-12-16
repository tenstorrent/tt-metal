// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// X2 fused matmul + reduce-scatter (steps 2-4 of the 4-step ring, xfused.py FusedRS): the in0 kernel of every matmul
// core (xfu_in0_sender.cpp with XRS, xrs_in0_receiver.cpp) reads this core's output block of the received partial R
// into cb_resid once K block nb - 2 is handed to compute, after R's gate opens (one increment per fabric worker whose
// packets have all landed, XRS_GATE_N of them). The compute kernel (mm2d_compute.cpp, AMM_RESID) adds it into the fp32
// partials before the last K block. Tiles go to cb_resid in the compute's subblock order: subblock (h / SH, w / SW)
// row-major, then (h % SH, w % SW) row-major inside it.
// Compile-time defines: XRS_SEM (gate semaphore id; XRS_GATE_PW: the first of XRS_GATE_N), XRS_GATE_N, XRS_PCM,
// XRS_PCN, XRS_SH, XRS_SW, XRS_RNT (R row stride in tiles), XRS_CB (cb_resid). Runtime: R address, first row tile, first column tile, valid rows, valid columns.
#pragma once
#include <stdint.h>
#include "api/debug/kernel_profiler.hpp"
#include "amm_rd1.h"  // KRN: NoC1 DRAM reads <= 1 KiB per command (DESIGN.md 2.41)

namespace xrs {

#ifndef XRS_NPH
#define XRS_NPH 1  // phases of the program (multi-phase fused RS: 4)
#endif
#ifndef XRS_PH0
#define XRS_PH0 0  // first phase that adds a received partial
#endif
#ifndef XRS_RPH
#define XRS_RPH 0  // pages per phase of the stacked R (multi-phase program); 0: one R
#endif
// k: index of the R this phase adds (0 for the first).
// XRS_GATE_PW (X6, multi-phase FusedRS1): one gate per RS worker, ids XRS_SEM .. XRS_SEM + XRS_GATE_N - 1, each raised
// only by its own worker (xag_wr.cpp poll_gates), once per phase whose packets on its link have all landed; R_k is
// complete when every worker's own count has reached k + 1. Without it (one gate, target XRS_GATE_N (k + 1),
// cumulative over phases) a fast neighbour's phase k + 1 increments stood in for a slow neighbour's missing share of
// R_k: the gate opened on a half-written R (fp_model/x6, DESIGN.md §2.17.X6). The single gate stays for the 4-program
// FusedRS, one phase per program, where each worker raises it once and XRS_GATE_N increments mean every worker's.
FORCE_INLINE void read_resid(uint32_t r_addr, uint32_t row0, uint32_t col0, uint32_t vrows, uint32_t vcols, uint32_t k) {
    constexpr uint32_t TB = 2048;
    constexpr uint32_t NSBW = XRS_PCN / XRS_SW;
    cb_reserve_back(XRS_CB, XRS_PCM * XRS_PCN);
    const uint32_t base = get_write_ptr(XRS_CB);
#ifdef XRS_GATE_PW
    {
        DeviceZoneScopedN("RS_GATE");
        for (uint32_t i = 0; i < XRS_GATE_N; ++i) {
            volatile tt_l1_ptr uint32_t* g = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(XRS_SEM + i));
            while (*g < k + 1) {
            }
        }
    }
    if (k + 1 == XRS_NPH - XRS_PH0) {
        for (uint32_t i = 0; i < XRS_GATE_N; ++i) {  // every raise of this program has landed (each count is NPH - PH0)
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(XRS_SEM + i)) = 0;
        }
    }
#else
    volatile tt_l1_ptr uint32_t* gate = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(XRS_SEM));
    {
        DeviceZoneScopedN("RS_GATE");
        while (*gate < XRS_GATE_N * (k + 1)) {
        }
    }
    if (k + 1 == XRS_NPH - XRS_PH0) {
        *gate = 0;  // a launch does not reset a semaphore this kernel raised to (the next program reuses the id)
    }
#endif
    for (uint32_t h = 0; h < vrows; ++h) {
        const uint32_t sb_h = (h / XRS_SH) * NSBW * (XRS_SH * XRS_SW) + (h % XRS_SH) * XRS_SW;
        uint32_t page = (row0 + h) * XRS_RNT + col0 + k * XRS_RPH;
        for (uint32_t w = 0; w < vcols; ++w, ++page) {
            const uint32_t idx = sb_h + (w / XRS_SW) * (XRS_SH * XRS_SW) + (w % XRS_SW);
            amm_dram_read(get_noc_addr_from_bank_id<true>(page & 7u, r_addr + (page >> 3) * TB), base + idx * TB, TB);
        }
    }
    noc_async_read_barrier();
    cb_push_back(XRS_CB, XRS_PCM * XRS_PCN);
}

}  // namespace xrs
