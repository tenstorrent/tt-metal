// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Fused TP all-reduce + residual add + RMSNorm of the batched DFlash lanes (dflash/batched.py _TPAllReduceResNorm),
// writer (BRISC) of the resnorm cores: resnorm_writer.cpp unchanged (the row's square-sum exchange, the outputs), after
// a prologue that hands this core's BF8 partial to the fabric sender:
//   wait for the compute's NB BF8 tiles in cb_snd, increment program semaphore ARRN_SEM on this core's link's sender
//   core (core i = y GX + x: link i % ARRN_LINKS), then hand the same tiles to the compute as cb_own (cb_snd and
//   cb_own share one allocation: the compute reads its own partial from cb_own in the 4-device sum; each CB keeps one
//   producer and one consumer, so no CB is waited on by two RISCs). Nothing writes the allocation again in this
//   program, so the sender's NOC reads of it stay valid until the program ends.
//
// ARRN_RN_PROG (DFLASH_ARRN_RN_PROG): cb_own handed back before the sender's increment and its atomic barrier (both
// CBs are read-only from here on), so the compute's 4-device sum never waits for this NOC round trip.
//
// defines: ARRN_CB_SND, ARRN_CB_OWN, ARRN_NB, ARRN_GX, ARRN_SEM, ARRN_LINKS, ARRN_SNDR_ARG (common runtime arg index of
// the senders' noc words (x << 8 | y), one per link) + resnorm_writer.cpp's.

#define kernel_main resnorm_writer_main
#include "resnorm_writer.cpp"
#undef kernel_main

void kernel_main() {
    cb_wait_front(ARRN_CB_SND, ARRN_NB);
#ifdef ARRN_RN_PROG
    cb_pop_front(ARRN_CB_SND, ARRN_NB);
    cb_reserve_back(ARRN_CB_OWN, ARRN_NB);
    cb_push_back(ARRN_CB_OWN, ARRN_NB);
#endif
    {
        const uint32_t i = get_absolute_logical_y() * ARRN_GX + get_absolute_logical_x();
        const uint32_t w = get_common_arg_val<uint32_t>(ARRN_SNDR_ARG + i % ARRN_LINKS);
        noc_semaphore_inc(get_noc_addr((w >> 8) & 0xFF, w & 0xFF, get_semaphore(ARRN_SEM)), 1);
        noc_async_atomic_barrier();
    }
#ifndef ARRN_RN_PROG
    cb_pop_front(ARRN_CB_SND, ARRN_NB);
    cb_reserve_back(ARRN_CB_OWN, ARRN_NB);
    cb_push_back(ARRN_CB_OWN, ARRN_NB);
#endif
#ifndef ARRN_AR_ONLY  // (DFLASH_ARRN_DIAG=aronly: no exchange / outputs)
    resnorm_writer_main();
#endif
}
