// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// automatmul GCB10 (DESIGN.md 2.95 round 5): has the pipe already landed n entries for this receiver? One look, no wait.
// PrefetcherPipe offers only the blocking wait_front(n); this reads the same two credit words wait_front() compares,
// through the same setup the PrefetcherPipe constructor runs (the program's pipe slot -> the receiver's config page ->
// setup_prefetcher_pipe_interface into a local interface: loads only, nothing is written), so the cursor is the durable
// one the constructor loaded. The answer only steers the consumption order (pipe_in1.cpp AMM_PIPE_AVO): every entry is
// still waited for with wait_front before it is published, so a wrong answer costs time, never data. Blackhole (one
// credit lane); data-movement RISCs only. No NoC traffic.
#pragma once

#include <stdint.h>

#include "api/dataflow/prefetcher_pipe.h"

inline bool amm_pipe_landed(PrefetcherPipeBindingToken token, uint32_t n) {
    const uint32_t launch_index = *GET_MAILBOX_ADDRESS_DEV(launch_msg_rd_ptr);
    const auto* launch_msg = GET_MAILBOX_ADDRESS_DEV(launch[launch_index]);
    const auto& kc = launch_msg->kernel_config;
    volatile tt_l1_ptr uint32_t* region = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
        kc.kernel_config_base[PROGRAMMABLE_CORE_TYPE] + kc.prefetcher_pipe_offset);
    volatile tt_l1_ptr uint32_t* slot =
        region + REMOTE_DFB_REGION_HEADER_WORDS + token.prefetcher_pipe_id() * UINT32_WORDS_PER_REMOTE_DFB_CONFIG;
    const uint32_t cfg = experimental::load_prefetcher_pipe_config_word(slot, 0);
    CrossNodeDFBInterface itf;
    experimental::setup_prefetcher_pipe_interface<false>(itf, cfg, experimental::load_prefetcher_pipe_config_word(slot, 1),
                                                         experimental::load_prefetcher_pipe_config_word(slot, 2));
    const CrossNodeReceiverDFBInterface& r = itf.receiver;
    // PrefetcherPipe::units_for_read: n entries from the read cursor, plus the ring's trailing gap when they reach it
    const uint32_t fifo_size = experimental::load_prefetcher_pipe_config_word(
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cfg), REMOTE_DFB_CFG_FIFO_SIZE);
    const uint32_t usable = r.fifo_limit_page_aligned - r.fifo_start_addr;
    const uint32_t off = r.fifo_rd_ptr - r.fifo_start_addr;
    uint32_t bytes = n * r.fifo_page_size;
    if (off + bytes >= usable) {
        bytes += fifo_size - usable;
    }
    const uint32_t units = bytes / L1_ALIGNMENT;
    invalidate_l1_cache();  // pages_sent arrives by the sender's NoC atomics
    const uint32_t sent = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(r.aligned_pages_sent_ptr);
    const uint32_t acked = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(r.aligned_pages_acked_ptr);
    return sent - acked >= units;
}
