// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 Gen1 (WH/BH) reader: streams NUM_INPUTS (1..4) DRAM inputs into DFBs in0..in<NUM_INPUTS-1> from one
// data-movement kernel. Gen1 has only two DM processors, so a reader per input (direct_reader_unary_2_0.cpp, as on
// Quasar) does not fit next to a writer.
//
// The consumer may drain the inputs in any order (e.g. a matmul waits on a whole block of in0 before touching in1,
// a reduce reads its scaler once), so the reader never blocks on one input: each sweep reads one tile into every
// input that still has tiles and free space, until all inputs are done.
//
// Runtime args, per input i: src_addr<i>, num_tiles<i>, dram_page_stride<i>; shared: src_bank_id (data is in one
// bank). dram_page_stride<i> is the spacing of input i's tiles in DRAM.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "experimental/kernel_args.h"

#ifdef ARCH_QUASAR
#error "direct_reader_nary_2_0 is Gen1-only; on Quasar use one direct_reader_unary_2_0 per input"
#endif

#if !defined(NUM_INPUTS) || NUM_INPUTS < 1 || NUM_INPUTS > 4
#error "NUM_INPUTS must be defined to 1..4"
#endif

void kernel_main() {
    DataflowBuffer dfbs[NUM_INPUTS] = {
        DataflowBuffer(dfb::in0),
#if NUM_INPUTS > 1
        DataflowBuffer(dfb::in1),
#endif
#if NUM_INPUTS > 2
        DataflowBuffer(dfb::in2),
#endif
#if NUM_INPUTS > 3
        DataflowBuffer(dfb::in3),
#endif
    };
    uint32_t src_addr[NUM_INPUTS] = {
        get_arg(args::src_addr0),
#if NUM_INPUTS > 1
        get_arg(args::src_addr1),
#endif
#if NUM_INPUTS > 2
        get_arg(args::src_addr2),
#endif
#if NUM_INPUTS > 3
        get_arg(args::src_addr3),
#endif
    };
    uint32_t tiles_left[NUM_INPUTS] = {
        get_arg(args::num_tiles0),
#if NUM_INPUTS > 1
        get_arg(args::num_tiles1),
#endif
#if NUM_INPUTS > 2
        get_arg(args::num_tiles2),
#endif
#if NUM_INPUTS > 3
        get_arg(args::num_tiles3),
#endif
    };
    const uint32_t dram_page_stride[NUM_INPUTS] = {
        get_arg(args::dram_page_stride0),
#if NUM_INPUTS > 1
        get_arg(args::dram_page_stride1),
#endif
#if NUM_INPUTS > 2
        get_arg(args::dram_page_stride2),
#endif
#if NUM_INPUTS > 3
        get_arg(args::dram_page_stride3),
#endif
    };
    const uint32_t src_bank_id = get_arg(args::src_bank_id);

    AllocatorBank<AllocatorBankType::DRAM> src_dram;
    Noc noc;

    uint32_t total_left = 0;
    for (uint32_t i = 0; i < NUM_INPUTS; i++) {
        total_left += tiles_left[i];
    }

    while (total_left > 0) {
        // The consumer frees DFB space by updating L1; drop stale cached copies before polling.
        invalidate_l1_cache();
        for (uint32_t i = 0; i < NUM_INPUTS; i++) {
            if (tiles_left[i] == 0 || !dfbs[i].pages_reservable_at_back(1)) {
                continue;
            }
            dfbs[i].reserve_back(1);  // space was just checked: returns immediately
            noc.async_read(
                src_dram, dfbs[i], dfbs[i].get_entry_size(), {.bank_id = src_bank_id, .addr = src_addr[i]}, {});
            noc.async_read_barrier();
            dfbs[i].push_back(1);
            src_addr[i] += dram_page_stride[i];
            tiles_left[i]--;
            total_left--;
        }
    }

    for (uint32_t i = 0; i < NUM_INPUTS; i++) {
        dfbs[i].finish();
    }
}
