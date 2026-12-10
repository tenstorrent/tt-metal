// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// fold writer, regime ChannelsLastRuns.
//
//   store_result_rows  per unit u = (n, i, jb): its entry holds jc result rows p = (n * H' + i) * W' + j0 + jj,
//                      packed at C' * elem. A height-sharded result whose rows are packed at the same pitch takes
//                      one write per run of rows inside one shard (split at p % shard_rows = 0); any other result
//                      (interleaved: each page in its own bank; or a padded row pitch) one write a row through the
//                      output accessor. A flush (the entry's bytes have left L1) before the pop.
//
// Dealing: thread p of W drains this cluster's units p, p + W, ... (R = W: reader p fills them).
// Explicit sync (cb_cl_rows in disable_dfb_implicit_sync_for): every write carries this hart's user transaction id,
// at most max_in_flight outstanding (the simulator's cap on waiting NoC commands);
// one barrier at the end, and the hart handed back with tag 0.
//
// Raw dataflow API: no kernel-library helper writes runs of rows from an entry to an accessor.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"

namespace {
constexpr uint32_t min_u32(uint32_t a, uint32_t b) { return a < b ? a : b; }
}  // namespace

void kernel_main() {
    const uint32_t unit_start = get_arg(args::unit_start);
    const uint32_t num_units = get_arg(args::num_units);
    constexpr uint32_t W = get_arg(args::writer_threads);
    constexpr uint32_t out_h = get_arg(args::out_h);
    constexpr uint32_t out_w = get_arg(args::out_w);
    constexpr uint32_t row_bytes = get_arg(args::out_row_bytes);
    constexpr uint32_t j_block = get_arg(args::j_block);
    constexpr uint32_t num_jb = get_arg(args::num_j_blocks);
    constexpr bool out_runs = get_arg(args::out_runs);
    constexpr uint32_t shard_rows = get_arg(args::out_shard_rows);
    constexpr uint32_t max_in_flight = get_arg(args::max_in_flight);  // writes before a barrier (simulator NIU cap)

    const uint32_t thread = get_my_thread_id();
    const NocOptVals txn = {.trid = get_arg(args::writer_trid_base) + thread};
    DataflowBuffer ring(dfb::rows);
    Noc noc;
    const auto acc = TensorAccessor(tensor::output);

    uint32_t in_flight = 0;
    for (uint32_t local = thread; local < num_units; local += W) {
        const uint32_t u = unit_start + local;
        const uint32_t jb = u % num_jb;
        const uint32_t rest = u / num_jb;
        const uint32_t i = rest % out_h;
        const uint32_t n = rest / out_h;
        const uint32_t j0 = jb * j_block;
        const uint32_t jc = min_u32(j_block, out_w - j0);
        uint32_t p = (n * out_h + i) * out_w + j0;

        ring.wait_front(1);
        uint32_t src = 0;
        uint32_t left = jc;
        while (left) {
            const uint32_t cnt = out_runs ? min_u32(left, shard_rows - p % shard_rows) : 1;
            noc.async_write<NocOptions::TXN_ID>(
                ring, PrecomposedUnicastEndpoint{}, cnt * row_bytes, {.offset_bytes = src},
                {.noc_addr = acc.get_noc_addr(p)}, txn);
            src += cnt * row_bytes;
            p += cnt;
            left -= cnt;
            if (++in_flight == max_in_flight) {
                noc.async_write_barrier<NocOptions::TXN_ID>(txn);
                in_flight = 0;
            }
        }
        noc.async_writes_flushed<NocOptions::TXN_ID>(txn);  // the entry's bytes have left L1
        ring.pop_front(1);
    }
    noc.async_write_barrier<NocOptions::TXN_ID>(txn);  // every write landed before the kernel ends
    noc_async_write_set_trid(0, noc.get_noc_id());
}
