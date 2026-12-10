// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// rms_norm writer (block operation `store_block`). Hart w of W drains NEOs w, w+W, ... (C/W of them) through
// the STRIDED `out_tiles` ring, one tile each in strict rotation: the mirror of the reader. Every NEO packs its
// row's Wt output tiles in column order, block after block, so the writer walks the same (round, row, tile)
// order the reader fed. A row a NEO recomputed in the last round is stored again with the same bytes.
//
// Implicit sync: each tagged write is one ring entry; DM0 acks it once sent. The write tag is handed back as the
// last statement. Where each hart drains one NEO (W == C) the writer keeps the ring's credits itself instead
// (RMS_NORM_WRITER_EXPLICIT, below).
//
// sharded_width (RMS_NORM_SHARDED): no writes. out_tiles is borrowed from the output's resident shard, so the
// packed tiles are already in place; this kernel is the ring's consumer only to retire them: one wait / pop over
// the whole shard (explicit sync, the ring listed in disable_dfb_implicit_sync_for).

// width_split_combine (RMS_NORM_SLICE_INTERLEAVED): the core's column slice of each of its rows (Wt tiles from
// column tile `col_start` of a row `row_pitch` tiles wide) is written through the accessor like a row.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "rms_norm_rows.hpp"

void kernel_main() {
    const uint32_t num_rows = get_arg(args::num_rows);
    const uint32_t row_start = get_arg(args::row_start);
    constexpr uint32_t Wt = get_arg(args::Wt);
    constexpr uint32_t rows_per_unit = get_arg(args::rows_per_unit);
    constexpr uint32_t W = get_arg(args::writer_threads);
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t group = C / W;  // NEOs this hart drains

    DataflowBuffer out_tiles(dfb::out_tiles);
#if defined(RMS_NORM_SHARDED) && !defined(RMS_NORM_SLICE_INTERLEAVED)
    static_assert(W == 1, "sharded_width retires the whole shard: one writer hart");
    out_tiles.wait_front(num_rows * Wt);
    out_tiles.pop_front(num_rows * Wt);
    (void)row_start;
    (void)group;
    (void)rows_per_unit;
#else
    const uint32_t w_id = get_my_thread_id();
    const uint32_t rounds = rms_norm_rows::rounds(num_rows, C, rows_per_unit);
#ifdef RMS_NORM_SLICE_INTERLEAVED
    const uint32_t col_start = get_arg(args::col_start);
    constexpr uint32_t row_pitch = get_arg(args::row_pitch);
#else
    constexpr uint32_t col_start = 0;  // the whole row
    constexpr uint32_t row_pitch = Wt;
#endif

    Noc noc;
    const auto acc_out = TensorAccessor(tensor::out);

#ifdef RMS_NORM_WRITER_EXPLICIT
    // `writer_explicit`: hart w drains NEO w alone (W == C), so its share of out_tiles is NEO w's tiles in the order
    // the NEO packs them. The ring holds `depth` blocks of k a NEO: block n sits in slot n mod depth. Explicit sync
    // (out_tiles in disable_dfb_implicit_sync_for): each tile is written as soon as it is packed (a cumulative wait),
    // under user trid 1 + n mod depth for block n; the oldest block is released (its writes flushed, then popped) once
    // the next block is issued whole and the ring holds no free block for the NEO. No credit goes through DM0's
    // interrupt. Every trid is barriered before the kernel returns. A whole-block wait before the first write, a
    // release right after the next block's first write, and a ring of 3 blocks were each slower than this form.
    static_assert(W == C, "writer_explicit: one writer hart per NEO");
    constexpr uint32_t k = get_arg(args::norm_block_tiles);
    constexpr uint32_t depth = get_arg(args::out_depth_blocks);
    static_assert(Wt % k == 0, "the normalize blocks divide the row");
    static_assert(depth >= 2 && depth <= 7, "a block in flight while one is written; user trids 1..depth");
    const uint32_t stride = out_tiles.get_stride_size();
    const uint32_t entry_bytes = out_tiles.get_entry_size();
    uint32_t oldest = 0;   // slot of the oldest block not yet released: the read pointer's
    uint32_t pending = 0;  // blocks issued and not yet released
    uint32_t issued = 0;   // blocks issued so far (block n uses trid 1 + n % depth)
    for (uint32_t round = 0; round < rounds; ++round) {
        for (uint32_t i = 0; i < rows_per_unit; ++i) {
            const uint32_t row = rms_norm_rows::row_of(row_start, num_rows, C, rows_per_unit, w_id, round, i);
            for (uint32_t b = 0; b < Wt; b += k) {
                // This block's slot, relative to the read pointer (uint32 wrap for a slot behind it in the ring).
                const uint32_t slot = (oldest + pending) % depth;
                const uint32_t base = (slot - oldest) * k * stride;
                const NocOptVals txn = {.trid = 1 + issued % depth};
                for (uint32_t j = 0; j < k; ++j) {
                    out_tiles.wait_front(pending * k + j + 1);  // each tile written as soon as it is packed
                    noc.async_write<NocOptions::TXN_ID>(
                        out_tiles, acc_out, entry_bytes, {.offset_bytes = base + j * stride},
                        {.page_id = row * row_pitch + col_start + b + j}, txn);
                }
                ++issued;
                ++pending;
                if (pending == depth) {  // the ring is full of this NEO's blocks: release the oldest
                    noc.async_writes_flushed<NocOptions::TXN_ID>({.trid = 1 + (issued - pending) % depth});
                    out_tiles.pop_front(k);
                    oldest = (oldest + 1) % depth;
                    --pending;
                }
            }
        }
    }
    for (; pending > 0; --pending) {
        noc.async_writes_flushed<NocOptions::TXN_ID>({.trid = 1 + (issued - pending) % depth});
        out_tiles.pop_front(k);
    }
    for (uint32_t t = 1; t <= depth; ++t) {
        noc.async_write_barrier<NocOptions::TXN_ID>({.trid = t});
    }
    noc_async_write_set_trid(0, noc.get_noc_id());
    (void)group;
    return;
#endif

    for (uint32_t round = 0; round < rounds; ++round) {
        for (uint32_t i = 0; i < rows_per_unit; ++i) {
            for (uint32_t w = 0; w < Wt; ++w) {
                for (uint32_t j = 0; j < group; ++j) {
                    const uint32_t row =
                        rms_norm_rows::row_of(row_start, num_rows, C, rows_per_unit, w_id + j * W, round, i);
                    noc.async_write<NocOptions::TXN_ID>(out_tiles, acc_out, {}, {.page_id = row * row_pitch + col_start + w});
                }
            }
        }
    }
    // Firmware waits for the tagged writes to land when the kernel returns. Hand the hart back with the user id
    // in its tag register (see the reader).
    noc_async_write_set_trid(0, noc.get_noc_id());
#endif
}
