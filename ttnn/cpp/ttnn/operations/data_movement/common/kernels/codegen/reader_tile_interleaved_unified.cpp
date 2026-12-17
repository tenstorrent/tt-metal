// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Unified batched tile reader for interleaved tensors.
//
// One transport loop, pluggable address sequencer selected by the SEQ_ID define.
// The sequencer maps output_page -> source_page. All sequencer logic
// lives in sequencers.h as FORCE_INLINE functions.
//
// Bindings: tensor::src, dfb::out (producer); SEQ_PAD also binds scratch::pad (one fill tile).
// CT args: batch. RT args: num_pages, start_id, then the sequencer's own (see each branch).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/core_local_mem.h"
#include "experimental/kernel_args.h"
#include "sequencers.h"
#ifndef SEQ_ID
#error "reader_tile_interleaved_unified: the factory must define SEQ_ID"
#endif
#if SEQ_ID == SEQ_PAD
#include "api/dataflow/endpoints.h"
#include "api/scratchpad.h"
#if !defined(ARCH_QUASAR)
#include "ckernel.h"
#endif
#endif

// ── Transport loop (written ONCE) ───────────────────────────────────
// For simple sequencers (identity, repeat, repeat_interleave):
//   each page = bounded noc.async_read(accessor, dfb, source_read_size,
//                                      {.page_id = next_page}, {.offset_bytes})
// PAD has a different loop body (conditional reads).

template <typename Dfb, typename Accessor, typename State, typename NextFn>
FORCE_INLINE void read_pages(
    Dfb& cb,
    uint32_t BATCH,
    uint32_t cb_page_size,
    uint32_t source_read_size,
    const Accessor& accessor,
    uint32_t num_pages,
    State& state,
    NextFn next_fn) {
    Noc noc;

    uint32_t pages_left = num_pages;
    while (pages_left > 0) {
        uint32_t batch = (pages_left < BATCH) ? pages_left : BATCH;
        cb.reserve_back(batch);
        uint32_t l1_offset = 0;
        for (uint32_t t = 0; t < batch; t++) {
            const uint32_t source_page = next_fn(state);
            noc.async_read(
                accessor,
                cb,
                source_read_size,
                {.page_id = source_page, .offset_bytes = 0},
                {.offset_bytes = l1_offset});
            l1_offset += cb_page_size;
        }
        noc.async_read_barrier();
        cb.push_back(batch);
        pages_left -= batch;
    }
}

// ── Main ────────────────────────────────────────────────────────────

void kernel_main() {
    constexpr uint32_t BATCH = get_arg(args::batch);
    const uint32_t num_pages = get_arg(args::num_pages);
    const uint32_t start_id = get_arg(args::start_id);

    const auto s = TensorAccessor(tensor::src);
    DataflowBuffer cb(dfb::out);
    const uint32_t cb_page_size = cb.get_entry_size();
    // The accessor pitch controls source page addressing; the transfer itself must fit the DFB entry.
    const uint32_t source_page_size = s.get_aligned_page_size();
    const uint32_t source_read_size = source_page_size < cb_page_size ? source_page_size : cb_page_size;

#if SEQ_ID == SEQ_IDENTITY
    auto st = seq_identity_init(start_id);
    read_pages(cb, BATCH, cb_page_size, source_read_size, s, num_pages, st, seq_identity_next);

#elif SEQ_ID == SEQ_REPEAT
    auto st =
        seq_repeat_init(start_id, get_arg(args::num_repeats), get_arg(args::lower_pages), get_arg(args::rep_dim_pages));
    read_pages(cb, BATCH, cb_page_size, source_read_size, s, num_pages, st, seq_repeat_next);

#elif SEQ_ID == SEQ_REPEAT_INTERLEAVE
    // Same args as REPEAT; only the addressing function differs.
    auto st = seq_repeat_interleave_init(
        start_id, get_arg(args::num_repeats), get_arg(args::lower_pages), get_arg(args::rep_dim_pages));
    read_pages(cb, BATCH, cb_page_size, source_read_size, s, num_pages, st, seq_repeat_interleave_next);

#elif SEQ_ID == SEQ_PAD
    // ── PAD (conditional source / fill) ─────────────────────────────
    // Different loop body: branches on is_data per page.
    Noc noc;
    Scratchpad<volatile uint32_t> pad(scratch::pad);

    // The self-read is clamped to the destination DFB entry, like source_read_size; the fill covers exactly the
    // bytes the self-read sources.
    const uint32_t tile_bytes = get_arg(args::tile_bytes);
    const uint32_t pad_bytes = tile_bytes < cb_page_size ? tile_bytes : cb_page_size;
    const uint32_t fill_words = pad_bytes / sizeof(uint32_t);
    const uint32_t fill_value = get_arg(args::packed_pad_val);
    // Filled on the first pad page so cores whose range holds only data pages skip the fill.
    bool pad_filled = false;
    // The self-read source is hoisted: reading from the scratchpad handle reloads this node's coordinates per page.
    const uint32_t pad_l1 = static_cast<uint32_t>(local_mem::detail::AddressAccess::address(pad.local_mem()));
    UnicastEndpoint self_ep;
    const uint32_t my_noc_x = my_x[noc.get_noc_id()];
    const uint32_t my_noc_y = my_y[noc.get_noc_id()];

    auto st = seq_pad_init(
        start_id,
        get_arg(args::start_wt),
        get_arg(args::start_ht),
        get_arg(args::start_c),
        get_arg(args::start_n),
        get_arg(args::Wt_in),
        get_arg(args::Ht_in),
        get_arg(args::C_in),
        get_arg(args::N_in),
        get_arg(args::Wt_out),
        get_arg(args::Ht_out),
        get_arg(args::C_out),
        get_arg(args::N_out),
        get_arg(args::front_wt),
        get_arg(args::front_ht),
        get_arg(args::front_c),
        get_arg(args::front_n));

    uint32_t pages_left = num_pages;
    while (pages_left > 0) {
        uint32_t batch = (pages_left < BATCH) ? pages_left : BATCH;
        cb.reserve_back(batch);
        uint32_t l1_offset = 0;
        for (uint32_t t = 0; t < batch; t++) {
            uint32_t src_page = seq_pad_next(st);
            if (st.is_data) {
                noc.async_read(
                    s, cb, source_read_size, {.page_id = src_page, .offset_bytes = 0}, {.offset_bytes = l1_offset});
            } else {
                if (!pad_filled) {
                    for (uint32_t i = 0; i < fill_words; ++i) {
                        pad[i] = fill_value;
                    }
                    // The NoC self-read below sources this tile, but the RISC and the NoC are separate L1 clients
                    // and a store can retire before it lands. A blocking load of the last store drains every
                    // earlier one; Wormhole matches by start address only, so it names that store exactly.
#if defined(ARCH_QUASAR)
                    flush_l2_cache_range(pad_l1, pad_bytes);
#else
                    (void)ckernel::load_blocking(&pad[fill_words - 1]);
#endif
                    pad_filled = true;
                }
                noc.async_read(
                    self_ep,
                    cb,
                    pad_bytes,
                    {.noc_x = my_noc_x, .noc_y = my_noc_y, .addr = pad_l1},
                    {.offset_bytes = l1_offset});
            }
            l1_offset += cb_page_size;
        }
        noc.async_read_barrier();
        cb.push_back(batch);
        pages_left -= batch;
    }

#else
#error "reader_tile_interleaved_unified: SEQ_ID must be SEQ_IDENTITY, SEQ_REPEAT, SEQ_REPEAT_INTERLEAVE or SEQ_PAD"
#endif
}
