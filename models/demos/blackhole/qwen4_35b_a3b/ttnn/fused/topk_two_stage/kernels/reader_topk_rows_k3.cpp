// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
//
// TK2 (qwen4 P5.2 two-stage top-k): copy of glm53_flash/custom_ops/topk_rows/kernels/reader_topk_rows.cpp, every
// changed hunk is tagged `TK2`. (1) runtime arg 2 = row_stride: row = start_row + i * stride (strided dealing spreads a
// user's segments over cores). (2) seg_in_row (compile arg per_row_base + 4): segment row r of user u is columns [(r %
// SEG) * SEG_COLS, ..) of page u of a [users, W] tensor, no copy; the ragged last segment is short. (3) the user's
// bound is clamped to [min(llk_k, cap), cap] (the host model's min(max(valid, k), W)). (4) static_asserts: stage-1 rows
// are fused (<= 32 chunks, phantom code 0), so the classic phantom path is unreachable.

// Model-local copy (custom_ops/topk_rows) of the shared topk_large_indices kernel with per-row valid lengths:
// valid_length_tensor is [rows, 1] (one 4-byte page per input row), the reader derives and pushes the bounds per row.
// Segment mode (SEG_ROWS_PER_USER > 0, the two-stage top-k's stage 1 under the live bound, custom_ops/sparse_bound.py):
// row r is segment r % SEG of user r / SEG, valid_length_tensor is [users, 1] and the row's bound is the user's bound
// clamped into its segment, clamp(valid[u] - (r % SEG) * SEG_COLS, 0, SEG_COLS). An EMPTY segment is one chunk of -inf
// synthesized in L1. A PARTIAL segment (the one holding valid[u]) reads its live chunks only (never the columns the
// scorer did not write) but must leave the compute with the unbounded row's chunk count: the classic body's merge +
// rebuild permute equal finite scores on every chunk, so the ranked ids are a function of that count. PHANTOM_MODE
// says how the trailing all--inf chunks are replayed: 0 = dropped (fused rows, <= 32 chunks: the [bf16|index] keys are
// unique, so the ranking is a function of the key set alone); 1 = cheap (no page: the mailbox's phantom count, the
// compute clears its DEST slot to -inf and runs the merge + rebuild only); 2 = full (one synthesized -inf page per
// trailing chunk through the unchanged compute path; the partial live chunk's page is -inf beyond its tail).

#include "api/dataflow/circular_buffer.h"
// K3 (D-599, design K3_DESIGN.md): the TK2 stage-1 / stage-2 reader with READ-AHEAD.  Identical to reader_topk_rows.cpp
// except the chunk loop: v2 reserves ONE chunk page, issues its read, waits for it (one DRAM round trip per 512-column
// chunk) and pushes it; K3 reserves a GROUP of up to `read_ahead` chunk pages, issues all their reads, waits ONCE and
// pushes the group (same pages, same order, same bytes: the compute kernel sees the identical stream).  CB_IN holds 2 *
// read_ahead pages so the next group is read while the compute works on the previous one.  read_ahead == 1 is v2
// exactly. TK2_PROF (build flag): device-profiler zones RD_WAIT (reserve_back: the reader waits for the compute) and
// RD_READ (issue + barrier: the DRAM round trip) per group, RD_TOTAL per kernel.
#include "tk2_prof.hpp"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "api/core_local_mem.h"
// Shared metadata read invalidates the reused L1 address before loading the next value.
#include "ttnn/operations/transformer/sdpa/device/kernels/dataflow/metadata_scalar_read.hpp"
#include "topk_large_indices_metadata.hpp"
#include "topk_large_indices_runtime_args.hpp"

void kernel_main() {
    const uint32_t src_addr = get_common_arg_val<uint32_t>(topk_common_args::input_address);
    const uint32_t start_row = get_arg_val<uint32_t>(0);
    const uint32_t num_rows = get_arg_val<uint32_t>(1);
    const uint32_t row_stride = get_arg_val<uint32_t>(2);  // TK2: this core's rows are start_row + i * row_stride
    uint32_t search_len = get_common_arg_val<uint32_t>(topk_common_args::search_length);
    const uint32_t input_page_bytes = get_common_arg_val<uint32_t>(topk_common_args::input_row_bytes);

    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t chunk_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t tiles_per_chunk = get_compile_time_arg_val(3);
    constexpr uint32_t element_bytes = sizeof(uint16_t);  // input is validated as BFLOAT16
    constexpr uint32_t llk_k = chunk_bytes / element_bytes;
    constexpr auto input_args = TensorAccessorArgs<4>();
    constexpr uint32_t metadata_args_base = input_args.next_compile_time_args_offset();
    // THE metadata-mode selector for this kernel. One flag, not one per metadata argument: the host
    // validates the metadata tensors as a group, so inside this mode every metadata read is legal.
    constexpr bool metadata_mode = get_compile_time_arg_val(metadata_args_base) != 0;
    constexpr uint32_t meta_cb = get_compile_time_arg_val(metadata_args_base + 1);
    constexpr uint32_t meta_offset = get_compile_time_arg_val(metadata_args_base + 2);
    constexpr auto meta_args = TensorAccessorArgs<metadata_args_base + 3>();
    // Real-token-end block, appended after the accessor above so those offsets are untouched.
    constexpr uint32_t vend_args_base = meta_args.next_compile_time_args_offset();
    constexpr auto vend_args = TensorAccessorArgs<vend_args_base>();
    // Per-row metadata: valid_length_tensor is [rows, 1] (one 4-byte page per input row), each row ranked over
    // its own prefix (the users of a batched decode step). The bounds are then pushed per row.
    constexpr uint32_t per_row_base = vend_args.next_compile_time_args_offset();
    constexpr bool per_row_metadata = get_compile_time_arg_val(per_row_base) != 0;
    // Segment mode (see the header comment): rows per user (0 = plain per-row bounds), the segment width and the
    // phantom mode of the trailing chunks.
    constexpr uint32_t seg_rows_per_user = get_compile_time_arg_val(per_row_base + 1);
    constexpr uint32_t seg_cols = get_compile_time_arg_val(per_row_base + 2);
    constexpr uint32_t phantom_mode = get_compile_time_arg_val(per_row_base + 3);
    // TK2: segment rows are column ranges of one [users, W] row page (no [users * SEG, SEG_COLS] copy)
    constexpr bool seg_in_row = get_compile_time_arg_val(per_row_base + 4) != 0;
    // K3: chunk pages read per barrier (appended LAST in the compile-time args; the CB_IN ring is 2 * read_ahead *
    // tiles_per_chunk pages)
    constexpr uint32_t read_ahead = get_compile_time_arg_val(per_row_base + 5);
    static_assert(read_ahead >= 1, "K3: read_ahead >= 1");
    constexpr uint32_t ring_pages = 2 * read_ahead * tiles_per_chunk;
    TK2_ZONE("RD_TOTAL");
    static_assert(!seg_in_row || seg_rows_per_user > 0, "TK2: seg_in_row needs segment mode");
    static_assert(seg_rows_per_user == 0 || phantom_mode == 0, "TK2: stage-1 rows are fused, no phantom chunks");
    static_assert(seg_rows_per_user == 0 || seg_cols <= 32 * 512, "TK2: a stage-1 row is at most 32 chunks (fused)");
    constexpr uint32_t seg_div = seg_rows_per_user ? seg_rows_per_user : 1;  // a constant divisor of 0 is a build error
    // the unbounded chunk count / tail of a whole segment row (segment mode only; a placeholder otherwise)
    constexpr TopkMetadataBounds row_total = calculate_topk_bounds(seg_cols ? seg_cols : llk_k, llk_k);
    constexpr uint32_t NEG_INF_PAIR = 0xFF80FF80u;  // two bf16 -inf
    constexpr uint32_t NO_SYNTH = 0xFFFFFFFFu;

    const auto input = TensorAccessor(input_args, src_addr, input_page_bytes);
    const uint32_t input_width = input_page_bytes / element_bytes;
    // TK2: the user's columns (seg_in_row: the row page's width, the last segment is ragged; else SEG * SEG_COLS); the
    // bound is clamped into [min(llk_k, cap), cap]: an idle or short lane still ranks the first chunk the scorer wrote
    const uint32_t user_cap = seg_in_row ? input_width : seg_rows_per_user * seg_cols;
    [[maybe_unused]] const auto tk2_user_len = [user_cap](uint32_t metadata_length) {
        const uint32_t floor_len = llk_k < user_cap ? llk_k : user_cap;
        const uint32_t v = metadata_length < user_cap ? metadata_length : user_cap;
        return v < floor_len ? floor_len : v;
    };
    CircularBuffer input_cb(cb_in);
    Noc noc;

    TopkMetadataBounds bounds{0, 0, 0};  // set below (once, or per row in per-row mode)
    uint32_t valid_end_cap = 0;          // per-row mode: the (optional) real-token-end cap, read once
    if constexpr (metadata_mode && per_row_metadata) {
        const uint32_t valid_end_addr = get_common_arg_val<uint32_t>(topk_common_args::valid_end_address);
        if (valid_end_addr != 0) {
            CircularBuffer meta_cb_obj(meta_cb);
            meta_cb_obj.reserve_back(1);
            const uint32_t scratch = meta_cb_obj.get_write_ptr();
            const uint32_t valid_end =
                trace_metadata::read_metadata_scalar_u32(noc, vend_args, valid_end_addr, scratch);
            valid_end_cap = ((valid_end + 31) / 32) * 32;
        }
    } else if constexpr (metadata_mode) {
        CircularBuffer meta_cb_obj(meta_cb);
        meta_cb_obj.reserve_back(1);
        const uint32_t scratch = meta_cb_obj.get_write_ptr();
        const uint32_t metadata_length = trace_metadata::read_metadata_scalar_u32(
            noc, meta_args, get_common_arg_val<uint32_t>(topk_common_args::metadata_address), scratch);
        // Validate before addition so the offset cannot wrap and no malformed metadata can produce a NoC read
        // outside the input row. ASSERT is watcher-gated, so it compiles to nothing in a normal build; pair it
        // with a clamp, as bounded_kv_actual_isl / bounded_cache_batch_idx do, or the bound would hold only
        // under the watcher. Clamping to input_width also matches the score kernel's coupled derivation, which
        // saturates its own extent (kv_len_tiles is clamped to k_len_tiles) rather than reading past the row.
        const bool metadata_valid = meta_offset <= input_width && metadata_length <= input_width - meta_offset &&
                                    (metadata_length != 0 || meta_offset != 0);
        ASSERT(metadata_valid);
        search_len = metadata_valid ? metadata_length + meta_offset : input_width;
        // 0 = no bound supplied (full chunk): the host zeroes the slot rather than compiling a second
        // variant, so presence costs a compare here instead of a program hash split.
        const uint32_t valid_end_addr = get_common_arg_val<uint32_t>(topk_common_args::valid_end_address);
        if (valid_end_addr != 0) {
            // Same scratch page as the read above: the helper invalidates the L1 line before loading, which
            // is exactly what it documents for a reused address.
            const uint32_t valid_end =
                trace_metadata::read_metadata_scalar_u32(noc, vend_args, valid_end_addr, scratch);
            const uint32_t capped = ((valid_end + 31) / 32) * 32;
            if (capped < search_len) {
                search_len = capped;
            }
        }
        bounds = calculate_topk_bounds(search_len, llk_k);
        CoreLocalMem<TopkMetadataBounds> mailbox(scratch);
        mailbox->num_chunks = bounds.num_chunks;
        mailbox->tail_elements = bounds.tail_elements;
        mailbox->phantom_chunks = 0;
        clobber_all_memory();
        meta_cb_obj.push_back(1);
    } else {
        bounds = calculate_topk_bounds(search_len, llk_k);
    }
    // the chunks read from DRAM: [0, live_chunks), the last one live_tail_bytes wide; pages from synth_from on are
    // synthesized -inf (no read); fill_tail: the last live page is -inf-filled before its read (the compute consumes it
    // as a full chunk: phantom mode 2)
    uint32_t live_chunks = bounds.num_chunks;
    uint32_t live_tail_bytes = bounds.tail_elements * element_bytes;
    uint32_t synth_from = NO_SYNTH;
    bool fill_tail = false;

    uint32_t wr_page =
        0;  // K3: the CB_IN write position in pages (the ring starts at page 0 at every launch; every push is counted)
    for (uint32_t local_row = 0; local_row < num_rows; ++local_row) {
        const uint32_t row = start_row + local_row * row_stride;  // TK2: strided dealing
        // TK2: the page and byte offset this row's chunks are read from
        const uint32_t in_page = seg_in_row ? row / seg_div : row;
        const uint32_t in_off = seg_in_row ? (row % seg_div) * seg_cols * element_bytes : 0;
        if constexpr (metadata_mode && per_row_metadata) {
            // this row's bound: page `row` of the [rows, 1] metadata tensor (same validation / clamp as above); in
            // segment mode page `row / SEG` (the user's bound over SEG * SEG_COLS columns), clamped into the segment
            CircularBuffer meta_cb_obj(meta_cb);
            meta_cb_obj.reserve_back(1);
            const uint32_t scratch = meta_cb_obj.get_write_ptr();
            const auto meta_acc =
                TensorAccessor(meta_args, get_common_arg_val<uint32_t>(topk_common_args::metadata_address));
            const uint32_t meta_page = seg_rows_per_user ? row / seg_div : row;
            noc.async_read(meta_acc, CoreLocalMem<uint8_t>(scratch), sizeof(uint32_t), {.page_id = meta_page}, {});
            noc.async_read_barrier();
            invalidate_l1_cache();
            const uint32_t metadata_length = CoreLocalMem<volatile uint32_t>(scratch)[0];
            synth_from = NO_SYNTH;
            fill_tail = false;
            if constexpr (seg_rows_per_user > 0) {
                const uint32_t user_len = tk2_user_len(metadata_length);  // TK2
                const uint32_t seg_start = (row % seg_div) * seg_cols;
                uint32_t row_len = user_len > seg_start ? user_len - seg_start : 0;
                if (row_len > seg_cols) {
                    row_len = seg_cols;
                }
                if (row_len == 0) {
                    // the empty segment: one synthesized chunk of -inf (every survivor -inf -> sentinel ids, as the
                    // unbounded row's row_total chunks of -inf leave it)
                    bounds = {1, llk_k, 0};
                    synth_from = 0;
                } else {
                    bounds = calculate_topk_bounds(row_len, llk_k);
                    const uint32_t trailing = row_total.num_chunks - bounds.num_chunks;
                    if constexpr (phantom_mode == 1) {
                        bounds.phantom_chunks = trailing;  // no pages: the compute replays merge + rebuild
                    } else if constexpr (phantom_mode == 2) {
                        if (trailing != 0) {
                            synth_from = bounds.num_chunks;  // the live pages, then `trailing` synthesized -inf pages
                            fill_tail = true;                // the last live page -inf beyond its tail
                            bounds = {row_total.num_chunks, row_total.tail_elements, 0};
                        }
                    }
                }
            } else {
                const bool metadata_valid = meta_offset <= input_width &&
                                            metadata_length <= input_width - meta_offset &&
                                            (metadata_length != 0 || meta_offset != 0);
                ASSERT(metadata_valid);
                uint32_t row_len = metadata_valid ? metadata_length + meta_offset : input_width;
                if (valid_end_cap != 0 && valid_end_cap < row_len) {
                    row_len = valid_end_cap;
                }
                bounds = calculate_topk_bounds(row_len, llk_k);
            }
            // the DRAM reads stop at the row's live chunks whatever the compute's chunk count
            live_chunks = (synth_from == 0) ? 0 : (synth_from == NO_SYNTH ? bounds.num_chunks : synth_from);
            live_tail_bytes = (synth_from == NO_SYNTH ? bounds.tail_elements : llk_k) * element_bytes;
            if (fill_tail) {
                // the partial live chunk's own width (bounds now carries the whole row's)
                const uint32_t seg_start = (row % seg_div) * seg_cols;
                const uint32_t user_len = tk2_user_len(metadata_length);  // TK2
                uint32_t row_len = user_len > seg_start ? user_len - seg_start : 0;
                if (row_len > seg_cols) {
                    row_len = seg_cols;
                }
                live_tail_bytes = calculate_topk_bounds(row_len, llk_k).tail_elements * element_bytes;
            }
            CoreLocalMem<TopkMetadataBounds> mailbox(scratch);
            mailbox->num_chunks = bounds.num_chunks;
            mailbox->tail_elements = bounds.tail_elements;
            mailbox->phantom_chunks = bounds.phantom_chunks;
            clobber_all_memory();
            meta_cb_obj.push_back(1);
        }
        for (uint32_t chunk = 0; chunk < bounds.num_chunks;) {
            // K3: the group = up to read_ahead chunks, never past the row's last chunk and never across the CB_IN ring
            // end (a group is one contiguous reserve)
            uint32_t grp = bounds.num_chunks - chunk;
            grp = grp < read_ahead ? grp : read_ahead;
            const uint32_t to_end = (ring_pages - wr_page) / tiles_per_chunk;
            grp = grp < to_end ? grp : to_end;
            {
                TK2_ZONE("RD_WAIT");
                input_cb.reserve_back(grp * tiles_per_chunk);
            }
            {
                TK2_ZONE("RD_READ");
                const uint32_t group_base = input_cb.get_write_ptr();
                for (uint32_t j = 0; j < grp; ++j) {
                    const uint32_t cj = chunk + j;
                    const uint32_t slot_bytes =
                        j * tiles_per_chunk * tile_bytes;  // this chunk's page(s) inside the reserved group
                    const bool synth = cj >= synth_from;
                    const bool last_live = cj + 1 == live_chunks;
                    const uint32_t active_chunk_bytes = last_live ? live_tail_bytes : chunk_bytes;
                    if (synth) {
                        // the whole page -inf (bf16 0xFF80): what the scorer's mask holds beyond the user's bound
                        volatile tt_l1_ptr uint32_t* fill =
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(group_base + slot_bytes);
                        for (uint32_t w = 0; w < tiles_per_chunk * tile_bytes / sizeof(uint32_t); ++w) {
                            fill[w] = NEG_INF_PAIR;
                        }
                        continue;
                    }
                    if (fill_tail && last_live) {
                        // the elements past the live tail -inf (disjoint from the bytes the read below lands on)
                        volatile tt_l1_ptr uint16_t* fill =
                            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(group_base + slot_bytes);
                        for (uint32_t e = active_chunk_bytes / element_bytes;
                             e < tiles_per_chunk * tile_bytes / element_bytes;
                             ++e) {
                            fill[e] = 0xFF80u;
                        }
                    }
                    for (uint32_t tile = 0; tile < tiles_per_chunk; ++tile) {
                        const uint32_t tile_offset = tile * tile_bytes;
                        const uint32_t read_bytes =
                            tile_offset < active_chunk_bytes
                                ? (active_chunk_bytes - tile_offset < tile_bytes ? active_chunk_bytes - tile_offset
                                                                                 : tile_bytes)
                                : 0;
                        if (read_bytes != 0) {
                            noc.async_read(
                                input,
                                input_cb,
                                read_bytes,
                                {.page_id = in_page, .offset_bytes = in_off + cj * chunk_bytes + tile_offset},  // TK2
                                {.offset_bytes = slot_bytes + tile_offset});
                        }
                    }
                }
                noc.async_read_barrier();  // ONE barrier per group
            }
            input_cb.push_back(grp * tiles_per_chunk);
            wr_page = (wr_page + grp * tiles_per_chunk) % ring_pages;
            chunk += grp;
        }
    }
    noc.async_full_barrier();
}
