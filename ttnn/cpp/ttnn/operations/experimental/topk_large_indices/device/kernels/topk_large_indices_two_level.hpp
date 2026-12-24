// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Shared by the three kernels of a two-level program. A two-level program selects each row's top k from the caller's
// maxima of 32-key blocks first, then from the keys of the K' (chunk_keys: 2048, or 512 for k <= 512) selected blocks:
//   stage 2: top-K' of the row's maxima -> selected block ids (compute), ascending block table (writer);
//   stage 3: the selected blocks gathered into one K' x 32-key candidate row (reader), its exact top-K'
//            (compute), candidate positions mapped back to keys (writer).
// (Stage 1, the block maxima, is the caller's: indexer_score writes them.) The program decides once, from the search
// length, whether its rows run this way or the single-level way. The two-level code compiles only into programs built
// with the two_level compile-time arg set.

#include <cstdint>

namespace topk_two_level {

// Keys per compute chunk (stage 2's maxima, stage 3's candidates): the internal k, which stage 2 also selects blocks
// by. 2048, or 512 for k <= 512 (narrow selection: 512 blocks, 16,384 candidates); a program's kernels get it as
// TOPK_TWO_LEVEL_CHUNK_KEYS, the host passes it to the *_for geometry below.
#ifndef TOPK_TWO_LEVEL_CHUNK_KEYS
#define TOPK_TWO_LEVEL_CHUNK_KEYS 2048
#endif
constexpr uint32_t wide_chunk_keys = 2048;
constexpr uint32_t narrow_chunk_keys = 512;
constexpr uint32_t chunk_keys = TOPK_TWO_LEVEL_CHUNK_KEYS;
static_assert(chunk_keys == wide_chunk_keys || chunk_keys == narrow_chunk_keys);
constexpr uint32_t block_keys = 32;
constexpr uint32_t block_bytes = block_keys * sizeof(uint16_t);
constexpr uint32_t selected_blocks = chunk_keys;
constexpr uint32_t candidate_keys = selected_blocks * block_keys;
constexpr uint32_t sentinel = 0xFFFFFFFFu;
// The physical widths a two-level program takes: rows longer than the candidate set, whose stage 3 is a real cut and
// runs on the long-row split body, up to rows whose stage 2 is one fused segment of maxima.
constexpr uint32_t max_stage2_chunks = 32;
constexpr uint32_t min_width_for(uint32_t keys) { return keys * block_keys + block_keys; }
constexpr uint32_t max_width_for(uint32_t keys) { return max_stage2_chunks * keys * block_keys; }
constexpr uint32_t min_width = min_width_for(chunk_keys);
constexpr uint32_t max_width = max_width_for(chunk_keys);

// The reader-to-compute mailbox of a two-level program: the single-level bounds (whole row, split half), then
// the mode and the search length.
constexpr uint32_t mailbox_mode_word = 4;
constexpr uint32_t mailbox_search_length_word = 5;
// The reader-to-writer mailbox page.
constexpr uint32_t writer_mailbox_mode_word = 0;
constexpr uint32_t writer_mailbox_search_length_word = 1;

constexpr uint32_t div_up(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

// The two-level compile-time args, one slot each in this order after each kernel's own args (host push order ==
// device read order). A single-level program passes the same slots with two_level 0, so every kernel's layout is
// fixed.
enum CompileArg : uint32_t {
    arg_two_level,
    arg_half_sem,
    arg_cb_header,
    arg_cb_staging,
    arg_cb_table,
    arg_cb_block_flags,
    arg_cb_half_table,
    arg_cb_writer_mailbox,
    arg_cb_split_table,
    arg_output_sem,
    num_compile_args
};

#ifdef KERNEL_BUILD
// Waits for this RISC's stores to L1, the last of them to the word at `addr`, to land before a CB push, the NoC or
// another core reads them: the fence orders the stores, a load from the address returns after the store, and an
// instruction using the loaded value waits for the load.
inline __attribute__((always_inline)) void wait_l1_store(uint32_t addr) {
    asm volatile("fence" ::: "memory");
    uint32_t value = *reinterpret_cast<const volatile uint32_t*>(addr & ~3u);
    asm volatile("mv %0, %0" : "+r"(value) : : "memory");
}

// A kernel's two-level compile-time args, from slot `base` of its compile args.
template <uint32_t base>
struct CompileArgs {
    static constexpr bool two_level = get_compile_time_arg_val(base + arg_two_level) != 0;
    static constexpr uint32_t half_sem = get_compile_time_arg_val(base + arg_half_sem);
    static constexpr uint32_t cb_header = get_compile_time_arg_val(base + arg_cb_header);
    static constexpr uint32_t cb_staging = get_compile_time_arg_val(base + arg_cb_staging);
    static constexpr uint32_t cb_table = get_compile_time_arg_val(base + arg_cb_table);
    static constexpr uint32_t cb_block_flags = get_compile_time_arg_val(base + arg_cb_block_flags);
    static constexpr uint32_t cb_half_table = get_compile_time_arg_val(base + arg_cb_half_table);
    static constexpr uint32_t cb_writer_mailbox = get_compile_time_arg_val(base + arg_cb_writer_mailbox);
    static constexpr uint32_t cb_split_table = get_compile_time_arg_val(base + arg_cb_split_table);
    static constexpr uint32_t output_sem = get_compile_time_arg_val(base + arg_output_sem);
};
#endif

// The writer's stage-2 block flags: a byte per block, scanned four 32-bit words at a time.
constexpr uint32_t flag_words(uint32_t search_len) { return div_up(div_up(search_len, block_keys), 16) * 4; }

// The block table goes from the writer to the reader a candidate chunk's blocks at a time: 2048 keys, 64 blocks (512
// keys, 16 blocks). Either way a table is 32 pages.
constexpr uint32_t table_page_entries_for(uint32_t keys) { return keys / block_keys; }
constexpr uint32_t table_page_bytes_for(uint32_t keys) { return table_page_entries_for(keys) * sizeof(uint32_t); }
constexpr uint32_t table_page_entries = table_page_entries_for(chunk_keys);
constexpr uint32_t table_page_bytes = table_page_bytes_for(chunk_keys);
constexpr uint32_t table_pages = selected_blocks / table_page_entries;
// The reader's gather staging (see its two_level_gather): a chunk stages at most one span of up to 32 blocks (2 KB) per
// two of its slots.
constexpr uint32_t gather_span_blocks = 32;
constexpr uint32_t staging_bytes_for(uint32_t keys) {
    return table_page_entries_for(keys) / 2 * gather_span_blocks * block_bytes;
}
constexpr uint32_t staging_bytes = staging_bytes_for(chunk_keys);

// What the reader sends the compute (a page in the header CB) and the writer (a page in its mailbox) next. A split pair
// runs its split row first, so the row's chain of hand-offs stays off the end of the program:
//   item_maxima_half    each core of the pair sorts its half of the row's maxima; the two halves are swapped and
//                       joined on both cores, so each builds the row's block table itself;
//   item_candidate_half each core sorts its half of the row's candidates; the second core sends its survivor;
//   item_join           the first core joins the halves and writes the row.
// A whole row is item_maxima then item_candidates. Each row's maxima come one item early, before the previous row's
// candidates (or the split row's candidate half), so its table is built while the compute sorts those.
constexpr uint32_t item_maxima = 0;
constexpr uint32_t item_candidates = 1;
constexpr uint32_t item_maxima_half = 2;
constexpr uint32_t item_candidate_half = 3;
constexpr uint32_t item_join = 4;
constexpr uint32_t item_end = 5;
constexpr uint32_t writer_header_code_word = 0;
constexpr uint32_t writer_header_row_word = 1;
// Set on a core's last output item: its reader, idle by then, maps half the row (see OutputJob).
constexpr uint32_t writer_header_shared_word = 2;

// The writer's request to the reader for its share of a core's last output: posted in the reader's staging CB (never
// reserved or pushed, so its write pointer is its base on both RISCs), free once the gathers are done, and flagged by
// output_sem (1 posted, 0 done). Positions at src, in pack_untilize's slices of source_slices_per_row per row, go
// mapped through the table at table_addr to dst, output slices [first_slice, end_slice).
struct OutputJob {
    uint32_t src;
    uint32_t dst;
    uint32_t table_addr;
    uint32_t first_slice;
    uint32_t end_slice;
    uint32_t source_slices_per_row;
    uint32_t slice_bytes;
};

#ifdef KERNEL_BUILD
// Stage 3's output map (see OutputJob): candidate positions, in rank order, to key indices. Returns the address of the
// last word stored.
inline __attribute__((always_inline)) uint32_t two_level_map_slices(
    uint32_t src,
    uint32_t dst,
    uint32_t table_addr,
    uint32_t first_slice,
    uint32_t end_slice,
    uint32_t source_slices_per_row,
    uint32_t slice_bytes) {
    const auto* table = reinterpret_cast<const uint32_t*>(table_addr);
    const uint32_t slice_entries = slice_bytes / sizeof(uint32_t);
    constexpr uint32_t batch = 8;
    for (uint32_t dst_slice = first_slice; dst_slice < end_slice; ++dst_slice) {
        // pack_untilize emits 16-element slices in face-pair order:
        // [top-left, bottom-left, top-right, bottom-right] for each tile column.
        const uint32_t tile_col = dst_slice >> 2;
        const uint32_t face_col = dst_slice & 0x1;
        const uint32_t face_row_offset = (dst_slice & 0x2) ? source_slices_per_row / 2 : 0;
        // A K' 512 row (one tile of two faces, 32 slices) is untilized in rank order.
        const uint32_t src_slice =
            source_slices_per_row == 32 ? dst_slice : (2 * tile_col) + face_col + face_row_offset;
        const auto* ranked = reinterpret_cast<const volatile uint32_t*>(src + src_slice * slice_bytes);
        auto* out = reinterpret_cast<volatile uint32_t*>(dst + dst_slice * slice_bytes);
        for (uint32_t i = 0; i < slice_entries; i += batch) {
            // Loads first, so their latencies overlap: the positions, then their blocks.
            uint32_t position[batch];
            uint32_t block[batch];
#pragma GCC unroll 8
            for (uint32_t j = 0; j < batch; ++j) {
                position[j] = ranked[i + j];
            }
#pragma GCC unroll 8
            for (uint32_t j = 0; j < batch; ++j) {
                block[j] = table[position[j] != sentinel ? position[j] / block_keys : 0];
            }
#pragma GCC unroll 8
            for (uint32_t j = 0; j < batch; ++j) {
                out[i + j] = position[j] != sentinel ? block[j] * block_keys + position[j] % block_keys : sentinel;
            }
        }
    }
    return dst + end_slice * slice_bytes - sizeof(uint32_t);
}
#endif

// Whether a program runs two-level for this search length. An empty row (a real-token end of 0) runs two-level
// too: with no blocks every stage passes -inf through, so the row comes out as sentinels.
constexpr bool two_level_mode_for(uint32_t search_len, uint32_t cutover) {
    return search_len >= cutover || search_len == 0;
}

// Stage-2 chunks of 2048 maxima for a search length: at least two, so every stage runs on the split body. Maxima
// past the row's blocks are -inf.
constexpr uint32_t stage2_chunks(uint32_t search_len) {
    const uint32_t chunks = div_up(div_up(search_len, block_keys), chunk_keys);
    return chunks < 2 ? 2 : chunks;
}

// A split row's stage-2 chunks: at least four, so each core's half has the two the split body needs.
constexpr uint32_t split_stage2_chunks(uint32_t search_len) {
    const uint32_t chunks = stage2_chunks(search_len);
    return chunks < 4 ? 4 : chunks;
}

// The candidate chunks of a row, and the second core's share of the block table: entries from second_half_entry on.
constexpr uint32_t candidate_chunks = candidate_keys / chunk_keys;
constexpr uint32_t second_half_entry = selected_blocks / 2;

}  // namespace topk_two_level
