// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Shared by the three kernels of a two-level program. A two-level program selects each row's top k from the caller's
// maxima of 32-key blocks first, then from the keys of the 2048 selected blocks only:
//   stage 2: top-2048 of the row's maxima -> selected block ids (compute), ascending block table (writer);
//   stage 3: the selected blocks gathered into one 65,536-key candidate row (reader), its exact top-2048
//            (compute), candidate positions mapped back to keys (writer).
// (Stage 1, the block maxima, is the caller's: indexer_score writes them.) The program decides once, from the search
// length, whether its rows run this way or the single-level way. The two-level code compiles only into programs built
// with the two_level compile-time arg set.

#include <cstdint>

namespace topk_two_level {

// Keys per compute chunk (stage 2's maxima, stage 3's candidates): the internal k, which stage 2 also selects blocks
// by.
constexpr uint32_t chunk_keys = 2048;
constexpr uint32_t block_keys = 32;
constexpr uint32_t block_bytes = block_keys * sizeof(uint16_t);
constexpr uint32_t selected_blocks = chunk_keys;
constexpr uint32_t candidate_keys = selected_blocks * block_keys;
constexpr uint32_t sentinel = 0xFFFFFFFFu;
// The physical widths a two-level program takes: rows longer than the candidate set, whose stage 3 is a real cut and
// runs on the long-row split body, up to rows whose stage 2 is one fused segment of maxima.
constexpr uint32_t min_width = candidate_keys + block_keys;
constexpr uint32_t max_stage2_chunks = 32;
constexpr uint32_t max_width = max_stage2_chunks * chunk_keys * block_keys;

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
};
#endif

// The writer's stage-2 block flags: a byte per block, scanned four 32-bit words at a time.
constexpr uint32_t flag_words(uint32_t search_len) { return div_up(div_up(search_len, block_keys), 16) * 4; }

// The block table goes from the writer to the reader a candidate chunk's blocks at a time: 2048 keys, 64 blocks.
constexpr uint32_t table_page_entries = chunk_keys / block_keys;
constexpr uint32_t table_page_bytes = table_page_entries * sizeof(uint32_t);
constexpr uint32_t table_pages = selected_blocks / table_page_entries;
// The reader's gather staging (see its two_level_gather): a chunk stages at most one span of up to 32 blocks (2 KB) per
// two of its slots.
constexpr uint32_t gather_span_blocks = 32;
constexpr uint32_t staging_bytes = table_page_entries / 2 * gather_span_blocks * block_bytes;

// What the reader sends the compute (a page in the header CB) and the writer (a page in its mailbox) next. A split pair
// runs its split row first, so the row's chain of hand-offs stays off the end of the program:
//   item_maxima_half    each core of the pair sorts its half of the row's maxima; the two halves are swapped and
//                       joined on both cores, so each builds the row's block table itself;
//   item_candidate_half each core sorts its half of the row's candidates; the second core sends its survivor;
//   item_join           the first core joins the halves and writes the row (after its first whole row's maxima, so
//                       the partner's survivor has time to arrive).
// A whole row is item_maxima then item_candidates.
constexpr uint32_t item_maxima = 0;
constexpr uint32_t item_candidates = 1;
constexpr uint32_t item_maxima_half = 2;
constexpr uint32_t item_candidate_half = 3;
constexpr uint32_t item_join = 4;
constexpr uint32_t item_end = 5;
constexpr uint32_t writer_header_code_word = 0;
constexpr uint32_t writer_header_row_word = 1;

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
