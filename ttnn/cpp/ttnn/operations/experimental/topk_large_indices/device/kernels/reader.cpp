// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
// Shared metadata read invalidates the reused L1 address before loading the next value.
#include "ttnn/operations/transformer/sdpa/device/kernels/dataflow/metadata_scalar_read.hpp"
#include "topk_large_indices_metadata.hpp"
#include "topk_large_indices_runtime_args.hpp"
#include "api/dataflow/noc_semaphore.h"
#include "topk_large_indices_two_level.hpp"

// The reader's own compile-time args, in the program factory's order.
constexpr uint32_t cb_in = get_compile_time_arg_val(0);
constexpr uint32_t chunk_bytes = get_compile_time_arg_val(1);
constexpr uint32_t tile_bytes = get_compile_time_arg_val(2);
constexpr uint32_t tiles_per_chunk = get_compile_time_arg_val(3);
constexpr auto input_args = TensorAccessorArgs<4>();
constexpr uint32_t metadata_args_base = input_args.next_compile_time_args_offset();
constexpr auto meta_args = TensorAccessorArgs<metadata_args_base + 3>();
// Real-token-end block, appended after the accessor above so those offsets are untouched.
constexpr uint32_t vend_args_base = meta_args.next_compile_time_args_offset();
constexpr auto vend_args = TensorAccessorArgs<vend_args_base>();
// The two-level args (see topk_two_level::CompileArg), then the maxima tensor's accessor.
using tl_args = topk_two_level::CompileArgs<vend_args.next_compile_time_args_offset()>;
constexpr auto block_max_args =
    TensorAccessorArgs<vend_args.next_compile_time_args_offset() + topk_two_level::num_compile_args>();

constexpr uint16_t neginf_bf16 = 0xFF80;
// The mode and search length words follow the whole-row and split bounds in the compute's mailbox.
static_assert(topk_two_level::mailbox_mode_word == 2 * topk_metadata_split_word_offset);

// Stores -inf into num_elements (at least 1) keys from l1_addr: a leading odd key alone, then whole words. Returns the
// address of the last key stored; the caller waits for the stores (topk_two_level::wait_l1_store) before the CB push
// that hands them on.
__attribute__((noinline)) uint32_t fill_neginf(uint32_t l1_addr, uint32_t num_elements) {
    const uint32_t end = l1_addr + num_elements * sizeof(uint16_t);
    uint32_t addr = l1_addr;
    if (addr & 2) {
        *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(addr) = neginf_bf16;
        addr += sizeof(uint16_t);
    }
#pragma GCC unroll 4
    for (; addr + sizeof(uint32_t) <= end; addr += sizeof(uint32_t)) {
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr) = (uint32_t{neginf_bf16} << 16) | neginf_bf16;
    }
    if (addr < end) {
        *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(addr) = neginf_bf16;
    }
    return end - sizeof(uint16_t);
}

// What the reader hands the compute and the writer next (see topk_two_level::item_maxima): a page in the header CB
// and one in the writer's mailbox.
FORCE_INLINE void two_level_announce(uint32_t code, uint32_t row, bool shared = false) {
    using namespace topk_two_level;
    CircularBuffer writer_mailbox(tl_args::cb_writer_mailbox);
    writer_mailbox.reserve_back(1);
    auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(writer_mailbox.get_write_ptr());
    words[writer_header_code_word] = code;
    words[writer_header_row_word] = row;
    words[writer_header_shared_word] = shared;
    wait_l1_store(reinterpret_cast<uint32_t>(&words[writer_header_shared_word]));
    writer_mailbox.push_back(1);
    CircularBuffer header(tl_args::cb_header);
    header.reserve_back(1);
    auto* header_word = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(header.get_write_ptr());
    *header_word = code;
    wait_l1_store(reinterpret_cast<uint32_t>(header_word));
    header.push_back(1);
}

// The NoC source of this core's L1 at `addr`.
FORCE_INLINE noc_traits_t<UnicastEndpoint>::src_args_type local_src(const Noc& noc, uint32_t addr) {
    const uint8_t noc_id = noc.get_noc_id();
    return {.noc_x = static_cast<uint32_t>(my_x[noc_id]), .noc_y = static_cast<uint32_t>(my_y[noc_id]), .addr = addr};
}

// One copy within this core's L1, from the source set by set_async_read_state: a gather's staged blocks into their
// slots. Out of line: each inlined NoC read is a few hundred bytes of a tight kernel config buffer.
__attribute__((noinline)) void local_copy(const Noc& noc, uint32_t src, uint32_t dst, uint32_t bytes) {
    noc.async_read_with_state(UnicastEndpoint{}, CoreLocalMem<uint32_t>(dst), bytes, local_src(noc, src), {});
}

// One read of `bytes` (at most a burst) from a row's DRAM bank at `src`. Out of line, as local_copy.
__attribute__((noinline)) void dram_read(const Noc& noc, uint64_t src, uint32_t dst, uint32_t bytes) {
    noc.async_read<NocOptions::DEFAULT, NOC_MAX_BURST_SIZE>(
        PrecomposedUnicastEndpoint{}, CoreLocalMem<uint32_t>(dst), bytes, {.noc_addr = src}, {});
}

// At most gather_ring of the gather's DRAM reads in flight: read i takes transaction id i % gather_ring + 1 once read
// i - gather_ring, its id's last, has landed. Out of line, as local_copy.
constexpr uint32_t gather_ring = 4;
static_assert(chunk_bytes <= NOC_MAX_BURST_SIZE);
__attribute__((noinline)) void gather_dram_read(
    const Noc& noc, uint64_t src, uint32_t dst, uint32_t bytes, uint32_t i) {
    const NocOptVals trid{.trid = i % gather_ring + 1};
    if (i >= gather_ring) {
        noc.async_read_barrier<NocOptions::TXN_ID>(trid);
    }
    noc.async_read<NocOptions::TXN_ID, NOC_MAX_BURST_SIZE>(
        PrecomposedUnicastEndpoint{}, CoreLocalMem<uint32_t>(dst), bytes, {.noc_addr = src}, {}, trid);
}

// Stage 3's gather: the selected blocks table[0 .. 64 * num_chunks) of `row` into num_chunks 2048-key candidate
// chunks. A row is one page in one bank, so its NoC address is resolved once and each block read is an offset from
// it. Sentinel slots and keys past the search length are -inf.
//
// The gather is bound by the number of DRAM reads more than their size, so reads are coalesced: a run of consecutive
// blocks is one read into its slots, and other selected blocks sharing an aligned 1-2 KB span are one read of their
// range into the staging CB, then copied to their slots by local L1 reads.
//
// Out of line: several call sites, and the kernel config buffer is tight. Each chunk waits for its page of the table:
// through the table CB, or (half_table) on the second core of a split pair, its writer's half of the split row's
// table, counted by half_sem.
template <typename InputAccessor>
__attribute__((noinline)) void two_level_gather(
    const Noc& noc,
    const InputAccessor& input,
    uint32_t search_len,
    uint32_t row,
    const volatile tt_l1_ptr uint32_t* table,
    uint32_t num_chunks,
    bool half_table) {
    using namespace topk_two_level;
    constexpr uint32_t blocks_per_chunk = chunk_bytes / block_bytes;
    static_assert(!tl_args::two_level || blocks_per_chunk == table_page_entries);
    CircularBuffer input_cb(cb_in);
    const uint32_t staging = CircularBuffer(tl_args::cb_staging).get_write_ptr();
    const uint32_t num_blocks = div_up(search_len, block_keys);
    const uint32_t last_block = num_blocks - 1;
    const uint32_t last_block_live = search_len - last_block * block_keys;
    // 2 KB spans for rows of at most 8 blocks per selected slot (up to about 512K keys), 1 KB for longer rows, where
    // the wider range reads measured slower than the reads they save.
    static_assert(1u << 5 == gather_span_blocks);
    const uint32_t span_shift = num_blocks > 8 * selected_blocks ? 4 : 5;
    const uint64_t row_noc_addr = input.get_noc_addr(row, 0, noc.get_noc_id());
    // The row is one page in one DRAM bank: its reads differ only in the low address word.
    ASSERT(
        num_blocks == 0 ||
        static_cast<uint32_t>(row_noc_addr) + num_blocks * block_bytes - 1 >= static_cast<uint32_t>(row_noc_addr));
    // A slot's staged source address, with bit 31 set; 0 for a slot read in place. Zeroed by a loop, not an
    // initialiser, which would pull in memset.
    uint32_t copy_from[blocks_per_chunk];
    for (uint32_t slot = 0; slot < blocks_per_chunk; ++slot) {
        copy_from[slot] = 0;
    }
    for (uint32_t chunk = 0; chunk < num_chunks; ++chunk) {
        if (half_table) {
            Semaphore<>(tl_args::half_sem).wait_min(chunk + 1);
        } else {
            CircularBuffer(tl_args::cb_table).wait_front(chunk + 1);
        }
        input_cb.reserve_back(tiles_per_chunk);
        const uint32_t chunk_base = input_cb.get_write_ptr();
        ASSERT((chunk_base & (block_bytes - 1)) == 0);
        // The chunk's blocks, read from L1 once.
        uint32_t chunk_table[blocks_per_chunk];
        const volatile tt_l1_ptr uint32_t* page = table + chunk * blocks_per_chunk;
#pragma GCC unroll 8
        for (uint32_t i = 0; i < blocks_per_chunk; ++i) {
            chunk_table[i] = page[i];
        }
        uint32_t partial_slot = blocks_per_chunk;
        // The last -inf stored into the chunk, if any.
        uint32_t last_fill = 0;
        uint32_t staged = staging;
        bool copies = false;
        uint32_t slot = 0;
        uint32_t reads = 0;
        while (slot < blocks_per_chunk) {
            const uint32_t block = chunk_table[slot];
            if (block == sentinel) {
                last_fill = fill_neginf(chunk_base + slot * block_bytes, block_keys);
                ++slot;
                continue;
            }
            uint32_t run = 1;
            while (slot + run < blocks_per_chunk && chunk_table[slot + run] == block + run) {
                ++run;
            }
            // A lone block: the other selected blocks of its span, if any, join it in one staged read.
            uint32_t group = 1;
            if (run == 1) {
                while (slot + group < blocks_per_chunk && chunk_table[slot + group] != sentinel &&
                       chunk_table[slot + group] >> span_shift == block >> span_shift) {
                    ++group;
                }
            }
            if (group == 1) {
                if (block <= last_block && last_block < block + run) {
                    partial_slot = slot + (last_block - block);
                }
                gather_dram_read(
                    noc,
                    row_noc_addr + block * block_bytes,
                    chunk_base + slot * block_bytes,
                    run * block_bytes,
                    reads++);
                slot += run;
                continue;
            }
            const uint32_t span_bytes = (chunk_table[slot + group - 1] - block + 1) * block_bytes;
            gather_dram_read(noc, row_noc_addr + block * block_bytes, staged, span_bytes, reads++);
            for (uint32_t i = 0; i < group; ++i) {
                const uint32_t member = chunk_table[slot + i];
                if (member == last_block) {
                    partial_slot = slot + i;
                }
                copy_from[slot + i] = (staged + (member - block) * block_bytes) | (1u << 31);
            }
            copies = true;
            staged += span_bytes;
            slot += group;
        }
        noc.async_read_barrier();
        // The staged copies' source, this core's L1; transaction id 0 again for every later read, in this kernel and
        // the next on this RISC.
        noc.set_async_read_state<NocOptions::TXN_ID>(UnicastEndpoint{}, 0, local_src(noc, 0), {.trid = 0});
        if (copies) {
            for (slot = 0; slot < blocks_per_chunk;) {
                const uint32_t from = copy_from[slot];
                if (!(from >> 31)) {
                    ++slot;
                    continue;
                }
                // Slots whose staged sources are contiguous (consecutive members, or adjacent groups) move in one copy.
                uint32_t count = 1;
                while (slot + count < blocks_per_chunk && copy_from[slot + count] == from + count * block_bytes) {
                    copy_from[slot + count] = 0;
                    ++count;
                }
                copy_from[slot] = 0;
                local_copy(noc, from & 0x7FFFFFFFu, chunk_base + slot * block_bytes, count * block_bytes);
                slot += count;
            }
            noc.async_read_barrier();
        }
        if (partial_slot < blocks_per_chunk && last_block_live < block_keys) {
            // The last block is read whole; its keys past the search length are stale.
            last_fill = fill_neginf(
                chunk_base + partial_slot * block_bytes + last_block_live * sizeof(uint16_t),
                block_keys - last_block_live);
        }
        if (last_fill != 0) {
            wait_l1_store(last_fill);
        }
        clobber_all_memory();
        input_cb.push_back(tiles_per_chunk);
    }
}

// The maxima of the blocks of `row` from first_key (a block start) holding its next `live` keys, computed here, into
// `dst` (slot b for block b): the keys through the staging CB, each block's largest live key, with -0 and subnormals
// read as +0 as the compute's unpack does. Less than a block of keys.
template <typename InputAccessor>
__attribute__((noinline)) void two_level_block_maxima(
    const Noc& noc, const InputAccessor& input, uint32_t row, uint32_t first_key, uint32_t live, uint32_t dst) {
    using namespace topk_two_level;
    const uint32_t staging = CircularBuffer(tl_args::cb_staging).get_write_ptr();
    const uint32_t blocks = div_up(live, block_keys);
    dram_read(
        noc,
        input.get_noc_addr(row, 0, noc.get_noc_id()) + first_key * sizeof(uint16_t),
        staging,
        blocks * block_bytes);
    noc.async_read_barrier();
    // Keys as integers in value order: a negative one with every bit flipped, a non-negative one with its sign set.
    // The maximum of the keys is the maximum of these; -0 and subnormals read as +0 after it, which is the maximum of
    // the flushed keys exactly when one of them is the maximum.
    const auto ordered = [](uint32_t bits) { return bits ^ ((0u - (bits >> 15)) & 0x7FFFu) ^ 0x8000u; };
    const auto* pairs = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(staging);
    auto* maxima = reinterpret_cast<uint16_t*>(dst);
    for (uint32_t block = 0; block < blocks; ++block) {
        uint32_t best0 = 0;
        uint32_t best1 = 0;
        for (uint32_t word = block * block_keys / 2; word < (block + 1) * block_keys / 2; ++word) {
            const uint32_t pair = pairs[word];
            // Keys past live, in the last block, are stale: 0 orders below every key.
            const uint32_t lo = 2 * word < live ? ordered(pair & 0xFFFFu) : 0;
            const uint32_t hi = 2 * word + 1 < live ? ordered(pair >> 16) : 0;
            best0 = lo > best0 ? lo : best0;
            best1 = hi > best1 ? hi : best1;
        }
        const uint32_t best = best0 > best1 ? best0 : best1;
        // Back from the order: a set sign bit was a non-negative key.
        const uint32_t bits = best & 0x8000u ? best & 0x7FFFu : ~best & 0xFFFFu;
        maxima[block] = (bits & 0x7F80u) == 0 ? 0 : bits;
    }
    wait_l1_store(reinterpret_cast<uint32_t>(&maxima[blocks - 1]));
}

// Stage 2 of one row, chunks [first_chunk, end_chunk) of its block maxima: from the maxima tensor through the input
// CB, one chunk per reserve so a chunk never wraps. Past the row's blocks a chunk is -inf.
template <typename InputAccessor, typename MaxAccessor>
FORCE_INLINE void two_level_stage2(
    const Noc& noc,
    const InputAccessor& input,
    const MaxAccessor& block_max,
    uint32_t search_len,
    uint32_t row,
    uint32_t first_chunk,
    uint32_t end_chunk) {
    using namespace topk_two_level;
    CircularBuffer input_cb(cb_in);
    const uint32_t max_bytes = div_up(search_len, block_keys) * sizeof(uint16_t);
    for (uint32_t chunk = first_chunk; chunk < end_chunk; ++chunk) {
        input_cb.reserve_back(tiles_per_chunk);
        const uint32_t dst = input_cb.get_write_ptr();
        const uint32_t first = chunk * chunk_bytes;
        const uint32_t bytes =
            max_bytes > first ? (max_bytes - first < chunk_bytes ? max_bytes - first : chunk_bytes) : 0;
        for (uint32_t offset = 0; offset < bytes; offset += tile_bytes) {
            const uint32_t piece = bytes - offset < tile_bytes ? bytes - offset : tile_bytes;
            noc.async_read(
                block_max, input_cb, piece, {.page_id = row, .offset_bytes = first + offset}, {.offset_bytes = offset});
        }
        if (bytes < chunk_bytes) {
            wait_l1_store(fill_neginf(dst + bytes, (chunk_bytes - bytes) / sizeof(uint16_t)));
        }
        noc.async_read_barrier();
        // The caller's maxima are of whole blocks; a partial last block's keys past the search length must not count.
        const uint32_t last_first = max_bytes - sizeof(uint16_t);
        if (search_len % block_keys != 0 && last_first >= first && last_first < first + chunk_bytes) {
            two_level_block_maxima(
                noc,
                input,
                row,
                search_len - search_len % block_keys,
                search_len % block_keys,
                dst + last_first - first);
        }
        clobber_all_memory();
        input_cb.push_back(tiles_per_chunk);
    }
}

// A two-level program's items on this core (see topk_two_level::item_maxima): a split pair's halves of its split row
// first, then the core's whole rows, first_row and every row_stride-th after it.
template <typename InputAccessor, typename MaxAccessor>
FORCE_INLINE void two_level_run(
    const Noc& noc,
    const InputAccessor& input,
    const MaxAccessor& block_max,
    uint32_t search_len,
    const volatile tt_l1_ptr uint32_t* row_lengths,
    uint32_t first_row,
    uint32_t row_stride,
    uint32_t num_rows,
    bool has_split,
    bool second_half,
    uint32_t split_row) {
    using namespace topk_two_level;
    const uint32_t num_whole_rows = has_split ? num_rows - 1 : num_rows;
    // The shared extent fixes the mailbox schedule, even for a split row. Bound both the
    // block maxima (including the recomputed partial block) and the gather by each row.
    const auto visible = [&](uint32_t row) { return row_lengths ? row_lengths[row] : search_len; };
    CircularBuffer table_cb(tl_args::cb_table);
    // Each row's stage 2 is announced one item early, before the previous row's stage 3, so the writer builds a row's
    // table while the compute sorts the previous row's candidates: the table CB holds two tables.
    const auto whole_row_maxima = [&](uint32_t local_row) {
        const uint32_t row = first_row + local_row * row_stride;
        two_level_announce(item_maxima, row);
        two_level_stage2(noc, input, block_max, visible(row), row, 0, stage2_chunks(search_len));
    };
    // A table is the oldest in the table CB when its row is gathered.
    const auto gather_by_table_cb = [&](uint32_t row, uint32_t num_chunks) {
        two_level_gather(
            noc,
            input,
            visible(row),
            row,
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(table_cb.get_read_ptr()),
            num_chunks,
            false);
        table_cb.wait_front(table_pages);
        table_cb.pop_front(table_pages);
    };
    if (has_split) {
        const auto maxima = half_bounds({split_stage2_chunks(search_len), chunk_keys}, chunk_keys, second_half);
        two_level_announce(item_maxima_half, split_row);
        two_level_stage2(
            noc,
            input,
            block_max,
            visible(split_row),
            split_row,
            maxima.first_chunk,
            maxima.first_chunk + maxima.num_chunks);
    }
    if (num_whole_rows > 0) {
        whole_row_maxima(0);
    }
    if (has_split) {
        two_level_announce(item_candidate_half, split_row);
        // A chunk is a table page (see two_level_gather): the first core gathers by the table's first half, the
        // second by its writer's copy of the second half.
        if (second_half) {
            two_level_gather(
                noc,
                input,
                visible(split_row),
                split_row,
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(CircularBuffer(tl_args::cb_half_table).get_write_ptr()),
                candidate_chunks / 2,
                true);
        } else {
            gather_by_table_cb(split_row, candidate_chunks / 2);
            two_level_announce(item_join, split_row, /*shared*/ num_whole_rows == 0);
        }
    }
    for (uint32_t local_row = 0; local_row < num_whole_rows; ++local_row) {
        if (local_row + 1 < num_whole_rows) {
            whole_row_maxima(local_row + 1);
        }
        two_level_announce(
            item_candidates, first_row + local_row * row_stride, /*shared*/ local_row + 1 == num_whole_rows);
        gather_by_table_cb(first_row + local_row * row_stride, candidate_chunks);
    }
    // The second half of this core's last output, once the writer posts it (see topk_two_level::OutputJob).
    if (num_whole_rows > 0 || (has_split && !second_half)) {
        Semaphore<> output_sem(tl_args::output_sem);
        output_sem.wait(1);
        const auto* job =
            reinterpret_cast<const volatile tt_l1_ptr OutputJob*>(CircularBuffer(tl_args::cb_staging).get_write_ptr());
        const uint32_t last_stored = two_level_map_slices(
            job->src,
            job->dst,
            job->table_addr,
            job->first_slice,
            job->end_slice,
            job->source_slices_per_row,
            job->slice_bytes);
        wait_l1_store(last_stored);
        output_sem.set(0);
    }
    two_level_announce(item_end, 0);
}

void kernel_main() {
    const uint32_t src_addr = get_common_arg_val<uint32_t>(topk_common_args::input_address);
    const uint32_t start_row = get_arg_val<uint32_t>(topk_core_args::reader_start_row);
    const uint32_t num_rows = get_arg_val<uint32_t>(topk_core_args::reader_num_rows);
    constexpr bool row_split = get_named_compile_time_arg_val("row_split") != 0;
    const uint32_t split_row = row_split ? get_arg_val<uint32_t>(topk_core_args::reader_split_row) : 0;
    const bool has_split = row_split && get_arg_val<uint32_t>(topk_core_args::reader_has_split) != 0;
    const bool second_half = row_split && get_arg_val<uint32_t>(topk_core_args::reader_second_half) != 0;
    uint32_t search_len = get_common_arg_val<uint32_t>(topk_common_args::search_length);
    const uint32_t input_page_bytes = get_common_arg_val<uint32_t>(topk_common_args::input_row_bytes);

    constexpr uint32_t element_bytes = sizeof(uint16_t);  // input is validated as BFLOAT16
    constexpr uint32_t llk_k = chunk_bytes / element_bytes;
    // THE metadata-mode selector for this kernel. One flag, not one per metadata argument: the host
    // validates the metadata tensors as a group, so inside this mode every metadata read is legal.
    constexpr bool metadata_mode = get_compile_time_arg_val(metadata_args_base) != 0;
    constexpr uint32_t meta_cb = get_compile_time_arg_val(metadata_args_base + 1);
    constexpr uint32_t meta_offset = get_compile_time_arg_val(metadata_args_base + 2);
    constexpr uint32_t neginf_bf16_pair = 0xFF80FF80u;
    const uint32_t two_level_cutover =
        tl_args::two_level ? get_common_arg_val<uint32_t>(topk_common_args::two_level_cutover) : 0;

    const auto input = TensorAccessor(input_args, src_addr, input_page_bytes);
    const uint32_t input_width = input_page_bytes / element_bytes;
    CircularBuffer input_cb(cb_in);
    Noc noc;

    TopkMetadataBounds bounds;
    TopkSegmentBounds whole;
    TopkSegmentBounds split;
    // The compute reads its bounds (and a two-level program's mode and length) from this mailbox page, which the
    // metadata reads also use as scratch.
    CircularBuffer meta_cb_obj(meta_cb);
    constexpr uint32_t causal_rows = get_named_compile_time_arg_val("causal_rows");
    constexpr uint32_t ratio = get_named_compile_time_arg_val("causal_ratio");
    volatile tt_l1_ptr uint32_t* row_lengths = nullptr;
    if constexpr (causal_rows != 0) {
        // All cores use the same extent, including partners that split a row. The
        // existing compute and writer schedules can then run unchanged.
        meta_cb_obj.reserve_back(1);
        const uint32_t address = meta_cb_obj.get_write_ptr() + 64;
        const auto positions =
            TensorAccessor(meta_args, get_common_arg_val<uint32_t>(topk_common_args::metadata_address));
        noc.async_read(positions, CoreLocalMem<uint8_t>(address), causal_rows * sizeof(uint32_t), {.page_id = 0}, {});
        noc.async_read_barrier();
        invalidate_l1_cache();
        row_lengths = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address);
        search_len = 1;  // all padding still sends one masked element
        for (uint32_t i = 0; i < causal_rows; ++i) {
            const uint32_t p = row_lengths[i];
            const uint32_t length = p == 0xffffffffu ? 0 : (p + 1) / (ratio ? ratio : 1);
            row_lengths[i] = length < input_width ? length : input_width;
            if (length > search_len) {
                search_len = length;
            }
        }
        search_len = search_len < input_width ? search_len : input_width;
    } else if constexpr (metadata_mode) {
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
    }
    bounds = calculate_topk_bounds(search_len, llk_k);
    whole = whole_row_bounds(bounds);
    if constexpr (row_split) {
        // The compute also needs this core's half of the split row.
        split = half_bounds(bounds, llk_k, second_half);
    }
    const bool two_level_mode = tl_args::two_level && topk_two_level::two_level_mode_for(search_len, two_level_cutover);
    if constexpr (metadata_mode || tl_args::two_level) {
        // The mailbox's last word stored below.
        constexpr uint32_t last_mailbox_word = tl_args::two_level ? topk_two_level::mailbox_search_length_word
                                               : row_split
                                                   ? topk_metadata_split_word_offset + topk_metadata_tail_elements_word
                                                   : topk_metadata_tail_elements_word;
        if constexpr (!metadata_mode) {
            meta_cb_obj.reserve_back(1);
        }
        auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_cb_obj.get_write_ptr());
        words[topk_metadata_num_chunks_word] = whole.num_chunks;
        words[topk_metadata_tail_elements_word] = whole.tail_elements;
        if constexpr (row_split) {
            words[topk_metadata_split_word_offset + topk_metadata_num_chunks_word] = split.num_chunks;
            words[topk_metadata_split_word_offset + topk_metadata_tail_elements_word] = split.tail_elements;
        }
        if constexpr (tl_args::two_level) {
            words[topk_two_level::mailbox_mode_word] = two_level_mode ? 1u : 0u;
            words[topk_two_level::mailbox_search_length_word] = search_len;
        }
        topk_two_level::wait_l1_store(reinterpret_cast<uint32_t>(&words[last_mailbox_word]));
        meta_cb_obj.push_back(1);
    }

    if constexpr (tl_args::two_level) {
        // The writer learns the mode and the search length here; it has no bound of its own.
        CircularBuffer writer_mailbox(tl_args::cb_writer_mailbox);
        writer_mailbox.reserve_back(1);
        auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(writer_mailbox.get_write_ptr());
        words[topk_two_level::writer_mailbox_mode_word] = two_level_mode ? 1u : 0u;
        words[topk_two_level::writer_mailbox_search_length_word] = search_len;
        topk_two_level::wait_l1_store(
            reinterpret_cast<uint32_t>(&words[topk_two_level::writer_mailbox_search_length_word]));
        writer_mailbox.push_back(1);
        if (two_level_mode) {
            const auto block_max = TensorAccessor(
                block_max_args,
                get_common_arg_val<uint32_t>(topk_common_args::block_max_address),
                get_common_arg_val<uint32_t>(topk_common_args::block_max_row_bytes));
            two_level_run(
                noc,
                input,
                block_max,
                search_len,
                row_lengths,
                get_arg_val<uint32_t>(topk_core_args::reader_two_level_first_row),
                get_common_arg_val<uint32_t>(topk_common_args::two_level_row_stride),
                num_rows,
                has_split,
                second_half,
                split_row);
            return;
        }
    }

    // One loop for both: without a split row, has_split is false and every row takes the whole-row bounds.
    const uint32_t num_whole_rows = has_split ? num_rows - 1 : num_rows;
    for (uint32_t local_row = 0; local_row < num_rows; ++local_row) {
        const bool is_split = has_split && local_row == num_whole_rows;
        const uint32_t row = is_split ? split_row : start_row + local_row;
        const TopkSegmentBounds& segment = is_split ? split : whole;
        const uint32_t tail_chunk_bytes = segment.tail_elements * element_bytes;
        if (segment.empty) {
            // Nothing valid in this half: hand the compute one chunk of -inf so its survivors lose the merge.
            input_cb.reserve_back(tiles_per_chunk);
            auto* chunk_words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(input_cb.get_write_ptr());
            for (uint32_t word = 0; word < tiles_per_chunk * tile_bytes / sizeof(uint32_t); ++word) {
                chunk_words[word] = neginf_bf16_pair;
            }
            topk_two_level::wait_l1_store(
                reinterpret_cast<uint32_t>(&chunk_words[tiles_per_chunk * tile_bytes / sizeof(uint32_t) - 1]));
            input_cb.push_back(tiles_per_chunk);
            continue;
        }
        for (uint32_t chunk = 0; chunk < segment.num_chunks; ++chunk) {
            const uint32_t row_chunk = segment.first_chunk + chunk;
            const uint32_t active_chunk_bytes = (chunk + 1 == segment.num_chunks) ? tail_chunk_bytes : chunk_bytes;
            input_cb.reserve_back(tiles_per_chunk);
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
                        {.page_id = row, .offset_bytes = row_chunk * chunk_bytes + tile_offset},
                        {.offset_bytes = tile_offset});
                }
            }
            noc.async_read_barrier();
            if constexpr (causal_rows != 0) {
                const uint32_t first = row_chunk * llk_k;
                const uint32_t length = row_lengths[row];
                const uint32_t stop = active_chunk_bytes / element_bytes;
                if (length < first + stop) {
                    const uint32_t start = length > first ? length - first : 0;
                    topk_two_level::wait_l1_store(fill_neginf(input_cb.get_write_ptr() + 2 * start, stop - start));
                }
            }
            input_cb.push_back(tiles_per_chunk);
        }
    }
}
