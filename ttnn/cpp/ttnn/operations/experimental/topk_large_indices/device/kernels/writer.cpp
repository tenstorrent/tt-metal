// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "topk_large_indices_runtime_args.hpp"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/tensor/noc_traits.h"
#include "topk_large_indices_two_level.hpp"

namespace {

constexpr auto indices_args = TensorAccessorArgs<6>();
// The split-row args: landing and send CBs, the two semaphores, the survivor's tiles and bytes.
constexpr uint32_t split_args_base = indices_args.next_compile_time_args_offset();
// The two-level args (see topk_two_level::CompileArg).
using tl_args = topk_two_level::CompileArgs<split_args_base + 6>;

template <uint32_t source_slices_per_row, uint32_t output_slices_per_row, uint32_t slice_bytes>
FORCE_INLINE void copy_row_to_scratch(CircularBuffer& src_cb, CircularBuffer& scratch_cb, const Noc& noc) {
    static_assert(source_slices_per_row == 64 || source_slices_per_row == 128);
    static_assert(output_slices_per_row >= 1 && output_slices_per_row <= source_slices_per_row);
    constexpr uint32_t transfer_bytes = slice_bytes;
    static_assert(transfer_bytes <= NOC_MAX_BURST_SIZE);

    const uint32_t src_base = src_cb.get_read_ptr();
    const uint32_t dst_base = scratch_cb.get_write_ptr();
    const uint32_t noc_id = noc.get_noc_id();
    const auto local_src = [noc_id](uint32_t addr) {
        return noc_traits_t<UnicastEndpoint>::src_args_type{
            .noc_x = static_cast<uint32_t>(my_x[noc_id]), .noc_y = static_cast<uint32_t>(my_y[noc_id]), .addr = addr};
    };

    noc.set_async_read_state<NocOptions::DEFAULT, NOC_MAX_BURST_SIZE>(
        UnicastEndpoint{}, transfer_bytes, local_src(src_base));

    for (uint32_t dst_slice = 0; dst_slice < output_slices_per_row; ++dst_slice) {
        // pack_untilize emits 16-element slices in face-pair order:
        // [top-left, bottom-left, top-right, bottom-right] for each tile column.
        const uint32_t tile_col = dst_slice >> 2;
        const uint32_t face_col = dst_slice & 0x1;
        const uint32_t face_row_offset = (dst_slice & 0x2) ? source_slices_per_row / 2 : 0;
        const uint32_t src_slice = (2 * tile_col) + face_col + face_row_offset;
        const uint32_t src_addr = src_base + src_slice * slice_bytes;
        const uint32_t dst_addr = dst_base + dst_slice * slice_bytes;
        noc.async_read_with_state<NocOptions::DEFAULT, NOC_MAX_BURST_SIZE>(
            UnicastEndpoint{},
            CoreLocalMem<uint32_t>(dst_addr),
            transfer_bytes,
            local_src(src_addr),
            {.offset_bytes = 0});
    }
    noc.async_read_barrier();
}

template <
    uint32_t source_slices_per_row,
    uint32_t output_slices_per_row,
    uint32_t slice_bytes,
    typename TensorAccessorT>
FORCE_INLINE void issue_reordered_row_write(
    CircularBuffer& src_cb,
    CircularBuffer& scratch_cb,
    const Noc& noc,
    const TensorAccessorT& tensor,
    uint32_t row,
    uint32_t row_bytes) {
    src_cb.wait_front(1);
    scratch_cb.reserve_back(1);
    copy_row_to_scratch<source_slices_per_row, output_slices_per_row, slice_bytes>(src_cb, scratch_cb, noc);
    src_cb.pop_front(1);

    scratch_cb.push_back(1);
    scratch_cb.wait_front(1);
    noc.async_write(scratch_cb, tensor, row_bytes, {.offset_bytes = 0}, {.page_id = row, .offset_bytes = 0});
}

template <typename TensorAccessorT>
FORCE_INLINE void issue_contiguous_row_write(
    CircularBuffer& src_cb, const Noc& noc, const TensorAccessorT& tensor, uint32_t row, uint32_t row_bytes) {
    src_cb.wait_front(1);
    noc.async_write(src_cb, tensor, row_bytes, {.offset_bytes = 0}, {.page_id = row, .offset_bytes = 0});
}

template <
    uint32_t source_slices_per_row,
    uint32_t output_slices_per_row,
    uint32_t slice_bytes,
    typename TensorAccessorT>
FORCE_INLINE void write_row_indices(
    CircularBuffer& indices_cb,
    CircularBuffer& indices_scratch_cb,
    const Noc& noc,
    const TensorAccessorT& indices,
    uint32_t row,
    uint32_t row_bytes) {
    if constexpr (source_slices_per_row == 32) {
        issue_contiguous_row_write(indices_cb, noc, indices, row, row_bytes);
        noc.async_writes_flushed();
        indices_cb.pop_front(1);
    } else {
        issue_reordered_row_write<source_slices_per_row, output_slices_per_row, slice_bytes>(
            indices_cb, indices_scratch_cb, noc, indices, row, row_bytes);
        noc.async_writes_flushed();
        indices_scratch_cb.pop_front(1);
    }
}

// Stage 2 of a row: the selected blocks, in any order, become the ascending block table the reader gathers by,
// sentinels last; stage 3's remap reads it too. The table goes out a chunk's page at a time, so the reader gathers each
// chunk as soon as its blocks are known. On the second core of a split pair (second_half) only the table's second half
// is built, into the half-table CB, its pages counted on half_sem. Returns the table's address. `poll` runs while
// waiting and between flag words, for work that must not wait behind the build.
template <typename Poll>
FORCE_INLINE uint32_t two_level_table(CircularBuffer& indices_cb, uint32_t search_len, bool second_half, Poll&& poll) {
    using namespace topk_two_level;
    CircularBuffer table_cb(tl_args::cb_table);
    const uint32_t num_blocks = div_up(search_len, block_keys);
    // A byte per block: setting one is a single store, with no read-modify-write to wait on.
    auto* flags = reinterpret_cast<uint8_t*>(CircularBuffer(tl_args::cb_block_flags).get_write_ptr());
    while (!indices_cb.pages_available_at_front(1)) {
        poll();
    }
    const auto* selected = reinterpret_cast<const uint32_t*>(indices_cb.get_read_ptr());
    constexpr uint32_t batch = 8;
    for (uint32_t i = 0; i < selected_blocks; i += batch) {
        // The loads go first, so their latencies overlap.
        uint32_t blocks[batch];
#pragma GCC unroll 8
        for (uint32_t j = 0; j < batch; ++j) {
            blocks[j] = selected[i + j];
        }
#pragma GCC unroll 8
        for (uint32_t j = 0; j < batch; ++j) {
            if (blocks[j] < num_blocks) {
                flags[blocks[j]] = 1;
            }
        }
    }
    indices_cb.pop_front(1);

    // Entries [first_entry, selected_blocks) of the table, from table_addr.
    const uint32_t first_entry = second_half ? second_half_entry : 0;
    uint32_t table_addr;
    if (second_half) {
        table_addr = CircularBuffer(tl_args::cb_half_table).get_write_ptr();
    } else {
        table_cb.reserve_back(table_pages);
        table_addr = table_cb.get_write_ptr();
    }
    auto* table = reinterpret_cast<uint32_t*>(table_addr);
    auto* half_pages = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(tl_args::half_sem));
    uint32_t pushed = 0;
    const auto publish = [&](uint32_t entries) {
        const uint32_t built = entries > first_entry ? entries - first_entry : 0;
        if ((pushed + 1) * table_page_entries > built) {
            return;
        }
        // A store to L1 may still be in flight when the reader sees the page. The last store was table[built - 1]:
        // reading it back and using the value waits for the stores to land.
        wait_l1_store(reinterpret_cast<uint32_t>(&table[built - 1]));
        for (; (pushed + 1) * table_page_entries <= built; ++pushed) {
            if (!second_half) {
                table_cb.push_back(1);
            }
        }
        if (second_half) {
            *half_pages = pushed;
        }
    };
    // Four flag words at a time; each nonzero one is cleared for the next table.
    auto* packed = reinterpret_cast<uint32_t*>(flags);
    uint32_t count = 0;
    const uint32_t words = flag_words(search_len);
    for (uint32_t word = 0; word < words; word += 4) {
        uint32_t set[4];
#pragma GCC unroll 4
        for (uint32_t j = 0; j < 4; ++j) {
            set[j] = packed[word + j];
        }
#pragma GCC unroll 4
        for (uint32_t j = 0; j < 4; ++j) {
            if (set[j] != 0) {
                packed[word + j] = 0;
                // Flags are 0 or 1 bytes: the multiply sums them into the top byte. Entries before the half are
                // only counted.
                const uint32_t flagged = (set[j] * 0x01010101u) >> 24;
                if (count + flagged <= first_entry) {
                    count += flagged;
                    continue;
                }
                do {
                    if (count >= first_entry) {
                        table[count - first_entry] = ((word + j) << 2) + (__builtin_ctz(set[j]) >> 3);
                    }
                    ++count;
                    set[j] &= set[j] - 1;
                } while (set[j] != 0);
            }
        }
        publish(count);
        poll();
    }
    for (; count < selected_blocks; ++count) {
        if (count >= first_entry) {
            table[count - first_entry] = sentinel;
        }
    }
    publish(selected_blocks);
    return table_addr;
}

// Stage 3's output for one of this core's rows: candidate positions in rank order, mapped through the table to key
// indices, straight from the compute's untilized row into the scratch CB. On a core's last row (shared) the reader maps
// the second half. Out of line: it has a call site per schedule.
template <uint32_t source_slices_per_row, uint32_t output_slices_per_row, uint32_t slice_bytes, typename IndicesT>
__attribute__((noinline)) void two_level_output(
    const Noc& noc,
    CircularBuffer& indices_cb,
    CircularBuffer& indices_scratch_cb,
    const IndicesT& indices,
    uint32_t row_bytes,
    uint32_t row,
    uint32_t table_addr,
    bool shared) {
    using namespace topk_two_level;
    indices_cb.wait_front(1);
    indices_scratch_cb.reserve_back(1);
    const uint32_t src = indices_cb.get_read_ptr();
    const uint32_t dst = indices_scratch_cb.get_write_ptr();
    Semaphore<> output_sem(tl_args::output_sem);
    uint32_t own_slices = output_slices_per_row;
    if (shared) {
        own_slices = output_slices_per_row / 2;
        auto* job =
            reinterpret_cast<volatile tt_l1_ptr OutputJob*>(CircularBuffer(tl_args::cb_staging).get_write_ptr());
        job->src = src;
        job->dst = dst;
        job->table_addr = table_addr;
        job->first_slice = own_slices;
        job->end_slice = output_slices_per_row;
        job->source_slices_per_row = source_slices_per_row;
        job->slice_bytes = slice_bytes;
        wait_l1_store(reinterpret_cast<uint32_t>(&job->slice_bytes));
        output_sem.set(1);
    }
    const uint32_t last_stored =
        two_level_map_slices(src, dst, table_addr, 0, own_slices, source_slices_per_row, slice_bytes);
    // The stores land before the NoC reads the row; the reader's, before it clears output_sem.
    wait_l1_store(last_stored);
    output_sem.wait(0);
    indices_cb.pop_front(1);
    indices_scratch_cb.push_back(1);
    indices_scratch_cb.wait_front(1);
    noc.async_write(indices_scratch_cb, indices, row_bytes, {.offset_bytes = 0}, {.page_id = row, .offset_bytes = 0});
    noc.async_writes_flushed();
    indices_scratch_cb.pop_front(1);
}

}  // namespace

void kernel_main() {
    const uint32_t indices_addr = get_common_arg_val<uint32_t>(topk_common_args::output_address);
    const uint32_t start_row = get_arg_val<uint32_t>(topk_core_args::writer_start_row);
    const uint32_t num_rows = get_arg_val<uint32_t>(topk_core_args::writer_num_rows);
    constexpr bool row_split = get_named_compile_time_arg_val("row_split") != 0;
    const bool has_split = row_split && get_arg_val<uint32_t>(topk_core_args::writer_has_split) != 0;
    const bool second_half = row_split && get_arg_val<uint32_t>(topk_core_args::writer_second_half) != 0;
    // The second half ships its survivor to the first, which merges it and writes the row.
    const bool receives_survivor = has_split && !second_half;
    const bool sends_survivor = has_split && second_half;
    const uint32_t partner_noc_x = row_split ? get_arg_val<uint32_t>(topk_core_args::writer_partner_noc_x) : 0;
    const uint32_t partner_noc_y = row_split ? get_arg_val<uint32_t>(topk_core_args::writer_partner_noc_y) : 0;
    const uint32_t split_row = row_split ? get_arg_val<uint32_t>(topk_core_args::writer_split_row) : 0;

    constexpr uint32_t cb_indices = get_compile_time_arg_val(0);
    constexpr uint32_t cb_indices_scratch = get_compile_time_arg_val(1);
    constexpr uint32_t indices_page_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t source_slices_per_row = get_compile_time_arg_val(3);
    constexpr uint32_t output_slices_per_row = get_compile_time_arg_val(4);
    constexpr uint32_t indices_slice_bytes = get_compile_time_arg_val(5);
    constexpr uint32_t cb_landing = get_compile_time_arg_val(split_args_base);
    constexpr uint32_t cb_send = get_compile_time_arg_val(split_args_base + 1);
    constexpr uint32_t credit_sem_id = get_compile_time_arg_val(split_args_base + 2);
    constexpr uint32_t data_sem_id = get_compile_time_arg_val(split_args_base + 3);
    constexpr uint32_t survivor_tiles = get_compile_time_arg_val(split_args_base + 4);
    constexpr uint32_t survivor_bytes = get_compile_time_arg_val(split_args_base + 5);

    const auto indices = TensorAccessor(indices_args, indices_addr, indices_page_bytes);
    CircularBuffer indices_cb(cb_indices);
    CircularBuffer indices_scratch_cb(cb_indices_scratch);
    CircularBuffer landing_cb(cb_landing);
    CircularBuffer send_cb(cb_send);
    Semaphore<> credit_sem(credit_sem_id);
    Semaphore<> data_sem(data_sem_id);
    Noc noc;

    // The landing CB is one survivor slot cycled whole, so its base is the same address on every core -- every CB
    // here is created over the whole grid, so the allocator gives each core the same layout.
    const uint32_t landing_base = row_split ? landing_cb.get_write_ptr() : 0;

    const uint32_t num_whole_rows = has_split ? num_rows - 1 : num_rows;
    // A split pair's survivor, its first `bytes`, goes into the partner's landing CB once the partner has credited the
    // slot for the `sends`-th time, then is counted on the partner's data_sem.
    const auto send_survivor = [&](uint32_t sends, uint32_t bytes) {
        credit_sem.wait_min(sends);
        send_cb.wait_front(survivor_tiles);
        noc.async_write(
            send_cb,
            UnicastEndpoint{},
            bytes,
            {.offset_bytes = 0},
            {.noc_x = partner_noc_x, .noc_y = partner_noc_y, .addr = landing_base});
        noc.async_write_barrier();
        send_cb.pop_front(survivor_tiles);
        data_sem.up(noc, partner_noc_x, partner_noc_y, 1);
    };
    // The partner's `received`-th survivor has landed (it counts data_sem only after its write drained): the slot is
    // pushed whole.
    const auto take_survivor = [&](uint32_t received) {
        data_sem.wait_min(received);
        landing_cb.push_back(survivor_tiles);
    };
    // The landing slot is free once the compute has consumed it: credit the partner's next send.
    const auto credit_partner = [&]() {
        landing_cb.reserve_back(survivor_tiles);
        credit_sem.up(noc, partner_noc_x, partner_noc_y, 1);
    };
    if constexpr (tl_args::two_level) {
        using namespace topk_two_level;
        CircularBuffer mailbox_cb(tl_args::cb_writer_mailbox);
        mailbox_cb.wait_front(1);
        const auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mailbox_cb.get_read_ptr());
        const bool two_level_mode = words[writer_mailbox_mode_word] != 0;
        const uint32_t search_len = words[writer_mailbox_search_length_word];
        mailbox_cb.pop_front(1);
        if (two_level_mode) {
            // A split pair swaps its maxima halves' survivors, then the second core sends its candidate half's. They
            // are fused: one sequence, the slot's first half.
            constexpr uint32_t fused_survivor_bytes = survivor_bytes / 2;
            if (has_split) {
                credit_partner();
            }
            // The block flags start clear; each table's scan clears the flags it finds.
            auto* packed = reinterpret_cast<uint32_t*>(CircularBuffer(tl_args::cb_block_flags).get_write_ptr());
            for (uint32_t word = 0; word < flag_words(search_len); ++word) {
                packed[word] = 0;
            }
            // The whole rows' tables, oldest first: a row's table is built one item before the previous row's
            // output (see the reader's two_level_run), so two are pending at most.
            uint32_t whole_tables[2];
            uint32_t tables_built = 0;
            uint32_t tables_output = 0;
            // The partner's candidate-half survivor, for the split row's join: handed to the compute as soon as it
            // lands, even mid-way through the next row's table build, so the join never waits for that build.
            bool join_survivor_taken = !receives_survivor;
            const auto poll_join_survivor = [&]() {
                if (!join_survivor_taken && data_sem.value() >= 2) {
                    landing_cb.push_back(survivor_tiles);
                    join_survivor_taken = true;
                }
            };
            // The reader announces each item (see topk_two_level::item_maxima).
            while (true) {
                mailbox_cb.wait_front(1);
                const auto* header = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mailbox_cb.get_read_ptr());
                const uint32_t item = header[writer_header_code_word];
                const uint32_t row = header[writer_header_row_word];
                const bool shared = header[writer_header_shared_word] != 0;
                mailbox_cb.pop_front(1);
                if (item == item_end) {
                    break;
                }
                if (item == item_maxima_half) {
                    send_survivor(1, fused_survivor_bytes);
                    take_survivor(1);
                    const uint32_t table_addr = two_level_table(indices_cb, search_len, second_half, [] {});
                    if (receives_survivor) {
                        // Kept for the row's output at its join: the reader frees the table CB's copy after its
                        // gather.
                        noc.async_read(
                            UnicastEndpoint{},
                            CircularBuffer(tl_args::cb_split_table),
                            table_pages * table_page_bytes,
                            {.noc_x = static_cast<uint32_t>(my_x[noc.get_noc_id()]),
                             .noc_y = static_cast<uint32_t>(my_y[noc.get_noc_id()]),
                             .addr = table_addr},
                            {.offset_bytes = 0});
                        noc.async_read_barrier();
                        credit_partner();
                    }
                    continue;
                }
                if (item == item_candidate_half) {
                    if (sends_survivor) {
                        send_survivor(2, fused_survivor_bytes);
                    }
                    continue;
                }
                if (item == item_join) {
                    if (!join_survivor_taken) {
                        take_survivor(2);
                        join_survivor_taken = true;
                    }
                    two_level_output<source_slices_per_row, output_slices_per_row, indices_slice_bytes>(
                        noc,
                        indices_cb,
                        indices_scratch_cb,
                        indices,
                        indices_page_bytes,
                        row,
                        CircularBuffer(tl_args::cb_split_table).get_write_ptr(),
                        shared);
                    continue;
                }
                if (item == item_maxima) {
                    whole_tables[tables_built++ % 2] =
                        two_level_table(indices_cb, search_len, false, poll_join_survivor);
                    continue;
                }
                // The row's table: freed in the table CB by the reader's gather, but the table that reuses its slot
                // is built only after this output.
                two_level_output<source_slices_per_row, output_slices_per_row, indices_slice_bytes>(
                    noc,
                    indices_cb,
                    indices_scratch_cb,
                    indices,
                    indices_page_bytes,
                    row,
                    whole_tables[tables_output++ % 2],
                    shared);
            }
            noc.async_write_barrier();
            noc.async_atomic_barrier();
            return;
        }
    }
    for (uint32_t local_row = 0; local_row < num_rows; ++local_row) {
        const bool is_split = has_split && local_row == num_whole_rows;
        const uint32_t row = is_split ? split_row : start_row + local_row;

        if (is_split && receives_survivor) {
            credit_partner();
            take_survivor(1);
        }

        if (is_split && sends_survivor) {
            send_survivor(1, survivor_bytes);
            noc.async_atomic_barrier();
        } else {
            write_row_indices<source_slices_per_row, output_slices_per_row, indices_slice_bytes>(
                indices_cb, indices_scratch_cb, noc, indices, row, indices_page_bytes);
        }
    }

    noc.async_write_barrier();
    if constexpr (row_split) {
        noc.async_atomic_barrier();
    }
}
