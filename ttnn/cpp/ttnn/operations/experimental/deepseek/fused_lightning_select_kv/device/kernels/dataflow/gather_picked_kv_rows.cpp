// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// One worker's share of gather_picked_kv_rows: both data-movement RISCs of every core run this, each on its own NoC.
//
// Every core holds all query rows' picks, each row {count, pad x3, keys in ascending order}. The workers split query
// row 0's picks evenly; the keys where its share starts and ends also bound the worker's share of the other rows'
// lists (found by bisection), so a key several rows picked falls to one worker, which reads its row once. Rows of
// consecutive tokens pick nearly the same keys, so the shares stay even.

#include <algorithm>
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/local_tensor_accessor.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t num_queries = get_arg(args::num_queries);
    constexpr uint32_t picks_row_words = get_arg(args::picks_row_words);
    constexpr uint32_t block_size = get_arg(args::block_size);
    constexpr uint32_t stage_rows = get_arg(args::stage_rows);
    constexpr uint32_t num_workers = get_arg(args::num_workers);
    constexpr uint32_t output_row_offset = get_arg(args::output_row_offset);
    constexpr uint32_t output_row_stride = get_arg(args::output_row_stride);
    constexpr uint32_t kKeysWord = 4;
    constexpr uint32_t bank_rows = stage_rows / 2;
    constexpr uint32_t kEntriesPerRead = 16;  // page-table entries in a 64 B DRAM-aligned chunk
    const uint32_t worker = get_arg(args::worker);

    const auto kv_cache = TensorAccessor(tensor::kv_cache);
    const auto page_table = TensorAccessor(tensor::page_table);
    const auto output = TensorAccessor(tensor::output);
    DataflowBuffer stage_dfb(dfb::stage);
    DataflowBuffer table_dfb(dfb::table);
    Noc noc;

    invalidate_l1_cache();
    const LocalTensorAccessor<uint32_t> picks_shard(tensor::picks);
    const uint32_t* const picks =
        reinterpret_cast<const uint32_t*>(static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&picks_shard[0])));

    // This worker's keys are [key_first, key_end).
    const uint32_t count0 = picks[0];
    auto boundary = [&](uint32_t w) -> uint32_t {
        if (w == 0) {
            return 0;
        }
        const uint32_t at = w * count0 / num_workers;
        return w == num_workers || at >= count0 ? UINT32_MAX : picks[kKeysWord + at];
    };
    const uint32_t key_first = boundary(worker);
    const uint32_t key_end = boundary(worker + 1);
    if (key_first >= key_end) {
        return;  // fewer picks than workers
    }

    // Per query row, its next pick and the end of this worker's run of them.
    uint32_t next[num_queries];
    uint32_t end[num_queries];
    uint32_t lowest = UINT32_MAX;
    uint32_t highest = 0;
    for (uint32_t row = 0; row < num_queries; ++row) {
        const uint32_t* keys = picks + row * picks_row_words + kKeysWord;
        const uint32_t count = picks[row * picks_row_words];
        next[row] = std::lower_bound(keys, keys + count, key_first) - keys;
        end[row] = std::lower_bound(keys + next[row], keys + count, key_end) - keys;
        if (next[row] != end[row]) {
            lowest = std::min(lowest, keys[next[row]]);
            highest = std::max(highest, keys[end[row] - 1]);
        }
    }
    if (lowest == UINT32_MAX) {
        return;
    }

    // The page table's entries of these keys' blocks.
    const uint32_t table_first = lowest / block_size / kEntriesPerRead * kEntriesPerRead;
    const uint32_t table_end = (highest / block_size / kEntriesPerRead + 1) * kEntriesPerRead;
    table_dfb.reserve_back(1);
    noc.async_read(
        page_table,
        table_dfb,
        (table_end - table_first) * sizeof(uint32_t),
        {.page_id = 0, .offset_bytes = table_first * static_cast<uint32_t>(sizeof(uint32_t))},
        {.offset_bytes = 0});
    noc.async_read_barrier();
    invalidate_l1_cache();
    const volatile tt_l1_ptr uint32_t* table =
        reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(table_dfb.get_write_ptr());

    stage_dfb.reserve_back(stage_rows);
    const uint32_t row_bytes = stage_dfb.get_entry_size();
    uint32_t masks[bank_rows];
    for (uint32_t bank = 0;; bank ^= 1) {
        const uint32_t base = bank * bank_rows;
        uint32_t n = 0;
        for (; n < bank_rows; ++n) {
            // The lowest key not gathered yet, and the query rows that picked it.
            uint32_t key = UINT32_MAX;
            uint32_t mask = 0;
            for (uint32_t row = 0; row < num_queries; ++row) {
                if (next[row] == end[row]) {
                    continue;
                }
                const uint32_t row_key = picks[row * picks_row_words + kKeysWord + next[row]];
                if (row_key < key) {
                    key = row_key;
                    mask = 1u << row;
                } else if (row_key == key) {
                    mask |= 1u << row;
                }
            }
            if (mask == 0) {
                break;
            }
            masks[n] = mask;
            for (uint32_t m = mask; m != 0; m &= m - 1) {
                ++next[__builtin_ctz(m)];
            }
            const uint32_t page = table[key / block_size - table_first] * block_size + key % block_size;
            noc.async_read(kv_cache, stage_dfb, row_bytes, {.page_id = page}, {.offset_bytes = (base + n) * row_bytes});
        }
        if (n == 0) {
            break;
        }
        noc.async_read_barrier();
        // Drains the other bank's writes, which were overlapping these reads, so it can be read into next.
        noc.async_writes_flushed();
        // The picks this bank took from each row are the last ones before next[row].
        uint32_t out[num_queries];
        for (uint32_t row = 0; row < num_queries; ++row) {
            out[row] = output_row_offset + row * output_row_stride + next[row];
        }
        for (uint32_t j = 0; j < n; ++j) {
            for (uint32_t m = masks[j]; m != 0; m &= m - 1) {
                --out[__builtin_ctz(m)];
            }
        }
        for (uint32_t j = 0; j < n; ++j) {
            for (uint32_t m = masks[j]; m != 0; m &= m - 1) {
                noc.async_write(
                    stage_dfb,
                    output,
                    row_bytes,
                    {.offset_bytes = (base + j) * row_bytes},
                    {.page_id = out[__builtin_ctz(m)]++});
            }
        }
    }
    noc.async_write_barrier();
}
