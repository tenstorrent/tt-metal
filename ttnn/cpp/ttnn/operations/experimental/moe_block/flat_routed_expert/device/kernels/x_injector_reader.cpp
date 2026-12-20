// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Gather one super-block of indexed packed dispatch rows, or standalone BF16 rows.
// RT arguments are the input base, this relay's stride and first super-block, then the schedule.
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/packed_expert_rows.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "flat_accessors.hpp"
#include "flat_options.hpp"
#include "expert_schedule.hpp"

namespace rows = packed_expert_rows;

void kernel_main() {
    constexpr uint32_t meta_cb = get_named_compile_time_arg_val("x_meta_cb");
    moe_block_args::load();  // (this core's args from the DRAM table, or the runtime args: moe_block_args.hpp)
    constexpr uint32_t rm_cb = get_named_compile_time_arg_val("x_row_major_cb");
    constexpr uint32_t row_bytes = get_named_compile_time_arg_val("x_page_bytes");
    constexpr uint32_t num_e = flat_options::local_experts;
    constexpr uint32_t xr = flat_options::x_row_tiles;  // (the x path's sub-blocks: to_x_schedule)
    constexpr uint32_t nsb = flat_options::super_blocks_per_sub_block;
    constexpr uint32_t sbt = flat_options::super_block_tiles;
    constexpr bool packed = flat_options::x_packed;
    constexpr uint32_t gathered_tiles = rows::kRows;
    constexpr uint32_t sub_block_rows = xr * rows::kRows;
    constexpr uint32_t segment_bytes = sbt * rows::kColumns * sizeof(uint16_t);
    constexpr uint32_t page_bytes = packed ? rows::kBfpTile : segment_bytes;
    static_assert(
        !packed || (flat_options::x_indexed && flat_options::x_tile_bytes == rows::kBfpTile &&
                    (sbt == rows::kColumns || 2 * sbt == rows::kColumns)));
    const auto xg = TensorAccessor(flat_acc::x, moe_block_args::arg(0), row_bytes);
    // x_indexed: one page holds the whole [1, rows] index row: address it as bank 0's page 0 plus a byte offset
    uint64_t idx_base = 0;
    if constexpr (flat_options::x_indexed) {
        constexpr uint32_t token_index_arg = get_named_compile_time_arg_val("token_index_arg");
        idx_base = TensorAccessor(flat_acc::token_index, moe_block_args::arg(token_index_arg), sizeof(uint32_t))
                       .get_noc_addr(0);
    }
    // (XR x 32 words, <= 512 B: within this RISC's schedule scratch)
    const uint32_t idx_l1 = schedule_scratch(ScratchOwner::Brisc);
    // With multiple activation tiles and concurrent gate/up weight reads, publish each
    // 32-row gather separately. publish() always fences the reads before the handoff.
    constexpr bool publish_per_gather = packed && xr > 1 && flat_options::gate_up_reads_in_flight > 1;
    // For other half-width gathers, overlap two groups using separate transaction IDs.
    constexpr bool pipeline = packed && sbt < rows::kColumns && !publish_per_gather;
    constexpr uint32_t batch = get_named_compile_time_arg_val("row_chunks_per_read_barrier");
    constexpr uint32_t capacity = 2 * batch;  // same size as the host's input CB in 32-row chunks
    constexpr uint32_t step = publish_per_gather ? 1 : (pipeline ? batch / 2 : batch);
    constexpr uint32_t depth = pipeline ? 2 : 1;
    static_assert(step > 0 && capacity % step == 0);
    constexpr uint32_t index_trid = 1;
    const auto data_trid = [](uint32_t chunk) { return 2 + (chunk / step) % depth; };
    uint32_t issued = 0, retired = 0, l1 = 0;
    const auto publish = [&]() {
        if constexpr (pipeline) {
            noc_async_read_barrier_with_trid(data_trid(retired));
        } else {
            noc_async_read_barrier();
        }
        const uint32_t n = issued - retired < step ? issued - retired : step;
        cb_push_back(rm_cb, gathered_tiles * n);
        retired += n;
    };
    const uint32_t stride = moe_block_args::arg(1), first = moe_block_args::arg(2);
    // The tilizer consumes this relay's super-block count and optional segment selector.
    ExpertSchedule schedule;
    load_schedule<num_e>(schedule, 3, schedule_scratch(ScratchOwner::Brisc));
    to_x_schedule(schedule);
    // On balanced loads, bound the activation bursts competing with gate/up weight reads.
    // When one expert has more than twice the local mean, the extra waits slow down its
    // long gathers. Count all local experts (including idle ones) in the mean. Pinning can
    // split an expert into entries, but preserves both the total and the pre-split maximum.
    bool pace_reads = false;
    if constexpr (publish_per_gather) {
        uint32_t total_tokens = 0;
        for (uint32_t a = 0; a < schedule.entries; ++a) {
            total_tokens += schedule.tokens[a];
        }
        pace_reads = schedule.max_tokens * num_e <= 2 * total_tokens;
    }
    {
        const uint32_t tot = schedule.total_sub_blocks * nsb;
        cb_reserve_back(meta_cb, 1);
        auto* meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(meta_cb));
        meta[0] = tot > first ? (tot - first + stride - 1) / stride : 0;
        if constexpr (packed && sbt < rows::kColumns) {
            // The unpacker needs the segment number to select the correct half.
            meta[1] = first;
            meta[2] = stride;
        }
        cb_push_back(meta_cb, 1);
    }
    // Carry the next assigned super-block across sub-blocks and expert boundaries.
    // When nsb is odd, the two helpers alternate which one starts each sub-block.
    uint32_t j = first;
    for (uint32_t a = 0; a < schedule.entries; ++a) {
        const uint32_t off = schedule.first_row[a], count = schedule.tokens[a];
        for (uint32_t s = 0; s < schedule.sub_blocks[a]; ++s) {
            volatile tt_l1_ptr uint32_t* idx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(idx_l1);
            if constexpr (flat_options::x_indexed) {
                if (j < nsb) {
                    const uint32_t remaining = count - s * sub_block_rows;
                    const uint32_t live = remaining < sub_block_rows ? remaining : sub_block_rows;
                    // whole 32-row groups: the region is padded to 32 rows, so the read stays inside it
                    if constexpr (pipeline) {
                        noc_async_read_set_trid(index_trid);
                    }
                    noc_async_read(
                        idx_base + (off + s * sub_block_rows) * sizeof(uint32_t),
                        reinterpret_cast<uint32_t>(idx),
                        ((live + rows::kRows - 1) / rows::kRows) * rows::kRows * sizeof(uint32_t));
                    if constexpr (pipeline) {
                        noc_async_read_set_trid(data_trid(issued));
                        noc_async_read_barrier_with_trid(index_trid);
                    } else {
                        noc_async_read_barrier();
                    }
                }
            }
            for (; j < nsb; j += stride) {
                for (uint32_t m = 0; m < xr; ++m) {
                    if (issued % step == 0) {
                        if (issued - retired == depth * step) {
                            publish();
                        }
                        // The CB write pointer advances only on publish. Include all
                        // unpublished chunks in the reservation and wrap by capacity.
                        cb_reserve_back(rm_cb, gathered_tiles * (issued - retired + step));
                        if (issued == 0) {
                            l1 = get_write_ptr(rm_cb);
                        }
                        if constexpr (pipeline) {
                            noc_async_read_set_trid(data_trid(issued));
                        }
                    }
                    const uint32_t dst = l1 + (issued % capacity) * gathered_tiles * page_bytes;
                    const uint32_t r0 = s * sub_block_rows + m * rows::kRows;
                    const uint32_t live = r0 >= count ? 0 : (count - r0 < rows::kRows ? count - r0 : rows::kRows);
                    const auto* indices = idx + m * gathered_tiles;
                    if constexpr (packed) {
                        // Each exponent covers 16 values. Use the same offset in DRAM and L1
                        // so half-tile reads preserve the unpacker's 64-byte exponent stride.
                        constexpr uint32_t values = sbt * rows::kColumns;
                        const uint32_t start = j * sbt;
                        const uint32_t at = (start / rows::kColumns) * rows::kBfpTile;
                        const uint32_t half = (start % rows::kColumns) * rows::kColumns;
                        const uint32_t exponent_offset = half / rows::kValuesPerExponent;
                        const uint32_t mantissas = dst + gathered_tiles * rows::kBfpExponents + half;
                        const auto fetch = [&](uint32_t r, uint64_t addr) {
                            noc_async_read_one_packet(
                                addr + exponent_offset,
                                dst + exponent_offset + r * rows::kBfpExponents,
                                values / rows::kValuesPerExponent);
                            noc_async_read_one_packet(
                                addr + rows::kBfpExponents + half, mantissas + r * rows::kMantissas, values);
                        };
                        if constexpr (publish_per_gather) {
                            if (!pace_reads) {
                                for (uint32_t r = 0; r < live; ++r) {
                                    fetch(r, xg.get_noc_addr(indices[r], at));
                                }
                            } else {
                                // Alternate IDs 2 and 3. Only wait for the older four rows before
                                // reusing their ID. publish() drains both IDs, including a short tail.
                                constexpr uint32_t group_rows = 4;
                                uint32_t trid = 2;
                                for (uint32_t begin = 0; begin < live; begin += group_rows) {
                                    if (begin >= 2 * group_rows) {
                                        noc_async_read_barrier_with_trid(trid);
                                    }
                                    noc_async_read_set_trid(trid);
                                    const uint32_t end = begin + group_rows < live ? begin + group_rows : live;
                                    for (uint32_t r = begin; r < end; ++r) {
                                        fetch(r, xg.get_noc_addr(indices[r], at));
                                    }
                                    trid ^= 1;
                                }
                                noc_async_read_set_trid(0);
                            }
                        } else {
                            // Hide address-generation latency across four independent tokens.
                            uint32_t r = 0;
                            for (; r + 4 <= live; r += 4) {
                                const auto a = xg.get_noc_addr(indices[r], at);
                                const auto b = xg.get_noc_addr(indices[r + 1], at);
                                const auto c = xg.get_noc_addr(indices[r + 2], at);
                                const auto d = xg.get_noc_addr(indices[r + 3], at);
                                fetch(r, a);
                                fetch(r + 1, b);
                                fetch(r + 2, c);
                                fetch(r + 3, d);
                            }
                            for (; r < live; ++r) {
                                fetch(r, xg.get_noc_addr(indices[r], at));
                            }
                        }
                    } else {
                        constexpr uint32_t pages =
                            flat_options::hidden_tiles * rows::kColumns * sizeof(uint16_t) / row_bytes;
                        constexpr uint32_t bytes = row_bytes < segment_bytes ? row_bytes : segment_bytes;
                        for (uint32_t r = 0; r < live; ++r) {
                            const uint32_t row = flat_options::x_indexed ? indices[r] : off + r0 + r;
                            for (uint32_t q = 0; q < segment_bytes; q += bytes) {
                                const uint32_t pos = j * segment_bytes + q;
                                noc_async_read(
                                    xg.get_noc_addr(row * pages + pos / row_bytes, pos % row_bytes),
                                    dst + r * segment_bytes + q,
                                    bytes);
                            }
                        }
                    }
                    ++issued;
                    if constexpr (!pipeline) {
                        if (issued - retired == step) {
                            publish();
                        }
                    }
                }
            }
            j -= nsb;
        }
    }
    while (retired < issued) {
        publish();
    }
    if constexpr (pipeline) {
        noc_async_read_set_trid(0);
    }
    noc_async_full_barrier();
}
