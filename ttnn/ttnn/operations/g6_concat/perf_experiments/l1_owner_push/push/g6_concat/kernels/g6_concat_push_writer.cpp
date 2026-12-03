// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
//
// SPDX-License-Identifier: Apache-2.0

// page_push (every input interleaved in L1). Page q of an L1-interleaved input sits in bank
// q mod NB, at bank-local address base + (q div NB) * page_bytes. This core is the worker of one L1
// bank (per-core RT arg), so the pages it owns of input k are q = bank, bank + NB, bank + 2 NB, ...
// and they sit back to back in its own L1 from base_k on. Each owned page is written straight from
// there to its output page: one NoC transfer per page, no NoC read, no CB.
//
// Output page of input k's page q (page_copy_address_map): q = o * C_k + c' -> o * C + Coff_k + c'.
//
// Lanes: the core's owned pages (all inputs, in input order) are dealt round-robin to num_lanes
// copies of this kernel (BRISC on NOC1 = lane 0, NCRISC on NOC0 = lane 1), so both RISCs and both
// NoCs issue writes. Lane l takes owned page g when g mod num_lanes == l.
//
// A page whose output tile row is partial (v <= trim_rows_max) moves rows [0, v) only, at identical
// offsets (alignment-legal), exactly as the pull path's writer does. bfloat8_b and ROW_MAJOR pages
// always move whole (trim compiled out).
//
// No kernel_lib helper copies pages without DEST; the pull path's reader/writer pair is bypassed on
// purpose: the read leg is what this regime removes.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "g6_concat_tile_rows.hpp"

namespace {

// Common runtime args; layout mirrors _push_common_args() in g6_concat_program_descriptor.py.
constexpr uint32_t CRTA_OUTPUT_BASE = 0;
constexpr uint32_t CRTA_OUT_WT = 1;
constexpr uint32_t CRTA_OUT_HT = 2;
constexpr uint32_t CRTA_LAST_ROW_VALID_ROWS = 3;
constexpr uint32_t CRTA_NUM_INPUTS = 4;
constexpr uint32_t CRTA_NUM_SLICES = 5;       // O
constexpr uint32_t CRTA_PAGES_PER_SLICE = 6;  // C = sum C_k
constexpr uint32_t CRTA_FIRST_INPUT = 7;
constexpr uint32_t CRTA_WORDS_PER_INPUT = 2;  // base address, C_k

}  // namespace

void kernel_main() {
    constexpr uint32_t page_bytes = get_compile_time_arg_val(0);
    constexpr uint32_t face_row_bytes = get_compile_time_arg_val(1);
    // 0: every page moves whole. Otherwise the output has a partial last tile row with
    // v <= trim_rows_max, and those pages move rows [0, v) only.
    constexpr uint32_t trim_rows_max = get_compile_time_arg_val(2);
    constexpr uint32_t lane = get_compile_time_arg_val(3);
    constexpr uint32_t num_lanes = get_compile_time_arg_val(4);
    constexpr uint32_t num_banks = get_compile_time_arg_val(5);
    // 0: owned pages dealt round-robin to the lanes. 1: lane 0 takes the first lane0_pages owned
    // pages (per-core RT arg), lane 1 the rest, as contiguous ranges (an uneven split between NoCs).
    constexpr bool range_split = get_compile_time_arg_val(6) != 0;
    constexpr auto output_args = TensorAccessorArgs<7>();
    static_assert(num_banks == NUM_L1_BANKS, "host and device disagree on the L1 bank count");
    static_assert(lane < num_lanes, "lane out of range");

    const uint32_t bank = get_arg_val<uint32_t>(0);
    const uint32_t lane0_pages = get_arg_val<uint32_t>(1);

    const auto output = TensorAccessor(output_args, get_common_arg_val<uint32_t>(CRTA_OUTPUT_BASE), page_bytes);
    const uint32_t out_wt = get_common_arg_val<uint32_t>(CRTA_OUT_WT);
    const uint32_t out_ht = get_common_arg_val<uint32_t>(CRTA_OUT_HT);
    const uint32_t last_row_valid_rows = get_common_arg_val<uint32_t>(CRTA_LAST_ROW_VALID_ROWS);
    const uint32_t num_inputs = get_common_arg_val<uint32_t>(CRTA_NUM_INPUTS);
    const uint32_t num_slices = get_common_arg_val<uint32_t>(CRTA_NUM_SLICES);
    const uint32_t pages_per_slice = get_common_arg_val<uint32_t>(CRTA_PAGES_PER_SLICE);

    // Input-page distance between two consecutive pages of this lane, and their L1 distance.
    constexpr uint32_t lane_step = range_split ? 1 : num_lanes;
    constexpr uint32_t page_stride = lane_step * num_banks;
    constexpr uint32_t l1_stride = lane_step * page_bytes;

    uint32_t input_offset = 0;  // Coff_k
    uint32_t dealt = 0;         // owned pages of the inputs before k (mod num_lanes matters)
    for (uint32_t k = 0; k < num_inputs; ++k) {
        const uint32_t base = get_common_arg_val<uint32_t>(CRTA_FIRST_INPUT + k * CRTA_WORDS_PER_INPUT);
        const uint32_t c_k = get_common_arg_val<uint32_t>(CRTA_FIRST_INPUT + k * CRTA_WORDS_PER_INPUT + 1);
        const uint32_t n_k = num_slices * c_k;
        if (bank < n_k) {
            const uint32_t owned = (n_k - 1 - bank) / num_banks + 1;
            uint32_t first, end;
            if constexpr (range_split) {
                // This lane's global owned range, [0, lane0_pages) or [lane0_pages, inf), in input k.
                const uint32_t lo = lane == 0 ? 0 : lane0_pages;
                const uint32_t hi = lane == 0 ? lane0_pages : 0xFFFFFFFFu;
                first = lo > dealt ? lo - dealt : 0;
                end = hi <= dealt ? 0 : (hi - dealt < owned ? hi - dealt : owned);
            } else {
                // First owned index i of this input dealt to this lane: (dealt + i) mod num_lanes == lane.
                first = (lane + num_lanes - dealt % num_lanes) % num_lanes;
                end = owned;
            }
            dealt += owned;
            if (first < end) {
                const uint32_t count = (end - 1 - first) / lane_step + 1;
                const uint32_t q = bank + first * num_banks;
                uint32_t o = q / c_k;
                uint32_t c = q - o * c_k;
                const uint32_t step_o = page_stride / c_k;
                const uint32_t step_c = page_stride - step_o * c_k;
                // Bank-local address of input page q (bank offset included by the accessor).
                const auto input =
                    TensorAccessor(TensorAccessorArgs<output_args.next_compile_time_args_offset()>(), base, page_bytes);
                uint32_t src = static_cast<uint32_t>(input.get_noc_addr(q));
                for (uint32_t j = 0; j < count; ++j) {
                    const uint32_t out_page = o * pages_per_slice + input_offset + c;
                    if constexpr (trim_rows_max == 0) {
                        noc_async_write_page(out_page, output, src);
                    } else {
                        const uint32_t tile_row = (out_page / out_wt) % out_ht;
                        const uint32_t valid_rows = tile_row + 1 == out_ht ? last_row_valid_rows : g6_concat::TILE_ROWS;
                        if (g6_concat::is_trimmed<trim_rows_max>(valid_rows)) {
                            g6_concat::for_each_valid_row_piece<face_row_bytes>(
                                valid_rows, [&](uint32_t offset_bytes, uint32_t size_bytes) {
                                    noc_async_write_page(
                                        out_page, output, src + offset_bytes, size_bytes, offset_bytes);
                                });
                        } else {
                            noc_async_write_page(out_page, output, src);
                        }
                    }
                    src += l1_stride;
                    o += step_o;
                    c += step_c;
                    if (c >= c_k) {
                        c -= c_k;
                        ++o;
                    }
                }
            }
        }
        input_offset += c_k;
    }
    noc_async_write_barrier();
}
