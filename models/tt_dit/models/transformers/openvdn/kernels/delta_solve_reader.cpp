// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Reader for delta_solve_compute.cpp. Per matrix m of this core: A's 16 tiles, alpha as 4 column-broadcast tiles
// (HAS_ALPHA), then B's 16 tiles. A and B are `[..., 128, 128]` fp32 tiled, so matrix m is pages 16 m .. 16 m + 15;
// alpha is `[..., 1, 128]` fp32 tiled (row 0 of 4 tiles per matrix, pages 4 m .. 4 m + 3).
//
// Compile-time args: has_alpha, units, main cores, grid width, L1_IN, HALF_ALPHA, then the tensor accessor args of a,
// b, alpha, constants.
// Common runtime args: a, b, alpha, constants addresses, then a, b, constants of the extra set (see delta_solve).
// No per-core args: core i of the grid (row-major) takes the main set's matrices first .. first + count - 1 as
// `_split_work` deals them, or, from i = main cores on, extra matrix i - main cores.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t cb_a = 0;
constexpr uint32_t cb_b = 1;
constexpr uint32_t cb_alpha = 2;
constexpr uint32_t cb_const = 3;
constexpr uint32_t cb_scratch = 4;
constexpr uint32_t TILES = 16;
constexpr uint32_t NT = 4;
}  // namespace

void kernel_main() {
    constexpr uint32_t units = get_compile_time_arg_val(1);
    constexpr uint32_t main_cores = get_compile_time_arg_val(2);
    constexpr uint32_t grid_x = get_compile_time_arg_val(3);
    const uint32_t index = get_absolute_logical_y() * grid_x + get_absolute_logical_x();
    // A core of the second set of matrices (no alpha, see delta_solve's `extra`) reads no alpha.
    const bool in_main = index < main_cores;
    const uint32_t base = units / main_cores, extra = units % main_cores;
    const uint32_t first = in_main ? index * base + (index < extra ? index : extra) : index - main_cores;
    const uint32_t count = in_main ? base + (index < extra ? 1 : 0) : 1;
    const uint32_t a_addr = get_common_arg_val<uint32_t>(in_main ? 0 : 4);
    const uint32_t b_addr = get_common_arg_val<uint32_t>(in_main ? 1 : 5);
    const uint32_t alpha_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t const_addr = get_common_arg_val<uint32_t>(in_main ? 3 : 6);

    const bool has_alpha = get_compile_time_arg_val(0) != 0 && in_main;
    // L1_IN: the main set's A and B in the L1 of the statistics cores (kernels_openvdn.StatsL1): matrix m's tiles at
    // a's address + 4096 (32 slot + t) (A) and + 4096 (32 slot + 16 + t) (B) on the core of common arg 7 + m
    // (x | y << 8 | slot << 16).
    constexpr bool L1_IN = get_compile_time_arg_val(4) != 0;
    // HALF_ALPHA: the broadcast alpha tiles hold alpha / 2 (exact: one less in the exponent), the compute's
    // symmetrisation (X + X^T) / 2 then needs no separate halving.
    constexpr bool HALF_ALPHA = get_compile_time_arg_val(5) != 0;
    constexpr auto a_args = TensorAccessorArgs<6>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto alpha_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr auto const_args = TensorAccessorArgs<alpha_args.next_compile_time_args_offset()>();

    Noc noc;
    DataflowBuffer a_buf(cb_a);
    DataflowBuffer b_buf(cb_b);
    DataflowBuffer alpha_buf(cb_alpha);
    DataflowBuffer const_buf(cb_const);
    DataflowBuffer scratch(cb_scratch);
    const uint32_t tile_bytes = a_buf.get_entry_size();
    const auto a = TensorAccessor(a_args, a_addr);
    const auto b = TensorAccessor(b_args, b_addr);
    const auto alpha = TensorAccessor(alpha_args, alpha_addr);
    const auto constants = TensorAccessor(const_args, const_addr);

    const_buf.reserve_back(3);
    for (uint32_t t = 0; t < 3; ++t) {
        noc.async_read(constants, const_buf, tile_bytes, {.page_id = t}, {.offset_bytes = t * tile_bytes});
    }
    noc.async_read_barrier();
    const_buf.push_back(3);

    // A matrix's 16 tiles with one barrier (the buffers hold a whole matrix: B then arrives while the iterations run,
    // and A's reads overlap each other instead of one latency per tile).
    const auto stream = [&](DataflowBuffer& buf, const auto& src, uint32_t first_page) {
        buf.reserve_back(TILES);
        for (uint32_t t = 0; t < TILES; ++t) {
            noc.async_read(src, buf, tile_bytes, {.page_id = first_page + t}, {.offset_bytes = t * tile_bytes});
        }
        noc.async_read_barrier();
        buf.push_back(TILES);
    };

    // Matrix m's A (part 0) or B (part 1) from the statistics core's L1.
    const auto stream_l1 = [&](DataflowBuffer& buf, uint32_t m, uint32_t part) {
        const uint32_t entry = get_common_arg_val<uint32_t>(7 + m);
        const uint32_t base = a_addr + ((entry >> 16) * 2 + part) * TILES * tile_bytes;
        buf.reserve_back(TILES);
        noc_async_read(
            get_noc_addr(entry & 0xFF, (entry >> 8) & 0xFF, base), buf.get_write_ptr(), TILES * tile_bytes);
        noc_async_read_barrier();
        buf.push_back(TILES);
    };
    const bool from_l1 = L1_IN && in_main;

    for (uint32_t m = first; m < first + count; ++m) {
        if (from_l1) {
            stream_l1(a_buf, m, 0);
        } else {
            stream(a_buf, a, m * TILES);
        }
        if (has_alpha) {
            // Tile i of the alpha row holds alpha[32 i + c] in row 0, column c. The broadcast tile for rows 32 i ..
            // 32 i + 31 of the transition holds alpha[32 i + r] at every (r, c). Tiles are four 16x16 faces, row-major
            // within a face: (r, c) is at 256 * (2 (r >= 16) + (c >= 16)) + 16 (r % 16) + c % 16.
            scratch.reserve_back(1);
            auto* row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch.get_write_ptr());
            for (uint32_t i = 0; i < NT; ++i) {
                noc.async_read(alpha, scratch, tile_bytes, {.page_id = m * NT + i}, {.offset_bytes = 0});
                noc.async_read_barrier();
                alpha_buf.reserve_back(1);
                auto* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(alpha_buf.get_write_ptr());
                for (uint32_t r = 0; r < 32; ++r) {
                    uint32_t value = r < 16 ? row[r] : row[256 + r - 16];
                    if constexpr (HALF_ALPHA) {
                        const uint32_t exponent = (value >> 23) & 0xFF;
                        value = exponent > 1 ? value - (1u << 23) : (value & 0x80000000u);  // |alpha| < 2^-125: 0
                    }
                    const uint32_t base = 256 * (2 * (r >= 16)) + 16 * (r % 16);
                    for (uint32_t c = 0; c < 16; ++c) {
                        out[base + c] = value;
                        out[base + 256 + c] = value;
                    }
                }
                alpha_buf.push_back(1);
            }
        }
        if (from_l1) {
            stream_l1(b_buf, m, 1);
        } else {
            stream(b_buf, b, m * TILES);
        }
    }
}
