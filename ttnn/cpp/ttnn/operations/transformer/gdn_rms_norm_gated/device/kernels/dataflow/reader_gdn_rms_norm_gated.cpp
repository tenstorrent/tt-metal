// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Reader for gdn_rms_norm_gated. One work unit is one output tile: head j's V-column tile vt (u = j * Vt + vt).
//
// o [B, 1, H, V] keeps the heads in tile rows (user b's tile row b * Ht + j / 32, row j % 32), while z and the output
// [1, B, H * V] keep the users in tile rows. So the reader copies row j % 32 of user b's o tiles into row b of the
// cb_x tiles: then x, z and the output line up row by row (user) and column by column (channel). Rows of cb_x past
// B stay zero (zeroed once). Each unit reads the head's whole o (its 1 / rms needs every column), but only its own
// tile of z (bf16, as it is: compute unpacks it) and of the weight (fp32, already in every row, [1, 32, V]).
//
// Order per unit: z first (compute's sigmoid(z) needs only z and overlaps the rest), then the weight tile, then, at
// the first unit, the zeroing of cb_x and the ones, then o. No element loops over z or the weight: those (widening to
// fp32, spreading the weight over the rows) took ~108 of the reader's ~115 us per call on the Galaxy.
//
// Runtime args:
//   0  o_addr   1  z_addr   2  w_addr   3  start_unit   4  num_units
//
// Compile-time args: H, Ht, Vt, B, then TensorAccessorArgs for o, z, weight.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_x = tt::CBIndex::c_0;
constexpr uint32_t cb_z = tt::CBIndex::c_1;  // bf16
constexpr uint32_t cb_w = tt::CBIndex::c_2;
constexpr uint32_t cb_ones = tt::CBIndex::c_3;

// fp32 tile: four 16x16 faces of 1 KiB, a face row is 64 bytes.
constexpr uint32_t FACE_BYTES = 1024;
constexpr uint32_t FACE_ROW_BYTES = 64;
constexpr uint32_t FP32_ONE = 0x3f800000;

// Byte offset of row r (0..31) inside the left face pair of an fp32 tile; the right half is FACE_BYTES later.
inline uint32_t row_offset(uint32_t r) { return (r / 16) * 2 * FACE_BYTES + (r % 16) * FACE_ROW_BYTES; }

void kernel_main() {
    // arg 0 is H: the units come in through start_unit / num_units
    constexpr uint32_t Ht = get_compile_time_arg_val(1);
    constexpr uint32_t Vt = get_compile_time_arg_val(2);
    constexpr uint32_t B = get_compile_time_arg_val(3);

    const uint32_t o_addr = get_arg_val<uint32_t>(0);
    const uint32_t z_addr = get_arg_val<uint32_t>(1);
    const uint32_t w_addr = get_arg_val<uint32_t>(2);
    const uint32_t start_unit = get_arg_val<uint32_t>(3);
    const uint32_t num_units = get_arg_val<uint32_t>(4);

    constexpr uint32_t x_tile_bytes = get_tile_size(cb_x);  // fp32: x, the weight, ones
    constexpr uint32_t z_tile_bytes = get_tile_size(cb_z);  // bf16

    constexpr auto o_args = TensorAccessorArgs<4>();
    constexpr auto z_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<z_args.next_compile_time_args_offset()>();
    const auto o = TensorAccessor(o_args, o_addr, x_tile_bytes);
    const auto z = TensorAccessor(z_args, z_addr, z_tile_bytes);
    const auto w = TensorAccessor(w_args, w_addr, x_tile_bytes);

    Noc noc;
    CircularBuffer x_cb(cb_x), z_cb(cb_z), w_cb(cb_w), ones_cb(cb_ones);
    constexpr uint32_t num_buffers = 2;

    for (uint32_t u = start_unit; u < start_unit + num_units; u++) {
        const uint32_t j = u / Vt;
        const uint32_t vt = u % Vt;

        // z first: compute starts with sigmoid(z), which needs nothing else, while the rest is read.
        z_cb.reserve_back(1);
        noc.async_read(z, z_cb, z_tile_bytes, {.page_id = u}, {.offset_bytes = 0});
        noc.async_read_barrier();
        z_cb.push_back(1);

        w_cb.reserve_back(1);
        noc.async_read(w, w_cb, x_tile_bytes, {.page_id = vt}, {.offset_bytes = 0});

        if (u == start_unit) {
            // Zero every page of cb_x once; later writes only touch rows 0 .. B-1.
            x_cb.reserve_back(num_buffers * Vt);
            noc.async_write_zeros(x_cb, num_buffers * Vt * x_tile_bytes);
            noc.write_zeros_l1_barrier();

            // A tile of fp32 ones: it stays for every unit.
            ones_cb.reserve_back(1);
            auto* ones = reinterpret_cast<uint32_t*>(ones_cb.get_write_ptr());  // not volatile: may unroll
            for (uint32_t i = 0; i < x_tile_bytes / sizeof(uint32_t); i++) {
                ones[i] = FP32_ONE;
            }
            ones_cb.push_back(1);
        }

        // The head's whole o: row j % 32 of each user's tiles into row b.
        const uint32_t src_row = row_offset(j % 32);
        x_cb.reserve_back(Vt);
        for (uint32_t b = 0; b < B; b++) {
            const uint32_t dst_row = row_offset(b);
            for (uint32_t t = 0; t < Vt; t++) {
                const uint32_t page = (b * Ht + j / 32) * Vt + t;
                for (uint32_t half = 0; half < 2; half++) {
                    noc.async_read(
                        o,
                        x_cb,
                        FACE_ROW_BYTES,
                        {.page_id = page, .offset_bytes = src_row + half * FACE_BYTES},
                        {.offset_bytes = t * x_tile_bytes + dst_row + half * FACE_BYTES});
                }
            }
        }
        noc.async_read_barrier();
        w_cb.push_back(1);
        x_cb.push_back(Vt);
    }
}
