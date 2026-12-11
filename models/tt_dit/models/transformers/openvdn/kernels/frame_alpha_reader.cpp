// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Reader for frame_alpha_compute.cpp (see there for the two roles).
//
// Sender g: the per-frame means' row tiles 0, 1 (fp32, `[1, 1, Fm, hidden]`, Fm <= 64) and alpha_down's rows (bf16
// `[hidden, 128]`) for its k tiles k0 .. k0 + kg, as `[r][k]` and `[k][c]`.
// Column core j: alpha_up's column tile jg (bf16 `[128, C]`, 4 row tiles), dt_bias and the scale tile jg (fp32
// `[1, 1, 1, C]`, row 0 copied to all rows), zeros when the column is a padded head's (pad); then it hands the
// compute the senders' partial sums (semaphore 0 counts them) and the column cores' sums (semaphore 1).
//
// Compile-time args: the tensor accessor args of mean, down, up, bias, scale.
// Common runtime args: their addresses.
// Runtime args: role (0 sender, 1 column core), then sender: k0, kg, k tiles of hidden, mean row tiles, mean rows; column core: jg, pad,
// column tiles of C, senders.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t cb_mean = 0;
constexpr uint32_t cb_down = 1;
constexpr uint32_t cb_zero = 3;
constexpr uint32_t cb_up = 4;
constexpr uint32_t cb_bias = 5;
constexpr uint32_t cb_scale = 6;
constexpr uint32_t cb_in_a = 24;
constexpr uint32_t cb_in_b = 25;
constexpr uint32_t COLUMNS = 8;  // column cores, and delta1's tiles (2 x 4)

void fill_zero(uint32_t addr, uint32_t bytes) {
    auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    for (uint32_t i = 0; i < bytes / 4; ++i) {
        p[i] = 0;
    }
}

// Row 0 of an fp32 tile at `addr` copied to its other 31 rows (faces 0, 1 hold row 0; rows 16-31 in faces 2, 3).
void broadcast_row0(uint32_t addr) {
    auto* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    for (uint32_t r = 0; r < 32; ++r) {
        const uint32_t base = 256 * (2 * (r >= 16)) + 16 * (r % 16);
        if (r == 0) {
            continue;
        }
        for (uint32_t c = 0; c < 16; ++c) {
            t[base + c] = t[c];
            t[base + 256 + c] = t[256 + c];
        }
    }
}
}  // namespace

void kernel_main() {
    const uint32_t mean_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t down_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t up_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t bias_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t scale_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t role = get_arg_val<uint32_t>(0);

    constexpr auto mean_args = TensorAccessorArgs<0>();
    constexpr auto down_args = TensorAccessorArgs<mean_args.next_compile_time_args_offset()>();
    constexpr auto up_args = TensorAccessorArgs<down_args.next_compile_time_args_offset()>();
    constexpr auto bias_args = TensorAccessorArgs<up_args.next_compile_time_args_offset()>();
    constexpr auto scale_args = TensorAccessorArgs<bias_args.next_compile_time_args_offset()>();

    Noc noc;
    DataflowBuffer zero(cb_zero);
    zero.reserve_back(1);
    fill_zero(zero.get_write_ptr(), zero.get_entry_size());
    zero.push_back(1);

    if (role == 0) {
        const uint32_t k0 = get_arg_val<uint32_t>(1);
        const uint32_t kg = get_arg_val<uint32_t>(2);
        const uint32_t kt = get_arg_val<uint32_t>(3);
        DataflowBuffer mean_buf(cb_mean);
        DataflowBuffer down_buf(cb_down);
        const auto mean = TensorAccessor(mean_args, mean_addr);
        const auto down = TensorAccessor(down_args, down_addr);
        const uint32_t f32_bytes = mean_buf.get_entry_size();
        const uint32_t bf16_bytes = down_buf.get_entry_size();
        mean_buf.reserve_back(2 * kg);
        down_buf.reserve_back(4 * kg);
        const uint32_t mean_row_tiles = get_arg_val<uint32_t>(4);  // 1 or 2; a missing second row tile reads as zero
        for (uint32_t k = 0; k < kg; ++k) {
            for (uint32_t r = 0; r < 2; ++r) {
                const uint32_t at = (r * kg + k) * f32_bytes;
                if (r < mean_row_tiles) {
                    noc.async_read(mean, mean_buf, f32_bytes, {.page_id = r * kt + k0 + k}, {.offset_bytes = at});
                } else {
                    fill_zero(mean_buf.get_write_ptr() + at, f32_bytes);
                }
            }
            for (uint32_t c = 0; c < 4; ++c) {
                noc.async_read(
                    down, down_buf, bf16_bytes, {.page_id = (k0 + k) * 4 + c}, {.offset_bytes = (k * 4 + c) * bf16_bytes});
            }
        }
        noc.async_read_barrier();
        // Rows past the last mean row are the tiles' padding (not defined): zeroed, so they stay finite.
        const uint32_t mean_rows = get_arg_val<uint32_t>(5);
        for (uint32_t r = 0; r < 2; ++r) {
            for (uint32_t k = 0; k < kg; ++k) {
                auto* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mean_buf.get_write_ptr() + (r * kg + k) * f32_bytes);
                for (uint32_t row = 0; row < 32; ++row) {
                    if (r * 32 + row < mean_rows) {
                        continue;
                    }
                    const uint32_t base = 256 * (2 * (row >= 16)) + 16 * (row % 16);
                    for (uint32_t c = 0; c < 16; ++c) {
                        t[base + c] = 0;
                        t[base + 256 + c] = 0;
                    }
                }
            }
        }
        mean_buf.push_back(2 * kg);
        down_buf.push_back(4 * kg);
        return;
    }

    const uint32_t jg = get_arg_val<uint32_t>(1);
    const bool pad = get_arg_val<uint32_t>(2) != 0;
    const uint32_t ct = get_arg_val<uint32_t>(3);
    const uint32_t senders = get_arg_val<uint32_t>(4);
    DataflowBuffer up_buf(cb_up);
    DataflowBuffer bias_buf(cb_bias);
    DataflowBuffer scale_buf(cb_scale);
    DataflowBuffer in_a(cb_in_a);
    DataflowBuffer in_b(cb_in_b);
    in_a.reserve_back(senders);  // written by the senders
    in_b.reserve_back(COLUMNS);  // written by the column cores
    const uint32_t bf16_bytes = up_buf.get_entry_size();
    const uint32_t f32_bytes = bias_buf.get_entry_size();
    up_buf.reserve_back(4);
    bias_buf.reserve_back(1);
    scale_buf.reserve_back(1);
    if (pad) {
        fill_zero(up_buf.get_write_ptr(), 4 * bf16_bytes);
        fill_zero(bias_buf.get_write_ptr(), f32_bytes);
        fill_zero(scale_buf.get_write_ptr(), f32_bytes);
    } else {
        const auto up = TensorAccessor(up_args, up_addr);
        const auto bias = TensorAccessor(bias_args, bias_addr);
        const auto scale = TensorAccessor(scale_args, scale_addr);
        for (uint32_t k = 0; k < 4; ++k) {
            noc.async_read(up, up_buf, bf16_bytes, {.page_id = k * ct + jg}, {.offset_bytes = k * bf16_bytes});
        }
        noc.async_read(bias, bias_buf, f32_bytes, {.page_id = jg}, {.offset_bytes = 0});
        noc.async_read(scale, scale_buf, f32_bytes, {.page_id = jg}, {.offset_bytes = 0});
        noc.async_read_barrier();
        broadcast_row0(bias_buf.get_write_ptr());
        broadcast_row0(scale_buf.get_write_ptr());
    }
    up_buf.push_back(4);
    bias_buf.push_back(1);
    scale_buf.push_back(1);

    auto* sem_a = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    noc_semaphore_wait(sem_a, senders);
    noc_semaphore_set(sem_a, 0);
    in_a.push_back(senders);
    auto* sem_b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    noc_semaphore_wait(sem_b, COLUMNS);
    noc_semaphore_set(sem_b, 0);
    in_b.push_back(COLUMNS);
}
