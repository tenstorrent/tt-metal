// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// moe_routed_combine, compute. Per token tile: num_choices choice tiles (reader_moe_routed_combine.cpp: row i of choice
// tile q is token i's q-th routed row, or zeros) and their weight tiles (column 0: the weight of that row). Per output
// column block the choice rows are tilized, then out = sum_q w_q * Y_q on the SFPU: fp32 fused multiply-adds in dest
// (the weights broadcast along the rows, exact fp32; the first choice overwrites what the tilize left in dest), packed
// to the output format.

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
#include "sfpi.h"
namespace ckernel::sfpu {

// dest tile acc = y * w
template <int ITERATIONS>
inline void calculate_moe_combine_mul(const uint acc, const uint y, const uint w) {
    constexpr uint dst_tile_size = 32;
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::dst_reg[acc * dst_tile_size] = sfpi::dst_reg[y * dst_tile_size] * sfpi::dst_reg[w * dst_tile_size];
        sfpi::dst_reg++;
    }
}

// dest tile acc += y * w (one rounding)
template <int ITERATIONS>
inline void calculate_moe_combine_fma(const uint acc, const uint y, const uint w) {
    constexpr uint dst_tile_size = 32;
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::dst_reg[acc * dst_tile_size] =
            sfpi::dst_reg[acc * dst_tile_size] + sfpi::dst_reg[y * dst_tile_size] * sfpi::dst_reg[w * dst_tile_size];
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
#endif

namespace {

constexpr uint32_t cb_rows = get_named_compile_time_arg_val("cb_rows");
constexpr uint32_t cb_weights = get_named_compile_time_arg_val("cb_weights");
constexpr uint32_t cb_meta = get_named_compile_time_arg_val("cb_meta");
constexpr uint32_t cb_y = get_named_compile_time_arg_val("cb_y");
constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
constexpr uint32_t DT = get_named_compile_time_arg_val("d_tiles");
constexpr uint32_t DB = get_named_compile_time_arg_val("block_tiles");  // output tiles per acquire: dest 0 .. DB - 1
constexpr uint32_t Q_MAX = get_named_compile_time_arg_val("max_choices");
constexpr uint32_t num_units = get_named_compile_time_arg_val("num_units");
constexpr uint32_t num_batches = get_named_compile_time_arg_val("num_batches");
constexpr uint32_t num_cores = get_named_compile_time_arg_val("num_cores");
constexpr uint32_t grid_y = get_named_compile_time_arg_val("grid_y");
constexpr uint32_t Y_PAGES = Q_MAX * DB;
constexpr uint32_t W_SLOT = DB, Y_SLOT = DB + 1;

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(cb_rows, cb_y);
    const uint32_t me = get_absolute_logical_x() * grid_y + get_absolute_logical_y();
    constexpr uint32_t UB = num_units / num_batches;  // token tiles per batch
    const uint32_t count = num_batches * (UB / num_cores + (me < UB % num_cores ? 1 : 0));

    CircularBuffer cbrows(cb_rows), cbw(cb_weights), cbmeta(cb_meta), cby(cb_y), cbo(cb_out);
    for (uint32_t u = 0; u < count; ++u) {
        cbmeta.wait_front(1);
        uint32_t choices = 0;
        UNPACK(({
            asm volatile("fence" ::: "memory");  // Blackhole: the meta page was written by the reader (another RISC)
            choices = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_local_cb_interface(cb_meta).fifo_rd_ptr << 4);
            ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, choices);
            ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, choices);
        }));
        MATH(choices = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);)
        PACK(choices = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);)
        cbmeta.pop_front(1);

        cbw.wait_front(Q_MAX);
        for (uint32_t b = 0; b < DT / DB; ++b) {
            reconfig_data_format_srca(cb_rows);
            pack_reconfig_data_format(cb_y);
            tilize_init(cb_rows, DB, cb_y);
            cby.reserve_back(Y_PAGES);
            for (uint32_t q = 0; q < choices; ++q) {
                cbrows.wait_front(DB);
                tilize_block(cb_rows, DB, cb_y, 0, q * DB);
                cbrows.pop_front(DB);
            }
            tilize_uninit(cb_rows, cb_y);
            cby.push_back(Y_PAGES);
            cby.wait_front(Y_PAGES);

            cbo.reserve_back(DB);
            tile_regs_acquire();
            for (uint32_t q = 0; q < choices; ++q) {
                reconfig_data_format_srca(cb_weights);
                unary_bcast_init<BroadcastType::COL>(cb_weights);
                unary_bcast<BroadcastType::COL>(cb_weights, q, W_SLOT);
                unary_bcast_uninit<BroadcastType::COL>(cb_weights);
                reconfig_data_format_srca(cb_y);
                copy_init(cb_y);
                for (uint32_t i = 0; i < DB; ++i) {
                    copy_tile(cb_y, q * DB + i, Y_SLOT);
                    MATH(SFPU_BINARY_INIT(unused));
                    if (q == 0) {
                        MATH(SFPU_BINARY_CALL(
                            DST_SYNC_MODE,
                            DST_ACCUM_MODE,
                            calculate_moe_combine_mul,
                            (8),
                            i,
                            Y_SLOT,
                            W_SLOT,
                            VectorMode::RC));
                    } else {
                        MATH(SFPU_BINARY_CALL(
                            DST_SYNC_MODE,
                            DST_ACCUM_MODE,
                            calculate_moe_combine_fma,
                            (8),
                            i,
                            Y_SLOT,
                            W_SLOT,
                            VectorMode::RC));
                    }
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_out);
            for (uint32_t i = 0; i < DB; ++i) {
                pack_tile(i, cb_out);
            }
            tile_regs_release();
            cbo.push_back(DB);
            cby.pop_front(Y_PAGES);
        }
        cbw.pop_front(Q_MAX);
    }
}
