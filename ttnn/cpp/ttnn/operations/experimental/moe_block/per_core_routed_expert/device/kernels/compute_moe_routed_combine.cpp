// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// moe_routed_combine, compute, on the matrix unit. Per token tile (reader_moe_routed_combine.cpp): the tile's routed
// rows packed densely into K tiles of 32 rows (zero rows after the last), and per pair tile q the weight matrix
// W_q [32 tokens, 32] (each routed row's fp32 weight at (its token, its row); 19 bits in the source register).
// Per output column block the rows are tilized (per expert output s, the kq pair tiles: K tile s kq + q), then
// out = sum over the K tiles of W_q @ Y, HiFi4, fp32 dest; packed to the output format.

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/tilize.h"
#include "api/dataflow/circular_buffer.h"
#include "api/debug/kernel_profiler.hpp"
#include "combine_order.hpp"

namespace {

constexpr uint32_t cb_rows = get_named_compile_time_arg_val("cb_rows");
constexpr uint32_t cb_weights = get_named_compile_time_arg_val("cb_weights");
constexpr uint32_t cb_meta = get_named_compile_time_arg_val("cb_meta");
constexpr uint32_t cb_y = get_named_compile_time_arg_val("cb_y");
constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
constexpr uint32_t DT = get_named_compile_time_arg_val("d_tiles");
constexpr uint32_t DB = get_named_compile_time_arg_val("block_tiles");     // output tiles per acquire: dest 0 .. DB - 1
constexpr uint32_t Q_MAX = get_named_compile_time_arg_val("max_choices");  // K tiles at most (top_k x slices)
constexpr uint32_t K = get_named_compile_time_arg_val("top_k");
constexpr uint32_t S = get_named_compile_time_arg_val("num_slices");
constexpr uint32_t num_units = get_named_compile_time_arg_val("num_units");
constexpr uint32_t num_batches = get_named_compile_time_arg_val("num_batches");
constexpr uint32_t num_cores = get_named_compile_time_arg_val("num_cores");
constexpr uint32_t grid_y = get_named_compile_time_arg_val("grid_y");
constexpr uint32_t Y_PAGES = Q_MAX * DB;
constexpr bool STEP_ORDER = get_named_compile_time_arg_val("step_order") != 0;
constexpr uint32_t RING = get_named_compile_time_arg_val("ring_size");
constexpr bool SKIP = get_named_compile_time_arg_val("skip_combine") != 0;  // diagnostic: no rows
constexpr uint32_t WHOLE = get_named_compile_time_arg_val("whole_batches");
constexpr uint32_t W_PAGES = K;  // per pair tile its W

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_weights, cb_y, cb_out);  // matmul: in0 (W) -> srcB, in1 -> srcA
    const uint32_t me =
        get_absolute_logical_x() * grid_y + get_absolute_logical_y() - get_named_compile_time_arg_val("grid_y0");
    constexpr uint32_t UB = num_units / num_batches;  // token tiles per batch
    // step_order: the token tiles in the groups of combine_order.hpp (the same number, in another order)
    using Order = moe_combine_order::StepOrder<RING, num_batches, UB, num_cores, WHOLE>;
    const uint32_t count = SKIP        ? 0
                           : STEP_ORDER ? Order::total(me)
                                        : num_batches * (UB / num_cores + (me < UB % num_cores ? 1 : 0));

    CircularBuffer cbrows(cb_rows), cbw(cb_weights), cbmeta(cb_meta), cby(cb_y), cbo(cb_out);
    for (uint32_t u = 0; u < count; ++u) {
        DeviceZoneScopedN("CC-TILE");
        {
            DeviceZoneScopedN("CC-META");
            cbmeta.wait_front(1);
        }
        uint32_t kq = 0;
        UNPACK(({
            asm volatile("fence" ::: "memory");  // Blackhole: the meta page was written by the reader (another RISC)
            kq = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_local_cb_interface(cb_meta).fifo_rd_ptr << 4);
            ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, kq);
            ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, kq);
        }));
        MATH(kq = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);)
        PACK(kq = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);)
        cbmeta.pop_front(1);
        const uint32_t kt = S * kq;

        cbw.wait_front(W_PAGES);
        for (uint32_t b = 0; b < DT / DB; ++b) {
            {
                DeviceZoneScopedN("CC-TILIZE");
                reconfig_data_format_srca(cb_rows);
                pack_reconfig_data_format(cb_y);
                tilize_init(cb_rows, DB, cb_y);
                cby.reserve_back(Y_PAGES);  // constant blocks: the ring never splits one
                for (uint32_t k = 0; k < kt; ++k) {
                    {
                        DeviceZoneScopedN("CC-ROWWAIT");
                        cbrows.wait_front(DB);
                    }
                    tilize_block(cb_rows, DB, cb_y, 0, k * DB);
                    cbrows.pop_front(DB);
                }
                tilize_uninit(cb_rows, cb_y);
                cby.push_back(Y_PAGES);
                cby.wait_front(Y_PAGES);
            }
            DeviceZoneScopedN("CC-MM");

            reconfig_data_format(cb_y, cb_weights);
            pack_reconfig_data_format(cb_out);
            matmul_init(cb_weights, cb_y);
            cbo.reserve_back(DB);
            tile_regs_acquire();
            for (uint32_t k = 0; k < kt; ++k) {
                const uint32_t q = k % kq;
                for (uint32_t i = 0; i < DB; ++i) {
                    matmul_tiles(cb_weights, cb_y, q, k * DB + i, i);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < DB; ++i) {
                pack_tile(i, cb_out);
            }
            tile_regs_release();
            cbo.push_back(DB);
            cby.pop_front(Y_PAGES);
        }
        cbw.pop_front(W_PAGES);
    }
}
