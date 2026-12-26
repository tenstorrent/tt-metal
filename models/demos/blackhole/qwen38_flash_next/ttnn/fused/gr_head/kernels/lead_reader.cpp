// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// A lead's reader in the GR head (lead c holds residual branch c and partial column tiles 3c .. 3c + 2):
//   1. the constant tiles (stats scaler 1.0, the AVG scaler 1/2560, eps as a column scalar, an fp32 zero tile), then
//      `ready` on the exchange core (this program has started here, so its multicast may land);
//   2. branch c's residual tiles and gamma/4 rows from DRAM;
//   3. once the exchange core set `gathered`: row 0 of each gathered piece back into tiles (row_pieces.h): the 4 x 4
//      branch stats tiles (bf16, branch-major, rank-minor) and, for the core's three column tiles, the 4 x 4 per-branch
//      partial tiles of every rank (fp32, column-major, then branch, then rank).
// Gathered layout: device-major slots of slot_bytes; in a slot, the stats piece of branch b at b * piece_bytes, the
// partial piece of (column w, branch b) at partials_offset + (w * branches + b) * piece_bytes.
// Compile-time args: 0 residual cb, 1 gamma cb, 2 stats cb, 3 partials cb, 4 stats scaler cb, 5 avg scaler cb, 6 eps
//   cb, 7 zero cb, 8 gathered cb, 9 ready sem, 10 gathered sem, 11 width tiles, 12 devices, 13 branches, 14 columns per
//   lead, 15 slot bytes, 16 piece bytes, 17 partials offset, 18.. two TensorAccessorArgs (residual, gamma).
// Runtime args: 0 residual addr, 1 gamma addr, 2 first tile (c x width tiles), 3-4 exchange core NoC (x, y), 5 lead
//   index c, 6 avg scaler bits, 7 eps bits, 8 (gathered_at_arg) the gathered slots' L1 address.
// Named: gathered_value (the gathered semaphore's value once the slots landed: 1 standalone, 2 inside gdn_core, where
//   it is the GR flag the exchange core casts), gathered_at_arg (0: the gathered CB; 1: runtime arg 8, the GR cast
//   region inside gdn_core).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
#include "ttnn/kernel/dataflow/generate_bcast_scalar.hpp"
#include "row_pieces.h"

constexpr uint32_t c_res = get_compile_time_arg_val(0);
constexpr uint32_t c_gamma = get_compile_time_arg_val(1);
constexpr uint32_t c_stats = get_compile_time_arg_val(2);
constexpr uint32_t c_partials = get_compile_time_arg_val(3);
constexpr uint32_t c_sscaler = get_compile_time_arg_val(4);
constexpr uint32_t c_avg = get_compile_time_arg_val(5);
constexpr uint32_t c_eps = get_compile_time_arg_val(6);
constexpr uint32_t c_zero = get_compile_time_arg_val(7);
constexpr uint32_t c_gathered = get_compile_time_arg_val(8);
constexpr uint32_t ready_sem = get_compile_time_arg_val(9);
constexpr uint32_t gathered_sem = get_compile_time_arg_val(10);
constexpr uint32_t width_tiles = get_compile_time_arg_val(11);
constexpr uint32_t devices = get_compile_time_arg_val(12);
constexpr uint32_t branches = get_compile_time_arg_val(13);
constexpr uint32_t columns = get_compile_time_arg_val(14);
constexpr uint32_t slot_bytes = get_compile_time_arg_val(15);
constexpr uint32_t piece_bytes = get_compile_time_arg_val(16);
constexpr uint32_t partials_offset = get_compile_time_arg_val(17);
constexpr uint32_t batch = 4;

template <typename Args>
FORCE_INLINE void read_tiles(const Args& args, uint32_t addr, uint32_t cb, uint32_t first) {
    const auto accessor = TensorAccessor(args, addr);
    const uint32_t tile_bytes = get_tile_size(cb);
    for (uint32_t t = 0; t < width_tiles; t += batch) {
        cb_reserve_back(cb, batch);
        const uint32_t wp = get_write_ptr(cb);
        for (uint32_t i = 0; i < batch; ++i) {
            noc_async_read(accessor.get_noc_addr(first + t + i), wp + i * tile_bytes, tile_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb, batch);
    }
}

void kernel_main() {
    static_assert(width_tiles % batch == 0, "the residual row streams in batches of four tiles");
    const uint32_t lead = get_arg_val<uint32_t>(5);
    dataflow_kernel_lib::prepare_reduce_scaler<c_sscaler, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>(1.0f);
    dataflow_kernel_lib::prepare_reduce_scaler<c_avg, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>(
        __builtin_bit_cast(float, get_arg_val<uint32_t>(6)));
    generate_bcast_col_scalar(CircularBuffer(c_eps), get_arg_val<uint32_t>(7));
    dataflow_kernel_lib::prepare_zero_tile<c_zero>();
    noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(3), get_arg_val<uint32_t>(4), get_semaphore(ready_sem)), 1);

    constexpr auto res_args = TensorAccessorArgs<18>();
    constexpr auto gamma_args = TensorAccessorArgs<res_args.next_compile_time_args_offset()>();
    const uint32_t first = get_arg_val<uint32_t>(2);
    read_tiles(res_args, get_arg_val<uint32_t>(0), c_res, first);
    read_tiles(gamma_args, get_arg_val<uint32_t>(1), c_gamma, first);
    noc_async_atomic_barrier();

    noc_semaphore_wait_min(
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(gathered_sem)),
        get_named_compile_time_arg_val("gathered_value"));
    const uint32_t gathered =
        get_named_compile_time_arg_val("gathered_at_arg") ? get_arg_val<uint32_t>(8) : get_read_ptr(c_gathered);
    constexpr uint32_t stats_tiles = branches * devices;
    cb_reserve_back(c_stats, stats_tiles);
    {
        const uint32_t base = get_write_ptr(c_stats);
        const uint32_t tile_bytes = get_tile_size(c_stats);
        for (uint32_t b = 0; b < branches; ++b) {
            for (uint32_t r = 0; r < devices; ++r) {
                place_row_piece<32, 512>(
                    gathered + r * slot_bytes + b * piece_bytes, base + (b * devices + r) * tile_bytes);
            }
        }
    }
    constexpr uint32_t partial_tiles = columns * branches * devices;
    cb_reserve_back(c_partials, partial_tiles);
    {
        const uint32_t base = get_write_ptr(c_partials);
        const uint32_t tile_bytes = get_tile_size(c_partials);
        for (uint32_t t = 0; t < columns; ++t) {
            const uint32_t w = lead * columns + t;
            for (uint32_t b = 0; b < branches; ++b) {
                for (uint32_t r = 0; r < devices; ++r) {
                    place_row_piece<64, 1024>(
                        gathered + r * slot_bytes + partials_offset + (w * branches + b) * piece_bytes,
                        base + ((t * branches + b) * devices + r) * tile_bytes);
                }
            }
        }
    }
    noc_async_write_barrier();
    cb_push_back(c_stats, stats_tiles);
    cb_push_back(c_partials, partial_tiles);
}
