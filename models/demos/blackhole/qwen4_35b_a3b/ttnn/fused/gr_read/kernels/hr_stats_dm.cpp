// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_read (single program), stats core (branch b, part h), the one data-movement kernel (NOC 0): reads its 8 residual
// tiles of branch b, sends its partial stats tile (sum of squares) to slot h of the branch reducer's landing CB.  The
// branch's reducer core (h = 0) also builds the AVG scaler (1/2048) and the eps tile, takes in the 8 partial stats
// tiles, and, once the compute kernel has the r tile (fp32 rsqrt of the mean square + eps), multicasts it (page = tile
// + flag tail, see hr_common.h) into slot b of the landing CB of the worker rectangle (one NoC rectangle: the 64
// workers and 6 stats cores that ignore it). Named compile-time args: cb_x, cb_scaler, cb_stat, cb_sp, cb_avg, cb_eps,
// cb_r, cb_r_land, sem_sp, part_tiles. Compile-time args: TensorAccessorArgs(residual).  Runtime args: 0 residual addr,
// 1 first page, 2 is_reducer, 3 reducer noc x, 4 reducer noc y, 5 h (slot), 6 b, 7-10 the worker rectangle (x0 y0 x1
// y1).

#include <cstdint>

#include "api/debug/kernel_profiler.hpp"
#include "api/compile_time_args.h"
#include "hr_common.h"
#ifdef HR_PACK_USERS
#include "../../ar_pack/kernels/ar_pack.h"
#endif
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
#include "ttnn/kernel/dataflow/generate_bcast_scalar.hpp"

void kernel_main() {
    const uint32_t residual_addr = get_arg_val<uint32_t>(0);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t is_reducer = get_arg_val<uint32_t>(2);
    const uint32_t rx = get_arg_val<uint32_t>(3);
    const uint32_t ry = get_arg_val<uint32_t>(4);
    const uint32_t h = get_arg_val<uint32_t>(5);
    const uint32_t b = get_arg_val<uint32_t>(6);
    constexpr uint32_t cb_x = get_named_compile_time_arg_val("cb_x");
    constexpr uint32_t cb_scaler = get_named_compile_time_arg_val("cb_scaler");
    constexpr uint32_t cb_stat = get_named_compile_time_arg_val("cb_stat");
    constexpr uint32_t cb_sp = get_named_compile_time_arg_val("cb_sp");
    constexpr uint32_t cb_avg = get_named_compile_time_arg_val("cb_avg");
    constexpr uint32_t cb_eps = get_named_compile_time_arg_val("cb_eps");
    constexpr uint32_t cb_r = get_named_compile_time_arg_val("cb_r");
    constexpr uint32_t cb_r_land = get_named_compile_time_arg_val("cb_r_land");
    constexpr uint32_t sem_sp = get_named_compile_time_arg_val("sem_sp");
    constexpr uint32_t part_tiles = get_named_compile_time_arg_val("part_tiles");
    constexpr auto residual_args = TensorAccessorArgs<0>();

    const auto residual = TensorAccessor(residual_args, residual_addr);
#ifdef HR_ABSORB
    // absorbed write: R' = R + bf16(reduced * coef_b) is computed here from the previous residual, the all-reduced
    // block output and the previous read's coefficient vector (runtime args 11, 12: their addresses); nothing is
    // exchanged with another core
    constexpr auto reduced_args = TensorAccessorArgs<residual_args.next_compile_time_args_offset()>();
    constexpr auto cprev_args = TensorAccessorArgs<reduced_args.next_compile_time_args_offset()>();
    const auto reduced = TensorAccessor(reduced_args, get_arg_val<uint32_t>(11));
    const auto cprev = TensorAccessor(cprev_args, get_arg_val<uint32_t>(12));
#endif
    const uint32_t tile_bytes = get_tile_size(cb_x);
    const Noc noc;
    DataflowBuffer x(cb_x);
    DataflowBuffer stat(cb_stat);
    DataflowBuffer sp(cb_sp);

#ifdef HR_FAULT_STATS_DELAY
    for (volatile uint32_t i = 0; i < HR_FAULT_STATS_DELAY; ++i) {
    }  // FAULT INJECTION (tests/perf/hcdense/sim_inplace_fault.py only): the stats cores read R late
#endif
#ifdef HR_ABSORB
    {
        DeviceZoneScopedN("sr_read");
        constexpr uint32_t hidden_tiles = 64;
        DataflowBuffer xr(get_named_compile_time_arg_val("cb_xr"));
        DataflowBuffer red(get_named_compile_time_arg_val("cb_red"));
        DataflowBuffer coef(get_named_compile_time_arg_val("cb_coef"));
        DataflowBuffer cv(get_named_compile_time_arg_val("cb_cv"));
        xr.reserve_back(part_tiles);
        red.reserve_back(part_tiles);
        coef.reserve_back(1);
        cv.reserve_back(1);
        noc.async_read(cprev, cv, 256, {.page_id = 0}, {.offset_bytes = 0});
        for (uint32_t j = 0; j < part_tiles; ++j) {
            noc.async_read(residual, xr, tile_bytes, {.page_id = first + j}, {.offset_bytes = j * tile_bytes});
#ifdef HR_PACK_USERS
            // packed all-reduce payload (ar_pack): 2 runs of B * 32 B per tile, the dead rows zeroed
            ar_pack::gather_tile<HR_PACK_USERS>(noc, reduced, red, j * tile_bytes, first % hidden_tiles + j);
#else
            noc.async_read(
                reduced, red, tile_bytes, {.page_id = first % hidden_tiles + j}, {.offset_bytes = j * tile_bytes});
#endif
        }
        dataflow_kernel_lib::prepare_reduce_scaler<cb_scaler, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>(
            1.0f);
        noc.async_read_barrier();
        // coefficient tile of branch b: column 0 = coef[b * 32 + row] (bf16 tile element (r, 0) is word (r >> 4) * 512
        // + (r & 15) * 16)
        const CoreLocalMem<volatile uint16_t> vec(cv.get_write_ptr());
        const CoreLocalMem<volatile uint16_t> tile(coef.get_write_ptr());
        for (uint32_t r = 0; r < 32; ++r) {
            tile[(r >> 4) * 512 + (r & 15) * 16] = vec[b * 32 + r];
        }
        xr.push_back(part_tiles);
        red.push_back(part_tiles);
        coef.push_back(1);
    }
#else
    x.reserve_back(part_tiles);
    {
        DeviceZoneScopedN("sr_read");
        for (uint32_t j = 0; j < part_tiles; ++j) {
            noc.async_read(residual, x, tile_bytes, {.page_id = first + j}, {.offset_bytes = j * tile_bytes});
        }
        dataflow_kernel_lib::prepare_reduce_scaler<cb_scaler, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>(
            1.0f);
        noc.async_read_barrier();
        x.push_back(part_tiles);
    }
#endif
    if (is_reducer) {
        sp.reserve_back(part_tiles);
        dataflow_kernel_lib::prepare_reduce_scaler<cb_avg, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>(
            1.0f / 2048.0f);
        generate_bcast_col_scalar(CircularBuffer(cb_eps), __builtin_bit_cast(uint32_t, 1e-6f));
    }
    {
        DeviceZoneScopedN("sw_wait");
        stat.wait_front(1);
    }
    {
        DeviceZoneScopedN("sw_send");
        Semaphore<> landed(sem_sp);
        hr_send(
            noc, stat.get_read_ptr(), get_tile_size(cb_stat), rx, ry, sp.get_write_ptr() + h * get_tile_size(cb_stat));
        landed.up(noc, rx, ry, 1);  // same source, destination and VC as the write: it lands after the tile
        noc.async_write_barrier();
        noc.async_atomic_barrier();
        stat.pop_front(1);
    }
    if (is_reducer) {
        {
            DeviceZoneScopedN("sr_waitsp");
            Semaphore<> landed(sem_sp);
            hr_wait(landed, part_tiles);
            sp.push_back(part_tiles);
        }
        DataflowBuffer r(cb_r);
        DataflowBuffer land(cb_r_land);
        constexpr uint32_t r_bytes = get_named_compile_time_arg_val("r_page");  // page = tile + HR_FLAG_TAIL
        {
            DeviceZoneScopedN("sw_waitr");
            r.wait_front(1);
        }
        DeviceZoneScopedN("sw_rmc");
        const uint32_t src = r.get_read_ptr();
        *hr_flag_word(src, r_bytes) = 1;
        hr_mcast(
            noc,
            src,
            land,
            r_bytes,
            b * r_bytes,
            get_arg_val<uint32_t>(7),
            get_arg_val<uint32_t>(8),
            get_arg_val<uint32_t>(9),
            get_arg_val<uint32_t>(10));
        noc.async_write_barrier();
        r.pop_front(1);
    }
}
