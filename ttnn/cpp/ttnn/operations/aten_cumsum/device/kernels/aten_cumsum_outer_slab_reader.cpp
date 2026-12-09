// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_cumsum reader (NCRISC / NoC0) of regime `stream_outer_slab` (dim_kind outer, positions < 2 x grid cores; perf
// round 1, perf_experiments/outer_multistep): lands the SLAB-SLICED blocks of the outer scan.
// A slab = R rows of the 64-row tile image (R = 64: the page; 16: a face; 8 / 4: part of a face), slab_bytes = page / S
// contiguous bytes, S = 64 / R slabs per page. Unit u = (position p = u / S, slab s = u % S); step k of position p is
// page (p / inner) * D * inner + p % inner + k * inner. Slab s of step k (at byte s * slab_bytes of the page) lands at
// byte k * slab_bytes of the unit's run of CB tiles (S steps per tile).
//   CARRY-FREE: a block = one compute window = UPW units x T tiles (unit i's slab at tile i * T).
//   CARRY MODE: a block = WSTEPS steps of one unit (the window of steps [k0, k0 + WSTEPS)).
// One reserve, a batch of slab reads, ONE barrier, one push of the NOMINAL BLOCK_TILES per block.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "aten_cumsum_args.hpp"

void kernel_main() {
    using namespace aten_cumsum;
    constexpr uint32_t cb_in = get_compile_time_arg_val(slab_dm_ct::CB);
    constexpr uint32_t page_size = get_compile_time_arg_val(slab_dm_ct::PAGE_SIZE);
    constexpr uint32_t inner = get_compile_time_arg_val(slab_dm_ct::INNER);
    constexpr uint32_t D = get_compile_time_arg_val(slab_dm_ct::D);
    constexpr uint32_t T = get_compile_time_arg_val(slab_dm_ct::T);
    constexpr uint32_t UPW = get_compile_time_arg_val(slab_dm_ct::UPW);
    constexpr bool CARRY = get_compile_time_arg_val(slab_dm_ct::CARRY) != 0;
    constexpr uint32_t WSTEPS = get_compile_time_arg_val(slab_dm_ct::WSTEPS);
    constexpr uint32_t BLOCK_TILES = get_compile_time_arg_val(slab_dm_ct::BLOCK_TILES);
    constexpr uint32_t R = get_compile_time_arg_val(slab_dm_ct::R);  // slab rows of the 64-row tile image
    constexpr auto x_args = TensorAccessorArgs<slab_dm_ct::COUNT>();
    constexpr uint32_t S = 64 / R;  // slabs per tile
    constexpr uint32_t slab_bytes = page_size / S;

    const uint32_t x_addr = get_common_arg_val<uint32_t>(slab_dm_common::ADDR);
    const uint32_t start_unit = get_arg_val<uint32_t>(slab_dm_rt::START_UNIT);
    const uint32_t n_units = get_arg_val<uint32_t>(slab_dm_rt::N_UNITS);
    // Unit order: 0 = position-major (u = p * S + s); P > 0 = slab-major over P positions (u = s * P + p), so a core's
    // consecutive units are the same slab of consecutive positions (spread over DRAM banks).
    const uint32_t P = get_common_arg_val<uint32_t>(slab_dm_common::ORDER);
    const auto acc = TensorAccessor(x_args, x_addr, page_size);

    // Slab s of steps [k0, k0 + n) of position p into l1 (step k0 at its start).
    auto read_steps = [&](uint32_t u, uint32_t k0, uint32_t n, uint32_t l1) {
        const uint32_t p = P ? u % P : u / S;
        const uint32_t s = P ? u / P : u % S;
        uint32_t page = (p / inner) * (D * inner) + (p % inner) + k0 * inner;
        for (uint32_t k = 0; k < n; ++k) {
            noc_async_read(acc.get_noc_addr(page, s * slab_bytes), l1 + k * slab_bytes, slab_bytes);
            page += inner;
        }
    };

    MaybeDeviceZoneScope("rd_read");
    if constexpr (!CARRY) {
        for (uint32_t w0 = 0; w0 < n_units; w0 += UPW) {
            const uint32_t nu = (n_units - w0) < UPW ? (n_units - w0) : UPW;
            {
                MaybeDeviceZoneScope("rd_reserve");
                cb_reserve_back(cb_in, BLOCK_TILES);
            }
            const uint32_t base = get_write_ptr(cb_in);
            {
                MaybeDeviceZoneScope("rd_issue");
                for (uint32_t i = 0; i < nu; ++i) {
                    read_steps(start_unit + w0 + i, 0, D, base + i * T * page_size);
                }
            }
            {
                MaybeDeviceZoneScope("rd_barrier");
                noc_async_read_barrier();
            }
            cb_push_back(cb_in, BLOCK_TILES);
        }
    } else {
        for (uint32_t i = 0; i < n_units; ++i) {
            for (uint32_t k0 = 0; k0 < D; k0 += WSTEPS) {
                const uint32_t n = (D - k0) < WSTEPS ? (D - k0) : WSTEPS;
                {
                    MaybeDeviceZoneScope("rd_reserve");
                    cb_reserve_back(cb_in, BLOCK_TILES);
                }
                {
                    MaybeDeviceZoneScope("rd_issue");
                    read_steps(start_unit + i, k0, n, get_write_ptr(cb_in));
                }
                {
                    MaybeDeviceZoneScope("rd_barrier");
                    noc_async_read_barrier();
                }
                cb_push_back(cb_in, BLOCK_TILES);
            }
        }
    }
}
