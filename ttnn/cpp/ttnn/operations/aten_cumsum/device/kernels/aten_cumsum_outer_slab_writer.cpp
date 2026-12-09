// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_cumsum writer (BRISC / NoC1) of regime `stream_outer_slab` (perf round 1): mirror of
// aten_cumsum_outer_slab_reader.cpp. Each unit's slab of each step goes back to
// its place (slab s of the step's output page). One wait, a batch of slab writes, ONE flush, one pop of the NOMINAL
// BLOCK_TILES per block; one write barrier at the end.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "aten_cumsum_args.hpp"

void kernel_main() {
    using namespace aten_cumsum;
    constexpr uint32_t cb_out = get_compile_time_arg_val(slab_dm_ct::CB);
    constexpr uint32_t page_size = get_compile_time_arg_val(slab_dm_ct::PAGE_SIZE);
    constexpr uint32_t inner = get_compile_time_arg_val(slab_dm_ct::INNER);
    constexpr uint32_t D = get_compile_time_arg_val(slab_dm_ct::D);
    constexpr uint32_t T = get_compile_time_arg_val(slab_dm_ct::T);
    constexpr uint32_t UPW = get_compile_time_arg_val(slab_dm_ct::UPW);
    constexpr bool CARRY = get_compile_time_arg_val(slab_dm_ct::CARRY) != 0;
    constexpr uint32_t WSTEPS = get_compile_time_arg_val(slab_dm_ct::WSTEPS);
    constexpr uint32_t BLOCK_TILES = get_compile_time_arg_val(slab_dm_ct::BLOCK_TILES);
    constexpr uint32_t R = get_compile_time_arg_val(slab_dm_ct::R);  // slab rows of the 64-row tile image
    constexpr auto out_args = TensorAccessorArgs<slab_dm_ct::COUNT>();
    constexpr uint32_t S = 64 / R;  // slabs per tile
    constexpr uint32_t slab_bytes = page_size / S;

    const uint32_t out_addr = get_common_arg_val<uint32_t>(slab_dm_common::ADDR);
    const uint32_t start_unit = get_arg_val<uint32_t>(slab_dm_rt::START_UNIT);
    const uint32_t n_units = get_arg_val<uint32_t>(slab_dm_rt::N_UNITS);
    // Unit order: 0 = position-major (u = p * S + s); P > 0 = slab-major over P positions (u = s * P + p), so a core's
    // consecutive units are the same slab of consecutive positions (spread over DRAM banks).
    const uint32_t P = get_common_arg_val<uint32_t>(slab_dm_common::ORDER);
    const auto acc = TensorAccessor(out_args, out_addr, page_size);

    auto write_steps = [&](uint32_t u, uint32_t k0, uint32_t n, uint32_t l1) {
        const uint32_t p = P ? u % P : u / S;
        const uint32_t s = P ? u / P : u % S;
        uint32_t page = (p / inner) * (D * inner) + (p % inner) + k0 * inner;
        for (uint32_t k = 0; k < n; ++k) {
            noc_async_write(l1 + k * slab_bytes, acc.get_noc_addr(page, s * slab_bytes), slab_bytes);
            page += inner;
        }
    };

    {
        MaybeDeviceZoneScope("wr_write");
        if constexpr (!CARRY) {
            for (uint32_t w0 = 0; w0 < n_units; w0 += UPW) {
                const uint32_t nu = (n_units - w0) < UPW ? (n_units - w0) : UPW;
                {
                    MaybeDeviceZoneScope("wr_wait");
                    cb_wait_front(cb_out, BLOCK_TILES);
                }
                {
                    MaybeDeviceZoneScope("wr_issue");
                    const uint32_t base = get_read_ptr(cb_out);
                    for (uint32_t i = 0; i < nu; ++i) {
                        write_steps(start_unit + w0 + i, 0, D, base + i * T * page_size);
                    }
                    noc_async_writes_flushed();
                }
                cb_pop_front(cb_out, BLOCK_TILES);
            }
        } else {
            for (uint32_t i = 0; i < n_units; ++i) {
                for (uint32_t k0 = 0; k0 < D; k0 += WSTEPS) {
                    const uint32_t n = (D - k0) < WSTEPS ? (D - k0) : WSTEPS;
                    {
                        MaybeDeviceZoneScope("wr_wait");
                        cb_wait_front(cb_out, BLOCK_TILES);
                    }
                    {
                        MaybeDeviceZoneScope("wr_issue");
                        write_steps(start_unit + i, k0, n, get_read_ptr(cb_out));
                        noc_async_writes_flushed();
                    }
                    cb_pop_front(cb_out, BLOCK_TILES);
                }
            }
        }
    }
    MaybeDeviceZoneScope("wr_barrier");
    noc_async_write_barrier();
}
