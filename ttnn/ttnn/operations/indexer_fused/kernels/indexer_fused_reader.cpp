// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// A-cell reader (NCRISC / NoC0).
//   positions: kv read on device every call -> the k rotation o_t, handed to compute through cb_meta
//   pass 1: this cell's hidden band (R rows x Kt_a, K-blocks of kb_a) from DRAM, wk K-blocks by multicast
//   pass 2: the resident band re-pushed (credit only: capacity == band, so the ring wraps onto the same pages),
//           weights_proj K-blocks by multicast
//   fin-k rows: gamma, beta, the 1/128 reduce scaler
//   landing: per (part, direction), wait for every expected fabric arrival, re-arm the counter, push the credit
// An idle cell (no rows) only acknowledges the multicast rounds.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "hostdevcommon/common_values.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "indexer_fused_roles.hpp"

using namespace dataflow_kernel_lib;
using namespace indexer_fused;

void kernel_main() {
    constexpr uint32_t cb_hidden_band = get_compile_time_arg_val(0);
    constexpr uint32_t cb_wk_block = get_compile_time_arg_val(1);
    constexpr uint32_t cb_wp_block = get_compile_time_arg_val(2);
    constexpr uint32_t cb_meta = get_compile_time_arg_val(3);
    constexpr uint32_t cb_gamma = get_compile_time_arg_val(4);
    constexpr uint32_t cb_beta = get_compile_time_arg_val(5);
    constexpr uint32_t cb_reduce_scaler = get_compile_time_arg_val(6);
    constexpr uint32_t cb_land_first = get_compile_time_arg_val(7);  // k_fwd, k_bwd, w_fwd, w_bwd consecutive
    constexpr uint32_t R = get_compile_time_arg_val(8);
    constexpr uint32_t Kt_a = get_compile_time_arg_val(9);
    constexpr uint32_t kb_a = get_compile_time_arg_val(10);
    constexpr uint32_t Hw = get_compile_time_arg_val(11);
    constexpr uint32_t S_t = get_compile_time_arg_val(12);
    constexpr uint32_t Rb = get_compile_time_arg_val(13);
    constexpr uint32_t G = get_compile_time_arg_val(14);
    constexpr uint32_t ring = get_compile_time_arg_val(15);
    constexpr uint32_t sp = get_compile_time_arg_val(16);
    constexpr uint32_t S = get_compile_time_arg_val(17);
    constexpr uint32_t hidden_tile_bytes = get_compile_time_arg_val(18);
    constexpr uint32_t affine_tile_bytes = get_compile_time_arg_val(19);
    constexpr uint32_t pos_page_bytes = get_compile_time_arg_val(20);
    constexpr auto hidden_args = TensorAccessorArgs<21>();
    constexpr auto gamma_args = TensorAccessorArgs<hidden_args.next_compile_time_args_offset()>();
    constexpr auto beta_args = TensorAccessorArgs<gamma_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<beta_args.next_compile_time_args_offset()>();
    constexpr auto mc =
        McastArgs<get_named_compile_time_arg_val("kw_ct_offset"), get_named_compile_time_arg_val("kw_rt_offset")>();
    constexpr uint32_t num_k_blocks = Kt_a / kb_a;
    constexpr uint32_t band_block = R * kb_a;

    uint32_t a = 0;
    const uint32_t hidden_addr = get_common_arg_val<uint32_t>(a++);
    const uint32_t gamma_addr = get_common_arg_val<uint32_t>(a++);
    const uint32_t beta_addr = get_common_arg_val<uint32_t>(a++);
    const uint32_t kv_addr = get_common_arg_val<uint32_t>(a++);
    const uint32_t p = get_common_arg_val<uint32_t>(a++);
    const uint32_t s = get_common_arg_val<uint32_t>(a++);
    uint32_t arrive_addr[2][2];
    for (uint32_t part = 0; part < 2; ++part) {
        for (uint32_t dir = 0; dir < 2; ++dir) {
            arrive_addr[part][dir] = get_common_arg_val<uint32_t>(a++);
        }
    }
    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t rows = get_arg_val<uint32_t>(1);

    Noc noc;
    auto pipe = mc.receiver(noc);
    if (rows == 0) {
        for (uint32_t round = 0; round < 2 * num_k_blocks; ++round) {
            pipe.receive(round);
        }
        return;
    }

    // Positions: read on device every call (trace replay rewrites the tensor in place).
    cb_reserve_back(cb_meta, 1);
    const uint32_t meta = get_write_ptr(cb_meta);
    const auto kv_t = TensorAccessor(pos_args, kv_addr, pos_page_bytes);
    noc_async_read(kv_t.get_noc_addr(0), meta, sizeof(uint32_t));
    noc_async_read_barrier();
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* meta_words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta);
    const uint32_t kv = meta_words[0];
    const Geometry geo{G, p, S_t, Rb, ring != 0, rotation_tiles(kv, S, sp, s)};
    meta_words[0] = geo.o_t;
    cb_push_back(cb_meta, 1);

    // Pass 1: hidden band + wk.
    {
        DeviceZoneScopedN("a_rd");
        const auto hidden = TensorAccessor(hidden_args, hidden_addr, hidden_tile_bytes);
        uint32_t round = 0;
        for (uint32_t kb = 0; kb < num_k_blocks; ++kb, ++round) {
            cb_reserve_back(cb_hidden_band, band_block);
            const uint32_t dst = get_write_ptr(cb_hidden_band);
            for (uint32_t i = 0; i < rows; ++i) {
                for (uint32_t kk = 0; kk < kb_a; ++kk) {
                    noc_async_read_tile(
                        (r0 + i) * Kt_a + kb * kb_a + kk, hidden, dst + (i * kb_a + kk) * hidden_tile_bytes);
                }
            }
            cb_reserve_back(cb_wk_block, kb_a * 4);
            pipe.receive(round);
            cb_push_back(cb_wk_block, kb_a * 4);
            noc_async_read_barrier();
            cb_push_back(cb_hidden_band, band_block);
        }
        // Pass 2: the same band again (no DRAM read) + weights_proj.
        for (uint32_t kb = 0; kb < num_k_blocks; ++kb, ++round) {
            cb_reserve_back(cb_hidden_band, band_block);
            cb_push_back(cb_hidden_band, band_block);
            cb_reserve_back(cb_wp_block, kb_a * Hw);
            pipe.receive(round);
            cb_push_back(cb_wp_block, kb_a * Hw);
        }
    }

    uint32_t fin_k = 0;
    for (uint32_t i = 0; i < rows; ++i) {
        fin_k += role_of(geo, PART_K, r0 + i).kind == FIN ? 1 : 0;
    }
    if (fin_k > 0) {
        const auto gamma = TensorAccessor(gamma_args, gamma_addr, affine_tile_bytes);
        const auto beta = TensorAccessor(beta_args, beta_addr, affine_tile_bytes);
        cb_reserve_back(cb_gamma, 4);
        cb_reserve_back(cb_beta, 4);
        const uint32_t gdst = get_write_ptr(cb_gamma);
        const uint32_t bdst = get_write_ptr(cb_beta);
        for (uint32_t j = 0; j < 4; ++j) {
            noc_async_read_tile(j, gamma, gdst + j * affine_tile_bytes);
            noc_async_read_tile(j, beta, bdst + j * affine_tile_bytes);
        }
        DataflowBuffer scaler(cb_reduce_scaler);
        calculate_and_prepare_reduce_scaler<cb_reduce_scaler, PoolType::AVG, ReduceDim::REDUCE_ROW, 128>(scaler);
        noc_async_read_barrier();
        cb_push_back(cb_gamma, 4);
        cb_push_back(cb_beta, 4);
    }

    DeviceZoneScopedN("a_land");
    // Landing credits, in the order compute consumes them: k FWD, k BWD, w FWD, w BWD.
    const Expected exp = expected_arrivals(geo, r0, rows);
    for (uint32_t part = 0; part < 2; ++part) {
        const uint32_t entry_tiles = part == PART_K ? 4 : Hw;
        for (uint32_t dir = 0; dir < 2; ++dir) {
            const uint32_t n = exp.n[part][dir];
            if (n == 0) {
                continue;
            }
            const uint32_t cb = cb_land_first + 2 * part + dir;
            volatile tt_l1_ptr uint32_t* arrived =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrive_addr[part][dir]);
            noc_semaphore_wait_min(arrived, n);
            noc_semaphore_inc(get_noc_addr(arrive_addr[part][dir]), 0u - n);
            noc_async_atomic_barrier();
            cb_reserve_back(cb, R * entry_tiles);
            cb_push_back(cb, R * entry_tiles);
        }
    }
}
