// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// mtp_mix worker j, NCRISC: the local rows of tile column j and their gamma, the weight run of output column j from
// every bank, then the gathered groups as they land and the scales as column tiles. Compile-time args: 0 rows, 1 bytes
// of a weight tile, accessors (embedding, hidden, gamma, constants, weights). Runtime args: 0 j, 1 embedding, 2 hidden,
// 3 gamma, 4 constants, 5 weights, 6-7 hub NoC, 8 the hub's started count, 9 the first row of
// the tiles that counts.

#include "api/dataflow/dataflow_api.h"
#include "mtp_mix.h"

using namespace mtp_mix;

constexpr uint32_t rows = get_compile_time_arg_val(0), GROUPS = groups_of(rows);
constexpr uint32_t weight_tile = get_compile_time_arg_val(1);
constexpr auto emb_args = TensorAccessorArgs<2>();
constexpr auto hid_args = TensorAccessorArgs<emb_args.next_compile_time_args_offset()>();
constexpr auto gamma_args = TensorAccessorArgs<hid_args.next_compile_time_args_offset()>();
constexpr auto const_args = TensorAccessorArgs<gamma_args.next_compile_time_args_offset()>();
constexpr auto w_args = TensorAccessorArgs<const_args.next_compile_time_args_offset()>();
constexpr uint32_t WEIGHT_TRID = 1, SMALL_TRID = 2;

FORCE_INLINE volatile tt_l1_ptr uint32_t* words(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}

FORCE_INLINE void copy_row(uint32_t src, uint32_t dst) {
    for (uint32_t w = 0; w < 8; ++w) {
        words(dst)[w] = words(src)[w];
    }
}

void kernel_main() {
    const uint32_t j = get_arg_val<uint32_t>(0);
    noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(6), get_arg_val<uint32_t>(7), get_arg_val<uint32_t>(8)), 1);
    const auto emb = TensorAccessor(emb_args, get_arg_val<uint32_t>(1));
    const auto hid = TensorAccessor(hid_args, get_arg_val<uint32_t>(2));
    const auto gamma = TensorAccessor(gamma_args, get_arg_val<uint32_t>(3));
    const auto constants = TensorAccessor(const_args, get_arg_val<uint32_t>(4));
    cb_reserve_back(CB_X, GROUPS);
    cb_reserve_back(CB_GAMMA, GROUPS);
    cb_reserve_back(CB_ONE, 1);
    const uint32_t x_l1 = get_write_ptr(CB_X), scratch = get_write_ptr(CB_SCRATCH);
    noc_async_read_set_trid(SMALL_TRID);
    if constexpr (rows == 1) {
        // one 32 B row per face of each tile, by way of 64 B aligned slots
        for (uint32_t t = 0; t <= BRANCHES; ++t) {
            const uint64_t src = t < BRANCHES ? hid.get_noc_addr(t * WORKERS + j) : emb.get_noc_addr(j);
            noc_async_read(src, scratch + 2 * t * 64, 32);
            noc_async_read(src + FACE16, scratch + (2 * t + 1) * 64, 32);
        }
    } else {
        const uint32_t from = get_arg_val<uint32_t>(9) * 32;
        for (uint32_t g = 0; g < GROUPS; ++g) {
            const uint64_t src = (g < BRANCHES ? hid.get_noc_addr(g * WORKERS + j) : emb.get_noc_addr(j)) + from;
            noc_async_read(src, x_l1 + g * PIECE16, HALF16);
            noc_async_read(src + FACE16, x_l1 + g * PIECE16 + HALF16, HALF16);
        }
    }
    noc_async_read(gamma.get_noc_addr(j), get_write_ptr(CB_GAMMA), GROUPS * PIECE32);
    noc_async_read(constants.get_noc_addr(PAGE_ONE), get_write_ptr(CB_ONE), T16);
    noc_async_read_barrier_with_trid(SMALL_TRID);
    {
        const auto w = TensorAccessor(w_args, get_arg_val<uint32_t>(5));
        cb_reserve_back(CB_W, WEIGHT_TILES);
        const uint32_t l1 = get_write_ptr(CB_W);
        noc_async_read_set_trid(WEIGHT_TRID);
        for (uint32_t k = 0; k < DRAM_BANKS; ++k) {
            noc_async_read(
                w.get_noc_addr(j * WEIGHT_TILES + k), l1 + k * BANK_RUN * weight_tile, BANK_RUN * weight_tile);
        }
        noc_async_read_set_trid(0);
    }
    if constexpr (rows == 1) {
        invalidate_l1_cache();
        for (uint32_t f = 0; f < 2; ++f) {
            for (uint32_t r = 0; r < TILE_ROWS; ++r) {
                copy_row(scratch + (2 * r + f) * 64, x_l1 + f * HALF16 + r * 32);
                copy_row(scratch + (2 * BRANCHES + f) * 64, x_l1 + PIECE16 + f * HALF16 + r * 32);
            }
        }
        invalidate_l1_cache();
    }
    cb_push_back(CB_X, GROUPS);
    cb_push_back(CB_GAMMA, GROUPS);
    cb_push_back(CB_ONE, 1);
    noc_async_atomic_barrier();
    noc_async_read_barrier();
    cb_push_back(CB_W, WEIGHT_TILES);

    volatile tt_l1_ptr uint32_t* flag = words(get_semaphore(SEM_FLAG));
    cb_reserve_back(CB_LAND, GROUPS * K_TILES);
    for (uint32_t g = 0; g < GROUPS; ++g) {
        noc_semaphore_wait_min(flag, 2 + g);
        cb_push_back(CB_LAND, K_TILES);
    }
    noc_semaphore_wait_min(flag, 2 + GROUPS);
    invalidate_l1_cache();
    cb_reserve_back(CB_SCALE, 2);
    const uint32_t scale = get_write_ptr(CB_SCALE), in = get_write_ptr(CB_SCALES_IN);
    for (uint32_t i = 0; i < 2; ++i) {
        for (uint32_t r = 0; r < TILE_ROWS; ++r) {
            words(scale + i * PIECE32)[r * 16] = words(in)[i * TILE_ROWS + r];
        }
    }
    invalidate_l1_cache();
    cb_push_back(CB_SCALE, 2);
}
