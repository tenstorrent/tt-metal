// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// (DSV41_FZ_SDPA_CANDPK, default off) packed candidate stage of the column-sharded decode indexer with the structure of
// ol_kernels/cs_cand_fast.cpp: the whole local score row is fetched with ONE NOC read (the stock cs_cand_pk.cpp issues
// K = 512 dependent-free but serial 64 B DRAM reads per row on one core), and the K ids of a row are split over SPLIT
// cores (units of 32 ids, uneven allowed: SPLIT = 3 gives 192 / 160 / 160 ids). Same output as cs_cand_pk.cpp: page r =
// [K bf16 vals][K u32 gids], vals[i] = sc[r][ids[r][i]], gids[i] = ids[r][i] * COLS + column, ids >= N -> 0xFF80 /
// 0xFFFFFFFF. Core index (row, part) from the logical core.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t cb_ids = get_compile_time_arg_val(0);
    constexpr uint32_t cb_row = get_compile_time_arg_val(1);
    constexpr uint32_t cb_val = get_compile_time_arg_val(2);
    constexpr uint32_t cb_gid = get_compile_time_arg_val(3);
    constexpr uint32_t cb_col = get_compile_time_arg_val(4);
    constexpr uint32_t K = get_compile_time_arg_val(5);
    constexpr uint32_t COLS = get_compile_time_arg_val(6);
    constexpr uint32_t N = get_compile_time_arg_val(7);
    constexpr uint32_t SPLIT = get_compile_time_arg_val(8);
    constexpr auto sc_args = TensorAccessorArgs<9>();
    constexpr auto ids_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();
    constexpr auto col_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr auto pk_args = TensorAccessorArgs<col_args.next_compile_time_args_offset()>();

    const uint32_t gx = get_common_arg_val<uint32_t>(4);
    const uint32_t t = get_absolute_logical_y() * gx + get_absolute_logical_x();
    const uint32_t row = t / SPLIT, part = t % SPLIT;
    constexpr uint32_t U = K / 32, UB = U / SPLIT, UX = U % SPLIT;
    const uint32_t u0 = part * UB + (part < UX ? part : UX);
    const uint32_t cnt = (UB + (part < UX ? 1u : 0u)) * 32;
    const uint32_t i0 = u0 * 32;
    const uint32_t sc_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t ids_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t col_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t pk_addr = get_common_arg_val<uint32_t>(3);

    Noc noc;
    const auto sc_acc = TensorAccessor(sc_args, sc_addr, N * 2);
    const auto ids_acc = TensorAccessor(ids_args, ids_addr, K * 4);
    const auto col_acc = TensorAccessor(col_args, col_addr, 64);
    const auto pk_acc = TensorAccessor(pk_args, pk_addr, K * 6);
    experimental::CB cbi(cb_ids), cbr(cb_row), cbv(cb_val), cbg(cb_gid), cbc(cb_col);
    cbi.reserve_back(1);
    cbr.reserve_back(1);
    cbv.reserve_back(1);
    cbg.reserve_back(1);
    cbc.reserve_back(1);
    volatile tt_l1_ptr uint32_t* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbi.get_write_ptr());
    volatile tt_l1_ptr uint16_t* rowp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cbr.get_write_ptr());
    volatile tt_l1_ptr uint16_t* vals = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cbv.get_write_ptr());
    volatile tt_l1_ptr uint32_t* gids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbg.get_write_ptr());
    volatile tt_l1_ptr uint32_t* colp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbc.get_write_ptr());

    noc.async_read(col_acc, cbc, 64, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = 0});
    noc.async_read(ids_acc, cbi, cnt * 4, {.page_id = row, .offset_bytes = i0 * 4}, {.offset_bytes = 0});
    noc.async_read(sc_acc, cbr, N * 2, {.page_id = row, .offset_bytes = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    const uint32_t column = colp[0];
    for (uint32_t i = 0; i < cnt; ++i) {
        const uint32_t id = ids[i];
        if (id < N) {
            vals[i] = rowp[id];
            gids[i] = id * COLS + column;
        } else {
            vals[i] = 0xFF80;
            gids[i] = 0xFFFFFFFFu;
        }
    }
    noc.async_write(cbv, pk_acc, cnt * 2, {.offset_bytes = 0}, {.page_id = row, .offset_bytes = i0 * 2});
    noc.async_write(cbg, pk_acc, cnt * 4, {.offset_bytes = 0}, {.page_id = row, .offset_bytes = K * 2 + i0 * 4});
    noc.async_write_barrier();
}
