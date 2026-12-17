// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DSV41_KF_TAIL_TAILAR: the MoE tail's reader (moe_tail2_reader.cpp, tilize variant) for TPC column tiles of this core,
// then the unchanged fused-tail expand reader (ft_expand_reader.cpp). The tail inputs do not depend on the all-reduce,
// so they are read first; the x rows of the expand follow while the compute kernel runs the tail.
// CT args: 0..10 + x accessor = ft_expand_reader's; then (at TB) cb_rm, cb_s, cb_tmp, cb_fold, T, K, TPC, mesh_cols,
// sc_page, idx_page, map_page, row_page, accessors combine, scores, indices, mapping, col, fold.
// Common args: 0..2 = ft_expand_reader's (+ 3..4 with KFT_FPF); then combine, scores, indices, mapping, col, fold
// addresses. Runtime args: 0..4 = ft_expand_reader's (+ 5 with KFT_FPF); then the first tail column tile of this core.

#define kernel_main kft_ft_expand_reader_main
#include "ft_expand_reader.cpp"
#undef kernel_main

void kernel_main() {
#ifdef KFT_FPF  // (DSV41_KF_TAIL_FPF on too: its CT / common / runtime args come first)
    constexpr uint32_t TB = TensorAccessorArgs<TensorAccessorArgs<11>().next_compile_time_args_offset() + 2>()
                                .next_compile_time_args_offset();
    constexpr uint32_t CA = 5, RA = 6;
#else
    constexpr uint32_t TB = TensorAccessorArgs<11>().next_compile_time_args_offset();
    constexpr uint32_t CA = 3, RA = 5;
#endif
    constexpr uint32_t cb_rm = get_compile_time_arg_val(TB + 0);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(TB + 1);
    constexpr uint32_t cb_tmp = get_compile_time_arg_val(TB + 2);
    constexpr uint32_t cb_fold = get_compile_time_arg_val(TB + 3);
    constexpr uint32_t T = get_compile_time_arg_val(TB + 4);
    constexpr uint32_t K = get_compile_time_arg_val(TB + 5);
    constexpr uint32_t TPC = get_compile_time_arg_val(TB + 6);
    constexpr uint32_t mesh_cols = get_compile_time_arg_val(TB + 7);
    constexpr uint32_t sc_page = get_compile_time_arg_val(TB + 8);
    constexpr uint32_t idx_page = get_compile_time_arg_val(TB + 9);
    constexpr uint32_t map_page = get_compile_time_arg_val(TB + 10);
    constexpr uint32_t row_page = get_compile_time_arg_val(TB + 11);
    constexpr uint32_t STRIDE = 64;
    constexpr auto cmb_args = TensorAccessorArgs<TB + 12>();
    constexpr auto sc_args = TensorAccessorArgs<cmb_args.next_compile_time_args_offset()>();
    constexpr auto idx_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();
    constexpr auto map_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
    constexpr auto col_args = TensorAccessorArgs<map_args.next_compile_time_args_offset()>();
    constexpr auto fold_args = TensorAccessorArgs<col_args.next_compile_time_args_offset()>();
    static_assert((mesh_cols & (mesh_cols - 1)) == 0, "mesh_cols must be a power of two");

    const uint32_t j0 = get_arg_val<uint32_t>(RA);
    Noc noc;
    {
        DeviceZoneScopedN("KT_RD");
        const auto cmb = TensorAccessor(cmb_args, get_common_arg_val<uint32_t>(CA + 0), row_page);
        const auto scA = TensorAccessor(sc_args, get_common_arg_val<uint32_t>(CA + 1), sc_page);
        const auto idxA = TensorAccessor(idx_args, get_common_arg_val<uint32_t>(CA + 2), idx_page);
        const auto mapA = TensorAccessor(map_args, get_common_arg_val<uint32_t>(CA + 3), map_page);
        const auto colA = TensorAccessor(col_args, get_common_arg_val<uint32_t>(CA + 4), 256);
        const auto foldA = TensorAccessor(fold_args, get_common_arg_val<uint32_t>(CA + 5), 2048);
        experimental::CB rm(cb_rm), scb(cb_sc), tmp(cb_tmp), fb(cb_fold);

        constexpr uint32_t SEG = TPC * 64;
        constexpr uint32_t OFF_SC = 0;
        constexpr uint32_t OFF_IDX = OFF_SC + T * STRIDE;
        constexpr uint32_t OFF_COL = OFF_IDX + T * STRIDE;
        constexpr uint32_t OFF_MAP = OFF_COL + 256;
        tmp.reserve_back(1);
        const uint32_t tbase = tmp.get_write_ptr();

        rm.reserve_back(32 * K);
        scb.reserve_back(K);
        for (uint32_t k = 0; k < K; ++k) {
            noc.async_write_zeros(rm, (32 - T) * SEG, {.offset_bytes = (k * 32 + T) * SEG});
        }
        noc.async_write_zeros(scb, K * 2048, {.offset_bytes = 0});
        for (uint32_t t = 0; t < T; ++t) {
            noc.async_read(scA, tmp, sc_page, {.page_id = t, .offset_bytes = 0}, {.offset_bytes = OFF_SC + t * STRIDE});
            noc.async_read(
                idxA, tmp, idx_page, {.page_id = t, .offset_bytes = 0}, {.offset_bytes = OFF_IDX + t * STRIDE});
        }
        noc.async_read(colA, tmp, 256, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = OFF_COL});
        noc.async_read(mapA, tmp, map_page, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = OFF_MAP});
        for (uint32_t k = 0; k < K; ++k) {
            for (uint32_t t = 0; t < T; ++t) {
                noc.async_read(
                    cmb,
                    rm,
                    SEG,
                    {.page_id = k * T + t, .offset_bytes = j0 * 64},
                    {.offset_bytes = (k * 32 + t) * SEG});
            }
        }
        noc.async_read_barrier();
        noc.write_zeros_l1_barrier();
        rm.push_back(32 * K);

        volatile tt_l1_ptr uint16_t* sc16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tbase + OFF_SC);
        volatile tt_l1_ptr uint16_t* ix16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tbase + OFF_IDX);
        volatile tt_l1_ptr uint16_t* mp16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tbase + OFF_MAP);
        const uint32_t my_col = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tbase + OFF_COL)[0];
        volatile tt_l1_ptr uint16_t* sp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scb.get_write_ptr());
        for (uint32_t k = 0; k < K; ++k) {
            for (uint32_t t = 0; t < T; ++t) {
                const uint16_t e = ix16[t * (STRIDE / 2) + k];
                const bool on = (mp16[e] & (mesh_cols - 1)) == my_col;
                const uint32_t pos = ((t >> 4) << 9) + ((t & 15) << 4);
                sp[k * 1024 + pos] = on ? sc16[t * (STRIDE / 2) + k] : (uint16_t)0;
            }
        }
        scb.push_back(K);
        fb.reserve_back(TPC);
        for (uint32_t j = 0; j < TPC; ++j) {
            noc.async_read(foldA, fb, 2048, {.page_id = j0 + j, .offset_bytes = 0}, {.offset_bytes = j * 2048});
        }
        noc.async_read_barrier();
        fb.push_back(TPC);
    }
    kft_ft_expand_reader_main();
}
