// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// DSV41_MOE_RC: per-round copy choice of the in-column expert replicas (tt/moe_rc.py::rc_choice).
// o_idx [T4, K] u16 is the dispatch's metadata output: the expert ids of every token of this mesh column, identical on
// the four chips of the column, so every chip computes the same choice. Load of a chip = sum over its active experts of
// ceil(rows / 32). Base load = the column's non-replicated experts at home; then every replicated active expert, in
// ascending id order, goes whole to its replica chip when that chip's running load is lower than its home chip's (ties
// stay home). A moved expert's ids are renamed to its replica id, so the stock moe_compute runs it from the replica
// slot and its output lands in the same top-k slot (the combine places rows by the k recorded at tilize). Table page of
// this layer (u16): [0] = number of replica entries NR; [16 + e] = column-local index of expert e or 0xFFFF; [400 + li]
// = home row of li; [448 + li] = replica entry of li or 0xFFFF; [496 + 3i ..] = entry i: li, replica row, replica id
// (entries in ascending expert id).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

typedef volatile tt_l1_ptr uint16_t* PW16;

void kernel_main() {
    constexpr uint32_t cb_tmp = get_compile_time_arg_val(0);
    constexpr uint32_t T4 = get_compile_time_arg_val(1);
    constexpr uint32_t K = get_compile_time_arg_val(2);
    constexpr uint32_t W = get_compile_time_arg_val(3);
    constexpr uint32_t idx_page = get_compile_time_arg_val(4);  // L1-aligned page of one o_idx row (K u16 + pad)
    constexpr uint32_t ROW = idx_page;                          // scratch stride of one row
    static_assert(K * 2 <= idx_page && idx_page % 16 == 0, "o_idx rows are read as whole L1-aligned pages");
    constexpr auto idx_args = TensorAccessorArgs<5>();
    constexpr auto tab_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
    constexpr uint32_t OFF_IDX = W * 2;
    constexpr uint32_t E_ALL = 384, NCOL = 48;
    constexpr uint32_t T_LUT = 16, T_HOME = 400, T_REP = 448, T_ENT = 496;

    Noc noc;
    const auto idxA = TensorAccessor(idx_args, get_common_arg_val<uint32_t>(0), idx_page);
    const auto tabA = TensorAccessor(tab_args, get_common_arg_val<uint32_t>(1), W * 2);
    const uint32_t layer = get_common_arg_val<uint32_t>(2);
    experimental::CB tmp(cb_tmp);
    tmp.reserve_back(1);
    const uint32_t base = tmp.get_write_ptr();

    noc.async_read(tabA, tmp, W * 2, {.page_id = layer, .offset_bytes = 0}, {.offset_bytes = 0});
    for (uint32_t t = 0; t < T4; ++t) {
        noc.async_read(idxA, tmp, idx_page, {.page_id = t, .offset_bytes = 0}, {.offset_bytes = OFF_IDX + t * ROW});
    }
    noc.async_read_barrier();

    PW16 tab = reinterpret_cast<PW16>(base);
    const uint32_t NR = tab[0];
    if (NR == 0) {
        return;
    }
    uint32_t cnt[NCOL];
    for (uint32_t i = 0; i < NCOL; ++i) {
        cnt[i] = 0;
    }
    for (uint32_t t = 0; t < T4; ++t) {
        PW16 row = reinterpret_cast<PW16>(base + OFF_IDX + t * ROW);
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t e = row[k];
            if (e < E_ALL) {
                const uint32_t li = tab[T_LUT + e];
                if (li < NCOL) {
                    cnt[li]++;
                }
            }
        }
    }
    uint32_t ld[4] = {0, 0, 0, 0};
    for (uint32_t li = 0; li < NCOL; ++li) {
        if (tab[T_REP + li] == 0xFFFF) {
            ld[tab[T_HOME + li] & 3] += (cnt[li] + 31) >> 5;
        }
    }
    uint32_t moved = 0;  // bit i: entry i runs on its replica this round (NR <= 32)
    for (uint32_t i = 0; i < NR; ++i) {
        const uint32_t li = tab[T_ENT + 3 * i];
        const uint32_t u = (cnt[li] + 31) >> 5;
        if (u == 0) {
            continue;
        }
        const uint32_t h = tab[T_HOME + li] & 3, r = tab[T_ENT + 3 * i + 1] & 3;
        if (ld[r] < ld[h]) {
            ld[r] += u;
            moved |= 1u << i;
        } else {
            ld[h] += u;
        }
    }
    if (moved == 0) {
        return;
    }
    for (uint32_t t = 0; t < T4; ++t) {
        PW16 row = reinterpret_cast<PW16>(base + OFF_IDX + t * ROW);
        bool hit = false;
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t e = row[k];
            if (e >= E_ALL) {
                continue;
            }
            const uint32_t li = tab[T_LUT + e];
            if (li >= NCOL) {
                continue;
            }
            const uint32_t ri = tab[T_REP + li];
            if (ri != 0xFFFF && ((moved >> ri) & 1u)) {
                row[k] = tab[T_ENT + 3 * ri + 2];
                hit = true;
            }
        }
        if (hit) {
            noc.async_write(
                tmp, idxA, idx_page, {.offset_bytes = OFF_IDX + t * ROW}, {.page_id = t, .offset_bytes = 0});
        }
    }
    noc.async_write_barrier();
}
