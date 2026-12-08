// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// DSV41_MOE_RC: per-round copy choice of the in-column expert replicas (tt/moe_rc.py::rc_choice).
// o_idx [T4, K] u16 is the dispatch's metadata output: the expert ids of every token of this mesh column, identical on
// the four chips of the column, so every chip computes the same choice. Load of a chip = sum over its active experts of
// ceil(rows / 32). Base load = the column's non-replicated experts at home; then every replicated active expert, in
// ascending id order, goes whole to its replica chip when that chip's running load is lower than its home chip's (ties
// stay home). A moved expert's ids are renamed to its replica id, so the stock moe_compute runs it from the replica
// slot and its output lands in the same top-k slot (the combine places rows by the k recorded at tilize). Table page of
// this layer (u16): [0] = number of replica entries NR; [1] = first expert id of the column c0 (column-local index
// li = e - c0); [16 + e] = li of expert e or 0xFFFF; [400 + li] = home row of li (li / 12); [448 + li] = replica entry
// of li or 0xFFFF; [496 + 4i ..] = entry i: li, replica row, replica id, 0 (entries in ascending expert id).
// The op sits between the dispatch and moe_compute, and its scan is instruction bound (about 110 ns per id row on one
// RISC-V). With NPART = 2 the same source runs on NCRISC (part 0) and BRISC (part 1) of the drain core: each counts
// half of the rows, the two exchange their counts through L1 (program semaphores, reset at every launch), both make the
// same choice and each renames its own rows. Each reads every id row once, the table header and entries as u32
// words, keeps its per-layer state in local memory, and re-reads only the rows that hold a replicated expert.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

typedef volatile tt_l1_ptr uint32_t* PW32;

void kernel_main() {
    constexpr uint32_t cb_tmp = get_compile_time_arg_val(0);
    constexpr uint32_t T4 = get_compile_time_arg_val(1);
    constexpr uint32_t K = get_compile_time_arg_val(2);
    constexpr uint32_t W = get_compile_time_arg_val(3);
    constexpr uint32_t idx_page = get_compile_time_arg_val(4);  // L1-aligned page of one o_idx row (K u16 + pad)
    // o_idx is a single shard on this core holding every row: the rows are used in place at their L1 address, with
    // no NOC copy in or out
    constexpr bool LOCAL = get_compile_time_arg_val(5) != 0;
    constexpr uint32_t PART = get_compile_time_arg_val(6);
    constexpr uint32_t NPART = get_compile_time_arg_val(7);
    constexpr uint32_t SEM_BASE = get_compile_time_arg_val(8);  // semaphore SEM_BASE + p: part p has published
    constexpr uint32_t ROW = idx_page;
    static_assert(K * 2 <= idx_page && idx_page % 16 == 0, "o_idx rows are read as whole L1-aligned pages");
    static_assert(K % 2 == 0 && K <= 8, "rows are scanned as u32 pairs of ids, positions fit a byte mask");
    static_assert(NPART == 1 || (NPART == 2 && LOCAL), "the split edits the shard in place");
    constexpr uint32_t KW = K / 2;
    constexpr auto idx_args = TensorAccessorArgs<9>();
    constexpr auto tab_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
    constexpr uint32_t NCOL = 48, EPC = 12, NR_MAX = 20;
    constexpr uint32_t T_ENT = 496;
    // scratch: one table page per part, then one exchange block per part (24 words of packed u16 counts + any_rep),
    // then (single part, not LOCAL) the copied rows
    constexpr uint32_t SH_B = 128;
    constexpr uint32_t OFF_SH = NPART * W * 2;
    constexpr uint32_t OFF_IDX = OFF_SH + NPART * SH_B;
    constexpr uint32_t T_LO = PART * T4 / NPART, T_HI = (PART + 1) * T4 / NPART;

    Noc noc;
    const auto idxA = TensorAccessor(idx_args, get_common_arg_val<uint32_t>(0), idx_page);
    const auto tabA = TensorAccessor(tab_args, get_common_arg_val<uint32_t>(1), W * 2);
    const uint32_t layer = get_common_arg_val<uint32_t>(2);
    experimental::CB tmp(cb_tmp);
    tmp.reserve_back(1);
    const uint32_t base = tmp.get_write_ptr();

    noc.async_read(tabA, tmp, W * 2, {.page_id = layer, .offset_bytes = 0}, {.offset_bytes = PART * W * 2});
    if constexpr (!LOCAL) {
        for (uint32_t t = 0; t < T4; ++t) {
            noc.async_read(idxA, tmp, idx_page, {.page_id = t, .offset_bytes = 0}, {.offset_bytes = OFF_IDX + t * ROW});
        }
    }
    noc.async_read_barrier();
    invalidate_l1_cache();

    PW32 tab32 = reinterpret_cast<PW32>(base + PART * W * 2);
    const uint32_t h0 = tab32[0];
    const uint32_t NR = h0 & 0xFFFF;
    if (NR == 0) {
        return;
    }
    const uint32_t c0 = h0 >> 16;
    const uint32_t rows = LOCAL ? get_common_arg_val<uint32_t>(0) : base + OFF_IDX;

    // per column-local expert: 0, or 0x80 | its replica entry
    uint8_t rep[NCOL];
    for (uint32_t li = 0; li < NCOL; ++li) {
        rep[li] = 0;
    }
    uint32_t e_li[NR_MAX], e_rr[NR_MAX], e_gid[NR_MAX];
    for (uint32_t i = 0; i < NR; ++i) {
        const uint32_t a = tab32[(T_ENT >> 1) + 2 * i], b = tab32[(T_ENT >> 1) + 2 * i + 1];
        e_li[i] = a & 0xFFFF;
        e_rr[i] = (a >> 16) & 3;
        e_gid[i] = b & 0xFFFF;
        rep[e_li[i]] = 0x80 | i;
    }
    uint32_t cnt[NCOL];
    for (uint32_t li = 0; li < NCOL; ++li) {
        cnt[li] = 0;
    }
    // per row of this part: bit k = position k holds a replicated expert
    uint8_t hit[T_HI - T_LO];
    uint32_t any_rep = 0;
    for (uint32_t t = T_LO; t < T_HI; ++t) {
        PW32 row = reinterpret_cast<PW32>(rows + t * ROW);
        uint32_t m = 0;
        for (uint32_t w = 0; w < KW; ++w) {
            const uint32_t v = row[w];
            const uint32_t l0 = (v & 0xFFFF) - c0, l1 = (v >> 16) - c0;  // ids below c0 wrap to >= NCOL
            if (l0 < NCOL) {
                cnt[l0]++;
                m |= (rep[l0] != 0) << (2 * w);
            }
            if (l1 < NCOL) {
                cnt[l1]++;
                m |= (rep[l1] != 0) << (2 * w + 1);
            }
        }
        hit[t - T_LO] = m;
        any_rep |= m;
    }
    if constexpr (NPART == 2) {
        PW32 mine = reinterpret_cast<PW32>(base + OFF_SH + PART * SH_B);
        for (uint32_t j = 0; j < NCOL / 2; ++j) {
            mine[j] = cnt[2 * j] | (cnt[2 * j + 1] << 16);
        }
        mine[NCOL / 2] = any_rep;
        asm volatile("fence" ::: "memory");
        volatile tt_l1_ptr uint32_t* my_sem =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_BASE + PART));
        volatile tt_l1_ptr uint32_t* other_sem =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_BASE + 1 - PART));
        *my_sem = 1;
        noc_semaphore_wait_min(other_sem, 1);
        invalidate_l1_cache();
        PW32 other = reinterpret_cast<PW32>(base + OFF_SH + (1 - PART) * SH_B);
        for (uint32_t j = 0; j < NCOL / 2; ++j) {
            const uint32_t v = other[j];
            cnt[2 * j] += v & 0xFFFF;
            cnt[2 * j + 1] += v >> 16;
        }
        any_rep |= other[NCOL / 2];
    }
    if (any_rep == 0) {
        return;
    }
    uint32_t ld[4] = {0, 0, 0, 0};
    for (uint32_t r = 0; r < 4; ++r) {
        for (uint32_t j = 0; j < EPC; ++j) {
            const uint32_t li = r * EPC + j;
            if (rep[li] == 0) {
                ld[r] += (cnt[li] + 31) >> 5;
            }
        }
    }
    uint32_t moved = 0;  // bit i: entry i runs on its replica this round
    for (uint32_t i = 0; i < NR; ++i) {
        const uint32_t li = e_li[i];
        const uint32_t u = (cnt[li] + 31) >> 5;
        if (u == 0) {
            continue;
        }
        const uint32_t h = li / EPC, r = e_rr[i];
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
    for (uint32_t t = T_LO; t < T_HI; ++t) {
        const uint32_t m = hit[t - T_LO];
        if (m == 0) {
            continue;
        }
        PW32 row = reinterpret_cast<PW32>(rows + t * ROW);
        bool changed = false;
        for (uint32_t w = 0; w < KW; ++w) {
            if (((m >> (2 * w)) & 3) == 0) {
                continue;
            }
            const uint32_t v = row[w];
            uint32_t lo = v & 0xFFFF, hi = v >> 16;
            if ((m >> (2 * w)) & 1) {
                const uint32_t i = rep[lo - c0] & 0x1F;
                if ((moved >> i) & 1) {
                    lo = e_gid[i];
                }
            }
            if ((m >> (2 * w + 1)) & 1) {
                const uint32_t i = rep[hi - c0] & 0x1F;
                if ((moved >> i) & 1) {
                    hi = e_gid[i];
                }
            }
            const uint32_t nv = lo | (hi << 16);
            if (nv != v) {
                row[w] = nv;
                changed = true;
            }
        }
        if constexpr (!LOCAL) {
            if (changed) {
                noc.async_write(
                    tmp, idxA, idx_page, {.offset_bytes = OFF_IDX + t * ROW}, {.page_id = t, .offset_bytes = 0});
            }
        } else {
            (void)changed;
        }
    }
    if constexpr (!LOCAL) {
        noc.async_write_barrier();
    }
    asm volatile("fence" ::: "memory");
}
