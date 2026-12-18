// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// EP-4 home pass (ep4_layer.build_home), reader (BRISC, NOC0: the DRAM reads). Gate: core 0 holds the counters the
// row's ports increment (word c: partials landed from the row's chip c); it reads the expected counts (the lists' ready
// counts page, words EPC + 1 + c), waits until every other chip's counter reaches its count, clears them for the next
// layer and raises semaphore 0 on every core; every core waits for it before reading P.
// Per own token t of the core's range: its topk row (the ids: the row's chips c holding >= 1 of its experts, the mask)
// and P pages t S5 + c for the slots c < C in the mask into CB 0 slot c (4 tiles; an absent slot's row is zeroed in L1
// instead: P is never read where nobody wrote; E4H_RELAY: the opposite chip's bit moved to its relay's, as the lists'
// relay_mask), then the shared expert's slot (C) always; CB 1: S5 scalar tiles of 1.0
// (written once: a constant). The compute (we_compute.cpp, S5 rows) sums them in slot order.
// Arguments: kernel_args.E4_HOME_RD_CT / E4_HOME_RD_RT.
//   CT_S5, CT_C, CT_ROW_BYTES, CT_EPC, CT_K, CT_NBUF, CT_TKS: tk table (L1, 64 B aligned, 128 B a token of the range),
//     CT_COUNTERS (L1, core 0), CT_RCS: counts page scratch (L1, 64 B aligned), CT_RC_BYTES: page bytes of the ready
//     counts, CT_ACCESSORS: TensorAccessorArgs(P), (tk), (rcounts).
//   RT_P_ADDR, RT_TK_ADDR, RT_RCOUNTS_ADDR, RT_T0, RT_NT, RT_CS, RT_ME, RT_NC, RT_STAMPS: stamps (3 read waits, 4 CB
//     space waits, 9 gate wait cycles), RT_CORES + k: core k's NoC x | y << 8.
#include "api/dataflow/dataflow_api.h"
#if E8_RELAY
#include "e8_relay.hpp"
#endif

#include "e4_join.hpp"
FORCE_INLINE uint32_t wall() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }
FORCE_INLINE void zero_l1(uint32_t addr, uint32_t bytes) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    for (uint32_t i = 0; i < bytes / 4; ++i) {
        p[i] = 0;
    }
}

void kernel_main() {
    constexpr uint32_t S5 = get_compile_time_arg_val(CT_S5);
    constexpr uint32_t C = get_compile_time_arg_val(CT_C);
    constexpr uint32_t row_bytes = get_compile_time_arg_val(CT_ROW_BYTES);
    constexpr uint32_t EPC = get_compile_time_arg_val(CT_EPC);
    constexpr uint32_t K = get_compile_time_arg_val(CT_K);
    constexpr uint32_t NBUF = get_compile_time_arg_val(CT_NBUF);
    constexpr uint32_t tks = get_compile_time_arg_val(CT_TKS);
    constexpr uint32_t cnt = get_compile_time_arg_val(CT_COUNTERS);
    constexpr uint32_t rcs = get_compile_time_arg_val(CT_RCS);
    constexpr uint32_t rc_bytes = get_compile_time_arg_val(CT_RC_BYTES);
    constexpr auto pargs = TensorAccessorArgs<CT_ACCESSORS>();
    constexpr auto targs = TensorAccessorArgs<pargs.next_compile_time_args_offset()>();
    constexpr auto qargs = TensorAccessorArgs<targs.next_compile_time_args_offset()>();
    constexpr uint32_t rows_cb = tt::CBIndex::c_0, w_cb = tt::CBIndex::c_1;
    constexpr uint32_t TPR = 4, tile_bytes = 2048, tok_pages = S5 * TPR, tok_bytes = tok_pages * tile_bytes;
    static_assert((S5 == C + 1 || (S5 == 4 && (C == 4 || C == 8))) && NBUF >= 1 && NBUF < 16);

    const auto ps = TensorAccessor(pargs, get_arg_val<uint32_t>(RT_P_ADDR), row_bytes);
    const auto ts = TensorAccessor(targs, get_arg_val<uint32_t>(RT_TK_ADDR), 4096);  // (topk rows: 32 tokens a page)
    const auto qs = TensorAccessor(qargs, get_arg_val<uint32_t>(RT_RCOUNTS_ADDR), rc_bytes);
    const uint32_t t0 = get_arg_val<uint32_t>(RT_T0), nt = get_arg_val<uint32_t>(RT_NT), end = t0 + nt;
    const uint32_t CS = get_arg_val<uint32_t>(RT_CS), me = get_arg_val<uint32_t>(RT_ME),
                   NC = get_arg_val<uint32_t>(RT_NC);
    volatile tt_l1_ptr uint32_t* stamps =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(RT_STAMPS));
    auto core_at = [&](uint32_t k, uint32_t addr) {
        const uint32_t v = get_arg_val<uint32_t>(RT_CORES + k);
        return get_noc_addr(v & 0xFF, v >> 8, addr);
    };
    auto w = [](uint32_t addr) -> volatile tt_l1_ptr uint32_t& {
        return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    };
    constexpr uint32_t stride = JOIN_FAN;
    const uint32_t rows_base = get_write_ptr(rows_cb);
    for (uint32_t r = 0; r < NBUF * S5; ++r) {
        zero_l1(rows_base + r * TPR * tile_bytes + row_bytes, TPR * tile_bytes - row_bytes);
    }
    {  // CB 1: every page's S5 scalar tiles 1.0 (bf16 at element 0, the rest 0)
        const uint32_t wb = get_write_ptr(w_cb);
        zero_l1(wb, 2 * S5 * tile_bytes);
        for (uint32_t k = 0; k < 2 * S5; ++k) {
            *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(wb + k * tile_bytes) = 0x3F80;
        }
    }
    for (uint32_t t = t0; t < end; ++t) {  // (the range's topk rows: read once, overlapping the gate's wait)
        const uint32_t token = t0 + (t - t0) * stride;
        noc_async_read(ts.get_noc_addr(token / 32, token % 32 * 128), tks + (t - t0) * 128, 128);
    }
    noc_async_read_barrier();
    uint32_t waited = 0;

    auto mask_for = [&](uint32_t issued) {
        const uint32_t token = t0 + (issued - t0) * stride;
        uint32_t mask = 0;
        for (uint32_t k = 0; k < K; ++k) {
            mask |= 1u << (w(tks + (issued - t0) * 128 + (16 + k) * 4) / EPC);
        }
#if E8_RELAY
        mask = e8_fold(mask, CS, token, CS) & 255;
#elif E4H_RELAY
        {  // (ring reduce: the opposite chip's partial is in its relay's, e4_lists.cpp relay_mask)
            const uint32_t src = (CS + 2) % 4, rel = (CS + 1 + 2 * (token & 1)) % 4;
            if ((mask >> src) & 1) {
                mask = (mask & ~(1u << src)) | 1u << rel;
            }
        }
#endif
        return mask;
    };
    uint32_t t_bar = 0, t_res = 0;
    uint32_t issued = t0, landed = t0;
    while (landed < end) {
        while (issued < end && issued - landed < NBUF) {
            const uint32_t s0 = wall();
            cb_reserve_back(rows_cb, (issued - landed + 1) * tok_pages);
            t_res += wall() - s0;
            const uint32_t slot = (issued - t0) % NBUF, l1 = rows_base + slot * tok_bytes;
            const uint32_t token = t0 + (issued - t0) * stride;
            const uint32_t mask = mask_for(issued);
            if ((issued - t0) % JOIN_BATCH == 0) {
                const uint32_t arrival = JOIN_READY + (issued - t0) / JOIN_BATCH * 16;
                uint32_t want = 0;
                for (uint32_t i = issued; i < issued + JOIN_BATCH && i < end; ++i) {
                    uint32_t bits = i == issued ? mask : mask_for(i);
                    while (bits) {
                        bits &= bits - 1;
                        ++want;
                    }
                }
                invalidate_l1_cache();
                if (w(arrival) < want) {
                    if (issued != landed) {
                        break;
                    }
                    uint32_t begin = wall();
                    do {
                        invalidate_l1_cache();
                    } while (w(arrival) < want);
                    waited += wall() - begin;
                }
            }
            noc_async_read_set_trid(1 + slot);
            // A chain leaves only the two neighbors, local and shared.
            // Keep the original DRAM stride and rank order, even at wraparound.
            for (uint32_t j = 0; j < S5; ++j) {
                uint32_t c = j;
                if constexpr (S5 == 4) {
                    c = j == 3 ? C
                               : (CS == 0       ? (j == 2 ? C - 1 : j)
                                  : CS == C - 1 ? (j == 0 ? 0 : j + C - 3)
                                                : CS - 1 + j);
                }
                if (c == C || ((mask >> c) & 1)) {
                    if (c != C && token < JOIN_KEEP) {
                        noc_async_read(join_page(token, c, CS, C), l1 + j * TPR * tile_bytes, row_bytes);
                        continue;
                    }
                    noc_async_read_page(token * (C + 1) + c, ps, l1 + j * TPR * tile_bytes);
                } else {
                    // zero_pending clears the spare counts scratch once.
                    noc_async_read(
                        get_noc_addr(my_x[noc_index], my_y[noc_index], rcs), l1 + j * TPR * tile_bytes, row_bytes);
                }
            }
            noc_async_read_set_trid(0);
            ++issued;
        }
        const uint32_t slot = (landed - t0) % NBUF;
        const uint32_t s0 = wall();
        noc_async_read_barrier_with_trid(1 + slot);
        t_bar += wall() - s0;
        cb_reserve_back(w_cb, S5);
        cb_push_back(w_cb, S5);
        cb_push_back(rows_cb, tok_pages);
        ++landed;
    }
    stamps[9] = waited;
    stamps[3] = t_bar;
    stamps[4] = t_res;
}
