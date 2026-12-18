// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Fused draft step (DSV41_DRAFTF_CHAIN), reader (NCRISC): mstep_reader.cpp with spec2 Stage B's draw in the token
// select, so one chain serves greedy and sampled users and the stock markov tail no longer runs before the sampled one.
//   1. the token of every user row: MODE 0 the bonus token t_u; MODE 1 / 2 from the all-gathered step tiles of the
//      previous step (fstep_writer.cpp layout, per column c: tile 2c face 0 row u col 0 = the column max, tile 2c + 1
//      face 0 = its index; face 1 row u of the two tiles = the column's top-32 bf16 values / uint16 ids, two per word).
//      Draft-mode-0 users (parameter row word P_DRAFT == 0) take pair_select's argmax rule, exactly as the stock markov
//      tail; the others draw from the law of the top-32 candidates (s2_common.hpp make_law_g, == tt/spec2_stageb.law)
//      with the uniform P_DQ + STEP, and core 0 writes the law to store row 5 u + STEP (as s2_draw.cpp).
//   2.-4. as mstep_reader.cpp (embedding row into in0, logits rows, core 0's draft / me_all writes).
// Every core computes the tokens itself: the law costs a few us per user and runs while the writer streams the head.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>
#include "s2_common.hpp"
#include "fstep_common.hpp"

static inline float as_f(uint32_t b) {
    union {
        uint32_t u;
        float f;
    } c;
    c.u = b;
    return c.f;
}

void kernel_main() {
    constexpr uint32_t cb_in0 = get_compile_time_arg_val(0);
    constexpr uint32_t cb_lg = get_compile_time_arg_val(1);
    constexpr uint32_t cb_scr = get_compile_time_arg_val(2);
    constexpr uint32_t U = get_compile_time_arg_val(3);
    constexpr uint32_t SHARD = get_compile_time_arg_val(4);
    constexpr uint32_t COLS = get_compile_time_arg_val(5);
    constexpr uint32_t MODE = get_compile_time_arg_val(6);
    constexpr uint32_t EMB_PAGE = get_compile_time_arg_val(7);
    constexpr uint32_t ROW = get_compile_time_arg_val(8);
    constexpr uint32_t T = get_compile_time_arg_val(9);
    constexpr uint32_t STEP = get_compile_time_arg_val(10);  // draft index the token select draws (MODE 1 / 2)
    constexpr uint32_t PSLOT = get_compile_time_arg_val(11);
    constexpr uint32_t SSLOT = get_compile_time_arg_val(12);
    constexpr uint32_t CB_SUM = get_compile_time_arg_val(13);
    constexpr uint32_t CB_PART = get_compile_time_arg_val(14);
    constexpr uint32_t S_RD = get_compile_time_arg_val(15);  // part-CB slot of this reader's half scan
    constexpr uint32_t BB = get_compile_time_arg_val(16);    // bytes per part-CB slot
    constexpr uint32_t DBG =
        get_compile_time_arg_val(17);  // timing breakdown only: 1 = no law (draws as greedy), 2 = no candidates
    constexpr auto s_args = TensorAccessorArgs<18>();
    constexpr auto e_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr auto l_args = TensorAccessorArgs<e_args.next_compile_time_args_offset()>();
    constexpr auto m_args = TensorAccessorArgs<l_args.next_compile_time_args_offset()>();
    constexpr auto d_args = TensorAccessorArgs<m_args.next_compile_time_args_offset()>();
    constexpr auto p_args = TensorAccessorArgs<d_args.next_compile_time_args_offset()>();
    constexpr auto st_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    static_assert(U >= 1 && U <= 16 && EMB_PAGE == 512 && T <= 32 && COLS == s2::NCOL && STEP < 5);
    constexpr uint32_t KT = EMB_PAGE / 64;
    // scratch (bytes): step tiles (2 COLS tiles x faces 0 / 1, U rows of 64 B) | token words | embedding rows |
    // zero-fixed rows | 1024 B zeros | parameter rows | store row | law
    constexpr uint32_t FB = U * 64;  // one face's U rows
    constexpr uint32_t OFF_P = 0;
    constexpr uint32_t OFF_T = OFF_P + 2 * COLS * 2 * FB;
    constexpr uint32_t OFF_E = OFF_T + U * 64;
    constexpr uint32_t OFF_C = OFF_E + U * EMB_PAGE;
    constexpr uint32_t OFF_Z = OFF_C + U * EMB_PAGE;
    constexpr uint32_t OFF_PAR = OFF_Z + 1024;
    constexpr uint32_t OFF_ST = OFF_PAR + U * PSLOT;
    constexpr uint32_t OFF_LAW = OFF_ST + SSLOT;
    constexpr uint32_t OFF_PUB =
        OFF_LAW + 320;  // a leader's published token (64 B) | remote reads of the leaders' flags / tokens
    constexpr uint32_t OFF_RX = OFF_PUB + 64;

    const uint32_t n0 = get_arg_val<uint32_t>(0);
    const uint32_t nt = get_arg_val<uint32_t>(1);
    const uint32_t core0 = get_arg_val<uint32_t>(2);
    const uint32_t row0 = get_arg_val<uint32_t>(3);
    const uint32_t drow0 = get_arg_val<uint32_t>(4);
    const uint32_t cidx =
        get_arg_val<uint32_t>(5);  // this core's index: core u < U draws user u (MODE 2: the core's user)
    // args 6 .. 6 + 2U: NoC x / y of the leader cores 0 .. U-1

    Noc noc;
    const auto s_acc = MODE == 0 ? TensorAccessor(s_args, get_common_arg_val<uint32_t>(0))
                                 : TensorAccessor(s_args, get_common_arg_val<uint32_t>(0), 4096);
    const auto e_acc = TensorAccessor(e_args, get_common_arg_val<uint32_t>(1), EMB_PAGE);
    const auto l_acc = TensorAccessor(l_args, get_common_arg_val<uint32_t>(2), ROW);
    const auto m_acc = TensorAccessor(m_args, get_common_arg_val<uint32_t>(3), 2048);
    const auto d_acc = TensorAccessor(d_args, get_common_arg_val<uint32_t>(4));
    const auto p_acc = TensorAccessor(p_args, get_common_arg_val<uint32_t>(5), PSLOT);
    const auto st_acc = TensorAccessor(st_args, get_common_arg_val<uint32_t>(6), SSLOT);
    experimental::CB scr(cb_scr), in0(cb_in0), lg(cb_lg);
    scr.reserve_back(1);
    const uint32_t sbase = scr.get_write_ptr();
    volatile tt_l1_ptr uint32_t* sw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sbase);

    uint32_t in0_base = 0;
    if constexpr (MODE != 2) {
        in0.reserve_back(KT);
        in0_base = in0.get_write_ptr();
        noc.async_write_zeros(in0, KT * 2048, {.offset_bytes = 0});
        if (core0) {
            noc.async_write_zeros(scr, 1024, {.offset_bytes = OFF_Z});
        }
    }

    // 1. tokens
    if constexpr (MODE == 0) {
        for (uint32_t u = 0; u < U; ++u) {
            noc.async_read(s_acc, scr, 4, {.page_id = u, .offset_bytes = 0}, {.offset_bytes = OFF_T + u * 64});
        }
        noc.async_read_barrier();
    } else {
        for (uint32_t t = 0; t < 2 * COLS; ++t) {
            noc.async_read(s_acc, scr, FB, {.page_id = t, .offset_bytes = 0}, {.offset_bytes = OFF_P + (2 * t) * FB});
            noc.async_read(
                s_acc, scr, FB, {.page_id = t, .offset_bytes = 1024}, {.offset_bytes = OFF_P + (2 * t + 1) * FB});
        }
        for (uint32_t u = 0; u < U; ++u) {
            noc.async_read(p_acc, scr, PSLOT, {.page_id = u, .offset_bytes = 0}, {.offset_bytes = OFF_PAR + u * PSLOT});
        }
        noc.async_read_barrier();
        // greedy users: every core takes the argmax rule; a sampled user u: core u draws (law + store row) and
        // publishes the token (word at OFF_PUB, then its semaphore 2 = 1); the other cores read it once the flag is set
        // (MODE 2: one core per user)
        uint32_t need = 0;  // sampled users whose token comes from another core
        for (uint32_t u = 0; u < U; ++u) {
            if constexpr (MODE == 2) {
                if (u != cidx) {
                    continue;
                }
            }
            const uint32_t* par = reinterpret_cast<const uint32_t*>(sbase + OFF_PAR + u * PSLOT);
            if (par[s2::P_DRAFT] == 0 || (DBG & 1)) {
                uint32_t best = 0;
                float bv = as_f(sw[(OFF_P + u * 64) / 4]);
                for (uint32_t c = 1; c < COLS; ++c) {
                    const float v = as_f(sw[(OFF_P + (2 * (2 * c)) * FB + u * 64) / 4]);
                    if (v > bv) {  // strictly greater: the lowest column wins ties (pair_select.cpp)
                        bv = v;
                        best = c;
                    }
                }
                const uint32_t il = (uint32_t)as_f(sw[(OFF_P + (2 * (2 * best + 1)) * FB + u * 64) / 4]);
                sw[(OFF_T + u * 64) / 4] = best * SHARD + il;
            } else if (u != cidx) {
                need |= 1u << u;
            } else {
                // face 1 row u of column c's value tile (2c) / id tile (2c + 1): 32 halfwords each
                const uint16_t* fv = reinterpret_cast<const uint16_t*>(sbase + OFF_P + u * 64);
                s2::Law& L = *reinterpret_cast<s2::Law*>(sbase + OFF_LAW);
                s2::make_law_g(
                    [&](uint32_t c, uint32_t h) -> uint32_t { return fv[((2 * (2 * c) + 1) * FB) / 2 + h]; },
                    [&](uint32_t c, uint32_t h) -> uint32_t { return fv[((2 * (2 * c + 1) + 1) * FB) / 2 + h]; },
                    par[s2::P_INVT],
                    par[s2::P_TOPP],
                    par[s2::P_TOPK],
                    L);
                const uint32_t tok = L.id[s2::draw(L.w, L.k, par[s2::P_DQ + STEP])];
                sw[(OFF_T + u * 64) / 4] = tok;
                if constexpr (MODE == 1) {
                    sw[OFF_PUB / 4] = tok;
                    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)) = 1;
                }
                uint32_t* row = reinterpret_cast<uint32_t*>(sbase + OFF_ST);
                for (uint32_t i = 0; i < s2::ST_W; ++i) {
                    row[i] = 0;
                }
                for (uint32_t i = 0; i < L.k; ++i) {
                    row[s2::ST_IDS + i] = L.id[i];
                    row[s2::ST_WTS + i] = L.w[i];
                }
                row[s2::ST_TOK] = tok;
                row[s2::ST_K] = L.k;
                noc.async_write(
                    scr, st_acc, s2::ST_W * 4, {.offset_bytes = OFF_ST}, {.page_id = u * 5 + STEP, .offset_bytes = 0});
            }
        }
        if constexpr (MODE == 1) {
            // leaders' tokens: poll each one's semaphore 2 (set once its token word is in L1), then read the word
            const uint32_t sem2 = get_semaphore(2);
            volatile tt_l1_ptr uint32_t* rx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sbase + OFF_RX);
            for (uint32_t u = 0; u < U; ++u) {
                if (!(need & (1u << u))) {
                    continue;
                }
                const uint32_t lx = get_arg_val<uint32_t>(6 + 2 * u), ly = get_arg_val<uint32_t>(7 + 2 * u);
                do {
                    noc_async_read(get_noc_addr(lx, ly, sem2), sbase + OFF_RX, 4);
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                } while (rx[0] != 1);
                noc_async_read(get_noc_addr(lx, ly, sbase + OFF_PUB), sbase + OFF_RX + 16, 4);
                noc_async_read_barrier();
                invalidate_l1_cache();
                sw[(OFF_T + u * 64) / 4] = rx[4];
            }
        }
    }
    if constexpr (MODE == 2) {
        noc.async_write(
            scr, d_acc, 4, {.offset_bytes = OFF_T + cidx * 64}, {.page_id = drow0 + cidx, .offset_bytes = 0});
        noc.async_write_barrier();
        return;
    }

    // 2. embedding rows -> in0 rows u (+0.0 for either zero)
    for (uint32_t u = 0; u < U; ++u) {
        noc.async_read(
            e_acc,
            scr,
            EMB_PAGE,
            {.page_id = sw[(OFF_T + u * 64) / 4], .offset_bytes = 0},
            {.offset_bytes = OFF_E + u * EMB_PAGE});
    }
    noc.async_read_barrier();
    noc.write_zeros_l1_barrier();
    volatile tt_l1_ptr uint32_t* iw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(in0_base);
    for (uint32_t u = 0; u < U; ++u) {
        volatile tt_l1_ptr uint32_t* src = sw + (OFF_E + u * EMB_PAGE) / 4;
        volatile tt_l1_ptr uint32_t* can = sw + (OFF_C + u * EMB_PAGE) / 4;
        for (uint32_t i = 0; i < EMB_PAGE / 4; ++i) {
            const uint32_t x = src[i];
            can[i] = ((x & 0x7FFF0000u) ? (x & 0xFFFF0000u) : 0u) | ((x & 0x7FFFu) ? (x & 0xFFFFu) : 0u);
        }
        for (uint32_t k = 0; k < KT; ++k) {
            volatile tt_l1_ptr uint32_t* d0 = iw + (k * 2048 + u * 32) / 4;
            volatile tt_l1_ptr uint32_t* d1 = iw + (k * 2048 + 512 + u * 32) / 4;
            for (uint32_t w = 0; w < 8; ++w) {
                d0[w] = can[k * 16 + w];
                d1[w] = can[k * 16 + 8 + w];
            }
        }
    }
    in0.push_back(KT);

    // 4. core 0: the draft token and the embedding row of every user row
    if (core0) {
        if constexpr (MODE == 1) {
            for (uint32_t u = 0; u < U; ++u) {
                noc.async_write(
                    scr, d_acc, 4, {.offset_bytes = OFF_T + u * 64}, {.page_id = drow0 + u, .offset_bytes = 0});
            }
        }
        for (uint32_t u = 0; u < U; ++u) {
            const uint32_t r = row0 + u;
            const uint32_t own = ((r >> 4) << 10) + ((r & 15) << 5);
            for (uint32_t k = 0; k < KT; ++k) {
                noc.async_write(
                    scr,
                    m_acc,
                    32,
                    {.offset_bytes = OFF_C + u * EMB_PAGE + k * 64},
                    {.page_id = k, .offset_bytes = own});
                noc.async_write(
                    scr,
                    m_acc,
                    32,
                    {.offset_bytes = OFF_C + u * EMB_PAGE + k * 64 + 32},
                    {.page_id = k, .offset_bytes = own + 512});
            }
        }
        if constexpr (MODE == 0) {
            for (uint32_t k = 0; k < KT; ++k) {
                for (uint32_t h = 0; h < 2; ++h) {
                    const uint32_t lo = T > 16 * h ? (T - 16 * h < 16 ? T - 16 * h : 16) : 0;
                    if (lo == 16) {
                        continue;
                    }
                    for (uint32_t f = 2 * h; f < 2 * h + 2; ++f) {
                        noc.async_write(
                            scr,
                            m_acc,
                            (16 - lo) * 32,
                            {.offset_bytes = OFF_Z},
                            {.page_id = k, .offset_bytes = f * 512 + lo * 32});
                    }
                }
            }
        }
    }

    // 3. logits rows at their tile positions
    lg.reserve_back(nt);
    for (uint32_t n = 0; n < nt; ++n) {
        const uint32_t col = (n0 + n) * 32;
        for (uint32_t u = 0; u < U; ++u) {
            noc.async_read(
                l_acc, lg, 64, {.page_id = row0 + u, .offset_bytes = col * 4}, {.offset_bytes = n * 4096 + u * 64});
            noc.async_read(
                l_acc,
                lg,
                64,
                {.page_id = row0 + u, .offset_bytes = col * 4 + 64},
                {.offset_bytes = n * 4096 + 1024 + u * 64});
        }
    }
    noc.async_read_barrier();
    lg.push_back(nt);

    // 5. scan of the second half of the column tiles (fstep_writer.cpp scans the first half and merges both)
    {
        experimental::CB sum(CB_SUM), part(CB_PART);
        const uint32_t half = nt - nt / 2;
        fstep::Scan<U> sc;
        sc.init();
        const uint32_t base = sum.get_read_ptr();
        for (uint32_t n = half; n < nt; ++n) {
            sum.wait_front(n + 1);
            sc.template tile<DBG>(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + n * 4096), (n0 + n) * 32);
        }
        sc.finish(reinterpret_cast<uint32_t*>(part.get_write_ptr() + S_RD * BB));
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3)) = 1;
    }
    noc.async_write_barrier();
}
