// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Drafter markov step as one program (DSV41_DRAFT_MCHAIN), reader (NCRISC). Every core of the step owns nt column
// tiles [n0, n0 + nt) of this chip's vocabulary shard for all U user rows.
//   1. the token of every user row: MODE 0 (step 0) the bonus token t_u (page u of the draft input ids), MODE 1 / 2
//      the global argmax of the all-gathered (max, index) pairs of the previous step, selected exactly as
//      pair_select.cpp (float compare, lowest column wins ties, token = column * SHARD + index);
//   2. the markov-embedding row of that token (bf16 [V, 256] row-major) with every bf16 zero written as +0.0 (what
//      tilize stores), as rows u < U of the eight bf16 in0 tiles of the bias matmul (cb_in0; rows >= U are zero);
//   3. the U logits rows row0 + u of the untilized head logits (fp32 row-major), columns of tile n at row u of an
//      fp32 tile (cb_lg): the add runs on whole tiles at the positions the bias matmul gives them;
//   4. core 0 only: the token into the draft-token tensor (page drow0 + u, MODE 1 / 2) and the embedding row into
//      row row0 + u of the bf16 TILE [R, 256] markov-embedding block the confidence head reads (MODE 0 also zeroes
//      its rows T .. 31).
// MODE 2 (final select of the last draft token) runs on core 0 alone and does steps 1 and 4 (token only).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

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
    constexpr uint32_t EMB_PAGE = get_compile_time_arg_val(7);  // 512 B (256 bf16)
    constexpr uint32_t ROW = get_compile_time_arg_val(8);       // bytes of one logits row
    constexpr uint32_t T = get_compile_time_arg_val(9);  // draft rows (5 U): rows >= T of the embedding block are zero
    constexpr auto s_args = TensorAccessorArgs<10>();
    constexpr auto e_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr auto l_args = TensorAccessorArgs<e_args.next_compile_time_args_offset()>();
    constexpr auto m_args = TensorAccessorArgs<l_args.next_compile_time_args_offset()>();
    constexpr auto d_args = TensorAccessorArgs<m_args.next_compile_time_args_offset()>();
    static_assert(U >= 1 && U <= 16 && EMB_PAGE == 512 && T <= 32);
    constexpr uint32_t KT = EMB_PAGE / 64;  // K tiles of the embedding (8)
    // scratch layout (bytes): pair rows | token words (64 B each) | embedding rows | zero-fixed rows | 1024 B of zeros
    constexpr uint32_t OFF_P = 0;
    constexpr uint32_t OFF_T = OFF_P + 2 * COLS * U * 64;
    constexpr uint32_t OFF_E = OFF_T + U * 64;
    constexpr uint32_t OFF_C = OFF_E + U * EMB_PAGE;
    constexpr uint32_t OFF_Z = OFF_C + U * EMB_PAGE;

    const uint32_t n0 = get_arg_val<uint32_t>(0);
    const uint32_t nt = get_arg_val<uint32_t>(1);
    const uint32_t core0 = get_arg_val<uint32_t>(2);
    const uint32_t row0 = get_arg_val<uint32_t>(3);
    const uint32_t drow0 = get_arg_val<uint32_t>(4);

    Noc noc;
    const auto s_acc = MODE == 0 ? TensorAccessor(s_args, get_common_arg_val<uint32_t>(0))
                                 : TensorAccessor(s_args, get_common_arg_val<uint32_t>(0), 4096);
    const auto e_acc = TensorAccessor(e_args, get_common_arg_val<uint32_t>(1), EMB_PAGE);
    const auto l_acc = TensorAccessor(l_args, get_common_arg_val<uint32_t>(2), ROW);
    const auto m_acc = TensorAccessor(m_args, get_common_arg_val<uint32_t>(3), 2048);
    const auto d_acc = TensorAccessor(d_args, get_common_arg_val<uint32_t>(4));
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
        // tile t of the gathered pair row: rows 0 .. U - 1 of face 0 (64 B per row, contiguous for U <= 16), column 0 =
        // the value
        for (uint32_t t = 0; t < 2 * COLS; ++t) {
            noc.async_read(s_acc, scr, U * 64, {.page_id = t, .offset_bytes = 0}, {.offset_bytes = OFF_P + t * U * 64});
        }
        noc.async_read_barrier();
        for (uint32_t u = 0; u < U; ++u) {
            uint32_t best = 0;
            float bv = as_f(sw[(OFF_P + u * 64) / 4]);
            for (uint32_t c = 1; c < COLS; ++c) {
                const float v = as_f(sw[(OFF_P + (2 * c) * U * 64 + u * 64) / 4]);
                if (v > bv) {  // strictly greater: the lowest column wins ties
                    bv = v;
                    best = c;
                }
            }
            const uint32_t il = (uint32_t)as_f(sw[(OFF_P + (2 * best + 1) * U * 64 + u * 64) / 4]);
            sw[(OFF_T + u * 64) / 4] = best * SHARD + il;
        }
    }
    if constexpr (MODE == 2) {
        for (uint32_t u = 0; u < U; ++u) {
            noc.async_write(scr, d_acc, 4, {.offset_bytes = OFF_T + u * 64}, {.page_id = drow0 + u, .offset_bytes = 0});
        }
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
        // bf16 tile k: face 0 (rows 0..15, cols 0..15) / face 1 (cols 16..31), 32 B per face row; U <= 16 rows sit in
        // faces 0 / 1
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
            const uint32_t own = ((r >> 4) << 10) + ((r & 15) << 5);  // face (r / 16) * 2, row r % 16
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
            // rows T .. 31 (faces 2 h and 2 h + 1 hold rows 16 h .. 16 h + 15)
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
    if (core0) {
        noc.async_write_barrier();
    }
}
