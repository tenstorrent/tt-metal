// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// spec2 Stage B draft step (DSV41_SPEC2_SAMPLED, trace B2 of a sampled round), one core per user u:
// mhc_kernels/pair_select.cpp (the greedy token from the gathered (max, index) pairs, the markov-embedding row of the
// token, optional TILE copy) where the user's draft mode is 0; where it is 1 the token is drawn from the drafter law q
// (tt/spec2_stageb.law over the gathered top-32 candidates of the biased logits, the request's 1/T / top-p / top-k)
// with the step's 24-bit uniform, and the law, the token and the support size go to the store row 5 u + STEP for the
// verify of the next round. Arithmetic: s2_common.hpp == tt/spec2_stageb.py.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>
#include "s2_common.hpp"

static inline float as_f(uint32_t b) {
    union {
        uint32_t u;
        float f;
    } c;
    c.u = b;
    return c.f;
}

void kernel_main() {
    constexpr uint32_t cb_id = get_compile_time_arg_val(0);
    constexpr uint32_t SHARD = get_compile_time_arg_val(1);
    constexpr uint32_t COLS = get_compile_time_arg_val(2);
    constexpr uint32_t EMB_PAGE = get_compile_time_arg_val(3);
    constexpr uint32_t TILE_PAIRS = get_compile_time_arg_val(4);
    constexpr uint32_t STEP = get_compile_time_arg_val(5);
    constexpr uint32_t IB = get_compile_time_arg_val(6);
    constexpr uint32_t PSLOT = get_compile_time_arg_val(7);
    constexpr uint32_t SSLOT = get_compile_time_arg_val(8);
    constexpr uint32_t TILE_OUT = get_compile_time_arg_val(9);
    constexpr uint32_t NU = get_compile_time_arg_val(10);
    constexpr auto p_args = TensorAccessorArgs<11>();
    constexpr auto t_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    constexpr auto e_args = TensorAccessorArgs<t_args.next_compile_time_args_offset()>();
    constexpr auto o_args = TensorAccessorArgs<e_args.next_compile_time_args_offset()>();
    constexpr auto cv_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    constexpr auto ci_args = TensorAccessorArgs<cv_args.next_compile_time_args_offset()>();
    constexpr auto pa_args = TensorAccessorArgs<ci_args.next_compile_time_args_offset()>();
    constexpr auto st_args = TensorAccessorArgs<pa_args.next_compile_time_args_offset()>();
    constexpr auto ot_args = TensorAccessorArgs<st_args.next_compile_time_args_offset()>();
    constexpr uint32_t TILE = 4096;
    constexpr uint32_t CI_TILE = 1024 * IB;
    static_assert(STEP < 5 && NU <= 32);

    const uint32_t u = get_arg_val<uint32_t>(0);
    Noc noc;
    const auto p_acc = TensorAccessor(p_args, get_common_arg_val<uint32_t>(0), TILE);
    const auto t_acc = TensorAccessor(t_args, get_common_arg_val<uint32_t>(1), 4);
    const auto e_acc = TensorAccessor(e_args, get_common_arg_val<uint32_t>(2), EMB_PAGE);
    const auto o_acc = TensorAccessor(o_args, get_common_arg_val<uint32_t>(3), EMB_PAGE);
    const auto cv_acc = TensorAccessor(cv_args, get_common_arg_val<uint32_t>(4), 2048);
    const auto ci_acc = TensorAccessor(ci_args, get_common_arg_val<uint32_t>(5), CI_TILE);
    const auto pa_acc = TensorAccessor(pa_args, get_common_arg_val<uint32_t>(6), PSLOT);
    const auto st_acc = TensorAccessor(st_args, get_common_arg_val<uint32_t>(7), SSLOT);
    experimental::CB cb(cb_id);
    cb.reserve_back(1);
    // L1: pair rows (64 B per tile read) | token word + embedding row | TILE-out rows | zeros | par | store row | cv
    // tiles | ci tiles
    constexpr uint32_t OPAIR = 0;
    constexpr uint32_t OT = TILE_PAIRS ? 64 * 2 * COLS : 64;
    constexpr uint32_t EP64 = ((EMB_PAGE + 63) / 64) * 64;
    constexpr uint32_t OC = OT + 64 + EP64, OZ = OC + EP64;
    constexpr uint32_t OPAR = OZ + 512;
    constexpr uint32_t OST = OPAR + PSLOT;
    constexpr uint32_t OCV = OST + SSLOT;
    constexpr uint32_t OCI = OCV + s2::NCOL * 2048;
    constexpr uint32_t OLAW = OCI + s2::NCOL * CI_TILE;  // the law (kept off the small data-movement stack)
    const uint32_t base = cb.get_write_ptr();

    const uint32_t roff = ((u >> 4) << 11) + ((u & 15) << 6);
    noc.async_read(pa_acc, cb, PSLOT, {.page_id = u, .offset_bytes = 0}, {.offset_bytes = OPAR});
    if constexpr (TILE_PAIRS) {
        for (uint32_t t = 0; t < 2 * COLS; ++t) {
            noc.async_read(p_acc, cb, 64, {.page_id = t, .offset_bytes = roff}, {.offset_bytes = OPAIR + t * 64});
        }
    } else {
        noc.async_read(p_acc, cb, 64, {.page_id = 0, .offset_bytes = roff}, {.offset_bytes = OPAIR});
    }
    noc.async_read_barrier();
    volatile tt_l1_ptr uint32_t* pr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + OPAIR);
    uint32_t best = 0, il = 0;
    if constexpr (TILE_PAIRS) {
        float bv = as_f(pr[0]);
        for (uint32_t c = 1; c < COLS; ++c) {
            const float v = as_f(pr[32 * c]);
            if (v > bv) {
                bv = v;
                best = c;
            }
        }
        il = (uint32_t)as_f(pr[32 * best + 16]);
    } else {
        float bv = as_f(pr[0]);
        for (uint32_t c = 1; c < COLS; ++c) {
            const float v = as_f(pr[2 * c]);
            if (v > bv) {
                bv = v;
                best = c;
            }
        }
        il = (uint32_t)as_f(pr[2 * best + 1]);
    }
    uint32_t tok = best * SHARD + il;
    const uint32_t* par = reinterpret_cast<const uint32_t*>(base + OPAR);
    if (par[s2::P_DRAFT] != 0) {
        for (uint32_t t = 0; t < s2::NCOL; ++t) {
            noc.async_read(cv_acc, cb, 2048, {.page_id = t, .offset_bytes = 0}, {.offset_bytes = OCV + t * 2048});
            noc.async_read(ci_acc, cb, CI_TILE, {.page_id = t, .offset_bytes = 0}, {.offset_bytes = OCI + t * CI_TILE});
        }
        noc.async_read_barrier();
        s2::Law& L = *reinterpret_cast<s2::Law*>(base + OLAW);
        s2::make_law<IB>(
            reinterpret_cast<const uint16_t*>(base + OCV),
            reinterpret_cast<const uint8_t*>(base + OCI),
            u,
            par[s2::P_INVT],
            par[s2::P_TOPP],
            par[s2::P_TOPK],
            L);
        tok = L.id[s2::draw(L.w, L.k, par[s2::P_DQ + STEP])];
        uint32_t* row = reinterpret_cast<uint32_t*>(base + OST);
        for (uint32_t i = 0; i < s2::ST_W; ++i) {
            row[i] = 0;
        }
        for (uint32_t i = 0; i < L.k; ++i) {
            row[s2::ST_IDS + i] = L.id[i];
            row[s2::ST_WTS + i] = L.w[i];
        }
        row[s2::ST_TOK] = tok;
        row[s2::ST_K] = L.k;
        noc.async_write(cb, st_acc, s2::ST_W * 4, {.offset_bytes = OST}, {.page_id = u * 5 + STEP, .offset_bytes = 0});
    }
    volatile tt_l1_ptr uint32_t* ot = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + OT);
    ot[0] = tok;
    noc.async_read(e_acc, cb, EMB_PAGE, {.page_id = tok, .offset_bytes = 0}, {.offset_bytes = OT + 64});
    noc.async_write(cb, t_acc, 4, {.offset_bytes = OT}, {.page_id = u, .offset_bytes = 0});
    noc.async_read_barrier();
    noc.async_write(cb, o_acc, EMB_PAGE, {.offset_bytes = OT + 64}, {.page_id = u, .offset_bytes = 0});
    if constexpr (TILE_OUT) {
        noc.async_write_zeros(cb, 512, {.offset_bytes = OZ});
        volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + OT + 64);
        volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + OC);
        for (uint32_t i = 0; i < EMB_PAGE / 4; ++i) {
            const uint32_t x = src[i];
            dst[i] = ((x & 0x7FFF0000u) ? (x & 0xFFFF0000u) : 0u) | ((x & 0x7FFFu) ? (x & 0xFFFFu) : 0u);
        }
        noc.write_zeros_l1_barrier();
        const auto t_out = TensorAccessor(ot_args, get_common_arg_val<uint32_t>(8), 2048);
        constexpr uint32_t NT = EMB_PAGE / 64;
        const uint32_t own = ((u >> 4) << 10) + ((u & 15) << 5);
        for (uint32_t c = 0; c < NT; ++c) {
            noc.async_write(cb, t_out, 32, {.offset_bytes = OC + c * 64}, {.page_id = c, .offset_bytes = own});
            noc.async_write(
                cb, t_out, 32, {.offset_bytes = OC + c * 64 + 32}, {.page_id = c, .offset_bytes = own + 512});
        }
        for (uint32_t c = u; c < NT; c += NU) {
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t lo = NU > 16 * h ? (NU - 16 * h < 16 ? NU - 16 * h : 16) : 0;
                if (lo == 16) {
                    continue;
                }
                for (uint32_t f = 2 * h; f < 2 * h + 2; ++f) {
                    noc.async_write(
                        cb,
                        t_out,
                        (16 - lo) * 32,
                        {.offset_bytes = OZ},
                        {.page_id = c, .offset_bytes = f * 512 + lo * 32});
                }
            }
        }
    }
    noc.async_write_barrier();
}
