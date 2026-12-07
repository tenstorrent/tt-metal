// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// qmk stage "ple" (tt/mk/ple_stage.py; contract: doc/MK_DESIGN.md "PLE stage"), data-movement part:
//   ple_ids    (BRISC + NCRISC of the "pl" cores, users split over them): decode state row (TOK, CTX0, CTX1) ->
//              hashed n-gram rows of this chip's 4 heads (reference/model.py ngram_ids for one token: sh0 = TOK,
//              sh1 = CTX1, sh2 = CTX1 == EOS ? EOS : CTX0; mixed = XOR_j sh_j * mul_j (< 2^63: no wrap); row =
//              mixed % size_h) -> the 4 table rows (bf16 [128] each, row-major DRAM, page = row) -> row u of the
//              local embedding x buffer [TR, 512] (tile layout) on the producer; + 1 on the producer's IN_SEM per
//              RISC call
//   ple_unpack (BRISC of the producer): the all-gathered embedding (packed all-reduce result, far_stage ArOut layout)
//              -> the [TR, 2048] tile-layout x buffer of the projection, + 1 on the producer's OUT_SEM
#pragma once

#include <cstdint>

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
namespace ple {
constexpr uint32_t S_TOK = 0, S_CTX0 = 2, S_CTX1 = 3, S_WORDS = 16;  // head_stage.py STATE_*
}

// C: B, TR, NCORE (pl cores), EOS, MUL0_LO/HI, MUL1_LO/HI, MUL2_LO/HI, IN_SEM (producer), SCR (scratch CB), CT (state
// accessor, then the 4 table-slot accessors), RT.
// runtime args at RT: core rank, state address, table slot addresses [4], xl (local x buffer on the producer),
// producer noc x, y, dbg (rows [32][4] u32 on this core), then (chip-dependent) n-gram order (2 / 3), the 4 head sizes
// C::BFP8 (table in bfp8, tools/ple_bfp8.py): the 4 slot tensors hold the codes (page = one row of 128 bytes: sign << 7
// | |q|), 4 more accessors (CT, after the slots) and addresses (RT + 15 .. 18) the exponents (page = 64 bytes = 8 rows
// x 8 block exponents); each row is decoded to bf16 here (exact: |q| < 2^7)
#if !defined(PLE_BFP8_LUT)
#define PLE_BFP8_LUT
namespace ple {
// |q| -> p << 7 | mantissa (p = msb of |q|); the decode adds (eb - 6) << 7 (tools/ple_bfp8.py lut_bf16)
FORCE_INLINE uint32_t bfp8_lut(uint32_t q) {
    uint32_t p = 0;
    p += (q >> 1) != 0;
    p += (q >> 2) != 0;
    p += (q >> 3) != 0;
    p += (q >> 4) != 0;
    p += (q >> 5) != 0;
    p += (q >> 6) != 0;
    return (p << 7) | ((q << (7 - p)) & 0x7F);
}
// one 128-wide row: codes (128 B) + its 8 block exponents -> 128 bf16 (256 B); lut in the RISC's local memory
FORCE_INLINE void bfp8_row(const uint16_t* lut, uint32_t codes, uint32_t exps, uint32_t out) {
    volatile uint32_t* cw = reinterpret_cast<volatile uint32_t*>(codes);
    volatile uint32_t* ew = reinterpret_cast<volatile uint32_t*>(exps);
    volatile uint32_t* ow = reinterpret_cast<volatile uint32_t*>(out);
    const uint32_t e4[2] = {ew[0], ew[1]};
    for (uint32_t g = 0; g < 8; ++g) {
        const uint32_t ea = (((e4[g >> 2] >> ((g & 3) * 8)) & 0xFF) - 6) << 7;
        for (uint32_t w = 0; w < 4; ++w) {
            const uint32_t word = cw[g * 4 + w];
            uint32_t v[4];
            for (uint32_t k = 0; k < 4; ++k) {
                const uint32_t b = (word >> (8 * k)) & 0xFF, q = b & 0x7F;
                v[k] = q ? ((lut[q] + ea) | ((b & 0x80) << 8)) : 0;
            }
            ow[g * 8 + w * 2] = v[0] | (v[1] << 16);
            ow[g * 8 + w * 2 + 1] = v[2] | (v[3] << 16);
        }
    }
}
}  // namespace ple
#endif
template <class C>
FORCE_INLINE void ple_ids() {
#if defined(COMPILE_FOR_BRISC)
    constexpr uint32_t R = 0;
#else
    constexpr uint32_t R = 1;
#endif
    const uint32_t rank = get_arg_val<uint32_t>(C::RT + 0);
    const uint32_t xl = get_arg_val<uint32_t>(C::RT + 6);
    const uint32_t px = get_arg_val<uint32_t>(C::RT + 7), py = get_arg_val<uint32_t>(C::RT + 8);
    volatile uint32_t* dbg = reinterpret_cast<volatile uint32_t*>(get_arg_val<uint32_t>(C::RT + 9));
    const uint32_t ngram = get_arg_val<uint32_t>(C::RT + 10);
    const uint64_t size0 = get_arg_val<uint32_t>(C::RT + 11), size1 = get_arg_val<uint32_t>(C::RT + 12);
    const uint64_t size2 = get_arg_val<uint32_t>(C::RT + 13), size3 = get_arg_val<uint32_t>(C::RT + 14);
    constexpr auto sargs = TensorAccessorArgs<C::CT>();
    const auto st = TensorAccessor(sargs, get_arg_val<uint32_t>(C::RT + 1), ple::S_WORDS * 4);
    constexpr auto a0 = TensorAccessorArgs<sargs.next_compile_time_args_offset()>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
    constexpr auto a2 = TensorAccessorArgs<a1.next_compile_time_args_offset()>();
    constexpr auto a3 = TensorAccessorArgs<a2.next_compile_time_args_offset()>();
    constexpr uint32_t PB = C::BFP8 ? 128 : 256;  // table page: one row
    const auto t0 = TensorAccessor(a0, get_arg_val<uint32_t>(C::RT + 2), PB);
    const auto t1 = TensorAccessor(a1, get_arg_val<uint32_t>(C::RT + 3), PB);
    const auto t2 = TensorAccessor(a2, get_arg_val<uint32_t>(C::RT + 4), PB);
    const auto t3 = TensorAccessor(a3, get_arg_val<uint32_t>(C::RT + 5), PB);
    [[maybe_unused]] uint16_t lut[C::BFP8 ? 128 : 1];
    if constexpr (C::BFP8) {
        for (uint32_t q = 0; q < 128; ++q) {
            lut[q] = ple::bfp8_lut(q);
        }
    }
    const uint32_t scr = ((get_write_ptr(C::SCR) + 63) & ~63u) + R * 2048;  // state row (64 B), table rows at 1024
    volatile uint32_t* srow = reinterpret_cast<volatile uint32_t*>(scr);
    const uint32_t rows = scr + 1024;
    constexpr uint64_t MUL0 = (static_cast<uint64_t>(C::MUL0_HI) << 32) | C::MUL0_LO;
    constexpr uint64_t MUL1 = (static_cast<uint64_t>(C::MUL1_HI) << 32) | C::MUL1_LO;
    constexpr uint64_t MUL2 = (static_cast<uint64_t>(C::MUL2_HI) << 32) | C::MUL2_LO;
    constexpr uint32_t XTB = C::TR * 32 * 2;
    for (uint32_t u = 2 * rank + R; u < C::B; u += 2 * C::NCORE) {
        noc_async_writes_flushed();  // the previous user's rows left the scratch
        noc_async_read_page(u, st, scr);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const uint32_t tok = srow[ple::S_TOK], c0 = srow[ple::S_CTX0], c1 = srow[ple::S_CTX1];
        const uint32_t sh2 = c1 == C::EOS ? C::EOS : c0;
        uint64_t mixed = (static_cast<uint64_t>(tok) * MUL0) ^ (static_cast<uint64_t>(c1) * MUL1);
        if (ngram == 3) {
            mixed ^= static_cast<uint64_t>(sh2) * MUL2;
        }
        const uint32_t r0 = static_cast<uint32_t>(mixed % size0), r1 = static_cast<uint32_t>(mixed % size1);
        const uint32_t r2 = static_cast<uint32_t>(mixed % size2), r3 = static_cast<uint32_t>(mixed % size3);
        dbg[4 * u + 0] = r0;
        dbg[4 * u + 1] = r1;
        dbg[4 * u + 2] = r2;
        dbg[4 * u + 3] = r3;
        if constexpr (C::BFP8) {
            // codes at scr + 128 (4 x 128 B), exponent pages at scr + 640 (4 x 64 B), decoded rows at scr + 1024
            const uint32_t cs = scr + 128, es = scr + 640;
            constexpr auto e0a = TensorAccessorArgs<a3.next_compile_time_args_offset()>();
            constexpr auto e1a = TensorAccessorArgs<e0a.next_compile_time_args_offset()>();
            constexpr auto e2a = TensorAccessorArgs<e1a.next_compile_time_args_offset()>();
            constexpr auto e3a = TensorAccessorArgs<e2a.next_compile_time_args_offset()>();
            const auto e0 = TensorAccessor(e0a, get_arg_val<uint32_t>(C::RT + 15), 64);
            const auto e1 = TensorAccessor(e1a, get_arg_val<uint32_t>(C::RT + 16), 64);
            const auto e2 = TensorAccessor(e2a, get_arg_val<uint32_t>(C::RT + 17), 64);
            const auto e3 = TensorAccessor(e3a, get_arg_val<uint32_t>(C::RT + 18), 64);
            noc_async_read_page(r0, t0, cs);
            noc_async_read_page(r1, t1, cs + 128);
            noc_async_read_page(r2, t2, cs + 256);
            noc_async_read_page(r3, t3, cs + 384);
            noc_async_read_page(r0 >> 3, e0, es);
            noc_async_read_page(r1 >> 3, e1, es + 64);
            noc_async_read_page(r2 >> 3, e2, es + 128);
            noc_async_read_page(r3 >> 3, e3, es + 192);
            noc_async_read_barrier();
            invalidate_l1_cache();
            ple::bfp8_row(lut, cs, es + (r0 & 7) * 8, rows);
            ple::bfp8_row(lut, cs + 128, es + 64 + (r1 & 7) * 8, rows + 256);
            ple::bfp8_row(lut, cs + 256, es + 128 + (r2 & 7) * 8, rows + 512);
            ple::bfp8_row(lut, cs + 384, es + 192 + (r3 & 7) * 8, rows + 768);
        } else {
            noc_async_read_page(r0, t0, rows);
            noc_async_read_page(r1, t1, rows + 256);
            noc_async_read_page(r2, t2, rows + 512);
            noc_async_read_page(r3, t3, rows + 768);
            noc_async_read_barrier();
        }
        // column j of the 512 (slot j / 128): run q (16 columns) -> tile q / 2, face (u / 16) * 2 + q % 2
        for (uint32_t q = 0; q < 32; ++q) {
            const uint32_t face = (u >> 4) * 2 + (q & 1);
            const uint32_t dst = xl + (q >> 1) * XTB + (face * (C::TR < 16 ? C::TR * 16 : 256) + (u & 15) * 16) * 2;
            noc_async_write(rows + q * 32, get_noc_addr(px, py, dst), 32);
        }
    }
    noc_async_write_barrier();
    qmk::sem_inc(px, py, C::IN_SEM);
    noc_async_write_barrier();
    qmk::mark(C::MARK);
}

// C: TR, BROWS, RES_SEM, RES_TARGET, OUT_SEM. runtime args at RT: abuf (packed), xe ([TR, 2048] tiles), my noc x, y
#if defined(COMPILE_FOR_BRISC)
template <class C>
FORCE_INLINE void ple_unpack() {
    const uint32_t abuf = get_arg_val<uint32_t>(C::RT + 0), xe = get_arg_val<uint32_t>(C::RT + 1);
    qmk::sem_wait_ge(C::RES_SEM, C::RES_TARGET);
    invalidate_l1_cache();
    // copies through the NoC (the DM RISCs' L1 loads cost ~25 cycles each: a word loop took 137 us at B = 16)
    const uint32_t mx = get_arg_val<uint32_t>(C::RT + 2), my = get_arg_val<uint32_t>(C::RT + 3);
    if constexpr (C::BROWS >= 32 || C::BROWS == C::TR) {  // identical layouts
        noc_async_read(get_noc_addr(mx, my, abuf), xe, 64 * C::TR * 64);
        noc_async_read_barrier();
    } else {
        // (tile n, face f): BROWS rows of 32 B, contiguous on both sides
        for (uint32_t n = 0; n < 64; ++n) {
            for (uint32_t f = 0; f < 2; ++f) {
                noc_async_read(
                    get_noc_addr(mx, my, abuf + n * 64 * C::BROWS + f * C::BROWS * 32),
                    xe + n * C::TR * 64 + f * C::TR * 32,
                    C::BROWS * 32);
            }
        }
        noc_async_read_barrier();
    }
    qmk::sem_inc(get_arg_val<uint32_t>(C::RT + 2), get_arg_val<uint32_t>(C::RT + 3), C::OUT_SEM);
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    qmk::mark(C::MARK);
}
#endif

// ---------------------------------------------------------------------------------------------------------------------
// ple_glue (BRISC + NCRISC of the NW glue workers; integer math, the DM RISCs have no FPU): worker w owns key column
// tiles [w KT, w KT + KT) (branch b = w KT / 64, never crossing a branch; WPB = 64 / KT workers per branch, w % WPB
// its index in the branch) and the matching value tiles; RISC R the half [R KT / 2, (R + 1) KT / 2). Formats: F24 =
// int32 x 2^24; per-user partial sums in int64 (A = sum k^2 with k at 2^16; D = sum k (r (1 + wk)(1 + wq)) at 2^36;
// Q = sum r^2, V = sum v^2 at 2^40); products by a constant via mulh (one instruction) where the format allows. Per
// user u:
//   phase 1: r of its channels (NoC reads from the r cores, flat layout) -> record (A, D, Q, V) -> the inbox of the
//            user's aggregator for branch b: worker b WPB + u % WPB (BRISC); branch-0 workers also send theirs to
//            the other 3 branches' aggregators (V is the norm of the one value vector, owned by branch 0)
//   aggregate (BRISC of worker b WPB + u % WPB, fp32 in software, once per (user, branch)): gate = D rsqrt(A/H +
//            eps) rsqrt(Q/H + eps) / sqrt(H), signed sqrt, s = sigmoid(gate), a = s rsqrt(s^2 V / H + eps) ->
//            (s Q31, a Q20) to the res buffer of the branch's WPB workers, + 1 on their RES_SEM (target B)
//   phase 3: g = v s; gvn = v (1 + wc) a; conv = w0 h[t-9] + w1 h[t-6] + w2 h[t-3] + w3 gvn (F24 ring of 9 per user
//            in DRAM, slot = position % 9); silu via a 2049-entry sigmoid table on [-16, 16] (step 1/64, Q31, linear
//            interpolation); r += g + silu(conv) (F24 when |r| < 64, else at 2^40), rounded to fp32; h[t] = gvn
namespace ple {
FORCE_INLINE float f_of(uint32_t b) { return __builtin_bit_cast(float, b); }
FORCE_INLINE uint32_t b_of(float f) { return __builtin_bit_cast(uint32_t, f); }
FORCE_INLINE float fexp(float x) {
    if (x < -87.0f) {
        return 0.0f;
    }
    if (x > 88.0f) {
        x = 88.0f;
    }
    const float t = x * 1.4426950408889634f;
    const int32_t n = static_cast<int32_t>(t < 0.0f ? t - 0.5f : t + 0.5f);
    const float nf = static_cast<float>(n);
    const float f = (x - nf * 0.693359375f) + nf * 2.12194440e-4f;  // Cody-Waite ln 2
    const float p =
        1.0f +
        f * (1.0f + f * (0.5f + f * (0.16666667f + f * (0.041666668f + f * (0.008333334f + f * 0.0013888889f)))));
    return f_of(b_of(p) + (static_cast<uint32_t>(n) << 23));
}
FORCE_INLINE float frsqrt(float x) {  // x > 0; 2 Newton steps from the bit trick: relative error < 5e-6
    float y = f_of(0x5F3759DFu - (b_of(x) >> 1));
    const float h = 0.5f * x;
    y = y * (1.5f - h * y * y);
    y = y * (1.5f - h * y * y);
    return y;
}
// fp32 bits -> round(value x 2^S), 32-bit only (S <= 24; |value| x 2^S >= 2^31 saturates, < 2^-1 -> 0)
FORCE_INLINE int32_t q32(uint32_t b, int32_t S) {
    const int32_t sh = static_cast<int32_t>((b >> 23) & 0xFF) - 150 + S;
    const uint32_t m = (b & 0x7FFFFFu) | 0x800000u;
    uint32_t v;
    if (sh >= 0) {
        v = sh > 7 ? 0x7FFFFFFFu : (m << sh);
    } else if (sh > -25) {
        v = (m + (1u << (-sh - 1))) >> (-sh);
    } else {
        v = 0;
    }
    return (b & 0x80000000u) ? -static_cast<int32_t>(v) : static_cast<int32_t>(v);
}
// fp32 bits -> round(value x 2^S) as int64 (|value| x 2^S < 2^62)
FORCE_INLINE int64_t q64(uint32_t b, int32_t S) {
    const int32_t e = static_cast<int32_t>((b >> 23) & 0xFF);
    if (e == 0) {
        return 0;
    }
    const uint64_t m = (b & 0x7FFFFFu) | 0x800000u;
    const int32_t sh = e - 150 + S;
    uint64_t v;
    if (sh >= 0) {
        v = sh > 38 ? (1ull << 62) : (m << sh);
    } else if (sh > -26) {
        v = (m + (1ull << (-sh - 1))) >> (-sh);
    } else {
        v = 0;
    }
    return (b & 0x80000000u) ? -static_cast<int64_t>(v) : static_cast<int64_t>(v);
}
FORCE_INLINE uint32_t clz32(uint32_t x) {  // x != 0
    uint32_t n = 0;
    if (!(x & 0xFFFF0000u)) {
        n += 16;
        x <<= 16;
    }
    if (!(x & 0xFF000000u)) {
        n += 8;
        x <<= 8;
    }
    if (!(x & 0xF0000000u)) {
        n += 4;
        x <<= 4;
    }
    if (!(x & 0xC0000000u)) {
        n += 2;
        x <<= 2;
    }
    if (!(x & 0x80000000u)) {
        n += 1;
    }
    return n;
}
// int32 x 2^-S -> fp32 bits (round half up on the magnitude)
FORCE_INLINE uint32_t f32q(int32_t x, int32_t S) {
    if (x == 0) {
        return 0;
    }
    const uint32_t sign = x < 0 ? 0x80000000u : 0;
    const uint32_t u = x < 0 ? static_cast<uint32_t>(-x) : static_cast<uint32_t>(x);
    int32_t n = 31 - static_cast<int32_t>(clz32(u));
    uint32_t m;
    if (n > 23) {
        m = (u >> (n - 24)) + 1;  // 25 bits, + half ulp
        m >>= 1;
        if (m == (1u << 24)) {
            m >>= 1;
            ++n;
        }
    } else {
        m = u << (23 - n);
    }
    const int32_t ex = n - S + 127;
    if (ex <= 0) {
        return sign;
    }
    return sign | (static_cast<uint32_t>(ex) << 23) | (m & 0x7FFFFFu);
}
// int64 x 2^-S -> fp32 bits (round half up on the magnitude)
FORCE_INLINE uint32_t f64q(int64_t x, int32_t S) {
    if (x == 0) {
        return 0;
    }
    const uint32_t sign = x < 0 ? 0x80000000u : 0;
    const uint64_t u = x < 0 ? static_cast<uint64_t>(-x) : static_cast<uint64_t>(x);
    const uint32_t hi = static_cast<uint32_t>(u >> 32);
    int32_t n = hi ? 63 - static_cast<int32_t>(clz32(hi)) : 31 - static_cast<int32_t>(clz32(static_cast<uint32_t>(u)));
    uint64_t m;
    if (n > 23) {
        m = ((u >> (n - 24)) + 1) >> 1;
        if (m == (1ull << 24)) {
            m >>= 1;
            ++n;
        }
    } else {
        m = u << (23 - n);
    }
    const int32_t ex = n - S + 127;
    if (ex <= 0) {
        return sign;
    }
    return sign | (static_cast<uint32_t>(ex) << 23) | (static_cast<uint32_t>(m) & 0x7FFFFFu);
}
FORCE_INLINE int32_t mulh(int32_t a, int32_t b) {  // (a b) >> 32: one instruction
    return static_cast<int32_t>((static_cast<int64_t>(a) * b) >> 32);
}
FORCE_INLINE int32_t mulq(int32_t a, int32_t b, uint32_t sh) {
    return static_cast<int32_t>((static_cast<int64_t>(a) * b) >> sh);
}
}  // namespace ple

// C: B, TR, RB (r rows), T (r column tiles per branch per r core), KT (key tiles per worker), NW, H_INV (1/2048 bits),
// EPS (bits), K_SEM, K_TARGET, V_SEM, V_TARGET, AGG_SEM, RES_SEM, SCR, DONE_SEM (on the r cores), NG, CT (state,
// conv ring), RT, MARK.
// runtime args at RT: rank, kbuf, vbuf, wtab (per worker int32: wkq[KT 32] (Q28), cw[KT 32] (F24), taps[KT 32][4]
// (Q32: |w| < 1/2), sigmoid table [2049] (Q31, saturated)), state, ring (int32 F24 [32 x 9, 8192]), r address, inbox
// (records of 4 int64: user slot lu = u / WPB: [lu][own 2 WPB | branch-0 2 WPB]), res ([32 users][4 branches] x 16 B: s
// Q30, a Q20), dbg (per worker: gate fp32 at u 4 + b for the (user, branch) it aggregates; worker 0 words 128 + 16 R:
// profile), then NW (x, y) workers, then the r cores (x, y)
template <class C>
FORCE_INLINE void ple_glue() {
#if defined(COMPILE_FOR_BRISC)
    constexpr uint32_t R = 0;
#else
    constexpr uint32_t R = 1;
#endif
    constexpr uint32_t CH = C::KT * 16;  // channels per RISC
    constexpr uint32_t LTB = C::TR * 32 * 4;
    constexpr uint32_t WPB = 64 / C::KT;
    constexpr uint32_t REC = 32;  // record bytes
    const uint32_t rank = get_arg_val<uint32_t>(C::RT + 0);
    const uint32_t kbuf = get_arg_val<uint32_t>(C::RT + 1), vbuf = get_arg_val<uint32_t>(C::RT + 2);
    const int32_t* wt = reinterpret_cast<const int32_t*>(get_arg_val<uint32_t>(C::RT + 3));
    constexpr auto sargs = TensorAccessorArgs<C::CT>();
    const auto st = TensorAccessor(sargs, get_arg_val<uint32_t>(C::RT + 4), ple::S_WORDS * 4);
    constexpr auto rargs = TensorAccessorArgs<sargs.next_compile_time_args_offset()>();
    const auto ring = TensorAccessor(rargs, get_arg_val<uint32_t>(C::RT + 5), 8192 * 4);
    const uint32_t raddr = get_arg_val<uint32_t>(C::RT + 6);
    const uint32_t inbox = get_arg_val<uint32_t>(C::RT + 7);
    const uint32_t resa = get_arg_val<uint32_t>(C::RT + 8);
    const int32_t* res = reinterpret_cast<const int32_t*>(resa);
    volatile uint32_t* dbg = reinterpret_cast<volatile uint32_t*>(get_arg_val<uint32_t>(C::RT + 9));
    constexpr uint32_t WXY = C::RT + 10, RXY = C::RT + 10 + 2 * C::NW;
    const uint32_t ct0 = rank * C::KT + R * (C::KT / 2);  // first global key tile of this RISC
    const uint32_t b = (rank * C::KT) / 64, wib = rank % WPB;
    const uint32_t i0 = (ct0 % 64) * 32;  // first column within the branch
    const uint32_t q0 = R * (C::KT / 2);  // first local tile
    const int32_t* wkq = wt + R * CH;
    const int32_t* cw = wt + C::KT * 32 + R * CH;
    const int32_t* tw = wt + 2 * C::KT * 32 + 4 * R * CH;
    const int32_t* sigt = wt + 6 * C::KT * 32;
    // scratch (per RISC, 64-byte aligned pieces): rsave [B][CH] (fp32 bits), records [B][4] int64, taps 3 x CH, rn
    // CH, gvn CH, state row (64), aggregate out 16 B
    constexpr uint32_t PART_B = (C::B * REC + 63) & ~63u;
    constexpr uint32_t PER_RISC = C::B * CH * 4 + PART_B + 5 * CH * 4 + 64 + 64;
    const uint32_t scr = ((get_write_ptr(C::SCR) + 63) & ~63u) + R * PER_RISC;
    uint32_t* rsave = reinterpret_cast<uint32_t*>(scr);
    int64_t* part = reinterpret_cast<int64_t*>(scr + C::B * CH * 4);
    int32_t* taps = reinterpret_cast<int32_t*>(scr + C::B * CH * 4 + PART_B);
    uint32_t* rn = reinterpret_cast<uint32_t*>(taps + 3 * CH);
    int32_t* gvn = reinterpret_cast<int32_t*>(rn + CH);
    const uint32_t srow_a = reinterpret_cast<uint32_t>(gvn + CH);
    volatile uint32_t* srow = reinterpret_cast<volatile uint32_t*>(srow_a);
    volatile int32_t* aout = reinterpret_cast<volatile int32_t*>(srow_a + 64);

    qmk::sem_wait_ge(C::K_SEM, C::K_TARGET);
    qmk::sem_wait_ge(C::V_SEM, C::V_TARGET);
    invalidate_l1_cache();
    // profile (cycles, summed over users) -> worker 0 dbg words 128 + 16 R + i: 0 r reads, 1 phase-1 math + record
    // writes, 2 aggregate (+ wait), 3 ring / state reads, 4 phase-3 math, 5 write issue + flush
    uint32_t prof[6] = {0, 0, 0, 0, 0, 0};
    uint32_t tp = static_cast<uint32_t>(get_timestamp());
    auto lap = [&](uint32_t i) {
        const uint32_t now = static_cast<uint32_t>(get_timestamp());
        prof[i] += now - tp;
        tp = now;
    };
    // ---- phase 1
    for (uint32_t u = 0; u < C::B; ++u) {
        uint32_t* rv = rsave + u * CH;
        for (uint32_t q = 0; q < C::KT / 2; ++q) {
            const uint32_t ctb = (ct0 % 64) + q;  // column tile within the branch
            const uint32_t s = ctb / C::T, t = ctb % C::T;
            const uint32_t x = get_arg_val<uint32_t>(RXY + 2 * s), y = get_arg_val<uint32_t>(RXY + 2 * s + 1);
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t src = raddr + (((b * C::T + t) * 2 + h) * C::RB + u) * 64;
                noc_async_read(get_noc_addr(x, y, src), reinterpret_cast<uint32_t>(rv + q * 32 + h * 16), 64);
            }
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        lap(0);
        int64_t A = 0, D = 0, Q = 0, V = 0;
        const uint32_t row =
            ((u >> 4) * 2) * (C::TR < 16 ? C::TR * 16 : 256) + (u & 15) * 16;  // tile words of row u, face column 0
        for (uint32_t q = 0; q < C::KT / 2; ++q) {
            for (uint32_t f = 0; f < 2; ++f) {
                const uint32_t* kp = reinterpret_cast<const uint32_t*>(kbuf + (q0 + q) * LTB) + row +
                                     f * (C::TR < 16 ? C::TR * 16 : 256);
                const uint32_t* vp = reinterpret_cast<const uint32_t*>(vbuf + (q0 + q) * LTB) + row +
                                     f * (C::TR < 16 ? C::TR * 16 : 256);
                const uint32_t j0 = q * 32 + f * 16;
                for (uint32_t c = 0; c < 16; ++c) {
                    const int32_t k = ple::q32(kp[c], 16);
                    const int32_t v = ple::q32(vp[c], 24);
                    const int32_t r = ple::q32(rv[j0 + c], 24);
                    A += static_cast<int64_t>(k) * k;
                    D += static_cast<int64_t>(k) * ple::mulh(r, wkq[j0 + c]);  // 2^(16 + 24 + 28 - 32)
                    Q += (static_cast<int64_t>(r) * r) >> 8;
                    V += (static_cast<int64_t>(v) * v) >> 8;
                }
            }
        }
        int64_t* rec = part + u * 4;
        rec[0] = A;
        rec[1] = D;
        rec[2] = Q;
        rec[3] = V;
        const uint32_t lu = u / WPB, aw = u % WPB;
        const uint32_t own = (lu * 4 * WPB + wib * 2 + R) * REC;
        const uint32_t a0 = b * WPB + aw;
        noc_async_write(
            reinterpret_cast<uint32_t>(rec),
            get_noc_addr(get_arg_val<uint32_t>(WXY + 2 * a0), get_arg_val<uint32_t>(WXY + 2 * a0 + 1), inbox + own),
            REC);
        if (b == 0) {
            for (uint32_t bb = 1; bb < 4; ++bb) {
                const uint32_t a = bb * WPB + aw;
                noc_async_write(
                    reinterpret_cast<uint32_t>(rec),
                    get_noc_addr(
                        get_arg_val<uint32_t>(WXY + 2 * a),
                        get_arg_val<uint32_t>(WXY + 2 * a + 1),
                        inbox + own + 2 * WPB * REC),
                    REC);
            }
        }
        noc_async_writes_flushed();
        qmk::sem_inc(get_arg_val<uint32_t>(WXY + 2 * a0), get_arg_val<uint32_t>(WXY + 2 * a0 + 1), C::AGG_SEM);
        if (b == 0) {
            for (uint32_t bb = 1; bb < 4; ++bb) {
                const uint32_t a = bb * WPB + aw;
                qmk::sem_inc(get_arg_val<uint32_t>(WXY + 2 * a), get_arg_val<uint32_t>(WXY + 2 * a + 1), C::AGG_SEM);
            }
        }
        lap(1);
    }
    // ---- aggregate: users u = wib + WPB lu of branch b (BRISC)
    if (R == 0 && wib < C::B) {
        const uint32_t nlu = (C::B - wib + WPB - 1) / WPB;
        qmk::sem_wait_ge(C::AGG_SEM, nlu * (b == 0 ? 2 * WPB : 4 * WPB));
        invalidate_l1_cache();
        const float eps = ple::f_of(C::EPS), hinv = ple::f_of(C::H_INV);
        const volatile int64_t* in = reinterpret_cast<const volatile int64_t*>(inbox);
        for (uint32_t lu = 0; lu < nlu; ++lu) {
            const uint32_t u = wib + lu * WPB;
            int64_t A = 0, D = 0, Q = 0, V = 0;
            const uint32_t vb = b == 0 ? 0 : 2 * WPB;
            for (uint32_t sl = 0; sl < 2 * WPB; ++sl) {
                A += in[(lu * 4 * WPB + sl) * 4 + 0];
                D += in[(lu * 4 * WPB + sl) * 4 + 1];
                Q += in[(lu * 4 * WPB + sl) * 4 + 2];
                V += in[(lu * 4 * WPB + vb + sl) * 4 + 3];
            }
            const float af = ple::f_of(ple::f64q(A, 32)), df = ple::f_of(ple::f64q(D, 36));
            const float qf = ple::f_of(ple::f64q(Q, 40)), vf = ple::f_of(ple::f64q(V, 40));
            float g = df * ple::frsqrt(af * hinv + eps) * ple::frsqrt(qf * hinv + eps) * 0.022097087f;  // 1/sqrt(2048)
            const float ag = g < 0.0f ? -g : g;
            const float sq = ag < 1e-6f ? 0.001f : ag * ple::frsqrt(ag);
            g = g < 0.0f ? -sq : (g > 0.0f ? sq : 0.0f);
            dbg[u * 4 + b] = ple::b_of(g);
            const float sg = 1.0f / (1.0f + ple::fexp(-g));
            const float al = sg * ple::frsqrt(sg * sg * vf * hinv + eps);
            const int64_t sg31 = ple::q64(ple::b_of(sg), 31);
            aout[0] = static_cast<int32_t>(sg31 > 0x7FFFFFFF ? 0x7FFFFFFF : sg31);
            aout[1] = static_cast<int32_t>(ple::q64(ple::b_of(al), 20));
            noc_async_writes_flushed();  // the previous user's aout left
            for (uint32_t w = b * WPB; w < (b + 1) * WPB; ++w) {
                noc_async_write(
                    srow_a + 64,
                    get_noc_addr(
                        get_arg_val<uint32_t>(WXY + 2 * w),
                        get_arg_val<uint32_t>(WXY + 2 * w + 1),
                        resa + (u * 4 + b) * 16),
                    16);
            }
            noc_async_writes_flushed();
            for (uint32_t w = b * WPB; w < (b + 1) * WPB; ++w) {
                qmk::sem_inc(get_arg_val<uint32_t>(WXY + 2 * w), get_arg_val<uint32_t>(WXY + 2 * w + 1), C::RES_SEM);
            }
        }
    }
    qmk::sem_wait_ge(C::RES_SEM, C::B);
    invalidate_l1_cache();
    lap(2);
    // ---- phase 3
    for (uint32_t u = 0; u < C::B; ++u) {
        noc_async_write_barrier();  // the previous user's r / ring writes left the scratch
        lap(5);
        noc_async_read_page(u, st, srow_a);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const uint32_t pos = srow[1];
        const uint32_t s0 = pos % 9, s3 = (pos + 3) % 9, s6 = (pos + 6) % 9;
        const uint32_t off = (b * 2048 + i0) * 4;
        noc_async_read(ring.get_noc_addr(u * 9 + s0, off), reinterpret_cast<uint32_t>(taps), CH * 4);
        noc_async_read(ring.get_noc_addr(u * 9 + s3, off), reinterpret_cast<uint32_t>(taps + CH), CH * 4);
        noc_async_read(ring.get_noc_addr(u * 9 + s6, off), reinterpret_cast<uint32_t>(taps + 2 * CH), CH * 4);
        noc_async_read_barrier();
        invalidate_l1_cache();
        lap(3);
        const int32_t sg = res[(u * 4 + b) * 4 + 0], al = res[(u * 4 + b) * 4 + 1];
        const uint32_t* rv = rsave + u * CH;
        const uint32_t row = ((u >> 4) * 2) * (C::TR < 16 ? C::TR * 16 : 256) + (u & 15) * 16;
        for (uint32_t q = 0; q < C::KT / 2; ++q) {
            for (uint32_t f = 0; f < 2; ++f) {
                const uint32_t* vp = reinterpret_cast<const uint32_t*>(vbuf + (q0 + q) * LTB) + row +
                                     f * (C::TR < 16 ? C::TR * 16 : 256);
                const uint32_t j0 = q * 32 + f * 16;
                for (uint32_t c = 0; c < 16; ++c) {
                    const uint32_t j = j0 + c;
                    const int32_t v = ple::q32(vp[c], 24);
                    const int32_t gn = ple::mulq(ple::mulq(v, cw[j], 24), al, 20);
                    int64_t cv64 = static_cast<int64_t>(ple::mulh(tw[4 * j], taps[j])) +
                                   ple::mulh(tw[4 * j + 1], taps[CH + j]) + ple::mulh(tw[4 * j + 2], taps[2 * CH + j]) +
                                   ple::mulh(tw[4 * j + 3], gn);  // taps Q32 x F24 >> 32 = F24
                    cv64 = cv64 > 0x7FFFFFFF ? 0x7FFFFFFF : (cv64 < -0x7FFFFFFF ? -0x7FFFFFFF : cv64);
                    const int32_t cv = static_cast<int32_t>(cv64);
                    // sigmoid(cv), Q31 (1 -> 2^31 - 1): table on [-16, 16], step 2^-6 (2^18 in F24)
                    int32_t sgm;
                    if (cv >= (16 << 24)) {
                        sgm = 0x7FFFFFFF;
                    } else if (cv < -(16 << 24)) {
                        sgm = sigt[0];
                    } else {
                        const uint32_t x = static_cast<uint32_t>(cv + (16 << 24));
                        const uint32_t i = x >> 18, fr = x & 0x3FFFF;
                        const int32_t a0 = sigt[i], a1 = sigt[i + 1];
                        sgm = a0 + static_cast<int32_t>((static_cast<int64_t>(a1 - a0) * fr) >> 18);
                    }
                    const int32_t o = (ple::mulh(v, sg) + ple::mulh(cv, sgm)) << 1;  // F24 (Q31 x F24 >> 31)
                    gvn[j] = gn;
                    const uint32_t rb = rv[j];
                    if (((rb >> 23) & 0xFF) < 127 + 6 && o > -(1 << 30) && o < (1 << 30)) {  // |r| < 64: F24
                        rn[j] = ple::f32q(ple::q32(rb, 24) + o, 24);
                    } else {
                        rn[j] = ple::f64q(ple::q64(rb, 40) + (static_cast<int64_t>(o) << 16), 40);
                    }
                }
            }
        }
        lap(4);
        for (uint32_t q = 0; q < C::KT / 2; ++q) {
            const uint32_t ctb = (ct0 % 64) + q;
            const uint32_t s = ctb / C::T, t = ctb % C::T;
            const uint32_t x = get_arg_val<uint32_t>(RXY + 2 * s), y = get_arg_val<uint32_t>(RXY + 2 * s + 1);
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t dst = raddr + (((b * C::T + t) * 2 + h) * C::RB + u) * 64;
                noc_async_write(reinterpret_cast<uint32_t>(rn + q * 32 + h * 16), get_noc_addr(x, y, dst), 64);
            }
        }
        noc_async_write(reinterpret_cast<uint32_t>(gvn), ring.get_noc_addr(u * 9 + s0, off), CH * 4);
    }
    noc_async_write_barrier();
    for (uint32_t s = 0; s < C::NG; ++s) {  // this RISC's part of r is final: + 1 on every r core's DONE_SEM
        qmk::sem_inc(get_arg_val<uint32_t>(RXY + 2 * s), get_arg_val<uint32_t>(RXY + 2 * s + 1), C::DONE_SEM);
    }
    lap(5);
    if (rank == 0) {
        volatile uint32_t* pw = dbg + 128 + 16 * R;
        for (uint32_t i = 0; i < 6; ++i) {
            pw[i] = prof[i];
        }
    }
    qmk::mark(C::MARK);
}
#endif
