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
    const auto t0 = TensorAccessor(a0, get_arg_val<uint32_t>(C::RT + 2), 256);
    const auto t1 = TensorAccessor(a1, get_arg_val<uint32_t>(C::RT + 3), 256);
    const auto t2 = TensorAccessor(a2, get_arg_val<uint32_t>(C::RT + 4), 256);
    const auto t3 = TensorAccessor(a3, get_arg_val<uint32_t>(C::RT + 5), 256);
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
        noc_async_read_page(r0, t0, rows);
        noc_async_read_page(r1, t1, rows + 256);
        noc_async_read_page(r2, t2, rows + 512);
        noc_async_read_page(r3, t3, rows + 768);
        noc_async_read_barrier();
        // column j of the 512 (slot j / 128): run q (16 columns) -> tile q / 2, face (u / 16) * 2 + q % 2
        for (uint32_t q = 0; q < 32; ++q) {
            const uint32_t face = (u >> 4) * 2 + (q & 1);
            const uint32_t dst = xl + (q >> 1) * XTB + (face * 256 + (u & 15) * 16) * 2;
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
    if constexpr (C::BROWS >= 32 || C::BROWS == C::TR) {  // identical layouts
        const volatile uint32_t* s = reinterpret_cast<const volatile uint32_t*>(abuf);
        volatile uint32_t* d = reinterpret_cast<volatile uint32_t*>(xe);
        for (uint32_t i = 0; i < 64 * C::TR * 16; ++i) {
            d[i] = s[i];
        }
    } else {
        for (uint32_t n = 0; n < 64; ++n) {
            for (uint32_t f = 0; f < 2; ++f) {
                for (uint32_t u = 0; u < C::BROWS; ++u) {
                    const volatile uint32_t* s = reinterpret_cast<const volatile uint32_t*>(
                        abuf + n * 64 * C::BROWS + f * C::BROWS * 32 + u * 32);
                    volatile uint32_t* d =
                        reinterpret_cast<volatile uint32_t*>(xe + n * C::TR * 64 + f * C::TR * 32 + u * 32);
                    for (uint32_t w = 0; w < 8; ++w) {
                        d[w] = s[w];
                    }
                }
            }
        }
    }
    qmk::sem_inc(get_arg_val<uint32_t>(C::RT + 2), get_arg_val<uint32_t>(C::RT + 3), C::OUT_SEM);
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    qmk::mark(C::MARK);
}
#endif

// ---------------------------------------------------------------------------------------------------------------------
// ple_glue (BRISC + NCRISC of the NW glue workers; v1: scalar fp32 in software, see doc/MK_DESIGN.md "PLE stage"):
// worker w owns key column tiles [w KT, w KT + KT) (branch b = w KT / 64, never crossing a branch) and the matching
// value tiles; RISC R the half [R KT / 2, (R + 1) KT / 2). Per user:
//   phase 1: r of its channels (NoC reads from the r cores, flat layout), partial sums over its channels A = sum k^2,
//            D = sum k r (1 + wk)(1 + wq), Q = sum r^2 (+ V = sum v^2 on branch 0) -> the aggregator's inbox slot
//   aggregator (worker 0 BRISC): per user and branch, fixed order: gate = D rsqrt(A/H + eps) rsqrt(Q/H + eps) /
//   sqrt(H),
//            signed sqrt, s = sigmoid(gate), a = s rsqrt(s^2 V / H + eps) -> (s, a) to every worker
//   phase 3: g = v s; gvn = v (1 + wc) a; conv = w0 h[t-9] + w1 h[t-6] + w2 h[t-3] + w3 gvn (ring of 9 per user in
//            DRAM, slot = position % 9); r += g + silu(conv) (written back to the r cores); h[t] = gvn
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
FORCE_INLINE float frsqrt(float x) {  // x > 0
    float y = f_of(0x5F3759DFu - (b_of(x) >> 1));
    const float h = 0.5f * x;
    y = y * (1.5f - h * y * y);
    y = y * (1.5f - h * y * y);
    y = y * (1.5f - h * y * y);
    return y;
}
// fp32 tile element (row u, column c) of a [TR, 32] tile, in floats
FORCE_INLINE uint32_t tel(uint32_t u, uint32_t c) { return ((u >> 4) * 2 + (c >> 4)) * 256 + (u & 15) * 16 + (c & 15); }
}  // namespace ple

// C: B, TR, RB (r rows), T (r column tiles per branch per r core), KT (key tiles per worker), NW, H_INV (1/2048 bits),
// EPS (bits), K_SEM, K_TARGET, V_SEM, V_TARGET, AGG_SEM, AGG_TARGET (2 NW), RES_SEM, SCR, CT (state, conv ring), RT.
// runtime args at RT: rank, kbuf, vbuf, wtab (per worker: wkq[KT 32], cw[KT 32], taps[KT 32][4] fp32), state, ring,
// r address, agg inbox, agg noc x, y, res buffer, dbg (gate [32][4] on the aggregator), then NW (x, y) workers, then
// the r cores (x, y)
template <class C>
FORCE_INLINE void ple_glue() {
#if defined(COMPILE_FOR_BRISC)
    constexpr uint32_t R = 0;
#else
    constexpr uint32_t R = 1;
#endif
    constexpr uint32_t CH = C::KT * 16;  // channels per RISC
    constexpr uint32_t LTB = C::TR * 32 * 4;
    const uint32_t rank = get_arg_val<uint32_t>(C::RT + 0);
    const uint32_t kbuf = get_arg_val<uint32_t>(C::RT + 1), vbuf = get_arg_val<uint32_t>(C::RT + 2);
    const volatile float* wt = reinterpret_cast<const volatile float*>(get_arg_val<uint32_t>(C::RT + 3));
    constexpr auto sargs = TensorAccessorArgs<C::CT>();
    const auto st = TensorAccessor(sargs, get_arg_val<uint32_t>(C::RT + 4), ple::S_WORDS * 4);
    constexpr auto rargs = TensorAccessorArgs<sargs.next_compile_time_args_offset()>();
    const auto ring = TensorAccessor(rargs, get_arg_val<uint32_t>(C::RT + 5), 8192 * 4);
    const uint32_t raddr = get_arg_val<uint32_t>(C::RT + 6);
    const uint32_t inbox = get_arg_val<uint32_t>(C::RT + 7);
    const uint32_t ax = get_arg_val<uint32_t>(C::RT + 8), ay = get_arg_val<uint32_t>(C::RT + 9);
    const volatile float* res = reinterpret_cast<const volatile float*>(get_arg_val<uint32_t>(C::RT + 10));
    volatile float* dbg = reinterpret_cast<volatile float*>(get_arg_val<uint32_t>(C::RT + 11));
    constexpr uint32_t WXY = C::RT + 12, RXY = C::RT + 12 + 2 * C::NW;
    const uint32_t ct0 = rank * C::KT + R * (C::KT / 2);  // first global key tile of this RISC
    const uint32_t b = (rank * C::KT) / 64;
    const uint32_t i0 = (ct0 % 64) * 32;  // first column within the branch
    const uint32_t q0 = R * (C::KT / 2);  // first local tile
    // scratch (per RISC, 64-byte aligned pieces): rsave [B][CH], partials [B][4], taps 3 x CH, rn CH, gvn CH, state row
    constexpr uint32_t PART_B = (C::B * 16 + 63) & ~63u;
    constexpr uint32_t PER_RISC = C::B * CH * 4 + PART_B + 5 * CH * 4 + 64;
    const uint32_t scr = ((get_write_ptr(C::SCR) + 63) & ~63u) + R * PER_RISC;
    volatile float* rsave = reinterpret_cast<volatile float*>(scr);
    volatile float* part = reinterpret_cast<volatile float*>(scr + C::B * CH * 4);
    volatile float* taps = reinterpret_cast<volatile float*>(scr + C::B * CH * 4 + PART_B);
    volatile float* rn = taps + 3 * CH;
    volatile float* gvn = rn + CH;
    const uint32_t srow_a = reinterpret_cast<uint32_t>(gvn + CH);
    volatile uint32_t* srow = reinterpret_cast<volatile uint32_t*>(srow_a);
    const float eps = ple::f_of(C::EPS), hinv = ple::f_of(C::H_INV);

    qmk::sem_wait_ge(C::K_SEM, C::K_TARGET);
    qmk::sem_wait_ge(C::V_SEM, C::V_TARGET);
    invalidate_l1_cache();
    // ---- phase 1
    for (uint32_t u = 0; u < C::B; ++u) {
        volatile float* rv = rsave + u * CH;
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
        float A = 0.0f, D = 0.0f, Q = 0.0f, V = 0.0f;
        for (uint32_t j = 0; j < CH; ++j) {
            const uint32_t q = q0 + j / 32, c = j % 32;
            const float k = reinterpret_cast<const volatile float*>(kbuf + q * LTB)[ple::tel(u, c)];
            const float v = reinterpret_cast<const volatile float*>(vbuf + q * LTB)[ple::tel(u, c)];
            const float r = rv[j];
            A += k * k;
            D += k * r * wt[R * CH + j];
            Q += r * r;
            V += v * v;
        }
        part[u * 4 + 0] = A;
        part[u * 4 + 1] = D;
        part[u * 4 + 2] = Q;
        part[u * 4 + 3] = b == 0 ? V : 0.0f;
    }
    const uint32_t slot = rank * 2 + R;
    noc_async_write(reinterpret_cast<uint32_t>(part), get_noc_addr(ax, ay, inbox + slot * C::B * 16), C::B * 16);
    noc_async_write_barrier();
    qmk::sem_inc(ax, ay, C::AGG_SEM);
    // ---- aggregator
    if (rank == 0 && R == 0) {
        qmk::sem_wait_ge(C::AGG_SEM, C::AGG_TARGET);
        invalidate_l1_cache();
        const volatile float* in = reinterpret_cast<const volatile float*>(inbox);
        volatile float* out = taps;           // [B][4][2] (fits: 3 CH >= 8 B)
        constexpr uint32_t WPB = 64 / C::KT;  // workers per branch
        for (uint32_t u = 0; u < C::B; ++u) {
            float V = 0.0f;
            for (uint32_t sl = 0; sl < 2 * WPB; ++sl) {
                V += in[(sl * C::B + u) * 4 + 3];
            }
            for (uint32_t bb = 0; bb < 4; ++bb) {
                float A = 0.0f, D = 0.0f, Q = 0.0f;
                for (uint32_t sl = 2 * WPB * bb; sl < 2 * WPB * (bb + 1); ++sl) {
                    A += in[(sl * C::B + u) * 4 + 0];
                    D += in[(sl * C::B + u) * 4 + 1];
                    Q += in[(sl * C::B + u) * 4 + 2];
                }
                float g = D * ple::frsqrt(A * hinv + eps) * ple::frsqrt(Q * hinv + eps) * 0.022097087f;  // 1/sqrt(2048)
                const float ag = g < 0.0f ? -g : g;
                const float sq = ag < 1e-6f ? 0.001f : ag * ple::frsqrt(ag);
                g = g < 0.0f ? -sq : (g > 0.0f ? sq : 0.0f);
                dbg[u * 4 + bb] = g;
                const float sg = 1.0f / (1.0f + ple::fexp(-g));
                out[(u * 4 + bb) * 2 + 0] = sg;
                out[(u * 4 + bb) * 2 + 1] = sg * ple::frsqrt(sg * sg * V * hinv + eps);
            }
        }
        for (uint32_t w = 0; w < C::NW; ++w) {
            const uint32_t x = get_arg_val<uint32_t>(WXY + 2 * w), y = get_arg_val<uint32_t>(WXY + 2 * w + 1);
            noc_async_write(
                reinterpret_cast<uint32_t>(out), get_noc_addr(x, y, reinterpret_cast<uint32_t>(res)), C::B * 32);
        }
        noc_async_write_barrier();
        for (uint32_t w = 0; w < C::NW; ++w) {
            qmk::sem_inc(get_arg_val<uint32_t>(WXY + 2 * w), get_arg_val<uint32_t>(WXY + 2 * w + 1), C::RES_SEM);
        }
    }
    qmk::sem_wait_ge(C::RES_SEM, 1);
    invalidate_l1_cache();
    // ---- phase 3
    for (uint32_t u = 0; u < C::B; ++u) {
        noc_async_write_barrier();  // the previous user's r / ring writes left the scratch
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
        const float sg = res[(u * 4 + b) * 2 + 0], al = res[(u * 4 + b) * 2 + 1];
        const volatile float* rv = rsave + u * CH;
        const volatile float* cw = wt + C::KT * 32;
        const volatile float* tw = wt + 2 * C::KT * 32;
        for (uint32_t j = 0; j < CH; ++j) {
            const uint32_t q = q0 + j / 32, c = j % 32, jj = R * CH + j;
            const float v = reinterpret_cast<const volatile float*>(vbuf + q * LTB)[ple::tel(u, c)];
            const float gn = v * cw[jj] * al;
            const float cv = tw[4 * jj] * taps[j] + tw[4 * jj + 1] * taps[CH + j] + tw[4 * jj + 2] * taps[2 * CH + j] +
                             tw[4 * jj + 3] * gn;
            const float si = cv / (1.0f + ple::fexp(-cv));
            gvn[j] = gn;
            rn[j] = rv[j] + (v * sg + si);
        }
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
    qmk::mark(C::MARK);
}
#endif
