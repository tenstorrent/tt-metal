// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DFLASH_TAIL_FUSE (dflash/batched.py _tail_*): a lane round's small-op tail as one-core programs (BRISC), bit-exact
// to the op chains they replace (FP32 token ids / positions are exact integers < 2^24, so the chains' FP32 math is
// integer math here):
//   TAIL_KIND 0 (_unpack): the packed per-round inputs in_i / in_u -> their parts (one page each; runtime args
//       [in_i, in_u, n_parts, (dst address, pack 0 / 1, word offset, words) x n_parts]);
//   TAIL_KIND 1 (draft argmax combine + glue): the all-gathered per-device (value, index) tiles (column 0 / 1 of
//       device d's tile column) -> d_tok (= the lookup draft where >= 0, else the combine's token) [rows, 1] FP32 and
//       the verify token input [1, rows] UINT32 (rows < U: the last tokens d_tokens);
//       (TAIL_DEVLOOK, dflash/devlook.py: the lookup drafts come from the device lookup's result rows res [U, 16]
//       INT32 instead of look: row i U + u (i >= 1) takes res[u][i] where >= 0; rows u < U take the row's lookup
//       flag res[u][0] (>= 2^23, so it is no token id: d_tok's rows u < U are read by nothing else) for the host)
//   TAIL_KIND 2 (verify combine + _next_inputs): -> v_tok [rows, 1] FP32, and from d_tok / v_tok / in_i (the bound
//       start + B - 1) / limit / kcap the acceptance and the next round's in_i / in_u.
// The combine (_Argmax.combine): per row the largest value over the devices (keys in FP32 order, -0 == +0), indexes
// at or past the vocabulary (index >= vocab - d * per_dev, as FP32 bits: indexes are non-negative) valued -1e30, ties
// to the smallest global id = the first device (a device's ids are below the next device's).
//
// compile-time args: [U, B, ROWS, D, PER_DEV, N_I, N_U, MASK_ID, row-major accessor args, tile accessor args]
// scratch: CB 0 (one page)

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t FTILE = 4096;          // FP32 tile
constexpr uint32_t NEG_1E30 = 0xF149F2CAu;  // FP32 -1e30 (the combine's padded-vocabulary value)

inline volatile tt_l1_ptr uint32_t* W(uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a); }

// FP32 bits -> unsigned key in float order; -0.0 keys as +0.0
inline uint32_t key(uint32_t b) {
    if ((b & 0x7FFFFFFFu) == 0) {
        b = 0;
    }
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
inline bool feq(uint32_t a, uint32_t b) { return a == b || ((a | b) & 0x7FFFFFFFu) == 0; }

// FP32 bits -> int32, truncated toward zero (exact for integer values; saturates past 2^31)
inline int32_t f2i(uint32_t b) {
    const int32_t e = static_cast<int32_t>((b >> 23) & 0xFF) - 127;
    if (e < 0) {
        return 0;
    }
    const uint32_t m = (b & 0x7FFFFFu) | 0x800000u;
    const uint32_t v = e <= 23 ? (m >> (23 - e)) : (e <= 30 ? (m << (e - 23)) : 0x7FFFFFFFu);
    return (b >> 31) ? -static_cast<int32_t>(v) : static_cast<int32_t>(v);
}
inline uint32_t f2u(uint32_t b) {  // (FP32 -> UINT32: negatives clamp to 0)
    const int32_t v = f2i(b);
    return v < 0 ? 0u : static_cast<uint32_t>(v);
}
// int32 -> FP32 bits (exact below 2^24)
inline uint32_t i2f(int32_t x) {
    if (x == 0) {
        return 0;
    }
    const uint32_t s = x < 0 ? 0x80000000u : 0u;
    uint32_t a = x < 0 ? static_cast<uint32_t>(-x) : static_cast<uint32_t>(x), t = a, e = 0;
    if (t >> 16) { e += 16; t >>= 16; }  // fmt: skip
    if (t >> 8) { e += 8; t >>= 8; }  // fmt: skip
    if (t >> 4) { e += 4; t >>= 4; }  // fmt: skip
    if (t >> 2) { e += 2; t >>= 2; }  // fmt: skip
    if (t >> 1) { e += 1; }  // fmt: skip
    a = e <= 23 ? (a << (23 - e)) : (a >> (e - 23));
    return s | ((e + 127) << 23) | (a & 0x7FFFFFu);
}

// element (r, c) (r < 32, c < 16) of a tile's faces 0 and 2 read back to back (fidx) / of a whole tile (tidx)
inline uint32_t fidx(uint32_t r, uint32_t c) { return (r >> 4) * 256 + (r & 15) * 16 + c; }
inline uint32_t tidx(uint32_t r) { return (r >> 4) * 512 + (r & 15) * 16; }

template <typename A>
inline void read_faces02(const A& s, uint32_t page, uint32_t dst) {
    noc_async_read(s.get_noc_addr(page, 0), dst, 1024);
    noc_async_read(s.get_noc_addr(page, 2048), dst + 1024, 1024);
}

inline void zero(uint32_t a, uint32_t bytes) {
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t o = 0; o < bytes; o += MEM_ZEROS_SIZE) {
        noc_async_read(z, a + o, bytes - o < MEM_ZEROS_SIZE ? bytes - o : MEM_ZEROS_SIZE);
    }
}
}  // namespace

void kernel_main() {
    [[maybe_unused]] constexpr uint32_t U = get_compile_time_arg_val(0);
    [[maybe_unused]] constexpr uint32_t B = get_compile_time_arg_val(1);
    [[maybe_unused]] constexpr uint32_t ROWS = get_compile_time_arg_val(2);
    [[maybe_unused]] constexpr uint32_t D = get_compile_time_arg_val(3);
    [[maybe_unused]] constexpr uint32_t PER_DEV = get_compile_time_arg_val(4);
    [[maybe_unused]] constexpr uint32_t N_I = get_compile_time_arg_val(5);
    [[maybe_unused]] constexpr uint32_t N_U = get_compile_time_arg_val(6);
    [[maybe_unused]] constexpr uint32_t MASK_ID = get_compile_time_arg_val(7);
    constexpr auto rm_args = TensorAccessorArgs<8>();
    constexpr auto tl_args = TensorAccessorArgs<rm_args.next_compile_time_args_offset()>();
    static_assert(U * B == ROWS && ROWS % 32 == 0 && U <= 32 && D <= 8, "tail fuse: rows = U x B, U <= 32");
    [[maybe_unused]] constexpr uint32_t RT = ROWS / 32;
    [[maybe_unused]] auto rm = [&](uint32_t addr, uint32_t bytes) { return TensorAccessor(rm_args, addr, bytes); };
    [[maybe_unused]] auto tl = [&](uint32_t addr) { return TensorAccessor(tl_args, addr, FTILE); };
    [[maybe_unused]] auto al = [](uint32_t a) { return (a + 63) & ~63u; };

    cb_reserve_back(0, 1);
    const uint32_t scr = get_write_ptr(0);

#if TAIL_KIND == 0
    const uint32_t pi = scr, pu = al(pi + N_I * 4);
    uint32_t stage = al(pu + N_U * 4);
    noc_async_read(rm(get_arg_val<uint32_t>(0), N_I * 4).get_noc_addr(0), pi, N_I * 4);
    noc_async_read(rm(get_arg_val<uint32_t>(1), N_U * 4).get_noc_addr(0), pu, N_U * 4);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t n_parts = get_arg_val<uint32_t>(2);
    for (uint32_t p = 0; p < n_parts; ++p) {
        const uint32_t dst = get_arg_val<uint32_t>(3 + 4 * p), off = get_arg_val<uint32_t>(5 + 4 * p);
        const uint32_t n = get_arg_val<uint32_t>(6 + 4 * p);
        volatile tt_l1_ptr uint32_t* src = W((get_arg_val<uint32_t>(4 + 4 * p) ? pu : pi) + off * 4);
        volatile tt_l1_ptr uint32_t* st = W(stage);  // (an aligned copy: the part's offset need not be)
        for (uint32_t j = 0; j < n; ++j) {
            st[j] = src[j];
        }
        noc_async_write(stage, rm(dst, n * 4).get_noc_addr(0), n * 4);
        stage = al(stage + n * 4);
    }
    noc_async_write_barrier();
#else
    uint32_t thr[D];
    // TAIL_KIND 1 runtime args: [gathered values, look, d_tokens, d_tok out, v_tokens out, gathered indexes, thr x D]
    // TAIL_KIND 2 runtime args: [gathered values, d_tok, in_i, in_u, v_tok out, limit, kcap, gathered indexes, thr x D]
    // (gathered: [1, 1, rows, D] FP32, column d = device d's (value / index): _Argmax.combine's all-gathers)
    constexpr uint32_t GI = TAIL_KIND == 1 ? 5 : 7;
    constexpr uint32_t THR = GI + 1;
    for (uint32_t d = 0; d < D; ++d) {
        thr[d] = get_arg_val<uint32_t>(THR + d);
    }
    const auto s_g = tl(get_arg_val<uint32_t>(0));
    const auto s_gi = tl(get_arg_val<uint32_t>(GI));
    const uint32_t gbuf = scr, obuf = gbuf + 2 * 2048;  // gbuf: the values' faces 0 / 2, then the indexes'

    // the combine of row r of the row tile in gbuf -> FP32 bits of the global token id
    auto combine = [&](uint32_t r) {
        uint32_t bk = 0, bd = 0, bi = 0;
        volatile tt_l1_ptr uint32_t* tv = W(gbuf);
        volatile tt_l1_ptr uint32_t* ti = W(gbuf + 2048);
        for (uint32_t d = 0; d < D; ++d) {
            const uint32_t ib = ti[fidx(r, d)];
            const uint32_t k = key(ib >= thr[d] ? NEG_1E30 : tv[fidx(r, d)]);
            if (d == 0 || k > bk) {
                bk = k;
                bd = d;
                bi = ib;
            }
        }
        return i2f(f2i(bi) + static_cast<int32_t>(bd * PER_DEV));
    };
    auto read_g = [&](uint32_t rt) {
        read_faces02(s_g, rt, gbuf);
        read_faces02(s_gi, rt, gbuf + 2048);
    };
    zero(obuf, FTILE);
#if TAIL_KIND == 1
    [[maybe_unused]] const auto s_look = tl(get_arg_val<uint32_t>(1));
    const auto s_out = tl(get_arg_val<uint32_t>(3));
    const uint32_t lbuf = obuf + FTILE, dt = lbuf + 2048, vt = al(dt + ROWS * 4);
    noc_async_read(rm(get_arg_val<uint32_t>(2), ROWS * 4).get_noc_addr(0), dt, ROWS * 4);
#ifdef TAIL_DEVLOOK
    static_assert(U * 64 <= 2048, "devlook res rows fit lbuf");
    noc_async_read(rm(get_arg_val<uint32_t>(1), U * 64).get_noc_addr(0), lbuf, U * 64);
    // (res row u word i: int32 lookup token >= 0, else -1 -> FP32 -1.0; word 0: the flag, an exact FP32 integer)
    auto look_at = [&](uint32_t row) -> uint32_t {
        const uint32_t i = row / U, u = row % U;
        const int32_t v = reinterpret_cast<volatile tt_l1_ptr int32_t*>(lbuf)[u * 16 + i];
        return v >= 0 ? i2f(v) : 0xBF800000u;
    };
#endif
    for (uint32_t rt = 0; rt < RT; ++rt) {
        read_g(rt);
#ifndef TAIL_DEVLOOK
        read_faces02(s_look, rt, lbuf);
#endif
        noc_async_read_barrier();
        noc_async_write_barrier();  // (obuf's previous tile is out)
        invalidate_l1_cache();
        for (uint32_t r = 0; r < 32; ++r) {
#ifdef TAIL_DEVLOOK
            const uint32_t row = rt * 32 + r, lb = look_at(row);
#else
            const uint32_t row = rt * 32 + r, lb = W(lbuf)[fidx(r, 0)];
#endif
            // where(look >= 0, look, combine): >= 0 is a non-NaN with the sign clear, or -0
            const bool ge0 = (lb & 0x7FFFFFFFu) <= 0x7F800000u && (!(lb >> 31) || (lb & 0x7FFFFFFFu) == 0);
            const uint32_t d = ge0 ? lb : combine(r);
            W(obuf)[tidx(r)] = d;
            W(vt)[row] = row < U ? W(dt)[row] : f2u(d);  // (first_step: the last tokens; ids < 2^24 round-trip)
        }
        noc_async_write(obuf, s_out.get_noc_addr(rt), FTILE);
    }
    noc_async_write(vt, rm(get_arg_val<uint32_t>(4), ROWS * 4).get_noc_addr(0), ROWS * 4);
    noc_async_write_barrier();
#elif TAIL_KIND == 2
    const auto s_d = tl(get_arg_val<uint32_t>(1));
    const auto s_out = tl(get_arg_val<uint32_t>(4));
    const uint32_t lim = obuf + FTILE, cap = lim + 128, dv = cap + 128, vv = dv + ROWS * 4;
    const uint32_t ii = al(vv + ROWS * 4), ni = al(ii + N_I * 4), nu = al(ni + N_I * 4);
    const uint32_t in_i = get_arg_val<uint32_t>(2), in_u = get_arg_val<uint32_t>(3);
    noc_async_read(rm(in_i, N_I * 4).get_noc_addr(0), ii, N_I * 4);
    const auto s_lim = tl(get_arg_val<uint32_t>(5));
    noc_async_read(s_lim.get_noc_addr(0, 0), lim, 64);  // row 0 of faces 0 / 1: entries 0 .. 31
    noc_async_read(s_lim.get_noc_addr(0, 1024), lim + 64, 64);
#ifdef TAIL_KCAP
    const auto s_cap = tl(get_arg_val<uint32_t>(6));
    noc_async_read(s_cap.get_noc_addr(0, 0), cap, 64);
    noc_async_read(s_cap.get_noc_addr(0, 1024), cap + 64, 64);
#endif
    for (uint32_t rt = 0; rt < RT; ++rt) {  // d_tok (rows >= U are read)
        read_faces02(s_d, rt, gbuf);
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t r = 0; r < 32; ++r) {
            W(dv)[rt * 32 + r] = W(gbuf)[fidx(r, 0)];
        }
    }
    for (uint32_t rt = 0; rt < RT; ++rt) {
        read_g(rt);
        noc_async_read_barrier();
        noc_async_write_barrier();
        invalidate_l1_cache();
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t v = combine(r);
            W(vv)[rt * 32 + r] = v;
            W(obuf)[tidx(r)] = v;
        }
        noc_async_write(obuf, s_out.get_noc_addr(rt), FTILE);
    }
    // the acceptance (_next_inputs): k leading matches d_tok[(i + 1) U + u] == v_tok[i U + u]; start = the bound
    // (in_i entry 2 rows + u) = start + B - 1; k = min(k, kcap - start + B - 1); last = v_tok[k U + u] (0 for k
    // outside 0 .. B - 1); start' = min(start + k - (B - 2), limit); next: rows i U + u / u B + i = start' + i, bound
    // start' + B - 1, tokens [last x U, mask, ...], per-row positions
    volatile tt_l1_ptr uint32_t *D_ = W(dv), *V_ = W(vv);
    volatile tt_l1_ptr int32_t *I_ = reinterpret_cast<volatile tt_l1_ptr int32_t*>(ii),
                               *NI = reinterpret_cast<volatile tt_l1_ptr int32_t*>(ni);
    volatile tt_l1_ptr uint32_t* NU = W(nu);
    for (uint32_t u = 0; u < U; ++u) {
        int32_t k = 0;
        while (k < static_cast<int32_t>(B) - 1 && feq(D_[(k + 1) * U + u], V_[k * U + u])) {
            ++k;
        }
        const int32_t start = I_[2 * ROWS + u];
#ifdef TAIL_KCAP
        const int32_t c = f2i(W(cap)[u]) - start + static_cast<int32_t>(B - 1);
        k = c < k ? c : k;
#endif
        NU[u] = (k >= 0 && k < static_cast<int32_t>(B)) ? f2u(V_[k * U + u]) : 0u;
        int32_t s2 = start + k - static_cast<int32_t>(B - 2);
        const int32_t l = f2i(W(lim)[u]);
        s2 = l < s2 ? l : s2;
        for (uint32_t i = 0; i < B; ++i) {
            const int32_t p = s2 + static_cast<int32_t>(i);
            NI[i * U + u] = p;
            NI[ROWS + u * B + i] = p;
            NU[ROWS + i * U + u] = p < 0 ? 0u : static_cast<uint32_t>(p);
        }
        NI[2 * ROWS + u] = s2 + static_cast<int32_t>(B - 1);
    }
    for (uint32_t r = U; r < ROWS; ++r) {
        NU[r] = MASK_ID;
    }
    noc_async_write(ni, rm(in_i, N_I * 4).get_noc_addr(0), N_I * 4);
    noc_async_write(nu, rm(in_u, N_U * 4).get_noc_addr(0), N_U * 4);
    noc_async_write_barrier();
#endif
#endif
}
