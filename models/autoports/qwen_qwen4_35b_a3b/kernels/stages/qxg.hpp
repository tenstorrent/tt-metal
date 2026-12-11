// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qmk "qxg": small exact cross-chip exchanges over the fabric all-reduce lanes (far_stage dtype "i32": the lane sums
// the 4 chips' words as uint32). One ROW per producer core (row r = the core's slot): row r of packed tile n is the
// 128 bytes at n V + 128 r (V = 128 ROWS), i.e. 32 words of the row per tile; word w of a row lives in tile w / 32.
// Producers write BIAS + value (value < 2^23); the result word is RES + sum over chips (mod 2^32). A gather: a chip
// writes BIAS + v in its own words and BIAS + 0 elsewhere. Host side: tt/mk/qxg.py.
#pragma once

#include <cstdint>

namespace qxg {
constexpr uint32_t BIAS = 0x4B000000u;
constexpr uint32_t RES = 0x2C000000u;  // 4 BIAS mod 2^32

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
// lane geometry (far_stage producer_consts): packed tile n -> lane (n % S) / QT at CB_OWN + (n / S) SEG + (n % S % QT)
// V
template <uint32_t S, uint32_t QT, uint32_t V, uint32_t SEG>
struct Pos {
    static FORCE_INLINE uint32_t lane(uint32_t n) { return (n % S) / QT; }
    static FORCE_INLINE uint32_t off(uint32_t n) { return (n / S) * SEG + (n % S % QT) * V; }
};

FORCE_INLINE uint32_t own_addr(uint32_t addr_sem) {  // the lanes publish CB_OWN's address (nonzero) once per launch
    volatile tt_l1_ptr uint32_t* a = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(addr_sem));
    while (*a == 0) {
        invalidate_l1_cache();
    }
    return *a;
}

// row `r` (words [0, 32 nt) at L1 `src`, already bias-encoded) -> the lanes' CB_OWN, then +1 on every lane's OWN_SEM.
// C: X_S, X_QT, X_V, X_SEG, X_ADDR_SEM, X_OWN_SEM, X_LANES, X_LX0, X_LY0, X_LX1, X_LY1
template <class C>
FORCE_INLINE void put_row(uint32_t src, uint32_t r, uint32_t nt) {
    using P = Pos<C::X_S, C::X_QT, C::X_V, C::X_SEG>;
    const uint32_t own = own_addr(C::X_ADDR_SEM);
    for (uint32_t n = 0; n < nt; n++) {
        const uint32_t h = P::lane(n);
        const uint32_t a = own + P::off(n) + 128 * r;
        noc_async_write(
            src + 128 * n, h == 0 ? get_noc_addr(C::X_LX0, C::X_LY0, a) : get_noc_addr(C::X_LX1, C::X_LY1, a), 128);
    }
    noc_async_write_barrier();
    for (uint32_t h = 0; h < C::X_LANES; h++) {
        const uint32_t s = get_semaphore(C::X_OWN_SEM);
        noc_semaphore_inc(h == 0 ? get_noc_addr(C::X_LX0, C::X_LY0, s) : get_noc_addr(C::X_LX1, C::X_LY1, s), 1);
    }
    noc_async_atomic_barrier();
}

// skippable exchanges (Xchg(skippable=True)): + v on every lane's X_SKIP_SEM, once per launch by one producer (1: this
// launch's exchanges run, 2: every one of them is skipped: no puts, no result waits)
template <class C>
FORCE_INLINE void signal(uint32_t v) {
    for (uint32_t h = 0; h < C::X_LANES; h++) {
        const uint32_t s = get_semaphore(C::X_SKIP_SEM);
        noc_semaphore_inc(h == 0 ? get_noc_addr(C::X_LX0, C::X_LY0, s) : get_noc_addr(C::X_LX1, C::X_LY1, s), v);
    }
    noc_async_atomic_barrier();
}

// word w of row r of the result at L1 `res` (decoded: the sum over chips)
template <class C>
FORCE_INLINE uint32_t get(uint32_t res, uint32_t r, uint32_t w) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(res + (w / 32) * C::X_V + 128 * r)[w % 32] - RES;
}
#endif
}  // namespace qxg

#if defined(COMPILE_FOR_BRISC)
// test stage (tests/test_qxg.py): E exchanges back to back; row u's word w on chip c = f(c, e, u, w) =
// (7 c + 3 e + 5 u + w) & 0x3FFFF; after each exchange every row of the result is checked against the sum over the 4
// chips. C: X_* (above), NT, E, ROWS, CSEM. rt: u, buf (scratch: NT 32 words + status), res, E targets.
// status words at buf + NT 128: [mismatches, per exchange the cycles put -> result, per exchange the mismatches].
template <class C>
FORCE_INLINE void qxg_probe() {
    const uint32_t u = get_arg_val<uint32_t>(C::RT + 0);
    const uint32_t chip = get_arg_val<uint32_t>(C::RT + 1);
    const uint32_t buf = get_arg_val<uint32_t>(C::RT + 2);
    const uint32_t res = get_arg_val<uint32_t>(C::RT + 3);
    volatile tt_l1_ptr uint32_t* b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
    volatile tt_l1_ptr uint32_t* st = b + 32 * C::NT;
    uint32_t bad = 0;
    for (uint32_t e = 0; e < C::E; e++) {
        for (uint32_t w = 0; w < 32 * C::NT; w++) {
            b[w] = qxg::BIAS + ((7 * chip + 3 * e + 5 * u + w) & 0x3FFFFu);
        }
        const uint64_t t0 = get_timestamp();
        qxg::put_row<C>(buf, u, C::NT);
        qmk::sem_wait_ge(C::CSEM, get_arg_val<uint32_t>(C::RT + 4 + e));
        const uint64_t t1 = get_timestamp();
        if (e ==
            0) {  // debug: the lanes' generation words (GEN_N 8, GEN_T 9, RES_DONE 6) when the result semaphore passed
            const uint32_t sync = get_arg_val<uint32_t>(C::RT + 4 + C::E);
            static_assert(C::E <= 5, "debug words");
            const uint32_t dbg = buf + 128 * C::NT + 4 * 24;  // 16-B aligned (NoC reads)
            for (uint32_t h = 0; h < C::X_LANES; h++) {
                for (uint32_t k = 0; k < 3; k++) {
                    const uint32_t wi = k == 0 ? 8 : (k == 1 ? 9 : 6);
                    noc_async_read(
                        h == 0 ? get_noc_addr(C::X_LX0, C::X_LY0, sync + 16 * wi)
                               : get_noc_addr(C::X_LX1, C::X_LY1, sync + 16 * wi),
                        dbg + 16 * (3 * h + k),
                        16);
                }
            }
            noc_async_read_barrier();
            st[48] = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(C::CSEM));
        }
        invalidate_l1_cache();
        uint32_t be = 0;
        for (uint32_t r = 0; r < C::ROWS; r++) {
            for (uint32_t w = 0; w < 32 * C::NT; w++) {
                uint32_t want = 0;
                for (uint32_t c = 0; c < 4; c++) {
                    want += (7 * c + 3 * e + 5 * r + w) & 0x3FFFFu;
                }
                be += qxg::get<C>(res, r, w) != want ? 1 : 0;
            }
        }
        if (be != 0 && bad == 0) {  // the first wrong word: (exchange, word, raw got, want), in a separate pass
            for (uint32_t i = 0; i < C::ROWS * 32 * C::NT; i++) {
                const uint32_t r = i / (32 * C::NT), w = i % (32 * C::NT);
                uint32_t want = 0;
                for (uint32_t c = 0; c < 4; c++) {
                    want += (7 * c + 3 * e + 5 * r + w) & 0x3FFFFu;
                }
                const uint32_t got = qxg::get<C>(res, r, w);
                if (got != want) {
                    st[1 + 2 * C::E + 0] = e;
                    st[1 + 2 * C::E + 1] = i;
                    for (uint32_t k = 0; k < 6; k++) {  // got - want of words i .. i + 5
                        const uint32_t ik = i + k, rk = ik / (32 * C::NT), wk = ik % (32 * C::NT);
                        uint32_t wnt = 0;
                        for (uint32_t c = 0; c < 4; c++) {
                            wnt += (7 * c + 3 * e + 5 * rk + wk) & 0x3FFFFu;
                        }
                        st[1 + 2 * C::E + 2 + k] = qxg::get<C>(res, rk, wk) - wnt;
                    }
                    break;
                }
            }
        }
        bad += be;
        st[1 + e] = static_cast<uint32_t>(t1 - t0);
        st[1 + C::E + e] = be;
    }
    st[0] = bad;
    qmk::mark(C::MARK);
}
#endif
