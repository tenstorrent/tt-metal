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
    const uint32_t scr = get_write_ptr(C::SCR) + R * 2048;  // state row (64 B) at 0, table rows (4 x 256 B) at 1024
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
#endif
