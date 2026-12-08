// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// DSV41_FUSE_OWNER_CMP (tt/fused_owner_cmp.py). The ttsim bench kernel of case owner_cmp (variants ok and
// ok_x = OC_EXACT), clang-formatted (the case copy is the same text).
//
// Fused owner-layer compressor tail, 16-core form, reader (RISC-V 1, NoC 1). Core j owns latent tile column j (0..15):
// kv tile column j and score tile column j + 16 of cs / prev_cs, gamma / Cg / Sg tile j, and Pf tile (j, j) on j >= 14.
//
// The compress_shift data movement as addressing, without per-row DRAM gathers:
//   cs tiles j, j+16 are read whole into CB_CS (two 4 KiB DRAM reads); `a` (CB_A) gets rows u*n+1 .. u*n+n-1 = rows
//   u*n .. u*n+n-2 of cs, which inside one 16-row face half is ONE contiguous run per face column (rows are 64 B
//   apart), split only where the run crosses row 15 -> 16, copied L1 -> L1 out of the cs tiles; rows u*n = prev_cs
//   row u (two 64 B DRAM reads per user, 64 B aligned: clear of the 32-mod-64 DRAM read erratum); rows >= T = 0 (as
//   compress_shift). Per tile: 2U prev reads + about 4U local runs instead of 4T DRAM row reads.
// Constant tiles built here: CB_E page 0 = O (fp32, ones in column 0: partial row sums), page 1 = E2 (row 0 =
// 1/512: the exchange sum, scaled; rows 1..15 pick up only the eps row). `a` and cs are pushed before anything stage A
// does not need is read.
//
// Compile-time args: 0 U, 1 n, 2 fp32 bits of 1/512, 3 (writer only), 4+ TensorAccessorArgs of cs, prev_cs, gamma,
//                    Cg, Sg, Pf
// Runtime args:      0 cs, 1 prev_cs, 2 gamma, 3 Cg, 4 Sg, 5 Pf addresses, 6 j
// OC_BROKEN_NOPUSH:  core 0 never pushes the score half of `a` (its compute and then every core's exchange wait
//                    forever).

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t CB_A = 0, CB_CS = 1, CB_E = 4, CB_GAM = 7, CB_C = 9, CB_S = 10, CB_P = 11;
constexpr uint32_t T4 = 4096, T2 = 2048, NT = 16;

FORCE_INLINE void zero_l1(uint32_t addr, uint32_t bytes) {
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    while (bytes) {
        const uint32_t k = bytes < MEM_ZEROS_SIZE ? bytes : MEM_ZEROS_SIZE;
        noc_async_read(zeros, addr, k);
        addr += k;
        bytes -= k;
    }
}
// byte offset of (row r, face column fc) in an fp32 32x32 tile: faces 0/1 hold rows 0..15, faces 2/3 rows 16..31
FORCE_INLINE uint32_t frow(uint32_t r, uint32_t fc) { return (((r >> 4) * 2 + fc) * 256 + (r & 15) * 16) * 4; }
}  // namespace

void kernel_main() {
    constexpr uint32_t U = get_compile_time_arg_val(0);
    constexpr uint32_t N = get_compile_time_arg_val(1);
    constexpr uint32_t T = U * N;
    static_assert(T >= 1 && T <= 32, "one tile row");
    constexpr auto cs_args = TensorAccessorArgs<4>();
    constexpr auto pv_args = TensorAccessorArgs<cs_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<pv_args.next_compile_time_args_offset()>();
    constexpr auto c_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto s_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    constexpr auto p_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    const auto csa = TensorAccessor(cs_args, get_arg_val<uint32_t>(0), T4);
    const auto pva = TensorAccessor(pv_args, get_arg_val<uint32_t>(1), T4);
    const auto ga = TensorAccessor(g_args, get_arg_val<uint32_t>(2), T2);
    const auto ca = TensorAccessor(c_args, get_arg_val<uint32_t>(3), T2);
    const auto sa = TensorAccessor(s_args, get_arg_val<uint32_t>(4), T2);
    const auto pa = TensorAccessor(p_args, get_arg_val<uint32_t>(5), T2);
    const uint32_t j = get_arg_val<uint32_t>(6);

    // ---- the inputs of stage A first: cs tiles, prev rows, zero padding of a; then the local shift runs
    cb_reserve_back(CB_CS, 2);
    cb_reserve_back(CB_A, 2);
    const uint32_t csb = get_write_ptr(CB_CS), ab = get_write_ptr(CB_A);
    noc_async_read(csa.get_noc_addr(j), csb, T4);
    noc_async_read(csa.get_noc_addr(j + NT), csb + T4, T4);
    for (uint32_t h = 0; h < 2; ++h) {
        const uint32_t page = j + h * NT, dst = ab + h * T4;
        const uint64_t pv0 = pva.get_noc_addr(page);
        for (uint32_t u = 0; u < U; ++u) {
            for (uint32_t fc = 0; fc < 2; ++fc) {
                noc_async_read(pv0 + frow(u, fc), dst + frow(u * N, fc), 64);
            }
        }
        // rows T..31 = 0
        if constexpr (T < 16) {
            for (uint32_t fc = 0; fc < 2; ++fc) {
                zero_l1(dst + frow(T, fc), (16 - T) * 64);
            }
            zero_l1(dst + 2 * 1024, 2 * 1024);
        } else if constexpr (T < 32) {
            for (uint32_t fc = 0; fc < 2; ++fc) {
                zero_l1(dst + frow(T, fc), (32 - T) * 64);
            }
        }
    }
    noc_async_read_barrier();  // local L1 runs out of the cs tiles (2% faster on ttsim than DRAM runs in one batch)
    for (uint32_t h = 0; h < 2; ++h) {
        const uint32_t src = csb + h * T4, dst = ab + h * T4;
        for (uint32_t u = 0; u < U; ++u) {
            uint32_t s = u * N;
            const uint32_t e = u * N + N - 1;  // exclusive end of the source rows
            while (s < e) {
                const uint32_t stop = s < 15 ? (e < 15 ? e : 15) : (s == 15 ? 16 : e);
                for (uint32_t fc = 0; fc < 2; ++fc) {
                    noc_async_read(get_noc_addr(src + frow(s, fc)), dst + frow(s + 1, fc), (stop - s) * 64);
                }
                s = stop;
            }
        }
    }
    noc_async_read_barrier();
#ifdef OC_BROKEN_NOPUSH
    cb_push_back(CB_A, j == 0 ? 1 : 2);
#else
    cb_push_back(CB_A, 2);
#endif
    cb_push_back(CB_CS, 2);

    // ---- the rest (needed after the norm exchange)
    cb_reserve_back(CB_GAM, 1);
    cb_reserve_back(CB_C, 1);
    cb_reserve_back(CB_S, 1);
    noc_async_read(ga.get_noc_addr(j), get_write_ptr(CB_GAM), T2);  // gamma [1,1,1,512] tile j: row 0 valid
    noc_async_read(ca.get_noc_addr(j), get_write_ptr(CB_C), T2);
    noc_async_read(sa.get_noc_addr(j), get_write_ptr(CB_S), T2);
    if (j >= 14) {
        cb_reserve_back(CB_P, 1);
        noc_async_read(pa.get_noc_addr(j * NT + j), get_write_ptr(CB_P), T2);
    }
    cb_reserve_back(CB_E, 2);
    const uint32_t eb = get_write_ptr(CB_E);
    zero_l1(eb, 2 * T4);
    noc_async_read_barrier();
    {
        constexpr uint32_t INV_W = get_compile_time_arg_val(2);
        volatile tt_l1_ptr uint32_t* e = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(eb);
        for (uint32_t r = 0; r < 16; ++r) {
            e[r * 16] = 0x3F800000;  // O: column 0 = 1 (face 0 rows 0..15, face 2 rows 16..31)
            e[512 + r * 16] = 0x3F800000;
        }
        // E2: row 0 = 1/512 (S/512 + eps); rows 1..15 = 1/512 on column 16 only (Z' row 16 = eps * 512), so rows 1..15
        // of E2 @ Z' are eps and their rsqrt is finite: sfpu_mul_bcast_col is poisoned by inf in columns 1..31 of the
        // transposed tile (2026-12-06 [M]: rsqrt(0) there gave an all-inf output, despite the header's "values in
        // columns 1..31 are ignored")
        for (uint32_t c = 0; c < 16; ++c) {
            e[1024 + c] = INV_W;
            e[1024 + 256 + c] = INV_W;
        }
        for (uint32_t r = 1; r < 16; ++r) {
            e[1024 + 256 + r * 16] = INV_W;  // face 1 row r column 0 = tile column 16
        }
    }
#ifdef OC_XPOSE_MM
    constexpr uint32_t CB_I = 17;
    cb_reserve_back(CB_I, 1);
    {
        const uint32_t ib = get_write_ptr(CB_I);
        zero_l1(ib, T4);
        noc_async_read_barrier();
        volatile tt_l1_ptr uint32_t* id = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ib);
        for (uint32_t r = 0; r < 32; ++r) {
            id[((r >> 4) * 3) * 256 + (r & 15) * 17] = 0x3F800000;  // (r, r): faces 0 and 3
        }
    }
    cb_push_back(CB_I, 1);
#endif
    cb_push_back(CB_E, 2);
    cb_push_back(CB_GAM, 1);
    cb_push_back(CB_C, 1);
    cb_push_back(CB_S, 1);
    if (j >= 14) {
        cb_push_back(CB_P, 1);
    }
}
