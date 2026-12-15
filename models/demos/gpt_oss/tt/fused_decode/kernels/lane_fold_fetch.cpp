// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Lane sampler fold, fetch (dflash/batched.py _LaneSample, DFLASH_SAMPLE_FOLD=F): the topk of the folded logits y
// (y[j] = max_k x[j + k H]) gives each row's top-32 positions j; every element of the row's top 32 lies at one of them
// (an element at position j has y[j] >= it, and fewer than 32 positions hold a larger maximum). This kernel reads the
// candidates x[j + k H] (k < F, j + k H < W) from the BF16 logits x16, keeps the row's top 32 by (value desc, column
// asc) and writes them as the sampler's per-device lists: [R, 32] FP32 values (the BF16 values) and [R, 32] FP32
// device-local columns. Rows r_lo .. r_hi - 1 of row tile rt on this core.
// runtime args: [rt, r_lo, r_hi]; common runtime args: [idx_addr, x16_addr, vals_addr, cols_addr]
// compile-time args: [cb, NT, H, W, F, accessors (idx [R, 32] UINT16 tiles, x16, vals, cols)]
// SRC_BFP8 (DFLASH_SAMPLE_NOX16, BFP8_b logits): x16 is the logits as stored (1088 B tiles: 64 shared exponents, one
// per face row, then 1024 sign-magnitude bytes); each candidate's BF16 value decoded exactly (the unpacker's
// conversion). NOX16 with BF16 logits: x16 is the logits themselves (no define).
// SEG (DFLASH_SAMPLE_SEG = S): the topk ran on y segment-major ([S R, H / S]: row s R + r holds positions s H / S ..
// of row r); idx is then [S R, 32] UINT16 segment-local positions and a 5th accessor gives their BF16 values: each
// row's top 32 positions are merged here from its S x 32 by (value desc, position asc).
// MERGE (DFLASH_SAMPLE_MERGE): vals and cols are one [R, 64] FP32 tensor (vals_addr == cols_addr): row tile rt's values
// in tile 2 rt, its columns in tile 2 rt + 1 (one all-gather for both lists)

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

namespace {
inline int32_t bf16_key(uint32_t b) {
    if ((b & 0x7FFF) == 0) {
        b = 0;
    }
    int32_t k = static_cast<int32_t>(static_cast<int16_t>(static_cast<uint16_t>(b)));
    return k < 0 ? (k ^ 0x7FFF) : k;
}
// BFP8_b (shared exponent e, sign-magnitude byte m: value (m & 0x7F) 2^(e - 127 - 6)) -> its BF16 bits (exact: <= 7
// significant bits); a zero magnitude -> +0 (the order key treats -0 as +0)
inline uint32_t bfp8_bf16(uint32_t e, uint32_t m) {
    uint32_t man = m & 0x7F;
    if (man == 0) {
        return 0;
    }
    const uint32_t lead = 31 - __builtin_clz(man);  // (0 .. 6)
    const uint32_t sh = 6 - lead;
    man = (man << sh) & 0x3F;
    const uint32_t ex = e - sh;
    return ((m & 0x80) << 8) | ((ex & 0xFF) << 7) | (man << 1);
}
}  // namespace

void kernel_main() {
    const uint32_t rt = get_arg_val<uint32_t>(0);
    const uint32_t r_lo = get_arg_val<uint32_t>(1);
    const uint32_t r_hi = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t H = get_compile_time_arg_val(2);
    constexpr uint32_t W = get_compile_time_arg_val(3);
    constexpr uint32_t F = get_compile_time_arg_val(4);
    constexpr auto i_args = TensorAccessorArgs<5>();
    constexpr auto x_args = TensorAccessorArgs<i_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto c_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    const auto s_i = TensorAccessor(i_args, get_common_arg_val<uint32_t>(0), 2048);
#ifdef SRC_BFP8
    constexpr uint32_t XB = 1088, BLK = 128;  // (per candidate: the exponent block, the mantissa block)
#else
    constexpr uint32_t XB = 2048, BLK = 64;
#endif
    const auto s_x = TensorAccessor(x_args, get_common_arg_val<uint32_t>(1), XB);
    const auto s_v = TensorAccessor(v_args, get_common_arg_val<uint32_t>(2), 4096);
    const auto s_c = TensorAccessor(c_args, get_common_arg_val<uint32_t>(3), 4096);
#ifdef SEG
    constexpr auto sv_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    const auto s_sv = TensorAccessor(sv_args, get_common_arg_val<uint32_t>(4), 2048);
#endif

    // L1: [idx tile 2048 | candidate blocks 32 F x 64 B | out vals tile 4096 | out cols tile 4096 | list 32 x [key, col] |
    // candidate columns 32 F x 4 B] (the columns in L1, not on the small data-movement stack)
    cb_reserve_back(cb, 1);
    const uint32_t base = (get_write_ptr(cb) + 63) & ~63u;
    const uint32_t ib = base, cbk = ib + 2048, vb = cbk + 32 * F * BLK, cob = vb + 4096, lb = cob + 4096, colb = lb + 256;
#ifdef MERGE
    const uint32_t vpage = 2 * rt, cpage = 2 * rt + 1;
#else
    const uint32_t vpage = rt, cpage = rt;
#endif
#ifndef SEG
    noc_async_read_tile(rt, s_i, ib);
    noc_async_read_barrier();
    invalidate_l1_cache();
#endif
    const volatile tt_l1_ptr uint16_t* I = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ib);
    volatile tt_l1_ptr uint32_t* V = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(vb);
    volatile tt_l1_ptr uint32_t* C = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cob);
    volatile tt_l1_ptr uint32_t* L = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lb);
    for (uint32_t r = r_lo; r < r_hi; ++r) {
        // the row's candidate columns and their 64 B blocks of x16 (BF16 tile: face (r / 16) 2 + c / 16, face row r % 16:
        // 32 B at face * 512 + (r % 16) * 32; the aligned 64 B block holding it)
        volatile tt_l1_ptr uint32_t* col = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(colb);
#ifdef SEG
        // the row's S x 32 (value, segment-local position) -> its top 32 positions (value desc, position asc) in P
        volatile tt_l1_ptr uint32_t* P = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(colb + 32 * F * 4);
        {
            const uint32_t fo = (r / 16) * 1024 + (r % 16) * 32;  // (face 2 (r / 16) row r % 16; face + 1 at + 512)
            for (uint32_t sg = 0; sg < SEG; ++sg) {
                const uint32_t t = sg * SEG_RT + rt;
                for (uint32_t h = 0; h < 2; ++h) {
                    const uint32_t o = fo + h * 512;
                    noc_async_read(s_sv.get_noc_addr(t) + (o & ~63u), ib + (sg * 4 + h) * 64, 64);
                    noc_async_read(s_i.get_noc_addr(t) + (o & ~63u), ib + (sg * 4 + 2 + h) * 64, 64);
                }
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            uint32_t m = 0;
            for (uint32_t sg = 0; sg < SEG; ++sg) {
                for (uint32_t c = 0; c < 32; ++c) {
                    const uint32_t h = c / 16, o = ((fo + h * 512) & 63u) / 2 + c % 16;
                    const uint32_t vb_ = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ib + (sg * 4 + h) * 64)[o];
                    const uint32_t x = sg * SEG_HS + reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ib + (sg * 4 + 2 + h) * 64)[o];
                    const int32_t key = bf16_key(vb_);
                    if (m == 32) {
                        const int32_t lk = static_cast<int32_t>(L[62]);
                        if (!(key > lk || (key == lk && x < L[63]))) {
                            continue;
                        }
                    }
                    uint32_t p = m < 32 ? m++ : 31;
                    while (p > 0) {
                        const int32_t pk = static_cast<int32_t>(L[2 * p - 2]);
                        if (!(key > pk || (key == pk && x < L[2 * p - 1]))) {
                            break;
                        }
                        L[2 * p] = L[2 * p - 2];
                        L[2 * p + 1] = L[2 * p - 1];
                        --p;
                    }
                    L[2 * p] = static_cast<uint32_t>(key);
                    L[2 * p + 1] = x;
                }
            }
            for (uint32_t c = 0; c < 32; ++c) {
                P[c] = L[2 * c + 1];
            }
        }
#endif
        uint32_t nc = 0;
        for (uint32_t c = 0; c < 32; ++c) {
#ifdef SEG
            const uint32_t j = P[c];
#else
            const uint32_t j = I[((r / 16) * 2 + c / 16) * 256 + (r % 16) * 16 + c % 16];
#endif
            for (uint32_t k = 0; k < F; ++k) {
                const uint32_t x = j + k * H;
                if (x >= W) {
                    break;
                }
                const uint32_t ct = x / 32, cc = x % 32;
#ifdef SRC_BFP8
                const uint32_t moff = 64 + ((r / 16) * 2 + cc / 16) * 256 + (r % 16) * 16 + cc % 16;
                const uint64_t ta = s_x.get_noc_addr(rt * NT + ct);
                noc_async_read(ta, cbk + nc * BLK, 64);  // (all 64 exponents)
                noc_async_read(ta + (moff & ~63u), cbk + nc * BLK + 64, 64);
#else
                const uint32_t off = ((r / 16) * 2 + cc / 16) * 512 + (r % 16) * 32 + (cc % 16) * 2;
                noc_async_read(s_x.get_noc_addr(rt * NT + ct) + (off & ~63u), cbk + nc * BLK, 64);
#endif
                col[nc++] = x;
            }
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        // top 32 by (key desc, column asc): insertion into a sorted list
        uint32_t m = 0;
        for (uint32_t q = 0; q < nc; ++q) {
            const uint32_t x = col[q], cc = x % 32;
#ifdef SRC_BFP8
            const uint32_t face = (r / 16) * 2 + cc / 16;
            const uint32_t moff = 64 + face * 256 + (r % 16) * 16 + cc % 16;
            const volatile tt_l1_ptr uint8_t* blk = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(cbk + q * BLK);
            const uint32_t b = bfp8_bf16(blk[face * 16 + r % 16], blk[64 + (moff & 63u)]);
#else
            const uint32_t off = ((r / 16) * 2 + cc / 16) * 512 + (r % 16) * 32 + (cc % 16) * 2;
            const uint32_t b = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cbk + q * BLK)[(off & 63u) / 2];
#endif
            const int32_t key = bf16_key(b);
            if (m == 32) {
                const int32_t lk = static_cast<int32_t>(L[62]);
                if (!(key > lk || (key == lk && x < L[63]))) {
                    continue;
                }
            }
            uint32_t p = m < 32 ? m++ : 31;
            while (p > 0) {
                const int32_t pk = static_cast<int32_t>(L[2 * p - 2]);
                if (!(key > pk || (key == pk && x < L[2 * p - 1]))) {
                    break;
                }
                L[2 * p] = L[2 * p - 2];
                L[2 * p + 1] = L[2 * p - 1];
                --p;
            }
            L[2 * p] = static_cast<uint32_t>(key);
            L[2 * p + 1] = x;
        }
        // the row's 32 outputs (FP32 tile: face (r / 16) 2 + c / 16, row r % 16): the BF16 value as FP32 bits, the
        // column as FP32; a short list (fewer than 32 candidates) padded with -inf / column W (never drawn)
        for (uint32_t c = 0; c < 32; ++c) {
            const uint32_t o = ((r / 16) * 2 + c / 16) * 256 + (r % 16) * 16 + c % 16;
            uint32_t vbits = 0xFF800000u, cbits;
            float cf = static_cast<float>(W);
            if (c < m) {
                int32_t k = static_cast<int32_t>(L[2 * c]);
                k = k < 0 ? (k ^ 0x7FFF) : k;
                vbits = (static_cast<uint32_t>(k) & 0xFFFF) << 16;
                cf = static_cast<float>(L[2 * c + 1]);
            }
            __builtin_memcpy(&cbits, &cf, 4);
            V[o] = vbits;
            C[o] = cbits;
        }
        for (uint32_t h = 0; h < 2; ++h) {  // (the row's two 64 B face rows in each output tile)
            const uint32_t off = ((r / 16) * 2 + h) * 1024 + (r % 16) * 64;
            noc_async_write(vb + off, s_v.get_noc_addr(vpage) + off, 64);
            noc_async_write(cob + off, s_c.get_noc_addr(cpage) + off, 64);
        }
    }
    noc_async_write_barrier();
}
