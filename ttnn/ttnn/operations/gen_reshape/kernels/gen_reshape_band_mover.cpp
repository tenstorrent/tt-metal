// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// gen_reshape tile_bands mover (Perf 2, whole_tile_band). Geometry: TILE, every one of W_in, W_out, H_in, H_out a
// multiple of 32 (no tile padding anywhere), not block-float. Then rows of both tensors fold over images, and with
// g = gcd(W_in, W_out) a UNIT is a pair of matching row bands: Bo = 16 * W_in / g output rows x all output columns
// <- Bi = 16 * W_out / g input rows x all input columns (Bo * W_out == Bi * W_in, both bands 16-row aligned). A 16-row
// half of a tile (faces 0+1 or 2+3) is contiguous in a TILE page, and within a unit output face-row k (flat order)
// is input face-row k (flat order). So a unit is read as whole faces (BIH x WI half-tiles), permuted in L1 with
// compile-time offsets (fully unrolled: every offset an immediate), and written as whole faces (BOH x WO half-tiles).
// Both movers of a core take the same units, mover m moving face parity m (the left / right face of every half-tile):
// 512-B (bf16) reads and writes, half the face-rows each.
// Work: each core takes floor(U / cores) whole units (in blocks of kBlockUnits that fit L1); the U % cores remainder
// units are broken into ITEMS (unit, output half-band, parity) spread over all movers, so no core carries a whole
// extra unit (lcm: 128 units on 110 cores, slowest core ~2450 -> ~2290 ns).
// Permute: the first 5/8 of a unit's face-rows are local NoC L1->L1 reads (issued first, they run under the CPU's
// copies), the rest CPU copies with 8 loads then 8 stores per face-row (the in-order core keeps loads in flight).
// Measured (chip1, Blackhole p150b, 110 cores) lcm (1,1,2048,64)->(1,1,4096,32) bf16: image path 10825 ns -> 2335 ns
// (stock ttnn.reshape 2810 ns). No raw LLK: dataflow_api NoC calls + TensorAccessor; ckernel::load_blocking as the
// CPU-store -> NoC fence (as the image path).

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "ckernel.h"

namespace {

constexpr uint32_t WI = get_compile_time_arg_val(0);   // input tile columns
constexpr uint32_t WO = get_compile_time_arg_val(1);   // output tile columns
constexpr uint32_t BIH = get_compile_time_arg_val(2);  // input half-bands per unit
constexpr uint32_t BOH = get_compile_time_arg_val(3);  // output half-bands per unit
constexpr uint32_t FR = get_compile_time_arg_val(4);   // face-row bytes (32: 2-byte elements, 64: 4-byte)
constexpr uint32_t CB_STAGE = get_compile_time_arg_val(5);
constexpr uint32_t CB_IMAGE = get_compile_time_arg_val(6);
constexpr uint32_t kBlockUnits = get_compile_time_arg_val(7);  // whole units per block (L1)
constexpr uint32_t SPLIT = 3;
constexpr uint32_t COPY = 5;
#define WTB_NOC_EIGHTHS 5
#define WTB_ZONE(name) DeviceZoneScopedN(name)

constexpr uint32_t FB = 16 * FR;
constexpr uint32_t HB = 2 * FB;
constexpr uint32_t TB = 2 * HB;
constexpr uint32_t PIECE = FB;
constexpr bool PAR = true;
constexpr uint32_t UNIT_IN = BIH * WI * PIECE;
constexpr uint32_t UNIT_OUT = BOH * WO * PIECE;
constexpr uint32_t NROWS = BOH * 16 * WO;
constexpr uint32_t IROWS = 16 * WO;
static_assert(FR == 32 || FR == 64, "face-rows of 2- or 4-byte elements");

constexpr uint32_t dst_off(uint32_t k) {
    const uint32_t r = k / WO, t = k % WO;
    return ((r / 16) * WO + t) * FB + (r % 16) * FR;
}
constexpr uint32_t src_off(uint32_t k) {
    const uint32_t r = k / WI, t = k % WI;
    return ((r / 16) * WI + t) * FB + (r % 16) * FR;
}

template <uint32_t W>
FORCE_INLINE void copy_words(uint32_t src, uint32_t dst) {
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    if constexpr (COPY == 0) {
#pragma GCC unroll 16
        for (uint32_t w = 0; w < W; ++w) {
            d[w] = s[w];
        }
    } else {
        // all loads first, then all stores: the in-order core keeps several L1 loads in flight
        uint32_t v[W];
#pragma GCC unroll 16
        for (uint32_t w = 0; w < W; ++w) {
            v[w] = s[w];
        }
#pragma GCC unroll 16
        for (uint32_t w = 0; w < W; ++w) {
            d[w] = v[w];
        }
    }
}

template <uint32_t K, uint32_t END = NROWS>
FORCE_INLINE void permute_rows(uint32_t src, uint32_t dst) {
    if constexpr (K < END) {
        if constexpr (
            COPY == 2 && FR == 32 && K + 1 < END && dst_off(K + 1) == dst_off(K) + FR &&
            src_off(K + 1) == src_off(K) + FR) {
            copy_words<16>(src + src_off(K), dst + dst_off(K));
            permute_rows<K + 2, END>(src, dst);
        } else if constexpr (COPY == 2 && FR == 32 && K + 1 < END) {
            // two independent face-rows: 16 loads in flight, then 16 stores
            volatile tt_l1_ptr uint32_t* s0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src + src_off(K));
            volatile tt_l1_ptr uint32_t* s1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src + src_off(K + 1));
            volatile tt_l1_ptr uint32_t* d0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + dst_off(K));
            volatile tt_l1_ptr uint32_t* d1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + dst_off(K + 1));
            uint32_t a[8], b[8];
#pragma GCC unroll 8
            for (uint32_t w = 0; w < 8; ++w) {
                a[w] = s0[w];
            }
#pragma GCC unroll 8
            for (uint32_t w = 0; w < 8; ++w) {
                b[w] = s1[w];
            }
#pragma GCC unroll 8
            for (uint32_t w = 0; w < 8; ++w) {
                d0[w] = a[w];
            }
#pragma GCC unroll 8
            for (uint32_t w = 0; w < 8; ++w) {
                d1[w] = b[w];
            }
            permute_rows<K + 2, END>(src, dst);
        } else {
            if constexpr (FR == 32) {
                copy_words<8>(src + src_off(K), dst + dst_off(K));
            } else {
                copy_words<8>(src + src_off(K), dst + dst_off(K));
                copy_words<8>(src + src_off(K) + 32, dst + dst_off(K) + 32);
            }
            permute_rows<K + 1, END>(src, dst);
        }
    }
}

template <uint32_t K, uint32_t END = NROWS>
FORCE_INLINE void permute_noc(uint32_t src, uint32_t dst) {
    if constexpr (K < END) {
        noc_async_read_one_packet_with_state<true>(src + src_off(K), dst + dst_off(K));
        permute_noc<K + 1, END>(src, dst);
    }
}

#ifndef WTB_NOC_ROWS
#define WTB_NOC_ROWS 0
#endif
// COPY 7: as COPY 5, but the NoC rows of all of the mover's units are issued before any CPU copy.
// COPY 5: the first NOC_ROWS face-rows by local NoC reads (issued first, run async), the rest by the CPU (batch-8).
#ifdef WTB_NOC_EIGHTHS
constexpr uint32_t NOC_ROWS = NROWS * WTB_NOC_EIGHTHS / 8;  // share of the unit's face-rows copied by NoC loopback
#else
constexpr uint32_t NOC_ROWS = WTB_NOC_ROWS < NROWS ? WTB_NOC_ROWS : NROWS;
#endif

// ---- SPLIT 2: item = (unit u, output half-band H, parity m) ----
// Reads: per input half-band touched by the item's face-rows, per input tile column, one covering run of face-rows of
// face parity m (rows [a, b] of that half-band). Staging/image use the split-1 unit layout, so offsets are src_off /
// dst_off restricted to k in [16*H*WO, 16*(H+1)*WO).
template <uint32_t H, typename Acc>
FORCE_INLINE void item_reads(const Acc& in, uint32_t u, uint32_t m, uint32_t s) {
    constexpr uint32_t k0 = 16 * H * WO, k1 = 16 * (H + 1) * WO;
    constexpr uint32_t r_lo = k0 / WI, r_hi = (k1 - 1) / WI;
#pragma GCC unroll 4
    for (uint32_t hb = r_lo / 16; hb <= r_hi / 16; ++hb) {
        const uint32_t a = r_lo > 16 * hb ? r_lo : 16 * hb;
        const uint32_t b = r_hi < 16 * hb + 15 ? r_hi : 16 * hb + 15;
        const uint32_t gh = u * BIH + hb;
        const uint32_t page0 = (gh >> 1) * WI;
        const uint32_t off = (gh & 1) * HB + m * FB + (a % 16) * FR;
        const uint32_t len = (b - a + 1) * FR;
        for (uint32_t t = 0; t < WI; ++t) {
            noc_async_read(in.get_noc_addr(page0 + t, off), s + (hb * WI + t) * FB + (a % 16) * FR, len);
        }
    }
}

template <uint32_t H>
FORCE_INLINE void item_permute(uint32_t s, uint32_t d) {
    constexpr uint32_t k0 = 16 * H * WO, k1 = 16 * (H + 1) * WO;
#ifdef WTB_NOC_EIGHTHS
    constexpr uint32_t kn = k0 + IROWS * WTB_NOC_EIGHTHS / 8;
#else
    constexpr uint32_t kn = k0 + (NOC_ROWS < IROWS ? NOC_ROWS : IROWS);
#endif
    if constexpr (COPY == 5) {
        permute_noc<k0, kn>(s, d);
        permute_rows<kn, k1>(s, d);
    } else {
        permute_rows<k0, k1>(s, d);
    }
    (void)ckernel::load_blocking(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(d + dst_off(k1 - 1)));
    if constexpr (COPY == 5) {
        noc_async_read_barrier();
    }
}

template <uint32_t H>
FORCE_INLINE void item_permute_dispatch(uint32_t h, uint32_t s, uint32_t d) {
    if constexpr (H < BOH) {
        if (h == H) {
            item_permute<H>(s, d);
        } else {
            item_permute_dispatch<H + 1>(h, s, d);
        }
    }
}

template <uint32_t H, typename Acc>
FORCE_INLINE void item_reads_dispatch(uint32_t h, const Acc& in, uint32_t u, uint32_t m, uint32_t s) {
    if constexpr (H < BOH) {
        if (h == H) {
            item_reads<H, Acc>(in, u, m, s);
        } else {
            item_reads_dispatch<H + 1, Acc>(h, in, u, m, s);
        }
    }
}

// The unrolled permutes live in their own (not inlined) functions: inlined into the block loop their 8-word copy
// batches spilled to the stack (measured lcm 2528 -> 3044 ns).
__attribute__((noinline)) void unit_permute(uint32_t sp, uint32_t d) {
    permute_noc<0, NOC_ROWS>(sp, d);
    permute_rows<NOC_ROWS>(sp, d);
    (void)ckernel::load_blocking(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(d + dst_off(NROWS - 1)));
    noc_async_read_barrier();
}

__attribute__((noinline)) void item_permute(uint32_t h, uint32_t sp, uint32_t d) { item_permute_dispatch<0>(h, sp, d); }

}  // namespace

void kernel_main() {
    constexpr auto in_args = TensorAccessorArgs<8>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    const uint32_t in_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t unit_begin = get_arg_val<uint32_t>(0);
    const uint32_t unit_count = get_arg_val<uint32_t>(1);
    const uint32_t parity = get_arg_val<uint32_t>(2);
    const auto in = TensorAccessor(in_args, in_addr, TB);
    const auto out = TensorAccessor(out_args, out_addr, TB);
    const uint32_t stage = get_write_ptr(CB_STAGE);
    const uint32_t image = get_write_ptr(CB_IMAGE);
    const uint32_t piece_off = parity * FB;
    // Whole units [unit_begin, unit_begin + unit_count) of face parity `parity`, in blocks of kBlockUnits; then items
    // [i0, i0 + n_items) (item i: unit i / (2 * BOH), output half-band (i / 2) % BOH, parity i % 2), whose reads go
    // out with the first block's and land in their own slots after the block's.
    const uint32_t i0 = get_arg_val<uint32_t>(3), n_items = get_arg_val<uint32_t>(4);
    constexpr uint32_t SSLOT = BIH * WI * FB, ISLOT = BOH * WO * FB;
    const uint32_t stage2 = stage + kBlockUnits * UNIT_IN, image2 = image + kBlockUnits * UNIT_OUT;
    const uint32_t unit_end = unit_begin + unit_count;
    uint32_t b0 = unit_begin;
    do {
        const uint32_t b1 = b0 + kBlockUnits < unit_end ? b0 + kBlockUnits : unit_end;
        {
            WTB_ZONE("g6b.read");
            uint32_t sp = stage;
            for (uint32_t u = b0; u < b1; ++u) {
                for (uint32_t h = 0; h < BIH; ++h) {
                    const uint32_t gh = u * BIH + h;
                    const uint32_t page0 = (gh >> 1) * WI;
                    const uint32_t off = (gh & 1) * HB + piece_off;
                    for (uint32_t t = 0; t < WI; ++t) {
                        noc_async_read(in.get_noc_addr(page0 + t, off), sp, PIECE);
                        sp += PIECE;
                    }
                }
            }
            if (b0 == unit_begin) {
                for (uint32_t j = 0; j < n_items; ++j) {
                    const uint32_t i = i0 + j;
                    item_reads_dispatch<0>((i >> 1) % BOH, in, i / (2 * BOH), i & 1, stage2 + j * SSLOT);
                }
            }
        }
        {
            WTB_ZONE("g6b.await");
            noc_async_read_barrier();
        }
        {
            WTB_ZONE("g6b.permute_store");
            if (b0 != unit_begin) {
                noc_async_writes_flushed();  // the previous block's writes may still source the image
            }
            noc_async_read_one_packet_set_state(get_noc_addr(stage), FR);
            for (uint32_t u = b0; u < b1; ++u) {
                const uint32_t sp = stage + (u - b0) * UNIT_IN, d = image + (u - b0) * UNIT_OUT;
                unit_permute(sp, d);
                uint32_t p = d;
                for (uint32_t h = 0; h < BOH; ++h) {
                    const uint32_t gh = u * BOH + h;
                    const uint32_t page0 = (gh >> 1) * WO;
                    const uint32_t off = (gh & 1) * HB + piece_off;
                    for (uint32_t t = 0; t < WO; ++t) {
                        noc_async_write(p, out.get_noc_addr(page0 + t, off), PIECE);
                        p += PIECE;
                    }
                }
            }
        }
        b0 = b1;
    } while (b0 < unit_end);
    if (n_items > 0) {
        WTB_ZONE("g6b.item_permute_store");
        noc_async_read_one_packet_set_state(get_noc_addr(stage), FR);
        for (uint32_t j = 0; j < n_items; ++j) {
            const uint32_t i = i0 + j, u = i / (2 * BOH), h = (i >> 1) % BOH, m = i & 1;
            const uint32_t sp = stage2 + j * SSLOT, d = image2 + j * ISLOT;
            item_permute(h, sp, d);
            const uint32_t gh = u * BOH + h;
            const uint32_t page0 = (gh >> 1) * WO;
            const uint32_t off = (gh & 1) * HB + m * FB;
            for (uint32_t t = 0; t < WO; ++t) {
                noc_async_write(d + (h * WO + t) * FB, out.get_noc_addr(page0 + t, off), FB);
            }
        }
    }
    {
        WTB_ZONE("g6b.drain");
        noc_async_write_barrier();
    }
}
