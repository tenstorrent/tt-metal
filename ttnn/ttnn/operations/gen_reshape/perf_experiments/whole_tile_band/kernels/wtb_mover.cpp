// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// whole_tile_band bench mover (perf experiment, not the op).
//
// Unit = a pair of matching row bands: Bo = 16*BOH output rows x all W_out columns  <-  Bi = 16*BIH input rows x all
// W_in columns (Bo*W_out == Bi*W_in, both bands 16-row aligned). A 16-row half of a tile (faces 0+1 or 2+3) is
// contiguous in a TILE page, so the unit's input is BIH*WI contiguous half-tile reads and its output BOH*WO contiguous
// half-tile writes. Within the unit, output face-row k (flat order) is input face-row k (flat order), so the permute
// offsets are pure functions of k and the compile-time geometry: the loop is fully unrolled and every offset is an
// immediate.
//
// SPLIT 0: a mover owns whole units. SPLIT 1: both movers of a core take the same units, mover m moves face parity m
// (left/right face of every half-tile): 512-B reads/writes, half the face-rows, same m-independent offset table.
// COPY 0: volatile word-by-word copy (the op's current copy_run: lw/sw pairs, each sw waits on its lw).
// COPY 1: load 8 words (one face-row) into registers, then store 8.  COPY 2: load 16 (two face-rows), store 16.
// COPY 3: local NoC L1->L1 read per face-row (one-packet with_state), no CPU data touch.
// COPY 4: batch-8 copy in a rolled loop (offsets computed per face-row): small code, instruction-cache friendly.
// No raw LLK: dataflow_api NoC calls + TensorAccessor; ckernel::load_blocking as the store->NoC fence (as the op).

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "ckernel.h"

#ifdef WTB_ZONES
#define WTB_ZONE(name) DeviceZoneScopedN(name)
#else
#define WTB_ZONE(name)
#endif

namespace {

constexpr uint32_t WI = get_compile_time_arg_val(0);   // input tile columns
constexpr uint32_t WO = get_compile_time_arg_val(1);   // output tile columns
constexpr uint32_t BIH = get_compile_time_arg_val(2);  // input half-bands per unit
constexpr uint32_t BOH = get_compile_time_arg_val(3);  // output half-bands per unit
constexpr uint32_t SPLIT = get_compile_time_arg_val(4);
constexpr uint32_t COPY = get_compile_time_arg_val(5);
constexpr uint32_t FR = get_compile_time_arg_val(6);  // face-row bytes (32 bf16, 64 fp32)
constexpr uint32_t CB_STAGE = get_compile_time_arg_val(7);
constexpr uint32_t CB_IMAGE = get_compile_time_arg_val(8);

constexpr uint32_t FB = 16 * FR;  // face bytes
constexpr uint32_t HB = 2 * FB;   // half-tile bytes
constexpr uint32_t TB = 2 * HB;   // tile bytes
constexpr uint32_t PIECE = SPLIT ? FB : HB;
constexpr bool PAR = SPLIT != 0;
static_assert(
    COPY != 6 || SPLIT == 1, "COPY 6 needs SPLIT 1");  // parity layouts (split 1 and 2)   // bytes per read/write piece
constexpr uint32_t IN_PIECES = BIH * WI;
constexpr uint32_t OUT_PIECES = BOH * WO;
constexpr uint32_t UNIT_IN = IN_PIECES * PIECE;
constexpr uint32_t UNIT_OUT = OUT_PIECES * PIECE;
// face-rows per unit moved by one mover
constexpr uint32_t NROWS = SPLIT ? BOH * 16 * WO : BOH * 16 * WO * 2;
constexpr uint32_t IROWS = 16 * WO;  // face-rows of one split-2 item (one output half-band, one parity)

// Offsets of face-row k within the unit's staging / image.
constexpr uint32_t dst_off(uint32_t k) {
    if constexpr (PAR) {
        const uint32_t r = k / WO, t = k % WO;
        return ((r / 16) * WO + t) * FB + (r % 16) * FR;
    } else {
        const uint32_t r = k / (2 * WO), f = k % (2 * WO);
        return (((r / 16) * WO + f / 2) * 2 + f % 2) * FB + (r % 16) * FR;
    }
}
constexpr uint32_t src_off(uint32_t k) {
    if constexpr (PAR) {
        const uint32_t r = k / WI, t = k % WI;
        return ((r / 16) * WI + t) * FB + (r % 16) * FR;
    } else {
        const uint32_t r = k / (2 * WI), f = k % (2 * WI);
        return (((r / 16) * WI + f / 2) * 2 + f % 2) * FB + (r % 16) * FR;
    }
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

}  // namespace

void kernel_main() {
    constexpr auto in_args = TensorAccessorArgs<9>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    const uint32_t in_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t unit_begin = get_arg_val<uint32_t>(0);
    const uint32_t unit_count = get_arg_val<uint32_t>(1);
    const uint32_t parity = get_arg_val<uint32_t>(2);
    if (SPLIT != 3 && unit_count == 0) {
        return;
    }
    const auto in = TensorAccessor(in_args, in_addr, TB);
    const auto out = TensorAccessor(out_args, out_addr, TB);
    const uint32_t stage = get_write_ptr(CB_STAGE);
    const uint32_t image = get_write_ptr(CB_IMAGE);
    const uint32_t piece_off = SPLIT ? parity * FB : 0;
    if constexpr (SPLIT == 3) {
        // whole (unit, parity) halves for the core's floor(U/C) units, plus remainder units broken into items
        // (unit, output half-band, parity) spread one-ish per mover. args: unit_begin, unit_count, parity,
        // item_begin, item_count (item index over all units: u = i / (2*BOH)).
        constexpr uint32_t SSLOT = BIH * WI * FB, ISLOT = BOH * WO * FB;
        const uint32_t i0 = get_arg_val<uint32_t>(3), n_items = get_arg_val<uint32_t>(4);
        const uint32_t stage2 = stage + unit_count * UNIT_IN, image2 = image + unit_count * UNIT_OUT;
        {
            WTB_ZONE("wtb.read");
            uint32_t sp = stage;
            for (uint32_t u = unit_begin; u < unit_begin + unit_count; ++u) {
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
            for (uint32_t j = 0; j < n_items; ++j) {
                const uint32_t i = i0 + j;
                item_reads_dispatch<0>((i >> 1) % BOH, in, i / (2 * BOH), i & 1, stage2 + j * SSLOT);
            }
        }
        {
            WTB_ZONE("wtb.await");
            noc_async_read_barrier();
        }
        if constexpr (COPY == 5) {
            noc_async_read_one_packet_set_state(get_noc_addr(stage), FR);
        }
        for (uint32_t i = 0; i < unit_count; ++i) {
            const uint32_t u = unit_begin + i;
            const uint32_t sp = stage + i * UNIT_IN, d = image + i * UNIT_OUT;
            {
                WTB_ZONE("wtb.permute");
                if constexpr (COPY == 5) {
                    permute_noc<0, NOC_ROWS>(sp, d);
                    permute_rows<NOC_ROWS>(sp, d);
                } else {
                    permute_rows<0>(sp, d);
                }
                (void)ckernel::load_blocking(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(d + dst_off(NROWS - 1)));
                if constexpr (COPY == 5) {
                    noc_async_read_barrier();
                }
            }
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
        for (uint32_t j = 0; j < n_items; ++j) {
            const uint32_t i = i0 + j, u = i / (2 * BOH), h = (i >> 1) % BOH, m = i & 1;
            const uint32_t sp = stage2 + j * SSLOT, d = image2 + j * ISLOT;
            {
                WTB_ZONE("wtb.permute");
                item_permute_dispatch<0>(h, sp, d);
            }
            const uint32_t gh = u * BOH + h;
            const uint32_t page0 = (gh >> 1) * WO;
            const uint32_t off = (gh & 1) * HB + m * FB;
            for (uint32_t t = 0; t < WO; ++t) {
                noc_async_write(d + (h * WO + t) * FB, out.get_noc_addr(page0 + t, off), FB);
            }
        }
        {
            WTB_ZONE("wtb.drain");
            noc_async_write_barrier();
        }
        return;
    }
    if constexpr (SPLIT == 2) {
        // runtime args: item_begin, item_count; item i -> u = i / (2*BOH), h = (i/2) % BOH, m = i % 2
        constexpr uint32_t SSLOT = BIH * WI * FB, ISLOT = BOH * WO * FB;
        const uint32_t i0 = unit_begin, n = unit_count;
        {
            WTB_ZONE("wtb.read");
            for (uint32_t j = 0; j < n; ++j) {
                const uint32_t i = i0 + j;
                item_reads_dispatch<0>((i >> 1) % BOH, in, i / (2 * BOH), i & 1, stage + j * SSLOT);
            }
        }
        {
            WTB_ZONE("wtb.await");
            noc_async_read_barrier();
        }
        if constexpr (COPY == 3 || COPY == 5) {
            noc_async_read_one_packet_set_state(get_noc_addr(stage), FR);
        }
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t i = i0 + j, u = i / (2 * BOH), h = (i >> 1) % BOH, m = i & 1;
            const uint32_t s = stage + j * SSLOT, d = image + j * ISLOT;
            {
                WTB_ZONE("wtb.permute");
                item_permute_dispatch<0>(h, s, d);
            }
            {
                WTB_ZONE("wtb.store");
                const uint32_t gh = u * BOH + h;
                const uint32_t page0 = (gh >> 1) * WO;
                const uint32_t off = (gh & 1) * HB + m * FB;
                for (uint32_t t = 0; t < WO; ++t) {
                    noc_async_write(d + (h * WO + t) * FB, out.get_noc_addr(page0 + t, off), FB);
                }
            }
        }
        {
            WTB_ZONE("wtb.drain");
            noc_async_write_barrier();
        }
        return;
    }

    {
        WTB_ZONE("wtb.read");
        uint32_t s = stage;
        if constexpr (COPY == 6) {
            // direct: one face-row DRAM read per face-row, landing in output order (no L1 permute)
            for (uint32_t i = 0; i < unit_count; ++i) {
                const uint32_t u = unit_begin + i;
                const uint32_t d = image + i * UNIT_OUT;
                for (uint32_t h = 0; h < BIH; ++h) {
                    const uint32_t gh = u * BIH + h;
                    const uint32_t page0 = (gh >> 1) * WI;
                    const uint32_t off = (gh & 1) * HB + piece_off;
                    for (uint32_t t = 0; t < WI; ++t) {
                        const uint64_t a = in.get_noc_addr(page0 + t, off);
#pragma GCC unroll 16
                        for (uint32_t row = 0; row < 16; ++row) {
                            noc_async_read_one_packet(a + row * FR, d + dst_off((h * 16 + row) * WI + t), FR);
                        }
                    }
                }
            }
        } else {
            for (uint32_t u = unit_begin; u < unit_begin + unit_count; ++u) {
                const uint32_t gh0 = u * BIH;
                for (uint32_t h = 0; h < BIH; ++h) {
                    const uint32_t gh = gh0 + h;
                    const uint32_t page0 = (gh >> 1) * WI;
                    const uint32_t off = (gh & 1) * HB + piece_off;
                    for (uint32_t t = 0; t < WI; ++t) {
                        noc_async_read(in.get_noc_addr(page0 + t, off), s, PIECE);
                        s += PIECE;
                    }
                }
            }
        }
    }
    {
        WTB_ZONE("wtb.await");
        noc_async_read_barrier();  // also invalidates the RISC-V L1 cache
    }
    if constexpr (COPY == 3 || COPY == 5 || COPY == 7) {
        noc_async_read_one_packet_set_state(get_noc_addr(stage), FR);
    }
    if constexpr (COPY == 7) {
        // hybrid across units: NoC face-rows of every unit issued first, then the CPU face-rows of every unit,
        // so the NoC loopback copies of all units run under the CPU copies.
        WTB_ZONE("wtb.permute");
        for (uint32_t i = 0; i < unit_count; ++i) {
            permute_noc<0, NOC_ROWS>(stage + i * UNIT_IN, image + i * UNIT_OUT);
        }
        for (uint32_t i = 0; i < unit_count; ++i) {
            permute_rows<NOC_ROWS>(stage + i * UNIT_IN, image + i * UNIT_OUT);
        }
        (void)ckernel::load_blocking(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(image + (unit_count - 1) * UNIT_OUT + dst_off(NROWS - 1)));
        noc_async_read_barrier();
    }
    for (uint32_t i = 0; i < unit_count; ++i) {
        const uint32_t u = unit_begin + i;
        const uint32_t s = stage + i * UNIT_IN;
        const uint32_t d = image + i * UNIT_OUT;
        {
            WTB_ZONE("wtb.permute");
            if constexpr (COPY == 6 || COPY == 7) {
            } else if constexpr (COPY == 3) {
                permute_noc<0>(s, d);
                noc_async_read_barrier();
            } else if constexpr (COPY == 5) {
                permute_noc<0, NOC_ROWS>(s, d);
                permute_rows<NOC_ROWS>(s, d);
                (void)ckernel::load_blocking(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(d + dst_off(NROWS - 1)));
                noc_async_read_barrier();
            } else if constexpr (COPY == 4) {
                // rolled loop (instruction-cache friendly): offsets computed per face-row
#pragma GCC unroll 2
                for (uint32_t k = 0; k < NROWS; ++k) {
                    copy_words<8>(s + src_off(k), d + dst_off(k));
                    if constexpr (FR == 64) {
                        copy_words<8>(s + src_off(k) + 32, d + dst_off(k) + 32);
                    }
                }
                (void)ckernel::load_blocking(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(d + dst_off(NROWS - 1)));
            } else {
                permute_rows<0>(s, d);
                (void)ckernel::load_blocking(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(d + dst_off(NROWS - 1)));
            }
        }
        {
            WTB_ZONE("wtb.store");
            const uint32_t gh0 = u * BOH;
            uint32_t p = d;
            for (uint32_t h = 0; h < BOH; ++h) {
                const uint32_t gh = gh0 + h;
                const uint32_t page0 = (gh >> 1) * WO;
                const uint32_t off = (gh & 1) * HB + piece_off;
                for (uint32_t t = 0; t < WO; ++t) {
                    noc_async_write(p, out.get_noc_addr(page0 + t, off), PIECE);
                    p += PIECE;
                }
            }
        }
    }
    {
        WTB_ZONE("wtb.drain");
        noc_async_write_barrier();
    }
}
