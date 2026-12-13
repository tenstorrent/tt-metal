// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// fold(channels_first=True), stride 2: an NCHW bfloat16 TILE tensor, read once, into the collapsed NHWC fold
// [1, 1, N * H/2 * W/2, 4 * C] in TILE (columns 4C..31 zero):
//   out[(n * H/2 + h) * W/2 + w][(dh * 2 + dw) * C + c] = in[n][c][2h + dh][2w + dw]
//
// The work unit is one input tile column of one band: (n, th, j), the C input tiles (n, c, th, j). They hold input rows
// 32 th .. 32 th + 31 and columns 32 j .. 32 j + 31, i.e. output h in [16 th, 16 th + 16) and w in [16 j, 16 j + 16):
// one output face (16 rows of one (n, h), as W/2 is a multiple of 16) per h. Output face f = (n * H/2 + h) * W/32 + j
// is face 0 or 2 (f mod 2) of output tile f / 2.
//
// An output face row (one output pixel) takes, per channel, the 32-bit word of input row 2h (and of 2h + 1) at its
// pixel's two columns: the pair dw = 0, 1. The face is built in a local slot whose other half (face 1 or 3, columns
// 16..31) and columns 4C..15 were zeroed once, then written out as 1 KB (face 0 + 1, or face 2 + 3) to the output tile
// wherever it is (TensorAccessor: a height-sharded L1 buffer's core, or a DRAM bank). Each data-movement RISC runs a
// contiguous range of units on its own NoC: the next unit's tiles are read (transaction id per buffer) while this
// unit's 16 faces are built and written.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"


namespace {

constexpr uint32_t TILE_BYTES = 2048;
constexpr uint32_t FACE_BYTES = 512;
constexpr uint32_t FACE_ROW_BYTES = 32;

// One output face's columns 0..4C-1 (16 rows; columns 4C..15 untouched) from the staged input tiles. src: the staged
// tile of channel 0 at face pair fh, row q (input row 2h), i.e. stage + fh * 2 * FACE_BYTES + q * FACE_ROW_BYTES; the
// channels' tiles follow at TILE_BYTES. Volatile accesses in this order (the next row's loads ahead of this row's
// stores) keep the core's load latency behind the stores.
template <uint32_t C>
FORCE_INLINE void build_face(uint32_t src, uint32_t out_face) {
    if constexpr (C == 3) {
#pragma GCC unroll 2
        for (uint32_t half = 0; half < 2; ++half) {
            // face A (output rows 0..7: input columns 0..15) then face B (rows 8..15: input columns 16..31)
            const volatile uint32_t* p0 = reinterpret_cast<const volatile uint32_t*>(src + half * FACE_BYTES);
            const volatile uint32_t* p1 = p0 + TILE_BYTES / 4;
            const volatile uint32_t* p2 = p1 + TILE_BYTES / 4;
            volatile uint32_t* o = reinterpret_cast<volatile uint32_t*>(out_face + half * 8 * FACE_ROW_BYTES);
            uint32_t a0 = p0[0], b0 = p1[0], c0 = p2[0];
            uint32_t a1 = p0[8], b1 = p1[8], c1 = p2[8];
#pragma GCC unroll 8
            for (uint32_t i = 0; i < 8; ++i) {
                // word i of a face row: dw = 0 (low half), dw = 1 (high half); +8 words: the row below (dh = 1)
                uint32_t na0 = 0, nb0 = 0, nc0 = 0, na1 = 0, nb1 = 0, nc1 = 0;
                if (i < 7) {
                    na0 = p0[i + 1];
                    nb0 = p1[i + 1];
                    nc0 = p2[i + 1];
                    na1 = p0[i + 9];
                    nb1 = p1[i + 9];
                    nc1 = p2[i + 9];
                }
                // columns (dh * 2 + dw) * 3 + c
                o[8 * i + 0] = (a0 & 0xFFFFu) | (b0 << 16);
                o[8 * i + 1] = (c0 & 0xFFFFu) | (a0 & 0xFFFF0000u);
                o[8 * i + 2] = (b0 >> 16) | (c0 & 0xFFFF0000u);
                o[8 * i + 3] = (a1 & 0xFFFFu) | (b1 << 16);
                o[8 * i + 4] = (c1 & 0xFFFFu) | (a1 & 0xFFFF0000u);
                o[8 * i + 5] = (b1 >> 16) | (c1 & 0xFFFF0000u);
                a0 = na0;
                b0 = nb0;
                c0 = nc0;
                a1 = na1;
                b1 = nb1;
                c1 = nc1;
            }
        }
    } else {
        for (uint32_t half = 0; half < 2; ++half) {
            for (uint32_t i = 0; i < 8; ++i) {
                volatile uint16_t* o =
                    reinterpret_cast<volatile uint16_t*>(out_face + (half * 8 + i) * FACE_ROW_BYTES);
                for (uint32_t c = 0; c < C; ++c) {
                    const volatile uint16_t* p = reinterpret_cast<const volatile uint16_t*>(
                        src + c * TILE_BYTES + half * FACE_BYTES + i * 4);
                    o[c] = p[0];                               // dh 0, dw 0
                    o[C + c] = p[1];                           // dh 0, dw 1
                    o[2 * C + c] = p[FACE_ROW_BYTES / 2];      // dh 1, dw 0
                    o[3 * C + c] = p[FACE_ROW_BYTES / 2 + 1];  // dh 1, dw 1
                }
            }
        }
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t C = get_compile_time_arg_val(0);   // channels (4C <= 16)
    constexpr uint32_t Ht = get_compile_time_arg_val(1);  // input tile rows (H / 32)
    constexpr uint32_t Wt = get_compile_time_arg_val(2);  // input tile columns (W / 32) = output faces per h
    constexpr uint32_t stage_cb = get_compile_time_arg_val(3);
    constexpr uint32_t ring_cb = get_compile_time_arg_val(4);
    constexpr uint32_t ring_slots = get_compile_time_arg_val(5);  // output faces built before their writes are flushed
    constexpr auto in_args = TensorAccessorArgs<6>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    constexpr uint32_t Hh = Ht * 16;                  // output h per image
    constexpr uint32_t UNIT_BYTES = C * TILE_BYTES;  // one staging buffer: a unit's C tiles
    constexpr uint32_t SLOT_BYTES = 2 * FACE_BYTES;  // face 0 + 1 (or 2 + 3) of an output tile

    const uint32_t in_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t unit_start = get_arg_val<uint32_t>(2);
    const uint32_t unit_count = get_arg_val<uint32_t>(3);
    const uint32_t role = get_arg_val<uint32_t>(4);
    if (unit_count == 0) {
        return;
    }
    const auto in = TensorAccessor(in_args, in_addr, TILE_BYTES);
    const auto out = TensorAccessor(out_args, out_addr, TILE_BYTES);
    // this RISC's two staging buffers (64-byte aligned: DRAM reads) and its ring of output slots
    const uint32_t stage = ((get_write_ptr(stage_cb) + 63) & ~63u) + role * 2 * UNIT_BYTES;
    const uint32_t ring = get_write_ptr(ring_cb) + role * ring_slots * SLOT_BYTES;

    // the slots: zero once (a built face writes its columns 0..4C-1 only)
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t s = 0; s < 2 * ring_slots; ++s) {
        noc_async_read(zeros, ring + s * FACE_BYTES, FACE_BYTES);
    }
    noc_async_read_barrier();

    // a unit's C tiles into staging buffer b, under transaction id 1 + b
    auto read_unit = [&](uint32_t u, uint32_t b) {
        const uint32_t n = u / (Ht * Wt);
        const uint32_t rem = u - n * (Ht * Wt);  // th * Wt + j
        noc_async_read_set_trid(1 + b);
        uint32_t tile_id = n * C * Ht * Wt + rem;
        for (uint32_t c = 0; c < C; ++c) {
            noc_async_read(in.get_noc_addr(tile_id), stage + b * UNIT_BYTES + c * TILE_BYTES, TILE_BYTES);
            tile_id += Ht * Wt;
        }
    };

    read_unit(unit_start, 0);
    uint32_t slot = 0;
    for (uint32_t k = 0; k < unit_count; ++k) {
        const uint32_t u = unit_start + k;
        const uint32_t b = k & 1;
        if (k + 1 < unit_count) {
            read_unit(u + 1, b ^ 1);  // the next unit's tiles while this one's faces are built
        }
        noc_async_read_barrier_with_trid(1 + b);
        asm volatile("" ::: "memory");

        const uint32_t n = u / (Ht * Wt);
        const uint32_t rem = u - n * (Ht * Wt);
        const uint32_t th = rem / Wt;
        const uint32_t j = rem - th * Wt;
        uint32_t f = (n * Hh + 16 * th) * Wt + j;  // the face of h = 16 th; + Wt per h
        const uint32_t tiles = stage + b * UNIT_BYTES;
        for (uint32_t hl = 0; hl < 16; ++hl, f += Wt) {
            // input row 2 hl of the unit's tiles: face pair hl / 8, row (2 hl) mod 16
            const uint32_t src = tiles + (hl >> 3) * 2 * FACE_BYTES + ((2 * hl) & 15) * FACE_ROW_BYTES;
            const uint32_t slot_l1 = ring + slot * SLOT_BYTES;
            build_face<C>(src, slot_l1);
            noc_async_write(slot_l1, out.get_noc_addr(f >> 1, (f & 1) * SLOT_BYTES), SLOT_BYTES);
            if (++slot == ring_slots) {
                slot = 0;
                noc_async_writes_flushed();  // the ring's faces have left before they are rebuilt
            }
        }
    }
    noc_async_read_set_trid(0);
    noc_async_write_barrier();
}
