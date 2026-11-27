// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Refinement 4 (op_design.md, Blocking Model "Tile geometry"): the ONE source of the operand page maps and of the
// K-tail mask, shared by every reader / injector path that lands an operand.
//
// Page maps (host defines, all 0 = the Phase 0 maps byte-for-byte):
//   GM_A_T       transpose_a: A is stored (..., K, M). Logical tile (folded row rf, k) of image b = rf / img_m,
//                row r = rf % img_m lives at page b * (Kt * img_m) + k * img_m + r (else rf * Kt + k).
//   GM_A_IMG_M   img_m_tiles (A's tile rows per image; the transposed map's stride).
//   GM_A_SHARED  batched_shared_a: A's batch stride is 0 -- every batch of B reads the same A rows.
//   GM_B_T       transpose_b: B is stored (..., N, K). Tile (k, n) of a batch lives at page n * Kt + k (else k * Nt +
//   n).
//
// K-tail mask (GM_K_TAIL = valid K lanes of the last K tile, 32 = aligned: compiled out): every B tile of K row
// Kt - 1 that lands in L1 has its padded K lanes zeroed before it is pushed or forwarded -- rows [k_tail, 32) of the
// stored tile, columns under GM_B_T. Format-aware (GM_B_FMT): 16- / 32-bit elements are zeroed; bfp8 / bfp4 mantissa
// bytes / nibbles are zeroed and the shared exponents left alone (a zero mantissa is a zero element). With B's
// padded K lanes zero, A's (finite) padding multiplies zeros: no K padding reaches the output, whatever A holds.
// Bulk ranges go out as NoC zero transfers (the DM engine moves them); only the few sub-16-byte lane fragments of a
// column mask are written by the RISC.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/core_local_mem.h"

#ifndef GM_A_T
#define GM_A_T 0
#endif
#ifndef GM_A_IMG_M
#define GM_A_IMG_M 1
#endif
#ifndef GM_A_SHARED
#define GM_A_SHARED 0
#endif
#ifndef GM_B_T
#define GM_B_T 0
#endif
#ifndef GM_K_TAIL
#define GM_K_TAIL 32
#endif
// B's tile format for the mask: 0 = 16-bit float, 1 = fp32, 2 = bfp8, 3 = bfp4.
#ifndef GM_B_FMT
#define GM_B_FMT 0
#endif

namespace gm_op {

constexpr bool a_t = GM_A_T != 0;
constexpr bool a_shared = GM_A_SHARED != 0;
constexpr bool b_t = GM_B_T != 0;
constexpr uint32_t img_m = GM_A_IMG_M;
constexpr uint32_t k_tail = GM_K_TAIL;
static_assert(k_tail >= 1 && k_tail <= 32);
static_assert(img_m >= 1);

// A's folded / batched row of (batch, row within the batch): a shared A has batch stride 0.
FORCE_INLINE uint32_t a_row(uint32_t batch, uint32_t row, uint32_t rows_per_batch) {
    return (a_shared ? 0 : batch * rows_per_batch) + row;
}

// A page of logical tile (folded row rf, k).
FORCE_INLINE uint32_t a_page(uint32_t rf, uint32_t k, uint32_t kt) {
    if constexpr (a_t) {
        const uint32_t b = rf / img_m;
        const uint32_t r = rf - b * img_m;
        return b * kt * img_m + k * img_m + r;
    } else {
        return rf * kt + k;
    }
}

// B pages: page(k, n) = b_col_base(batch_base, n0) + k * b_k_step(Nt) + (n - n0) * b_n_step(Kt).
FORCE_INLINE uint32_t b_col_base(uint32_t batch_base, uint32_t col, uint32_t kt) {
    return batch_base + (b_t ? col * kt : col);
}
FORCE_INLINE uint32_t b_k_step(uint32_t nt) { return b_t ? 1 : nt; }
FORCE_INLINE uint32_t b_n_step(uint32_t kt) { return b_t ? kt : 1; }

// ---------------------------------------------------------------------------------------------------------------
// K-tail mask
// ---------------------------------------------------------------------------------------------------------------
namespace mask {

constexpr uint32_t fmt = GM_B_FMT;
static_assert(fmt <= 3);
constexpr uint32_t elem_bits = fmt == 0 ? 16 : fmt == 1 ? 32 : fmt == 2 ? 8 : 4;
constexpr uint32_t data_off = fmt >= 2 ? 64 : 0;    // bfp: 4 faces x 16 shared exponents precede the mantissas
constexpr uint32_t row_bytes = 16 * elem_bits / 8;  // one 16-element face row
constexpr uint32_t face_bytes = 16 * row_bytes;
constexpr uint32_t NOC_ZERO_MIN = 128;  // shorter ranges are cheaper as RISC stores than as a NoC transfer

FORCE_INLINE void cpu_zero(uint32_t addr, uint32_t bytes) {
    while (bytes != 0 && (addr & 3)) {
        *reinterpret_cast<volatile tt_l1_ptr uint8_t*>(addr) = 0;
        ++addr;
        --bytes;
    }
    for (; bytes >= 4; bytes -= 4, addr += 4) {
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr) = 0;
    }
    for (; bytes != 0; --bytes, ++addr) {
        *reinterpret_cast<volatile tt_l1_ptr uint8_t*>(addr) = 0;
    }
}

// Zero [addr, addr + bytes): the 16-byte-aligned body of a long range on the NoC (retired by the caller's
// write_zeros_l1_barrier), the rest by the RISC.
FORCE_INLINE void zero(const Noc& noc, uint32_t addr, uint32_t bytes) {
    if (bytes >= NOC_ZERO_MIN) {
        const uint32_t head = (16 - (addr & 15)) & 15;
        cpu_zero(addr, head);
        addr += head;
        bytes -= head;
        const uint32_t body = bytes & ~15u;
        noc.async_write_zeros(CoreLocalMem<uint32_t>(addr), body);
        addr += body;
        bytes -= body;
    }
    cpu_zero(addr, bytes);
}

// Elements [c0, 16) of one 16-element face row.
FORCE_INLINE void zero_row_tail(uint32_t row_addr, uint32_t c0) {
    if constexpr (elem_bits == 4) {
        if (c0 & 1) {  // element c0 is the high nibble of its byte (element 2i sits in the low nibble)
            volatile tt_l1_ptr uint8_t* p = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(row_addr + c0 / 2);
            *p = *p & 0x0F;
            ++c0;
        }
    }
    cpu_zero(row_addr + c0 * elem_bits / 8, (16 - c0) * elem_bits / 8);
}

// Zero the padded K lanes of one stored B tile: rows [k_tail, 32) (K on the tile rows), or columns (B transposed).
// Faces: 0 = rows 0-15 x cols 0-15, 1 = rows 0-15 x cols 16-31, 2 = rows 16-31 x cols 0-15, 3 = rows 16-31 x 16-31.
template <bool K_ON_COLS>
FORCE_INLINE void tile(const Noc& noc, uint32_t tile_addr) {
    const uint32_t base = tile_addr + data_off;
    if constexpr (!K_ON_COLS) {
        if constexpr (k_tail < 16) {
            zero(noc, base + k_tail * row_bytes, (16 - k_tail) * row_bytes);
            zero(noc, base + face_bytes + k_tail * row_bytes, (16 - k_tail) * row_bytes);
            zero(noc, base + 2 * face_bytes, 2 * face_bytes);
        } else {
            constexpr uint32_t r0 = k_tail - 16;
            zero(noc, base + 2 * face_bytes + r0 * row_bytes, (16 - r0) * row_bytes);
            zero(noc, base + 3 * face_bytes + r0 * row_bytes, (16 - r0) * row_bytes);
        }
    } else {
        constexpr uint32_t c0 = k_tail < 16 ? k_tail : k_tail - 16;
        constexpr uint32_t f0 = k_tail < 16 ? 0 : 1;  // the faces whose columns are partly padding: f0, f0 + 2
        for (uint32_t f = f0; f < 4; f += 2) {
            for (uint32_t r = 0; r < 16; ++r) {
                zero_row_tail(base + f * face_bytes + r * row_bytes, c0);
            }
        }
        if constexpr (k_tail < 16) {  // faces 1 and 3 hold only padded columns
            zero(noc, base + face_bytes, face_bytes);
            zero(noc, base + 3 * face_bytes, face_bytes);
        }
    }
}

}  // namespace mask

// A landed slice of a B K-block: `k_rows` K rows starting at K row `k0`, row r's tiles at
// `l1 + (r * row_stride_tiles + n) * tile_bytes` for n < `cols`. If it holds K row Kt - 1, wait for its reads to
// land and zero the padding of that row's tiles. Every B landing calls this after issuing its reads and before the
// slice is pushed or forwarded. Compiled out for an aligned K.
FORCE_INLINE void mask_k_tail_rows(
    const Noc& noc,
    uint32_t l1,
    uint32_t k0,
    uint32_t k_rows,
    uint32_t kt,
    uint32_t row_stride_tiles,
    uint32_t cols,
    uint32_t tile_bytes) {
    if constexpr (k_tail < 32) {
        if (k_rows == 0 || cols == 0 || k0 + k_rows != kt) {
            return;
        }
        noc_async_read_barrier();  // the slice's reads (the masked row's among them) have landed
        uint32_t t = l1 + (k_rows - 1) * row_stride_tiles * tile_bytes;
        for (uint32_t n = 0; n < cols; ++n, t += tile_bytes) {
            mask::tile<b_t>(noc, t);
        }
        noc.write_zeros_l1_barrier();
    }
}

}  // namespace gm_op
