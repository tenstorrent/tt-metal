// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Shared helpers for the dual-NoC K gather. The reader and writer each gather one half of every K chunk on
// their own (factory-assigned) NoC into the same shared cb_k_rm L1. Include after dataflow_api.h and
// experimental_device_api.hpp (the reader/writer already do).
#pragma once

#include <stdint.h>
#include <type_traits>
#include "api/tile_constants.h"
#include "../sparse_sdpa_common.hpp"

#include "block_cyclic_remap.hpp"  // tt::block_cyclic::bringup::ds41::logical_to_physical_page (invP remap, rows)

namespace sparse_sdpa {

// Offset, in tile elements, of column zero for a logical row in the four-face tile layout.
FORCE_INLINE uint32_t tile_col0_offset(uint32_t row) {
    const uint32_t face_row = row % tt::constants::FACE_HEIGHT;
    const uint32_t face_row_group = row / tt::constants::FACE_HEIGHT;
    constexpr uint32_t face_columns = tt::constants::TILE_WIDTH / tt::constants::FACE_WIDTH;
    return face_row_group * face_columns * tt::constants::FACE_HW + face_row * tt::constants::FACE_WIDTH;
}

// NOC_TARG_ADDR_COORDINATE value of a NoC address (what ncrisc_noc_fast_read writes for it).
FORCE_INLINE uint32_t noc_coord_of(uint64_t noc_addr) {
    return static_cast<uint32_t>(noc_addr >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK;
}

// The NoC address of `l1` on the core with coordinate value `coord` (noc_coord_of's inverse).
FORCE_INLINE uint64_t noc_addr_at(uint32_t coord, uint32_t l1) {
    return (static_cast<uint64_t>(coord) << NOC_ADDR_COORD_SHIFT) | l1;
}

// Offset, in tile elements, of column zero of row `row` of a run of 32-row slabs, each with ScaleBlocks scale tiles
// (tile_col0_offset for row < TILE_HEIGHT).
template <uint32_t ScaleBlocks>
FORCE_INLINE uint32_t scale_row_offset(uint32_t row) {
    return (row / tt::constants::TILE_HEIGHT) * ScaleBlocks * tt::constants::TILE_HW +
           tile_col0_offset(row % tt::constants::TILE_HEIGHT);
}

// Scale broadcast tiles: FP32 for the two-pass dequant; FP16 bits (scale * 2^FUSED_DEQUANT_EXP_OFFSET, see
// sparse_sdpa_common.hpp) when compute fuses tilize x scale (the FUSED_DEQUANT compile-time arg).
template <bool FusedDequant>
using scale_elem_t = std::conditional_t<FusedDequant, uint16_t, uint32_t>;

// FP32 scale fields. The scaled-FP8 cast makes power-of-two scales: a zero mantissa.
constexpr uint32_t FP32_MANTISSA_BITS = 23;
constexpr uint32_t FP32_MANTISSA_MASK = (1u << FP32_MANTISSA_BITS) - 1;
constexpr uint32_t FP32_EXPONENTS = 256;
FORCE_INLINE uint32_t fp32_biased_exponent(uint32_t bits) {
    return (bits >> FP32_MANTISSA_BITS) & (FP32_EXPONENTS - 1);
}

// fused_dequant_fp16_scale of every power-of-two FP32 scale, by biased exponent, in the RISC's local memory: one load
// replaces the conversion.
struct Pow2ScaleTable {
    static inline uint16_t fp16[FP32_EXPONENTS];
    static FORCE_INLINE void init() {
        for (uint32_t e = 0; e < FP32_EXPONENTS; ++e) {
            fp16[e] = fused_dequant_fp16_scale(e << FP32_MANTISSA_BITS);
        }
    }
};

// A row with a scale that is not a power of two (the scaled-FP8 cast makes none): the exact conversion, out of line,
// reading the row's scale words from L1 again.
template <uint32_t ScaleBlocks>
__attribute__((cold, noinline)) void scatter_fp16_scales_exact(
    const uint32_t* words, volatile tt_l1_ptr uint16_t* scale_tiles, uint32_t tile_row_offset) {
    for (uint32_t block = 0; block < ScaleBlocks; ++block) {
        scale_tiles[block * tt::constants::TILE_HW + tile_row_offset] = fused_dequant_fp16_scale(words[block]);
    }
}

// Copy the per-block scales of packed row `row` (of a run of slabs) into column 0 of its slab's scale broadcast tiles.
// The row's scale words are read once, in a fixed-length loop. Fused dequant: a row of power-of-two scales takes them
// from Pow2ScaleTable (initialized by the kernel), any other row from scatter_fp16_scales_exact.
// The loops are unrolled: this runs for every gathered row on the attention's critical path, and the rolled loops
// cost ~75 us per op (GLM-5.3 shared layer).
template <uint32_t ScaleBlocks, bool FusedDequant>
FORCE_INLINE void scatter_packed_row(
    uint32_t packed_l1, uint32_t scale_tiles_l1, uint32_t row, uint32_t packed_row_bytes, uint32_t latent_row_bytes) {
    const uint32_t* row_scales =
        reinterpret_cast<const uint32_t*>(packed_l1 + row * packed_row_bytes + latent_row_bytes);
    volatile tt_l1_ptr scale_elem_t<FusedDequant>* scale_tiles =
        reinterpret_cast<volatile tt_l1_ptr scale_elem_t<FusedDequant>*>(scale_tiles_l1);
    uint32_t words[ScaleBlocks];
    uint32_t mantissas = 0;
#pragma GCC unroll 8
    for (uint32_t block = 0; block < ScaleBlocks; ++block) {
        words[block] = row_scales[block];
        mantissas |= words[block];
    }
    const uint32_t tile_row_offset = scale_row_offset<ScaleBlocks>(row);
    if constexpr (FusedDequant) {
        if ((mantissas & FP32_MANTISSA_MASK) != 0) [[unlikely]] {
            // From L1 again, not words: taking words' address would keep them out of registers on the hot path.
            scatter_fp16_scales_exact<ScaleBlocks>(row_scales, scale_tiles, tile_row_offset);
            return;
        }
#pragma GCC unroll 8
        for (uint32_t block = 0; block < ScaleBlocks; ++block) {
            scale_tiles[block * tt::constants::TILE_HW + tile_row_offset] =
                Pow2ScaleTable::fp16[fp32_biased_exponent(words[block])];
        }
    } else {
#pragma GCC unroll 8
        for (uint32_t block = 0; block < ScaleBlocks; ++block) {
            scale_tiles[block * tt::constants::TILE_HW + tile_row_offset] = words[block];
        }
    }
}

template <uint32_t ScaleBlocks, bool FusedDequant>
FORCE_INLINE void scatter_packed_scales(
    uint32_t packed_l1,
    uint32_t scale_tiles_l1,
    uint32_t row_begin,
    uint32_t row_end,
    uint32_t packed_row_bytes,
    uint32_t latent_row_bytes) {
    for (uint32_t row = row_begin; row < row_end; ++row) {
        scatter_packed_row<ScaleBlocks, FusedDequant>(
            packed_l1, scale_tiles_l1, row, packed_row_bytes, latent_row_bytes);
    }
}

// scatter_packed_scales, out of line: trid_ring_gather_staged calls it once per landed batch.
template <uint32_t ScaleBlocks, bool FusedDequant, uint32_t PackedRowBytes, uint32_t LatentRowBytes>
__attribute__((noinline)) void scatter_landed_scales(
    uint32_t packed_l1, uint32_t scale_tiles_l1, uint32_t row_begin, uint32_t row_end) {
    scatter_packed_scales<ScaleBlocks, FusedDequant>(
        packed_l1, scale_tiles_l1, row_begin, row_end, PackedRowBytes, LatentRowBytes);
}

// Zero column 0 of the scale broadcast tiles for rows [row_begin, row_end) of a run of slabs (the padded suffix).
template <uint32_t ScaleBlocks, bool FusedDequant>
FORCE_INLINE void clear_scale_rows(uint32_t scale_tiles_l1, uint32_t row_begin, uint32_t row_end) {
    volatile tt_l1_ptr scale_elem_t<FusedDequant>* scale_tiles =
        reinterpret_cast<volatile tt_l1_ptr scale_elem_t<FusedDequant>*>(scale_tiles_l1);
    for (uint32_t row = row_begin; row < row_end; ++row) {
        const uint32_t tile_row_offset = scale_row_offset<ScaleBlocks>(row);
        for (uint32_t block = 0; block < ScaleBlocks; ++block) {
            scale_tiles[block * tt::constants::TILE_HW + tile_row_offset] = 0;
        }
    }
}

template <
    bool BlockCyclic,
    uint32_t ChunkLocal,
    uint32_t Sp,
    uint32_t ShardStrideGap,
    uint32_t SlabStrideGap,
    uint32_t RingDepth,
    typename Accessor>
FORCE_INLINE void trid_ring_gather(
    Noc& noc,
    const Accessor& kv,
    uint32_t dst_l1,
    volatile tt_l1_ptr uint32_t* idx_ptr,
    uint32_t base,
    uint32_t lo,
    uint32_t hi,
    uint32_t k_row_bytes,
    uint32_t page_offset) {
    constexpr uint32_t D = RingDepth;
    const UnicastEndpoint local_l1;
    const uint32_t cnt = hi - lo;
    for (uint32_t i = 0; i < cnt; ++i) {
        const uint32_t p = lo + i;
        const uint32_t trid = (i % D) + 1;
        if (i >= D) {
            experimental::async_read_barrier_with_trid(noc, trid);  // free this trid slot before reuse
        }
        experimental::set_read_trid(noc, trid);
        const uint32_t page = tt::block_cyclic::bringup::ds41::
            logical_to_physical_page<BlockCyclic, ChunkLocal, Sp, ShardStrideGap, SlabStrideGap>(idx_ptr[base + p]);
        noc.async_read(kv, local_l1, k_row_bytes, {.page_id = page_offset + page}, {.addr = dst_l1 + p * k_row_bytes});
    }
    const uint32_t to_drain = (cnt < D) ? cnt : D;
    for (uint32_t d = 0; d < to_drain; ++d) {
        experimental::async_read_barrier_with_trid(noc, ((cnt - to_drain + d) % D) + 1);
    }
    experimental::set_read_trid(noc, 0);  // restore untagged
}

// ROW_BFP4 (fork option): rows [lo, hi) of a chunk, two NoC reads a row (the data-movement RISC only issues reads):
// the exponent copy congruent with exps + p * eb (mod 64) -> there, the nibbles -> data + p * k_dim / 2. block_l1 is
// 64 B aligned (data then is too: k_chunk * eb is a multiple of 64). DB: the record's value bytes (bfloat8_b: K_DIM).
template <uint32_t K_DIM, uint32_t K_CHUNK, uint32_t RingDepth, uint32_t DB = K_DIM / 2, typename Accessor>
FORCE_INLINE void gather_bfp4_rows(
    Noc& noc,
    const Accessor& kv,
    uint32_t block_l1,
    volatile tt_l1_ptr uint32_t* idx_ptr,
    uint32_t base,
    uint32_t lo,
    uint32_t hi,
    uint32_t page_offset) {
    constexpr uint32_t eb = row_bfp4_exp_bytes(K_DIM);
    constexpr uint32_t db = DB;
    static_assert(2 * eb == ROW_BFP4_ALIGN, "the two exponent copies cover both 32 B phases of a 64 B line");
    constexpr uint32_t D = RingDepth;
    const UnicastEndpoint local_l1;
    const uint32_t data_l1 = block_l1 + K_CHUNK * eb;
    const uint32_t cnt = hi - lo;
    for (uint32_t i = 0; i < cnt; ++i) {
        const uint32_t p = lo + i;
        const uint32_t trid = (i % D) + 1;
        if (i >= D) {
            experimental::async_read_barrier_with_trid(noc, trid);
        }
        experimental::set_read_trid(noc, trid);
        const uint32_t page = page_offset + idx_ptr[base + p];
        noc.async_read(kv, local_l1, eb, {.page_id = page, .offset_bytes = (p & 1) * eb}, {.addr = block_l1 + p * eb});
        noc.async_read(kv, local_l1, db, {.page_id = page, .offset_bytes = 2 * eb}, {.addr = data_l1 + p * db});
    }
    const uint32_t to_drain = (cnt < D) ? cnt : D;
    for (uint32_t d = 0; d < to_drain; ++d) {
        experimental::async_read_barrier_with_trid(noc, ((cnt - to_drain + d) % D) + 1);
    }
    experimental::set_read_trid(noc, 0);
}

// gather_bfp4_rows with one read a row: each whole record (exponents twice, then the values) lands in the record
// scratch rec_l1 (64 B aligned, ROW_BYTES apart), then two local NoC copies put its exponents (the copy in the staging
// slot's 64 B phase) and its values in place. A 32 B DRAM read costs nearly as much as the row's values. Staging (the
// KV staging above, a record = a kv page = a staged slot): a pick inside a staged block reads its copy in a core's L1,
// the rest read DRAM, as trid_ring_gather_staged.
template <bool Staging, uint32_t K_DIM, uint32_t K_CHUNK, uint32_t RingDepth, typename Stage, typename Accessor>
FORCE_INLINE void gather_bfp4_records(
    Noc& noc,
    const Accessor& kv,
    const Stage& stage,
    uint32_t block_l1,
    uint32_t rec_l1,
    volatile tt_l1_ptr uint32_t* idx_ptr,
    uint32_t base,
    uint32_t lo,
    uint32_t hi,
    uint32_t page_offset) {
    constexpr uint32_t eb = row_bfp4_exp_bytes(K_DIM);
    constexpr uint32_t db = K_DIM / 2;
    constexpr uint32_t rb = row_bfp4_bytes(K_DIM);
    static_assert(rb % ROW_BFP4_ALIGN == 0, "records stay 64 B aligned in the scratch");
    constexpr uint32_t D = RingDepth;
    const UnicastEndpoint local_l1;
    const uint32_t data_l1 = block_l1 + K_CHUNK * eb;
    const uint8_t nid = noc.get_noc_id();
    auto split = [&](uint32_t p) {
        const uint32_t rec = rec_l1 + p * rb;
        noc_async_read(get_noc_addr(rec + (p & 1) * eb, nid), block_l1 + p * eb, eb, nid);
        noc_async_read(get_noc_addr(rec + 2 * eb, nid), data_l1 + p * db, db, nid);
    };
    const uint32_t cnt = hi - lo;
    for (uint32_t i = 0; i < cnt; ++i) {
        const uint32_t p = lo + i;
        const uint32_t trid = (i % D) + 1;
        if (i >= D) {
            experimental::async_read_barrier_with_trid(noc, trid);
            split(p - D);
        }
        experimental::set_read_trid(noc, trid);
        const uint32_t n = idx_ptr[base + p];
        if constexpr (Staging) {
            const uint32_t staged = stage.staged_row(n);
            if (staged < stage.rows) {
                uint32_t coord, src;
                stage.slot_src(staged, coord, src);
                noc_async_read(noc_addr_at(coord, src), rec_l1 + p * rb, rb, nid);
                continue;
            }
        }
        noc.async_read(kv, local_l1, rb, {.page_id = page_offset + n}, {.addr = rec_l1 + p * rb});
    }
    const uint32_t to_drain = (cnt < D) ? cnt : D;
    for (uint32_t d = 0; d < to_drain; ++d) {
        const uint32_t i = cnt - to_drain + d;
        experimental::async_read_barrier_with_trid(noc, (i % D) + 1);
        split(lo + i);
    }
    experimental::set_read_trid(noc, 0);
    noc.async_read_barrier();
}

// The bfloat8_b window as blocks (WINDOW_BLOCK_ROWS consecutive rows a page, window_block_bytes): staging rows
// [lo, hi) of the window chunk = rows r0 + lo.. (the window's ids are consecutive), two reads a block. A row's
// exponents come from the copy whose 32 B phase in a 64 B line matches their staging slot.
template <uint32_t K_DIM, uint32_t K_CHUNK, typename Accessor>
FORCE_INLINE void gather_bfp8_window_blocks(
    Noc& noc, const Accessor& kv, uint32_t block_l1, uint32_t r0, uint32_t lo, uint32_t hi) {
    constexpr uint32_t eb = row_bfp4_exp_bytes(K_DIM);
    constexpr uint32_t WB = WINDOW_BLOCK_ROWS;
    const UnicastEndpoint local_l1;
    const uint32_t data_l1 = block_l1 + K_CHUNK * eb;
    for (uint32_t p = lo; p < hi;) {
        const uint32_t r = r0 + p, page = r / WB, off = r % WB;
        const uint32_t n = (WB - off) < (hi - p) ? (WB - off) : (hi - p);
        const uint32_t exp_off = ((r ^ p) & 1) ? window_block_exp2(K_DIM) : 0;
        noc.async_read(
            kv, local_l1, n * eb, {.page_id = page, .offset_bytes = exp_off + off * eb}, {.addr = block_l1 + p * eb});
        noc.async_read(
            kv,
            local_l1,
            n * K_DIM,
            {.page_id = page, .offset_bytes = window_block_data(K_DIM) + off * K_DIM},
            {.addr = data_l1 + p * K_DIM});
        p += n;
    }
    noc.async_read_barrier();
}

// The staged KV rows (kv_stage in sparse_sdpa_common.hpp): whole blocks of 2^S logical rows, S = BlockShift. Logical
// row n of the k-th staged block is staged row i = k * 2^S + n % 2^S. Staged rows go to cores in runs of RUN rows
// of one DRAM bank (kv pages are dealt round-robin over NumBanks banks, so rows i, i + NumBanks, ... are one contiguous
// read): run u = (i / GROUP) * NumBanks + i % NumBanks lives on core u % NumCores at slots (u / NumCores) * RUN +
// (i / NumBanks) % RUN, the same L1 address on every core.
template <uint32_t NumCores, uint32_t SlotBytes, uint32_t NumBanks, uint32_t Run, uint32_t BlockShift>
struct KvStage {
    static constexpr uint32_t BLOCK_SHIFT = BlockShift;  // logical rows per staged block: 1 << BLOCK_SHIFT
    static constexpr uint32_t BLOCK_MASK = (1u << BlockShift) - 1;
    static constexpr uint32_t NUM_CORES = NumCores;
    static constexpr uint32_t NUM_BANKS = NumBanks;
    static constexpr uint32_t RUN = Run;
    static constexpr uint32_t GROUP = NumBanks * RUN;
    static constexpr uint32_t SLOT_BYTES = SlotBytes;
    uint32_t slots = 0;
    uint32_t rows = 0;  // staged rows (0: nothing staged)
    // Logical block -> staged block, NOT_STAGED for blocks in DRAM, in the RISC's local memory (zeroed at launch; built
    // per call by build_table). Lookups wrap at MAX_BLOCKS: the last entry, past every cache block, catches sentinels.
    static inline uint8_t table[kv_stage::MAX_BLOCKS];
    static inline uint32_t coord[NumCores];  // NOC_TARG_ADDR_COORDINATE value of each core

    // xy: each core's NoC coordinates (kv_stage::pack_xy), in core order.
    static FORCE_INLINE void init_coords(const kv_stage::Xy* xy) {
        for (uint32_t c = 0; c < NumCores; ++c) {
            coord[c] = noc_coord_of(get_noc_addr(kv_stage::xy_x(xy[c]), kv_stage::xy_y(xy[c]), 0));
        }
    }

    // Staged row of logical row n, or >= rows when n is in DRAM.
    FORCE_INLINE uint32_t staged_row(uint32_t n) const {
        const uint32_t k = table[(n >> BlockShift) & (kv_stage::MAX_BLOCKS - 1)];
        return (k << BlockShift) | (n & BLOCK_MASK);
    }

    // Picks lie in blocks [0, nblocks] (the last one partial) or are sentinels.
    static FORCE_INLINE void build_table(
        const volatile tt_l1_ptr kv_stage::BlockId* list, uint32_t staged, uint32_t nblocks) {
        for (uint32_t b = 0; b <= nblocks; ++b) {
            table[b] = kv_stage::NOT_STAGED;
        }
        table[kv_stage::MAX_BLOCKS - 1] = kv_stage::NOT_STAGED;
        for (uint32_t k = 0; k < staged; ++k) {
            table[list[k]] = k;
        }
    }

    // Staged row i as (coordinate register value, L1 address).
    FORCE_INLINE void slot_src(uint32_t i, uint32_t& c, uint32_t& l1) const {
        const uint32_t u = (i / GROUP) * NumBanks + i % NumBanks;
        c = coord[u % NumCores];
        l1 = slots + ((u / NumCores) * RUN + (i / NumBanks) % RUN) * SlotBytes;
    }
};

// Per-pick K reads issue one small read per row, so per-call overhead dominates the op. Standard calls make the op
// 9.7% slower (GLM-5.3 L42 512K real data, 4x4 subtorus: 419 vs 382 us). Dedicated NoC mode only; the caller adds its
// reads to noc_reads_num_issued and restores trid 0 so the standard barriers still work.

// noc_async_read_set_trid + noc_async_read_one_packet under one command-buffer poll. size <= NOC_MAX_BURST_SIZE.
FORCE_INLINE void noc_async_read_one_packet_with_trid(
    uint32_t src_coord, uint32_t src_l1, uint32_t dst_l1, uint32_t size, uint32_t trid) {
    DEBUG_SANITIZE_NOC_READ_TRANSACTION(noc_index, noc_addr_at(src_coord, src_l1), dst_l1, size);
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
    }
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_PACKET_TAG, NOC_PACKET_TAG_TRANSACTION_ID(trid));
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_RET_ADDR_LO, dst_l1);
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_TARG_ADDR_LO, src_l1);
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_TARG_ADDR_COORDINATE, src_coord);
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_AT_LEN_BE, size);
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
}

// noc_async_read_barrier_with_trid without its command-buffer poll. Valid only for a read issued >= 2 issues ago:
// the later issue's poll already ordered it into the NIU counter.
FORCE_INLINE void noc_async_read_barrier_with_trid_no_poll(uint32_t trid) {
    while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, trid)) {
    }
}

// Compiler-only barrier: keeps loads of landed rows below the barrier that saw them land.
FORCE_INLINE void compiler_barrier() { asm volatile("" ::: "memory"); }

// trid_ring_gather, except picks inside staged blocks are read from the staged copy and the
// rest from `kv` in DRAM, issued with noc_async_read_one_packet_with_trid: the same destinations and ring (RingDepth
// reads in flight). The landed rows' scales are expanded into the scale broadcast tiles at scale_tiles_l1 in order,
// LANDED_BATCH rows per fence, so that work overlaps the reads still in flight.
template <
    bool BlockCyclic,
    uint32_t ChunkLocal,
    uint32_t Sp,
    uint32_t ShardStrideGap,
    uint32_t SlabStrideGap,
    uint32_t RingDepth,
    bool FusedDequant,
    uint32_t PackedRowBytes,
    uint32_t LatentRowBytes,
    typename Stage,
    typename Accessor>
FORCE_INLINE void trid_ring_gather_staged(
    const Accessor& kv,
    const Stage& stage,
    uint32_t dst_l1,
    volatile tt_l1_ptr uint32_t* idx_ptr,
    uint32_t base,
    uint32_t lo,
    uint32_t hi,
    uint32_t page_offset,
    uint32_t scale_tiles_l1) {
    constexpr uint32_t k_row_bytes = PackedRowBytes;
    constexpr uint32_t ScaleBlocks = scale_block_count(LatentRowBytes);
    static_assert(noc_mode == DM_DEDICATED_NOC, "reads are counted in noc_reads_num_issued (dedicated NoC mode)");
    constexpr uint32_t D = RingDepth;
    static_assert(
        D >= 2 && D <= 15, "ring trids are 1..D (4-bit tags, 0 = untagged); the no-poll barrier needs D >= 2");
    compiler_barrier();  // the token's index row landed before the first gather and stays until the next token
    const uint32_t* picks = const_cast<const uint32_t*>(idx_ptr) + base;
    const uint32_t cnt = hi - lo;
    uint32_t dst = dst_l1 + lo * k_row_bytes;
    uint32_t trid = 1;
    uint32_t handed = 0;  // rows [lo, lo + handed) had their scales expanded; every pick before i - D landed
    for (uint32_t i = 0; i < cnt; ++i) {
        if (i >= D) {
            noc_async_read_barrier_with_trid_no_poll(trid);  // pick i - D landed: its trid is free
        }
        const uint32_t n = picks[lo + i];
        const uint32_t staged = stage.staged_row(n);
        uint32_t coord, src;
        if (staged < stage.rows) {
            stage.slot_src(staged, coord, src);
        } else {
            const uint32_t page = tt::block_cyclic::bringup::ds41::
                logical_to_physical_page<BlockCyclic, ChunkLocal, Sp, ShardStrideGap, SlabStrideGap>(n);
            const uint64_t a = kv.get_noc_addr(page_offset + page);
            coord = noc_coord_of(a);
            src = static_cast<uint32_t>(a);
        }
        noc_async_read_one_packet_with_trid(coord, src, dst, k_row_bytes, trid);
        if (i >= D && i - D + 1 - handed >= tuning::LANDED_BATCH) {
            compiler_barrier();
            scatter_landed_scales<ScaleBlocks, FusedDequant, PackedRowBytes, LatentRowBytes>(
                dst_l1, scale_tiles_l1, lo + handed, lo + i - D + 1);
            handed = i - D + 1;
        }
        dst += k_row_bytes;
        trid = trid == D ? 1 : trid + 1;
    }
    const uint32_t to_drain = (cnt < D) ? cnt : D;
    for (uint32_t d = 0; d < to_drain; ++d) {
        noc_async_read_barrier_with_trid(((cnt - to_drain + d) % D) + 1);
    }
    if (handed < cnt) {
        compiler_barrier();
        scatter_landed_scales<ScaleBlocks, FusedDequant, PackedRowBytes, LatentRowBytes>(
            dst_l1, scale_tiles_l1, lo + handed, lo + cnt);
    }
    noc_async_read_set_trid(0);
    noc_reads_num_issued[noc_index] += cnt;  // for the standard barriers
}

// Scaled KV: rows [lo, hi) of the picks from `base` into dst_l1, their scales expanded into the scale broadcast tiles
// at scale_tiles_l1. Staging: picks in staged blocks come from L1 (with nothing staged every pick reads DRAM). The
// reader and the writer gather disjoint rows of the same destination and scale tiles.
template <
    bool Staging,
    bool BlockCyclic,
    uint32_t ChunkLocal,
    uint32_t Sp,
    uint32_t ShardStrideGap,
    uint32_t SlabStrideGap,
    bool FusedDequant,
    uint32_t PackedRowBytes,
    uint32_t LatentRowBytes,
    typename Stage,
    typename Accessor>
FORCE_INLINE void gather_scaled_rows(
    Noc& noc,
    const Accessor& kv,
    const Stage& stage,
    uint32_t dst_l1,
    volatile tt_l1_ptr uint32_t* idx_ptr,
    uint32_t base,
    uint32_t lo,
    uint32_t hi,
    uint32_t page_offset,
    uint32_t scale_tiles_l1) {
    if constexpr (Staging) {
        trid_ring_gather_staged<
            BlockCyclic,
            ChunkLocal,
            Sp,
            ShardStrideGap,
            SlabStrideGap,
            tuning::SCALED_K_TRID_RING,
            FusedDequant,
            PackedRowBytes,
            LatentRowBytes>(kv, stage, dst_l1, idx_ptr, base, lo, hi, page_offset, scale_tiles_l1);
    } else {
        trid_ring_gather<BlockCyclic, ChunkLocal, Sp, ShardStrideGap, SlabStrideGap, tuning::SCALED_K_TRID_RING>(
            noc, kv, dst_l1, idx_ptr, base, lo, hi, PackedRowBytes, page_offset);
        scatter_packed_scales<scale_block_count(LatentRowBytes), FusedDequant>(
            dst_l1, scale_tiles_l1, lo, hi, PackedRowBytes, LatentRowBytes);
    }
}

inline __attribute__((noinline)) void wait_sem_at_least(uint32_t sem_l1, uint32_t target) {
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_l1), target);
}

// Add 1 to semaphore `id` on the core at NoC address `core` (its address 0).
inline __attribute__((noinline)) void inc_remote_sem(uint64_t core, uint32_t id) {
    noc_semaphore_inc(core | get_semaphore(id), 1);
}

// The kv_stage block of pick v, clamped to kv_stage::PAST_BLOCKS.
template <uint32_t BlockShift>
FORCE_INLINE uint32_t clamped_block(uint32_t v) {
    return v >> BlockShift < kv_stage::PAST_BLOCKS ? v >> BlockShift : kv_stage::PAST_BLOCKS;
}

// The blocks of the first token's picks a sampler sends core 0 (a kv_stage::sample_slot_bytes slot): [0] the count,
// then the kv_stage::BlockId blocks of up to SAMPLES evenly spaced valid picks.
template <uint32_t TopK, uint32_t BlockShift>
FORCE_INLINE void sample_picks(const volatile tt_l1_ptr uint32_t* picks_v, volatile tt_l1_ptr uint32_t* slot) {
    constexpr uint32_t STEP = TopK / tuning::SAMPLES > 0 ? TopK / tuning::SAMPLES : 1;
    compiler_barrier();
    const uint32_t* picks = const_cast<const uint32_t*>(picks_v);  // landed: plain loads the compiler can pipeline
    volatile tt_l1_ptr kv_stage::BlockId* blocks = reinterpret_cast<volatile tt_l1_ptr kv_stage::BlockId*>(slot + 1);
    uint32_t n = 0;
    for (uint32_t k = 0; k < TopK && n < tuning::SAMPLES; k += STEP, ++n) {
        const uint32_t v = picks[k];
        if (v == INDEX_SENTINEL) {
            break;
        }
        blocks[n] = clamped_block<BlockShift>(v);
    }
    slot[0] = n;
}

// Core 0's plan: stage the hottest blocks, as many as minimize COPY_COST_PER_1K * rows / 1024 + MISS_COST * max(0,
// KNEE_PCT - sampled coverage %) (sparse_sdpa_tuning.hpp), at most CapBlocks. Pass 1 counts each block's samples and
// notes the distinct blocks, then how many blocks have each count; whole count levels are taken from the top. Pass 2
// lists the blocks above the cut level, then fills up from the cut level. Returns the staged block count. The counts
// live in the RISC's local memory (zeroed at launch).
template <uint32_t Samplers, uint32_t SlotBytes, uint32_t CapBlocks, uint32_t BlockShift>
struct BlockPlan {
    static_assert(CapBlocks <= kv_stage::MAX_STAGED_BLOCKS, "the table holds staged blocks below NOT_STAGED");
    static constexpr uint32_t LEVELS = tuning::PLAN_LEVELS;
    static_assert(LEVELS <= 256, "counts are 8-bit");
    // Saturating at 255; [MAX_BLOCKS]: the partial last block and ids past the cache.
    static inline uint8_t counts[kv_stage::MAX_BLOCKS + 1];
    static inline uint16_t level[LEVELS];  // blocks per count (counts clamped to LEVELS - 1)
    // Pass 1's distinct blocks, the MAX_BLOCKS sink included (an L1 load costs ~40 cycles here).
    static inline kv_stage::BlockId seen[Samplers * tuning::SAMPLES];

    // Pass 1, one sample: count block b, noting it the first time, without branches (the plan is instruction bound).
    // The partial last block and ids clamped to kv_stage::PAST_BLOCKS count in [MAX_BLOCKS], noted at most once.
    static FORCE_INLINE void count(uint32_t b, uint32_t nblocks, uint32_t& nseen) {
        const uint32_t i = b < nblocks ? b : kv_stage::MAX_BLOCKS;
        const uint32_t v = counts[i];
        seen[nseen] = i;
        nseen += v == 0;
        counts[i] = v + (v != 255);
    }
    static FORCE_INLINE uint32_t level_of(uint32_t i) {
        const uint32_t v = counts[i];
        return v < LEVELS ? v : LEVELS - 1;
    }

    static FORCE_INLINE uint32_t plan(uint32_t meta, uint32_t nblocks, volatile tt_l1_ptr kv_stage::BlockId* list) {
        if (nblocks == 0) {
            return 0;
        }
        uint32_t nseen = 0, total = 0;  // distinct blocks (with the sink); all samples (past-cache ones always miss)
        for (uint32_t c = 0; c < Samplers; ++c) {
            const uint32_t* slot = reinterpret_cast<const uint32_t*>(meta + c * SlotBytes);  // landed
            total += slot[0];
            // Two BlockIds per word (little endian).
            static_assert(sizeof(kv_stage::BlockId) == 2);
            const uint32_t n = slot[0];
            const uint32_t* words = slot + 1;
            for (uint32_t j = 0; j < n / 2; ++j) {
                const uint32_t w = words[j];
                count(w & 0xffff, nblocks, nseen);
                count(w >> 16, nblocks, nseen);
            }
            if (n % 2 != 0) {
                count(words[n / 2] & 0xffff, nblocks, nseen);
            }
        }
        // The ids past the cache always miss: total keeps them, the levels do not.
        for (uint32_t i = 0; i < nseen; ++i) {  // blocks per count
            if (seen[i] != kv_stage::MAX_BLOCKS) {
                level[level_of(seen[i])]++;
            }
        }
        // Costs are scaled by `total`, so coverage % = covered * 100 / total needs no division. The cut is costed only
        // at whole count levels (taking all of a level's blocks); within a level every block is equally hot.
        const uint32_t knee = tuning::KNEE_PCT * total;
        uint32_t best_cost = tuning::MISS_COST * knee, best_level = LEVELS, best_blocks = 0;
        uint32_t taken = 0, covered = 0;
        for (uint32_t v = LEVELS - 1; v >= 1 && taken < CapBlocks; --v) {
            const uint32_t take = level[v] < CapBlocks - taken ? level[v] : CapBlocks - taken;
            if (take == 0) {
                continue;
            }
            taken += take;
            covered += take * v;  // the top level undercounts its hotter blocks: coverage errs low
            const uint32_t cov = covered * 100;
            const uint32_t miss = cov < knee ? knee - cov : 0;
            const uint32_t cost =
                tuning::COPY_COST_PER_1K * (taken << BlockShift) / 1024 * total + tuning::MISS_COST * miss;
            if (cost < best_cost) {
                best_cost = cost, best_level = v, best_blocks = taken;
            }
        }
        uint32_t k = 0;
        for (uint32_t pass = 0; pass < 2; ++pass) {  // above the cut level, then the cut level
            for (uint32_t i = 0; i < nseen && k < best_blocks; ++i) {
                const uint32_t b = seen[i];
                const uint32_t v = level_of(b);
                if (b != kv_stage::MAX_BLOCKS && (pass == 0 ? v > best_level : v == best_level)) {
                    list[k++] = b;
                }
            }
        }
        return k;
    }
};

// Issue this core's runs of the staged blocks (parity: reader 0, writer 1), one read per run; the caller waits for
// them (noc_async_read_barrier) after setup work that overlaps the reads.
template <
    bool BlockCyclic,
    uint32_t ChunkLocal,
    uint32_t Sp,
    uint32_t ShardStrideGap,
    uint32_t SlabStrideGap,
    typename Stage,
    typename Accessor>
FORCE_INLINE void stage_copy_runs(
    const Stage& stage,
    const Accessor& kv,
    uint32_t page_offset,
    const volatile tt_l1_ptr kv_stage::BlockId* list,
    uint32_t staged,
    uint32_t core,
    uint32_t parity) {
    constexpr uint32_t RUN = Stage::RUN, GROUP = Stage::GROUP, RUN_BYTES = RUN * Stage::SLOT_BYTES;
    constexpr uint32_t NumCores = Stage::NUM_CORES, NumBanks = Stage::NUM_BANKS;
    const uint32_t runs = (staged << Stage::BLOCK_SHIFT) / RUN;
    for (uint32_t lu = parity; lu * NumCores + core < runs; lu += kv_stage::COPY_RISCS) {
        const uint32_t u = lu * NumCores + core;
        const uint32_t w = (u / NumBanks) * GROUP + u % NumBanks;  // first staged row of the run
        const uint32_t n =
            (static_cast<uint32_t>(list[w >> Stage::BLOCK_SHIFT]) << Stage::BLOCK_SHIFT) | (w & Stage::BLOCK_MASK);
        const uint32_t page = tt::block_cyclic::bringup::ds41::
            logical_to_physical_page<BlockCyclic, ChunkLocal, Sp, ShardStrideGap, SlabStrideGap>(n);
        noc_async_read(kv.get_noc_addr(page_offset + page), stage.slots + lu * RUN_BYTES, RUN_BYTES);
    }
}

}  // namespace sparse_sdpa
