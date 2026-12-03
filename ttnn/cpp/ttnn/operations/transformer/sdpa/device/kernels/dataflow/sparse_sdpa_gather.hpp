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
#include "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/sparse_sdpa_common.hpp"

#include "block_cyclic_remap.hpp"  // tt::block_cyclic::logical_to_physical_page (invP remap, rows)

namespace sparse_sdpa {

static_assert(kv_stage::L1_ALIGN % NOC_L1_WRITE_ALIGNMENT_BYTES == 0, "sample slots and the list are NoC writes");
static_assert(kv_stage::ROWS_ALIGN % NOC_DRAM_READ_ALIGNMENT_BYTES == 0, "staged rows are DRAM read destinations");

// Per-NoC trid-ring depths for each gather half. Raw tiled rows favor a shallow ring; packed scaled rows
// benefit from more outstanding reads because each transfer is smaller and has reconstruction work to overlap.
constexpr uint32_t K_TRID_RING = tuning::K_TRID_RING;
constexpr uint32_t SCALED_K_TRID_RING = tuning::SCALED_K_TRID_RING;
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
        const uint32_t page =
            tt::block_cyclic::logical_to_physical_page<BlockCyclic, ChunkLocal, Sp, ShardStrideGap, SlabStrideGap>(
                idx_ptr[base + p]);
        noc.async_read(kv, local_l1, k_row_bytes, {.page_id = page_offset + page}, {.addr = dst_l1 + p * k_row_bytes});
    }
    const uint32_t to_drain = (cnt < D) ? cnt : D;
    for (uint32_t d = 0; d < to_drain; ++d) {
        experimental::async_read_barrier_with_trid(noc, ((cnt - to_drain + d) % D) + 1);
    }
    experimental::set_read_trid(noc, 0);  // restore untagged
}

// The staged KV rows (kv_stage in sparse_sdpa_common.hpp): whole BLOCK-row blocks of the picks' logical rows. Logical
// row n of the k-th staged block is staged row i = k * BLOCK + n % BLOCK. Staged rows go to cores in runs of RUN rows
// of one DRAM bank (kv pages are dealt round-robin over NumBanks banks, so rows i, i + NumBanks, ... are one contiguous
// read): run u = (i / GROUP) * NumBanks + i % NumBanks lives on core u % NumCores at slots (u / NumCores) * RUN +
// (i / NumBanks) % RUN, the same L1 address on every core.
template <uint32_t NumCores, uint32_t SlotBytes, uint32_t NumBanks, uint32_t Run>
struct KvStage {
    static constexpr uint32_t RUN = Run;
    static constexpr uint32_t GROUP = NumBanks * RUN;
    static constexpr uint32_t SLOT_BYTES = SlotBytes;
    uint32_t slots = 0;
    uint32_t rows = 0;  // staged rows (0: nothing staged)
    // Logical block -> staged block, NOT_STAGED for blocks in DRAM, in the RISC's local memory (zeroed at launch; built
    // per call by build_table). Lookups wrap at MAX_BLOCKS: the last entry, past every cache block, catches sentinels.
    static inline uint8_t table[kv_stage::MAX_BLOCKS];
    static inline uint32_t coord[NumCores > 0 ? NumCores : 1];  // NOC_TARG_ADDR_COORDINATE value of each core

    // xy: each core's NoC coordinates, x | y << 8 (kv_stage::pack_xy), in core order.
    static FORCE_INLINE void init_coords(const uint16_t* xy) {
        for (uint32_t c = 0; c < NumCores; ++c) {
            coord[c] = noc_coord_of(get_noc_addr(kv_stage::xy_x(xy[c]), kv_stage::xy_y(xy[c]), 0));
        }
    }

    // Staged row of logical row n, or >= rows when n is in DRAM.
    FORCE_INLINE uint32_t staged_row(uint32_t n) const {
        const uint32_t k = table[(n >> tuning::BLOCK_SHIFT) & (kv_stage::MAX_BLOCKS - 1)];
        return (k << tuning::BLOCK_SHIFT) | (n & (kv_stage::BLOCK - 1));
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
// reads in flight). on_landed(first, end) gets the landed rows in order, LANDED_BATCH rows per fence, so their work
// overlaps the reads still in flight.
template <
    bool BlockCyclic,
    uint32_t ChunkLocal,
    uint32_t Sp,
    uint32_t ShardStrideGap,
    uint32_t SlabStrideGap,
    uint32_t RingDepth,
    typename Stage,
    typename Accessor,
    typename OnLanded>
FORCE_INLINE void trid_ring_gather_staged(
    const Accessor& kv,
    const Stage& stage,
    uint32_t dst_l1,
    volatile tt_l1_ptr uint32_t* idx_ptr,
    uint32_t base,
    uint32_t lo,
    uint32_t hi,
    uint32_t k_row_bytes,
    uint32_t page_offset,
    OnLanded&& on_landed) {
    static_assert(noc_mode == DM_DEDICATED_NOC, "reads are counted in noc_reads_num_issued (dedicated NoC mode)");
    constexpr uint32_t D = RingDepth;
    static_assert(
        D >= 2 && D <= 15, "ring trids are 1..D (4-bit tags, 0 = untagged); the no-poll barrier needs D >= 2");
    compiler_barrier();  // the token's index row landed before the first gather and stays until the next token
    const uint32_t* picks = const_cast<const uint32_t*>(idx_ptr) + base;
    const uint32_t cnt = hi - lo;
    uint32_t dst = dst_l1 + lo * k_row_bytes;
    uint32_t trid = 1;
    uint32_t handed = 0;  // rows [lo, lo + handed) went to on_landed; every pick before i - D landed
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
            const uint32_t page =
                tt::block_cyclic::logical_to_physical_page<BlockCyclic, ChunkLocal, Sp, ShardStrideGap, SlabStrideGap>(
                    n);
            const uint64_t a = kv.get_noc_addr(page_offset + page);
            coord = noc_coord_of(a);
            src = static_cast<uint32_t>(a);
        }
        noc_async_read_one_packet_with_trid(coord, src, dst, k_row_bytes, trid);
        if (i >= D && i - D + 1 - handed >= tuning::LANDED_BATCH) {
            compiler_barrier();
            on_landed(lo + handed, lo + i - D + 1);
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
        on_landed(lo + handed, lo + cnt);
    }
    noc_async_read_set_trid(0);
    noc_reads_num_issued[noc_index] += cnt;  // for the standard barriers
}

inline __attribute__((noinline)) void wait_sem_at_least(uint32_t sem_l1, uint32_t target) {
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_l1), target);
}

// Add 1 to semaphore `id` on the core at NoC address `core` (its address 0).
inline __attribute__((noinline)) void inc_remote_sem(uint64_t core, uint32_t id) {
    noc_semaphore_inc(core | get_semaphore(id), 1);
}

FORCE_INLINE uint32_t sem_value(uint32_t sem_l1) { return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_l1); }

// Multicast NoC address of `l1` on every staging core: Rect is their NoC rectangle (kv_stage::pack_rect; NoC 1 names
// it from its other corner).
template <uint32_t Rect>
FORCE_INLINE uint64_t stage_mcast_addr(uint32_t l1) {
    constexpr uint32_t x0 = kv_stage::rect_field(Rect, 0), y0 = kv_stage::rect_field(Rect, 1);
    constexpr uint32_t x1 = kv_stage::rect_field(Rect, 2), y1 = kv_stage::rect_field(Rect, 3);
    return noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, l1) : get_noc_multicast_addr(x1, y1, x0, y0, l1);
}

// Call between this RISC's stores to L1 and the NoC transfer or signal that depends on them. The NoC can read the old
// bytes while the stores still wait at the L1 port; a fence does not wait for that. A load of the last store's address
// is processed after it (and after every earlier L1 store of this RISC), and consuming its result holds the next
// instruction until it returns (Blackhole MemoryOrdering.md, "Instructing the NoC").
FORCE_INLINE void stores_processed(uint32_t last_store_l1) {
    uint32_t v = *reinterpret_cast<const volatile tt_l1_ptr uint8_t*>(last_store_l1);
    asm volatile("mv %0, %0" : "+r"(v)::"memory");
}

// Write `bytes` at `l1` to the same address on every staging core, this one included: one multicast when the cores
// form a rectangle (Rect != 0; linked: another multicast to them follows), else unicasts, waited for.
template <uint32_t NumCores, uint32_t Rect>
__attribute__((noinline)) void broadcast(uint32_t l1, uint32_t bytes, bool linked, const uint32_t* coord) {
    if constexpr (Rect != 0) {
        noc_async_write_multicast_loopback_src(l1, stage_mcast_addr<Rect>(l1), bytes, NumCores, linked);
    } else {
        for (uint32_t c = 0; c < NumCores; ++c) {
            noc_async_write(l1, noc_addr_at(coord[c], l1), bytes);
        }
        noc_async_write_barrier();
    }
}

// Core 0: write the staged block list (staged > 0) on every staging core, ahead of the PLAN semaphore.
template <uint32_t NumCores, uint32_t Rect>
FORCE_INLINE void broadcast_plan(uint32_t list_l1, uint32_t staged, const uint32_t* coord) {
    stores_processed(list_l1 + (staged - 1) * sizeof(kv_stage::BlockId));
    broadcast<NumCores, Rect>(list_l1, kv_stage::list_bytes(staged), true, coord);
}

// Set the semaphore at `sem_l1` to `value` on every staging core (the caller waits for the writes).
template <uint32_t NumCores, uint32_t Rect>
FORCE_INLINE void broadcast_value(uint32_t sem_l1, uint32_t value, const uint32_t* coord) {
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_l1) = value;
    stores_processed(sem_l1);
    broadcast<NumCores, Rect>(sem_l1, sizeof(uint32_t), false, coord);
}

// The blocks of the first token's picks a sampler sends core 0 (a kv_stage::SLOT_BYTES slot): [0] the count, then the
// kv_stage::BlockId blocks of up to SAMPLES evenly spaced valid picks.
template <uint32_t TopK>
FORCE_INLINE void sample_picks(const volatile tt_l1_ptr uint32_t* picks_v, volatile tt_l1_ptr uint32_t* slot) {
    constexpr uint32_t STEP = TopK / tuning::SAMPLES > 0 ? TopK / tuning::SAMPLES : 1;
    compiler_barrier();
    const uint32_t* picks = const_cast<const uint32_t*>(picks_v);  // landed: plain loads the compiler can pipeline
    const auto block = [](uint32_t v) {
        return v >> tuning::BLOCK_SHIFT < kv_stage::PAST_BLOCKS ? v >> tuning::BLOCK_SHIFT : kv_stage::PAST_BLOCKS;
    };
    volatile tt_l1_ptr kv_stage::BlockId* blocks = reinterpret_cast<volatile tt_l1_ptr kv_stage::BlockId*>(slot + 1);
    uint32_t n = 0;
    for (uint32_t k = 0; k < TopK && n < tuning::SAMPLES; k += STEP, ++n) {
        const uint32_t v = picks[k];
        if (v == INDEX_SENTINEL) {
            break;
        }
        blocks[n] = block(v);
    }
    slot[0] = n;
}

// Core 0's plan: stage the hottest blocks, as many as minimize COPY_COST_PER_1K * rows + MISS_COST * max(0, KNEE_PCT -
// sampled coverage) (sparse_sdpa_tuning.hpp), at most CapBlocks. Pass 1 counts each block's samples and how many blocks
// have each count; whole count levels are taken from the top. Pass 2 lists the blocks above the cut level, then fills
// up from the cut level. Returns the staged block count. The counts live in the RISC's local memory (zeroed at launch).
template <uint32_t Samplers, uint32_t CapBlocks>
struct BlockPlan {
    static_assert(CapBlocks <= kv_stage::MAX_STAGED_BLOCKS, "the table holds staged blocks below NOT_STAGED");
    static constexpr uint32_t LEVELS = tuning::PLAN_LEVELS;
    static_assert(LEVELS <= 256, "counts are 8-bit");
    static inline uint8_t counts[kv_stage::MAX_BLOCKS + 1];   // saturating at LEVELS - 1; [nblocks] takes the rest
    static inline uint16_t level[LEVELS];                     // blocks per count
    static inline kv_stage::BlockId
        seen[Samplers * tuning::SAMPLES];  // pass 1's blocks (an L1 load costs ~40 cycles here)

    static FORCE_INLINE uint32_t plan(uint32_t meta, uint32_t nblocks, volatile tt_l1_ptr kv_stage::BlockId* list) {
        if (nblocks == 0 || CapBlocks == 0) {
            return 0;
        }
        uint32_t nseen = 0, total = 0;  // stageable samples; all samples (the partial last block's always miss)
        const auto count = [&](uint32_t b) __attribute__((always_inline)) {
            if (b >= nblocks) {
                return;  // the partial last block, and blocks clamped to kv_stage::PAST_BLOCKS
            }
            seen[nseen++] = b;
            const uint32_t v = counts[b];
            if (v + 1 < LEVELS) {
                counts[b] = v + 1;
                if (v > 0) {
                    level[v]--;
                }
                level[v + 1]++;
            }
        };
        for (uint32_t c = 0; c < Samplers; ++c) {
            const uint32_t* slot = reinterpret_cast<const uint32_t*>(meta + c * kv_stage::SLOT_BYTES);  // landed
            total += slot[0];
            const kv_stage::BlockId* blocks = reinterpret_cast<const kv_stage::BlockId*>(slot + 1);
            for (uint32_t j = 0; j < slot[0]; ++j) {
                count(blocks[j]);
            }
        }
        if (nseen == 0) {
            return 0;
        }
        const uint32_t pct_scale = (100u << 16) / total;  // coverage % = (covered * pct_scale) >> 16
        uint32_t best_cost = tuning::MISS_COST * tuning::KNEE_PCT, best_level = LEVELS, best_blocks = 0;
        uint32_t taken = 0, covered = 0;
        for (uint32_t v = LEVELS - 1; v >= 1 && taken < CapBlocks; --v) {
            const uint32_t take = level[v] < CapBlocks - taken ? level[v] : CapBlocks - taken;
            if (take == 0) {
                continue;
            }
            taken += take;
            covered += take * v;  // the top level undercounts its hotter blocks: coverage errs low
            const uint32_t cov = (covered * pct_scale) >> 16;
            const uint32_t miss = cov < tuning::KNEE_PCT ? tuning::KNEE_PCT - cov : 0;
            const uint32_t cost = tuning::COPY_COST_PER_1K * taken * kv_stage::BLOCK / 1024 + tuning::MISS_COST * miss;
            if (cost < best_cost) {
                best_cost = cost, best_level = v, best_blocks = taken;
            }
        }
        uint32_t k = 0;
        for (uint32_t pass = 0; pass < 2; ++pass) {  // above the cut level, then the cut level
            for (uint32_t i = 0; i < nseen && k < best_blocks; ++i) {
                const uint32_t b = seen[i];
                const uint32_t v = counts[b];
                if (pass == 0 ? v > best_level : v == best_level) {
                    list[k++] = b;
                    counts[b] = 0;  // listed once
                }
            }
        }
        return k;
    }
};

// Copy this core's runs of the staged blocks (parity: reader 0, writer 1), one read per run.
template <
    bool BlockCyclic,
    uint32_t ChunkLocal,
    uint32_t Sp,
    uint32_t ShardStrideGap,
    uint32_t SlabStrideGap,
    uint32_t NumCores,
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
    constexpr uint32_t NumBanks = GROUP / RUN;
    const uint32_t runs = staged * kv_stage::BLOCK / RUN;
    for (uint32_t lu = parity; lu * NumCores + core < runs; lu += 2) {
        const uint32_t u = lu * NumCores + core;
        const uint32_t w = (u / NumBanks) * GROUP + u % NumBanks;  // first staged row of the run
        const uint32_t n = (static_cast<uint32_t>(list[w >> tuning::BLOCK_SHIFT]) << tuning::BLOCK_SHIFT) |
                           (w & (kv_stage::BLOCK - 1));
        const uint32_t page =
            tt::block_cyclic::logical_to_physical_page<BlockCyclic, ChunkLocal, Sp, ShardStrideGap, SlabStrideGap>(n);
        noc_async_read(kv.get_noc_addr(page_offset + page), stage.slots + lu * RUN_BYTES, RUN_BYTES);
    }
    noc_async_read_barrier();
}

}  // namespace sparse_sdpa
