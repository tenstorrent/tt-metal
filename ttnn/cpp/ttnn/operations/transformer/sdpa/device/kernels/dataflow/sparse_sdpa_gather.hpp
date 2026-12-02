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

// floor(n / D) for n < 2^14 without a divide: the kernels build at -Os, where GCC emits divu/remu (multi-cycle) even
// for a constant divisor. M = ceil(2^S / D), S = 14 + ceil(log2 D): M * D = 2^S + e with e < D, so n * e < 2^S and the
// quotient is exact on that range; n * M < 2^32.
template <uint32_t D>
FORCE_INLINE uint32_t div_small(uint32_t n) {
    static_assert(D > 0);
    if constexpr ((D & (D - 1)) == 0) {
        return n / D;
    } else {
        constexpr uint32_t L = 32 - __builtin_clz(D - 1);  // ceil(log2 D)
        constexpr uint32_t S = 14 + L;
        constexpr uint32_t M = static_cast<uint32_t>(((uint64_t{1} << S) + D - 1) / D);
        return (n * M) >> S;
    }
}

// NOC_TARG_ADDR_COORDINATE value of a NoC address (what ncrisc_noc_fast_read writes for it).
FORCE_INLINE uint32_t noc_coord_of(uint64_t noc_addr) {
    return static_cast<uint32_t>(noc_addr >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK;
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

// fused_dequant_fp16_scale with a fast path for power-of-two scales (what the scaled-FP8 cast makes in practice):
// the same bits for every input.
FORCE_INLINE uint16_t fused_dequant_fp16_scale_fast(uint32_t bits) {
    const uint32_t biased = (bits >> 23) & 0xff;
    const int32_t e = static_cast<int32_t>(biased) - 127 + FUSED_DEQUANT_EXP_OFFSET;
    if ((bits & 0x7fffffu) == 0 && biased != 0 && e >= -14 && e <= 16) {
        return static_cast<uint16_t>(static_cast<uint32_t>(e + 15) << 10);
    }
    return fused_dequant_fp16_scale(bits);
}

// FP16 bits of each power-of-two FP32 scale by its biased exponent (fused_dequant_fp16_scale of a zero mantissa), in
// the RISC's local memory: the scaled-FP8 cast makes power-of-two scales, so one load replaces the conversion.
struct Pow2ScaleTable {
    static inline uint16_t fp16[256];
    static FORCE_INLINE void init() {
        for (uint32_t e = 0; e < 256; ++e) {
            fp16[e] = fused_dequant_fp16_scale(e << 23);
        }
    }
};

// Copy the per-block scales of packed row `row` (of a run of slabs) into column 0 of its slab's scale broadcast tiles.
// The row's scale words are read once, in a fixed-length loop. Fused dequant: a row of power-of-two scales takes them
// from Pow2ScaleTable (initialized by the kernel), any other row from fused_dequant_fp16_scale_fast.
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
        if ((mantissas & 0x7fffffu) == 0) [[likely]] {
#pragma GCC unroll 8
            for (uint32_t block = 0; block < ScaleBlocks; ++block) {
                scale_tiles[block * tt::constants::TILE_HW + tile_row_offset] =
                    Pow2ScaleTable::fp16[(words[block] >> 23) & 0xffu];
            }
            return;
        }
    }
#pragma GCC unroll 8
    for (uint32_t block = 0; block < ScaleBlocks; ++block) {
        if constexpr (FusedDequant) {
            scale_tiles[block * tt::constants::TILE_HW + tile_row_offset] = fused_dequant_fp16_scale_fast(words[block]);
        } else {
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
    if constexpr (FusedDequant) {
        // scatter_packed_row with stepped addresses: within a face, the rows' column 0 are FACE_WIDTH elements apart.
        const uint32_t* src =
            reinterpret_cast<const uint32_t*>(packed_l1 + row_begin * packed_row_bytes + latent_row_bytes);
        const uint32_t src_step = packed_row_bytes / sizeof(uint32_t);
        uint32_t row = row_begin;
        while (row < row_end) {
            const uint32_t face_end = (row | (tt::constants::FACE_HEIGHT - 1)) + 1;
            const uint32_t run_end = face_end < row_end ? face_end : row_end;
            volatile tt_l1_ptr uint16_t* dst =
                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scale_tiles_l1) + scale_row_offset<ScaleBlocks>(row);
            for (; row < run_end; ++row) {
                uint32_t words[ScaleBlocks];
                uint32_t mantissas = 0;
#pragma GCC unroll 8
                for (uint32_t block = 0; block < ScaleBlocks; ++block) {
                    words[block] = src[block];
                    mantissas |= words[block];
                }
                if ((mantissas & 0x7fffffu) == 0) [[likely]] {
#pragma GCC unroll 8
                    for (uint32_t block = 0; block < ScaleBlocks; ++block) {
                        dst[block * tt::constants::TILE_HW] = Pow2ScaleTable::fp16[(words[block] >> 23) & 0xffu];
                    }
                } else {
#pragma GCC unroll 8
                    for (uint32_t block = 0; block < ScaleBlocks; ++block) {
                        dst[block * tt::constants::TILE_HW] = fused_dequant_fp16_scale_fast(words[block]);
                    }
                }
                dst += tt::constants::FACE_WIDTH;
                src += src_step;
            }
        }
    } else {
        for (uint32_t row = row_begin; row < row_end; ++row) {
            scatter_packed_row<ScaleBlocks, FusedDequant>(
                packed_l1, scale_tiles_l1, row, packed_row_bytes, latent_row_bytes);
        }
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
// (i / NumBanks) % RUN, the same L1 address on every core. xy holds each core's NoC coordinates (x | y << 16).
template <uint32_t NumCores, uint32_t SlotBytes, uint32_t NumBanks, uint32_t Run>
struct KvStage {
    static constexpr bool EXACT = false;
    static constexpr uint32_t RUN = Run;
    static constexpr uint32_t GROUP = NumBanks * RUN;
    static constexpr uint32_t SLOT_BYTES = SlotBytes;
    uint32_t slots = 0;
    const uint32_t* xy = nullptr;
    uint32_t rows = 0;  // staged rows (0: nothing staged)
    // Logical block -> staged block, NOT_STAGED for blocks in DRAM, in the RISC's local memory (zeroed at launch; built
    // per call by build_table). Lookups wrap at MAX_BLOCKS: the last entry, past every cache block, catches sentinels.
    alignas(4) static inline uint8_t table[kv_stage::MAX_BLOCKS];
    static inline uint32_t coord[NumCores > 0 ? NumCores : 1];  // NOC_TARG_ADDR_COORDINATE value of each core

    FORCE_INLINE void init_coords() {
        for (uint32_t c = 0; c < NumCores; ++c) {
            coord[c] = noc_coord_of(get_noc_addr(xy[c] & 0xffffu, xy[c] >> 16, 0));
        }
    }

    // Staged row of logical row n, or >= rows when n is in DRAM.
    FORCE_INLINE uint32_t staged_row(uint32_t n) const {
        const uint32_t k = table[(n >> tuning::BLOCK_SHIFT) & (kv_stage::MAX_BLOCKS - 1)];
        return (k << tuning::BLOCK_SHIFT) | (n & (kv_stage::BLOCK - 1));
    }

    // Picks lie in blocks [0, nblocks] (the last one partial) or are sentinels. Staged block k is list[Layout::pos(k)]
    // (NO_BLOCK: a hole, nothing staged there).
    template <typename Layout>
    static FORCE_INLINE void build_table(const volatile tt_l1_ptr uint16_t* list, uint32_t staged, uint32_t nblocks) {
        for (uint32_t b = 0; b <= nblocks; ++b) {
            table[b] = kv_stage::NOT_STAGED;
        }
        table[kv_stage::MAX_BLOCKS - 1] = kv_stage::NOT_STAGED;
        // Segment by segment, two entries per (slow) L1 load.
        const volatile tt_l1_ptr uint32_t* words = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(list);
        uint32_t k = 0;
        for (uint32_t s = 0; k < staged; s += Layout::SEG) {
            for (uint32_t i = 0; i < Layout::CAP_G; i += 2) {
                const uint32_t w = words[(s + i) / 2];
                const uint32_t b0 = w & 0xffffu, b1 = w >> 16;
                if (b0 != kv_stage::NO_BLOCK) {
                    table[b0] = k + i;
                }
                if (i + 1 < Layout::CAP_G && b1 != kv_stage::NO_BLOCK) {
                    table[b1] = k + i + 1;
                }
            }
            k += Layout::CAP_G;
        }
    }

    // Staged row i as (coordinate register value, L1 address). When NumBanks divides NumCores (CPB cores per bank),
    // u / NumCores = g / CPB and u % NumCores = (g % CPB) * NumBanks + i % NumBanks for g = i / GROUP.
    FORCE_INLINE void slot_src(uint32_t i, uint32_t& c, uint32_t& l1) const {
        if constexpr (NumCores % NumBanks == 0) {
            constexpr uint32_t CPB = NumCores / NumBanks;
            const uint32_t g = i / GROUP;
            uint32_t q;
            if constexpr ((kv_stage::MAX_STAGED_BLOCKS * kv_stage::BLOCK) / GROUP < (1u << 14)) {
                q = div_small<CPB>(g);
            } else {
                q = g / CPB;
            }
            c = coord[(g - q * CPB) * NumBanks + i % NumBanks];
            l1 = slots + (q * RUN + (i / NumBanks) % RUN) * SlotBytes;
        } else {
            const uint32_t u = (i / GROUP) * NumBanks + i % NumBanks;
            c = coord[u % NumCores];
            l1 = slots + ((u / NumCores) * RUN + (i / NumBanks) % RUN) * SlotBytes;
        }
    }
};

// Staged rows of a sparse_sdpa_plan (kv_plan in sparse_sdpa_common.hpp), as the gathers see them (cf. KvStage).
template <uint32_t NumCores, uint32_t SlotBytes>
struct PlannedStage {
    static constexpr bool EXACT = true;
    static_assert(NumCores >= kv_plan::HOLDER_CORES, "a plan needs kv_plan::HOLDER_CORES staging cores");
    uint32_t slots = 0;
    const uint32_t* xy = nullptr;
    uint32_t rows = 0;  // nonzero once the staged rows landed
    static inline uint32_t coord[kv_plan::HOLDER_CORES];

    FORCE_INLINE void init(uint32_t slots_l1, const uint32_t* xy_args) {
        slots = slots_l1;
        xy = xy_args;
        for (uint32_t c = 0; c < kv_plan::HOLDER_CORES; ++c) {
            coord[c] = noc_coord_of(get_noc_addr(xy[c] & 0xffffu, xy[c] >> 16, 0));
        }
    }
    FORCE_INLINE void src_of(uint32_t v, uint32_t& c, uint32_t& l1) const {
        c = coord[(v >> 16) & 0x7fffu];
        l1 = slots + (v & 0xffffu) * SlotBytes;
    }
};

// Copy owner (core, r)'s staged rows of a plan (page core * 2 + r of the row list at rows_addr) into its slots.
template <
    bool BlockCyclic,
    uint32_t ChunkLocal,
    uint32_t Sp,
    uint32_t ShardStrideGap,
    uint32_t SlabStrideGap,
    uint32_t SlotBytes,
    typename Accessor>
FORCE_INLINE void plan_copy_rows(
    uint32_t slots,
    uint32_t rows_addr,
    uint32_t core,
    uint32_t r,
    const Accessor& kv,
    uint32_t page_offset,
    uint32_t kv_rows) {
    if (core >= kv_plan::HOLDER_CORES) {
        return;
    }
    constexpr uint32_t PAGE = kv_plan::PAGE_WORDS * 4;
    const uint32_t scratch = slots + 2 * kv_plan::SLOTS * SlotBytes + r * PAGE;
    const InterleavedAddrGen<true> rows = {.bank_base_address = rows_addr, .page_size = PAGE};
    noc_async_read(get_noc_addr(core * 2 + r, rows), scratch, PAGE);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const volatile tt_l1_ptr uint32_t* list = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    const uint32_t dst = slots + r * kv_plan::SLOTS * SlotBytes;
    for (uint32_t i = 0; i < kv_plan::SLOTS; ++i) {
        const uint32_t row = list[i];
        if (row >= kv_rows) {
            continue;  // EMPTY
        }
        const uint32_t page =
            tt::block_cyclic::logical_to_physical_page<BlockCyclic, ChunkLocal, Sp, ShardStrideGap, SlabStrideGap>(row);
        noc_async_read(kv.get_noc_addr(page_offset + page), dst + i * SlotBytes, SlotBytes);
    }
    noc_async_read_barrier();
}

// Lean K-gather issue (dedicated NoC mode, this kernel's noc_index). Per pick it writes the registers
// ncrisc_noc_fast_read writes plus NOC_PACKET_TAG, under one command-buffer poll, instead of the three polls and a
// fence of async_read_barrier_with_trid + set_read_trid + noc_async_read. Sizes are <= NOC_MAX_BURST_SIZE.
namespace lean_read {
FORCE_INLINE void issue(uint32_t trid, uint32_t coord, uint32_t src_l1, uint32_t dst_l1, uint32_t len) {
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
    }
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_PACKET_TAG, NOC_PACKET_TAG_TRANSACTION_ID(trid));
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_RET_ADDR_LO, dst_l1);
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_TARG_ADDR_LO, src_l1);
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_TARG_ADDR_COORDINATE, coord);
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_AT_LEN_BE, len);
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
}

// Spin until every read tagged `trid` landed. In the ring the read was issued >= 2 issues ago, and each issue polled
// the command buffer first, so the NIU has counted it.
FORCE_INLINE void wait_trid(uint32_t trid) {
    while (NOC_STATUS_READ_REG(noc_index, NIU_MST_REQS_OUTSTANDING_ID(trid)) != 0) {
    }
}

// The last issue reaches the NIU before the ring's tail polls the counters.
FORCE_INLINE void cmd_buf_idle() {
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
    }
}

// Before loading rows that landed: drop stale cached lines (Blackhole) and keep the compiler from hoisting the loads.
FORCE_INLINE void landed_fence() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
}

// Untag (the buffer is idle) and count the call's reads for the standard barriers.
FORCE_INLINE void finish(uint32_t issued) {
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_PACKET_TAG, NOC_PACKET_TAG_TRANSACTION_ID(0));
    noc_reads_num_issued[noc_index] += issued;
    invalidate_l1_cache();
}
}  // namespace lean_read

// trid_ring_gather, except picks inside staged blocks are read from the staged copy and the
// rest from `kv` in DRAM, issued through lean_read: the same destinations and ring (RingDepth reads in flight).
// on_landed(first, end) gets the landed rows in order, LANDED_BATCH rows per fence, so their work overlaps the reads
// still in flight.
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
    static_assert(noc_mode == DM_DEDICATED_NOC, "lean_read counts reads in noc_reads_num_issued (dedicated NoC mode)");
    constexpr uint32_t D = RingDepth;
    static_assert(D >= 2 && D <= 15, "ring trids are 1..D (4-bit tags, 0 = untagged); wait_trid needs D >= 2");
    lean_read::landed_fence();  // the token's index row landed before the first gather and stays until the next token
    const uint32_t* picks = const_cast<const uint32_t*>(idx_ptr) + base;
    const uint32_t cnt = hi - lo;
    uint32_t dst = dst_l1 + lo * k_row_bytes;
    uint32_t trid = 1;
    uint32_t handed = 0;  // rows [lo, lo + handed) went to on_landed; every pick before i - D landed
    for (uint32_t i = 0; i < cnt; ++i) {
        if (i >= D) {
            lean_read::wait_trid(trid);  // pick i - D landed: its trid is free
        }
        const uint32_t n = picks[lo + i];
        uint32_t coord, src;
        bool in_l1;
        if constexpr (Stage::EXACT) {
            in_l1 = static_cast<int32_t>(n) < 0;  // kv_plan::STAGED_BIT | holder core << 16 | slot
            if (in_l1) {
                stage.src_of(n, coord, src);
            }
        } else {
            const uint32_t staged = stage.staged_row(n);
            in_l1 = staged < stage.rows;
            if (in_l1) {
                stage.slot_src(staged, coord, src);
            }
        }
        if (!in_l1) {
            const uint32_t page =
                tt::block_cyclic::logical_to_physical_page<BlockCyclic, ChunkLocal, Sp, ShardStrideGap, SlabStrideGap>(
                    n);
            const uint64_t a = kv.get_noc_addr(page_offset + page);
            coord = noc_coord_of(a);
            src = static_cast<uint32_t>(a);
        }
        lean_read::issue(trid, coord, src, dst, k_row_bytes);
        if (i >= D && i - D + 1 - handed >= tuning::LANDED_BATCH) {
            lean_read::landed_fence();
            on_landed(lo + handed, lo + i - D + 1);
            handed = i - D + 1;
        }
        dst += k_row_bytes;
        trid = trid == D ? 1 : trid + 1;
    }
    lean_read::cmd_buf_idle();
    const uint32_t to_drain = (cnt < D) ? cnt : D;
    for (uint32_t d = 0; d < to_drain; ++d) {
        lean_read::wait_trid(((cnt - to_drain + d) % D) + 1);
    }
    if (handed < cnt) {
        lean_read::landed_fence();
        on_landed(lo + handed, lo + cnt);
    }
    lean_read::finish(cnt);
}

// The staging cores' NoC rectangle {is_rect, x0, y0, x1, y1} (reader common args after the coordinate table).
namespace stage_rect {
enum : uint32_t { IS_RECT = 0, X0, Y0, X1, Y1 };
}

// Polls every ~64 cycles: a tight spin competes for the core's L1 with the RISC doing the staging work (core 0's plan).
FORCE_INLINE void wait_sem_at_least(uint32_t sem_l1, uint32_t target) {
    while (true) {
        invalidate_l1_cache();
        if (*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_l1) >= target) {
            return;
        }
        riscv_wait(64);
    }
}

FORCE_INLINE uint32_t sem_value(uint32_t sem_l1) { return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_l1); }

FORCE_INLINE void set_local_sem(uint32_t id, uint32_t v) {
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id)) = v;
}

// Multicast NoC address of `l1` on every staging core (NoC 1 names the rectangle from its other corner).
FORCE_INLINE uint64_t stage_mcast_addr(const uint32_t* rect, uint32_t l1) {
    const bool noc0 = noc_index == 0;
    return get_noc_multicast_addr(
        rect[noc0 ? stage_rect::X0 : stage_rect::X1],
        rect[noc0 ? stage_rect::Y0 : stage_rect::Y1],
        rect[noc0 ? stage_rect::X1 : stage_rect::X0],
        rect[noc0 ? stage_rect::Y1 : stage_rect::Y0],
        l1);
}

// Set the semaphore at `sem_l1` to `value` on every staging core, this one included (the caller waits for the writes).
template <uint32_t NumCores>
FORCE_INLINE void broadcast_value(uint32_t sem_l1, uint32_t value, const uint32_t* xy, const uint32_t* rect) {
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_l1) = value;
    if (rect[stage_rect::IS_RECT]) {
        noc_semaphore_set_multicast_loopback_src(sem_l1, stage_mcast_addr(rect, sem_l1), NumCores);
    } else {
        for (uint32_t c = 0; c < NumCores; ++c) {
            noc_semaphore_set_remote(sem_l1, get_noc_addr(xy[c] & 0xffffu, xy[c] >> 16, sem_l1));
        }
    }
}

// Core 0: write the staged block list (`entries` 16-bit entries) at the same L1 address on every staging core, this one
// included, ahead of the PLAN semaphore (linked multicast; unicast: waited for, since the semaphore goes through
// another command buffer).
template <uint32_t NumCores>
FORCE_INLINE void broadcast_plan(uint32_t list_l1, uint32_t entries, const uint32_t* xy, const uint32_t* rect) {
    const uint32_t bytes = (entries * 2 + 15) / 16 * 16;
    invalidate_l1_cache();  // the list's stores reached L1 before the NoC reads it
    if (rect[stage_rect::IS_RECT]) {
        noc_async_write_multicast_loopback_src(list_l1, stage_mcast_addr(rect, list_l1), bytes, NumCores, true);
    } else {
        for (uint32_t c = 0; c < NumCores; ++c) {
            noc_async_write(list_l1, get_noc_addr(xy[c] & 0xffffu, xy[c] >> 16, list_l1), bytes);
        }
        noc_async_write_barrier();
    }
}

// The staging plan is split over OWNERS cores (core g * STRIDE is owner g): owner g counts the samples of blocks
// b = j * OWNERS + g (counter j + 1 of its counter array; [0] counts all samples) and plans up to CAP_G of them, staged
// blocks g * CAP_G .. g * CAP_G + CAP_G - 1, listed in segment g (SEG entries) of the list on every core.
template <uint32_t NumCores, uint32_t CapBlocks>
struct PlanLayout {
    static constexpr uint32_t OWNERS = tuning::PLAN_OWNERS < NumCores ? tuning::PLAN_OWNERS : NumCores;
    static constexpr uint32_t STRIDE = NumCores / OWNERS;
    static constexpr uint32_t CAP_G = CapBlocks / OWNERS;
    static constexpr uint32_t SEG = (CAP_G + 7) / 8 * 8;  // 16-byte segments
    static constexpr uint32_t STAGED = OWNERS * CAP_G;    // staged blocks, holes included
    static_assert(OWNERS * SEG * 2 <= kv_stage::LIST_BYTES, "the list region holds every segment");
    static FORCE_INLINE uint32_t pos(uint32_t k) {
        if constexpr (CAP_G == SEG) {
            return k;
        } else {
            const uint32_t g = div_small<CAP_G>(k);
            return g * SEG + (k - g * CAP_G);
        }
    }
    static FORCE_INLINE bool is_owner(uint32_t core) { return core % STRIDE == 0 && core / STRIDE < OWNERS; }
};

// Count SAMPLES / 2 evenly spaced valid picks of one token row (topk picks) at their blocks' owners (NoC atomic
// increments). Returns the valid picks sampled.
template <uint32_t Owners, uint32_t Samples>
FORCE_INLINE uint32_t
count_samples(const uint32_t* picks, uint32_t topk, const uint64_t* owner_noc, uint32_t ctr_l1, uint32_t nblocks) {
    constexpr uint32_t PER_TOKEN = Samples / 2 > 0 ? Samples / 2 : 1;
    const uint32_t step = topk / PER_TOKEN > 0 ? topk / PER_TOKEN : 1;
    uint32_t n = 0;
    for (uint32_t k = 0; k < topk && n < PER_TOKEN; k += step) {
        const uint32_t v = picks[k];
        if (v == 0xFFFFFFFFu) {
            break;
        }
        ++n;
        const uint32_t b = v >> tuning::BLOCK_SHIFT;
        if (b < nblocks) {                  // the partial last block is never staged
            const uint32_t j = b / Owners;  // 16-bit counter j: half j % 2 of word 1 + j / 2
            noc_semaphore_inc(owner_noc[b - j * Owners] | (ctr_l1 + 4 * (1 + j / 2)), (j & 1) ? 0x10000u : 1u);
        }
    }
    return n;
}

// One RISC's share of the sampling: count the picks of `ntok` sampled idx rows (rows_l1, row_bytes apart) at the
// owners once their counters are zeroed (PLAN_GO), then add them to every owner's sample total and count this RISC in
// on every owner's SAMPLES semaphore (two per core: reader and writer).
template <uint32_t Owners, uint32_t Samples = tuning::SAMPLES>
FORCE_INLINE void post_samples(
    uint32_t rows_l1,
    uint32_t row_bytes,
    uint32_t ntok,
    uint32_t topk,
    const uint64_t* owner_noc,
    uint32_t ctr_l1,
    uint32_t nblocks,
    uint32_t plan_l1) {
    wait_sem_at_least(plan_l1, kv_stage::PLAN_GO);
    uint32_t n = 0;
    for (uint32_t t = 0; t < ntok; ++t) {
        n += count_samples<Owners, Samples>(
            reinterpret_cast<const uint32_t*>(rows_l1 + t * row_bytes), topk, owner_noc, ctr_l1, nblocks);
    }
    for (uint32_t o = 0; o < Owners; ++o) {
        noc_semaphore_inc(owner_noc[o] | ctr_l1, n);
    }
    noc_async_atomic_barrier();
    for (uint32_t o = 0; o < Owners; ++o) {
        noc_semaphore_inc(owner_noc[o] | get_semaphore(kv_stage::SAMPLES_SEMAPHORE_ID), 1);
    }
}

// An owner's plan: stage its hottest blocks, as many as minimize COPY_COST_PER_1K * rows + MISS_COST * max(0, KNEE_PCT
// - sampled coverage) (sparse_sdpa_tuning.hpp) with its blocks standing for all (rows and coverage times Owners), at
// most CapG. ctr: [0] all samples, then a 16-bit count per owner block (half j % 2 of word 1 + j / 2, zero up to a
// multiple of 8 blocks). The scan keeps each count, saturated at LEVELS - 1, in `counts` (the RISC's zeroed block
// table) and how many blocks have each count; whole levels are taken from the top. Lists the blocks above the cut
// level, then the cut level's first ones, as global block numbers j * Owners + g; the rest of the CapG entries are
// NO_BLOCK.
template <uint32_t CapG, uint32_t Owners, uint32_t KneePct = tuning::KNEE_PCT>
struct BlockPlan {
    static constexpr uint32_t LEVELS = tuning::PLAN_LEVELS;
    static_assert(LEVELS <= 256, "counts are 8-bit");
    static inline uint16_t level[LEVELS];  // blocks per count ([0] unused)

    static FORCE_INLINE void plan(
        const uint32_t* ctr, uint32_t nblk, uint32_t g, uint8_t* counts, volatile tt_l1_ptr uint16_t* seg) {
        uint32_t ia = 0;
        const uint32_t total = ctr[0];
        if (nblk != 0 && CapG != 0 && total != 0) {
            const uint32_t* c = ctr + 1;  // two 16-bit counters per word
            for (uint32_t b = 0; b < nblk; b += 8) {
                uint32_t w[4];
#pragma GCC unroll 4
                for (uint32_t i = 0; i < 4; ++i) {
                    w[i] = c[b / 2 + i];
                }
                if ((w[0] | w[1] | w[2] | w[3]) == 0) {
                    continue;
                }
#pragma GCC unroll 8
                for (uint32_t i = 0; i < 8; ++i) {
                    const uint32_t v = (i & 1) ? w[i / 2] >> 16 : w[i / 2] & 0xffffu;
                    const uint32_t x = v < LEVELS - 1 ? v : LEVELS - 1;
                    counts[b + i] = x;
                    level[x]++;
                }
            }
            const uint32_t pct_scale = (100u * Owners << 16) / total;  // coverage % = (covered * pct_scale) >> 16
            uint32_t best_cost = tuning::MISS_COST * KneePct, best_level = LEVELS, best_blocks = 0;
            uint32_t taken = 0, covered = 0;
            for (uint32_t v = LEVELS - 1; v >= 1 && taken < CapG; --v) {
                const uint32_t take = level[v] < CapG - taken ? level[v] : CapG - taken;
                if (take == 0) {
                    continue;
                }
                taken += take;
                covered += take * v;  // the top level undercounts its hotter blocks: coverage errs low
                const uint32_t cov = (covered * pct_scale) >> 16;
                const uint32_t miss = cov < KneePct ? KneePct - cov : 0;
                const uint32_t cost =
                    tuning::COPY_COST_PER_1K * Owners * taken * kv_stage::BLOCK / 1024 + tuning::MISS_COST * miss;
                if (cost < best_cost) {
                    best_cost = cost, best_level = v, best_blocks = taken;
                }
            }
            if (best_blocks != 0) {
                uint32_t above = 0;
                for (uint32_t v = best_level + 1; v < LEVELS; ++v) {
                    above += level[v];
                }
                const uint32_t quota = best_blocks - above;  // of the cut level
                uint32_t iq = 0;
                const uint32_t* w = reinterpret_cast<const uint32_t*>(counts);
                for (uint32_t b = 0; b < nblk; b += 4) {
                    const uint32_t x = w[b / 4];
                    if (x == 0) {
                        continue;
                    }
#pragma GCC unroll 4
                    for (uint32_t i = 0; i < 4; ++i) {
                        const uint32_t v = (x >> (8 * i)) & 0xffu;
                        if (v > best_level) {
                            seg[ia++] = (b + i) * Owners + g;
                        } else if (v == best_level && iq < quota) {
                            seg[above + iq++] = (b + i) * Owners + g;
                        }
                    }
                }
                ia = best_blocks;
            }
        }
        for (; ia < CapG; ++ia) {
            seg[ia] = kv_stage::NO_BLOCK;
        }
    }
};

// Copy this core's runs of the staged blocks (parity: reader 0, writer 1), one read per run, RUN_COPY_RING in flight.
// after_issue() runs after each read is issued; reads it issues (untagged: it sets trid 0) land by the return.
template <
    bool BlockCyclic,
    uint32_t ChunkLocal,
    uint32_t Sp,
    uint32_t ShardStrideGap,
    uint32_t SlabStrideGap,
    uint32_t NumCores,
    typename Layout,
    typename Stage,
    typename Accessor,
    typename AfterIssue>
FORCE_INLINE void stage_copy_runs(
    const Stage& stage,
    const Accessor& kv,
    uint32_t page_offset,
    const volatile tt_l1_ptr uint16_t* list,
    uint32_t staged,
    uint32_t core,
    uint32_t parity,
    AfterIssue&& after_issue) {
    constexpr uint32_t RUN = Stage::RUN, GROUP = Stage::GROUP, D = tuning::RUN_COPY_RING;
    constexpr uint32_t NumBanks = GROUP / RUN;
    const uint32_t runs = staged * kv_stage::BLOCK / RUN;
    uint32_t i = 0;
    for (uint32_t lu = parity; lu * NumCores + core < runs; lu += 2, ++i) {
        const uint32_t u = lu * NumCores + core;
        const uint32_t w = (u / NumBanks) * GROUP + u % NumBanks;  // first staged row of the run
        const uint32_t blk = list[Layout::pos(w >> tuning::BLOCK_SHIFT)];
        if (blk == kv_stage::NO_BLOCK) {
            --i;  // a hole: nothing to copy
            continue;
        }
        const uint32_t trid = (i % D) + 1;
        if (i >= D) {
            noc_async_read_barrier_with_trid(trid);
        }
        noc_async_read_set_trid(trid);
        const uint32_t n = (blk << tuning::BLOCK_SHIFT) | (w & (kv_stage::BLOCK - 1));
        const uint32_t page =
            tt::block_cyclic::logical_to_physical_page<BlockCyclic, ChunkLocal, Sp, ShardStrideGap, SlabStrideGap>(n);
        noc_async_read(
            kv.get_noc_addr(page_offset + page), stage.slots + lu * RUN * Stage::SLOT_BYTES, RUN * Stage::SLOT_BYTES);
        after_issue();
    }
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
}

}  // namespace sparse_sdpa
