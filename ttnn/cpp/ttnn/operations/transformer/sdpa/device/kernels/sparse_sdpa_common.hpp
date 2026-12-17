// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdint.h>

#include "sparse_sdpa_tuning.hpp"

// div_up: the kernel API's on device, tt-metalium's on the host.
#if defined(KERNEL_BUILD) || defined(FW_BUILD)
#include "api/alignment.h"
#else
#include <tt-metalium/utils/math.hpp>
#endif

// Host/device constants shared by the sparse-SDPA factory and JIT kernels. Keep this header free of host-only and
// kernel-only dependencies so both compilation paths use the same protocol and packed-cache geometry.
namespace sparse_sdpa {
#if !(defined(KERNEL_BUILD) || defined(FW_BUILD))
using tt::div_up;
#endif

// Uniform dispatch values precede tensor-accessor metadata in each kernel's common arguments.
namespace reader_common_arg {
// KV_ROWS: kv's row count (its T), which bounds the KV staging (see kv_stage).
enum : uint32_t { Q_ADDRESS, KV_ADDRESS, INDICES_ADDRESS, KV_BATCH_PAGE_OFFSET, KV_ROWS, END };
}  // namespace reader_common_arg
namespace writer_common_arg {
enum : uint32_t { OUTPUT_ADDRESS, KV_ADDRESS, KV_BATCH_PAGE_OFFSET, ATTENTION_SINK_ADDRESS, Q_ADDRESS, KV_ROWS, END };
}

constexpr uint32_t INDEX_SENTINEL = 0xFFFFFFFFu;  // an unused top-k slot (sentinels are a contiguous tail)

constexpr uint32_t SCALE_BLOCK_WIDTH = 128;
constexpr uint32_t PACKED_FIELD_ADDRESS_UNIT_BYTES = 16;
constexpr uint32_t CB_PAGE_ALIGNMENT = 16;
constexpr uint32_t CB_DOUBLE_BUFFER_DEPTH = 2;

// Fused dequant (scaled FP8 KV, no attention sink): compute tilizes the FP8 latent and multiplies it by the
// per-row scale in one FPU pass. The FPU needs both sources in one exponent family, and FP8 unpacks as FP16, so
// the scale reaches srcB as FP16. The FPU flushes FP16 subnormals, and the smallest scale the FP8 cast makes is
// clamp(amax, 1e-4) / 448 ~= 2^-22.1, so every scale is sent as scale * 2^FUSED_DEQUANT_EXP_OFFSET to keep it a
// normal FP16 (>= 2^-14) and the factor is removed exactly: Q's RoPE columns are multiplied by 2^OFFSET (so every
// score Q.K carries 2^OFFSET), the softmax scale by 2^-OFFSET, and the normalization's 1 / l by 2^-OFFSET (V, the
// latent, carries 2^OFFSET). All are power-of-two rescales: bit-exact.
// The FPU's FP16 has no inf/NaN (exponent 31 is an ordinary binade, max 2^17 - 2^6), so the scale range is
// [2^(-14-OFFSET), 2^(17-OFFSET)) = [2^-23, 2^8): block amax from the 1e-4 clamp up to 448 * 2^8 = 114688.
constexpr int32_t FUSED_DEQUANT_EXP_OFFSET = 9;
constexpr uint16_t FP16_MAX_BITS = 0x7FFF;  // largest FPU FP16 (exponent 31 is finite)

// FP32 scale -> FP16 bits of scale * 2^FUSED_DEQUANT_EXP_OFFSET, rounded to nearest (even) at FP16's 10 mantissa
// bits; a power-of-two scale is exact. Zero (padding rows) stays zero. Out-of-range scales (outside the range
// above, which no valid cast produces) saturate to the FP16 max or flush to zero.
constexpr uint16_t fused_dequant_fp16_scale(uint32_t scale_fp32_bits) {
    const uint32_t biased = (scale_fp32_bits >> 23) & 0xff;
    const int32_t e = static_cast<int32_t>(biased) - 127 + FUSED_DEQUANT_EXP_OFFSET;
    if (biased == 0 || e < -14) {
        return 0;
    }
    if (e > 16) {
        return FP16_MAX_BITS;
    }
    const uint32_t mantissa = scale_fp32_bits & 0x7fffff;
    const uint32_t rounded = (mantissa + 0xfffu + ((mantissa >> 13) & 1u)) >> 13;  // may carry into the exponent
    const uint32_t bits = (static_cast<uint32_t>(e + 15) << 10) + rounded;
    return static_cast<uint16_t>(bits > FP16_MAX_BITS ? FP16_MAX_BITS : bits);
}

constexpr uint32_t align_cb_page(uint32_t bytes) {
    return ((bytes + CB_PAGE_ALIGNMENT - 1) / CB_PAGE_ALIGNMENT) * CB_PAGE_ALIGNMENT;
}

constexpr uint32_t scale_block_count(uint32_t latent_width) { return latent_width / SCALE_BLOCK_WIDTH; }

constexpr uint32_t scaled_kv_scale_bytes(uint32_t latent_width) {
    return scale_block_count(latent_width) * sizeof(float);
}

constexpr bool scaled_kv_rope_offset_is_aligned(uint32_t latent_width) {
    return (latent_width + scaled_kv_scale_bytes(latent_width)) % PACKED_FIELD_ADDRESS_UNIT_BYTES == 0;
}

constexpr uint32_t packed_kv_payload_bytes(uint32_t k_dim, uint32_t latent_width) {
    return latent_width + scaled_kv_scale_bytes(latent_width) + (k_dim - latent_width) * sizeof(uint16_t);
}

// Reader -> writer dual-NoC gather request. SCALE_DST_L1 is used only by the scaled-cache path. IS_Q: instead of keys,
// rows [16, 32) of the Q tile row of heads [BASE, BASE + 32) into DST_L1 (the core's first Q fetch, see the reader).
namespace gather_request {
constexpr uint32_t BASE = 0;
constexpr uint32_t SPLIT = 1;
constexpr uint32_t IS_LAST = 2;
constexpr uint32_t DST_L1 = 3;
constexpr uint32_t SCALE_DST_L1 = 4;
constexpr uint32_t EMPTY = 5;  // split-K: the segment has no active chunk (no gather, no ack)
constexpr uint32_t IS_Q = 6;
constexpr uint32_t WORD_COUNT = 7;
constexpr uint32_t PAGE_BYTES = align_cb_page(WORD_COUNT * sizeof(uint32_t));
}  // namespace gather_request

// Reader -> compute token control message.
namespace control_message {
constexpr uint32_t ACTIVE_CHUNKS = 0;  // active chunks in THIS segment (the whole token unless split-K)
constexpr uint32_t VALID_KEYS = 1;
constexpr uint32_t CHUNK_BASE = 2;  // first (token-global) chunk index of the segment
constexpr uint32_t SEG_KIND = 3;    // seg_kind::*
constexpr uint32_t WORD_COUNT = 4;
constexpr uint32_t PAGE_BYTES = align_cb_page(WORD_COUNT * sizeof(uint32_t));
}  // namespace control_message

constexpr uint32_t ACK_PAGE_BYTES = CB_PAGE_ALIGNMENT;

// Split-K work distribution (S > cores and S % cores != 0, e.g. GLM: 160 query rows per chip on 96/120 cores): the
// (token, k-chunk) units are dealt contiguously over the cores, so a token may straddle two neighbouring cores. Core i
// runs, in order: an optional HEAD segment (the last chunks of token tok_start-1; its unnormalized flash state
// (out, max, partial row-sum) is NoC-written into core i-1's receive CBs + a semaphore), its FULL tokens, and an
// optional TAIL segment (the first chunks of token tok_start+tok_count; core i+1's HEAD state is merged in before the
// normalize). The HEAD runs first on its core, so the TAIL's wait is normally already satisfied.
namespace seg_kind {
constexpr uint32_t FULL = 0;
constexpr uint32_t HEAD = 1;
constexpr uint32_t TAIL = 2;
}  // namespace seg_kind
// Per-core runtime args (all three kernels). HEAD_C0 = first chunk of the HEAD segment (0 = none); TAIL_C1 = chunk
// count of the TAIL segment (0 = none); PREV_NOC_X/Y = core i-1 (HEAD destination); STAGE_CORE_INDEX = this core's
// index in the KV staging (see kv_stage below).
namespace split_rt_arg {
enum : uint32_t { TOK_START = 0, TOK_COUNT, HEAD_C0, TAIL_C1, PREV_NOC_X, PREV_NOC_Y, STAGE_CORE_INDEX, END };
}

// KV staging (scaled FP8 KV). Most picks of a call repeat: a GLM-5.3 layer reads 160 x 2048 picks per chip from
// 10K-110K distinct rows. Before attention the op copies the hottest blocks of the picks' logical rows into
// the free L1 of its cores and gathers the picks inside them from there; the rest still come from DRAM, so the output
// does not depend on the staging. Knobs: sparse_sdpa_tuning.hpp.
//   1. Every SAMPLER_STRIDE-th reader posts the blocks of SAMPLES picks of its first token to core 0 (COUNT_SEM).
//   2. Core 0 picks the blocks (BlockPlan) and multicasts the staged block list with its length + 1 on the stage_mcast
//      flag (kernel_lib mcast). Each RISC maps logical block -> staged block in its own memory (KvStage::table).
//   3. Each core's reader and writer copy its runs of the staged blocks (KvStage), then count in on core 0
//      (COUNT_SEM again: every sample landed before the plan went out), which raises the flag to LIVE on every core;
//      attention starts after it.
namespace kv_stage {
// Rows of one DRAM bank copied per read (a run). A run group's num_banks * run logical rows must map to consecutive
// physical pages, so in a block-cyclic cache they must lie inside one block of chunk_local rows.
constexpr uint32_t run_rows(bool block_cyclic, uint32_t chunk_local, uint32_t num_banks) {
    uint32_t r = tuning::MAX_RUN_ROWS;
    while (block_cyclic && r > 1 && chunk_local % (num_banks * r) != 0) {
        r /= 2;
    }
    return r;
}
// L1 and DRAM alignment: hal::get_l1_alignment() / hal::get_dram_alignment() on the host, compile-time args in the
// kernels. Sample slots and the list are NoC writes; the staged rows after the metadata are DRAM read destinations.
struct Alignment {
    uint32_t l1;
    uint32_t dram;
};
constexpr uint32_t MAX_BLOCKS = 1024;  // KvStage::table entries (a power of two)
constexpr uint8_t NOT_STAGED = 0xff;   // table entry of a block in DRAM (block NOT_STAGED is past any staging)
constexpr uint32_t MAX_STAGED_BLOCKS = NOT_STAGED - 1;
using BlockId = uint16_t;                // a block in sample slots and the staged block list
constexpr BlockId PAST_BLOCKS = 0xffff;  // a sampled row past every block: plan() drops ids >= the cache's blocks
static_assert(MAX_BLOCKS <= PAST_BLOCKS);
// The staging can run: whole run groups per block, and a block-cyclic chunk holds whole run groups.
constexpr bool supported(bool block_cyclic, uint32_t chunk_local, uint32_t num_banks) {
    const uint32_t group = num_banks * run_rows(block_cyclic, chunk_local, num_banks);
    return group > 0 && (1u << tuning::BLOCK_SHIFT) % group == 0 && (!block_cyclic || chunk_local % group == 0);
}
// Front of the staging CB: a sample slot per sampler and a scratch one (a uint32_t count, then that many BlockIds;
// written by sample_picks, read by BlockPlan::plan), then the staged block list; the staged rows follow.
constexpr uint32_t sample_slot_bytes(Alignment a) {
    return div_up(sizeof(uint32_t) + tuning::SAMPLES * sizeof(BlockId), a.l1) * a.l1;
}
constexpr uint32_t sampling_cores(uint32_t num_cores) { return div_up(num_cores, tuning::SAMPLER_STRIDE); }
// A sampler builds its slot in the scratch slot.
constexpr uint32_t scratch_offset(uint32_t num_cores, Alignment a) {
    return sampling_cores(num_cores) * sample_slot_bytes(a);
}
constexpr uint32_t list_offset(uint32_t num_cores, Alignment a) {
    return scratch_offset(num_cores, a) + sample_slot_bytes(a);
}
constexpr uint32_t meta_bytes(uint32_t num_cores, Alignment a) {
    return div_up(list_offset(num_cores, a) + MAX_STAGED_BLOCKS * sizeof(BlockId), a.dram) * a.dram;
}
// Bytes core 0 broadcasts for a list of `staged` blocks.
constexpr uint32_t list_bytes(uint32_t staged, uint32_t l1_align) {
    return div_up(staged * sizeof(BlockId), l1_align) * l1_align;
}
// Staging rows per core that a CB of `pages` slots holds after the metadata, whole runs only.
constexpr uint32_t core_rows(uint32_t pages, uint32_t slot_bytes, uint32_t num_cores, uint32_t run, Alignment a) {
    if (pages == 0 || slot_bytes == 0 || run == 0) {
        return 0;
    }
    const uint32_t meta_pages = div_up(meta_bytes(num_cores, a), slot_bytes);
    return pages > meta_pages ? (pages - meta_pages) / run * run : 0;
}
// log2 of the staged block of a cache of kv_rows rows: tuning::BLOCK_SHIFT, or larger when that many blocks overflow
// the table (the partial last block and the sentinel entry MAX_BLOCKS - 1 must stay in it).
constexpr uint32_t block_shift(uint32_t kv_rows) {
    uint32_t s = tuning::BLOCK_SHIFT;
    while ((kv_rows >> s) + 2 > MAX_BLOCKS) {
        ++s;
    }
    return s;
}
constexpr uint32_t cap_blocks(
    uint32_t pages, uint32_t slot_bytes, uint32_t num_cores, uint32_t run, Alignment a, uint32_t shift) {
    const uint32_t b = (core_rows(pages, slot_bytes, num_cores, run, a) * num_cores) >> shift;
    return b < MAX_STAGED_BLOCKS ? b : MAX_STAGED_BLOCKS;
}
// The staging cores' NoC coordinates in the reader's and the writer's common runtime args: one Xy (x | y << COORD_BITS)
// per core, XY_PER_WORD per word, in core order.
constexpr uint32_t COORD_BITS = 8;
constexpr uint32_t COORD_MASK = (1u << COORD_BITS) - 1;
using Xy = uint16_t;
constexpr uint32_t XY_PER_WORD = sizeof(uint32_t) / sizeof(Xy);
constexpr Xy pack_xy(uint32_t x, uint32_t y) { return static_cast<Xy>(x | (y << COORD_BITS)); }
constexpr uint32_t xy_x(Xy xy) { return xy & COORD_MASK; }
constexpr uint32_t xy_y(Xy xy) { return xy >> COORD_BITS; }
constexpr uint32_t xy_words(uint32_t num_cores) { return div_up(num_cores, XY_PER_WORD); }
// Core i's packed coordinates, shifted to its place in word i / XY_PER_WORD.
constexpr uint32_t xy_in_word(uint32_t i, uint32_t x, uint32_t y) {
    return static_cast<uint32_t>(pack_xy(x, y)) << (sizeof(Xy) * 8 * (i % XY_PER_WORD));
}
// The reader and the writer copy alternate runs of the staged blocks.
constexpr uint32_t COPY_RISCS = 2;
constexpr uint32_t COUNT_SEMAPHORE_ID = 1;   // core 0: samplers whose samples landed, then cores whose copy landed
constexpr uint32_t WRITER_SEMAPHORE_ID = 2;  // local: the writer's runs landed
// Core 0's staging multicast flag: the staged block count + 1 with the list, then LIVE once every core's copy landed
// (above any count, so it is waited for with observe_signal(LIVE)).
constexpr uint32_t LIVE = MAX_STAGED_BLOCKS + 2;
}  // namespace kv_stage
// Values the HEAD sender adds to core i-1's semaphore.
constexpr uint32_t SPLIT_PARTIAL_EMPTY = 1;  // the HEAD had no active chunk (sentinel tail): nothing to merge
constexpr uint32_t SPLIT_PARTIAL_VALID = 2;

// Circular buffers beside the recipe compute layout (CBs 0-16 and 29-31, recipe_compute_program; compute and the writer
// use recipe_ring_cb's names for those and for the checkpoint pair). Compute packs only into CBs below 32.
namespace recipe_cb {
// Split-K HEAD: compute's state checkpoint request / ack (recipe_checkpoint.hpp; the writer sends the state to core
// i-1).
constexpr uint32_t checkpoint_request = 17, checkpoint_ack = 18;
// Per-row sinks: one column tile per Q tile row (recipe::sink_rows), built once by the writer.
constexpr uint32_t sink = 19;
constexpr uint32_t q_rm = 20;          // Q rows (row-major, reader -> compute tilize), one tile row of heads per push
constexpr uint32_t k_rm = 21;          // gathered K rows of a chunk (row-major), or a packed scaled-FP8 slab
constexpr uint32_t k_rope_rm = 22;     // scaled FP8: format-only BF16 view of the packed slab (RoPE field)
constexpr uint32_t k_scale = 23;       // scaled FP8: per-row broadcast scale tiles (FP32, or FP16 with fused dequant)
constexpr uint32_t k_latent = 24;      // scaled FP8 without fused dequant: one slab's BF16 latent tiles
constexpr uint32_t out_rm = 25;        // untilized output rows (compute -> writer)
constexpr uint32_t ctrl = 26;          // reader -> compute: per-segment control_message
constexpr uint32_t kreq = 27;          // reader -> writer K-gather handoff (dual-NoC split)
constexpr uint32_t kack = 28;          // writer -> reader: its half of the chunk landed
constexpr uint32_t merge_corr = 15;    // split-K TAIL: exp(m_b - m) per Q row (the recipe's mask CB, unused here)
constexpr uint32_t idx = 33;           // reader-internal: one token's index row (uint32); the writer reads it too
constexpr uint32_t sink_scratch = 34;  // writer scratch for gathering sink scalars
// Split-K TAIL: core i+1's HEAD state, NoC-written straight into these CBs' bases (the same L1 on every core): O rows
// (vd FP32 tiles each), maxima (the recipe's max format), l (FP32); then the writer's merge control page.
constexpr uint32_t recv_out = 35, recv_max = 36, recv_sum = 37, merge_ctrl = 38;
// KV staging (kv_stage): the sample slots, the staged block list and this core's staged rows.
constexpr uint32_t stage = 39;
// Split K (STANDARD / FAST on scaled FP8): K^T's RoPE field tiles (BF16), beside the BFP8 latent in the recipe K CB.
constexpr uint32_t k_rope = 40;
}  // namespace recipe_cb

// Compile-time argument positions. The factory checks the vector size against each END value before appending
// TensorAccessorArgs, while the kernels use the same names to decode the stream.
namespace reader_ct_arg {
enum : uint32_t {
    H = 0,
    S,
    TOPK,
    K_CHUNK,
    K_DIM,
    Q_ELEM_BYTES,
    KV_ELEM_BYTES,
    IDX_ELEM_BYTES,
    BLOCK_CYCLIC,
    BC_CHUNK_LOCAL,
    BC_SP,
    BC_SHARD_STRIDE_GAP,
    BC_SLAB_STRIDE_GAP,
    SCALED_KV,
    LATENT_WIDTH,
    PACKED_ROW_BYTES,
    SPLIT_K,
    FUSED_DEQUANT,       // scaled KV without sink: compute fuses tilize x scale (FP16 scale tiles)
    Q_TILES,             // Q tile rows per head pass (with padding rows)
    PASSES,              // head passes per token
    K_STAGE_ROWS,        // unscaled KV: key rows per gather (a step's chunks, k_chunk, or fewer at the L1 floor)
    Q_VIA_K_RM,          // Q rows go through cb_k_rm (same row format; no cb_q_rm), ahead of the token's K rows
    Q_STAGE_TILES,       // Q tile rows the reader reads per push (one read barrier each)
    PAGED_POOL,          // paged TILE cache (SparsePagedKV): tokens per pool; 0 = row-major kv
    PAGED_BLOCKS,        // paged TILE cache: the user's blocks (ids past them read as zero keys)
    STAGE_PAGES,         // KV staging CB pages per core, metadata included (0: no staging; see kv_stage)
    STAGE_NUM_CORES,     // cores holding staged rows (all of the op's cores)
    STAGE_NUM_BANKS,     // kv's DRAM banks (its pages are dealt round-robin over them)
    STAGE_L1_ALIGNMENT,  // kv_stage::Alignment
    STAGE_DRAM_ALIGNMENT,
    STAGE_BLOCK_SHIFT,  // kv_stage::block_shift of the cache
    GATHER_SLABS,       // scaled KV: 32-row slabs per gather request (compute's dq_slab_group; divides the chunk)
    END,
};
}  // namespace reader_ct_arg

namespace writer_ct_arg {
enum : uint32_t {
    H = 0,
    S,
    V_DHT,
    OUT_ELEM_BYTES,
    BLOCK_CYCLIC,
    BC_CHUNK_LOCAL,
    BC_SP,
    BC_SHARD_STRIDE_GAP,
    BC_SLAB_STRIDE_GAP,
    SCALED_KV,
    K_DIM,
    KV_ELEM_BYTES,
    PACKED_ROW_BYTES,
    USE_ATTENTION_SINK,
    SPLIT_K,
    FUSED_DEQUANT,
    Q_TILES,
    PASSES,
    FP32_STATE,    // the recipe's state maxima are FP32 tiles (BALANCED, ACCURATE), else BF16
    PAGED_POOL,    // as reader_ct_arg::PAGED_POOL
    PAGED_BLOCKS,  // as reader_ct_arg::PAGED_BLOCKS
    K_CHUNK,       // keys per gathered chunk (the paged gather's K^T layout)
    Q_ELEM_BYTES,  // q's element size (the writer reads half of the core's first Q fetch)
    STAGE_PAGES,   // as reader_ct_arg::STAGE_*
    STAGE_NUM_CORES,
    STAGE_NUM_BANKS,
    STAGE_L1_ALIGNMENT,
    STAGE_DRAM_ALIGNMENT,
    STAGE_BLOCK_SHIFT,
    END,
};
}  // namespace writer_ct_arg

}  // namespace sparse_sdpa
