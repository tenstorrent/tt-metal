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
// the scale reaches srcB as FP16. The FPU flushes FP16 subnormals, and the smallest scale the power-of-two cast makes
// is 2^ceil(log2(1e-4 / 448)) = 2^-22, so every scale is sent as scale * 2^FUSED_DEQUANT_EXP_OFFSET to keep it a
// normal FP16 (>= 2^-14) and the factor is removed exactly: Q's RoPE columns are multiplied by 2^OFFSET so every
// score is 2^OFFSET times the true one and the softmax scale carries 2^-OFFSET (so scale * Q.K is unchanged), and the
// row-sum identity tile holds 2^OFFSET (so out/sum is unchanged). All are power-of-two rescales: bit-exact.
// The FPU's FP16 has no inf/NaN (exponent 31 is an ordinary binade, max 2^17 - 2^6), so the scale range is
// [2^(-14-OFFSET), 2^(17-OFFSET)) = [2^-23, 2^8): power-of-two scales 2^-23 .. 2^7, block amax up to 448 * 2^7.
constexpr int32_t FUSED_DEQUANT_EXP_OFFSET = 9;
constexpr uint16_t FP16_MAX_BITS = 0x7FFF;  // largest FPU FP16 (exponent 31 is finite)

// FP32 scale -> FP16 bits of scale * 2^FUSED_DEQUANT_EXP_OFFSET, rounded to nearest (even) at FP16's 10 mantissa
// bits; a power-of-two scale is exact. Zero (padding rows) stays zero. Scales outside the range above saturate to the
// FP16 max or flush to zero.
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

// ROW_BFP4 (fork option): a row record = its k_dim / 16 shared exponents twice (copy 0 at byte 0, copy 1 at byte
// k_dim / 16), then k_dim / 2 bytes of nibbles (value 2i in the low nibble of byte i). A gathered row's exponents go to
// exps + p (k_dim / 16) of the staging block: the copy whose offset is congruent with that destination mod 64 (the
// DRAM read alignment) is read. The block [k_chunk rows' exponents | k_chunk rows' nibbles] is then a row-major
// bfloat4_b tensor the unpacker reads by datum index, one face row (16 values, 1 exponent) per UNPACR.
constexpr uint32_t ROW_BFP4_GROUP = 16;
constexpr uint32_t row_bfp4_exp_bytes(uint32_t k_dim) { return k_dim / ROW_BFP4_GROUP; }
constexpr uint32_t row_bfp4_bytes(uint32_t k_dim) { return 2 * row_bfp4_exp_bytes(k_dim) + k_dim / 2; }
constexpr uint32_t ROW_BFP4_ALIGN = 64;
// staging block: k_chunk rows' exponents, then their nibbles, + slack to put the block on a 64 B boundary
constexpr uint32_t row_bfp4_block_bytes(uint32_t k_dim, uint32_t k_chunk) {
    return k_chunk * (row_bfp4_exp_bytes(k_dim) + k_dim / 2) + ROW_BFP4_ALIGN;
}
// the 4-bit chunk's record scratch: whole records land here (one DRAM read a row), then split by local copies
constexpr uint32_t row_bfp4_rec_bytes(uint32_t k_dim, uint32_t k_chunk) {
    return k_chunk * row_bfp4_bytes(k_dim) + ROW_BFP4_ALIGN;
}
// bfloat8_b row records (the window: kv_window uint8, or kv with ROW_BFP8): the same with one byte a value
constexpr uint32_t row_bfp8_bytes(uint32_t k_dim) { return 2 * row_bfp4_exp_bytes(k_dim) + k_dim; }
constexpr uint32_t row_bfp8_block_bytes(uint32_t k_dim, uint32_t k_chunk) {
    return k_chunk * (row_bfp4_exp_bytes(k_dim) + k_dim) + ROW_BFP4_ALIGN;
}
// bfloat8_b window blocks (ckv_bfp4 blocks=True): WINDOW_BLOCK_ROWS consecutive rows a page, [their exponents | the
// same, 32 B on | their values], so a window of consecutive rows reads in two NoC reads a block
constexpr uint32_t WINDOW_BLOCK_ROWS = 32;
constexpr uint32_t window_block_exp2(uint32_t k_dim) {
    return WINDOW_BLOCK_ROWS * row_bfp4_exp_bytes(k_dim) + row_bfp4_exp_bytes(k_dim);
}
constexpr uint32_t window_block_data(uint32_t k_dim) {
    return (window_block_exp2(k_dim) + WINDOW_BLOCK_ROWS * row_bfp4_exp_bytes(k_dim) + ROW_BFP4_ALIGN - 1) /
           ROW_BFP4_ALIGN * ROW_BFP4_ALIGN;
}
constexpr uint32_t window_block_bytes(uint32_t k_dim) { return window_block_data(k_dim) + WINDOW_BLOCK_ROWS * k_dim; }

// Reader -> writer dual-NoC gather request. scale_dst_l1 is used only by a scaled-KV request.
namespace gather_request {
enum Kind : uint32_t { K, LAST_K, Q, EMPTY_HEAD };
struct Message {
    Kind kind;
    uint32_t base = 0;  // First key index for K or first head for Q.
    uint32_t dst_l1 = 0;
    uint32_t split = 0;
    uint32_t scale_dst_l1 = 0;
    // Fork option (ROW_BFP4 / ROW_BFP8 / KV_WINDOW, SPARSE_SDPA_SPLIT_WINDOW): a K request's source, WINDOW (chunk 0
    // of the [window | top-k] list) or TOPK (kv: bfloat4_b records or bf16 rows). 0 = TOPK on every other path.
    uint32_t window = 0;
};
constexpr uint32_t TOPK = 0;
constexpr uint32_t WINDOW = 1;
constexpr uint32_t PAGE_BYTES = align_cb_page(sizeof(Message));
}  // namespace gather_request

// Reader -> compute token control message.
namespace control_message {
constexpr uint32_t ACTIVE_CHUNKS = 0;  // active chunks in THIS segment (the whole token unless split-K)
constexpr uint32_t VALID_KEYS = 1;
constexpr uint32_t CHUNK_BASE = 2;    // first (token-global) chunk index of the segment
constexpr uint32_t SEG_KIND = 3;      // seg_kind::*
constexpr uint32_t WINDOW_VALID = 4;  // fork option (ROW_BFP4 / KV_WINDOW): valid keys of chunk 0 (the window)
constexpr uint32_t WORD_COUNT = 5;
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

// Compile-time argument positions. The factory checks the vector size against each END value before appending
// TensorAccessorArgs, while the kernels use the same names to decode the stream.
namespace reader_ct_arg {
enum : uint32_t {
    H = 0,
    S,
    TOPK,
    K_CHUNK,
    K_DIM,
    CB_Q_RM,
    CB_K_RM,
    CB_MASK_PART,
    CB_IDX,
    CB_CTRL,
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
    CB_K_SCALE_BCAST,
    PACKED_ROW_BYTES,
    CB_KREQ,
    CB_KACK,
    SPLIT_K,
    FUSED_DEQUANT,       // scaled KV without sink: compute fuses tilize x scale (FP16 scale tiles)
    STAGE_PAGES,         // KV staging CB pages per core, metadata included (0: no staging; see kv_stage)
    STAGE_NUM_CORES,     // cores holding staged rows (all of the op's cores)
    CB_STAGE,            // the staging slots
    STAGE_NUM_BANKS,     // kv's DRAM banks (its pages are dealt round-robin over them)
    STAGE_L1_ALIGNMENT,  // kv_stage::Alignment
    STAGE_DRAM_ALIGNMENT,
    STAGE_BLOCK_SHIFT,  // kv_stage::block_shift of the cache
    GATHER_SLABS,       // scaled KV: 32-row slabs per gather request (compute's DQ_SLAB_GROUP; divides the chunk)
    END,
};
}  // namespace reader_ct_arg

namespace writer_ct_arg {
enum : uint32_t {
    H = 0,
    S,
    V_DHT,
    CB_OUT_RM,
    CB_SCALE,
    CB_COL_IDENTITY,
    CB_NEGINF,
    OUT_ELEM_BYTES,
    BLOCK_CYCLIC,
    BC_CHUNK_LOCAL,
    BC_SP,
    BC_SHARD_STRIDE_GAP,
    BC_SLAB_STRIDE_GAP,
    SCALED_KV,
    K_DIM,
    KV_ELEM_BYTES,
    CB_IDX,
    CB_KREQ,
    CB_KACK,
    PACKED_ROW_BYTES,
    USE_ATTENTION_SINK,
    CB_ATTENTION_SINK,
    CB_SINK_SCRATCH,
    SPLIT_K,
    CB_HEAD_OUT,
    CB_HEAD_MAX,
    CB_HEAD_SUM,
    CB_HEAD_READY,
    CB_HEAD_ACK,
    CB_RECV_OUT,
    CB_RECV_MAX,
    CB_RECV_SUM,
    CB_MERGE_CTRL,
    FUSED_DEQUANT,
    Q_ELEM_BYTES,
    STAGE_PAGES,
    STAGE_NUM_CORES,
    CB_STAGE,
    STAGE_NUM_BANKS,
    STAGE_L1_ALIGNMENT,
    STAGE_DRAM_ALIGNMENT,
    STAGE_BLOCK_SHIFT,
    END,
};
}  // namespace writer_ct_arg

namespace compute_ct_arg {
enum : uint32_t {
    H = 0,
    DHT,
    V_DHT,
    SKT,
    SCALE,
    CB_Q_RM,
    CB_Q_IN,
    CB_K_RM,
    CB_K_IN,
    CB_NEGINF,
    CB_MASK_PART,
    CB_SCALE,
    CB_QK_IM,
    CB_MAX_A,
    CB_MAX_B,
    CB_SUM_A,
    CB_SUM_B,
    CB_OUT_A,
    CB_OUT_B,
    CB_CORR,
    CB_OUT_IM,
    CB_OUT_RM,
    CB_CTRL,
    CB_COL_IDENTITY,
    CB_RECIP_SCRATCH,
    SCALED_KV,
    CB_K_ROPE_RM,
    CB_K_SCALE_BCAST,
    CB_K_LATENT_TILE,
    CB_K_ROPE_TILE,
    MATH_APPROX_MODE,
    QUERY_SUBBLOCK,
    PACKED_ROW_BYTES,
    USE_ATTENTION_SINK,
    CB_ATTENTION_SINK,
    SPLIT_K,
    CB_HEAD_READY,
    CB_HEAD_ACK,
    CB_RECV_OUT,
    CB_RECV_MAX,
    CB_RECV_SUM,
    CB_MERGE_CTRL,
    FUSED_DEQUANT,
    K_MATMUL_FIDELITY,  // MathFidelity of the matmuls with cb_k_in as an operand (QK's K, PV's V)
    DQ_SLAB_GROUP,      // fused dequant: 32-row K slabs reconstructed per init (divides the chunk's slabs)
    END,
};
}  // namespace compute_ct_arg

// The index list is [window k_chunk | top-k], each part with its own sentinel tail, chunk 0 read from kv_window:
// ROW_BFP4 (bfloat4_b records after the window) and KV_WINDOW (BF16 kv rows after a bf16 window; fork option).
#if defined(SPARSE_SDPA_ROW_BFP4) || defined(SPARSE_SDPA_KV_WINDOW)
#define SPARSE_SDPA_SPLIT_WINDOW 1
#endif

// SPARSE_SDPA_ROW_BFP4 (fork option): extra compile-time args after the END of each block (reader / writer:
// staging row CB, tile CB, staging row stride; compute: the tile CB), then the tensor accessors.
// SPARSE_SDPA_WINDOW_BFP8 (with it): the window's bfloat8_b staging row CB and tile CB follow (COUNT_BFP8).
namespace row_bfp4_ct_arg {
enum : uint32_t { CB_K4_RM = 0, CB_K4, K_CHUNK, CB_K4_REC, COUNT, CB_K8_RM = COUNT, CB_K8, COUNT_BFP8 };
}
#if defined(SPARSE_SDPA_ROW_BFP4) && defined(SPARSE_SDPA_WINDOW_BFP8)
constexpr uint32_t ROW_BFP4_CT_COUNT = row_bfp4_ct_arg::COUNT_BFP8;
constexpr uint32_t ROW_BFP4_COMMON_COUNT = 1;  // the window's address, after each kernel's fixed common args
#elif defined(SPARSE_SDPA_ROW_BFP4)
constexpr uint32_t ROW_BFP4_CT_COUNT = row_bfp4_ct_arg::COUNT;
constexpr uint32_t ROW_BFP4_COMMON_COUNT = 1;  // the kv_window address, after each kernel's fixed common args
#elif defined(SPARSE_SDPA_KV_WINDOW)
// BF16 kv + a bf16 kv_window (fork option): no extra compile-time args, the window's address after the common args
constexpr uint32_t ROW_BFP4_CT_COUNT = 0;
constexpr uint32_t ROW_BFP4_COMMON_COUNT = 1;
#else
constexpr uint32_t ROW_BFP4_CT_COUNT = 0;
constexpr uint32_t ROW_BFP4_COMMON_COUNT = 0;
#endif

}  // namespace sparse_sdpa
