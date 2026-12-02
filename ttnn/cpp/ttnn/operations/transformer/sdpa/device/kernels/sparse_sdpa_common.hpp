// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdint.h>

#include "sparse_sdpa_tuning.hpp"

// Host/device constants shared by the sparse-SDPA factory and JIT kernels. Keep this header free of host-only and
// kernel-only dependencies so both compilation paths use the same protocol and packed-cache geometry.
namespace sparse_sdpa {

// Uniform dispatch values precede tensor-accessor metadata in each kernel's common arguments.
namespace reader_common_arg {
// KV_ROWS: kv's row count (its T), which bounds the KV staging (see kv_stage).
enum : uint32_t { Q_ADDRESS, KV_ADDRESS, INDICES_ADDRESS, KV_BATCH_PAGE_OFFSET, KV_ROWS, STAGED_ROWS_ADDRESS, END };
}  // namespace reader_common_arg
namespace writer_common_arg {
enum : uint32_t {
    OUTPUT_ADDRESS,
    KV_ADDRESS,
    KV_BATCH_PAGE_OFFSET,
    ATTENTION_SINK_ADDRESS,
    Q_ADDRESS,
    KV_ROWS,
    STAGED_ROWS_ADDRESS,
    END
};
}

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

// Reader -> writer dual-NoC gather request. scale_dst_l1 is used only by a scaled-KV request.
namespace gather_request {
enum Kind : uint32_t { K, LAST_K, Q, EMPTY_HEAD };
struct Message {
    Kind kind;
    uint32_t base = 0;  // First key index for K or first head for Q.
    uint32_t dst_l1 = 0;
    uint32_t split = 0;
    uint32_t scale_dst_l1 = 0;
};
constexpr uint32_t PAGE_BYTES = align_cb_page(sizeof(Message));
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
// 10K-110K distinct rows. Before attention the op copies the hottest BLOCK-row blocks of the picks' logical rows into
// the free L1 of its cores and gathers the picks inside them from there; the rest still come from DRAM, so the output
// does not depend on the staging. Knobs: sparse_sdpa_tuning.hpp.
//   1. Plan owners (PlanLayout: OWNERS cores, each owning the blocks b % OWNERS == its index) zero their sample
//      counters and count in on core 0 (STAGED_SEM), which sets PLAN_GO on every core (PLAN_SEM).
//   2. Every core's reader and writer each sample SAMPLES / 2 picks of one of its tokens and count them at the picks'
//      owners with NoC atomic increments, then count in on every owner (SAMPLES_SEM).
//   3. Each owner plans its share of the blocks (BlockPlan) and sends its list segment to core 0 (STAGED_SEM), which
//      multicasts the whole list, then PLAN_BASE + the staged block count (PLAN_SEM). Each RISC maps logical block ->
//      staged block in its own local memory (KvStage::table).
//   4. Each core's reader and writer copy its runs of the staged blocks (KvStage), then count in on core 0
//      (STAGED_SEM), which sets LIVE_SEM on every core; attention starts after it.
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
constexpr uint32_t BLOCK = 1u << tuning::BLOCK_SHIFT;  // logical rows per staged block
// KvStage::table entries (a power of two): a 512K-row cache at BLOCK_SHIFT <= 9.
constexpr uint32_t MAX_BLOCKS = (1u << 19) >> tuning::BLOCK_SHIFT > 1024 ? (1u << 19) >> tuning::BLOCK_SHIFT : 1024;
constexpr uint8_t NOT_STAGED = 0xff;  // table entry of a block in DRAM (NOT_STAGED * BLOCK is past any staging)
constexpr uint32_t MAX_STAGED_BLOCKS = NOT_STAGED - 1;
// The staging can run: whole run groups per block, and a block-cyclic chunk holds whole run groups.
constexpr bool supported(bool block_cyclic, uint32_t chunk_local, uint32_t num_banks) {
    const uint32_t group = num_banks * run_rows(block_cyclic, chunk_local, num_banks);
    return group > 0 && BLOCK % group == 0 && (!block_cyclic || chunk_local % group == 0);
}
// Front of the staging CB: the staged block list (PlanLayout's segments); the staged rows follow. Before the plan,
// each plan owner's rows hold its sample counters (COUNTERS_BYTES) and every sampler's rows its idx rows (at
// SAMPLE_IDX_OFFSET).
constexpr uint32_t LIST_BYTES = 512;
constexpr uint16_t NO_BLOCK = 0xffff;  // list entry of a hole
constexpr uint32_t meta_bytes(uint32_t /*num_cores*/) { return LIST_BYTES; }
constexpr uint32_t COUNTERS_BYTES = (MAX_BLOCKS + 16) * 4;
constexpr uint32_t SAMPLE_IDX_OFFSET = (COUNTERS_BYTES + 63) / 64 * 64;
// PLAN semaphore (every core): PLAN_GO once the owners' counters are zeroed, PLAN_BASE + staged blocks once the list
// landed. STAGED semaphore (core 0) counts, in turn, the owners that zeroed their counters, the owners whose list
// segment landed, and the cores whose copy landed.
constexpr uint32_t PLAN_GO = 1;
constexpr uint32_t PLAN_BASE = 2;
// Staging rows per core that a CB of `pages` slots holds after the metadata, whole runs only.
constexpr uint32_t core_rows(uint32_t pages, uint32_t slot_bytes, uint32_t num_cores, uint32_t run) {
    if (pages == 0 || slot_bytes == 0 || run == 0) {
        return 0;
    }
    const uint32_t meta_pages = (meta_bytes(num_cores) + slot_bytes - 1) / slot_bytes;
    return pages > meta_pages ? (pages - meta_pages) / run * run : 0;
}
// Whole blocks of a cache of kv_rows rows (0 when it has too many to stage: the partial last block and the sentinel
// entry MAX_BLOCKS - 1 must stay in the table).
constexpr uint32_t blocks_of(uint32_t kv_rows) { return kv_rows / BLOCK + 2 <= MAX_BLOCKS ? kv_rows / BLOCK : 0; }
constexpr uint32_t cap_blocks(uint32_t pages, uint32_t slot_bytes, uint32_t num_cores, uint32_t run) {
    const uint32_t b = core_rows(pages, slot_bytes, num_cores, run) * num_cores / BLOCK;
    return b < MAX_STAGED_BLOCKS ? b : MAX_STAGED_BLOCKS;
}
constexpr uint32_t SAMPLES_SEMAPHORE_ID = 1;  // plan owners: samplers whose samples landed
constexpr uint32_t STAGED_SEMAPHORE_ID = 2;   // core 0: cores whose copy landed
constexpr uint32_t WRITER_SEMAPHORE_ID = 3;   // local: the writer's runs landed
constexpr uint32_t PLAN_SEMAPHORE_ID = 4;     // PLAN_GO, then PLAN_BASE + staged blocks (set by core 0)
constexpr uint32_t LIVE_SEMAPHORE_ID = 5;     // 1 once every core's copy landed (set by core 0)
constexpr uint32_t IDX_SEMAPHORE_ID = 6;      // local: 1 + the tokens whose idx rows the reader read for sampling
}  // namespace kv_stage
// Exact KV staging from a sparse_sdpa_plan (kernels/dataflow/sparse_sdpa_plan.cpp). The plan rewrites the indices: a
// staged pick is STAGED_BIT | holder core << 16 | slot (0..255, the holder's staging CB slot), every other pick its
// bare row. Plan slot g lives on attention core g / 256, slot g % 256; the plan's row list holds the row of every plan
// slot (EMPTY when unused), page p = slots [p * PAGE_WORDS, +PAGE_WORDS) = the slots attention RISC (p / 2, p % 2)
// copies.
namespace kv_plan {
// Holder core h copies pages 2h, 2h + 1 (its reader, its writer).
constexpr uint32_t PAGE_WORDS = 128;
constexpr uint32_t SLOTS = PAGE_WORDS;  // per attention RISC
constexpr uint32_t HOLDER_CORES = 64;
constexpr uint32_t PAGES = HOLDER_CORES * 2;
constexpr uint32_t STAGED_BIT = 0x80000000u;
// Plan slot g = page * PAGE_WORDS + i -> staged index STAGED_BIT | (g >> HOLDER_SHIFT) << 16 | (g & HOLDER_MASK).
constexpr uint32_t HOLDER_SHIFT = 8;
constexpr uint32_t HOLDER_MASK = (1u << HOLDER_SHIFT) - 1;
static_assert((1u << HOLDER_SHIFT) == 2 * PAGE_WORDS);
inline constexpr uint32_t staged_index(uint32_t g) {
    return STAGED_BIT | ((g >> HOLDER_SHIFT) << 16) | (g & HOLDER_MASK);
}
constexpr uint32_t EMPTY = 0xFFFFFFFFu;
// Staging CB pages: both RISCs' slots, then a page-list scratch per RISC.
constexpr uint32_t stage_pages(uint32_t slot_bytes) {
    return 2 * SLOTS + (2 * PAGE_WORDS * 4 + slot_bytes - 1) / slot_bytes;
}
}  // namespace kv_plan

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
    FUSED_DEQUANT,     // scaled KV without sink: compute fuses tilize x scale (FP16 scale tiles)
    STAGE_PAGES,       // KV staging CB pages per core, metadata included (0: no staging; see kv_stage)
    STAGE_SLOT_BYTES,  // L1 stride of the staging slots
    STAGE_NUM_CORES,   // cores holding staged rows (all of the op's cores)
    CB_STAGE,          // the staging slots
    STAGE_NUM_BANKS,   // kv's DRAM banks (its pages are dealt round-robin over them)
    STAGE_EXACT,       // 1: the indices come from a sparse_sdpa_plan (kv_plan); copy its staged rows
    GATHER_SLABS,      // scaled KV: 32-row slabs per gather request (compute's DQ_SLAB_GROUP; divides the chunk)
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
    STAGE_SLOT_BYTES,
    STAGE_NUM_CORES,
    CB_STAGE,
    STAGE_NUM_BANKS,
    STAGE_EXACT,
    STAGE_TOPK,  // indices per query row (the writer samples a token's picks for the KV staging)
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

}  // namespace sparse_sdpa
