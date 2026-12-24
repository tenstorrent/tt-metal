// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// One program per chip, on every core of the worker grid:
//
//   phase 1   x @ w_qkv_a: each of the n1 = (q_lora + kv_lora + rope) / 32 output tiles is one [K, 32] weight column,
//             dealt round robin over the cores (1-2 per core at GLM-5.3's 82 on 72). x is read once per core as a
//             1x32-tiled row; each result is a 1x32 tile.
//   gather    every core multicasts each of its 1x32 results into slot t of every core's `row` buffer (64 B, no hub),
//             then increments every core's `arrived` semaphore by its count.
//   phase 2   once all n1 slots are in, from the row:
//             q:  T_q consecutive q tiles per core (2 at GLM-5.3 / TP4's 128). The reader lays q_a's tiles out as
//                 32x32 tiles whose row 0 is the data (the other rows are never read: every result's row 0 depends
//                 only on row 0 of its in0), so the whole epilogue is plain 32x32-tile LLKs:
//                   s   = rsqrt(sum(q_a^2) / q_lora + eps)    matmul(q_a, q_a^T) accumulated, then SFPU
//                   q   = s * (q_a @ w_q_b)                    bcast-scalar multiply
//                   q   = q * cos + (q @ trans_mat) * sin      on each head's trailing rope tiles
//             kv: one kv tile per core, from the end of the grid: the latent's tiles normalized (s_kv, gamma),
//                 the rope tiles rotated; each core writes its 64 B into row cache_pos of the cache.
//   Outputs are row 0 of each tile (2 x 32 B of its two upper faces), written as 64 B pieces of a ROW_MAJOR row
//   (q_heads_tiled: into row 0 of each head's q_nope / q_rope tile).
//
//   num_tokens T > 1 (a verify step, qkv_a_split + absorb): x and every row tile above are [T, 32] tiles (T * 64 B), so
//             phase 1 and the gathers move T rows for the cost of one; each phase-1 core reads its own K range of x
//             (no multicast). Phase 2 lays rows 0..T-1 of each 32x32 tile out (the rest zeroed) and normalizes per row:
//             the squares' row sums are diag(G) of G = sum_t x_t @ x_t^T, spread along each row as (G * I) @ ONES.
//             Outputs: token t's row of each tile to its own place (rows t * heads + h of the MQA query; kv / key cache
//             row cache_pos + t; row t of idx_w_out's shard; the replica's token-t block, one fabric run per token).
//
//   The fused DSA indexer (precomputed row only):
//             query: the chip's indexer heads are extra q tiles after q's: s_q * (q_a @ idx_wq_b), RoPE on each head's
//                    LEADING rope tiles, written into the q_idx row.
//             key:   the row's key tiles (after [q_a | c | k_rope]) on idx_head_t cores, each computing the LayerNorm
//                    statistics over all of them: mean = row 0 of sum_t k_t @ ONES / d; var by matmul(kc, kc^T);
//                    then its tile's (kc * rstd) * weight + bias, RoPE on the leading rope tiles, written into row
//                    cache_pos of the paged TILE key cache.
//             weights: every core copies the head-weight columns of its row into its own shard of idx_w_out.
//             gather (idx_q_replica): instead of the q_idx row, each core writes its query tiles' 64 B into core 0's
//                    replica at this chip's heads (ring index * idx_q_heads) and counts them into core 0's `iq`
//                    semaphore. Core 0 then sends the chip's heads (one contiguous run of the replica) to core 0 of
//                    every other chip on the line -- one fused write + atomic increment per direction over the fabric
//                    -- waits for the other chips' runs on its cross-chip semaphore, and multicasts the whole replica
//                    to the rest of its grid.

#include "qkv_decode_device_operation.hpp"

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>

#include "ttnn/global_semaphore.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/common/host/moe_utils.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <vector>

#include <tt_stl/assert.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/data_formats/tile.hpp>

namespace ttnn::operations::experimental::deepseek::mla::qkv_decode {

namespace {
using tt::tt_metal::CBDescriptor;
using tt::tt_metal::CBFormatDescriptor;
using tt::tt_metal::ComputeConfigDescriptor;
using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRange;
using tt::tt_metal::CoreRangeSet;
using tt::tt_metal::KernelDescriptor;
using tt::tt_metal::ReaderConfigDescriptor;
using tt::tt_metal::SemaphoreDescriptor;
using tt::tt_metal::TileDescriptor;
using tt::tt_metal::WriterConfigDescriptor;

constexpr uint32_t TILE = tt::constants::TILE_WIDTH;
constexpr const char* kKernelDir = "ttnn/cpp/ttnn/operations/experimental/deepseek/mla/qkv_decode/device/kernels/";

// Per-core role lists are fixed-size runtime-arg slots.
constexpr uint32_t kMaxP1 = 4;  // phase-1 columns per core
constexpr uint32_t kMaxQ = 4;   // q tiles per core
constexpr uint32_t kMaxKv = 3;  // kv tiles per core
constexpr uint32_t kMaxIk = 2;  // indexer key tiles per core
constexpr uint32_t kMaxA = 4;   // absorb (q_lat) tiles per core
constexpr uint32_t kMaxKs = 8;  // phase-1 K pieces per column

constexpr uint32_t kArrivedSem = 0;
constexpr uint32_t kIqSem = 1;      // idx_gather: on core 0, the chip's indexer query pieces written into its replica
constexpr uint32_t kRowSem = 2;     // qkv_a_split: on core 0, the chip's own row columns landed in its row
constexpr uint32_t kQnSem = 3;      // absorb: on the q_nope root, the q_nope rows written into its gather buffer
constexpr uint32_t kQnFlag = 4;     // absorb: on every core, set once the root has multicast every q_nope row
constexpr uint32_t kQnRoot = 1;     // absorb: the q_nope gather's root (core 0 runs the fabric gathers)
constexpr uint32_t kP1PartSem = 5;  // K-split phase 1: on a column's owner, its other K pieces landed
constexpr uint32_t kCsSem = 7;   // cos / sin / trans_mat landed in this core's CBs (kCsRoot reads and multicasts them)
constexpr uint32_t kSqSem = 8;   // s_q landed in this core's CB_SCALE_Q (the norm core computes and multicasts it)
constexpr uint32_t kCsRoot = 1;  // its writer is idle while phase 1 runs (core 0's opens the fabric / reads x)
constexpr uint32_t kKvNewSem = 9;    // mqa_rows: on the last core, this step's kv tiles landed in its CB_KV_NEW
constexpr uint32_t kKvNewFlag = 10;  // mqa_rows: they are in this core's CB_KV_NEW (the last core multicasts them)
constexpr uint32_t kXSem = 6;       // phase 1: x has landed in this core's CB_X (core 0 reads and multicasts it)

// idx_gather: this chip's place on the line and its fabric route.
struct Gather {
    ttnn::MeshCoordinate coord;
    uint32_t ring_size = 1;
    uint32_t ring_index = 0;
    uint32_t num_forward = 0;   // chips after this one on the line
    uint32_t num_backward = 0;  // chips before it
    bool wraps = false;         // the fabric is a ring along the axis
    std::optional<ttnn::MeshCoordinate> forward, backward;
    const tt::tt_metal::GlobalSemaphore* chips_sem = nullptr;      // core 0: the other chips' query heads arrived
    // core 0: chip r's row columns arrived (one flag per sender: core 0 forwards each chip's run as it lands, in a
    // fixed order per chip, so the q matmul can add q_a a chip at a time)
    std::vector<uint32_t> row_flags;
    uint32_t row_landing = 0;  // core 0: the other chips' row columns land here (persistent: a fast chip may send
                               // before this chip's program has started, when the row buffer is another op's L1)
};

// CB indices (see the kernels).
enum Cb : uint8_t {
    CB_X = 0,              // x row as 1x32 tiles (K / 32)
    CB_W1 = 1,             // phase-1 weight columns, kMaxP1 * Kt 32x32 tiles
    CB_P1_OUT = 2,         // phase-1 results, 1x32
    CB_ROW = 3,            // the gathered row: n1 1x32 tiles, written by every core's multicast
    CB_QA = 4,             // q_a as 32x32 tiles, row 0 the data
    CB_WQB = 5,            // this core's w_q_b columns, q_lora_t * T_q tiles (k-major)
    CB_SCALE_Q = 6,        // s_q in [0][0], fp32
    CB_MM = 7,             // q_a @ w_q_b, fp32
    CB_TMP = 8,            // a tile on its way into RoPE / gamma, fp32
    CB_ROT = 9,            // tmp @ trans_mat, fp32
    CB_A = 10,             // tmp * cos, fp32
    CB_PART = 11,          // K-split phase 1: a column's other K pieces (owner) / this core's piece, 1x32 fp32
    CB_CS = 12,            // cos tiles then sin tiles (rope_t each)
    CB_TRANS = 13,         // trans_mat
    CB_Q_OUT = 14,         // finished q tiles, bf16
    CB_KV = 15,            // the kv tiles (latent then rope) as 32x32 tiles, row 0 the data
    CB_GAMMA = 16,         // this core's kv_gamma tiles
    CB_SCALE_KV = 17,      // s_kv in [0][0], fp32
    CB_KV_OUT = 18,        // finished kv tiles, bf16
    CB_POS = 19,           // cache_pos read scratch (tile 0), a 32 B page-table chunk (tile 1)
    CB_IK = 20,            // the indexer key tiles as 32x32 tiles, row 0 the data
    CB_MQA_TABLE = CB_IK,  // mqa_rows (never with an indexer key): the kv cache's page table
    CB_KV_NEW = 21,        // mqa_rows (never with an indexer key): this step's kv tiles, [tokens, 32], then cache_pos
    CB_IKN = 21,           // k_norm weight tiles then bias tiles
    CB_ONES = 22,          // an all-ones tile
    CB_MQA_RM = 23,        // mqa_rows (never with an indexer key): the kv rows as they are read
    CB_MQA_TILES = 24,     // mqa_rows: tilized, the tensor itself
    CB_MQA_CHUNKS = 25,    // mqa_rows: how many chunks of them this core has
    CB_MEAN = 23,          // row 0 = the key's mean, fp32
    CB_KC = 24,            // the centered key tiles, fp32
    CB_SCALE_IK = 25,      // rstd in [0][0], fp32
    CB_IK_OUT = 26,        // finished key tiles, bf16
    CB_QN_ROW = 27,  // absorb: every head's q_nope as 1x32 tiles (heads * nope_t), gathered on the root, multicast
    CB_QN = 28,      // absorb: one head's q_nope as 32x32 tiles, row 0 the data
    CB_WUK = 29,     // absorb: this core's W_uk columns, nope_t per q_lat tile
    CB_A_OUT = 30,   // absorb: finished q_lat tiles, bf16
    CB_IDENT = 31,   // K-split phase 1: an identity tile (the owner adds the pieces as piece @ I)
};

CBDescriptor make_cb(
    Cb index, tt::DataFormat format, uint32_t num_tiles, const CoreRangeSet& cores, uint32_t tile_h = TILE) {
    const tt::tt_metal::Tile tile({tile_h, TILE});
    const uint32_t tile_bytes = tile.get_tile_size(format);
    CBDescriptor cb;
    cb.total_size = num_tiles * tile_bytes;
    cb.core_ranges = cores;
    cb.format_descriptors.push_back(CBFormatDescriptor{
        .buffer_index = static_cast<uint8_t>(index),
        .data_format = format,
        .page_size = tile_bytes,
        .tile = TileDescriptor(tile_h, TILE, false),
    });
    return cb;
}

}  // namespace

namespace {
tt::tt_metal::ProgramDescriptor build_descriptor(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& outputs, const Gather* gather) {
    auto* device = t.x.device();
    const uint32_t k_tiles = a.precomputed_qkv_a ? 1u : t.x.logical_shape()[-1] / TILE;  // CB_X unused then
    const uint32_t tokens = a.num_tokens;  // the row tiles' height (1: 1x32)
    const uint32_t q_lora_t = a.q_lora_rank / TILE;
    const uint32_t kv_lora_t = a.kv_lora_rank / TILE;
    const uint32_t rope_t = a.rope_dim / TILE;
    const uint32_t kv_t = kv_lora_t + rope_t;
    const uint32_t n1 = q_lora_t + kv_t;
    const uint32_t head_t = a.qk_head_dim / TILE;
    const uint32_t q_tiles = a.num_heads * head_t;  // q's; the indexer query's follow
    const uint32_t idx_head_t = a.idx_head_dim / TILE;
    const uint32_t iq_tiles = a.idx_q_heads * idx_head_t;
    const uint32_t total_q = q_tiles + iq_tiles;
    const uint32_t ik_t = a.idx_key ? idx_head_t : 0u;
    const uint32_t w_t = a.idx_key ? a.idx_w_heads / TILE : 0u;
    const uint32_t n_row = n1 + ik_t + w_t;  // the row's tiles the epilogue reads

    const auto grid = device->compute_with_storage_grid_size();
    std::vector<CoreCoord> cores;
    for (uint32_t y = 0; y < grid.y; ++y) {
        for (uint32_t x = 0; x < grid.x; ++x) {
            cores.emplace_back(x, y);
        }
    }
    const uint32_t n_cores = cores.size();
    const CoreRangeSet all_cores(CoreRange({0, 0}, {grid.x - 1, grid.y - 1}));
    // qkv_a_split: this chip's per_t columns of the row, which then has ring * per_t slots (chip r's at r * per_t)
    const bool local_w1 = !a.precomputed_qkv_a && t.w_qkv_a.has_value() && is_core_sharded_weight(*t.w_qkv_a);
    const bool local_wqb = is_core_sharded_weight(t.w_q_b);
    const bool local_wuk = a.absorb && is_core_sharded_weight(*t.w_uk);
    // core-sharded w_qkv_a: the chip's slice is ceil(row tiles / ring) columns (validated)
    const uint32_t per_t = !a.qkv_a_split ? 0u
                           : local_w1     ? tt::div_up(n_row, gather->ring_size)
                                          : t.w_qkv_a->logical_shape()[-1] / TILE;
    const uint32_t row_slots = a.qkv_a_split ? gather->ring_size * per_t : n_row;
    const uint32_t w1_cols = a.qkv_a_split ? per_t : n1;  // the phase-1 weight's width in tiles
    // Phase 1 is unpack bound (~150 ns per weight tile): with few columns (a chip's slice under qkv_a_split) each
    // column's K is split over ks cores and the pieces are summed on the column's owner.
    const uint32_t ks =
        !a.precomputed_qkv_a && 2 * w1_cols <= n_cores ? std::min({kMaxKs, n_cores / w1_cols, k_tiles}) : 1u;
    const uint32_t k_piece = tt::div_up(k_tiles, ks);
    const uint32_t p1_max = ks > 1 ? 1u : tt::div_up(w1_cols, n_cores);
    const uint32_t t_q = tt::div_up(total_q, n_cores);
    // the cores past the q tiles: the first computes q_a's norm for the q cores (below), the others take the kv tiles
    // when they fit there -- a core with both starts its kv tiles after its q tile
    const uint32_t q_cores = tt::div_up(total_q, t_q);
    const uint32_t kv_cores =
        q_cores + 1 < n_cores && tt::div_up(kv_t, n_cores - q_cores - 1) <= kMaxKv ? n_cores - q_cores - 1 : n_cores;
    const uint32_t kv_max = tt::div_up(kv_t, kv_cores);
    const uint32_t nope_t = head_t - rope_t;
    const uint32_t a_tiles = a.absorb ? a.num_heads * kv_lora_t : 0u;  // the q_lat tiles: head-major
    const uint32_t t_a = tt::div_up(a_tiles, n_cores);
    TT_FATAL(t_a <= kMaxA, "mla.qkv_decode: {} absorb tiles do not fit {} cores", a_tiles, n_cores);
    TT_FATAL(
        p1_max <= kMaxP1 && t_q <= kMaxQ && kv_max <= kMaxKv && tt::div_up(ik_t + kv_t, n_cores) <= kMaxIk,
        "mla.qkv_decode: {} columns, {} q tiles and {} kv tiles do not fit {} cores",
        n1,
        q_tiles,
        kv_t,
        n_cores);

    // A core-sharded weight: L1 WIDTH_SHARDED over the whole grid in core order, shard [rows_t, cols_t] tiles.
    const auto check_core_sharded = [&](const Tensor& w, uint32_t rows_t, uint32_t cols_t, const char* name) {
        const auto& spec = w.memory_config().shard_spec();
        const auto& shape = w.logical_shape();
        TT_FATAL(
            spec.has_value() && spec->grid == all_cores && spec->orientation == ShardOrientation::ROW_MAJOR &&
                spec->shape[0] == rows_t * TILE && spec->shape[1] == cols_t * TILE && shape[-2] == rows_t * TILE &&
                shape[-1] == n_cores * cols_t * TILE && shape.volume() == shape[-2] * shape[-1],
            "mla.qkv_decode: core-sharded {} must be [{}, {}] L1 WIDTH_SHARDED (row major) on the whole {}-core grid, "
            "shard [{}, {}]; got {} sharded as {}",
            name,
            rows_t * TILE,
            n_cores * cols_t * TILE,
            n_cores,
            rows_t * TILE,
            cols_t * TILE,
            shape,
            w.memory_config());
    };
    if (local_w1) {
        TT_FATAL(p1_max == 1, "mla.qkv_decode: core-sharded w_qkv_a needs one phase-1 column per core, got {}", p1_max);
        check_core_sharded(*t.w_qkv_a, ks > 1 ? k_piece : k_tiles, 1, "w_qkv_a");
    }
    if (local_wqb) {
        check_core_sharded(t.w_q_b, q_lora_t, t_q, "w_q_b");
    }
    if (local_wuk) {
        check_core_sharded(*t.w_uk, nope_t, t_a, "w_uk");
    }

    const tt::DataFormat w1_format = t.w_qkv_a.has_value()
                                         ? tt::tt_metal::datatype_to_dataformat_converter(t.w_qkv_a->dtype())
                                         : tt::DataFormat::Float16_b;
    const tt::DataFormat wqb_format = tt::tt_metal::datatype_to_dataformat_converter(t.w_q_b.dtype());
    // w_q_b in L1 reads fast, so CB_WQB holds a quarter of it and is refilled as compute drains it,
    // freeing L1 for resident weights; from DRAM it is prefetched whole to hide the latency
    const uint32_t wqb_chunks =
        (!local_wqb && t.w_q_b.buffer()->buffer_type() == tt::tt_metal::BufferType::L1 && q_lora_t % 4 == 0) ? 4u : 1u;
    constexpr tt::DataFormat bf16 = tt::DataFormat::Float16_b;
    constexpr tt::DataFormat fp32 = tt::DataFormat::Float32;

    // a core-sharded weight's CB is its shard
    const auto on_shard = [](CBDescriptor cb, const Tensor& w) {
        cb.buffer = w.buffer();
        return cb;
    };
    tt::tt_metal::ProgramDescriptor desc;
    desc.cbs = {
        make_cb(CB_X, bf16, k_tiles, all_cores, tokens),
        local_w1
            ? on_shard(make_cb(CB_W1, w1_format, ks > 1 ? k_piece : k_tiles, all_cores), *t.w_qkv_a)
            : make_cb(CB_W1, w1_format, a.precomputed_qkv_a ? 1u : (ks > 1 ? k_piece : p1_max * k_tiles), all_cores),
        make_cb(CB_P1_OUT, bf16, 2, all_cores, tokens),
        make_cb(CB_ROW, bf16, std::max(n_row, row_slots), all_cores, tokens),
        make_cb(CB_QA, bf16, q_lora_t, all_cores),
        local_wqb ? on_shard(make_cb(CB_WQB, wqb_format, q_lora_t * t_q, all_cores), t.w_q_b)
                  : make_cb(CB_WQB, wqb_format, q_lora_t * t_q / wqb_chunks, all_cores),
        make_cb(CB_SCALE_Q, fp32, 1, all_cores),
        make_cb(CB_MM, fp32, t_q + t_a, all_cores),  // late scale: the q_lat tiles behind the q ones
        make_cb(CB_TMP, fp32, 1, all_cores),
        make_cb(CB_ROT, fp32, 1, all_cores),
        make_cb(CB_A, fp32, 2, all_cores),
        make_cb(CB_CS, bf16, 2 * rope_t, all_cores),
        make_cb(CB_TRANS, bf16, 1, all_cores),
        make_cb(CB_Q_OUT, bf16, 2, all_cores),
        make_cb(CB_KV, bf16, kv_t, all_cores),
        make_cb(CB_GAMMA, bf16, kMaxKv, all_cores),
        make_cb(CB_SCALE_KV, fp32, 1, all_cores),
        make_cb(CB_KV_OUT, bf16, 2, all_cores),
        make_cb(CB_POS, tt::DataFormat::UInt32, 2, all_cores, 1),
    };
    if (a.idx_key || tokens > 1) {
        desc.cbs.push_back(make_cb(CB_ONES, bf16, 1, all_cores));  // tokens > 1: the per-row norms' row sums
    }
    if (a.idx_key) {
        desc.cbs.push_back(make_cb(CB_IK, bf16, ik_t, all_cores));
        desc.cbs.push_back(make_cb(CB_IKN, bf16, 2 * ik_t, all_cores));
        desc.cbs.push_back(make_cb(CB_MEAN, fp32, 1, all_cores));
        desc.cbs.push_back(make_cb(CB_KC, fp32, ik_t, all_cores));
        desc.cbs.push_back(make_cb(CB_SCALE_IK, fp32, 1, all_cores));
        desc.cbs.push_back(make_cb(CB_IK_OUT, bf16, 2, all_cores));
    }
    // the kv rows flash_mqa_decode attends next: its cores, in its S-block order (row major over the buffer's grid)
    std::vector<uint32_t> mqa_index(n_cores, n_cores);  // n_cores: not one of them
    uint32_t mqa_cores = 0, mqa_table_bytes = 0;
    if (t.mqa_rows.has_value()) {
        for (const auto& c : corerange_to_cores(t.mqa_rows->memory_config().shard_spec()->grid, std::nullopt, true)) {
            mqa_index.at(c.y * grid.x + c.x) = mqa_cores++;
        }
        mqa_table_bytes = t.mqa_page_table->logical_shape()[-1] * static_cast<uint32_t>(sizeof(uint32_t));
        auto cb = make_cb(CB_MQA_TABLE, tt::DataFormat::UInt32, 1, all_cores);
        cb.total_size = tt::round_up(mqa_table_bytes, 64u);
        cb.format_descriptors.front().page_size = cb.total_size;
        cb.format_descriptors.front().tile = std::nullopt;
        desc.cbs.push_back(cb);
        const auto& shard = *t.mqa_rows->memory_config().shard_spec();
        const uint32_t row_tiles = shard.shape[0] / TILE * (shard.shape[1] / TILE);
        desc.cbs.push_back(make_cb(CB_KV_NEW, bf16, kv_t + 1, all_cores, tokens));
        for (uint32_t id : {kKvNewSem, kKvNewFlag}) {
            desc.semaphores.push_back(SemaphoreDescriptor{
                .id = id, .core_type = tt::CoreType::WORKER, .core_ranges = all_cores, .initial_value = 0});
        }
        desc.cbs.push_back(make_cb(CB_MQA_RM, bf16, row_tiles, shard.grid));
        desc.cbs.push_back(on_shard(make_cb(CB_MQA_TILES, bf16, row_tiles, shard.grid), *t.mqa_rows));
        desc.cbs.push_back(make_cb(CB_MQA_CHUNKS, tt::DataFormat::UInt32, 1, all_cores, 1));
    }
    if (ks > 1 || tokens > 1) {
        desc.cbs.push_back(make_cb(CB_IDENT, bf16, 1, all_cores));  // tokens > 1: also the per-row norms' diag(G)
    }
    if (ks > 1) {
        desc.cbs.push_back(make_cb(CB_PART, fp32, ks - 1, all_cores, tokens));
        desc.semaphores.push_back(SemaphoreDescriptor{
            .id = kP1PartSem, .core_type = tt::CoreType::WORKER, .core_ranges = all_cores, .initial_value = 0});
    }
    if (a.absorb) {
        desc.cbs.push_back(make_cb(CB_QN_ROW, bf16, a.num_heads * nope_t, all_cores, tokens));
        desc.cbs.push_back(make_cb(CB_QN, bf16, nope_t, all_cores));
        auto cb_wuk =
            make_cb(CB_WUK, tt::tt_metal::datatype_to_dataformat_converter(t.w_uk->dtype()), nope_t * t_a, all_cores);
        desc.cbs.push_back(local_wuk ? on_shard(cb_wuk, *t.w_uk) : cb_wuk);
        desc.cbs.push_back(make_cb(CB_A_OUT, bf16, 2, all_cores));
        for (uint32_t id : {kQnSem, kQnFlag}) {
            desc.semaphores.push_back(SemaphoreDescriptor{
                .id = id, .core_type = tt::CoreType::WORKER, .core_ranges = all_cores, .initial_value = 0});
        }
    }
    desc.semaphores.push_back(SemaphoreDescriptor{
        .id = kArrivedSem, .core_type = tt::CoreType::WORKER, .core_ranges = all_cores, .initial_value = 0});
    desc.semaphores.push_back(SemaphoreDescriptor{
        .id = kXSem, .core_type = tt::CoreType::WORKER, .core_ranges = all_cores, .initial_value = 0});
    for (uint32_t id : {kCsSem, kSqSem}) {
        desc.semaphores.push_back(SemaphoreDescriptor{
            .id = id, .core_type = tt::CoreType::WORKER, .core_ranges = all_cores, .initial_value = 0});
    }
    if (a.idx_gather) {
        desc.semaphores.push_back(SemaphoreDescriptor{
            .id = kIqSem, .core_type = tt::CoreType::WORKER, .core_ranges = all_cores, .initial_value = 0});
    }
    if (a.qkv_a_split) {
        desc.semaphores.push_back(SemaphoreDescriptor{
            .id = kRowSem, .core_type = tt::CoreType::WORKER, .core_ranges = all_cores, .initial_value = 0});
    }

    // Tensor accessors: x, w_qkv_a, w_q_b, kv_gamma, cos, sin, trans_mat, kv_cache, cache_pos, q (or q_nope), q_a,
    // idx_wq_b, idx_k_norm, idx_key_cache, idx_page_table, idx_w_out, q_rope, q_idx (absent ones: x as a stand-in).
    auto* q_buf = outputs.at(0).buffer();
    auto* qa_buf = outputs.at(1).buffer();
    auto* x_buf = t.x.buffer();
    const auto opt = [&](const std::optional<Tensor>& o) { return o.has_value() ? o->buffer() : x_buf; };
    auto* q_rope_buf = a.q_heads_tiled && !a.absorb ? outputs.at(2).buffer() : x_buf;
    auto* q_idx_buf = a.idx_q_heads > 0 ? outputs.back().buffer() : x_buf;
    const std::vector<tt::tt_metal::Buffer*> buffers = {
        t.x.buffer(),
        opt(t.w_qkv_a),
        t.w_q_b.buffer(),
        t.kv_gamma.buffer(),
        t.cos.buffer(),
        t.sin.buffer(),
        t.trans_mat.buffer(),
        t.kv_cache.buffer(),
        t.cache_pos.buffer(),
        q_buf,
        qa_buf,
        opt(t.idx_wq_b),
        opt(t.idx_k_norm),
        opt(t.idx_key_cache),
        opt(t.idx_page_table),
        opt(t.idx_w_out),
        q_rope_buf,
        q_idx_buf,
        opt(t.w_uk),
        opt(t.mqa_picks),
        opt(t.mqa_page_table),
        opt(t.mqa_rows)};
    const std::vector<bool> slot_used = {
        true,
        !a.precomputed_qkv_a,
        true,
        true,
        true,
        true,
        true,
        true,
        true,
        true,
        true,
        t.idx_wq_b.has_value(),
        t.idx_k_norm.has_value(),
        t.idx_key_cache.has_value(),
        t.idx_page_table.has_value(),
        t.idx_w_out.has_value(),
        a.q_heads_tiled && !a.absorb,
        a.idx_q_heads > 0 && !a.idx_gather,
        a.absorb,
        t.mqa_picks.has_value(),
        t.mqa_page_table.has_value(),
        t.mqa_rows.has_value()};
    std::vector<uint32_t> accessor_args;
    for (const auto* b : buffers) {
        tt::tt_metal::TensorAccessorArgs(*b).append_to(accessor_args);
    }

    const float inv_q = 1.0F / static_cast<float>(a.q_lora_rank);
    const float inv_kv = 1.0F / static_cast<float>(a.kv_lora_rank);
    // qa_stream: the first core without q tiles (where there is one) computes q_a's norm while the q cores run the
    // matmul, and multicasts the scale; n_cores: every q core computes it after its matmul
    const bool qa_stream = a.qkv_a_split && wqb_chunks == 1;
    const uint32_t norm_core = qa_stream && q_cores < n_cores ? q_cores : n_cores;
    const KernelDescriptor::NamedCompileTimeArgs named = {
        {"norm_core", norm_core},
        {"sq_sem", kSqSem},
        {"cs_sem", kCsSem},
        {"cs_root", std::min(kCsRoot, n_cores - 1)},
        {"k_tiles", k_tiles},
        {"n1", n1},
        {"w1_cols", w1_cols},
        // qkv_a_split: `arrived` counts the chips' runs core 0 has forwarded (whole row: ring_size); the phase-2
        // weights start at the first; otherwise it counts the row's tiles
        {"row_wait", a.qkv_a_split ? gather->ring_size : n1},
        {"row_sem", kRowSem},
        {"wraps", gather != nullptr && gather->wraps ? 1u : 0u},
        {"kv_new_sem", kKvNewSem},
        {"kv_new_flag", kKvNewFlag},
        {"per_t", per_t},
        // qkv_a_split: a chip's run goes out in fabric packets of at most this many [T, 32] row tiles
        {"row_tiles_per_packet",
         a.qkv_a_split  // (the fabric may be off otherwise)
             ? std::clamp<uint32_t>(
                   static_cast<uint32_t>(tt::tt_fabric::get_tt_fabric_max_payload_size_bytes()) / (64 * a.num_tokens),
                   1u,
                   std::max<uint32_t>(per_t, 1u))
             : 1u},
        {"p2_gate", a.qkv_a_split ? 1u : per_t},
        // q_a reaches the q matmul a chip's run at a time (in the order core 0 forwards them)
        {"qa_stream", qa_stream ? 1u : 0u},
        {"q_lora_t", q_lora_t},
        {"kv_lora_t", kv_lora_t},
        {"rope_t", rope_t},
        {"kv_t", kv_t},
        {"head_t", head_t},
        {"t_q", t_q},
        {"wqb_chunks", wqb_chunks},
        // core-sharded weights: the CB is the shard, the reader only pushes it
        {"w1_local", local_w1 ? 1u : 0u},
        {"wqb_local", local_wqb ? 1u : 0u},
        {"wuk_local", local_wuk ? 1u : 0u},
        {"q_tiles", q_tiles},
        {"max_p1", kMaxP1},
        {"max_q", kMaxQ},
        {"max_kv", kMaxKv},
        {"n_cores", n_cores},
        {"arrived_sem", kArrivedSem},
        {"inv_q_bits", std::bit_cast<uint32_t>(inv_q)},
        {"inv_kv_bits", std::bit_cast<uint32_t>(inv_kv)},
        {"eps_bits", std::bit_cast<uint32_t>(a.epsilon)},
        {"pre_row", a.precomputed_qkv_a ? (t.x.layout() == tt::tt_metal::Layout::TILE ? 2u : 1u) : 0u},
        {"n_row", n_row},
        {"total_q", total_q},
        {"idx_head_t", idx_head_t},
        {"ik_t", ik_t},
        {"w_t", w_t},
        {"max_ik", kMaxIk},
        {"ik_block_t", a.idx_key ? t.idx_key_cache->logical_shape()[-2] / TILE : 1u},
        {"inv_ik_bits", std::bit_cast<uint32_t>(a.idx_key ? 1.0F / static_cast<float>(a.idx_head_dim) : 1.0F)},
        {"ik_eps_bits", std::bit_cast<uint32_t>(a.idx_k_eps)},
        {"q_tiled", a.q_heads_tiled ? 1u : 0u},
        {"nope_t", head_t - rope_t},
        {"iq_sem", kIqSem},
        {"iq_tiles", iq_tiles},
        {"idx_d_bytes", a.idx_head_dim * 2},  // one indexer head's row in the replica
        {"idx_chip_bytes", a.idx_q_heads * a.idx_head_dim * 2},
        {"idx_rep_bytes", gather != nullptr ? tokens * gather->ring_size * a.idx_q_heads * a.idx_head_dim * 2 : 0u},
        {"idx_ring_size", gather != nullptr ? gather->ring_size : 1u},
        {"absorb", a.absorb ? 1u : 0u},
        {"t_a", std::max(t_a, 1u)},
        {"a_cols", a.num_heads * kv_lora_t},  // w_uk's width in tiles
        {"qn_tiles", a.num_heads * nope_t},   // the q_nope rows the root gathers
        {"mqa_t", kv_lora_t + rope_t},        // the MQA query's tiles per row of tiles
        {"qn_sem", kQnSem},
        {"qn_flag", kQnFlag},
        {"qn_root", kQnRoot},
        {"ks", ks},
        {"p1_part_sem", kP1PartSem},
        {"x_sem", kXSem},
        // the row as 1x32 bf16 tiles, multicast by core 0 (tokens > 1: each phase-1 core reads its K range)
        {"x_bytes", a.precomputed_qkv_a || tokens > 1 ? 0u : k_tiles * 64},
        {"tokens", tokens},
        {"heads", a.num_heads},
        // the kv rows flash_mqa_decode attends next, fetched by its cores' readers
        {"mqa_cores", mqa_cores},  // 0: none
        {"mqa_s_blocks", std::max(a.mqa_s_blocks, 1u)},
        {"mqa_table_bytes", mqa_table_bytes},
        {"mqa_block_rows",
         mqa_cores > 0 ? t.kv_cache.logical_shape().volume() / t.kv_cache.logical_shape()[-1] /
                             t.mqa_page_table->logical_shape()[-1]
                       : 1u},
        {"mqa_picks_words", mqa_cores > 0 ? t.mqa_picks->logical_shape()[-1] : 0u},
    };

    KernelDescriptor reader{
        .kernel_source = std::string(kKernelDir) + "reader.cpp",
        .source_type = KernelDescriptor::SourceType::FILE_PATH,
        .core_ranges = all_cores,
        .compile_time_args = accessor_args,
        .named_compile_time_args = named,
        .config = ReaderConfigDescriptor{},
    };
    KernelDescriptor writer{
        .kernel_source = std::string(kKernelDir) + "writer.cpp",
        .source_type = KernelDescriptor::SourceType::FILE_PATH,
        .core_ranges = all_cores,
        .compile_time_args = accessor_args,
        .named_compile_time_args = named,
        .config = WriterConfigDescriptor{},
    };
    if (a.idx_gather) {
        writer.defines.emplace_back("IDX_GATHER", "1");
    }
    if (a.qkv_a_split) {
        writer.defines.emplace_back("ROW_GATHER", "1");
    }
    if (mqa_cores > 0) {
        writer.defines.emplace_back("MQA_ROWS", "1");
    }
    KernelDescriptor compute{
        .kernel_source = std::string(kKernelDir) + "compute.cpp",
        .source_type = KernelDescriptor::SourceType::FILE_PATH,
        .core_ranges = all_cores,
        .compile_time_args = accessor_args,
        .named_compile_time_args = named,
        .config =
            ComputeConfigDescriptor{
                .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
                .fp32_dest_acc_en = true,
                .dst_full_sync_en = false,
                .math_approx_mode = false,
            },
    };

    if (mqa_cores > 0) {
        compute.defines.emplace_back("MQA_ROWS", "1");
    }

    // Roles. Phase-1 column t -> core t % n_cores. q tiles: core i takes [i * t_q, (i + 1) * t_q). kv tile v -> core
    // n_cores - 1 - (v % kv_cores), from the end of the grid (the cores past the q tiles, where they hold them all).
    // Indexer key tile u -> core n_cores - 1 - ((kv_t + u) % n_cores), continuing the kv tiles' order.
    std::vector<std::vector<uint32_t>> p1(n_cores), kv(n_cores), ik(n_cores);
    for (uint32_t u = 0; u < ik_t; ++u) {
        ik[n_cores - 1 - ((kv_t + u) % n_cores)].push_back(u);
    }
    // precomputed: no phase 1, the reader loads x. Columns are the weight's (qkv_a_split: this chip's slice; the
    // writer adds the chip's first slot).
    // K split: column c's piece s on core c * ks + s, [s * k_piece, ...) of K; piece 0's core owns the column.
    std::vector<uint32_t> k_lo(n_cores, 0), k_hi(n_cores, k_tiles), piece(n_cores, 0), owner(n_cores);
    for (uint32_t i = 0; i < n_cores; ++i) {
        owner[i] = i;
    }
    for (uint32_t c = 0; c < w1_cols && !a.precomputed_qkv_a; ++c) {
        if (ks == 1) {
            p1[c % n_cores].push_back(c);
            continue;
        }
        for (uint32_t s = 0; s < ks; ++s) {
            const uint32_t core = c * ks + s;
            p1[core].push_back(c);
            k_lo[core] = std::min(s * k_piece, k_tiles);
            k_hi[core] = std::min((s + 1) * k_piece, k_tiles);
            piece[core] = s;
            owner[core] = c * ks;
        }
    }
    // The rope tiles (the row's last to land) on the last core and the latent ones, which wait for their norm, on the
    // others, where they fit
    const bool rope_apart =
        kv_cores < n_cores && kv_cores > 1 && rope_t <= kMaxKv && tt::div_up(kv_lora_t, kv_cores - 1) <= kMaxKv;
    for (uint32_t v = 0; v < kv_t; ++v) {
        const uint32_t from_end = !rope_apart ? v % kv_cores : (v < kv_lora_t ? 1 + v % (kv_cores - 1) : 0);
        kv[n_cores - 1 - from_end].push_back(v);
    }

    const CoreCoord mc_start = device->worker_core_from_logical_core({0, 0});
    const CoreCoord mc_end = device->worker_core_from_logical_core({grid.x - 1, grid.y - 1});
    std::vector<uint32_t> core_noc_xy;
    core_noc_xy.reserve(2 * n_cores);
    for (const auto& c : cores) {
        const auto phys = device->worker_core_from_logical_core(c);
        core_noc_xy.push_back(phys.x);
        core_noc_xy.push_back(phys.y);
    }

    // Pushed before their runtime args: the fabric helper adds the writer's connection args by kernel index.
    constexpr uint32_t kReader = 0, kWriter = 1, kCompute = 2;
    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    auto* mesh_device = t.x.device();

    for (uint32_t i = 0; i < n_cores; ++i) {
        const uint32_t q_first = std::min(i * t_q, total_q);
        const uint32_t num_q = std::min(total_q, q_first + t_q) - q_first;
        KernelDescriptor::RTArgList args;
        // Shared prefix: role lists.
        args.push_back(static_cast<uint32_t>(p1[i].size()));
        for (uint32_t s = 0; s < kMaxP1; ++s) {
            args.push_back(s < p1[i].size() ? p1[i][s] : 0u);
        }
        args.push_back(num_q);
        args.push_back(q_first);
        args.push_back(static_cast<uint32_t>(kv[i].size()));
        for (uint32_t s = 0; s < kMaxKv; ++s) {
            args.push_back(s < kv[i].size() ? kv[i][s] : 0u);
        }
        args.push_back(static_cast<uint32_t>(ik[i].size()));
        for (uint32_t s = 0; s < kMaxIk; ++s) {
            args.push_back(s < ik[i].size() ? ik[i][s] : 0u);
        }
        // absorb: q_lat tiles [a_first, a_first + num_a), core i taking [i * t_a, (i + 1) * t_a); this core's index
        const uint32_t a_first = std::min(i * t_a, a_tiles);
        args.push_back(std::min(a_tiles, a_first + t_a) - a_first);
        args.push_back(a_first);
        args.push_back(i);
        // phase 1: this core's K range, its piece of a K-split column (0: the owner / no split), the owner's NoC xy
        args.push_back(k_lo[i]);
        args.push_back(k_hi[i]);
        args.push_back(piece[i]);
        const auto owner_noc = device->worker_core_from_logical_core(cores[owner[i]]);
        args.push_back(static_cast<uint32_t>(owner_noc.x));
        args.push_back(static_cast<uint32_t>(owner_noc.y));
        args.push_back(gather != nullptr ? gather->ring_index : 0u);  // this chip's place on the line
        auto compute_args = args;
        compute_args.push_back(mqa_index[i]);  // this core among flash_mqa_decode's (n_cores: none)
        desc.kernels[kCompute].emplace_runtime_args(cores[i], compute_args);

        // Each buffer bound once (a cached program re-patches only buffers that sit in one slot): unused slots (the
        // stand-ins, w_qkv_a when the row is precomputed, which is then x itself) and repeats carry a plain value.
        auto data_args = args;
        std::vector<const tt::tt_metal::Buffer*> bound;
        for (size_t k = 0; k < buffers.size(); ++k) {
            auto* b = buffers[k];
            if (!slot_used[k] || std::find(bound.begin(), bound.end(), b) != bound.end()) {
                // repeat of a buffer bound in an earlier slot, or an unused slot
                const uint32_t addr = slot_used[k] ? static_cast<uint32_t>(b->address()) : 0u;
                data_args.push_back(addr);  // smuggled-rta-ok: bound once
            } else {
                bound.push_back(b);
                data_args.push_back(b);
            }
        }
        data_args.push_back(mqa_index[i]);  // this core among flash_mqa_decode's (n_cores: none)
        desc.kernels[kReader].emplace_runtime_args(cores[i], data_args);

        auto writer_args = data_args;
        writer_args.push_back(static_cast<uint32_t>(mc_start.x));
        writer_args.push_back(static_cast<uint32_t>(mc_start.y));
        writer_args.push_back(static_cast<uint32_t>(mc_end.x));
        writer_args.push_back(static_cast<uint32_t>(mc_end.y));
        for (uint32_t v : core_noc_xy) {
            writer_args.push_back(v);
        }
        if (gather != nullptr) {
            // the replica, this chip's first head in it, the cross-chip semaphores, this chip's first row slot, then
            // (core 0) the fabric route
            if (a.idx_gather) {
                writer_args.push_back(t.idx_q_replica->buffer());
            } else {
                writer_args.push_back(0u);
            }
            writer_args.push_back(gather->ring_index * a.idx_q_heads);
            const uint32_t chips_sem = gather->chips_sem->address();
            writer_args.push_back(a.idx_gather ? chips_sem : 0u);  // smuggled-rta-ok: global semaphore
            writer_args.push_back(gather->ring_index * per_t);
            writer_args.push_back(gather->row_landing);
            for (uint32_t r = 0; r < gather->ring_size; ++r) {
                // smuggled-rta-ok: global semaphores
                writer_args.push_back(a.qkv_a_split ? gather->row_flags.at(r) : 0u);
            }
            std::vector<uint32_t> route = {i == 0 ? 1u : 0u, gather->num_forward, gather->num_backward};
            std::vector<tt::tt_fabric::FabricNodeId> dst_nodes;
            if (i == 0) {
                for (const auto& n : {gather->forward, gather->backward}) {
                    if (n.has_value()) {
                        dst_nodes.push_back(mesh_device->get_fabric_node_id(*n));
                    }
                }
            }
            route.push_back(static_cast<uint32_t>(dst_nodes.size()));
            if (!dst_nodes.empty()) {
                tt::tt_metal::KernelHandle writer_id = kWriter;
                tt::tt_fabric::append_routing_plane_connection_manager_rt_args(
                    *mesh_device,
                    mesh_device->get_fabric_node_id(gather->coord),
                    dst_nodes,
                    {0},
                    desc,
                    writer_id,
                    cores[i],
                    route);
            }
            writer_args.append(route);
        }
        desc.kernels[kWriter].emplace_runtime_args(cores[i], writer_args);
    }
    return desc;
}
}  // namespace

tt::tt_metal::WorkloadDescriptor QkvDecodeDeviceOperation::WorkloadFactory::create_workload_descriptor(
    const operation_attributes_t& a,
    const tensor_args_t& t,
    tensor_return_value_t& outputs,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    tt::tt_metal::WorkloadDescriptor workload;
    if (!a.idx_gather && !a.qkv_a_split) {
        // every chip runs the same program
        for (const auto& range : tensor_coords.ranges()) {
            workload.programs.push_back({range, build_descriptor(a, t, outputs, nullptr)});
        }
        return workload;
    }
    auto* mesh_device = t.x.device();
    const auto grid = mesh_device->compute_with_storage_grid_size();
    // core 0's cross-chip semaphores (the query heads', the row's -- separate: a fast chip's query can arrive while
    // this one still waits for a slow chip's row): kept by the workload (the program cache), never reinitialized by
    // a launch, so an early chip's increment cannot be lost; core 0 resets each once it has seen every chip
    // Like width_sharded_all_reduce's scratch: what the workload keeps goes to L1_SMALL when it fits there, so a
    // program created mid-step (transients below the weights) leaves no long-lived L1 buffer under the next
    // program's circular buffers.
    const auto& allocator = mesh_device->allocator();
    const auto persistent_type = [&](uint64_t bytes_per_bank) {
        return allocator->get_bank_size(BufferType::L1_SMALL) > 0 &&
                       allocator->get_statistics(BufferType::L1_SMALL).largest_free_block_bytes >=
                           tt::align(bytes_per_bank, allocator->get_alignment(BufferType::L1_SMALL))
                   ? BufferType::L1_SMALL
                   : BufferType::L1;
    };
    const uint32_t ring_size = mesh_device->shape()[a.cluster_axis];
    // [0]: the query heads' count; then (qkv_a_split) one row flag per sending chip
    const uint32_t num_sems = 1 + (a.qkv_a_split ? ring_size : 0u);
    for (uint32_t s = 0; s < num_sems; ++s) {
        workload.semaphores.push_back(ttnn::global_semaphore::create_global_semaphore(
            mesh_device, CoreRangeSet(CoreRange({0, 0}, {grid.x - 1, grid.y - 1})), 0, persistent_type(4)));
    }
    std::vector<uint32_t> row_flags;
    for (uint32_t s = 1; s < num_sems; ++s) {
        row_flags.push_back(static_cast<uint32_t>(workload.semaphores[s].address()));
    }
    uint32_t row_landing = 0;
    if (a.qkv_a_split) {
        // the row landing area: an L1 shard on core 0 only, held by the workload (same address on every chip)
        // the chip's row columns: the weight's width, or (core-sharded) ceil(row tiles / ring), as build_descriptor
        uint32_t per_t = t.w_qkv_a->logical_shape()[-1] / TILE;
        if (is_core_sharded_weight(*t.w_qkv_a)) {
            const uint32_t idx_t = a.idx_key ? (a.idx_head_dim + a.idx_w_heads) / TILE : 0u;
            const uint32_t row_t = (a.q_lora_rank + a.kv_lora_rank + a.rope_dim) / TILE + idx_t;
            per_t = tt::div_up(row_t, ring_size);
        }
        const uint32_t bytes = ring_size * per_t * 64 * a.num_tokens;
        const tt::tt_metal::TensorSpec spec(
            ttnn::Shape({1, 1, 1, bytes / 2}),
            tt::tt_metal::TensorLayout(
                DataType::BFLOAT16,
                tt::tt_metal::PageConfig(Layout::ROW_MAJOR),
                MemoryConfig(
                    TensorMemoryLayout::HEIGHT_SHARDED,
                    persistent_type(bytes),
                    tt::tt_metal::ShardSpec(
                        CoreRangeSet(CoreRange({0, 0}, {0, 0})), {1, bytes / 2}, ShardOrientation::ROW_MAJOR))));
        auto owner = std::make_shared<Tensor>(create_device_tensor(spec, mesh_device));
        row_landing = static_cast<uint32_t>(owner->buffer()->address());
        workload.buffers.push_back({owner, owner->buffer()});
    }
    tt::tt_metal::distributed::Synchronize(*mesh_device, std::nullopt);
    // Ring where the fabric wraps along the axis (at most ring_size / 2 hops for a run instead of ring_size - 1)
    const auto topology = ::ttnn::ccl::convert_2d_to_1d_topology(
        ::ttnn::ccl::get_usable_topology(t.x, tt::tt_fabric::get_fabric_topology(*mesh_device), a.cluster_axis));
    for (const auto& coord : tensor_coords.coords()) {
        Gather g{
            .coord = coord,
            .ring_size = ring_size,
            .chips_sem = &workload.semaphores[0],
            .row_flags = row_flags,
            .row_landing = row_landing};
        g.wraps = topology == tt::tt_fabric::Topology::Ring;
        g.ring_index = ::ttnn::ccl::get_linearized_index_from_physical_coord(t.x, coord, a.cluster_axis);
        g.forward = ::ttnn::ccl::get_physical_neighbor_from_physical_coord(t.x, coord, 1, topology, a.cluster_axis);
        g.backward = ::ttnn::ccl::get_physical_neighbor_from_physical_coord(t.x, coord, -1, topology, a.cluster_axis);
        std::tie(g.num_forward, g.num_backward) =
            ::ttnn::ccl::get_forward_backward_line_mcast_distance(ring_size, g.ring_index, topology, true);
        workload.programs.push_back({ttnn::MeshCoordinateRange(coord), build_descriptor(a, t, outputs, &g)});
    }
    return workload;
}

}  // namespace ttnn::operations::experimental::deepseek::mla::qkv_decode
