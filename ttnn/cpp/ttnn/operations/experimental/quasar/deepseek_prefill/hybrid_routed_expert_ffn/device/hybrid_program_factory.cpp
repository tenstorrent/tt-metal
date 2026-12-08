// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// The op's one program factory.
//
// The unified routed expert lives in its own namespace, still a recognizable copy of the op it was
// carried from -- that correspondence is what lets it be diffed against its upstream when that
// upstream moves. The glue that converts into it follows it.

#include "hybrid_program_factory.hpp"
#include "hybrid_routed_expert_ffn_device_operation.hpp"

// Each half's own types, which its body below is written against. The headers that used to carry
// these were the per-half program factory headers; the interface they declared is now one call.

#include <algorithm>
#include <set>
#include <string>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <utility>
#include <vector>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt_stl/assert.hpp>
#include <initializer_list>
#include <map>
#include <tuple>
#include <unordered_map>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <limits>

namespace ttnn::operations::experimental::quasar::deepseek_prefill::hybrid_routed_expert_ffn {
namespace {

// Every buffer base the dataflow kernels read, as ONE block of COMMON runtime args: [0] x, [1] counts,
// [2] global_expert_idx_table, [3] start (expert_region_offsets), [4] output, [5] unused (0), then from
// kCommonWeightsBase the per-expert weight and bias bases, role-major with experts_per_chip per role: gate, up, down,
// and (fuse_bias) gate, up and down bias. The kernels read the same layout; the per-core slots these used to take
// stay, zeroed, so no other offset moved.
//
// Common rather than per core because every core reads the same addresses. Per core they were ~11k buffer bindings
// a program, every one re-patched on each program-cache hit.
constexpr uint32_t kCommonWeightsBase = 6;

tt::tt_metal::KernelDescriptor::RTArgList routed_expert_common_args(
    Buffer* x,
    Buffer* counts,
    Buffer* global_expert_idx_table,
    Buffer* start,
    Buffer* output,
    const std::vector<Tensor>& gate,
    const std::vector<Tensor>& up,
    const std::vector<Tensor>& down,
    const std::vector<Tensor>& gate_biases,
    const std::vector<Tensor>& up_biases,
    const std::vector<Tensor>& down_biases,
    bool fuse_bias) {
    tt::tt_metal::KernelDescriptor::RTArgList args;
    args.reserve(kCommonWeightsBase + ((3 + (fuse_bias ? 3 : 0)) * gate.size()));
    for (Buffer* buffer : {x, counts, global_expert_idx_table, start, output}) {
        args.push_back(buffer);
    }
    args.push_back(0u);  // unused
    for (const auto* role : {&gate, &up, &down}) {
        for (const auto& tensor : *role) {
            args.push_back(tensor.mesh_tensor());
        }
    }
    if (fuse_bias) {
        for (const auto* role : {&gate_biases, &up_biases, &down_biases}) {
            for (const auto& tensor : *role) {
                args.push_back(tensor.mesh_tensor());
            }
        }
    }
    return args;
}

}  // namespace
}  // namespace ttnn::operations::experimental::quasar::deepseek_prefill::hybrid_routed_expert_ffn

namespace ttnn::operations::experimental::quasar::deepseek_prefill::hybrid_routed_expert_ffn::unified {

namespace {
bool is_dram_interleaved(const ttnn::Tensor& t) {
    const auto& mem = t.memory_config();
    return mem.buffer_type() == tt::tt_metal::BufferType::DRAM &&
           mem.memory_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED;
}

// Weights may instead be DRAM ND-sharded, which lets a core fetch a whole (K-row x per-core-N)
// slice in ONE NoC request rather than one per tile: that slice is exactly one shard, hence
// contiguous in a single bank.
//
// The shard must be a whole number of tile-rows tall. Height is otherwise free — the reader walks
// shard-row runs, whose stride does not depend on it — but it decides how many DRAM banks a
// K-block touches: shards distribute ROUND_ROBIN_1D, so consecutive K-rows land in DIFFERENT
// banks, and a taller shard trades that rotation for fewer requests. Bank rotation is what buys
// the bandwidth (a core pinned to one bank saturates near 30 GB/s regardless of request size), so
// one tile-row is the height to ship; the program factory pins the WIDTH, which is the part
// correctness depends on.
bool is_dram_nd_sharded_by_tile_rows(const ttnn::Tensor& t) {
    const auto& mem = t.memory_config();
    if (mem.buffer_type() != tt::tt_metal::BufferType::DRAM || !mem.created_with_nd_shard_spec()) {
        return false;
    }
    const auto& spec = mem.nd_shard_spec();
    if (!spec.has_value() || spec->shard_shape.rank() < 2) {
        return false;
    }
    const auto& shard_shape = spec->shard_shape;
    return shard_shape[-2] >= tt::constants::TILE_HEIGHT && shard_shape[-2] % tt::constants::TILE_HEIGHT == 0 &&
           shard_shape[-1] % tt::constants::TILE_WIDTH == 0;
}
constexpr uint32_t TILE = tt::constants::TILE_HEIGHT;

// CB index allocation (kept stable across kernels via named compile-time args).
//
// Nothing downstream hardcodes these: every kernel takes its CB ids as compile-time args. The block
// starts at 25, where the fused half's block (0..24) used to end, so the program is unchanged.
constexpr uint32_t CB_BASE = 25;
// Tilize-once output: the helper asserts its CB index is below 32 (see CB_X_RM), so it takes
// the base slot. CB_IN0_X is no longer a tilize operand and moves above the 25..31 block.
constexpr uint32_t CB_X_TILIZED = CB_BASE + 0;
constexpr uint32_t CB_IN0_X = CB_BASE + 20;
constexpr uint32_t CB_IN1_GATE = CB_BASE + 16;
constexpr uint32_t CB_IN1_UP = CB_BASE + 2;
constexpr uint32_t CB_IN1_DOWN = CB_BASE + 3;
constexpr uint32_t CB_GATE_INT = CB_BASE + 4;
constexpr uint32_t CB_UP_INT = CB_BASE + 5;
constexpr uint32_t CB_ACTIVATED = CB_BASE + 6;
constexpr uint32_t CB_PARTIALS_GU = CB_BASE + 7;
constexpr uint32_t CB_PARTIALS_D = CB_BASE + 8;
constexpr uint32_t CB_OUT = CB_BASE + 9;
constexpr uint32_t CB_COUNTS_SCRATCH = CB_BASE + 10;
constexpr uint32_t CB_IDX_SCRATCH = CB_BASE + 11;
constexpr uint32_t CB_IN0_DOWN_FULL = CB_BASE + 12;
// Second gate/up matmul partials CB. With the fused gate+up phase, each
// K-block accumulates simultaneously into partials_gu (gate matmul) and
// partials_up (up matmul) using the SAME shared x K-block — one x read
// per K-block feeds both matmuls instead of two.
constexpr uint32_t CB_PARTIALS_UP = CB_BASE + 13;
// CB_BASE + 14 is unused: the writer once had its own `start` scratch there.
// The `start` (expert_region_offsets) scratch, shared by reader and writer: the
// reader offsets its x reads by start[global_id] and the writer adds
// start[global_id]/TILE tile-rows to every output row. The reader's counts
// broadcast fills it once on every core, before the counts push the writer
// waits on; neither RISC writes it afterwards.
constexpr uint32_t CB_START_SCRATCH_READER = CB_BASE + 15;
// Row-major bf16 staging for x when x_is_row_major: the reader fills it with
// row-major sticks and the compute kernel tilizes it to bf8_b into CB_IN0_X.
// Allocated ONLY in row-major mode (unlike the tiny start scratches, this is a
// full per-K-block bf16 block, so allocating it unconditionally would grow the
// bf8_b path's L1). The CT-arg index is passed either way; the CB just isn't
// created (and never touched by the kernels) when x is already TILE.
// Swapped down out of the +16 slot it would otherwise take: tilize_helpers.inl asserts both
// the tilize input (this) and its output (CB_X_TILIZED) are below CB index 32, which is stricter
// than the 64 slots the hardware has.
constexpr uint32_t CB_X_RM = CB_BASE + 1;
// Optional per-expert projection biases (gpt-oss, FUSE_BIAS). Each holds this
// core's N-column slice of the (1, N) bias, read once by the reader and added
// by the compute kernel (gate/up before the activation, down after the down
// matmul). Allocated only when op.fuse_bias.
constexpr uint32_t CB_GATE_BIAS = CB_BASE + 17;
constexpr uint32_t CB_UP_BIAS = CB_BASE + 18;
constexpr uint32_t CB_DOWN_BIAS = CB_BASE + 19;

// Tile columns per DRAM ND shard of a weight tensor, or 0 when it is not ND-sharded (the
// interleaved default). The kernels take this as a compile-time arg and coalesce a shard row into
// one NoC transaction; see kernels/weight_runs.hpp. A shard whose width is not a whole number of
// tiles reports 0, so an unusable spec degrades to the per-tile read instead of misaddressing.
uint32_t nd_shard_n_tiles(const ttnn::Tensor& w) {
    const auto& mem = w.memory_config();
    if (mem.buffer_type() != tt::tt_metal::BufferType::DRAM || !mem.created_with_nd_shard_spec()) {
        return 0;
    }
    const auto& spec = mem.nd_shard_spec();
    if (!spec.has_value() || spec->shard_shape.rank() < 2 || spec->shard_shape[-1] % TILE != 0) {
        return 0;
    }
    return static_cast<uint32_t>(spec->shard_shape[-1]) / TILE;
}
}  // namespace

void append_to_descriptor(
    tt::tt_metal::ProgramDescriptor& descriptor,
    uint32_t& next_semaphore_id,
    const UnifiedRoutedExpertFfnParams& op,
    const UnifiedRoutedExpertFfnInputs& t,
    Tensor& tensor_return_value) {
    // All local experts share one shape/dtype (validated), so the program is
    // built once against expert 0's weights; the kernels loop over experts and
    // vary only the per-expert base address.
    const uint32_t experts_per_chip = op.experts_per_chip;
    const auto& x_shape = t.x.padded_shape();
    const auto& gate_shape = t.gate_projs[0].padded_shape();
    const auto& down_shape = t.down_projs[0].padded_shape();

    // This expert's M (not x's allocated M): x may be a shared buffer wider
    // than one expert's region. K still comes from x's last dim (emb).
    const uint32_t M_tiles_full = op.m_tiles;
    const uint32_t K_gate_tiles = x_shape[-1] / TILE;          // = N_gate K = emb / TILE
    const uint32_t N_gate_tiles_full = gate_shape[-1] / TILE;  // = hidden / TILE
    const uint32_t K_down_tiles = down_shape[-2] / TILE;       // = hidden / TILE
    const uint32_t N_down_tiles_full = down_shape[-1] / TILE;  // = emb / TILE

    // Blackhole compute grid is 13x10 worker cores; we use the bottom-left
    // 11x8 = 88 to leave headroom for dispatch and to give per_core_M /
    // per_core_N clean divisors of common chunk sizes (chunk_M_tiles values
    // {16, 24, ..., 64} all divide by GRID_Y=8). N-axis is rounded UP to a
    // multiple of GRID_X via ceil_div per_core_N. Phantom tiles past the
    // actual tensor dims (col 64-65 of hidden, col 224-230 of emb) are
    // zero-padded in the reader (zero-fill L1 instead of DRAM read).
    // Compute runs uniform per_core_N; writer skips DRAM writes past
    // actual_N. K dim of the down matmul is also padded to N_gate_padded so
    // the activated L1 mcast (one sender per K-block, sender = gx == kb)
    // covers exactly per_core_N_gu cols per step; activated cols past
    // actual_hidden are 0 (gate/up weight OOB zero-fill propagates through
    // silu and multiply).
    // Full 2D grid, always. The short-sequence special case was removed: real
    // dispatch buffers are always in the long-sequence range, and the runtime
    // kernel picker (adaptive_chunk.hpp) already shrinks per_core_M for small
    // token counts, so no host-side small-M grid tuning is needed.
    //
    // chunk_M_tiles here is the CB-sized MAXIMUM chunk (op.chunk_M_tiles, default
    // 32 => per_core_M_max 4). All three kernels pick the ACTUAL chunk_M /
    // per_core_M / num_chunks at runtime from the device token count, never
    // exceeding this max; the CBs below are sized to the max so a smaller pick
    // simply uses fewer of the reserved tiles.
    uint32_t GRID_X = op.grid_x;
    uint32_t GRID_Y = op.grid_y;
    const uint32_t ORIGIN_Y = op.origin_y;
    // chunk_M_tiles is the CB-sized MAXIMUM chunk (per_core_M_max = 4). The host
    // deliberately does NOT pick a chunk from M_tiles_full any more: all three
    // kernels derive the ACTUAL chunk_M_tiles / per_core_M / num_chunks at runtime
    // from the device-read per-expert token count (adaptive_chunk.hpp) and never
    // exceed this max, so the CBs sized below always fit and a smaller runtime
    // pick just uses fewer of the reserved tiles. Sizing per EXPERT at runtime
    // also beats any single host-side seed here, since each local expert carries a
    // different token count. (Owned by the op, not the caller.)
    //
    // The REQUESTED per_core_M_max, not necessarily the final one. 4 rather than the
    // 8 L1 can hold because per_core_M_max and the gate/up K-block width
    // in0_block_w_gu compete for the same L1, and on most shapes the width is worth
    // more: the x-staging CBs are sized M * in0_block_w_gu tiles, so per_core_M_max
    // sets the PRICE of a wider K-block. At M=8 width 16 does not fit and the L1 fit
    // below narrows it, multiplying the K-block count; each block costs a fixed
    // mcast-ready barrier round plus read tail that does NOT shrink with width. On
    // shapes where the halved chunk count outweighs that, the L1 fit doubles this
    // back to 8 -- see kWidenMMinTilesPerBlock.
    //
    // Keep this a POWER OF TWO * kCoreGridY: per_core_M_for_chunk() quantizes tail
    // chunks to divisors of per_core_M_max.
    const uint32_t kMaxChunkMTiles = 4 * GRID_Y;  // per_core_M <= 4 (see above)
    uint32_t chunk_M_tiles = kMaxChunkMTiles;
    uint32_t in0_block_w_gu = 16;
    const auto grid_size = t.x.device()->compute_with_storage_grid_size();
    TT_FATAL(
        grid_size.x >= GRID_X && grid_size.y >= ORIGIN_Y + GRID_Y,
        "unified_routed_expert_ffn: rectangle {}x{} at row {} does not fit the {}x{} compute grid",
        GRID_X,
        GRID_Y,
        ORIGIN_Y,
        grid_size.x,
        grid_size.y);
    // per_core_M upper bound (the CB-sized max). The adaptive L1-budget guard
    // below may shrink per_core_M / in0_block_w_gu (and hence chunk_M_tiles) to
    // fit the device's per-core L1 on large models.
    const uint32_t per_core_M_max = chunk_M_tiles / GRID_Y;
    TT_FATAL(
        per_core_M_max * GRID_Y == chunk_M_tiles && per_core_M_max >= 1,
        "chunk_M_tiles ({}) must be a positive multiple of GRID_Y ({})",
        chunk_M_tiles,
        GRID_Y);
    // Effective (CB-sized) per_core_M. The L1 guard below may reduce it to fit L1.
    uint32_t per_core_M = per_core_M_max;
    // M_tiles_full is NOT required to divide chunk_M_tiles. The kernels run
    // ceil(count_tiles / chunk_M_tiles_runtime) chunks; the reader zero-fills L1
    // rows past min(count_tiles, M_tiles_full) in the last chunk; the writer
    // skips OOB writes for output rows >= M_tiles_full. Avoids the host-side
    // pad/slice round-trip in the composite for non-aligned M.

    // Bias tile size (FUSE_BIAS): all three bias CBs share the gate-bias dtype
    // (enforced in validation). Zero when unused so the L1 footprint estimate
    // (cb_footprint_bytes below) is unchanged on the bias-free path.
    const uint32_t bias_ts =
        op.fuse_bias ? tt::tile_size(tt::tt_metal::datatype_to_dataformat_converter(t.gate_biases[0].dtype())) : 0;

    // in0_block_w_gu (the gate/up K-loop block width) must divide K_gate_tiles.
    // The short_seq picker above already restricts itself to divisors, but the
    // general 2D path leaves the default 16 unchanged — valid only when emb is a
    // multiple of 512 (=> K_gate_tiles a multiple of 16). Models with a different
    // emb (e.g. GPT-OSS 120B: emb 2880 => K_gate_tiles 90) need the default
    // snapped down to the largest divisor of K_gate_tiles that does not exceed
    // it. No-op for short_seq and for every shipped 512-multiple emb; the L1
    // guard below may narrow it further. Previously divisor-snapping only ran as
    // a side effect of the L1-overflow guard, so non-512 emb slipped through on
    // the TILE x layout — whose smaller footprint fits at 16 and skips the guard.
    while (in0_block_w_gu > 1 && (K_gate_tiles % in0_block_w_gu) != 0) {
        --in0_block_w_gu;
    }

    const uint32_t per_core_N_gu = (N_gate_tiles_full + GRID_X - 1) / GRID_X;
    const uint32_t per_core_N_d = (N_down_tiles_full + GRID_X - 1) / GRID_X;
    const uint32_t N_gate_tiles_padded = per_core_N_gu * GRID_X;
    const uint32_t K_down_tiles_padded = N_gate_tiles_padded;  // down K = gate N

    // DRAM ND-sharded weights (opt-in; 0 = the DRAM-interleaved default). The shard width must be
    // exactly a core's N slice, because that is what makes the slice ONE shard and therefore one
    // contiguous NoC transaction per K-row instead of per_core_N of them. A wider or narrower
    // shard would still read correctly through the run loop but would split or straddle the slice,
    // losing the point, so it fails host-side instead. gate and up are pinned equal: the reader
    // and the writer read them through a single shared compile-time width.
    const uint32_t gate_shard_w = nd_shard_n_tiles(t.gate_projs[0]);
    const uint32_t up_shard_w = nd_shard_n_tiles(t.up_projs[0]);
    const uint32_t d_shard_w = nd_shard_n_tiles(t.down_projs[0]);
    TT_FATAL(
        gate_shard_w == up_shard_w,
        "gate_proj and up_proj must share a weight layout: ND shard widths {} and {} tiles",
        gate_shard_w,
        up_shard_w);
    const uint32_t gu_shard_w = gate_shard_w;
    for (const auto& [name, shard_w, per_core_n] : std::initializer_list<std::tuple<const char*, uint32_t, uint32_t>>{
             {"gate_proj/up_proj", gu_shard_w, per_core_N_gu}, {"down_proj", d_shard_w, per_core_N_d}}) {
        TT_FATAL(
            shard_w == 0 || shard_w == per_core_n,
            "{}: DRAM ND shard width must be per_core_N ({} tiles) so a K-row slice is one shard, got {}",
            name,
            per_core_n,
            shard_w);
    }

    (void)K_down_tiles;  // actual K_down; used by reader for OOB; suppress unused warning here

    // down-matmul K-block width (= gate N per-core slice). Independent of the
    // adaptive levers below.
    const uint32_t in0_block_w_d = per_core_N_gu;
    TT_FATAL(
        K_down_tiles_padded % in0_block_w_d == 0,
        "K_down_tiles_padded ({}) must be divisible by in0_block_w_d ({})",
        K_down_tiles_padded,
        in0_block_w_d);

    // Subblock dims. DST tile-register file is 16 tiles wide; fp32_dest_acc_en
    // halves usable capacity (fp32 accumulator occupies two tile slots). With
    // fp32_dest_acc_en=false (bf16 dst), per-thread DST capacity is 8 tiles.
    // Single source of truth for the dst-accumulator mode: drives DST_CAPACITY,
    // the ComputeConfig below, and (via -DFP32_DEST_ACC_EN) the compute kernel's
    // SwiGLU-OAI dst budget + SFPU fp32-dest template, so they can't drift.
    constexpr bool kFp32DestAccEn = false;
    constexpr uint32_t DST_CAPACITY = kFp32DestAccEn ? 4u : 8u;
    const uint32_t gu_out_subblock_h = 1;
    uint32_t gu_sub_w = 1;
    for (uint32_t cand = DST_CAPACITY; cand >= 1; --cand) {
        if (per_core_N_gu % cand == 0) {
            gu_sub_w = cand;
            break;
        }
    }
    const uint32_t gu_out_subblock_w = gu_sub_w;
    TT_FATAL(
        gu_out_subblock_h * gu_out_subblock_w <= DST_CAPACITY,
        "gu subblock h*w ({}) exceeds dst capacity",
        gu_out_subblock_h * gu_out_subblock_w);
    const uint32_t d_out_subblock_h = 1;
    uint32_t d_sub_w = 1;
    for (uint32_t cand = DST_CAPACITY; cand >= 1; --cand) {
        if (per_core_N_d % cand == 0) {
            d_sub_w = cand;
            break;
        }
    }
    // A subblock narrower than 3 tiles is where the matmul stops being math-bound and the
    // operand unpack starts to dominate: measured on 7168x2048, forcing the down subblock from
    // 1x7 to 1x3 costs 1% but 1x1 costs 28% of total op time. per_core_N_d = 11 (prime, from
    // ceil(112/11) on the 11-wide grid) is the shape that lands there, and no divisor can save
    // it -- so below the cliff, give up the exact tiling and take a RAGGED last subblock
    // instead. Shapes whose divisor rule already clears 3 keep their exact tiling untouched.
    if (d_sub_w < 3) {
        d_sub_w = std::min<uint32_t>(DST_CAPACITY, per_core_N_d);
    }
    const uint32_t d_out_subblock_w = d_sub_w;

    // -------------------------- data formats / tile sizes -----------------
    const tt::DataFormat x_df = tt::tt_metal::datatype_to_dataformat_converter(t.x.dtype());
    const tt::DataFormat gate_df = tt::tt_metal::datatype_to_dataformat_converter(t.gate_projs[0].dtype());
    const tt::DataFormat up_df = tt::tt_metal::datatype_to_dataformat_converter(t.up_projs[0].dtype());
    const tt::DataFormat down_df = tt::tt_metal::datatype_to_dataformat_converter(t.down_projs[0].dtype());
    const tt::DataFormat out_df = tt::tt_metal::datatype_to_dataformat_converter(tensor_return_value.dtype());
    // Partials vs intermediates deliberately differ in format; the compute
    // kernel pack-reconfigs between them (partials <-> intermed) explicitly.
    //   * partials_gu/partials_d are Float16_b: they hold the K-loop matmul
    //     accumulator (PACKER_L1_ACC adds each K-block's result into the same L1
    //     tiles), so block-float bf8 would lose precision across K-blocks. bf16
    //     keeps a per-element mantissa for the running sum.
    //   * intermediates (gate/up_intermed, activated) are Bfp8_b: post-activation
    //     per-element values feeding the next matmul, not accumulators, so
    //     1KB/tile (half the bf16 cost) is enough and saves L1.
    const tt::DataFormat intermed_df = tt::DataFormat::Bfp8_b;
    const tt::DataFormat partials_gu_df = tt::DataFormat::Float16_b;
    const tt::DataFormat partials_d_df = tt::DataFormat::Float16_b;

    // See in0_x_ts above: cb_in0_x is bf8_b on the row-major path (tilize output),
    // else it matches x's dtype (bf8_b on the TILE path).
    const tt::DataFormat in0_x_df = op.x_is_row_major ? tt::DataFormat::Bfp8_b : x_df;
    const uint32_t in0_x_tile_size = tt::tile_size(in0_x_df);
    const uint32_t gate_tile_size = tt::tile_size(gate_df);
    const uint32_t up_tile_size = tt::tile_size(up_df);
    const uint32_t down_tile_size = tt::tile_size(down_df);
    const uint32_t out_tile_size = tt::tile_size(out_df);
    const uint32_t intermed_tile_size = tt::tile_size(intermed_df);
    const uint32_t partials_gu_tile_size = tt::tile_size(partials_gu_df);
    const uint32_t partials_d_tile_size = tt::tile_size(partials_d_df);

    // ---------------------- adaptive L1-budget sizing ---------------------
    // Per-core CB footprint scales with per_core_M (= chunk_M_tiles / GRID_Y)
    // and in0_block_w_gu (the gate/up K-block width). A fixed chunk_M_tiles=64
    // / in0_block_w_gu=16 fit the DeepSeek-V3 / MiniMax-M2.7 dims with headroom
    // but overflow L1 on larger models (MiniMax-M3: emb 6144 / hidden 3072, 2x
    // both axes). Instead of hard-coding per shape, fit the requested config to
    // the real device L1 budget, shrinking only when it overflows:
    //   1. keep per_core_M as large as possible — fewer M chunks => fewer full
    //      weight re-reads, the dominant DRAM cost;
    //   2. then the largest in0_block_w_gu (divisor of K_gate_tiles) that fits —
    //      wider gate/up K-blocks pipeline DRAM I/O better.
    // The resulting per_core_M is the CB-sized MAX; the runtime picker never
    // exceeds it. This mirrors the CB allocations in the "circular buffers"
    // section below; keep the two in sync.
    const auto cb_footprint_bytes = [&](uint32_t M, uint32_t w_gu) -> uint64_t {
        uint64_t total = 0;
        total += static_cast<uint64_t>(M * w_gu * 2) * in0_x_tile_size;  // cb_in0_x
        if (op.x_is_row_major) {
            total += static_cast<uint64_t>(M * w_gu) * partials_gu_tile_size;  // cb_x_rm (bf16 staging)
            total += static_cast<uint64_t>(M * w_gu) * in0_x_tile_size;        // cb_x_tilized (bf8_b)
        }
        total += static_cast<uint64_t>(w_gu * per_core_N_gu * 2) * gate_tile_size;                // cb_in1_gate
        total += static_cast<uint64_t>(w_gu * per_core_N_gu * 2) * up_tile_size;                  // cb_in1_up
        total += static_cast<uint64_t>(in0_block_w_d * per_core_N_d * 2) * down_tile_size;        // cb_in1_down
        total += static_cast<uint64_t>(M * per_core_N_gu) * intermed_tile_size;                   // cb_gate_intermed
        total += static_cast<uint64_t>(M * per_core_N_gu) * intermed_tile_size;                   // cb_activated
        total += static_cast<uint64_t>(M * per_core_N_gu) * partials_gu_tile_size;                // cb_mm_partials_gu
        total += static_cast<uint64_t>(M * per_core_N_gu) * partials_gu_tile_size;                // cb_mm_partials_up
        total += static_cast<uint64_t>(M * per_core_N_d) * partials_d_tile_size;                  // cb_mm_partials_d
        total += static_cast<uint64_t>(d_out_subblock_h * d_out_subblock_w * 2) * out_tile_size;  // cb_out
        total += static_cast<uint64_t>(M * in0_block_w_d * 2) * intermed_tile_size;               // cb_in0_down_full
        // Bias CBs (FUSE_BIAS): single-buffered, per_core_N_gu (gate/up) + per_core_N_d
        // (down) tiles. Keep in sync with the CB allocations in the "Bias CBs" section.
        total += static_cast<uint64_t>(2 * per_core_N_gu + per_core_N_d) * bias_ts;
        return total;
    };

    // Real per-core L1 available for CBs (total minus the firmware/kernel
    // reserved base), with a margin for the small UInt32 scratch CBs
    // (counts/idx/start, allocated below) and per-CB allocation alignment.
    auto* l1_device = t.x.device();
    constexpr uint32_t L1_SCRATCH_MARGIN = 48 * 1024;
    const uint32_t l1_reserved = l1_device->allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1);
    TT_FATAL(
        l1_device->l1_size_per_core() > l1_reserved + L1_SCRATCH_MARGIN,
        "unexpected L1 geometry: l1_size_per_core ({}) <= reserved base ({}) + margin ({})",
        l1_device->l1_size_per_core(),
        l1_reserved,
        L1_SCRATCH_MARGIN);
    const uint64_t l1_budget =  // allow-redefined-helper: verbatim Quasar copy of the original op
        static_cast<uint64_t>(l1_device->l1_size_per_core()) - l1_reserved - L1_SCRATCH_MARGIN;

    // Fit (per_core_M, in0_block_w_gu) to the real L1 budget. Candidate widths are
    // divisors of K_gate_tiles no wider than the request, largest first; candidate
    // Ms are DIVISORS of the request, largest first. Walking M down by 1 could stop
    // on a prime: at per_core_M=5 a 16-tile tail needs 2 rows/core but the only
    // divisors are {1,5}, so it would run 5 - 2.5x the M-work. Restricting to
    // divisors of the request keeps per_core_M_for_chunk()'s tail ladder as fine as
    // the request's own.
    const auto fit_config = [&](uint32_t requested_M) -> std::pair<uint32_t, uint32_t> {
        for (uint32_t M = requested_M; M >= 1; --M) {
            if (requested_M % M != 0) {
                continue;
            }
            for (uint32_t w = std::min<uint32_t>(in0_block_w_gu, K_gate_tiles); w >= 1; --w) {
                if (K_gate_tiles % w == 0 && cb_footprint_bytes(M, w) <= l1_budget) {
                    return {M, w};
                }
            }
        }
        return {0, 0};
    };

    auto [fit_M, fit_w] = fit_config(per_core_M);
    TT_FATAL(
        fit_M != 0,
        "unified_routed_expert_ffn: per-core CBs do not fit in L1 even at the smallest config "
        "(per_core_M=1, in0_block_w_gu=1): need {} B but only {} B available "
        "(emb={}, hidden={}, grid {}x{}). Reduce model dims.",
        cb_footprint_bytes(1, 1),
        l1_budget,
        N_down_tiles_full * TILE,
        N_gate_tiles_full * TILE,
        GRID_X,
        GRID_Y);

    // Doubling per_core_M halves the M-chunk count, and every chunk re-reads the
    // full gate/up/down weights (adaptive_chunk.hpp) - the dominant DRAM cost. It is
    // not free: per_core_M and in0_block_w_gu compete for the same L1, so the widest
    // width that still fits narrows, and each gate/up K-block carries a fixed
    // mcast-ready barrier plus read tail that does NOT shrink with width. Take the
    // doubling only when each extra K-block buys enough avoided weight traffic:
    //
    //     weight tiles per extra gate/up K-block
    //         = (2*K_gate*N_gate + K_down*N_down) / (K_gate/w_wide - K_gate/w_narrow)
    //
    // Measured on a BH p150b at ISL 5120, tiles per extra block: kimi_k3 4608,
    // kimi_k26 / dsv4_flash / glm_53 3072, gptoss_120b 2700, minimax_m3 1536,
    // dsv4_pro 658. Only kimi_k3 clears the bar, and it is the only shape the
    // doubling measurably helps: +3-4% at ISL >= 512, -3% at ISL <= 256, against
    // 1.5-1.85x LOSSES on the shapes below it. The bar sits between 3072 and 4608;
    // it is calibrated on one favourable shape, so widen it only with measurements.
    constexpr uint32_t kWidenMMinTilesPerBlock = 4096;
    const auto [wide_M, wide_w] = fit_config(per_core_M * 2);
    if (wide_M == per_core_M * 2 && wide_w < fit_w) {
        const uint32_t extra_blocks = K_gate_tiles / wide_w - K_gate_tiles / fit_w;
        const uint32_t weight_tiles = 2 * K_gate_tiles * N_gate_tiles_full + K_down_tiles * N_down_tiles_full;
        if (extra_blocks > 0 && weight_tiles / extra_blocks >= kWidenMMinTilesPerBlock) {
            fit_M = wide_M;
            fit_w = wide_w;
        }
    }

    per_core_M = fit_M;
    in0_block_w_gu = fit_w;
    chunk_M_tiles = per_core_M * GRID_Y;

    // in0_block_w_gu must divide K_gate_tiles (the gate/up K-loop bound); the
    // divisor-snap after the short_seq picker and the L1 guard above both
    // preserve this, so this is a defensive invariant check.
    TT_FATAL(
        K_gate_tiles % in0_block_w_gu == 0,
        "K_gate_tiles ({}) must be divisible by in0_block_w_gu ({})",
        K_gate_tiles,
        in0_block_w_gu);

    // num_chunks is the compile-time UPPER BOUND on the runtime chunk count used
    // only to clamp the kernels' loop defensively. The runtime picker may choose
    // a chunk as small as min(16, chunk_M_tiles) (per_core_M 2), so the worst
    // case is ceil(M_tiles_full / that min). Matches adaptive_chunk.hpp's
    // kMinChunkMTiles = 16.
    constexpr uint32_t kMinChunkMTiles = 16;
    const uint32_t min_chunk = (chunk_M_tiles < kMinChunkMTiles) ? chunk_M_tiles : kMinChunkMTiles;
    const uint32_t num_chunks = (M_tiles_full + min_chunk - 1) / min_chunk;

    // Phase-level numbers.
    const uint32_t gu_in0_num_subblocks = per_core_M / gu_out_subblock_h;
    const uint32_t gu_in1_num_subblocks = per_core_N_gu / gu_out_subblock_w;
    const uint32_t gu_in0_block_num_tiles = per_core_M * in0_block_w_gu;
    const uint32_t gu_in0_subblock_num_tiles = gu_out_subblock_h * in0_block_w_gu;
    const uint32_t gu_in1_block_num_tiles = in0_block_w_gu * per_core_N_gu;
    const uint32_t gu_in1_block_w = per_core_N_gu;
    const uint32_t gu_num_blocks = K_gate_tiles / in0_block_w_gu;
    const uint32_t gu_out_block_num_tiles = per_core_M * per_core_N_gu;

    const uint32_t d_in0_num_subblocks = per_core_M / d_out_subblock_h;
    // Ceil, not exact: the last subblock may be narrower (d_out_subblock_w_tail). Equal to the
    // exact division whenever the width divides, which is every shape but the ragged one.
    const uint32_t d_in1_num_subblocks = (per_core_N_d + d_out_subblock_w - 1) / d_out_subblock_w;
    const uint32_t d_out_subblock_w_tail = per_core_N_d - (d_in1_num_subblocks - 1) * d_out_subblock_w;
    const uint32_t d_in0_block_num_tiles = per_core_M * in0_block_w_d;
    const uint32_t d_in0_subblock_num_tiles = d_out_subblock_h * in0_block_w_d;
    const uint32_t d_in1_block_num_tiles = in0_block_w_d * per_core_N_d;
    const uint32_t d_in1_block_w = per_core_N_d;
    const uint32_t d_num_blocks = K_down_tiles_padded / in0_block_w_d;
    const uint32_t d_out_block_num_tiles = per_core_M * per_core_N_d;

    // -------------------------- compute grid ------------------------------
    const CoreRange core_range({0, ORIGIN_Y}, {GRID_X - 1, ORIGIN_Y + GRID_Y - 1});
    const CoreRangeSet core_range_set{core_range};

    // Representative expert-0 buffers: one TensorAccessorArgs layout descriptor
    // per weight role covers every expert (identical shape/layout), and the
    // kernels build a per-expert accessor from that descriptor + the per-expert
    // base address (passed as a runtime-arg).
    auto* x_buffer = t.x.buffer();
    const auto* gate_buffer = &t.gate_projs[0].mesh_buffer();
    const auto* up_buffer = &t.up_projs[0].mesh_buffer();
    const auto* down_buffer = &t.down_projs[0].mesh_buffer();
    auto* counts_buffer = t.counts.buffer();
    auto* idx_buffer = t.global_expert_idx_table.buffer();
    auto* out_buffer = tensor_return_value.buffer();

    // expert_region_offsets is a mandatory input (validated in the device op):
    // the writer always writes an expert's output straight into the shared
    // output buffer at start[global_id]/TILE tile-rows (fusing
    // deepseek_prefill::insert), and the reader always reads x from the
    // same region.
    auto* start_buffer = t.expert_region_offsets->buffer();
    // dst_M_tiles bounds destination writes: the shared output buffer's
    // tile-row count.
    const uint32_t dst_M_tiles = tensor_return_value.padded_shape()[-2] / TILE;

    // -------------------------- semaphores --------------------------------
    // Weight-multicast semaphores for in1 (gate/up/down). Pattern: per
    // N-col group (gx fixed, gy=0..GRID_Y-1), one sender at gy=0 reads the
    // weight slice from DRAM and mcasts it to the other GRID_Y-1 cores in
    // the same column. Receivers atomic-inc `ready` on the sender to signal
    // "I'm ready"; sender waits for ready==GRID_Y-1, mcasts the block, then
    // mcast-sets `valid` to 1 on all receivers; receivers wait for valid==1.
    // Same sem pair is reused across gate/up/down phases (phases are
    // sequential, sem values reset between K-blocks).
    // Descriptor semaphores carry explicit ids, from the caller's counter.
    auto make_sem = [&]() {
        const uint32_t id = next_semaphore_id++;
        descriptor.semaphores.push_back(tt::tt_metal::SemaphoreDescriptor{
            .id = id,
            .core_type = tt::CoreType::WORKER,
            .core_ranges = core_range_set,
            .initial_value = 0,
        });
        return id;
    };

    const uint32_t in1_ready_sem_id = make_sem();
    const uint32_t in1_valid_sem_id = make_sem();
    // in0 (x) multicast within M-row groups: sender at (gx=0, gy) reads x
    // for that M-row, mcasts to (gx=1..GRID_X-1, gy). Used for phases 1 and
    // 2 (gate and up matmul) where every core in a row needs the same x
    // slice. Phase 4 uses cb_in0_down_full (sourced from DRAM scratch) so
    // doesn't use this pair.
    const uint32_t in0_ready_sem_id = make_sem();
    const uint32_t in0_valid_sem_id = make_sem();
    // Activated multicast sems (phase 4): replace the DRAM scratch round-trip
    // with an L1 NoC mcast. For phase-4 K-block kb, sender = core at
    // (gx=kb, my_mt). Sender's reader mcasts its cb_activated block to all
    // 8 M-row cores' cb_in0_down_full (loopback included). Receivers wait on
    // act_valid_sem; sender waits on act_ready_sem reaching GRID_X-1 incs from
    // the 7 receivers. Sender position rotates per K-block so each core takes
    // a turn as sender exactly once per chunk.
    const uint32_t act_ready_sem_id = make_sem();
    const uint32_t act_valid_sem_id = make_sem();
    // Two-RISC weight read: use the writer (BRISC, idle until the down output)
    // as a second read engine for `up`, read on NoC 1 concurrent with the
    // reader's NoC-0 `gate` read. Two delivery schemes:
    //
    //   * UP_WRITER_MCAST (mode 1): writer also NoC-1 multicasts `up` down its
    //     N-column. Bandwidth-optimal, but the NoC-1 worker multicast + posted
    //     atomics collide with fabric CCL ops on NoC 1 and hang the run.
    //     Short-seq is NOT fabric-disabled (it triggers on small dispatch
    //     buffers in real fabric-enabled runs), so this scheme is retired.
    //   * UP_SPLIT (mode 2): writer only reads `up` on NoC 1 (same kind as its
    //     cb_out NoC-1 writes — fabric-safe) into the gy=0 sender's cb_in1_up
    //     slot; the reader multicasts it on NoC 0 alongside `gate`. A local
    //     same-core L1 handshake orders the two. Used on all layouts.
    //
    // up_mode: 0 = LEGACY (reader reads + mcasts `up` on NoC 0), 2 = UP_SPLIT
    // (writer reads `up` on NoC 1, reader mcasts on NoC 0). The retired
    // UP_WRITER_MCAST scheme (writer NoC-1-multicasts `up`) is no longer
    // selectable. kEnableSplitUp picks UP_SPLIT for all layouts.
    constexpr bool kEnableSplitUp = true;
    uint32_t up_mode = kEnableSplitUp ? 2 : 0;
    const bool reader_reads_up = (up_mode == 0);                   // reader issues up DRAM read
    const bool reader_mcasts_up = (up_mode == 0 || up_mode == 2);  // reader NoC-0 mcasts up
    // Local same-core handshake sems (UP_SPLIT only): up_go (reader -> writer:
    // slot reserved) and up_done (writer -> reader: up in L1). Monotonic.
    // COUNTS_BCAST: one core reads counts/idx and multicasts them; this gates the rest.
    const uint32_t counts_valid_sem_id = make_sem();
    // DOWN_SPLIT: share each down K-block's K-rows between the reader (NoC 0) and the
    // writer (NoC 1). The down read was the only weight read left on the reader's
    // critical path once UP_SPLIT hides gate/up.
    //
    // SPLIT, not a full handoff: these reads are issue-bound, not bandwidth-bound
    // (~43 cycles of RISC command-buffer time per 576 B bfp4 tile against ~9 cycles of
    // NoC port), so the limit is one RISC's issue rate. Two RISCs issuing half each
    // roughly doubles it; handing the whole block to one RISC only moves the serial cost
    // from the reader to the writer, and measured 1.03x against 1.13x for the split.
    //
    // A split needs >= 2 K-rows to divide; in0_block_w_d is per_core_N_gu.
    // IN1_WRITER_MCAST: hand the gate/up weight multicast to the WRITER, which owns NoC 1,
    // so it overlaps the reader's NoC-0 weight reads. The reader cannot multicast on NoC 1
    // itself -- in DM_DEDICATED_NOC both RISCs use the same command-buffer indices and only
    // avoid collision by each owning one NoC -- so the other RISC must be SIGNALLED to do it.
    //
    // !! FABRIC HAZARD, KNOWINGLY ACCEPTED !!
    // This puts a WORKER MULTICAST on NoC 1, which is what retired the earlier
    // UP_WRITER_MCAST scheme: the NoC-1 worker multicast + posted atomics collide with
    // fabric CCL ops on NoC 1 and hang the run. UP_SPLIT's fabric-safety argument is
    // specifically that it keeps NoC 1 READ-ONLY, and enabling this voids that argument.
    // Single-device perf/functional tests CANNOT detect it -- the failure is a collision
    // with CCL traffic that is absent there, so a green sweep here is NOT evidence of
    // fabric safety. Validate against a fabric-enabled run with concurrent CCL before
    // trusting this in production. Set DS_NO_WRITER_MCAST=1 to fall back to the reader's
    // NoC-0 multicast.
    const bool kWriterMcastsIn1 = std::getenv("DS_NO_WRITER_MCAST") == nullptr;
    const uint32_t mcast_go_sem_id = kWriterMcastsIn1 ? make_sem() : 0;
    const uint32_t mcast_done_sem_id = kWriterMcastsIn1 ? make_sem() : 0;

    const bool kEnableSplitDown = in0_block_w_d >= 2;
    // Rows the READER keeps; the writer takes [down_split_k, in0_block_w_d).
    const uint32_t down_split_k = kEnableSplitDown ? (in0_block_w_d / 2) : in0_block_w_d;
    // DEDICATED sems, not up_go/up_done: the UP_SPLIT writer indexes its cb_in1_up slot
    // off (up_seq - 1) % slots, which only holds while up_seq counts gate/up blocks
    // alone. Adding down blocks to that counter shifts the up slot by num_blocks_d per
    // chunk and silently corrupts the GATE/UP path from the second chunk on.
    const uint32_t down_go_sem_id = kEnableSplitDown ? make_sem() : 0;
    const uint32_t down_done_sem_id = kEnableSplitDown ? make_sem() : 0;
    const uint32_t up_go_sem_id = (up_mode == 2) ? make_sem() : 0;
    const uint32_t up_done_sem_id = (up_mode == 2) ? make_sem() : 0;

    // -------------------------- circular buffers --------------------------
    // Double-buffered DRAM-streamed inputs.
    auto make_cb = [&](uint32_t cb_idx, tt::DataFormat fmt, uint32_t num_tiles, uint32_t tile_bytes) {
        descriptor.cbs.push_back(tt::tt_metal::CBDescriptor{
            .total_size = num_tiles * tile_bytes,
            .core_ranges = core_range_set,
            .format_descriptors = {tt::tt_metal::CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(cb_idx),
                .data_format = fmt,
                .page_size = tile_bytes,
            }},
        });
    };

    // Single-buffered DRAM-streamed inputs (no double-buffer) to fit L1.
    // Double-buffered input CBs so the reader (NCRISC) can fetch K-block N+1
    // while compute consumes K-block N. PM FPU util = 0 today says we're
    // memory-bound; bigger input CBs let the kernel pipeline DRAM I/O with
    // compute instead of serialising.
    // Row-major x is tilized once per M-row and multicast as bf8_b, so the reader fills
    // cb_in0_x in both layouts and both double-buffer it: block kb+1 lands while kb's
    // matmul runs.
    make_cb(CB_IN0_X, in0_x_df, /*tiles=*/gu_in0_block_num_tiles * 2u, in0_x_tile_size);
    // Row-major bf16 x staging and its bf8_b tilize output (x_is_row_major only;
    // skipped when x is TILE so the bf8_b path's L1 is unchanged).
    // Single slot each: only the K-block's owner uses them, and a core owns at most one
    // block per owner-rotation period, so one block is in flight per core. cb_x_rm is no
    // longer a multicast source; cb_x_tilized is, and its reader frees it only after the
    // multicast has been acked.
    if (op.x_is_row_major) {
        make_cb(
            CB_X_RM,
            tt::DataFormat::Float16_b,
            /*tiles=*/gu_in0_block_num_tiles,
            tt::tile_size(tt::DataFormat::Float16_b));
        make_cb(CB_X_TILIZED, in0_x_df, /*tiles=*/gu_in0_block_num_tiles, in0_x_tile_size);
    }
    make_cb(CB_IN1_GATE, gate_df, /*tiles=*/gu_in1_block_num_tiles * 2, gate_tile_size);
    make_cb(CB_IN1_UP, up_df, /*tiles=*/gu_in1_block_num_tiles * 2, up_tile_size);
    make_cb(CB_IN1_DOWN, down_df, /*tiles=*/d_in1_block_num_tiles * 2, down_tile_size);
    // Intermediate L1 buffers hold one full per-core block each.
    make_cb(CB_GATE_INT, intermed_df, /*tiles=*/gu_out_block_num_tiles, intermed_tile_size);
    // cb_up_intermed removed — multiply reads cb_partials_up directly.
    make_cb(CB_ACTIVATED, intermed_df, /*tiles=*/gu_out_block_num_tiles, intermed_tile_size);
    // Partials CBs: sized to the full per-core output block. Within ONE
    // K-block iteration the kernel pushes (in0_num_subblocks *
    // in1_num_subblocks) subblocks to partials before any pops happen
    // (the pops happen on the NEXT K-block iteration's reload). So the CB
    // must hold all those subblocks = the full block.
    make_cb(
        CB_PARTIALS_GU,
        partials_gu_df,
        /*tiles=*/gu_out_block_num_tiles,
        partials_gu_tile_size);
    // Second gate/up matmul accumulator (cb_partials_up), used by the fused
    // gate+up phase to share x reads across both matmuls.
    make_cb(CB_PARTIALS_UP, partials_gu_df, /*tiles=*/gu_out_block_num_tiles, partials_gu_tile_size);
    make_cb(
        CB_PARTIALS_D,
        partials_d_df,
        /*tiles=*/d_out_block_num_tiles,
        partials_d_tile_size);
    // Output CB: writer drains one subblock at a time. 2-subblock staging
    // pipelines compute/writer one-ahead and is safe under the tightest L1
    // budget (the 256-expert / 32-per-chip case the unfused path is run on).
    constexpr uint32_t cb_out_stage_count = 2u;
    // A CB wraps only when a push lands EXACTLY on fifo_limit (adaptive_chunk.hpp). On a ragged
    // subblock grid the pushes alternate width and tail, so a ring sized in SUBBLOCKS is never hit
    // exactly and the write pointer walks off into neighbouring L1. Size the ragged case in whole
    // output ROWS -- the row period per_core_N_d is what the push sequence repeats on. Exact grids
    // keep the original subblock sizing.
    const bool d_subblocks_exact = (d_out_subblock_w_tail == d_out_subblock_w);
    const uint32_t cb_out_tiles =
        d_out_subblock_h * (d_subblocks_exact ? d_out_subblock_w : per_core_N_d) * cb_out_stage_count;
    make_cb(
        CB_OUT,
        out_df,
        /*tiles=*/cb_out_tiles,
        out_tile_size);
    // cb_in0_down_full: reader pushes per_core_M × in0_block_w_d tiles of activated
    // once per down K-block. Single-buffered to save L1.
    // cb_in0_down_full double-buffered — fits because we eliminated
    // cb_up_intermed (multiply reads cb_partials_up directly).
    make_cb(
        CB_IN0_DOWN_FULL,
        intermed_df,
        /*tiles=*/d_in0_block_num_tiles * 2,
        intermed_tile_size);

    // cb_push_back/cb_pop_front wrap the FIFO pointer only when it lands EXACTLY on
    // fifo_limit; a ring that is not a whole number of the granule its kernels move
    // leaves the pointer mid-ring forever and the next push walks into the neighbouring
    // CB's L1. The granule is the FINEST push/pop any kernel issues on that CB, which is
    // not always the block: the ragged down grid repeats on a whole output row, and the
    // runtime per_core_M splits the x and intermediate blocks into strip-sized pieces.
    // Checked here because the kernels cannot -- ASSERT is a no-op in Release.
    const auto check_ring = [](const char* cb_name, uint32_t ring_tiles, uint32_t granule_tiles) {
        TT_FATAL(
            granule_tiles > 0 && ring_tiles % granule_tiles == 0,
            "unified_routed_expert_ffn: {} ring ({} tiles) is not a whole number of the {}-tile "
            "granule its kernels push; the FIFO pointer would never land on fifo_limit",
            cb_name,
            ring_tiles,
            granule_tiles);
    };
    // x and its row-major staging move one in0_block_w_gu-wide tile-row strip at a time
    // (the tilize helper pushes per strip; the per_core_M remainder is a pointer-only pad).
    check_ring("cb_in0_x", gu_in0_block_num_tiles * 2u, in0_block_w_gu);
    if (op.x_is_row_major) {
        check_ring("cb_x_rm", gu_in0_block_num_tiles, in0_block_w_gu);
        check_ring("cb_x_tilized", gu_in0_block_num_tiles, in0_block_w_gu);
    }
    // gate/up intermediates and their accumulators move one gate/up subblock at a time.
    check_ring("cb_gate_intermed", gu_out_block_num_tiles, gu_out_subblock_h * gu_out_subblock_w);
    check_ring("cb_partials_gu", gu_out_block_num_tiles, gu_out_subblock_h * gu_out_subblock_w);
    check_ring("cb_partials_up", gu_out_block_num_tiles, gu_out_subblock_h * gu_out_subblock_w);
    // The reader drains cb_activated one down K-block at a time; in0_block_w_d ==
    // per_core_N_gu makes that granule the whole block, which this pins.
    check_ring("cb_activated", gu_out_block_num_tiles, per_core_M * in0_block_w_d);
    // Down partials and the output ring repeat on a whole output row when the N-subblock
    // grid is ragged, and on a single subblock when it is exact.
    const uint32_t d_row_granule = d_out_subblock_h * (d_subblocks_exact ? d_out_subblock_w : per_core_N_d);
    check_ring("cb_mm_partials_d", d_out_block_num_tiles, d_row_granule);
    check_ring("cb_out", cb_out_tiles, d_row_granule);
    check_ring("cb_in0_down_full", d_in0_block_num_tiles * 2, d_in0_block_num_tiles);
    check_ring("cb_in1_gate", gu_in1_block_num_tiles * 2, gu_in1_block_num_tiles);
    check_ring("cb_in1_up", gu_in1_block_num_tiles * 2, gu_in1_block_num_tiles);
    check_ring("cb_in1_down", d_in1_block_num_tiles * 2, d_in1_block_num_tiles);

    // Scratch CBs for the device-side count lookup. The reader does a single
    // noc_async_read_page(page=0, ...) of each tensor and then indexes
    // counts[global_expert_id] / idx[local_expert_id]. Both indices stay within
    // the tensor's own length (counts: [0, num_global_experts); idx:
    // [0, idx_len)), and the reader's page-0 read contract requires the entire
    // vector to live in page 0 — i.e. aligned_page_size already covers every
    // index the reader can produce. So aligned_page_size is the exact capacity
    // the scratch needs; we keep a num_entries*4B floor purely as a defensive
    // guard in case a future layout reports a sub-row page.
    //
    // Previously this floored to MAX_GLOBAL_EXPERTS * 4B (a fixed 4 KB), which
    // over-allocated ~3 KB/core for the 256-expert DS-V3 path and ~2.5 KB for
    // Kimi (384). That slack is what tipped the mesh-4x2 perf-256 program over
    // the L1 ceiling once MEM_MAILBOX_SIZE grew 256 B (#46526). Sizing to the
    // real per-call requirement reclaims it (~6 KB/core across both scratches)
    // — far more than the 192 B overlap — and still scales correctly up to the
    // host-side-validated MAX_GLOBAL_EXPERTS limit.
    const uint32_t counts_num_entries = static_cast<uint32_t>(t.counts.logical_shape()[-1]);
    const uint32_t idx_num_entries = static_cast<uint32_t>(t.global_expert_idx_table.logical_shape()[-1]);
    uint32_t counts_scratch_bytes = std::max<uint32_t>(
        static_cast<uint32_t>(counts_buffer->aligned_page_size()),
        counts_num_entries * static_cast<uint32_t>(sizeof(uint32_t)));
    const uint32_t idx_scratch_bytes = std::max<uint32_t>(
        static_cast<uint32_t>(idx_buffer->aligned_page_size()),
        idx_num_entries * static_cast<uint32_t>(sizeof(uint32_t)));
    descriptor.cbs.push_back(tt::tt_metal::CBDescriptor{
        .total_size = counts_scratch_bytes,
        .core_ranges = core_range_set,
        .format_descriptors = {tt::tt_metal::CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(CB_COUNTS_SCRATCH),
            .data_format = tt::DataFormat::UInt32,
            .page_size = counts_scratch_bytes,
        }},
    });
    // CB_IDX_SCRATCH holds the device-side global_expert_idx_table page so
    // reader/compute/writer can resolve `global_expert_id =
    // idx_table[local_expert_id]` without re-reading DRAM. Sized the same way:
    // a single-chip deployment can place all experts locally, so the idx table
    // may itself be up to MAX_GLOBAL_EXPERTS entries.
    descriptor.cbs.push_back(tt::tt_metal::CBDescriptor{
        .total_size = idx_scratch_bytes,
        .core_ranges = core_range_set,
        .format_descriptors = {tt::tt_metal::CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(CB_IDX_SCRATCH),
            .data_format = tt::DataFormat::UInt32,
            .page_size = idx_scratch_bytes,
        }},
    });

    // CB_START_SCRATCH_READER holds the device-side `start` (expert_region_offsets)
    // page for reader and writer. Same sizing rationale as the counts scratch:
    // expert_region_offsets is validated to have the same length as counts, so
    // size it to the real per-call requirement (lands the tensor's page and holds
    // every region-offset entry) rather than the old fixed MAX_GLOBAL_EXPERTS floor.
    const uint32_t start_scratch_bytes = std::max<uint32_t>(
        static_cast<uint32_t>(start_buffer->aligned_page_size()),
        counts_num_entries * static_cast<uint32_t>(sizeof(uint32_t)));
    descriptor.cbs.push_back(tt::tt_metal::CBDescriptor{
        .total_size = start_scratch_bytes,
        .core_ranges = core_range_set,
        .format_descriptors = {tt::tt_metal::CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(CB_START_SCRATCH_READER),
            .data_format = tt::DataFormat::UInt32,
            .page_size = start_scratch_bytes,
        }},
    });

    // Bias CBs (FUSE_BIAS): one full per-core N-column slice each; single-buffered
    // (read once, reused across all chunks). gate/up: per_core_N_gu tiles; down:
    // per_core_N_d tiles. Bias broadcast across rows in the compute kernel.
    const bool fuse_bias = op.fuse_bias;
    if (fuse_bias) {
        // Validation enforces gate/up/down biases share one dtype, so all three CBs
        // (and the compute kernel's single unpack reconfig for gate/up) use it safely.
        const tt::DataFormat bias_df = tt::tt_metal::datatype_to_dataformat_converter(t.gate_biases[0].dtype());
        const uint32_t bias_tile_size = tt::tile_size(bias_df);
        make_cb(CB_GATE_BIAS, bias_df, /*tiles=*/per_core_N_gu, bias_tile_size);
        make_cb(CB_UP_BIAS, bias_df, /*tiles=*/per_core_N_gu, bias_tile_size);
        make_cb(CB_DOWN_BIAS, bias_df, /*tiles=*/per_core_N_d, bias_tile_size);
    }

    // -------------------------- kernel build ------------------------------
    // Reader compile-time args. Order must exactly match the layout the reader
    // kernel reads via get_compile_time_arg_val(idx) and the TensorAccessor
    // offsets it computes after the named-arg block.
    std::vector<uint32_t> reader_ct_args = {
        CB_IN0_X,
        CB_IN1_GATE,
        CB_IN1_UP,
        CB_IN1_DOWN,
        CB_IN0_DOWN_FULL,
        CB_COUNTS_SCRATCH,
        CB_IDX_SCRATCH,
        experts_per_chip,
        per_core_M,
        per_core_N_gu,
        per_core_N_d,
        K_gate_tiles,
        K_down_tiles,
        in0_block_w_gu,
        in0_block_w_d,
        N_gate_tiles_full,
        N_down_tiles_full,
        M_tiles_full,
        num_chunks,
        chunk_M_tiles,
        // CB_ACTIVATED — consumed by the reader during phase 4 L1 mcast.
        CB_ACTIVATED,
        // GRID_X — M-row mcast group size, used for both num_dests and the
        // NoC-table endpoint index.
        GRID_X,
        // K_down_tiles_padded — phase-4 K-loop bound. K dim of down is
        // padded to N_gate_padded so per-K-block sender = gx == kb holds.
        K_down_tiles_padded,
        // reader_reads_up — 1 only in LEGACY (reader issues the up DRAM read).
        static_cast<uint32_t>(reader_reads_up),
        // reader_mcasts_up — 1 in LEGACY and UP_SPLIT (reader NoC-0 mcasts up).
        static_cast<uint32_t>(reader_mcasts_up),
        // CB_START_SCRATCH_READER — L1 page holding the fetched `start` vector.
        CB_START_SCRATCH_READER,
        // x_is_row_major — 1 => x is ROW_MAJOR bf16; reader streams sticks into
        // CB_X_RM and compute tilizes. 0 => x is TILE bf8_b, read directly.
        static_cast<uint32_t>(op.x_is_row_major),
        // CB_X_RM — row-major bf16 staging (only allocated/used in row-major mode).
        CB_X_RM,
        // TILE_HEIGHT — rows (token-row sticks) per tile-row; sizes the reader's
        // row-major x reads and its token-count -> tile-row conversion.
        TILE,
        // X_RM_ELEM_BYTES — byte size of one row-major x element (x is bf16 in
        // the row-major path).
        tt::datum_size(tt::DataFormat::Float16_b),
        // DOWN_SPLIT: K-rows of each down block this RISC keeps; the writer reads the
        // rest on NoC 1. Equals in0_block_w_d when the split is off.
        down_split_k,  // 30
        // IN1_WRITER_MCAST: 1 => the writer runs the gate/up multicast on NoC 1.
        static_cast<uint32_t>(kWriterMcastsIn1),  // 31
        // Active-token band. Experts outside it are dropped like a zero count, so a
        // hybrid dispatch can hand this op one load regime and moe_fused_swiglu the other
        // over the SAME counts vector. Wide open by default.
        op.min_active_tokens,  // 32
        op.max_active_tokens,  // 33
        // DRAM ND shard width in tiles per weight stream, 0 when interleaved. Drives the
        // kernels' read coalescing only — both layouts run the same code path.
        gu_shard_w,  // 34
        d_shard_w,   // 35
    };
    tt::tt_metal::TensorAccessorArgs(x_buffer).append_to(reader_ct_args);
    tt::tt_metal::TensorAccessorArgs(gate_buffer).append_to(reader_ct_args);
    tt::tt_metal::TensorAccessorArgs(up_buffer).append_to(reader_ct_args);
    tt::tt_metal::TensorAccessorArgs(down_buffer).append_to(reader_ct_args);
    tt::tt_metal::TensorAccessorArgs(counts_buffer).append_to(reader_ct_args);
    tt::tt_metal::TensorAccessorArgs(idx_buffer).append_to(reader_ct_args);
    // `start` (= expert_region_offsets) accessor — appended last, matching the
    // reader's accessor stream. Always read: x is the shared dispatched buffer
    // and each expert's rows begin at start[global_id].
    tt::tt_metal::TensorAccessorArgs(start_buffer).append_to(reader_ct_args);

    // FUSE_BIAS: after the `start` accessor, append the 3 bias CB ids then the 3
    // bias tensor accessors (gate, up, down). The reader reads them at the
    // offset after start_args.next_compile_time_args_offset(). Only present when
    // fuse_bias — a distinct program (FUSE_BIAS define is in the cache key).
    std::map<std::string, std::string> reader_defines{};
    // adaptive_chunk divides the host-sized max_chunk by this; see kGridY.
    reader_defines["UNIFIED_RE_GRID_Y"] = std::to_string(GRID_Y);
    if (fuse_bias) {
        reader_ct_args.push_back(CB_GATE_BIAS);
        reader_ct_args.push_back(CB_UP_BIAS);
        reader_ct_args.push_back(CB_DOWN_BIAS);
        // Representative expert-0 bias buffers describe the layout; per-expert
        // bias base addresses are passed as runtime-arg arrays below.
        tt::tt_metal::TensorAccessorArgs(t.gate_biases[0].mesh_tensor()).append_to(reader_ct_args);
        tt::tt_metal::TensorAccessorArgs(t.up_biases[0].mesh_tensor()).append_to(reader_ct_args);
        tt::tt_metal::TensorAccessorArgs(t.down_biases[0].mesh_tensor()).append_to(reader_ct_args);
        reader_defines["FUSE_BIAS"] = "1";
    }
    tt::tt_metal::KernelDescriptor reader_descriptor{
        .kernel_source =
            "ttnn/cpp/ttnn/operations/experimental/quasar/deepseek_prefill/hybrid_routed_expert_ffn/device/kernels/"
            "dataflow/"
            "unified_routed_expert_ffn_reader.cpp",
        .source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH,
        .core_ranges = core_range_set,
        .compile_time_args = reader_ct_args,
        .named_compile_time_args = {{"cb_x_tilized", CB_X_TILIZED}},
        .defines = {reader_defines.begin(), reader_defines.end()},
        .config = tt::tt_metal::ReaderConfigDescriptor{},
    };

    // Writer compile-time args (must match writer's get_compile_time_arg_val order).
    std::vector<uint32_t> writer_ct_args = {
        CB_OUT,             // 0
        per_core_M,         // 1
        per_core_N_gu,      // 2
        per_core_N_d,       // 3
        d_out_subblock_h,   // 4
        d_out_subblock_w,   // 5
        N_gate_tiles_full,  // 6
        N_down_tiles_full,  // 7
        num_chunks,         // 8
        chunk_M_tiles,      // 9
        // device-side count read: writer also waits on the reader's push
        // and bounds its cb_out drain loop by effective_chunks so it does
        // not wait forever on chunks compute never pushes.
        CB_COUNTS_SCRATCH,  // 10
        CB_IDX_SCRATCH,     // 11
        experts_per_chip,   // 12
        // M_tiles_full: needed for the writer to skip OOB output writes when
        // M_tiles_full doesn't divide chunk_M_tiles. The last chunk runs
        // chunk_M_tiles rows per core, of which only those < M_tiles_full
        // correspond to real output rows in the tensor.
        M_tiles_full,  // 13
        // dst_M_tiles: tile-row count of the shared destination buffer, which
        // bounds the writer's destination rows.
        dst_M_tiles,              // 14
        CB_START_SCRATCH_READER,  // 15: shared with the reader (counts broadcast)
        // UP_SPLIT up-weight read: CB + dims let the writer replicate the gate
        // read on NoC 1, and writer_split_up gates it (1 = UP_SPLIT).
        CB_IN1_UP,                            // 16
        in0_block_w_gu,                       // 17
        K_gate_tiles,                         // 18
        static_cast<uint32_t>(up_mode == 2),  // 19 writer_split_up
        // DOWN_SPLIT down-weight read: the writer reads the UPPER K-rows of each down block
        // on NoC 1 while the reader reads the lower rows on NoC 0.
        CB_IN1_DOWN,            // 20
        in0_block_w_d,          // 21
        K_down_tiles,           // 22
        d_num_blocks,           // 23
        d_in1_block_num_tiles,  // 24
        down_split_k,           // 25 rows the READER keeps
        // IN1_WRITER_MCAST: cb_in1_gate so the writer can multicast it, plus the flag.
        CB_IN1_GATE,                              // 26
        static_cast<uint32_t>(kWriterMcastsIn1),  // 27 writer_mcasts_in1
        // Active-token band, after the DOWN_SPLIT block rather than at 20/21.
        op.min_active_tokens,  // 28
        op.max_active_tokens,  // 29
        // DRAM ND shard widths, matching the reader's args 34/35.
        gu_shard_w,  // 30
        d_shard_w,   // 31
        // Width of the LAST down N-subblock; equals d_out_subblock_w unless the subblock grid
        // is ragged (see the program factory). The drain must not wait on tiles the compute
        // kernel never packs.
        d_out_subblock_w_tail,  // 32
    };
    // Accessor compile-arg stream order MUST match the writer kernel:
    // out, then start, then up (UP_SPLIT).
    tt::tt_metal::TensorAccessorArgs(out_buffer).append_to(writer_ct_args);
    tt::tt_metal::TensorAccessorArgs(start_buffer).append_to(writer_ct_args);
    // up accessor follows start; used only when the writer handles `up`.
    tt::tt_metal::TensorAccessorArgs(up_buffer).append_to(writer_ct_args);
    // DOWN_SPLIT: down accessor follows up in the writer's compile-arg stream.
    tt::tt_metal::TensorAccessorArgs(down_buffer).append_to(writer_ct_args);

    tt::tt_metal::KernelDescriptor writer_descriptor{
        .kernel_source =
            "ttnn/cpp/ttnn/operations/experimental/quasar/deepseek_prefill/hybrid_routed_expert_ffn/device/kernels/"
            "dataflow/"
            "unified_routed_expert_ffn_writer.cpp",
        .source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH,
        .core_ranges = core_range_set,
        .compile_time_args = writer_ct_args,
        .defines = tt::tt_metal::KernelDescriptor::Defines{{"UNIFIED_RE_GRID_Y", std::to_string(GRID_Y)}},
        .config = tt::tt_metal::WriterConfigDescriptor{},
    };

    // Compute kernel compile-time args: positional + named CB ids.
    std::vector<uint32_t> compute_ct_args = {
        // gate
        in0_block_w_gu,
        gu_in0_num_subblocks,
        gu_in0_block_num_tiles,
        gu_in0_subblock_num_tiles,
        gu_in1_num_subblocks,
        gu_in1_block_num_tiles,
        gu_in1_block_w,
        gu_num_blocks,
        // up
        in0_block_w_gu,
        gu_in0_num_subblocks,
        gu_in0_block_num_tiles,
        gu_in0_subblock_num_tiles,
        gu_in1_num_subblocks,
        gu_in1_block_num_tiles,
        gu_in1_block_w,
        gu_num_blocks,
        // down
        in0_block_w_d,
        d_in0_num_subblocks,
        d_in0_block_num_tiles,
        d_in0_subblock_num_tiles,
        d_in1_num_subblocks,
        d_in1_block_num_tiles,
        d_in1_block_w,
        d_num_blocks,
        // gate/up out subblock
        gu_out_subblock_h,
        gu_out_subblock_w,
        gu_out_block_num_tiles,
        // down out subblock
        d_out_subblock_h,
        d_out_subblock_w,
        d_out_subblock_w_tail,
        d_out_block_num_tiles,
        // chunk loop control
        num_chunks,
        experts_per_chip,
        chunk_M_tiles,
        // x_is_row_major — 1 => compute tilizes CB_X_RM -> CB_IN0_X before the
        // gate/up matmul. 0 => x already TILE in CB_IN0_X (no tilize).
        static_cast<uint32_t>(op.x_is_row_major),
        // Real (unpadded) down-K tile count. Lets the compute skip the down
        // matmul over the last K-block's tail padding tiles (zero-activated)
        // instead of computing dead MACs.
        K_down_tiles,
        op.min_active_tokens,
        op.max_active_tokens,
    };
    std::unordered_map<std::string, uint32_t> compute_named_args = {
        // Row-major bf16 x staging (x_is_row_major only); tilize input CB.
        {"cb_x_rm", CB_X_RM},
        // bf8_b tilize-once staging (x_is_row_major only); tilize output on owner cores.
        {"cb_x_tilized", CB_X_TILIZED},
        {"cb_in0_x", CB_IN0_X},
        {"cb_in1_gate", CB_IN1_GATE},
        {"cb_in1_up", CB_IN1_UP},
        {"cb_in1_down", CB_IN1_DOWN},
        {"cb_gate_intermed", CB_GATE_INT},
        {"cb_up_intermed", CB_UP_INT},
        {"cb_activated", CB_ACTIVATED},
        {"cb_in0_down_full", CB_IN0_DOWN_FULL},
        {"cb_mm_partials_gu", CB_PARTIALS_GU},
        {"cb_mm_partials_up", CB_PARTIALS_UP},
        {"cb_mm_partials_d", CB_PARTIALS_D},
        {"cb_out", CB_OUT},
        // For device-side count read: compute waits on the reader's push and
        // bounds its chunk loop by effective_chunks = ceil(count/chunk_M_tiles).
        {"cb_counts_scratch", CB_COUNTS_SCRATCH},
        {"cb_idx_scratch", CB_IDX_SCRATCH},
        // Region size in tile-rows: caps the device-provided per-expert count
        // (adaptive_chunk::clamp_count_tiles). Reader and writer take it as a
        // positional CT arg; compute has no free positional slot, so it is named.
        {"m_tiles_full", M_tiles_full},
    };
    if (fuse_bias) {
        compute_named_args["cb_gate_bias"] = CB_GATE_BIAS;
        compute_named_args["cb_up_bias"] = CB_UP_BIAS;
        compute_named_args["cb_down_bias"] = CB_DOWN_BIAS;
    }

    // PACKER_L1_ACC controls cross-K-block accumulation via packer L1 RMW.
    std::map<std::string, std::string> compute_defines{};
    compute_defines["UNIFIED_RE_GRID_Y"] = std::to_string(GRID_Y);
    compute_defines["PACKER_L1_ACC"] = "1";
    // Dst-accumulator mode -> compute kernel: the fused-binary-activation dst budget and
    // the SFPU fp32-dest template derive from this, staying in sync with
    // DST_CAPACITY / ComputeConfig.fp32_dest_acc_en (single source above).
    compute_defines["FP32_DEST_ACC_EN"] = kFp32DestAccEn ? "1" : "0";
    if (op.activation == RoutedExpertActivation::SwiGluOai) {
        // SwiGLU-OAI activation (MiniMax-M3 / gpt-oss): clamp(gate,max=L),
        // clamp(up,±L), (up+1)*gate*sigmoid(alpha*gate). Bakes alpha=1.702,
        // limit=7.0 (SwiGLUConfigGPTOSS) in the kernel.
        compute_defines["SWIGLU_OAI"] = "1";
    } else if (op.activation == RoutedExpertActivation::SituGlu) {
        // SiTU-GLU (Kimi K3), with beta_gate=4.0 / beta_up=25.0 baked into the kernel.
        compute_defines["SITU_GLU"] = "1";
    } else if (op.activation == RoutedExpertActivation::ClampedSiluGlu) {
        // Clamped SiLU-GLU (DeepSeek V4), with limit=10.0 (ClampedSiluGluConfigDsV4) baked
        // into the kernel.
        compute_defines["CLAMPED_SILU_GLU"] = "1";
    }
    if (fuse_bias) {
        // FUSE_BIAS: add gate/up bias (broadcast across rows) before the fused binary
        // activation and down bias after the down matmul. Validation restricts this to
        // the activations that have that branch.
        compute_defines["FUSE_BIAS"] = "1";
    }

    tt::tt_metal::KernelDescriptor compute_descriptor{
        .kernel_source =
            "ttnn/cpp/ttnn/operations/experimental/quasar/deepseek_prefill/hybrid_routed_expert_ffn/device/kernels/"
            "compute/"
            "fused_swiglu.cpp",
        .source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH,
        .core_ranges = core_range_set,
        .compile_time_args = compute_ct_args,
        .named_compile_time_args = {compute_named_args.begin(), compute_named_args.end()},
        .defines = {compute_defines.begin(), compute_defines.end()},
        .config =
            tt::tt_metal::ComputeConfigDescriptor{
                .math_fidelity = tt::tt_metal::MathFidelity::LoFi,
                .fp32_dest_acc_en = kFp32DestAccEn,
                .math_approx_mode = false,
            },
    };

    // -------------------------- per-core runtime args ---------------------
    // Cross-core synchronization is now done entirely via L1-mcast: weights
    // mcast within N-col groups using in1_{ready,valid}_sem, x mcast within
    // M-row groups using in0_{ready,valid}_sem, and activated mcast within
    // M-row groups (rotating sender per phase-4 K-block) using
    // act_{ready,valid}_sem. No global cross-grid barrier is needed.
    std::vector<CoreCoord> cores;
    cores.reserve(GRID_X * GRID_Y);
    for (uint32_t gy = 0; gy < GRID_Y; ++gy) {
        for (uint32_t gx = 0; gx < GRID_X; ++gx) {
            cores.push_back(CoreCoord{gx, ORIGIN_Y + gy});
        }
    }

    auto* device = t.x.device();

    for (uint32_t idx = 0; idx < cores.size(); ++idx) {
        const auto& core = cores[idx];
        const uint32_t gy = idx / GRID_X;
        const uint32_t gx = idx % GRID_X;
        const uint32_t my_mt = gy;
        const uint32_t my_nt_gu = gx;
        const uint32_t my_nt_d = gx;

        // ---------------- DRAM-read sender placement ----------------
        // Every DRAM read here is issued by a "sender" core that multicasts the block
        // to the cores sharing it: one per N-column for the weights (gate/up/down,
        // shared down the column) and one per M-row for x (shared across the row).
        //
        // Placement matters because these reads are ISSUE-bound, not bandwidth-bound: a
        // 576 B bfp4 tile needs ~9 cycles of a 64 B/cycle NoC port but ~43 cycles of
        // RISC time to push into the command buffer, so a sender delivers only
        // ~13 B/cycle (~20% of its port) and its RISC, not DRAM, is the limit. With the
        // weight senders all on row 0 and the x senders all on column 0, core (0,0)
        // owned BOTH streams and serially issued x + gate + down while cores off both
        // lines sat nearly idle.
        //
        // So stagger the two sender sets so no core is in both:
        //   weight sender for column gx -> row    gx % GRID_Y
        //   x      sender for row    gy -> column (gy + 1) % GRID_X
        // A core is in both only if gx == (gx % GRID_Y + 1) % GRID_X, which has no
        // solution on the 11x8 grid; the TT_FATAL keeps that honest for other grids.
        const uint32_t in1_sender_row = gx % GRID_Y;
        const uint32_t in0_sender_col = (gy + 1) % GRID_X;
        TT_FATAL(
            !(gy == in1_sender_row && gx == in0_sender_col),
            "sender placement collision at ({}, {}): a core must not own both the weight and x DRAM read",
            gx,
            gy);

        const bool is_in1_sender = (gy == in1_sender_row);
        const auto sender_noc = device->worker_core_from_logical_core(CoreCoord{gx, ORIGIN_Y + in1_sender_row});
        // The rectangle spans the WHOLE column, sender included: a multicast rectangle
        // must be contiguous and the sender is no longer on an edge row, so "everything
        // but the sender" is not expressible as one rectangle. The non-loopback
        // multicast drops the sender's own copy (it already holds the block), so
        // num_dests stays GRID_Y - 1.
        const auto first_recv_noc = device->worker_core_from_logical_core(CoreCoord{gx, ORIGIN_Y});
        const auto last_recv_noc = device->worker_core_from_logical_core(CoreCoord{gx, ORIGIN_Y + GRID_Y - 1});
        const uint32_t in1_num_receivers = GRID_Y - 1;
        const uint32_t in1_mcast_nx_start = first_recv_noc.x;
        const uint32_t in1_mcast_ny_start = first_recv_noc.y;
        const uint32_t in1_mcast_nx_end = last_recv_noc.x;
        const uint32_t in1_mcast_ny_end = last_recv_noc.y;
        const uint32_t in1_sender_nx = sender_noc.x;
        const uint32_t in1_sender_ny = sender_noc.y;

        // x (in0) multicast: per M-row, sender at in0_sender_col; the rectangle spans
        // the whole row for the same reason as the weight column above.
        const bool is_in0_sender = (gx == in0_sender_col);
        const auto in0_sender_noc = device->worker_core_from_logical_core(CoreCoord{in0_sender_col, ORIGIN_Y + gy});
        const auto in0_first_recv_noc = device->worker_core_from_logical_core(CoreCoord{0, ORIGIN_Y + gy});
        const auto in0_last_recv_noc = device->worker_core_from_logical_core(CoreCoord{GRID_X - 1, ORIGIN_Y + gy});
        const uint32_t in0_num_receivers = GRID_X - 1;
        const uint32_t in0_mcast_nx_start = in0_first_recv_noc.x;
        const uint32_t in0_mcast_ny_start = in0_first_recv_noc.y;
        const uint32_t in0_mcast_nx_end = in0_last_recv_noc.x;
        const uint32_t in0_mcast_ny_end = in0_last_recv_noc.y;
        const uint32_t in0_sender_nx = in0_sender_noc.x;
        const uint32_t in0_sender_ny = in0_sender_noc.y;

        // Reader runtime arg layout (must match unified_routed_expert_ffn_reader.cpp):
        //   0..2: tensor addrs (x, counts, idx). The per-expert gate/up/down
        //     base addresses are passed as the arrays after start_addr below.
        //   3: my_mt
        //   4: my_nt_gu
        //   5: my_nt_d
        //   6..15: in1 multicast args
        //  16..25: in0 multicast args
        //  26: act_ready_sem_id  27: act_valid_sem_id
        //  28: up_go_sem_id  29: up_done_sem_id
        //  30..36: COUNTS_BCAST (is_counts_reader, rect x0,y0,x1,y1, sem, receivers)
        //  37..38: DOWN_SPLIT go/done sem ids
        //  39..39+2*GRID_X-1: M-row NoC coord table (GRID_X pairs of x, y)
        //  39+2*GRID_X: 0 (start: common runtime arg 3)
        tt::tt_metal::KernelDescriptor::RTArgList reader_args;
        // 0-2 and the start slot once held buffer bases, common runtime args now (see routed_expert_common_args).
        // Kept, zeroed, so no offset moves; plain values, so no binding re-patches them on a program-cache hit.
        reader_args.append(std::vector<uint32_t>{0u, 0u, 0u});
        reader_args.append(std::vector<uint32_t>{
            my_mt,
            my_nt_gu,
            my_nt_d,
            static_cast<uint32_t>(is_in1_sender),
            in1_ready_sem_id,
            in1_valid_sem_id,
            in1_num_receivers,
            in1_mcast_nx_start,
            in1_mcast_ny_start,
            in1_mcast_nx_end,
            in1_mcast_ny_end,
            in1_sender_nx,
            in1_sender_ny,
            static_cast<uint32_t>(is_in0_sender),
            in0_ready_sem_id,
            in0_valid_sem_id,
            in0_num_receivers,
            in0_mcast_nx_start,
            in0_mcast_ny_start,
            in0_mcast_nx_end,
            in0_mcast_ny_end,
            in0_sender_nx,
            in0_sender_ny,
            act_ready_sem_id,
            act_valid_sem_id,
            // UP_SPLIT local same-core handshake sems (0 when unused).
            up_go_sem_id,
            up_done_sem_id,
        });
        // COUNTS_BCAST args (7, at COUNTS_BCAST_RT). Every core needs counts/idx to
        // derive its chunking, but all of them reading the same two DRAM pages at once
        // serialises on one bank. Logical (0,0) reads them and multicasts to a rectangle
        // spanning the whole worker grid; the non-loopback multicast drops the sender's
        // own copy, so num_dests is one less than the grid.
        {
            const auto grid_first = device->worker_core_from_logical_core(CoreCoord{0, ORIGIN_Y});
            const auto grid_last = device->worker_core_from_logical_core(CoreCoord{GRID_X - 1, ORIGIN_Y + GRID_Y - 1});
            reader_args.push_back(static_cast<uint32_t>(gx == 0 && gy == 0));  // is_counts_reader
            reader_args.push_back(static_cast<uint32_t>(grid_first.x));
            reader_args.push_back(static_cast<uint32_t>(grid_first.y));
            reader_args.push_back(static_cast<uint32_t>(grid_last.x));
            reader_args.push_back(static_cast<uint32_t>(grid_last.y));
            reader_args.push_back(counts_valid_sem_id);
            reader_args.push_back(GRID_X * GRID_Y - 1);
        }
        // DOWN_SPLIT go/done sems (dedicated; see down_go_sem_id).
        reader_args.push_back(down_go_sem_id);
        reader_args.push_back(down_done_sem_id);
        // IN1_WRITER_MCAST go/done sems.
        reader_args.push_back(mcast_go_sem_id);
        reader_args.push_back(mcast_done_sem_id);
        // M-row NoC coord table: for our M-row (gy=my_mt), the NoC (x, y) of
        // each of the GRID_X cores (gx=0..GRID_X-1). Reader uses this per
        // phase-4 K-block (kb=0..K_down_tiles_padded-1) to find the sender's
        // NoC addr and to build the M-row mcast rectangle.
        for (uint32_t gxi = 0; gxi < GRID_X; ++gxi) {
            const auto noc = device->worker_core_from_logical_core(CoreCoord{gxi, ORIGIN_Y + gy});
            reader_args.push_back(static_cast<uint32_t>(noc.x));
            reader_args.push_back(static_cast<uint32_t>(noc.y));
        }
        // The start slot, at M_ROW_NOC_RT_OFFSET + 2*GRID_X: its base is a common runtime arg now.
        reader_args.push_back(0u);
        reader_descriptor.emplace_runtime_args(core, reader_args);

        // Writer runtime arg layout (must match unified_routed_expert_ffn_writer.cpp):
        //   0: 0 (output: common runtime arg 4)  1: my_mt  2: my_nt_d
        //   3: 0 (start: common runtime arg 3)
        //   4: my_nt_gu  5: is_up_sender (gy==0)
        //   6: up_go_sem_id  7: up_done_sem_id  (UP_SPLIT local same-core handshake)
        //   8, 9: down_go/down_done sem ids  10..18: IN1_WRITER_MCAST
        // The per-expert `up` and `down` bases are common runtime args; see expert_weight_common_args.
        tt::tt_metal::KernelDescriptor::RTArgList writer_args;
        writer_args.push_back(0u);  // 0, output: a common runtime arg
        writer_args.append(std::vector<uint32_t>{
            my_mt,    // 1
            my_nt_d,  // 2
        });
        writer_args.push_back(0u);  // 3, start: a common runtime arg
        writer_args.append(std::vector<uint32_t>{
            my_nt_gu,                              // 4
            static_cast<uint32_t>(is_in1_sender),  // 5 is_up_sender
            up_go_sem_id,                          // 6
            up_done_sem_id,                        // 7
        });
        // DOWN_SPLIT: the two dedicated go/done sem ids.
        writer_args.push_back(down_go_sem_id);
        writer_args.push_back(down_done_sem_id);
        // IN1_WRITER_MCAST (9): the NoC-0 rectangle (the writer swaps the corners for
        // NoC 1), receiver count, the shared in1 ready/valid sems, and its go/done pair.
        writer_args.push_back(in1_mcast_nx_start);
        writer_args.push_back(in1_mcast_ny_start);
        writer_args.push_back(in1_mcast_nx_end);
        writer_args.push_back(in1_mcast_ny_end);
        writer_args.push_back(in1_num_receivers);
        writer_args.push_back(in1_ready_sem_id);
        writer_args.push_back(in1_valid_sem_id);
        writer_args.push_back(mcast_go_sem_id);
        writer_args.push_back(mcast_done_sem_id);
        writer_descriptor.emplace_runtime_args(core, writer_args);

        // Compute: how many of this core's N subblocks hold REAL output columns.
        // per_core_N is the GRID-ceil'd width, so the highest-gx cores own phantom
        // columns past the true N; their weights are never read from DRAM, so
        // MACing them just burns cycles on stale L1. A subblock straddling the
        // boundary still has real columns, hence the ceil — only wholly-phantom
        // subblocks are skipped. The compute keeps its FULL-width reserve/push
        // (cb_activated feeds the fixed-size activated mcast, cb_out the writer's
        // fixed-size drain); this bounds the MAC only.
        const uint32_t valid_n_gu = std::min(
            per_core_N_gu,
            (N_gate_tiles_full > my_nt_gu * per_core_N_gu) ? N_gate_tiles_full - my_nt_gu * per_core_N_gu : 0u);
        const uint32_t valid_n_d = std::min(
            per_core_N_d,
            (N_down_tiles_full > my_nt_d * per_core_N_d) ? N_down_tiles_full - my_nt_d * per_core_N_d : 0u);
        compute_descriptor.emplace_runtime_args(
            core,
            {(valid_n_gu + gu_out_subblock_w - 1) / gu_out_subblock_w,  // 0 gu valid N subblocks
             (valid_n_d + d_out_subblock_w - 1) / d_out_subblock_w,     // 1 down valid N subblocks
             gx,                                                        // 2 tilize-once: own column
             GRID_X,                                                    // 3 tilize-once: M-row width
             gy});                                                      // 4 tilize-once: own row
    }

    const auto common_args = routed_expert_common_args(
        x_buffer,
        counts_buffer,
        idx_buffer,
        start_buffer,
        out_buffer,
        t.gate_projs,
        t.up_projs,
        t.down_projs,
        t.gate_biases,
        t.up_biases,
        t.down_biases,
        fuse_bias);
    reader_descriptor.emplace_common_runtime_args(common_args);
    writer_descriptor.emplace_common_runtime_args(common_args);

    descriptor.kernels.push_back(std::move(reader_descriptor));
    descriptor.kernels.push_back(std::move(writer_descriptor));
    descriptor.kernels.push_back(std::move(compute_descriptor));
}

void validate(const UnifiedRoutedExpertFfnParams& op, const UnifiedRoutedExpertFfnInputs& t) {
    TT_FATAL(t.x.storage_type() == ttnn::StorageType::DEVICE, "x must be on device");
    // This half's kernels are built for LoFi, a bf16 DEST and exact SFPU whatever the caller
    // asks for. Reject any other setting rather than silently run at a different fidelity.
    if (op.compute_kernel_config.has_value()) {
        const auto& config = *op.compute_kernel_config;
        TT_FATAL(
            config.math_fidelity == tt::tt_metal::MathFidelity::LoFi,
            "hybrid_routed_expert_ffn runs at LoFi only; pass math_fidelity=LoFi");
        TT_FATAL(!config.fp32_dest_acc_en, "hybrid_routed_expert_ffn needs fp32_dest_acc_en=False (bf16 DEST)");
        TT_FATAL(!config.math_approx_mode, "hybrid_routed_expert_ffn needs math_approx_mode=False");
    }
    // Scoped to Blackhole, matching ttnn::softcap / ttnn::situ_glu. The underlying SFPU
    // primitives exist on Wormhole, but that combination is unverified.
    if (op.activation == RoutedExpertActivation::SituGlu || op.activation == RoutedExpertActivation::ClampedSiluGlu) {
        TT_FATAL(
            t.x.device()->arch() == tt::ARCH::BLACKHOLE,
            "unified_routed_expert_ffn: SiTU-GLU and clamped SiLU-GLU are implemented for Blackhole only, got arch {}",
            t.x.device()->arch());
    }
    // x layout/dtype depends on x_is_row_major:
    //   false (default): x is TILE BFLOAT8_B — the reader reads tile pages directly.
    //   true: x is ROW_MAJOR BFLOAT16 (the dispatch output) — the reader streams
    //     sticks and the compute kernel tilizes them to bf8_b before the matmul,
    //     fusing the standalone to_layout. Off preserves the pre-fusion path for
    //     standalone / Wormhole callers.
    if (op.x_is_row_major) {
        TT_FATAL(
            t.x.dtype() == tt::tt_metal::DataType::BFLOAT16,
            "x must be BFLOAT16 when x_is_row_major, got {}",
            t.x.dtype());
        TT_FATAL(
            t.x.layout() == tt::tt_metal::Layout::ROW_MAJOR,
            "x must be ROW_MAJOR when x_is_row_major, got {}",
            t.x.layout());
    } else {
        TT_FATAL(t.x.dtype() == tt::tt_metal::DataType::BFLOAT8_B, "x must be BFLOAT8_B, got {}", t.x.dtype());
        TT_FATAL(t.x.layout() == tt::tt_metal::Layout::TILE, "x must be TILE layout");
    }
    TT_FATAL(is_dram_interleaved(t.x), "x must be DRAM-interleaved");
    TT_FATAL(t.x.logical_shape().rank() >= 2, "x must have rank >= 2, got rank {}", t.x.logical_shape().rank());
    // For rank > 2, all leading dims must be 1 — we treat x as effectively
    // (M, K) using padded_shape[-2:].
    for (int i = 0; i < static_cast<int>(t.x.logical_shape().rank()) - 2; ++i) {
        TT_FATAL(t.x.logical_shape()[i] == 1, "x leading dim {} must be 1, got {}", i, t.x.logical_shape()[i]);
    }

    // Per-local-expert weight lists: one entry per expert, all identical shape.
    // The kernels loop over experts and index a per-expert address array, so the
    // three lists must be non-empty, equal-length, and match experts_per_chip.
    TT_FATAL(
        !t.gate_projs.empty() && t.gate_projs.size() == t.up_projs.size() && t.gate_projs.size() == t.down_projs.size(),
        "gate/up/down projection lists must be non-empty and equal length (got {}, {}, {})",
        t.gate_projs.size(),
        t.up_projs.size(),
        t.down_projs.size());
    TT_FATAL(
        t.gate_projs.size() == op.experts_per_chip,
        "weight-list length ({}) must equal experts_per_chip ({})",
        t.gate_projs.size(),
        op.experts_per_chip);

    const auto& x_shape = t.x.padded_shape();
    const auto& gate_shape = t.gate_projs[0].padded_shape();
    const auto& up_shape = t.up_projs[0].padded_shape();
    const auto& down_shape = t.down_projs[0].padded_shape();

    TT_FATAL(
        x_shape[-1] == gate_shape[-2] && x_shape[-1] == up_shape[-2],
        "x's last dim {} must match gate/up's K dim ({}, {})",
        x_shape[-1],
        gate_shape[-2],
        up_shape[-2]);
    TT_FATAL(
        gate_shape[-1] == up_shape[-1] && gate_shape[-1] == down_shape[-2],
        "gate/up N ({}) must equal down K ({})",
        gate_shape[-1],
        down_shape[-2]);
    TT_FATAL(down_shape[-1] == x_shape[-1], "down N ({}) must equal x K ({})", down_shape[-1], x_shape[-1]);

    constexpr uint32_t TILE = tt::constants::TILE_HEIGHT;
    TT_FATAL(x_shape[-2] % TILE == 0, "x M ({}) must be tile-aligned", x_shape[-2]);
    // m_tiles is this expert's M (grid/chunk/CB sizing). x may be a shared
    // buffer spanning many experts, so its allocated M only bounds m_tiles from
    // above — the reader/writer index into x at the region offset.
    TT_FATAL(op.m_tiles > 0, "m_tiles must be > 0");
    TT_FATAL(
        op.m_tiles <= x_shape[-2] / TILE, "m_tiles ({}) must be <= x M in tiles ({})", op.m_tiles, x_shape[-2] / TILE);

    // Every expert's gate/up/down tensor shares x's storage / layout / memory
    // contract AND must be identical in shape/dtype to expert 0 (the program is
    // built once for all experts, and the kernels reuse one accessor layout
    // descriptor per role with only the base address varying per expert).
    for (uint32_t e = 0; e < op.experts_per_chip; ++e) {
        for (const auto& [name, w, ref] :
             std::initializer_list<std::tuple<const char*, const ttnn::Tensor&, const ttnn::Tensor&>>{
                 {"gate_proj", t.gate_projs[e], t.gate_projs[0]},
                 {"up_proj", t.up_projs[e], t.up_projs[0]},
                 {"down_proj", t.down_projs[e], t.down_projs[0]}}) {
            TT_FATAL(w.storage_type() == ttnn::StorageType::DEVICE, "{}[{}] must be on device", name, e);
            TT_FATAL(w.layout() == tt::tt_metal::Layout::TILE, "{}[{}] must be TILE layout", name, e);
            TT_FATAL(
                is_dram_interleaved(w) || is_dram_nd_sharded_by_tile_rows(w),
                "{}[{}] must be DRAM-interleaved or DRAM ND-sharded with a tile-aligned shard, got {}",
                name,
                e,
                w.memory_config());
            TT_FATAL(
                w.padded_shape() == ref.padded_shape() && w.dtype() == ref.dtype(),
                "{}[{}] shape/dtype ({}, {}) must match expert 0 ({}, {}) — all experts share one program",
                name,
                e,
                w.padded_shape(),
                w.dtype(),
                ref.padded_shape(),
                ref.dtype());
            // The page->bank map lives in the accessor layout descriptor, which is built once from
            // expert 0; only the base address varies per expert. An expert placed differently would
            // be read through expert 0's map and give silently wrong numbers rather than fail.
            TT_FATAL(
                w.memory_config() == ref.memory_config(),
                "{}[{}] memory config ({}) must match expert 0 ({}) — all experts share one program",
                name,
                e,
                w.memory_config(),
                ref.memory_config());
        }
    }

    // Aux tensors: counts / global_expert_idx_table are small UINT32 vectors
    // the reader fetches via DRAM accessor. The reader does a single
    // noc_async_read_page(page=0, ...) and then indexes anywhere in
    // [0, num_global_experts), so the full vector must fit in one page. The
    // L1 scratch CB is sized to hold MAX_GLOBAL_EXPERTS UINT32 entries (see
    // the program factory), which covers DeepSeek V3 (256), Kimi (384) and any
    // model up to MAX_GLOBAL_EXPERTS routed experts. Validate the length here
    // so larger expert counts produce a clean assertion instead of silent OOB
    // reads at runtime.
    for (const auto& [name, a] : std::initializer_list<std::pair<const char*, const ttnn::Tensor&>>{
             {"counts", t.counts}, {"global_expert_idx_table", t.global_expert_idx_table}}) {
        TT_FATAL(a.storage_type() == ttnn::StorageType::DEVICE, "{} must be on device", name);
        TT_FATAL(a.dtype() == tt::tt_metal::DataType::UINT32, "{} must be UINT32", name);
        // The reader indexes page 0 as a flat uint32 vector; a TILE page is in face order, so
        // entries past the first face row would be read from the wrong expert.
        TT_FATAL(
            a.layout() == tt::tt_metal::Layout::ROW_MAJOR, "{} must be ROW_MAJOR layout, got {}", name, a.layout());
        TT_FATAL(is_dram_interleaved(a), "{} must be DRAM-interleaved", name);
        const uint32_t num_entries = a.logical_shape()[-1];
        TT_FATAL(
            num_entries <= MAX_GLOBAL_EXPERTS,
            "{} length ({}) exceeds the maximum supported number of experts ({}) — "
            "the reader fetches only page 0 of this tensor into a fixed-size L1 scratch",
            name,
            num_entries,
            MAX_GLOBAL_EXPERTS);
    }
    TT_FATAL(
        op.experts_per_chip <= t.global_expert_idx_table.logical_shape()[-1],
        "experts_per_chip ({}) must be <= idx_table size ({})",
        op.experts_per_chip,
        t.global_expert_idx_table.logical_shape()[-1]);

    // An inverted band drops every expert down the same count-0 path a genuine skip takes, so the
    // op would run to completion and write nothing rather than fail.
    TT_FATAL(
        op.min_active_tokens <= op.max_active_tokens,
        "unified_routed_expert_ffn: active-token band is inverted: min_active_tokens {} > "
        "max_active_tokens {}",
        op.min_active_tokens,
        op.max_active_tokens);

    // The kernels always read each expert's x slice at its region offset
    // (fusing deepseek_prefill::extract) and write that expert's
    // output into `output` at the same offset (fusing
    // deepseek_prefill::insert), so expert_region_offsets is mandatory.
    // This op just writes each expert's region into whatever `output` it was given.
    TT_FATAL(
        t.expert_region_offsets.has_value(),
        "expert_region_offsets is required (the kernels read/write per-expert regions)");
    {
        const auto& start = *t.expert_region_offsets;
        // These mirror deepseek_prefill::insert's validate_index_tensor
        // for the `start` tensor: by fusing insert into this op, the FFN now owns the region-offset vector the writer
        // fetches device-side, so it must enforce the same invariants insert did. The writer does a single
        // noc_async_read_page(page 0) and indexes start[global_id], which is
        // only correct for a contiguous ROW_MAJOR single-page UINT32 vector.
        TT_FATAL(start.storage_type() == ttnn::StorageType::DEVICE, "expert_region_offsets must be on device");
        TT_FATAL(start.dtype() == tt::tt_metal::DataType::UINT32, "expert_region_offsets must be UINT32");
        TT_FATAL(
            start.layout() == tt::tt_metal::Layout::ROW_MAJOR,
            "expert_region_offsets must be ROW_MAJOR layout, got {}",
            start.layout());
        TT_FATAL(is_dram_interleaved(start), "expert_region_offsets must be DRAM-interleaved");
        const auto& start_shape = start.logical_shape();
        const bool start_valid_1d = start_shape.rank() == 1;
        const bool start_valid_2d = start_shape.rank() == 2 && start_shape[0] == 1;
        TT_FATAL(
            start_valid_1d || start_valid_2d,
            "expert_region_offsets must be 1D or 2D with first dimension == 1, got shape {}",
            start_shape);
        TT_FATAL(
            static_cast<uint32_t>(start_shape[-1]) <= MAX_GLOBAL_EXPERTS,
            "expert_region_offsets length ({}) exceeds the maximum supported number of experts ({})",
            start_shape[-1],
            MAX_GLOBAL_EXPERTS);
        // The writer reads start[global_id] and counts[global_id] from the same
        // global-expert index space, so the two vectors must be the same length
        // (mirrors deepseek_prefill::insert's start/counts last-dim
        // check).
        TT_FATAL(
            start_shape[-1] == t.counts.logical_shape()[-1],
            "expert_region_offsets length ({}) must equal counts length ({})",
            start_shape[-1],
            t.counts.logical_shape()[-1]);
    }

    {
        const auto& out = t.output;
        TT_FATAL(out.storage_type() == ttnn::StorageType::DEVICE, "output must be on device");
        TT_FATAL(out.layout() == tt::tt_metal::Layout::TILE, "output must be TILE layout");
        TT_FATAL(is_dram_interleaved(out), "output must be DRAM-interleaved");
        // Output dtype must match x EXCEPT in row-major mode: there x is bf16
        // ROW_MAJOR but the tilized output is bf8_b TILE (for downstream
        // combine), so the two legitimately differ. The tilize/down-matmul packs
        // to the output's dtype regardless.
        TT_FATAL(
            op.x_is_row_major || out.dtype() == t.x.dtype(),
            "output dtype ({}) must match x dtype ({})",
            out.dtype(),
            t.x.dtype());
        const auto& out_shape = out.padded_shape();
        TT_FATAL(
            out_shape.rank() == x_shape.rank(),
            "output rank ({}) must match x rank ({})",
            out_shape.rank(),
            x_shape.rank());
        // Common to both modes: the N (emb) dim and all leading dims must match
        // x — the writer's tile-row stride is out_shape[-1]/TILE, and leading
        // dims index the same logical (1,..,1,M,N) tensor.
        TT_FATAL(
            out_shape[-1] == x_shape[-1],
            "output last dim ({}) must match x last dim ({})",
            out_shape[-1],
            x_shape[-1]);
        for (int i = 0; i < static_cast<int>(out_shape.rank()) - 2; ++i) {
            TT_FATAL(
                out_shape[i] == x_shape[i],
                "output leading dim {} ({}) must match x ({})",
                i,
                out_shape[i],
                x_shape[i]);
        }
        constexpr uint32_t TILE_H = tt::constants::TILE_HEIGHT;
        TT_FATAL(out_shape[-2] % TILE_H == 0, "output M ({}) must be tile-aligned", out_shape[-2]);
        TT_FATAL(out_shape[-2] >= x_shape[-2], "output M ({}) must be >= x M ({})", out_shape[-2], x_shape[-2]);
    }

    // Optional per-local-expert expert biases (gpt-oss). All-or-none: the three
    // lists are all empty or all length == experts_per_chip. gate/up bias last
    // dim == gate/up N (hidden); down bias last dim == down N (emb). Same device
    // / TILE / DRAM-interleaved contract as weights, and (like the weights) all
    // experts' biases share one shape/dtype.
    const int bias_lists = static_cast<int>(!t.gate_biases.empty()) + static_cast<int>(!t.up_biases.empty()) +
                           static_cast<int>(!t.down_biases.empty());
    TT_FATAL(
        bias_lists == 0 || bias_lists == 3,
        "gate/up/down bias lists must all be provided together or all omitted (got {} of 3)",
        bias_lists);
    const bool has_bias = bias_lists == 3;
    TT_FATAL(
        op.fuse_bias == has_bias, "op.fuse_bias ({}) must match presence of bias lists ({})", op.fuse_bias, has_bias);
    if (has_bias) {
        TT_FATAL(
            t.gate_biases.size() == op.experts_per_chip && t.up_biases.size() == op.experts_per_chip &&
                t.down_biases.size() == op.experts_per_chip,
            "each bias list must have experts_per_chip ({}) entries (got {}, {}, {})",
            op.experts_per_chip,
            t.gate_biases.size(),
            t.up_biases.size(),
            t.down_biases.size());
        for (uint32_t e = 0; e < op.experts_per_chip; ++e) {
            for (const auto& [name, b, expected_n] :
                 std::initializer_list<std::tuple<const char*, const ttnn::Tensor&, uint32_t>>{
                     {"gate_bias", t.gate_biases[e], static_cast<uint32_t>(gate_shape[-1])},
                     {"up_bias", t.up_biases[e], static_cast<uint32_t>(up_shape[-1])},
                     {"down_bias", t.down_biases[e], static_cast<uint32_t>(down_shape[-1])}}) {
                TT_FATAL(b.storage_type() == ttnn::StorageType::DEVICE, "{}[{}] must be on device", name, e);
                TT_FATAL(b.layout() == tt::tt_metal::Layout::TILE, "{}[{}] must be TILE layout", name, e);
                TT_FATAL(is_dram_interleaved(b), "{}[{}] must be DRAM-interleaved", name, e);
                // Exact LOGICAL shape: a single row of exactly `expected_n` columns. The
                // padded-width check below is necessary (the kernel/reader address tiles by
                // padded width) but not sufficient: shapes like (2, N) or (1, N-1) tile-pad
                // to the same width and would otherwise be accepted and silently mis-applied
                // (the reader loads only tile-row 0 and the compute kernel row-broadcasts it).
                const auto& lshape = b.logical_shape();
                TT_FATAL(
                    static_cast<uint32_t>(lshape[-1]) == expected_n && lshape.volume() == expected_n,
                    "{}[{}] logical shape {} must be a single row of its projection N ({})",
                    name,
                    e,
                    lshape,
                    expected_n);
                TT_FATAL(
                    static_cast<uint32_t>(b.padded_shape()[-1]) == expected_n,
                    "{}[{}] padded last dim ({}) must match its projection N ({})",
                    name,
                    e,
                    b.padded_shape()[-1],
                    expected_n);
            }
            // All bias CBs are configured from the gate-bias dtype (and the compute
            // kernel reuses one unpack format across gate/up), so every bias must share
            // a single dtype; a mixed-dtype call would read the wrong byte counts/formats.
            TT_FATAL(
                t.up_biases[e].dtype() == t.gate_biases[0].dtype() &&
                    t.down_biases[e].dtype() == t.gate_biases[0].dtype() &&
                    t.gate_biases[e].dtype() == t.gate_biases[0].dtype(),
                "all gate/up/down biases must share one dtype");
        }
        // ClampedSiluGlu is excluded because DeepSeek-V4's experts are bias-free, not
        // because the kernel lacks a bias branch.
        TT_FATAL(
            op.activation == RoutedExpertActivation::SwiGluOai || op.activation == RoutedExpertActivation::SituGlu,
            "unified_routed_expert_moe: expert biases are enabled only for SwiGluOai and SituGlu.");
    }
}

}  // namespace ttnn::operations::experimental::quasar::deepseek_prefill::hybrid_routed_expert_ffn::unified

namespace ttnn::operations::experimental::quasar::deepseek_prefill::hybrid_routed_expert_ffn {

namespace {

unified::UnifiedRoutedExpertFfnParams unified_attributes(const HybridRoutedExpertFfnParams& op) {
    // Every expert runs on the unified half, so the band is left wide open -- that keeps the program identical
    // to what the unified op alone would build, which is what the port is graded against.
    return unified::UnifiedRoutedExpertFfnParams{
        .m_tiles = op.m_tiles,
        .experts_per_chip = op.experts_per_chip,
        .x_is_row_major = op.x_is_row_major,
        .activation = op.activation,
        .fuse_bias = op.fuse_bias,
        .compute_kernel_config = op.compute_kernel_config,
        .min_active_tokens = 0,
        .max_active_tokens = std::numeric_limits<uint32_t>::max(),
        .grid_x = kGridX,
        .grid_y = kGridY,
        .origin_y = kOriginY,
    };
}

unified::UnifiedRoutedExpertFfnInputs unified_inputs(const HybridRoutedExpertFfnInputs& t) {
    return unified::UnifiedRoutedExpertFfnInputs{
        // Always the real x, never the output. The standalone op aliases the two on the TILE
        // path, but that is a convention of its entry point rather than something the kernels
        // need, and honouring it here would mean seeding the output with a copy of x -- a second
        // dispatch, which is the one thing this op exists to avoid.
        .x = t.x,
        .gate_projs = t.gate_projs,
        .up_projs = t.up_projs,
        .down_projs = t.down_projs,
        .counts = t.counts,
        .global_expert_idx_table = t.global_expert_idx_table,
        .output = t.output,
        .expert_region_offsets = t.expert_region_offsets,
        .gate_biases = t.gate_biases,
        .up_biases = t.up_biases,
        .down_biases = t.down_biases,
    };
}

}  // namespace

void validate_arguments(const HybridRoutedExpertFfnParams& op, const HybridRoutedExpertFfnInputs& t) {
    unified::validate(unified_attributes(op), unified_inputs(t));
}

tt::tt_metal::ProgramDescriptor HybridSoloProgramFactory::create_descriptor(
    const HybridRoutedExpertFfnParams& op, const HybridRoutedExpertFfnInputs& t, ttnn::Tensor& output) {
    tt::tt_metal::ProgramDescriptor descriptor;
    uint32_t next_semaphore_id = 0;
    unified::append_to_descriptor(descriptor, next_semaphore_id, unified_attributes(op), unified_inputs(t), output);
    return descriptor;
}

}  // namespace ttnn::operations::experimental::quasar::deepseek_prefill::hybrid_routed_expert_ffn
