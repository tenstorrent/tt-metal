// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "unified_routed_expert_ffn_program_factory.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <initializer_list>
#include <limits>
#include <tuple>
#include <utility>
#include <vector>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>

#include "ttnn/operation.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::unified_routed_expert_ffn {

namespace {
constexpr uint32_t TILE = tt::constants::TILE_HEIGHT;

// CB index allocation (kept stable across kernels via named compile-time args).
constexpr uint32_t CB_IN0_X = tt::CBIndex::c_0;
constexpr uint32_t CB_IN1_GATE = tt::CBIndex::c_1;
constexpr uint32_t CB_IN1_UP = tt::CBIndex::c_2;
constexpr uint32_t CB_IN1_DOWN = tt::CBIndex::c_3;
constexpr uint32_t CB_GATE_INT = tt::CBIndex::c_4;
constexpr uint32_t CB_UP_INT = tt::CBIndex::c_5;
constexpr uint32_t CB_ACTIVATED = tt::CBIndex::c_6;
constexpr uint32_t CB_PARTIALS_GU = tt::CBIndex::c_7;
constexpr uint32_t CB_PARTIALS_D = tt::CBIndex::c_8;
constexpr uint32_t CB_OUT = tt::CBIndex::c_9;
constexpr uint32_t CB_COUNTS_SCRATCH = tt::CBIndex::c_10;
constexpr uint32_t CB_IDX_SCRATCH = tt::CBIndex::c_11;
constexpr uint32_t CB_IN0_DOWN_FULL = tt::CBIndex::c_12;
// Second gate/up matmul partials CB. With the fused gate+up phase, each
// K-block accumulates simultaneously into partials_gu (gate matmul) and
// partials_up (up matmul) using the SAME shared x K-block — one x read
// per K-block feeds both matmuls instead of two.
constexpr uint32_t CB_PARTIALS_UP = tt::CBIndex::c_13;
// c_14 is unused: the writer once had its own `start` scratch there.
// The `start` (expert_region_offsets) scratch, shared by reader and writer: the
// reader offsets its x reads by start[global_id] and the writer adds
// start[global_id]/TILE tile-rows to every output row. The reader's counts
// broadcast fills it once on every core, before the counts push the writer
// waits on; neither RISC writes it afterwards.
constexpr uint32_t CB_START_SCRATCH_READER = tt::CBIndex::c_15;
// Row-major bf16 staging for x when x_is_row_major: the reader fills it with
// row-major sticks and the compute kernel tilizes it to bf8_b into CB_IN0_X.
// Allocated ONLY in row-major mode (unlike the tiny start scratches, this is a
// full per-K-block bf16 block, so allocating it unconditionally would grow the
// bf8_b path's L1). The CT-arg index is passed either way; the CB just isn't
// created (and never touched by the kernels) when x is already TILE.
constexpr uint32_t CB_X_RM = tt::CBIndex::c_16;
// Optional per-expert projection biases (gpt-oss, FUSE_BIAS). Each holds this
// core's N-column slice of the (1, N) bias, read once by the reader and added
// by the compute kernel (gate/up before the activation, down after the down
// matmul). Allocated only when op.fuse_bias.
constexpr uint32_t CB_GATE_BIAS = tt::CBIndex::c_17;
constexpr uint32_t CB_UP_BIAS = tt::CBIndex::c_18;
constexpr uint32_t CB_DOWN_BIAS = tt::CBIndex::c_19;
// bf8_b x staging for tilize-once (x_is_row_major only): per gate/up K-block, the M-row's
// owner core (adaptive_chunk::x_owner_col) tilizes its cb_x_rm block into here, and its reader
// multicasts it into every row core's CB_IN0_X. Allocated only in row-major mode.
constexpr uint32_t CB_X_TILIZED = tt::CBIndex::c_20;
// x_indexed: the in0 sender's slice of x_row_index for its rows of the current chunk (per_core_M tile-rows of
// UINT32 x-row ids), read once per chunk and reused by every gate/up K-block.
constexpr uint32_t CB_X_ROW_IDX = tt::CBIndex::c_21;
// output_row_major with zero_output_row: one output row of zeros (writer-only), the source of the zero-row write.
constexpr uint32_t CB_ZERO_ROW = tt::CBIndex::c_22;
// weights_from_pages: the current expert's weight_pages row, one copy per RISC (reader / writer) so neither waits on
// the other. Only the weight sender cores fill them.
constexpr uint32_t CB_PAGES_READER = tt::CBIndex::c_23;
constexpr uint32_t CB_PAGES_WRITER = tt::CBIndex::c_24;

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

// create_descriptor pushes kernels in this order. override_runtime_arguments indexes them.
constexpr uint32_t kReaderKernelIdx = 0;
constexpr uint32_t kWriterKernelIdx = 1;

template <typename Fn>
void visit_weight_buffers(const std::vector<ttnn::Tensor>& tensors, const Fn& fn) {
    for (const auto& tensor : tensors) {
        auto* buffer = tensor.buffer();
        TT_FATAL(buffer != nullptr, "weight buffer must be allocated on device");
        fn(buffer);
    }
}

// Table-addressed weights: the source the table's up entries are relative to -- up_weight_source when given (up in
// its own allocation), else gate_up_weight_source (gate and up in one).
const ttnn::Tensor& up_weight_source(const UnifiedRoutedExpertFfnInputs& t) {
    return t.up_weight_source.has_value() ? *t.up_weight_source : *t.gate_up_weight_source;
}

// Table-addressed weights: gate source, up source (up_weight_source(t)), down source, then the page table (4 slots
// instead of the 3 per-expert weight blocks). The up slot is always present, so the kernels and the slot layout are
// the same with or without a separate up source; override_runtime_arguments walks this too, so a cache hit takes
// the up source's current address either way.
template <typename Fn>
void visit_weight_page_buffers(const UnifiedRoutedExpertFfnInputs& t, const Fn& fn) {
    TT_FATAL(
        t.gate_up_weight_source.has_value() && t.down_weight_source.has_value() && t.weight_pages.has_value(),
        "weights_from_pages needs weight_pages, gate_up_weight_source and down_weight_source");
    for (const auto* tensor :
         {&*t.gate_up_weight_source, &up_weight_source(t), &*t.down_weight_source, &*t.weight_pages}) {
        auto* buffer = tensor->buffer();
        TT_FATAL(buffer != nullptr, "weight_pages / weight source buffer must be allocated on device");
        fn(buffer);
    }
}

// Reader common args: x, counts, index table, region offsets, gate/up/down weights (or the table-mode four),
// optional biases.
template <typename Fn>
void visit_reader_common_buffers(
    const UnifiedRoutedExpertFfnInputs& t, bool fuse_bias, bool weights_from_pages, const Fn& fn) {
    auto* x_buffer = t.x.buffer();
    auto* counts_buffer = t.counts.buffer();
    auto* idx_buffer = t.global_expert_idx_table.buffer();
    TT_FATAL(t.expert_region_offsets.has_value(), "expert_region_offsets is required");
    auto* start_buffer = t.expert_region_offsets->buffer();
    TT_FATAL(x_buffer != nullptr, "x buffer must be allocated on device");
    TT_FATAL(counts_buffer != nullptr, "counts buffer must be allocated on device");
    TT_FATAL(idx_buffer != nullptr, "global_expert_idx_table buffer must be allocated on device");
    TT_FATAL(start_buffer != nullptr, "expert_region_offsets buffer must be allocated on device");
    fn(x_buffer);
    fn(counts_buffer);
    fn(idx_buffer);
    fn(start_buffer);
    if (weights_from_pages) {
        visit_weight_page_buffers(t, fn);
    } else {
        visit_weight_buffers(t.gate_projs, fn);
        visit_weight_buffers(t.up_projs, fn);
        visit_weight_buffers(t.down_projs, fn);
    }
    if (fuse_bias) {
        visit_weight_buffers(t.gate_biases, fn);
        visit_weight_buffers(t.up_biases, fn);
        visit_weight_buffers(t.down_biases, fn);
    }
    if (t.x_row_index.has_value()) {
        auto* idx_buffer = t.x_row_index->buffer();
        TT_FATAL(idx_buffer != nullptr, "x_row_index buffer must be allocated on device");
        fn(idx_buffer);
    }
}

// Writer common args: output, region offsets, up/down weights (or the table-mode four).
template <typename Fn>
void visit_writer_common_buffers(
    const UnifiedRoutedExpertFfnInputs& t, tt::tt_metal::Buffer* out_buffer, bool weights_from_pages, const Fn& fn) {
    TT_FATAL(out_buffer != nullptr, "output buffer must be allocated on device");
    TT_FATAL(t.expert_region_offsets.has_value(), "expert_region_offsets is required");
    auto* start_buffer = t.expert_region_offsets->buffer();
    TT_FATAL(start_buffer != nullptr, "expert_region_offsets buffer must be allocated on device");
    fn(out_buffer);
    fn(start_buffer);
    if (weights_from_pages) {
        visit_weight_page_buffers(t, fn);
    } else {
        visit_weight_buffers(t.up_projs, fn);
        visit_weight_buffers(t.down_projs, fn);
    }
}

template <typename Visit>
void patch_common_buffer_addresses(tt::tt_metal::RuntimeArgsData& args, const Visit& visit) {
    uint32_t slot = 0;
    visit([&](tt::tt_metal::Buffer* buffer) {
        TT_FATAL(slot < args.size(), "common runtime arg slot {} is past the cached program", slot);
        args[slot] = buffer->address();
        ++slot;
    });
    TT_FATAL(slot == args.size(), "patched {} common runtime args, cached program has {}", slot, args.size());
}
}  // namespace

tt::tt_metal::ProgramDescriptor UnifiedRoutedExpertFfnProgramFactory::create_descriptor(
    const UnifiedRoutedExpertFfnParams& op, const UnifiedRoutedExpertFfnInputs& t, Tensor& tensor_return_value) {
    tt::tt_metal::ProgramDescriptor desc;

    // All local experts share one shape/dtype (validated), so the program is
    // built once against expert 0's weights; the kernels loop over experts and
    // vary only the per-expert base address. Table-addressed weights
    // (weights_from_pages) have no weight tensors: the shapes and the tile
    // format come from the op attributes.
    const uint32_t experts_per_chip = op.experts_per_chip;
    const bool from_pages = op.weights_from_pages;
    const auto& x_shape = t.x.padded_shape();

    // This expert's M (not x's allocated M): x may be a shared buffer wider
    // than one expert's region. K still comes from x's last dim (emb).
    const uint32_t M_tiles_full = op.m_tiles;
    const uint32_t K_gate_tiles = x_shape[-1] / TILE;  // = N_gate K = emb / TILE
    // = hidden / TILE
    const uint32_t N_gate_tiles_full =
        from_pages ? op.weights_n_gate_up : static_cast<uint32_t>(t.gate_projs[0].padded_shape()[-1]) / TILE;
    // = hidden / TILE
    const uint32_t K_down_tiles =
        from_pages ? op.weights_k_down : static_cast<uint32_t>(t.down_projs[0].padded_shape()[-2]) / TILE;
    // = emb / TILE
    const uint32_t N_down_tiles_full =
        from_pages ? op.weights_n_down : static_cast<uint32_t>(t.down_projs[0].padded_shape()[-1]) / TILE;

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
    uint32_t GRID_X = kCoreGridX;
    uint32_t GRID_Y = kCoreGridY;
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
    const auto grid_size = t.x.device()->compute_with_storage_grid_size();
    // Expert groups (weights_from_pages: gpt-oss's 32 narrow tensor-parallel experts per chip): the grid is NG
    // stacked groups of GRID_X x GRID_Y cores, group g running experts g, g + NG, ... at the same time. One such
    // expert takes ~45 us on any grid from 12x2 to 12x8 at light loads (its K-block handshake rounds, not its cores,
    // bound it), so 12x8 ran the 32 experts one after another. Light loads take more, shorter groups; heavy loads
    // fewer, taller ones (gpt-oss-20b traced TTFT, 1K: 12x8 78.2 ms, 2 x 12x4 67.4, 5 x 12x2 62.8; untraced 8K:
    // 207.4 / 201.0 / 208.8 ms). m_tiles is the call's tokens / 32; a chip's 32 experts then average
    // tokens * 4 / 32 of them (top-4), so m_tiles >= 128 (4K tokens) is >= 512 per expert.
    uint32_t NG = 1;
    uint32_t NGX = 1, NGY = 1;  // groups across x and y (NG = NGX * NGY)
    if (from_pages) {
        // Two groups side by side on a grid at least 12 wide: 4 hidden tiles per core instead of 2. The width sets the
        // down matmul's K blocks and so the rounding: an expert width that splits evenly over the 12-wide grid (the
        // 24-tile stream experts) takes it for heavy loads only (untraced 8K TTFT 183.5 -> 175.1 ms, v4 8K window KL
        // unchanged; light loads lost: traced 1K 44.9 -> 47.4 ms, short-prompt KL 0.0727 -> 0.0754); any other width
        // (the batch-32 dense experts' 23 tiles) at every load, so a user's prefill rounds the same alone or in a batch
        // (batch-32 gate bit-exact; batch-32 TTFT 1K 674 -> 650 ms, 8K 5472 -> 5276).
        const bool tall = M_tiles_full >= kGroupTallFromMTiles;
        const bool splits_evenly = N_gate_tiles_full % grid_size.x == 0;
        NGX = grid_size.x >= 12 && (tall || !splits_evenly) ? 2 : 1;
        if (const char* e = std::getenv("URE_NGX")) {
            NGX = std::atoi(e);
        }  // EXPERIMENT
        // Heavy loads: two groups over every grid row (12x5 each on the 10-row Blackhole grid; 12x4 left two rows
        // idle). Untraced TTFT, 12x4 -> 12x5: 4K 114.3 -> 111.4 ms, 8K 200.1 -> 192.2, 16K 391.0 -> 374.4; 2K (light
        // load, 5 x 12x2) 68.5 vs 70.7 with 12x5.
        GRID_Y = tall ? std::max<uint32_t>(2, grid_size.y / 2) : 2;
        NGY = std::max<uint32_t>(1, std::min<uint32_t>(grid_size.y / GRID_Y, experts_per_chip));
        if (const char* e = std::getenv("URE_GRID_Y")) {  // EXPERIMENT: group height (10: one group, 5: two, 2: five)
            GRID_Y = std::atoi(e);
            NGY = std::max<uint32_t>(1, std::min<uint32_t>(grid_size.y / GRID_Y, experts_per_chip));
        }
        NG = NGX * NGY;
    }
    const uint32_t kMaxChunkMTiles = 4 * GRID_Y;  // per_core_M <= 4 (see above)
    uint32_t chunk_M_tiles = kMaxChunkMTiles;
    uint32_t in0_block_w_gu = 16;
    TT_FATAL(
        grid_size.x >= kCoreGridX && grid_size.y >= GRID_Y * NGY,
        "unified_routed_expert_ffn: expected at least {}x{} compute grid, got {}x{}",
        kCoreGridX,
        kCoreGridY,
        grid_size.x,
        grid_size.y);
    // weights_from_pages (gpt-oss: each chip holds a narrow tensor-parallel slice of every expert, 24 hidden
    // tiles): use the grid width that leaves the fewest phantom hidden columns, up to the device's width. On the
    // 11-wide default, 24 tiles round up to 3 per core and the last 3 grid columns hold only padding.
    if (from_pages) {
        if (NGX > 1) {
            // Side-by-side groups: each takes its share of the width (24 tiles: 4 per core; dense TP's 23: 4, the
            // last core one phantom tile).
            GRID_X = grid_size.x / NGX;
        } else {
            uint32_t best_pad = (N_gate_tiles_full + GRID_X - 1) / GRID_X * GRID_X;
            for (uint32_t x = kCoreGridX + 1; x <= grid_size.x; ++x) {
                const uint32_t pad = (N_gate_tiles_full + x - 1) / x * x;
                if (pad < best_pad) {
                    best_pad = pad;
                    GRID_X = x;
                }
            }
        }
    }
    TT_FATAL(GRID_X <= grid_size.x, "GRID_X ({}) exceeds the compute grid width ({})", GRID_X, grid_size.x);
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

    // Bias CB depth in experts. weights_from_pages: 2, so the reader loads the next expert's biases while the compute
    // still holds this expert's (the reader's cross-expert prefetch). Single-buffered, the reader's reserve waited for
    // the compute to finish the whole expert (down phase included) before it could issue the next expert's bias reads:
    // 9.6 us per expert on gpt-oss-20b's tensor-parallel experts (32 per chip per layer). Other callers: 1, as before
    // (the prefetch is off for them, and a second slot would only take L1 from the matmul blocks).
    const uint32_t bias_slots = from_pages ? 2 : 1;
    // Bias tile size (FUSE_BIAS): all three bias CBs share the gate-bias dtype
    // (enforced in validation). Zero when unused so the L1 footprint estimate
    // (cb_footprint_bytes below) is unchanged on the bias-free path.
    const uint32_t bias_ts =
        op.fuse_bias ? tt::tile_size(tt::tt_metal::datatype_to_dataformat_converter(t.gate_biases[0].dtype())) : 0;
    // weights_from_pages: one weight_pages row per RISC (CB_PAGES_READER / CB_PAGES_WRITER), sized to the table's
    // aligned page. Zero otherwise, so the L1 estimate of the tensor path is unchanged.
    const uint32_t pages_scratch_bytes =
        from_pages ? static_cast<uint32_t>(t.weight_pages->buffer()->aligned_page_size()) : 0;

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
    // Table-addressed weights have no tensor layout to coalesce over (0: one read per tile).
    const uint32_t gate_shard_w = from_pages ? 0 : nd_shard_n_tiles(t.gate_projs[0]);
    const uint32_t up_shard_w = from_pages ? 0 : nd_shard_n_tiles(t.up_projs[0]);
    const uint32_t d_shard_w = from_pages ? 0 : nd_shard_n_tiles(t.down_projs[0]);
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
    // adaptive levers below. (Grouping several grid columns' slices per K-block cut the handshake rounds at few
    // tokens per expert, but any token-count-dependent choice changes the down sum's order between a batched
    // prefill and each user's own one, which must stay bit-identical.)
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
    // Ceil, not exact: the last subblock may be narrower (d_out_subblock_w_tail). Equal to the
    // exact division whenever the width divides, which is every shape but the ragged one.
    const uint32_t d_in1_num_subblocks = (per_core_N_d + d_out_subblock_w - 1) / d_out_subblock_w;
    const uint32_t d_out_subblock_w_tail = per_core_N_d - (d_in1_num_subblocks - 1) * d_out_subblock_w;
    const bool d_subblocks_exact = (d_out_subblock_w_tail == d_out_subblock_w);

    // Output CB: writer drains one subblock at a time. 2-subblock staging
    // pipelines compute/writer one-ahead and is safe under the tightest L1
    // budget (the 256-expert / 32-per-chip case the unfused path is run on).
    constexpr uint32_t cb_out_stage_count = 2u;
    // A CB wraps only when a push lands EXACTLY on fifo_limit (adaptive_chunk.hpp). On a ragged
    // subblock grid the pushes alternate width and tail, so a ring sized in SUBBLOCKS is never hit
    // exactly and the write pointer walks off into neighbouring L1. Size the ragged case in whole
    // output ROWS -- the row period per_core_N_d is what the push sequence repeats on. Exact grids
    // keep the original subblock sizing.
    //
    // Sized here, ahead of the L1 fitter, because cb_footprint_bytes must budget the ring that is
    // actually allocated: the ragged row-sized ring is ceil(per_core_N_d / d_out_subblock_w) times
    // the exact-grid one (22 tiles vs 16 on the 11-column grid).
    //
    // ROW_MAJOR output: the compute kernel packs a whole output tile-row untilized per push (its
    // subblocks side by side), so the ring holds whole rows, and the row must be whole subblocks.
    TT_FATAL(
        !op.output_row_major || d_subblocks_exact,
        "unified_routed_expert_ffn: a ROW_MAJOR output needs per_core_N_d ({}) to be a multiple of the down subblock "
        "width ({})",
        per_core_N_d,
        d_out_subblock_w);
    const uint32_t cb_out_tiles =
        op.output_row_major
            ? per_core_N_d * cb_out_stage_count
            : d_out_subblock_h * (d_subblocks_exact ? d_out_subblock_w : per_core_N_d) * cb_out_stage_count;
    // ROW_MAJOR output rows, in bytes (bf16), and the writer's zero-row source.
    const uint32_t rm_out_row_bytes = N_down_tiles_full * TILE * 2;
    const bool has_zero_row = op.output_row_major && op.zero_output_row != std::numeric_limits<uint32_t>::max();
    if (op.output_row_major) {
        // Each core's row segment starts at its first column (per_core_N_d * 64 B steps) and every
        // page at a DRAM-aligned address; a segment start off the DRAM alignment would be misaddressed.
        const uint32_t dram_align = tt::tt_metal::experimental::get_device_properties(*t.x.device()).dram_alignment();
        TT_FATAL(
            (per_core_N_d * TILE * 2) % dram_align == 0 && rm_out_row_bytes % dram_align == 0,
            "unified_routed_expert_ffn: ROW_MAJOR output row segments ({} B) must be {}-B aligned",
            per_core_N_d * TILE * 2,
            dram_align);
    }

    // -------------------------- data formats / tile sizes -----------------
    const tt::DataFormat x_df = tt::tt_metal::datatype_to_dataformat_converter(t.x.dtype());
    const tt::DataFormat gate_df =
        tt::tt_metal::datatype_to_dataformat_converter(from_pages ? op.weights_dtype : t.gate_projs[0].dtype());
    const tt::DataFormat up_df =
        tt::tt_metal::datatype_to_dataformat_converter(from_pages ? op.weights_dtype : t.up_projs[0].dtype());
    const tt::DataFormat down_df =
        tt::tt_metal::datatype_to_dataformat_converter(from_pages ? op.weights_dtype : t.down_projs[0].dtype());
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
        total += static_cast<uint64_t>(w_gu * per_core_N_gu * 2) * gate_tile_size;          // cb_in1_gate
        total += static_cast<uint64_t>(w_gu * per_core_N_gu * 2) * up_tile_size;            // cb_in1_up
        total += static_cast<uint64_t>(in0_block_w_d * per_core_N_d * 2) * down_tile_size;  // cb_in1_down
        total += static_cast<uint64_t>(M * per_core_N_gu) * intermed_tile_size;             // cb_gate_intermed
        total += static_cast<uint64_t>(M * per_core_N_gu) * intermed_tile_size;             // cb_activated
        total += static_cast<uint64_t>(M * per_core_N_gu) * partials_gu_tile_size;          // cb_mm_partials_gu
        total += static_cast<uint64_t>(M * per_core_N_gu) * partials_gu_tile_size;          // cb_mm_partials_up
        total += static_cast<uint64_t>(M * per_core_N_d) * partials_d_tile_size;            // cb_mm_partials_d
        total += static_cast<uint64_t>(cb_out_tiles) * out_tile_size;                       // cb_out
        total += static_cast<uint64_t>(M * in0_block_w_d * 2) * intermed_tile_size;         // cb_in0_down_full
        // Bias CBs (FUSE_BIAS): bias_slots x (per_core_N_gu (gate/up) + per_core_N_d (down)) tiles.
        // Keep in sync with the CB allocations in the "Bias CBs" section.
        total += static_cast<uint64_t>(bias_slots * (2 * per_core_N_gu + per_core_N_d)) * bias_ts;
        total += static_cast<uint64_t>(3) * pages_scratch_bytes;  // cb_pages_reader (2 rows) + cb_pages_writer
        if (has_zero_row) {
            total += rm_out_row_bytes;  // cb_zero_row
        }
        if (op.x_indexed) {
            total += static_cast<uint64_t>(M) * TILE * sizeof(uint32_t);  // cb_x_row_idx
        }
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
    // op.l1_end (nonzero): the caller's resident L1 buffers start there, so the CBs end below it.
    const uint64_t l1_end = op.l1_end != 0 ? std::min<uint64_t>(op.l1_end, l1_device->l1_size_per_core())
                                           : static_cast<uint64_t>(l1_device->l1_size_per_core());
    TT_FATAL(
        l1_end > l1_reserved + L1_SCRATCH_MARGIN,
        "unified_routed_expert_ffn: l1_end ({}) leaves no L1 above the reserved base ({}) + margin ({})",
        l1_end,
        l1_reserved,
        L1_SCRATCH_MARGIN);
    const uint64_t l1_budget = l1_end - l1_reserved - L1_SCRATCH_MARGIN;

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
    // weights_from_pages (gpt-oss tensor-parallel experts): the narrow N slice leaves L1 for twice the rows at the
    // SAME K-block width, so the doubling costs no extra K-blocks; it halves the chunk count of the experts that need
    // more than one chunk (an uneven 8K prefill: some experts take several thousand tokens, and a chunk just past a
    // boundary paid a whole chunk's fixed cost for a few rows). Measured: skewed loads cost the 24-tile TP slice
    // 2.74 -> 3.5 ms per layer at 1024 tokens per expert on average, the full-width experts only 2.02 -> 2.35.
    else if (from_pages && wide_M == per_core_M * 2 && wide_w == fit_w) {
        fit_M = wide_M;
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
    const uint32_t d_in0_block_num_tiles = per_core_M * in0_block_w_d;
    const uint32_t d_in0_subblock_num_tiles = d_out_subblock_h * in0_block_w_d;
    const uint32_t d_in1_block_num_tiles = in0_block_w_d * per_core_N_d;
    const uint32_t d_in1_block_w = per_core_N_d;
    const uint32_t d_num_blocks = K_down_tiles_padded / in0_block_w_d;
    const uint32_t d_out_block_num_tiles = per_core_M * per_core_N_d;

    // -------------------------- compute grid ------------------------------
    const CoreRange core_range({0, 0}, {NGX * GRID_X - 1, NGY * GRID_Y - 1});
    const CoreRangeSet core_range_set{core_range};

    // Representative expert-0 buffers: one TensorAccessorArgs layout descriptor
    // per weight role covers every expert (identical shape/layout), and the
    // kernels build a per-expert accessor from that descriptor + the per-expert
    // base address (passed as a runtime-arg).
    // Table-addressed weights: the role accessors only carry each source's bank base address (BankView), so they
    // are plain DRAM-interleaved descriptors; the sources' buffers below stand in for the null checks.
    const auto* x_buffer = &t.x.mesh_buffer();
    const auto* gate_buffer = from_pages ? &t.gate_up_weight_source->mesh_buffer() : &t.gate_projs[0].mesh_buffer();
    const auto* up_buffer = from_pages ? &up_weight_source(t).mesh_buffer() : &t.up_projs[0].mesh_buffer();
    const auto* down_buffer = from_pages ? &t.down_weight_source->mesh_buffer() : &t.down_projs[0].mesh_buffer();
    const auto* counts_buffer = &t.counts.mesh_buffer();
    const auto* idx_buffer = &t.global_expert_idx_table.mesh_buffer();
    auto* out_buffer = tensor_return_value.buffer();
    TT_FATAL(x_buffer != nullptr, "x buffer must be allocated on device");
    TT_FATAL(gate_buffer != nullptr, "gate weight buffer must be allocated on device");
    TT_FATAL(up_buffer != nullptr, "up weight buffer must be allocated on device");
    TT_FATAL(down_buffer != nullptr, "down weight buffer must be allocated on device");
    TT_FATAL(counts_buffer != nullptr, "counts buffer must be allocated on device");
    TT_FATAL(idx_buffer != nullptr, "global_expert_idx_table buffer must be allocated on device");
    TT_FATAL(out_buffer != nullptr, "output buffer must be allocated on device");

    // expert_region_offsets is a mandatory input (validated in the device op):
    // the writer always writes an expert's output straight into the shared
    // output buffer at start[global_id]/TILE tile-rows (fusing ttnn::insert),
    // and the reader always reads x from the same region.
    const auto* start_buffer = &t.expert_region_offsets->mesh_buffer();
    TT_FATAL(start_buffer != nullptr, "expert_region_offsets buffer must be allocated on device");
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
    auto add_semaphore = [&]() {
        const uint32_t semaphore_id = static_cast<uint32_t>(desc.semaphores.size());
        desc.semaphores.push_back(tt::tt_metal::SemaphoreDescriptor{
            .id = semaphore_id,
            .core_type = tt::CoreType::WORKER,
            .core_ranges = core_range_set,
            .initial_value = 0,
        });
        return semaphore_id;
    };
    const uint32_t in1_ready_sem_id = add_semaphore();
    const uint32_t in1_valid_sem_id = add_semaphore();
    // in0 (x) multicast within M-row groups: sender at (gx=0, gy) reads x
    // for that M-row, mcasts to (gx=1..GRID_X-1, gy). Used for phases 1 and
    // 2 (gate and up matmul) where every core in a row needs the same x
    // slice. Phase 4 uses cb_in0_down_full (sourced from DRAM scratch) so
    // doesn't use this pair.
    const uint32_t in0_ready_sem_id = add_semaphore();
    const uint32_t in0_valid_sem_id = add_semaphore();
    // Activated multicast sems (phase 4): replace the DRAM scratch round-trip
    // with an L1 NoC mcast. For phase-4 K-block kb, sender = core at
    // (gx=kb, my_mt). Sender's reader mcasts its cb_activated block to all
    // 8 M-row cores' cb_in0_down_full (loopback included). Receivers wait on
    // act_valid_sem; sender waits on act_ready_sem reaching GRID_X-1 incs from
    // the 7 receivers. Sender position rotates per K-block so each core takes
    // a turn as sender exactly once per chunk.
    const uint32_t act_ready_sem_id = add_semaphore();
    const uint32_t act_valid_sem_id = add_semaphore();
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
    const uint32_t counts_valid_sem_id = add_semaphore();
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
    const uint32_t mcast_go_sem_id = kWriterMcastsIn1 ? add_semaphore() : 0;
    const uint32_t mcast_done_sem_id = kWriterMcastsIn1 ? add_semaphore() : 0;

    const bool kEnableSplitDown = in0_block_w_d >= 2;
    // Rows the READER keeps; the writer takes [down_split_k, in0_block_w_d).
    const uint32_t down_split_k = kEnableSplitDown ? (in0_block_w_d / 2) : in0_block_w_d;
    // DEDICATED sems, not up_go/up_done: the UP_SPLIT writer indexes its cb_in1_up slot
    // off (up_seq - 1) % slots, which only holds while up_seq counts gate/up blocks
    // alone. Adding down blocks to that counter shifts the up slot by num_blocks_d per
    // chunk and silently corrupts the GATE/UP path from the second chunk on.
    const uint32_t down_go_sem_id = kEnableSplitDown ? add_semaphore() : 0;
    const uint32_t down_done_sem_id = kEnableSplitDown ? add_semaphore() : 0;
    const uint32_t up_go_sem_id = (up_mode == 2) ? add_semaphore() : 0;
    const uint32_t up_done_sem_id = (up_mode == 2) ? add_semaphore() : 0;

    // -------------------------- circular buffers --------------------------
    // Double-buffered DRAM-streamed inputs.
    auto make_cb = [&](uint32_t cb_idx, tt::DataFormat fmt, uint32_t num_tiles, uint32_t tile_bytes) {
        desc.cbs.push_back(tt::tt_metal::CBDescriptor{
            .total_size = num_tiles * tile_bytes,
            .core_ranges = core_range_set,
            .format_descriptors = {{tt::tt_metal::CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(cb_idx),
                .data_format = fmt,
                .page_size = tile_bytes,
            }}},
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
    const uint32_t counts_scratch_bytes = std::max<uint32_t>(
        static_cast<uint32_t>(counts_buffer->aligned_page_size()),
        counts_num_entries * static_cast<uint32_t>(sizeof(uint32_t)));
    const uint32_t idx_scratch_bytes = std::max<uint32_t>(
        static_cast<uint32_t>(idx_buffer->aligned_page_size()),
        idx_num_entries * static_cast<uint32_t>(sizeof(uint32_t)));
    make_cb(CB_COUNTS_SCRATCH, tt::DataFormat::UInt32, /*tiles=*/1, counts_scratch_bytes);
    // CB_IDX_SCRATCH holds the device-side global_expert_idx_table page so
    // reader/compute/writer can resolve `global_expert_id =
    // idx_table[local_expert_id]` without re-reading DRAM. Sized the same way:
    // a single-chip deployment can place all experts locally, so the idx table
    // may itself be up to MAX_GLOBAL_EXPERTS entries.
    make_cb(CB_IDX_SCRATCH, tt::DataFormat::UInt32, /*tiles=*/1, idx_scratch_bytes);

    // CB_START_SCRATCH_READER holds the device-side `start` (expert_region_offsets)
    // page for reader and writer. Same sizing rationale as the counts scratch:
    // expert_region_offsets is validated to have the same length as counts, so
    // size it to the real per-call requirement (lands the tensor's page and holds
    // every region-offset entry) rather than the old fixed MAX_GLOBAL_EXPERTS floor.
    const uint32_t start_scratch_bytes = std::max<uint32_t>(
        static_cast<uint32_t>(start_buffer->aligned_page_size()),
        counts_num_entries * static_cast<uint32_t>(sizeof(uint32_t)));
    make_cb(CB_START_SCRATCH_READER, tt::DataFormat::UInt32, /*tiles=*/1, start_scratch_bytes);

    // Bias CBs (FUSE_BIAS): one full per-core N-column slice per expert (read once, reused across all its
    // chunks), bias_slots deep (see its definition).
    // gate/up: per_core_N_gu tiles; down: per_core_N_d tiles. Bias broadcast across rows in the compute kernel.
    const bool fuse_bias = op.fuse_bias;
    if (fuse_bias) {
        // Validation enforces gate/up/down biases share one dtype, so all three CBs
        // (and the compute kernel's single unpack reconfig for gate/up) use it safely.
        const tt::DataFormat bias_df = tt::tt_metal::datatype_to_dataformat_converter(t.gate_biases[0].dtype());
        const uint32_t bias_tile_size = tt::tile_size(bias_df);
        make_cb(CB_GATE_BIAS, bias_df, /*tiles=*/bias_slots * per_core_N_gu, bias_tile_size);
        make_cb(CB_UP_BIAS, bias_df, /*tiles=*/bias_slots * per_core_N_gu, bias_tile_size);
        make_cb(CB_DOWN_BIAS, bias_df, /*tiles=*/bias_slots * per_core_N_d, bias_tile_size);
    }
    if (has_zero_row) {
        make_cb(CB_ZERO_ROW, tt::DataFormat::Float16_b, /*tiles=*/1, rm_out_row_bytes);
    }
    if (from_pages) {
        // Two rows: the reader loads the next expert's row while this expert's down phase still reads its own.
        make_cb(CB_PAGES_READER, tt::DataFormat::UInt32, /*tiles=*/2, pages_scratch_bytes);
        make_cb(CB_PAGES_WRITER, tt::DataFormat::UInt32, /*tiles=*/1, pages_scratch_bytes);
    }
    if (op.x_indexed) {
        make_cb(
            CB_X_ROW_IDX,
            tt::DataFormat::UInt32,
            /*tiles=*/1,
            per_core_M * TILE * static_cast<uint32_t>(sizeof(uint32_t)));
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
        // x_indexed: x row of buffer row r = x_row_index[r] (row-major x only); its scratch CB.
        static_cast<uint32_t>(op.x_indexed),  // 36
        CB_X_ROW_IDX,                         // 37
        // x_indexed: x's row count; an index at or past it is not read (a bad index must not read past x).
        op.x_indexed ? x_buffer->num_pages() : 0,  // 38
        // x_indexed: entries in x_row_index; the reader clips its index-slice reads to them.
        op.x_indexed ? static_cast<uint32_t>(t.x_row_index->logical_shape()[-1]) : 0,  // 39
    };
    // Weight role accessors. Table-addressed weights read by (bank, offset) from each source's bank base, which a
    // DRAM-interleaved descriptor carries as well as the source's own (width-sharded) one.
    const auto weight_args = [&](const auto* buffer) {
        return from_pages ? tt::tt_metal::TensorAccessorArgs::create_dram_interleaved()
                          : tt::tt_metal::TensorAccessorArgs(buffer);
    };
    tt::tt_metal::TensorAccessorArgs(x_buffer).append_to(reader_ct_args);
    weight_args(gate_buffer).append_to(reader_ct_args);
    weight_args(up_buffer).append_to(reader_ct_args);
    weight_args(down_buffer).append_to(reader_ct_args);
    tt::tt_metal::TensorAccessorArgs(counts_buffer).append_to(reader_ct_args);
    tt::tt_metal::TensorAccessorArgs(idx_buffer).append_to(reader_ct_args);
    // `start` (= expert_region_offsets) accessor — appended last, matching the
    // reader's accessor stream. Always read: x is the shared dispatched buffer
    // and each expert's rows begin at start[global_id].
    tt::tt_metal::TensorAccessorArgs(start_buffer).append_to(reader_ct_args);

    // WEIGHT_PAGES (weights_from_pages): right after the `start` accessor, the gate/up and down k strides, the
    // reader's table scratch CB, the gate, up and down sources' allocation per bank, then the weight_pages accessor.
    // The optional blocks below follow it. The per-bank sizes bound every table read under the watcher (ASSERT in
    // WeightTable): the table lives on device, so its byte offsets are never checked on the host. The up size is
    // up_weight_source's when given, else gate_up_weight_source's (the source the table's up entries are relative
    // to). They follow from the sources' tensor specs, which are in the program hash (tensor_args, including whether
    // up_weight_source is present), so a cache hit cannot change them. Saturated to uint32: the kernel compares a
    // 64-bit end against it, and table offsets are uint32 anyway.
    const auto bank_bytes = [](const ttnn::Tensor& src) {
        return static_cast<uint32_t>(
            std::min<uint64_t>(src.buffer()->aligned_size_per_bank(), std::numeric_limits<uint32_t>::max()));
    };
    const uint32_t gu_bank_bytes = from_pages ? bank_bytes(*t.gate_up_weight_source) : 0;
    const uint32_t up_bank_bytes = from_pages ? bank_bytes(up_weight_source(t)) : 0;
    const uint32_t d_bank_bytes = from_pages ? bank_bytes(*t.down_weight_source) : 0;
    tt::tt_metal::KernelDescriptor::Defines reader_defines;
    if (from_pages) {
        reader_ct_args.push_back(op.gate_up_k_stride);
        reader_ct_args.push_back(op.down_k_stride);
        reader_ct_args.push_back(CB_PAGES_READER);
        reader_ct_args.push_back(gu_bank_bytes);
        reader_ct_args.push_back(up_bank_bytes);
        reader_ct_args.push_back(d_bank_bytes);
        tt::tt_metal::TensorAccessorArgs(t.weight_pages->buffer()).append_to(reader_ct_args);
        reader_defines.emplace_back("WEIGHT_PAGES", "1");
    }

    // FUSE_BIAS: after the `start` accessor, append the 3 bias CB ids then the 3
    // bias tensor accessors (gate, up, down). The reader reads them at the
    // offset after start_args.next_compile_time_args_offset(). Only present when
    // fuse_bias — a distinct program (FUSE_BIAS define is in the cache key).
    if (fuse_bias) {
        reader_ct_args.push_back(CB_GATE_BIAS);
        reader_ct_args.push_back(CB_UP_BIAS);
        reader_ct_args.push_back(CB_DOWN_BIAS);
        // Representative expert-0 bias buffers describe the layout; per-expert
        // bias base addresses are passed as runtime-arg arrays below.
        tt::tt_metal::TensorAccessorArgs(t.gate_biases[0].mesh_tensor()).append_to(reader_ct_args);
        tt::tt_metal::TensorAccessorArgs(t.up_biases[0].mesh_tensor()).append_to(reader_ct_args);
        tt::tt_metal::TensorAccessorArgs(t.down_biases[0].mesh_tensor()).append_to(reader_ct_args);
        reader_defines.emplace_back("FUSE_BIAS", "1");
    }
    // x_row_index accessor: last in the reader's accessor stream (after the optional bias block).
    if (op.x_indexed) {
        tt::tt_metal::TensorAccessorArgs(t.x_row_index->mesh_tensor()).append_to(reader_ct_args);
    }
    tt::tt_metal::KernelDescriptor reader_kernel_desc;
    reader_kernel_desc.kernel_source =
        "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/unified_routed_expert_ffn/device/kernels/dataflow/"
        "unified_routed_expert_ffn_reader.cpp";
    reader_kernel_desc.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
    reader_kernel_desc.core_ranges = core_range_set;
    reader_kernel_desc.compile_time_args = std::move(reader_ct_args);
    reader_kernel_desc.defines = std::move(reader_defines);
    reader_kernel_desc.named_compile_time_args = {{"cb_x_tilized", CB_X_TILIZED}};
    reader_kernel_desc.config = tt::tt_metal::ReaderConfigDescriptor{};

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
        // ROW_MAJOR output and its zero row (UINT32_MAX: none).
        static_cast<uint32_t>(op.output_row_major),  // 33
        op.zero_output_row,                          // 34
        CB_ZERO_ROW,                                 // 35
    };
    // Accessor compile-arg stream order MUST match the writer kernel:
    // out, then start, then up (UP_SPLIT).
    tt::tt_metal::TensorAccessorArgs(out_buffer).append_to(writer_ct_args);
    tt::tt_metal::TensorAccessorArgs(start_buffer).append_to(writer_ct_args);
    // up accessor follows start; used only when the writer handles `up`.
    weight_args(up_buffer).append_to(writer_ct_args);
    // DOWN_SPLIT: down accessor follows up in the writer's compile-arg stream.
    weight_args(down_buffer).append_to(writer_ct_args);
    // WEIGHT_PAGES: after the down accessor, the k strides, the writer's table scratch CB, the three sources'
    // allocation per bank (as in the reader; the writer reads up and down only) and the table accessor.
    tt::tt_metal::KernelDescriptor::Defines writer_defines;
    if (from_pages) {
        writer_ct_args.push_back(op.gate_up_k_stride);
        writer_ct_args.push_back(op.down_k_stride);
        writer_ct_args.push_back(CB_PAGES_WRITER);
        writer_ct_args.push_back(gu_bank_bytes);
        writer_ct_args.push_back(up_bank_bytes);
        writer_ct_args.push_back(d_bank_bytes);
        tt::tt_metal::TensorAccessorArgs(t.weight_pages->buffer()).append_to(writer_ct_args);
        writer_defines.emplace_back("WEIGHT_PAGES", "1");
    }

    tt::tt_metal::KernelDescriptor writer_kernel_desc;
    writer_kernel_desc.kernel_source =
        "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/unified_routed_expert_ffn/device/kernels/dataflow/"
        "unified_routed_expert_ffn_writer.cpp";
    writer_kernel_desc.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
    writer_kernel_desc.core_ranges = core_range_set;
    writer_kernel_desc.compile_time_args = std::move(writer_ct_args);
    writer_kernel_desc.defines = std::move(writer_defines);
    writer_kernel_desc.config = tt::tt_metal::WriterConfigDescriptor{};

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
    tt::tt_metal::KernelDescriptor::NamedCompileTimeArgs compute_named_args = {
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
        compute_named_args.emplace_back("cb_gate_bias", CB_GATE_BIAS);
        compute_named_args.emplace_back("cb_up_bias", CB_UP_BIAS);
        compute_named_args.emplace_back("cb_down_bias", CB_DOWN_BIAS);
    }

    // PACKER_L1_ACC controls cross-K-block accumulation via packer L1 RMW.
    tt::tt_metal::KernelDescriptor::Defines compute_defines;
    compute_defines.emplace_back("PACKER_L1_ACC", "1");
    // Dst-accumulator mode -> compute kernel: the fused-binary-activation dst budget and
    // the SFPU fp32-dest template derive from this, staying in sync with
    // DST_CAPACITY / ComputeConfig.fp32_dest_acc_en (single source above).
    compute_defines.emplace_back("FP32_DEST_ACC_EN", kFp32DestAccEn ? "1" : "0");
    if (op.activation == RoutedExpertActivation::SwiGluOai) {
        // SwiGLU-OAI activation (MiniMax-M3 / gpt-oss): clamp(gate,max=L),
        // clamp(up,±L), (up+1)*gate*sigmoid(alpha*gate). Bakes alpha=1.702,
        // limit=7.0 (SwiGLUConfigGPTOSS) in the kernel.
        compute_defines.emplace_back("SWIGLU_OAI", "1");
    } else if (op.activation == RoutedExpertActivation::SituGlu) {
        // SiTU-GLU (Kimi K3), with beta_gate=4.0 / beta_up=25.0 baked into the kernel.
        compute_defines.emplace_back("SITU_GLU", "1");
    } else if (op.activation == RoutedExpertActivation::ClampedSiluGlu) {
        // Clamped SiLU-GLU (DeepSeek V4), with limit=10.0 (ClampedSiluGluConfigDsV4) baked
        // into the kernel.
        compute_defines.emplace_back("CLAMPED_SILU_GLU", "1");
    }
    if (fuse_bias) {
        // FUSE_BIAS: add gate/up bias (broadcast across rows) before the fused binary
        // activation and down bias after the down matmul. Validation restricts this to
        // the activations that have that branch.
        compute_defines.emplace_back("FUSE_BIAS", "1");
    }
    if (op.output_row_major) {
        // The down phase packs cb_out untilized, one output tile-row per push.
        compute_defines.emplace_back("OUT_ROW_MAJOR", "1");
    }
    if (op.weights_tile_transposed) {
        // Weight tiles stored transposed within themselves: every matmul transposes in1 as it unpacks it.
        compute_defines.emplace_back("WEIGHTS_TILE_TRANSPOSED", "1");
    }
    if (from_pages) {
        // GU_FULL_M: gate / up K-blocks as one matmul over every row when the N slice is narrow (fused_swiglu.cpp).
        // Page mode only, so the tensor path's compute program is unchanged.
        compute_defines.emplace_back("GU_FULL_M", "1");
    }

    tt::tt_metal::KernelDescriptor compute_kernel_desc;
    compute_kernel_desc.kernel_source =
        "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/unified_routed_expert_ffn/device/kernels/compute/"
        "fused_swiglu.cpp";
    compute_kernel_desc.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
    compute_kernel_desc.core_ranges = core_range_set;
    compute_kernel_desc.compile_time_args = std::move(compute_ct_args);
    compute_kernel_desc.named_compile_time_args = std::move(compute_named_args);
    compute_kernel_desc.defines = std::move(compute_defines);
    compute_kernel_desc.config = tt::tt_metal::ComputeConfigDescriptor{
        .math_fidelity = tt::tt_metal::MathFidelity::LoFi,
        .fp32_dest_acc_en = kFp32DestAccEn,
        .dst_full_sync_en = false,
        .math_approx_mode = false,
    };

    // -------------------------- per-core runtime args ---------------------
    // Cross-core synchronization is now done entirely via L1-mcast: weights
    // mcast within N-col groups using in1_{ready,valid}_sem, x mcast within
    // M-row groups using in0_{ready,valid}_sem, and activated mcast within
    // M-row groups (rotating sender per phase-4 K-block) using
    // act_{ready,valid}_sem. No global cross-grid barrier is needed.
    std::vector<CoreCoord> cores;
    uint32_t reader_group_rt = 0, writer_group_rt = 0;
    cores.reserve(GRID_X * GRID_Y * NG);
    for (uint32_t y = 0; y < NGY * GRID_Y; ++y) {
        for (uint32_t x = 0; x < NGX * GRID_X; ++x) {
            cores.push_back(CoreCoord{x, y});
        }
    }

    auto* device = t.x.device();

    for (uint32_t idx = 0; idx < cores.size(); ++idx) {
        const auto& core = cores[idx];
        // Expert group of the core, its origin and the core's place within it: every multicast below stays in the
        // group.
        const uint32_t group = (core.y / GRID_Y) * NGX + core.x / GRID_X;
        const uint32_t x0 = core.x / GRID_X * GRID_X;
        const uint32_t y0 = core.y / GRID_Y * GRID_Y;
        const uint32_t gy = core.y % GRID_Y;
        const uint32_t gx = core.x % GRID_X;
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
        const auto sender_noc = device->worker_core_from_logical_core(CoreCoord{x0 + gx, y0 + in1_sender_row});
        // The rectangle spans the WHOLE column, sender included: a multicast rectangle
        // must be contiguous and the sender is no longer on an edge row, so "everything
        // but the sender" is not expressible as one rectangle. The non-loopback
        // multicast drops the sender's own copy (it already holds the block), so
        // num_dests stays GRID_Y - 1.
        const auto first_recv_noc = device->worker_core_from_logical_core(CoreCoord{x0 + gx, y0});
        const auto last_recv_noc = device->worker_core_from_logical_core(CoreCoord{x0 + gx, y0 + GRID_Y - 1});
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
        const auto in0_sender_noc = device->worker_core_from_logical_core(CoreCoord{x0 + in0_sender_col, y0 + gy});
        const auto in0_first_recv_noc = device->worker_core_from_logical_core(CoreCoord{x0, y0 + gy});
        const auto in0_last_recv_noc = device->worker_core_from_logical_core(CoreCoord{x0 + GRID_X - 1, y0 + gy});
        const uint32_t in0_num_receivers = GRID_X - 1;
        const uint32_t in0_mcast_nx_start = in0_first_recv_noc.x;
        const uint32_t in0_mcast_ny_start = in0_first_recv_noc.y;
        const uint32_t in0_mcast_nx_end = in0_last_recv_noc.x;
        const uint32_t in0_mcast_ny_end = in0_last_recv_noc.y;
        const uint32_t in0_sender_nx = in0_sender_noc.x;
        const uint32_t in0_sender_ny = in0_sender_noc.y;

        // Per-core schedule and multicast metadata. Tensor bindings are common args.
        // Reader: 0..2 M/N indices, 3..22 input multicast, 23..26 activation/up sems,
        // 27..33 counts multicast, 34..37 down/weight sems, then the M-row NoC table.
        std::vector<uint32_t> reader_args = {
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
        };
        // COUNTS_BCAST args (7, at COUNTS_BCAST_RT). Every core needs counts/idx to
        // derive its chunking, but all of them reading the same two DRAM pages at once
        // serialises on one bank. Logical (0,0) reads them and multicasts to a rectangle
        // spanning the whole worker grid; the non-loopback multicast drops the sender's
        // own copy, so num_dests is one less than the grid.
        {
            const auto grid_first = device->worker_core_from_logical_core(CoreCoord{0, 0});
            const auto grid_last = device->worker_core_from_logical_core(CoreCoord{NGX * GRID_X - 1, NGY * GRID_Y - 1});
            reader_args.push_back(static_cast<uint32_t>(idx == 0));  // is_counts_reader
            reader_args.push_back(static_cast<uint32_t>(grid_first.x));
            reader_args.push_back(static_cast<uint32_t>(grid_first.y));
            reader_args.push_back(static_cast<uint32_t>(grid_last.x));
            reader_args.push_back(static_cast<uint32_t>(grid_last.y));
            reader_args.push_back(counts_valid_sem_id);
            reader_args.push_back(NG * GRID_X * GRID_Y - 1);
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
            const auto noc = device->worker_core_from_logical_core(CoreCoord{x0 + gxi, y0 + gy});
            reader_args.push_back(static_cast<uint32_t>(noc.x));
            reader_args.push_back(static_cast<uint32_t>(noc.y));
        }
        reader_group_rt = reader_args.size();  // EXPERT_GROUP_RT: this core's expert group
        reader_args.push_back(group);
        tt::tt_metal::KernelDescriptor::RTArgList reader_rt_args;
        reader_rt_args.append(reader_args);
        reader_kernel_desc.emplace_runtime_args(core, reader_rt_args);

        // Writer: 0..3 M/N indices and sender role, 4..7 up/down sems,
        // then the weight multicast rectangle and semaphores.
        std::vector<uint32_t> writer_args = {
            my_mt, my_nt_d, my_nt_gu, static_cast<uint32_t>(is_in1_sender), up_go_sem_id, up_done_sem_id};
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
        writer_group_rt = writer_args.size();
        writer_args.push_back(group);
        tt::tt_metal::KernelDescriptor::RTArgList writer_rt_args;
        writer_rt_args.append(writer_args);
        writer_kernel_desc.emplace_runtime_args(core, writer_rt_args);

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
        std::vector<uint32_t> compute_args = {
            (valid_n_gu + gu_out_subblock_w - 1) / gu_out_subblock_w,  // 0 gu valid N subblocks
            (valid_n_d + d_out_subblock_w - 1) / d_out_subblock_w,     // 1 down valid N subblocks
            gx,                                                        // 2 tilize-once: own column
            GRID_X,                                                    // 3 tilize-once: M-row width
            gy,                                                        // 4 tilize-once: own row
            group,                                                     // 5 expert group (EXPERT_GROUPS)
        };
        tt::tt_metal::KernelDescriptor::RTArgList compute_rt_args;
        compute_rt_args.append(compute_args);
        compute_kernel_desc.emplace_runtime_args(core, compute_rt_args);
    }

    if (GRID_Y != 8) {
        // adaptive_chunk.hpp's chunk rows (kGridY)
        const auto gy = std::to_string(GRID_Y);
        reader_kernel_desc.defines.emplace_back("UNIFIED_RE_GRID_Y", gy);
        writer_kernel_desc.defines.emplace_back("UNIFIED_RE_GRID_Y", gy);
        compute_kernel_desc.defines.emplace_back("UNIFIED_RE_GRID_Y", gy);
    }
    if (NG > 1) {
        // EXPERT_GROUPS: the kernels run experts group, group + NG, ... (the group is a per-core runtime arg)
        const auto ng = std::to_string(NG);
        reader_kernel_desc.defines.emplace_back("EXPERT_GROUPS", ng);
        reader_kernel_desc.defines.emplace_back("EXPERT_GROUP_RT", std::to_string(reader_group_rt));
        writer_kernel_desc.defines.emplace_back("EXPERT_GROUPS", ng);
        writer_kernel_desc.defines.emplace_back("EXPERT_GROUP_RT", std::to_string(writer_group_rt));
        compute_kernel_desc.defines.emplace_back("EXPERT_GROUPS", ng);
        compute_kernel_desc.defines.emplace_back("EXPERT_GROUP_RT", "5");
    }

    // Reader: x, counts, index table, region offsets, gate/up/down weights, optional biases.
    // Writer: output, region offsets, up/down weights. Both tables are uniform across workers.
    // visit_*_common_buffers is also what override_runtime_arguments walks, so the slot order
    // cannot drift between the miss path and the cache-hit patch.
    tt::tt_metal::KernelDescriptor::RTArgList reader_common_args;
    visit_reader_common_buffers(
        t, fuse_bias, from_pages, [&](tt::tt_metal::Buffer* buffer) { reader_common_args.push_back(buffer); });
    reader_kernel_desc.emplace_common_runtime_args(reader_common_args);

    tt::tt_metal::KernelDescriptor::RTArgList writer_common_args;
    visit_writer_common_buffers(
        t, out_buffer, from_pages, [&](tt::tt_metal::Buffer* buffer) { writer_common_args.push_back(buffer); });
    writer_kernel_desc.emplace_common_runtime_args(writer_common_args);

    // Kernel index order is pinned for override_runtime_arguments: reader, writer, compute.
    desc.kernels.push_back(std::move(reader_kernel_desc));
    desc.kernels.push_back(std::move(writer_kernel_desc));
    desc.kernels.push_back(std::move(compute_kernel_desc));
    return desc;
}

void UnifiedRoutedExpertFfnProgramFactory::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const UnifiedRoutedExpertFfnParams& op,
    const UnifiedRoutedExpertFfnInputs& t,
    Tensor& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>&) {
    // TILE calls pass output == x. That buffer is then both an input and the returned tensor, so
    // it shows up twice in the input region and resolve_bindings returns no bindings. The adapter
    // would rebuild this factory on every hit. Per-core args depend only on hashed attributes.
    // These common-arg addresses are the values that change between two calls of the same spec.
    auto& reader_args = tt::tt_metal::GetCommonRuntimeArgs(program, kReaderKernelIdx);
    patch_common_buffer_addresses(reader_args, [&](auto&& consume) {
        visit_reader_common_buffers(t, op.fuse_bias, op.weights_from_pages, consume);
    });

    auto& writer_args = tt::tt_metal::GetCommonRuntimeArgs(program, kWriterKernelIdx);
    auto* out_buffer = tensor_return_value.buffer();
    patch_common_buffer_addresses(writer_args, [&](auto&& consume) {
        visit_writer_common_buffers(t, out_buffer, op.weights_from_pages, consume);
    });
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::unified_routed_expert_ffn
