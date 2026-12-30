// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "dit_fused_distributed_rmsnorm_program_factory.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include <internal/fabric.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/utils/math.hpp>

#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/common/shared_with_host/runtime_length.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/math.hpp"

using namespace tt::tt_metal;
using namespace tt::constants;

namespace ttnn::experimental::prim {

// =============================================================================
// Program factory for the fused Wan2.2 distributed RMSNorm op.
//
// Two execution modes:
//
//   is_tp_1 (ring_size==1, or per_head_norm): no all-gather — the compute kernel
//     reduces stats locally and the writer just drains output_cb to DRAM. No
//     fabric. Multiple worker cores per chip each take a slice of tile-rows.
//
//   All-gather path (ring_size>1, whole-row norm): per chip, num_workers worker
//     cores + num_forwarders (= num_links) forwarder cores. Each worker computes
//     its tile-rows' partial sum-of-squares (PRE), transposes the stat tile, and
//     NoC-writes a 128 B "stick" into its forwarder's coalesced packet. The
//     forwarder ring-multicasts the whole group's packet over fabric (one fused
//     write+atomic per round), so the gathered partial stats land in a DRAM
//     scratch page on every chip; workers read them back, finish the norm (POST,
//     + optional RoPE), and drain output. Kernels: reader (input/weight/rope),
//     compute (PRE+POST), worker_writer (stick push + gather read + output
//     drain), forwarder (coalesce + fabric mcast + cross-chip sync).
// =============================================================================

// num_tile_rows below this uses a single worker — spinning up forwarders + the
// per-round AG handshake doesn't pay off with <4 tile-rows of compute per chip.
constexpr uint32_t kMuxRowsThreshold = 4u;
// input_cb double-buffer depth (chunks): reader fills chunk N+1 while compute is in
// chunk N's post phase. 2 = one in flight + one filling.
constexpr uint32_t kInputCbChunks = 2u;
// Depth (in block_size groups) of the STREAMED per-head cos/sin CBs — a couple of
// blocks of reader look-ahead (one in flight + one filling).
constexpr uint32_t kRopeStreamBlocks = 2u;

// Worker-count ceiling. Three bounds, smallest wins (details in the body):
//   1. grid budget: cores − one forwarder per link, rounded DOWN to whole grid rows
//      (workers are placed row-major; a ragged final row costs NoC/dispatch contention,
//      and the leftover idle cores are useful slack).
//   2. fabric-packet validity: workers_per_forwarder must fit one coalesced packet
//      (sticks_per_packet * num_forwarders).
//   3. measured DRAM/compute knee (arch-specific; Blackhole = 48).
// Called from the sizing path shared by the op and create_stats_buffer. `rows_pinned`: num_tile_rows is a
// row capacity that one program serves for every smaller row count, so the row-dependent knee is skipped.
uint32_t derive_worker_cap(
    const CoreCoord& grid_size,
    uint32_t num_links,
    tt::ARCH arch,
    uint32_t stick_bytes = 128u,
    uint32_t ring_size = 1u,
    uint32_t num_tile_rows = 0u,
    bool rows_pinned = false) {
    const uint32_t max_cores = grid_size.x * grid_size.y;
    const uint32_t num_forwarders = std::max<uint32_t>(1u, num_links);  // one forwarder per link
    const uint32_t budget = max_cores > num_forwarders ? max_cores - num_forwarders : 1u;
    // Round down to whole grid rows (grid.x cores each); fall back to the raw budget if
    // even a single row doesn't fit.
    const uint32_t whole_rows = (grid_size.x > 0) ? (budget / grid_size.x) * grid_size.x : 0u;
    uint32_t cap = whole_rows > 0u ? whole_rows : budget;
    // DEV worker-count sweep knob: WAN_RMSNORM_WORKER_CAP overrides the grid-derived cap
    // (still validity-clamped below, and it bypasses the arch knee). Used to re-sweep the
    // per-shape optimum before finalizing the heuristic. Read once per process (sizing runs several times on every
    // launch), so set it before the first launch; a later change is ignored.
    static const std::optional<int> forced_worker_cap = []() -> std::optional<int> {
        const char* worker_cap_env = std::getenv("WAN_RMSNORM_WORKER_CAP");
        return worker_cap_env != nullptr ? std::optional<int>(std::atoi(worker_cap_env)) : std::nullopt;
    }();
    if (forced_worker_cap.has_value() && *forced_worker_cap > 0) {
        cap = static_cast<uint32_t>(*forced_worker_cap);
    }
    // Validity clamp: a forwarder coalesces at most sticks_per_packet 128 B sticks
    // into one fabric packet, so workers_per_forwarder (= ceil(cap/num_forwarders))
    // must not exceed it. Bound cap by sticks_per_packet * num_forwarders. On BH the
    // raw grid budget is 108 (12x10) -> 54 workers/forwarder > 32 -> would TT_FATAL;
    // this clamps it to the valid 64 (RMS, 128 B sticks) or 32 (LayerNorm, 256 B).
    const uint32_t sticks_per_packet =
        std::max<uint32_t>(1u, tt::tt_fabric::get_tt_fabric_max_payload_size_bytes() / stick_bytes);
    cap = std::min(cap, sticks_per_packet * num_forwarders);
    // Perf knee is ARCH- AND WORKLOAD-specific. The BH worker sweep (2026-07-01, in
    // REBENCH_baseline_vs_fused.md) shows the optimum is set by two competing effects:
    //   * per-round DRAM/NoC + fabric contention (favours FEWER workers), which scales
    //     with fabric pressure (ring_size = TP degree) and total row count; and
    //   * round count = ceil(rows/workers) (favours MORE workers).
    // The knee where contention wins:
    //   - ring_size >= 8 (8-hop AG, heavy fabric): 48 — e.g. FLUX tp8 N16384 (512 rows)
    //     48=275µs vs 64=335µs, N4096 (128) 48=83 vs 64=90.
    //   - ring_size <= 4, very large row counts: 48 — Wan self/cross_sp4 (592 rows)
    //     48=410/356µs vs 64=477/434µs (the two most expensive shapes; protect them).
    //   - ring_size <= 4, moderate rows: 64 — round-bound, more workers win. Biggest
    //     wins are the 152-row LTX s2 shapes (videoQ_s2 64=76µs vs 48=143µs = 1.9x) and
    //     Wan sp8 (296) / FLUX tp4 N2048,N8192 (64,256). (Balancing to fewer, evenly-
    //     loaded workers was tried and did NOT help — it is a round-count win, not a
    //     remainder-balance one.)
    // WH's grid-derived budget (64) is already its optimum, so no BH-style knee there.
    // Tuned to the DiT (Wan/LTX/FLUX) shape suite; 48 is the conservative fallback.
    // The WAN_RMSNORM_WORKER_CAP override bypasses this knee so it can sweep BH freely.
    if (arch == tt::ARCH::BLACKHOLE && !forced_worker_cap.has_value()) {
        constexpr uint32_t kBhContentionKnee = 48u;
        constexpr uint32_t kBhRoundBoundCap = 64u;
        constexpr uint32_t kBhRing4RowThreshold = 448u;  // between Wan sp8 (296, want 64) and sp4 (592, want 48)
        const bool round_bound = ring_size <= 4u && (rows_pinned || num_tile_rows <= kBhRing4RowThreshold);
        cap = std::min(cap, round_bound ? kBhRoundBoundCap : kBhContentionKnee);
    }
    return cap;
}
// Streaming low-L1 fallback decision. The fast path keeps a whole tile-row of
// `input_cb` resident from PRE through POST (one DRAM read). On very wide
// shards (e.g. Wan TP=2: num_tile_cols=80) the resident input_cb plus the
// row-sized intermediate/rotated/output CBs overflow L1 (the static-CB cap is
// 1,572,864 B per core). When that happens we fall back to streaming `input_cb`
// in block_size chunks for BOTH the PRE sum-of-squares and a POST re-read pass
// — input_cb then costs O(block_size) instead of O(num_tile_cols), at the price
// of reading the row twice (≈ composite bandwidth). intermediate/rotated/output
// stay resident (they fit once input_cb shrinks). The PRE accumulation order is
// unchanged, so the streamed path is bit-exact with the resident path.
//
// The byte estimate below mirrors the big-CB sizes allocated further down and
// is calibrated against the observed overflow (resident TP=2 allocates
// ~1,666,432 B). `kFixedOverheadBytes` covers the remaining small CBs (rope,
// stats, scalars, packed-AG, packet headers).
bool decide_streaming_low_l1(
    uint32_t num_tile_cols,
    uint32_t block_size,
    uint32_t chunk_size_rows,
    uint32_t input_tile_bytes,
    uint32_t intermediate_tile_bytes,
    uint32_t output_tile_bytes,
    bool has_weight,
    uint32_t weight_tile_bytes,
    bool per_head_norm,
    uint32_t extra_resident_bytes = 0u) {
    // per_head_norm uses head-block reduces over small head_dim shards; its L1
    // profile never overflows and the streamed compute path only handles the
    // whole-row reduce, so never auto-enable streaming for it.
    if (per_head_norm) {
        return false;
    }
    const uint32_t padded_row = ((num_tile_cols + block_size - 1u) / block_size) * block_size;
    const uint64_t input_bytes =
        static_cast<uint64_t>(kInputCbChunks) * chunk_size_rows * num_tile_cols * input_tile_bytes;
    // intermediate_cb + rotated_input_cb (both row-sized, intermediate_tile_bytes).
    const uint64_t intermediate_bytes = 2ull * padded_row * intermediate_tile_bytes;
    // output_cb is 2 padded rows.
    const uint64_t output_bytes = 2ull * padded_row * output_tile_bytes;
    // Broadcast weight is num_tile_cols tiles of weight_tile_bytes (2048 bf16 / 4096 fp32).
    // Per-token is larger but those shapes have small num_tile_cols and don't trigger streaming.
    const uint64_t weight_bytes = has_weight ? static_cast<uint64_t>(num_tile_cols) * weight_tile_bytes : 0ull;
    constexpr uint64_t kFixedOverheadBytes = 196608ull;      // ~192 KB of small CBs
    constexpr uint64_t kResidentL1BudgetBytes = 1572864ull;  // static-CB cap per core
    // extra_resident_bytes: CBs the resident layout adds beyond the above (e.g. the
    // Welford recip LUT, reduce_width*4 B). Counting them here lets a borderline-resident
    // shard (e.g. LTX TP2 at 64 tiles) correctly fall to the streaming/block-major layout
    // instead of overflowing L1 with the extra CB.
    const uint64_t total =
        input_bytes + intermediate_bytes + output_bytes + weight_bytes + kFixedOverheadBytes + extra_resident_bytes;
    return total > kResidentL1BudgetBytes;
}
// Block-major POST fallback. Streaming input_cb alone (decide_streaming_low_l1)
// only shrinks input_cb — intermediate_cb + rotated_input_cb + output_cb stay
// WHOLE-ROW resident, so the streamed-input layout still tops out around
// num_tile_cols ~= 80 on Wormhole. At wider low-TP shards (TP=1 WAN feat-5120 =
// 160 tile-cols, LTX-video feat-4096 = 128, FLUX feat-6144 = 192; TP=2 FLUX
// feat-3072 = 96) it overflows L1. When that happens we ALSO make intermediate/
// rotated/output block-local (O(block_size)) and the compute fuses every POST
// sub-phase into one per-block loop (block-major POST). This estimate sums the
// big CBs that block-major removes (intermediate/rotated/output whole-row) plus
// the whole-row weight/bias (exact: weight/bias_tile_bytes is the real bf16/fp32 CB
// size), against the real CB-usable L1 cap with margin; a calibrated constant covers
// the streamed input_cb + cos/sin + the ~dozen small stat/scalar CBs. block_major implies
// streaming_low_l1 (input is streamed too) and per_head_norm==0 (streaming is
// never auto-enabled for per_head_norm — that path is a separate L1 question).
bool decide_block_major_post(
    uint32_t num_tile_cols,
    uint32_t block_size,
    uint32_t intermediate_tile_bytes,
    uint32_t output_tile_bytes,
    bool has_weight,
    bool has_bias,
    uint32_t weight_tile_bytes,
    uint32_t bias_tile_bytes,
    uint32_t weight_cb_tiles,
    uint32_t bias_cb_tiles,
    bool fuse_rope,
    bool is_layernorm,
    bool per_head_norm,
    uint32_t input_tile_bytes,
    uint64_t l1_cap_bytes) {
    const uint32_t padded = ((num_tile_cols + block_size - 1u) / block_size) * block_size;
    // Whole-row CBs that the block-major layout collapses to O(block_size):
    uint64_t whole_row = static_cast<uint64_t>(padded) * intermediate_tile_bytes;  // intermediate_cb
    // rotated_input_cb sizing. With per_head_norm, the CB layout keeps both rotated_input_cb and
    // input_cb resident whole-row even for RMS no-rope, so count both. Otherwise use the original
    // gate (unchanged for callers that don't set per_head_norm).
    if (per_head_norm) {
        whole_row += static_cast<uint64_t>(padded) * intermediate_tile_bytes;  // rotated_input_cb (whole-row)
        whole_row += 2ull * num_tile_cols * input_tile_bytes;                  // resident input_cb (2 rows)
    } else {
        whole_row += (fuse_rope || is_layernorm) ? static_cast<uint64_t>(padded) * intermediate_tile_bytes : 0ull;
    }
    whole_row += 2ull * padded * output_tile_bytes;  // output_cb (2 rows)
    // weight_cb / bias_cb tile counts (passed in): every affine mode holds ONE row (num_tile_cols)
    // — broadcast resident, per-token / per-batch streamed per row. block-major does NOT shrink
    // these (only the intermediate/output whole-row CBs), so the decision counts them here at
    // their real size (num_tile_cols) rather than assuming they collapse.
    whole_row += has_weight ? static_cast<uint64_t>(weight_cb_tiles) * weight_tile_bytes : 0ull;  // weight_cb
    whole_row += has_bias ? static_cast<uint64_t>(bias_cb_tiles) * bias_tile_bytes : 0ull;        // bias_cb
    // Streamed input_cb + resident cos/sin + the dozen small fp32 stat/scalar CBs +
    // forwarder packet/header. Calibrated against the observed FLUX TP=2 feat-3072
    // streamed-input allocation (1,601,824 B at the same big-CB sum).
    constexpr uint64_t kSmallCbOverheadBytes = 225000ull;
    return whole_row + kSmallCbOverheadBytes > l1_cap_bytes;
}
// The POST phase is sub-phase-major (mul-rms -> weight -> matmul -> rope, each
// across the whole row) — the fast layout, but it keeps intermediate_cb AND
// rotated_input_cb resident for a full row. At wide PER-HEAD shards (LTX TP=2
// feat-2048: 64 tile-cols) the resident rotated_input_cb (whole row, fp32)
// pushes total static CBs past L1. When that happens we fuse the matmul + RoPE
// finalize per block (block-major for those two sub-phases) so rotated_input_cb
// is block-local — fits L1 at the cost of per-block reconfigs. Estimate mirrors
// the big-CB allocations below; calibrated against the measured feat-2048
// overflow (1,593,632 B) vs the feat-1024 TP=4 case (fits). Trigger with margin
// below the real L1 cap so a borderline shard fuses rather than OOM-ing.
bool post_rotated_overflows_l1(
    uint32_t num_tile_cols,
    uint32_t block_size,
    uint32_t input_tile_bytes,
    uint32_t intermediate_tile_bytes,
    uint32_t output_tile_bytes,
    uint32_t rope_cb_tiles,
    uint32_t rope_tile_bytes,
    bool has_weight) {
    const uint32_t padded = ((num_tile_cols + block_size - 1u) / block_size) * block_size;
    uint64_t total = static_cast<uint64_t>(num_tile_cols) * input_tile_bytes;     // input_cb (chunk=1)
    total += 2ull * padded * intermediate_tile_bytes;                             // intermediate + rotated (whole row)
    total += 2ull * padded * output_tile_bytes;                                   // output_cb (2 rows)
    total += has_weight ? static_cast<uint64_t>(num_tile_cols) * 2048ull : 0ull;  // weight_cb
    total += 2ull * rope_cb_tiles * rope_tile_bytes;                              // streamed cos + sin
    constexpr uint64_t kPostFixedOverheadBytes = 491520ull;  // stats/packed-AG/pre-interm/scalars/trans/headers
    constexpr uint64_t kFuseTriggerBytes = 1400000ull;       // margin below the ~1.43 MB L1 cap
    return total + kPostFixedOverheadBytes > kFuseTriggerBytes;
}
uint32_t pick_num_workers_tp_gt_1(uint32_t num_tile_rows, uint32_t cap) {
    if (num_tile_rows < kMuxRowsThreshold) {
        return 1u;
    }
    // One worker per tile-row, clamped to the workload-aware cap (derive_worker_cap:
    // grid budget, fabric-packet validity, and the BH perf knee).
    return std::min<uint32_t>(num_tile_rows, cap);
}

// per_head_norm reduces locally over head_dim per head — no AG needed even
// when ring_size > 1. From the kernel's perspective this is "is_tp_1" =
// no fabric, no all-gather, drain-only writer.
bool is_local_norm(const DitFusedDistributedRmsnormParams& args) { return (args.ring_size == 1) || args.per_head_norm; }

// One coalescing forwarder per independent routing plane, never more than there are workers.
uint32_t forwarder_count(uint32_t num_links, uint32_t num_workers) {
    return std::min<uint32_t>(std::max<uint32_t>(1u, num_links), num_workers);
}

// Sizing derivation used in both spec computation (to size the stats scratch
// tensor in `compute_output_specs`) and the program factory (to lay out
// kernels + CBs). Single source of truth so the two cannot drift.
DitFusedDistributedRmsnormSizing compute_sizing(
    const DitFusedDistributedRmsnormParams& args, const Tensor& input) {
    // Page geometry depends only on the input shape, ring size, links, and norm_type — NOT on
    // weight/bias/RoPE or the streaming decision (window_size is fixed: 1 here, sticks_per_packet *
    // stats_per_token on the mux path). So there is no tensor_args to consult.
    DitFusedDistributedRmsnormSizing s;
    const auto& padded = input.padded_shape();
    const uint32_t W = padded[-1];
    // The *_create_stats_buffer helpers reach this without the op's validation.
    TT_FATAL(W > 0, "Input width must be greater than 0, got shape {}", padded);
    const uint32_t folded_H = input.physical_volume() / W;
    s.num_tile_rows = folded_H / TILE_HEIGHT;
    // Workers and the stats scratch are laid out for the capacity, so every row count up to it
    // runs the same program; without a capacity the input itself is the capacity.
    const bool rows_pinned = args.row_capacity.has_value();
    s.capacity_tile_rows = rows_pinned ? (*args.row_capacity / TILE_HEIGHT) : s.num_tile_rows;
    s.is_tp_1 = is_local_norm(args);
    // LayerNorm transports 2 stats/token (mean, M2) -> 256 B sticks; RMS 1 (128 B).
    // Set before derive_worker_cap so its packet-capacity clamp uses the right width.
    s.stats_per_token = (args.norm_type == DitFusedNormType::LAYERNORM) ? 2u : 1u;
    s.stick_bytes = s.stats_per_token * 128u;
    // Worker cap = device compute grid − forwarder cores. Derived from the input's
    // device so create_stats_buffer / validate / compute_output_specs / the program builder all
    // agree on num_workers (they share this single-source-of-truth path). The cap is only
    // evaluated on the !is_tp_1 (all-gather) branch: derive_worker_cap calls into fabric
    // (get_tt_fabric_max_payload_size_bytes), which reaches the fabric context — null when
    // the op runs on a single device with fabric uninitialized (TP=1). is_tp_1 takes one
    // worker per capacity tile-row up to the whole grid, so short-circuit before touching fabric.
    // create_stats_buffer may pass a host input on the is_tp_1 path, where there is no device
    // grid; it only consumes use_mux, so num_workers stays 0 there.
    auto* device = input.device();
    if (s.is_tp_1) {
        if (device != nullptr) {
            const auto grid_size = device->compute_with_storage_grid_size();
            s.num_workers = std::min<uint32_t>(grid_size.x * grid_size.y, s.capacity_tile_rows);
        }
    } else {
        TT_FATAL(
            device != nullptr,
            "dit_fused_distributed_rmsnorm all-gather sizing (ring_size {} > 1) requires a device input",
            args.ring_size);
        s.num_workers = pick_num_workers_tp_gt_1(
            s.capacity_tile_rows,
            derive_worker_cap(
                device->compute_with_storage_grid_size(),
                args.num_links,
                device->arch(),
                s.stick_bytes,
                args.ring_size,
                s.capacity_tile_rows,
                rows_pinned));
    }
    // use_mux selects the fabric-forwarder all-gather path (+ DRAM scratch);
    // !use_mux (is_tp_1) reduces locally with no fabric.
    s.use_mux = !s.is_tp_1;
    // The forwarder round == one tile-row; sticks are coalesced across the
    // forwarder's worker group, so the window is not a row-batching knob here.
    s.window_size = 1u;
    if (s.use_mux) {
        // num_forwarders = min(num_links, num_workers): one coalescing forwarder
        // per independent routing plane. Each forwarder mcasts up to
        // sticks_per_packet 128 B sticks per row-round; the DRAM scratch page IS
        // one packet. Pages per device = num_forwarders * max_rounds, where a
        // round is one tile-row of the worker group.
        s.num_forwarders = forwarder_count(args.num_links, s.num_workers);
        s.max_rounds = ttnn::runtime_length::div_up(s.capacity_tile_rows, s.num_workers);
        // Pack as many 128 B fp32 sticks as fit one fabric packet. Reuse the
        // existing page formula by setting window_size = sticks_per_packet:
        // page_size_bytes = TILE_HEIGHT(=32) * window_size * 4 = sticks * 128.
        // Token-tiles (each stick_bytes wide) that fit one fabric packet.
        const uint32_t sticks_per_packet =
            std::max<uint32_t>(1u, tt::tt_fabric::get_tt_fabric_max_payload_size_bytes() / s.stick_bytes);
        // window_size is the logical fp32 page width / TILE_HEIGHT; keep the page
        // formula page_size = TILE_HEIGHT * window_size * 4 == sticks_per_packet * stick_bytes.
        s.window_size = sticks_per_packet * s.stats_per_token;
        s.num_chunks_per_device = s.num_forwarders * s.max_rounds;
        s.total_pages = args.ring_size * s.num_chunks_per_device;
        s.page_size_bytes = TILE_HEIGHT * s.window_size * sizeof(float);
    }
    return s;
}

uint32_t stats_pages_for_rows(
    const DitFusedDistributedRmsnormSizing& sizing, uint32_t ring_size, uint32_t num_tile_rows) {
    if (!sizing.use_mux) {
        return 0u;
    }
    return ring_size * sizing.num_forwarders * ttnn::runtime_length::div_up(num_tile_rows, sizing.num_workers);
}

uint32_t tile_row_map_cb_bytes(const Tensor& tile_row_map, uint32_t capacity_tile_rows) {
    return tt::round_up(
        capacity_tile_rows * static_cast<uint32_t>(sizeof(uint32_t)), tile_row_map.mesh_buffer().alignment());
}

tt::tt_metal::TensorSpec make_stats_tensor_spec(const DitFusedDistributedRmsnormSizing& sizing) {
    // Row-major fp32 DRAM-interleaved scratch: one accessor page per packed stats page.
    // Kept in one place so the pre-alloc helper, compute_output_specs, and validate agree.
    ttnn::Shape stats_shape({1u, 1u, sizing.total_pages, TILE_HEIGHT * sizing.window_size});
    MemoryConfig stats_mem{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
    return tt::tt_metal::TensorSpec(
        stats_shape, TensorLayout(DataType::FLOAT32, PageConfig(Layout::ROW_MAJOR), stats_mem));
}

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

// Cores are placed row-major over the compute grid: worker w takes index w and forwarder f takes num_workers + f.
CoreCoord placed_core(const CoreCoord& grid_size, uint32_t index) {
    return CoreCoord(index % grid_size.x, index / grid_size.x);
}

std::vector<CoreCoord> forwarder_cores_of(const Tensor& input_tensor, const DitFusedDistributedRmsnormSizing& sizing) {
    const auto grid_size = input_tensor.device()->compute_with_storage_grid_size();
    std::vector<CoreCoord> cores;
    cores.reserve(sizing.num_forwarders);
    for (uint32_t f = 0; f < sizing.num_forwarders; f++) {
        cores.push_back(placed_core(grid_size, sizing.num_workers + f));
    }
    return cores;
}

bool fuses_rope(const DitFusedDistributedRmsnormInputs& tensor_args) {
    return tensor_args.transformation_mat.has_value() && tensor_args.rope_cos.has_value() &&
           tensor_args.rope_sin.has_value();
}

bool uses_recip_lut(const DitFusedDistributedRmsnormParams& args, const DitFusedDistributedRmsnormInputs& tensor_args) {
    return args.norm_type == DitFusedNormType::LAYERNORM && tensor_args.reciprocals.has_value();
}

// Every tensor parameter of a program, by name: declared on a cache miss and rebound by name on every hit.
std::vector<std::pair<TensorParamName, const MeshTensor*>> program_tensors(
    const DitFusedDistributedRmsnormParams& args,
    const DitFusedDistributedRmsnormInputs& tensor_args,
    const std::vector<Tensor>& tensor_return_value) {
    std::vector<std::pair<TensorParamName, const MeshTensor*>> tensors = {
        {TensorParamName{"input"}, &tensor_args.input.mesh_tensor()},
        {TensorParamName{"output"}, &tensor_return_value.at(0).mesh_tensor()},
    };
    const auto add = [&tensors](const char* name, const std::optional<const Tensor>& tensor) {
        if (tensor.has_value()) {
            tensors.emplace_back(TensorParamName{name}, &tensor->mesh_tensor());
        }
    };
    add("weight", tensor_args.weight);
    add("bias", tensor_args.bias);
    if (fuses_rope(tensor_args)) {
        add("rope_cos", tensor_args.rope_cos);
        add("rope_sin", tensor_args.rope_sin);
        add("transformation_mat", tensor_args.transformation_mat);
    }
    if (uses_recip_lut(args, tensor_args)) {
        add("reciprocals", tensor_args.reciprocals);
    }
    add("affine_tile_row_map", tensor_args.affine_tile_row_map);
    if (!is_local_norm(args)) {
        TT_FATAL(
            tensor_return_value.size() > 1,
            "dit_fused_distributed_rmsnorm requires a stats DRAM scratch tensor at tensor_return_value[1] on the "
            "all-gather path");
        tensors.emplace_back(TensorParamName{"stats_dram"}, &tensor_return_value[1].mesh_tensor());
    }
    return tensors;
}

// The words FabricConnectionManager::build_from_args reads: per side, a flag, then the link's Ethernet channel and two
// semaphore ids.
constexpr uint32_t kFabricConnectionWords = 8;
// The words of one ttnn::ccl::get_forward_backward_line_mcast_configuration route.
constexpr uint32_t kRouteWords = 6;

// The forwarder run args that differ between chips: ring index, routes, and the connections of each forwarder.
KernelRunArgs chip_run_args(
    const DitFusedDistributedRmsnormParams& args,
    const Tensor& input_tensor,
    const ttnn::MeshCoordinate& coord,
    const std::vector<CoreCoord>& forwarder_cores) {
    auto* mesh_device = input_tensor.device();
    const uint32_t device_index =
        ttnn::ccl::get_linearized_index_from_physical_coord(input_tensor, coord, args.cluster_axis);
    // Empty past the ends of a line.
    const auto forward_coord = ttnn::ccl::get_physical_neighbor_from_physical_coord(
        input_tensor, coord, /*offset=*/1, args.topology, args.cluster_axis);
    const auto backward_coord = ttnn::ccl::get_physical_neighbor_from_physical_coord(
        input_tensor, coord, /*offset=*/-1, args.topology, args.cluster_axis);

    uint32_t num_targets_forward = 0;
    uint32_t num_targets_backward = 0;
    if (args.topology == ttnn::ccl::Topology::Linear) {
        ttnn::ccl::LineTopology line_topology(args.ring_size, device_index);
        num_targets_forward = line_topology.get_distance_to_end_of_line(ttnn::ccl::LineDirection::FORWARD);
        num_targets_backward = line_topology.get_distance_to_end_of_line(ttnn::ccl::LineDirection::BACKWARD);
    } else if (args.topology == ttnn::ccl::Topology::Ring) {
        num_targets_forward = tt::div_up(args.ring_size - 1, 2);
        num_targets_backward = args.ring_size - 1 - num_targets_forward;
        if (device_index % 2 == 0) {
            std::swap(num_targets_forward, num_targets_backward);
        }
    }
    const auto [forward_route, backward_route] = ttnn::ccl::get_forward_backward_line_mcast_configuration(
        coord, forward_coord, backward_coord, num_targets_forward, num_targets_backward, mesh_device);

    KernelRunArgs run_args{.kernel = KernelSpecName{"forwarder"}};
    run_args.common_runtime_arg_values = {{"my_device_index", device_index}};
    run_args.common_runtime_array_arg_values = {
        {"forward_route", std::vector<uint32_t>(forward_route.begin(), forward_route.end())},
        {"backward_route", std::vector<uint32_t>(backward_route.begin(), backward_route.end())},
    };

    // Each forwarder's connections are on its own routing plane: forwarder f uses link f.
    const auto self = mesh_device->get_fabric_node_id(coord);
    for (uint32_t f = 0; f < forwarder_cores.size(); f++) {
        const auto& core = forwarder_cores[f];
        std::vector<uint32_t> words;
        for (const auto& neighbor : {forward_coord, backward_coord}) {
            words.push_back(neighbor.has_value() ? 1u : 0u);
            if (neighbor.has_value()) {
                // Allocates its semaphores in this descriptor, which is dropped: the kernel puts in the ids of the
                // program's own ones.
                ProgramDescriptor unused;
                tt::tt_fabric::append_fabric_connection_rt_args(
                    *mesh_device,
                    self,
                    mesh_device->get_fabric_node_id(*neighbor),
                    /*link_idx=*/f,
                    unused,
                    core,
                    words);
            }
        }
        TT_FATAL(
            words.size() <= kFabricConnectionWords,
            "A forwarder's fabric connections take {} words, expected at most {}",
            words.size(),
            kFabricConnectionWords);
        words.resize(kFabricConnectionWords, 0u);
        run_args.runtime_array_arg_values["fabric_connections"][core] = words;
    }
    return run_args;
}

// The program of every chip. The forwarder's per-chip run args are those of `mesh_coordinate`.
std::pair<ProgramSpec, ProgramRunArgs> build_program(
    const DitFusedDistributedRmsnormParams& args,
    const ttnn::MeshCoordinate& mesh_coordinate,
    const DitFusedDistributedRmsnormInputs& tensor_args,
    std::vector<Tensor>& tensor_return_value,
    const std::vector<GlobalSemaphore>& global_semaphores) {
    const auto& input_tensor = tensor_args.input;
    const auto& weight = tensor_args.weight;
    const auto& bias = tensor_args.bias;
    const auto& rope_cos = tensor_args.rope_cos;
    const auto& tile_row_map = tensor_args.affine_tile_row_map;
    const bool use_tile_row_map = tile_row_map.has_value();

    const auto& input_shape = input_tensor.padded_shape();
    const uint32_t W = input_shape[-1];                            // hidden dim per device
    const uint32_t folded_H = input_tensor.physical_volume() / W;  // total seq rows
    const uint32_t num_tile_cols = W / TILE_WIDTH;
    const uint32_t num_tile_rows = folded_H / TILE_HEIGHT;

    const uint32_t num_heads_per_device = args.num_heads_per_device;
    const uint32_t head_dim = W / num_heads_per_device;
    const uint32_t head_dim_tiles = head_dim / TILE_WIDTH;

    const bool has_weight = weight.has_value();
    const bool has_bias = bias.has_value();
    // Per-token weight/bias: shape [N, H] (or [B,1,N,H]) instead of broadcast
    // [1, H]. Detected by checking the second-to-last logical dim — broadcast
    // weight has 1 there. When set, the reader reads per-row tiles using
    // a full-page noc.async_read (4 KB/tile) and compute uses mul_tiles instead
    // of mul_tiles_bcast_rows.
    const bool per_token_weight = has_weight && (weight->logical_shape()[-2] > 1);
    const bool per_token_bias = has_bias && (bias->logical_shape()[-2] > 1);
    // Per-batch (adaLN) weight/bias: shape [batch, 1, H] — broadcast over seq (logical[-2]==1,
    // so NOT per-token) but distinct per batch. Detected by the affine tensor spanning `batch`
    // padded tile-rows (broadcast [1,1,H] spans exactly 1). weight_cb / bias_cb hold ONE row
    // (num_tile_cols); the reader STREAMS each output row's batch slice into them per row (batch
    // index wbatch = global_tile_row / rows_per_batch_tiles), so compute consumes per row with no
    // batch offset of its own — same as per-token. batch>1 is only reachable with
    // num_heads_per_device==1 (validated in the device op).
    const uint32_t batch = std::max<uint32_t>(1u, input_tensor.logical_shape()[1]);
    auto affine_tile_rows = [](const Tensor& t) -> uint32_t {
        return (t.physical_volume() / t.padded_shape()[-1]) / TILE_HEIGHT;  // padded tile-rows spanned
    };
    const bool per_batch_weight =
        has_weight && !per_token_weight && batch > 1 && affine_tile_rows(*weight) == batch;
    const bool per_batch_bias = has_bias && !per_token_bias && batch > 1 && affine_tile_rows(*bias) == batch;
    // Broadcast reader read count: 1 row for true-broadcast, `batch` rows for per-batch adaLN.
    // Broadcast bulk-read count is one row (num_tile_cols): only TRUE broadcast [1,1,H] uses the
    // one-shot resident read. per-batch adaLN now streams its per-row batch slice (like per-token),
    // so it does NOT bulk-read all batches here.
    const uint32_t weight_bcast_tiles = num_tile_cols;
    const uint32_t bias_bcast_tiles = num_tile_cols;
    const bool fuse_rope = fuses_rope(tensor_args);

    // Per-head RoPE: cos/sin shape[1] == num_heads_per_device gives each head
    // its own cos/sin block. shape[1] == 1 means broadcast (current default).
    // The reader derives the cos/sin seq length in tiles (its per-head stride) from the
    // runtime row count: validate pins the table's seq dim to the input's N.
    const bool per_head_rope = fuse_rope && (rope_cos->logical_shape()[1] == num_heads_per_device);
    // Per-row RoPE push count: num_tile_cols for per-head (all heads' cos for
    // this row, packed contiguously), head_dim_tiles for broadcast.
    const uint32_t rope_tiles_per_row = per_head_rope ? num_tile_cols : head_dim_tiles;
    // Batched RoPE: cos/sin dim0 is 1 (broadcast the same RoPE to every input batch) or `batch`
    // (per-batch cos/sin). The reader indexes cos/sin by the within-batch seq row plus a per-batch
    // offset of one batch's whole cos/sin block; 0 for the broadcast case.
    const bool rope_per_batch = fuse_rope && batch > 1 && (rope_cos->logical_shape()[0] == batch);

    auto* mesh_device = input_tensor.device();

    // ------------------------------------------------------------------------
    // Core allocation
    // ------------------------------------------------------------------------
    // compute_sizing owns the worker / forwarder split and the stats geometry, so the program
    // and the stats-buffer spec agree on it. Both are laid out for the row capacity, so the
    // program is the same for every row count up to it.
    //   is_tp_1 (ring==1 or per_head_norm): no AG, no fabric, drain-only writer, one worker
    //     per tile-row up to the whole grid.
    //   AG path (use_mux): workers capped at the core budget (grid − forwarders), plus one
    //     coalescing forwarder core per independent routing plane (num_forwarders =
    //     min(num_links, num_workers)). Each forwarder owns a contiguous worker group and holds
    //     the fwd+bwd fabric connections for its link.
    const DitFusedDistributedRmsnormSizing sizing = compute_sizing(args, input_tensor);
    const bool is_tp_1 = sizing.is_tp_1;
    const bool use_mux = sizing.use_mux;
    const uint32_t num_workers = sizing.num_workers;
    const uint32_t num_forwarders = sizing.num_forwarders;
    // 128 B sticks for RMS (1 stat/token), 256 B for LayerNorm (mean, M2).
    const uint32_t stick_bytes = sizing.stick_bytes;
    const uint32_t stats_per_token = sizing.stats_per_token;

    MeshDevice* device = input_tensor.device();
    const auto grid_size = device->compute_with_storage_grid_size();
    const auto core_grid = CoreRange({0, 0}, {grid_size.x - 1, grid_size.y - 1});
    const uint32_t max_cores = core_grid.size();
    const uint32_t total_cores_needed = num_workers + num_forwarders;
    TT_FATAL(
        total_cores_needed <= max_cores,
        "dit_fused_distributed_rmsnorm needs {} cores ({} workers + {} forwarders) but only {} available",
        total_cores_needed,
        num_workers,
        num_forwarders,
        max_cores);

    const uint32_t workers_per_forwarder = use_mux ? tt::div_up(num_workers, num_forwarders) : num_workers;

    // [worker_0..N-1, forwarder_0..F-1] on the device grid (row-major).
    std::vector<CoreCoord> worker_cores;
    worker_cores.reserve(num_workers);
    for (uint32_t w = 0; w < num_workers; w++) {
        worker_cores.push_back(placed_core(grid_size, w));
    }
    const std::vector<CoreCoord> forwarder_cores = forwarder_cores_of(input_tensor, sizing);

    CoreRangeSet worker_core_set;
    for (const auto& c : worker_cores) {
        worker_core_set = worker_core_set.merge(CoreRangeSet({CoreRange(c, c)}));
    }
    CoreRangeSet forwarder_core_set;
    for (const auto& c : forwarder_cores) {
        forwarder_core_set = forwarder_core_set.merge(CoreRangeSet({CoreRange(c, c)}));
    }

    // Partition helpers: worker w -> forwarder (w / wpf), slot (w % wpf). The contiguous tile-row
    // split is derived on device from the runtime row count (runtime_length.hpp).
    auto worker_forwarder = [&](uint32_t w) -> uint32_t { return use_mux ? (w / workers_per_forwarder) : 0u; };
    auto worker_slot = [&](uint32_t w) -> uint32_t { return use_mux ? (w % workers_per_forwarder) : 0u; };

    // The compute kernel processes one tile-row at a time (a sweep over chunk 1-4 showed
    // chunk=1 best-or-tied everywhere: fabric/AG is only ~2us exposed so bigger chunks buy
    // no amortization, and chunk>1 was ~10% slower on the large shapes). So chunk is fixed
    // at 1 and is no longer a compute-kernel arg; kept as a local for the CB/AG-page sizing
    // below (which is trivially per-row). num_chunks_per_device (below) = the AG page count.
    const uint32_t chunk_size_rows = 1u;

    // ------------------------------------------------------------------------
    // Compute kernel config + dtype/format setup
    // ------------------------------------------------------------------------
    const auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(device->arch(), args.compute_kernel_config);
    const uint32_t dst_reg_count = get_dest_reg_count(args.compute_kernel_config);
    const uint32_t block_size = dst_reg_count;

    const tt::DataFormat input_format = datatype_to_dataformat_converter(input_tensor.dtype());
    const DataType output_dtype = args.dtype.value_or(input_tensor.dtype());
    const tt::DataFormat output_format = datatype_to_dataformat_converter(output_dtype);
    const tt::DataFormat fp32_format = tt::DataFormat::Float32;
    const tt::DataFormat bf16_format = tt::DataFormat::Float16_b;

    const uint32_t input_tile_size = tt::tile_size(input_format);
    const uint32_t output_tile_size = tt::tile_size(output_format);
    const uint32_t fp32_tile_size = tt::tile_size(fp32_format);
    const uint32_t bf16_tile_size = tt::tile_size(bf16_format);

    // intermediate/rotated CBs are fp32 when fp32_dest_acc_en (full precision
    // across post sub-phases), bf16 otherwise. Needed both for the streaming
    // decision (below) and the CB allocation (further down).
    const tt::DataFormat intermediate_format = fp32_dest_acc_en ? fp32_format : bf16_format;
    const uint32_t intermediate_tile_size = tt::tile_size(intermediate_format);

    // Welford reciprocal LUT (LayerNorm only): a caller-provided fp32 [.., reduce_width]
    // DRAM tensor of [1/1..1/reduce_width]. The reader NoC-reads it once into a CB so the
    // Welford LLK does an array load instead of a soft-float 1/(N+1) per sample (PRE is
    // ~90% of LN compute; the division is ~15-30% of PRE). Absent -> runtime-division
    // fallback. reduce_width == feat_local == num_tile_cols * 32; the LUT is one row-major
    // page of reduce_width * sizeof(float) bytes (== num_tile_cols * 128). Defined here
    // (before the streaming decision) so its resident CB cost is accounted for.
    const bool is_layernorm = (args.norm_type == DitFusedNormType::LAYERNORM);
    const bool use_recip_lut = uses_recip_lut(args, tensor_args);
    const uint32_t recip_lut_bytes = num_tile_cols * 128u;
    // Per-batch adaLN's tile-offset indexing is only wired into the LayerNorm compute kernel
    // (the RMS kernel ignores CT 41/42/43 and would silently apply batch-0's weight to all
    // batches). Reject a per-batch affine tensor on the RMS path up front.
    TT_FATAL(
        !(per_batch_weight || per_batch_bias) || is_layernorm,
        "Per-batch (adaLN) weight/bias ([batch,1,H]) is only supported on the LayerNorm path");

    // weight/bias CB formats follow the tensor dtype (bf16 or fp32). Computed here (before the
    // L1 decisions) so the resident-budget estimates count the true CB byte size for fp32 affine.
    const tt::DataFormat weight_format = has_weight ? datatype_to_dataformat_converter(weight->dtype()) : bf16_format;
    const tt::DataFormat bias_format = has_bias ? datatype_to_dataformat_converter(bias->dtype()) : bf16_format;
    const uint32_t weight_tile_sz = tt::tile_size(weight_format);
    const uint32_t bias_tile_sz = tt::tile_size(bias_format);
    // welford_zero_cb (LayerNorm warm-row accumulator reset): 2 resident fp32 tiles, always present
    // for LN. Counted in the resident budget so wide LN shards correctly choose block-major.
    const uint32_t welford_zero_bytes = is_layernorm ? 2u * fp32_tile_size : 0u;
    const uint32_t tile_row_map_bytes =
        use_tile_row_map ? tile_row_map_cb_bytes(*tile_row_map, sizing.capacity_tile_rows) : 0u;

    // Streaming low-L1 fallback: when the resident input_cb + row-sized
    // intermediate/rotated/output CBs would overflow L1, stream input_cb in
    // block_size chunks for PRE + a POST re-read pass instead. See
    // decide_streaming_low_l1() for the budget heuristic.
    const bool streaming_input = decide_streaming_low_l1(
        num_tile_cols,
        block_size,
        chunk_size_rows,
        input_tile_size,
        intermediate_tile_size,
        output_tile_size,
        has_weight,
        weight_tile_sz,
        args.per_head_norm,
        (use_recip_lut ? recip_lut_bytes : 0u) + welford_zero_bytes + tile_row_map_bytes);
    // Block-major POST: even input-streaming leaves intermediate/rotated/output
    // whole-row, which overflows L1 on wide low-TP shards. When so, shrink those
    // CBs to block-local + run the fused per-block POST. Margin below l1_size_per_core
    // covers the ~72 KB firmware/kernel-config reserve plus slack.
    //
    // Two flavors:
    //  - whole-row norm: needs input STREAMING (the POST re-reads input pass 1), so it
    //    only engages when decide_streaming_low_l1 already chose to stream.
    //  - per_head_norm: keeps input RESIDENT and runs a HEAD-MAJOR POST (each head's
    //    head_dim_tiles cols fully processed: per-head 1/rms -> affine -> rope ->
    //    output, head-local CBs). No streaming needed (input stays resident through
    //    PRE+POST), so it engages on per_head_norm directly. per_head_norm forces
    //    is_tp_1, so there's no fabric/AG ordering to worry about.
    // Welford LayerNorm runs a dedicated compute kernel. Wide shards use the same
    // streaming-input (Welford PRE re-reads the row) + block-major POST machinery
    // as RMS; the reader's defer_input (block_major && is_tp_1 && streaming) keeps
    // the no-AG path from deadlocking. per_head_norm LayerNorm is not supported.
    if (is_layernorm) {
        TT_FATAL(!args.per_head_norm, "LayerNorm does not support per_head_norm (block-major head-major path)");
    }
    // is_layernorm / use_recip_lut / recip_lut_bytes are defined above (before the
    // streaming decision, so the recip CB's resident cost is accounted for there).
    uint64_t l1_cap_bytes = static_cast<uint64_t>(device->l1_size_per_core()) - 112640ull;
    if (use_recip_lut) {
        // Account for the resident recip CB so the block-major decision still fits L1.
        l1_cap_bytes -= recip_lut_bytes;
    }
    // welford_zero_cb is resident for LN regardless of layout; reserve it from the cap too.
    l1_cap_bytes -= welford_zero_bytes;
    l1_cap_bytes -= tile_row_map_bytes;
    // weight/bias CB tile counts — MUST match the add_dfb sizing below. All modes hold ONE
    // row (num_tile_cols): broadcast resident, per-token / per-batch streamed per row.
    const uint32_t weight_cb_tiles_est = has_weight ? num_tile_cols : 0u;
    const uint32_t bias_cb_tiles_est = has_bias ? num_tile_cols : 0u;
    const bool overflows_resident_post = decide_block_major_post(
        num_tile_cols,
        block_size,
        intermediate_tile_size,
        output_tile_size,
        has_weight,
        has_bias,
        weight_tile_sz,
        bias_tile_sz,
        weight_cb_tiles_est,
        bias_cb_tiles_est,
        fuse_rope,
        is_layernorm,
        args.per_head_norm,
        input_tile_size,
        l1_cap_bytes);
    // When the resident POST overflows, the whole-row path MUST stream (block-major
    // re-reads input pass 1), so force streaming even if the input alone would fit
    // (decide_streaming_low_l1 false). Then block-major engages on the overflow.
    // The recip CB (reduce_width*4 B) pushes a borderline-resident AG LayerNorm shard
    // (e.g. LTX TP2 at 64 tiles, only ~6.7 KB resident headroom) over L1. The resident-fit
    // heuristics account exactly for the big CBs (input/intermediate/output/weight/bias/recip/
    // welford_zero) but still lump the small AG stats/packet CBs into a calibrated constant
    // (~100 KB), so neither catches the ~1.5 KB recip overflow. Force the streaming +
    // block-major layout for wide-ish AG LN-with-recip
    // shards: block-major makes the whole-row POST CBs block-local, freeing far more than
    // the recip CB costs. The 56-tile threshold keeps the smaller AG configs resident
    // (WAN TP4=40, FLUX TP2=48 fit the recip CB) while catching LTX TP2 (64).
    const bool force_recip_stream = use_recip_lut && use_mux && (num_tile_cols >= 56u);
    const bool streaming_low_l1 =
        streaming_input || force_recip_stream || (overflows_resident_post && !args.per_head_norm);
    // INVARIANT: streamed input REQUIRES a block-major POST. When streaming_low_l1 is set the
    // input_cb is block-sized and the reader pushes the row block-by-block; the resident POST
    // instead reads input_cb[col] across the WHOLE row, which for a block-sized CB wraps the ring
    // and reads stale tiles -> garbage (PCC~0). So for the non-per_head path block_major_post must
    // track streaming_low_l1 exactly. The old form `(overflows || force_recip) && streaming_low_l1`
    // dropped block-major when streaming was triggered by decide_streaming_low_l1 alone
    // (streaming_input) while decide_block_major_post said the POST fit resident — the two use
    // different L1 budgets (hardcoded 1.5 MB vs the arch L1 cap), so they disagree on Blackhole
    // (larger L1) for wide no-affine shards (dim=3072 -> 96 tile-cols, no weight/bias to tip
    // decide_block_major_post over), landing in the broken streamed-input + resident-POST combo.
    // streaming_low_l1 already implies num_tile_cols % block_size == 0 (the guard below), so
    // block-major's divisibility requirement is satisfied. per_head_norm keeps its own layout.
    const bool block_major_post =
        args.per_head_norm ? (overflows_resident_post || force_recip_stream) : streaming_low_l1;
    // TP>1 wide (streaming input 2-pass + block-major POST + fabric AG) uses the
    // reader's SPLIT input schedule: the PRE pass is read first so the local stats /
    // ring gather start ASAP, then the side inputs, then the POST re-read pass (weight
    // now resident before the block-major POST consumes it). This avoids the
    // reader<->compute deadlock without delaying the AG. Applies to RMS and LayerNorm.
    // Clamp to a single resident row for (a) per-head RoPE — its cos/sin CBs are
    // chunk*num_tile_cols fp32 tiles (overflow L1 at feat>=1024) and the compute
    // deadlocks at chunk>=2 with many rows; and (b) the streaming-low-L1 path,
    // which only supports one resident row. compute_sizing applies the SAME clamp
    // so the caller's stats buffer (window/pages) matches. feat-2048 per-head RoPE
    // still can't fit even one row -> clean compile-time CB-alloc OOM (needs
    // cos/sin streaming, a separate change), NOT a hang.
    TT_FATAL(
        !streaming_low_l1 || (num_tile_cols % block_size == 0),
        "dit_fused_distributed_rmsnorm streaming low-L1 path requires num_tile_cols ({}) divisible by block_size "
        "({})",
        num_tile_cols,
        block_size);
    // The resident LayerNorm POST now clamps its sub-phases to the per-block tail count,
    // so non-divisible num_tile_cols is supported there (e.g. SD3.5: dim 2432 -> 38/19
    // tile-cols at TP2/TP4). The block-major LayerNorm POST, however, streams input and
    // its PRE waits input_cb.wait_front(block_size) per block — the shared reader
    // pushes only the tail count on the last block, so a non-divisible width would hang
    // that path. block-major LN needs num_tile_cols wide enough to stream (>=56) and is
    // only reached by divisible shapes today; keep a fail-fast guard for it until it gets
    // tail handling too.
    TT_FATAL(
        !(is_layernorm && block_major_post) || (num_tile_cols % block_size == 0),
        "dit_fused_distributed block-major LayerNorm requires num_tile_cols ({}) divisible by block_size ({}) "
        "(the block-major streaming POST path has no tail handling yet)",
        num_tile_cols,
        block_size);

    // ------------------------------------------------------------------------
    // Persistent DRAM stats scratch (all-gather path only).
    //
    // The previous design had each worker fabric-mcast stats tiles directly
    // into the remote chip's `stats_gathered_cb` L1 region. That's unsafe
    // across ops: another op on the remote chip could be using that L1 range
    // by the time our packet arrives. With a persistent DRAM buffer, the
    // remote chip's DRAM is the destination — a fixed allocation that's only
    // touched by this op. After AG completes (sem hits ring_size-1 per row)
    // the writer reads the gathered stats from local DRAM into stats_gathered_cb
    // for compute consumption.
    //
    // Layout: [num_workers, chunk_size_rows, ring_size] tiles, fp32.
    //   Worker i, row r, device d → tile_idx = i * chunk × ring + r * ring + d.
    // The buffer is a regular device tensor (allocated by the framework via
    // `create_output_tensors` → `create_device_tensor`). On a MeshDevice that
    // gives a mesh-coherent MeshBuffer allocation: every chip sees the same
    // DRAM address — required so the fabric mcast's NoC address resolves to
    // the matching tile on every remote chip. (A per-chip `tt_metal::CreateBuffer`
    // does NOT give that guarantee on submeshes; that mismatch caused TP=2
    // LINE NaN bugs where fabric mcasts landed at the wrong remote page.)

    // ------------------------------------------------------------------------
    // Dataflow buffers (on worker cores). Names follow the kernels' dfb:: tokens; both compute kernels
    // construct a subset, so every DFB is declared and stubs keep a one-tile size.
    // ------------------------------------------------------------------------
    ProgramSpec spec{.name = "dit_fused_distributed_rmsnorm"};
    const auto add_dfb = [&spec](const char* name, uint32_t entry_size, uint32_t num_entries, tt::DataFormat df) {
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = DFBSpecName{name},
            .entry_size = entry_size,
            .num_entries = num_entries,
            .data_format_metadata = df,
        });
    };

    // Double-buffer input_cb: reader can fill chunk N+1 while compute is in
    // chunk N's post phase. The cumulative wait_front in compute pairs
    // naturally with this — compute uses absolute indices within the
    // current chunk, and pop_front at end of chunk frees that chunk's slots
    // back to the reader.
    //
    // Streaming low-L1: input_cb holds only a handful of block_size-tile blocks
    // (constant in num_tile_cols). The reader streams the row twice — once for
    // PRE, once for the POST re-read — and compute pops each block as it goes,
    // so the CB just needs enough depth for the reader to run a few blocks
    // ahead of compute within each pass.
    const uint32_t chunk_input_tiles = chunk_size_rows * num_tile_cols;
    // Shallower streaming depth on the AG path (use_mux): the per-shard stats +
    // ring-gather + combine CBs consume L1 that the is_tp_1 path doesn't, so a
    // streamed wide TP>1 shard (LayerNorm) would overflow at depth 4. Depth 2 is
    // still double-buffered (reader one block ahead). RMS TP>1 shapes fit resident
    // (never stream), so this only affects wide TP>1 LayerNorm.
    const uint32_t kStreamingInputBlocks = use_mux ? 2u : 4u;
    const uint32_t input_cb_tiles =
        streaming_low_l1 ? (kStreamingInputBlocks * block_size) : (kInputCbChunks * chunk_input_tiles);
    add_dfb("input", input_tile_size, input_cb_tiles, input_format);

    // per_head_norm produces num_heads_per_device stat tiles per row instead
    // of one. is_tp_1 already captures the "no AG needed" path for both
    // ring_size==1 and per_head_norm, so the compute kernel pushes directly
    // into stats_gathered_cb (skipping stats_local). When per_head_norm is on
    // but is_tp_1 path is used we still need stats_gathered_cb sized for the
    // per-head fan-out.
    const uint32_t per_row_stats_count = args.per_head_norm ? args.num_heads_per_device : args.ring_size;
    const uint32_t stats_local_tiles = (args.ring_size > 1 && !args.per_head_norm) ? chunk_size_rows : 1;
    add_dfb("stats_local", fp32_tile_size, stats_local_tiles, fp32_format);
    // Both paths (forwarder AG and is_tp_1) push gathered stats one chunk at a time,
    // so a chunk-sized CB suffices.
    const uint32_t stats_gathered_rows = chunk_size_rows;
    const uint32_t stats_gathered_tiles = stats_gathered_rows * per_row_stats_count;
    add_dfb("stats_gathered", fp32_tile_size, stats_gathered_tiles, fp32_format);

    // Transposed stat CBs on the worker cores. For is_tp_1 these are unused stubs
    // (that path keeps stats in col 0 and reduces locally). chunk==1 so local is
    // stats_per_token (1 RMS sum-sq, 2 LayerNorm mean+var); gathered is
    // stats_per_token * ring_size (the per-device partials to merge).
    add_dfb("stats_transposed_local", fp32_tile_size, stats_per_token, fp32_format);
    add_dfb("stats_transposed_gathered", fp32_tile_size, use_mux ? args.ring_size * stats_per_token : 1u, fp32_format);
    uint32_t unit_packet_bytes = 0u;
    if (use_mux) {
        // Coalesced fabric packet: a scratchpad at the same L1 address on every worker + forwarder
        // core (a worker writes its 128 B stick into its forwarder's copy at this same address; the
        // forwarder reads its own). One packet == sticks_per_packet * 128 B, two of them (r%2).
        const uint32_t sticks_per_packet =
            std::max<uint32_t>(1u, tt::tt_fabric::get_tt_fabric_max_payload_size_bytes() / stick_bytes);
        unit_packet_bytes = sticks_per_packet * stick_bytes;
        TT_FATAL(
            sticks_per_packet >= workers_per_forwarder,
            "dit_fused_distributed_rmsnorm: fabric packet holds {} sticks but a forwarder group has {} workers",
            sticks_per_packet,
            workers_per_forwarder);
    }

    // Per-token weight/bias is per-row: weight_cb holds chunk_size_rows
    // worth of weight tiles (one row's slice at a time), popped per row by
    // compute. Broadcast weight/bias holds a single row's worth, retained
    // across the whole worker. has_bias is implied by has_weight.
    // weight/bias CBs use the tensor's own dtype (bf16 or fp32) — fp32 affine keeps the
    // modulation precision adaLN needs; the reader derives its face-row stride from the
    // CB tile size, the compute reconfigs the FPU operand format, so no kernel change needed.
    // weight_cb / bias_cb hold ONE row's worth (num_tile_cols) for every mode:
    //  - broadcast [1,1,H]: the single row, resident (never popped).
    //  - per-token [.,N,H]: this row's slice, re-pushed + popped per row.
    //  - per-batch [batch,1,H] adaLN: this row's batch slice (face-row broadcast), re-pushed +
    //    popped per row (streamed, not all-batches-resident) — so a wide per-batch shard fits L1
    //    at TP=1 (the full unsharded width) instead of holding batch*num_tile_cols tiles.
    const uint32_t weight_cb_tiles = has_weight ? num_tile_cols : 1;
    add_dfb("weight", weight_tile_sz, weight_cb_tiles, weight_format);
    const uint32_t bias_cb_tiles = has_bias ? num_tile_cols : 1;
    add_dfb("bias", bias_tile_sz, bias_cb_tiles, bias_format);
    // Recip LUT: one contiguous page of reduce_width fp32 (== recip_lut_bytes). A 4 B
    // stub when unused (the reader/compute gate on use_recip and never touch it).
    add_dfb("recip_lut", use_recip_lut ? recip_lut_bytes : 4u, 1u, fp32_format);

    // Zeroed welford-state scratch (LayerNorm only): 2 fp32 tiles (mean, M2). 1-tile stub otherwise.
    add_dfb("welford_zero", fp32_tile_size, is_layernorm ? 2u : 1u, fp32_format);
    add_dfb("reduce_scalar_sum", fp32_tile_size, 1, fp32_format);
    add_dfb("reduce_scalar_avg", fp32_tile_size, 1, fp32_format);
    add_dfb("epsilon", bf16_tile_size, 1, bf16_format);
    add_dfb("reduce_result", fp32_tile_size, 1, fp32_format);
    add_dfb("pre_intermediate", fp32_tile_size, 1, fp32_format);
    add_dfb("transformation_mat", bf16_tile_size, 1, bf16_format);

    // Block-major POST: fuse the matmul + RoPE finalize per block so
    // rotated_input_cb is block-local instead of whole-row (set below once the
    // streamed rope CB size is known). Off unless the resident POST overflows L1.
    bool fuse_mm_rope = false;
    if (fuse_rope) {
        // Size rope CBs to hold a whole chunk's worth — reader pushes
        // rope_tiles_per_row per row eagerly, compute pops them only at end
        // of each row in post phase. Without chunk-sized buffering the reader
        // blocks at row 1 and chunk_size_rows>1 input never fully arrives.
        // For per-head RoPE, rope_tiles_per_row = num_tile_cols
        // (num_heads_per_device * head_dim_tiles); for the broadcast default
        // it's just head_dim_tiles.
        //
        // Size the cos/sin CBs to match the actual cos/sin tensor dtype rather
        // than assuming fp32. LTX feeds bf16 cos/sin (its standalone RoPE op is
        // all-bf16); accepting bf16 here halves the rope-table DRAM reads and L1
        // footprint. The reader derives tile bytes from rope_cos_cb.get_tile_size()
        // and the compute reconfigs the unpacker via reconfig_data_format(), so
        // both follow this format automatically.
        const tt::DataFormat rope_format = datatype_to_dataformat_converter(rope_cos->dtype());
        const uint32_t rope_tile_size = tt::tile_size(rope_format);
        const uint32_t rope_resident_tiles = chunk_size_rows * rope_tiles_per_row;
        // Decide block-major POST FIRST, using the RESIDENT (whole-row) cos/sin + rotated
        // footprint — so we only leave the fast resident layout when it would actually
        // overflow L1 (TP=2 feat-2048). All TP=4 per-head shards fit, so they stay resident.
        fuse_mm_rope = per_head_rope && post_rotated_overflows_l1(
                                            num_tile_cols,
                                            block_size,
                                            input_tile_size,
                                            intermediate_tile_size,
                                            output_tile_size,
                                            rope_resident_tiles,
                                            rope_tile_size,
                                            has_weight);
        // Stream per-head cos/sin (cap the CB at a few block_size groups, compute pops
        // per block) ONLY in the block-major path — that's where we need the L1 back.
        // The resident path keeps the WHOLE-ROW cos/sin so it isn't slowed (a shrunk
        // cos/sin CB regressed TP=4 video self-attn ~10-27% by starving prefetch).
        // Block-major POST consumes cos/sin RESIDENT (the reader pushes the whole
        // row's cos/sin before the deferred POST input re-read pass), so never
        // stream them when block_major_post — keep the whole-row resident size.
        const uint32_t rope_cb_tiles = (per_head_rope && fuse_mm_rope && !block_major_post)
                                           ? std::min(rope_resident_tiles, kRopeStreamBlocks * block_size)
                                           : rope_resident_tiles;
        add_dfb("rope_cos", rope_tile_size, rope_cb_tiles, rope_format);
        add_dfb("rope_sin", rope_tile_size, rope_cb_tiles, rope_format);
    } else {
        add_dfb("rope_cos", fp32_tile_size, 1, fp32_format);
        add_dfb("rope_sin", fp32_tile_size, 1, fp32_format);
    }

    // intermediate_cb and rotated_input_cb are compute-only (producer and
    // consumer are the same TRISC pipeline within the post phase). The post phase
    // is sub-phase-major — it runs each sub-phase (mul-rms, weight, matmul,
    // cos-mul, sin-mul, add) across ALL col-blocks before moving to the next, so
    // these CBs must hold a full row between sub-phases.
    // The pack always pushes block_size tiles (LLK packer requirement) even
    // when only `tiles_in_block = num_tile_cols % block_size` are valid, so
    // we round the CB size UP to a multiple of block_size.
    //
    // Format mirrors composite's rmsnorm_post_allgather: FP32 when
    // fp32_dest_acc_en is on (preserves full precision across sub-phases),
    // bf16 otherwise. With bf16 here, every sub-phase output gets rounded
    // to 8 mantissa bits — composite-vs-fused diverges noticeably when the
    // input distribution has high variance (e.g. matmul-output values).
    // Block-major POST collapses intermediate_cb to O(block_size) (double-buffered)
    // so wide low-TP shards fit L1; the resident/input-streaming paths keep the
    // whole (padded) row for sub-phase-major handoff.
    const uint32_t intermediate_cb_tiles =
        block_major_post ? (2u * block_size) : (tt::div_up(num_tile_cols, block_size) * block_size);
    add_dfb("intermediate", intermediate_tile_size, intermediate_cb_tiles, intermediate_format);
    // Block-major POST fuses matmul+rope per block, so rotated_input_cb only needs
    // to hold a block (double-buffered for matmul->rope pipelining) instead of a
    // whole row — this is what reclaims the L1 for wide per-head shards. The
    // resident sub-phase-major path (everything else) keeps the whole-row buffer.
    const uint32_t rotated_cb_tiles = fuse_mm_rope ? (2u * block_size) : intermediate_cb_tiles;
    add_dfb("rotated_input", intermediate_tile_size, rotated_cb_tiles, intermediate_format);
    // output_cb sized to 2 full padded rows so the writer can deep-drain a
    // whole row under ONE noc.async_writes_flushed() (instead of flushing every
    // block_size=2 tiles) while compute produces the next row. The shallow
    // 4-tile CB capped write concurrency at block_size, leaving the output
    // drain at ~22% of POST as back-pressure (P_ADD's 5.9× core-to-core spread
    // = shared DRAM-write contention). A row-deep CB lets writes pipeline at
    // DRAM depth (the writer drains the whole row under one flush).
    const uint32_t output_cb_tiles = 2u * intermediate_cb_tiles;
    add_dfb("output", output_tile_size, output_cb_tiles, output_format);

    // ------------------------------------------------------------------------
    // Kernels: reader, writer and compute on the workers; one forwarder kernel on the forwarder cores.
    // ------------------------------------------------------------------------
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};
    const KernelSpecName FORWARDER{"forwarder"};
    const SemaphoreSpecName ARRIVAL_SEM{"arrival"};
    const SemaphoreSpecName GO_SEM{"go"};
    const ScratchpadSpecName PACKET{"packet"};
    const ScratchpadSpecName TILE_ROW_MAP{"tile_row_map"};
    const GlobalSemaphoreParamName OUT_READY{"out_ready"};

    const uint32_t H_full = W * args.ring_size;
    // Per-head norm reduces over head_dim only, so the AVG scalar divides by
    // head_dim instead of H_full.
    const uint32_t reduce_factor = args.per_head_norm ? (W / args.num_heads_per_device) : H_full;
    // reader input_schedule: WHERE the streaming input passes are read
    // relative to the resident weight/bias/cos pushes that the block-major POST
    // consumes mid-pass. 0=INPUT_FIRST (all input at top: resident, or streaming
    // with a resident POST), 1=DEFER_ALL (side inputs then both passes: is_tp_1
    // block-major — no AG, so delaying PRE is free), 2=SPLIT (PRE pass at top so the
    // local stats / ring gather start ASAP, then side inputs, then the POST pass:
    // the AG (ring>1) block-major path — fixes the deadlock without delaying the AG).
    const uint32_t input_schedule =
        (block_major_post && streaming_low_l1) ? (is_tp_1 ? 1u /*DEFER_ALL*/ : 2u /*SPLIT*/) : 0u /*INPUT_FIRST*/;

    KernelSpec reader_spec{
        .unique_id = READER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/ccl/dit_fused_distributed_rmsnorm/device/kernels/dataflow/"
            "dit_rmsnorm_fused_reader.cpp",
        .compile_time_args =
            {
                {"num_tile_cols", num_tile_cols},
                {"block_size", block_size},
                {"has_weight", static_cast<uint32_t>(has_weight)},
                {"fuse_rope", static_cast<uint32_t>(fuse_rope)},
                {"head_dim_tiles", head_dim_tiles},
                {"per_head_rope", static_cast<uint32_t>(per_head_rope)},
                {"num_workers", num_workers},
                {"has_bias", static_cast<uint32_t>(has_bias)},
                {"per_token_weight", static_cast<uint32_t>(per_token_weight)},
                {"per_token_bias", static_cast<uint32_t>(per_token_bias)},
                {"streaming_low_l1", static_cast<uint32_t>(streaming_low_l1)},
                {"input_schedule", input_schedule},
                {"use_recip_lut", static_cast<uint32_t>(use_recip_lut)},
                {"weight_bcast_tiles", weight_bcast_tiles},
                {"bias_bcast_tiles", bias_bcast_tiles},
                {"rope_per_batch", static_cast<uint32_t>(rope_per_batch)},
                {"per_batch_weight", static_cast<uint32_t>(per_batch_weight)},
                {"per_batch_bias", static_cast<uint32_t>(per_batch_bias)},
                {"batch", batch},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"worker_index"}, .common_runtime_arg_names = {"num_tile_rows"}},
        .hw_config = ttnn::create_reader_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    };
    if (use_tile_row_map) {
        reader_spec.compiler_options.defines["AFFINE_TILE_ROW_MAP"] = "1";
        reader_spec.scratchpad_bindings.push_back(
            ScratchpadBinding{.scratchpad_spec_name = TILE_ROW_MAP, .accessor_name = "tile_row_map"});
        spec.scratchpads.push_back(ScratchpadSpec{.unique_id = TILE_ROW_MAP, .size_per_node = tile_row_map_bytes});
    }

    // The writer fills compute's scalar DFBs and drains the output: the drain-only writer on the local
    // path, the worker writer (stick to the forwarder, gathered stats back from DRAM) on the all-gather path.
    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = use_mux ? "ttnn/cpp/ttnn/operations/experimental/ccl/dit_fused_distributed_rmsnorm/device/kernels/"
                            "dataflow/dit_rmsnorm_fused_worker_writer.cpp"
                          : "ttnn/cpp/ttnn/operations/experimental/ccl/dit_fused_distributed_rmsnorm/device/kernels/"
                            "dataflow/dit_rmsnorm_fused_writer.cpp",
        .compile_time_args =
            {
                {"num_tile_cols", num_tile_cols},
                {"block_size", block_size},
                {"head_dim_tiles", head_dim_tiles},
                {"num_workers", num_workers},
                {"reduce_factor", reduce_factor},
                {"eps_bits", std::bit_cast<uint32_t>(args.epsilon)},
                {"fuse_rope", static_cast<uint32_t>(fuse_rope)},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"worker_index"}, .common_runtime_arg_names = {"num_tile_rows"}},
        .hw_config = ttnn::create_writer_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    };
    if (use_mux) {
        writer_spec.compile_time_args["ring_size"] = args.ring_size;
        writer_spec.compile_time_args["num_forwarders"] = num_forwarders;
        writer_spec.compile_time_args["stick_bytes"] = stick_bytes;  // 128 (RMS, 1 stat) or 256 (LayerNorm, mean+M2)
        writer_spec.compile_time_args["packet_bytes"] = unit_packet_bytes;
        for (const char* name : {"fwd_noc_x", "fwd_noc_y", "my_forwarder_index", "my_slot"}) {
            writer_spec.runtime_arg_schema.runtime_arg_names.push_back(name);
        }
        writer_spec.semaphore_bindings = {
            SemaphoreBinding{.semaphore_spec_name = ARRIVAL_SEM, .accessor_name = "arrival"},
            SemaphoreBinding{.semaphore_spec_name = GO_SEM, .accessor_name = "go"},
        };
        writer_spec.scratchpad_bindings.push_back(
            ScratchpadBinding{.scratchpad_spec_name = PACKET, .accessor_name = "packet"});
        writer_spec.tensor_bindings.push_back(
            TensorBinding{.tensor_parameter_name = TensorParamName{"stats_dram"}, .accessor_name = "stats_dram"});
    }

    // fp32 dest accumulation is REQUIRED, unconditionally — not just for fp32
    // input. It is what keeps every internal CB (stats, reduce, intermediate,
    // rotated) at fp32 (intermediate_format above) and the reduce/eps/rsqrt
    // accumulating in fp32 DST. Without it the intermediates silently drop to
    // bf16 (8 mantissa bits) and the sum(x**2) / normalize lose precision (worse
    // for bf16 input than fp32 input, since the unpacker also downcasts through
    // SrcA to TF32). The op's invariant is "inputs/outputs may be bf16 or fp32,
    // internals are always fp32", so we enforce it here regardless of input dtype.
    // (Note: the FPU eltwise path — mul_tiles/add_tiles — still truncates its
    // operands to TF32 ~10 mantissa bits; that floor is inherent to SrcA/SrcB and
    // is NOT lifted by fp32_dest_acc_en or UnpackToDestFp32.)
    TT_FATAL(
        fp32_dest_acc_en,
        "dit_fused_distributed_rmsnorm requires fp32_dest_acc_en=true in the compute kernel config "
        "(internals are always fp32); got fp32_dest_acc_en=false.");

    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source =
            std::string(
                "ttnn/cpp/ttnn/operations/experimental/ccl/dit_fused_distributed_rmsnorm/device/kernels/compute/") +
            (is_layernorm ? "dit_layernorm_fused_compute.cpp" : "dit_rmsnorm_fused_compute.cpp"),
        // A compute kernel with no explicit level built at O3 under the legacy API.
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .compile_time_args =
            {
                {"num_tile_cols", num_tile_cols},
                {"block_size", block_size},
                {"stats_tiles_cols", args.ring_size},
                {"has_weight", static_cast<uint32_t>(has_weight)},
                {"fuse_rope", static_cast<uint32_t>(fuse_rope)},
                {"head_dim_tiles", head_dim_tiles},
                // per_head_norm reduces locally per head (no AG): the compute pushes the num_heads per-row
                // stat tiles straight into stats_gathered (sized for num_heads) and consumes them in POST.
                {"is_tp_1", static_cast<uint32_t>(is_tp_1 ? 1u : 0u)},
                {"packed_ag_enabled", static_cast<uint32_t>(use_mux ? 1u : 0u)},
                {"per_head_rope", static_cast<uint32_t>(per_head_rope)},
                {"has_bias", static_cast<uint32_t>(has_bias)},
                {"per_head_norm", static_cast<uint32_t>(args.per_head_norm ? 1u : 0u)},
                {"num_heads_per_device", args.num_heads_per_device},
                {"per_token_weight", static_cast<uint32_t>(per_token_weight)},
                {"per_token_bias", static_cast<uint32_t>(per_token_bias)},
                // fp32 scalar for the fused +eps in the reduce post-op
                {"eps_bits", std::bit_cast<uint32_t>(args.epsilon)},
                {"streaming_low_l1", static_cast<uint32_t>(streaming_low_l1)},
                // block-major POST: fuse matmul+rope per block (rotated block-local)
                {"fuse_mm_rope", static_cast<uint32_t>(fuse_mm_rope)},
                // full block-major POST (all sub-phases per block; wide low-TP)
                {"block_major_post", static_cast<uint32_t>(block_major_post)},
                // 0=RMS (sum-of-squares), 1=Welford LayerNorm (mean/variance)
                {"norm_type", static_cast<uint32_t>(args.norm_type)},
                {"use_recip_lut", static_cast<uint32_t>(use_recip_lut)},
                // per-batch adaLN: consume + pop weight/bias per row
                {"per_batch_weight", static_cast<uint32_t>(per_batch_weight)},
                {"per_batch_bias", static_cast<uint32_t>(per_batch_bias)},
                // the worker's row range is derived on device from its index and the common row count
                {"num_workers", num_workers},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"worker_index"}, .common_runtime_arg_names = {"num_tile_rows"}},
        .hw_config = ttnn::to_compute_hardware_config(args.compute_kernel_config),
    };

    // DFB roles. Compute-only DFBs (and the transposed-stat DFBs on the local path) are compute self-loops.
    constexpr auto PRODUCER = DFBEndpointType::PRODUCER;
    constexpr auto CONSUMER = DFBEndpointType::CONSUMER;
    const auto bind = [](KernelSpec& kernel, const char* name, DFBEndpointType endpoint_type) {
        kernel.dfb_bindings.push_back(
            DFBBinding{.dfb_spec_name = DFBSpecName{name}, .accessor_name = name, .endpoint_type = endpoint_type});
    };
    for (const char* name : {"input", "weight", "bias", "rope_cos", "rope_sin", "recip_lut"}) {
        bind(reader_spec, name, PRODUCER);
        bind(compute_spec, name, CONSUMER);
    }
    for (const char* name : {"reduce_scalar_sum", "reduce_scalar_avg", "epsilon", "transformation_mat"}) {
        bind(writer_spec, name, PRODUCER);
        bind(compute_spec, name, CONSUMER);
    }
    bind(compute_spec, "output", PRODUCER);
    bind(writer_spec, "output", CONSUMER);
    if (use_mux) {
        bind(compute_spec, "stats_transposed_local", PRODUCER);
        bind(writer_spec, "stats_transposed_local", CONSUMER);
        bind(writer_spec, "stats_transposed_gathered", PRODUCER);
        bind(compute_spec, "stats_transposed_gathered", CONSUMER);
    }
    for (const char* name :
         {"stats_local",
          "stats_gathered",
          "reduce_result",
          "intermediate",
          "pre_intermediate",
          "rotated_input",
          "welford_zero"}) {
        bind(compute_spec, name, PRODUCER);
        bind(compute_spec, name, CONSUMER);
    }
    if (!use_mux) {
        for (const char* name : {"stats_transposed_local", "stats_transposed_gathered"}) {
            bind(compute_spec, name, PRODUCER);
            bind(compute_spec, name, CONSUMER);
        }
    }
    // Metal 2.0 requires the unpack mode of every Float32 DFB compute consumes under fp32 DEST: the
    // default (unpack to SrcA/B), as the legacy kernel had.
    {
        auto& compute_hw = std::get<ComputeHardwareConfig>(compute_spec.hw_config);
        for (const auto& binding : compute_spec.dfb_bindings) {
            if (binding.endpoint_type != CONSUMER) {
                continue;
            }
            const auto dfb = std::find_if(
                spec.dataflow_buffers.begin(), spec.dataflow_buffers.end(), [&](const DataflowBufferSpec& d) {
                    return d.unique_id == binding.dfb_spec_name;
                });
            if (dfb->data_format_metadata == tt::DataFormat::Float32) {
                compute_hw.unpack_modes[binding.dfb_spec_name] = UnpackMode::UnpackToSrc;
            }
        }
    }

    // Tensor bindings; absent weight / bias / RoPE / LUT tensors bind the input in their place (never read).
    const auto bind_tensor = [](KernelSpec& kernel, const char* param, const char* accessor) {
        kernel.tensor_bindings.push_back(
            TensorBinding{.tensor_parameter_name = TensorParamName{param}, .accessor_name = accessor});
    };
    bind_tensor(reader_spec, "input", "input");
    bind_tensor(reader_spec, has_weight ? "weight" : "input", "weight");
    bind_tensor(reader_spec, has_bias ? "bias" : "input", "bias");
    bind_tensor(reader_spec, fuse_rope ? "rope_cos" : "input", "rope_cos");
    bind_tensor(reader_spec, fuse_rope ? "rope_sin" : "input", "rope_sin");
    bind_tensor(reader_spec, use_recip_lut ? "reciprocals" : "input", "reciprocals");
    if (use_tile_row_map) {
        bind_tensor(reader_spec, "affine_tile_row_map", "affine_tile_row_map");
    }
    bind_tensor(writer_spec, "output", "output");
    bind_tensor(writer_spec, fuse_rope ? "transformation_mat" : "input", "transformation_mat");
    ProgramRunArgs run_args;
    for (const auto& [name, mesh_tensor] : program_tensors(args, tensor_args, tensor_return_value)) {
        TensorParameter param{.unique_id = name, .spec = mesh_tensor->tensor_spec()};
        // compute_program_hash keys these without their row count (row_capacity, live rows): a hit may change it.
        // The tile-row map is one row-major page as wide as the map, so its page size varies too; the reader reads
        // only the live entries of page 0.
        if (name.get() == "affine_tile_row_map") {
            param.relaxations = {.dynamic_tensor_shape = true};
        } else if (name.get() != "transformation_mat" && name.get() != "reciprocals") {
            param.relaxations = {.dynamic_tensor_shape = true, .match_page_size = true};
        }
        spec.tensor_parameters.push_back(std::move(param));
        run_args.tensor_args.emplace(name, *mesh_tensor);
    }

    // ------------------------------------------------------------------------
    // Run args: the live tile-row count is a common arg; each worker's per-core args are its static
    // index and forwarder routing.
    // ------------------------------------------------------------------------
    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    KernelRunArgs compute_run_args{.kernel = COMPUTE};
    for (auto* kernel_run_args : {&reader_run_args, &writer_run_args, &compute_run_args}) {
        kernel_run_args->common_runtime_arg_values = {{"num_tile_rows", num_tile_rows}};
    }
    // Virtual (NoC) coords: workers write sticks / inc arrival on their forwarder;
    // forwarders inc the go-sem on their workers.
    std::vector<CoreCoord> forwarder_virtual(num_forwarders);
    for (uint32_t f = 0; f < num_forwarders; f++) {
        forwarder_virtual[f] = mesh_device->worker_core_from_logical_core(forwarder_cores[f]);
    }
    for (uint32_t i = 0; i < num_workers; i++) {
        const auto& core = worker_cores[i];
        AddRuntimeArgsForNode(reader_run_args.runtime_arg_values, core, {{"worker_index", i}});
        AddRuntimeArgsForNode(compute_run_args.runtime_arg_values, core, {{"worker_index", i}});
        AddRuntimeArgsForNode(writer_run_args.runtime_arg_values, core, {{"worker_index", i}});
        if (use_mux) {
            // Forwarder NoC x/y, group index, and slot.
            const uint32_t f = worker_forwarder(i);
            AddRuntimeArgsForNode(
                writer_run_args.runtime_arg_values,
                core,
                {
                    {"fwd_noc_x", static_cast<uint32_t>(forwarder_virtual[f].x)},
                    {"fwd_noc_y", static_cast<uint32_t>(forwarder_virtual[f].y)},
                    {"my_forwarder_index", f},
                    {"my_slot", worker_slot(i)},
                });
        }
    }

    spec.kernels = {reader_spec, writer_spec, compute_spec};
    spec.work_units = {
        WorkUnitSpec{.name = "workers", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = worker_core_set}};
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args), std::move(compute_run_args)};

    // ------------------------------------------------------------------------
    // Forwarders (AG path): one per independent routing plane, each owning a contiguous worker group
    // and the fwd+bwd fabric connections of its link (link_idx = f). Guarded on use_mux: the local
    // path may run on a single device with fabric NOT initialized, where get_fabric_node_id() fails.
    // ------------------------------------------------------------------------
    if (use_mux) {
        // 2D fabric multicasts N hops in one physical direction: the cluster axis must be a straight physical line.
        TT_FATAL(
            !tt::tt_fabric::is_2d_fabric_config(tt::tt_fabric::GetFabricConfig(*mesh_device)) ||
                ttnn::ccl::is_axis_straight(*mesh_device, args.cluster_axis),
            "Fused distributed norm requires a straight physical cluster axis on 2D fabric");

        KernelSpec forwarder_spec{
            .unique_id = FORWARDER,
            .source =
                "ttnn/cpp/ttnn/operations/experimental/ccl/dit_fused_norm_common/kernels/dataflow/"
                "dit_fused_norm_forwarder.cpp",
            // Rounds and present counts come from the common row count, num_workers and workers_per_forwarder.
            .compiler_options = {.defines = {{"DIT_NORM_RUNTIME_ROWS", "1"}, {"DIT_NORM_FABRIC_RUNTIME_ARGS", "1"}}},
            .compile_time_args =
                {
                    {"ring_size", args.ring_size},
                    {"num_forwarders", num_forwarders},
                    {"stick_bytes", stick_bytes},  // 128 (RMS) or 256 (LayerNorm: mean+M2)
                    {"packet_bytes", unit_packet_bytes},
                    {"num_workers", num_workers},
                    {"workers_per_forwarder", workers_per_forwarder},
                    {"page_offset", 0u},
                },
            .runtime_arg_schema =
                {
                    .runtime_arg_names = {"forwarder_index", "group_size"},
                    .common_runtime_arg_names = {"num_tile_rows", "my_device_index"},
                    .runtime_array_args =
                        {
                            {.name = "worker_noc_x", .size = workers_per_forwarder},
                            {.name = "worker_noc_y", .size = workers_per_forwarder},
                            {.name = "fabric_connections", .size = kFabricConnectionWords},
                        },
                    .common_runtime_array_args =
                        {
                            {.name = "forward_route", .size = kRouteWords},
                            {.name = "backward_route", .size = kRouteWords},
                        },
                },
            .hw_config = ttnn::create_writer_datamovement_config(),
        };
        for (const auto& [name, value] : tt::tt_metal::internal::get_fabric_kernel_defines(*mesh_device)) {
            forwarder_spec.compiler_options.defines.insert({name, value});
        }
        forwarder_spec.semaphore_bindings = {
            SemaphoreBinding{.semaphore_spec_name = ARRIVAL_SEM, .accessor_name = "arrival"},
            SemaphoreBinding{.semaphore_spec_name = GO_SEM, .accessor_name = "go"},
        };
        bind_tensor(forwarder_spec, "stats_dram", "stats_dram");
        forwarder_spec.global_semaphore_bindings.push_back(
            GlobalSemaphoreBinding{.global_semaphore_parameter_name = OUT_READY, .accessor_name = "out_ready"});
        forwarder_spec.scratchpad_bindings.push_back(
            ScratchpadBinding{.scratchpad_spec_name = PACKET, .accessor_name = "packet"});

        KernelRunArgs forwarder_run_args = chip_run_args(args, input_tensor, mesh_coordinate, forwarder_cores);
        forwarder_run_args.common_runtime_arg_values.emplace("num_tile_rows", num_tile_rows);
        std::vector<CoreCoord> worker_virtual(num_workers);
        for (uint32_t i = 0; i < num_workers; i++) {
            worker_virtual[i] = mesh_device->worker_core_from_logical_core(worker_cores[i]);
        }
        for (uint32_t f = 0; f < num_forwarders; f++) {
            const auto& core = forwarder_cores[f];
            const uint32_t group_begin = f * workers_per_forwarder;
            const uint32_t group_end = std::min(group_begin + workers_per_forwarder, num_workers);
            // The group's worker NoC coords; entries past the group size are never read.
            std::vector<uint32_t> worker_noc_x(workers_per_forwarder, 0u);
            std::vector<uint32_t> worker_noc_y(workers_per_forwarder, 0u);
            for (uint32_t w = group_begin; w < group_end; w++) {
                worker_noc_x[w - group_begin] = worker_virtual[w].x;
                worker_noc_y[w - group_begin] = worker_virtual[w].y;
            }
            AddRuntimeArgsForNode(
                forwarder_run_args.runtime_arg_values,
                core,
                {{"forwarder_index", f}, {"group_size", group_end - group_begin}});
            forwarder_run_args.runtime_array_arg_values["worker_noc_x"][core] = worker_noc_x;
            forwarder_run_args.runtime_array_arg_values["worker_noc_y"][core] = worker_noc_y;
        }

        // The packet scratchpad is at one L1 address on every worker and forwarder; the arrival and go
        // semaphores live on the same cores.
        const CoreRangeSet fabric_cores = worker_core_set.merge(forwarder_core_set);
        ScratchpadSpec packet_spec{.unique_id = PACKET, .size_per_node = 2u * unit_packet_bytes};
        packet_spec.advanced_options.override_placement = fabric_cores;
        spec.scratchpads.push_back(std::move(packet_spec));
        spec.semaphores = {
            SemaphoreSpec{.unique_id = ARRIVAL_SEM, .target_nodes = fabric_cores},
            SemaphoreSpec{.unique_id = GO_SEM, .target_nodes = fabric_cores},
        };
        // The fabric connections' own semaphores.
        for (const char* name : {"forward_teardown", "forward_cursor", "backward_teardown", "backward_cursor"}) {
            const SemaphoreSpecName semaphore{name};
            spec.semaphores.push_back(SemaphoreSpec{.unique_id = semaphore, .target_nodes = forwarder_core_set});
            forwarder_spec.semaphore_bindings.push_back(
                SemaphoreBinding{.semaphore_spec_name = semaphore, .accessor_name = name});
        }
        spec.global_semaphore_parameters.push_back(GlobalSemaphoreParameter{.unique_id = OUT_READY});
        run_args.global_semaphore_args.emplace(OUT_READY, std::cref(global_semaphores.at(0)));

        spec.kernels.push_back(std::move(forwarder_spec));
        spec.work_units.push_back(
            WorkUnitSpec{.name = "forwarders", .kernels = {FORWARDER}, .target_nodes = forwarder_core_set});
        run_args.kernel_run_args.push_back(std::move(forwarder_run_args));
    }

    return {std::move(spec), std::move(run_args)};
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

DitFusedDistributedRmsnormMeshWorkloadFactory::cached_mesh_workload_t
DitFusedDistributedRmsnormMeshWorkloadFactory::create_mesh_workload(
    const DitFusedDistributedRmsnormParams& operation_attributes,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const DitFusedDistributedRmsnormInputs& tensor_args,
    std::vector<Tensor>& tensor_return_value) {
    using namespace CMAKE_UNIQUE_NAMESPACE;

    // The physical route is fixed for a cached workload. Resolve ring
    // availability only here, not on every invocation of the operator.
    auto resolved_args = operation_attributes;
    if (resolved_args.ring_size > 1 && !resolved_args.per_head_norm) {
        resolved_args.topology =
            ttnn::ccl::get_usable_topology(tensor_args.input, resolved_args.topology, resolved_args.cluster_axis);
    } else {
        resolved_args.topology = ttnn::ccl::Topology::Linear;
    }

    auto& mesh_device = *tensor_args.input.device();
    tt::tt_metal::distributed::MeshWorkload workload;
    std::unordered_map<ttnn::MeshCoordinateRange, shared_variables_t> shared_variables;
    const auto add_program = [&](const ttnn::MeshCoordinateRange& range) {
        const auto [spec, run_args] = build_program(
            resolved_args,
            range.start_coord(),
            tensor_args,
            tensor_return_value,
            operation_attributes.global_semaphores);
        Program program(mesh_device, spec);
        program.set_program_run_args(run_args);
        workload.add_program(range, std::move(program));
        shared_variables.emplace(range, shared_variables_t{});
    };
    for (const auto& range : tensor_coords.ranges()) {
        // Local normalization has no per-chip run args.
        if (is_local_norm(resolved_args)) {
            add_program(range);
            continue;
        }
        if (!tt::tt_metal::distributed::ArePerDeviceRuntimeArgsSupported(mesh_device, range)) {
            for (const auto& coord : range) {
                add_program(ttnn::MeshCoordinateRange(coord));
            }
            continue;
        }
        add_program(range);
        const auto forwarder_cores =
            forwarder_cores_of(tensor_args.input, compute_sizing(resolved_args, tensor_args.input));
        // Set once: cache hits do not touch these args, so they keep their values.
        for (const auto& coord : range) {
            if (coord != range.start_coord()) {
                ProgramRunArgs values;
                values.kernel_run_args.push_back(
                    chip_run_args(resolved_args, tensor_args.input, coord, forwarder_cores));
                workload.update_program_run_args_for_device(range, coord, values);
            }
        }
    }
    return cached_mesh_workload_t{std::move(workload), std::move(shared_variables)};
}

void DitFusedDistributedRmsnormMeshWorkloadFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached_workload,
    const DitFusedDistributedRmsnormParams& operation_attributes,
    const DitFusedDistributedRmsnormInputs& tensor_args,
    std::vector<Tensor>& tensor_return_value) {
    using namespace CMAKE_UNIQUE_NAMESPACE;
    if (!is_local_norm(operation_attributes)) {
        // Before any program changes: a program with per-device run args cannot run where they are not supported.
        for (const auto& [range, program] : cached_workload.workload.get_programs()) {
            TT_FATAL(
                range.shape().mesh_size() == 1 ||
                    tt::tt_metal::distributed::ArePerDeviceRuntimeArgsSupported(*tensor_args.input.device(), range),
                "dit_fused_distributed_rmsnorm: the cached program of range {} has per-device runtime args, which are "
                "not supported now (light-metal capture?): clear the program cache first",
                range);
        }
    }
    ProgramRunArgs run_args;
    for (const auto& [name, mesh_tensor] : program_tensors(operation_attributes, tensor_args, tensor_return_value)) {
        run_args.tensor_args.emplace(name, *mesh_tensor);
    }
    // The live tile-row count is excluded from the program hash (a cached program serves every row count up to
    // its capacity), so every kernel's copy is re-applied here.
    const auto& input = tensor_args.input;
    const uint32_t num_tile_rows = input.physical_volume() / input.padded_shape()[-1] / TILE_HEIGHT;
    std::vector<const char*> kernels = {"reader", "writer", "compute"};
    if (!is_local_norm(operation_attributes)) {
        kernels.push_back("forwarder");
        // Callers ping-pong it per launch, so the program hash excludes it.
        run_args.global_semaphore_args.emplace(
            GlobalSemaphoreParamName{"out_ready"}, std::cref(operation_attributes.global_semaphores.at(0)));
    }
    for (const char* kernel : kernels) {
        run_args.kernel_run_args.push_back(KernelRunArgs{
            .kernel = KernelSpecName{kernel}, .common_runtime_arg_values = {{"num_tile_rows", num_tile_rows}}});
    }
    const auto validation = ttnn::device_operation::program_args_validation_mode();
    for (auto& [range, program] : cached_workload.workload.get_programs()) {
        program.update_program_run_args(run_args, validation);
    }
}
}  // namespace ttnn::experimental::prim
