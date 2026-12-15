// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ring_indexer_score_dsa_program_factory.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <initializer_list>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>  // tt::tile_size
#include <tt-metalium/utils/work_split.hpp>          // corerange_to_cores
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt_stl/small_vector.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include "hostdevcommon/kernel_structs.h"  // tt::CBIndex

#include "ttnn/operations/transformer/sdpa/device/sdpa_subblock_utils.hpp"
#include "ttnn/operations/transformer/sdpa/device/ring_fusion.hpp"  // RingSDPAFusedOpSignaler
#include "ttnn/operations/ccl/ccl_common.hpp"                       // linearized index / neighbor / fwd-bwd config
#include "ttnn/operations/ccl/common/host/mesh_ring_plan.hpp"
#include "ttnn/operations/ccl/ccl_op_fusion.hpp"  // AllGatherFusedOpSignaler
// the fused AG helper (the only Linear+fuse-capable all-gather):
#include "ttnn/operations/experimental/ccl/ring_attention_all_gather_async/device/ring_attention_all_gather_async_multi_core_with_workers_program_factory.hpp"

#include "indexer_score_host_common.hpp"  // shared causal geometry / device index / persistent-cache args
#include "ring_indexer_score_schedule.hpp"
#include "kernels/indexer_ring_schedule.hpp"
#include "kernels/indexer_score_cb.hpp"
#include "kernels/indexer_score_runtime_args.hpp"
#include "kernels/indexer_score_work_split.hpp"
#include "kernels/indexer_score_ranges.hpp"  // bring-up fork (PB.7C): per-device query-row ranges

namespace ttnn::operations::bringup::ds41::indexer_score::program {

namespace ag_rt = ttnn::ring_attention_all_gather_async_detail;

using tt::tt_metal::CBDescriptor;
using tt::tt_metal::CBFormatDescriptor;
using tt::tt_metal::ComputeConfigDescriptor;
using tt::tt_metal::KernelDescriptor;
using tt::tt_metal::ProgramDescriptor;
using tt::tt_metal::ReaderConfigDescriptor;
using tt::tt_metal::SemaphoreDescriptor;
using tt::tt_metal::WriterConfigDescriptor;

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

constexpr uint32_t kReaderKernelIndex = 0;
constexpr uint32_t kWriterKernelIndex = 1;
constexpr uint32_t kComputeKernelIndex = 2;
constexpr uint32_t kFirstAllGatherKernelIndex = 3;
constexpr uint32_t kAllGatherReaderForwardKernelIndex = kFirstAllGatherKernelIndex + ag_rt::kReaderForwardKernelOffset;
constexpr uint32_t kAllGatherWriterForwardKernelIndex = kFirstAllGatherKernelIndex + ag_rt::kWriterForwardKernelOffset;
constexpr uint32_t kAllGatherReaderBackwardKernelIndex =
    kFirstAllGatherKernelIndex + ag_rt::kReaderBackwardKernelOffset;
constexpr uint32_t kAllGatherWriterBackwardKernelIndex =
    kFirstAllGatherKernelIndex + ag_rt::kWriterBackwardKernelOffset;

// Block-cyclic caches are slab-major on every SP rank. A global valid prefix can end partway through a
// global slab, whose valid row count differs by rank, so gather complete touched slabs. This is the smallest
// uniform per-rank prefix that preserves the fixed-size ring protocol and contains every valid key. KEEP IN
// SYNC with compute_gather_valid_Ht() in the AG metadata helper and the gathered_shard_tiles calculation in
// reader_indexer_score.cpp; all three define the producer/consumer midpoint boundary.
std::optional<uint32_t> gather_valid_height_tiles(const operation_attributes_t& args, const Tensor& k_local) {
    if (!args.kv_len.has_value() || !args.block_cyclic.has_value()) {
        return std::nullopt;
    }
    if (args.key_stripe_split > 1) {
        return std::nullopt;
    }
    const uint32_t chunk_local = args.block_cyclic->chunk_local;
    const uint32_t chunk_global = args.block_cyclic->sp * chunk_local;
    const uint32_t valid_slabs = (*args.kv_len + chunk_global - 1) / chunk_global;
    const uint32_t valid_local_rows = valid_slabs * chunk_local;
    return std::min<uint32_t>(valid_local_rows, k_local.logical_shape()[2]) / tt::constants::TILE_HEIGHT;
}

// PB.3M (lane_own_extent): the gather extent of lane buffer `input` = the largest of its own lanes' extents (the
// lanes whose lane_buffer is `input`); a buffer no lane reads keeps the call's extent.
std::optional<uint32_t> lane_buffer_valid_height_tiles(
    const operation_attributes_t& args, const Tensor& k_local, uint32_t input) {
    std::optional<uint32_t> out;
    for (uint32_t l = 0; l < args.lane_buffer.size(); ++l) {
        if (args.lane_buffer[l] != input) {
            continue;
        }
        const auto v = gather_valid_height_tiles(lane_attributes(args, l), k_local);
        if (!v.has_value()) {
            return gather_valid_height_tiles(args, k_local);
        }
        out = std::max(out.value_or(0u), *v);
    }
    return out.has_value() ? out : gather_valid_height_tiles(args, k_local);
}

// PB.7C (lane_ranges): a device's slot in the ranges table (its natural chunk offset / Sq: chip-linear r TP + c).
uint32_t range_slot(const operation_attributes_t& args, uint32_t device_index, uint32_t tp_index, uint32_t Sq) {
    return natural_query_offset(args, device_index, tp_index, Sq) / Sq;
}

// PB.7C: the device's kernel table [n, (q_tile_lo, q_tile_hi, buffer, chunk_start_tiles, kv_len_tiles) x 8] from the
// call's ranges (indexer_score_ranges.hpp): chunk_start_tiles = start / 32 - row_lo / 32 (mod 2^32).
std::array<uint32_t, indexer_ranges::kTableWords> range_table(const operation_attributes_t& args, uint32_t slot) {
    using A = operation_attributes_t;
    static_assert(A::kRangesMax == indexer_ranges::kRangesMax && A::kRangeWords == indexer_ranges::kRangeWords);
    std::array<uint32_t, indexer_ranges::kTableWords> t{};
    const size_t base = static_cast<size_t>(slot) * A::kRangeStride;
    TT_FATAL(
        base + A::kRangeStride <= args.lane_ranges.size(),
        "indexer_score lane_ranges: no ranges for device slot {} ({} words)",
        slot,
        args.lane_ranges.size());
    const uint32_t n = args.lane_ranges[base];
    t[0] = n;
    constexpr uint32_t TW = tt::constants::TILE_WIDTH;
    for (uint32_t e = 0; e < n; ++e) {
        const uint32_t* r = &args.lane_ranges[base + 1 + e * A::kRangeWords];
        uint32_t* o = &t[1 + e * indexer_ranges::kRangeWords];
        o[0] = r[0] / TW;
        o[1] = r[1] / TW;
        o[2] = r[2];
        o[3] = r[3] / TW - r[0] / TW;  // (wraps for a range starting before its row: causal_diag_tile adds it back)
        o[4] = r[4] / TW;
    }
    return t;
}

// PB.7C: the gather extent of buffer `input` = the largest kv_len of the ranges (every device's) reading it; a buffer
// no range reads moves one slab.
std::optional<uint32_t> range_buffer_valid_height_tiles(
    const operation_attributes_t& args, const Tensor& k_local, uint32_t input) {
    using A = operation_attributes_t;
    uint32_t widest = 1;
    for (size_t d = 0; d + A::kRangeStride <= args.lane_ranges.size(); d += A::kRangeStride) {
        for (uint32_t e = 0; e < args.lane_ranges[d]; ++e) {
            const uint32_t* r = &args.lane_ranges[d + 1 + e * A::kRangeWords];
            if (r[2] == input) {
                widest = std::max(widest, r[4]);
            }
        }
    }
    operation_attributes_t a = args;
    a.kv_len = widest;
    return gather_valid_height_tiles(a, k_local);
}

// One device's fused program: indexer compute (banded schedule, DSA path) + co-scheduled ring_attention AG.
// lanes_args / lanes_tensors (PB.3A, lane_rows > 0): the call's own attributes and tensors, the ones the AG gathers
// (every lane buffer, the largest lane's extent); args / tensors are then this device's lane's.
ProgramDescriptor build_ring_program_descriptor_impl(
    const operation_attributes_t& args,
    const tensor_args_t& tensors,
    const Tensor& out,
    const ttnn::MeshCoordinate& coord,
    const operation_attributes_t* lanes_args,
    const tensor_args_t* lanes_tensors) {
    ProgramDescriptor desc;

    const auto& q = tensors.q;
    const auto& k = tensors.k;  // the gathered [B,1,T,D] persistent AG output buffer (read side)
    const auto& w = tensors.weights;
    const auto& fused = *args.fused_ring;
    TT_FATAL(tensors.k_local.has_value(), "indexer_score fused: k_local (all-gather input) is required");
    const auto& k_local = *tensors.k_local;

    // Fused path is DSA-only: relu, single head-summed plane, no block-pool, learned weights (no synth gate).
    TT_FATAL(args.apply_relu, "indexer_score fused: DSA path only (apply_relu=true)");
    TT_FATAL(args.num_groups == 1, "indexer_score fused: num_groups must be 1 (DSA)");
    TT_FATAL(args.block_size == 0, "indexer_score fused: block-max-pool not supported on the fused path");
    TT_FATAL(!args.synthesize_gate, "indexer_score fused: synthesize_gate (MSA) not supported on the fused path");

    const uint32_t Hi = q.logical_shape()[1];
    const uint32_t Sq = q.logical_shape()[2];
    const uint32_t D = q.logical_shape()[3];
    const uint32_t T = k.logical_shape()[2];

    const uint32_t transport_rank = transport_rank_for(args, coord, q);
    // Enforce row-major order instead of relying on device_storage's implicit ordering.
    const uint32_t tensor_rank = transport_to_tensor_rank(args, transport_rank);
    // 2D SP×TP: the K cache is SP-sharded + TP-replicated and the ring AG still gathers along the SP axis
    // (cluster_axis), so the reader's K sourcing is unchanged; TP only sub-shards the QUERY rows. tp_index is
    // this device's rank along seq_subshard_axis (the TP axis) -- device_causal_geometry adds its tp_index*Sq
    // slab-local sub-offset (rotation-exact, incl. straddle). 0 (SP-only) when seq_subshard_axis is unset.
    const uint32_t tp_index = (args.tp_axis().has_value() && q.device_storage().get_coords().size() > 1)
                                  ? ttnn::ccl::get_linearized_index_from_physical_coord(q, coord, args.tp_axis())
                                  : 0u;
    const auto geom = device_causal_geometry(args, tensor_rank, tp_index, Sq);
    const uint32_t chunk_t = geom.chunk_start_tiles;

    const uint32_t Sqt = Sq / tt::constants::TILE_HEIGHT;
    const uint32_t Tt = T / tt::constants::TILE_WIDTH;
    const uint32_t Dt = D / tt::constants::TILE_WIDTH;
    // Per-SP-shard block-cyclic run width in tiles (0 for a contiguous cache).
    const uint32_t cl_t = args.has_block_cyclic() ? args.block_cyclic->chunk_local / tt::constants::TILE_WIDTH : 0;

    const auto& cfg = args.program_config;
    const uint32_t QC = cfg.q_chunk_size / tt::constants::TILE_HEIGHT;
    const uint32_t KC = cfg.k_chunk_size / tt::constants::TILE_WIDTH;
    const uint32_t HB = resolve_head_group(cfg, Hi);
    const uint32_t G = 1;
    const uint32_t subblock_basis = HB;
    // Step-E band reorder assumes no head streaming (all heads resident): stream_heads pads the band loop with
    // phantom q-mcast bands that the reorder would perturb. HB == Hi means head_group_size was 0 or Hi.
    TT_FATAL(HB == Hi, "indexer_score fused: head_group_size must be 0 or Hi (no head streaming) on the fused path");

    const auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        ttnn::get_compute_kernel_config_args(q.device()->arch(), args.compute_kernel_config);
    const uint32_t dst_size = fp32_dest_acc_en ? 4 : 8;
    const uint32_t qk_subblock_h =
        ttnn::prim::detail::determine_largest_subblock_size(subblock_basis, 1, dst_size).first;
    TT_FATAL(
        subblock_basis % qk_subblock_h == 0,
        "head count {} not divisible by qk_subblock_h {}",
        subblock_basis,
        qk_subblock_h);

    // --- banded-product schedule (DSA: group_count = Sqt/QC), on a grid REDUCED to leave AG worker columns. ---
    const auto phys_grid = op_grid(q.device()->compute_with_storage_grid_size(), args.program_config);
    // Keep ALL compute ROWS and reserve COLUMNS for the AG workers. rows_for_groups() picks the largest DIVISOR
    // of the group count <= grid_y, so shaving even one row can halve the schedule (10 groups: grid_y 10->9 drops
    // group_rows 10->5 -> 55 cores instead of 110). cols_for_bands() just distributes the bands over min(bands,
    // compute_cols_x) columns (uneven remainder handled by band_list), so a reserved column costs exactly one
    // column of compute -- no divisor cliff. The AG uses num_links*2 workers, so compute keeps
    // grid_y*compute_cols_x cores.
    const uint32_t grid_y = phys_grid.y;  // full compute-grid height (all rows kept for compute)
    TT_FATAL(fused.num_links >= 1, "indexer_score fused: num_links must be >= 1 (got {})", fused.num_links);
    const uint32_t ag_worker_cores = fused.num_links * ag_rt::kRingDirectionCount;
    // (PB.KR keys_gathered: no all-gather, no worker column: every column of the grid computes)
    const bool keys_gathered = args.keys_gathered;
    const uint32_t reserved_cols = keys_gathered ? 0u : (ag_worker_cores + grid_y - 1) / grid_y;
    TT_FATAL(phys_grid.x > reserved_cols, "indexer_score fused: grid too small to reserve {} AG cols", reserved_cols);
    // Compute columns after reserving the AG worker column(s); NOTE this differs from the classic factory's
    // grid_x (which is the FULL grid width) -- here the rightmost reserved_cols columns belong to the AG.
    // (P1.6d ccl_beyond_grid: the reserved columns right of max_grid where the device grid has them; the compute
    // keeps every max_grid column)
    const uint32_t compute_cols_x =
        ring_compute_cols(q.device()->compute_with_storage_grid_size(), args.program_config, reserved_cols);
    const CoreCoord ccl_core_grid_offset{compute_cols_x, 0};  // AG workers start in the first reserved column

    const uint32_t ring_size = ring_size_for(args, q);  // shared with validate/signaler (same ring extent)
    TT_FATAL(ring_size <= 32, "indexer_score fused: Ring size {} exceeds the consumer gate capacity 32", ring_size);
    const uint32_t sll_t = Tt / ring_size;  // physical tiles per SP shard in gathered K
    // The two-marker protocol requires both ring directions to carry slices. Linear topologies and a two-chip
    // ring leave one direction with no targets, whose writer intentionally discards its local packet stream.
    // (PB.3A lanes: the gather has up to 8 inputs; the AG's partial readiness needs one)
    const bool partial_readiness_enabled = !keys_gathered && fused.topology == ttnn::ccl::Topology::Ring &&
                                           ring_size > 2 && lanes_args == nullptr &&
                                           ag_rt::uses_output_bank_owned_schedule({k_local}, {k}, /*dim=*/2);
    const uint32_t units_per_shard = units_in_group(KC, sll_t);
    const uint32_t work_unit_count = ring_size * units_per_shard;
    const uint32_t group_count = Sqt / QC;                             // q-groups (banded schedule rows)
    const uint32_t group_rows = rows_for_groups(group_count, grid_y);  // grid rows per group (k-mcast)
    const uint32_t num_groups = group_count / group_rows;  // phase-stack count (groups per row, round-robin)
    // A zero-band core is harmless for a single group phase, and retaining the ring-wide basis preserves the
    // measured production and partial-readiness receiver grids. With multiple phases, however, its compute
    // kernel returns while its reader can block on the next single-buffered q/w multicast. Size that geometry
    // from one shard so every participating lane has at least one unit in every wave.
    const uint32_t lane_sizing_units = num_groups > 1 ? units_per_shard : work_unit_count;
    const uint32_t cols_used = cols_for_bands(lane_sizing_units, compute_cols_x);
    const uint32_t num_blocks =
        band_row_blocks(group_count, lane_sizing_units, compute_cols_x, grid_y);  // row-block reps
    const uint32_t rows_used = group_rows * num_blocks;                           // grid rows used by compute

    // Group physical SP shards by their ring-arrival wave (the local shard is wave 0). Work units never cross a
    // shard boundary, so each has exactly one readiness dependency. RingIdSequencer already emits each wave in
    // the desired paired-direction order; preserve it directly rather than reconstructing and sorting it later.
    const auto rw = ring_schedule::ring_writes_for(ring_size, transport_rank, fused.topology);
    auto shards_by_wave = ring_schedule::arrival_waves(ring_size, transport_rank, rw);
    for (auto& wave : shards_by_wave) {
        for (auto& shard : wave) {
            shard = transport_to_tensor_rank(args, shard);
        }
    }
    // Only the largest lane count is needed on the host; kernels reconstruct physical starts.
    const indexer_ring_schedule::Geometry schedule_geometry{
        ring_size, units_per_shard, sll_t, KC, num_blocks, cols_used};
    uint32_t max_bands = 0;
    for (uint32_t lane = 0; lane < num_blocks * cols_used; ++lane) {
        max_bands = std::max(max_bands, indexer_ring_schedule::band_count(schedule_geometry, lane));
    }

    const CoreRange core_rect(CoreCoord{0, 0}, CoreCoord{cols_used - 1, rows_used - 1});
    const CoreRangeSet core_ranges(core_rect);

    std::vector<std::vector<CoreCoord>> phys(rows_used, std::vector<CoreCoord>(cols_used));
    for (uint32_t row = 0; row < rows_used; ++row) {
        for (uint32_t col = 0; col < cols_used; ++col) {
            phys[row][col] = q.device()->worker_core_from_logical_core(CoreCoord{col, row});
        }
    }

    // k-mcast shares a block's band-chunk down its group_rows rows; q/w-mcast needs >1 column along a row.
    // (PB.7C lane_ranges: off, a column's groups may read different key buffers)
    const bool ranges = lanes_args != nullptr && lanes_args->has_lane_ranges();
    const uint32_t k_mcast_on = (group_rows > 1 && !ranges) ? 1u : 0u;
    const uint32_t q_mcast_on = (cols_used > 1) ? 1u : 0u;

    // Semaphores: mcast handshake (3 per active direction), pushed as descriptors with sequential ids.
    auto push_sem = [&](uint32_t init) -> uint32_t {
        const uint32_t id = static_cast<uint32_t>(desc.semaphores.size());
        // core_type defaults to CoreType::WORKER in SemaphoreDescriptor.
        desc.semaphores.push_back(SemaphoreDescriptor{.id = id, .core_ranges = core_ranges, .initial_value = init});
        return id;
    };
    const uint32_t k_send_sem = k_mcast_on ? push_sem(0) : 0;
    const uint32_t k_recv_sem = k_mcast_on ? push_sem(0) : 0;
    const uint32_t k_valid_sem = k_mcast_on ? push_sem(1) : 0;
    const uint32_t q_send_sem = q_mcast_on ? push_sem(0) : 0;
    const uint32_t q_recv_sem = q_mcast_on ? push_sem(0) : 0;
    const uint32_t q_valid_sem = q_mcast_on ? push_sem(1) : 0;

    const uint32_t bf16_tile = tt::tile_size(tt::DataFormat::Float16_b);
    const uint32_t fp32_tile = tt::tile_size(tt::DataFormat::Float32);
    // fork: q / k bf16, bfloat8_b or bfloat4_b, each in its own format
    const tt::DataFormat q_fmt = tt::tt_metal::datatype_to_dataformat_converter(q.dtype());
    const tt::DataFormat k_fmt = tt::tt_metal::datatype_to_dataformat_converter(k.dtype());
    const uint32_t q_tile = tt::tile_size(q_fmt);
    const uint32_t k_tile = tt::tile_size(k_fmt);
    const tt::DataFormat acc_fmt = fp32_dest_acc_en ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
    const uint32_t acc_tile = fp32_dest_acc_en ? fp32_tile : bf16_tile;
    // Provably false under the HB==Hi guard above; kept so the CB sizing below mirrors the classic factory.
    const bool stream_heads = HB < Hi;

    // CB allocation (DSA: no fuse_single, no block-pool). Slot order == CbArg; index continuous from c_0.
    std::array<uint32_t, num_cb_args> cb_id{};
    uint32_t next_cb_index = tt::CBIndex::c_0;
    auto make_cb = [&](uint32_t slot, uint32_t ntiles, tt::DataFormat fmt, uint32_t tile_bytes) {
        const uint32_t idx = next_cb_index++;
        cb_id[slot] = idx;
        desc.cbs.push_back(CBDescriptor{
            .total_size = ntiles * tile_bytes,
            .core_ranges = core_ranges,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(idx), .data_format = fmt, .page_size = tile_bytes}}}});
    };
    // cb_qk buffers a batch of relu(q.kT) tiles so compute runs the batch's matmuls then mul+accumulates,
    // hoisting the matmul<->eltwise reinit out of the per-head loop (shared with the classic factory).
    const auto [qk_batch_heads, qk_col_batch] = dsa_qk_batching(subblock_basis, QC, KC, stream_heads);

    make_cb(cb_q_arg, (stream_heads ? 2 : 1) * HB * QC * Dt, q_fmt, q_tile);
    make_cb(cb_k_arg, 2 * KC * Dt, k_fmt, k_tile);
    make_cb(cb_w_arg, Hi * QC, tt::DataFormat::Float16_b, bf16_tile);
    make_cb(cb_mask_arg, args.key_compression_ratio + 1, tt::DataFormat::Float16_b, bf16_tile);
    // cb_qk stages the batched relu(q.kT) strip for the gate-mul phase.
    make_cb(cb_qk_arg, qk_col_batch * qk_batch_heads, acc_fmt, acc_tile);
    // cb_out_strip holds the untilized output, double-buffered (2*KC; no block-pool on the DSA path).
    make_cb(cb_out_strip_arg, 2 * KC, tt::DataFormat::Float16_b, bf16_tile);
    // cb_acc_strip accumulates a whole unit's QC*KC strip, then untilizes under ONE pack_untilize bracket.
    // max(2*KC, .) keeps the QC<=2 double buffer and a whole multiple of QC*KC so a push never wraps mid-unit.
    make_cb(cb_acc_strip_arg, std::max(2u * KC, QC * KC), acc_fmt, acc_tile);

    // The reader publishes one copy of the derived geometry to each single-consumer mailbox. Allocate these
    // after the shared CB slots so the classic factory's indices remain unchanged.
    const bool has_meta = tensors.has_chunk_start_metadata();
    const bool has_slot_meta_cb = tensors.has_cache_slot_metadata();
    uint32_t cb_meta_derived = 0, cb_meta_writer = 0, cb_meta_slot = 0;
    if (has_meta || has_slot_meta_cb) {
        const auto make_meta_cb = [&](uint32_t& slot) {
            slot = next_cb_index++;
            desc.cbs.push_back(CBDescriptor{
                .total_size = 64,
                .core_ranges = core_ranges,
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = static_cast<uint8_t>(slot),
                    .data_format = tt::DataFormat::UInt32,
                    .page_size = 64}}}});
        };
        if (has_meta) {
            make_meta_cb(cb_meta_derived);
            make_meta_cb(cb_meta_writer);
        }
        if (has_slot_meta_cb) {
            // A DEDICATED landing slot for the 1-element user-id read. It cannot share cb_meta_derived:
            // that CB is the reader->compute mailbox and has already been pushed by the time the fused
            // block runs, so reserving it again would block on compute popping it -- a deadlock, not a
            // wrong result.
            make_meta_cb(cb_meta_slot);
        }
    }
    // Block maxima output: the reader's 1.0 reduce scaler, the writer's row-assembly scratch, and the pooled tiles of
    // one q-row of a unit (block_max_pooled_tiles(KC), each holding eight k-tiles' 32 row maxima).
    const bool has_block_max = tensors.has_block_max_output();
    // The writer stages 32 rows of KC maxima, each at its destination's offset in a NoC write-alignment word (16 B,
    // the L1 alignment): a row pitch of KC entries plus up to one word of lead, rounded to a word. The writer checks
    // the pitch against its NoC's alignment.
    const uint32_t align = tt::tt_metal::hal::get_l1_alignment();
    const uint32_t scratch_pitch = has_block_max ? tt::round_up(KC * sizeof(uint16_t) + align - 2, align) : 0u;
    if (has_block_max) {
        make_cb(cb_scaler_arg, 1, tt::DataFormat::Float16_b, bf16_tile);
        make_cb(
            cb_pool_scratch_arg,
            tt::div_up(tt::constants::TILE_HEIGHT * scratch_pitch, bf16_tile),
            tt::DataFormat::Float16_b,
            bf16_tile);
        make_cb(
            cb_block_max_arg, indexer_ring_schedule::block_max_pooled_tiles(KC), tt::DataFormat::Float16_b, bf16_tile);
        // The core's maxima slice of the query rows its q-group row produces in up to two group phases.
        const uint32_t slice_rows =
            indexer_ring_schedule::block_max_slice_phases(num_groups) * QC * tt::constants::TILE_HEIGHT;
        const uint32_t slice_bytes =
            indexer_ring_schedule::block_max_slice_entries(Tt, num_blocks * cols_used) * sizeof(uint16_t);
        make_cb(
            cb_max_slice_arg, tt::div_up(slice_rows * slice_bytes, bf16_tile), tt::DataFormat::Float16_b, bf16_tile);
    }

    // Bring-up fork block epilogue (opt-in): the writer's bias-window and block-max scratch, after every other CB so
    // the default program's CB indices and sizes are unchanged.
    const bool has_ep = tensors.has_block_epilogue();
    // PB.FBM: the block maxes on the compute kernel (block_max_compute; block_keys 32, strip-major bf16 output)
    const bool cmax = has_ep && args.block_max_compute && tensors.block_max_out.has_value();
    uint32_t cb_ep_bias = 0, cb_ep_max = 0, cb_cmax_scaler = 0, cb_cmax_out = 0, cb_cmax_tmp = 0;
    if (has_ep) {
        const uint32_t bk = args.block_keys;
        const uint32_t blocks_per_tile = tt::constants::TILE_WIDTH / bk;
        // the writer's bias tile slots (writer_indexer_score.cpp ep_bias_slots): per fragment its blocks' tile span + 1
        const uint32_t bias_slots =
            KC * ((KC * blocks_per_tile + tt::constants::TILE_WIDTH - 1) / tt::constants::TILE_WIDTH + 1);
        const auto make_scratch = [&](uint32_t& slot, uint32_t bytes) {
            slot = next_cb_index++;
            desc.cbs.push_back(CBDescriptor{
                .total_size = bytes,
                .core_ranges = core_ranges,
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = static_cast<uint8_t>(slot),
                    .data_format = tt::DataFormat::UInt32,
                    .page_size = bytes}}}});
        };
        if (tensors.block_bias.has_value()) {
            make_scratch(cb_ep_bias, bias_slots * bf16_tile);
        }
        if (tensors.block_max_out.has_value()) {
            // PB.FBM (block_max_compute): one 64-byte run of row maxes a tile; else the fp32 runs of every row
            make_scratch(
                cb_ep_max,
                cmax ? KC * tt::constants::TILE_HEIGHT * 2u : tt::constants::TILE_HEIGHT * KC * blocks_per_tile * 4);
        }
        if (cmax) {  // PB.FBM: compute's 1.0 reduce scaler (from the reader) and its row-max tiles (to the writer)
            const auto make_tiles = [&](uint32_t& slot, uint32_t ntiles) {
                slot = next_cb_index++;
                desc.cbs.push_back(CBDescriptor{
                    .total_size = ntiles * bf16_tile,
                    .core_ranges = core_ranges,
                    .format_descriptors = {{CBFormatDescriptor{
                        .buffer_index = static_cast<uint8_t>(slot),
                        .data_format = tt::DataFormat::Float16_b,
                        .page_size = bf16_tile}}}});
            };
            make_tiles(cb_cmax_scaler, 1);
            // a whole unit's QC x KC max tiles, double-buffered: compute pushes them before the unit's untilize
            make_tiles(cb_cmax_out, 2 * QC * KC);
            make_tiles(cb_cmax_tmp, QC * KC);  // the unit's written bf16 scores as tiles (the reduce's input)
        }
    }
    // IL.1 qk_transposed: the unit's masked S^T tiles transposed to bf16 [q, k] tiles (the untilize's and the block
    // max's input). With the compute block max it is that path's bf16 tile buffer (cb_cmax_tmp); else its own.
    TT_FATAL(
        !args.qk_transposed || (KC == 1 && qk_col_batch == 1),
        "indexer_score qk_transposed: k chunk 32 (the per-column head reduction) only; got KC {}",
        KC);
    uint32_t cb_qkt = cb_cmax_tmp;
    if (args.qk_transposed && !cmax) {
        cb_qkt = next_cb_index++;
        desc.cbs.push_back(CBDescriptor{
            .total_size = QC * KC * bf16_tile,
            .core_ranges = core_ranges,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(cb_qkt),
                .data_format = tt::DataFormat::Float16_b,
                .page_size = bf16_tile}}}});
    }

    // Fused-op signal semaphores + consumer signaler (inlined init_fused_op against desc; MULTI). ring_size / rw
    // are computed above (hoisted for the readiness-balanced band assignment).
    ttnn::prim::RingSDPAFusedOpSignaler sdpa_sig;
    sdpa_sig.init_all_gather(ring_size, transport_rank, rw.forward_writes_expected, rw.backward_writes_expected);
    sdpa_sig.fused_op_signaler_mode = ttnn::experimental::ccl::FusedOpSignalerMode::MULTI;
    sdpa_sig.fused_op_receiver_cores_noc.clear();
    // Signal ONLY the cores that actually gate on the all-gather. The AG master worker's per-slab signal is a
    // UNICAST LOOP over the receiver cores (worker_sync_utils MULTI mode: one noc_semaphore_inc per core per
    // delivered slab), and it sits on the gather's critical path -- so signalling the whole 100-core compute
    // rectangle slowed the co-scheduled AG ~40-80us vs standalone. With k-mcast on (group_rows>1) only the
    // k-mcast SENDER of each column reads K from DRAM and gates (reader: k_dir.role==sender); the receiver rows
    // take the already-gated K over the column mcast and never wait on the AG semaphore. So the sender set --
    // row == block_base for each block, every column -- is the minimal correct receiver list (num_blocks*cols_used
    // cores, ~group_rows-fold fewer signals). With k-mcast off every core is its own k-reader, so signal them all.
    std::vector<CoreCoord> signal_cores;
    if (k_mcast_on) {
        for (uint32_t blk = 0; blk < num_blocks; ++blk) {
            for (uint32_t col = 0; col < cols_used; ++col) {
                signal_cores.push_back(CoreCoord{col, blk * group_rows});
            }
        }
    } else {
        signal_cores = corerange_to_cores(core_ranges, std::nullopt, /*row_wise=*/true);
    }
    for (const auto& core : signal_cores) {
        sdpa_sig.fused_op_receiver_cores_noc.push_back(q.device()->worker_core_from_logical_core(core));
    }
    // Block maxima, per slice slot (a group phase's rows): the lanes whose maxima have landed in the core's slice, and
    // the slice cores that have written the slot out of theirs (freeing it for reuse). Unused slots get id 0.
    const uint32_t slice_slots = has_block_max ? indexer_ring_schedule::block_max_slice_phases(num_groups) : 0;
    std::array<uint32_t, 2> slice_landed_sems{}, slice_freed_sems{};
    for (uint32_t slot = 0; slot < slice_slots; ++slot) {
        slice_landed_sems[slot] = push_sem(0);
        slice_freed_sems[slot] = push_sem(0);
    }
    const uint32_t fused_sem0 = push_sem(0);
    const uint32_t fused_sem1 = push_sem(0);
    sdpa_sig.fused_op_receiver_signal_semaphores = {fused_sem0, fused_sem1};
    sdpa_sig.num_fused_op_cores_to_signal = static_cast<uint32_t>(sdpa_sig.fused_op_receiver_cores_noc.size());
    sdpa_sig.initialized_fused_op = true;

    // Compile-time args (common dims + CB indices).
    std::vector<uint32_t> common_ct = {
        Hi,
        Sqt,
        Tt,
        Dt,
        QC,
        KC,
        HB,
        G,
        /*block_tiles=*/0u,
        args.key_compression_ratio,
        has_block_max ? 1u : 0u,
        scratch_pitch};
    common_ct.insert(common_ct.end(), cb_id.begin(), cb_id.end());

    std::vector<uint32_t> reader_ct = common_ct;
    reader_ct.push_back(1u);  // fused_ring on
    tt::tt_metal::TensorAccessorArgs(*q.buffer()).append_to(reader_ct);
    tt::tt_metal::TensorAccessorArgs(*k.buffer()).append_to(reader_ct);
    tt::tt_metal::TensorAccessorArgs(*w.buffer()).append_to(reader_ct);
    tt::tt_metal::TensorAccessorArgs(*k_local.buffer()).append_to(reader_ct);  // fused: local SP shard (AG input)
    reader_ct.push_back(k_mcast_on);
    reader_ct.push_back(q_mcast_on);
    reader_ct.push_back(k_send_sem);
    reader_ct.push_back(k_recv_sem);
    reader_ct.push_back(k_valid_sem);
    reader_ct.push_back(q_send_sem);
    reader_ct.push_back(q_recv_sem);
    reader_ct.push_back(q_valid_sem);
    reader_ct.push_back(0u);  // fuse_single off (DSA)
    reader_ct.push_back(0u);  // fused_stream_k off
    reader_ct.push_back(0u);  // synthesize_gate off (reads real weights)
    reader_ct.push_back(0u);  // gate_scale_bits (unused)
    // Block-cyclic (per-SP-shard) K layout, passed as 5 compile-time-constexpr args to match the non-fused
    // reader's logical_to_physical_page<> template: {block_cyclic, chunk_local_tiles, sp, shard_stride_gap,
    // slab_stride_gap}. Default {0,1,1,0,0} (identity) when not block-cyclic. Gaps match the regular factory:
    // shard_stride_gap = Tt/sp - chunk_local, slab_stride_gap = chunk_local*(sp-1).
    const auto block_cyclic_ct = [&args, Tt, cl_t]() {
        std::array<uint32_t, 5> ct{0, 1, 1, 0, 0};
        if (!args.has_block_cyclic()) {
            return ct;
        }
        // KV dedup stripes the KEYS tp-times finer than the queries, so key off key_stripes()/
        // key_stripe_chunk() (== sp/chunk_local when key_stripe_split == 1, so unsplit stays byte-identical).
        const uint32_t sp = args.key_stripes();
        const uint32_t stripe_t = args.key_stripe_chunk() / tt::constants::TILE_WIDTH;
        ct = {1, stripe_t, sp, (Tt / sp) - stripe_t, stripe_t * (sp - 1)};
        return ct;
    }();
    reader_ct.insert(reader_ct.end(), block_cyclic_ct.begin(), block_cyclic_ct.end());
    // Full-mesh rank mapping first, then partial readiness (+9), then #55617's physical SP size (+10),
    // then the metadata blocks at meta_ct_base = bc_ct_base + 11. The reader reads them in exactly this
    // order and every entry is fixed-width, so one kernel binary serves both forms. Keep this comment in
    // step with the reader: a stale offset here is how the metadata block last collided with a new
    // block-cyclic arg, and that collision does not surface as a merge conflict.
    const RingAttentionRankMapping rank_mapping{
        .full_mesh = fused.full_mesh,
        .orientation = fused.snake_orientation,
        .mesh_rows = fused.mesh_rows,
        .mesh_cols = fused.mesh_cols,
        .column_major_ranks = fused.column_major};
    reader_ct.push_back(rank_mapping_compile_time_arg(rank_mapping));
    reader_ct.push_back(static_cast<uint32_t>(rank_mapping.orientation));
    reader_ct.push_back(rank_mapping.mesh_rows);
    reader_ct.push_back(rank_mapping.mesh_cols);
    reader_ct.push_back(static_cast<uint32_t>(partial_readiness_enabled));
    reader_ct.push_back(ring_size);  // physical SP shard count for shard-major specialization

    // Fixed-width metadata block. sp / chunk_local already arrived via block_cyclic_ct above.
    reader_ct.push_back(has_meta ? 1u : 0u);
    reader_ct.push_back(indexer_common::reader::ChunkMetadata);
    reader_ct.push_back(has_meta ? cb_meta_derived : 0u);
    reader_ct.push_back(has_meta ? cb_meta_writer : 0u);
    reader_ct.push_back(has_meta ? Sq : 0u);
    // Same predicate the host uses in device_causal_geometry(), so the reader picks the same causal
    // branch. NOT sp_axis alone: a fused full-mesh ring is rotation-exact without a named SP axis.
    reader_ct.push_back(has_meta && program::rotation_exact_sp_geometry(args) ? 1u : 0u);
    // Geometry split, so the reader can recover the sp/chunk_local that device_causal_geometry uses: the
    // key-stripe split (tp under KV dedup) times the full-mesh query regrouping (mesh_cols on a fused
    // full-mesh ring, see query_geometry_split). 1 everywhere else.
    reader_ct.push_back(has_meta ? args.key_stripe_split * program::query_geometry_split(args) : 1u);
    tt::tt_metal::TensorAccessorArgs(has_meta ? *tensors.chunk_start_idx_tensor->buffer() : *q.buffer())
        .append_to(reader_ct);
    // Cache-slot select, same fixed-width discipline as the block above (one kernel binary serves both
    // forms). local_slot_pages is shape-derived, and therefore already hashed: it is the per-(user, layer)
    // page stride the reader multiplies its on-device recomposed slot by.
    const bool has_slot_meta = tensors.has_cache_slot_metadata();
    const uint32_t local_slot_pages_ct = (k_local.logical_shape()[2] / tt::constants::TILE_HEIGHT) *
                                         (k_local.logical_shape()[3] / tt::constants::TILE_WIDTH);
    // No presence flag: metadata mode is one flag, selected above. The slot index goes in
    // UNCONDITIONALLY -- the kernel decides from the common arg's VALUE (0 = no slot to select), and a 0
    // here would alias slot 0 (q's address, never 0) and read as "slot supplied".
    reader_ct.push_back(indexer_common::reader::SlotMetadata);
    reader_ct.push_back(has_slot_meta ? local_slot_pages_ct : 0u);
    reader_ct.push_back(has_slot_meta ? cb_meta_slot : 0u);
    reader_ct.push_back(has_slot_meta ? static_cast<uint32_t>(k_local.logical_shape()[0]) : 0u);
    tt::tt_metal::TensorAccessorArgs(has_slot_meta ? *tensors.cache_batch_idx_tensor->buffer() : *q.buffer())
        .append_to(reader_ct);
    const bool has_valid_end = tensors.has_valid_end_metadata();
    // No presence flag: metadata mode is selected once, above. The slot index is pushed UNCONDITIONALLY
    // -- the kernel decides from the common arg's VALUE (0 = uncapped), so a 0 here would alias slot 0
    // (q's address, never 0) and read as "bound supplied".
    reader_ct.push_back(static_cast<uint32_t>(indexer_common::reader::ValidEnd));
    tt::tt_metal::TensorAccessorArgs(has_valid_end ? *tensors.valid_end_tensor->buffer() : *q.buffer())
        .append_to(reader_ct);

    std::vector<uint32_t> writer_ct = common_ct;
    writer_ct.push_back(1u);  // fused_ring on
    const uint32_t out_elem_bytes = out.element_size();
    writer_ct.push_back(T * out_elem_bytes);  // row-major page = one output row (no pooling)
    writer_ct.push_back(block_cyclic_ct[0]);  // shard-major physical -> logical output mapping
    writer_ct.push_back(block_cyclic_ct[1]);
    writer_ct.push_back(block_cyclic_ct[2]);  // logical key stripe count (SP * TP for TP-sharded KV)
    writer_ct.push_back(ring_size);           // physical SP shard count
    tt::tt_metal::TensorAccessorArgs(*out.buffer()).append_to(writer_ct);
    // Metadata flag and reader-to-writer mailbox.
    writer_ct.push_back(has_meta ? 1u : 0u);
    writer_ct.push_back(has_meta ? cb_meta_writer : 0u);
    // The block maxima tensor's accessor (the output's when absent, keeping the layout fixed).
    tt::tt_metal::TensorAccessorArgs(has_block_max ? *tensors.block_max_output->buffer() : *out.buffer())
        .append_to(writer_ct);
    if (has_ep) {  // bring-up fork block epilogue (INDEXER_SCORE_BLOCK_EPILOGUE): appended, absent by default
        const auto& bias = tensors.block_bias;
        const auto& bmax = tensors.block_max_out;
        writer_ct.push_back(args.block_keys);
        writer_ct.push_back(bias.has_value() ? 1u : 0u);
        writer_ct.push_back(bmax.has_value() ? 1u : 0u);
        writer_ct.push_back(args.block_max_pin ? 1u : 0u);
        writer_ct.push_back(cb_ep_bias);
        writer_ct.push_back(cb_ep_max);
        writer_ct.push_back(bias.has_value() ? bias->logical_shape()[-1] / tt::constants::TILE_WIDTH : 0u);
        writer_ct.push_back(bmax.has_value() ? bmax->logical_shape()[-1] * (cmax ? 2u : 4u) : 0u);  // page bytes
        tt::tt_metal::TensorAccessorArgs(bias.has_value() ? *bias->buffer() : *out.buffer()).append_to(writer_ct);
        tt::tt_metal::TensorAccessorArgs(bmax.has_value() ? *bmax->buffer() : *out.buffer()).append_to(writer_ct);
    }

    std::vector<uint32_t> compute_ct = common_ct;
    compute_ct.push_back(qk_subblock_h);
    compute_ct.push_back(qk_batch_heads);
    compute_ct.push_back(qk_col_batch);
    compute_ct.push_back(1u);                  // apply_relu (DSA)
    compute_ct.push_back(0u);                  // fuse_single off
    compute_ct.push_back(0u);                  // fused_stream_k off
    compute_ct.push_back(1u);                  // fused_ring on
    compute_ct.push_back(block_cyclic_ct[0]);  // shard-major physical -> logical causal mapping
    compute_ct.push_back(block_cyclic_ct[1]);
    compute_ct.push_back(block_cyclic_ct[2]);  // logical key stripe count (SP * TP for TP-sharded KV)
    compute_ct.push_back(ring_size);           // physical SP shard count
    // Metadata flag and reader-to-compute mailbox, after main's shard block. #55617 added the logical
    // stripe count ahead of the physical SP size, so compute reads these at +11/+12 (was +10/+11).
    compute_ct.push_back(has_meta ? 1u : 0u);
    compute_ct.push_back(has_meta ? cb_meta_derived : 0u);

    const std::string kdir = "ttnn/ttnn/bringup/ds41/indexer_score/device/kernels/";
    KernelDescriptor reader_kernel{};
    reader_kernel.kernel_source = kdir + "reader_indexer_score.cpp";
    reader_kernel.core_ranges = core_ranges;
    reader_kernel.compile_time_args = reader_ct;
    reader_kernel.config = ReaderConfigDescriptor{};

    KernelDescriptor writer_kernel{};
    writer_kernel.kernel_source = kdir + "writer_indexer_score.cpp";
    writer_kernel.core_ranges = core_ranges;
    writer_kernel.compile_time_args = writer_ct;
    writer_kernel.config = WriterConfigDescriptor{};
    if (has_ep) {
        // Bring-up fork block epilogue (opt-in). The define is absent in the default program.
        writer_kernel.defines.emplace_back("INDEXER_SCORE_BLOCK_EPILOGUE", "1");
    }

    KernelDescriptor compute_kernel{};
    compute_kernel.kernel_source = kdir + "compute_indexer_score.cpp";
    compute_kernel.core_ranges = core_ranges;
    compute_kernel.compile_time_args = compute_ct;
    compute_kernel.config = ComputeConfigDescriptor{
        .math_fidelity = math_fidelity,
        .fp32_dest_acc_en = fp32_dest_acc_en,
        .dst_full_sync_en = dst_full_sync_en,
        .math_approx_mode = math_approx_mode};
    if (fp32_dest_acc_en) {
        // Bring-up fork: fp32 DEST (opt-in). The define is absent in the default bf16 program.
        compute_kernel.defines.emplace_back("INDEXER_SCORE_FP32_DEST", "1");
    }

    const KernelDescriptor::NamedCompileTimeArgs schedule_args{
        {"schedule_blocks", num_blocks},
        {"schedule_group_rows", group_rows},
        {"schedule_groups", num_groups},
        {"schedule_max_bands", max_bands},
        {"schedule_ring_size", ring_size},
        {"schedule_units", units_per_shard},
        {"schedule_cols", cols_used}};
    reader_kernel.named_compile_time_args = schedule_args;
    writer_kernel.named_compile_time_args = schedule_args;
    compute_kernel.named_compile_time_args = schedule_args;
    if (ranges) {  // PB.7C: each kernel reads its group's range from its common args (indexer_score_ranges.hpp)
        reader_kernel.defines.emplace_back("INDEXER_SCORE_RANGES", "1");
        writer_kernel.defines.emplace_back("INDEXER_SCORE_RANGES", "1");
        compute_kernel.defines.emplace_back("INDEXER_SCORE_RANGES", "1");
    }
    if (keys_gathered) {  // PB.KR: every shard already in k (the gathered buffer): no arrival gate, no k_local read
        reader_kernel.defines.emplace_back("INDEXER_SCORE_KEYS_GATHERED", "1");
    }
    if (args.qk_transposed) {  // IL.1: S^T score tiles (q in srcA); the reader lays q / gates / masks out for them
        reader_kernel.defines.emplace_back("INDEXER_SCORE_QK_T", "1");
        compute_kernel.defines.emplace_back("INDEXER_SCORE_QK_T", "1");
        compute_kernel.named_compile_time_args.emplace_back("cb_qkt", cb_qkt);
        if (args.qk_lofi) {
            compute_kernel.defines.emplace_back("INDEXER_SCORE_QK_LOFI", "1");
        }
    }
    // IZ.1 diagnostic: per-phase cycle sums in the three kernels (kernels/indexer_score_zones.hpp), active only under
    // the device profiler; read when a program is built (clear the program cache to switch it within a process)
    if (const char* zones = std::getenv("DS41_INDEXER_SCORE_ZONES");
        zones != nullptr && zones[0] == '1') {  // diagnostic
        reader_kernel.defines.emplace_back("INDEXER_SCORE_ZONES", "1");
        writer_kernel.defines.emplace_back("INDEXER_SCORE_ZONES", "1");
        compute_kernel.defines.emplace_back("INDEXER_SCORE_ZONES", "1");
    }

    if (cmax) {  // PB.FBM: compute max-reduces each score tile's rows; the reader makes its scaler; the writer copies
        reader_kernel.defines.emplace_back("INDEXER_SCORE_BMAX_COMPUTE", "1");
        writer_kernel.defines.emplace_back("INDEXER_SCORE_BMAX_COMPUTE", "1");
        compute_kernel.defines.emplace_back("INDEXER_SCORE_BMAX_COMPUTE", "1");
        reader_kernel.named_compile_time_args.emplace_back("cb_bmax_scaler", cb_cmax_scaler);
        compute_kernel.named_compile_time_args.emplace_back("cb_bmax_scaler", cb_cmax_scaler);
        compute_kernel.named_compile_time_args.emplace_back("cb_bmax_out", cb_cmax_out);
        compute_kernel.named_compile_time_args.emplace_back("cb_bmax_tmp", cb_cmax_tmp);
        writer_kernel.named_compile_time_args.emplace_back("cb_bmax_out", cb_cmax_out);
        // block_max_out [1, 1, Sq / 32 x NB / 8, 256]: its pages a query strip
        writer_kernel.named_compile_time_args.emplace_back(
            "bmax_strip_pages",
            static_cast<uint32_t>(tensors.block_max_out->logical_shape()[2]) /
                (q.logical_shape()[2] / tt::constants::TILE_HEIGHT));
    }

    // Append uniform scalar fields to a kernel's common argument list, preserving order.
    const auto append_scalars = [](KernelDescriptor::RTArgList& rt, const auto& range) {
        for (uint32_t v : range) {
            rt.push_back(v);
        }
    };
    const auto pcache = persistent_cache_args(args, k);  // kv_len derivation shared with the classic factory
    // Indexed fused mode gathers the selected cache slot into slot 0 of batch-1 k. Keep the gathered and
    // local offsets independent: remote reads start at zero, own-shard reads select the original k_local slot.
    // Indexed mode (scalar OR metadata) gathers one slot into slot 0 of a batch-1 scratch, so remote
    // reads start at zero; only the non-indexed contract keeps the shape-derived base.
    const uint32_t k_batch_page_offset =
        (args.cache_batch_idx.has_value() || tensors.has_cache_slot_metadata()) ? 0u : pcache.k_batch_page_offset;
    const uint32_t local_slot_pages = (k_local.logical_shape()[2] / tt::constants::TILE_HEIGHT) *
                                      (k_local.logical_shape()[3] / tt::constants::TILE_WIDTH);
    // Metadata path: leave the offset at 0 and let the reader derive it from the on-device user id.
    const uint32_t k_local_batch_page_offset =
        tensors.has_cache_slot_metadata() ? 0u : args.cache_batch_idx.value_or(0) * local_slot_pages;
    const uint32_t kv_len_tiles = pcache.kv_len_tiles;

    std::vector<uint32_t> fused_rt;
    sdpa_sig.push_ring_sdpa_fused_op_rt_args(fused_rt);
    TT_FATAL(
        fused_rt.size() == indexer_rt::reader::bringup::ds41::FusedRingWidth,
        "indexer_score fused ring argument layout drifted");

    // Share the rank-mapped arrival order across cores; kernels derive each lane
    // from its core identity and reconstruct the KC-unit sequence.
    std::vector<uint32_t> shard_order;
    for (const auto& wave : shards_by_wave) {
        shard_order.insert(shard_order.end(), wave.begin(), wave.end());
    }

    for (uint32_t row = 0; row < rows_used; ++row) {
        for (uint32_t col = 0; col < cols_used; ++col) {
            // One identity per core; all schedule geometry is invariant within this program.
            KernelDescriptor::RTArgList runtime;
            runtime.push_back(row * cols_used + col);
            const CoreCoord core{col, row};
            reader_kernel.emplace_runtime_args(core, runtime);
            compute_kernel.emplace_runtime_args(core, runtime);
            writer_kernel.emplace_runtime_args(core, runtime);
        }
    }

    // Common buffer bindings retain descriptor ownership/alias resolution and are
    // re-applied on every dispatch. Scalars are uniform within each coordinate's kernel.
    KernelDescriptor::RTArgList reader_common;
    reader_common.push_back(q.buffer());
    reader_common.push_back(k.buffer());
    reader_common.push_back(w.buffer());
    reader_common.push_back(k_local.buffer());
    reader_common.push_back(k_batch_page_offset);
    reader_common.push_back(kv_len_tiles);
    reader_common.push_back(k_local_batch_page_offset);
    if (has_meta) {
        reader_common.push_back(tensors.chunk_start_idx_tensor->buffer());
    } else {
        reader_common.push_back(0u);
    }
    // The (SP rank, TP window) the reader's metadata causal geometry uses -- regrouped on a full mesh, exactly
    // as device_causal_geometry does on the host.
    const auto geometry_ranks = program::query_geometry_ranks(args, tensor_rank, tp_index);
    reader_common.push_back(geometry_ranks.device_index);
    reader_common.push_back(geometry_ranks.tp_index);
    if (has_slot_meta) {
        reader_common.push_back(tensors.cache_batch_idx_tensor->buffer());
    } else {
        reader_common.push_back(0u);
    }
    reader_common.push_back(args.index_cache_num_layers);
    reader_common.push_back(args.index_cache_layer_idx);
    // ValidEnd: pushed unconditionally to hold the enum position, 0 when uncapped. Bound as a buffer so
    // the descriptor refreshes its address on every dispatch -- a stale one would clamp kv_len to garbage.
    if (has_valid_end) {
        reader_common.push_back(tensors.valid_end_tensor->buffer());
    } else {
        reader_common.push_back(0u);
    }
    reader_common.append(shard_order);
    reader_common.append(fused_rt);
    append_multicast_axes(reader_common, phys);
    // PB.7C lane_ranges: the device's range table, then every key buffer's gathered and local address (bound: the
    // descriptor refreshes them every call), LAST in the common args (the override finds the table from the end)
    std::array<uint32_t, indexer_ranges::kTableWords> rtable{};
    if (ranges) {
        rtable = range_table(*lanes_args, range_slot(*lanes_args, tensor_rank, tp_index, Sq));
        const uint32_t reader_words = indexer_common::reader::Count + static_cast<uint32_t>(shard_order.size()) +
                                      static_cast<uint32_t>(fused_rt.size()) + cols_used + rows_used;
        reader_kernel.named_compile_time_args.emplace_back("ranges_base", reader_words);
        append_scalars(reader_common, rtable);
        const uint32_t nb = 1 + static_cast<uint32_t>(lanes_tensors->k_extra.size());
        for (uint32_t b = 0; b < indexer_ranges::kBuffersMax; ++b) {
            reader_common.push_back(
                b == 0 || b >= nb ? lanes_tensors->k.buffer() : lanes_tensors->k_extra[b - 1].buffer());
        }
        for (uint32_t b = 0; b < indexer_ranges::kBuffersMax; ++b) {
            reader_common.push_back(
                b == 0 || b >= nb ? lanes_tensors->k_local->buffer() : lanes_tensors->k_local_extra[b - 1].buffer());
        }
    }
    reader_kernel.emplace_common_runtime_args(reader_common);
    KernelDescriptor::RTArgList writer_common;
    writer_common.push_back(out.buffer());
    const uint32_t block_max_from_tiles = tt::div_up(args.block_max_from_length, tt::constants::TILE_WIDTH);
    append_scalars(
        writer_common,
        std::array{kv_len_tiles, chunk_t, geom.straddle_q_tile, geom.straddle_jump_tiles, block_max_from_tiles});
    writer_common.append(shard_order);
    if (has_block_max) {
        // After the shard order (one word per physical SP shard), where the kernel reads it.
        TT_FATAL(
            shard_order.size() == ring_size, "indexer_score fused: shard order has {} entries", shard_order.size());
        writer_common.push_back(tensors.block_max_output->buffer());
        // Then the slice semaphores and the physical axes, from which the writer finds each slice's core.
        append_scalars(writer_common, slice_landed_sems);
        append_scalars(writer_common, slice_freed_sems);
        append_multicast_axes(writer_common, phys);
    }
    // bring-up fork block epilogue: its addresses, then (PB.7C) the range table, after the shard order and main's block
    // maxima words (the address, the two slots' landed and freed semaphores, the physical axes)
    const uint32_t max_words =
        has_block_max ? static_cast<uint32_t>(
                            1 + slice_landed_sems.size() + slice_freed_sems.size() + phys[0].size() + phys.size())
                      : 0u;
    const uint32_t ep_arg0 = indexer_common::writer::Count + static_cast<uint32_t>(shard_order.size()) + max_words;
    if (has_ep) {
        TT_FATAL(shard_order.size() == ring_size, "indexer_score: the shard order must hold every ring shard");
        writer_kernel.named_compile_time_args.emplace_back("ep_arg0", ep_arg0);
        if (tensors.block_bias.has_value()) {
            writer_common.push_back(tensors.block_bias->buffer());
        } else {
            writer_common.push_back(0u);
        }
        if (tensors.block_max_out.has_value()) {
            writer_common.push_back(tensors.block_max_out->buffer());
        } else {
            writer_common.push_back(0u);
        }
    }
    if (ranges) {  // PB.7C: the range table, last
        writer_kernel.named_compile_time_args.emplace_back("ranges_base", ep_arg0 + (has_ep ? 2u : 0u));
        append_scalars(writer_common, rtable);
    }
    writer_kernel.emplace_common_runtime_args(writer_common);
    KernelDescriptor::RTArgList compute_common;
    append_scalars(
        compute_common,
        std::array{kv_len_tiles, chunk_t, geom.straddle_q_tile, geom.straddle_jump_tiles, block_max_from_tiles});
    compute_common.append(shard_order);
    if (ranges) {  // PB.7C: the range table, last
        compute_kernel.named_compile_time_args.emplace_back(
            "ranges_base", indexer_common::compute::Count + static_cast<uint32_t>(shard_order.size()));
        append_scalars(compute_common, rtable);
    }
    compute_kernel.emplace_common_runtime_args(compute_common);

    // Consumer kernels FIRST (indices 0/1/2), then the AG helper appends its workers (3..).
    desc.kernels.push_back(std::move(reader_kernel));
    desc.kernels.push_back(std::move(writer_kernel));
    desc.kernels.push_back(std::move(compute_kernel));
    if (keys_gathered) {  // PB.KR: the caller put every shard in k before the call: no all-gather kernels
        return desc;
    }

    // Producer-side signaler copies the consumer's receiver cores + signal semaphores.
    std::optional<ttnn::experimental::ccl::AllGatherFusedOpSignaler> ag_sig =
        ttnn::experimental::ccl::AllGatherFusedOpSignaler();
    ag_sig->init_fused_op(
        sdpa_sig.fused_op_receiver_cores_noc,
        sdpa_sig.fused_op_receiver_signal_semaphores,
        sdpa_sig.fused_op_signaler_mode);

    std::optional<ttnn::MeshCoordinate> forward_coord;
    std::optional<ttnn::MeshCoordinate> backward_coord;
    if (fused.full_mesh) {
        const ttnn::operations::ccl::common::MeshRingPlan mesh_ring_plan{
            .cluster_axis = std::nullopt,
            .full_mesh = true,
            .orientation = fused.snake_orientation,
            .mesh_rows = fused.mesh_rows,
            .mesh_cols = fused.mesh_cols,
            .ring_size = ring_size,
            .route_plan_hash = fused.route_plan_hash,
            .column_major_ranks = fused.column_major};
        const auto position =
            ttnn::operations::ccl::common::get_mesh_ring_position(q, coord, mesh_ring_plan, fused.topology);
        TT_FATAL(
            position.transport_rank == transport_rank && position.tensor_rank == tensor_rank,
            "indexer_score fused full-mesh rank plan drift at coordinate {}",
            coord);
        forward_coord = position.forward_coord;
        backward_coord = position.backward_coord;
    } else {
        forward_coord = ttnn::ccl::get_physical_neighbor_from_physical_coord(
            q, coord, /*offset=*/1, fused.topology, args.sp_axis());
        backward_coord = ttnn::ccl::get_physical_neighbor_from_physical_coord(
            q, coord, /*offset=*/-1, fused.topology, args.sp_axis());
    }

    // The helper's `input_batch_slice_idx` is a STRUCTURAL switch, not a value: nullopt selects a
    // FULL-BATCH gather (batch_head_size = every slot's heads), while any value selects the single-slot
    // structure whose page base the AG reader then recomputes on-device from slot_id. So the metadata
    // path must still pass a placeholder 0 -- passing args.cache_batch_idx raw (nullopt there) silently
    // gathers all slots into a batch-1 scratch, which no amount of correct slot arithmetic downstream can
    // repair. Same construction as ring_joint_sdpa's gather_slice_idx.
    const bool ag_indexed = args.cache_batch_idx.has_value() || tensors.has_cache_slot_metadata();
    const std::optional<uint32_t> gather_slice_idx =
        ag_indexed ? std::optional<uint32_t>(args.cache_batch_idx.value_or(0)) : std::nullopt;

    std::vector<Tensor> ag_in = {k_local};
    std::vector<Tensor> ag_out = {k};
    std::optional<uint32_t> ag_valid_ht = gather_valid_height_tiles(args, k_local);
    if (lanes_args != nullptr) {  // PB.3A: every lane buffer's local shard, the largest lane's extent
        ag_in = {*lanes_tensors->k_local};
        ag_out = {lanes_tensors->k};
        ag_in.insert(ag_in.end(), lanes_tensors->k_local_extra.begin(), lanes_tensors->k_local_extra.end());
        ag_out.insert(ag_out.end(), lanes_tensors->k_extra.begin(), lanes_tensors->k_extra.end());
        ag_valid_ht = gather_valid_height_tiles(*lanes_args, *lanes_tensors->k_local);
    }
    // The gather concatenates the SP shards along the seq axis (dim 2); the reader's block-cyclic permutation
    // assumes this, so it is a fixed constant, not a configurable knob.
    constexpr int32_t ag_seq_concat_dim = 2;
    ttnn::ring_attention_all_gather_async_multi_core_with_workers_helper(
        desc,
        ag_in,
        coord,
        forward_coord,
        backward_coord,
        ag_out,
        ag_seq_concat_dim,
        fused.num_links,
        ring_size,
        transport_rank,
        fused.topology,
        fused.ag_semaphore,
        fused.ag_sub_device_id,
        ag_sig,
        ccl_core_grid_offset,
        // COL_MAJOR so the reserved-column offset lays the workers DOWN the free column ((compute_cols_x,0),
        // (compute_cols_x,1), ...) instead of running off the right grid edge as row-major would.
        ttnn::ccl::CoreAllocationStrategy::COL_MAJOR,
        gather_slice_idx,
        ag_valid_ht,
        // All FIVE trace-safe arguments together, not three: the helper's metadata path derives the slot
        // AND the valid length on-device, and an absent kv_actual_isl resolves to a default (HOST-storage)
        // Tensor rather than being treated as unused. cache_batch_idx_tensor may legitimately be empty
        // while chunk_start_idx_tensor is set (kv_deduped gathers a BATCH-1 slab).
        /*slot_id=*/tensors.cache_batch_idx_tensor,
        // SYNC with gather_valid_height_tiles above: under KV dedup (key_stripe_split > 1) the HOST
        // deliberately returns nullopt, i.e. NO gather-extent bound, so the ring moves the full K. Handing
        // the helper kv_actual_isl anyway makes its metadata path narrow the extent on-device instead, and
        // the two disagree about the producer/consumer midpoint boundary this file's header calls out.
        // Withhold it on the deduped path so both paths gather the same rows.
        /*kv_actual_isl=*/
        args.key_stripe_split > 1 ? std::optional<ttnn::Tensor>{} : tensors.chunk_start_idx_tensor,
        /*chunk_local_tiles=*/
        has_meta ? args.block_cyclic->chunk_local / tt::constants::TILE_HEIGHT : 0,
        /*kv_cache_num_layers=*/args.index_cache_num_layers,
        /*kv_cache_layer_idx=*/args.index_cache_layer_idx,
        // This consumer uses midpoint/completion readiness rather than diametric split forwarding.
        /*split_forwarding_enabled=*/false,
        /*partial_readiness_enabled=*/partial_readiness_enabled,
        rank_mapping);

    log_debug(
        tt::LogOp,
        "indexer_score FUSED tensor_rank={} ring_size={} transport_rank={} fwd_exp={} bwd_exp={} grid={}x{}(+{} ag) "
        "rows_used={} cols_used={} work_unit_count={} k_mcast={} q_mcast={}",
        tensor_rank,
        ring_size,
        transport_rank,
        rw.forward_writes_expected,
        rw.backward_writes_expected,
        compute_cols_x,
        grid_y,
        reserved_cols,
        rows_used,
        cols_used,
        work_unit_count,
        k_mcast_on,
        q_mcast_on);

    return desc;
}

// PB.3A lane_rows > 0: this device's lane attributes and tensors (lane_attributes), the call's for the gather.
ProgramDescriptor build_ring_program_descriptor(
    const operation_attributes_t& args,
    const tensor_args_t& tensors,
    const Tensor& out,
    const ttnn::MeshCoordinate& coord) {
    if (args.has_lane_ranges()) {  // PB.7C: every device the call's tensors; its ranges are runtime args
        return build_ring_program_descriptor_impl(args, tensors, out, coord, &args, &tensors);
    }
    if (args.lane_rows == 0) {
        return build_ring_program_descriptor_impl(args, tensors, out, coord, nullptr, nullptr);
    }
    const auto& q = tensors.q;
    const uint32_t tensor_rank = transport_to_tensor_rank(args, transport_rank_for(args, coord, q));
    const uint32_t tp_index = (args.tp_axis().has_value() && q.device_storage().get_coords().size() > 1)
                                  ? ttnn::ccl::get_linearized_index_from_physical_coord(q, coord, args.tp_axis())
                                  : 0u;
    const uint32_t lane = lane_of_device(args, tensor_rank, tp_index, q.logical_shape()[2]);
    const auto lane_args = lane_attributes(args, lane);
    const uint32_t b = args.lane_buffer.at(lane);
    const Tensor& k = b == 0 ? tensors.k : tensors.k_extra.at(b - 1);
    tensor_args_t lane_tensors{.q = tensors.q, .k = k, .weights = tensors.weights};
    lane_tensors.k_local = b == 0 ? *tensors.k_local : tensors.k_local_extra.at(b - 1);
    lane_tensors.chunk_start_idx_tensor = tensors.chunk_start_idx_tensor;
    lane_tensors.valid_end_tensor = tensors.valid_end_tensor;
    lane_tensors.cache_batch_idx_tensor = tensors.cache_batch_idx_tensor;
    lane_tensors.block_bias = tensors.block_bias;
    lane_tensors.block_max_out = tensors.block_max_out;
    return build_ring_program_descriptor_impl(lane_args, lane_tensors, out, coord, &args, &tensors);
}

// A full-mesh fused ring's route (snake orientation, Ring vs Linear closure) is proved here, on a program-cache
// miss, instead of in invoke on every call: proving it walks the fabric control plane. The key need not hold it:
// the program cache is per mesh device, and the device's fabric cannot change while it is open.
operation_attributes_t resolve_full_mesh_route(const operation_attributes_t& args, const Tensor& q) {
    // Only create_mesh_workload's resolved copy carries a route hash; invoke never sets one.
    if (!args.has_fused_ring() || !args.fused_ring->full_mesh || args.fused_ring->route_plan_hash.has_value()) {
        return args;
    }
    auto resolved = args;
    auto& fused = *resolved.fused_ring;
    const auto fabric_config = tt::tt_fabric::GetFabricConfig(*q.device());
    const std::array<tt::tt_fabric::Topology, 2> axis_topology{
        ttnn::ccl::get_axis_topology(q, fabric_config, 0), ttnn::ccl::get_axis_topology(q, fabric_config, 1)};
    const auto route = ttnn::operations::ccl::common::resolve_mesh_ring_plan(
        q,
        std::nullopt,
        fused.num_links,
        axis_topology,
        true,
        "ring_indexer_score_dsa",
        /*allow_open_path=*/true);
    TT_FATAL(route.has_value(), "ring_indexer_score_dsa could not resolve a direct-neighbor full-mesh route");
    TT_FATAL(
        route->plan.mesh_rows == fused.mesh_rows && route->plan.mesh_cols == fused.mesh_cols,
        "ring_indexer_score_dsa full-mesh route {}x{} does not match the {}x{} mesh it was requested for",
        route->plan.mesh_rows,
        route->plan.mesh_cols,
        fused.mesh_rows,
        fused.mesh_cols);
    fused.topology = route->topology;
    fused.snake_orientation = route->plan.orientation;
    fused.route_plan_hash = route->plan.route_plan_hash;
    return resolved;
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

std::vector<ttnn::PerDeviceRuntimeArgsWords> RingIndexerScoreDsaProgramFactory::per_device_runtime_args_words() {
    using namespace CMAKE_UNIQUE_NAMESPACE;
    namespace common = indexer_common;
    constexpr uint32_t kGeometryWords = 3;  // ChunkStart, StraddleQ, StraddleJump
    static_assert(common::writer::StraddleJump == common::writer::ChunkStart + kGeometryWords - 1);
    static_assert(common::compute::StraddleJump == common::compute::ChunkStart + kGeometryWords - 1);
    return {
        {.kernel_index = kWriterKernelIndex,
         .core = std::nullopt,
         .first_word = common::writer::ChunkStart,
         .num_words = kGeometryWords},
        {.kernel_index = kComputeKernelIndex,
         .core = std::nullopt,
         .first_word = common::compute::ChunkStart,
         .num_words = kGeometryWords},
    };
}

tt::tt_metal::WorkloadDescriptor RingIndexerScoreDsaProgramFactory::create_workload_descriptor(
    const operation_attributes_t& unresolved_args,
    const tensor_args_t& tensors,
    tensor_return_value_t& out,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    const auto args = CMAKE_UNIQUE_NAMESPACE::resolve_full_mesh_route(unresolved_args, tensors.q);
    tt::tt_metal::WorkloadDescriptor wd;
    const auto coords = tensor_coords.coords();
    wd.programs.reserve(coords.size());
    for (const auto& coord : coords) {
        auto desc = CMAKE_UNIQUE_NAMESPACE::build_ring_program_descriptor(args, tensors, out, coord);
        wd.programs.push_back({ttnn::MeshCoordinateRange(coord), std::move(desc)});
    }
    return wd;
}

RingIndexerScoreDsaMeshWorkloadFactory::cached_mesh_workload_t
RingIndexerScoreDsaMeshWorkloadFactory::create_mesh_workload(
    const operation_attributes_t& unresolved_args,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const tensor_args_t& tensors,
    tensor_return_value_t& out) {
    using namespace CMAKE_UNIQUE_NAMESPACE;
    // Program-cache miss: prove the full-mesh route once; create_workload_descriptor then sees it resolved.
    const auto args = resolve_full_mesh_route(unresolved_args, tensors.q);
    // override_runtime_arguments sets the per-device words of a merged range with SetRuntimeArgsPerDevice, so this
    // factory takes the merged programs. Bring-up fork: not with lane_rows (PB.3A: each device binds its lane's key
    // buffers, the override patches a range's lane values) or lane_ranges (PB.7C: the override patches each device's
    // range table): their override writes one device's values a range, so they keep one program per coordinate.
    const bool per_device_lanes = args.lane_rows > 0 || args.has_lane_ranges();
    auto descriptor_cached = per_device_lanes
                                 ? descriptor_adapter_t::create_mesh_workload(args, tensor_coords, tensors, out)
                                 : descriptor_adapter_t::create_mesh_workload(
                                       args, tensor_coords, tensors, out, ttnn::MergePerDevicePrograms{});
    std::unordered_map<ttnn::MeshCoordinateRange, shared_variables_t> shared_variables;
    constexpr std::array kernel_indices{
        kAllGatherReaderForwardKernelIndex,
        kAllGatherReaderBackwardKernelIndex,
        kAllGatherWriterForwardKernelIndex,
        kAllGatherWriterBackwardKernelIndex};
    for (auto& [range, program] : descriptor_cached.workload.get_programs()) {
        auto& shared = shared_variables[range];
        shared.descriptor = std::move(descriptor_cached.shared_variables.at(range));
        for (const auto& coord : range) {
            shared.device_indices.push_back(transport_to_tensor_rank(args, transport_rank_for(args, coord, tensors.q)));
            shared.tp_indices.push_back(
                (args.tp_axis().has_value() && tensors.q.device_storage().get_coords().size() > 1)
                    ? ttnn::ccl::get_linearized_index_from_physical_coord(tensors.q, coord, args.tp_axis())
                    : 0u);
        }
        if (args.lane_rows > 0) {  // per-coordinate programs (see above): one device a range
            shared.lane =
                lane_of_device(args, shared.device_indices[0], shared.tp_indices[0], tensors.q.logical_shape()[2]);
        }
        if (args.keys_gathered) {  // PB.KR: no all-gather kernels to patch
            continue;
        }
        for (size_t index = 0; index < kernel_indices.size(); ++index) {
            auto& plan = shared.ag_plans[index];
            plan.kernel_idx = kernel_indices[index];
            const auto& grid = tt::tt_metal::GetRuntimeArgs(program, plan.kernel_idx);
            for (uint32_t x = 0; x < grid.size(); ++x) {
                for (uint32_t y = 0; y < grid[x].size(); ++y) {
                    if (grid[x][y].size() != 0) {
                        plan.active_cores.emplace_back(x, y);
                    }
                }
            }
            TT_FATAL(
                !plan.active_cores.empty(),
                "indexer_score fused AG kernel {} has no runtime arguments",
                plan.kernel_idx);
        }
    }
    return {std::move(descriptor_cached.workload), std::move(shared_variables)};
}

void RingIndexerScoreDsaMeshWorkloadFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached,
    const operation_attributes_t& args,
    const tensor_args_t& tensors,
    tensor_return_value_t& out) {
    using namespace CMAKE_UNIQUE_NAMESPACE;
    if (cached.shared_variables.empty()) {
        return;
    }
    // The descriptor adapter copies one workload resource list to every coordinate's shared
    // variables. Operand order and distributed-buffer addresses therefore do not depend on range.
    // Collect fresh operands once per dispatch, preserving resolved indices and resource ownership.
    const auto collected = descriptor_adapter_t::collect_tensor_buffers(
        tensors, out, cached.shared_variables.begin()->second.descriptor.workload_descriptor);
    ttsl::SmallVector<uint32_t, 16> addresses;
    addresses.reserve(collected.buffers.size());
    for (const auto* buffer : collected.buffers) {
        addresses.push_back(buffer->address());
    }
    for (auto& [range, program] : cached.workload.get_programs()) {
        const auto& bindings = cached.shared_variables.at(range).descriptor.resolved_bindings;
        if (!bindings.cbs.empty()) {
            // Retain the general implementation for any future CB binding variant.
            tt::tt_metal::apply_resolved_bindings(program, bindings, collected.buffers);
            continue;
        }
        std::vector<std::vector<tt::tt_metal::RuntimeArgsData>>* kernel_args = nullptr;
        tt::tt_metal::RuntimeArgsData* common_args = nullptr;
        uint32_t previous_kernel = 0;
        uint32_t previous_common_kernel = 0;
        // Preserve binding order, including duplicate destinations: only cache the last lookup.
        // References remain local to this apply and never survive dispatch storage retargeting.
        for (const auto& binding : bindings.rt_args) {
            if (binding.is_common) {
                if (common_args == nullptr || previous_common_kernel != binding.kernel_idx) {
                    common_args = &tt::tt_metal::GetCommonRuntimeArgs(program, binding.kernel_idx);
                    previous_common_kernel = binding.kernel_idx;
                }
                (*common_args)[binding.arg_idx] = addresses[binding.tensor_buffer_idx];
                continue;
            }
            if (kernel_args == nullptr || previous_kernel != binding.kernel_idx) {
                kernel_args = &tt::tt_metal::GetRuntimeArgs(program, binding.kernel_idx);
                previous_kernel = binding.kernel_idx;
            }
            (*kernel_args)[binding.core.x][binding.core.y][binding.arg_idx] = addresses[binding.tensor_buffer_idx];
        }
    }

    const auto& semaphores = args.fused_ring->ag_semaphore;
    TT_FATAL(semaphores.size() >= 2, "indexer_score fused override requires two AG semaphores");
    const ScalarControls scalar_controls{
        .chunk_start = args.chunk_start_idx,
        .kv_len = args.kv_len.value_or(tensors.k.logical_shape()[2]),
        .cache_batch = args.cache_batch_idx.value_or(0),
        .num_layers = args.index_cache_num_layers,
        .layer_index = args.index_cache_layer_idx,
        .block_max_from_tiles = tt::div_up(args.block_max_from_length, tt::constants::TILE_WIDTH),
        .backward_semaphore = static_cast<uint32_t>(semaphores[0].address()),
        .forward_semaphore = static_cast<uint32_t>(semaphores[1].address()),
        .lane_lo = args.natural_query_lane_lo,
        .lane_hi = args.natural_query_lane_hi};
    auto& previous_controls = cached.shared_variables.begin()->second.scalar_controls;
    const bool ranges = args.has_lane_ranges();       // PB.7C: each device its ranges, every call
    const bool lanes = args.lane_rows > 0 || ranges;  // PB.3A: each range its lane's values, every call
    if (previous_controls == scalar_controls && !lanes) {
        return;
    }
    const auto changed = [&](auto member) {
        return !previous_controls || (*previous_controls).*member != scalar_controls.*member;
    };
    // (PB.3M lane_own_extent: every input's extent is its own lanes', which change with the lanes: every call)
    const bool update_extent = changed(&ScalarControls::kv_len) || changed(&ScalarControls::cache_batch) ||
                               (lanes && (args.lane_own_extent || ranges));
    const bool update_metadata = changed(&ScalarControls::num_layers) || changed(&ScalarControls::layer_index);
    const bool update_consumer = update_extent || update_metadata || changed(&ScalarControls::chunk_start) ||
                                 changed(&ScalarControls::lane_lo) || changed(&ScalarControls::lane_hi) || lanes ||
                                 changed(&ScalarControls::block_max_from_tiles);
    const bool update_semaphores =
        changed(&ScalarControls::backward_semaphore) || changed(&ScalarControls::forward_semaphore);

    // Buffer addresses were rebound above. Refresh only the hash-excluded controls that changed.
    using tt::tt_metal::GetRuntimeArgs;

    const auto& q = tensors.q;
    const auto& k = tensors.k;
    const auto& k_local = *tensors.k_local;
    const bool has_slot_metadata = tensors.has_cache_slot_metadata();
    PersistentCacheArgs pcache{};
    uint32_t k_local_batch_page_offset = 0;
    if (update_consumer) {
        pcache = persistent_cache_args(args, k);
        // Indexed gathers target slot zero of the batch-1 scratch.
        if (args.cache_batch_idx.has_value() || has_slot_metadata) {
            pcache.k_batch_page_offset = 0;
        }
        if (!has_slot_metadata) {
            const auto& shape = k_local.logical_shape();
            const uint32_t local_slot_pages =
                (shape[2] / tt::constants::TILE_HEIGHT) * (shape[3] / tt::constants::TILE_WIDTH);
            k_local_batch_page_offset = scalar_controls.cache_batch * local_slot_pages;
        }
    }
    const uint32_t slot_metadata_address =
        update_metadata && has_slot_metadata ? tensors.cache_batch_idx_tensor->mesh_buffer().address() : 0u;
    const uint32_t ag_meta_base = ag_rt::reader_metadata_base(/*num_inputs=*/1);
    std::array<ttsl::SmallVector<std::pair<uint32_t, uint32_t>, 9>, 4> ag_updates;
    if (update_semaphores) {
        ag_updates[0].emplace_back(ag_rt::kReaderReadySemaphoreFieldOffset, scalar_controls.forward_semaphore);
        ag_updates[1].emplace_back(ag_rt::kReaderReadySemaphoreFieldOffset, scalar_controls.backward_semaphore);
        ag_updates[2].emplace_back(ag_rt::kWriterReadySemaphoreFieldOffset, scalar_controls.forward_semaphore);
        ag_updates[3].emplace_back(ag_rt::kWriterReadySemaphoreFieldOffset, scalar_controls.backward_semaphore);
    }
    if (update_extent && !args.keys_gathered) {
        const auto& shape = k_local.padded_shape();
        const uint32_t Ht = shape[2] / tt::constants::TILE_HEIGHT;
        const uint32_t Wt = shape[3] / tt::constants::TILE_WIDTH;
        const uint32_t input_batch_base = ag_rt::input_batch_base_pages(scalar_controls.cache_batch, shape[1], Ht, Wt);
        const auto valid_Ht = gather_valid_height_tiles(args, k_local);
        // (PB.3A lanes: one descriptor block a gathered input, each its own rows: its extent clamped as the helper
        // clamps it at creation, min(valid, its rows))
        const uint32_t n_inputs = 1 + static_cast<uint32_t>(tensors.k_extra.size());
        TT_FATAL(n_inputs == 1 || !has_slot_metadata, "indexer_score lanes: no cache-slot metadata");
        for (uint32_t in = 0; in < n_inputs; ++in) {
            const auto& in_shape = in == 0 ? shape : tensors.k_local_extra[in - 1].padded_shape();
            const uint32_t in_Ht = in_shape[2] / tt::constants::TILE_HEIGHT;
            const auto in_valid_Ht = ranges ? range_buffer_valid_height_tiles(args, k_local, in)  // PB.7C
                                     : args.lane_own_extent
                                         ? lane_buffer_valid_height_tiles(args, k_local, in)  // PB.3M
                                         : valid_Ht;
            const uint32_t valid_pages = std::min(in_valid_Ht.value_or(in_Ht), in_Ht) * Wt;
            const uint32_t block = in * ag_rt::kTensorDescriptorFieldCount;
            for (size_t i : {0u, 1u}) {
                ag_updates[i].emplace_back(
                    ag_rt::kReaderRuntimeArgHeaderCount + block + ag_rt::kInputBatchBaseFieldOffset, input_batch_base);
                ag_updates[i].emplace_back(
                    ag_rt::kReaderRuntimeArgHeaderCount + block + ag_rt::kValidPagesFieldOffset, valid_pages);
            }
            for (size_t i : {2u, 3u}) {
                ag_updates[i].emplace_back(
                    ag_rt::kWriterRuntimeArgHeaderCount + block + ag_rt::kValidPagesFieldOffset, valid_pages);
            }
        }
    }
    for (auto& [range, program] : cached.workload.get_programs()) {
        auto& shared = cached.shared_variables.at(range);

        // Visit each AG kernel/core once for all of its changing scalars. The largest field
        // bounds-check implies every field in this fixed table fits; empty AG cores stay skipped.
        const auto& ag_plans = shared.ag_plans;
        const auto patch_fields = [&](size_t plan_index, const auto& fields) {
            const auto& plan = ag_plans.at(plan_index);
            const bool patch_metadata = update_metadata && has_slot_metadata &&
                                        (plan.kernel_idx == kAllGatherReaderForwardKernelIndex ||
                                         plan.kernel_idx == kAllGatherReaderBackwardKernelIndex);
            if (fields.empty() && !patch_metadata) {
                return;
            }
            uint32_t max_slot = 0;
            for (const auto& [slot, value] : fields) {
                max_slot = std::max(max_slot, slot);
            }
            if (patch_metadata) {
                max_slot = std::max(max_slot, ag_meta_base + ag_rt::kReaderMetadataLayerIdxOffset);
            }
            auto& grid_args = GetRuntimeArgs(program, plan.kernel_idx);
            for (const auto& core : plan.active_cores) {
                auto& core_args = grid_args.at(core.x).at(core.y);
                TT_FATAL(
                    max_slot < core_args.size(),
                    "indexer_score fused override: scalar slot {} out of range (size {}) for kernel {}",
                    max_slot,
                    core_args.size(),
                    plan.kernel_idx);
                if (patch_metadata) {
                    // Buffer bindings have already been refreshed. Anchor the metadata layout on
                    // that address before updating the hash-excluded layer controls.
                    TT_FATAL(
                        core_args[ag_meta_base + ag_rt::kReaderMetadataSlotIdOffset] == slot_metadata_address,
                        "indexer_score fused override: all-gather metadata address does not match its argument layout");
                    core_args[ag_meta_base + ag_rt::kReaderMetadataNumLayersOffset] = args.index_cache_num_layers;
                    core_args[ag_meta_base + ag_rt::kReaderMetadataLayerIdxOffset] = args.index_cache_layer_idx;
                }
                for (const auto& [slot, value] : fields) {
                    core_args[slot] = value;
                }
            }
        };
        if (update_consumer) {
            const bool lane = args.lane_rows > 0;
            const auto lane_args = lane ? lane_attributes(args, shared.lane) : operation_attributes_t{};
            const auto& a = lane ? lane_args : args;
            TT_FATAL(
                !lanes || shared.device_indices.size() == 1,
                "indexer_score lanes / lane_ranges: one device a program range (got {})",
                shared.device_indices.size());
            if (ranges) {  // PB.7C: the device's range table, the last words of each kernel's common args
                const auto t = range_table(
                    args,
                    range_slot(args, shared.device_indices[0], shared.tp_indices[0], tensors.q.logical_shape()[2]));
                const auto put = [&](uint32_t kernel, uint32_t tail) {
                    auto& c = tt::tt_metal::GetCommonRuntimeArgs(program, kernel);
                    TT_FATAL(c.size() >= t.size() + tail, "indexer_score lane_ranges: common args too short");
                    const size_t base = c.size() - tail - t.size();
                    for (size_t i = 0; i < t.size(); ++i) {
                        c[base + i] = t[i];
                    }
                };
                put(kReaderKernelIndex, 2 * indexer_ranges::kBuffersMax);
                put(kWriterKernelIndex, 0);
                put(kComputeKernelIndex, 0);
            }
            if (lane) {  // (the lane's kv_len; the buffers are the call's, k_extra's shape is k's)
                const auto lane_pcache = persistent_cache_args(a, k);
                pcache.kv_len_tiles = lane_pcache.kv_len_tiles;
            }
            namespace common = indexer_common;
            // The causal geometry of each device of the range: the program's own words when the range is one device,
            // per-device runtime args (merged program) otherwise, set only when a device's value changed.
            std::vector<uint32_t> geometry;
            geometry.reserve(shared.device_indices.size() * 3);
            for (size_t i = 0; i < shared.device_indices.size(); ++i) {
                const auto geom =
                    device_causal_geometry(a, shared.device_indices[i], shared.tp_indices[i], q.logical_shape()[2]);
                geometry.insert(
                    geometry.end(), {geom.chunk_start_tiles, geom.straddle_q_tile, geom.straddle_jump_tiles});
            }
            if (geometry != shared.geometry) {
                if (shared.device_indices.size() == 1) {
                    auto& compute_common = tt::tt_metal::GetCommonRuntimeArgs(program, kComputeKernelIndex);
                    auto& writer_common = tt::tt_metal::GetCommonRuntimeArgs(program, kWriterKernelIndex);
                    for (uint32_t w = 0; w < 3; ++w) {
                        compute_common.at(common::compute::ChunkStart + w) = geometry[w];
                        writer_common.at(common::writer::ChunkStart + w) = geometry[w];
                    }
                } else {
                    tt::tt_metal::distributed::SetRuntimeArgsPerDevice(
                        cached.workload,
                        range,
                        kComputeKernelIndex,
                        std::nullopt,
                        common::compute::ChunkStart,
                        3,
                        geometry);
                    tt::tt_metal::distributed::SetRuntimeArgsPerDevice(
                        cached.workload,
                        range,
                        kWriterKernelIndex,
                        std::nullopt,
                        common::writer::ChunkStart,
                        3,
                        geometry);
                }
                shared.geometry = std::move(geometry);
            }
            auto& reader_common = tt::tt_metal::GetCommonRuntimeArgs(program, kReaderKernelIndex);
            reader_common.at(common::reader::BatchOffset) = pcache.k_batch_page_offset;
            reader_common.at(common::reader::KvLength) = pcache.kv_len_tiles;
            reader_common.at(common::reader::LocalBatchOffset) = k_local_batch_page_offset;
            reader_common.at(common::reader::NumLayers) = args.index_cache_num_layers;
            reader_common.at(common::reader::LayerIndex) = args.index_cache_layer_idx;
            auto& compute_common = tt::tt_metal::GetCommonRuntimeArgs(program, kComputeKernelIndex);
            compute_common.at(common::compute::KvLength) = pcache.kv_len_tiles;
            compute_common.at(common::compute::BlockMaxFrom) = scalar_controls.block_max_from_tiles;
            auto& writer_common = tt::tt_metal::GetCommonRuntimeArgs(program, kWriterKernelIndex);
            writer_common.at(common::writer::KvLength) = pcache.kv_len_tiles;
            writer_common.at(common::writer::BlockMaxFrom) = scalar_controls.block_max_from_tiles;
        }

        // Semaphore rotation need not rewrite the unchanged extent or consumer geometry.
        for (size_t i = 0; i < ag_updates.size() && !args.keys_gathered; ++i) {
            patch_fields(i, ag_updates[i]);
        }
    }
    previous_controls = scalar_controls;
}

}  // namespace ttnn::operations::bringup::ds41::indexer_score::program
