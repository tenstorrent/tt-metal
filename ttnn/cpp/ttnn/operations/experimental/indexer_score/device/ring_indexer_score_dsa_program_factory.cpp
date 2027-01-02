// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ring_indexer_score_dsa_program_factory.hpp"

#include <algorithm>
#include <array>
#include <initializer_list>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>  // tt::tile_size
#include <tt-metalium/utils/work_split.hpp>          // corerange_to_cores
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt_stl/small_vector.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include "hostdevcommon/kernel_structs.h"  // tt::CBIndex

#include "ttnn/operations/transformer/sdpa/device/ring_fusion.hpp"  // RingSDPAFusedOpSignaler
#include "ttnn/operations/ccl/ccl_common.hpp"                       // linearized index / neighbor / fwd-bwd config
#include "ttnn/operations/ccl/common/host/mesh_ring_plan.hpp"
#include "ttnn/operations/ccl/ccl_op_fusion.hpp"  // AllGatherFusedOpSignaler
// Single-ring transport for axis gathers and meshes without disjoint cycles.
#include "ttnn/operations/experimental/ccl/ring_attention_all_gather_async/device/ring_attention_all_gather_async_multi_core_with_workers_program_factory.hpp"

#include "indexer_score_host_common.hpp"  // shared causal geometry / device index / persistent-cache args
#include "ring_indexer_gather_plan.hpp"
#include "ring_indexer_score_schedule.hpp"
#include "kernels/indexer_ring_schedule.hpp"
#include "kernels/indexer_score_cb.hpp"
#include "kernels/indexer_score_runtime_args.hpp"
#include "kernels/indexer_score_work_split.hpp"

namespace ttnn::operations::experimental::indexer_score::program {

namespace ag_rt = ttnn::ring_attention_all_gather_async_detail;
namespace ag_sem = ttnn::experimental::prim::ring_attention_all_gather_async_dynamic;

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
// SYNC with compute_gather_valid_Ht() in the AG metadata helper and ShardMajorWorkUnitSpan::gathered_shard_tiles()
// in indexer_score_common.hpp. All three define the producer/consumer midpoint boundary.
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

uint32_t valid_gather_pages(const operation_attributes_t& args, const Tensor& local) {
    const auto height = gather_valid_height_tiles(args, local);
    return height ? *height * (local.logical_shape()[3] / tt::constants::TILE_WIDTH) : cache_slot_pages(local);
}

using PortPlacement = IndexerScoreProgramConfig::PortPlacement;

bool use_row_ports(const operation_attributes_t& args) {
    // Spread the ports along the Ethernet row for long contexts. A column keeps
    // one Q multicast per group. Choose once per program, even for a short prefix.
    return args.program_config.port_placement != PortPlacement::Column;
}

// A band stays on one cycle. Each chip's consumers can start the next pair of source ranks
// as soon as that hop is complete, even though the cycles visit those ranks in different orders.
std::optional<detail::BandPlan> plan_banded_gather(const operation_attributes_t& args, const tensor_args_t& tensors) {
    const auto& fused = *args.fused_ring;
    auto* device = tensors.q.device();
    const auto grid = device->compute_with_storage_grid_size();
    const auto groups = tensors.q.logical_shape()[2] / args.program_config.q_chunk_size;
    // Two complete query groups must fit across a row with space for the two
    // transposed columns. Other geometries use the regular column-reserved grid.
    if (!fused.multi_ring_candidate() || !args.block_cyclic ||
        args.block_cyclic->sp != fused.mesh_rows * fused.mesh_cols || args.key_stripe_split != 1 ||
        args.key_compression_ratio != 1 || tensors.k.logical_shape()[0] != 1 || device->arch() != tt::ARCH::BLACKHOLE ||
        groups < 4 || grid.y != 2 * groups || grid.x != grid.y + 2 ||
        !ag_rt::uses_output_bank_owned_schedule({*tensors.k_local}, {tensors.k}, 2)) {
        return std::nullopt;
    }
    const uint32_t width = tensors.k.logical_shape()[3] / tt::constants::TILE_WIDTH;
    const uint32_t height = tensors.k_local->logical_shape()[2] / tt::constants::TILE_HEIGHT;
    const uint32_t unit = k_chunk_tiles(args.program_config, height);
    const uint32_t bands = units_in_group(unit, height) * fused.mesh_rows * fused.mesh_cols;
    if (band_row_blocks(groups, bands, grid.x - 1, grid.y) != 2) {
        return std::nullopt;
    }
    return detail::BandPlan::make(fused, *tensors.k_local, unit * width, use_row_ports(args));
}

// One device's fused program: indexer compute (banded schedule, DSA path) + co-scheduled all-gather.
ProgramDescriptor build_ring_program_descriptor(
    const operation_attributes_t& args,
    const tensor_args_t& tensors,
    const Tensor& out,
    const ttnn::MeshCoordinate& coord,
    const detail::BandPlan* bands) {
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
    const uint32_t tp_index = tp_index_for(args, coord, q);
    const auto geom = device_causal_geometry(args, tensor_rank, tp_index, Sq);
    const uint32_t chunk_t = geom.chunk_start_tiles;

    const uint32_t Sqt = Sq / tt::constants::TILE_HEIGHT;
    const uint32_t Tt = T / tt::constants::TILE_WIDTH;
    const uint32_t Dt = D / tt::constants::TILE_WIDTH;

    const auto& cfg = args.program_config;
    const uint32_t QC = cfg.q_chunk_size / tt::constants::TILE_HEIGHT;
    const uint32_t G = 1;

    const auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        ttnn::get_compute_kernel_config_args(q.device()->arch(), args.compute_kernel_config);

    // Keep the logical banded-product schedule independent of worker placement.
    // Reserving a logical column preserves all query groups. Removing a row can
    // halve rows_for_groups() when the group count divides the physical height.
    const auto phys_grid = q.device()->compute_with_storage_grid_size();
    const uint32_t grid_y = phys_grid.y;  // full compute-grid height (all rows kept for compute)
    TT_FATAL(fused.num_links >= 1, "indexer_score fused: num_links must be >= 1 (got {})", fused.num_links);
    const uint32_t ag_worker_cores = fused.num_links * ag_rt::kRingDirectionCount;
    const uint32_t reserved_cols = (ag_worker_cores + grid_y - 1) / grid_y;  // columns needed to hold the workers
    TT_FATAL(phys_grid.x > reserved_cols, "indexer_score fused: grid too small to reserve {} AG cols", reserved_cols);
    const uint32_t compute_cols_x = phys_grid.x - reserved_cols;

    const uint32_t ring_size = ring_size_for(args, q);  // shared with validate/signaler (same ring extent)
    TT_FATAL(ring_size <= 32, "indexer_score fused: Ring size {} exceeds the consumer gate capacity 32", ring_size);
    const uint32_t sll_t = Tt / ring_size;          // physical tiles per SP shard in gathered K
    const uint32_t KC = k_chunk_tiles(cfg, sll_t);  // units never cross a shard
    // The two-marker protocol requires both ring directions to carry slices. Linear topologies and a two-chip
    // ring leave one direction with no targets, whose writer intentionally discards its local packet stream.
    const bool partial_readiness_enabled = !bands && fused.topology == ttnn::ccl::Topology::Ring && ring_size > 2 &&
                                           ag_rt::uses_output_bank_owned_schedule({k_local}, {k}, /*dim=*/2);
    const uint32_t units_per_shard = units_in_group(KC, sll_t);
    const uint32_t work_unit_count = ring_size * units_per_shard;
    const uint32_t group_count = Sqt / QC;                             // q-groups (banded schedule rows)
    const uint32_t group_rows = rows_for_groups(group_count, grid_y);  // grid rows per group (k-mcast)
    const uint32_t group_phases = group_count / group_rows;  // phase-stack count (groups per row, round-robin)
    // A zero-band core is harmless for a single group phase, and retaining the ring-wide basis preserves the
    // measured production and partial-readiness receiver grids. With multiple phases, however, its compute
    // kernel returns while its reader can block on the next single-buffered q/w multicast. Size that geometry
    // from one shard so every participating lane has at least one unit in every wave.
    const uint32_t lane_sizing_units = group_phases > 1 ? units_per_shard : work_unit_count;
    const uint32_t cols_used = cols_for_bands(lane_sizing_units, compute_cols_x);
    const uint32_t num_blocks =
        band_row_blocks(group_count, lane_sizing_units, compute_cols_x, grid_y);  // row-block reps
    const uint32_t rows_used = group_rows * num_blocks;                           // grid rows used by compute

    // Group physical SP shards by their ring-arrival wave (the local shard is wave 0). Work units never cross a
    // shard boundary, so each has exactly one readiness dependency. RingIdSequencer already emits each wave in
    // the desired paired-direction order; preserve it directly rather than reconstructing and sorting it later.
    const auto rw = ring_schedule::ring_writes_for(ring_size, transport_rank, fused.topology);
    std::vector<uint32_t> shard_order;
    if (bands) {
        const auto& order = bands->chips[detail::BandPlan::index(coord)].arrivals;
        shard_order.assign(order.begin(), order.end());
    } else {
        for (const auto& wave : ring_schedule::arrival_waves(ring_size, transport_rank, rw)) {
            for (const auto shard : wave) {
                shard_order.push_back(transport_to_tensor_rank(args, shard));
            }
        }
    }

    const bool folded = bands && use_row_ports(args);
    const auto worker = [&](uint32_t col, uint32_t row) -> CoreCoord {
        const auto [x, y] = indexer_ring_schedule::worker(folded, group_rows, col, row);
        return {x, y};
    };
    CoreRangeSet core_ranges(CoreRange({0, 0}, {cols_used - 1, rows_used - 1}));
    if (folded) {
        TT_FATAL(
            num_blocks == 2 && group_phases == 1 && cols_used == phys_grid.x - 1,
            "Multi-ring scoring needs two complete query groups");
        // Use every row below the ports, plus the two middle cores between the ports.
        core_ranges = CoreRangeSet(std::vector<CoreRange>{
            CoreRange({0, 1}, {phys_grid.x - 1, phys_grid.y - 1}),
            CoreRange({group_rows, 0}, {phys_grid.x - group_rows - 1, 0})});
    }
    // The folded grid still uses the same Cartesian physical-axis lookup as the rectangular grid.
    const uint32_t grid_cols = folded ? phys_grid.x : cols_used;
    std::vector<std::vector<CoreCoord>> phys(rows_used, std::vector<CoreCoord>(grid_cols));
    for (uint32_t row = 0; row < rows_used; ++row) {
        for (uint32_t col = 0; col < grid_cols; ++col) {
            phys[row][col] = q.device()->worker_core_from_logical_core(CoreCoord{col, row});
        }
    }

    // k-mcast shares a block's band-chunk down its group_rows rows; q/w-mcast needs >1 column along a row.
    const uint32_t k_mcast_on = (group_rows > 1) ? 1u : 0u;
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

    const tt::DataFormat q_fmt = matmul_input_format(q);
    const tt::DataFormat k_fmt = matmul_input_format(k);

    // CB allocation (DSA: relu, no block-pool). Slot order == CbArg; index continuous from c_0.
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
    const uint32_t k_cols_per_pass = k_cols_per_pass_for(KC);
    make_indexer_cbs(
        make_cb, {Hi, QC, KC, Dt, q_fmt, k_fmt, /*apply_relu=*/true, /*block_tiles=*/0u, args.key_compression_ratio});

    // The reader publishes one copy of the derived geometry to each single-consumer mailbox. Allocate these
    // after the shared CB slots so the classic factory's indices remain unchanged.
    const bool has_meta = tensors.has_chunk_start_metadata();
    const bool has_slot_meta = tensors.has_cache_slot_metadata();
    uint32_t cb_meta_derived = 0, cb_meta_writer = 0, cb_meta_slot = 0;
    if (has_meta || has_slot_meta) {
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
        if (has_slot_meta) {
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
    const uint32_t bf16_tile = tt::tile_size(tt::DataFormat::Float16_b);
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
            indexer_ring_schedule::block_max_slice_phases(group_phases) * QC * tt::constants::TILE_HEIGHT;
        const uint32_t slice_bytes =
            indexer_ring_schedule::block_max_slice_entries(Tt, num_blocks * cols_used) * sizeof(uint16_t);
        make_cb(
            cb_max_slice_arg, tt::div_up(slice_rows * slice_bytes, bf16_tile), tt::DataFormat::Float16_b, bf16_tile);
    }
    // Validate checked the shared CBs; the metadata mailboxes and block maxima add to them.
    uint64_t cb_bytes = 0;
    for (const auto& cb : desc.cbs) {
        cb_bytes += cb.total_size;
    }
    const uint64_t l1_bytes = l1_bytes_for_cbs(q);
    TT_FATAL(
        cb_bytes < l1_bytes,
        "ring_indexer_score_dsa: the circular buffers need {} B ({} B of L1 available); lower q_chunk_size or "
        "k_chunk_size",
        cb_bytes,
        l1_bytes);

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
                signal_cores.push_back(worker(col, blk * group_rows));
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
    const uint32_t slice_slots = has_block_max ? indexer_ring_schedule::block_max_slice_phases(group_phases) : 0;
    std::array<uint32_t, 2> slice_landed_sems{}, slice_freed_sems{};
    for (uint32_t slot = 0; slot < slice_slots; ++slot) {
        slice_landed_sems[slot] = push_sem(0);
        slice_freed_sems[slot] = push_sem(0);
    }
    const uint32_t fused_sem0 = push_sem(0);
    const uint32_t fused_sem1 = push_sem(0);
    if (bands) {
        // Each worker reports arrivals independently. Reserve contiguous semaphore
        // IDs so a reader only needs the base and its cycle/direction.
        for (uint32_t i = 2; i < bands->worker_count(); ++i) {
            push_sem(0);
        }
    }
    sdpa_sig.fused_op_receiver_signal_semaphores = {fused_sem0, bands ? fused_sem0 : fused_sem1};
    sdpa_sig.num_fused_op_cores_to_signal = static_cast<uint32_t>(sdpa_sig.fused_op_receiver_cores_noc.size());
    sdpa_sig.initialized_fused_op = true;

    // Compile-time args (common dims + CB indices).
    const std::vector<uint32_t> common_ct =
        common_compile_args(cb_id, Hi, Sqt, Tt, Dt, QC, KC, G, /*block_tiles=*/0u, args.key_compression_ratio);

    // Positional args after the common ones are the TensorAccessors (placeholder q accessors when unused).
    const bool has_valid_end = tensors.has_valid_end_metadata();
    std::vector<uint32_t> reader_ct = common_ct;
    tt::tt_metal::TensorAccessorArgs(q.mesh_tensor()).append_to(reader_ct);
    tt::tt_metal::TensorAccessorArgs(k.mesh_tensor()).append_to(reader_ct);
    tt::tt_metal::TensorAccessorArgs(w.mesh_tensor()).append_to(reader_ct);
    tt::tt_metal::TensorAccessorArgs(k_local.mesh_tensor()).append_to(reader_ct);  // local SP shard (AG input)
    tt::tt_metal::TensorAccessorArgs(has_meta ? tensors.chunk_start_idx_tensor->mesh_tensor() : q.mesh_tensor())
        .append_to(reader_ct);
    tt::tt_metal::TensorAccessorArgs(has_slot_meta ? tensors.cache_batch_idx_tensor->mesh_tensor() : q.mesh_tensor())
        .append_to(reader_ct);
    tt::tt_metal::TensorAccessorArgs(has_valid_end ? tensors.valid_end_tensor->mesh_tensor() : q.mesh_tensor())
        .append_to(reader_ct);
    std::vector<uint32_t> writer_ct = common_ct;
    tt::tt_metal::TensorAccessorArgs(out.mesh_tensor()).append_to(writer_ct);
    // The block maxima tensor's accessor (the output's when absent, keeping the layout fixed).
    tt::tt_metal::TensorAccessorArgs(has_block_max ? tensors.block_max_output->mesh_tensor() : out.mesh_tensor())
        .append_to(writer_ct);
    const std::vector<uint32_t>& compute_ct = common_ct;

    const RingAttentionRankMapping rank_mapping{
        .full_mesh = fused.full_mesh,
        .orientation = fused.snake_orientation,
        .mesh_rows = fused.mesh_rows,
        .mesh_cols = fused.mesh_cols,
        .column_major_ranks = fused.column_major};
    IndexerKernelArgs kernel_args;
    kernel_args.schedule_blocks = num_blocks;
    kernel_args.schedule_group_rows = group_rows;
    kernel_args.schedule_groups = group_phases;
    kernel_args.schedule_ring_size = ring_size;
    kernel_args.schedule_units = units_per_shard;
    kernel_args.schedule_cols = cols_used;
    kernel_args.k_cols_per_pass = k_cols_per_pass;
    kernel_args.out_page_bytes = T * out.element_size();  // row-major page = one output row (no pooling)
    kernel_args.k_mcast = k_mcast_on;
    kernel_args.q_mcast = q_mcast_on;
    kernel_args.k_send_sem = k_send_sem;
    kernel_args.k_recv_sem = k_recv_sem;
    kernel_args.k_valid_sem = k_valid_sem;
    kernel_args.q_send_sem = q_send_sem;
    kernel_args.q_recv_sem = q_recv_sem;
    kernel_args.q_valid_sem = q_valid_sem;
    kernel_args.block_cyclic = block_cyclic_compile_args(args, Tt);
    kernel_args.fused_ring = true;
    kernel_args.physical_sp = ring_size;
    kernel_args.full_mesh_rank_mapping = rank_mapping_compile_time_arg(rank_mapping);
    kernel_args.snake_orientation = static_cast<uint32_t>(rank_mapping.orientation);
    kernel_args.rank_mapping_mesh_rows = rank_mapping.mesh_rows;
    kernel_args.rank_mapping_mesh_cols = rank_mapping.mesh_cols;
    kernel_args.partial_readiness = partial_readiness_enabled;
    kernel_args.band_rings = bands ? bands->rings : 1u;
    kernel_args.band_links = bands ? bands->links_per_direction : 0u;
    kernel_args.folded_grid = folded;
    kernel_args.metadata_mode = has_meta;
    kernel_args.meta_rt_base = indexer_common::reader::ChunkMetadata;
    if (has_meta) {
        kernel_args.cb_meta_derived = cb_meta_derived;
        kernel_args.cb_meta_writer = cb_meta_writer;
        kernel_args.meta_sq = Sq;
        // Same predicate the host uses in device_causal_geometry(), so the reader picks the same causal
        // branch. NOT sp_axis alone: a fused full-mesh ring is rotation-exact without a named SP axis.
        kernel_args.meta_rotation_exact = program::rotation_exact_sp_geometry(args) ? 1u : 0u;
        // Geometry split, so the reader can recover the sp/chunk_local that device_causal_geometry uses: the
        // key-stripe split (tp under KV dedup) times the full-mesh query regrouping (mesh_cols on a fused
        // full-mesh ring, see query_geometry_split).
        kernel_args.meta_key_stripe_split = args.key_stripe_split * program::query_geometry_split(args);
    }
    // The slot and valid-end rt bases go in UNCONDITIONALLY: the kernel decides from the common arg's VALUE
    // (0 = absent), and a 0 base would alias slot 0 (q's address, never 0) and read as "supplied".
    kernel_args.slot_rt_base = indexer_common::reader::SlotMetadata;
    if (has_slot_meta) {
        // Shape-derived, and therefore already hashed: the per-(user, layer) page stride the reader multiplies
        // its on-device recomposed slot by, and the slot count that bounds it.
        kernel_args.slot_local_pages = cache_slot_pages(k_local);
        kernel_args.cb_meta_slot = cb_meta_slot;
        kernel_args.slot_cache_extent = static_cast<uint32_t>(k_local.logical_shape()[0]);
    }
    kernel_args.vend_rt_base = static_cast<uint32_t>(indexer_common::reader::ValidEnd);
    kernel_args.block_max_out = has_block_max;
    kernel_args.block_max_row_bytes = scratch_pitch;
    const KernelDescriptor::NamedCompileTimeArgs named_args = kernel_args.named();

    const std::string kdir = "ttnn/cpp/ttnn/operations/experimental/indexer_score/device/kernels/";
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
    if (bands) {
        // Each scorer selects a pair of opposite NoCs from its physical position.
        using tt::tt_metal::DataMovementConfigDescriptor;
        using tt::tt_metal::DataMovementProcessor;
        using tt::tt_metal::NOC;
        using tt::tt_metal::NOC_MODE;
        reader_kernel.config = DataMovementConfigDescriptor{
            .processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_0, .noc_mode = NOC_MODE::DM_DYNAMIC_NOC};
        writer_kernel.config = DataMovementConfigDescriptor{
            .processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_1, .noc_mode = NOC_MODE::DM_DYNAMIC_NOC};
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

    reader_kernel.named_compile_time_args = named_args;
    writer_kernel.named_compile_time_args = named_args;
    compute_kernel.named_compile_time_args = named_args;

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
        (args.cache_batch_idx.has_value() || has_slot_meta) ? 0u : pcache.k_batch_page_offset;
    // Metadata path: leave the offset at 0 and let the reader derive it from the on-device user id.
    const uint32_t k_local_batch_page_offset =
        has_slot_meta ? 0u : args.cache_batch_idx.value_or(0) * cache_slot_pages(k_local);
    const uint32_t kv_len_tiles = pcache.kv_len_tiles;

    std::vector<uint32_t> fused_rt;
    sdpa_sig.push_ring_sdpa_fused_op_rt_args(fused_rt);
    TT_FATAL(fused_rt.size() == indexer_rt::reader::FusedRingWidth, "indexer_score fused ring argument layout drifted");

    for (uint32_t row = 0; row < rows_used; ++row) {
        for (uint32_t col = 0; col < cols_used; ++col) {
            // One identity per core; all schedule geometry is invariant within this program.
            KernelDescriptor::RTArgList runtime;
            runtime.push_back(row * cols_used + col);
            const auto core = worker(col, row);
            reader_kernel.emplace_runtime_args(core, runtime);
            compute_kernel.emplace_runtime_args(core, runtime);
            writer_kernel.emplace_runtime_args(core, runtime);
        }
    }

    // Common buffer bindings retain descriptor ownership/alias resolution and are
    // re-applied on every dispatch. Scalars are uniform within each coordinate's kernel.
    KernelDescriptor::RTArgList reader_common;
    reader_common.push_back(q.mesh_tensor());
    reader_common.push_back(k.mesh_tensor());
    reader_common.push_back(w.mesh_tensor());
    reader_common.push_back(k_local.mesh_tensor());
    reader_common.push_back(k_batch_page_offset);
    reader_common.push_back(kv_len_tiles);
    reader_common.push_back(k_local_batch_page_offset);
    if (has_meta) {
        reader_common.push_back(tensors.chunk_start_idx_tensor->mesh_tensor());
    } else {
        reader_common.push_back(0u);
    }
    // The (SP rank, TP window) the reader's metadata causal geometry uses -- regrouped on a full mesh, exactly
    // as device_causal_geometry does on the host.
    const auto geometry_ranks = program::query_geometry_ranks(args, tensor_rank, tp_index);
    reader_common.push_back(geometry_ranks.device_index);
    reader_common.push_back(geometry_ranks.tp_index);
    if (has_slot_meta) {
        reader_common.push_back(tensors.cache_batch_idx_tensor->mesh_tensor());
    } else {
        reader_common.push_back(0u);
    }
    reader_common.push_back(args.index_cache_num_layers);
    reader_common.push_back(args.index_cache_layer_idx);
    // ValidEnd: pushed unconditionally to hold the enum position, 0 when uncapped. Bound as a buffer so
    // the descriptor refreshes its address on every dispatch -- a stale one would clamp kv_len to garbage.
    if (has_valid_end) {
        reader_common.push_back(tensors.valid_end_tensor->mesh_tensor());
    } else {
        reader_common.push_back(0u);
    }
    reader_common.append(shard_order);
    reader_common.append(fused_rt);
    append_multicast_axes(reader_common, phys);
    reader_kernel.emplace_common_runtime_args(reader_common);
    KernelDescriptor::RTArgList writer_common;
    writer_common.push_back(out.mesh_tensor());
    const uint32_t block_max_from_tiles = tt::div_up(args.block_max_from_length, tt::constants::TILE_WIDTH);
    append_scalars(
        writer_common,
        std::array{kv_len_tiles, chunk_t, geom.straddle_q_tile, geom.straddle_jump_tiles, block_max_from_tiles});
    writer_common.append(shard_order);
    if (has_block_max) {
        // After the shard order (one word per physical SP shard), where the kernel reads it.
        TT_FATAL(
            shard_order.size() == ring_size, "indexer_score fused: shard order has {} entries", shard_order.size());
        writer_common.push_back(tensors.block_max_output->mesh_tensor());
        // Then the slice semaphores and the physical axes, from which the writer finds each slice's core.
        append_scalars(writer_common, slice_landed_sems);
        append_scalars(writer_common, slice_freed_sems);
        append_multicast_axes(writer_common, phys);
    }
    writer_kernel.emplace_common_runtime_args(writer_common);
    KernelDescriptor::RTArgList compute_common;
    append_scalars(
        compute_common,
        std::array{kv_len_tiles, chunk_t, geom.straddle_q_tile, geom.straddle_jump_tiles, block_max_from_tiles});
    compute_common.append(shard_order);
    compute_kernel.emplace_common_runtime_args(compute_common);

    // Consumer kernels FIRST (indices 0/1/2), then the AG helper appends its workers (3..).
    desc.kernels.push_back(std::move(reader_kernel));
    desc.kernels.push_back(std::move(writer_kernel));
    desc.kernels.push_back(std::move(compute_kernel));
    if (bands) {
        bands->append(
            desc,
            args,
            tensors,
            coord,
            valid_gather_pages(args, k_local),
            kdir,
            fused_sem0,
            sdpa_sig.fused_op_receiver_cores_noc);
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
    const CoreCoord ccl_core_grid_offset{compute_cols_x, 0};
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
        gather_valid_height_tiles(args, k_local),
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
    const detail::DescriptorArgs& args,
    const tensor_args_t& tensors,
    tensor_return_value_t& out,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    tt::tt_metal::WorkloadDescriptor wd;
    const auto coords = tensor_coords.coords();
    wd.programs.reserve(coords.size());
    for (const auto& coord : coords) {
        auto desc = CMAKE_UNIQUE_NAMESPACE::build_ring_program_descriptor(args.op, tensors, out, coord, args.bands);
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
    const auto bands = plan_banded_gather(args, tensors);
    TT_FATAL(
        bands || args.program_config.port_placement == PortPlacement::Auto,
        "Explicit port placement requires a supported 4x4 multi-ring gather with semaphore coverage on the selected "
        "workers");
    // override_runtime_arguments sets the per-device words of a merged range with SetRuntimeArgsPerDevice, so this
    // factory takes the merged programs.
    auto descriptor_cached = descriptor_adapter_t::create_mesh_workload(
        detail::DescriptorArgs{args, bands ? &*bands : nullptr},
        tensor_coords,
        tensors,
        out,
        ttnn::MergePerDevicePrograms{});
    std::unordered_map<ttnn::MeshCoordinateRange, shared_variables_t> shared_variables;
    constexpr std::array kernel_indices{
        kAllGatherReaderForwardKernelIndex,
        kAllGatherReaderBackwardKernelIndex,
        kAllGatherWriterForwardKernelIndex,
        kAllGatherWriterBackwardKernelIndex};
    for (auto& [range, program] : descriptor_cached.workload.get_programs()) {
        auto& shared = shared_variables[range];
        shared.descriptor = std::move(descriptor_cached.shared_variables.at(range));
        // Repeated input buffers leave the descriptor without any address bindings. Never cache
        // such a program: the next call could write to the warm-up output or read its user slot.
        TT_FATAL(
            shared.descriptor.unpatchable_buffer_addresses.empty(),
            "ring_indexer_score_dsa: use distinct input buffers when creating the program, including for slot, "
            "chunk start and valid end metadata");
        for (const auto& coord : range) {
            shared.device_indices.push_back(transport_to_tensor_rank(args, transport_rank_for(args, coord, tensors.q)));
            shared.tp_indices.push_back(
                (args.tp_axis().has_value() && tensors.q.device_storage().get_coords().size() > 1)
                    ? ttnn::ccl::get_linearized_index_from_physical_coord(tensors.q, coord, args.tp_axis())
                    : 0u);
        }
        if (bands) {
            shared.multi_ring = true;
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
            if (args.fused_ring->multi_ring_candidate()) {
                const bool forward = plan.kernel_idx == kAllGatherReaderForwardKernelIndex ||
                                     plan.kernel_idx == kAllGatherWriterForwardKernelIndex;
                const auto sem = forward ? ag_sem::kForwardSemaphoreIdx : ag_sem::kBackwardSemaphoreIdx;
                TT_FATAL(
                    args.fused_ring->semaphore_covers(sem, CoreRangeSet(plan.active_cores)),
                    "indexer_score semaphore {} must cover gather workers",
                    sem);
            }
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
        .backward_semaphore = static_cast<uint32_t>(semaphores[ag_sem::kBackwardSemaphoreIdx].address()),
        .forward_semaphore = static_cast<uint32_t>(semaphores[ag_sem::kForwardSemaphoreIdx].address())};
    auto& first = cached.shared_variables.begin()->second;
    const bool banded = first.multi_ring;
    auto& previous_controls = first.scalar_controls;
    if (previous_controls == scalar_controls) {
        return;
    }
    const auto changed = [&](auto member) {
        return !previous_controls || (*previous_controls).*member != scalar_controls.*member;
    };
    const bool update_extent = changed(&ScalarControls::kv_len) || changed(&ScalarControls::cache_batch);
    const bool update_metadata = changed(&ScalarControls::num_layers) || changed(&ScalarControls::layer_index);
    const bool update_consumer = update_extent || update_metadata || changed(&ScalarControls::chunk_start) ||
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
            k_local_batch_page_offset = scalar_controls.cache_batch * cache_slot_pages(k_local);
        }
    }
    const uint32_t slot_metadata_address =
        update_metadata && has_slot_metadata ? tensors.cache_batch_idx_tensor->mesh_buffer().address() : 0u;
    const uint32_t ag_meta_base = ag_rt::reader_metadata_base(/*num_inputs=*/1);
    std::array<ttsl::SmallVector<std::pair<uint32_t, uint32_t>, 3>, 4> ag_updates;
    if (update_semaphores && !banded) {
        ag_updates[0].emplace_back(ag_rt::kReaderReadySemaphoreFieldOffset, scalar_controls.forward_semaphore);
        ag_updates[1].emplace_back(ag_rt::kReaderReadySemaphoreFieldOffset, scalar_controls.backward_semaphore);
        ag_updates[2].emplace_back(ag_rt::kWriterReadySemaphoreFieldOffset, scalar_controls.forward_semaphore);
        ag_updates[3].emplace_back(ag_rt::kWriterReadySemaphoreFieldOffset, scalar_controls.backward_semaphore);
    }
    if (update_extent && !banded) {
        const auto& shape = k_local.padded_shape();
        const uint32_t Ht = shape[2] / tt::constants::TILE_HEIGHT;
        const uint32_t Wt = shape[3] / tt::constants::TILE_WIDTH;
        const uint32_t input_batch_base = ag_rt::input_batch_base_pages(scalar_controls.cache_batch, shape[1], Ht, Wt);
        const auto valid_Ht = gather_valid_height_tiles(args, k_local);
        const uint32_t valid_pages = std::min(valid_Ht.value_or(Ht), Ht) * Wt;

        for (size_t i : {0u, 1u}) {
            ag_updates[i].emplace_back(
                ag_rt::kReaderRuntimeArgHeaderCount + ag_rt::kInputBatchBaseFieldOffset, input_batch_base);
            ag_updates[i].emplace_back(
                ag_rt::kReaderRuntimeArgHeaderCount + ag_rt::kValidPagesFieldOffset, valid_pages);
        }
        for (size_t i : {2u, 3u}) {
            ag_updates[i].emplace_back(
                ag_rt::kWriterRuntimeArgHeaderCount + ag_rt::kValidPagesFieldOffset, valid_pages);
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
            namespace common = indexer_common;
            // The causal geometry of each device of the range: the program's own words when the range is one device,
            // per-device runtime args (merged program) otherwise, set only when a device's value changed.
            std::vector<uint32_t> geometry;
            geometry.reserve(shared.device_indices.size() * 3);
            for (size_t i = 0; i < shared.device_indices.size(); ++i) {
                const auto geom =
                    device_causal_geometry(args, shared.device_indices[i], shared.tp_indices[i], q.logical_shape()[2]);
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

        // The multi-ring ports share the same common argument layout on every chip.
        if (banded) {
            namespace gather = indexer_common::gather;
            auto& reader = GetCommonRuntimeArgs(program, kFirstAllGatherKernelIndex);
            auto& sender = GetCommonRuntimeArgs(program, kFirstAllGatherKernelIndex + 1);
            if (update_semaphores) {
                reader[gather::Arrived] = sender[gather::Arrived] = scalar_controls.forward_semaphore;
                sender[gather::Started] = scalar_controls.backward_semaphore;
            }
            if (update_extent) {
                reader[gather::ValidPages] = sender[gather::ValidPages] = valid_gather_pages(args, k_local);
                reader[gather::LocalOffset] = k_local_batch_page_offset;
            }
            if (update_metadata) {
                reader[gather::Layers] = scalar_controls.num_layers;
                reader[gather::Layer] = scalar_controls.layer_index;
            }
            continue;
        }
        for (size_t i = 0; i < ag_updates.size(); ++i) {
            patch_fields(i, ag_updates[i]);
        }
    }
    previous_controls = scalar_controls;
}

}  // namespace ttnn::operations::experimental::indexer_score::program
