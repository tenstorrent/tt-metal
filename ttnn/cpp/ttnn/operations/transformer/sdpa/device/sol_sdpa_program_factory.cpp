// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/transformer/sdpa/device/sol_sdpa_program_factory.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <hostdevcommon/common_values.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/workload/program.hpp>

#include "ttnn/global_semaphore.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/ccl_host_types.hpp"
#include "ttnn/operations/ccl/ccl_op_fusion.hpp"
#include "ttnn/operations/core/program_cache_l1.hpp"
#include "ttnn/operations/experimental/ccl/ring_attention_all_gather_async/device/ring_attention_all_gather_async_multi_core_with_workers_program_factory.hpp"
#include "ttnn/operations/transformer/sdpa/device/kernels/ring_id_sequencer.hpp"
#include "ttnn/operations/transformer/sdpa/device/kernels/sol_sdpa_work.hpp"
#include "ttnn/operations/transformer/sdpa/device/ring_fusion.hpp"

using namespace tt::tt_metal;
using ttnn::Tensor;

namespace ttnn::prim {

namespace sol_sdpa_detail {

namespace ag_rt = ttnn::ring_attention_all_gather_async_detail;
namespace ag_dyn = ttnn::experimental::prim::ring_attention_all_gather_async_dynamic;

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

constexpr uint32_t kSolBlockTiles = 2;          // 64 tokens
constexpr uint32_t kSolBlockTokens = 64;        // kSolBlockTiles * 32
constexpr uint32_t kSolPooledChunkTiles = 4;    // C_t = 4 -> C = 128 pooled blocks per chunk
constexpr uint32_t kSolMaxExactBlocks = 8;      // up to 8 exact blocks per batch (16 tiles = 512 tokens)
constexpr uint32_t kSolMaxExactTiles = 16;      // kSolMaxExactBlocks * kSolBlockTiles
constexpr uint32_t kSolMaxResidentSlots = 32;   // cap resident Q-block slots per pass
constexpr uint32_t kSolMinProxyGroupSlots = 2;  // minimum Step 1+3 sub-group width
constexpr uint32_t kSolBiasTableWords = 33;     // 65 bf16 entries (len = 0..64), 2 per uint32

struct SolRingWritePlan {
    uint32_t transport_rank = 0;
    uint32_t forward_writes_expected = 0;
    uint32_t backward_writes_expected = 0;
    std::optional<ttnn::MeshCoordinate> forward_coord;
    std::optional<ttnn::MeshCoordinate> backward_coord;
};

SolRingWritePlan build_sol_ring_write_plan(
    const SolSDPAParams& args, const SolSDPAInputs& tensor_args, const ttnn::MeshCoordinate& coord) {
    SolRingWritePlan plan;
    if (args.ring_size <= 1) {
        return plan;
    }
    const auto& ag = *args.all_gather_operation_attributes;
    plan.transport_rank =
        ttnn::ccl::get_linearized_index_from_physical_coord(tensor_args.input_q, coord, ag.cluster_axis);
    plan.forward_coord = ttnn::ccl::get_physical_neighbor_from_physical_coord(
        tensor_args.input_q, coord, 1, ag.topology, ag.cluster_axis);
    plan.backward_coord = ttnn::ccl::get_physical_neighbor_from_physical_coord(
        tensor_args.input_q, coord, -1, ag.topology, ag.cluster_axis);

    auto [num_targets_forward, num_targets_backward, dynamic_alternate] =
        ttnn::ccl::get_forward_backward_configuration(ag.ring_size, plan.transport_rank, ag.topology);
    (void)dynamic_alternate;
    if (ag.topology == ttnn::ccl::Topology::Ring && plan.transport_rank % 2 == 0) {
        std::swap(num_targets_forward, num_targets_backward);
    }

    if (ag.topology == ttnn::ccl::Topology::Linear) {
        plan.forward_writes_expected = num_targets_backward;
        plan.backward_writes_expected = num_targets_forward;
    } else {
        TT_FATAL(ag.topology == ttnn::ccl::Topology::Ring, "SolSDPA topology must be Linear or Ring");
        plan.forward_writes_expected = num_targets_forward;
        plan.backward_writes_expected = num_targets_backward;
    }
    return plan;
}

uint32_t build_sol_active_ring_iter_mask(
    const SolSDPAParams& args, const SolRingWritePlan& ring_plan, uint32_t shard_tokens, uint32_t logical_n) {
    if (args.ring_size == 1) {
        return logical_n > 0 ? 1u : 0u;
    }
    RingIdSequencer seq(
        ring_plan.transport_rank,
        args.ring_size,
        ring_plan.backward_writes_expected,
        ring_plan.forward_writes_expected);
    auto noop = [](uint32_t, uint32_t) {};
    uint32_t mask = 0;
    for (uint32_t ring_iter = 0; ring_iter < args.ring_size; ++ring_iter) {
        const uint32_t ring_id = seq.get_next_ring_id(noop);
        if (static_cast<uint64_t>(ring_id) * shard_tokens < logical_n) {
            mask |= (1u << ring_iter);
        }
    }
    return mask;
}

struct CoreAssignment {
    uint32_t head_start = 0;
    uint32_t head_stride = 1;
    uint32_t q_start = 0;
    uint32_t q_stride = 1;
    uint32_t max_q_per_head = 0;
    uint32_t waves_per_pass = 1;
};

CoreAssignment assign_core_work(uint32_t core_idx, uint32_t num_cores, uint32_t NH, uint32_t nb) {
    CoreAssignment a{};
    if (num_cores >= NH) {
        // Head-grouped wave-contiguous Q-block assignment: head h owns G_h cores, and each pass
        // deals balanced contiguous subchunks across the G_h cores (see sol_sdpa_work.hpp).
        const uint32_t base_g = num_cores / NH;
        const uint32_t rem = num_cores % NH;
        const uint32_t split = rem * (base_g + 1u);
        uint32_t h = 0;
        uint32_t g_idx = 0;
        uint32_t g_size = 0;
        if (core_idx < split) {
            g_size = base_g + 1u;
            h = core_idx / g_size;
            g_idx = core_idx - h * g_size;
        } else {
            g_size = base_g;
            const uint32_t off = core_idx - split;
            h = rem + off / g_size;
            g_idx = off - (h - rem) * g_size;
        }
        a.head_start = h;
        a.head_stride = NH;  // single head per core
        a.q_start = g_idx;
        a.q_stride = g_size;
        a.max_q_per_head = (nb > 0u) ? ((nb + g_size - 1u) / g_size) : 0u;
    } else {
        // More heads than cores: core c owns heads h = c, c + num_cores, ... and all their Q blocks.
        a.head_start = core_idx;
        a.head_stride = num_cores;
        a.q_start = 0;
        a.q_stride = 1;
        a.max_q_per_head = (core_idx < NH) ? nb : 0u;
    }
    return a;
}

struct SolCbLayout {
    uint32_t q_in = 0;
    uint32_t kt_in = 0;
    uint32_t v_in = 0;
    uint32_t qkt_im = 0;
    uint32_t prev_out = 0;
    uint32_t sum_in = 0;
    uint32_t max_in = 0;
    uint32_t max_scratch = 0;
    uint32_t exp_max_diff = 0;
    uint32_t out = 0;
    uint32_t identity_scale_in = 0;
    uint32_t col_identity = 0;
    uint32_t recip_scratch = 0;
    uint32_t q_avg_row = 0;
    uint32_t proxy_scores = 0;
    uint32_t pooled_bias = 0;
    uint32_t key_bias = 0;
    uint32_t route_plan = 0;
    uint32_t thresholds = 0;
    uint32_t meta = 0;
    uint32_t mcast_union = 0;
    uint32_t exact_mask = std::numeric_limits<uint32_t>::max();
};

tt::tt_metal::ProgramDescriptor build_sol_sdpa_program_descriptor(
    const SolSDPAParams& args,
    const SolSDPAInputs& tensor_args,
    SolSDPAResult& output_tensors,
    const ttnn::MeshCoordinate& coord) {
    const auto& input_q = tensor_args.input_q;
    const auto& input_k = tensor_args.input_k;
    const auto& input_v = tensor_args.input_v;
    const auto& pooled_k = tensor_args.pooled_k;
    const bool packed_kvc = !tensor_args.pooled_v.has_value();
    const auto& thresholds = tensor_args.thresholds;
    auto& output_tensor = output_tensors[SOL_SDPA_OUTPUT_IDX];

    auto* mesh_device = input_q.device();
    tt::tt_metal::ProgramDescriptor desc;

    const auto& q_shape = input_q.logical_shape();
    const uint32_t NH = q_shape[1];
    const uint32_t R = q_shape[2];
    const uint32_t D = q_shape[3];
    const uint32_t DHt = D / tt::constants::TILE_WIDTH;
    const uint32_t q_local_padded_Nt = R / tt::constants::TILE_HEIGHT;
    const uint32_t ring_size = args.ring_size;
    const uint32_t gathered_padded_Nt =
        (ring_size > 1) ? (tensor_args.gathered_k->logical_shape()[2] / tt::constants::TILE_HEIGHT) : q_local_padded_Nt;
    const uint32_t nb = tt::div_up(R, args.block_size);
    const uint32_t nb_pad = thresholds.logical_shape()[3];
    const uint32_t pooled_total_Nt = pooled_k.padded_shape()[2] / tt::constants::TILE_HEIGHT;
    const uint32_t shard_pooled_Nt = (ring_size > 1) ? (nb_pad / tt::constants::TILE_HEIGHT) : pooled_total_Nt;
    const uint32_t pooled_nh = packed_kvc ? (2u * NH) : NH;
    const uint32_t pooled_v_head_offset = packed_kvc ? NH : 0u;

    const bool has_logical_n_tensor = tensor_args.logical_n_tensor.has_value();
    const bool has_exact_block_mask = tensor_args.exact_block_mask.has_value();
    const bool has_density_stats = tensor_args.density_stats.has_value();

    const SolRingWritePlan ring_plan = build_sol_ring_write_plan(args, tensor_args, coord);
    const uint32_t transport_rank = ring_plan.transport_rank;
    const uint32_t my_ring_id = transport_rank;  // cluster_axis ring: tensor_rank == transport_rank

    const uint32_t host_logical_n =
        has_logical_n_tensor ? (R * ring_size) : static_cast<uint32_t>(args.logical_n);
    const uint32_t active_ring_iter_mask = build_sol_active_ring_iter_mask(args, ring_plan, R, host_logical_n);

    const float scale_value = args.scale.value_or(1.0f / std::sqrt(static_cast<float>(D)));
    const uint32_t scale_packed = std::bit_cast<uint32_t>(scale_value);

    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(mesh_device->arch(), args.compute_kernel_config);
    (void)packer_l1_acc;

    const CoreCoord grid_size = args.program_config.compute_with_storage_grid_size;
    const bool exp_approx_mode = args.program_config.exp_approx_mode.value_or(math_approx_mode);
    const CoreRange core_grid({0, 0}, {grid_size.x - 1, grid_size.y - 1});
    const CoreRangeSet core_grid_set(core_grid);
    const uint32_t num_cores = grid_size.x * grid_size.y;

    TT_FATAL(
        num_cores <= mesh_device->compute_with_storage_grid_size().x * mesh_device->compute_with_storage_grid_size().y,
        "SolSDPA grid ({}) exceeds device grid ({})",
        grid_size,
        mesh_device->compute_with_storage_grid_size());

    // Build cyclic head-grouped core assignments and find max Q blocks per core per head.
    std::vector<CoreAssignment> assignments(num_cores);
    uint32_t max_q_per_core_per_head = 0;
    uint32_t num_active_cores = 0;
    for (uint32_t c = 0; c < num_cores; ++c) {
        assignments[c] = assign_core_work(c, num_cores, NH, nb);
        max_q_per_core_per_head = std::max(max_q_per_core_per_head, assignments[c].max_q_per_head);
        if (assignments[c].max_q_per_head > 0) {
            ++num_active_cores;
        }
    }
    num_active_cores = std::max(1u, num_active_cores);

    // Data formats and tile sizes.
    const tt::DataFormat q_df = tt::tt_metal::datatype_to_dataformat_converter(input_q.dtype());
    const tt::DataFormat k_df = tt::tt_metal::datatype_to_dataformat_converter(input_k.dtype());
    const tt::DataFormat v_df = tt::tt_metal::datatype_to_dataformat_converter(input_v.dtype());
    const tt::DataFormat out_df = tt::tt_metal::datatype_to_dataformat_converter(output_tensor.dtype());
    const tt::DataFormat bf16_df = tt::DataFormat::Float16_b;
    const tt::DataFormat state_df = tt::DataFormat::Float32;

    const uint32_t q_tile_size = tt::tile_size(q_df);
    const uint32_t k_tile_size = tt::tile_size(k_df);
    const uint32_t v_tile_size = tt::tile_size(v_df);
    const uint32_t out_tile_size = tt::tile_size(out_df);
    const uint32_t bf16_tile_size = tt::tile_size(bf16_df);
    const uint32_t state_tile_size = tt::tile_size(state_df);

    const uint32_t thresholds_page_bytes = static_cast<uint32_t>(thresholds.buffer()->page_size());
    const uint32_t thresholds_cb_bytes = tt::round_up(thresholds_page_bytes, 64u);
    const uint32_t exact_mask_bytes =
        has_exact_block_mask ? static_cast<uint32_t>(tensor_args.exact_block_mask->buffer()->page_size()) : 0u;
    const uint32_t exact_mask_cb_bytes = has_exact_block_mask ? tt::round_up(exact_mask_bytes, 64u) : 0u;

    const uint32_t q_block_tiles = kSolBlockTiles * DHt;
    uint32_t max_g_size = 1u;
    for (uint32_t c = 0; c < num_cores; ++c) {
        max_g_size = std::max(max_g_size, assignments[c].q_stride);
    }
    const uint32_t mcast_union_bytes = tt::round_up(max_g_size * 16u, 64u);

    const auto calc_exp_diff_cap = [&](uint32_t mg_slots) -> uint32_t {
        if (mesh_device->arch() != tt::ARCH::BLACKHOLE) {
            return mg_slots * kSolBlockTiles;
        }
        const uint32_t k_dst = (fp32_dest_acc_en ? 4u : 8u) * (dst_full_sync_en ? 2u : 1u);
        const uint32_t s2b_slots = std::max(1u, k_dst / kSolBlockTiles);
        const uint32_t alpha_slots = std::max(1u, k_dst / (2u * kSolBlockTiles));
        return std::max(alpha_slots * kSolBlockTiles, tt::div_up(mg_slots, s2b_slots));
    };

    const auto lay_out_cbs = [&](uint32_t slots,
                                 uint32_t pg_slots,
                                 uint32_t mg_slots,
                                 uint32_t qk_cap_arg,
                                 uint32_t max_exact_blks,
                                 uint32_t kt_buf_mult,
                                 uint32_t v_buf_mult,
                                 const auto& alloc) -> SolCbLayout {
        const auto tile_cb = [&](uint32_t num_tiles, uint32_t tile_bytes, tt::DataFormat fmt) {
            return alloc(tile_bytes, num_tiles, fmt);
        };
        const uint32_t max_exact_tiles = max_exact_blks * kSolBlockTiles;
        const uint32_t kv_slot_tiles = max_exact_tiles * DHt;
        const uint32_t qk_cap = std::max(
            qk_cap_arg,
            std::max(pg_slots * kSolBlockTiles * kSolPooledChunkTiles, kSolBlockTiles * max_exact_tiles));
        const uint32_t stats_cap = slots * kSolBlockTiles;
        const uint32_t group_stats_cap = mg_slots * kSolBlockTiles;
        const uint32_t exp_diff_cap = calc_exp_diff_cap(mg_slots);
        const uint32_t out_cap = slots * q_block_tiles;
        const uint32_t route_plan_bytes = tt::round_up((5u + 4u * slots) * sizeof(uint32_t), 64u);

        SolCbLayout l{};
        l.q_in = tile_cb(slots * q_block_tiles, q_tile_size, q_df);
        l.kt_in = tile_cb(kt_buf_mult * kv_slot_tiles, k_tile_size, k_df);
        l.v_in = tile_cb(v_buf_mult * kv_slot_tiles, v_tile_size, v_df);
        l.qkt_im = tile_cb(qk_cap, bf16_tile_size, bf16_df);
        // Keep prev_out in FP32 when fp32_dest_acc_en is enabled (lossless bf16/HiFi2 long-seq L1-acc, RMSE~0.005-0.007)
        // and compact to BF16 when fp32_dest_acc_en is off (bf8/LoFi: unlocks 1-pass at 10s/15s and 3-pass at sc_32768).
        const tt::DataFormat prev_out_df = fp32_dest_acc_en ? state_df : bf16_df;
        const uint32_t prev_out_tile_size = fp32_dest_acc_en ? state_tile_size : bf16_tile_size;
        l.prev_out = tile_cb(out_cap, prev_out_tile_size, prev_out_df);
        l.sum_in = tile_cb(stats_cap, state_tile_size, state_df);
        l.max_in = tile_cb(stats_cap, bf16_tile_size, bf16_df);
        l.max_scratch = tile_cb(group_stats_cap, bf16_tile_size, bf16_df);
        l.exp_max_diff = tile_cb(exp_diff_cap, bf16_tile_size, bf16_df);
        l.out = tile_cb(DHt, out_tile_size, out_df);
        l.identity_scale_in = tile_cb(1u, bf16_tile_size, bf16_df);
        l.col_identity = tile_cb(1u, bf16_tile_size, bf16_df);
        l.recip_scratch = tile_cb(1u, bf16_tile_size, bf16_df);
        l.q_avg_row = tile_cb(4u, bf16_tile_size, bf16_df);
        l.proxy_scores = tile_cb(2u * kSolPooledChunkTiles, bf16_tile_size, bf16_df);
        l.pooled_bias = tile_cb(2u * kSolPooledChunkTiles, bf16_tile_size, bf16_df);
        // At most one partial-tile tail block exists per sequence (geometric_len), so 1 tile per K-buffer slot suffices.
        l.key_bias = tile_cb(kt_buf_mult, bf16_tile_size, bf16_df);
        l.route_plan = alloc(route_plan_bytes, 1u, tt::DataFormat::UInt32);
        l.thresholds = alloc(thresholds_cb_bytes, 1u, tt::DataFormat::UInt32);
        l.meta = alloc(64u, 1u, tt::DataFormat::UInt32);
        l.mcast_union = alloc(mcast_union_bytes, 1u, tt::DataFormat::UInt32);
        if (has_exact_block_mask) {
            l.exact_mask = alloc(exact_mask_cb_bytes, 1u, tt::DataFormat::UInt32);
        }
        return l;
    };

    const uint64_t cb_alignment = mesh_device->allocator()->get_alignment(tt::tt_metal::BufferType::DRAM);
    const auto cb_bytes_for_cfg = [&](uint32_t slots,
                                      uint32_t pg_slots,
                                      uint32_t mg_slots,
                                      uint32_t qk_cap_arg,
                                      uint32_t max_exact_blks,
                                      uint32_t kt_buf_mult,
                                      uint32_t v_buf_mult) -> uint64_t {
        uint64_t bytes = 0;
        uint32_t idx = 0;
        lay_out_cbs(
            slots,
            pg_slots,
            mg_slots,
            qk_cap_arg,
            max_exact_blks,
            kt_buf_mult,
            v_buf_mult,
            [&](uint32_t page_size_bytes, uint32_t num_pages, tt::DataFormat) -> uint32_t {
                bytes += tt::align(static_cast<uint64_t>(page_size_bytes) * num_pages, cb_alignment);
                return idx++;
            });
        return bytes;
    };

    // Dynamic L1 budget: leave >= 128 KB below l1_size_per_core() AND >= 16 KB below available_program_l1_capacity().
    const uint64_t total_l1 = mesh_device->l1_size_per_core();
    const uint64_t avail_l1 = ttnn::operations::core::available_program_l1_capacity(mesh_device);
    constexpr uint64_t kFirmwareHeadroom = 128u * 1024u;
    constexpr uint64_t kPostCacheHeadroom = 16u * 1024u;
    const uint64_t cap_from_total = total_l1 > kFirmwareHeadroom ? total_l1 - kFirmwareHeadroom : 0u;
    const uint64_t cap_from_avail = avail_l1 > kPostCacheHeadroom ? avail_l1 - kPostCacheHeadroom : 0u;
    const uint64_t usable_l1 = std::min(cap_from_total, cap_from_avail);

    // Plan L1 allocation for a candidate exact batch width B: maximize resident_slots (minimize Q passes),
    // widen Step 1+3/Step 4 groups, independently upgrade K/V double-buffering, and grow qk_cap into remaining L1.
    struct SolL1Plan {
        bool valid = false;
        uint32_t max_exact_blocks = 0;
        uint32_t num_passes = 0;
        uint32_t resident_slots = 0;
        uint32_t proxy_group_slots = 0;
        uint32_t num_pg_groups = 0;
        uint32_t max_group_slots = 0;
        uint32_t kt_buf_mult = 1;
        uint32_t v_buf_mult = 1;
        uint32_t qk_cap = 0;
        uint32_t exp_diff_cap = 0;
    };
    const uint32_t max_candidate_slots = std::min(kSolMaxResidentSlots, std::max(1u, max_q_per_core_per_head));
    const auto plan_l1_for_b = [&](uint32_t cand_b) -> SolL1Plan {
        SolL1Plan p{};
        p.max_exact_blocks = cand_b;
        uint32_t fit_slots = max_candidate_slots;
        while (fit_slots > 0) {
            const uint32_t min_pg = std::min(fit_slots, kSolMinProxyGroupSlots);
            if (cb_bytes_for_cfg(fit_slots, min_pg, min_pg, 0u, cand_b, 1u, 1u) <= usable_l1) {
                break;
            }
            --fit_slots;
        }
        if (fit_slots == 0) {
            return p;
        }
        p.valid = true;
        p.resident_slots = fit_slots;
        p.num_passes = (max_q_per_core_per_head > 0) ? tt::div_up(max_q_per_core_per_head, fit_slots) : 1u;
        if (max_q_per_core_per_head > 0) {
            p.resident_slots = std::min(fit_slots, tt::div_up(max_q_per_core_per_head, p.num_passes));
        }

        const uint32_t min_pg = std::min(p.resident_slots, kSolMinProxyGroupSlots);
        uint32_t fit_pg = p.resident_slots;
        while (fit_pg > min_pg && cb_bytes_for_cfg(p.resident_slots, fit_pg, fit_pg, 0u, cand_b, 1u, 1u) > usable_l1) {
            --fit_pg;
        }
        p.num_pg_groups = tt::div_up(p.resident_slots, fit_pg);
        p.proxy_group_slots = std::min(fit_pg, tt::div_up(p.resident_slots, p.num_pg_groups));

        const uint32_t cand_exact_tiles = cand_b * kSolBlockTiles;
        p.qk_cap =
            std::max(p.proxy_group_slots * kSolBlockTiles * kSolPooledChunkTiles, kSolBlockTiles * cand_exact_tiles);

        p.max_group_slots = p.resident_slots;
        while (p.max_group_slots > p.proxy_group_slots &&
               cb_bytes_for_cfg(p.resident_slots, p.proxy_group_slots, p.max_group_slots, p.qk_cap, cand_b, 1u, 1u) >
                   usable_l1) {
            --p.max_group_slots;
        }

        p.kt_buf_mult =
            (cb_bytes_for_cfg(p.resident_slots, p.proxy_group_slots, p.max_group_slots, p.qk_cap, cand_b, 2u, 1u) <=
             usable_l1)
                ? 2u
                : 1u;
        p.v_buf_mult =
            (p.kt_buf_mult == 2u &&
             cb_bytes_for_cfg(p.resident_slots, p.proxy_group_slots, p.max_group_slots, p.qk_cap, cand_b, 2u, 2u) <=
                 usable_l1)
                ? 2u
                : 1u;

        const uint32_t max_useful_qk_cap = p.max_group_slots * kSolBlockTiles * cand_exact_tiles;
        const uint64_t used_before_qk = cb_bytes_for_cfg(
            p.resident_slots, p.proxy_group_slots, p.max_group_slots, p.qk_cap, cand_b, p.kt_buf_mult, p.v_buf_mult);
        if (usable_l1 > used_before_qk && p.qk_cap < max_useful_qk_cap) {
            const uint32_t extra_tiles = static_cast<uint32_t>((usable_l1 - used_before_qk) / bf16_tile_size);
            uint32_t cand_qk = std::min(max_useful_qk_cap, p.qk_cap + extra_tiles);
            while (cand_qk > p.qk_cap &&
                   cb_bytes_for_cfg(
                       p.resident_slots,
                       p.proxy_group_slots,
                       p.max_group_slots,
                       cand_qk,
                       cand_b,
                       p.kt_buf_mult,
                       p.v_buf_mult) > usable_l1) {
                --cand_qk;
            }
            p.qk_cap = cand_qk;
        }
        p.exp_diff_cap = calc_exp_diff_cap(p.max_group_slots);
        return p;
    };

    SolL1Plan l1_plan = plan_l1_for_b(kSolMaxExactBlocks);
    TT_FATAL(
        l1_plan.valid,
        "SolSDPA CBs require {} B for 1 resident slot, exceeding usable L1 {} B (avail {}, total {})",
        cb_bytes_for_cfg(1, 1, 1, 0u, kSolMaxExactBlocks, 1u, 1u),
        usable_l1,
        avail_l1,
        total_l1);

    // Adaptive exact batch width:
    // - Compact K/V formats (bf8, multi-pass): widen to B=16 when it achieves 1 Step 1+3 wave (halves batch count
    //   and S2/S2b/sync overhead while filling DEST cleanly).
    // - Wide K/V formats (bf16, L1-constrained with >=3 Step 1+3 waves): tighten to B=6 when doing so keeps the
    //   same pass count while cutting Step 1+3 waves and widening max_group_slots/qk_cap.
    if (k_tile_size < bf16_tile_size && l1_plan.num_passes >= 2u) {
        const SolL1Plan wide = plan_l1_for_b(16u);
        if (wide.valid && wide.num_pg_groups == 1u && wide.num_passes <= l1_plan.num_passes + 1u) {
            l1_plan = wide;
        }
    } else if (k_tile_size >= bf16_tile_size && l1_plan.num_pg_groups >= 3u) {
        const SolL1Plan tight = plan_l1_for_b(6u);
        if (tight.valid && tight.num_passes == l1_plan.num_passes && tight.num_pg_groups < l1_plan.num_pg_groups) {
            l1_plan = tight;
        }
    }

    const uint32_t max_exact_blocks = l1_plan.max_exact_blocks;
    const uint32_t max_exact_tiles = max_exact_blocks * kSolBlockTiles;
    const uint32_t num_passes_plan = l1_plan.num_passes;
    const uint32_t resident_slots = l1_plan.resident_slots;
    const uint32_t proxy_group_slots = l1_plan.proxy_group_slots;
    const uint32_t max_group_slots = l1_plan.max_group_slots;
    const uint32_t kt_buf_mult = l1_plan.kt_buf_mult;
    const uint32_t v_buf_mult = l1_plan.v_buf_mult;
    const uint32_t qk_cap = l1_plan.qk_cap;
    const uint32_t exp_diff_cap = l1_plan.exp_diff_cap;

    for (uint32_t c = 0; c < num_cores; ++c) {
        assignments[c].waves_per_pass = 1u;
    }

    log_debug(
        tt::LogOp,
        "SolSDPA: H={}, R={}, D={}, nb={}, nb_pad={}, ring_size={}, resident_slots={}, proxy_group_slots={}, "
        "max_group_slots={}, max_exact_blocks={}, kv_buf_mult=({},{}), qk_cap={}, exp_diff_cap={}, CBs={} B / {} B",
        NH,
        R,
        D,
        nb,
        nb_pad,
        ring_size,
        resident_slots,
        proxy_group_slots,
        max_group_slots,
        max_exact_blocks,
        kt_buf_mult,
        v_buf_mult,
        qk_cap,
        exp_diff_cap,
        cb_bytes_for_cfg(
            resident_slots, proxy_group_slots, max_group_slots, qk_cap, max_exact_blocks, kt_buf_mult, v_buf_mult),
        usable_l1);

    // Allocate CBs on worker cores.
    uint32_t next_cb_index = 0;
    const auto allocate_cb = [&](uint32_t page_size_bytes, uint32_t num_pages, tt::DataFormat fmt) -> uint32_t {
        const uint32_t cb_index = next_cb_index++;
        desc.cbs.push_back(CBDescriptor{
            .total_size = page_size_bytes * num_pages,
            .core_ranges = core_grid_set,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(cb_index),
                .data_format = fmt,
                .page_size = page_size_bytes,
            }}},
        });
        return cb_index;
    };
    const SolCbLayout cbs = lay_out_cbs(
        resident_slots,
        proxy_group_slots,
        max_group_slots,
        qk_cap,
        max_exact_blocks,
        kt_buf_mult,
        v_buf_mult,
        allocate_cb);

    // Ring fused-op signaler (ONLY when ring_size > 1).
    std::optional<ttnn::prim::RingSDPAFusedOpSignaler> sdpa_fused_op_signaler = std::nullopt;
    if (ring_size > 1) {
        sdpa_fused_op_signaler.emplace();
        sdpa_fused_op_signaler->init_all_gather(
            ring_size,
            transport_rank,
            ring_plan.forward_writes_expected,
            ring_plan.backward_writes_expected);
        sdpa_fused_op_signaler->fused_op_signaler_mode = ttnn::experimental::ccl::FusedOpSignalerMode::MULTI;
        sdpa_fused_op_signaler->fused_op_receiver_cores_noc.clear();
        const auto cores = tt::tt_metal::corerange_to_cores(core_grid_set, std::nullopt, /*row_wise=*/true);
        for (const auto& core : cores) {
            sdpa_fused_op_signaler->fused_op_receiver_cores_noc.push_back(
                mesh_device->worker_core_from_logical_core(core));
        }
        const uint32_t fused_sem0_id = static_cast<uint32_t>(desc.semaphores.size());
        desc.semaphores.push_back(SemaphoreDescriptor{
            .id = fused_sem0_id,
            .core_type = tt::CoreType::WORKER,
            .core_ranges = core_grid_set,
            .initial_value = 0,
        });
        const uint32_t fused_sem1_id = static_cast<uint32_t>(desc.semaphores.size());
        desc.semaphores.push_back(SemaphoreDescriptor{
            .id = fused_sem1_id,
            .core_type = tt::CoreType::WORKER,
            .core_ranges = core_grid_set,
            .initial_value = 0,
        });
        sdpa_fused_op_signaler->fused_op_receiver_signal_semaphores = {fused_sem0_id, fused_sem1_id};
        sdpa_fused_op_signaler->num_fused_op_cores_to_signal =
            sdpa_fused_op_signaler->fused_op_receiver_cores_noc.size();
        sdpa_fused_op_signaler->initialized_fused_op = true;

        const auto& ag = *args.all_gather_operation_attributes;
        sdpa_fused_op_signaler->split_forwarding_enabled =
            (ag.topology == ttnn::ccl::Topology::Ring) && (ag.ring_size % 2 == 0) && (ag.ring_size > 2);
    }

    // Head-group K/V NoC multicast semaphores (ack on leader, recv on followers, valid=1 constant).
    const uint32_t mcast_ack_sem_id = static_cast<uint32_t>(desc.semaphores.size());
    desc.semaphores.push_back(SemaphoreDescriptor{
        .id = mcast_ack_sem_id,
        .core_type = tt::CoreType::WORKER,
        .core_ranges = core_grid_set,
        .initial_value = 0,
    });
    const uint32_t mcast_recv_sem_id = static_cast<uint32_t>(desc.semaphores.size());
    desc.semaphores.push_back(SemaphoreDescriptor{
        .id = mcast_recv_sem_id,
        .core_type = tt::CoreType::WORKER,
        .core_ranges = core_grid_set,
        .initial_value = 0,
    });
    const uint32_t mcast_valid_sem_id = static_cast<uint32_t>(desc.semaphores.size());
    desc.semaphores.push_back(SemaphoreDescriptor{
        .id = mcast_valid_sem_id,
        .core_type = tt::CoreType::WORKER,
        .core_ranges = core_grid_set,
        .initial_value = 1,
    });

    // Identity scalar (1.0f in bf16) and pooled bias table (ln(len)/scale in bf16, -30000 for len 0).
    const bfloat16 bfloat_identity_scalar(1.0f);
    const uint32_t packed_identity_scalar =
        pack_two_bfloat16_into_uint32({bfloat_identity_scalar, bfloat_identity_scalar});

    std::vector<uint32_t> pooled_bias_table(kSolBiasTableWords, 0u);
    {
        const auto f2bf = [](float f) -> uint32_t {
            uint32_t u = std::bit_cast<uint32_t>(f);
            const uint32_t lsb = (u >> 16) & 1u;
            u += 0x7FFFu + lsb;
            return u >> 16;
        };
        constexpr float kBiasNeg = -30000.0f;
        for (uint32_t len = 0; len <= kSolBlockTokens + 1; ++len) {
            // Bias relative to full block (64): 0 for full blocks (preserves full BF16 precision in S_tilde),
            // ln(len / 64) / scale for partial tail blocks, -30000 for exact/padding blocks.
            // The shared +ln(64)/scale offset is folded in exact FP32 on the per-row running max only.
            const float val =
                (len == 0 || len > kSolBlockTokens)
                    ? kBiasNeg
                    : (std::log(static_cast<float>(len) / static_cast<float>(kSolBlockTokens)) / scale_value);
            pooled_bias_table[len / 2] |= f2bf(val) << (16u * (len % 2u));
        }
    }

    // Buffers (nullptr for absent optional tensors).
    Buffer* const q_buf = input_q.buffer();
    Buffer* const k_buf = input_k.buffer();
    Buffer* const v_buf = input_v.buffer();
    Buffer* const gathered_k_buf = (ring_size > 1) ? tensor_args.gathered_k->buffer() : nullptr;
    Buffer* const gathered_v_buf = (ring_size > 1) ? tensor_args.gathered_v->buffer() : nullptr;
    Buffer* const pooled_k_buf = pooled_k.buffer();
    Buffer* const pooled_v_buf = packed_kvc ? nullptr : tensor_args.pooled_v->buffer();
    Buffer* const thresholds_buf = thresholds.buffer();
    Buffer* const exact_mask_buf = has_exact_block_mask ? tensor_args.exact_block_mask->buffer() : nullptr;
    Buffer* const logical_n_buf = has_logical_n_tensor ? tensor_args.logical_n_tensor->buffer() : nullptr;
    Buffer* const density_stats_buf = has_density_stats ? tensor_args.density_stats->buffer() : nullptr;
    Buffer* const out_buf = output_tensor.buffer();

    // Positional compile-time args: ONLY TensorAccessorArgs!
    std::vector<uint32_t> reader_ct_args;
    TensorAccessorArgs(q_buf).append_to(reader_ct_args);
    TensorAccessorArgs(k_buf).append_to(reader_ct_args);
    TensorAccessorArgs(v_buf).append_to(reader_ct_args);
    TensorAccessorArgs(gathered_k_buf).append_to(reader_ct_args);
    TensorAccessorArgs(gathered_v_buf).append_to(reader_ct_args);
    TensorAccessorArgs(pooled_k_buf).append_to(reader_ct_args);
    TensorAccessorArgs(packed_kvc ? pooled_k_buf : pooled_v_buf).append_to(reader_ct_args);
    TensorAccessorArgs(thresholds_buf).append_to(reader_ct_args);
    TensorAccessorArgs(exact_mask_buf).append_to(reader_ct_args);
    TensorAccessorArgs(logical_n_buf).append_to(reader_ct_args);
    TensorAccessorArgs(density_stats_buf).append_to(reader_ct_args);

    std::vector<uint32_t> writer_ct_args;
    TensorAccessorArgs(out_buf).append_to(writer_ct_args);
    TensorAccessorArgs(logical_n_buf).append_to(writer_ct_args);

    std::vector<uint32_t> compute_ct_args;

    const int32_t clamped_band =
        args.band >= 0 ? std::min<int32_t>(args.band, static_cast<int32_t>(ring_size * nb)) : -1;

    // Shared named compile-time args across Reader, Writer, Compute.
    const KernelDescriptor::NamedCompileTimeArgs named_args = {
        {"NH", NH},
        {"DHt", DHt},
        {"Sq_chunk_t", kSolBlockTiles},
        {"block_tiles", kSolBlockTiles},
        {"pooled_chunk_t", kSolPooledChunkTiles},
        {"max_exact_blocks", max_exact_blocks},
        {"max_exact_tiles", max_exact_tiles},
        {"q_local_padded_Nt", q_local_padded_Nt},
        {"gathered_padded_Nt", gathered_padded_Nt},
        {"nb", nb},
        {"nb_pad", nb_pad},
        {"shard_pooled_Nt", shard_pooled_Nt},
        {"pooled_total_Nt", pooled_total_Nt},
        {"pooled_nh", pooled_nh},
        {"pooled_v_head_offset", pooled_v_head_offset},
        {"ring_size", ring_size},
        {"resident_slots", resident_slots},
        {"proxy_group_slots", proxy_group_slots},
        {"max_group_slots", max_group_slots},
        {"qk_cap", qk_cap},
        {"exp_diff_cap", exp_diff_cap},
        {"scale_fp32", scale_packed},
        {"identity_scalar_packed", packed_identity_scalar},
        {"logical_n", has_logical_n_tensor ? 0u : static_cast<uint32_t>(args.logical_n)},
        {"has_logical_n_tensor", has_logical_n_tensor ? 1u : 0u},
        {"has_exact_block_mask", has_exact_block_mask ? 1u : 0u},
        {"has_density_stats", has_density_stats ? 1u : 0u},
        {"thresholds_page_bytes", thresholds_page_bytes},
        {"exact_mask_bytes", exact_mask_bytes},
        {"band", static_cast<uint32_t>(clamped_band)},
        {"dense_prefix_queries", args.dense_prefix_queries ? 1u : 0u},
        {"num_sinks", args.num_sinks()},
        {"num_q_readers", num_active_cores},
        {"cb_q_in", cbs.q_in},
        {"cb_kt_in", cbs.kt_in},
        {"cb_v_in", cbs.v_in},
        {"cb_qkt_im", cbs.qkt_im},
        {"cb_prev_out", cbs.prev_out},
        {"cb_sum_in", cbs.sum_in},
        {"cb_max_in", cbs.max_in},
        {"cb_max_scratch", cbs.max_scratch},
        {"cb_exp_max_diff", cbs.exp_max_diff},
        {"cb_out", cbs.out},
        {"cb_identity_scale_in", cbs.identity_scale_in},
        {"cb_col_identity", cbs.col_identity},
        {"cb_recip_scratch", cbs.recip_scratch},
        {"cb_q_avg_row", cbs.q_avg_row},
        {"cb_proxy_scores", cbs.proxy_scores},
        {"cb_pooled_bias", cbs.pooled_bias},
        {"cb_key_bias", cbs.key_bias},
        {"cb_route_plan", cbs.route_plan},
        {"cb_thresholds", cbs.thresholds},
        {"cb_meta", cbs.meta},
        {"cb_mcast_union", cbs.mcast_union},
        {"cb_exact_mask", has_exact_block_mask ? cbs.exact_mask : cbs.meta},
        {"mcast_ack_sem_id", mcast_ack_sem_id},
        {"mcast_recv_sem_id", mcast_recv_sem_id},
        {"mcast_valid_sem_id", mcast_valid_sem_id},
    };

    // Kernel defines (matching sdpa_streaming_common.hpp expectations).
    std::map<std::string, std::string> defines;
    defines["EXP_APPROX_MODE"] = std::to_string(exp_approx_mode ? 1 : 0);
    if (args.program_config.matmul_math_fidelity.has_value()) {
        defines["SDPA_MATMUL_FIDELITY"] =
            std::to_string(static_cast<uint32_t>(*args.program_config.matmul_math_fidelity));
    }
    if (math_fidelity == MathFidelity::LoFi) {
        defines["SDPA_COMPUTE_LOFI"] = "1";
    }
    const KernelDescriptor::Defines kernel_defines(defines.begin(), defines.end());

    // Build KernelDescriptors.
    KernelDescriptor reader_kernel{};
    reader_kernel.kernel_source =
        "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/sol_sdpa_reader.cpp";
    reader_kernel.source_type = KernelDescriptor::SourceType::FILE_PATH;
    reader_kernel.core_ranges = core_grid_set;
    reader_kernel.compile_time_args = std::move(reader_ct_args);
    reader_kernel.named_compile_time_args = named_args;
    reader_kernel.defines = kernel_defines;
    reader_kernel.opt_level = tt::tt_metal::KernelBuildOptLevel::Os;
    reader_kernel.config = ReaderConfigDescriptor{};

    KernelDescriptor writer_kernel{};
    writer_kernel.kernel_source =
        "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/sol_sdpa_writer.cpp";
    writer_kernel.source_type = KernelDescriptor::SourceType::FILE_PATH;
    writer_kernel.core_ranges = core_grid_set;
    writer_kernel.compile_time_args = std::move(writer_ct_args);
    writer_kernel.named_compile_time_args = named_args;
    writer_kernel.defines = kernel_defines;
    writer_kernel.opt_level = tt::tt_metal::KernelBuildOptLevel::Os;
    writer_kernel.config = WriterConfigDescriptor{};

    KernelDescriptor compute_kernel{};
    compute_kernel.kernel_source =
        "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/compute/sol_sdpa_compute.cpp";
    compute_kernel.source_type = KernelDescriptor::SourceType::FILE_PATH;
    compute_kernel.core_ranges = core_grid_set;
    compute_kernel.compile_time_args = std::move(compute_ct_args);
    compute_kernel.named_compile_time_args = named_args;
    compute_kernel.defines = kernel_defines;
    compute_kernel.opt_level = tt::tt_metal::KernelBuildOptLevel::O2;
    compute_kernel.config = ComputeConfigDescriptor{
        .math_fidelity = math_fidelity,
        .fp32_dest_acc_en = fp32_dest_acc_en,
        .dst_full_sync_en = dst_full_sync_en,
        .math_approx_mode = math_approx_mode,
    };

    // Common runtime args (Buffer* entries auto-register as CommonBufferBindings for O(1) cache-hit patching).
    {
        KernelDescriptor::RTArgList reader_common;
        reader_common.push_back(q_buf);
        reader_common.push_back(k_buf);
        reader_common.push_back(v_buf);
        reader_common.push_back(gathered_k_buf);
        reader_common.push_back(gathered_v_buf);
        reader_common.push_back(pooled_k_buf);
        reader_common.push_back(pooled_v_buf);
        reader_common.push_back(thresholds_buf);
        reader_common.push_back(exact_mask_buf);
        reader_common.push_back(logical_n_buf);
        reader_common.push_back(density_stats_buf);
        reader_common.push_back(my_ring_id);
        reader_common.push_back(active_ring_iter_mask);
        for (uint32_t w = 0; w < kSolBiasTableWords; ++w) {
            reader_common.push_back(pooled_bias_table[w]);
        }
        for (uint32_t w : args.sink_ranges_flat) {
            reader_common.push_back(w);
        }
        reader_kernel.emplace_common_runtime_args(reader_common);
    }
    {
        KernelDescriptor::RTArgList writer_common;
        writer_common.push_back(out_buf);
        writer_common.push_back(logical_n_buf);
        writer_common.push_back(my_ring_id);
        writer_kernel.emplace_common_runtime_args(writer_common);
    }
    {
        KernelDescriptor::RTArgList compute_common;
        compute_common.push_back(my_ring_id);
        compute_common.push_back(active_ring_iter_mask);
        compute_common.push_back(transport_rank);
        compute_common.push_back(ring_plan.forward_writes_expected);
        compute_common.push_back(ring_plan.backward_writes_expected);
        compute_kernel.emplace_common_runtime_args(compute_common);
    }

    // Compute head-group K/V NoC multicast rectangles (optionally split into balanced sub-groups <= mcast_max_group).
    struct McastCoreConfig {
        uint32_t enabled = 0;
        uint32_t is_leader = 0;
        uint32_t n_followers = 0;
        uint32_t local_idx = 0;
        uint32_t leader_x = 0;
        uint32_t leader_y = 0;
        uint32_t seg_x0[2] = {0, 0};
        uint32_t seg_y0[2] = {0, 0};
        uint32_t seg_x1[2] = {0, 0};
        uint32_t seg_y1[2] = {0, 0};
        uint32_t seg_ndests[2] = {0, 0};
    };
    std::vector<McastCoreConfig> mcast_cfgs(num_cores);
    // Adaptive sub-group K/V forwarding width:
    // - Single-pass with 2x K buffering: full head-group mcast eliminates DRAM contention with zero lockstep tax.
    // - Multi-pass with 2x K buffering: 3-core sub-groups balance 3x DRAM savings against low union inflation.
    // - 1x K buffering (L1-tight long-seq bf16 & bf8): 2-core pairwise unicast cuts DRAM 2x with minimal lockstep
    //   barrier and adjacent-Q union inflation.
    const uint32_t mcast_max_group =
        (num_passes_plan == 1u && kt_buf_mult >= 2u) ? max_g_size : ((kt_buf_mult >= 2u) ? 3u : 2u);
    if (mcast_max_group >= 2u && num_cores >= NH && nb > 0u) {
        uint32_t c0 = 0;
        while (c0 < num_cores) {
            const uint32_t g_size = assignments[c0].q_stride;
            if (g_size >= 2u && c0 + g_size <= num_cores) {
                const uint32_t n_passes = sol_work::compute_head_n_passes(nb, g_size, resident_slots);
                const uint32_t n_sub = tt::div_up(g_size, mcast_max_group);
                for (uint32_t s_idx = 0; s_idx < n_sub; ++s_idx) {
                    const uint32_t g_lo = (s_idx * g_size) / n_sub;
                    const uint32_t g_hi = ((s_idx + 1u) * g_size) / n_sub;
                    const uint32_t sub_size = g_hi - g_lo;
                    const uint32_t sub_c0 = c0 + g_lo;
                    if (sub_size < 2u) {
                        continue;
                    }
                    bool ok = (n_passes > 0u);
                    for (uint32_t g = g_lo; g < g_hi && ok; ++g) {
                        for (uint32_t p = 0; p < n_passes; ++p) {
                            if (sol_work::compute_pass_q_count(nb, g, g_size, n_passes, 1u, p) == 0u) {
                                ok = false;
                                break;
                            }
                        }
                    }
                    // Group follower cores c = sub_c0 + 1 .. sub_c0 + sub_size - 1 into horizontal contiguous segments.
                    struct Seg {
                        CoreCoord p0;
                        CoreCoord p1;
                        uint32_t n = 0;
                    };
                    std::vector<Seg> segs;
                    if (ok) {
                        uint32_t f = sub_c0 + 1u;
                        while (f < sub_c0 + sub_size) {
                            const uint32_t row_y = f / grid_size.x;
                            const uint32_t x_lo = f % grid_size.x;
                            uint32_t f_end = f;
                            while (f_end + 1u < sub_c0 + sub_size && (f_end + 1u) / grid_size.x == row_y) {
                                ++f_end;
                            }
                            const uint32_t x_hi = f_end % grid_size.x;
                            const CoreCoord p0 = mesh_device->worker_core_from_logical_core({x_lo, row_y});
                            const CoreCoord p1 = mesh_device->worker_core_from_logical_core({x_hi, row_y});
                            if (p0.x > p1.x || p0.y != p1.y) {
                                ok = false;
                                break;
                            }
                            segs.push_back(Seg{p0, p1, x_hi - x_lo + 1u});
                            f = f_end + 1u;
                        }
                    }
                    if (ok && !segs.empty() && segs.size() <= 2u) {
                        const CoreCoord leader_phys =
                            mesh_device->worker_core_from_logical_core({sub_c0 % grid_size.x, sub_c0 / grid_size.x});
                        for (uint32_t lg = 0; lg < sub_size; ++lg) {
                            auto& mc = mcast_cfgs[sub_c0 + lg];
                            mc.enabled = 1u;
                            mc.is_leader = (lg == 0u) ? 1u : 0u;
                            mc.n_followers = sub_size - 1u;
                            mc.local_idx = lg;
                            mc.leader_x = static_cast<uint32_t>(leader_phys.x);
                            mc.leader_y = static_cast<uint32_t>(leader_phys.y);
                            if (lg == 0u) {
                                for (size_t s = 0; s < segs.size(); ++s) {
                                    mc.seg_x0[s] = static_cast<uint32_t>(segs[s].p0.x);
                                    mc.seg_y0[s] = static_cast<uint32_t>(segs[s].p0.y);
                                    mc.seg_x1[s] = static_cast<uint32_t>(segs[s].p1.x);
                                    mc.seg_y1[s] = static_cast<uint32_t>(segs[s].p1.y);
                                    mc.seg_ndests[s] = segs[s].n;
                                }
                            }
                        }
                    }
                }
            }
            c0 += std::max(1u, g_size);
        }
    }

    // Per-core runtime args (pack mcast coords into 4 words to keep Tensix kernel config buffer compact).
    std::vector<uint32_t> reader_signaler_args;
    if (ring_size > 1) {
        sdpa_fused_op_signaler->push_ring_sdpa_fused_op_rt_args(reader_signaler_args);
    }
    for (uint32_t c = 0; c < num_cores; ++c) {
        const CoreCoord core = {c % grid_size.x, c / grid_size.x};
        const auto& a = assignments[c];
        const auto& mc = mcast_cfgs[c];

        const uint32_t mc_meta = (mc.enabled & 1u) | ((mc.is_leader & 1u) << 1u) | ((mc.n_followers & 0x3Fu) << 2u) |
                                 ((mc.local_idx & 0x3Fu) << 8u) | ((mc.seg_ndests[0] & 0xFFu) << 16u) |
                                 ((mc.seg_ndests[1] & 0xFFu) << 24u);
        const uint32_t mc_leader = (mc.leader_x & 0xFFu) | ((mc.leader_y & 0xFFu) << 8u);
        const uint32_t mc_seg0 = (mc.seg_x0[0] & 0xFFu) | ((mc.seg_y0[0] & 0xFFu) << 8u) |
                                 ((mc.seg_x1[0] & 0xFFu) << 16u) | ((mc.seg_y1[0] & 0xFFu) << 24u);
        const uint32_t mc_seg1 = (mc.seg_x0[1] & 0xFFu) | ((mc.seg_y0[1] & 0xFFu) << 8u) |
                                 ((mc.seg_x1[1] & 0xFFu) << 16u) | ((mc.seg_y1[1] & 0xFFu) << 24u);

        KernelDescriptor::RTArgList r_args;
        r_args.push_back(c);
        r_args.push_back(a.head_start);
        r_args.push_back(a.head_stride);
        r_args.push_back(a.q_start);
        r_args.push_back(a.q_stride);
        r_args.push_back(a.waves_per_pass);
        r_args.push_back(mc_meta);
        r_args.push_back(mc_leader);
        r_args.push_back(mc_seg0);
        r_args.push_back(mc_seg1);
        if (ring_size > 1) {
            r_args.append(reader_signaler_args);
        }
        reader_kernel.emplace_runtime_args(core, r_args);

        KernelDescriptor::RTArgList w_args;
        w_args.push_back(a.head_start);
        w_args.push_back(a.head_stride);
        w_args.push_back(a.q_start);
        w_args.push_back(a.q_stride);
        w_args.push_back(a.waves_per_pass);
        writer_kernel.emplace_runtime_args(core, w_args);

        KernelDescriptor::RTArgList c_args;
        c_args.push_back(a.head_start);
        c_args.push_back(a.head_stride);
        c_args.push_back(a.q_start);
        c_args.push_back(a.q_stride);
        c_args.push_back(a.waves_per_pass);
        compute_kernel.emplace_runtime_args(core, c_args);
    }

    static_assert(kReaderKernelIndex == 0 && kWriterKernelIndex == 1 && kComputeKernelIndex == 2);
    desc.kernels.push_back(std::move(reader_kernel));
    desc.kernels.push_back(std::move(writer_kernel));
    desc.kernels.push_back(std::move(compute_kernel));

    // Fuse ring_attention_all_gather_async ONLY when ring_size > 1.
    if (ring_size > 1) {
        const auto& ag = *args.all_gather_operation_attributes;
        std::optional<ttnn::experimental::ccl::AllGatherFusedOpSignaler> all_gather_signaler =
            ttnn::experimental::ccl::AllGatherFusedOpSignaler();
        all_gather_signaler->init_fused_op(
            sdpa_fused_op_signaler->fused_op_receiver_cores_noc,
            sdpa_fused_op_signaler->fused_op_receiver_signal_semaphores,
            sdpa_fused_op_signaler->fused_op_signaler_mode);

        std::vector<Tensor> ag_inputs = {input_k, input_v};
        std::vector<Tensor> ag_outputs = {*tensor_args.gathered_k, *tensor_args.gathered_v};

        const RingAttentionRankMapping rank_mapping{
            .full_mesh = ag.full_mesh,
            .orientation = ag.snake_orientation,
            .mesh_rows = ag.mesh_rows,
            .mesh_cols = ag.mesh_cols};

        ring_attention_all_gather_async_multi_core_with_workers_helper(
            desc,
            ag_inputs,
            coord,
            ring_plan.forward_coord,
            ring_plan.backward_coord,
            ag_outputs,
            ag.dim,
            ag.num_links,
            ag.ring_size,
            transport_rank,
            ag.topology,
            ag.semaphore,
            ag.sub_device_id,
            all_gather_signaler,
            args.ccl_core_grid_offset,
            ag.core_allocation_strategy,
            /*input_batch_slice_idx=*/std::nullopt,
            /*gather_valid_Ht=*/std::nullopt,
            /*slot_id=*/std::nullopt,
            /*kv_actual_isl=*/std::nullopt,
            /*chunk_local_tiles=*/q_local_padded_Nt,
            /*kv_cache_num_layers=*/1,
            /*kv_cache_layer_idx=*/0,
            sdpa_fused_op_signaler->split_forwarding_enabled,
            /*partial_readiness_enabled=*/false,
            rank_mapping,
            /*ring_balance=*/nullptr);
    }

    return desc;
}

}  // namespace sol_sdpa_detail

tt::tt_metal::WorkloadDescriptor SolSDPAProgramFactory::create_workload_descriptor(
    const SolSDPAParams& args,
    const SolSDPAInputs& tensor_args,
    SolSDPAResult& output_tensors,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    tt::tt_metal::WorkloadDescriptor wd;
    const auto coords = tensor_coords.coords();
    wd.programs.reserve(coords.size());
    for (const auto& coord : coords) {
        auto desc = sol_sdpa_detail::build_sol_sdpa_program_descriptor(args, tensor_args, output_tensors, coord);
        wd.programs.push_back({ttnn::MeshCoordinateRange(coord), std::move(desc)});
    }
    return wd;
}

SolSDPAMeshWorkloadFactory::cached_mesh_workload_t SolSDPAMeshWorkloadFactory::create_mesh_workload(
    const SolSDPAParams& args,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const SolSDPAInputs& tensor_args,
    SolSDPAResult& output_tensors) {
    return descriptor_adapter_t::create_mesh_workload(args, tensor_coords, tensor_args, output_tensors);
}

void SolSDPAMeshWorkloadFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached_workload,
    const SolSDPAParams& args,
    const SolSDPAInputs& tensor_args,
    SolSDPAResult& output_tensors) {
    descriptor_adapter_t::apply_descriptor(cached_workload, args, tensor_args, output_tensors);

    if (args.ring_size <= 1) {
        return;
    }

    const auto& ag_semaphores = args.all_gather_operation_attributes->semaphore;
    TT_FATAL(
        ag_semaphores.size() > std::max(
                                   sol_sdpa_detail::ag_dyn::kForwardSemaphoreIdx,
                                   sol_sdpa_detail::ag_dyn::kBackwardSemaphoreIdx),
        "SolSDPA ring mode needs {} all-gather semaphores, got {}",
        std::max(sol_sdpa_detail::ag_dyn::kForwardSemaphoreIdx, sol_sdpa_detail::ag_dyn::kBackwardSemaphoreIdx) + 1,
        ag_semaphores.size());
    const auto forward_sem_addr =
        static_cast<uint32_t>(ag_semaphores.at(sol_sdpa_detail::ag_dyn::kForwardSemaphoreIdx).address());
    const auto backward_sem_addr =
        static_cast<uint32_t>(ag_semaphores.at(sol_sdpa_detail::ag_dyn::kBackwardSemaphoreIdx).address());

    for (auto& [coordinate_range, program] : cached_workload.workload.get_programs()) {
        TT_FATAL(
            coordinate_range.start_coord() == coordinate_range.end_coord(),
            "Expected SolSDPA cached programs to cover a single coordinate");
        const auto patch_semaphore_arg = [&program](uint32_t kernel_idx, uint32_t arg_idx, uint32_t address) {
            auto& args_by_core = tt::tt_metal::GetRuntimeArgs(program, kernel_idx);
            for (auto& args_by_y : args_by_core) {
                for (auto& core_args : args_by_y) {
                    if (arg_idx < core_args.size()) {
                        core_args[arg_idx] = address;
                    }
                }
            }
        };
        patch_semaphore_arg(
            sol_sdpa_detail::kAllGatherReaderForwardKernelIndex,
            sol_sdpa_detail::ag_dyn::kReaderSemaphoreArg,
            forward_sem_addr);
        patch_semaphore_arg(
            sol_sdpa_detail::kAllGatherWriterForwardKernelIndex,
            sol_sdpa_detail::ag_dyn::kWriterSemaphoreArg,
            forward_sem_addr);
        patch_semaphore_arg(
            sol_sdpa_detail::kAllGatherReaderBackwardKernelIndex,
            sol_sdpa_detail::ag_dyn::kReaderSemaphoreArg,
            backward_sem_addr);
        patch_semaphore_arg(
            sol_sdpa_detail::kAllGatherWriterBackwardKernelIndex,
            sol_sdpa_detail::ag_dyn::kWriterSemaphoreArg,
            backward_sem_addr);
    }
}

}  // namespace ttnn::prim
