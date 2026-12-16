// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/transformer/sdpa/device/sparse_ring_sdpa_program_factory.hpp"

#include <numeric>
#include <string>
#include "ttnn/operation.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/ccl_host_types.hpp"
#include "ttnn/operations/ccl/ccl_op_fusion.hpp"
#include "ttnn/operations/core/program_cache_l1.hpp"
#include "ttnn/operations/experimental/ccl/ring_attention_all_gather_async/device/ring_attention_all_gather_async_multi_core_with_workers_program_factory.hpp"
#include "ttnn/operations/transformer/sdpa/device/kernels/ring_joint_chain_layout.hpp"
#include "ttnn/operations/transformer/sdpa/device/ring_joint_kv_chains.hpp"
#include "ttnn/operations/transformer/sdpa/device/kernels/ring_id_sequencer.hpp"
#include "ttnn/operations/transformer/sdpa/device/sdpa_subblock_utils.hpp"
#include "ttnn/operations/transformer/sdpa/device/kernels/sparse_ring_balance_plan.hpp"
#include "ttnn/operations/transformer/sdpa/device/kernels/sparse_ring_k_chunk.hpp"
#include "ttnn/global_semaphore.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

#include <algorithm>
#include <array>
#include <vector>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <cmath>
#include <limits>
#include <memory>

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <internal/cluster_noc_helpers.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <hostdevcommon/common_values.hpp>

using namespace tt::tt_metal;
using ttnn::Tensor;

namespace {

namespace ag_rt = ttnn::ring_attention_all_gather_async_detail;
namespace ag_dyn = ttnn::experimental::prim::ring_attention_all_gather_async_dynamic;
namespace ring_joint = ttnn::operations::transformer::sdpa::ring_joint;

// Host-side summary of which ring-loop iterations do useful SDPA work. Bits are indexed by ring_iter,
// not ring_id; kernels still advance their sync/ring-id sequence on every iter before checking the mask.
struct RingWorkMasks {
    uint32_t active_ring_iter_mask = 0;
    uint32_t single_valid_kv_chunk_mask = 0;
};

struct RingJointRuntimeArgLayout {
    uint32_t reader_kv_cache_batch_idx = 0;
    uint32_t reader_logical_nt = 0;
    uint32_t reader_active_ring_iter_mask = 0;
    uint32_t writer_logical_nt = 0;
    uint32_t writer_active_ring_iter_mask = 0;
    uint32_t writer_single_valid_kv_chunk_mask = 0;
    uint32_t compute_logical_nt = 0;
    uint32_t compute_q_pre_wrap_start_tile = 0;
    uint32_t compute_q_pre_wrap_tile_count = 0;
    uint32_t compute_q_post_wrap_start_tile = 0;
    uint32_t compute_q_valid_tile_count = 0;
    uint32_t compute_active_ring_iter_mask = 0;
};

struct RingWritePlan {
    uint32_t transport_rank = 0;
    uint32_t forward_writes_expected = 0;
    uint32_t backward_writes_expected = 0;
    std::optional<ttnn::MeshCoordinate> forward_coord;
    std::optional<ttnn::MeshCoordinate> backward_coord;
};

constexpr uint32_t kReaderKernelIndex = 0;
constexpr uint32_t kWriterKernelIndex = 1;
constexpr uint32_t kComputeKernelIndex = 2;
// dynamic_local_n common args [per-device tiles, the busiest core's Q block count, balanced, Q permutation stride]:
// after logical_n_tensor's address on the reader and writer, first on compute.
constexpr uint32_t kDynamicArgsDataflow = 1;
constexpr uint32_t kDynamicArgsCompute = 0;
// Q blocks a core may hold in L1 at once (the kernels' per-block state is a 32-bit bitmask).
constexpr uint32_t kResidentMaxSlots = 32;

// The all-gather appends reader-forward, writer-forward, reader-backward, writer-backward after the three SDPA kernels.
constexpr uint32_t kFirstAllGatherKernelIndex = 3;
// The balance kernel follows the gather's four.
constexpr uint32_t kBalanceKernelIndex = kFirstAllGatherKernelIndex + 4;
constexpr uint32_t kAllGatherReaderForwardKernelIndex = kFirstAllGatherKernelIndex + ag_rt::kReaderForwardKernelOffset;
constexpr uint32_t kAllGatherWriterForwardKernelIndex = kFirstAllGatherKernelIndex + ag_rt::kWriterForwardKernelOffset;
constexpr uint32_t kAllGatherReaderBackwardKernelIndex =
    kFirstAllGatherKernelIndex + ag_rt::kReaderBackwardKernelOffset;
constexpr uint32_t kAllGatherWriterBackwardKernelIndex =
    kFirstAllGatherKernelIndex + ag_rt::kWriterBackwardKernelOffset;

// Runtime-arg offsets. Descriptor construction appends the same slots through CheckedRuntimeArgList, so layout
// edits fail on program creation.
// Q, K, V, gathered K, gathered V, and attention sink (always null).
constexpr uint32_t kReaderBaseBufferArgCount = 6;
constexpr uint32_t kReaderQWorkArgCount = 3;
constexpr uint32_t kRingJointChainConfigArgCount = ring_joint::kChainConfigRuntimeArgCount;
constexpr uint32_t kRingJointChainCompileArgCount = ring_joint::kChainCompileArgCount;
constexpr uint32_t kRingJointChainSemaphoreCompileArgCount = ring_joint::kChainSemaphoreCompileArgCount;
constexpr uint32_t kRingJointChainMcastEnabledCompileArgOffset = ring_joint::kChainMcastEnabledCompileArgOffset;
constexpr uint32_t kReaderBatchChainExtraArgCount = 1;
constexpr uint32_t kWriterBaseArgCount = 3;  // output address, Q range
constexpr uint32_t kComputeRingSequencerArgCount = 6;

struct CheckedRuntimeArgList {
    KernelDescriptor::RTArgList args;
    uint32_t size = 0;

    template <typename T>
    void push_back(const T& value) {
        args.push_back(value);
        size++;
    }

    void append(const std::vector<uint32_t>& values) {
        args.append(values);
        size += values.size();
    }

    template <typename T>
    void push_checked(uint32_t expected_index, const T& value, const char* name) {
        TT_FATAL(
            size == expected_index,
            "SparseRingSDPA runtime arg {} expected index {}, got {} before append",
            name,
            expected_index,
            size);
        push_back(value);
    }
};

// Build the per-device ring-loop masks passed to reader/compute/writer. This mirrors the kernel ring-id order and
// marks the ring_iter entries whose shard has K/V inside logical_n.
RingWorkMasks build_ring_work_masks(
    const ttnn::prim::SparseRingSDPAParams& args,
    const ttnn::prim::SparseRingSDPAInputs& tensor_args,
    const RingWritePlan& ring_write_plan,
    uint32_t logical_n) {
    const uint32_t ring_size = static_cast<uint32_t>(args.all_gather_operation_attributes.ring_size);
    TT_FATAL(
        ring_size <= std::numeric_limits<uint32_t>::digits,
        "SparseRingSDPA host ring-work masks support up to {} ring iterations. Got ring_size={}",
        std::numeric_limits<uint32_t>::digits,
        ring_size);
    const uint32_t logical_nt = tt::div_up(logical_n, tt::constants::TILE_HEIGHT);
    const uint32_t kv_local_padded_Nt = tensor_args.local_kv_seq_len() / tt::constants::TILE_HEIGHT;
    const uint32_t k_chunk_tile_count = args.get_k_chunk_size() / tt::constants::TILE_HEIGHT;
    const uint32_t num_local_k_chunks = tt::div_up(tensor_args.local_kv_seq_len(), args.get_k_chunk_size());

    RingWorkMasks masks;
    RingIdSequencer seq(
        ring_write_plan.transport_rank,
        ring_size,
        ring_write_plan.backward_writes_expected,
        ring_write_plan.forward_writes_expected);
    // RingIdSequencer accepts a sync callback for kernel semaphore waits. Host planning only needs the
    // same ring-id sequence, so use a no-op callback.
    auto noop_sync = [](uint32_t, uint32_t) {};

    for (uint32_t ring_iter = 0; ring_iter < ring_size; ++ring_iter) {
        const uint32_t ring_id = seq.get_next_ring_id(noop_sync);
        uint32_t valid_kv_chunks = 0;
        for (uint32_t k_chunk = 0; k_chunk < num_local_k_chunks; ++k_chunk) {
            const uint32_t local_tile_start = k_chunk * k_chunk_tile_count;
            if (local_tile_start < kv_local_padded_Nt && ring_id * kv_local_padded_Nt + local_tile_start < logical_nt) {
                valid_kv_chunks++;
            }
        }
        if (valid_kv_chunks > 0) {
            masks.active_ring_iter_mask |= (1u << ring_iter);
        }
        if (valid_kv_chunks <= 1) {
            masks.single_valid_kv_chunk_mask |= (1u << ring_iter);
        }
    }

    return masks;
}

RingWritePlan build_ring_write_plan(
    const ttnn::prim::SparseRingSDPAParams& args,
    const ttnn::prim::SparseRingSDPAInputs& tensor_args,
    const ttnn::MeshCoordinate& coord) {
    RingWritePlan plan;
    const auto& ag = args.all_gather_operation_attributes;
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
        TT_FATAL(ag.topology == ttnn::ccl::Topology::Ring, "Topology must be Linear or Ring");
        plan.forward_writes_expected = num_targets_forward;
        plan.backward_writes_expected = num_targets_backward;
    }

    return plan;
}

RingJointRuntimeArgLayout get_runtime_arg_layout(bool use_head_chain, bool k_uses_batch_chain) {
    const uint32_t head_chain_args = use_head_chain ? kRingJointChainConfigArgCount : 0;
    const uint32_t batch_chain_args =
        k_uses_batch_chain ? (kRingJointChainConfigArgCount + kReaderBatchChainExtraArgCount) : 0;

    RingJointRuntimeArgLayout layout;
    layout.reader_kv_cache_batch_idx = kReaderBaseBufferArgCount + 2;
    layout.reader_logical_nt = kReaderBaseBufferArgCount + kReaderQWorkArgCount + head_chain_args + batch_chain_args;
    layout.reader_active_ring_iter_mask = layout.reader_logical_nt + 1;
    layout.writer_logical_nt = kWriterBaseArgCount;
    layout.writer_active_ring_iter_mask = layout.writer_logical_nt + 1;
    layout.writer_single_valid_kv_chunk_mask = layout.writer_active_ring_iter_mask + 1;
    layout.compute_logical_nt = kComputeRingSequencerArgCount;
    layout.compute_q_pre_wrap_start_tile = layout.compute_logical_nt + 1;
    layout.compute_q_pre_wrap_tile_count = layout.compute_q_pre_wrap_start_tile + 1;
    layout.compute_q_post_wrap_start_tile = layout.compute_q_pre_wrap_tile_count + 1;
    layout.compute_q_valid_tile_count = layout.compute_q_post_wrap_start_tile + 1;
    layout.compute_active_ring_iter_mask = layout.compute_q_valid_tile_count + 1;
    return layout;
}

}  // namespace

namespace ttnn::prim {

namespace {

struct BalanceConfig {
    bool on = false;
    bool remote = false;
    CoreCoord core;      // logical
    uint32_t units = 0;  // NH x q_blocks, head-major
    uint32_t cores = 0;
    uint32_t q_blocks = 0;    // Q blocks per head
    uint32_t cost_words = 0;  // cost words per core in a table page
    uint32_t unit_cost = 0;   // fixed cost per unit (sparse_balance::kUnitCost, plus the pooled entries' work)
    uint32_t swappable = 0;   // full Q blocks (a partial last block never moves)
    uint32_t devices = 1;
    uint32_t scratch_bytes = 0;
    uint32_t max_bins = 0;  // the most cores a head spans
};

// The balance core: the next core the gather's worker selection would take after its own workers.
std::optional<CoreCoord> choose_balance_core(
    const SparseRingSDPAParams& args, const SparseRingSDPAInputs& tensor_args) {
    const auto& ag = args.all_gather_operation_attributes;
    auto* mesh = tensor_args.input_q.device();
    const auto gather = ttnn::ccl::try_choose_worker_cores(
        ag.num_links, 2, mesh, ag.sub_device_id, args.ccl_core_grid_offset, std::nullopt, ag.core_allocation_strategy);
    const auto more = ttnn::ccl::try_choose_worker_cores(
        1,
        2 * ag.num_links + 1,
        mesh,
        ag.sub_device_id,
        args.ccl_core_grid_offset,
        std::nullopt,
        ag.core_allocation_strategy);
    if (!gather.all_placeable() || !more.all_placeable() || more.cores.size() != gather.cores.size() + 1) {
        return std::nullopt;
    }
    for (const auto& c : more.cores) {
        if (std::find(gather.cores.begin(), gather.cores.end(), c) == gather.cores.end()) {
            return c;
        }
    }
    return std::nullopt;
}

// Cross-device swaps write other devices' DRAM with this device's bank map (as the gather does).
bool same_dram_banks_on_every_device(tt::tt_metal::distributed::MeshDevice* mesh) {
    const auto banks_of = [](const tt::tt_metal::IDevice* device) {
        std::vector<std::array<uint64_t, 3>> banks;
        for (const auto& bank : tt::tt_metal::internal::get_dram_bank_table(device->id())) {
            banks.push_back({bank.noc_x, bank.noc_y, bank.base_addr});
        }
        return banks;
    };
    const auto devices = mesh->get_devices();
    const auto first = banks_of(devices.front());
    return std::all_of(devices.begin(), devices.end(), [&](const auto* device) { return banks_of(device) == first; });
}

// dynamic_local_n: per-device tiles of the largest call a program serves: the gathered capacity's, at most kMaxPieces K
// pieces (validated per call).
uint32_t largest_dynamic_call_tiles(const SparseRingSDPAParams& args, const SparseRingSDPAInputs& tensor_args) {
    const uint32_t capacity_tiles =
        tensor_args.gathered_k.logical_shape()[2] / args.ring_size / tt::constants::TILE_HEIGHT;
    return std::min(
        capacity_tiles, sparse_ring_k_chunk::kMaxPieces * (args.get_k_chunk_size() / tt::constants::TILE_HEIGHT));
}

// dynamic_local_n: the tables, buffers and the balance kernel's arrays are sized for the largest Q block count (up to
// the largest call's) whose split fits the limits below; a call with more Q blocks keeps its static split.
BalanceConfig make_balance_config(const SparseRingSDPAParams& args, const SparseRingSDPAInputs& tensor_args) {
    BalanceConfig c;
    // Pooled route: a unit also processes one pooled entry per mask block, ~1.5 x blocks / 64 kept blocks (calibrated).
    const uint32_t mask_blocks = tensor_args.block_mask.logical_shape()[3];
    c.unit_cost = sparse_balance::kUnitCost + (tensor_args.pooled_route() ? tt::div_up(mask_blocks * 3, 128) : 0u);
    const uint32_t mask_row_bytes = mask_blocks * sizeof(uint32_t);
    const CoreCoord grid = args.program_config.compute_with_storage_grid_size;
    const uint32_t heads = tensor_args.input_q.logical_shape()[1];
    c.cores = grid.x * grid.y;
    // Limits: 15-bit unit indices, kMaxCoreUnits per table, a core's costs (64-byte aligned) in one reader plan page,
    // the balance kernel's local scratch budget, a head's bins in a byte.
    const uint32_t plan_page_bytes = 64 + mask_row_bytes;
    const auto fits = [&](uint32_t q_blocks, uint32_t bins) {
        const uint32_t units = heads * q_blocks;
        const uint32_t max_q = tt::div_up(units, c.cores);
        return units < (1u << 15) && q_blocks <= sparse_balance::kMaxUnitsPerHead &&
               max_q <= sparse_balance::kMaxCoreUnits &&
               sparse_balance::cost_words_per_core(max_q) * sizeof(uint32_t) + 63 <= plan_page_bytes &&
               bins <= sparse_balance::kMaxBins &&
               sparse_balance::local_scratch_bytes(q_blocks, bins) <= sparse_balance::kMaxLocalScratchBytes;
    };
    bool fit = false;
    if (args.dynamic_local_n) {
        const uint32_t largest_q_blocks = tt::div_up(largest_dynamic_call_tiles(args, tensor_args), args.block_tiles());
        // max_bins is the most over every smaller count too, so it bounds every call the kernel balances.
        uint32_t bins = 0;
        for (uint32_t q = 1; q <= largest_q_blocks; ++q) {
            bins = std::max(bins, sparse_balance::StaticSplit{heads * q, c.cores, q}.max_bins());
            if (!fits(q, bins)) {
                break;
            }
            c.q_blocks = q;
            c.max_bins = bins;
        }
        c.swappable = c.q_blocks;
        fit = c.q_blocks > 0;
    } else {
        // Logical, as the work split.
        const uint32_t q_tiles = tt::div_up(tensor_args.input_q.logical_shape()[2], tt::constants::TILE_HEIGHT);
        c.q_blocks = tt::div_up(q_tiles, args.block_tiles());
        c.swappable = q_tiles / args.block_tiles();
        c.max_bins = sparse_balance::StaticSplit{heads * c.q_blocks, c.cores, c.q_blocks}.max_bins();
        fit = fits(c.q_blocks, c.max_bins);
    }
    c.units = heads * c.q_blocks;
    c.cost_words = sparse_balance::cost_words_per_core(tt::div_up(c.units, c.cores));
    const auto core = choose_balance_core(args, tensor_args);
    if (!core.has_value() || !fit) {
        return c;
    }
    constexpr uint32_t kMaxScratchBytes = 512 * 1024;  // the balance core's L1 holds the cost pages and the plan
    // Wormhole keeps the kernel's local scratch in this CB too (its local data memory is too small).
    const uint32_t local_in_l1 = tensor_args.input_q.device()->arch() == tt::ARCH::WORMHOLE_B0
                                     ? (sparse_balance::local_scratch_bytes(c.q_blocks, c.max_bins) + 3) / 4 * 4
                                     : 0u;
    const auto scratch = [&](uint32_t devices) {
        return sparse_balance::Scratch(devices, c.cores, c.cost_words, c.q_blocks, c.swappable, c.units).words *
                   sizeof(uint32_t) +
               64 + local_in_l1;
    };
    c.core = *core;
    c.on = scratch(1) <= kMaxScratchBytes;
    // Fabric increments address the balance core with this device's NoC coordinates: every device must map it alike.
    auto* mesh = tensor_args.input_q.device();
    const CoreCoord noc = mesh->worker_core_from_logical_core(c.core);
    bool same_noc = true;
    for (auto* device : mesh->get_devices()) {
        same_noc = same_noc && device->worker_core_from_logical_core(c.core) == noc;
    }
    // Wormhole: the cross-device exchange compiled into the gather writer (RING_ATTENTION_BALANCE) puts that NCRISC
    // kernel past WH's 16 KB instruction RAM, so Wormhole balances within each device only.
    const bool writer_fits = mesh->arch() != tt::ARCH::WORMHOLE_B0;
    c.remote = c.on && writer_fits && same_noc && args.ring_size > 1 &&
               !args.all_gather_operation_attributes.full_mesh &&
               tt::tt_fabric::is_1d_fabric_config(tt::tt_fabric::GetFabricConfig(*mesh)) &&
               scratch(args.ring_size) <= kMaxScratchBytes && same_dram_banks_on_every_device(mesh);
    c.devices = c.remote ? static_cast<uint32_t>(args.ring_size) : 1u;
    c.scratch_bytes = scratch(c.devices);
    return c;
}

// dynamic_local_n: whether a call of q_blocks Q blocks per head runs balanced, i.e. within the bounds the program was
// sized for.
bool balances_call(const BalanceConfig& c, uint32_t heads, uint32_t q_blocks) {
    if (!c.on || q_blocks > c.q_blocks) {
        return false;
    }
    const sparse_balance::StaticSplit split{heads * q_blocks, c.cores, q_blocks};
    const uint32_t max_q = tt::div_up(split.units, c.cores);
    TT_FATAL(
        split.units <= c.units && split.max_bins() <= c.max_bins && max_q <= c.cost_words &&
            max_q <= sparse_balance::kMaxCoreUnits,
        "SparseRingSDPA load balancing: a call of {} units ({} per core, {} bins) exceeds the program's bounds "
        "({} units, {} cost words, {} bins)",
        split.units,
        max_q,
        split.max_bins(),
        c.units,
        c.cost_words,
        c.max_bins);
    return true;
}

// Static Q-block permutation within each head: position j of a head is Q block (j * stride) % q. The flat split
// hands each core a run of positions, so with a stride near Q / golden ratio (coprime to Q: a bijection) every core
// gets Q blocks spread over the whole head instead of one contiguous run. A policy whose dense rows are a prefix of
// each shard (MiniMax-H3's exempt prefix tiles) then loads a head group's cores evenly instead of piling the dense rows
// onto its first cores. Head groups, producers and the work per position are unchanged; with load balancing the unit
// tables place every block instead.
uint32_t q_perm_stride_for(uint32_t q) {
    if (q < 3) {
        return 1u;
    }
    const auto target = static_cast<uint32_t>(std::lround(static_cast<double>(q) * 0.6180339887498949));
    for (uint32_t d = 0; d < q; ++d) {
        for (const uint32_t s : {target + d, target - d}) {
            if (s > 1 && s < q && std::gcd(s, q) == 1) {
                return s;
            }
        }
    }
    return 1u;
}

// The balance kernel's DRAM buffers and fabric semaphores, owned by the cached workload (all but table: remote only).
struct BalanceResources {
    std::shared_ptr<Tensor> table;
    std::shared_ptr<Tensor> partner;
    std::shared_ptr<Tensor> import_q;
    std::shared_ptr<Tensor> import_mask;
    std::shared_ptr<Tensor> export_out;
    std::optional<GlobalSemaphore> tables_arrived;
    std::optional<GlobalSemaphore> imports_arrived;
    std::optional<GlobalSemaphore> returns_arrived;
    std::optional<GlobalSemaphore> tables_read;
};

// Group delivery: a producer multicasts to at most this many rectangles.
constexpr uint32_t kGroupMaxRects = 8;
// Group delivery words per core: [role, producer x, producer y, receivers, rectangles, (x0, y0, x1, y1, cores)...].
constexpr uint32_t kGroupArgWords = 5 + 5 * kGroupMaxRects;

// The flat (batch, head, Q block) units of every core, the K/V chains over them and the head groups' delivery words.
struct SparseQWorkPlan {
    std::vector<ring_joint::CoreWork> core_work;
    std::vector<ring_joint::ChainConfig> head_chain_configs;   // MHA K/V or separate-V V
    std::vector<ring_joint::ChainConfig> batch_chain_configs;  // Shared K for separate-V
    std::vector<uint32_t> k_chain_max_q;                       // per-core loop-padding count
    bool k_mcast_enabled = false;
    std::string k_mcast_fallback_reason;
    std::vector<std::vector<uint32_t>> group_args;
};

// pad_group_args: every core's group words take kGroupArgWords, so a cached program's per-core arg counts hold for
// every split (dynamic_local_n).
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
SparseQWorkPlan build_q_work_plan(
    tt::tt_metal::distributed::MeshDevice* mesh_device,
    const CoreCoord& grid_size,
    uint32_t B,
    uint32_t NH,
    uint32_t num_local_q_chunks,
    bool use_head_chain,
    bool k_uses_batch_chain,
    bool group_mcast,
    bool pad_group_args) {
    using ring_joint::ChainSegment;
    using ring_joint::HeadSegmentRef;
    const uint32_t num_cores = grid_size.x * grid_size.y;
    SparseQWorkPlan plan;
    auto& core_work = plan.core_work;
    auto& head_chain_configs = plan.head_chain_configs;
    core_work.resize(num_cores);
    head_chain_configs.resize(use_head_chain ? num_cores : 0);
    plan.batch_chain_configs.resize(k_uses_batch_chain ? num_cores : 0);
    std::vector<std::vector<HeadSegmentRef>> head_segments(use_head_chain ? NH : 0);

    // Evenly distribute flat global Q blocks across cores
    const uint32_t all_heads_num_q_chunks = B * NH * num_local_q_chunks;
    const uint32_t cores_doing_extra_work = all_heads_num_q_chunks % num_cores;
    const uint32_t base_chunks_per_core = all_heads_num_q_chunks / num_cores;
    uint32_t next_global_chunk = 0;
    for (uint32_t i = 0; i < num_cores; ++i) {
        CoreCoord core = {i % grid_size.x, i / grid_size.x};
        uint32_t chunk_count = base_chunks_per_core + ((i < cores_doing_extra_work) ? 1 : 0);
        if (next_global_chunk >= all_heads_num_q_chunks) {
            chunk_count = 0;
        } else if (chunk_count > all_heads_num_q_chunks - next_global_chunk) {
            chunk_count = all_heads_num_q_chunks - next_global_chunk;
        }

        auto& work = core_work.at(i);
        work.physical_core = mesh_device->worker_core_from_logical_core(core);
        work.global_q_start = next_global_chunk;
        work.global_q_count = chunk_count;
        ring_joint::append_head_work(
            core_work, head_segments, i, next_global_chunk, chunk_count, num_local_q_chunks, NH);

        next_global_chunk += chunk_count;
    }

    if (k_uses_batch_chain) {
        ring_joint::build_shared_k_chain(core_work, plan.batch_chain_configs);
    }
    plan.k_chain_max_q.assign(plan.batch_chain_configs.size(), 0);
    plan.k_mcast_enabled = k_uses_batch_chain && ring_joint::build_shared_k_mcast(
                                                     core_work,
                                                     plan.batch_chain_configs,
                                                     plan.k_chain_max_q,
                                                     grid_size,
                                                     mesh_device,
                                                     plan.k_mcast_fallback_reason);

    // Build static MHA/shared-K V head chains.
    if (use_head_chain) {
        for (uint32_t head_id = 0; head_id < static_cast<uint32_t>(head_segments.size()); ++head_id) {
            const auto& segs = head_segments[head_id];
            if (segs.size() < 2) {
                continue;
            }
            std::vector<ChainSegment> chain_segs;
            chain_segs.reserve(segs.size());
            for (const auto& seg : segs) {
                chain_segs.emplace_back(
                    seg.core_idx, core_work[seg.core_idx].head_work[seg.head_work_index].q_chunk_count);
            }
            // A core spanning two heads streams both into the same K/V CBs, so its CB pointer drifts from the chain's
            // and a forward could overwrite an entry in use. Such cores read their own K/V: drop them from the tail.
            while (!chain_segs.empty() && core_work[chain_segs.back().first].head_work.size() > 1) {
                chain_segs.pop_back();
            }
            ring_joint::build_linear_chain(chain_segs, head_id, head_chain_configs, core_work);
        }
    }

    // Group delivery: per core [role, producer x, producer y, receivers, rectangles, (x0, y0, x1, y1, cores)...].
    // A group is a head chain's members; the producer (first member in core order) reads every piece from DRAM and
    // multicasts it to rectangles of consecutive NoC x on one row each, so no multicast lands outside the group.
    auto& group_args = plan.group_args;
    group_args.assign(num_cores, std::vector<uint32_t>{0u, 0u, 0u, 0u, 0u});
    if (group_mcast) {
        for (uint32_t h = 0; h < static_cast<uint32_t>(head_segments.size()); ++h) {
            std::vector<uint32_t> members;
            for (const auto& seg : head_segments[h]) {
                const auto& cfg = head_chain_configs.at(seg.core_idx);
                if (!cfg.participates || cfg.head != h ||
                    std::find(members.begin(), members.end(), seg.core_idx) != members.end()) {
                    continue;
                }
                TT_FATAL(
                    core_work[seg.core_idx].head_work.size() == 1,
                    "SparseRingSDPA group delivery: core {} of head {} spans two heads",
                    seg.core_idx,
                    h);
                members.push_back(seg.core_idx);
            }
            if (members.size() < 2) {
                continue;
            }
            const uint32_t producer = *std::min_element(members.begin(), members.end());
            const CoreCoord prod_phys = core_work[producer].physical_core;
            std::map<uint32_t, std::vector<uint32_t>> receiver_xs_by_row;
            for (const uint32_t ci : members) {
                if (ci != producer) {
                    receiver_xs_by_row[core_work[ci].physical_core.y].push_back(core_work[ci].physical_core.x);
                }
            }
            std::vector<std::array<uint32_t, 5>> rects;
            for (auto& [y, xs] : receiver_xs_by_row) {
                std::sort(xs.begin(), xs.end());
                size_t run_start = 0;
                for (size_t k = 1; k <= xs.size(); ++k) {
                    if (k == xs.size() || xs[k] != xs[k - 1] + 1) {
                        rects.push_back({xs[run_start], y, xs[k - 1], y, static_cast<uint32_t>(k - run_start)});
                        run_start = k;
                    }
                }
            }
            TT_FATAL(
                rects.size() <= kGroupMaxRects,
                "SparseRingSDPA group delivery: head {} needs {} multicast rectangles (at most {})",
                h,
                rects.size(),
                kGroupMaxRects);
            const uint32_t n_receivers = static_cast<uint32_t>(members.size() - 1);
            for (const uint32_t ci : members) {
                auto& a = group_args[ci];
                a = {
                    ci == producer ? 1u : 2u,
                    static_cast<uint32_t>(prod_phys.x),
                    static_cast<uint32_t>(prod_phys.y),
                    n_receivers,
                    0u};
                if (ci == producer) {
                    a[4] = static_cast<uint32_t>(rects.size());
                    for (const auto& r : rects) {
                        a.insert(a.end(), r.begin(), r.end());
                    }
                }
            }
            log_debug(
                tt::LogOp,
                "SparseRingSDPA group: head {} producer core {} -> {} receivers in {} rectangles",
                h,
                producer,
                n_receivers,
                rects.size());
        }
        // The reader leaves the head chain's transfers out with group delivery (v_chain_moves): no member may be
        // left outside a group.
        for (uint32_t i = 0; i < num_cores; ++i) {
            TT_FATAL(
                !head_chain_configs[i].participates || group_args[i][0] != 0,
                "SparseRingSDPA: head chain member core {} has no delivery group",
                i);
        }
    }
    if (pad_group_args) {
        for (auto& a : group_args) {
            a.resize(kGroupArgWords, 0u);
        }
    }
    return plan;
}

// Per-coord ProgramDescriptor build, looped over coords by create_workload_descriptor().
//
// The kernels keep the dense ring op's argument layout: positional compile-time and runtime args for features this
// op never uses (joint tokens, KV cache, causal, sliding window, latent V) are still emitted, as constants, so every
// index the kernels read stays where it was.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
tt::tt_metal::ProgramDescriptor build_sparse_ring_sdpa_program_descriptor(
    const SparseRingSDPAParams& args,
    const SparseRingSDPAInputs& tensor_args,
    SparseRingSDPAResult& output_tensors,
    const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate,
    const BalanceConfig& balancing,
    const BalanceResources* balance_res) {
    TT_FATAL(
        mesh_dispatch_coordinate.has_value(),
        "build_sparse_ring_sdpa_program_descriptor requires mesh_dispatch_coordinate");
    const auto& coord = mesh_dispatch_coordinate.value();
    /*
        input_tensor_q / k / v: 1 x NH x local_N x DH (sequence-sharded across the ring)
        gathered_k / gathered_v: 1 x NH x padded_N x DH (fused all-gather)
        block_mask: 1 x NH x nqb_pad x n_blocks_pad (uint32); pooled_k / pooled_v (optional): 1 x NH x n_blocks_pad x DH
        output_tensor: 1 x NH x local_N x DH

    Every core keeps the Q blocks of its current pass and their softmax state in L1; each pass replays the ring over
    the K/V gathered once. Each K/V piece a head group keeps is delivered once to the group.
    */

    log_debug(tt::LogOp, "SparseRingSDPA create_descriptor");

    const auto& input_tensor_q = tensor_args.input_q;
    const auto& input_tensor_k = tensor_args.input_k;
    const auto& input_tensor_v = tensor_args.input_v;
    const auto& gathered_input_tensor_k = tensor_args.gathered_k;
    const auto& gathered_input_tensor_v = tensor_args.gathered_v;

    auto& output_tensor = output_tensors[SPARSE_RING_SDPA_OUTPUT_IDX];

    std::size_t q_chunk_size = args.get_q_chunk_size();
    std::size_t k_chunk_size = args.get_k_chunk_size();

    tt::tt_metal::ProgramDescriptor desc;

    auto* mesh_device = input_tensor_q.device();
    const RingWritePlan ring_write_plan = build_ring_write_plan(args, tensor_args, coord);
    const uint32_t transport_rank = ring_write_plan.transport_rank;
    const uint32_t forward_writes_expected = ring_write_plan.forward_writes_expected;
    const uint32_t backward_writes_expected = ring_write_plan.backward_writes_expected;
    const auto& forward_coord = ring_write_plan.forward_coord;
    const auto& backward_coord = ring_write_plan.backward_coord;

    log_debug(tt::LogOp, "transport rank: {}", transport_rank);

    const float scale_value =
        args.scale.value_or(1.0f / std::sqrt(static_cast<float>(input_tensor_q.logical_shape()[-1])));

    std::optional<ttnn::prim::RingSDPAFusedOpSignaler> sdpa_fused_op_signaler = ttnn::prim::RingSDPAFusedOpSignaler();

    // Minimally use matmul fused op signaler
    sdpa_fused_op_signaler->init_all_gather(
        args.all_gather_operation_attributes.ring_size,
        transport_rank,
        forward_writes_expected,
        backward_writes_expected);

    const auto& q_shape = input_tensor_q.logical_shape();
    const auto& k_shape = gathered_input_tensor_k.logical_shape();

    log_debug(tt::LogOp, "q_shape: {}", q_shape);
    log_debug(tt::LogOp, "k_shape (gathered): {}", k_shape);
    log_debug(tt::LogOp, "v_shape (gathered): {}", gathered_input_tensor_v.logical_shape());

    const uint32_t B = q_shape[0];
    const uint32_t NH = q_shape[1];
    const uint32_t NHK = k_shape[1];
    const uint32_t NHV = input_tensor_v.logical_shape()[1];
    const uint32_t DH = q_shape[3];
    const uint32_t vDH = input_tensor_v.logical_shape()[3];
    const uint32_t q_local_padded_N = q_shape[2];
    const uint32_t kv_local_padded_N = tensor_args.local_kv_seq_len();
    const uint32_t ring_size = static_cast<uint32_t>(args.all_gather_operation_attributes.ring_size);
    const uint32_t gathered_padded_N = k_shape[2];

    // MHA only (validated): no GQA grouped chains. One local K head shares K over every core (shared-K chain).
    constexpr bool gqa_grouped_kv = false;
    const bool k_uses_batch_chain = ring_joint::uses_shared_k_batch_chain(gqa_grouped_kv, NHK);
    const bool use_head_chain =
        ring_joint::uses_v_head_chain(/*enable_kv_chains=*/true, gqa_grouped_kv, /*v_shares_k_buffer=*/false);

    const uint32_t q_local_padded_Nt = q_local_padded_N / tt::constants::TILE_HEIGHT;
    const uint32_t kv_local_padded_Nt = kv_local_padded_N / tt::constants::TILE_HEIGHT;
    const uint32_t gathered_padded_Nt = gathered_padded_N / tt::constants::TILE_HEIGHT;
    const uint32_t DHt = DH / tt::constants::TILE_WIDTH;
    const uint32_t vDHt = vDH / tt::constants::TILE_WIDTH;
    // With logical_n_tensor the kernels read the length on device; host values use the padded length.
    const bool has_logical_n_tensor = tensor_args.logical_n_tensor.has_value();
    const uint32_t host_logical_n =
        has_logical_n_tensor ? kv_local_padded_N * ring_size : static_cast<uint32_t>(args.logical_n);
    const RingWorkMasks ring_work_masks = build_ring_work_masks(args, tensor_args, ring_write_plan, host_logical_n);
    const RingJointRuntimeArgLayout runtime_arg_layout = get_runtime_arg_layout(use_head_chain, k_uses_batch_chain);
    const uint32_t logical_nt = tt::div_up(host_logical_n, tt::constants::TILE_HEIGHT);
    // Chunked-prefill Q mapping words of the shared runtime-arg layout; unused here.
    constexpr uint32_t kUnusedQMappingWord = 0;

    const uint32_t Sq_chunk_t = q_chunk_size / tt::constants::TILE_HEIGHT;
    const uint32_t Sk_chunk_t = k_chunk_size / tt::constants::TILE_HEIGHT;

    // Block geometry. Blocks are block_size tokens (block_tiles tiles) inside each shard; ring_size x mask_nb_pad
    // blocks, of which a mask row (ring_size x mask_nw_pad entries) covers mask_block_factor per entry, as the pooled
    // tensors (when given) do one each; a pooled "chunk" is Sk_chunk_t pooled rows. Without pooled K / V (kept blocks
    // only) the pooled route is compiled out and there are no pooled chunks.
    const bool pooled_route = tensor_args.pooled_route();
    const uint32_t block_tiles = args.block_tiles();
    const uint32_t block_tokens = block_tiles * tt::constants::TILE_HEIGHT;
    const uint32_t mask_nkc = tt::div_up(kv_local_padded_Nt, Sk_chunk_t);
    const uint32_t mask_block_factor = args.mask_block_factor;
    const uint32_t mask_nw_pad = tensor_args.block_mask.logical_shape()[3] / ring_size;
    const uint32_t mask_n_blocks_pad = tensor_args.block_mask.logical_shape()[3] * mask_block_factor;
    const uint32_t mask_nb_pad = mask_n_blocks_pad / ring_size;
    const uint32_t mask_nb = tt::div_up(kv_local_padded_Nt, block_tiles);
    const uint32_t mask_nqb_pad = tensor_args.block_mask.logical_shape()[2];
    const uint32_t pooled_tiles = pooled_route ? mask_n_blocks_pad / tt::constants::TILE_HEIGHT : 0u;
    const uint32_t pooled_chunks = tt::div_up(pooled_tiles, Sk_chunk_t);
    const uint32_t pooled_last_tiles = pooled_chunks > 0 ? pooled_tiles - (pooled_chunks - 1) * Sk_chunk_t : 0u;
    // The reader reads whole mask rows; the plan page's scratch also stages the block counts (a word per block).
    const uint32_t mask_row_bytes = tensor_args.block_mask.logical_shape()[3] * sizeof(uint32_t);
    const uint32_t plan_scratch_bytes = mask_n_blocks_pad * sizeof(uint32_t);
    // Validated on the op.
    TT_ASSERT(mask_nkc <= sparse_ring_k_chunk::kMaxPieces);
    TT_ASSERT(mask_nb <= mask_nb_pad);
    TT_ASSERT(Sk_chunk_t % block_tiles == 0);
    TT_ASSERT(Sq_chunk_t == block_tiles);

    const uint32_t compile_time_logical_n = has_logical_n_tensor ? 0u : static_cast<uint32_t>(args.logical_n);
    const uint32_t compile_time_logical_nt = has_logical_n_tensor ? 0u : logical_nt;
    const uint32_t compile_time_global_n_partial_col = compile_time_logical_n % tt::constants::TILE_HEIGHT;

    const uint32_t num_local_q_chunks = tt::div_up(q_local_padded_N, q_chunk_size);
    const uint32_t num_local_k_chunks = tt::div_up(kv_local_padded_N, k_chunk_size);

    // dynamic_local_n: the row-derived compile-time values are the gathered capacity's (bounds the kernels size by);
    // the kernels take the call's per-device tiles and Q blocks per core from common runtime args, and CBs, the plan
    // page and the pass width are sized for the largest call.
    const bool dynamic_local_n = args.dynamic_local_n;
    const uint32_t capacity_local_Nt = gathered_padded_Nt / ring_size;
    const uint32_t ct_q_local_padded_Nt = dynamic_local_n ? capacity_local_Nt : q_local_padded_Nt;
    const uint32_t ct_kv_local_padded_Nt = dynamic_local_n ? capacity_local_Nt : kv_local_padded_Nt;
    const uint32_t ct_num_local_q_chunks =
        dynamic_local_n ? tt::div_up(capacity_local_Nt, Sq_chunk_t) : num_local_q_chunks;
    const uint32_t largest_call_Nt = largest_dynamic_call_tiles(args, tensor_args);
    // k_chunk_size unset with logical_n_tensor: the kernels derive each call's chunk from its rows, at most Sk_chunk_t
    // (the capacity's, which sizes the CBs). The piece count bound is then the capacity's at the smallest chunk.
    const bool derived_k_chunk = dynamic_local_n && args.derived_k_chunk();
    const uint32_t ct_num_local_k_chunks =
        derived_k_chunk
            ? std::min(
                  tt::div_up(largest_call_Nt, sparse_ring_k_chunk::kChunkFloor / tt::constants::TILE_HEIGHT),
                  sparse_ring_k_chunk::kMaxPieces)
            : (dynamic_local_n ? tt::div_up(largest_call_Nt, Sk_chunk_t) : num_local_k_chunks);
    // Global chunk width the kernels divide by the ring size (one Q slab per device).
    const uint32_t ct_q_chunk_group_tile_count = ct_q_local_padded_Nt * ring_size;
    const uint32_t ct_mask_nb = dynamic_local_n ? mask_nb_pad : mask_nb;

    log_debug(tt::LogOp, "B: {}, NH: {}, NHK: {}, NHV: {}, DH: {}, vDH: {}", B, NH, NHK, NHV, DH, vDH);
    log_debug(tt::LogOp, "q_local_padded_N: {}, kv_local_padded_N: {}", q_local_padded_N, kv_local_padded_N);
    log_debug(
        tt::LogOp,
        "Sq_chunk_t: {}, Sk_chunk_t: {}, num_local_q_chunks: {}, num_local_k_chunks: {}",
        Sq_chunk_t,
        Sk_chunk_t,
        num_local_q_chunks,
        num_local_k_chunks);

    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(mesh_device->arch(), args.compute_kernel_config);

    const CoreCoord grid_size = args.program_config.compute_with_storage_grid_size;
    const bool exp_approx_mode = args.program_config.exp_approx_mode.value_or(true);

    auto core_grid = CoreRange({0, 0}, {grid_size.x - 1, grid_size.y - 1});
    CoreRangeSet core_grid_set(core_grid);
    uint32_t num_cores = grid_size.x * grid_size.y;

    // Init fused op signaler — descriptor-pattern equivalent of RingSDPAFusedOpSignaler::init_fused_op. The signaler
    // stores the receiver-cores noc list and two signal semaphore IDs (one for forward, one for backward).
    // Semaphore IDs match insertion order into desc.semaphores.
    {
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
        sdpa_fused_op_signaler->fused_op_receiver_signal_semaphores.clear();
        sdpa_fused_op_signaler->fused_op_receiver_signal_semaphores.push_back(fused_sem0_id);
        sdpa_fused_op_signaler->fused_op_receiver_signal_semaphores.push_back(fused_sem1_id);
        sdpa_fused_op_signaler->num_fused_op_cores_to_signal =
            sdpa_fused_op_signaler->fused_op_receiver_cores_noc.size();
        sdpa_fused_op_signaler->initialized_fused_op = true;
    }

    // Single host-derived split-forwarding decision, shared with the all-gather (passed to the helper below), so
    // producer and consumer cannot disagree.
    sdpa_fused_op_signaler->split_forwarding_enabled =
        (args.all_gather_operation_attributes.topology == ttnn::ccl::Topology::Ring) &&
        (args.all_gather_operation_attributes.ring_size % 2 == 0) &&
        (args.all_gather_operation_attributes.ring_size > 2);

    log_debug(tt::LogOp, "num_cores: {}, grid_size: {}", num_cores, grid_size);

    TT_FATAL(
        num_cores <= mesh_device->compute_with_storage_grid_size().x * mesh_device->compute_with_storage_grid_size().y,
        "Provided grid must not contain more cores than the device. Got {} cores, expected at most {} cores.",
        num_cores,
        mesh_device->compute_with_storage_grid_size().x * mesh_device->compute_with_storage_grid_size().y);

    // The (batch, head, Q block) units are divided evenly across the cores, in flat order.
    const uint32_t all_heads_num_q_chunks = B * NH * num_local_q_chunks;
    const uint32_t max_q_per_core = tt::div_up(all_heads_num_q_chunks, num_cores);
    // The static split's Q-block permutation within each head (see q_perm_stride_for).
    const uint32_t q_perm_stride = q_perm_stride_for(num_local_q_chunks);
    const uint32_t sizing_all_heads_num_q_chunks =
        B * NH * (dynamic_local_n ? tt::div_up(largest_call_Nt, Sq_chunk_t) : num_local_q_chunks);
    const uint32_t sizing_max_q_per_core = tt::div_up(sizing_all_heads_num_q_chunks, num_cores);

    log_debug(tt::LogOp, "max_q_per_core: {}", max_q_per_core);

    const bool balance = balancing.on;
    const bool call_balanced = dynamic_local_n ? balances_call(balancing, NH, num_local_q_chunks) : balance;
    log_debug(
        tt::LogOp,
        "SparseRingSDPA load balancing: within the device {}, across devices {}, balance core {}",
        balancing.on,
        balancing.remote,
        balancing.core);
    constexpr uint32_t kBalanceScratchCb = 0;
    if (balance) {
        desc.cbs.push_back(CBDescriptor{
            .total_size = balancing.scratch_bytes,
            .core_ranges = CoreRangeSet(CoreRange(balancing.core)),
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(kBalanceScratchCb),
                .data_format = tt::DataFormat::RawUInt32,
                .page_size = balancing.scratch_bytes,
            }}},
        });
    }

    // The plan page's header carries the shard's kept-block bits (one word per 32 blocks) plus the union piece bits
    // (kPieceWords) and the pooled flag. A multiple of 16 words keeps the mask-row scratch after it 64 B aligned.
    const uint32_t plan_rec_words = tt::div_up(ct_mask_nb, 32u) + sparse_ring_k_chunk::kPieceWords + 1;
    const uint32_t plan_header_words = tt::round_up(plan_rec_words, 16u);
    // Group delivery: one producer per head group multicasts each piece. The K/V CBs hold 3 pieces with it (the
    // producer sends the next piece while members compute), 2 without.
    const bool group_mcast = use_head_chain;
    const uint32_t k_piece_tiles = Sk_chunk_t * DHt;
    const uint32_t v_piece_tiles = Sk_chunk_t * vDHt;
    // Pair steps (one step over two consecutive pieces of a head, halving the per-step fixed cost) apply to small
    // pieces (<= 256 keys). They need a 4-deep K/V CB, so a pair and the next piece's delivery fit together, and twice
    // the score scratch; the pass split below turns them on only when that costs no extra pass.
    const bool pair_steps_eligible = Sk_chunk_t <= 8;
    bool pair_steps = false;                       // decided with the pass split
    uint32_t kv_cb_pages = group_mcast ? 3u : 2u;  // decided with the pass split
    uint32_t qk_tiles = Sq_chunk_t * Sk_chunk_t;
    uint32_t out_im_tiles = Sq_chunk_t * vDHt;
    uint32_t out0_t = Sq_chunk_t * vDHt;
    uint32_t scale_tiles = 1;
    uint32_t statistics_tiles = Sq_chunk_t;  // Single column of values in each iteration

    log_debug(
        tt::LogOp,
        "k_piece_tiles: {}, v_piece_tiles: {}, qk_tiles: {}, out0_t: {}, statistics_tiles: {}",
        k_piece_tiles,
        v_piece_tiles,
        qk_tiles,
        out0_t,
        statistics_tiles);

    // Host code is responsible for determining matmul configuration
    const uint32_t dst_size = ttnn::get_dest_reg_count(args.compute_kernel_config);
    const uint32_t qk_in0_block_w = DHt;
    auto [qk_out_subblock_h, qk_out_subblock_w] =
        detail::determine_largest_subblock_size(Sq_chunk_t, Sk_chunk_t, dst_size);

    TT_FATAL(
        Sq_chunk_t % qk_out_subblock_h == 0,
        "Sq_chunk_t ({}) must be divisible by qk_out_subblock_h ({})",
        Sq_chunk_t,
        qk_out_subblock_h);
    const uint32_t qk_in0_num_subblocks = Sq_chunk_t / qk_out_subblock_h;
    const uint32_t qk_in1_num_subblocks = Sk_chunk_t / qk_out_subblock_w;

    // now for out0
    const uint32_t out_in0_block_w = Sk_chunk_t;

    // Validated: fp32_dest_acc_en is off, so compute takes the streaming path.
    const bool use_streaming_compute = !fp32_dest_acc_en;
    TT_ASSERT(use_streaming_compute);

    auto [out_out_subblock_h, out_out_subblock_w] = detail::determine_largest_subblock_size(
        Sq_chunk_t,
        vDHt,
        dst_size,
        /*max_subblock_h=*/2,
        /*max_subblock_w=*/UINT32_MAX);
    // Streaming compute may widen the QKT@V row group beyond the host matmul subblock height for odd Q chunks. The
    // writer must drain cb_out with the same row-group cadence that compute pushes.
    const uint32_t writer_out_row_group_h =
        ttnn::transformer::sdpa::streaming_qktv_h(out_out_subblock_h, out_out_subblock_w, dst_size, Sq_chunk_t);

    const uint32_t out_in0_num_subblocks = Sq_chunk_t / out_out_subblock_h;
    const uint32_t out_in1_num_subblocks = vDHt / out_out_subblock_w;

    // Shrink cb_out to a 2-slot ping-pong (see sdpa_subblock_utils.hpp) when the save-to-staging branch cannot fire
    // (ring_size == 1 or one Q block per core) and the full output fits in 2 row groups.
    const bool streaming_shrink_fits = Sq_chunk_t <= 2 * writer_out_row_group_h;
    // With load balancing a core may hold more units than the static split gives it.
    const bool streaming_shrink_safe =
        (ring_size == 1 || max_q_per_core == 1) && streaming_shrink_fits && !balance && !dynamic_local_n;
    if (streaming_shrink_safe) {
        out0_t = detail::streaming_cb_out_tiles(out_out_subblock_h, out_out_subblock_w, dst_size, Sq_chunk_t, vDHt);
        TT_FATAL(
            Sq_chunk_t % out_out_subblock_h == 0,
            "Streaming cb_out drain requires Sq_chunk_t ({}) divisible by out_out_subblock_h ({})",
            Sq_chunk_t,
            out_out_subblock_h);
    }
    log_debug(tt::LogOp, "streaming_shrink_safe={} out0_t={}", streaming_shrink_safe, out0_t);
    log_debug(
        tt::LogOp,
        "qk subblock {}x{} ({}x{} subblocks), out subblock {}x{} ({}x{} subblocks)",
        qk_out_subblock_h,
        qk_out_subblock_w,
        qk_in0_num_subblocks,
        qk_in1_num_subblocks,
        out_out_subblock_h,
        out_out_subblock_w,
        out_in0_num_subblocks,
        out_in1_num_subblocks);

    // Determine granularity for statistics computation
    // Each granularity must evenly divide its tile count to avoid dropping tiles
    const uint32_t stats_granularity = detail::find_valid_granularity(Sq_chunk_t, dst_size);
    const uint32_t sub_exp_granularity = detail::find_valid_granularity(Sk_chunk_t, dst_size);
    // DHT_GRANULARITY is used in the kernel with both DHt and vDHt as the cols parameter,
    // so the granularity must evenly divide both to avoid dropping tiles.
    uint32_t dht_granularity = std::min({DHt, vDHt, dst_size});
    while (dht_granularity > 1 && (DHt % dht_granularity != 0 || vDHt % dht_granularity != 0)) {
        dht_granularity--;
    }
    const uint32_t reduce_granularity = detail::find_valid_granularity(Sq_chunk_t, dst_size / 2);

    log_debug(
        tt::LogOp,
        "granularity: stats {}, sub_exp {}, dht {}, reduce {}",
        stats_granularity,
        sub_exp_granularity,
        dht_granularity,
        reduce_granularity);

    // Reduce ops need to multiply by a scalar. We always want to multiply by 1.0f
    class bfloat16 bfloat_identity_scalar(1.0f);
    uint32_t packed_identity_scalar = pack_two_bfloat16_into_uint32({bfloat_identity_scalar, bfloat_identity_scalar});

    const uint32_t scale_packed = std::bit_cast<uint32_t>(scale_value);

    log_debug(tt::LogOp, "scale: {}", scale_value);

    const uint32_t active_ring_iter_mask = ring_work_masks.active_ring_iter_mask;
    const uint32_t single_valid_kv_chunk_mask = ring_work_masks.single_valid_kv_chunk_mask;
    const auto& ag_attributes = args.all_gather_operation_attributes;
    const RingAttentionRankMapping rank_mapping{
        .full_mesh = ag_attributes.full_mesh,
        .orientation = ag_attributes.snake_orientation,
        .mesh_rows = ag_attributes.mesh_rows,
        .mesh_cols = ag_attributes.mesh_cols};

    // Cores actually issuing Q reads. When the flat Q block distribution is smaller than the grid the trailing cores
    // get zero work.
    const uint32_t num_active_cores = std::min(num_cores, sizing_all_heads_num_q_chunks);

    // Positional reader args. Slots for features this op does not use are constants (see the function comment).
    std::vector<uint32_t> reader_compile_time_args = {
        B,
        NH,
        NHK,
        DHt,
        vDHt,
        Sq_chunk_t,
        Sk_chunk_t,
        ct_q_local_padded_Nt,
        ct_kv_local_padded_Nt,
        0,  // Lt (no joint tokens)
        0,  // L
        ct_num_local_q_chunks,
        0,  // num_joint_q_chunks
        ct_num_local_k_chunks,
        0,  // num_joint_k_chunks
        ct_num_local_q_chunks,
        ring_size,
        qk_out_subblock_h,
        0,  // is_causal
        0,  // is_balanced
        0,  // zigzag balancing
        0,  // chunked prefill
        num_active_cores,
        ct_q_chunk_group_tile_count,
        0,  // indexed KV cache
        0,  // KV-pad rotation
        NHV,
        0,  // v_shares_k_buffer
        0,  // attention sink
        0,  // sliding_window_size
        gathered_padded_Nt,
        0,  // slot from metadata
        0,  // KV pad from metadata
        0,  // Lt_local
        0,  // joint is sharded
        0,  // logical_lt
        // Transport-to-tensor rank mapping.
        static_cast<uint32_t>(rank_mapping.full_mesh),
        static_cast<uint32_t>(rank_mapping.orientation),
        rank_mapping.mesh_rows,
        rank_mapping.mesh_cols,
        0,  // circular KV slab count
        0,  // logical_n tensor
        0,  // logical_l tensor
    };

    // Accessors: Q, K, V, gathered K, gathered V, attention sink (null), then block mask, pooled K, pooled V (null
    // without the pooled route, so the accessor offsets do not move).
    tt::tt_metal::Buffer* const attention_sink_buf = nullptr;
    tt::tt_metal::Buffer* const pooled_k_buf = pooled_route ? tensor_args.pooled_k->buffer() : nullptr;
    tt::tt_metal::Buffer* const pooled_v_buf = pooled_route ? tensor_args.pooled_v->buffer() : nullptr;
    tt::tt_metal::Buffer* const block_counts_buf =
        tensor_args.block_counts.has_value() ? tensor_args.block_counts->buffer() : nullptr;
    TensorAccessorArgs(input_tensor_q.mesh_tensor()).append_to(reader_compile_time_args);
    TensorAccessorArgs(input_tensor_k.mesh_tensor()).append_to(reader_compile_time_args);
    TensorAccessorArgs(input_tensor_v.mesh_tensor()).append_to(reader_compile_time_args);
    TensorAccessorArgs(gathered_input_tensor_k.mesh_tensor()).append_to(reader_compile_time_args);
    TensorAccessorArgs(gathered_input_tensor_v.mesh_tensor()).append_to(reader_compile_time_args);
    TensorAccessorArgs(attention_sink_buf).append_to(reader_compile_time_args);
    TensorAccessorArgs(tensor_args.block_mask.mesh_tensor()).append_to(reader_compile_time_args);
    TensorAccessorArgs(pooled_k_buf).append_to(reader_compile_time_args);
    TensorAccessorArgs(pooled_v_buf).append_to(reader_compile_time_args);
    TensorAccessorArgs(block_counts_buf).append_to(reader_compile_time_args);
    tt::tt_metal::Buffer* const balance_table_buf = balance ? balance_res->table->buffer() : nullptr;
    TensorAccessorArgs(balance_table_buf).append_to(reader_compile_time_args);
    tt::tt_metal::Buffer* const logical_n_buf = has_logical_n_tensor ? tensor_args.logical_n_tensor->buffer() : nullptr;
    if (has_logical_n_tensor) {
        TensorAccessorArgs(logical_n_buf).append_to(reader_compile_time_args);
    }

    /**
     * Create semaphores used for L1-L1 store-and-forward of KV between cores.
     * ChainSemaphores groups the three semaphore IDs for a single chain (sender,
     * receiver, valid) and pushes them as SemaphoreDescriptor entries on the
     * descriptor. The IDs are sequential indices into desc.semaphores.
     */
    struct ChainSemaphores {
        uint32_t sender_id;
        uint32_t receiver_id;
        uint32_t valid_id;

        static ChainSemaphores create(ProgramDescriptor& desc, const CoreRangeSet& cores) {
            ChainSemaphores out;
            out.sender_id = static_cast<uint32_t>(desc.semaphores.size());
            desc.semaphores.push_back(SemaphoreDescriptor{
                .id = out.sender_id,
                .core_type = tt::CoreType::WORKER,
                .core_ranges = cores,
                .initial_value = INVALID,
            });
            out.receiver_id = static_cast<uint32_t>(desc.semaphores.size());
            desc.semaphores.push_back(SemaphoreDescriptor{
                .id = out.receiver_id,
                .core_type = tt::CoreType::WORKER,
                .core_ranges = cores,
                .initial_value = INVALID,
            });
            out.valid_id = static_cast<uint32_t>(desc.semaphores.size());
            desc.semaphores.push_back(SemaphoreDescriptor{
                .id = out.valid_id,
                .core_type = tt::CoreType::WORKER,
                .core_ranges = cores,
                .initial_value = VALID,
            });
            return out;
        }

        void append_to_compile_args(std::vector<uint32_t>& args) const {
            const size_t start_size = args.size();
            args.push_back(sender_id);
            args.push_back(receiver_id);
            args.push_back(valid_id);
            TT_FATAL(
                args.size() == start_size + kRingJointChainSemaphoreCompileArgCount,
                "ChainSemaphores expected to append {} compile-time args, appended {}",
                kRingJointChainSemaphoreCompileArgCount,
                args.size() - start_size);
        }
    };

    std::optional<ChainSemaphores> head_sems;
    std::optional<ChainSemaphores> batch_sems;
    if (use_head_chain) {
        head_sems = ChainSemaphores::create(desc, core_grid_set);  // head chain (MHA or separate-V V)
    }
    if (k_uses_batch_chain) {
        batch_sems = ChainSemaphores::create(desc, core_grid_set);  // shared-K chain
    }
    // SDPA cores: unit table ready, imports arrived. Balance core: cores that wrote costs, swapped-in outputs written.
    struct BalanceSemaphores {
        uint32_t table = 0, import = 0, costs = 0, outputs = 0;
    } balance_sems;
    if (balance) {
        const auto add_semaphore = [&](const CoreRangeSet& cores) {
            const uint32_t id = static_cast<uint32_t>(desc.semaphores.size());
            desc.semaphores.push_back(SemaphoreDescriptor{
                .id = id, .core_type = tt::CoreType::WORKER, .core_ranges = cores, .initial_value = 0});
            return id;
        };
        const CoreRangeSet balance_core_set(CoreRange(balancing.core));
        balance_sems.table = add_semaphore(core_grid_set);
        balance_sems.import = add_semaphore(core_grid_set);
        balance_sems.costs = add_semaphore(balance_core_set);
        balance_sems.outputs = add_semaphore(balance_core_set);
        constexpr size_t kGatherSemaphores = 4;  // 3 sync + writers' flag
        constexpr size_t kMaxSemaphores = 16;    // per core
        TT_FATAL(
            desc.semaphores.size() + kGatherSemaphores <= kMaxSemaphores,
            "SparseRingSDPA load balancing: {} semaphores leave no room for the gather's",
            desc.semaphores.size());
    }
    const CoreCoord balance_core_noc =
        balance ? mesh_device->worker_core_from_logical_core(balancing.core) : CoreCoord{0, 0};

    // Append semaphore ids to reader compile-time args (must match reader kernel expectations)
    const auto sem_args_offset = reader_compile_time_args.size();
    if (use_head_chain) {
        head_sems->append_to_compile_args(reader_compile_time_args);
        reader_compile_time_args.push_back(0);  // head_mcast_enabled: never (group delivery replaces it)
    }
    if (k_uses_batch_chain) {
        batch_sems->append_to_compile_args(reader_compile_time_args);
        reader_compile_time_args.push_back(0);  // shared-K mcast placeholder (patched after chain construction)
    }

    std::vector<uint32_t> writer_compile_time_args = {
        B,
        NH,
        DHt,
        vDHt,
        Sq_chunk_t,
        Sk_chunk_t,
        ct_q_local_padded_Nt,
        ct_kv_local_padded_Nt,
        compile_time_logical_n,
        0,  // Lt_local
        0,  // L
        ct_num_local_q_chunks,
        0,  // num_joint_q_chunks
        ct_num_local_k_chunks,
        0,  // num_joint_k_chunks
        ct_num_local_q_chunks,
        packed_identity_scalar,
        scale_packed,
        ring_size,
        compile_time_global_n_partial_col,
        0,  // joint_l_partial_col
        static_cast<std::uint32_t>(use_streaming_compute),
        0,  // is_causal
        0,  // is_balanced
        0,  // zigzag balancing
        static_cast<std::uint32_t>(writer_out_row_group_h),
        0,  // chunked prefill
        ct_q_chunk_group_tile_count,
        0,  // sliding_window_size
        0,  // KV pad from metadata
        0,  // joint is sharded
        0,  // logical_lt
        // Transport-to-tensor rank mapping.
        static_cast<uint32_t>(rank_mapping.full_mesh),
        static_cast<uint32_t>(rank_mapping.orientation),
        rank_mapping.mesh_rows,
        rank_mapping.mesh_cols,
        0,  // logical_n tensor
        0,  // logical_l tensor
    };

    TensorAccessorArgs(output_tensor.mesh_tensor()).append_to(writer_compile_time_args);
    if (has_logical_n_tensor) {
        TensorAccessorArgs(logical_n_buf).append_to(writer_compile_time_args);
    }

    std::vector<uint32_t> compute_compile_time_args = {
        NH,
        DHt,
        vDHt,
        Sq_chunk_t,
        Sk_chunk_t,
        ct_q_local_padded_Nt,
        ct_kv_local_padded_Nt,
        compile_time_logical_n,
        compile_time_logical_nt,
        0,  // Lt
        0,  // L
        ct_num_local_q_chunks,
        ct_num_local_k_chunks,
        0,  // num_joint_k_chunks
        ct_num_local_q_chunks,
        ring_size,
        qk_in0_block_w,
        qk_out_subblock_w,
        qk_out_subblock_h,
        qk_in0_num_subblocks,
        qk_in1_num_subblocks,
        out_in0_block_w,
        out_out_subblock_w,
        out_out_subblock_h,
        out_in0_num_subblocks,
        out_in1_num_subblocks,
        scale_packed,
        static_cast<std::uint32_t>(use_streaming_compute),
        compile_time_global_n_partial_col,
        0,  // joint_l_partial_col
        0,  // is_causal
        0,  // is_balanced
        0,  // zigzag balancing
        0,  // chunked prefill
        ct_q_chunk_group_tile_count,
        0,  // KV-pad rotation
        0,  // v_shares_k_buffer
        0,  // attention sink
        0,  // sliding_window_size
        0,  // KV pad from metadata
        0,  // joint is sharded
        0,  // logical_lt
        // Transport-to-tensor rank mapping.
        static_cast<uint32_t>(rank_mapping.full_mesh),
        static_cast<uint32_t>(rank_mapping.orientation),
        rank_mapping.mesh_rows,
        rank_mapping.mesh_cols,
        0,  // circular KV slab count
        0,  // logical_n tensor
        0,  // logical_l tensor
    };

    std::map<std::string, std::string> defines;
    defines["GROUPED_KV_SOURCE_COUNT"] = "1";
    defines["STATS_GRANULARITY"] = std::to_string(stats_granularity);
    defines["SUB_EXP_GRANULARITY"] = std::to_string(sub_exp_granularity);
    defines["DHT_GRANULARITY"] = std::to_string(dht_granularity);
    defines["REDUCE_GRANULARITY"] = std::to_string(reduce_granularity);
    defines["EXP_APPROX_MODE"] = std::to_string(exp_approx_mode);
    if (args.program_config.matmul_math_fidelity.has_value()) {
        defines["SDPA_MATMUL_FIDELITY"] =
            std::to_string(static_cast<uint32_t>(*args.program_config.matmul_math_fidelity));
    }
    // MATH_FIDELITY is not defined on the unpack TRISC, and all three must agree on how P.V is set up.
    if (math_fidelity == MathFidelity::LoFi) {
        defines["SDPA_COMPUTE_LOFI"] = "1";
    }

    // NOTE: KernelDescriptors are built after chain construction.

    // Create circular buffers

    tt::DataFormat q_df = tt::tt_metal::datatype_to_dataformat_converter(input_tensor_q.dtype());
    tt::DataFormat k_df = tt::tt_metal::datatype_to_dataformat_converter(gathered_input_tensor_k.dtype());
    tt::DataFormat v_df = tt::tt_metal::datatype_to_dataformat_converter(gathered_input_tensor_v.dtype());

    // The pooled-column bias tiles are Float16_b: the step adds them into the scores by L1 accumulation.
    tt::DataFormat mask_df = tt::DataFormat::Float16_b;
    tt::DataFormat out_df = tt::tt_metal::datatype_to_dataformat_converter(output_tensor.dtype());
    tt::DataFormat scalar_df = tt::DataFormat::Float16_b;
    // Intermediates stay in bf16 to save L1 (fp32 dest accumulation is off).
    tt::DataFormat im_df = tt::DataFormat::Float16_b;
    tt::DataFormat stats_df = im_df;
    tt::DataFormat qk_im_df = tt::DataFormat::Float16_b;
    // The output and sum slots are Float32: the packer accumulates every step onto them, so small late increments
    // are not rounded away.
    tt::DataFormat state_df = tt::DataFormat::Float32;

    uint32_t q_tile_size = tt::tile_size(q_df);
    uint32_t k_tile_size = tt::tile_size(k_df);
    uint32_t v_tile_size = tt::tile_size(v_df);
    uint32_t mask_tile_size = tt::tile_size(mask_df);
    uint32_t out_tile_size = tt::tile_size(out_df);
    uint32_t scalar_tile_size = tt::tile_size(scalar_df);
    uint32_t im_tile_size = tt::tile_size(im_df);
    uint32_t stats_tile_size = tt::tile_size(stats_df);
    uint32_t qk_im_tile_size = tt::tile_size(qk_im_df);
    uint32_t state_tile_size = tt::tile_size(state_df);

    log_debug(tt::LogOp, "data formats: q {}, k {}, v {}, out {}, scalar {}", q_df, k_df, v_df, out_df, scalar_df);

    uint32_t next_cb_index = 0;
    const auto allocate_cb = [&](uint32_t page_size_bytes, uint32_t num_pages, tt::DataFormat data_format) -> uint32_t {
        const uint32_t cb_index = next_cb_index++;
        desc.cbs.push_back(CBDescriptor{
            .total_size = page_size_bytes * num_pages,
            .core_ranges = core_grid_set,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(cb_index),
                .data_format = data_format,
                .page_size = page_size_bytes,
            }}},
        });
        return cb_index;
    };

    // Slot-dependent CBs ("slots" = Q blocks per core per pass) are laid out by lay_out_cbs, which the pass split runs
    // with a byte counter per candidate and then with the real allocator, so the fit check and allocation agree.
    // A step's scores (cb_qk_im) hold up to kResidentGroup Q blocks of Sq_chunk_t x Sk_chunk_t tiles, twice that with
    // pair steps; the compute kernel derives the same capacity.
    constexpr uint32_t kResidentGroup = 4;
    const bool has_block_counts = tensor_args.block_counts.has_value();
    const uint32_t block_counts_bytes = tt::round_up(mask_n_blocks_pad, 32u);
    // The counts page: block counts, then logical_n, logical_nt and active_ring_iter_mask (logical_n_tensor).
    const bool has_counts_page = has_block_counts || has_logical_n_tensor;
    const uint32_t length_words_offset = has_block_counts ? block_counts_bytes : 0u;
    const uint32_t counts_page_bytes = length_words_offset + (has_logical_n_tensor ? 32u : 0u);
    if (has_logical_n_tensor) {
        defines["SPARSE_LOGICAL_N_TENSOR"] = std::to_string(length_words_offset);
    }
    const uint32_t key_bias_tiles =
        (has_block_counts || has_logical_n_tensor || args.logical_n % tt::constants::TILE_WIDTH != 0)
            ? 2 * (Sk_chunk_t / block_tiles)
            : 0u;
    struct CbLayout {
        uint32_t q_in, k_in, v_in, identity_scale_in, col_identity, qk_im, max_A, exp_max_diff, out, stats_in, prev_out,
            recip_scratch, sum_in, sparse_plan, pooled_bias, block_counts, key_bias, sum_identity, balance;
    };
    // Two pooled bias rows in flight when L1 allows.
    uint32_t pooled_bias_rows = 1;
    const auto lay_out_cbs = [&](uint32_t slots, uint32_t kv_pages, bool pairs, const auto& alloc) -> CbLayout {
        const auto tile_cb = [&](uint32_t num_tiles, uint32_t tile_size, tt::DataFormat data_format) {
            return alloc(tile_size, num_tiles, data_format);
        };
        CbLayout l{};
        l.q_in = tile_cb(Sq_chunk_t * DHt * slots, q_tile_size, q_df);
        l.k_in = tile_cb(k_piece_tiles * kv_pages, k_tile_size, k_df);
        l.v_in = tile_cb(v_piece_tiles * kv_pages, v_tile_size, v_df);
        l.identity_scale_in = tile_cb(scale_tiles, scalar_tile_size, scalar_df);
        l.col_identity = tile_cb(scale_tiles, scalar_tile_size, scalar_df);
        // The compute step's row-sum operand (an identity tile, from the writer): the sum slots keep one partial sum
        // per column, which normalization collapses with col_identity.
        l.sum_identity = tile_cb(1, scalar_tile_size, scalar_df);
        const uint32_t qk_im_cb_tiles =
            std::max(qk_tiles, std::min(slots, kResidentGroup) * Sq_chunk_t * Sk_chunk_t * (pairs ? 2u : 1u));
        const uint32_t res_stats_tiles = statistics_tiles * slots;
        l.qk_im = tile_cb(qk_im_cb_tiles, qk_im_tile_size, qk_im_df);
        // Staging CBs (max, out, sum): one accumulator set per slot, updated in place and never pushed or popped
        // until the pass's final normalization, so read and write indices name the same tile.
        l.max_A = tile_cb(res_stats_tiles, stats_tile_size, stats_df);
        l.exp_max_diff = tile_cb(res_stats_tiles, stats_tile_size, stats_df);
        l.out = tile_cb(out0_t, out_tile_size, out_df);
        l.stats_in = tile_cb(statistics_tiles * slots, im_tile_size, im_df);
        l.prev_out = tile_cb(out_im_tiles * slots, state_tile_size, state_df);
        l.recip_scratch = tile_cb(1, im_tile_size, im_df);  // 1-tile recip scratch for res_normalize_slot
        l.sum_in = tile_cb(statistics_tiles * slots, state_tile_size, state_df);
        // Plan pages: a header [kept-block words][union piece words][do_pooled], then the Q block's mask row.
        // Two pages: compute reads one iteration's records while the reader fills the next.
        l.sparse_plan = alloc(plan_header_words * sizeof(uint32_t) + plan_scratch_bytes, 2, tt::DataFormat::UInt32);
        // Pooled chunks of bias tiles in flight; only with the pooled route.
        l.pooled_bias = pooled_route ? tile_cb(pooled_bias_rows * Sk_chunk_t, mask_tile_size, mask_df)
                                     : std::numeric_limits<uint32_t>::max();  // inactive
        // One byte per global block, filled once by the reader, then the length words.
        l.block_counts = has_counts_page ? alloc(counts_page_bytes, 1, tt::DataFormat::UInt32)
                                         : std::numeric_limits<uint32_t>::max();  // inactive
        // Key bias: one column-bias tile per block whose real tokens end inside a tile, two pieces' worth. Needed
        // only with block_counts, logical_n_tensor or a logical_n off a tile boundary.
        l.key_bias = key_bias_tiles > 0 ? tile_cb(key_bias_tiles, mask_tile_size, mask_df)
                                        : std::numeric_limits<uint32_t>::max();  // inactive
        l.balance = balance ? alloc(sparse_balance::kTableWords * sizeof(uint32_t), 1, tt::DataFormat::UInt32)
                            : std::numeric_limits<uint32_t>::max();  // inactive
        return l;
    };
    const uint64_t cb_alignment = mesh_device->allocator()->get_alignment(tt::tt_metal::BufferType::DRAM);
    const auto cb_bytes_for_slots = [&](uint32_t slots, uint32_t kv_pages, bool pairs) -> uint64_t {
        uint64_t bytes = 0;
        uint32_t index = 0;
        lay_out_cbs(
            slots, kv_pages, pairs, [&](uint32_t page_size_bytes, uint32_t num_pages, tt::DataFormat) -> uint32_t {
                bytes += tt::align(static_cast<uint64_t>(page_size_bytes) * num_pages, cb_alignment);
                return index++;
            });
        return bytes;
    };

    // Pass split. S = slots per pass: the largest count (at most kResidentMaxSlots, the core's block count and
    // q_blocks_per_pass) whose CBs end kL1Headroom below the lowest live L1 buffer. P passes split every core's blocks
    // evenly, so each working core needs at least P blocks (no empty pass; group members stay in lockstep).
    // The live L1 top is not in the program hash: a cached program keeps the S of the call that built it and is
    // relaunched under whatever L1 buffers were allocated since. The headroom leaves room for those; without it the
    // 4x8 omni pipeline's CBs at rung 147712 ended 832 B above a later launch's lowest buffer.
    constexpr uint32_t kL1Headroom = 4096;
    // Wormhole: the compute kernel keeps its member / run tables and per-step state in an L1 scratch CB, 2 KB per
    // TRISC, because a WH TRISC's 2 KB local memory cannot hold the kernel's ~1 KB stack chain next to the firmware's
    // 1 KB CB table (SPARSE_RING_L1_TABLES in sparse_ring_streaming.hpp). Blackhole keeps them on the stack.
    const bool stack_scratch = mesh_device->arch() == tt::ARCH::WORMHOLE_B0;
    constexpr uint32_t kStackScratchBytes = 4 * 2048;  // 2 KB per TRISC + 2 KB for the reader's tables
    const uint64_t reserved_l1 = kL1Headroom + (stack_scratch ? kStackScratchBytes : 0u);
    const uint64_t available_l1 = ttnn::operations::core::available_program_l1_capacity(mesh_device);
    const uint64_t usable_l1 = available_l1 > reserved_l1 ? available_l1 - reserved_l1 : 0;
    uint32_t max_slots = std::min(kResidentMaxSlots, sizing_max_q_per_core);
    if (args.q_blocks_per_pass.has_value()) {
        max_slots = std::min(max_slots, *args.q_blocks_per_pass);
    }
    const auto fit_slots_for = [&](uint32_t kv_pages, bool pairs) -> uint32_t {
        uint32_t slots = max_slots;
        while (slots > 0 && cb_bytes_for_slots(slots, kv_pages, pairs) > usable_l1) {
            --slots;
        }
        return slots;
    };
    const auto passes_for = [&](uint32_t slots) {
        return slots > 0 ? tt::div_up(sizing_max_q_per_core, slots) : std::numeric_limits<uint32_t>::max();
    };
    // The K/V depth with the fewest passes (a pass re-streams every piece and repeats every step's fixed cost); at
    // equal passes the deeper one: pair steps (4 pages), then the default depth (3 with group delivery), then 2.
    struct KvLayout {
        uint32_t pages;
        bool pairs;
    };
    std::vector<KvLayout> kv_layouts;
    if (pair_steps_eligible) {
        kv_layouts.push_back({4, true});
    }
    kv_layouts.push_back({kv_cb_pages, false});
    if (kv_cb_pages > 2) {
        kv_layouts.push_back({2, false});
    }
    uint32_t fit_slots = 0;
    for (const auto& layout : kv_layouts) {
        const uint32_t slots = fit_slots_for(layout.pages, layout.pairs);
        if (slots > 0 && passes_for(slots) < passes_for(fit_slots)) {
            fit_slots = slots;
            kv_cb_pages = layout.pages;
            pair_steps = layout.pairs;
        }
    }
    TT_FATAL(
        fit_slots > 0,
        "SparseRingSDPA CBs need {} B with one Q block per core but only {} B of L1 are usable (k_chunk={}); reduce "
        "k_chunk_size.",
        cb_bytes_for_slots(1, 2, false),
        usable_l1,
        Sk_chunk_t * tt::constants::TILE_HEIGHT);
    // dynamic_local_n: the kernels split each call's blocks into the passes they need at fit_slots per pass. With at
    // least two slots that never exceeds the blocks of a working core, so no pass is empty. Two are needed only when
    // the largest call can give a core more than one block: at one block per core every call is one pass of one slot.
    TT_FATAL(
        !dynamic_local_n || fit_slots >= std::min(2u, sizing_max_q_per_core),
        "SparseRingSDPA dynamic_local_n: the CBs fit {} Q block per core per pass for the largest call; at least 2 are "
        "needed when a core can hold more than one (reduce k_chunk_size)",
        fit_slots);
    const uint32_t num_q_passes = dynamic_local_n ? tt::div_up(max_q_per_core, fit_slots) : passes_for(fit_slots);
    // Every working core holds base or base + 1 blocks (all hold one when there are fewer blocks than cores).
    const uint32_t min_q_per_working_core = std::max(1u, all_heads_num_q_chunks / num_cores);
    TT_FATAL(
        num_q_passes <= min_q_per_working_core,
        "SparseRingSDPA: {} passes of at most {} Q blocks would leave a core with {} blocks an empty pass; allow more "
        "Q blocks per pass (q_blocks_per_pass) or reduce k_chunk_size",
        num_q_passes,
        fit_slots,
        min_q_per_working_core);
    TT_FATAL(
        num_q_passes == 1 || !k_uses_batch_chain,
        "SparseRingSDPA: several Q passes need more than one local head (a single head shares K over every core), got "
        "NH {}",
        NH);
    const uint32_t pass_slots = dynamic_local_n ? fit_slots : tt::div_up(max_q_per_core, num_q_passes);
    if (pooled_route) {
        pooled_bias_rows = 2;
        if (cb_bytes_for_slots(pass_slots, kv_cb_pages, pair_steps) > usable_l1) {
            pooled_bias_rows = 1;
        }
    }
    uint32_t resident_slots = pass_slots;
    if (balance) {
        // Spare slots for units moved in: a quarter more (at least 2), if L1 allows, leaving kBalanceL1Reserve free
        // for L1 buffers allocated after the program is cached.
        constexpr uint64_t kBalanceL1Reserve = 32 * 1024;
        const uint64_t headroom_l1 = usable_l1 > kBalanceL1Reserve ? usable_l1 - kBalanceL1Reserve : 0;
        const uint32_t most = std::min(
            {kResidentMaxSlots,
             pass_slots + std::max(2u, tt::div_up(pass_slots, 4u)),
             args.q_blocks_per_pass.value_or(kResidentMaxSlots)});
        for (uint32_t n = most; n > resident_slots; --n) {
            if (cb_bytes_for_slots(n, kv_cb_pages, pair_steps) <= headroom_l1) {
                resident_slots = n;
                break;
            }
        }
    }
    const uint32_t balance_cap = std::min(sparse_balance::kMaxCoreUnits, num_q_passes * resident_slots);
    TT_FATAL(
        !call_balanced || balance_cap >= max_q_per_core, "SparseRingSDPA: unit tables smaller than a core's units");
    // Reader and compute split a core's Q blocks into num_q_passes passes and ASSERT each pass fits in
    // resident_slots. With load balancing a core can hold balance_cap units; otherwise max_q_per_core.
    const uint32_t q_units_cap = call_balanced ? balance_cap : max_q_per_core;
    TT_FATAL(
        q_units_cap <= num_q_passes * resident_slots,
        "SparseRingSDPA: a core can be given {} Q blocks, which does not fit in {} passes of {} resident slots",
        q_units_cap,
        num_q_passes,
        resident_slots);
    log_debug(
        tt::LogOp,
        "SparseRingSDPA: {} Q blocks per core at most, {} pass(es) of at most {}, {} K/V pages, pair steps {} "
        "({} of {} B of L1 for CBs)",
        max_q_per_core,
        num_q_passes,
        resident_slots,
        kv_cb_pages,
        pair_steps ? "on" : "off",
        cb_bytes_for_slots(resident_slots, kv_cb_pages, pair_steps),
        usable_l1);

    const CbLayout cbs = lay_out_cbs(resident_slots, kv_cb_pages, pair_steps, allocate_cb);
    if (balance) {
        // The balance core writes each core's unit table at its own copy's address, so the table CB spans it too.
        // Allocated first, it sits below the SDPA CBs and the scratch, so neither pushes it past L1.
        CBDescriptor table_cb = desc.cbs.back();
        TT_FATAL(table_cb.format_descriptors[0].buffer_index == cbs.balance, "SparseRingSDPA: unit-table CB not last");
        desc.cbs.pop_back();
        table_cb.core_ranges = table_cb.core_ranges.merge(CoreRangeSet(CoreRange(balancing.core)));
        TT_FATAL(
            table_cb.total_size + balancing.scratch_bytes <= usable_l1,
            "SparseRingSDPA load balancing: the balance core's {} B of CBs exceed {} B of L1",
            table_cb.total_size + balancing.scratch_bytes,
            usable_l1);
        desc.cbs.insert(desc.cbs.begin(), std::move(table_cb));
    }
    const uint32_t cb_stack_scratch =
        stack_scratch ? allocate_cb(kStackScratchBytes, 1, tt::DataFormat::UInt8) : 0u;  // see stack_scratch above
    const uint32_t cb_q_in = cbs.q_in;
    const uint32_t cb_k_in = cbs.k_in;
    const uint32_t cb_v_in = cbs.v_in;
    const uint32_t cb_identity_scale_in = cbs.identity_scale_in;
    const uint32_t cb_col_identity = cbs.col_identity;
    const uint32_t cb_qk_im = cbs.qk_im;
    const uint32_t cb_max_A = cbs.max_A;
    const uint32_t cb_exp_max_diff = cbs.exp_max_diff;
    const uint32_t cb_out = cbs.out;
    const uint32_t cb_stats_in = cbs.stats_in;
    const uint32_t cb_prev_out = cbs.prev_out;
    const uint32_t cb_recip_scratch = cbs.recip_scratch;
    const uint32_t cb_sum_in = cbs.sum_in;
    const uint32_t cb_sparse_plan = cbs.sparse_plan;
    // Without the pooled route the bias CB is not allocated; the kernels still take an id (and its tile size), so
    // they get Q's, which they never touch through it.
    const uint32_t cb_pooled_bias = pooled_route ? cbs.pooled_bias : cbs.q_in;
    const uint32_t cb_block_counts = has_counts_page ? cbs.block_counts : cbs.q_in;
    const uint32_t cb_key_bias = key_bias_tiles > 0 ? cbs.key_bias : cbs.q_in;

    // The dense op's padding-mask and scale CBs: the resident step masks padding by narrowing its K width and applies
    // the scale inside its exp, so neither is allocated. Their slots in the shared CB argument block stay.
    constexpr uint32_t inactive_cb = std::numeric_limits<uint32_t>::max();
    const uint32_t cb_mask_in = inactive_cb;
    const uint32_t cb_scale_in = inactive_cb;
    // No attention sink: alias a valid CB so compile-time tile-size queries remain valid.
    const uint32_t cb_attention_sink = cb_q_in;
    // Slots of the dense op's CB argument block no kernel of this op reads: the second accumulator set, the
    // save / restore and signal CBs, and the metadata mailbox. Not allocated; the slots stay so the indices hold.
    const uint32_t cb_out_im_A = inactive_cb;
    const uint32_t cb_out_im_B = inactive_cb;
    const uint32_t cb_max_B = inactive_cb;
    const uint32_t cb_sum_A = inactive_cb;
    const uint32_t cb_sum_B = inactive_cb;
    const uint32_t cb_stats_out = inactive_cb;
    const uint32_t cb_sum_out = inactive_cb;
    const uint32_t cb_signal = inactive_cb;
    const uint32_t cb_kv_pad_derived = inactive_cb;
    // All Q blocks' plan records go in one page per ring iteration, after the header and the shard slice
    // (mask_nw_pad words), when they fit in the page; otherwise each block gets its own page (plan_rec_base = 0).
    const bool plan_fits_one_page =
        (plan_header_words + mask_nw_pad + resident_slots * plan_rec_words) * sizeof(uint32_t) <=
        plan_header_words * sizeof(uint32_t) + plan_scratch_bytes;
    const uint32_t plan_rec_base = plan_fits_one_page ? plan_header_words + mask_nw_pad : 0;
    // A page per block: compute copies the records onto its threads' stack (4 KB on Blackhole, shared with their
    // globals and a ~1 KB call chain).
    constexpr uint32_t kMaxPlanCopyBytes = 1024;
    TT_FATAL(
        plan_fits_one_page || resident_slots * plan_rec_words * sizeof(uint32_t) <= kMaxPlanCopyBytes,
        "SparseRingSDPA: {} Q blocks' plan records ({} B) fit neither one plan page nor the compute stack ({} B); "
        "reduce q_blocks_per_pass",
        resident_slots,
        resident_slots * plan_rec_words * sizeof(uint32_t),
        kMaxPlanCopyBytes);
    {
        uint64_t cb_bytes = 0;
        for (const auto& cb : desc.cbs) {
            cb_bytes += cb.core_ranges.intersects(core_grid_set) ? cb.total_size : 0;
        }
        log_debug(
            tt::LogOp,
            "SparseRingSDPA CBs: {} buffers, {} bytes ({} slots; k {} t, v {} t, qk {} t, out_im {} t, stats {} t; "
            "im tile {} B)",
            desc.cbs.size(),
            cb_bytes,
            resident_slots,
            k_piece_tiles * kv_cb_pages,
            v_piece_tiles * kv_cb_pages,
            qk_tiles,
            out_im_tiles,
            statistics_tiles,
            im_tile_size);
    }

    const std::vector<uint32_t> cb_compile_time_args = {
        cb_q_in,     cb_k_in,     cb_v_in,         cb_mask_in,       cb_scale_in,     cb_identity_scale_in,
        cb_stats_in, cb_prev_out, cb_col_identity, cb_recip_scratch, cb_sum_out,      cb_sum_in,
        cb_signal,   cb_out,      cb_stats_out,    cb_qk_im,         cb_out_im_A,     cb_out_im_B,
        cb_max_A,    cb_max_B,    cb_sum_A,        cb_sum_B,         cb_exp_max_diff, cb_kv_pad_derived};
    const std::vector<uint32_t> reader_cb_compile_time_args = {
        cb_q_in, cb_k_in, cb_v_in, cb_attention_sink, cb_kv_pad_derived};
    reader_compile_time_args.insert(
        reader_compile_time_args.end(), reader_cb_compile_time_args.begin(), reader_cb_compile_time_args.end());
    writer_compile_time_args.insert(
        writer_compile_time_args.end(), cb_compile_time_args.begin(), cb_compile_time_args.end());
    auto compute_cb_compile_time_args = cb_compile_time_args;
    compute_cb_compile_time_args.push_back(cb_attention_sink);
    compute_compile_time_args.insert(
        compute_compile_time_args.end(), compute_cb_compile_time_args.begin(), compute_cb_compile_time_args.end());

    auto* const q_buf = input_tensor_q.buffer();
    auto* const k_buf = input_tensor_k.buffer();
    auto* const v_buf = input_tensor_v.buffer();
    auto* const gathered_k_buf = gathered_input_tensor_k.buffer();
    auto* const gathered_v_buf = gathered_input_tensor_v.buffer();
    auto* const out_buf = output_tensor.buffer();

    // K/V chains and multicast groups (ring_joint_kv_chains.hpp).
    const SparseQWorkPlan q_plan = build_q_work_plan(
        mesh_device,
        grid_size,
        B,
        NH,
        num_local_q_chunks,
        use_head_chain,
        k_uses_batch_chain,
        group_mcast,
        /*pad_group_args=*/dynamic_local_n);
    const auto& core_work = q_plan.core_work;
    const auto& head_chain_configs = q_plan.head_chain_configs;
    const auto& batch_chain_configs = q_plan.batch_chain_configs;
    const auto& k_chain_max_q = q_plan.k_chain_max_q;
    const auto& group_args = q_plan.group_args;
    const bool k_mcast_enabled = q_plan.k_mcast_enabled;
    const std::string& k_mcast_fallback_reason = q_plan.k_mcast_fallback_reason;

    // The kernels read rotated_max_slots (the dense op's rotated Q split) as their LAST compile-time arg. Resident Q
    // blocks never change owner, so it is 0.
    constexpr uint32_t rotated_max_slots_ct = 0;
    for (auto* ct_args : {&reader_compile_time_args, &writer_compile_time_args, &compute_compile_time_args}) {
        ct_args->push_back(rotated_max_slots_ct);
    }
    const std::array<size_t, 3> ct_arg_sizes_with_rotated_last = {
        reader_compile_time_args.size(), writer_compile_time_args.size(), compute_compile_time_args.size()};

    // The head chains are never multicast (group delivery below replaces that). Patch the shared-K multicast flag.
    {
        const uint32_t head_chain_compile_args = use_head_chain ? kRingJointChainCompileArgCount : 0;
        if (k_uses_batch_chain) {
            const uint32_t batch_mcast_arg_index =
                sem_args_offset + head_chain_compile_args + kRingJointChainMcastEnabledCompileArgOffset;
            reader_compile_time_args[batch_mcast_arg_index] = k_mcast_enabled ? 1 : 0;
        }
    }

    if (k_uses_batch_chain) {
        log_debug(
            tt::LogOp,
            "K chain mode: batch ({})",
            k_mcast_enabled ? "mcast" : fmt::format("unicast, {}", k_mcast_fallback_reason));
    } else {
        log_debug(tt::LogOp, "K chain mode: head");
    }

    // Convert std::map<string,string> defines to KernelDescriptor::Defines vector form.
    KernelDescriptor::Defines kernel_defines(defines.begin(), defines.end());

    KernelDescriptor reader_kernel{};
    reader_kernel.kernel_source =
        "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/sparse_ring_reader.cpp";
    reader_kernel.source_type = KernelDescriptor::SourceType::FILE_PATH;
    reader_kernel.core_ranges = core_grid_set;
    // The kernels read rotated_max_slots as their final compile-time arg, so nothing may be
    // appended after it (in-place patching of earlier indices is fine and does not change size).
    TT_FATAL(
        reader_compile_time_args.size() == ct_arg_sizes_with_rotated_last[0] &&
            writer_compile_time_args.size() == ct_arg_sizes_with_rotated_last[1] &&
            compute_compile_time_args.size() == ct_arg_sizes_with_rotated_last[2],
        "rotated_max_slots must stay the last compile-time arg; args were appended after it "
        "(reader {}->{}, writer {}->{}, compute {}->{})",
        ct_arg_sizes_with_rotated_last[0],
        reader_compile_time_args.size(),
        ct_arg_sizes_with_rotated_last[1],
        writer_compile_time_args.size(),
        ct_arg_sizes_with_rotated_last[2],
        compute_compile_time_args.size());

    reader_kernel.compile_time_args = reader_compile_time_args;
    reader_kernel.defines = kernel_defines;
    reader_kernel.config = ReaderConfigDescriptor{};

    KernelDescriptor writer_kernel{};
    writer_kernel.kernel_source =
        "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/sparse_ring_writer.cpp";
    writer_kernel.source_type = KernelDescriptor::SourceType::FILE_PATH;
    writer_kernel.core_ranges = core_grid_set;
    writer_kernel.compile_time_args = writer_compile_time_args;
    writer_kernel.defines = kernel_defines;
    writer_kernel.config = WriterConfigDescriptor{};
    // The reader and writer are built for size: the kernel config buffer holds all five kernels' text, and the long
    // builds (several passes, pair steps, LoFi with block-float K / V) come within a few hundred bytes of it at O2.
    // Their time is mostly NoC waits.
    reader_kernel.opt_level = tt::tt_metal::KernelBuildOptLevel::Os;
    writer_kernel.opt_level = tt::tt_metal::KernelBuildOptLevel::Os;

    KernelDescriptor compute_kernel{};
    compute_kernel.kernel_source =
        "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/compute/sparse_ring_sdpa.cpp";
    compute_kernel.source_type = KernelDescriptor::SourceType::FILE_PATH;
    compute_kernel.core_ranges = core_grid_set;
    compute_kernel.compile_time_args = compute_compile_time_args;
    // Named compile-time args shared by the three kernels.
    const KernelDescriptor::NamedCompileTimeArgs named_args = {
        // The kernels share the dense op's chain and ring helpers, which take a KV split factor; no split here.
        {"kv_stripe_split", 1u},
        // Mask block size in tiles (square blocks: Q block rows == K block columns). Only 2 (64 tokens) for now.
        {"block_tiles", block_tiles},
        // Q blocks per core per pass, and the pass count (the same on every core).
        {"resident_slots", resident_slots},
        {"num_q_passes", num_q_passes},
        // Pair steps (see pair_steps_eligible above) and the K/V CB depth in pieces.
        {"pair_steps", pair_steps ? 1u : 0u},
        {"kv_cb_pages", kv_cb_pages},
        // Words of per-shard kept-block bits in each plan page (block b: word b/32, bit b%32).
        {"plan_block_words", tt::div_up(ct_mask_nb, 32u)},
        // Words of the plan page header, a multiple of 16 (see plan_header_words above).
        {"plan_header_words", plan_header_words},
        // Group delivery by multicast (see group_mcast above).
        {"group_mcast", group_mcast ? 1u : 0u},
        // The one-page plan's record base word (0 = a page per block); see plan_rec_base above.
        {"plan_rec_base", plan_rec_base},
        {"mask_nb", ct_mask_nb},
        {"mask_nb_pad", mask_nb_pad},
        {"mask_n_blocks_pad", mask_n_blocks_pad},
        {"mask_nqb_pad", mask_nqb_pad},
        {"mask_nw_pad", mask_nw_pad},
        {"mask_block_factor", mask_block_factor},
        // The pooled route (Sol-Attn): pooled entries and their column bias. 0: kept blocks only.
        {"pooled_route", pooled_route ? 1u : 0u},
        {"pooled_chunks", pooled_chunks},
        {"pooled_last_tiles", pooled_last_tiles},
        {"mask_row_bytes", mask_row_bytes},
        // Logical length in tokens, for the on-device pooled-column bias.
        {"sparse_logical_n", compile_time_logical_n},
        {"cb_sparse_plan", cb_sparse_plan},
        // Wormhole only (0 elsewhere, unread): the compute kernel's L1 scratch for its stack tables.
        {"cb_stack_scratch", cb_stack_scratch},
        {"cb_pooled_bias", cb_pooled_bias},
        // Real tokens per block: given (block_counts) or the geometric lengths; see the CB layout above.
        {"has_block_counts", has_block_counts ? 1u : 0u},
        {"cb_block_counts", cb_block_counts},
        {"key_bias_tiles", key_bias_tiles},
        {"cb_key_bias", cb_key_bias},
        {"cb_sum_identity", cbs.sum_identity},
        {"balance", balance ? 1u : 0u},
        {"balance_remote", balancing.remote ? 1u : 0u},
        {"balance_cost_words", balancing.cost_words},
        {"balance_unit_cost", balancing.unit_cost},
        {"balance_sem_table", balance_sems.table},
        {"balance_sem_import", balance_sems.import},
        {"balance_sem_costs", balance_sems.costs},
        {"balance_sem_outputs", balance_sems.outputs},
        {"cb_balance", balance ? cbs.balance : cbs.q_in},
        // dynamic_local_n: the call's stride is a common arg instead.
        {"q_perm_stride", dynamic_local_n ? 1u : q_perm_stride},
        {"dynamic_local_n", dynamic_local_n ? 1u : 0u},
        // 1: each call's K chunk is derived from its rows (sparse_ring_k_chunk.hpp), at most Sk_chunk_t; the K/V CB
        // entries stay Sk_chunk_t rows and a piece fills the first rows of its entry.
        {"derived_k_chunk", derived_k_chunk ? 1u : 0u},
    };
    for (auto* kernel : {&reader_kernel, &writer_kernel, &compute_kernel}) {
        kernel->named_compile_time_args = named_args;
    }
    // The dynamic_local_n common args: after logical_n_tensor's address on the reader and writer, first on compute.
    reader_kernel.named_compile_time_args.emplace_back("dynamic_args", kDynamicArgsDataflow);
    writer_kernel.named_compile_time_args.emplace_back("dynamic_args", kDynamicArgsDataflow);
    compute_kernel.named_compile_time_args.emplace_back("dynamic_args", kDynamicArgsCompute);
    reader_kernel.named_compile_time_args.emplace_back(
        "k_row_Wt", input_tensor_k.padded_shape()[3] / tt::constants::TILE_WIDTH);
    reader_kernel.named_compile_time_args.emplace_back(
        "v_row_Wt", input_tensor_v.padded_shape()[3] / tt::constants::TILE_WIDTH);
    compute_kernel.defines = kernel_defines;
    // Built at O2 to fit the kernel config buffer.
    compute_kernel.opt_level = tt::tt_metal::KernelBuildOptLevel::O2;
    compute_kernel.config = ComputeConfigDescriptor{
        .math_fidelity = math_fidelity,
        .fp32_dest_acc_en = fp32_dest_acc_en,
        .dst_full_sync_en = dst_full_sync_en,
        .math_approx_mode = math_approx_mode,
    };

    // Pooled-column bias per block token count: bf16 (round-to-nearest-even) ln(len) / scale, -30000 for len 0,
    // two per word for len = 0 .. block_tokens + 1 (the last unused). The generator weights each pooled column by its
    // count through exp((QK + ln(len)/scale - max) * scale) = len * exp(...). The reader derives the same word count.
    const uint32_t kPooledBiasTableWords = block_tiles * 16 + 1;
    std::vector<uint32_t> pooled_bias_table(kPooledBiasTableWords, 0u);
    {
        const auto f2bf = [](float f) -> uint32_t {
            uint32_t u = std::bit_cast<uint32_t>(f);
            const uint32_t lsb = (u >> 16) & 1u;
            u += 0x7FFFu + lsb;
            return u >> 16;
        };
        constexpr float kPooledBiasNeg = -30000.0f;  // exp underflows to 0 in bf16
        for (uint32_t len = 0; len <= block_tokens + 1; ++len) {
            const float v =
                (len == 0 || len > block_tokens) ? kPooledBiasNeg : std::log(static_cast<float>(len)) / scale_value;
            pooled_bias_table[len / 2] |= f2bf(v) << (16 * (len % 2));
        }
    }

    // Set reader rt args
    for (uint32_t i = 0; i < num_cores; ++i) {
        CoreCoord core = {i % grid_size.x, i / grid_size.x};

        const auto& work = core_work.at(i);
        const uint32_t global_q_start = work.global_q_start;
        const uint32_t global_q_end = global_q_start + work.global_q_count;

        log_debug(tt::LogOp, "core {} ({},{}): q [{}, {})", i, core.x, core.y, global_q_start, global_q_end);

        CheckedRuntimeArgList reader_args;
        reader_args.push_back(q_buf);
        reader_args.push_back(k_buf);
        reader_args.push_back(v_buf);
        reader_args.push_back(gathered_k_buf);
        reader_args.push_back(gathered_v_buf);
        reader_args.push_back(attention_sink_buf);
        reader_args.push_back(global_q_start);
        reader_args.push_back(global_q_end);
        reader_args.push_checked(runtime_arg_layout.reader_kv_cache_batch_idx, 0u, "reader.kv_cache_batch_idx");
        if (use_head_chain) {
            // Head chain: MHA uses it for K/V; separate-V shared-K uses it for V only.
            std::vector<uint32_t> head_chain_args;
            head_chain_configs.at(i).append_to_args(head_chain_args);
            reader_args.append(head_chain_args);
        }
        if (k_uses_batch_chain) {
            std::vector<uint32_t> batch_chain_args;
            batch_chain_configs.at(i).append_to_args(batch_chain_args);
            reader_args.append(batch_chain_args);
            reader_args.push_back(k_chain_max_q[i]);
        }

        reader_args.push_checked(runtime_arg_layout.reader_logical_nt, logical_nt, "reader.logical_nt");
        reader_args.push_checked(
            runtime_arg_layout.reader_active_ring_iter_mask, active_ring_iter_mask, "reader.active_ring_iter_mask");
        reader_args.push_back(kUnusedQMappingWord);  // q_pre_wrap_start_tile
        reader_args.push_back(kUnusedQMappingWord);  // q_pre_wrap_tile_count
        reader_args.push_back(kUnusedQMappingWord);  // q_post_wrap_start_tile
        reader_args.push_back(kUnusedQMappingWord);  // q_valid_tile_count

        // Inject fused-op synchronization RT args (AllGather) here; it will append to reader_args
        std::vector<uint32_t> reader_signaler_args;
        sdpa_fused_op_signaler->push_ring_sdpa_fused_op_rt_args(reader_signaler_args);
        reader_args.append(reader_signaler_args);

        // Block-sparse args, read by the kernel at rotated_args_base. Word offsets from there:
        //   +0 mask, +1 pooled K, +2 pooled V, +3 block counts (null: geometric), then (load balancing) 6 balance
        //   words, the kPooledBiasTableWords packed bf16 table, then the group delivery words.
        // Buffer entries are registered as bindings and re-patched on cache hits by the descriptor adapter.
        reader_args.push_back(tensor_args.block_mask.mesh_tensor());
        reader_args.push_back(pooled_k_buf);  // null without the pooled route; positions do not move
        reader_args.push_back(pooled_v_buf);
        reader_args.push_back(block_counts_buf);
        if (balance) {
            reader_args.push_back(i);
            reader_args.push_back(balance_table_buf);
            reader_args.push_back(static_cast<uint32_t>(balance_core_noc.x));
            reader_args.push_back(static_cast<uint32_t>(balance_core_noc.y));
            reader_args.push_back(balancing.remote ? balance_res->import_q->buffer() : nullptr);
            reader_args.push_back(balancing.remote ? balance_res->import_mask->buffer() : nullptr);
        }
        for (uint32_t w = 0; w < kPooledBiasTableWords; ++w) {
            reader_args.push_back(pooled_bias_table[w]);
        }
        if (group_mcast) {
            for (const uint32_t w : group_args[i]) {
                reader_args.push_back(w);
            }
        }
        reader_kernel.emplace_runtime_args(core, reader_args.args);

        // Writer args
        CheckedRuntimeArgList writer_args;
        writer_args.push_back(out_buf);
        writer_args.push_back(global_q_start);
        writer_args.push_back(global_q_end);
        writer_args.push_checked(runtime_arg_layout.writer_logical_nt, logical_nt, "writer.logical_nt");
        writer_args.push_checked(
            runtime_arg_layout.writer_active_ring_iter_mask, active_ring_iter_mask, "writer.active_ring_iter_mask");
        writer_args.push_checked(
            runtime_arg_layout.writer_single_valid_kv_chunk_mask,
            single_valid_kv_chunk_mask,
            "writer.single_valid_kv_chunk_mask");
        std::vector<uint32_t> writer_signaler_args;
        sdpa_fused_op_signaler->push_ring_sdpa_fused_op_rt_args(writer_signaler_args);
        writer_args.append(writer_signaler_args);
        if (balancing.remote) {
            writer_args.push_back(balance_res->export_out->mesh_tensor());
            writer_args.push_back(static_cast<uint32_t>(balance_core_noc.x));
            writer_args.push_back(static_cast<uint32_t>(balance_core_noc.y));
        }
        writer_kernel.emplace_runtime_args(core, writer_args.args);

        // Compute args
        CheckedRuntimeArgList compute_args;
        compute_args.push_back(global_q_start);
        compute_args.push_back(global_q_end);
        compute_args.push_back(ring_size);
        compute_args.push_back(transport_rank);
        compute_args.push_back(forward_writes_expected);
        compute_args.push_back(backward_writes_expected);
        compute_args.push_checked(runtime_arg_layout.compute_logical_nt, logical_nt, "compute.logical_nt");
        compute_args.push_checked(
            runtime_arg_layout.compute_q_pre_wrap_start_tile, kUnusedQMappingWord, "compute.q_pre_wrap_start_tile");
        compute_args.push_checked(
            runtime_arg_layout.compute_q_pre_wrap_tile_count, kUnusedQMappingWord, "compute.q_pre_wrap_tile_count");
        compute_args.push_checked(
            runtime_arg_layout.compute_q_post_wrap_start_tile, kUnusedQMappingWord, "compute.q_post_wrap_start_tile");
        compute_args.push_checked(
            runtime_arg_layout.compute_q_valid_tile_count, kUnusedQMappingWord, "compute.q_valid_tile_count");
        compute_args.push_checked(
            runtime_arg_layout.compute_active_ring_iter_mask, active_ring_iter_mask, "compute.active_ring_iter_mask");
        compute_kernel.emplace_runtime_args(core, compute_args.args);
    }

    if (has_logical_n_tensor) {
        for (auto* kernel : {&reader_kernel, &writer_kernel}) {
            KernelDescriptor::RTArgList common_args;
            common_args.push_back(logical_n_buf);
            if (dynamic_local_n) {
                common_args.push_back(q_local_padded_Nt);
                common_args.push_back(max_q_per_core);
                common_args.push_back(call_balanced ? 1u : 0u);
                common_args.push_back(q_perm_stride);
            }
            kernel->emplace_common_runtime_args(common_args);
        }
    }
    if (dynamic_local_n) {
        compute_kernel.emplace_common_runtime_args(
            {q_local_padded_Nt, max_q_per_core, call_balanced ? 1u : 0u, q_perm_stride});
    }

    // Push the SDPA kernels into desc before invoking the all-gather helper so the helper appends its own kernels
    // after these, at kFirstAllGatherKernelIndex.
    static_assert(kReaderKernelIndex == 0 && kWriterKernelIndex == 1 && kComputeKernelIndex == 2);
    desc.kernels.push_back(std::move(reader_kernel));
    desc.kernels.push_back(std::move(writer_kernel));
    desc.kernels.push_back(std::move(compute_kernel));

    std::optional<ttnn::experimental::ccl::AllGatherFusedOpSignaler> all_gather_fused_op_signaler =
        ttnn::experimental::ccl::AllGatherFusedOpSignaler();

    all_gather_fused_op_signaler->init_fused_op(
        sdpa_fused_op_signaler->fused_op_receiver_cores_noc,
        sdpa_fused_op_signaler->fused_op_receiver_signal_semaphores,
        sdpa_fused_op_signaler->fused_op_signaler_mode);

    std::vector<Tensor> all_gather_input_tensors = {input_tensor_k, input_tensor_v};
    std::vector<Tensor> all_gather_output_tensors = {gathered_input_tensor_k, gathered_input_tensor_v};
    RingAttentionBalance ring_balance;
    if (balancing.remote) {
        ring_balance.table = balance_res->table->buffer();
        ring_balance.partner = balance_res->partner->buffer();
        ring_balance.q = q_buf;
        ring_balance.import_q = balance_res->import_q->buffer();
        ring_balance.mask = tensor_args.block_mask.buffer();
        ring_balance.import_mask = balance_res->import_mask->buffer();
        ring_balance.export_out = balance_res->export_out->buffer();
        ring_balance.out = out_buf;
        ring_balance.tables_arrived_addr = static_cast<uint32_t>(balance_res->tables_arrived->address());
        ring_balance.imports_arrived_addr = static_cast<uint32_t>(balance_res->imports_arrived->address());
        ring_balance.returns_arrived_addr = static_cast<uint32_t>(balance_res->returns_arrived->address());
        ring_balance.tables_read_addr = static_cast<uint32_t>(balance_res->tables_read->address());
        ring_balance.balance_core_noc = balance_core_noc;
        ring_balance.heads = NH;
        // A call without balancing swaps nothing: its writers read no partner entries.
        ring_balance.q_blocks = call_balanced ? num_local_q_chunks : 0u;
        ring_balance.max_q_blocks = balancing.q_blocks;
        ring_balance.q_row_tiles = q_local_padded_Nt;
        ring_balance.dht = DHt;
        ring_balance.vdht = vDHt;
        ring_balance.block_tiles = block_tiles;
        ring_balance.mask_rows = mask_nqb_pad;
        ring_balance.mask_row_bytes = mask_row_bytes;
        ring_balance.mask_block_factor = mask_block_factor;
        ring_balance.table_page_bytes =
            sparse_balance::table_page_words(balancing.cores, balancing.cost_words, balancing.q_blocks) *
            sizeof(uint32_t);
        ring_balance.q_page_bytes = q_buf->page_size();
        ring_balance.out_page_bytes = out_buf->page_size();
    }
    // Append the all-gather portion to `desc`. Buffer addresses are auto-patched on cache hits.
    ring_attention_all_gather_async_multi_core_with_workers_helper(
        desc,
        all_gather_input_tensors,
        coord,
        forward_coord,
        backward_coord,
        all_gather_output_tensors,
        args.all_gather_operation_attributes.dim,
        args.all_gather_operation_attributes.num_links,
        args.all_gather_operation_attributes.ring_size,
        transport_rank,
        args.all_gather_operation_attributes.topology,
        args.all_gather_operation_attributes.semaphore,
        args.all_gather_operation_attributes.sub_device_id,
        all_gather_fused_op_signaler,
        args.ccl_core_grid_offset,
        args.all_gather_operation_attributes.core_allocation_strategy,
        /*input_batch_slice_idx=*/std::nullopt,
        /*gather_valid_Ht=*/std::nullopt,
        /*slot_id=*/std::nullopt,
        /*kv_actual_isl=*/std::nullopt,
        /*chunk_local_tiles=*/tensor_args.input_q.padded_shape()[2] / tt::constants::TILE_HEIGHT,
        /*kv_cache_num_layers=*/1,
        /*kv_cache_layer_idx=*/0,
        // Share the split-forwarding decision derived above so the all-gather only splits when this
        // consumer implements the second-half wait.
        sdpa_fused_op_signaler->split_forwarding_enabled,
        /*partial_readiness_enabled=*/false,
        rank_mapping,
        balancing.remote ? &ring_balance : nullptr);

    // The balance kernel, after the gather's kernels (they supply the writers' flag).
    if (balance) {
        KernelDescriptor balance_kernel{};
        balance_kernel.kernel_source =
            "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/sparse_ring_balance.cpp";
        balance_kernel.source_type = KernelDescriptor::SourceType::FILE_PATH;
        balance_kernel.core_ranges = CoreRangeSet(CoreRange(balancing.core));
        balance_kernel.config = ReaderConfigDescriptor{};
        std::vector<uint32_t> balance_compile_args;
        TensorAccessorArgs(balance_res->table->mesh_tensor()).append_to(balance_compile_args);
        TensorAccessorArgs(balancing.remote ? balance_res->partner->buffer() : nullptr).append_to(balance_compile_args);
        balance_kernel.compile_time_args = balance_compile_args;
        balance_kernel.named_compile_time_args = {
            {"balance_units", balancing.units},
            {"balance_cores", balancing.cores},
            {"balance_q_blocks", balancing.q_blocks},
            {"num_q_passes", num_q_passes},
            {"balance_cap", balance_cap},
            {"balance_cost_words", balancing.cost_words},
            {"balance_remote", balancing.remote ? 1u : 0u},
            {"balance_devices", balancing.devices},
            {"balance_swappable", balancing.swappable},
            {"balance_grid_x", static_cast<uint32_t>(grid_size.x)},
            {"balance_sem_costs", balance_sems.costs},
            {"balance_sem_outputs", balance_sems.outputs},
            {"balance_sem_table", balance_sems.table},
            {"balance_sem_import", balance_sems.import},
            {"cb_balance", cbs.balance},
            {"balance_writer_flag", ring_balance.writer_flag_semaphore},
            {"balance_cb", kBalanceScratchCb},
        };
        if (dynamic_local_n) {
            balance_kernel.defines = {{"SPARSE_BALANCE_DYNAMIC", "1"}};
            balance_kernel.named_compile_time_args.emplace_back("balance_max_bins", balancing.max_bins);
            balance_kernel.named_compile_time_args.emplace_back("resident_slots", resident_slots);
            balance_kernel.emplace_common_runtime_args(
                {call_balanced ? 1u : 0u, num_local_q_chunks, q_local_padded_Nt / block_tiles, max_q_per_core});
        }
        const uint32_t tensor_rank =
            rank_mapping.full_mesh
                ? ttnn::ring_attention_all_gather::tensor_rank_from_transport_rank<
                      ttnn::ring_attention_all_gather::kRowMajorRankMapping>(
                      transport_rank, rank_mapping.mesh_rows, rank_mapping.mesh_cols, rank_mapping.orientation)
                : transport_rank;
        KernelDescriptor::RTArgList balance_args;
        balance_args.push_back(balance_res->table->mesh_tensor());
        balance_args.push_back(balancing.remote ? balance_res->partner->buffer() : nullptr);
        balance_args.push_back(tensor_rank);
        balance_args.push_back(ring_balance.tables_arrived_addr);
        balance_args.push_back(ring_balance.imports_arrived_addr);
        balance_args.push_back(ring_balance.returns_arrived_addr);
        balance_args.push_back(ring_balance.tables_read_addr);
        balance_args.push_back(static_cast<uint32_t>(ring_balance.writer_cores_noc.size()));
        for (uint32_t x = 0; x < grid_size.x; ++x) {
            balance_args.push_back(static_cast<uint32_t>(mesh_device->worker_core_from_logical_core({x, 0}).x));
        }
        for (uint32_t y = 0; y < grid_size.y; ++y) {
            balance_args.push_back(static_cast<uint32_t>(mesh_device->worker_core_from_logical_core({0, y}).y));
        }
        for (uint32_t i = 0; i < num_cores; ++i) {
            const CoreCoord v = mesh_device->worker_core_from_logical_core({i % grid_size.x, i / grid_size.x});
            TT_FATAL(
                v.x == mesh_device->worker_core_from_logical_core({i % grid_size.x, 0}).x &&
                    v.y == mesh_device->worker_core_from_logical_core({0, i / grid_size.x}).y,
                "SparseRingSDPA load balancing: the SDPA grid's NoC coordinates are not a product of rows and columns");
        }
        for (const CoreCoord& w : ring_balance.writer_cores_noc) {
            balance_args.push_back(static_cast<uint32_t>(w.x));
            balance_args.push_back(static_cast<uint32_t>(w.y));
        }
        balance_kernel.emplace_runtime_args(balancing.core, balance_args);
        TT_FATAL(desc.kernels.size() == kBalanceKernelIndex, "SparseRingSDPA: the balance kernel is not at its index");
        desc.kernels.push_back(std::move(balance_kernel));
    }

    return desc;
}

// dynamic_local_n cache hit: the words that follow the per-device rows (the Q split, its chains and delivery groups,
// the kernels' row words, the gather's slab height) are rebuilt only when the rows differ from the ones the programs
// last ran at (the memo is the reader's first dynamic common arg).
void apply_dynamic_local_n_runtime_args(
    std::unordered_map<ttnn::MeshCoordinateRange, Program>& programs,
    const SparseRingSDPAParams& args,
    const SparseRingSDPAInputs& tensor_args) {
    const uint32_t n_local_tiles = tensor_args.input_q.logical_shape()[2] / tt::constants::TILE_HEIGHT;
    if (programs.empty() ||
        GetCommonRuntimeArgs(programs.begin()->second, kReaderKernelIndex)[kDynamicArgsDataflow] == n_local_tiles) {
        return;
    }
    const auto& q_shape = tensor_args.input_q.logical_shape();
    const uint32_t B = q_shape[0];
    const uint32_t NH = q_shape[1];
    const CoreCoord grid_size = args.program_config.compute_with_storage_grid_size;
    const uint32_t num_cores = grid_size.x * grid_size.y;
    const uint32_t num_local_q_chunks = tt::div_up(n_local_tiles, args.get_q_chunk_size() / tt::constants::TILE_HEIGHT);
    const uint32_t max_q_per_core = tt::div_up(B * NH * num_local_q_chunks, num_cores);
    // As the build: MHA, more than one head (validated), so head chains with group delivery and no shared-K chain.
    const bool use_head_chain =
        ring_joint::uses_v_head_chain(/*enable_kv_chains=*/true, /*gqa_grouped_kv=*/false, /*v_shares_k_buffer=*/false);
    const bool k_uses_batch_chain =
        ring_joint::uses_shared_k_batch_chain(/*gqa_grouped_kv=*/false, tensor_args.gathered_k.logical_shape()[1]);
    TT_FATAL(!k_uses_batch_chain, "SparseRingSDPA dynamic_local_n cannot rebuild the shared-K chain");
    const SparseQWorkPlan plan = build_q_work_plan(
        tensor_args.input_q.device(),
        grid_size,
        B,
        NH,
        num_local_q_chunks,
        use_head_chain,
        k_uses_batch_chain,
        /*group_mcast=*/use_head_chain,
        /*pad_group_args=*/true);
    const BalanceConfig balancing = make_balance_config(args, tensor_args);
    const bool call_balanced = balances_call(balancing, NH, num_local_q_chunks);
    const uint32_t q_perm_stride = q_perm_stride_for(num_local_q_chunks);

    const auto write = [](RuntimeArgsData& core_args, uint32_t index, uint32_t value, const char* name) {
        TT_FATAL(
            index < core_args.size(),
            "SparseRingSDPA dynamic_local_n: missing runtime arg {} at index {} ({} args)",
            name,
            index,
            core_args.size());
        core_args[index] = value;
    };
    const uint32_t reader_q_start = kReaderBaseBufferArgCount;
    const uint32_t reader_head_chain = kReaderBaseBufferArgCount + kReaderQWorkArgCount;
    std::vector<uint32_t> chain_args;
    for (auto& [range, program] : programs) {
        auto& reader_grid_args = GetRuntimeArgs(program, kReaderKernelIndex);
        auto& writer_grid_args = GetRuntimeArgs(program, kWriterKernelIndex);
        auto& compute_grid_args = GetRuntimeArgs(program, kComputeKernelIndex);
        for (uint32_t i = 0; i < num_cores; ++i) {
            const CoreCoord core = {i % grid_size.x, i / grid_size.x};
            const auto& work = plan.core_work[i];
            const uint32_t global_q_end = work.global_q_start + work.global_q_count;

            auto& reader_args = reader_grid_args[core.x][core.y];
            write(reader_args, reader_q_start, work.global_q_start, "reader.global_q_start");
            write(reader_args, reader_q_start + 1, global_q_end, "reader.global_q_end");
            if (use_head_chain) {
                chain_args.clear();
                plan.head_chain_configs[i].append_to_args(chain_args);
                for (uint32_t w = 0; w < chain_args.size(); ++w) {
                    write(reader_args, reader_head_chain + w, chain_args[w], "reader.head_chain");
                }
                // The delivery group's words close the reader's args.
                const auto& group = plan.group_args[i];
                TT_FATAL(
                    reader_args.size() >= group.size(),
                    "SparseRingSDPA dynamic_local_n: reader args too short for the delivery group");
                const uint32_t group_base = static_cast<uint32_t>(reader_args.size() - group.size());
                for (uint32_t w = 0; w < group.size(); ++w) {
                    write(reader_args, group_base + w, group[w], "reader.group");
                }
            }

            auto& writer_args = writer_grid_args[core.x][core.y];
            write(writer_args, 1, work.global_q_start, "writer.global_q_start");
            write(writer_args, 2, global_q_end, "writer.global_q_end");

            auto& compute_args = compute_grid_args[core.x][core.y];
            write(compute_args, 0, work.global_q_start, "compute.global_q_start");
            write(compute_args, 1, global_q_end, "compute.global_q_end");
        }

        // The gather's per-input slab height and page count: words 1 and 6 of every worker's tensor descriptor.
        const std::array<const Tensor*, 2> ag_inputs = {&tensor_args.input_k, &tensor_args.input_v};
        const auto patch_slab_height = [&](uint32_t kernel_id, uint32_t header_count) {
            for (auto& col_args : GetRuntimeArgs(program, kernel_id)) {
                for (auto& core_args : col_args) {
                    for (uint32_t in = 0; in < ag_inputs.size(); ++in) {
                        const uint32_t Wt = ag_inputs[in]->padded_shape()[3] / tt::constants::TILE_WIDTH;
                        const uint32_t base = header_count + in * ag_rt::kTensorDescriptorFieldCount;
                        if (core_args.size() > base + ag_rt::kValidPagesFieldOffset) {  // skip cores without the kernel
                            core_args[base + 1] = n_local_tiles;
                            core_args[base + ag_rt::kValidPagesFieldOffset] = n_local_tiles * Wt;
                        }
                    }
                }
            }
        };
        patch_slab_height(kAllGatherReaderForwardKernelIndex, ag_rt::kReaderRuntimeArgHeaderCount);
        patch_slab_height(kAllGatherWriterForwardKernelIndex, ag_rt::kWriterRuntimeArgHeaderCount);
        patch_slab_height(kAllGatherReaderBackwardKernelIndex, ag_rt::kReaderRuntimeArgHeaderCount);
        patch_slab_height(kAllGatherWriterBackwardKernelIndex, ag_rt::kWriterRuntimeArgHeaderCount);

        for (const auto& [kernel_id, base] :
             {std::pair{kReaderKernelIndex, kDynamicArgsDataflow},
              std::pair{kWriterKernelIndex, kDynamicArgsDataflow},
              std::pair{kComputeKernelIndex, kDynamicArgsCompute}}) {
            auto& common = GetCommonRuntimeArgs(program, kernel_id);
            TT_FATAL(
                common.size() == base + 4,
                "SparseRingSDPA dynamic_local_n: kernel {} has {} common args, expected {}",
                kernel_id,
                common.size(),
                base + 4);
            common[base] = n_local_tiles;
            common[base + 1] = max_q_per_core;
            common[base + 2] = call_balanced ? 1u : 0u;
            common[base + 3] = q_perm_stride;
        }

        if (!balancing.on) {
            continue;
        }
        auto& balance_common = GetCommonRuntimeArgs(program, kBalanceKernelIndex);
        TT_FATAL(
            balance_common.size() == 4,
            "SparseRingSDPA dynamic_local_n: the balance kernel has {} common args, expected 4",
            balance_common.size());
        balance_common[0] = call_balanced ? 1u : 0u;
        balance_common[1] = num_local_q_chunks;
        balance_common[2] = n_local_tiles / args.block_tiles();
        balance_common[3] = max_q_per_core;
        if (!balancing.remote) {
            continue;
        }
        // The gather writers' balance block: the call's Q blocks (none to swap without balancing) and Q tile rows.
        const uint32_t ag_balance_base = ag_rt::writer_balance_args_base(ag_inputs.size());
        for (const uint32_t kernel_id : {kAllGatherWriterForwardKernelIndex, kAllGatherWriterBackwardKernelIndex}) {
            for (auto& col_args : GetRuntimeArgs(program, kernel_id)) {
                for (auto& core_args : col_args) {
                    if (core_args.size() > ag_balance_base + ttnn::ring_attention_all_gather::kBalanceWriterArgCount) {
                        core_args[ag_balance_base + ttnn::ring_attention_all_gather::kBalanceWriterQBlocksArg] =
                            call_balanced ? num_local_q_chunks : 0u;
                        core_args[ag_balance_base + ttnn::ring_attention_all_gather::kBalanceWriterQRowTilesArg] =
                            n_local_tiles;
                    }
                }
            }
        }
    }
}

}  // namespace

// One ProgramDescriptor per coord: transport rank / forward_coord / backward_coord (used by the all-gather portion)
// depend on the mesh coordinate, so descriptors cannot be shared across coords. Returning a WorkloadDescriptor keeps
// the framework on its no-rebuild cache-hit fast path.
tt::tt_metal::WorkloadDescriptor SparseRingSDPAProgramFactory::create_workload_descriptor(
    const SparseRingSDPAParams& args,
    const SparseRingSDPAInputs& tensor_args,
    SparseRingSDPAResult& output_tensors,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    tt::tt_metal::WorkloadDescriptor wd;
    const auto coords = tensor_coords.coords();
    wd.programs.reserve(coords.size());
    // Made before the per-coord builds so their L1 counts in the CB fit.
    std::optional<BalanceResources> balance_res;
    const BalanceConfig balancing = make_balance_config(args, tensor_args);
    if (balancing.on) {
        auto* mesh = tensor_args.input_q.device();
        const auto dram = tt::tt_metal::MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
        const auto words = [&](uint32_t rows, uint32_t width) {
            return std::make_shared<Tensor>(create_device_tensor(
                tt::tt_metal::TensorSpec(
                    ttnn::Shape({1, 1, rows, width}),
                    tt::tt_metal::TensorLayout(DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), dram)),
                mesh));
        };
        balance_res.emplace();
        // One page per device (indexed by rank) even when only this device's is read.
        balance_res->table = words(
            static_cast<uint32_t>(args.ring_size),
            sparse_balance::table_page_words(balancing.cores, balancing.cost_words, balancing.q_blocks));
        if (balancing.remote) {
            // dynamic_local_n: Q and output rows of the largest balanced call; a call's rows use a prefix of each head.
            const auto at_balanced_rows = [&](const tt::tt_metal::TensorSpec& spec) {
                if (!args.dynamic_local_n) {
                    return spec;
                }
                ttnn::Shape shape = spec.logical_shape();
                shape[2] = balancing.q_blocks * args.block_tiles() * tt::constants::TILE_HEIGHT;
                return tt::tt_metal::TensorSpec(shape, spec.tensor_layout());
            };
            balance_res->partner = words(1, tt::round_up(balancing.q_blocks, 16u));
            balance_res->import_q = std::make_shared<Tensor>(
                create_device_tensor(at_balanced_rows(tensor_args.input_q.tensor_spec()), mesh));
            // A mask row per imported Q block: mask_block_factor blocks share a row of block_mask.
            const auto& mask_spec = tensor_args.block_mask.tensor_spec();
            ttnn::Shape import_mask_shape = mask_spec.logical_shape();
            import_mask_shape[2] *= args.mask_block_factor;
            balance_res->import_mask = std::make_shared<Tensor>(
                create_device_tensor(tt::tt_metal::TensorSpec(import_mask_shape, mask_spec.tensor_layout()), mesh));
            balance_res->export_out = std::make_shared<Tensor>(
                create_device_tensor(at_balanced_rows(output_tensors.at(0).tensor_spec()), mesh));
            log_debug(
                tt::LogOp,
                "SparseRingSDPA: cross-device balancing buffers, {} B of DRAM per device for this program",
                balance_res->import_q->buffer()->size() + balance_res->import_mask->buffer()->size() +
                    balance_res->export_out->buffer()->size());
            const CoreRangeSet balance_core_set(CoreRange(balancing.core));
            const auto make_sem = [&] {
                return ttnn::global_semaphore::create_global_semaphore(mesh, balance_core_set, 0, BufferType::L1);
            };
            balance_res->tables_arrived = make_sem();
            balance_res->imports_arrived = make_sem();
            balance_res->returns_arrived = make_sem();
            balance_res->tables_read = make_sem();
            tt::tt_metal::distributed::Synchronize(*mesh, std::nullopt, {});
            for (const auto* sem :
                 {&*balance_res->tables_arrived,
                  &*balance_res->imports_arrived,
                  &*balance_res->returns_arrived,
                  &*balance_res->tables_read}) {
                wd.semaphores.push_back(*sem);
            }
        }
        for (const auto& t :
             {balance_res->table,
              balance_res->partner,
              balance_res->import_q,
              balance_res->import_mask,
              balance_res->export_out}) {
            if (t != nullptr) {
                wd.buffers.push_back({t, t->buffer()});
            }
        }
    }
    for (const auto& coord : coords) {
        auto desc = build_sparse_ring_sdpa_program_descriptor(
            args, tensor_args, output_tensors, coord, balancing, balance_res.has_value() ? &*balance_res : nullptr);
        wd.programs.push_back({ttnn::MeshCoordinateRange(coord), std::move(desc)});
    }
    return wd;
}

SparseRingSDPAMeshWorkloadFactory::cached_mesh_workload_t SparseRingSDPAMeshWorkloadFactory::create_mesh_workload(
    const SparseRingSDPAParams& args,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const SparseRingSDPAInputs& tensor_args,
    SparseRingSDPAResult& output_tensors) {
    return descriptor_adapter_t::create_mesh_workload(args, tensor_coords, tensor_args, output_tensors);
}

void SparseRingSDPAMeshWorkloadFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached_workload,
    const SparseRingSDPAParams& args,
    const SparseRingSDPAInputs& tensor_args,
    SparseRingSDPAResult& output_tensors) {
    descriptor_adapter_t::apply_descriptor(cached_workload, args, tensor_args, output_tensors);

    // The fused all-gather's GlobalSemaphore addresses are excluded from the program hash and baked into the
    // all-gather reader/writer runtime args at creation, so re-apply them on every cache hit (the standalone
    // all-gather op does the same); otherwise a cached program keeps signalling the ping-pong semaphore it was
    // created with.
    const auto& ag_semaphores = args.all_gather_operation_attributes.semaphore;
    TT_FATAL(
        ag_semaphores.size() > std::max(ag_dyn::kForwardSemaphoreIdx, ag_dyn::kBackwardSemaphoreIdx),
        "SparseRingSDPA needs {} all-gather semaphores (forward and backward), got {}",
        std::max(ag_dyn::kForwardSemaphoreIdx, ag_dyn::kBackwardSemaphoreIdx) + 1,
        ag_semaphores.size());
    const auto forward_sem_addr = static_cast<uint32_t>(ag_semaphores.at(ag_dyn::kForwardSemaphoreIdx).address());
    const auto backward_sem_addr = static_cast<uint32_t>(ag_semaphores.at(ag_dyn::kBackwardSemaphoreIdx).address());

    for (auto& [coordinate_range, program] : cached_workload.workload.get_programs()) {
        TT_FATAL(
            coordinate_range.start_coord() == coordinate_range.end_coord(),
            "Expected SparseRingSDPA cached programs to cover a single coordinate, got range {} to {}",
            coordinate_range.start_coord(),
            coordinate_range.end_coord());
        // The all-gather always appends its four kernels at kFirstAllGatherKernelIndex.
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
        patch_semaphore_arg(kAllGatherReaderForwardKernelIndex, ag_dyn::kReaderSemaphoreArg, forward_sem_addr);
        patch_semaphore_arg(kAllGatherWriterForwardKernelIndex, ag_dyn::kWriterSemaphoreArg, forward_sem_addr);
        patch_semaphore_arg(kAllGatherReaderBackwardKernelIndex, ag_dyn::kReaderSemaphoreArg, backward_sem_addr);
        patch_semaphore_arg(kAllGatherWriterBackwardKernelIndex, ag_dyn::kWriterSemaphoreArg, backward_sem_addr);
    }
    if (args.dynamic_local_n) {
        apply_dynamic_local_n_runtime_args(cached_workload.workload.get_programs(), args, tensor_args);
    }
}

}  // namespace ttnn::prim
