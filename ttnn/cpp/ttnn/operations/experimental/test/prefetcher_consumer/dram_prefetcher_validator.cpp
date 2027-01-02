// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "dram_prefetcher_validator.hpp"
#include "ttnn/core.hpp"

#include "ttnn/prefetcher_pipe.hpp"
#include "ttnn/operations/experimental/tensor_prefetcher/tensor_prefetcher.hpp"

#include <filesystem>
#include <numeric>

#include <tt_stl/assert.hpp>
#include <tt_stl/reflection.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_distribution_spec.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

namespace ttnn::operations::experimental::test {

namespace metal_exp = tt::tt_metal::experimental;

namespace {
// Everything the validator derives from the delivery target's topology plus the source tensor's
// shape: the host re-derives the expected (receiver, block) -> tile mapping independently of the
// prefetcher.
struct ValidatorReceiverPlan {
    CoreCoord core;
    uint32_t bank_id;
    uint32_t bank_local_recv;
    uint32_t ring_pos;
};

struct ValidatorGeometry {
    uint32_t num_blocks = 0;
    uint32_t num_senders = 0;
    uint32_t k_block_w_tiles = 0;
    uint32_t total_n_tiles = 0;
    uint32_t n_per_recv_tiles = 0;
    uint32_t page_bytes_per_recv = 0;
    tt::DataFormat dataformat = tt::DataFormat::Invalid;
    std::vector<ValidatorReceiverPlan> receivers;
};

// Each bank's receivers in bank-local slab order: receiver i of a bank reads slab i. `num_senders`
// is how many DRAM senders drive the ring (one or two per bank).
struct ValidatorBankPlan {
    std::vector<std::pair<uint32_t, std::vector<CoreCoord>>> bank_receivers;
    uint32_t num_senders = 0;
};

// The bank_to_receivers a set of pipes was created from: the factory splits each bank's receivers,
// in row-major order, across that bank's senders, so that order is the bank's slab order whatever
// order the pipes are passed in.
ValidatorBankPlan bank_plan_from_bank_to_receivers(
    const std::vector<std::pair<uint32_t, CoreRangeSet>>& bank_to_receivers, uint32_t num_senders) {
    ValidatorBankPlan plan;
    plan.num_senders = num_senders;
    for (const auto& [bank_id, receivers] : bank_to_receivers) {
        plan.bank_receivers.emplace_back(bank_id, corerange_to_cores(receivers, std::nullopt, /*row_wise=*/true));
    }
    return plan;
}

ValidatorGeometry compute_validator_geometry(const ttnn::Tensor& source_tensor, const ValidatorBankPlan& plan) {
    using namespace tt::tt_metal;
    ValidatorGeometry geom;

    geom.num_senders = plan.num_senders;
    uint32_t max_bank_id = 0;
    for (const auto& [bank_id, receivers] : plan.bank_receivers) {
        max_bank_id = bank_id > max_bank_id ? bank_id : max_bank_id;
        geom.num_blocks += static_cast<uint32_t>(receivers.size());
    }
    const uint32_t num_dram_banks = max_bank_id + 1;
    TT_FATAL(
        num_dram_banks > 0 && geom.num_blocks % num_dram_banks == 0,
        "Validator: total receiver count ({}) must divide evenly across {} DRAM banks",
        geom.num_blocks,
        num_dram_banks);
    const uint32_t receivers_per_bank = geom.num_blocks / num_dram_banks;

    // Per-tensor geometry (single-tensor path; see prefetcher_matmul_design.md §3).
    // Read shape from the tensor's logical (padded) shape so this works for both legacy
    // WIDTH_SHARDED (one shard per bank) and ND_SHARDED (num_shards = ring_size,
    // receiver-contiguous) layouts. The per-(ring_pos, block) tile mapping is
    // layout-mode-invariant; only the ring_pos -> (bank, recv_idx) formula differs.
    const auto* tensor_buffer = &source_tensor.mesh_buffer();
    const auto& padded_shape = source_tensor.padded_shape();
    TT_FATAL(
        padded_shape.rank() >= 2,
        "Validator: source tensor padded shape must be at least rank 2; got rank {}",
        padded_shape.rank());
    const auto& tile_spec = source_tensor.tensor_spec().tile();
    const auto tile_shape = tile_spec.get_tile_shape();
    const uint32_t tile_h = tile_shape[0];
    const uint32_t tile_w = tile_shape[1];
    const uint32_t K_elems = padded_shape[-2];
    const uint32_t N_elems = padded_shape[-1];
    TT_FATAL(
        K_elems % tile_h == 0 && N_elems % tile_w == 0,
        "Validator: tensor padded shape ({}, {}) must be tile-aligned (tile {}x{})",
        K_elems,
        N_elems,
        tile_h,
        tile_w);
    const uint32_t k_tiles = K_elems / tile_h;
    geom.total_n_tiles = N_elems / tile_w;
    TT_FATAL(
        k_tiles % geom.num_blocks == 0,
        "Validator: k_tiles ({}) must be divisible by num_blocks ({})",
        k_tiles,
        geom.num_blocks);
    const uint32_t ring_size = geom.num_blocks;
    TT_FATAL(
        geom.total_n_tiles % ring_size == 0,
        "Validator: total_n_tiles ({}) must be divisible by ring_size ({})",
        geom.total_n_tiles,
        ring_size);
    geom.n_per_recv_tiles = geom.total_n_tiles / ring_size;
    geom.k_block_w_tiles = k_tiles / geom.num_blocks;
    geom.dataformat = datatype_to_dataformat_converter(source_tensor.dtype());
    geom.page_bytes_per_recv = geom.k_block_w_tiles * geom.n_per_recv_tiles * tile_spec.get_tile_size(geom.dataformat);

    // Layout detection: ND_SHARDED tensors with `num_shards == ring_size` are the
    // receiver-contiguous DRAM-core layout. Under ROUND_ROBIN_1D shard distribution the natural
    // pairing is strided (bank b feeds ring positions b, b + num_senders, ...). Under
    // CONTIGUOUS_1D, bank b owns a contiguous run of shards, so it feeds the contiguous ring arc
    // b*R .. b*R+R-1 (same pairing as legacy WIDTH_SHARDED).
    const bool is_recv_contig =
        source_tensor.memory_config().memory_layout() == TensorMemoryLayout::ND_SHARDED &&
        tensor_buffer->device_local_config().sharding_args.buffer_distribution_spec().has_value() &&
        tensor_buffer->device_local_config().sharding_args.buffer_distribution_spec()->num_shards() == ring_size;
    const bool is_shard_contiguous_recv_contig =
        is_recv_contig &&
        tensor_buffer->device_local_config().sharding_args.buffer_distribution_spec()->shard_distribution_strategy() ==
            ShardDistributionStrategy::CONTIGUOUS_1D;
    const bool strided_pairing = is_recv_contig && !is_shard_contiguous_recv_contig;

    // Per-receiver plan.
    for (const auto& [bank_id, receivers] : plan.bank_receivers) {
        TT_FATAL(
            receivers.size() == receivers_per_bank,
            "Validator: bank {} has {} receivers, but every bank needs receivers_per_bank {}",
            bank_id,
            receivers.size(),
            receivers_per_bank);
        for (uint32_t bank_local_recv = 0; bank_local_recv < receivers.size(); ++bank_local_recv) {
            const uint32_t ring_pos = strided_pairing ? (bank_id + bank_local_recv * num_dram_banks)
                                                      : (bank_id * receivers_per_bank + bank_local_recv);
            geom.receivers.push_back(ValidatorReceiverPlan{
                .core = receivers[bank_local_recv],
                .bank_id = bank_id,
                .bank_local_recv = bank_local_recv,
                .ring_pos = ring_pos});
        }
    }
    return geom;
}

// The groups of a grouped weight (dim -3 of its shape counts them, 1 for an ungrouped weight) the pipe
// validator expects, in delivery order, one entry per delivered group, as its kernel takes them. `groups`
// lists them as the prefetcher delivers them: ascending for a mask selector, the selector's own order for an
// index list, which may repeat a group. Empty means every group, ascending.
std::vector<uint32_t> select_validated_groups(const ttnn::Tensor& source_tensor, const std::vector<uint32_t>& groups) {
    const auto& shape = source_tensor.padded_shape();
    const uint32_t num_groups = shape.rank() >= 3 ? shape[-3] : 1;
    if (groups.empty()) {
        std::vector<uint32_t> every_group(num_groups);
        std::iota(every_group.begin(), every_group.end(), 0u);
        return every_group;
    }
    // A group selector names at most 256 groups (the Tensor prefetcher's selector scratch), so no request
    // delivers a longer list; the validator would wait for blocks that never arrive.
    constexpr size_t kMaxListedGroups = 256;
    TT_FATAL(
        groups.size() <= kMaxListedGroups,
        "Validator: the pipe validator follows at most {} delivered groups, got {}",
        kMaxListedGroups,
        groups.size());
    for (size_t k = 0; k < groups.size(); ++k) {
        TT_FATAL(
            groups[k] < num_groups,
            "Validator: groups must be group indices below the weight's {} groups; entry {} is {}",
            num_groups,
            k,
            groups[k]);
    }
    return groups;
}

// Physical block the receiver at `ring_pos` expects at FIFO position 0 under streaming:
// rotation[ring_pos] when a rotation was supplied (it must be the one queued to the prefetcher),
// else ring_pos for the identity (natural topology) order. Ignored by the kernel when not
// streaming.
uint32_t lead_block_for(const std::vector<uint32_t>& rotation, uint32_t ring_pos) {
    if (rotation.empty()) {
        return ring_pos;
    }
    TT_FATAL(
        ring_pos < rotation.size(),
        "Validator rotation has {} entries but ring_pos {} indexes past it",
        rotation.size(),
        ring_pos);
    return rotation[ring_pos];
}
}  // namespace

tt::tt_metal::distributed::MeshWorkload make_tensor_prefetcher_pipe_validator_workload(
    tt::tt_metal::distributed::MeshDevice* mesh_device,
    const ttnn::Tensor& source_tensor,
    uint32_t num_layers,
    uint32_t print_stride,
    const std::vector<std::shared_ptr<tt::tt_metal::experimental::PrefetcherPipe>>& prefetcher_pipes,
    const std::vector<std::pair<uint32_t, CoreRangeSet>>& bank_to_receivers,
    bool streaming,
    const std::vector<uint32_t>& rotation,
    const std::vector<uint32_t>& groups,
    uint32_t compare_word_stride) {
    using namespace tt::tt_metal;

    TT_FATAL(!prefetcher_pipes.empty(), "prefetcher_pipes must hold at least one pipe");
    TT_FATAL(num_layers > 0, "num_layers must be > 0");
    TT_FATAL(compare_word_stride > 0, "compare_word_stride must be > 0");
    Buffer* tensor_buffer = source_tensor.buffer();
    TT_FATAL(tensor_buffer != nullptr, "source_tensor must be on device");
    TT_FATAL(tensor_buffer->is_dram(), "source_tensor must be a DRAM buffer");

    const CoreRangeSet receiver_cores =
        metal_exp::GetPrefetcherPipeReceiverCores(ttnn::prefetcher_pipe_refs(prefetcher_pipes));
    TT_FATAL(receiver_cores.num_cores() > 0, "The PrefetcherPipes have no receiver cores");

    // Slab order comes from the plan the pipes were created from, so the pipes may be passed in
    // any order.
    CoreRangeSet planned_receivers;
    for (const auto& [_bank_id, receivers] : bank_to_receivers) {
        planned_receivers = planned_receivers.merge(receivers);
    }
    TT_FATAL(
        planned_receivers.num_cores() == receiver_cores.num_cores() &&
            planned_receivers.intersection(receiver_cores).num_cores() == receiver_cores.num_cores(),
        "bank_to_receivers covers receivers {}, but the PrefetcherPipes' receivers are {}; pass the bank_to_receivers "
        "the pipes were created from",
        planned_receivers.str(),
        receiver_cores.str());
    const ValidatorGeometry geom = compute_validator_geometry(
        source_tensor,
        bank_plan_from_bank_to_receivers(bank_to_receivers, static_cast<uint32_t>(prefetcher_pipes.size())));

    std::vector<metal_exp::PrefetcherPipeParamName> names;
    std::vector<metal_exp::PrefetcherPipeParameter> parameters;
    ProgramRunArgs run_args;
    for (size_t i = 0; i < prefetcher_pipes.size(); ++i) {
        metal_exp::PrefetcherPipeParamName name{fmt::format("pipe_{}", i)};
        names.push_back(name);
        parameters.push_back(
            {.unique_id = name,
             .receivers = prefetcher_pipes[i]->receiver_cores(),
             .ring_size = prefetcher_pipes[i]->ring_size(),
             .entry_size = geom.page_bytes_per_recv});
        run_args.advanced_options.prefetcher_pipe_args.emplace(
            name, metal_exp::PrefetcherPipeArgument{*prefetcher_pipes[i]});
    }
    const TensorParamName source_name{"source_tensor"};
    const ScratchpadSpecName scratch_name{"expected"};
    KernelSpec receiver{
        .unique_id = KernelSpecName{"receiver"},
        .source =
            std::filesystem::path{"tests/tt_metal/tt_metal/test_kernels/misc/prefetcher_pipe_validator_receiver.cpp"}};
    receiver.tensor_bindings = {{.tensor_parameter_name = source_name, .accessor_name = "source_tensor"}};
    receiver.scratchpad_bindings = {{.scratchpad_spec_name = scratch_name, .accessor_name = "expected"}};
    receiver.advanced_options.prefetcher_pipe_bindings = {{.pipe_parameter_names = names, .accessor_name = "in"}};
    const std::vector<uint32_t> listed_groups = select_validated_groups(source_tensor, groups);
    receiver.compile_time_args = {
        {"num_layers", num_layers},
        {"num_blocks", geom.num_blocks},
        {"print_stride", print_stride},
        {"streaming", streaming ? 1u : 0u},
        {"compare_word_stride", compare_word_stride}};
    receiver.compile_time_array_args = {{"listed_groups", listed_groups}};
    receiver.runtime_arg_schema.runtime_arg_names = {
        "bank_id",
        "recv_idx_in_bank",
        "k_block_w_tiles",
        "total_n_tiles",
        "n_per_recv_tiles",
        "n_col_start",
        "lead_block"};
    receiver.hw_config = DataMovementHardwareConfig{
        .config_1xx =
            DataMovementHardwareConfig::DataMovement1XXConfig{
                .processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0},
        .config_2xx = DataMovementHardwareConfig::DataMovement2XXConfig{}};
    ProgramSpec spec{
        .name = "tensor_prefetcher_pipe_validator",
        .kernels = {std::move(receiver)},
        .scratchpads = {{.unique_id = scratch_name, .size_per_node = geom.page_bytes_per_recv}},
        .tensor_parameters = {{.unique_id = source_name, .spec = source_tensor.tensor_spec()}},
        .work_units =
            {{.name = "receiver_wu", .kernels = {KernelSpecName{"receiver"}}, .target_nodes = receiver_cores}},
        .advanced_options = {.prefetcher_pipe_parameters = std::move(parameters)}};
    Program program(*mesh_device, spec);

    ProgramRunArgs::KernelRunArgs kernel_args{.kernel = KernelSpecName{"receiver"}};
    for (const auto& plan : geom.receivers) {
        AddRuntimeArgsForNode(
            kernel_args.runtime_arg_values,
            plan.core,
            {{"bank_id", plan.bank_id},
             {"recv_idx_in_bank", plan.bank_local_recv},
             {"k_block_w_tiles", geom.k_block_w_tiles},
             {"total_n_tiles", geom.total_n_tiles},
             {"n_per_recv_tiles", geom.n_per_recv_tiles},
             {"n_col_start", plan.ring_pos * geom.n_per_recv_tiles},
             {"lead_block", lead_block_for(rotation, plan.ring_pos)}});
    }
    run_args.kernel_run_args.push_back(std::move(kernel_args));
    run_args.tensor_args.emplace(source_name, TensorArgument{source_tensor.mesh_tensor()});
    program.set_program_run_args(run_args);

    tt::tt_metal::distributed::MeshWorkload workload;
    workload.add_program(tt::tt_metal::distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
    return workload;
}

void test_tensor_prefetcher_pipe_validator(
    tt::tt_metal::distributed::MeshDevice* mesh_device,
    const ttnn::Tensor& source_tensor,
    uint32_t num_layers,
    uint32_t print_stride,
    const std::vector<std::shared_ptr<tt::tt_metal::experimental::PrefetcherPipe>>& prefetcher_pipes,
    const std::vector<std::pair<uint32_t, CoreRangeSet>>& bank_to_receivers,
    bool streaming,
    const std::vector<uint32_t>& rotation,
    const std::vector<uint32_t>& groups,
    uint32_t compare_word_stride) {
    tt::tt_metal::distributed::MeshWorkload workload = make_tensor_prefetcher_pipe_validator_workload(
        mesh_device,
        source_tensor,
        num_layers,
        print_stride,
        prefetcher_pipes,
        bank_to_receivers,
        streaming,
        rotation,
        groups,
        compare_word_stride);
    tt::tt_metal::distributed::EnqueueMeshWorkload(
        ttnn::core::current_mesh_command_queue(*mesh_device), workload, /*blocking=*/false);
    tt::tt_metal::distributed::Finish(ttnn::core::current_mesh_command_queue(*mesh_device));
}

}  // namespace ttnn::operations::experimental::test
