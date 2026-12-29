// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "dram_prefetcher_consumer.hpp"

#include "ttnn/mesh_device_operation_adapter.hpp"
#include "ttnn/prefetcher_pipe.hpp"
#include "ttnn/operations/experimental/tensor_prefetcher/tensor_prefetcher.hpp"

#include <filesystem>

#include <tt_stl/assert.hpp>
#include <tt_stl/reflection.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

namespace ttnn::operations::experimental::test {

namespace metal_exp = tt::tt_metal::experimental;

namespace {
constexpr uint32_t kRemoteCBId = 31;

// Pipe i's parameter.
metal_exp::PrefetcherPipeParamName pipe_param_name(size_t i) {
    return metal_exp::PrefetcherPipeParamName{fmt::format("pipe_{}", i)};
}
}  // namespace

void DramPrefetcherConsumerDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& /*tensor_args*/) {
    TT_FATAL(attrs.mesh_device != nullptr, "mesh_device required");
    TT_FATAL(attrs.num_iters > 0, "num_iters must be > 0");
    TT_FATAL(attrs.page_size_bytes > 0, "page_size_bytes must be > 0");
    TT_FATAL(
        attrs.global_cb.has_value() != !attrs.prefetcher_pipes.empty(),
        "Supply exactly one delivery target: global_cb={} prefetcher_pipes={} pipes",
        attrs.global_cb.has_value(),
        attrs.prefetcher_pipes.size());
    if (attrs.global_cb.has_value()) {
        TT_FATAL(attrs.global_cb->receiver_cores().num_cores() > 0, "GCB has no receiver cores");
    } else {
        TT_FATAL(
            metal_exp::GetPrefetcherPipeReceiverCores(ttnn::prefetcher_pipe_refs(attrs.prefetcher_pipes)).num_cores() >
                0,
            "The PrefetcherPipes have no receiver cores");
    }
}

void DramPrefetcherConsumerDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {}

DramPrefetcherConsumerDeviceOperation::spec_return_value_t DramPrefetcherConsumerDeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t&) {
    return std::vector<tt::tt_metal::TensorSpec>{};
}

DramPrefetcherConsumerDeviceOperation::tensor_return_value_t
DramPrefetcherConsumerDeviceOperation::create_output_tensors(const operation_attributes_t&, const tensor_args_t&) {
    return std::vector<ttnn::Tensor>{};
}

ttsl::hash::hash_t DramPrefetcherConsumerDeviceOperation::compute_program_hash(
    const operation_attributes_t& attrs, const tensor_args_t& /*tensor_args*/) {
    // Hash whichever target is set by what the program bakes in from it: its config and ring addresses
    // and its geometry. A pipe reflects exactly that, so a pipe re-carved in place of one hits that
    // pipe's program, which override_runtime_arguments rebinds; a GCB has no rebind, so it also hashes
    // its addresses. The unset target contributes an empty list, which is what keeps the two transports
    // from colliding.
    for (const auto& pipe : attrs.prefetcher_pipes) {
        TT_FATAL(pipe != nullptr, "prefetcher_pipes contains a null pipe");
    }
    return ttsl::hash::hash_objects_with_default_seed(
        ttsl::hash::type_hash<DramPrefetcherConsumerDeviceOperation>,
        attrs.num_iters,
        attrs.page_size_bytes,
        attrs.hold_cycles,
        // The receiver cores and CB size come from the GCB's structure, and the remote CB bakes both of its
        // addresses, so a GCB reallocated at the same config address with another shape must still miss.
        attrs.global_cb.has_value() ? std::hash<tt::tt_metal::experimental::GlobalCircularBuffer>{}(*attrs.global_cb)
                                    : std::size_t{0},
        attrs.global_cb.has_value() ? static_cast<uint64_t>(attrs.global_cb->buffer_address()) : 0ull,
        attrs.global_cb.has_value() ? static_cast<uint64_t>(attrs.global_cb->config_address()) : 0ull,
        attrs.prefetcher_pipes);
}

ttnn::device_operation::CachedProgram<DramPrefetcherConsumerDeviceOperation::ProgramFactory::shared_variables_t>
DramPrefetcherConsumerDeviceOperation::ProgramFactory::create_at(
    const operation_attributes_t& operation_attributes,
    const ttnn::MeshCoordinate& /*mesh_coordinate*/,
    const tensor_args_t& /*tensor_args*/,
    tensor_return_value_t& /*tensor_return_value*/) {
    using namespace tt::tt_metal;

    Program program = CreateProgram(*operation_attributes.mesh_device);

    if (!operation_attributes.prefetcher_pipes.empty()) {
        const auto& pipes = operation_attributes.prefetcher_pipes;
        const CoreRangeSet receiver_cores =
            metal_exp::GetPrefetcherPipeReceiverCores(ttnn::prefetcher_pipe_refs(pipes));
        std::vector<metal_exp::PrefetcherPipeParamName> names;
        std::vector<metal_exp::PrefetcherPipeParameter> parameters;
        ProgramRunArgs run_args;
        for (size_t i = 0; i < pipes.size(); ++i) {
            const metal_exp::PrefetcherPipeParamName name = pipe_param_name(i);
            names.push_back(name);
            parameters.push_back(
                {.unique_id = name,
                 .receivers = pipes[i]->receiver_cores(),
                 .ring_size = pipes[i]->ring_size(),
                 .entry_size = operation_attributes.page_size_bytes});
            run_args.advanced_options.prefetcher_pipe_args.emplace(name, metal_exp::PrefetcherPipeArgument{*pipes[i]});
        }
        KernelSpec receiver{
            .unique_id = KernelSpecName{"receiver"},
            .source = std::filesystem::path{
                "tests/tt_metal/tt_metal/test_kernels/misc/prefetcher_pipe_bench_discard_receiver.cpp"}};
        receiver.advanced_options.prefetcher_pipe_bindings = {{.pipe_parameter_names = names, .accessor_name = "in"}};
        receiver.compile_time_args = {
            {"num_iters", operation_attributes.num_iters}, {"hold_cycles", operation_attributes.hold_cycles}};
        receiver.hw_config = DataMovementHardwareConfig{
            .config_1xx = DataMovementHardwareConfig::DataMovement1XXConfig{
                .processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0}};
        ProgramSpec spec{
            .name = "dram_prefetcher_pipe_consumer",
            .kernels = {std::move(receiver)},
            .work_units =
                {{.name = "receiver_wu", .kernels = {KernelSpecName{"receiver"}}, .target_nodes = receiver_cores}},
            .advanced_options = {.prefetcher_pipe_parameters = std::move(parameters)}};
        program = tt::tt_metal::Program(*operation_attributes.mesh_device, spec);
        program.set_program_run_args(run_args);
        return {std::move(program), shared_variables_t{}};
    }

    const auto& global_cb = operation_attributes.global_cb.value();
    const CoreRangeSet receiver_cores = global_cb.receiver_cores();

    // Configure the receiver-side CB. set_page_size matches what the sender resizes the CB to
    // (in_block_w_tiles * n_tiles_per_recv * tile_bytes); receiver wait_front/pop_front operate
    // in units of this page size.
    CircularBufferConfig cb_config(operation_attributes.page_size_bytes);
    cb_config.remote_index(kRemoteCBId)
        .set_page_size(operation_attributes.page_size_bytes)
        .set_data_format(tt::DataFormat::Float16_b);
    tt::tt_metal::experimental::CreateCircularBuffer(program, receiver_cores, cb_config, global_cb);

    const std::vector<uint32_t> compile_args = {kRemoteCBId, operation_attributes.num_iters};
    CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/misc/gcb_bench_discard_receiver.cpp",
        receiver_cores,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = compile_args});

    return {std::move(program), shared_variables_t{}};
}

void DramPrefetcherConsumerDeviceOperation::ProgramFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached_workload,
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& /*tensor_args*/,
    tensor_return_value_t& /*tensor_return_value*/) {
    // Every other arg is compile-time. The hit may bring pipes re-carved in place of the program's, and
    // supplying the pipes rebinds the program to them (a no-op for the pipes it already holds).
    if (operation_attributes.prefetcher_pipes.empty()) {
        return;
    }
    tt::tt_metal::ProgramRunArgs run_args;
    for (size_t i = 0; i < operation_attributes.prefetcher_pipes.size(); ++i) {
        run_args.advanced_options.prefetcher_pipe_args.emplace(
            pipe_param_name(i), metal_exp::PrefetcherPipeArgument{*operation_attributes.prefetcher_pipes[i]});
    }
    const tt::tt_metal::ValidationMode validation = ttnn::device_operation::program_args_validation_mode();
    for (auto& [coordinate_range, program] : cached_workload.workload.get_programs()) {
        program.update_program_run_args(run_args, validation);
    }
}

void test_dram_prefetcher_consumer(
    tt::tt_metal::distributed::MeshDevice* mesh_device,
    uint32_t num_iters,
    uint32_t page_size_bytes,
    const tt::tt_metal::experimental::GlobalCircularBuffer& global_cb) {
    using OperationType = DramPrefetcherConsumerDeviceOperation;
    OperationType::operation_attributes_t attrs{
        .num_iters = num_iters,
        .page_size_bytes = page_size_bytes,
        .global_cb = global_cb,
        .mesh_device = mesh_device,
    };
    OperationType::tensor_args_t tensor_args{};
    ttnn::device_operation::launch<OperationType>(attrs, tensor_args);
}

void test_tensor_prefetcher_pipe_consumer(
    tt::tt_metal::distributed::MeshDevice* mesh_device,
    uint32_t num_iters,
    uint32_t page_size_bytes,
    const std::vector<std::shared_ptr<tt::tt_metal::experimental::PrefetcherPipe>>& prefetcher_pipes,
    uint32_t hold_cycles) {
    using OperationType = DramPrefetcherConsumerDeviceOperation;
    OperationType::operation_attributes_t attrs{
        .num_iters = num_iters,
        .page_size_bytes = page_size_bytes,
        .prefetcher_pipes = prefetcher_pipes,
        .mesh_device = mesh_device,
        .hold_cycles = hold_cycles,
    };
    OperationType::tensor_args_t tensor_args{};
    ttnn::device_operation::launch<OperationType>(attrs, tensor_args);
}

}  // namespace ttnn::operations::experimental::test
