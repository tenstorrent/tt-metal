// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "residual_mix.hpp"

#include <bit>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::experimental {
namespace {
using namespace tt::tt_metal;
using Weights = std::array<float, 3>;
using Outputs = std::vector<Tensor>;

struct ResidualMix {
    struct operation_attributes_t {
        Weights first;
        std::optional<Weights> second;
        MemoryConfig memory;
        std::optional<Weights> read;
    };
    struct tensor_args_t {
        Tensor streams;
        std::optional<Tensor> update;
    };
    using spec_return_value_t = std::vector<TensorSpec>;
    using tensor_return_value_t = Outputs;

    // The coefficients vary by layer. Rebind every active triple on a program cache hit.
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& a, const tensor_args_t& in) {
        return tt::tt_metal::operation::hash_operation<ResidualMix>(
            a.second.has_value(), a.read.has_value(), a.memory, in);
    }
    static void validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& in) {
        const auto check = [&](const Tensor& tensor, uint32_t planes) {
            const auto& shape = tensor.logical_shape();
            TT_FATAL(
                tensor.storage_type() == StorageType::DEVICE && tensor.device() == in.streams.device() &&
                    tensor.dtype() == DataType::BFLOAT16 && tensor.layout() == Layout::TILE &&
                    tensor.tensor_spec().tile() == Tile() &&
                    (tensor.memory_config() == ttnn::DRAM_MEMORY_CONFIG ||
                     tensor.memory_config() == ttnn::L1_MEMORY_CONFIG),
                "residual_mix: expected tiled BF16 in interleaved DRAM or L1 on the same device");
            TT_FATAL(
                shape.rank() == 4 && shape[0] == 1 && shape[1] == planes && shape[2] > 0 && shape[3] > 0 &&
                    shape == tensor.padded_shape() && shape[2] == in.streams.logical_shape()[2] &&
                    shape[3] == in.streams.logical_shape()[3],
                "residual_mix: expected unpadded [1, {}, T, D] with matching T and D",
                planes);
        };
        check(in.streams, 3);
        TT_FATAL(in.streams.device()->arch() == tt::ARCH::BLACKHOLE, "residual_mix requires Blackhole");
        TT_FATAL(!a.read || in.update, "residual_mix: read_coefficients requires an update");
        if (in.update) {
            TT_FATAL(a.second.has_value(), "residual_mix: second_coefficients required for an update");
            check(*in.update, 1);
        }
        TT_FATAL(
            a.memory == ttnn::DRAM_MEMORY_CONFIG || a.memory == ttnn::L1_MEMORY_CONFIG,
            "residual_mix: expected interleaved DRAM or L1 output");
    }

    static spec_return_value_t compute_output_specs(const operation_attributes_t& a, const tensor_args_t& in) {
        auto shape = in.streams.logical_shape();
        shape[1] = in.update ? 3 : 1;
        spec_return_value_t specs(
            a.second && !in.update ? 2 : 1,
            TensorSpec(shape, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), a.memory)));
        if (a.read) {
            shape[1] = 1;
            specs.emplace_back(
                shape, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), ttnn::L1_MEMORY_CONFIG));
        }
        return specs;
    }
    static Outputs create_output_tensors(const operation_attributes_t& a, const tensor_args_t& in) {
        Outputs outputs;
        for (const auto& spec : compute_output_specs(a, in)) {
            outputs.push_back(create_device_tensor(spec, in.streams.device(), in.streams.tensor_topology()));
        }
        return outputs;
    }

    struct ProgramFactory {
        inline static const KernelSpecName READER{"reader"};
        inline static const KernelSpecName WRITER{"writer"};
        inline static const KernelSpecName COMPUTE{"compute"};
        inline static const TensorParamName STREAMS{"streams"};
        inline static const TensorParamName OUT{"out"};
        inline static const TensorParamName UPDATE{"update"};
        inline static const TensorParamName SHORTCUT{"shortcut"};
        inline static const DFBSpecName SRC{"src"};
        inline static const DFBSpecName DST{"dst"};

        static ProgramRunArgs override_runtime_arguments(
            const operation_attributes_t& a,
            const tensor_args_t& in,
            Outputs& out,
            const std::optional<ttnn::MeshCoordinate>& = std::nullopt) {
            ProgramRunArgs run;
            run.tensor_args = {{STREAMS, in.streams.mesh_tensor()}, {OUT, out.front().mesh_tensor()}};
            if (in.update) {
                run.tensor_args.insert({UPDATE, in.update->mesh_tensor()});
            }
            if (out.size() == 2) {
                run.tensor_args.insert({SHORTCUT, out.back().mesh_tensor()});
            }
            KernelRunArgs compute{.kernel = COMPUTE};
            for (uint32_t i = 0; i < 3; ++i) {
                compute.common_runtime_arg_values.insert(
                    {std::string(1, "abc"[i]), std::bit_cast<uint32_t>(a.first[i])});
                if (a.second) {
                    compute.common_runtime_arg_values.insert(
                        {std::string(1, "uvw"[i]), std::bit_cast<uint32_t>((*a.second)[i])});
                }
                if (a.read) {
                    compute.common_runtime_arg_values.insert(
                        {std::string(1, "xyz"[i]), std::bit_cast<uint32_t>((*a.read)[i])});
                }
            }
            run.kernel_run_args = {
                KernelRunArgs{.kernel = READER}, std::move(compute), KernelRunArgs{.kernel = WRITER}};
            return run;
        }

        static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
            const operation_attributes_t& a, const tensor_args_t& in, Outputs& out) {
            const auto& h = in.streams;
            const uint32_t tiles = h.physical_volume() / (3 * tt::constants::TILE_HW);
            auto [count, cores, group1, group2, n1, n2] =
                split_work_to_cores(h.device()->compute_with_storage_grid_size(), tiles, true);
            const bool write = in.update.has_value();
            const bool shortcut = out.size() == 2 && !write;
            const uint32_t reads = write ? 4 : 3;
            const uint32_t writes = (write ? 3 : 1) + (out.size() == 2);
            ProgramSpec spec;
            spec.name = "residual_mix";
            spec.work_units = {{.name = "mix", .kernels = {READER, COMPUTE, WRITER}, .target_nodes = cores}};
            constexpr uint32_t bytes = tt::tile_size(tt::DataFormat::Float16_b);
            spec.dataflow_buffers = {
                {.unique_id = SRC,
                 .entry_size = bytes,
                 .num_entries = 3 * reads,
                 .data_format_metadata = tt::DataFormat::Float16_b},
                {.unique_id = DST,
                 .entry_size = bytes,
                 .num_entries = 3 * writes,
                 .data_format_metadata = tt::DataFormat::Float16_b}};
            KernelSpec::CompilerOptions options;
            options.defines = {{"PLANE_TILES", std::to_string(tiles)}, {"TILE_STRIDE", std::to_string(count)}};
            options.defines.insert({"MIX_OUTPUT_TILES", std::to_string(writes)});
            if (write) {
                options.defines.insert({"WRITER", "1"});
            }
            if (shortcut) {
                options.defines.insert({"SHORTCUT", "1"});
            }
            if (a.read) {
                options.defines.insert({"READ_UPDATED", "1"});
            }
            const std::filesystem::path dir =
                "ttnn/cpp/ttnn/operations/experimental/transformer/residual_mix/device/kernels";
            KernelSpec reader{
                .unique_id = READER,
                .source = dir / "reader.cpp",
                .compiler_options = options,
                .dfb_bindings = {ProducerOf(SRC, "src")},
                .tensor_bindings = {{STREAMS, "streams"}},
                .runtime_arg_schema = {.runtime_arg_names = {"count", "start"}},
                .hw_config = ttnn::create_reader_datamovement_config()};
            KernelSpec writer{
                .unique_id = WRITER,
                .source = dir / "writer.cpp",
                .compiler_options = options,
                .dfb_bindings = {ConsumerOf(DST, "dst")},
                .tensor_bindings = {{OUT, "out"}},
                .runtime_arg_schema = {.runtime_arg_names = {"count", "start"}},
                .hw_config = ttnn::create_writer_datamovement_config()};
            if (write) {
                reader.tensor_bindings.push_back({UPDATE, "update"});
            }
            if (out.size() == 2) {
                writer.tensor_bindings.push_back({SHORTCUT, "shortcut"});
            }
            KernelSpec compute{
                .unique_id = COMPUTE,
                .source = dir / "compute.cpp",
                .compiler_options = options,
                .dfb_bindings = {ConsumerOf(SRC, "src"), ProducerOf(DST, "dst")},
                .runtime_arg_schema = {.runtime_arg_names = {"count"}, .common_runtime_arg_names = {"a", "b", "c"}},
                .hw_config = ComputeHardwareConfig{
                    .fpu_math_fidelity = MathFidelity::HiFi4,
                    .sfpu_precision_mode = Precision::Precise,
                    .enable_32_bit_dest = true}};
            auto& coefficients = compute.runtime_arg_schema.common_runtime_arg_names;
            if (a.second) {
                coefficients.insert(coefficients.end(), {"u", "v", "w"});
            }
            if (a.read) {
                coefficients.insert(coefficients.end(), {"x", "y", "z"});
            }
            spec.kernels = {std::move(reader), std::move(compute), std::move(writer)};
            auto run = override_runtime_arguments(a, in, out);
            for (const auto& [name, tensor] : run.tensor_args) {
                spec.tensor_parameters.push_back({.unique_id = name, .spec = std::get<0>(tensor).get().tensor_spec()});
            }
            // Cyclic assignment spreads simultaneous reads across DRAM banks.
            uint32_t start = 0;
            for (const auto& core : corerange_to_cores(cores, count, true)) {
                const uint32_t n = group1.contains(core) ? n1 : n2;
                AddRuntimeArgsForNode(
                    run.kernel_run_args[0].runtime_arg_values, core, {{"count", n}, {"start", start}});
                AddRuntimeArgsForNode(run.kernel_run_args[1].runtime_arg_values, core, {{"count", n}});
                AddRuntimeArgsForNode(
                    run.kernel_run_args[2].runtime_arg_values, core, {{"count", n}, {"start", start}});
                ++start;
            }
            return {.spec = std::move(spec), .run_params = std::move(run)};
        }
    };
    using program_factory_t = std::variant<ProgramFactory>;
};
}  // namespace

std::vector<Tensor> residual_mix(
    const Tensor& streams,
    const std::array<float, 3>& coefficients,
    const std::optional<std::array<float, 3>>& second_coefficients,
    const std::optional<Tensor>& update,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<std::array<float, 3>>& read_coefficients) {
    return ttnn::device_operation::launch<ResidualMix>(
        {coefficients, second_coefficients, memory_config.value_or(ttnn::DRAM_MEMORY_CONFIG), read_coefficients},
        {streams, update});
}

}  // namespace ttnn::experimental
