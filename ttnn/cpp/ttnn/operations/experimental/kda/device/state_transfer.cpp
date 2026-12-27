// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "../state_transfer.hpp"

#include <algorithm>
#include <numeric>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::experimental::kda {
namespace {
using namespace tt::tt_metal;
using Outputs = std::vector<Tensor>;
constexpr uint32_t tile_bytes = tt::tile_size(tt::DataFormat::Float32);

struct StateTransfer {
    struct operation_attributes_t {
        uint32_t layer, layers, slot, start, end, chunk, updates;
        std::vector<uint32_t> order;
    };
    struct tensor_args_t {
        Tensor slab, history;
        std::optional<Tensor> metadata, carry, taps;
    };
    using spec_return_value_t = std::vector<TensorSpec>;
    using tensor_return_value_t = Outputs;

    // Slot, layer and scalar bounds are rebound on each invocation.
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& a, const tensor_args_t& in) {
        return tt::tt_metal::operation::hash_operation<StateTransfer>(a.layers, a.chunk, a.updates, a.order, in);
    }

    static void validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& in) {
        TT_FATAL(
            a.layers && a.layer < a.layers && a.slot < in.slab.logical_shape()[0] / a.layers,
            "KDA state slot or layer out of range");
        TT_FATAL(a.start <= a.end && a.end <= UINT32_MAX / a.updates, "KDA state bounds out of range");
    }

    static void validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& in) {
        auto check = [&](const Tensor& t, DataType type, Layout layout) {
            TT_FATAL(
                t.storage_type() == StorageType::DEVICE && t.device() == in.slab.device() && t.dtype() == type &&
                    t.layout() == layout && t.logical_shape() == t.padded_shape() &&
                    (layout != Layout::TILE || t.tensor_spec().tile() == Tile()),
                "KDA state requires unpadded device tensors with matching device, dtype and layout");
        };
        check(in.slab, DataType::FLOAT32, Layout::TILE);
        check(in.history, DataType::BFLOAT16, Layout::ROW_MAJOR);
        const auto& r = in.slab.logical_shape();
        const auto& c = in.history.logical_shape();
        TT_FATAL(
            a.layers && a.chunk && a.updates && a.chunk <= UINT32_MAX / a.updates && r.rank() == 4 && r[0] && r[1] &&
                r[2] && r[3] && r[0] % a.layers == 0 && c.rank() == 3 && c[0] == r[0] && c[1] && c[2] &&
                c[2] % 16 == 0 && c[2] <= tile_bytes / 2 && in.slab.memory_config().buffer_type() == BufferType::DRAM &&
                in.history.memory_config() == ttnn::DRAM_MEMORY_CONFIG,
            "KDA state expects [slots*layers,H,K,V] and [slots*layers,P,C] in DRAM with history pages of 32-4096 "
            "bytes");
        validate_on_program_cache_hit(a, in);
        if (!a.order.empty()) {
            TT_FATAL(a.order.size() == c[1], "KDA history page order needs one index per page");
            std::vector<bool> seen(c[1]);
            for (auto page : a.order) {
                TT_FATAL(page < c[1] && !seen[page], "KDA history page order must be a permutation");
                seen[page] = true;
            }
        }
        if (in.metadata) {
            check(*in.metadata, DataType::UINT32, Layout::ROW_MAJOR);
            TT_FATAL(
                in.metadata->logical_shape() == ttnn::Shape({1, 1, 1, 3}) && !in.metadata->is_sharded(),
                "KDA state metadata must be a single [slot, start, end] row");
        }
        if (in.carry) {
            check(*in.carry, DataType::FLOAT32, Layout::TILE);
            check(*in.taps, DataType::BFLOAT16, Layout::ROW_MAJOR);
            TT_FATAL(
                in.carry->logical_shape() == ttnn::Shape({1, r[1], r[2], r[3]}) &&
                    in.taps->logical_shape() == ttnn::Shape({1, c[1], c[2]}) && !in.carry->is_sharded() &&
                    !in.taps->is_sharded(),
                "KDA state carry and taps must match one slab entry");
        }
    }

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& in) {
        if (in.carry) {
            return {in.slab.tensor_spec(), in.history.tensor_spec()};
        }
        const auto entry = [](const Tensor& slab) {
            auto shape = slab.logical_shape();
            shape[0] = 1;
            return TensorSpec(shape, TensorLayout(slab.dtype(), PageConfig(slab.layout()), ttnn::DRAM_MEMORY_CONFIG));
        };
        const TensorSpec bound(
            ttnn::Shape({1}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), ttnn::DRAM_MEMORY_CONFIG));
        return {entry(in.history), entry(in.slab), bound, bound, bound, bound};
    }

    static Outputs create_output_tensors(const operation_attributes_t& a, const tensor_args_t& in) {
        if (in.carry) {
            return {in.slab, in.history};
        }
        Outputs out;
        for (const auto& spec : compute_output_specs(a, in)) {
            out.push_back(create_device_tensor(spec, in.slab.device()));
        }
        return out;
    }

    struct ProgramFactory {
        inline static const KernelSpecName COPY{"copy_state"};

        static ProgramRunArgs override_runtime_arguments(
            const operation_attributes_t& a,
            const tensor_args_t& in,
            Outputs& out,
            const std::optional<ttnn::MeshCoordinate>& = std::nullopt) {
            ProgramRunArgs run;
            run.kernel_run_args = {KernelRunArgs{
                .kernel = COPY,
                .common_runtime_arg_values = {
                    {"layer", a.layer}, {"slot", a.slot}, {"start", a.start}, {"end", a.end}}}};
            auto bind = [&](const char* name, const Tensor& t) {
                run.tensor_args.insert({TensorParamName{name}, t.mesh_tensor()});
            };
            bind("slab", in.slab);
            bind("history", in.history);
            if (in.metadata) {
                bind("metadata", *in.metadata);
            }
            if (in.carry) {
                bind("carry", *in.carry);
                bind("taps", *in.taps);
            } else {
                bind("taps", out[0]);
                bind("carry", out[1]);
                bind("conv_start", out[2]);
                bind("conv_end", out[3]);
                bind("scan_start", out[4]);
                bind("scan_end", out[5]);
            }
            return run;
        }

        static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
            const operation_attributes_t& a, const tensor_args_t& in, Outputs& out) {
            const auto& r = in.slab.logical_shape();
            const auto& c = in.history.logical_shape();
            const uint32_t tiles = in.slab.physical_volume() / r[0] / tt::constants::TILE_HW;
            const auto [workers, cores, g1, g2, n1, n2] =
                split_work_to_cores(in.slab.device()->compute_with_storage_grid_size(), tiles + c[1], true);
            auto order = a.order;
            if (order.empty()) {
                order.resize(c[1]);
                std::iota(order.begin(), order.end(), 0u);
            }
            const ScratchpadSpecName buffer{"buffer"};
            KernelSpec kernel{
                .unique_id = COPY,
                .source = "ttnn/cpp/ttnn/operations/experimental/kda/device/kernels/state_transfer.cpp",
                .scratchpad_bindings = {{buffer, "buffer"}},
                .compile_time_args =
                    {{"tiles", tiles},
                     {"pages", c[1]},
                     {"page_bytes", c[2] * 2},
                     {"workers", workers},
                     {"tile_bytes", tile_bytes},
                     {"layers", a.layers},
                     {"slots", r[0] / a.layers},
                     {"chunk", a.chunk},
                     {"updates", a.updates}},
                .compile_time_array_args = {{"order", order}},
                .runtime_arg_schema =
                    {.runtime_arg_names = {"index"}, .common_runtime_arg_names = {"layer", "slot", "start", "end"}},
                .hw_config = ttnn::create_reader_datamovement_config()};
            if (in.carry) {
                kernel.compiler_options.defines.insert({"STORE_STATE", "1"});
            }
            if (in.metadata) {
                kernel.compiler_options.defines.insert({"DEVICE_RECORD", "1"});
            }
            ProgramSpec spec;
            spec.name = in.carry ? "kda_store_state" : "kda_load_state";
            spec.scratchpads = {{.unique_id = buffer, .size_per_node = tile_bytes}};
            spec.work_units = {{.name = "transfer", .kernels = {COPY}, .target_nodes = cores}};
            auto run = override_runtime_arguments(a, in, out);
            for (const auto& [name, tensor] : run.tensor_args) {
                spec.tensor_parameters.push_back({.unique_id = name, .spec = std::get<0>(tensor).get().tensor_spec()});
                kernel.tensor_bindings.push_back({name, name.get()});
            }
            spec.kernels = {std::move(kernel)};
            uint32_t i = 0;
            for (const auto& core : corerange_to_cores(cores, workers, true)) {
                AddRuntimeArgsForNode(run.kernel_run_args.front().runtime_arg_values, core, {{"index", i++}});
            }
            return {.spec = std::move(spec), .run_params = std::move(run)};
        }
    };
    using program_factory_t = std::variant<ProgramFactory>;
};
}  // namespace

std::vector<Tensor> load_state(
    const Tensor& recurrent,
    const Tensor& convolution,
    uint32_t layer,
    uint32_t num_layers,
    uint32_t chunk_size,
    uint32_t slot,
    uint32_t start,
    uint32_t end,
    const std::optional<Tensor>& metadata,
    uint32_t updates_per_token,
    const std::vector<uint32_t>& history_page_order) {
    return ttnn::device_operation::launch<StateTransfer>(
        {layer, num_layers, slot, start, end, chunk_size, updates_per_token, history_page_order},
        {recurrent, convolution, metadata, std::nullopt, std::nullopt});
}

std::vector<Tensor> store_state(
    const Tensor& recurrent,
    const Tensor& convolution,
    const Tensor& carry,
    const Tensor& taps,
    uint32_t layer,
    uint32_t num_layers,
    uint32_t slot,
    const std::optional<Tensor>& metadata,
    const std::vector<uint32_t>& history_page_order) {
    return ttnn::device_operation::launch<StateTransfer>(
        {layer, num_layers, slot, 0, 0, 1, 1, history_page_order}, {recurrent, convolution, metadata, carry, taps});
}
}  // namespace ttnn::experimental::kda
