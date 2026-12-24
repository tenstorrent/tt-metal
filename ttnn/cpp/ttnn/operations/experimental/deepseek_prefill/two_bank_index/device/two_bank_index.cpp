// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/deepseek_prefill/two_bank_index/two_bank_index.hpp"
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include "ttnn/device_operation.hpp"

namespace ttnn::experimental {
namespace two_bank {
using namespace tt::tt_metal;

constexpr uint32_t window = 128;

void check_tensor(const Tensor& x, const Tensor& reference) {
    TT_FATAL(x.device() == reference.device() && x.buffer(), "Expected device tensors on the same mesh");
    TT_FATAL(x.dtype() == DataType::UINT32 && x.layout() == Layout::ROW_MAJOR, "Expected row-major uint32");
    TT_FATAL(x.memory_config() == DRAM_MEMORY_CONFIG, "Expected interleaved DRAM");
    TT_FATAL(x.logical_shape() == x.padded_shape(), "Expected unpadded tensors");
}

ProgramDescriptor row_program(
    const Tensor& reference,
    uint32_t rows,
    uint32_t bytes,
    KernelDescriptor k,
    std::initializer_list<const Tensor*> tensors) {
    const auto [n, cores, first, second, more, fewer] =
        split_work_to_cores(reference.device()->compute_with_storage_grid_size(), rows, true);
    k.source_type = KernelDescriptor::SourceType::FILE_PATH;
    k.core_ranges = cores;
    k.config = ReaderConfigDescriptor{};
    KernelDescriptor::RTArgList common;
    for (auto* t : tensors) {
        common.push_back(t->mesh_tensor());
    }
    k.emplace_common_runtime_args(common);
    uint32_t row = 0;
    for (auto* group : {&first, &second}) {
        const auto count = group == &first ? more : fewer;
        for (const auto& range : group->ranges()) {
            for (const auto& core : range) {
                KernelDescriptor::RTArgList args;
                args.push_back(row);
                args.push_back(count);
                k.emplace_runtime_args(core, args);
                row += count;
            }
        }
    }
    ProgramDescriptor desc;
    desc.cbs.push_back(CBDescriptor{
        .total_size = bytes,
        .core_ranges = cores,
        .format_descriptors = {
            {CBFormatDescriptor{.buffer_index = 0, .data_format = tt::DataFormat::RawUInt8, .page_size = 64}}}});
    desc.kernels.push_back(std::move(k));
    return desc;
}

struct Geometry {
    uint32_t rows, chunk, local, base;
};
struct Metadata {
    Tensor start, end, offsets;
};
struct Prepare {
    using operation_attributes_t = Geometry;
    using tensor_args_t = Metadata;
    using spec_return_value_t = std::array<TensorSpec, 3>;
    using topology_return_value_t = std::vector<TensorTopology>;
    using tensor_return_value_t = std::array<Tensor, 3>;
    struct Factory {
        static ProgramDescriptor create_descriptor(const Geometry& g, const Metadata& m, tensor_return_value_t& out) {
            KernelDescriptor k;
            k.kernel_source =
                "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/two_bank_index/device/kernels/"
                "prepare_two_bank_window.cpp";
            TensorAccessorArgs(m.start.mesh_tensor()).append_to(k.compile_time_args);
            k.named_compile_time_args = {
                {"chunk", g.chunk},
                {"local", g.local},
                {"base", g.base},
                {"window", window},
                {"stride", out[0].buffer()->aligned_page_size()}};
            return row_program(
                m.start,
                g.rows,
                // Three aligned metadata pages, the packed row, and alignment slack.
                5 * 64 + window * 4,
                std::move(k),
                {&m.start, &m.end, &m.offsets, &out[0], &out[1], &out[2]});
        }
    };
    using program_factory_t = std::variant<Factory>;
    static void validate_on_program_cache_miss(const Geometry&, const Metadata& m) {
        for (const auto* x : {&m.start, &m.end, &m.offsets}) {
            check_tensor(*x, m.start);
        }
        TT_FATAL(
            m.start.logical_volume() == 1 && m.end.logical_volume() == 1 &&
                m.offsets.logical_shape() == Shape({1, 1, 1, 2}),
            "Expected scalar bounds and a pair of per-chip offsets");
    }
    static spec_return_value_t compute_output_specs(const Geometry& g, const Metadata& m) {
        TT_FATAL(g.chunk >= window && g.local && g.chunk % g.local == 0, "Invalid chunk or SP shard size");
        TT_FATAL(
            g.base >= g.chunk && g.base % g.chunk == 0 && uint64_t{g.base} + 2ull * g.chunk <= UINT32_MAX,
            "Expected a positive chunk-aligned base with room for two workspace chunks");
        TT_FATAL(g.rows && g.rows <= g.local && g.local % g.rows == 0, "Invalid query row count");
        return {
            TensorSpec(Shape({1, 1, g.rows, window + 1}), m.offsets.tensor_spec().tensor_layout()),
            m.start.tensor_spec(),
            m.end.tensor_spec()};
    }
    static topology_return_value_t compute_output_topologies(const Geometry&, const Metadata& m) {
        return {m.offsets.tensor_topology(), m.start.tensor_topology(), m.end.tensor_topology()};
    }
    static tensor_return_value_t create_output_tensors(const Geometry& g, const Metadata& m) {
        const auto specs = compute_output_specs(g, m);
        auto* mesh = m.start.device();
        return {
            create_device_tensor(specs[0], mesh),
            create_device_tensor(specs[1], mesh),
            create_device_tensor(specs[2], mesh)};
    }
};

struct MergeInputs {
    Tensor window_rows, topk;
};
struct Merge {
    struct Params {};
    using operation_attributes_t = Params;
    using tensor_args_t = MergeInputs;
    using spec_return_value_t = TensorSpec;
    using topology_return_value_t = std::vector<TensorTopology>;
    using tensor_return_value_t = Tensor;
    struct Factory {
        static ProgramDescriptor create_descriptor(const Params&, const MergeInputs& m, Tensor& out) {
            KernelDescriptor k;
            k.kernel_source =
                "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/two_bank_index/device/kernels/"
                "build_two_bank_indices.cpp";
            TensorAccessorArgs(m.topk.mesh_tensor()).append_to(k.compile_time_args);
            const uint32_t topk = m.topk.logical_shape()[3];
            k.named_compile_time_args = {
                {"window", window}, {"topk", topk}, {"stride", m.window_rows.buffer()->aligned_page_size()}};
            // One aligned output row, one length word, and alignment slack.
            return row_program(
                m.topk,
                m.topk.logical_shape()[2],
                (topk + window) * 4 + 128,
                std::move(k),
                {&m.window_rows, &m.topk, &out});
        }
    };
    using program_factory_t = std::variant<Factory>;
    static void validate_on_program_cache_miss(const Params&, const MergeInputs& m) {
        check_tensor(m.window_rows, m.topk);
        check_tensor(m.topk, m.topk);
    }
    static TensorSpec compute_output_specs(const Params&, const MergeInputs& m) {
        const auto& shape = m.topk.logical_shape();
        TT_FATAL(
            shape.rank() == 4 && shape[0] == 1 && shape[1] == 1 && shape[2] && shape[3] >= window && shape[3] <= 8192 &&
                shape[3] % 32 == 0,
            "Expected [1,1,rows,k] with 32-aligned k in [128,8192]");
        TT_FATAL(
            m.window_rows.logical_shape() == Shape({1, 1, shape[2], window + 1}),
            "Expected 128 IDs and one valid length per query");
        return TensorSpec(Shape({1, 1, shape[2], window + shape[3]}), m.topk.tensor_spec().tensor_layout());
    }
    static topology_return_value_t compute_output_topologies(const Params&, const MergeInputs& m) {
        // Window IDs vary by chip even when the top-k set is replicated.
        return {m.window_rows.tensor_topology()};
    }
    static Tensor create_output_tensors(const Params& p, const MergeInputs& m) {
        return create_device_tensor(compute_output_specs(p, m), m.topk.device());
    }
};
}  // namespace two_bank

std::array<Tensor, 3> prepare_two_bank_window(
    const Tensor& start,
    const Tensor& end,
    const Tensor& offsets,
    uint32_t rows,
    uint32_t chunk,
    uint32_t local,
    uint32_t base) {
    return ttnn::device_operation::launch<two_bank::Prepare>(
        two_bank::Geometry{rows, chunk, local, base}, two_bank::Metadata{start, end, offsets});
}

Tensor build_two_bank_indices(const Tensor& window_rows, const Tensor& topk) {
    return ttnn::device_operation::launch<two_bank::Merge>(
        two_bank::Merge::Params{}, two_bank::MergeInputs{window_rows, topk});
}
}  // namespace ttnn::experimental
