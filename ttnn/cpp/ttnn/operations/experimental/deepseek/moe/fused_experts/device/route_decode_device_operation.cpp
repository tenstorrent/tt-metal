// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "route_decode_device_operation.hpp"

#include <tt-metalium/constants.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>

namespace ttnn::operations::experimental::deepseek::moe::fused_experts {

namespace {

constexpr uint32_t kRouteParts = 8;         // K-parts per gate column
constexpr uint32_t kRoutingK = 6;           // persistent.h kFeHdrRoutingK
constexpr uint32_t kRoutingPageElems = 16;  // the output page: 16 uint16 (32 bytes)
constexpr uint32_t kRowTileBytes = 64;      // a 1x32 bf16 tile
constexpr char kKernelDir[] = "ttnn/cpp/ttnn/operations/experimental/deepseek/moe/fused_experts/device/kernels/route";

// Column c's K-part p on (c, kFirstPartRow + p) -- clear of the request op's sum cores on row 0, and the cores of
// route_decode_gate_cache's L1 gate -- its reducer on (c, kFirstPartRow + kRouteParts), the merge on (grid.x - 1, 0)
// (row 0: the op runs on its own, so the request op's sum cores there are free).
constexpr uint32_t kFirstPartRow = 1;

}  // namespace

tt::tt_metal::CoreRangeSet route_decode_gate_cores(uint32_t num_cols) {
    return tt::tt_metal::CoreRangeSet(
        tt::tt_metal::CoreRange({0, kFirstPartRow}, {num_cols - 1u, kFirstPartRow + kRouteParts - 1u}));
}

namespace {

bool l1_gate_cache(const Tensor& gate) { return gate.memory_config().buffer_type() == BufferType::L1; }

bool one_interleaved_row(const Tensor& t, DataType dtype, uint32_t bytes) {
    return t.storage_type() == StorageType::DEVICE && t.layout() == Layout::ROW_MAJOR && t.dtype() == dtype &&
           t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED && t.buffer()->num_pages() == 1 &&
           t.buffer()->page_size() == bytes;
}

}  // namespace

void RouteDecodeDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attributes, const tensor_args_t& tensors) {
    const auto& gate = tensors.gate;
    TT_FATAL(
        gate.storage_type() == StorageType::DEVICE && gate.layout() == Layout::TILE && gate.logical_shape().rank() >= 2,
        "route_decode: the gate must be a [D, E] TILE tensor on device");
    const uint32_t d = gate.logical_shape()[-2];
    const uint32_t e = gate.logical_shape()[-1];
    TT_FATAL(
        d % (tt::constants::TILE_HEIGHT * kRouteParts) == 0 && e % tt::constants::TILE_WIDTH == 0,
        "route_decode: the gate [{}, {}] must split into {} K-parts of whole tiles and whole tile columns",
        d,
        e,
        kRouteParts);
    TT_FATAL(
        one_interleaved_row(tensors.input, DataType::BFLOAT16, d * 2u),
        "route_decode: the input must be one interleaved ROW_MAJOR bfloat16 row of {} values",
        d);
    TT_FATAL(
        one_interleaved_row(tensors.bias, DataType::BFLOAT16, e * 2u),
        "route_decode: the bias must be one interleaved ROW_MAJOR bfloat16 row of {} values",
        e);
    TT_FATAL(
        attributes.top_k >= 1 && attributes.top_k <= kRoutingK && attributes.top_k <= tt::constants::TILE_WIDTH,
        "route_decode: top_k ({}) must be in [1, {}]",
        attributes.top_k,
        kRoutingK);
    const auto grid = tensors.input.device()->compute_with_storage_grid_size();
    const uint32_t num_cols = e / tt::constants::TILE_WIDTH;
    TT_FATAL(
        grid.x >= num_cols && grid.y >= kFirstPartRow + kRouteParts + 1u,
        "route_decode: {} gate columns x {} parts, their reducers and the merge need a {}x{} grid, the device has "
        "{}x{}",
        num_cols,
        kRouteParts,
        num_cols,
        kFirstPartRow + kRouteParts + 1u,
        grid.x,
        grid.y);
    if (l1_gate_cache(gate)) {
        // The L1 gate (the gate cache): each partial core multiplies its own shard where it sits.
        const auto& nd = gate.memory_config().nd_shard_spec();
        TT_FATAL(
            nd.has_value() && nd->shard_shape == ttnn::Shape({d / kRouteParts, tt::constants::TILE_WIDTH}) &&
                nd->grid == route_decode_gate_cores(num_cols) && nd->orientation == ShardOrientation::ROW_MAJOR,
            "route_decode: an L1 gate must be ND-sharded [{}, 32] ROW_MAJOR over the partial cores {} "
            "(route_decode_gate_cache)",
            d / kRouteParts,
            route_decode_gate_cores(num_cols).str());
    }
    if (tensors.output.has_value()) {
        TT_FATAL(
            one_interleaved_row(*tensors.output, DataType::UINT16, kRoutingPageElems * 2u),
            "route_decode: the output must be one interleaved ROW_MAJOR uint16 page of {} values",
            kRoutingPageElems);
    }
}

RouteDecodeDeviceOperation::spec_return_value_t RouteDecodeDeviceOperation::compute_output_specs(
    const operation_attributes_t& /*attributes*/, const tensor_args_t& tensors) {
    if (tensors.output.has_value()) {
        return tensors.output->tensor_spec();
    }
    return tt::tt_metal::TensorSpec(
        ttnn::Shape({1, 1, 1, kRoutingPageElems}),
        tt::tt_metal::TensorLayout(
            DataType::UINT16, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), ttnn::L1_MEMORY_CONFIG));
}

RouteDecodeDeviceOperation::tensor_return_value_t RouteDecodeDeviceOperation::create_output_tensors(
    const operation_attributes_t& attributes, const tensor_args_t& tensors) {
    if (tensors.output.has_value()) {
        return *tensors.output;
    }
    return create_device_tensor(compute_output_specs(attributes, tensors), tensors.input.device());
}

tt::tt_metal::ProgramDescriptor RouteDecodeDeviceOperation::MultiCore::create_descriptor(
    const operation_attributes_t& attributes, const tensor_args_t& tensors, tensor_return_value_t& output) {
    using namespace tt::tt_metal;
    const auto& gate = tensors.gate;
    const uint32_t d = gate.logical_shape()[-2];
    const uint32_t num_cols = gate.logical_shape()[-1] / tt::constants::TILE_WIDTH;
    const uint32_t k_slice = d / tt::constants::TILE_HEIGHT / kRouteParts;
    const uint32_t top_k = attributes.top_k;
    auto* device = tensors.input.device();

    const uint32_t reducer_row = kFirstPartRow + kRouteParts;
    const CoreRangeSet part_cores = route_decode_gate_cores(num_cols);
    const CoreRangeSet reducer_cores(CoreRange({0, reducer_row}, {num_cols - 1u, reducer_row}));
    const CoreCoord merge_core{device->compute_with_storage_grid_size().x - 1u, 0};
    const bool gate_in_l1 = l1_gate_cache(gate);
    const CoreRangeSet merge_set(CoreRange(merge_core, merge_core));
    const CoreRangeSet all_cores = part_cores.merge(reducer_cores).merge(merge_set);

    const Tile row_tile({1, tt::constants::TILE_WIDTH});
    const TileDescriptor row_tile_desc(row_tile);
    const tt::DataFormat gate_df = datatype_to_dataformat_converter(gate.dtype());
    const uint32_t gate_tile_bytes = tt::tile_size(gate_df);

    ProgramDescriptor desc;
    // cb_cand and cb_parts first and on every core, so they sit at one address everywhere: a reducer writes its
    // candidates at its own cb_cand address on the merge core, a partial core its partial at its cb_parts address on
    // the reducer.
    constexpr uint32_t cb_cand = tt::CBIndex::c_0;
    constexpr uint32_t cb_parts = tt::CBIndex::c_1;
    constexpr uint32_t cb_x = tt::CBIndex::c_2;
    constexpr uint32_t cb_w = tt::CBIndex::c_3;
    constexpr uint32_t cb_part = tt::CBIndex::c_4;
    constexpr uint32_t cb_bias = tt::CBIndex::c_5;
    constexpr uint32_t cb_out = tt::CBIndex::c_6;
    constexpr uint32_t cb_page = tt::CBIndex::c_7;
    const uint32_t slot_bytes = top_k * 3u * 4u;
    desc.cbs.push_back(CBDescriptor{
        .total_size = num_cols * slot_bytes,
        .core_ranges = all_cores,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = cb_cand, .data_format = tt::DataFormat::UInt32, .page_size = num_cols * slot_bytes}}},
    });
    auto row_cb = [&](uint32_t index, uint32_t tiles, const CoreRangeSet& cores) {
        desc.cbs.push_back(CBDescriptor{
            .total_size = tiles * kRowTileBytes,
            .core_ranges = cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = index,
                .data_format = tt::DataFormat::Float16_b,
                .page_size = kRowTileBytes,
                .tile = row_tile_desc,
            }}},
        });
    };
    row_cb(cb_parts, kRouteParts, all_cores);
    row_cb(cb_x, k_slice, part_cores);
    // cb_w: the core's k_slice gate tiles -- over its own shard of an L1 gate, or the reader's copy of a DRAM one.
    desc.cbs.push_back(CBDescriptor{
        .total_size = k_slice * gate_tile_bytes,
        .core_ranges = part_cores,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = cb_w, .data_format = gate_df, .page_size = gate_tile_bytes}}},
        .buffer = gate_in_l1 ? gate.buffer() : nullptr,
    });
    row_cb(cb_part, 1, part_cores);
    row_cb(cb_bias, num_cols, reducer_cores);
    row_cb(cb_out, 2, reducer_cores);
    desc.cbs.push_back(CBDescriptor{
        .total_size = kRoutingPageElems * 2u,
        .core_ranges = merge_set,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = cb_page, .data_format = tt::DataFormat::UInt16, .page_size = kRoutingPageElems * 2u}}},
    });

    constexpr uint32_t sem_parts = 0;
    constexpr uint32_t sem_cand = 1;
    constexpr uint32_t sem_x = 2;
    for (uint32_t id : {sem_parts, sem_cand, sem_x}) {
        desc.semaphores.push_back(SemaphoreDescriptor{.id = id, .core_ranges = all_cores, .initial_value = 0});
    }

    // Partial cores.
    std::vector<uint32_t> part_reader_ct = {
        cb_x, cb_w, cb_part, cb_parts, k_slice, num_cols, sem_parts, gate_in_l1 ? 1u : 0u, sem_x, 0xFFFFFFFFu};
    TensorAccessorArgs(*tensors.input.buffer()).append_to(part_reader_ct);
    TensorAccessorArgs(*gate.buffer()).append_to(part_reader_ct);
    KernelDescriptor part_reader;
    part_reader.kernel_source = std::string(kKernelDir) + "/partial_reader.cpp";
    part_reader.source_type = KernelDescriptor::SourceType::FILE_PATH;
    part_reader.core_ranges = part_cores;
    part_reader.compile_time_args = std::move(part_reader_ct);
    part_reader.config = DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0};
    KernelDescriptor part_compute;
    part_compute.kernel_source = std::string(kKernelDir) + "/partial_compute.cpp";
    part_compute.source_type = KernelDescriptor::SourceType::FILE_PATH;
    part_compute.core_ranges = part_cores;
    part_compute.compile_time_args = {cb_x, cb_w, cb_part, k_slice};
    // custom_mm: LoFi only, and its split_acc finalization assumes a 16-bit DEST.
    part_compute.config = ComputeConfigDescriptor{.math_fidelity = MathFidelity::LoFi, .fp32_dest_acc_en = false};
    for (uint32_t c = 0; c < num_cols; ++c) {
        const auto reducer = device->worker_core_from_logical_core(CoreCoord{c, reducer_row});
        for (uint32_t p = 0; p < kRouteParts; ++p) {
            // The K-part's row past its first core, which multicasts the row's slice there.
            const auto first =
                device->worker_core_from_logical_core(CoreCoord{std::min(1u, num_cols - 1u), kFirstPartRow + p});
            const auto last = device->worker_core_from_logical_core(CoreCoord{num_cols - 1u, kFirstPartRow + p});
            part_reader.emplace_runtime_args(
                CoreCoord{c, kFirstPartRow + p},
                {tensors.input.buffer(),
                 gate.buffer(),
                 c,
                 p,
                 static_cast<uint32_t>(reducer.x),
                 static_cast<uint32_t>(reducer.y),
                 static_cast<uint32_t>(first.x),
                 static_cast<uint32_t>(first.y),
                 static_cast<uint32_t>(last.x),
                 static_cast<uint32_t>(last.y)});
        }
    }
    desc.kernels.push_back(std::move(part_reader));
    desc.kernels.push_back(std::move(part_compute));

    // Reducers.
    const auto merge_noc = device->worker_core_from_logical_core(merge_core);
    std::vector<uint32_t> reducer_ct = {
        cb_parts, kRouteParts, cb_bias, cb_out, cb_cand, top_k, num_cols, sem_parts, sem_cand};
    TensorAccessorArgs(*tensors.bias.buffer()).append_to(reducer_ct);
    KernelDescriptor reducer_reader;
    reducer_reader.kernel_source = std::string(kKernelDir) + "/reduce_reader.cpp";
    reducer_reader.source_type = KernelDescriptor::SourceType::FILE_PATH;
    reducer_reader.core_ranges = reducer_cores;
    reducer_reader.compile_time_args = std::move(reducer_ct);
    reducer_reader.config =
        DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0};
    KernelDescriptor reducer_compute;
    reducer_compute.kernel_source = std::string(kKernelDir) + "/reduce_compute.cpp";
    reducer_compute.source_type = KernelDescriptor::SourceType::FILE_PATH;
    reducer_compute.core_ranges = reducer_cores;
    reducer_compute.compile_time_args = {cb_parts, kRouteParts, cb_bias, cb_out, num_cols};
    // fp32 DEST, so the partials add without a 16-bit rounding per step.
    reducer_compute.config = ComputeConfigDescriptor{.math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true};
    for (uint32_t c = 0; c < num_cols; ++c) {
        const CoreCoord core{c, reducer_row};
        reducer_reader.emplace_runtime_args(
            core, {tensors.bias.buffer(), c, static_cast<uint32_t>(merge_noc.x), static_cast<uint32_t>(merge_noc.y)});
        reducer_compute.runtime_args.emplace_back(core, KernelDescriptor::CoreRuntimeArgs{c});
    }
    desc.kernels.push_back(std::move(reducer_reader));
    desc.kernels.push_back(std::move(reducer_compute));

    // The merge.
    std::vector<uint32_t> merge_ct = {cb_cand, num_cols, top_k, sem_cand, cb_page};
    TensorAccessorArgs(*output.buffer()).append_to(merge_ct);
    KernelDescriptor merge;
    merge.kernel_source = std::string(kKernelDir) + "/merge.cpp";
    merge.source_type = KernelDescriptor::SourceType::FILE_PATH;
    merge.core_ranges = merge_set;
    merge.compile_time_args = std::move(merge_ct);
    merge.config = DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0};
    merge.emplace_runtime_args(merge_core, {output.buffer()});
    desc.kernels.push_back(std::move(merge));
    return desc;
}

}  // namespace ttnn::operations::experimental::deepseek::moe::fused_experts

namespace ttnn::prim {

Tensor route_decode(
    const Tensor& input, const Tensor& gate, const Tensor& bias, uint32_t top_k, const std::optional<Tensor>& output) {
    using OperationType = ttnn::operations::experimental::deepseek::moe::fused_experts::RouteDecodeDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{top_k}, OperationType::tensor_args_t{input, gate, bias, output});
}

}  // namespace ttnn::prim
