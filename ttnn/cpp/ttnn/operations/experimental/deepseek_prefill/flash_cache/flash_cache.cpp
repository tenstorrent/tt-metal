// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "flash_cache.hpp"
#include "ttnn/operations/common/shared_with_host/bfp4_row.hpp"
#include "device/kernels/dataflow/history_layout.hpp"

#include "ttnn/device_operation.hpp"
#include "ttnn/types.hpp"
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>

namespace ttnn::operations::experimental::deepseek_prefill {

namespace {
using namespace tt::tt_metal;

constexpr uint32_t chunk = 5120;
constexpr uint32_t depth = chunk + 128;
constexpr auto u32 = DataType::UINT32;
constexpr auto bf16 = DataType::BFLOAT16;

// All kernels operate on existing buffers. Only structural parameters enter
// the program key. Per-request decisions use the device record on every replay.
struct FlashProgram {
    std::string kernel;
    std::vector<uint32_t> constants;
    uint32_t scratch;
    uint32_t result;
    bool single_core = false;
    bool preserve_sharding = false;
    bool packed_index_keys = false;
};

struct FlashBuffers {
    std::vector<Tensor> tensors;
};

ProgramDescriptor index_key_program(
    const FlashProgram& spec, const FlashBuffers& buffers, uint32_t chip, const CoreRangeSet& cores) {
    ProgramDescriptor desc;
    constexpr uint32_t workers = 32;
    auto dataflow = [&](const char* path, bool writer, std::initializer_list<uint32_t> ids) {
        KernelDescriptor kernel;
        kernel.kernel_source =
            std::string("ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/flash_cache/device/kernels/dataflow/") +
            path;
        kernel.core_ranges = cores;
        kernel.source_type = KernelDescriptor::SourceType::FILE_PATH;
        if (writer) {
            kernel.config = WriterConfigDescriptor{};
        } else {
            kernel.config = ReaderConfigDescriptor{};
        }
        kernel.compile_time_args = spec.constants;
        for (auto id : ids) {
            TensorAccessorArgs(buffers.tensors[id].mesh_tensor()).append_to(kernel.compile_time_args);
        }
        for (uint32_t worker = 0; worker < workers; ++worker) {
            KernelDescriptor::RTArgList args;
            for (auto id : ids) {
                args.push_back(buffers.tensors[id].mesh_tensor());
            }
            args.push_back(chip);
            args.push_back(worker);
            kernel.emplace_runtime_args({worker % 8, worker / 8}, args);
        }
        desc.kernels.push_back(std::move(kernel));
    };
    dataflow("read_index_keys.cpp", false, {0, 1, 2});
    dataflow("write_index_keys.cpp", true, {3, 4, 5});
    KernelDescriptor compute;
    compute.kernel_source =
        "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/flash_cache/device/kernels/compute/pack_index_key.cpp";
    compute.source_type = KernelDescriptor::SourceType::FILE_PATH;
    compute.core_ranges = cores;
    std::vector<UnpackToDestMode> modes(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    modes[0] = UnpackToDestMode::UnpackToDestFp32;
    compute.config = ComputeConfigDescriptor{
        .math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true, .unpack_to_dest_mode = std::move(modes)};
    desc.kernels.push_back(std::move(compute));
    auto cb = [&](uint8_t index, tt::DataFormat format, uint32_t bytes) {
        desc.cbs.push_back(CBDescriptor{
            .total_size = bytes,
            .core_ranges = cores,
            .format_descriptors = {
                {CBFormatDescriptor{.buffer_index = index, .data_format = format, .page_size = bytes}}}});
    };
    cb(0, tt::DataFormat::Fp8_e4m3, 1024);
    cb(1, tt::DataFormat::Float32, 4096);
    cb(2, tt::DataFormat::Float32, 4096);
    cb(3, tt::DataFormat::Bfp8_b, 1088);
    cb(4, tt::DataFormat::UInt32, 64);
    cb(5, tt::DataFormat::UInt32, 64);
    cb(6, tt::DataFormat::UInt32, 2048 + 64);
    cb(7, tt::DataFormat::UInt32, 1088 + 64);
    return desc;
}

struct FlashFactory {
    using tensor_return_value_t = Tensor;

    static ProgramDescriptor create_descriptor(
        const FlashProgram& spec, const FlashBuffers& buffers, Tensor&, const std::optional<MeshCoordinate>& coord) {
        const uint32_t chip = coord.value()[0] * 4 + coord.value()[1];
        const CoreCoord last = spec.single_core ? CoreCoord{0, 0} : CoreCoord{7, 3};
        const CoreRangeSet cores({CoreRange({0, 0}, last)});
        if (spec.packed_index_keys) {
            return index_key_program(spec, buffers, chip, cores);
        }
        KernelDescriptor reader;
        reader.kernel_source =
            "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/flash_cache/device/kernels/dataflow/" + spec.kernel;
        reader.source_type = KernelDescriptor::SourceType::FILE_PATH;
        reader.config = ReaderConfigDescriptor{};
        reader.core_ranges = cores;
        reader.compile_time_args = spec.constants;
        for (const auto& t : buffers.tensors) {
            TensorAccessorArgs(t.mesh_tensor()).append_to(reader.compile_time_args);
        }
        for (uint32_t worker = 0; worker < (spec.single_core ? 1u : 32u); ++worker) {
            KernelDescriptor::RTArgList args;
            for (const auto& t : buffers.tensors) {
                // Mesh tensor bindings let the descriptor adapter rebind all
                // input and destination addresses on program-cache hits.
                args.push_back(t.mesh_tensor());
            }
            args.push_back(chip);
            args.push_back(worker);
            reader.emplace_runtime_args({worker % 8, worker / 8}, args);
        }
        ProgramDescriptor desc;
        desc.kernels.push_back(std::move(reader));
        desc.cbs.push_back(CBDescriptor{
            .total_size = spec.scratch,
            .core_ranges = cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = 0, .data_format = tt::DataFormat::UInt32, .page_size = spec.scratch}}}});
        return desc;
    }
};

struct FlashDeviceOperation {
    using operation_attributes_t = FlashProgram;
    using tensor_args_t = FlashBuffers;
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<FlashFactory>;

    static void validate_on_program_cache_miss(const FlashProgram&, const FlashBuffers& buffers) {
        const auto mesh = buffers.tensors.front().device()->shape();
        TT_FATAL(mesh.dims() == 2 && mesh[0] == 8 && mesh[1] == 4, "Flash cache requires an 8x4 mesh");
    }

    static TensorSpec compute_output_specs(const FlashProgram& spec, const FlashBuffers& buffers) {
        return buffers.tensors[spec.result].tensor_spec();
    }

    static std::vector<TensorTopology> compute_output_topologies(
        const FlashProgram& spec, const FlashBuffers& buffers) {
        // The active shard aliases its output. Default placement inference drops
        // the second axis when both axes shard the same sequence dimension.
        if (spec.preserve_sharding) {
            return {buffers.tensors[spec.result].tensor_topology()};
        }
        return {};
    }

    static Tensor create_output_tensors(const FlashProgram& spec, const FlashBuffers& buffers) {
        return buffers.tensors[spec.result];
    }
};

void check(const Tensor& t, DataType dtype, std::initializer_list<uint32_t> dimensions) {
    const Shape shape(dimensions);
    TT_FATAL(
        t.dtype() == dtype && t.logical_shape() == shape && t.padded_shape() == shape,
        "Expected unpadded {} {}, got {} {}",
        dtype,
        shape,
        t.dtype(),
        t.logical_shape());
}

Tensor run(const FlashProgram& spec, const Tensor& record, std::vector<Tensor> buffers) {
    check(record, u32, {1, 1, 1, 3});
    for (size_t i = 0; i < buffers.size(); ++i) {
        const auto& t = buffers[i];
        const auto layout = spec.packed_index_keys && (i == 3 || i == 4) ? Layout::TILE : Layout::ROW_MAJOR;
        TT_FATAL(
            t.storage_type() == StorageType::DEVICE && t.is_allocated() && t.device() == record.device(),
            "Flash cache buffers must be allocated on one mesh");
        TT_FATAL(
            t.layout() == layout && t.memory_config() == ttnn::DRAM_MEMORY_CONFIG,
            "Flash cache requires interleaved DRAM with layout {}",
            layout);
    }
    return ttnn::device_operation::launch<FlashDeviceOperation>(spec, FlashBuffers{std::move(buffers)});
}

uint32_t rows(const Tensor& t) {
    TT_FATAL(t.logical_shape().rank() == 4, "Expected a rank-four Flash cache tensor");
    return t.logical_shape()[-2];
}
}  // namespace

Tensor prepare_flash_input(
    const Tensor& groups,
    const Tensor& record,
    const Tensor& history,
    const Tensor& tokens,
    const Tensor& positions,
    const Tensor& preceding,
    const Tensor& compute_record,
    const Tensor& committed,
    const Tensor& expert_span) {
    const auto& h = history.logical_shape();
    TT_FATAL(h.rank() == 3 && h[0] && h[1] >= chunk / 32, "Expected [slots, pages, 32] input history");
    check(history, u32, {h[0], h[1], 32});
    check(groups, u32, {8, 1, 640});
    check(tokens, u32, {1, 160});
    check(positions, u32, {1, 160});
    check(preceding, u32, {1, 16});
    check(compute_record, u32, {1, 1, 1, 3});
    check(committed, u32, {h[0], 16});
    check(expert_span, u32, {1, 1, 1, 3});
    return run(
        {"input.cpp", {h[0], h[1] * 32}, 49152, 3, true},
        record,
        {groups, record, history, tokens, positions, preceding, compute_record, committed, expert_span});
}

Tensor update_flash_window(
    const Tensor& record, const Tensor& values, const Tensor& ring, std::optional<Tensor> indices) {
    const uint32_t slots = rows(ring) / depth;
    TT_FATAL(slots, "Expected at least one window slot");
    check(ring, bf16, {1, 1, slots * depth, 512});
    check(values, bf16, {1, 1, chunk, 512});
    if (indices) {
        check(*indices, u32, {1, 1, 160, 128});
    }
    return run(
        {"window.cpp", {slots, indices.has_value()}, 16448, indices ? 3u : 2u},
        record,
        {record, values, ring, indices.value_or(record)});
}

Tensor plan_flash_window(const Tensor& record, const Tensor& ids, const Tensor& slot) {
    check(ids, u32, {1, 1, 1, 736});
    check(slot, u32, {1, 1, 1, 1});
    return run({"plan_window.cpp", {}, 3072, 1, true}, record, {record, ids, slot});
}

Tensor stage_flash_window(const Tensor& record, const Tensor& values, const Tensor& shard) {
    const uint32_t slots = shard.logical_shape()[0];
    check(values, bf16, {1, 1, 160, 512});
    check(shard, bf16, {slots, 1, 480, 512});
    return run({"stage_window.cpp", {slots}, 1152, 2, false, true}, record, {record, values, shard});
}

Tensor land_flash_window(
    const Tensor& record,
    const Tensor& compact,
    const Tensor& offsets,
    const Tensor& shard,
    const Tensor& ring,
    std::optional<Tensor> indices) {
    const uint32_t slots = shard.logical_shape()[0];
    check(shard, bf16, {slots, 1, 480, 512});
    check(compact, bf16, {1, 1, rows(compact), 512});
    check(offsets, u32, {1, 1, 1, 736});
    check(ring, bf16, {1, 1, slots * depth, 512});
    if (indices) {
        check(*indices, u32, {1, 1, 160, 128});
    }
    return run(
        {"land_window.cpp", {slots, indices.has_value()}, 4096, 4},
        record,
        {record, compact, offsets, shard, ring, indices.value_or(record)});
}

Tensor stage_flash_history(
    const Tensor& record,
    const Tensor& values,
    const Tensor& storage,
    const Tensor& shard,
    const Tensor& prefix,
    uint32_t capacity,
    bool rank_bound) {
    constexpr uint32_t pairs = chunk / 2;
    TT_FATAL(rows(values) == pairs, "Expected {} paired history rows", pairs);
    const uint32_t width = values.logical_shape()[-1];
    const bool packed = width == bfp4_row::ROW_BYTES;
    TT_FATAL(
        width == 128 || width == 512 || packed,
        "Expected 128 BF16 keys, 512 BF16 KV channels, or {} packed KV bytes",
        bfp4_row::ROW_BYTES);
    const auto dtype = packed ? DataType::UINT8 : bf16;
    const uint32_t row_bytes = packed ? width : 2 * width;
    TT_FATAL(capacity >= pairs && capacity <= (1u << 24) && capacity % 32 == 0, "Invalid pair capacity");
    const uint32_t stride = flash_pairs::stride(capacity);
    TT_FATAL(storage.logical_shape().rank() == 4, "Expected rank-four pair storage");
    const uint32_t slots = storage.logical_shape()[0];
    TT_FATAL(slots && slots <= UINT32_MAX / stride, "Invalid history slot count");
    check(values, dtype, {1, 1, pairs, width});
    check(shard, dtype, {1, 1, stride, width});
    check(storage, dtype, {slots, 1, stride, width});
    check(prefix, u32, {1, 1, 1, 1});
    return run(
        {.kernel = "history.cpp",
         .constants = {slots, capacity, row_bytes, rank_bound},
         .scratch = 16 * row_bytes + 64,
         .result = 3,
         .preserve_sharding = true},
        record,
        {record, values, storage, shard, prefix});
}

Tensor stage_flash_index_keys(
    const Tensor& record,
    const Tensor& values,
    const Tensor& scales,
    const Tensor& storage,
    const Tensor& shard,
    const Tensor& rank_length,
    uint32_t capacity) {
    constexpr auto packed = DataType::BFLOAT8_B;
    TT_FATAL(capacity >= chunk / 2 && capacity <= (1u << 24) && capacity % 32 == 0, "Invalid pair capacity");
    const uint32_t stride = flash_pairs::stride(capacity);
    TT_FATAL(storage.logical_shape().rank() == 4, "Expected rank-four key storage");
    const uint32_t slots = storage.logical_shape()[0];
    TT_FATAL(slots && slots <= UINT32_MAX / stride, "Invalid key slot count");
    check(values, DataType::FP8_E4M3, {1, 1, chunk / 2, 128});
    check(scales, DataType::FLOAT32, {1, 1, chunk / 2, 1});
    check(storage, packed, {slots, 1, stride, 128});
    check(shard, packed, {1, 1, stride, 128});
    for (const auto* tensor : {&storage, &shard}) {
        const auto& tile = tensor->tensor_spec().tile();
        TT_FATAL(
            tile == tt::tt_metal::Tile() && !tile.get_transpose_within_face() && !tile.get_transpose_of_faces(),
            "Expected standard untransposed 32 by 32 BFP8_B key tiles");
    }
    check(rank_length, u32, {1, 1, 1, 1});
    return run(
        {.kernel = "pack_index_key.cpp",
         .constants = {slots, capacity},
         .scratch = 0,
         .result = 4,
         .preserve_sharding = true,
         .packed_index_keys = true},
        record,
        {record, values, scales, storage, shard, rank_length});
}

Tensor compose_flash_indices(
    const Tensor& record,
    const Tensor& scores,
    const Tensor& ranked,
    const Tensor& indices,
    uint32_t slots,
    bool striped,
    bool native_ties) {
    TT_FATAL(slots && scores.logical_shape().rank() == 4, "Expected slots and rank-four scores");
    const uint32_t width = scores.logical_shape()[-1];
    TT_FATAL(width >= chunk / 2 && width % 32 == 0, "Expected aligned pair scores");
    TT_FATAL(!striped || width % flash_pairs::slab == 0, "Striped scores require whole 1024-pair slabs");
    // Ring scores have no trailing guard. The record bounds the visible prefix for either layout.
    TT_FATAL(ranked.logical_shape().rank() == 4, "Expected rank-four indices");
    const uint32_t k = ranked.logical_shape()[-1];
    TT_FATAL(k == 512 || k == 1024 || k == 2048, "Expected 512, 1024 or 2048 ranked indices");
    TT_FATAL(!native_ties || k == 512, "Native cutoff ties require exactly 512 ranked IDs");
    check(scores, bf16, {1, 1, 160, width});
    TT_FATAL(width <= (1u << 24), "Flash pair positions must fit in 24 bits");
    check(ranked, u32, {1, 1, 160, k});
    const uint32_t output_width = !striped && indices.logical_shape() == ttnn::Shape({1, 1, 160, 512}) ? 512 : 640;
    check(indices, u32, {1, 1, 160, output_width});
    // Two 1024-index buffers, output, histogram, score block and alignment.
    constexpr uint32_t scratch = (2 * 1024 + 640 + 256) * 4 + 512 + 64;
    return run(
        {"compose_indices.cpp",
         {width, slots * depth, k, striped ? width / 32 : 0, output_width, native_ties},
         scratch,
         3},
        record,
        {record, scores, ranked, indices});
}

Tensor attach_flash_window(const Tensor& record, const Tensor& compact, const Tensor& indices, uint32_t slots) {
    TT_FATAL(slots && slots <= (UINT32_MAX - 160 * 512) / depth, "Invalid window slot count");
    check(compact, u32, {1, 1, 160, 512});
    check(indices, u32, {1, 1, 160, 640});
    return run({"attach_window.cpp", {slots * depth}, (640 + 512) * 4 + 64, 2}, record, {record, compact, indices});
}

Tensor publish_flash_cache(
    const Tensor& record,
    const Tensor& values,
    const Tensor& pages,
    uint32_t capacity,
    uint32_t layer,
    bool snapshot,
    std::optional<Tensor> scales) {
    TT_FATAL(capacity >= chunk && capacity % chunk == 0, "Expected whole chunks of export capacity");
    const uint32_t count = rows(pages);
    const uint32_t bytes = scales ? 192 : 1024;
    const uint32_t page_bytes = pages.logical_shape()[-1];
    const uint32_t ratio = page_bytes == 16 * bytes ? 2 : 1;
    // A snapshot contains four 32-row pages per slot and layer. Other
    // destinations stripe the 32-token pages over 32 chips.
    TT_FATAL(!snapshot || (!scales && ratio == 1), "Window snapshots require BF16 rows at ratio one");
    const uint32_t layers = snapshot ? 40 : (ratio == 2 ? 3 : 1);
    const uint32_t slab = layers * (snapshot ? 4 : capacity / 1024);
    const uint32_t slots = count / slab;
    TT_FATAL(slots && layer < (snapshot ? 20 : layers), "Invalid encoder export slot count or layer");
    check(pages, DataType::UINT8, {1, 1, slots * slab, 32 / ratio * bytes});
    if (scales) {
        check(values, DataType::FP8_E4M3, {1, 1, chunk / ratio, 128});
        check(*scales, DataType::FLOAT32, {1, 1, chunk / ratio, 1});
    } else {
        const uint32_t kv_rows = chunk / ratio;
        check(values, bf16, {1, 1, snapshot ? slots * depth : kv_rows, 512});
    }
    return run(
        {"publish.cpp", {capacity, ratio, bytes, layers, layer, snapshot, slots}, 1088, 2},
        record,
        {record, values, pages, scales.value_or(record)});
}
}  // namespace ttnn::operations::experimental::deepseek_prefill
