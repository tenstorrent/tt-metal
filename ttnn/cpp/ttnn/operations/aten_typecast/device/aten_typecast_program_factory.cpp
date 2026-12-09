// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_typecast_program_factory.hpp"

#include <array>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/device.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/math.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>

#include "aten_typecast_planner.hpp"
#include "kernels/aten_typecast_args.hpp"

namespace ttnn::operations::aten_typecast {

using namespace tt::tt_metal;
namespace args = ::aten_typecast;

namespace {

constexpr const char* kTypecastKernelDir = "ttnn/cpp/ttnn/operations/aten_typecast/device/kernels/";

std::string typecast_kernel_path(const char* name) { return std::string(kTypecastKernelDir) + name; }

struct DtypeEntry {
    std::string_view name;
    DataType holder;
};

// DTYPES / HOLDER of the Python entry.
constexpr std::array<DtypeEntry, 9> kDtypes{{
    {"float32", DataType::FLOAT32},
    {"bfloat16", DataType::BFLOAT16},
    {"float8_e4m3fn", DataType::BFLOAT16},
    {"bool", DataType::BFLOAT16},
    {"int64", DataType::INT32},
    {"int32", DataType::INT32},
    {"int16", DataType::INT32},
    {"int8", DataType::INT32},
    {"uint8", DataType::INT32},
}};

constexpr std::array<std::string_view, args::recipe_id::COUNT> kRecipeNames{
    "copy",
    "rne_bf16",
    "trunc",
    "i2f",
    "i2f_rne_bf16",
    "wrap16",
    "wrap8",
    "wrapu8",
    "trunc_wrap16",
    "trunc_wrap8",
    "trunc_wrapu8",
    "nonzero_f",
    "nonzero_i",
    "e4m3",
    "i2f_e4m3"};

bool is_float_dtype(std::string_view name) {
    return name == "float32" || name == "bfloat16" || name == "float8_e4m3fn";
}

// _INT_RANGE: every value of an integer dtype as its INT32 holder carries it.
std::pair<int64_t, int64_t> int_range(std::string_view name) {
    if (name == "int16") {
        return {-(int64_t{1} << 15), (int64_t{1} << 15) - 1};
    }
    if (name == "int8") {
        return {-(int64_t{1} << 7), (int64_t{1} << 7) - 1};
    }
    if (name == "uint8") {
        return {0, (int64_t{1} << 8) - 1};
    }
    return {-(int64_t{1} << 31), (int64_t{1} << 31) - 1};  // int64, int32
}

// _WRAP: the narrowing to dst (wrap16 / wrap8 / wrapu8), or nullopt when dst holds every int32 value.
std::optional<uint32_t> wrap_recipe(std::string_view dst) {
    if (dst == "int16") {
        return args::recipe_id::WRAP16;
    }
    if (dst == "int8") {
        return args::recipe_id::WRAP8;
    }
    if (dst == "uint8") {
        return args::recipe_id::WRAPU8;
    }
    return std::nullopt;
}

uint32_t trunc_then(std::optional<uint32_t> wrap) {
    if (!wrap.has_value()) {
        return args::recipe_id::TRUNC;
    }
    switch (*wrap) {
        case args::recipe_id::WRAP16: return args::recipe_id::TRUNC_WRAP16;
        case args::recipe_id::WRAP8: return args::recipe_id::TRUNC_WRAP8;
        default: return args::recipe_id::TRUNC_WRAPU8;
    }
}

}  // namespace

bool is_known_dtype(std::string_view name) {
    for (const auto& entry : kDtypes) {
        if (entry.name == name) {
            return true;
        }
    }
    return false;
}

DataType holder_of(std::string_view name) {
    for (const auto& entry : kDtypes) {
        if (entry.name == name) {
            return entry.holder;
        }
    }
    TT_THROW("aten_typecast: {} is not a known dtype", name);
}

uint32_t select_recipe(std::string_view src, std::string_view dst) {
    using namespace args::recipe_id;
    if (is_float_dtype(src)) {
        if (dst == "float32") {
            return COPY;
        }
        if (dst == "bfloat16") {
            return src == "float32" ? RNE_BF16 : COPY;
        }
        if (dst == "float8_e4m3fn") {
            return src == "float8_e4m3fn" ? COPY : E4M3;
        }
        if (dst == "bool") {
            return NONZERO_F;
        }
        return trunc_then(wrap_recipe(dst));
    }
    if (src == "bool") {
        return is_float_dtype(dst) || dst == "bool" ? COPY : TRUNC;
    }
    if (dst == "float32") {
        return I2F;
    }
    if (dst == "bfloat16") {
        return I2F_RNE_BF16;
    }
    if (dst == "float8_e4m3fn") {
        return I2F_E4M3;
    }
    if (dst == "bool") {
        return NONZERO_I;
    }
    const auto [src_lo, src_hi] = int_range(src);
    const auto [dst_lo, dst_hi] = int_range(dst);
    if (dst_lo <= src_lo && src_hi <= dst_hi) {
        return COPY;
    }
    return *wrap_recipe(dst);
}

std::string_view recipe_name(uint32_t recipe) {
    TT_FATAL(recipe < args::recipe_id::COUNT, "aten_typecast: unknown recipe id {}", recipe);
    return kRecipeNames[recipe];
}

ProgramDescriptor AtenTypecastProgramFactory::create_descriptor(
    const AtenTypecastParams& attrs, const AtenTypecastInputs& t, Tensor& output) {
    const Tensor& x = t.input;
    TT_FATAL(
        args::cb::OUTPUT_TILES < hal::get_num_dataflow_buffers(),
        "aten_typecast: circular-buffer id {} exceeds the {} circular buffers of this architecture",
        args::cb::OUTPUT_TILES,
        hal::get_num_dataflow_buffers());

    const auto in_page = static_cast<uint32_t>(x.buffer()->page_size());
    const auto out_page = static_cast<uint32_t>(output.buffer()->page_size());
    const auto num_tiles = static_cast<uint32_t>(x.buffer()->num_pages());
    TT_FATAL(
        output.buffer()->num_pages() == num_tiles,
        "aten_typecast: output page count {} != input page count {}",
        output.buffer()->num_pages(),
        num_tiles);

    auto* device = x.device();
    detail::PlanInputs inputs{
        .num_tiles = num_tiles,
        .grid = device->compute_with_storage_grid_size(),
        .dram_input = x.memory_config().buffer_type() == BufferType::DRAM,
        .read_anchors = static_cast<IDevice*>(device)->get_optimal_dram_bank_to_logical_worker_assignment(NOC::NOC_0),
    };
    const detail::TypecastPlan& plan = detail::plan_typecast(inputs);
    const CoreRangeSet& core_set = plan.core_set;
    const uint32_t cb_pages = plan.cb_depth_blocks * plan.block_tiles;

    ProgramDescriptor desc;
    desc.cbs.push_back(CBDescriptor{
        .total_size = cb_pages * in_page,
        .core_ranges = core_set,
        .format_descriptors = {CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(args::cb::INPUT_TILES),
            .data_format = datatype_to_dataformat_converter(x.dtype()),
            .page_size = in_page,
            .tile = TileDescriptor(x.tensor_spec().tile()),
        }},
    });
    desc.cbs.push_back(CBDescriptor{
        .total_size = cb_pages * out_page,
        .core_ranges = core_set,
        .format_descriptors = {CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(args::cb::OUTPUT_TILES),
            .data_format = datatype_to_dataformat_converter(output.dtype()),
            .page_size = out_page,
            .tile = TileDescriptor(output.tensor_spec().tile()),
        }},
    });

    // ---- reader ----
    KernelDescriptor reader;
    reader.kernel_source = typecast_kernel_path("aten_typecast_reader.cpp");
    reader.core_ranges = core_set;
    reader.compile_time_args.assign(args::reader_ct::COUNT, 0u);
    reader.compile_time_args[args::reader_ct::CB_INPUT] = args::cb::INPUT_TILES;
    reader.compile_time_args[args::reader_ct::IN_PAGE_BYTES] = in_page;
    TensorAccessorArgs(*x.buffer()).append_to(reader.compile_time_args);
    reader.named_compile_time_args = {{args::WALK_GROUP_NAME, plan.walk_group}, {args::WALK_SKIP_NAME, plan.walk_skip}};
    // Pushed in reader_common order (X_ADDR, BLOCK_TILES, CB_BLOCKS, READ_DEPTH); the count is checked below.
    KernelDescriptor::RTArgList reader_common;
    reader_common.push_back(x.buffer());
    reader_common.push_back(plan.block_tiles);
    reader_common.push_back(plan.cb_depth_blocks);
    reader_common.push_back(plan.read_depth);
    reader.emplace_common_runtime_args(reader_common);
    TT_FATAL(
        reader.common_runtime_args.size() == args::reader_common::COUNT,
        "aten_typecast: reader common args out of sync with aten_typecast_args.hpp");
    reader.config = ReaderConfigDescriptor{};

    // ---- writer ----
    KernelDescriptor writer;
    writer.kernel_source = typecast_kernel_path("aten_typecast_writer.cpp");
    writer.core_ranges = core_set;
    writer.compile_time_args.assign(args::writer_ct::COUNT, 0u);
    writer.compile_time_args[args::writer_ct::CB_OUTPUT] = args::cb::OUTPUT_TILES;
    writer.compile_time_args[args::writer_ct::OUT_PAGE_BYTES] = out_page;
    TensorAccessorArgs(*output.buffer()).append_to(writer.compile_time_args);
    writer.named_compile_time_args = {{args::WALK_GROUP_NAME, plan.walk_group}, {args::WALK_SKIP_NAME, plan.walk_skip}};
    // Pushed in writer_common order (OUT_ADDR, BLOCK_TILES).
    KernelDescriptor::RTArgList writer_common;
    writer_common.push_back(output.buffer());
    writer_common.push_back(plan.block_tiles);
    writer.emplace_common_runtime_args(writer_common);
    TT_FATAL(
        writer.common_runtime_args.size() == args::writer_common::COUNT,
        "aten_typecast: writer common args out of sync with aten_typecast_args.hpp");
    writer.config = WriterConfigDescriptor{};

    // ---- compute ----
    KernelDescriptor compute;
    compute.kernel_source = typecast_kernel_path("aten_typecast_compute.cpp");
    compute.core_ranges = core_set;
    compute.compile_time_args.assign(args::compute_ct::COUNT, 0u);
    compute.compile_time_args[args::compute_ct::CB_INPUT] = args::cb::INPUT_TILES;
    compute.compile_time_args[args::compute_ct::CB_OUTPUT] = args::cb::OUTPUT_TILES;
    compute.compile_time_args[args::compute_ct::RECIPE] = attrs.recipe;
    for (uint32_t id = 0; id < args::recipe_id::COUNT; ++id) {
        compute.named_compile_time_args.emplace_back("recipe_" + std::string(recipe_name(id)), id);
    }
    compute.common_runtime_args.assign(args::compute_common::COUNT, 0u);
    compute.common_runtime_args[args::compute_common::BLOCK_TILES] = plan.block_tiles;
    ComputeConfigDescriptor compute_config;
    compute_config.math_fidelity = MathFidelity::HiFi4;
    compute_config.fp32_dest_acc_en = true;
    compute_config.dst_full_sync_en = false;
    compute_config.math_approx_mode = false;
    if (x.dtype() == DataType::FLOAT32 || x.dtype() == DataType::INT32) {
        // Without unpack-to-DEST a Float32 / Int32 CB unpacks through srcA (TF32) and loses mantissa bits.
        compute_config.unpack_to_dest_mode.assign(hal::get_num_dataflow_buffers(), UnpackToDestMode::Default);
        compute_config.unpack_to_dest_mode[args::cb::INPUT_TILES] = UnpackToDestMode::UnpackToDestFp32;
    }
    compute.config = compute_config;

    // ---- per-core args: range k on plan.cores[k] ----
    TT_FATAL(plan.cores.size() == plan.walks.size(), "aten_typecast: plan cores and walks differ in count");
    reader.runtime_args.reserve(plan.cores.size());
    writer.runtime_args.reserve(plan.cores.size());
    compute.runtime_args.reserve(plan.cores.size());
    for (size_t k = 0; k < plan.cores.size(); ++k) {
        const CoreCoord& core = plan.cores[k];
        const detail::WalkWords& walk = plan.walks[k];
        const uint32_t core_tiles = walk[args::walk_word::SEG0_COUNT] + walk[args::walk_word::SEG1_COUNT];
        const uint32_t num_blocks = tt::div_up(core_tiles, plan.block_tiles);

        KernelDescriptor::CoreRuntimeArgs reader_rt(args::reader_rt::COUNT, 0u);
        reader_rt[args::reader_rt::NUM_BLOCKS] = num_blocks;
        KernelDescriptor::CoreRuntimeArgs writer_rt(args::writer_rt::COUNT, 0u);
        writer_rt[args::writer_rt::NUM_BLOCKS] = num_blocks;
        for (uint32_t w = 0; w < args::walk_word::COUNT; ++w) {
            reader_rt[args::reader_rt::WALK + w] = walk[w];
            writer_rt[args::writer_rt::WALK + w] = walk[w];
        }
        KernelDescriptor::CoreRuntimeArgs compute_rt(args::compute_rt::COUNT, 0u);
        compute_rt[args::compute_rt::NUM_BLOCKS] = num_blocks;

        reader.runtime_args.emplace_back(core, std::move(reader_rt));
        writer.runtime_args.emplace_back(core, std::move(writer_rt));
        compute.runtime_args.emplace_back(core, std::move(compute_rt));
    }

    desc.kernels.resize(args::kernel_index::COUNT);
    desc.kernels[args::kernel_index::READER] = std::move(reader);
    desc.kernels[args::kernel_index::WRITER] = std::move(writer);
    desc.kernels[args::kernel_index::COMPUTE] = std::move(compute);
    return desc;
}

void AtenTypecastProgramFactory::override_runtime_arguments(
    Program& program,
    const AtenTypecastParams& /*attrs*/,
    const AtenTypecastInputs& t,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // The key pins the recipe, the work split, every per-core arg and the block geometry common slots; only the two
    // buffer addresses can differ, and each is written only when it moved (a repeated hit writes nothing).
    const uint32_t x_addr = t.input.buffer()->address();
    const uint32_t out_addr = output.buffer()->address();
    auto& reader = GetCommonRuntimeArgs(program, args::kernel_index::READER);
    if (reader[args::reader_common::X_ADDR] != x_addr) {
        reader[args::reader_common::X_ADDR] = x_addr;
    }
    auto& writer = GetCommonRuntimeArgs(program, args::kernel_index::WRITER);
    if (writer[args::writer_common::OUT_ADDR] != out_addr) {
        writer[args::writer_common::OUT_ADDR] = out_addr;
    }
}

}  // namespace ttnn::operations::aten_typecast
