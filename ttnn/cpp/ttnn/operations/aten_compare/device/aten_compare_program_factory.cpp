// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_compare_program_factory.hpp"

#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>

#include "aten_compare_planner.hpp"
#include "kernels/aten_compare_args.hpp"

namespace ttnn::operations::aten_compare {

using namespace tt::tt_metal;
namespace args = ::aten_compare;

namespace {

constexpr const char* kFactoryKernelDir = "ttnn/cpp/ttnn/operations/aten_compare/device/kernels/";

std::string factory_kernel_path(const char* name) { return std::string(kFactoryKernelDir) + name; }

std::vector<uint32_t> logical_dims(const Tensor& t) {
    const auto& shape = t.logical_shape();
    std::vector<uint32_t> dims(shape.rank());
    for (size_t i = 0; i < shape.rank(); ++i) {
        dims[i] = shape[static_cast<int32_t>(i)];
    }
    return dims;
}

tt::DataFormat holder_cb_format(DataType holder) {
    switch (holder) {
        case DataType::FLOAT32: return tt::DataFormat::Float32;
        case DataType::INT32: return tt::DataFormat::Int32;
        default: return tt::DataFormat::UInt16;  // bf16 bits travel as 16-bit integers
    }
}

uint32_t holder_elem_bytes(DataType holder) { return holder == DataType::BFLOAT16 ? 2u : 4u; }

bool holder_fp32_dest(DataType holder) { return holder == DataType::FLOAT32 || holder == DataType::INT32; }

CBDescriptor make_cb(
    uint32_t index, tt::DataFormat format, uint32_t page_size, uint32_t pages, const CoreRangeSet& cores) {
    return CBDescriptor{
        .total_size = pages * page_size,
        .core_ranges = cores,
        .format_descriptors = {CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(index), .data_format = format, .page_size = page_size}},
    };
}

PlanInputs plan_inputs(const AtenCompareParams& attrs, const AtenCompareInputs& t, const Tensor& output) {
    const CoreCoord grid = t.a.device()->compute_with_storage_grid_size();
    PlanInputs in;
    in.a_shape = logical_dims(t.a);
    if (t.b.has_value()) {
        in.b_shape = logical_dims(*t.b);
    }
    in.out_shape = logical_dims(output);
    in.a_holder = t.a.dtype();
    in.b_holder = t.b.has_value() ? t.b->dtype() : t.a.dtype();
    in.compare_dtype = attrs.compare_dtype;
    in.op_code = attrs.op_code;
    in.b_is_number = !t.b.has_value();
    in.grid_x = static_cast<uint32_t>(grid.x);
    in.grid_y = static_cast<uint32_t>(grid.y);
    return in;
}

KernelDescriptor::ConfigDescriptor dm_config(DataMovementProcessor processor, NOC noc, bool dynamic_noc) {
    if (!dynamic_noc) {
        if (processor == DataMovementProcessor::RISCV_1) {
            return ReaderConfigDescriptor{};
        }
        return WriterConfigDescriptor{};
    }
    return DataMovementConfigDescriptor{.processor = processor, .noc = noc, .noc_mode = NOC_MODE::DM_DYNAMIC_NOC};
}

void put_walk(std::vector<std::variant<uint32_t, Buffer*>>& v, uint32_t first, const WalkArray& arr) {
    for (uint32_t i = 0; i < args::WALK_DIMS; ++i) {
        v[first + i] = arr[i];
    }
}

void put_walk(std::vector<uint32_t>& v, uint32_t first, const WalkArray& arr) {
    for (uint32_t i = 0; i < args::WALK_DIMS; ++i) {
        v[first + i] = arr[i];
    }
}

KernelDescriptor::RTArgList to_arg_list(const std::vector<std::variant<uint32_t, Buffer*>>& v) {
    KernelDescriptor::RTArgList list;
    for (const auto& item : v) {
        std::visit([&list](auto value) { list.push_back(value); }, item);
    }
    return list;
}

}  // namespace

ProgramDescriptor AtenCompareProgramFactory::create_descriptor(
    const AtenCompareParams& attrs, const AtenCompareInputs& t, Tensor& output) {
    TT_FATAL(
        args::cb::MAX_ID < hal::get_num_dataflow_buffers(),
        "aten_compare: circular-buffer id {} exceeds the {} circular buffers of this architecture",
        args::cb::MAX_ID,
        hal::get_num_dataflow_buffers());

    const AtenComparePlan& plan = plan_for(plan_inputs(attrs, t, output));
    const bool b_is_number = !t.b.has_value();
    const DataType a_holder = t.a.dtype();
    const DataType b_holder = b_is_number ? a_holder : t.b->dtype();
    const uint32_t num_output_tiles = static_cast<uint32_t>(output.buffer()->num_pages());
    TT_FATAL(
        plan.num_tiles == num_output_tiles,
        "aten_compare: plan tiles {} != output pages {}",
        plan.num_tiles,
        num_output_tiles);

    const CoreRangeSet& all_cores = plan.all_cores;
    const uint32_t out_page_size = static_cast<uint32_t>(output.buffer()->page_size());

    ProgramDescriptor desc;
    desc.cbs.push_back(make_cb(
        args::cb::A_TILES,
        holder_cb_format(a_holder),
        static_cast<uint32_t>(t.a.buffer()->page_size()),
        plan.a_pages,
        all_cores));
    if (!b_is_number) {
        desc.cbs.push_back(make_cb(
            args::cb::B_TILES,
            holder_cb_format(b_holder),
            static_cast<uint32_t>(t.b->buffer()->page_size()),
            plan.b_pages,
            all_cores));
    }
    desc.cbs.push_back(
        make_cb(args::cb::OUT_TILES, tt::DataFormat::Float16_b, out_page_size, plan.stream_pages, all_cores));
    if (plan.gather) {
        desc.cbs.push_back(
            make_cb(args::cb::OUT_STAGING, tt::DataFormat::Float16_b, out_page_size, plan.staging_tiles, all_cores));
    }

    Buffer* a_buf = t.a.buffer();
    Buffer* b_buf = b_is_number ? nullptr : t.b->buffer();

    // ---- compile-time args ----
    TT_FATAL(
        1 <= plan.read_ahead && plan.read_ahead <= plan.cb_depth,
        "aten_compare: read_ahead {} cb_depth {}",
        plan.read_ahead,
        plan.cb_depth);
    std::vector<uint32_t> reader_ct(args::reader_ct::COUNT);
    reader_ct[args::reader_ct::BLOCK_TILES] = plan.block_tiles;
    reader_ct[args::reader_ct::CB_DEPTH] = plan.cb_depth;
    reader_ct[args::reader_ct::READ_AHEAD] = plan.read_ahead;
    reader_ct[args::reader_ct::CB_A] = args::cb::A_TILES;
    reader_ct[args::reader_ct::CB_B] = args::cb::B_TILES;
    reader_ct[args::reader_ct::A_EXPAND] = plan.a_expand;
    reader_ct[args::reader_ct::B_EXPAND] = plan.b_expand;
    reader_ct[args::reader_ct::A_ELEM_BYTES] = holder_elem_bytes(a_holder);
    reader_ct[args::reader_ct::B_ELEM_BYTES] = holder_elem_bytes(b_holder);
    reader_ct[args::reader_ct::HT_LEVEL] = plan.ht_level;
    reader_ct[args::reader_ct::A_PAGES] = plan.a_pages;
    reader_ct[args::reader_ct::B_PAGES] = plan.b_pages;
    reader_ct[args::reader_ct::LINEAR] = plan.linear ? 1u : 0u;
    reader_ct[args::reader_ct::BOTTOM_EDGE] = plan.last_row_valid_rows < tt::constants::TILE_HEIGHT ? 1u : 0u;
    reader_ct[args::reader_ct::GATHER_TILES] = plan.gather_tiles;
    reader_ct[args::reader_ct::GATHER_ROW_STRIDE] = plan.row_stride;
    reader_ct[args::reader_ct::GATHER_BREAKS] = plan.gather_breaks;
    reader_ct[args::reader_ct::NOC1_SHARE_NUM] = plan.noc1_share.first;
    reader_ct[args::reader_ct::NOC1_SHARE_DEN] = plan.noc1_share.second;
    reader_ct[args::reader_ct::A_L1_EXPAND] = plan.a_bcast == 0 ? 1u : 0u;
    reader_ct[args::reader_ct::B_L1_EXPAND] = plan.b_bcast == 0 ? 1u : 0u;
    reader_ct[args::reader_ct::SPLIT_STREAM] = (!plan.gather && plan.noc1_share.first != 0) ? 1u : 0u;
    reader_ct[args::reader_ct::RES_SHARE_NUM] = plan.res_share.first;
    reader_ct[args::reader_ct::RES_SHARE_DEN] = plan.res_share.second;
    TensorAccessorArgs(*a_buf).append_to(reader_ct);
    // a number has no tensor: a's accessor args stand in (unused)
    TensorAccessorArgs(b_is_number ? *a_buf : *b_buf).append_to(reader_ct);

    std::vector<uint32_t> writer_ct(args::writer_ct::COUNT);
    writer_ct[args::writer_ct::BLOCK_TILES] = plan.block_tiles;
    writer_ct[args::writer_ct::CB_OUT] = args::cb::OUT_TILES;
    writer_ct[args::writer_ct::HT_LEVEL] = plan.ht_level;
    writer_ct[args::writer_ct::LINEAR] = plan.linear ? 1u : 0u;
    writer_ct[args::writer_ct::GATHER_TILES] = plan.gather_tiles;
    writer_ct[args::writer_ct::GATHER_ROW_STRIDE] = plan.row_stride;
    writer_ct[args::writer_ct::GATHER_BREAKS] = plan.gather_breaks;
    writer_ct[args::writer_ct::CB_STAGING] = args::cb::OUT_STAGING;
    writer_ct[args::writer_ct::STAGING_TILES] = plan.staging_tiles;
    writer_ct[args::writer_ct::STAGING_BATCH] = plan.staging_batch;
    writer_ct[args::writer_ct::NOC0_SHARE_NUM] = plan.noc0_share.first;
    writer_ct[args::writer_ct::NOC0_SHARE_DEN] = plan.noc0_share.second;
    writer_ct[args::writer_ct::FLUSH_BLOCKS] = plan.write_flush_blocks;
    writer_ct[args::writer_ct::OUT_RING_PAGES] = plan.stream_pages;
    TensorAccessorArgs(*output.buffer()).append_to(writer_ct);

    const bool a_resident = plan.a_expand != args::EXPAND_NONE && plan.a_expand != args::EXPAND_ABSENT;
    const bool b_resident = plan.b_expand != args::EXPAND_NONE && plan.b_expand != args::EXPAND_ABSENT;
    std::vector<uint32_t> compute_ct(args::compute_ct::COUNT);
    compute_ct[args::compute_ct::BLOCK_TILES] = plan.block_tiles;
    compute_ct[args::compute_ct::OP_CODE] = attrs.op_code;
    compute_ct[args::compute_ct::HOLDER] = plan.domain;
    compute_ct[args::compute_ct::CB_A] = args::cb::A_TILES;
    compute_ct[args::compute_ct::CB_B] = args::cb::B_TILES;
    compute_ct[args::compute_ct::CB_OUT] = args::cb::OUT_TILES;
    compute_ct[args::compute_ct::A_RESIDENT] = a_resident ? 1u : 0u;
    compute_ct[args::compute_ct::B_RESIDENT] = b_resident ? 1u : 0u;
    compute_ct[args::compute_ct::B_IS_NUMBER] = b_is_number ? 1u : 0u;
    compute_ct[args::compute_ct::GATHER_TILES] = plan.gather_tiles;
    compute_ct[args::compute_ct::GATHER_BREAKS] = plan.gather_breaks;
    compute_ct[args::compute_ct::A_KIND] = plan.a_kind;
    compute_ct[args::compute_ct::B_KIND] = plan.b_kind;
    compute_ct[args::compute_ct::A_BCAST] = plan.a_bcast;
    compute_ct[args::compute_ct::B_BCAST] = plan.b_bcast;
    compute_ct[args::compute_ct::PADDED] = (plan.has_padding && !plan.gather) ? 1u : 0u;
    compute_ct[args::compute_ct::HT_LEVEL] = plan.ht_level;

    // ---- common runtime args ----
    std::vector<std::variant<uint32_t, Buffer*>> reader_common(args::reader_common::COUNT, 0u);
    put_walk(reader_common, args::reader_common::EXT, plan.ext);
    put_walk(reader_common, args::reader_common::A_DELTA, plan.a_deltas);
    put_walk(reader_common, args::reader_common::B_DELTA, plan.b_deltas);
    reader_common[args::reader_common::LAST_ROW_VALID_ROWS] = plan.last_row_valid_rows;
    reader_common[args::reader_common::LINEAR_STRIDE] = plan.linear_stride;
    reader_common[args::reader_common::A_ADDR] = a_buf;
    reader_common[args::reader_common::B_ADDR] = b_buf;

    std::vector<std::variant<uint32_t, Buffer*>> writer_common(args::writer_common::COUNT, 0u);
    put_walk(writer_common, args::writer_common::EXT, plan.ext);
    put_walk(writer_common, args::writer_common::OUT_DELTA, plan.out_deltas);
    writer_common[args::writer_common::LAST_ROW_VALID_ROWS] = plan.last_row_valid_rows;
    writer_common[args::writer_common::LAST_COL_VALID_COLS] = plan.last_col_valid_cols;
    writer_common[args::writer_common::LINEAR_STRIDE] = plan.linear_stride;
    writer_common[args::writer_common::OUT_ADDR] = output.buffer();

    std::vector<uint32_t> compute_common(args::compute_common::COUNT);
    put_walk(compute_common, args::compute_common::EXT, plan.ext);
    put_walk(compute_common, args::compute_common::A_DELTA, plan.a_deltas);
    put_walk(compute_common, args::compute_common::B_DELTA, plan.b_deltas);
    compute_common[args::compute_common::LAST_ROW_VALID_ROWS] = plan.last_row_valid_rows;
    compute_common[args::compute_common::LAST_COL_VALID_COLS] = plan.last_col_valid_cols;

    // ---- kernels ----
    KernelDescriptor reader;
    reader.kernel_source = factory_kernel_path("aten_compare_reader.cpp");
    reader.core_ranges = all_cores;
    reader.compile_time_args = std::move(reader_ct);
    reader.emplace_common_runtime_args(to_arg_list(reader_common));
    reader.config = dm_config(DataMovementProcessor::RISCV_1, NOC::NOC_0, plan.dynamic_noc);

    KernelDescriptor writer;
    writer.kernel_source = factory_kernel_path("aten_compare_writer.cpp");
    writer.core_ranges = all_cores;
    writer.compile_time_args = std::move(writer_ct);
    writer.emplace_common_runtime_args(to_arg_list(writer_common));
    writer.config = dm_config(DataMovementProcessor::RISCV_0, NOC::NOC_1, plan.dynamic_noc);

    KernelDescriptor compute;
    compute.kernel_source = factory_kernel_path("aten_compare_compute.cpp");
    compute.core_ranges = all_cores;
    compute.compile_time_args = std::move(compute_ct);
    compute.common_runtime_args.assign(compute_common.begin(), compute_common.end());
    ComputeConfigDescriptor compute_config;
    compute_config.fp32_dest_acc_en = plan.fp32_dest;
    if (plan.fp32_dest) {
        std::vector<UnpackToDestMode> modes(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
        if (holder_fp32_dest(a_holder)) {
            modes[args::cb::A_TILES] = UnpackToDestMode::UnpackToDestFp32;
        }
        if (!b_is_number && holder_fp32_dest(b_holder)) {
            modes[args::cb::B_TILES] = UnpackToDestMode::UnpackToDestFp32;
        }
        compute_config.unpack_to_dest_mode = std::move(modes);
    }
    compute.config = compute_config;

    // ---- per-core runtime args: tile count, first walk position, page ids there ----
    reader.runtime_args.reserve(plan.num_cores);
    writer.runtime_args.reserve(plan.num_cores);
    compute.runtime_args.reserve(plan.num_cores);
    uint32_t start_tile = 0;
    uint32_t ordinal = 0;
    for (const auto& [group, core_tiles] :
         {std::pair{plan.core_group_1, plan.tiles_per_core_g1}, std::pair{plan.core_group_2, plan.tiles_per_core_g2}}) {
        if (core_tiles == 0) {
            continue;
        }
        for (const CoreCoord& core : corerange_to_cores(group, std::nullopt, true)) {
            const uint32_t first_tile = plan.linear_stride != 1 ? ordinal : start_tile;
            const WalkArray ctr = walk_position(plan, first_tile);
            const uint32_t a_idx = walk_page(ctr, plan.a_strides);
            const uint32_t b_idx = walk_page(ctr, plan.b_strides);
            const uint32_t out_idx = walk_page(ctr, plan.out_strides);
            const uint32_t res_phase =
                plan.invariant_resident ? (ordinal * plan.res_share.first) % plan.res_share.second : 0u;

            std::vector<uint32_t> r(args::reader_rt::COUNT);
            r[args::reader_rt::CORE_TILES] = core_tiles;
            put_walk(r, args::reader_rt::CTR, ctr);
            r[args::reader_rt::A_IDX] = a_idx;
            r[args::reader_rt::B_IDX] = b_idx;
            r[args::reader_rt::RES_PHASE] = res_phase;
            reader.runtime_args.emplace_back(core, KernelDescriptor::CoreRuntimeArgs(r.begin(), r.end()));

            std::vector<uint32_t> w(args::writer_rt::COUNT);
            w[args::writer_rt::CORE_TILES] = core_tiles;
            put_walk(w, args::writer_rt::CTR, ctr);
            w[args::writer_rt::OUT_IDX] = out_idx;
            writer.runtime_args.emplace_back(core, KernelDescriptor::CoreRuntimeArgs(w.begin(), w.end()));

            // the number's bits / class are per-call values: a different number reuses the cached program
            std::vector<uint32_t> c(args::compute_rt::COUNT);
            c[args::compute_rt::CORE_TILES] = core_tiles;
            put_walk(c, args::compute_rt::CTR, ctr);
            c[args::compute_rt::A_IDX] = a_idx;
            c[args::compute_rt::B_IDX] = b_idx;
            c[args::compute_rt::NUMBER_BITS] = attrs.number_bits;
            c[args::compute_rt::NUMBER_CLASS] = attrs.number_class;
            compute.runtime_args.emplace_back(core, KernelDescriptor::CoreRuntimeArgs(c.begin(), c.end()));

            start_tile += core_tiles;
            ++ordinal;
        }
    }
    TT_FATAL(start_tile == num_output_tiles, "aten_compare: split {} tiles != {}", start_tile, num_output_tiles);

    desc.kernels.resize(args::kernel::COUNT);
    desc.kernels[args::kernel::READER] = std::move(reader);
    desc.kernels[args::kernel::WRITER] = std::move(writer);
    desc.kernels[args::kernel::COMPUTE] = std::move(compute);
    return desc;
}

void AtenCompareProgramFactory::override_runtime_arguments(
    Program& program,
    const AtenCompareParams& attrs,
    const AtenCompareInputs& t,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // The key pins every compile-time arg, the walk geometry and each core's run; a hit writes the tensor
    // addresses and the per-call number (compute NUMBER_BITS / NUMBER_CLASS, left out of the key), only when changed.
    auto& reader = GetCommonRuntimeArgs(program, args::kernel::READER);
    const uint32_t a_addr = t.a.buffer()->address();
    const uint32_t b_addr = t.b.has_value() ? t.b->buffer()->address() : 0u;
    if (reader[args::reader_common::A_ADDR] != a_addr) {
        reader[args::reader_common::A_ADDR] = a_addr;
    }
    if (reader[args::reader_common::B_ADDR] != b_addr) {
        reader[args::reader_common::B_ADDR] = b_addr;
    }
    auto& writer = GetCommonRuntimeArgs(program, args::kernel::WRITER);
    const uint32_t out_addr = output.buffer()->address();
    if (writer[args::writer_common::OUT_ADDR] != out_addr) {
        writer[args::writer_common::OUT_ADDR] = out_addr;
    }

    auto& compute_grid = GetRuntimeArgs(program, args::kernel::COMPUTE);
    for (auto& column : compute_grid) {
        for (auto& core_args : column) {
            if (core_args.size() == 0) {
                continue;
            }
            if (core_args[args::compute_rt::NUMBER_BITS] == attrs.number_bits &&
                core_args[args::compute_rt::NUMBER_CLASS] == attrs.number_class) {
                // every core holds the same number: one match means the last call's values are in place
                return;
            }
            core_args[args::compute_rt::NUMBER_BITS] = attrs.number_bits;
            core_args[args::compute_rt::NUMBER_CLASS] = attrs.number_class;
        }
    }
}

}  // namespace ttnn::operations::aten_compare
