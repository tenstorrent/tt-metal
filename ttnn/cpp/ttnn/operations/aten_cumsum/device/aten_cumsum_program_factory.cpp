// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_cumsum_program_factory.hpp"

#include <array>
#include <functional>
#include <string>
#include <variant>
#include <vector>

#include <tt-metalium/circular_buffer_constants.h>
#include <tt-metalium/constants.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/math.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/tensor/tensor_types.hpp>

#include "kernels/aten_cumsum_args.hpp"
#include "ttnn/kernel_lib/mcast/host/mcast.hpp"

namespace ttnn::operations::aten_cumsum {

using namespace tt::tt_metal;
namespace args = ::aten_cumsum;

namespace {

constexpr const char* kKernelDir = "ttnn/cpp/ttnn/operations/aten_cumsum/device/kernels/";
// The float32 bits of 1.0f: a float product's identity in x's format (row0_compact slot fill).
constexpr uint32_t kFloatOneBits = 0x3F800000u;

using ArgVec = std::vector<std::variant<uint32_t, Buffer*>>;

std::string kernel_path(const char* name) { return std::string(kKernelDir) + name; }

// A slot-filled common-arg list as the descriptor's runtime list (Buffer* entries keep their bindings).
KernelDescriptor::RTArgList to_rt_list(const ArgVec& slots) {
    KernelDescriptor::RTArgList list;
    for (const auto& slot : slots) {
        std::visit([&list](auto value) { list.push_back(value); }, slot);
    }
    return list;
}

bool is_wide(DataType dtype) { return dtype == DataType::FLOAT32 || dtype == DataType::INT32; }

uint32_t narrow_of(ResultDtype result) {
    switch (result) {
        case ResultDtype::Int16: return args::narrow::INT16;
        case ResultDtype::Int8: return args::narrow::INT8;
        case ResultDtype::Uint8: return args::narrow::UINT8;
        default: return args::narrow::NONE;
    }
}

CBDescriptor make_cb(uint32_t cb_index, uint32_t pages, uint32_t page_size, DataType dtype, const CoreRangeSet& cores) {
    return CBDescriptor{
        .total_size = pages * page_size,
        .core_ranges = cores,
        .format_descriptors = {CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(cb_index),
            .data_format = datatype_to_dataformat_converter(dtype),
            .page_size = page_size}},
    };
}

// The numeric variant of a (x dtype, output dtype) pair, as the Python computes it.
struct Numerics {
    bool int_result, x_int, x_via_srca, round_output, round_input, x_int_to_float, x_float_to_int;
    uint32_t narrow;
    DataType acc_dtype;
};

Numerics numerics_of(DataType x_dtype, DataType out_dtype, ResultDtype result) {
    Numerics n{};
    n.int_result = out_dtype == DataType::INT32;
    n.x_int = x_dtype == DataType::INT32;
    n.x_via_srca = x_dtype == DataType::BFLOAT16;
    n.round_output = out_dtype == DataType::BFLOAT16;
    n.round_input = n.round_output && is_wide(x_dtype);
    n.x_int_to_float = n.x_int && !n.int_result;
    n.x_float_to_int = n.int_result && !n.x_int;
    n.narrow = narrow_of(result);
    TT_FATAL(n.narrow == args::narrow::NONE || n.int_result, "aten_cumsum: a narrow result needs an int32 holder");
    n.acc_dtype = n.int_result ? DataType::INT32 : DataType::FLOAT32;
    return n;
}

ComputeConfigDescriptor compute_config(std::vector<UnpackToDestMode> modes) {
    ComputeConfigDescriptor config;
    config.math_fidelity = MathFidelity::HiFi4;
    config.fp32_dest_acc_en = FP32_DEST_ACC_EN;
    config.dst_full_sync_en = DST_FULL_SYNC_EN;
    config.math_approx_mode = false;
    config.unpack_to_dest_mode = std::move(modes);
    return config;
}

void check_cb_ids() {
    TT_FATAL(
        args::cb::HIGHEST < hal::get_num_dataflow_buffers(),
        "aten_cumsum: circular-buffer id {} exceeds the {} circular buffers of this architecture",
        args::cb::HIGHEST,
        hal::get_num_dataflow_buffers());
}

ProgramDescriptor outer_slab_descriptor(
    const AtenCumsumParams& attrs, const Tensor& x, Tensor& out, const AtenCumsumPlan& plan) {
    const bool prod = attrs.op == ScanOp::Prod;
    const Numerics num = numerics_of(x.dtype(), out.dtype(), attrs.result);
    const auto in_page = static_cast<uint32_t>(x.buffer()->page_size());
    const auto out_page = static_cast<uint32_t>(out.buffer()->page_size());
    const uint32_t positions = plan.units;
    const uint32_t inner = plan.unit_stride;
    const uint32_t d = plan.scan_tiles;
    const bool carry = plan.slab_carry;
    const CoreRangeSet& cores = plan.all_cores;

    ProgramDescriptor desc;
    desc.cbs.push_back(make_cb(args::cb::INPUT_TILES, CB_DEPTH * plan.slab_block_tiles, in_page, x.dtype(), cores));
    desc.cbs.push_back(make_cb(args::cb::OUTPUT_TILES, CB_DEPTH * plan.slab_block_tiles, out_page, out.dtype(), cores));
    if (carry) {
        desc.cbs.push_back(make_cb(args::cb::OUTER_CARRY, 1, tile_size(num.acc_dtype), num.acc_dtype, cores));
    }

    auto dm_ct = [&](uint32_t cb, uint32_t page, const Buffer* buffer) {
        std::vector<uint32_t> ct(args::slab_dm_ct::COUNT);
        ct[args::slab_dm_ct::CB] = cb;
        ct[args::slab_dm_ct::PAGE_SIZE] = page;
        ct[args::slab_dm_ct::INNER] = inner;
        ct[args::slab_dm_ct::D] = d;
        ct[args::slab_dm_ct::T] = plan.slab_tiles;
        ct[args::slab_dm_ct::UPW] = plan.slab_upw;
        ct[args::slab_dm_ct::CARRY] = static_cast<uint32_t>(carry);
        ct[args::slab_dm_ct::WSTEPS] = plan.slab_wsteps;
        ct[args::slab_dm_ct::BLOCK_TILES] = plan.slab_block_tiles;
        ct[args::slab_dm_ct::R] = plan.slab_rows;
        TensorAccessorArgs(buffer).append_to(ct);
        return ct;
    };

    std::vector<uint32_t> compute_ct(args::slab_compute_ct::COUNT);
    compute_ct[args::slab_compute_ct::CB_IN] = args::cb::INPUT_TILES;
    compute_ct[args::slab_compute_ct::CB_OUT] = args::cb::OUTPUT_TILES;
    compute_ct[args::slab_compute_ct::CB_CARRY] = args::cb::OUTER_CARRY;
    compute_ct[args::slab_compute_ct::D] = d;
    compute_ct[args::slab_compute_ct::T] = plan.slab_tiles;
    compute_ct[args::slab_compute_ct::UPW] = plan.slab_upw;
    compute_ct[args::slab_compute_ct::CARRY] = static_cast<uint32_t>(carry);
    compute_ct[args::slab_compute_ct::WSTEPS] = plan.slab_wsteps;
    compute_ct[args::slab_compute_ct::BLOCK_TILES] = plan.slab_block_tiles;
    compute_ct[args::slab_compute_ct::HAS_EDGES] =
        static_cast<uint32_t>(plan.w_tail < tt::constants::TILE_WIDTH || plan.h_tail < tt::constants::TILE_HEIGHT);
    compute_ct[args::slab_compute_ct::X_VIA_SRCA] = static_cast<uint32_t>(num.x_via_srca);
    compute_ct[args::slab_compute_ct::ROUND_INPUT] = static_cast<uint32_t>(num.round_input);
    compute_ct[args::slab_compute_ct::ROUND_OUTPUT] = static_cast<uint32_t>(num.round_output);
    compute_ct[args::slab_compute_ct::INT_SCAN] = static_cast<uint32_t>(num.int_result);
    compute_ct[args::slab_compute_ct::X_INT_TO_FLOAT] = static_cast<uint32_t>(num.x_int_to_float);
    compute_ct[args::slab_compute_ct::X_FLOAT_TO_INT] = static_cast<uint32_t>(num.x_float_to_int);
    compute_ct[args::slab_compute_ct::NARROW] = num.narrow;
    compute_ct[args::slab_compute_ct::OP_PROD] = static_cast<uint32_t>(prod);
    compute_ct[args::slab_compute_ct::PACK_DIFFERS] = static_cast<uint32_t>(out.dtype() != num.acc_dtype);
    compute_ct[args::slab_compute_ct::R] = plan.slab_rows;

    // One entry per CB slot of the widest architecture, as jit_build requires.
    std::vector<UnpackToDestMode> modes(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    if (is_wide(x.dtype())) {
        modes[args::cb::INPUT_TILES] = UnpackToDestMode::UnpackToDestFp32;
    }
    if (carry) {
        modes[args::cb::OUTER_CARRY] = UnpackToDestMode::UnpackToDestFp32;
    }

    KernelDescriptor reader;
    reader.kernel_source = kernel_path("aten_cumsum_outer_slab_reader.cpp");
    reader.core_ranges = cores;
    reader.compile_time_args = dm_ct(args::cb::INPUT_TILES, in_page, x.buffer());
    ArgVec reader_common(args::slab_dm_common::COUNT, 0u);
    reader_common[args::slab_dm_common::ADDR] = x.buffer();
    reader_common[args::slab_dm_common::ORDER] = plan.slab_order;
    reader.emplace_common_runtime_args(to_rt_list(reader_common));
    reader.config = ReaderConfigDescriptor{};

    KernelDescriptor writer;
    writer.kernel_source = kernel_path("aten_cumsum_outer_slab_writer.cpp");
    writer.core_ranges = cores;
    writer.compile_time_args = dm_ct(args::cb::OUTPUT_TILES, out_page, out.buffer());
    ArgVec writer_common(args::slab_dm_common::COUNT, 0u);
    writer_common[args::slab_dm_common::ADDR] = out.buffer();
    writer_common[args::slab_dm_common::ORDER] = plan.slab_order;
    writer.emplace_common_runtime_args(to_rt_list(writer_common));
    writer.config = WriterConfigDescriptor{};

    KernelDescriptor compute;
    compute.kernel_source = kernel_path("aten_cumsum_outer_slab_compute.cpp");
    compute.core_ranges = cores;
    compute.compile_time_args = std::move(compute_ct);
    ArgVec compute_common(args::slab_compute_common::COUNT, 0u);
    compute_common[args::slab_compute_common::W_TILES] = plan.w_tiles;
    compute_common[args::slab_compute_common::H_TILES] = plan.h_tiles;
    compute_common[args::slab_compute_common::W_TAIL] = plan.w_tail;
    compute_common[args::slab_compute_common::H_TAIL] = plan.h_tail;
    compute_common[args::slab_compute_common::ORDER] = plan.slab_order;
    compute.emplace_common_runtime_args(to_rt_list(compute_common));
    compute.config = compute_config(std::move(modes));

    uint32_t start = 0;
    for (uint32_t i = 0; i < plan.cores.size(); ++i) {
        const CoreCoord& core = plan.cores[i];
        const uint32_t n = i < plan.num_g1 ? plan.items_1 : plan.items_2;
        ArgVec dm(args::slab_dm_rt::COUNT, 0u);
        dm[args::slab_dm_rt::START_UNIT] = start;
        dm[args::slab_dm_rt::N_UNITS] = n;
        reader.emplace_runtime_args(core, dm);
        writer.emplace_runtime_args(core, dm);
        ArgVec cmp(args::slab_compute_rt::COUNT, 0u);
        cmp[args::slab_compute_rt::N_UNITS] = n;
        cmp[args::slab_compute_rt::START_UNIT] = start;
        compute.emplace_runtime_args(core, cmp);
        start += n;
    }
    TT_FATAL(
        start == positions * plan.slabs_per_tile,
        "aten_cumsum: slab units {} != positions {} x slabs {}",
        start,
        positions,
        plan.slabs_per_tile);

    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

ProgramDescriptor stream_descriptor(
    const AtenCumsumParams& attrs, const Tensor& x, Tensor& out, const AtenCumsumPlan& plan) {
    const bool prod = attrs.op == ScanOp::Prod;
    auto* device = x.device();
    const Numerics num = numerics_of(x.dtype(), out.dtype(), attrs.result);
    const auto in_page = static_cast<uint32_t>(x.buffer()->page_size());
    const auto out_page = static_cast<uint32_t>(out.buffer()->page_size());
    TT_FATAL(
        x.dtype() == DataType::FLOAT32 || x.dtype() == DataType::BFLOAT16 || x.dtype() == DataType::INT32,
        "aten_cumsum: x dtype {} is not float32, bfloat16 or int32",
        x.dtype());
    TT_FATAL(
        out.dtype() == DataType::FLOAT32 || out.dtype() == DataType::BFLOAT16 || out.dtype() == DataType::INT32,
        "aten_cumsum: output dtype {} is not float32, bfloat16 or int32",
        out.dtype());

    const bool row_split = plan.regime == Regime::RowSplit;
    const bool outer = plan.regime == Regime::Outer;
    const bool compact = plan.compact;
    const bool alt = plan.alt_read_period != 0 || plan.alt_write_period != 0;
    const bool single_carry = num.int_result || prod;
    const CoreRangeSet& cores = plan.all_cores;
    const uint32_t regime_id = row_split                        ? args::regime::ROW_SPLIT
                               : outer                          ? args::regime::OUTER
                               : plan.regime == Regime::Columns ? args::regime::COLUMNS
                                                                : args::regime::ROWS;

    ProgramDescriptor desc;
    desc.cbs.push_back(make_cb(args::cb::INPUT_TILES, plan.cb_pages, in_page, x.dtype(), cores));
    desc.cbs.push_back(make_cb(args::cb::OUTPUT_TILES, plan.cb_pages, out_page, out.dtype(), cores));
    const uint32_t acc_page = tile_size(num.acc_dtype);
    if (outer) {
        desc.cbs.push_back(make_cb(args::cb::CARRY_HI, plan.block_units, acc_page, num.acc_dtype, cores));
        if (!single_carry) {
            desc.cbs.push_back(make_cb(args::cb::CARRY_LO, plan.block_units, acc_page, num.acc_dtype, cores));
        }
    }
    const uint32_t bands_per_tile = acc_page / BAND_BYTES;
    if (row_split) {
        desc.cbs.push_back(make_cb(args::cb::LOCAL_PREFIX, plan.local_pages, acc_page, num.acc_dtype, cores));
        desc.cbs.push_back(make_cb(args::cb::STATE_BAND, 1, acc_page, num.acc_dtype, cores));
        desc.cbs.push_back(make_cb(
            args::cb::TOTALS_GATHER, tt::div_up(plan.num_chunks - 1, bands_per_tile), acc_page, num.acc_dtype, cores));
    }
    if (plan.alt_read_period != 0) {
        desc.cbs.push_back(make_cb(args::cb::INPUT_ALT, plan.cb_pages, in_page, x.dtype(), cores));
    }
    if (plan.alt_write_period != 0) {
        desc.cbs.push_back(make_cb(args::cb::OUTPUT_ALT, plan.cb_pages, out_page, out.dtype(), cores));
    }
    if (compact) {
        desc.cbs.push_back(make_cb(args::cb::LANE_OFFSETS, 1, acc_page, num.acc_dtype, cores));
        desc.cbs.push_back(make_cb(args::cb::ZERO_PAGE, 1, out_page, out.dtype(), cores));
        if (prod) {
            // One face row of a 32-bit tile page: 4 faces of FACE_HEIGHT rows.
            const uint32_t row_bytes = in_page / 4 / tt::constants::FACE_HEIGHT;
            desc.cbs.push_back(make_cb(args::cb::IDENTITY_ROW, 1, row_bytes, x.dtype(), cores));
        }
    }

    // ---- Compile-time args ----
    auto dm_ct = [&](uint32_t cb, uint32_t page, const Buffer* buffer) {
        std::vector<uint32_t> ct(args::dm_ct::COUNT);
        ct[args::dm_ct::CB] = cb;
        ct[args::dm_ct::PAGE_SIZE] = page;
        ct[args::dm_ct::UNIT_STRIDE] = plan.unit_stride;
        ct[args::dm_ct::SCAN_TILES] = plan.scan_tiles;
        ct[args::dm_ct::BLOCK_UNITS] = plan.block_units;
        ct[args::dm_ct::BLOCK_SCAN] = plan.block_scan;
        ct[args::dm_ct::STEP_MAJOR] = static_cast<uint32_t>(outer);
        TensorAccessorArgs(buffer).append_to(ct);
        return ct;
    };
    std::vector<uint32_t> reader_ct = dm_ct(args::cb::INPUT_TILES, in_page, x.buffer());
    std::vector<uint32_t> writer_ct = dm_ct(args::cb::OUTPUT_TILES, out_page, out.buffer());

    // Semaphores of the row split: the root's band-arrival counter first.
    uint32_t sem_bands_arrived = 0;
    if (row_split) {
        const auto id = desc.find_available_semaphore_id(plan.cores.front(), tt::CoreType::WORKER);
        TT_FATAL(id.has_value(), "aten_cumsum: no free semaphore id for the band exchange");
        sem_bands_arrived = *id;
        desc.semaphores.push_back(SemaphoreDescriptor{
            .id = sem_bands_arrived, .core_type = tt::CoreType::WORKER, .core_ranges = cores, .initial_value = 0});

        const size_t ex = reader_ct.size();
        reader_ct.resize(ex + args::reader_exchange_ct::COUNT);
        reader_ct[ex + args::reader_exchange_ct::CB_STATE_BAND] = args::cb::STATE_BAND;
        reader_ct[ex + args::reader_exchange_ct::CB_TOTALS_GATHER] = args::cb::TOTALS_GATHER;
        reader_ct[ex + args::reader_exchange_ct::SEM_BANDS_ARRIVED] = sem_bands_arrived;
        reader_ct[ex + args::reader_exchange_ct::NUM_BANDS] = plan.num_chunks - 1;
        reader_ct[ex + args::reader_exchange_ct::BAND_BYTES] = BAND_BYTES;
    }
    // Positions of the compact flag slots, filled once the multicast has taken its semaphore ids.
    size_t reader_compact_base = 0;
    size_t writer_compact_base = 0;
    if (compact) {
        TT_FATAL(in_page == out_page, "row0_compact: 32-bit x and result (the writer reads x at the out page)");
        writer_compact_base = writer_ct.size();
        writer_ct.resize(writer_compact_base + args::writer_compact_ct::COUNT);
        writer_ct[writer_compact_base + args::writer_compact_ct::CB_ZERO_PAGE] = args::cb::ZERO_PAGE;
        writer_ct[writer_compact_base + args::writer_compact_ct::CB_INPUT_TILES] = args::cb::INPUT_TILES;
        writer_ct[writer_compact_base + args::writer_compact_ct::CB_DEPTH_BLOCKS] = CB_DEPTH;
        writer_ct[writer_compact_base + args::writer_compact_ct::PAD_AFTER_EXCHANGE] =
            static_cast<uint32_t>(out.memory_config().buffer_type() == BufferType::DRAM);
        TensorAccessorArgs(x.buffer()).append_to(writer_ct);

        const uint32_t identity_bits = prod ? (x.dtype() == DataType::INT32 ? 1u : kFloatOneBits) : 0u;
        reader_compact_base = reader_ct.size();
        reader_ct.resize(reader_compact_base + args::reader_compact_ct::COUNT);
        reader_ct[reader_compact_base + args::reader_compact_ct::SLOT_FILL_BITS] = identity_bits;
        reader_ct[reader_compact_base + args::reader_compact_ct::CB_IDENTITY_ROW] = args::cb::IDENTITY_ROW;
        reader_ct[reader_compact_base + args::reader_compact_ct::CB_OUTPUT_TILES] = args::cb::OUTPUT_TILES;
        reader_ct[reader_compact_base + args::reader_compact_ct::OUT_PAGE_SIZE] = out_page;
        reader_ct[reader_compact_base + args::reader_compact_ct::W_TAIL] = plan.w_tail;
        reader_ct[reader_compact_base + args::reader_compact_ct::CB_ZERO_PAGE] = args::cb::ZERO_PAGE;
        TensorAccessorArgs(out.buffer()).append_to(reader_ct);
    }
    if (alt) {
        const size_t r = reader_ct.size();
        reader_ct.resize(r + args::reader_alt_ct::COUNT);
        reader_ct[r + args::reader_alt_ct::ALT_READ_PERIOD] = plan.alt_read_period;
        reader_ct[r + args::reader_alt_ct::ALT_WRITE_PERIOD] = plan.alt_write_period;
        reader_ct[r + args::reader_alt_ct::CB_OUTPUT_ALT] = args::cb::OUTPUT_ALT;
        reader_ct[r + args::reader_alt_ct::OUT_PAGE_SIZE] = out_page;
        TensorAccessorArgs(out.buffer()).append_to(reader_ct);
        const size_t w = writer_ct.size();
        writer_ct.resize(w + args::writer_alt_ct::COUNT);
        writer_ct[w + args::writer_alt_ct::ALT_READ_PERIOD] = plan.alt_read_period;
        writer_ct[w + args::writer_alt_ct::ALT_WRITE_PERIOD] = plan.alt_write_period;
        writer_ct[w + args::writer_alt_ct::CB_INPUT_ALT] = args::cb::INPUT_ALT;
        writer_ct[w + args::writer_alt_ct::IN_PAGE_SIZE] = in_page;
        TensorAccessorArgs(x.buffer()).append_to(writer_ct);
    }

    std::vector<uint32_t> compute_ct(args::compute_ct::COUNT);
    compute_ct[args::compute_ct::CB_IN] = args::cb::INPUT_TILES;
    compute_ct[args::compute_ct::CB_OUT] = args::cb::OUTPUT_TILES;
    compute_ct[args::compute_ct::BLOCK_UNITS] = plan.block_units;
    compute_ct[args::compute_ct::BLOCK_SCAN] = plan.block_scan;
    compute_ct[args::compute_ct::W_TAIL] = compact ? tt::constants::TILE_WIDTH : plan.w_tail;
    compute_ct[args::compute_ct::H_TAIL] = compact ? tt::constants::TILE_HEIGHT : plan.h_tail;
    compute_ct[args::compute_ct::REGIME] = regime_id;
    compute_ct[args::compute_ct::CB_CARRY_HI] = args::cb::CARRY_HI;
    compute_ct[args::compute_ct::CB_CARRY_LO] = args::cb::CARRY_LO;
    compute_ct[args::compute_ct::CB_LOCAL_PREFIX] = args::cb::LOCAL_PREFIX;
    compute_ct[args::compute_ct::CB_STATE_BAND] = args::cb::STATE_BAND;
    compute_ct[args::compute_ct::CB_TOTALS_GATHER] = args::cb::TOTALS_GATHER;
    compute_ct[args::compute_ct::BANDS_PER_TILE] = bands_per_tile;
    compute_ct[args::compute_ct::X_VIA_SRCA] = static_cast<uint32_t>(num.x_via_srca);
    compute_ct[args::compute_ct::ROUND_INPUT] = static_cast<uint32_t>(num.round_input);
    compute_ct[args::compute_ct::ROUND_OUTPUT] = static_cast<uint32_t>(num.round_output);
    compute_ct[args::compute_ct::INT_SCAN] = static_cast<uint32_t>(num.int_result);
    compute_ct[args::compute_ct::X_INT_TO_FLOAT] = static_cast<uint32_t>(num.x_int_to_float);
    compute_ct[args::compute_ct::X_FLOAT_TO_INT] = static_cast<uint32_t>(num.x_float_to_int);
    compute_ct[args::compute_ct::NARROW] = num.narrow;
    compute_ct[args::compute_ct::ROW0_COMPACT_ON] = static_cast<uint32_t>(compact);
    compute_ct[args::compute_ct::CB_LANE_OFFSETS] = args::cb::LANE_OFFSETS;
    compute_ct[args::compute_ct::OP_PROD] = static_cast<uint32_t>(prod);
    compute_ct[args::compute_ct::CB_INPUT_ALT] = args::cb::INPUT_ALT;
    compute_ct[args::compute_ct::ALT_READ_PERIOD] = plan.alt_read_period;
    compute_ct[args::compute_ct::CB_OUTPUT_ALT] = args::cb::OUTPUT_ALT;
    compute_ct[args::compute_ct::ALT_WRITE_PERIOD] = plan.alt_write_period;

    // ---- Kernels ----
    KernelDescriptor::Defines dm_defines;
    if (row_split) {
        dm_defines.emplace_back("ROW_SPLIT_EXCHANGE", "1");
    }
    if (compact) {
        dm_defines.emplace_back("ROW0_COMPACT", "1");
    }
    if (alt) {
        dm_defines.emplace_back("ALT_NOC_DATAFLOW", "1");
    }

    KernelDescriptor reader;
    reader.kernel_source = kernel_path("aten_cumsum_reader.cpp");
    reader.core_ranges = cores;
    reader.defines = dm_defines;
    reader.config = ReaderConfigDescriptor{};

    KernelDescriptor writer;
    writer.kernel_source = kernel_path("aten_cumsum_writer.cpp");
    writer.core_ranges = cores;
    writer.defines = dm_defines;
    writer.config = WriterConfigDescriptor{};

    // Each DM kernel's own tensor; the row split's both-NoC and row0_compact dataflows also move the other one (the
    // reader writes result blocks / rows, the writer reads x).
    if (row_split) {
        reader.emplace_common_runtime_args({x.buffer(), out.buffer()});
        writer.emplace_common_runtime_args({out.buffer(), x.buffer()});
    } else {
        reader.emplace_common_runtime_args({x.buffer()});
        writer.emplace_common_runtime_args({out.buffer()});
    }
    const uint32_t reader_common_count =
        row_split ? args::reader_common::ROW_SPLIT_COUNT : args::reader_common::BASE_COUNT;
    const uint32_t writer_common_count =
        row_split ? args::writer_common::ROW_SPLIT_COUNT : args::writer_common::BASE_COUNT;
    TT_FATAL(
        reader.common_runtime_args.size() == reader_common_count &&
            writer.common_runtime_args.size() == writer_common_count,
        "aten_cumsum: common runtime argument layout is out of sync with aten_cumsum_args.hpp");

    std::vector<UnpackToDestMode> modes(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    if (is_wide(x.dtype())) {
        modes[args::cb::INPUT_TILES] = UnpackToDestMode::UnpackToDestFp32;
    }
    modes[args::cb::INPUT_ALT] = modes[args::cb::INPUT_TILES];
    if (outer) {
        modes[args::cb::CARRY_HI] = UnpackToDestMode::UnpackToDestFp32;
        if (!single_carry) {
            modes[args::cb::CARRY_LO] = UnpackToDestMode::UnpackToDestFp32;
        }
    }
    if (row_split) {
        modes[args::cb::LOCAL_PREFIX] = UnpackToDestMode::UnpackToDestFp32;
        modes[args::cb::TOTALS_GATHER] = UnpackToDestMode::UnpackToDestFp32;
    }
    if (compact) {
        modes[args::cb::LANE_OFFSETS] = UnpackToDestMode::UnpackToDestFp32;
    }

    KernelDescriptor compute;
    compute.kernel_source = kernel_path("aten_cumsum_compute.cpp");
    compute.core_ranges = cores;
    compute.compile_time_args = std::move(compute_ct);
    compute.config = compute_config(std::move(modes));
    // The values every core shares: stream_outer's extents; the line regimes' unit-edge period.
    const uint32_t unit_period = plan.regime == Regime::Columns ? plan.w_tiles : plan.h_tiles;
    if (outer) {
        compute.common_runtime_args.assign(args::compute_outer_common::COUNT, 0u);
        compute.common_runtime_args[args::compute_outer_common::SCAN_TILES] = plan.scan_tiles;
        compute.common_runtime_args[args::compute_outer_common::W_TILES] = plan.w_tiles;
        compute.common_runtime_args[args::compute_outer_common::H_TILES] = plan.h_tiles;
    } else {
        compute.common_runtime_args.assign(args::compute_common::COUNT, 0u);
        compute.common_runtime_args[args::compute_common::UNIT_PERIOD] = unit_period;
    }

    // ---- Per-core runtime args ----
    std::vector<std::array<PadRun, 2>> pad_runs;
    if (compact) {
        pad_runs = row0_pad_runs(device, plan.cores, out);
    }
    for (uint32_t i = 0; i < plan.cores.size(); ++i) {
        const CoreCoord& core = plan.cores[i];
        const CoreAssignment& a = plan.assignments[i];
        const uint32_t k = a.chunk;

        ArgVec r(args::reader_rt::BASE_COUNT, 0u);
        r[args::reader_rt::START_UNIT] = a.start_unit;
        r[args::reader_rt::CORE_UNITS] = a.core_units;
        r[args::reader_rt::START_S] = a.start_s;
        r[args::reader_rt::CORE_S] = a.core_s;
        ArgVec w(args::writer_rt::BASE_COUNT, 0u);
        w[args::writer_rt::START_UNIT] = a.start_unit;
        w[args::writer_rt::CORE_UNITS] = a.core_units;
        w[args::writer_rt::START_S] = a.start_s;
        w[args::writer_rt::CORE_S] = a.core_s;

        ArgVec c;
        if (outer) {
            c.assign(args::compute_outer_rt::COUNT, 0u);
            c[args::compute_outer_rt::CORE_UNITS] = a.core_units;
            c[args::compute_outer_rt::FIRST_MATRIX_TILE] = a.start_unit % (plan.w_tiles * plan.h_tiles);
        } else {
            c.assign(row_split ? args::compute_rt::ROW_SPLIT_COUNT : args::compute_rt::BASE_COUNT, 0u);
            c[args::compute_rt::CORE_UNITS] = a.core_units;
            c[args::compute_rt::CORE_S] = tt::div_up(a.core_s, plan.rows_per_page);
            c[args::compute_rt::S_EDGE_POS] =
                a.start_s + a.core_s == plan.scan_tiles ? plan.scan_tiles - 1 - a.start_s : args::NO_EDGE;
            c[args::compute_rt::UNIT_PHASE0] = a.start_unit % unit_period;
        }

        if (row_split) {
            const uint32_t gather_tiles = tt::div_up(k, bands_per_tile);
            const CoreCoord root = device->worker_core_from_logical_core(plan.cores[i - k]);
            const uint32_t exports_band = static_cast<uint32_t>(k + 1 < plan.num_chunks);
            r.resize(args::reader_rt::EXCHANGE_COUNT, 0u);
            r[args::reader_rt::CHUNK_INDEX] = k;
            r[args::reader_rt::GATHER_TILES] = gather_tiles;
            r[args::reader_rt::ROOT_X] = static_cast<uint32_t>(root.x);
            r[args::reader_rt::ROOT_Y] = static_cast<uint32_t>(root.y);
            r[args::reader_rt::EXPORTS_BAND] = exports_band;
            if (compact) {
                const auto& [writer_run, reader_run] = pad_runs[i];
                r.resize(args::reader_rt::COMPACT_COUNT, 0u);
                r[args::reader_rt::PAD_FIRST] = reader_run[0];
                r[args::reader_rt::PAD_STRIDE] = reader_run[1];
                r[args::reader_rt::PAD_COUNT] = reader_run[2];
                w.resize(args::writer_rt::COMPACT_COUNT, 0u);
                w[args::writer_rt::PAD_FIRST] = writer_run[0];
                w[args::writer_rt::PAD_STRIDE] = writer_run[1];
                w[args::writer_rt::PAD_COUNT] = writer_run[2];
            }
            c[args::compute_rt::CHUNK_INDEX] = k;
            c[args::compute_rt::GATHER_TILES] = gather_tiles;
            c[args::compute_rt::EXPORTS_BAND] = exports_band;
        }
        reader.emplace_runtime_args(core, r);
        writer.emplace_runtime_args(core, w);
        compute.emplace_runtime_args(core, c);
    }

    if (row_split) {
        // One multicast channel per row of K consecutive cores; chunk 0 is the fixed sender.
        const ttnn::kernel_lib::host::Mcast mcast(
            *device,
            ttnn::kernel_lib::host::McastConfig{.noc = NOC::NOC_0, .handshake = false},
            cores,
            plan.num_chunks,
            ttnn::kernel_lib::host::McastFixedSenderConfig{.sender_index = 0});
        const auto first_id = desc.find_available_semaphore_id(plan.cores.front(), tt::CoreType::WORKER);
        TT_FATAL(first_id.has_value(), "aten_cumsum: no free semaphore id for the band multicast");
        // Reader compile-time args are complete except the compact flag ids, whose slots precede the multicast's.
        reader.compile_time_args = std::move(reader_ct);
        const std::array<std::reference_wrapper<KernelDescriptor>, 1> attached{std::ref(reader)};
        mcast.attach(desc, args::BANDS_MCAST_PREFIX, attached, *first_id);
        if (compact) {
            // The read split's and the exchange's flag words, each pushed before the next id is taken (every
            // semaphore of this program spans the same cores, so an id free on the first core is free on all).
            auto add_flag = [&] {
                const auto id = desc.find_available_semaphore_id(plan.cores.front(), tt::CoreType::WORKER);
                TT_FATAL(id.has_value(), "aten_cumsum: no free semaphore id for the row0_compact flags");
                desc.semaphores.push_back(SemaphoreDescriptor{
                    .id = *id, .core_type = tt::CoreType::WORKER, .core_ranges = cores, .initial_value = 0});
                return *id;
            };
            const uint32_t sem_reserved = add_flag();
            const uint32_t sem_landed = add_flag();
            const uint32_t sem_exch_done = add_flag();
            auto& rct = reader.compile_time_args;
            rct[reader_compact_base + args::reader_compact_ct::SEM_RESERVED] = sem_reserved;
            rct[reader_compact_base + args::reader_compact_ct::SEM_LANDED] = sem_landed;
            rct[reader_compact_base + args::reader_compact_ct::SEM_EXCH_DONE] = sem_exch_done;
            writer_ct[writer_compact_base + args::writer_compact_ct::SEM_RESERVED] = sem_reserved;
            writer_ct[writer_compact_base + args::writer_compact_ct::SEM_LANDED] = sem_landed;
            writer_ct[writer_compact_base + args::writer_compact_ct::SEM_EXCH_DONE] = sem_exch_done;
        }
    } else {
        reader.compile_time_args = std::move(reader_ct);
    }
    writer.compile_time_args = std::move(writer_ct);

    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

}  // namespace

PlanInputs plan_inputs(const AtenCumsumParams& attrs, const Tensor& x) {
    const auto& shape = x.logical_shape();
    PlanInputs in;
    in.shape.reserve(shape.rank());
    for (size_t i = 0; i < shape.rank(); ++i) {
        in.shape.push_back(shape[static_cast<int32_t>(i)]);
    }
    in.dim = attrs.dim;
    in.dim_kind = attrs.dim_kind;
    in.x_wide = is_wide(x.dtype());
    in.out_wide = is_wide(attrs.output_dtype);
    const CoreCoord grid = x.device()->compute_with_storage_grid_size();
    in.grid_x = static_cast<uint32_t>(grid.x);
    in.grid_y = static_cast<uint32_t>(grid.y);
    return in;
}

ProgramDescriptor AtenCumsumProgramFactory::create_descriptor(
    const AtenCumsumParams& attrs, const AtenCumsumInputs& t, Tensor& output) {
    check_cb_ids();
    const AtenCumsumPlan& plan = solve_plan(plan_inputs(attrs, t.x));
    TT_FATAL(
        t.x.buffer()->num_pages() == static_cast<size_t>(plan.units) * plan.scan_tiles,
        "aten_cumsum: page count {} != units {} x scan tiles {}",
        t.x.buffer()->num_pages(),
        plan.units,
        plan.scan_tiles);
    TT_FATAL(output.buffer()->num_pages() == t.x.buffer()->num_pages(), "aten_cumsum: output page count != x's");
    if (plan.regime == Regime::OuterSlab) {
        return outer_slab_descriptor(attrs, t.x, output, plan);
    }
    return stream_descriptor(attrs, t.x, output, plan);
}

void AtenCumsumProgramFactory::override_runtime_arguments(
    Program& program,
    const AtenCumsumParams& attrs,
    const AtenCumsumInputs& t,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // The key pins the plan, every CB and every per-core arg; a hit writes only the tensor addresses, all of them
    // common args: x's in the reader's slot 0 and the output's in the writer's slot 0 (both programs), and in the row
    // split (a last-dim scan, whose DM kernels also move the other tensor) the other tensor's in slot 1 of each. The
    // outer-slab program (an outer-dim scan) keeps its unit order in slot 1.
    static_assert(
        static_cast<uint32_t>(args::reader_common::X_ADDR) == static_cast<uint32_t>(args::slab_dm_common::ADDR));
    static_assert(
        static_cast<uint32_t>(args::writer_common::OUT_ADDR) == static_cast<uint32_t>(args::slab_dm_common::ADDR));
    const uint32_t x_addr = t.x.buffer()->address();
    const uint32_t out_addr = output.buffer()->address();
    auto& reader_common = GetCommonRuntimeArgs(program, args::kernel::READER);
    auto& writer_common = GetCommonRuntimeArgs(program, args::kernel::WRITER);
    const bool row_split =
        attrs.dim_kind == DimKind::Last && reader_common.size() == args::reader_common::ROW_SPLIT_COUNT;
    // The slots hold what the last call wrote: a hit that repeats it writes nothing.
    if (reader_common[args::reader_common::X_ADDR] == x_addr &&
        writer_common[args::writer_common::OUT_ADDR] == out_addr &&
        (!row_split || (reader_common[args::reader_common::OUT_ADDR] == out_addr &&
                        writer_common[args::writer_common::X_ADDR] == x_addr))) {
        return;
    }
    reader_common[args::reader_common::X_ADDR] = x_addr;
    writer_common[args::writer_common::OUT_ADDR] = out_addr;
    if (row_split) {
        reader_common[args::reader_common::OUT_ADDR] = out_addr;
        writer_common[args::writer_common::X_ADDR] = x_addr;
    }
}

}  // namespace ttnn::operations::aten_cumsum
