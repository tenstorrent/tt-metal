// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_reduce_program_factory.hpp"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/circular_buffer_constants.h>
#include <tt-metalium/constants.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/math.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/tensor/tensor_types.hpp>

#include "aten_reduce_planner.hpp"
#include "kernels/aten_reduce_args.hpp"

namespace ttnn::operations::aten_reduce {

using namespace tt::tt_metal;
namespace ar = ::aten_reduce;

namespace {

constexpr const char* kAtenReduceKernelDir = "ttnn/cpp/ttnn/operations/aten_reduce/device/kernels/";

// Semaphores per core (tt_metal semaphore.hpp); the gather counter and the flag source take two of them, so more
// contributors than the rest fall back to the counter signal.
constexpr uint32_t kSemaphoresPerCore = 16;
constexpr uint32_t kMaxGatherFlags = kSemaphoresPerCore - 2;
// A float sum / mean masks with 0.0f: the op's identity bits (the reader's mask CT args are 0 on every plan).
constexpr uint32_t kSumIdentityBits = 0;
// Rows per SFPU row group: a sum / mean member ships its partial's valid rows rounded up to whole groups.
constexpr uint32_t kRowsPerGroup = 4;
// row_packed landing slots start aligned to Blackhole's DRAM read alignment (the reader's land_stride).
constexpr uint32_t kLandingAlignBytes = 64;

std::string aten_reduce_kernel_path(const char* name) { return std::string(kAtenReduceKernelDir) + name; }

bool aten_reduce_select_is_min(ReduceOp op) {
    return op == ReduceOp::AMIN || op == ReduceOp::MIN || op == ReduceOp::ARGMIN;
}

struct AtenReduceFold {
    uint32_t transform = 0;
    uint32_t combine = 0;
    uint32_t post = 0;
    uint32_t one = 0;
};

// The Python's fold_config: (transform, combine, post, one) of op's elementwise fold, nullopt when op is not a fold.
std::optional<AtenReduceFold> aten_reduce_fold_config(ReduceOp op, planner::DtypeClass dclass, DataType out_dtype) {
    using planner::DtypeClass;
    const uint32_t one = out_dtype == DataType::INT32 ? 1u : ar::fold::FLOAT32_ONE_BITS;
    if (op == ReduceOp::SUM && dclass == DtypeClass::BOOL) {
        return AtenReduceFold{ar::fold::XF_NONZERO, ar::fold::C_IADD, ar::fold::P_NONE, 0};
    }
    if (op == ReduceOp::PROD) {
        if (dclass == DtypeClass::BOOL) {
            return AtenReduceFold{ar::fold::XF_ZERO, ar::fold::C_OR, ar::fold::P_ISZERO, one};
        }
        if (dclass == DtypeClass::INT32) {
            return AtenReduceFold{ar::fold::XF_NONE, ar::fold::C_IMUL, ar::fold::P_NONE, 0};
        }
        return AtenReduceFold{ar::fold::XF_NONE, ar::fold::C_FMUL, ar::fold::P_NONE, 0};
    }
    if (op == ReduceOp::ALL) {
        return AtenReduceFold{ar::fold::XF_ZERO, ar::fold::C_OR, ar::fold::P_ISZERO, one};
    }
    if (op == ReduceOp::ANY) {
        return AtenReduceFold{ar::fold::XF_NONZERO, ar::fold::C_OR, ar::fold::P_NONZERO, one};
    }
    return std::nullopt;
}

// The Python's _pad_mask_args: the compute PadCursor's periods (the same on every core); a core's counters are its
// stream position s0 mod w_mod and mod h_mod.
struct AtenReducePadMask {
    uint32_t w_mod = 1;
    uint32_t h_mod = 1;
    uint32_t h_thr = 1;
};

AtenReducePadMask aten_reduce_pad_mask(const planner::StreamGeometry& geo) {
    AtenReducePadMask pad;
    if (geo.mask_w_cols != 0) {
        pad.w_mod = geo.red_axes[0][0];
    }
    if (geo.mask_h_rows != 0) {
        uint32_t inner = 1;
        for (uint32_t i = 0; i < geo.h_axis; ++i) {
            inner *= geo.red_axes[i][0];
        }
        pad.h_mod = inner * geo.red_axes[geo.h_axis][0];
        pad.h_thr = inner * (geo.red_axes[geo.h_axis][0] - 1);
    }
    return pad;
}

void aten_reduce_add_cb(
    ProgramDescriptor& desc,
    uint32_t index,
    uint32_t num_pages,
    uint32_t page_size,
    DataType dtype,
    const CoreRangeSet& cores) {
    desc.cbs.push_back(CBDescriptor{
        .total_size = num_pages * page_size,
        .core_ranges = cores,
        .format_descriptors = {CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(index),
            .data_format = datatype_to_dataformat_converter(dtype),
            .page_size = page_size,
        }},
    });
}

uint32_t aten_reduce_push_semaphore(ProgramDescriptor& desc, const CoreRangeSet& cores) {
    const CoreCoord probe = cores.ranges().front().start_coord;
    const auto id = desc.find_available_semaphore_id(probe, tt::CoreType::WORKER);
    TT_FATAL(id.has_value(), "aten_reduce: no free semaphore id on core {}", probe);
    desc.semaphores.push_back(SemaphoreDescriptor{
        .id = *id,
        .core_type = tt::CoreType::WORKER,
        .core_ranges = cores,
        .initial_value = 0,
    });
    return *id;
}

}  // namespace

ProgramDescriptor AtenReduceProgramFactory::create_descriptor(
    const AtenReduceParams& attrs, const AtenReduceInputs& tensor_args, AtenReduceOutputs& outputs) {
    TT_FATAL(
        ar::cb::MAX_ID < hal::get_num_dataflow_buffers(),
        "aten_reduce: circular-buffer id {} exceeds the {} circular buffers of this architecture",
        ar::cb::MAX_ID,
        hal::get_num_dataflow_buffers());

    const Tensor& x = tensor_args.input;
    const planner::ReducePlan& plan = planner::get_plan(planner::plan_inputs(attrs, x));
    const planner::StreamGeometry& geo = plan.geometry;
    auto* device = x.device();

    const std::optional<Tensor>& values = outputs[output_slot::VALUES];
    const std::optional<Tensor>& indices = outputs[output_slot::INDICES];
    const bool select = planner::is_select(attrs.op);
    const bool emit_values = values.has_value();
    const bool with_indices = indices.has_value();
    TT_FATAL(emit_values || with_indices, "aten_reduce: the op has no output");
    const Tensor& primary = emit_values ? *values : *indices;
    const planner::DtypeClass dclass = planner::dtype_class(attrs.src);
    const bool int_x = x.dtype() == DataType::INT32;
    const std::optional<AtenReduceFold> fold =
        select ? std::nullopt : aten_reduce_fold_config(attrs.op, dclass, values->dtype());

    const CoreRangeSet& all_cores = plan.core_range_set;
    const uint32_t g = plan.cores_per_row;
    const bool grouped = g > 1;
    const bool general = plan.general;
    const bool point_gather = plan.point_gather;
    const bool row_packed = plan.row_packed;
    TT_FATAL(!fold.has_value() || general, "aten_reduce: the elementwise fold runs on the general stream");
    TT_FATAL(!int_x || general, "aten_reduce: an int32 x runs on the general stream");
    TT_FATAL(!select || general, "aten_reduce: the index-carrying selections run on the general stream");
    TT_FATAL(
        !(point_gather || row_packed) || (select && general), "aten_reduce: R8's levers are the general selections'");
    TT_FATAL(
        !row_packed || (geo.red_index_strides[0] == tt::constants::TILE_WIDTH && geo.lane_s_w == 1),
        "aten_reduce: row_packed: W index stride 1");

    const bool sum_combine = general && grouped && !select && !fold.has_value();
    const uint32_t sum_rows =
        sum_combine ? kRowsPerGroup * tt::div_up(std::min(tt::constants::TILE_HEIGHT, geo.out_h), kRowsPerGroup) : 0;
    const uint32_t sum_per_page =
        (sum_rows > 0 && sum_rows <= tt::constants::FACE_HEIGHT) ? 2 * (tt::constants::FACE_HEIGHT / sum_rows) : 1;
    uint32_t gather_tiles = 0;
    if (grouped) {
        gather_tiles = general ? (point_gather ? 1 : tt::div_up(g, sum_per_page))
                               : tt::div_up(g - 1, ar::LAST_DIM_PARTIALS_PER_PAGE);
    }
    const bool assembled = general && geo.placement != ar::place::DIRECT;
    const bool bf16_input = x.dtype() == DataType::BFLOAT16;
    const bool round_bf16 =
        !select && values->dtype() == DataType::BFLOAT16 && (!fold.has_value() || attrs.op == ReduceOp::PROD);
    const bool pack_values = !select || emit_values || grouped;
    DataType accumulator_dtype = DataType::FLOAT32;
    if (select) {
        accumulator_dtype = DataType::INT32;
    } else if (fold.has_value()) {
        accumulator_dtype = fold->combine == ar::fold::C_FMUL ? DataType::FLOAT32 : DataType::INT32;
    } else {
        accumulator_dtype = int_x ? DataType::INT32 : DataType::FLOAT32;
    }
    DataType unit_dtype = accumulator_dtype;
    if (!grouped) {
        unit_dtype = emit_values ? values->dtype() : DataType::FLOAT32;
    }
    const bool value_direct = select && !with_indices && general && geo.collapse == ar::collapse::ROW &&
                              geo.placement == ar::place::COL_TO_COL && !row_packed && !point_gather;

    const auto x_page_bytes = static_cast<uint32_t>(x.buffer()->page_size());
    const auto out_page_bytes = static_cast<uint32_t>(primary.buffer()->page_size());
    const uint32_t unit_page_bytes = tile_size(unit_dtype);
    const uint32_t idx_page_bytes = tile_size(DataType::INT32);
    const uint32_t partial_page_bytes = tile_size(DataType::FLOAT32);
    const uint32_t scaler_page_bytes = tile_size(DataType::BFLOAT16);

    // ---- circular buffers: one descriptor each over all cores (identical layout => identical gather slots) ----
    ProgramDescriptor desc;
    aten_reduce_add_cb(
        desc, ar::cb::INPUT_TILES, plan.input_buffer_depth * plan.read_batch_tiles, x_page_bytes, x.dtype(), all_cores);
    aten_reduce_add_cb(desc, ar::cb::REDUCE_SCALER, 1, scaler_page_bytes, DataType::BFLOAT16, all_cores);
    const uint32_t landing_slots = row_packed ? plan.row_landing_slots : 0;
    if (landing_slots > 0) {
        constexpr uint32_t faces_per_tile = (tt::constants::TILE_HEIGHT / tt::constants::FACE_HEIGHT) *
                                            (tt::constants::TILE_WIDTH / tt::constants::FACE_WIDTH);
        const uint32_t face_bytes = x_page_bytes / faces_per_tile;
        const uint32_t row_bytes = face_bytes / tt::constants::FACE_HEIGHT;
        const uint32_t land_sub_bytes =
            plan.row_landing_rows * tt::round_up(face_bytes + row_bytes, kLandingAlignBytes);
        aten_reduce_add_cb(desc, ar::cb::ROW_LANDING, landing_slots, land_sub_bytes, x.dtype(), all_cores);
    }
    if (general) {
        if (pack_values) {
            aten_reduce_add_cb(
                desc, ar::cb::UNIT_RESULTS, plan.output_buffer_depth, unit_page_bytes, unit_dtype, all_cores);
        }
        if (with_indices) {
            aten_reduce_add_cb(
                desc, ar::cb::UNIT_INDICES, plan.output_buffer_depth, idx_page_bytes, DataType::INT32, all_cores);
        }
        if (assembled) {
            if (pack_values) {
                aten_reduce_add_cb(desc, ar::cb::ASSEMBLY_SCRATCH, 1, unit_page_bytes, unit_dtype, all_cores);
            }
            if (with_indices) {
                aten_reduce_add_cb(desc, ar::cb::INDEX_SCRATCH, 1, idx_page_bytes, DataType::INT32, all_cores);
            }
        }
        if (grouped) {
            if (emit_values) {
                aten_reduce_add_cb(desc, ar::cb::OUTPUT_TILES, 1, out_page_bytes, values->dtype(), all_cores);
            }
            if (with_indices) {
                aten_reduce_add_cb(desc, ar::cb::OUTPUT_INDICES, 1, idx_page_bytes, DataType::INT32, all_cores);
            }
        }
    } else {
        aten_reduce_add_cb(
            desc, ar::cb::OUTPUT_TILES, plan.output_buffer_depth, out_page_bytes, values->dtype(), all_cores);
        aten_reduce_add_cb(desc, ar::cb::SLICE_ACCUMULATOR, 1, partial_page_bytes, DataType::FLOAT32, all_cores);
        if (grouped) {
            aten_reduce_add_cb(desc, ar::cb::COLLAPSED_PARTIAL, 1, partial_page_bytes, DataType::FLOAT32, all_cores);
        }
    }

    // ---- semaphores: the gather counter, then (flags) the flag source and one flag per member ----
    uint32_t gather_signal = ar::gather_signal::COUNTER;
    uint32_t sem_gather_id = 0;
    std::optional<uint32_t> sem_flag_source;
    std::optional<uint32_t> sem_flag_base;
    if (grouped) {
        aten_reduce_add_cb(
            desc, ar::cb::GATHERED_PARTIALS, gather_tiles, partial_page_bytes, accumulator_dtype, all_cores);
        if (with_indices && !point_gather) {
            aten_reduce_add_cb(
                desc, ar::cb::GATHERED_INDICES, gather_tiles, partial_page_bytes, DataType::INT32, all_cores);
        }
        sem_gather_id = aten_reduce_push_semaphore(desc, all_cores);
        uint32_t flag_semaphores = 0;  // the flag source plus one flag per signalling member
        if (!general && g - 1 <= kMaxGatherFlags) {
            flag_semaphores = g;
        }
        if (sum_combine && g <= kMaxGatherFlags) {
            flag_semaphores = g + 1;
        }
        if (flag_semaphores > 0) {
            gather_signal = ar::gather_signal::FLAGS;
            for (uint32_t i = 0; i < flag_semaphores; ++i) {
                const uint32_t id = aten_reduce_push_semaphore(desc, all_cores);
                if (i == 0) {
                    sem_flag_source = id;
                } else if (i == 1) {
                    sem_flag_base = id;
                }
            }
        }
    }
    // Without flags the kernels compile the flag ids but never use them: the ids after the gather counter.
    const uint32_t flag_source_id = sem_flag_source.value_or(sem_gather_id + 1);
    const uint32_t flag_base_id = sem_flag_base.value_or(flag_source_id + 1);

    // ---- reader ----
    KernelDescriptor reader;
    reader.kernel_source = aten_reduce_kernel_path("aten_reduce_reader.cpp");
    reader.core_ranges = all_cores;
    {
        std::vector<uint32_t> ct(ar::reader_ct::COUNT, 0u);
        ct[ar::reader_ct::CB_INPUT_TILES] = ar::cb::INPUT_TILES;
        ct[ar::reader_ct::CB_GATHERED_PARTIALS] = ar::cb::GATHERED_PARTIALS;
        ct[ar::reader_ct::READ_BATCH_TILES] = plan.read_batch_tiles;
        ct[ar::reader_ct::INPUT_BUFFER_DEPTH] = plan.input_buffer_depth;
        ct[ar::reader_ct::CORES_PER_ROW] = g;
        ct[ar::reader_ct::SEM_GATHER_ID] = sem_gather_id;
        ct[ar::reader_ct::X_PAGE_BYTES] = x_page_bytes;
        // selections, folds and (Perf 1) sums all mask in compute: the reader's mask is compiled out on every plan
        ct[ar::reader_ct::MASK_W_COLS] = 0;
        ct[ar::reader_ct::MASK_H_ROWS] = 0;
        ct[ar::reader_ct::H_AXIS] = geo.h_axis;
        ct[ar::reader_ct::IDENTITY_BITS] = kSumIdentityBits;
        ct[ar::reader_ct::ROW_CURSOR] = (!general || geo.is_last_dim_keepdim()) ? 1 : 0;
        ct[ar::reader_ct::GATHER_SIGNAL] = gather_signal;
        ct[ar::reader_ct::SEM_FLAG_BASE] = flag_base_id;
        ct[ar::reader_ct::CB_GATHERED_INDICES] = ar::cb::GATHERED_INDICES;
        ct[ar::reader_ct::WITH_INDICES] = (with_indices && grouped && !point_gather) ? 1 : 0;
        ct[ar::reader_ct::FACE_SPARSE] = plan.face_sparse ? 1 : 0;
        ct[ar::reader_ct::ROW_PACKED] = row_packed ? 1 : 0;
        ct[ar::reader_ct::CB_ROW_LANDING] = ar::cb::ROW_LANDING;
        ct[ar::reader_ct::LANDING_SLOTS] = landing_slots;
        ct[ar::reader_ct::LANDING_ROWS] = landing_slots > 0 ? plan.row_landing_rows : 0;
        ct[ar::reader_ct::FS_KIND] = plan.general_face_sparse[0];
        ct[ar::reader_ct::FS_AXIS] = plan.general_face_sparse[1];
        ct[ar::reader_ct::SUM_PER_PAGE] = general ? sum_per_page : ar::LAST_DIM_PARTIALS_PER_PAGE;
        TensorAccessorArgs(*x.buffer()).append_to(ct);
        reader.compile_time_args = std::move(ct);
    }
    {
        KernelDescriptor::RTArgList common;
        common.push_back(x.buffer());      // reader_common::X_ADDR
        common.append(geo.reader_args());  // from reader_common::GEOMETRY
        reader.emplace_common_runtime_args(common);
    }
    reader.config = ReaderConfigDescriptor{};

    // ---- writer ----
    KernelDescriptor writer;
    writer.kernel_source = aten_reduce_kernel_path("aten_reduce_writer.cpp");
    writer.core_ranges = all_cores;
    {
        std::vector<uint32_t> ct(ar::writer_ct::COUNT, 0u);
        ct[ar::writer_ct::CB_OUTPUT_TILES] = ar::cb::OUTPUT_TILES;
        ct[ar::writer_ct::CB_COLLAPSED_PARTIAL] = ar::cb::COLLAPSED_PARTIAL;
        ct[ar::writer_ct::CB_GATHERED_PARTIALS] = ar::cb::GATHERED_PARTIALS;
        ct[ar::writer_ct::CB_REDUCE_SCALER] = ar::cb::REDUCE_SCALER;
        ct[ar::writer_ct::CORES_PER_ROW] = g;
        ct[ar::writer_ct::SEM_GATHER_ID] = sem_gather_id;
        ct[ar::writer_ct::OUT_PAGE_BYTES] = out_page_bytes;
        ct[ar::writer_ct::PARTIAL_PAGE_BYTES] = partial_page_bytes;
        ct[ar::writer_ct::H_VALID_ROWS] = plan.h_valid_rows;
        ct[ar::writer_ct::GENERAL_DIMS] = general ? 1 : 0;
        ct[ar::writer_ct::CB_UNIT_RESULTS] = ar::cb::UNIT_RESULTS;
        ct[ar::writer_ct::CB_ASSEMBLY_SCRATCH] = ar::cb::ASSEMBLY_SCRATCH;
        ct[ar::writer_ct::PLACEMENT] = general ? geo.placement : ar::place::DIRECT;
        ct[ar::writer_ct::OUT_H_VALID] = general ? geo.out_h % tt::constants::TILE_HEIGHT : 0;
        ct[ar::writer_ct::OUT_W_VALID] = general ? geo.out_w % tt::constants::TILE_WIDTH : 0;
        ct[ar::writer_ct::GATHER_SIGNAL] = gather_signal;
        ct[ar::writer_ct::SEM_FLAG_SOURCE] = flag_source_id;
        ct[ar::writer_ct::SEM_FLAG_BASE] = flag_base_id;
        ct[ar::writer_ct::EMIT_VALUES] = emit_values ? 1 : 0;
        ct[ar::writer_ct::WITH_INDICES] = with_indices ? 1 : 0;
        ct[ar::writer_ct::CB_UNIT_INDICES] = ar::cb::UNIT_INDICES;
        ct[ar::writer_ct::CB_INDEX_SCRATCH] = ar::cb::INDEX_SCRATCH;
        ct[ar::writer_ct::CB_GATHERED_INDICES] = ar::cb::GATHERED_INDICES;
        ct[ar::writer_ct::CB_OUTPUT_INDICES] = ar::cb::OUTPUT_INDICES;
        ct[ar::writer_ct::UNIT_PAGE_BYTES] = unit_page_bytes;
        ct[ar::writer_ct::IDX_PAGE_BYTES] = idx_page_bytes;
        ct[ar::writer_ct::ZERO_ROOT_PADDING] = (fold.has_value() || (select && int_x)) ? 1 : 0;
        ct[ar::writer_ct::POINT_GATHER] = point_gather ? 1 : 0;
        ct[ar::writer_ct::SUM_ROWS] = sum_rows;
        ct[ar::writer_ct::SUM_PER_PAGE] = sum_per_page;
        ct[ar::writer_ct::VALUE_DIRECT] = value_direct ? 1 : 0;
        TensorAccessorArgs(*primary.buffer()).append_to(ct);
        TensorAccessorArgs(with_indices ? *indices->buffer() : *primary.buffer()).append_to(ct);
        writer.compile_time_args = std::move(ct);
    }
    {
        KernelDescriptor::RTArgList common;
        common.push_back(primary.buffer());  // writer_common::OUT_ADDR
        if (general) {
            common.push_back(geo.out_tile_rows());  // writer_general_common::OUT_TILE_ROWS
            common.push_back(geo.out_tile_cols());
            common.push_back(geo.out_h);
            common.push_back(geo.out_w);
            common.push_back(geo.unit_row_stride != 0 ? 1u : 0u);
            common.push_back(geo.unit_col_stride != 0 ? 1u : 0u);  // writer_general_common::HAS_UNIT_COLS
            if (with_indices) {
                common.push_back(indices->buffer());  // writer_general_common::IDX_ADDR
            }
        } else {
            common.push_back(plan.h_tiles);  // writer_last_dim_common::H_TILES
        }
        writer.emplace_common_runtime_args(common);
        size_t writer_common_count = ar::writer_last_dim_common::COUNT;
        if (general) {
            writer_common_count = with_indices ? ar::writer_general_common::COUNT : ar::writer_general_common::IDX_ADDR;
        }
        TT_FATAL(
            writer.common_runtime_args.size() == writer_common_count,
            "aten_reduce: writer common args out of sync with aten_reduce_args.hpp");
    }
    writer.config = WriterConfigDescriptor{};

    // ---- compute ----
    KernelDescriptor compute;
    compute.kernel_source = aten_reduce_kernel_path("aten_reduce_compute.cpp");
    compute.core_ranges = all_cores;
    {
        std::vector<uint32_t> ct(ar::compute_ct::COUNT, 0u);
        ct[ar::compute_ct::CB_INPUT_TILES] = ar::cb::INPUT_TILES;
        ct[ar::compute_ct::CB_REDUCE_SCALER] = ar::cb::REDUCE_SCALER;
        ct[ar::compute_ct::CB_GATHERED_PARTIALS] = ar::cb::GATHERED_PARTIALS;
        ct[ar::compute_ct::CB_OUTPUT_TILES] = ar::cb::OUTPUT_TILES;
        ct[ar::compute_ct::READ_BATCH_TILES] = plan.read_batch_tiles;
        ct[ar::compute_ct::CORES_PER_ROW] = g;
        ct[ar::compute_ct::GENERAL_DIMS] = general ? 1 : 0;
        ct[ar::compute_ct::COLLAPSE] = row_packed ? ar::collapse::SCALAR : (general ? geo.collapse : ar::collapse::ROW);
        ct[ar::compute_ct::CB_UNIT_RESULTS] = ar::cb::UNIT_RESULTS;
        ct[ar::compute_ct::CB_SLICE_ACCUMULATOR] = ar::cb::SLICE_ACCUMULATOR;
        ct[ar::compute_ct::CB_COLLAPSED_PARTIAL] = ar::cb::COLLAPSED_PARTIAL;
        ct[ar::compute_ct::CB_UNIT_INDICES] = ar::cb::UNIT_INDICES;
        ct[ar::compute_ct::CB_GATHERED_INDICES] = ar::cb::GATHERED_INDICES;
        ct[ar::compute_ct::CB_OUTPUT_INDICES] = ar::cb::OUTPUT_INDICES;
        ct[ar::compute_ct::WITH_INDICES] = with_indices ? 1 : 0;
        ct[ar::compute_ct::EMIT_VALUES] = emit_values ? 1 : 0;
        ct[ar::compute_ct::MASK_W_COLS] = geo.mask_w_cols;
        ct[ar::compute_ct::MASK_H_ROWS] = row_packed ? 0 : geo.mask_h_rows;
        ct[ar::compute_ct::H_AXIS] = geo.h_axis;
        ct[ar::compute_ct::BF16_INPUT] = bf16_input ? 1 : 0;
        ct[ar::compute_ct::ROUND_BF16] = round_bf16 ? 1 : 0;
        ct[ar::compute_ct::INT_X] = int_x ? 1 : 0;
        const AtenReduceFold f = fold.value_or(AtenReduceFold{});
        ct[ar::compute_ct::FOLD_TRANSFORM] = f.transform;
        ct[ar::compute_ct::FOLD_COMBINE] = f.combine;
        ct[ar::compute_ct::FOLD_POST] = f.post;
        ct[ar::compute_ct::FOLD_ONE] = f.one;
        ct[ar::compute_ct::ROW_PACKED] = row_packed ? 1 : 0;
        ct[ar::compute_ct::POINT_GATHER] = point_gather ? 1 : 0;
        ct[ar::compute_ct::SUM_ROWS] = sum_rows;
        ct[ar::compute_ct::SUM_PER_PAGE] = sum_per_page;
        ct[ar::compute_ct::VALUE_DIRECT] = value_direct ? 1 : 0;
        compute.compile_time_args = std::move(ct);
    }
    if (select) {
        compute.defines.emplace_back("REDUCE_OP_SELECT", "1");
        if (aten_reduce_select_is_min(attrs.op)) {
            compute.defines.emplace_back("REDUCE_SELECT_MIN", "1");
        }
    } else if (fold.has_value()) {
        compute.defines.emplace_back("REDUCE_OP_FOLD", "1");
    } else {
        compute.defines.emplace_back(attrs.op == ReduceOp::MEAN ? "REDUCE_OP_MEAN" : "REDUCE_OP_SUM", "1");
    }
    {
        // float32 operands bypass SrcA / SrcB on every CB compute unpacks into DEST
        ComputeConfigDescriptor::UnpackToDestModes modes(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
        for (const uint32_t cb_index :
             {ar::cb::INPUT_TILES, ar::cb::GATHERED_PARTIALS, ar::cb::SLICE_ACCUMULATOR, ar::cb::GATHERED_INDICES}) {
            modes[cb_index] = UnpackToDestMode::UnpackToDestFp32;
        }
        compute.config = ComputeConfigDescriptor{
            .math_fidelity = MathFidelity::HiFi4,
            .fp32_dest_acc_en = true,
            .unpack_to_dest_mode = std::move(modes),
            .math_approx_mode = false,
        };
    }

    // ---- compute common args (the same on every core) ----
    const bool select_tail = select || fold.has_value();
    const AtenReducePadMask pad = (general && !select_tail) ? aten_reduce_pad_mask(geo) : AtenReducePadMask{};
    {
        KernelDescriptor::CommonRuntimeArgs common;
        if (general) {
            common.push_back(geo.unit_stream);  // compute_general_common::UNIT_STREAM
            common.push_back(plan.inv_n_bits);  // compute_general_common::INV_N_BITS
            if (select_tail) {
                const std::vector<uint32_t> select_args = geo.select_args(row_packed);  // compute_select_common
                common.insert(common.end(), select_args.begin(), select_args.end());
                TT_FATAL(
                    common.size() == ar::compute_select_common::AXES + (2 * geo.red_axes.size()),
                    "aten_reduce: compute select common args out of sync with aten_reduce_args.hpp");
            } else {
                common.push_back(pad.w_mod);  // compute_sum_common::W_MOD
                common.push_back(pad.h_mod);  // compute_sum_common::H_MOD
                common.push_back(pad.h_thr);  // compute_sum_common::H_THR
                TT_FATAL(
                    common.size() == ar::compute_sum_common::COUNT,
                    "aten_reduce: compute sum common args out of sync with aten_reduce_args.hpp");
            }
        } else {
            common.push_back(plan.inv_n_bits);  // compute_last_dim_common::INV_N_BITS
            TT_FATAL(
                common.size() == ar::compute_last_dim_common::COUNT,
                "aten_reduce: compute last-dim common args out of sync with aten_reduce_args.hpp");
        }
        compute.common_runtime_args = std::move(common);
    }

    // ---- per-core runtime args ----
    reader.runtime_args.reserve(plan.cores.size());
    writer.runtime_args.reserve(plan.cores.size());
    compute.runtime_args.reserve(plan.cores.size());
    for (const planner::CorePlan& cp : plan.cores) {
        const CoreCoord root_virtual = device->worker_core_from_logical_core(cp.root_logical);
        const uint32_t is_root = cp.is_root() ? 1 : 0;
        uint32_t gather_pages = gather_tiles;
        uint32_t gather_count = g - 1;
        if (general) {
            gather_count = cp.group_size;
            gather_pages = point_gather ? 1 : gather_count;
        }

        KernelDescriptor::CoreRuntimeArgs reader_args(ar::reader_rt::COUNT, 0u);
        reader_args[ar::reader_rt::OT_START] = cp.ot_start;
        reader_args[ar::reader_rt::U0] = cp.u0;
        reader_args[ar::reader_rt::S0] = cp.s0;
        reader_args[ar::reader_rt::STREAM_TILES] = cp.stream_tiles;
        reader_args[ar::reader_rt::IS_ROOT] = is_root;
        reader_args[ar::reader_rt::GATHER_PAGES] = gather_pages;
        reader_args[ar::reader_rt::GATHER_COUNT] = gather_count;
        reader_args[ar::reader_rt::READ_ROTATION] = cp.read_rotation;
        reader.runtime_args.emplace_back(cp.logical, std::move(reader_args));

        if (general) {
            KernelDescriptor::CoreRuntimeArgs writer_args(ar::writer_general_rt::COUNT, 0u);
            writer_args[ar::writer_general_rt::OT_START] = cp.ot_start;
            writer_args[ar::writer_general_rt::U0] = cp.u0;
            writer_args[ar::writer_general_rt::N_UNITS] = cp.n_units;
            writer_args[ar::writer_general_rt::IS_ROOT] = is_root;
            writer_args[ar::writer_general_rt::MEMBER] = cp.member;
            writer_args[ar::writer_general_rt::ROOT_X] = static_cast<uint32_t>(root_virtual.x);
            writer_args[ar::writer_general_rt::ROOT_Y] = static_cast<uint32_t>(root_virtual.y);
            writer.runtime_args.emplace_back(cp.logical, std::move(writer_args));

            KernelDescriptor::CoreRuntimeArgs compute_args(ar::compute_general_rt::TAIL, 0u);
            compute_args[ar::compute_general_rt::S0] = cp.s0;
            compute_args[ar::compute_general_rt::STREAM_TILES] = cp.stream_tiles;
            compute_args[ar::compute_general_rt::IS_ROOT] = is_root;
            compute_args[ar::compute_general_rt::GATHER_COUNT] = cp.group_size;
            if (!select_tail) {
                compute_args.push_back(geo.ot_valid_rows(cp.ot_start));  // compute_sum_rt::ROOT_VALID_ROWS
                compute_args.push_back(cp.s0 % pad.w_mod);               // compute_sum_rt::W_C
                compute_args.push_back(cp.s0 % pad.h_mod);               // compute_sum_rt::H_C
                TT_FATAL(
                    compute_args.size() == ar::compute_sum_rt::COUNT,
                    "aten_reduce: compute sum args out of sync with aten_reduce_args.hpp");
            }
            compute.runtime_args.emplace_back(cp.logical, std::move(compute_args));
        } else {
            KernelDescriptor::CoreRuntimeArgs writer_args(ar::writer_last_dim_rt::COUNT, 0u);
            writer_args[ar::writer_last_dim_rt::OT_START] = cp.ot_start;
            writer_args[ar::writer_last_dim_rt::NUM_OUT_TILES] = cp.is_root() ? cp.n_units : 0;
            writer_args[ar::writer_last_dim_rt::IS_ROOT] = is_root;
            writer_args[ar::writer_last_dim_rt::MEMBER] = cp.member;
            writer_args[ar::writer_last_dim_rt::ROOT_X] = static_cast<uint32_t>(root_virtual.x);
            writer_args[ar::writer_last_dim_rt::ROOT_Y] = static_cast<uint32_t>(root_virtual.y);
            writer_args[ar::writer_last_dim_rt::ROW_IN_IMAGE] = cp.ot_start % plan.h_tiles;
            writer.runtime_args.emplace_back(cp.logical, std::move(writer_args));

            TT_FATAL(cp.n_units > 0, "aten_reduce: a last-dim core reduces at least one row");
            const uint32_t core_w_tiles = cp.stream_tiles / cp.n_units;
            TT_FATAL(core_w_tiles > 0 && cp.read_rotation < core_w_tiles, "aten_reduce: empty last-dim slice");
            // the walk position of the slice's padded W tile (W tile Wt - 1; core_w_tiles: the slice holds none)
            const uint32_t w_last = geo.unit_stream - 1 - cp.s0;
            const uint32_t pad_pos =
                w_last < core_w_tiles ? (w_last + core_w_tiles - cp.read_rotation) % core_w_tiles : core_w_tiles;
            KernelDescriptor::CoreRuntimeArgs compute_args(ar::compute_last_dim_rt::COUNT, 0u);
            compute_args[ar::compute_last_dim_rt::N_UNITS] = cp.n_units;
            compute_args[ar::compute_last_dim_rt::CORE_W_TILES] = core_w_tiles;
            compute_args[ar::compute_last_dim_rt::IS_ROOT] = is_root;
            compute_args[ar::compute_last_dim_rt::PAD_POS] = pad_pos;
            compute.runtime_args.emplace_back(cp.logical, std::move(compute_args));
        }
    }

    desc.kernels.resize(3);
    desc.kernels[ar::kernel_index::READER] = std::move(reader);
    desc.kernels[ar::kernel_index::WRITER] = std::move(writer);
    desc.kernels[ar::kernel_index::COMPUTE] = std::move(compute);
    return desc;
}

void AtenReduceProgramFactory::override_runtime_arguments(
    Program& program,
    const AtenReduceParams& /*attrs*/,
    const AtenReduceInputs& tensor_args,
    AtenReduceOutputs& outputs,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // The key (attributes + tensor specs) pins the plan: every CT arg, CB, semaphore and per-core work slot. A hit
    // rewrites only the tensor addresses, all common args: x (reader X_ADDR), the primary output (writer OUT_ADDR)
    // and, when the op has an indices output (general dims only), that output (writer IDX_ADDR, a slot the program
    // has only then). A hit whose addresses all match the slots (a repeat of the last call) writes nothing.
    const std::optional<Tensor>& values = outputs[output_slot::VALUES];
    const std::optional<Tensor>& indices = outputs[output_slot::INDICES];
    const Tensor& primary = values.has_value() ? *values : *indices;
    const uint32_t x_addr = tensor_args.input.buffer()->address();
    const uint32_t out_addr = primary.buffer()->address();
    const uint32_t idx_addr = indices.has_value() ? indices->buffer()->address() : 0;

    auto& reader_common = GetCommonRuntimeArgs(program, ar::kernel_index::READER);
    auto& writer_common = GetCommonRuntimeArgs(program, ar::kernel_index::WRITER);
    if (reader_common[ar::reader_common::X_ADDR] == x_addr && writer_common[ar::writer_common::OUT_ADDR] == out_addr &&
        (!indices.has_value() || writer_common[ar::writer_general_common::IDX_ADDR] == idx_addr)) {
        return;
    }
    reader_common[ar::reader_common::X_ADDR] = x_addr;
    writer_common[ar::writer_common::OUT_ADDR] = out_addr;
    if (indices.has_value()) {
        writer_common[ar::writer_general_common::IDX_ADDR] = idx_addr;
    }
}

}  // namespace ttnn::operations::aten_reduce
