// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "binary_ng_utils.hpp"
#include <tt-metalium/utils/work_split.hpp>
#include "ttnn/operations/cb_utils.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/eltwise/binary/common/binary_op_utils.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_op_utils.hpp"
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/data_formats/bfloat16.hpp>

#include <algorithm>
#include <array>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>
using namespace tt::tt_metal;
using namespace tt::tt_metal::experimental;
using ttnn::Tensor;

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

using namespace ttnn::operations::binary_ng;

// For rank > 5 dims will be collapsed into a single dim
uint32_t extract_nD_dims(const Tensor& x, const int out_rank) {
    const auto& shape = x.logical_shape();
    uint32_t nD_dim = 1;
    if (out_rank >= 6 && shape.rank() >= 6) {
        // A lower-rank operand has no dims beyond its own rank; they broadcast as 1.
        const int rank = std::min<int>(out_rank, shape.rank());
        for (int i = -6; i >= -rank; --i) {
            auto dim = shape[i];
            nD_dim *= dim;
        }
    }
    return nD_dim;
}

std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t> get_shape_dims(const Tensor& x) {
    const auto& shape = x.padded_shape();
    const auto& tile = x.tensor_spec().tile();
    return {
        shape.rank() >= 5 ? shape[-5] : 1,
        shape[-4],
        shape[-3],
        tt::div_up(shape[-2], tile.get_height()),
        tt::div_up(shape[-1], tile.get_width())};
}

std::tuple<uint32_t, uint32_t> calculate_compute_kernel_args(
    SubtileBroadcastType broadcast_type, uint32_t start_tile_id, uint32_t Ht, uint32_t Wt) {
    uint32_t start_t = start_tile_id % (Ht * Wt);
    uint32_t start_tw = start_t % Wt;

    switch (broadcast_type) {
        case SubtileBroadcastType::NONE:
        case SubtileBroadcastType::ROW_A:
        case SubtileBroadcastType::ROW_B: return {1, 0};
        case SubtileBroadcastType::SCALAR_A:
        case SubtileBroadcastType::SCALAR_B: return {Ht * Wt, start_t};
        case SubtileBroadcastType::COL_A:
        case SubtileBroadcastType::ROW_B_COL_A:
        case SubtileBroadcastType::COL_B:
        case SubtileBroadcastType::ROW_A_COL_B: return {Wt, start_tw};
        default: __builtin_unreachable();  // GCC 12 doesn't compile even though we exhaustively match
    }
}

TensorMemoryLayout get_memory_layout(const Tensor& a, const std::optional<Tensor>& b, const Tensor& c) {
    if (!b.has_value()) {
        return TensorMemoryLayout::INTERLEAVED;
    }
    // c is first preferred
    if (c.memory_config().is_sharded()) {
        return c.memory_config().memory_layout();
    }

    if (a.memory_config().is_sharded()) {
        return a.memory_config().memory_layout();
    }
    if (b.has_value() && b->memory_config().is_sharded()) {
        return b->memory_config().memory_layout();
    }

    return TensorMemoryLayout::INTERLEAVED;
}

std::optional<AllShardSpecs> get_shard_specs(
    const tt::tt_metal::TensorSpec& a,
    const std::optional<tt::tt_metal::TensorSpec>& b,
    const tt::tt_metal::TensorSpec& c) {
    bool a_sharded = a.memory_config().is_sharded();
    bool b_sharded = b.has_value() && b->memory_config().is_sharded();
    bool c_sharded = c.memory_config().is_sharded();

    if ((!a_sharded && !b_sharded) && !c_sharded) {
        return std::nullopt;
    }

    if (!is_native_L1_sharding(a, b, c.memory_config())) {
        return std::nullopt;
    }

    // If the output is unevenly sharded, only allow when all tensors share the same shard spec
    // (each core sees identical tile counts for a, b, c -- no deadlock risk).
    if (is_uneven(c)) {
        bool all_specs_match =
            b.has_value() && a_sharded && b_sharded && c_sharded && a.memory_config().shard_spec().has_value() &&
            b->memory_config().shard_spec().has_value() && c.memory_config().shard_spec().has_value() &&
            *a.memory_config().shard_spec() == *b->memory_config().shard_spec() &&
            *a.memory_config().shard_spec() == *c.memory_config().shard_spec();
        if (!all_specs_match) {
            return std::nullopt;
        }
    }

    const auto& a_shape = a.padded_shape();
    auto b_shape = b.has_value() ? b->padded_shape() : ttnn::Shape{1, 1};
    const auto& c_shape = c.padded_shape();

    TT_FATAL(get_shard_spec(c).has_value(), "C must have a shard spec");
    return AllShardSpecs{
        a_sharded ? *get_shard_spec(a) : adjust_to_shape(*get_shard_spec(c), c_shape, a_shape),
        b_sharded ? *get_shard_spec(*b) : adjust_to_shape(*get_shard_spec(c), c_shape, b_shape),
        *get_shard_spec(c)};
}

bool should_use_row_major_path(
    const BinaryNgDeviceOperation::operation_attributes_t& operation_attributes,
    const std::optional<Tensor>& b,
    const bool has_sharding) {
    if (operation_attributes.input_layout_a != Layout::ROW_MAJOR ||
        operation_attributes.output_layout != Layout::ROW_MAJOR || has_sharding) {
        return false;
    }
    if (b.has_value()) {
        return operation_attributes.input_layout_b == Layout::ROW_MAJOR;
    }
    return true;
}

uint32_t get_shards_per_width(const ShardSpec& shard_spec, TensorMemoryLayout memory_layout) {
    auto num_cores = shard_spec.grid.num_cores();
    if (memory_layout == tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED) {
        return 1;
    }

    if (memory_layout == tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED) {
        return num_cores;
    }

    const auto& bbox = shard_spec.grid.bounding_box();
    const auto& start = bbox.start_coord;
    const auto& end = bbox.end_coord;
    return (shard_spec.orientation == ShardOrientation::ROW_MAJOR ? end.x - start.x : end.y - start.y) + 1;
}

class ShardShapeGenerator {
    CoreCoord end_core;
    bool row_major{};
    TensorMemoryLayout memory_layout{TensorMemoryLayout::INTERLEAVED};
    std::array<uint32_t, 2> shard_shape{};
    std::array<uint32_t, 2> last_shard_shape{};

public:
    ShardShapeGenerator() = default;

    ShardShapeGenerator(const ShardSpec& shard_spec, const Tensor& tensor) :
        // core ranges are sorted, so the last one is indeed the last core
        end_core(shard_spec.grid.ranges().rbegin()->end_coord),
        row_major(shard_spec.orientation == ShardOrientation::ROW_MAJOR),
        memory_layout(tensor.memory_config().memory_layout()) {
        auto tile_height = tensor.tensor_spec().tile().get_height();
        auto tile_width = tensor.tensor_spec().tile().get_width();

        shard_shape = {
            tt::round_up(shard_spec.shape[0], tile_height) / tile_height,
            tt::round_up(shard_spec.shape[1], tile_width) / tile_width};

        TT_FATAL(
            shard_shape[0] != 0 and shard_shape[1] != 0,
            "Shard shape must not contain zero dimensions but got {{{}, {}}}",
            shard_shape[0],
            shard_shape[1]);

        const auto [D, N, C, Ht, Wt] = get_shape_dims(tensor);
        const auto& padded_shape = tensor.padded_shape();
        const uint32_t unrolled_Ht = padded_shape.volume() / (padded_shape[-2] * padded_shape[-1]) * Ht;
        last_shard_shape = {
            shard_shape[0] - (tt::round_up(unrolled_Ht, shard_shape[0]) - unrolled_Ht),
            shard_shape[1] - (tt::round_up(Wt, shard_shape[1]) - Wt),
        };
    }
    std::array<uint32_t, 2> operator()(CoreCoord core) const {
        const unsigned majorDim = row_major ? 1 : 0;
        const unsigned minorDim = row_major ? 0 : 1;
        auto current_shape = shard_shape;
        if (memory_layout == TensorMemoryLayout::HEIGHT_SHARDED || memory_layout == TensorMemoryLayout::WIDTH_SHARDED) {
            if (core == end_core) {
                current_shape[majorDim] = last_shard_shape[majorDim];
                current_shape[minorDim] = last_shard_shape[minorDim];
            }
        } else if (memory_layout == TensorMemoryLayout::BLOCK_SHARDED) {
            // For BLOCK_SHARDED, edges can have uneven shards
            if (row_major) {
                if (core.x == end_core.x) {
                    current_shape[1] = last_shard_shape[1];  // width
                }
                if (core.y == end_core.y) {
                    current_shape[0] = last_shard_shape[0];  // height
                }
            } else {  // col_major
                if (core.y == end_core.y) {
                    current_shape[1] = last_shard_shape[1];  // width
                }
                if (core.x == end_core.x) {
                    current_shape[0] = last_shard_shape[0];  // height
                }
            }
        }
        return current_shape;
    }
};

KernelName get_reader_kernel_name_and_defines(
    const SubtileBroadcastType subtile_broadcast_type, std::map<std::string, std::string>& reader_defines) {
    if (subtile_broadcast_type == SubtileBroadcastType::NONE) {
        return KernelName::ReaderNoBcastNg;
    }
    if (subtile_broadcast_type == SubtileBroadcastType::ROW_A ||
        subtile_broadcast_type == SubtileBroadcastType::ROW_B) {
        reader_defines["SRC_BCAST"] = subtile_broadcast_type == SubtileBroadcastType::ROW_A ? "1" : "0";
        reader_defines["SRC_BCAST_B"] = subtile_broadcast_type == SubtileBroadcastType::ROW_B ? "1" : "0";
        return KernelName::ReaderRowBcastNg;
    }
    if (subtile_broadcast_type == SubtileBroadcastType::COL_A ||
        subtile_broadcast_type == SubtileBroadcastType::COL_B) {
        reader_defines["SRC_BCAST"] = subtile_broadcast_type == SubtileBroadcastType::COL_A ? "1" : "0";
        reader_defines["SRC_BCAST_B"] = subtile_broadcast_type == SubtileBroadcastType::COL_B ? "1" : "0";
        return KernelName::ReaderColBcastNg;
    }
    if (subtile_broadcast_type == SubtileBroadcastType::ROW_B_COL_A ||
        subtile_broadcast_type == SubtileBroadcastType::ROW_A_COL_B) {
        reader_defines["SRC_BCAST_COL"] = subtile_broadcast_type == SubtileBroadcastType::ROW_B_COL_A ? "1" : "0";
        reader_defines["SRC_BCAST_ROW_B"] = subtile_broadcast_type == SubtileBroadcastType::ROW_B_COL_A ? "1" : "0";
        return KernelName::ReaderRowBColABcastNg;
    }
    if (subtile_broadcast_type == SubtileBroadcastType::SCALAR_A ||
        subtile_broadcast_type == SubtileBroadcastType::SCALAR_B) {
        reader_defines["SRC_BCAST"] = subtile_broadcast_type == SubtileBroadcastType::SCALAR_A ? "1" : "0";
        reader_defines["SRC_BCAST_B"] = subtile_broadcast_type == SubtileBroadcastType::SCALAR_B ? "1" : "0";
        return KernelName::ReaderScalarBcastNg;
    }
    TT_FATAL(false, "Unsupported subtile broadcast type {}", static_cast<int>(subtile_broadcast_type));
}

KernelName get_reader_rm_kernel_name_and_defines(
    const SubtileBroadcastType subtile_broadcast_type,
    const bool has_rhs_tensor,
    std::map<std::string, std::string>& reader_defines) {
    if (!has_rhs_tensor) {
        return KernelName::ReaderRmScalarOpNg;
    }
    if (subtile_broadcast_type == SubtileBroadcastType::NONE) {
        return KernelName::ReaderRmNoBcastNg;
    }
    if (subtile_broadcast_type == SubtileBroadcastType::ROW_A ||
        subtile_broadcast_type == SubtileBroadcastType::ROW_B) {
        reader_defines["SRC_BCAST"] = subtile_broadcast_type == SubtileBroadcastType::ROW_A ? "1" : "0";
        reader_defines["SRC_BCAST_B"] = subtile_broadcast_type == SubtileBroadcastType::ROW_B ? "1" : "0";
        return KernelName::ReaderRmRowBcastNg;
    }
    if (subtile_broadcast_type == SubtileBroadcastType::COL_A ||
        subtile_broadcast_type == SubtileBroadcastType::COL_B) {
        reader_defines["SRC_BCAST"] = subtile_broadcast_type == SubtileBroadcastType::COL_A ? "1" : "0";
        reader_defines["SRC_BCAST_B"] = subtile_broadcast_type == SubtileBroadcastType::COL_B ? "1" : "0";
        return KernelName::ReaderRmColBcastNg;
    }
    if (subtile_broadcast_type == SubtileBroadcastType::ROW_B_COL_A ||
        subtile_broadcast_type == SubtileBroadcastType::ROW_A_COL_B) {
        reader_defines["SRC_BCAST_ROW_B"] = subtile_broadcast_type == SubtileBroadcastType::ROW_B_COL_A ? "1" : "0";
        return KernelName::ReaderRmRowBColABcastNg;
    }
    if (subtile_broadcast_type == SubtileBroadcastType::SCALAR_A ||
        subtile_broadcast_type == SubtileBroadcastType::SCALAR_B) {
        reader_defines["SRC_BCAST"] = subtile_broadcast_type == SubtileBroadcastType::SCALAR_A ? "1" : "0";
        reader_defines["SRC_BCAST_B"] = subtile_broadcast_type == SubtileBroadcastType::SCALAR_B ? "1" : "0";
        return KernelName::ReaderRmScalarBcastNg;
    }
    TT_FATAL(false, "Unsupported row-major subtile broadcast type {}", static_cast<int>(subtile_broadcast_type));
}

void overwrite_compute_kernel_name_and_defines(
    KernelName& kernel_name,
    const SubtileBroadcastType subtile_broadcast_type,
    std::map<std::string, std::string>& compute_defines,
    bool is_where_op) {
    if (subtile_broadcast_type == SubtileBroadcastType::ROW_A ||
        subtile_broadcast_type == SubtileBroadcastType::ROW_B) {
        compute_defines["SRC_BCAST"] = subtile_broadcast_type == SubtileBroadcastType::ROW_A ? "1" : "0";
        compute_defines["SRC_BCAST_B"] = subtile_broadcast_type == SubtileBroadcastType::ROW_B ? "1" : "0";
        kernel_name = KernelName::ComputeRowBcastNg;
    } else if (
        subtile_broadcast_type == SubtileBroadcastType::ROW_A_COL_B ||
        subtile_broadcast_type == SubtileBroadcastType::ROW_B_COL_A) {
        kernel_name = KernelName::ComputeRowColBcastNg;
    } else if (
        not is_where_op && (subtile_broadcast_type == SubtileBroadcastType::COL_A ||
                            subtile_broadcast_type == SubtileBroadcastType::COL_B)) {
        compute_defines["SRC_BCAST"] = subtile_broadcast_type == SubtileBroadcastType::COL_A ? "1" : "0";
        compute_defines["SRC_BCAST_B"] = subtile_broadcast_type == SubtileBroadcastType::COL_B ? "1" : "0";
        kernel_name = KernelName::ComputeColBcastNg;
    } else if (
        not is_where_op && (subtile_broadcast_type == SubtileBroadcastType::SCALAR_A ||
                            subtile_broadcast_type == SubtileBroadcastType::SCALAR_B)) {
        compute_defines["SRC_BCAST"] = subtile_broadcast_type == SubtileBroadcastType::SCALAR_A ? "1" : "0";
        compute_defines["SRC_BCAST_B"] = subtile_broadcast_type == SubtileBroadcastType::SCALAR_B ? "1" : "0";
        kernel_name = KernelName::ComputeScalarBcastNg;
    }
}

// Returns true on the (arch, broadcast, dtype) tuple that hangs the LLK
// `unary_bcast` path on Blackhole: COL bcast + BFLOAT16 input + fp32_dest_acc_en.
bool hits_bh_col_bcast_bf16_to_fp32_hang(
    tt::ARCH arch,
    SubtileBroadcastType subtile_broadcast_type,
    DataType a_dtype,
    DataType b_dtype,
    bool fp32_dest_acc_en) {
    const bool is_col_bcast =
        subtile_broadcast_type == SubtileBroadcastType::COL_A || subtile_broadcast_type == SubtileBroadcastType::COL_B;
    const bool has_bf16_input = a_dtype == DataType::BFLOAT16 || b_dtype == DataType::BFLOAT16;
    return arch == tt::ARCH::BLACKHOLE && is_col_bcast && fp32_dest_acc_en && has_bf16_input;
}

// Row broadcast: widest column group, and the tiles per core that select it. A one-column walk whose row stride
// shares a factor with the DRAM bank count keeps each core on a few banks, so it switches earlier.
constexpr uint32_t kMaxColGroup = 4;
constexpr uint32_t kColGroupMinTiles = 128;
constexpr uint32_t kColGroupFewBanksMinTiles = 48;

// ROW_A_COL_B counts as A: A is the row (LLK-broadcast) operand.
bool llk_bcast_operand_is_a(const SubtileBroadcastType subtile_broadcast_type) {
    return subtile_broadcast_type == SubtileBroadcastType::ROW_A ||
           subtile_broadcast_type == SubtileBroadcastType::ROW_A_COL_B ||
           subtile_broadcast_type == SubtileBroadcastType::COL_A ||
           subtile_broadcast_type == SubtileBroadcastType::SCALAR_A;
}

bool is_llk_bcast(
    const tt::ARCH arch,
    const SubtileBroadcastType subtile_broadcast_type,
    const DataType a_dtype,
    const DataType b_dtype,
    const bool fp32_dest_acc_en) {
    if (hits_bh_col_bcast_bf16_to_fp32_hang(arch, subtile_broadcast_type, a_dtype, b_dtype, fp32_dest_acc_en)) {
        return false;
    }

    auto all_match = [&](DataType dt) { return a_dtype == dt && b_dtype == dt; };

    if (subtile_broadcast_type == SubtileBroadcastType::ROW_A ||
        subtile_broadcast_type == SubtileBroadcastType::ROW_B ||
        subtile_broadcast_type == SubtileBroadcastType::ROW_A_COL_B ||
        subtile_broadcast_type == SubtileBroadcastType::ROW_B_COL_A ||
        subtile_broadcast_type == SubtileBroadcastType::COL_A ||
        subtile_broadcast_type == SubtileBroadcastType::COL_B ||
        subtile_broadcast_type == SubtileBroadcastType::SCALAR_A ||
        subtile_broadcast_type == SubtileBroadcastType::SCALAR_B) {
        if (all_match(DataType::BFLOAT16) || all_match(DataType::BFLOAT8_B) || all_match(DataType::BFLOAT4_B)) {
            return true;
        }
        if (all_match(DataType::FLOAT32) || all_match(DataType::INT32) || all_match(DataType::UINT32) ||
            all_match(DataType::UINT16)) {
            if (arch == tt::ARCH::WORMHOLE_B0) {
                return true;
            }
        }
    }

    return false;
}
}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

namespace ttnn::operations::binary_ng {

std::optional<AllShardVolumes> get_shard_volumes(
    const tt::tt_metal::TensorSpec& a,
    const std::optional<tt::tt_metal::TensorSpec>& b,
    const tt::tt_metal::TensorSpec& c) {
    const auto shard_specs = CMAKE_UNIQUE_NAMESPACE::get_shard_specs(a, b, c);

    if (not shard_specs.has_value()) {
        return std::nullopt;
    }

    const auto a_sharded = a.memory_config().is_sharded();
    const auto b_sharded = b.has_value() and b->memory_config().is_sharded();
    const auto c_sharded = c.memory_config().is_sharded();
    const auto tile_hw = c.tile().get_tile_hw();

    return AllShardVolumes{
        .a_shard_volume = a_sharded ? shard_specs->a_shard_spec.numel() / tile_hw : std::optional<std::uint32_t>{},
        .b_shard_volume = b_sharded ? shard_specs->b_shard_spec.numel() / tile_hw : std::optional<std::uint32_t>{},
        .c_shard_volume = c_sharded ? shard_specs->c_shard_spec.numel() / tile_hw : std::optional<std::uint32_t>{},
    };
}

namespace {

// One core's runtime-arg list for one kernel, in the legacy slot order. A slot that held a buffer base address
// keeps a 0 placeholder: the tensor bindings carry those addresses now, and the slot has no name (see the
// k*ArgNames tables below).
using RuntimeArgList = std::vector<uint32_t>;

// Dtype of operand b in the compute kernel. When b is a scalar, it is packed as bfloat16 for block-float input
// types (BFLOAT8_B, BFLOAT4_B), so the CB format must be BFLOAT16 to match — not the block-float a_dtype. An 8-bit
// int tensor takes its scalar as an INT32 tile, writing 16/32-bit elements and reading it as a full lane next to
// the zero-extended byte. Always pass the more accurate fp32 when the quantization scale is passed as a scalar.
DataType compute_b_dtype(
    const BinaryNgDeviceOperation::operation_attributes_t& operation_attributes,
    const Tensor& a,
    const std::optional<Tensor>& b) {
    if (b.has_value()) {
        return b->dtype();
    }
    // A quant op's scale, and an ldexp exponent that bfloat16 would round (252.5).
    if (operation_attributes.is_quant_op || operation_attributes.ldexp_fp32_exponent) {
        return DataType::FLOAT32;
    }
    if (binary::utils::is_8bit_wrapping_op(operation_attributes.binary_op_type, a.dtype())) {
        return DataType::INT32;
    }
    return (operation_attributes.is_sfpu && !is_block_float(a.dtype())) ? a.dtype() : DataType::BFLOAT16;
}

// The UInt8 packer takes the low byte of an integer in DST, so a float or wider integer result is
// first converted by an SFPU typecast, which needs a 32-bit DST.
bool is_uint8_out_typecast(bool is_quant_op, DataType a_dtype, DataType c_dtype) {
    return c_dtype == DataType::UINT8 && !is_quant_op &&
           (a_dtype == DataType::FLOAT32 || a_dtype == DataType::BFLOAT16 || a_dtype == DataType::BFLOAT8_B ||
            a_dtype == DataType::BFLOAT4_B || a_dtype == DataType::INT32 || a_dtype == DataType::UINT32);
}

// Number of compute runtime args ahead of the activations' runtime scalars.
size_t base_compute_args_len(BinaryOpType op_type) {
    return (op_type == BinaryOpType::ISCLOSE || op_type == BinaryOpType::REQUANT) ? 5 : 4;
}

// The compute kernel reads activation runtime scalar n as the named runtime arg act_scalar<n>, which sits in
// compute slot base_compute_args_len(op_type) + n.
constexpr std::string_view kActivationScalarArgPrefix = "act_scalar";

unary::utils::RuntimeScalars make_activation_runtime_scalars() {
    return {.arg_format = "get_arg(args::act_scalar{})", .first_index = 0};
}

// The unary ops the compute kernel applies to each physical operand and to the result: the caller's activations
// plus those the op decomposes into.
struct ComputeActivations {
    ttsl::SmallVector<unary::EltwiseUnaryWithParam> lhs;
    ttsl::SmallVector<unary::EltwiseUnaryWithParam> rhs;
    ttsl::SmallVector<unary::EltwiseUnaryWithParam> post;
    std::optional<DataType> post_dtype;
};

ComputeActivations get_compute_activations(
    const BinaryNgDeviceOperation::operation_attributes_t& operation_attributes,
    const OpConfig& op_config,
    DataType a_dtype,
    DataType b_dtype,
    DataType c_dtype) {
    const auto op_type = operation_attributes.binary_op_type;
    const bool int8_wrapping = binary::utils::is_8bit_wrapping_op(op_type, a_dtype);
    const bool is_integer_division =
        (op_type == BinaryOpType::DIV && a_dtype == DataType::INT32 && b_dtype == DataType::INT32);
    // The post activations read DST as the binary LLK leaves it: 8-bit add, sub and mul work in an int32 lane, and
    // int32 division writes fp32.
    std::optional<DataType> post_dtype = operation_attributes.input_dtype;
    if (int8_wrapping) {
        post_dtype = DataType::INT32;
    } else if (is_integer_division) {
        post_dtype = DataType::FLOAT32;
    }
    ComputeActivations activations{
        .lhs = operation_attributes.lhs_activations,
        .rhs = operation_attributes.rhs_activations,
        .post = operation_attributes.post_activations,
        // TODO: For mixed dtypes we need to set this value to the appropriate dtype depending on which LLK is meant
        // to be used.
        .post_dtype = post_dtype,
    };
    auto& lhs_activations = activations.lhs;
    auto& rhs_activations = activations.rhs;
    auto& post_activations = activations.post;

    // Under a left-hand scalar the kernel evaluates op(c_1, c_0), so the mathematical
    // operands are swapped relative to the physical CBs. The caller's per-operand
    // activation lists and the op-derived preprocess steps are both stated against the
    // mathematical operands, so both follow the same inversion: math LHS lands on c_1,
    // math RHS on c_0.
    //
    // This is the single point where "lhs" changes meaning. Above it -- scalar_is_lhs,
    // lhs_activations, OpConfig::process_lhs -- lhs is the mathematical operand. Below it,
    // and in the kernels, LHS is physical CB c_0. A caller that rewrites operands into
    // slots must leave the activation lists in mathematical order and let this inversion
    // map them; inverting them there as well cancels out and lands operand-b activations
    // on the scalar.
    const bool scalar_first = operation_attributes.scalar_is_lhs;
    if (scalar_first) {
        std::swap(lhs_activations, rhs_activations);
    }

    const auto& process_c0 = scalar_first ? op_config.process_rhs : op_config.process_lhs;
    const auto& process_c1 = scalar_first ? op_config.process_lhs : op_config.process_rhs;

    if (process_c0.has_value()) {
        lhs_activations.push_back(*process_c0);
    }

    if (process_c1.has_value()) {
        rhs_activations.push_back(*process_c1);
    }

    // LDEXP decomposes to EXP2(rhs) then MUL on the FPU path.  The RHS
    // intermediate CB is Float16_b (due to op_has_exp), but LHS has no
    // activation and stays in its original block-float format (BFLOAT8_B /
    // BFLOAT4_B).  The resulting data-format mismatch between the two FPU
    // binary operands produces incorrect results.  Adding a typecast for
    // LHS forces it through a Float16_b intermediate CB so both operands
    // use the same format.
    // Note: LOGADDEXP / LOGADDEXP2 are not affected because they process
    // both sides (EXP/EXP2), so lhs_activations is never empty for them.
    if (!operation_attributes.is_sfpu && lhs_activations.empty() && !rhs_activations.empty() &&
        op_type == BinaryOpType::LDEXP && (a_dtype == DataType::BFLOAT8_B || a_dtype == DataType::BFLOAT4_B)) {
        lhs_activations.push_back({
            unary::UnaryOpType::TYPECAST,
            {static_cast<int>(a_dtype), static_cast<int>(DataType::BFLOAT16)},
        });
    }

    if (op_config.postprocess.has_value()) {
        post_activations.insert(post_activations.begin(), *op_config.postprocess);
    }

    // Add, subtract and multiply run in an int32 lane. The UInt8 packer clamps a lane outside 0..255 to 255
    // and does not keep its low byte. A sum of two bytes can reach 510. Since Torch wraps these results modulo 256,
    // we mask the lane to its low byte before the pack. Post activations should see this wrapped result. So we wrap
    // the lane before the first activation and after every activation except the last. The mask after the last
    // activation is the wrap for the pack. After a cast to a floating-point dtype the lane holds float bits. We skip
    // the wrap until a later cast brings the lane back to an integer dtype.
    //   uint8: (d & 0xFF)
    //   int8:  ((d + 128) & 0xFF) - 128, which also sign-extends the byte for relu, abs and other such ops.
    // A cast from INT8 reads the lane as a byte, but the int8 wrap leaves the lane sign extended. So we mask the lane
    // to its low byte before such a cast.
    // A cast to the op's own dtype only keeps the low byte of the lane. The wraps and the final mask already do that.
    // We leave such a cast out. The ops after a cast are generated for the dtype it casts to. The lane is still an
    // int32 lane here, and the ops after the cast need to stay int32 ops.
    if (int8_wrapping) {
        const auto append_wrap = [&](ttsl::SmallVector<unary::EltwiseUnaryWithParam>& chain) {
            if (a_dtype == DataType::INT8) {
                chain.emplace_back(unary::UnaryOpType::ADD_UNARY_SFPU, std::int32_t{128});
                chain.emplace_back(unary::UnaryOpType::BITWISE_AND, std::uint32_t{0xFF});
                chain.emplace_back(unary::UnaryOpType::ADD_UNARY_SFPU, std::int32_t{-128});
            } else {
                chain.emplace_back(unary::UnaryOpType::BITWISE_AND, std::uint32_t{0xFF});
            }
        };
        ttsl::SmallVector<unary::EltwiseUnaryWithParam> wrapped_chain;
        if (!post_activations.empty()) {
            append_wrap(wrapped_chain);
        }
        bool lane_is_float = false;
        for (size_t i = 0; i < post_activations.size(); ++i) {
            const auto& activation = post_activations[i];
            const bool is_cast = activation.type() == unary::UnaryOpType::TYPECAST;
            if (is_cast && unary::utils::typecast_target_dtype(activation) == a_dtype) {
                continue;
            }
            if (is_cast && !lane_is_float && unary::utils::typecast_source_dtype(activation) == DataType::INT8) {
                wrapped_chain.emplace_back(unary::UnaryOpType::BITWISE_AND, std::uint32_t{0xFF});
            }
            wrapped_chain.push_back(activation);
            if (is_cast) {
                if (const auto target_dtype = unary::utils::typecast_target_dtype(activation)) {
                    lane_is_float = tt::tt_metal::is_floating_point(*target_dtype);
                }
            }
            if (i + 1 < post_activations.size() && !lane_is_float) {
                append_wrap(wrapped_chain);
            }
        }
        wrapped_chain.emplace_back(unary::UnaryOpType::BITWISE_AND, std::uint32_t{0xFF});
        post_activations = std::move(wrapped_chain);
    }

    // A caller's post activations may already cast (e.g. TYPECAST(FLOAT32, UINT8)): cast from the dtype the
    // chain leaves, and not at all when that is already the output dtype.
    DataType chain_dtype = a_dtype;
    for (const auto& activation : post_activations) {
        if (activation.type() == unary::UnaryOpType::TYPECAST) {
            chain_dtype = unary::utils::typecast_target_dtype(activation).value_or(chain_dtype);
        }
    }
    const bool uint8_out_typecast = is_uint8_out_typecast(operation_attributes.is_quant_op, a_dtype, c_dtype);
    if (chain_dtype != c_dtype && (binary::utils::is_typecast(chain_dtype, c_dtype) || uint8_out_typecast) and
        !operation_attributes.is_quant_op and !is_integer_division) {
        post_activations.push_back({
            unary::UnaryOpType::TYPECAST,
            {static_cast<int>(chain_dtype), static_cast<int>(c_dtype)},
        });
    }
    return activations;
}

// Values of the runtime scalars the compute kernel's activation defines read, in index order.
std::vector<uint32_t> get_activation_scalar_values(
    const BinaryNgDeviceOperation::operation_attributes_t& operation_attributes,
    const Tensor& a,
    const std::optional<Tensor>& b,
    const Tensor& c) {
    const auto op_type = operation_attributes.binary_op_type;
    const auto a_dtype = a.dtype();
    const auto takes_runtime_scalars = [](const unary::EltwiseUnaryWithParam& op) {
        return unary::utils::takes_runtime_scalars(op.type());
    };
    // Runs on every dispatch. Of the activations get_compute_activations adds, only the 8-bit add/sub/mul wrap takes
    // runtime scalars; create_program_artifacts checks this against the defines it generates.
    if (!binary::utils::is_8bit_wrapping_op(op_type, a_dtype) &&
        std::ranges::none_of(operation_attributes.lhs_activations, takes_runtime_scalars) &&
        std::ranges::none_of(operation_attributes.rhs_activations, takes_runtime_scalars) &&
        std::ranges::none_of(operation_attributes.post_activations, takes_runtime_scalars)) {
        return {};
    }
    const auto b_dtype = compute_b_dtype(operation_attributes, a, b);
    const auto op_config =
        operation_attributes.is_sfpu
            ? OpConfig(op_type, std::in_place_type<OpConfig::SfpuBinaryOp>, a_dtype, operation_attributes.op_params)
            : OpConfig(op_type, std::in_place_type<OpConfig::FpuBinaryOp>, a_dtype, operation_attributes.op_params);
    const auto activations = get_compute_activations(operation_attributes, op_config, a_dtype, b_dtype, c.dtype());
    if (std::ranges::none_of(activations.lhs, takes_runtime_scalars) &&
        std::ranges::none_of(activations.rhs, takes_runtime_scalars) &&
        std::ranges::none_of(activations.post, takes_runtime_scalars)) {
        return {};
    }
    // Generating the defines also validates the scalars, which a cache hit with new values needs.
    auto runtime_scalars = make_activation_runtime_scalars();
    std::map<std::string, std::string> defines;
    add_activation_defines(defines, activations.lhs, "LHS", a_dtype, &runtime_scalars);
    add_activation_defines(defines, activations.rhs, "RHS", b_dtype, &runtime_scalars);
    add_activation_defines(defines, activations.post, "POST", activations.post_dtype, &runtime_scalars);
    return std::move(runtime_scalars.values);
}

// The operands' native shard specs. Checking for a sharded operand first skips copying b's TensorSpec into an optional
// when every operand is interleaved.
std::optional<AllShardSpecs> get_shard_specs(const Tensor& a, const std::optional<Tensor>& b, const Tensor& c) {
    if (!any_memory_config_sharded(
            {&a.memory_config(), b.has_value() ? &b->memory_config() : nullptr, &c.memory_config()})) {
        return std::nullopt;
    }
    return CMAKE_UNIQUE_NAMESPACE::get_shard_specs(
        a.tensor_spec(), b.has_value() ? b->tensor_spec() : std::optional<tt::tt_metal::TensorSpec>{}, c.tensor_spec());
}

// SINGLE SOURCE OF TRUTH for binary_ng per-core runtime args.  Run by build_program_run_args() for BOTH
// create_program_artifacts() (cache miss) and override_runtime_arguments() (cache hit).
//
// binary_ng's compute_program_hash intentionally EXCLUDES the tensor volume, so one cached program
// is shared across differently-shaped calls.  On a cache hit the program is NOT rebuilt, so every
// shape/work-split-dependent per-core arg (c_start_id, per-core tile counts, strides, D/N/C/Ht/Wt,
// compute_tiles, freq/counter, packed scalar, ...) would otherwise stay frozen at the first-miss
// shape and corrupt results.  override_runtime_arguments() re-runs THIS builder for the current
// tensors and re-applies each arg every dispatch.  Because the work-core set itself changes with
// volume (a core can flip between work and noop across hits), the builder emits args for ALL
// num_cores_total cores -- noop cores get zero-filled lists sized to match the work-core layout -- so
// nothing is left frozen regardless of how the partition shifts.
//
// Caches the last interleaved work split; grid and tile count rarely change between calls.
struct InterleavedSplit {
    tt::tt_metal::CoreRangeSet grid;
    uint32_t tiles = 0;
    bool row_major = true;
    bool valid = false;
    uint32_t num_cores = 0;
    tt::tt_metal::CoreRangeSet all_cores, group_1, group_2;
    uint32_t tiles_1 = 0, tiles_2 = 0;
    std::vector<CoreCoord> cores;
};

const InterleavedSplit& interleaved_split(const tt::tt_metal::CoreRangeSet& grid, uint32_t tiles, bool row_major) {
    thread_local InterleavedSplit split;
    const bool same_cores = split.valid && split.row_major == row_major && split.grid == grid;
    if (same_cores && split.tiles == tiles) {
        return split;
    }
    std::tie(split.num_cores, split.all_cores, split.group_1, split.group_2, split.tiles_1, split.tiles_2) =
        tt::tt_metal::split_work_to_cores(grid, tiles, row_major);
    if (!same_cores) {
        split.cores = tt::tt_metal::corerange_to_cores(grid, {}, row_major);
        split.grid = grid;
        split.row_major = row_major;
        split.valid = true;
    }
    split.tiles = tiles;
    return split;
}

// Calls fn(core, reader_args, writer_args, compute_args, has_work) once per core of the worker grid.  The three lists
// are scratch buffers reused across cores (no per-core allocation on the cache-hit path), so they are only valid for
// the duration of each call. shard_specs and activation_scalars are get_shard_specs and get_activation_scalar_values
// of these operands, computed once per dispatch by the caller.
template <typename Fn>
void for_each_core_runtime_args(
    const BinaryNgDeviceOperation::operation_attributes_t& operation_attributes,
    const Tensor& a,
    const std::optional<Tensor>& b,
    const Tensor& c,
    const std::optional<AllShardSpecs>& shard_specs,
    const std::vector<uint32_t>& activation_scalars,
    const Fn& fn) {
    using namespace tt;
    using namespace tt::tt_metal;

    const auto& all_device_cores = operation_attributes.worker_grid;
    const auto op_type = operation_attributes.binary_op_type;

    const auto out_rank = c.logical_shape().rank();
    auto aND = CMAKE_UNIQUE_NAMESPACE::extract_nD_dims(a, out_rank);
    auto bND = b.has_value() ? CMAKE_UNIQUE_NAMESPACE::extract_nD_dims(*b, out_rank) : 1;
    auto cND = CMAKE_UNIQUE_NAMESPACE::extract_nD_dims(c, out_rank);
    const auto aHt_r = a.padded_shape()[-2];
    const auto aWt_r = a.padded_shape()[-1];
    const auto bHt_r = b.has_value() ? b->padded_shape()[-2] : 0;
    const auto bWt_r = b.has_value() ? b->padded_shape()[-1] : 0;
    const auto cHt_r = c.padded_shape()[-2];
    const auto cWt_r = c.padded_shape()[-1];

    const auto [aD, aN, aC, aHt, aWt] = CMAKE_UNIQUE_NAMESPACE::get_shape_dims(a);
    const auto [bD, bN, bC, bHt, bWt] =
        b.has_value() ? CMAKE_UNIQUE_NAMESPACE::get_shape_dims(*b) : std::tuple{1u, 1u, 1u, 1u, 1u};
    const auto [cD, cN, cC, cHt, cWt] = CMAKE_UNIQUE_NAMESPACE::get_shape_dims(c);

    const bool rt_has_sharding = shard_specs.has_value();
    auto grid = rt_has_sharding ? shard_specs->a_shard_spec.grid : CoreRangeSet{};

    const auto row_major =
        rt_has_sharding ? shard_specs->a_shard_spec.orientation == ShardOrientation::ROW_MAJOR : true;

    bool zero_start_grid = false;
    CoreCoord compute_with_storage_grid;
    // A multi-range worker grid would leave cores past its first range without args.
    if (grid.size() == 1 && all_device_cores.size() == 1) {
        const auto& cr = *all_device_cores.ranges().begin();
        if (cr.start_coord.x == 0 && cr.start_coord.y == 0) {
            if (rt_has_sharding) {
                const auto& shard_start_coord = grid.ranges()[0].start_coord;
                if (shard_start_coord.x == 0 && shard_start_coord.y == 0) {
                    zero_start_grid = true;
                    compute_with_storage_grid = CoreCoord(cr.end_coord.x + 1, cr.end_coord.y + 1);
                }
            } else {
                zero_start_grid = true;
                compute_with_storage_grid = CoreCoord(cr.end_coord.x + 1, cr.end_coord.y + 1);
            }
        }
    }
    const uint32_t num_cores_total =
        zero_start_grid ? compute_with_storage_grid.x * compute_with_storage_grid.y : all_device_cores.num_cores();

    uint32_t num_tiles_per_core_group_1{}, num_tiles_per_core_group_2{};
    CoreRangeSet all_cores, core_group_1_storage, core_group_2_storage;
    uint32_t num_cores;
    std::vector<CoreCoord> cores_storage;
    const InterleavedSplit* split = nullptr;

    const bool row_major_inputs =
        CMAKE_UNIQUE_NAMESPACE::should_use_row_major_path(operation_attributes, b, rt_has_sharding);
    const uint32_t a_alignment = a.mesh_buffer().alignment();
    const uint32_t b_alignment = b.has_value() ? b->mesh_buffer().alignment() : a_alignment;
    const uint32_t c_alignment = c.mesh_buffer().alignment();

    const uint32_t tile_height = c.tensor_spec().tile().get_height();
    const uint32_t tile_width = c.tensor_spec().tile().get_width();
    const uint32_t tile_hw = tile_height * tile_width;

    uint32_t rt_c_num_tiles;
    uint32_t num_rows_per_tile = 0;
    uint32_t row_blocks_per_channel = 1;
    uint32_t tiles_per_row_width = 1;
    uint32_t common_row_width_elements = 0;
    uint32_t reader_stride_size_bytes = 0;
    uint32_t writer_stride_size_bytes = 0;
    uint32_t rm_rows_scale = 1;
    std::array<uint32_t, 3> rm_units_per_page = {1, 1, 1};
    std::array<uint32_t, 3> rm_unit_bytes = {0, 0, 0};

    if (row_major_inputs) {
        const auto split =
            get_rm_row_split(a.tensor_spec(), b.has_value() ? &b->tensor_spec() : nullptr, c.tensor_spec());
        const bool split_rows = split.units_per_row > 1 && split.supported;
        if (split_rows) {
            rm_rows_scale = split.units_per_row;
            rm_units_per_page = split.units_per_page;
            rm_unit_bytes = {
                split.unit_width * a.element_size(),
                split.unit_width * (b.has_value() ? b->element_size() : a.element_size()),
                split.unit_width * c.element_size()};
        }
        const uint32_t c_aligned_page_size = c.mesh_buffer().aligned_page_size();
        const uint32_t a_aligned_page_size = a.mesh_buffer().aligned_page_size();
        const uint32_t b_aligned_page_size = b.has_value() ? b->mesh_buffer().aligned_page_size() : a_aligned_page_size;

        const uint32_t c_row_width_elements_aligned = c_aligned_page_size / c.element_size();
        const uint32_t a_row_width_elements_aligned = a_aligned_page_size / a.element_size();
        const uint32_t b_row_width_elements_aligned =
            b.has_value() ? (b_aligned_page_size / b->element_size()) : a_row_width_elements_aligned;

        common_row_width_elements = c_row_width_elements_aligned;
        if (aWt_r == cWt_r) {
            common_row_width_elements = std::min(common_row_width_elements, a_row_width_elements_aligned);
        }
        if (b.has_value() && bWt_r == cWt_r) {
            common_row_width_elements = std::min(common_row_width_elements, b_row_width_elements_aligned);
        }
        if (split_rows) {
            common_row_width_elements = split.unit_width;
        }
        common_row_width_elements = std::max<uint32_t>(1u, common_row_width_elements);

        num_rows_per_tile = std::max<uint32_t>(1u, tile_hw / common_row_width_elements);
        const bool aligned_for_a = split_rows ? rm_unit_bytes[0] % a_alignment == 0
                                   : (aWt_r == cWt_r)
                                       ? ((common_row_width_elements * a.element_size()) == a_aligned_page_size)
                                       : true;
        const bool aligned_for_b = split_rows ? rm_unit_bytes[1] % b_alignment == 0
                                   : (b.has_value() && bWt_r == cWt_r)
                                       ? ((common_row_width_elements * b->element_size()) == b_aligned_page_size)
                                       : true;
        const bool aligned_for_c = split_rows ? rm_unit_bytes[2] % c_alignment == 0
                                              : (common_row_width_elements * c.element_size()) == c_aligned_page_size;
        if (!aligned_for_a || !aligned_for_b || !aligned_for_c) {
            num_rows_per_tile = 1;
        }

        row_blocks_per_channel = tt::div_up(cHt_r * rm_rows_scale, num_rows_per_tile);
        const uint32_t total_row_blocks = cND * cD * cN * cC * row_blocks_per_channel;
        tiles_per_row_width = tt::div_up(common_row_width_elements, tile_hw);
        const uint32_t a_tile_bytes = tile_hw * a.element_size();
        const uint32_t a_row_width_bytes = common_row_width_elements * a.element_size();
        reader_stride_size_bytes =
            (a_row_width_bytes > a_tile_bytes) ? a_tile_bytes : tt::round_up(a_row_width_bytes, a_alignment);
        const uint32_t c_tile_bytes = tile_hw * c.element_size();
        const uint32_t c_row_width_bytes = common_row_width_elements * c.element_size();
        writer_stride_size_bytes =
            (c_row_width_bytes > c_tile_bytes) ? c_tile_bytes : tt::round_up(c_row_width_bytes, c_alignment);
        rt_c_num_tiles = total_row_blocks;
    } else {
        rt_c_num_tiles = c.physical_volume() / tile_hw;
    }

    uint32_t c_shard_height{}, c_shard_width{}, num_shards_per_width{};

    CMAKE_UNIQUE_NAMESPACE::ShardShapeGenerator a_shard_shape_generator;
    CMAKE_UNIQUE_NAMESPACE::ShardShapeGenerator b_shard_shape_generator;
    CMAKE_UNIQUE_NAMESPACE::ShardShapeGenerator c_shard_shape_generator;

    bool all_same_shard_spec = rt_has_sharding && a.memory_config().is_sharded() && b.has_value() &&
                               b->memory_config().is_sharded() && c.memory_config().is_sharded() &&
                               shard_specs->a_shard_spec == shard_specs->b_shard_spec &&
                               shard_specs->a_shard_spec == shard_specs->c_shard_spec;

    if (rt_has_sharding) {
        core_group_1_storage = grid;
        a_shard_shape_generator = CMAKE_UNIQUE_NAMESPACE::ShardShapeGenerator(shard_specs->a_shard_spec, a);
        if (b.has_value()) {
            b_shard_shape_generator = CMAKE_UNIQUE_NAMESPACE::ShardShapeGenerator(shard_specs->b_shard_spec, *b);
        }
        c_shard_shape_generator = CMAKE_UNIQUE_NAMESPACE::ShardShapeGenerator(shard_specs->c_shard_spec, c);
        c_shard_height = shard_specs->c_shard_spec.shape[0] / tile_height;
        c_shard_width = shard_specs->c_shard_spec.shape[1] / tile_width;
        num_shards_per_width = CMAKE_UNIQUE_NAMESPACE::get_shards_per_width(
            shard_specs->c_shard_spec, CMAKE_UNIQUE_NAMESPACE::get_memory_layout(a, b, c));

        if (zero_start_grid) {
            auto bbox = core_group_1_storage.bounding_box();
            cores_storage = grid_to_cores_with_noop(
                bbox.end_coord.x,
                bbox.end_coord.y,
                compute_with_storage_grid.x,
                compute_with_storage_grid.y,
                row_major);
        } else {
            cores_storage = grid_to_cores_with_noop(core_group_1_storage, all_device_cores, row_major);
        }
    } else if (zero_start_grid) {
        std::tie(
            num_cores,
            all_cores,
            core_group_1_storage,
            core_group_2_storage,
            num_tiles_per_core_group_1,
            num_tiles_per_core_group_2) =
            tt::tt_metal::split_work_to_cores(compute_with_storage_grid, rt_c_num_tiles, row_major);
        cores_storage =
            grid_to_cores(num_cores_total, compute_with_storage_grid.x, compute_with_storage_grid.y, row_major);
    } else {
        split = &interleaved_split(all_device_cores, rt_c_num_tiles, row_major);
        num_cores = split->num_cores;
        num_tiles_per_core_group_1 = split->tiles_1;
        num_tiles_per_core_group_2 = split->tiles_2;
    }
    const auto& core_group_1 = split ? split->group_1 : core_group_1_storage;
    const auto& core_group_2 = split ? split->group_2 : core_group_2_storage;
    const auto& cores = split ? split->cores : cores_storage;

    // Core-invariant values, computed once rather than per work core.
    const bool rt_is_quant_op = operation_attributes.is_quant_op;
    TT_FATAL(
        rt_is_quant_op ==
            ((operation_attributes.post_activations.size() == 1) &&
             (operation_attributes.post_activations[0].type() == ttnn::operations::unary::UnaryOpType::ZERO_POINT)),
        "Quantization op needs to exactly one zero-point value as a post activation");
    const uint32_t quantization_zero_point =
        rt_is_quant_op
            ? std::bit_cast<uint32_t>(operation_attributes.post_activations[0].get_param_if<float>(0).value_or(0.0f))
            : 0u;
    uint32_t compute_scalar_value = quantization_zero_point;
    if (b.has_value() && (operation_attributes.binary_op_type == BinaryOpType::WHERE_TTS ||
                          operation_attributes.binary_op_type == BinaryOpType::WHERE_TST)) {
        // The kernel bit-casts float scalars as one fp32 word, so pack them as fp32.
        const auto value_dtype = b->dtype();
        const bool int_fill = value_dtype == DataType::INT32 || value_dtype == DataType::UINT32;
        compute_scalar_value = pack_scalar_runtime_arg(
            operation_attributes.scalar.value(), int_fill ? value_dtype : DataType::FLOAT32, false);
        // A 16-bit DST truncates the fill, so round a bf16 value's scalar to nearest even on the host.
        if (value_dtype == DataType::BFLOAT16) {
            compute_scalar_value =
                std::bit_cast<uint32_t>(static_cast<float>(bfloat16(std::bit_cast<float>(compute_scalar_value))));
        }
    }
    // Scalar operand (no b): goes to the writer (tile path) or reader (row-major path); 0 when b is a tensor.
    // An 8-bit add, sub or mul packs its scalar as INT32 and reads the 8-bit tensor as a zero-extended byte since the
    // result is masked with & 0xFF. For example, int8 -5 - (-5):
    //   1. The scalar -5 is packed as 0xFFFFFFFB.
    //   2. The tensor value -5 is read as the byte 0xFB, which is 251.
    //   3. The sub computes 251 - (-5) = 256.
    //   4. The mask & 0xFF turns 256 into 0.
    // An add follows the same steps. For int8 -5 + (-5), step 3 computes 251 + (-5) = 246 and step 4 keeps 246,
    // which is the int8 value -10.
    // A mul follows the same steps. For int8 -5 * (-5), step 3 computes 251 * (-5) = -1255.
    // The low byte of -1255 is 0x19 and step 4 keeps it (int8 value 25).
    const uint32_t packed_scalar =
        b.has_value()
            ? 0u
            : pack_scalar_runtime_arg(
                  *operation_attributes.scalar,
                  binary::utils::is_8bit_wrapping_op(operation_attributes.binary_op_type, a.dtype()) ? DataType::INT32
                  : operation_attributes.binary_op_type == BinaryOpType::LDEXP
                      ? compute_b_dtype(operation_attributes, a, b)
                      : a.dtype(),
                  rt_is_quant_op);

    // Row broadcast column group: 1 for small shares, kMaxColGroup for large; 0 = page order.
    const uint32_t col_group = [&] {
        if (!b.has_value() || row_major_inputs || rt_has_sharding || cHt < 2 ||
            operation_attributes.subtile_broadcast_type != SubtileBroadcastType::ROW_B) {
            return 0u;
        }
        const uint32_t tiles_per_core = tt::div_up(rt_c_num_tiles, std::max(num_cores, 1u));
        const uint32_t dram_banks = a.device()->allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
        const uint32_t min_tiles = std::gcd(cWt, dram_banks) > 1 ? CMAKE_UNIQUE_NAMESPACE::kColGroupFewBanksMinTiles
                                                                 : CMAKE_UNIQUE_NAMESPACE::kColGroupMinTiles;
        return tiles_per_core >= min_tiles ? CMAKE_UNIQUE_NAMESPACE::kMaxColGroup : 1u;
    }();

    // Noop cores get zero-filled runtime args, sized to match the active kernel variant so unused cores
    // neither inflate the per-kernel max runtime-arg allocation nor change slot count when a core flips
    // between noop and work across differently-shaped cache hits.
    const size_t noop_reader_len = row_major_inputs ? 30 : 24;
    const size_t noop_writer_len = row_major_inputs ? 16 : (b.has_value() ? 11 : 12);
    const size_t base_compute_len = base_compute_args_len(op_type);
    const size_t noop_compute_len = base_compute_len + activation_scalars.size();
    const auto append_activation_scalars = [&](RuntimeArgList& compute_args) {
        TT_FATAL(
            compute_args.size() <= base_compute_len,
            "compute_args.size() ({}) should be at most base_compute_len ({}) but isn't",
            compute_args.size(),
            base_compute_len);
        compute_args.resize(base_compute_len, 0u);
        compute_args.insert(compute_args.end(), activation_scalars.begin(), activation_scalars.end());
    };

    // Scratch lists reused for every core; each core below reassigns all three in full before fn().
    RuntimeArgList reader_runtime_args;
    RuntimeArgList writer_runtime_args;
    RuntimeArgList compute_runtime_args;
    reader_runtime_args.reserve(noop_reader_len);
    writer_runtime_args.reserve(noop_writer_len);
    compute_runtime_args.reserve(noop_compute_len);

    uint32_t current_block = 0;
    for (uint32_t i = 0, start_tile_id = 0; i < num_cores_total; i++) {
        const auto& core = cores[i];

        uint32_t a_num_tiles = 0;
        uint32_t b_num_tiles = 0;
        uint32_t c_num_tiles_core = 0;
        if (core_group_1.contains(core)) {
            c_num_tiles_core = num_tiles_per_core_group_1;
        } else if (core_group_2.contains(core)) {
            c_num_tiles_core = num_tiles_per_core_group_2;
        } else {
            reader_runtime_args.assign(noop_reader_len, 0u);
            writer_runtime_args.assign(noop_writer_len, 0u);
            compute_runtime_args.assign(noop_compute_len, 0u);
            fn(core, reader_runtime_args, writer_runtime_args, compute_runtime_args, /*has_work=*/false);
            continue;
        }

        uint32_t c_start_id = 0;
        uint32_t c_current_shard_width = 0;
        if (rt_has_sharding) {
            if (all_same_shard_spec) {
                c_num_tiles_core = c_shard_height * c_shard_width;
                c_current_shard_width = c_shard_width;
                a_num_tiles = c_shard_height * c_shard_width;
            } else {
                auto c_shard_shape = c_shard_shape_generator(core);
                c_num_tiles_core = c_shard_shape[0] * c_shard_shape[1];
                c_current_shard_width = c_shard_shape[1];
                auto a_shard_shape = a_shard_shape_generator(core);
                a_num_tiles = a_shard_shape[0] * a_shard_shape[1];
            }
            c_start_id =
                (i / num_shards_per_width) * (c_shard_height * cWt) + (i % num_shards_per_width) * c_shard_width;
        } else {
            c_start_id = start_tile_id;
        }

        uint32_t compute_tiles = row_major_inputs ? (c_num_tiles_core * tiles_per_row_width) : c_num_tiles_core;

        if (b.has_value()) {
            if (rt_has_sharding) {
                if (all_same_shard_spec) {
                    b_num_tiles = c_shard_height * c_shard_width;
                } else {
                    auto b_shard_shape = b_shard_shape_generator(core);
                    b_num_tiles = b_shard_shape[0] * b_shard_shape[1];
                }
            }
            if (row_major_inputs) {
                writer_runtime_args = {
                    0u,  // output address: tensor::dst
                    common_row_width_elements,
                    c_num_tiles_core,
                    cD,
                    cN,
                    cC,
                    cHt_r * rm_rows_scale,
                    cND,
                    current_block,
                    num_rows_per_tile,
                    static_cast<uint32_t>(c.mesh_buffer().aligned_page_size()),
                    c_alignment,
                    tiles_per_row_width,
                    writer_stride_size_bytes,
                    rm_units_per_page[2],
                    rm_unit_bytes[2]};
            } else {
                writer_runtime_args = {
                    0u,  // output address: tensor::dst
                    c_start_id,
                    c_num_tiles_core,
                    c_current_shard_width,
                    cD,
                    cN,
                    cC,
                    cHt,
                    cWt,
                    cND,
                    col_group};
            }

            auto [freq, counter] = CMAKE_UNIQUE_NAMESPACE::calculate_compute_kernel_args(
                operation_attributes.subtile_broadcast_type, c_start_id, cHt, cWt);
            if (row_major_inputs) {
                freq = 1;
                counter = 0;
            }
            if (operation_attributes.binary_op_type == BinaryOpType::ISCLOSE) {
                compute_runtime_args = {
                    compute_tiles,
                    freq,
                    counter,
                    // rtol and atol are float variables
                    std::bit_cast<uint32_t>(operation_attributes.rtol),
                    std::bit_cast<uint32_t>(operation_attributes.atol)};
            } else {
                compute_runtime_args = {compute_tiles, freq, counter, compute_scalar_value};
            }
        } else {
            if (row_major_inputs) {
                writer_runtime_args = {
                    0u,  // output address: tensor::dst
                    common_row_width_elements,
                    c_num_tiles_core,
                    cD,
                    cN,
                    cC,
                    cHt_r * rm_rows_scale,
                    cND,
                    current_block,
                    num_rows_per_tile,
                    static_cast<uint32_t>(c.mesh_buffer().aligned_page_size()),
                    c_alignment,
                    tiles_per_row_width,
                    writer_stride_size_bytes,
                    rm_units_per_page[2],
                    rm_unit_bytes[2]};
            } else {
                writer_runtime_args = {
                    packed_scalar,
                    0u,  // output address: tensor::dst
                    c_start_id,
                    c_num_tiles_core,
                    c_current_shard_width,
                    cD,
                    cN,
                    cC,
                    cHt,
                    cWt,
                    cND,
                    0u};
            }

            compute_runtime_args = {compute_tiles, 0u, 0u, compute_scalar_value};
        }

        if (row_major_inputs) {
            const uint32_t b_page_size = b.has_value() ? static_cast<uint32_t>(b->mesh_buffer().aligned_page_size())
                                                       : static_cast<uint32_t>(a.mesh_buffer().aligned_page_size());
            const uint32_t bD_arg = b.has_value() ? bD : 1u;
            const uint32_t bN_arg = b.has_value() ? bN : 1u;
            const uint32_t bC_arg = b.has_value() ? bC : 1u;
            const uint32_t bHt_r_arg = b.has_value() ? bHt_r * rm_rows_scale : 1u;
            reader_runtime_args = {
                0u,  // a address: tensor::src_a
                c_num_tiles_core,
                aD,
                aN,
                aC,
                aHt_r * rm_rows_scale,
                aND,
                0u,  // b address: tensor::src_b
                bD_arg,
                bN_arg,
                bC_arg,
                bHt_r_arg,
                bND,
                cHt_r * rm_rows_scale,
                cC,
                cND,
                current_block,
                num_rows_per_tile,
                common_row_width_elements,
                static_cast<uint32_t>(a.mesh_buffer().aligned_page_size()),
                b_page_size,
                a_alignment,
                b_alignment,
                tiles_per_row_width,
                reader_stride_size_bytes,
                packed_scalar,
                rm_units_per_page[0],
                rm_unit_bytes[0],
                rm_units_per_page[1],
                rm_unit_bytes[1]};
        } else {
            reader_runtime_args = {
                0u,  // a address: tensor::src_a
                c_start_id,
                a_num_tiles,
                c_num_tiles_core,
                c_current_shard_width,
                aHt * aWt * aC * aN * aD * (aND > 1),
                aHt * aWt * aC * aN * (aD > 1),
                aHt * aWt * aC * (aN > 1),
                aHt * aWt * (aC > 1),
                cD,
                cN,
                cC,
                cHt,
                cWt,
                cND,
                0u,  // b address: tensor::src_b
                bHt * bWt * bC * bN * bD * (bND > 1),
                bHt * bWt * bC * bN * (bD > 1),
                bHt * bWt * bC * (bN > 1),
                bHt * bWt * (bC > 1),
                b_num_tiles,
                aWt,
                bWt,
                col_group,
            };
        }

        if (op_type == BinaryOpType::REQUANT) {
            compute_runtime_args.push_back(std::bit_cast<uint32_t>(
                operation_attributes.post_activations[0].get_param_if<float>(1).value_or(0.0f)));
        }
        append_activation_scalars(compute_runtime_args);

        fn(core, reader_runtime_args, writer_runtime_args, compute_runtime_args, /*has_work=*/true);

        start_tile_id += c_num_tiles_core;
        if (row_major_inputs) {
            current_block += c_num_tiles_core;
        }
    }
}

// Names of the program's kernels, dataflow buffers (DFBs), scratchpad and tensor parameters. A DFB's accessor
// name, the dfb::<name> its kernels use, is its spec name, and so is the scratchpad's. Each DFB stands for the
// legacy circular buffer named next to it.
const KernelSpecName READER_KERNEL{"reader"};
const KernelSpecName WRITER_KERNEL{"writer"};
const KernelSpecName COMPUTE_KERNEL{"compute"};

const DFBSpecName IN_A_DFB{"in_a"};                    // c_0: operand a
const DFBSpecName IN_B_DFB{"in_b"};                    // c_1: operand b, or the tile holding the scalar
const DFBSpecName OUT_DFB{"out"};                      // c_2: the result
const DFBSpecName LHS_DFB{"lhs"};                      // c_3: a after its activations
const DFBSpecName RHS_DFB{"rhs"};                      // c_4: b after its activations
const DFBSpecName BCAST_A_DFB{"bcast_a"};              // c_5: a broadcast by the LLK (FPU broadcast kernels)
const DFBSpecName BCAST_B_DFB{"bcast_b"};              // c_6: b broadcast by the LLK (FPU broadcast kernels)
const ScratchpadSpecName HELD_B_SCRATCHPAD{"held_b"};  // c_7: the interleaved row broadcast's cached B tiles

const TensorParamName INPUT_A_TENSOR{"input_a"};
const TensorParamName INPUT_B_TENSOR{"input_b"};
const TensorParamName OUTPUT_TENSOR{"output"};

// Runtime-arg names, indexed by the slot for_each_core_runtime_args fills. A slot with no name is not passed to the
// kernel: the tensor bindings carry the buffer addresses those slots held, and each row-major accessor takes its
// operand's aligned page size from the tensor argument. Every reader source of a layout shares one table, the way
// every reader used to receive the same row; each source reads only the names it needs.
constexpr std::array<const char*, 24> kReaderArgNames = {
    nullptr,            // 0: a address -> tensor::src_a
    "start_tile_id",    // 1
    "src_num_tiles",    // 2
    "dst_num_tiles",    // 3
    "dst_shard_width",  // 4
    "nD_stride",        // 5
    "d_stride",         // 6
    "n_stride",         // 7
    "c_stride",         // 8
    "D",                // 9
    "N",                // 10
    "C",                // 11
    "Ht",               // 12
    "Wt",               // 13
    "cND",              // 14
    nullptr,            // 15: b address -> tensor::src_b
    "nD_stride_b",      // 16
    "d_stride_b",       // 17
    "n_stride_b",       // 18
    "c_stride_b",       // 19
    "src_num_tiles_b",  // 20
    "a_row_wt",         // 21
    "b_row_wt",         // 22
    "col_group",        // 23
};
constexpr std::array<const char*, 30> kReaderRmArgNames = {
    nullptr,                // 0: a address -> tensor::src_a
    "dst_num_tiles",        // 1
    "aD",                   // 2
    "aN",                   // 3
    "aC",                   // 4
    "aHt",                  // 5
    "aND",                  // 6
    nullptr,                // 7: b address -> tensor::src_b
    "bD",                   // 8
    "bN",                   // 9
    "bC",                   // 10
    "bHt",                  // 11
    "bND",                  // 12
    "cHt",                  // 13
    "cC",                   // 14
    "cND",                  // 15
    "current_block_start",  // 16
    "rows_per_tile",        // 17
    "row_width_elements",   // 18
    nullptr,                // 19: a's aligned page size -> tensor::src_a
    nullptr,                // 20: b's aligned page size -> tensor::src_b
    "alignment_a",          // 21
    "alignment_b",          // 22
    "tiles_per_row",        // 23
    "stride_size_bytes",    // 24
    "packed_scalar",        // 25
    "units_per_page_a",     // 26
    "unit_bytes_a",         // 27
    "units_per_page_b",     // 28
    "unit_bytes_b",         // 29
};
constexpr std::array<const char*, 11> kWriterArgNames = {
    nullptr,            // 0: output address -> tensor::dst
    "start_tile_id",    // 1
    "dst_num_tiles",    // 2
    "dst_shard_width",  // 3
    "D",                // 4
    "N",                // 5
    "C",                // 6
    "Ht",               // 7
    "Wt",               // 8
    "cND",              // 9
    "col_group",        // 10
};
constexpr std::array<const char*, 12> kWriterScalarArgNames = {
    "packed_scalar",    // 0
    nullptr,            // 1: output address -> tensor::dst
    "start_tile_id",    // 2
    "dst_num_tiles",    // 3
    "dst_shard_width",  // 4
    "D",                // 5
    "N",                // 6
    "C",                // 7
    "Ht",               // 8
    "Wt",               // 9
    "cND",              // 10
    nullptr,            // 11: padding no kernel reads
};
constexpr std::array<const char*, 16> kWriterRmArgNames = {
    nullptr,                // 0: output address -> tensor::dst
    "row_width_elements",   // 1
    "dst_num_tiles",        // 2
    "D",                    // 3
    "N",                    // 4
    "C",                    // 5
    "Ht",                   // 6
    "cND",                  // 7
    "current_block_start",  // 8
    "rows_per_tile",        // 9
    nullptr,                // 10: output's aligned page size -> tensor::dst
    "alignment",            // 11
    "tiles_per_row",        // 12
    "stride_size_bytes",    // 13
    "units_per_page",       // 14
    "unit_bytes",           // 15
};

// The three kernels' runtime-arg names, slot by slot; an empty name marks a slot that is not passed.
struct KernelArgNames {
    std::vector<std::string> reader;
    std::vector<std::string> writer;
    std::vector<std::string> compute;
    bool sharded = false;  // some operand is natively sharded: the shard sizes are per-core args
};

template <size_t N>
std::vector<std::string> to_names(const std::array<const char*, N>& names) {
    std::vector<std::string> result;
    result.reserve(N);
    for (const char* name : names) {
        result.emplace_back(name == nullptr ? "" : name);
    }
    return result;
}

// Picks the tables of the kernel variants create_program_artifacts builds for these operands, and names the compute
// slots: num_tiles, tile_freq and tile_start, then the op's scalars (ISCLOSE's tolerances, the quantization ops' zero
// points, where's fill value), then the activations' runtime scalars.
KernelArgNames kernel_arg_names(
    const BinaryNgDeviceOperation::operation_attributes_t& operation_attributes,
    const std::optional<Tensor>& b,
    bool has_sharding,
    size_t num_activation_scalars) {
    const bool row_major = CMAKE_UNIQUE_NAMESPACE::should_use_row_major_path(operation_attributes, b, has_sharding);

    KernelArgNames names{.sharded = has_sharding};
    names.reader = row_major ? to_names(kReaderRmArgNames) : to_names(kReaderArgNames);
    names.writer = row_major       ? to_names(kWriterRmArgNames)
                   : b.has_value() ? to_names(kWriterArgNames)
                                   : to_names(kWriterScalarArgNames);

    const auto op_type = operation_attributes.binary_op_type;
    names.compute = {"num_tiles", "tile_freq", "tile_start", ""};
    if (op_type == BinaryOpType::ISCLOSE) {
        names.compute[3] = "rtol";
        names.compute.emplace_back("atol");
    } else if (operation_attributes.is_quant_op) {
        names.compute[3] = "zero_point";
        if (op_type == BinaryOpType::REQUANT) {
            names.compute.emplace_back("out_zero_point");
        }
    } else if (operation_attributes.is_where_op) {
        names.compute[3] = "scalar";
    }
    names.compute.resize(base_compute_args_len(op_type));
    for (size_t i = 0; i < num_activation_scalars; ++i) {
        names.compute.push_back(fmt::format("{}{}", kActivationScalarArgPrefix, i));
    }
    return names;
}

// The args whose value differs from core to core: the core's place in the work split and its share of it. Every other
// named arg holds the same value on every work core, so it goes once as a common runtime arg. A noop core then sees
// the real dims and scalars beside a zero tile count instead of all zeros; every kernel bounds its work by its tile
// count, so it still does nothing. Fewer per-core args keep a cache hit cheap on the host: each one is a table entry
// per core to build and to apply.
// (Compute's tile_freq, the broadcast period, is common: every compute kernel returns before reading it when num_tiles
// is 0.)
constexpr std::array<std::string_view, 5> kPerCoreArgNames = {
    "start_tile_id",        // reader, writer: the core's first output tile
    "dst_num_tiles",        // reader, writer: the core's output tiles (row blocks on the row-major path)
    "current_block_start",  // row-major reader, writer: the core's first row block
    "num_tiles",            // compute: the core's tiles
    "tile_start",           // compute: the core's offset into the broadcast period
};
// The core's shard sizes, 0 on every core unless an operand is sharded.
constexpr std::array<std::string_view, 3> kShardPerCoreArgNames = {
    "src_num_tiles",    // reader: the core's a shard, in tiles
    "src_num_tiles_b",  // reader: the core's b shard, in tiles
    "dst_shard_width",  // reader, writer: the core's output shard width, in tiles
};

bool is_per_core_arg(std::string_view name, bool sharded) {
    return std::ranges::find(kPerCoreArgNames, name) != kPerCoreArgNames.end() ||
           (sharded && std::ranges::find(kShardPerCoreArgNames, name) != kShardPerCoreArgNames.end());
}

// A kernel's runtime-arg schema: its named slots, in slot order, split into per-core and common args.
KernelSpec::RuntimeArgSchema runtime_arg_schema(const std::vector<std::string>& names, bool sharded) {
    KernelSpec::RuntimeArgSchema schema;
    for (const auto& name : names) {
        if (!name.empty()) {
            (is_per_core_arg(name, sharded) ? schema.runtime_arg_names : schema.common_runtime_arg_names)
                .emplace_back(name);
        }
    }
    return schema;
}

// Builds the complete ProgramRunArgs: every per-core runtime arg of the three kernels on every core of the worker grid
// (noop cores get zeros), every common runtime arg, and a TensorArgument for every TensorParameter.
// create_program_artifacts() (cache miss) and override_runtime_arguments() (cache hit) both return it, which keeps the
// two paths identical.
ProgramRunArgs build_program_run_args(
    const BinaryNgDeviceOperation::operation_attributes_t& operation_attributes,
    const Tensor& a,
    const std::optional<Tensor>& b,
    const Tensor& c,
    const std::optional<AllShardSpecs>& shard_specs,
    const std::vector<uint32_t>& activation_scalars,
    const KernelArgNames& names) {
    ProgramRunArgs run_args;

    // These arguments replace the buffer addresses the legacy rows carried and the re-pointing of the tensor-backed
    // circular buffers: a DFB borrowed from a tensor takes its address from that tensor's argument.
    run_args.tensor_args.emplace(INPUT_A_TENSOR, a.mesh_tensor());
    if (b.has_value()) {
        run_args.tensor_args.emplace(INPUT_B_TENSOR, b->mesh_tensor());
    }
    run_args.tensor_args.emplace(OUTPUT_TENSOR, c.mesh_tensor());

    // A per-core slot's values are kept by core, in the order the builder visits the cores, and become a table of
    // their own at the end: a copy of one core -> visit-order table, so the cores are hashed once per call rather
    // than once per arg. A common slot takes its value from the first work core and must hold it on every other work
    // core (noop cores get zeros for every slot and are not compared); with no work core at all it stays 0, which
    // every core used to get.
    struct KernelTables {
        const char* kernel = nullptr;
        KernelRunArgs run_args;
        std::vector<const std::string*> per_core;    // per slot; the name of a per-core arg, else null
        std::vector<const std::string*> common;      // per slot; the name of a common arg, else null
        std::vector<std::vector<uint32_t>> by_core;  // per slot; a per-core arg's values, in visit order
        std::vector<uint32_t> common_values;         // per slot
        bool have_common_values = false;
    };
    const size_t num_cores = operation_attributes.worker_grid.num_cores();
    const auto make_tables =
        [&](const KernelSpecName& kernel, const std::vector<std::string>& slot_names, const char* kernel_label) {
            KernelTables tables{.kernel = kernel_label, .run_args = KernelRunArgs{.kernel = kernel}};
            for (const auto& name : slot_names) {
                const bool per_core = !name.empty() && is_per_core_arg(name, names.sharded);
                tables.per_core.push_back(per_core ? &name : nullptr);
                tables.common.push_back(!name.empty() && !per_core ? &name : nullptr);
            }
            tables.by_core.resize(slot_names.size());
            for (size_t slot = 0; slot < slot_names.size(); ++slot) {
                if (tables.per_core[slot] != nullptr) {
                    tables.by_core[slot].reserve(num_cores);
                }
            }
            tables.common_values.assign(slot_names.size(), 0u);
            return tables;
        };
    auto reader = make_tables(READER_KERNEL, names.reader, "reader");
    auto writer = make_tables(WRITER_KERNEL, names.writer, "writer");
    auto compute = make_tables(COMPUTE_KERNEL, names.compute, "compute");

    const auto add = [](KernelTables& tables, const CoreCoord& core, const RuntimeArgList& row, bool has_work) {
        TT_FATAL(
            row.size() == tables.per_core.size(),
            "binary_ng: the {} runtime-arg builder filled {} slots, but the {} kernel's schema has {}",
            tables.kernel,
            row.size(),
            tables.kernel,
            tables.per_core.size());
        for (size_t slot = 0; slot < row.size(); ++slot) {
            if (tables.per_core[slot] != nullptr) {
                tables.by_core[slot].push_back(row[slot]);
            }
        }
        if (!has_work) {
            return;
        }
        if (!tables.have_common_values) {
            tables.common_values.assign(row.begin(), row.end());
            tables.have_common_values = true;
            return;
        }
        for (size_t slot = 0; slot < row.size(); ++slot) {
            TT_FATAL(
                tables.common[slot] == nullptr || row[slot] == tables.common_values[slot],
                "binary_ng: the {} kernel's common runtime arg {} is {} on core {} but {} on an earlier work core",
                tables.kernel,
                *tables.common[slot],
                row[slot],
                core.str(),
                tables.common_values[slot]);
        }
    };

    // Each core, mapped to its place in the visit order.
    Table<NodeCoord, ArgValue> core_order;
    for_each_core_runtime_args(
        operation_attributes,
        a,
        b,
        c,
        shard_specs,
        activation_scalars,
        [&](const CoreCoord& core,
            const RuntimeArgList& reader_args,
            const RuntimeArgList& writer_args,
            const RuntimeArgList& compute_args,
            bool has_work) {
            const bool first_visit = core_order.emplace(core, static_cast<uint32_t>(core_order.size())).second;
            TT_FATAL(first_visit, "binary_ng: the runtime-arg builder visited core {} twice", core.str());
            add(reader, core, reader_args, has_work);
            add(writer, core, writer_args, has_work);
            add(compute, core, compute_args, has_work);
        });

    const auto finish = [&core_order](KernelTables& tables) {
        for (size_t slot = 0; slot < tables.per_core.size(); ++slot) {
            if (tables.per_core[slot] != nullptr) {
                Table<NodeCoord, ArgValue> values = core_order;
                for (auto& [core, value] : values) {
                    value = tables.by_core[slot][value.to_uint32()];
                }
                tables.run_args.runtime_arg_values.emplace(*tables.per_core[slot], std::move(values));
            } else if (tables.common[slot] != nullptr) {
                tables.run_args.common_runtime_arg_values.emplace(*tables.common[slot], tables.common_values[slot]);
            }
        }
        return std::move(tables.run_args);
    };
    run_args.kernel_run_args.push_back(finish(reader));
    run_args.kernel_run_args.push_back(finish(writer));
    run_args.kernel_run_args.push_back(finish(compute));
    return run_args;
}

}  // namespace

// Implements c = a op b
ttnn::device_operation::ProgramArtifacts BinaryNgDeviceOperation::ProgramFactory::create_program_artifacts(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args, tensor_return_value_t& c) {
    using namespace tt;
    using namespace tt::tt_metal;

    ProgramSpec spec{.name = "binary_ng"};

    const auto& a = tensor_args.input_tensor_a;
    const auto& b = tensor_args.input_tensor_b;
    const bool is_sfpu_op = operation_attributes.is_sfpu;
    const bool is_quant_op = operation_attributes.is_quant_op;
    const bool is_where_op = operation_attributes.is_where_op;
    if (is_quant_op) {
        TT_FATAL(is_sfpu_op, "Quantization op is SFPU-only");
    }

    const auto shard_volumes = get_shard_volumes(
        a.tensor_spec(), b.has_value() ? b->tensor_spec() : std::optional<tt::tt_metal::TensorSpec>{}, c.tensor_spec());
    const auto has_sharding = shard_volumes.has_value();
    const auto a_sharded = has_sharding and shard_volumes->a_shard_volume.has_value();
    const auto b_sharded = has_sharding and shard_volumes->b_shard_volume.has_value();
    const auto c_sharded = has_sharding and shard_volumes->c_shard_volume.has_value();
    const auto a_num_tiles_per_shard = has_sharding ? shard_volumes->a_shard_volume : std::nullopt;
    const auto b_num_tiles_per_shard = has_sharding ? shard_volumes->b_shard_volume : std::nullopt;
    const auto c_num_tiles_per_shard = has_sharding ? shard_volumes->c_shard_volume : std::nullopt;

    const auto a_dtype = a.dtype();
    const auto b_dtype = compute_b_dtype(operation_attributes, a, b);
    const auto c_dtype = c.dtype();
    // Int8 input (dequant/requant operand A) is read through the UInt8 unpacker.
    const auto a_data_format = cb_dataformat_for(a_dtype);
    const auto b_data_format = cb_dataformat_for(b_dtype);
    const auto c_data_format = datatype_to_dataformat_converter(c_dtype);
    // Int8 output is packed through the UInt8 packer path.
    const auto c_pack_data_format = cb_dataformat_for(c_dtype);
    const bool uint8_out_typecast = is_uint8_out_typecast(is_quant_op, a_dtype, c_dtype);

    uint32_t a_single_tile_size = tt::tile_size(a_data_format);
    uint32_t b_single_tile_size = tt::tile_size(b_data_format);
    uint32_t c_single_tile_size = tt::tile_size(c_pack_data_format);

    // we parallelize the computation across the output tiles
    const auto& all_device_cores = operation_attributes.worker_grid;

    auto op_type = operation_attributes.binary_op_type;

    // fp32 dest accumulation must be enabled whenever any input or output is fp32, otherwise
    // loading fp32 tiles into a DST configured for bf16 produces tile-aligned corruption
    // for broadcast multiply (issue 43196). It also bounds the number of tiles a compute batch may
    // hold in DST (below), and picks the DEST format of the where kernels' defines.
    const bool fp32_dest_acc_en =
        c_data_format == tt::DataFormat::UInt32 || c_data_format == tt::DataFormat::Int32 ||
        c_data_format == tt::DataFormat::Float32 || a_data_format == tt::DataFormat::Float32 ||
        b_data_format == tt::DataFormat::Float32 ||
        (a_data_format == tt::DataFormat::Int32 && b_data_format == tt::DataFormat::Int32) ||
        (a_data_format == tt::DataFormat::UInt32 && b_data_format == tt::DataFormat::UInt32) ||
        // Quant SFPU kernels compute on the fp32 input in DST; keep fp32 dest
        // accumulation regardless of the (possibly narrow, e.g. uint8) output format.
        operation_attributes.is_quant_op ||
        binary::utils::is_8bit_wrapping_op(operation_attributes.binary_op_type, a_dtype) || uint8_out_typecast;

    // TODO: when handling mixed types, we must identify the appropriate dtype and pass it here to define the respective
    // LLK APIs
    const auto& op_params = operation_attributes.op_params;
    const auto op_config = is_sfpu_op
                               ? OpConfig(op_type, std::in_place_type<OpConfig::SfpuBinaryOp>, a_dtype, op_params)
                               : OpConfig(op_type, std::in_place_type<OpConfig::FpuBinaryOp>, a_dtype, op_params);

    auto compute_kernel_defines = op_config.as_defines(a_dtype, fp32_dest_acc_en);

    // Quant/requant round to nearest even for every output dtype. The init picks the clamp range:
    // [0, 255] for uint8 and [-128, 127] otherwise. The packer narrows the int32 SFPU result to uint8.
    // For int8 output, the SFPU crafts an offset-128 byte and stores through the UInt8 packer path.
    const char* quant_zp_arg = "(get_arg(args::zero_point));";
    // Requant also takes the output zero point, added after rounding.
    const char* requant_zp_args = "(get_arg(args::zero_point), get_arg(args::out_zero_point));";
    const bool int8_in = is_quant_op && a_dtype == DataType::INT8;
    const auto set_sfpu_op = [&](const std::string& init_fn, const std::string& op_fn, const char* zp_args) {
        compute_kernel_defines["BINARY_SFPU_INIT"] = init_fn + zp_args;
        compute_kernel_defines["BINARY_SFPU_OP"] = op_fn;
    };
    if (operation_attributes.binary_op_type == BinaryOpType::QUANT) {
        if (c_dtype == DataType::UINT8) {
            compute_kernel_defines["BINARY_SFPU_INIT"] = std::string("quant_uint8_tile_init") + quant_zp_arg;
        } else if (c_dtype == DataType::INT8) {
            set_sfpu_op("quant_int8_tile_init", "quant_int8_tile", quant_zp_arg);
        }
    } else if (operation_attributes.binary_op_type == BinaryOpType::DEQUANT) {
        if (int8_in) {
            set_sfpu_op("dequant_int8_tile_init", "dequant_int8_tile", quant_zp_arg);
        }
    } else if (operation_attributes.binary_op_type == BinaryOpType::REQUANT) {
        if (c_dtype == DataType::INT8) {
            set_sfpu_op(
                int8_in ? "requant_int8_in_int8_out_tile_init" : "requant_int8_tile_init",
                int8_in ? "requant_int8_in_int8_out_tile" : "requant_int8_tile",
                requant_zp_args);
        } else if (c_dtype == DataType::UINT8) {
            // uint8 output uses the standard packer narrowing (int32 SFPU result -> uint8). It reuses
            // the int32-output op body; only the init differs, to select the [0, 255] clamp.
            set_sfpu_op(
                int8_in ? "requant_int8_in_uint8_out_tile_init" : "requant_uint8_tile_init",
                int8_in ? "requant_int8_in_tile" : "requant_tile",
                requant_zp_args);
        } else if (int8_in) {
            set_sfpu_op("requant_int8_in_tile_init", "requant_int8_in_tile", requant_zp_args);
        }
    }

    // The compute kernel reads rtol and atol bits as the runtime args rtol and atol.
    if (operation_attributes.binary_op_type == BinaryOpType::ISCLOSE) {
        compute_kernel_defines["ISCLOSE_OP"] = "1";
        compute_kernel_defines["ISCLOSE_EQUAL_NAN"] = operation_attributes.equal_nan ? "1" : "0";
    }

    const auto activation_scalars = get_activation_scalar_values(operation_attributes, a, b, c);
    bool has_compute_activations = false;
    {
        const auto activations = get_compute_activations(operation_attributes, op_config, a_dtype, b_dtype, c_dtype);
        const auto& lhs_activations = activations.lhs;
        const auto& rhs_activations = activations.rhs;
        const auto& post_activations = activations.post;
        has_compute_activations = !lhs_activations.empty() || !rhs_activations.empty() || !post_activations.empty();
        // Scalars of the activations are read from compute runtime args, which get_activation_scalar_values fills.
        auto runtime_scalars = make_activation_runtime_scalars();

        add_activation_defines(compute_kernel_defines, lhs_activations, "LHS", a_dtype, &runtime_scalars);
        add_activation_defines(compute_kernel_defines, rhs_activations, "RHS", b_dtype, &runtime_scalars);

        // The PACK_RELU fast path applies ZERO_RELU via the packer config set once at the top
        // of the compute kernel.  Subtile-broadcast kernels do an intermediate
        // `pack_tile(0, cb_llk_post)` followed by `pack_reconfig_data_format(cb_llk_post, cb_out)`
        // per iteration, which clears the packer's ZERO_RELU state, so the final pack to
        // `cb_out` no longer clips negatives and RELU is silently dropped.  Restrict the
        // PACK_RELU optimization to the non-broadcast case and fall through to the SFPU
        // activation path (used by every other unary post-activation) for broadcast cases.
        const bool is_subtile_broadcast = operation_attributes.subtile_broadcast_type != SubtileBroadcastType::NONE;

        if (lhs_activations.empty() and rhs_activations.empty() and post_activations.size() == 1) {
            compute_kernel_defines["PROCESS_POST_ACTIVATIONS(i)"] = "";
            if (post_activations[0].type() == unary::UnaryOpType::RELU && !is_subtile_broadcast) {
                compute_kernel_defines["PACK_RELU"] = "1";
                unary::utils::update_macro_defines(unary::UnaryOpType::RELU, compute_kernel_defines);
            } else if (post_activations[0].type() == unary::UnaryOpType::ZERO_POINT) {
                // The zero point (and requant's output zero point) are the runtime args zero_point and out_zero_point.
                unary::utils::update_macro_defines(unary::UnaryOpType::ZERO_POINT, compute_kernel_defines);
            } else {
                add_activation_defines(
                    compute_kernel_defines, post_activations, "POST", activations.post_dtype, &runtime_scalars);
            }
        } else {
            add_activation_defines(
                compute_kernel_defines, post_activations, "POST", activations.post_dtype, &runtime_scalars);
        }
        TT_FATAL(
            runtime_scalars.values == activation_scalars,
            "binary_ng {}: compute runtime args do not match the activation scalars the kernel defines read",
            op_type);
    }

    // Determine max tiles per cycle based on sharding and output data type
    // Multi-tile processing only enabled when all tensors are sharded
    uint32_t num_tiles_per_cycle = 1;  // Conservative default
    bool enable_multi_tile = false;

    // Enable for no-broadcast case when all tensors are sharded
    if (operation_attributes.subtile_broadcast_type == SubtileBroadcastType::NONE && a_sharded && b_sharded &&
        c_sharded) {
        enable_multi_tile = true;
    }
    // Enable for scalar value case (not scalar broadcast) when input and output are sharded
    if (!b.has_value() && a_sharded && c_sharded) {
        enable_multi_tile = true;
    }

    if (enable_multi_tile && !is_where_op) {
        if (!is_sfpu_op) {
            // FPU kernels: in half-sync mode DST holds 8 tiles of 16-bit data but only 4 under fp32
            // dest accumulation (same bound as layernorm/softmax/sdpa). An 8-tile batch with fp32
            // dest wraps past the active half; with mixed fp32/bf16 operands that corrupted tile 4
            // of each batch (and tiles 0-3 when a LHS activation preceded the op) — issue 56958.
            num_tiles_per_cycle = fp32_dest_acc_en ? 4 : 8;
        } else {
            // SFPU kernel should handle 4, but for unknown reason, only 2 works
            // no document and example to show why 4 does not work, need further investigation
            num_tiles_per_cycle = 2;
        }
    }

    bool op_has_exp =
        op_type == BinaryOpType::LOGADDEXP || op_type == BinaryOpType::LDEXP || op_type == BinaryOpType::LOGADDEXP2;
    const bool inputs_row_major =
        CMAKE_UNIQUE_NAMESPACE::should_use_row_major_path(operation_attributes, b, has_sharding);

    const tt::ARCH arch = a.device()->arch();
    bool use_llk_bcast =
        !inputs_row_major && CMAKE_UNIQUE_NAMESPACE::is_llk_bcast(
                                 arch, operation_attributes.subtile_broadcast_type, a_dtype, b_dtype, fp32_dest_acc_en);

    // The B2D broadcast path for BFP formats introduces rounding that EXP/EXP2
    // amplifies beyond acceptable tolerance.
    if (use_llk_bcast && op_has_exp) {
        use_llk_bcast = false;
    }

    // Where op does not support LLK bcast for scalar and col broadcast
    if (use_llk_bcast && is_where_op &&
        (operation_attributes.subtile_broadcast_type == SubtileBroadcastType::COL_A ||
         operation_attributes.subtile_broadcast_type == SubtileBroadcastType::COL_B ||
         operation_attributes.subtile_broadcast_type == SubtileBroadcastType::SCALAR_A ||
         operation_attributes.subtile_broadcast_type == SubtileBroadcastType::SCALAR_B)) {
        use_llk_bcast = false;
    }

    // Integer relational/equality ops on UInt16 use direct SFPU comparison
    // (LT/GT/LE/GE/EQ/NE), with DEST configured for Fp16_b accumulation
    // (fp32_dest_acc_en is false for UInt16).  Under SCALAR broadcast the B2D
    // datacopy unpacker writes a single u16 lane into all DEST positions; the
    // resulting Fp16_b-tagged DEST is then read back by the SFPU comparison
    // kernel, which interprets the integer bit pattern through the
    // format-conversion path and corrupts the comparison result (#36217).
    // Fall back to software broadcast for this combination - non-broadcast u16
    // relational ops and broadcasted arithmetic u16 ops (no postprocess) are
    // unaffected.
    if (use_llk_bcast && a_data_format == tt::DataFormat::UInt16 && b_data_format == tt::DataFormat::UInt16 &&
        (op_config.postprocess.has_value() ||
         (std::holds_alternative<OpConfig::SfpuBinaryOp>(op_config.binary_op) &&
          (std::get<OpConfig::SfpuBinaryOp>(op_config.binary_op) == OpConfig::SfpuBinaryOp::LT ||
           std::get<OpConfig::SfpuBinaryOp>(op_config.binary_op) == OpConfig::SfpuBinaryOp::GT ||
           std::get<OpConfig::SfpuBinaryOp>(op_config.binary_op) == OpConfig::SfpuBinaryOp::LE ||
           std::get<OpConfig::SfpuBinaryOp>(op_config.binary_op) == OpConfig::SfpuBinaryOp::GE ||
           std::get<OpConfig::SfpuBinaryOp>(op_config.binary_op) == OpConfig::SfpuBinaryOp::EQ ||
           std::get<OpConfig::SfpuBinaryOp>(op_config.binary_op) == OpConfig::SfpuBinaryOp::NE))) &&
        (operation_attributes.subtile_broadcast_type == SubtileBroadcastType::SCALAR_A ||
         operation_attributes.subtile_broadcast_type == SubtileBroadcastType::SCALAR_B)) {
        use_llk_bcast = false;
    }

    // On Blackhole, MOVB2D into an FP32 Dst corrupts non-32-bit sources, so ROW broadcasts fall back.
    // SCALAR takes ELWADD under an FP32 Dst, which loses NaN and -0.0, so it keeps the reader broadcast too.
    // Wormhole's ROW broadcast also corrupts results in that mode for bfloat16, bfloat8_b and bfloat4_b
    // sources, so those fall back too (#68023). is_llk_bcast only takes inputs of one dtype; under fp32
    // DEST (e.g. a float32 output) those three were measured wrong, and float32, int32, uint32 and
    // uint16 pairs correct. The LLK cause is not identified yet, so the condition is the measured one:
    // the source format, not the op.
    if (use_llk_bcast && fp32_dest_acc_en) {
        auto sbt = operation_attributes.subtile_broadcast_type;
        const bool row_bcast = sbt == SubtileBroadcastType::ROW_A || sbt == SubtileBroadcastType::ROW_B ||
                               sbt == SubtileBroadcastType::ROW_A_COL_B || sbt == SubtileBroadcastType::ROW_B_COL_A;
        if (arch == tt::ARCH::BLACKHOLE) {
            bool falls_back =
                row_bcast || sbt == SubtileBroadcastType::SCALAR_A || sbt == SubtileBroadcastType::SCALAR_B;
            if (falls_back) {
                use_llk_bcast = false;
            }
        } else if (arch == tt::ARCH::WORMHOLE_B0 && row_bcast) {
            const auto is_16_bit_float = [](tt::DataFormat df) {
                return df == tt::DataFormat::Float16_b || df == tt::DataFormat::Bfp8_b || df == tt::DataFormat::Bfp4_b;
            };
            if (is_16_bit_float(a_data_format) || is_16_bit_float(b_data_format)) {
                use_llk_bcast = false;
            }
        }
    }

    // SFPU LLK-broadcast kernels unpack straight into DEST; a pre-activation's bf16 pack would lose NaN and -0.0.
    const bool llk_bcast_is_a =
        CMAKE_UNIQUE_NAMESPACE::llk_bcast_operand_is_a(operation_attributes.subtile_broadcast_type);
    if (use_llk_bcast && is_sfpu_op) {
        const auto activations =
            compute_kernel_defines.find(llk_bcast_is_a ? "PROCESS_LHS_ACTIVATIONS(i)" : "PROCESS_RHS_ACTIVATIONS(i)");
        if (activations != compute_kernel_defines.end() && !activations->second.empty()) {
            use_llk_bcast = false;
        }
    }

    // SFPU and where LLK-broadcast kernels unpack the broadcast operand straight into DEST, without c_5/c_6.
    const bool needs_bcast_staging_cb = !(use_llk_bcast && (is_sfpu_op || is_where_op));

    // ---- Tensor parameters ----
    // compute_program_hash leaves out the logical shape of every interleaved operand (tensor_args_t::to_hash), so
    // one cached program serves operands that differ in their shape and rank, e.g. [4,1,32,32] and [1,4,32,32], or
    // [1,32,64] and [1,1,32,64]. The kernels tolerate it: every shape-dependent kernel arg is a runtime arg that
    // build_program_run_args re-derives on every dispatch, a tiled operand is read page by page through its
    // accessor, and a row-major operand's accessor takes its aligned page size from the tensor argument
    // (dynamic_tensor_shape makes it an implicit common runtime arg). A sharded operand's shape in pages is in the
    // key, and the alignment of every operand, the preallocated output's included, is in the key: dynamic_tensor_shape
    // relaxes neither.
    const TensorSpecRelaxations relaxations{.dynamic_tensor_shape = true, .relax_logical_rank = true};
    spec.tensor_parameters.push_back(TensorParameter{
        .unique_id = INPUT_A_TENSOR,
        .spec = a.tensor_spec(),
        .relaxations = relaxations,
    });
    if (b.has_value()) {
        spec.tensor_parameters.push_back(TensorParameter{
            .unique_id = INPUT_B_TENSOR,
            .spec = b->tensor_spec(),
            .relaxations = relaxations,
        });
    }
    spec.tensor_parameters.push_back(TensorParameter{
        .unique_id = OUTPUT_TENSOR,
        .spec = c.tensor_spec(),
        .relaxations = relaxations,
    });

    // ---- Dataflow buffers ----
    // One DFB per legacy circular buffer, under the same condition. A DFB on a natively sharded operand is
    // borrowed from that operand: it uses the operand's L1 shard as its storage and follows the operand's
    // address on every dispatch.
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = IN_A_DFB,
        .entry_size = a_single_tile_size,
        .num_entries = a_num_tiles_per_shard.value_or(2),
        .data_format_metadata = a_data_format,
        .borrowed_from = a_sharded ? std::optional{INPUT_A_TENSOR} : std::nullopt,
    });

    const bool has_lhs_dfb = not compute_kernel_defines["PROCESS_LHS_ACTIVATIONS(i)"].empty();
    if (has_lhs_dfb) {
        auto a_intermediate_format = is_sfpu_op   ? a_data_format
                                     : op_has_exp ? tt::DataFormat::Float16_b
                                                  : a_data_format;
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = LHS_DFB,
            .entry_size = tt::tile_size(a_intermediate_format),
            .num_entries = num_tiles_per_cycle,
            .data_format_metadata = a_intermediate_format,
        });
    }

    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = IN_B_DFB,
        .entry_size = b_single_tile_size,
        .num_entries = b.has_value() ? b_num_tiles_per_shard.value_or(2) : 1,
        .data_format_metadata = b_data_format,
        .borrowed_from = b_sharded ? std::optional{INPUT_B_TENSOR} : std::nullopt,
    });

    const bool has_rhs_dfb = not compute_kernel_defines["PROCESS_RHS_ACTIVATIONS(i)"].empty();
    if (has_rhs_dfb) {
        auto b_intermediate_format = is_sfpu_op   ? b_data_format
                                     : op_has_exp ? tt::DataFormat::Float16_b
                                                  : b_data_format;
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = RHS_DFB,
            .entry_size = tt::tile_size(b_intermediate_format),
            .num_entries = num_tiles_per_cycle,
            .data_format_metadata = b_intermediate_format,
        });
    }

    const auto sbt = operation_attributes.subtile_broadcast_type;
    const bool has_bcast_a_dfb =
        needs_bcast_staging_cb && (sbt == SubtileBroadcastType::ROW_A || sbt == SubtileBroadcastType::ROW_A_COL_B ||
                                   sbt == SubtileBroadcastType::COL_A || sbt == SubtileBroadcastType::SCALAR_A);
    if (has_bcast_a_dfb) {
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = BCAST_A_DFB,
            .entry_size = a_single_tile_size,
            .num_entries = 2,
            .data_format_metadata = a_data_format,
        });
    }
    const bool has_bcast_b_dfb =
        needs_bcast_staging_cb && (sbt == SubtileBroadcastType::ROW_B || sbt == SubtileBroadcastType::ROW_B_COL_A ||
                                   sbt == SubtileBroadcastType::COL_B || sbt == SubtileBroadcastType::SCALAR_B);
    if (has_bcast_b_dfb) {
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = BCAST_B_DFB,
            .entry_size = b_single_tile_size,
            .num_entries = 2,
            .data_format_metadata = b_data_format,
        });
    }

    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = OUT_DFB,
        .entry_size = c_single_tile_size,
        .num_entries = c_num_tiles_per_shard.value_or(2),
        .data_format_metadata = c_pack_data_format,
        .borrowed_from = c_sharded ? std::optional{OUTPUT_TENSOR} : std::nullopt,
    });

    const bool outputs_row_major = inputs_row_major && operation_attributes.output_layout == Layout::ROW_MAJOR;
    if (inputs_row_major) {
        TT_FATAL(!has_sharding, "Row-major binary_ng path does not support sharded tensors yet");
        TT_FATAL(outputs_row_major, "Row-major binary_ng path requires row-major output layout");
    }

    auto kernel_config = CMAKE_UNIQUE_NAMESPACE::BinaryNgKernelConfig(operation_attributes.subtile_broadcast_type);
    // WRITER KERNEL
    auto writer_kernel = CMAKE_UNIQUE_NAMESPACE::KernelName::WriterScalar;
    auto compute_kernel = CMAKE_UNIQUE_NAMESPACE::KernelName::ComputeScalar;
    if (b.has_value()) {
        writer_kernel = kernel_config.writer_kernel;
        compute_kernel = kernel_config.compute_kernel;
    }

    auto writer_defines = make_dataflow_defines(b_dtype);
    writer_defines["SRC_SHARDED"] = b_sharded ? "1" : "0";
    writer_defines["DST_SHARDED"] = c_sharded ? "1" : "0";

    auto reader_defines = make_dataflow_defines(a_dtype, b_dtype);
    reader_defines["SRC_SHARDED"] = a_sharded ? "1" : "0";
    reader_defines["SRC_SHARDED_B"] = b_sharded ? "1" : "0";
    if (inputs_row_major) {
        kernel_config.reader_kernel = CMAKE_UNIQUE_NAMESPACE::get_reader_rm_kernel_name_and_defines(
            operation_attributes.subtile_broadcast_type, b.has_value(), reader_defines);
        writer_kernel = KernelName::WriterRmNoBcastNg;
        const auto rm_split =
            get_rm_row_split(a.tensor_spec(), b.has_value() ? &b->tensor_spec() : nullptr, c.tensor_spec());
        const char* split_units = rm_split.units_per_row > 1 && rm_split.supported ? "1" : "0";
        reader_defines["RM_SPLIT_UNITS"] = split_units;
        writer_defines["RM_SPLIT_UNITS"] = split_units;
    } else if (b.has_value()) {
        kernel_config.reader_kernel = CMAKE_UNIQUE_NAMESPACE::get_reader_kernel_name_and_defines(
            operation_attributes.subtile_broadcast_type, reader_defines);
        writer_kernel = KernelName::WriterNoBcastNg;
    }

    // Interleaved row broadcast: walk C in column groups and hold one B tile per column in the reader's held_b
    // scratchpad, so each B tile is read once per core. Flat 32x32 tiles hold only row 0 (two face rows); block-float
    // tiles are held whole.
    const bool has_held_b = !inputs_row_major && !has_sharding && b.has_value() && sbt == SubtileBroadcastType::ROW_B;
    if (has_held_b) {
        const auto& b_tile = b->tensor_spec().tile();
        const bool b_flat = b_tile.get_height() == tt::constants::TILE_HEIGHT &&
                            b_tile.get_width() == tt::constants::TILE_WIDTH &&
                            (b_dtype == DataType::BFLOAT16 || b_dtype == DataType::FLOAT32 ||
                             b_dtype == DataType::INT32 || b_dtype == DataType::UINT32);
        const uint32_t row_bytes = 2 * 16 * (b_single_tile_size / tt::constants::TILE_HW);
        const uint32_t slot_bytes = b_flat ? row_bytes : b_single_tile_size;
        if (b_flat) {
            reader_defines["B_ROW_WORDS"] = std::to_string(row_bytes / 2 / sizeof(uint32_t));
        }
        reader_defines["COL_GROUP_B"] = std::to_string(CMAKE_UNIQUE_NAMESPACE::kMaxColGroup);
        writer_defines["COL_GROUP_B"] = std::to_string(CMAKE_UNIQUE_NAMESPACE::kMaxColGroup);
        spec.scratchpads.push_back(ScratchpadSpec{
            .unique_id = HELD_B_SCRATCHPAD,
            .size_per_node = slot_bytes * CMAKE_UNIQUE_NAMESPACE::kMaxColGroup,
        });
    }

    // The runtime-arg tables of the kernel variants picked above. kernel_arg_names re-derives the same choice from the
    // operands, so the cache-hit path, which does not see this function's decisions, names the same slots.
    const auto arg_names = kernel_arg_names(operation_attributes, b, has_sharding, activation_scalars.size());

    // ---- Writer kernel ----
    // The writer drains out into the output through dst. A natively sharded output is packed straight into its
    // shard; the writer still consumes out so that Quasar can pop what the compute kernel pushed (DST_SHARDED).
    // The tile path's scalar writer fills the scalar tile into in_b.
    Group<DFBBinding> writer_dfb_bindings = {DFBBinding{
        .dfb_spec_name = OUT_DFB,
        .accessor_name = OUT_DFB.get(),
        .endpoint_type = DFBEndpointType::CONSUMER,
    }};
    if (writer_kernel == KernelName::WriterScalar) {
        writer_dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = IN_B_DFB,
            .accessor_name = IN_B_DFB.get(),
            .endpoint_type = DFBEndpointType::PRODUCER,
        });
    }
    KernelSpec writer_spec{
        .unique_id = WRITER_KERNEL,
        .source = get_kernel_file_path(writer_kernel, is_sfpu_op, is_where_op),
        .compiler_options = {.defines = KernelSpec::CompilerOptions::Defines(writer_defines)},
        .dfb_bindings = std::move(writer_dfb_bindings),
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT_TENSOR, .accessor_name = "dst"}},
        .compile_time_args = {{"has_sharding", static_cast<uint32_t>(has_sharding)}},
        .runtime_arg_schema = runtime_arg_schema(arg_names.writer, arg_names.sharded),
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    // ---- Compute kernel ----
    // (fp32_dest_acc_en is computed above, next to the batch-size selection it also bounds.)

    // Unpack modes. The legacy factory set UnpackToDestFp32 on every SFPU kernel's operand CBs (POWER: only its
    // fp32 operands') and left every other CB at the default. On Wormhole and Blackhole that mode changes only how a
    // Float32 CB is unpacked, and a Float32 operand always enables the 32-bit Dest. So with a 32-bit Dest every
    // DFB the compute kernel reads gets the legacy choice explicitly (Metal 2.0 requires one for an FP32 DFB), and
    // with a 16-bit Dest none gets an entry: there the legacy mode changed nothing, and Metal 2.0 rejects
    // UnpackToDest into a 16-bit Dest on Gen1.
    ComputeHardwareConfig::ComputeUnpackModes unpack_modes;
    if (fp32_dest_acc_en) {
        const bool a_to_dest = is_sfpu_op && (op_type != BinaryOpType::POWER || a_dtype == DataType::FLOAT32);
        const bool b_to_dest = is_sfpu_op && (op_type != BinaryOpType::POWER || b_dtype == DataType::FLOAT32);
        const auto set_mode = [&](const DFBSpecName& name, bool exists, bool to_dest) {
            if (exists) {
                unpack_modes.emplace(name, to_dest ? UnpackMode::UnpackToDest : UnpackMode::UnpackToSrc);
            }
        };
        set_mode(IN_A_DFB, true, a_to_dest);
        set_mode(IN_B_DFB, true, b_to_dest);
        set_mode(LHS_DFB, has_lhs_dfb, a_to_dest);
        set_mode(RHS_DFB, has_rhs_dfb, b_to_dest);
        set_mode(BCAST_A_DFB, has_bcast_a_dfb, a_to_dest);
        set_mode(BCAST_B_DFB, has_bcast_b_dfb, b_to_dest);
    }

    compute_kernel_defines["BCAST_INPUT"] = kernel_config.bcast_input_str();

    if (use_llk_bcast) {
        CMAKE_UNIQUE_NAMESPACE::overwrite_compute_kernel_name_and_defines(
            compute_kernel, operation_attributes.subtile_broadcast_type, compute_kernel_defines, is_where_op);
        // These SFPU ops mishandle exact -0.0 / subnormal inputs; feed them +0.0 instead.
        const bool flush_zeros =
            op_type == BinaryOpType::ATAN2 || op_type == BinaryOpType::POWER || op_type == BinaryOpType::XLOGY;
        compute_kernel_defines["BCAST_FLUSH_ZEROS"] = flush_zeros ? "1" : "0";
        reader_defines["BCAST_LLK"] = "1";
    } else {
        reader_defines["BCAST_LLK"] = "0";
    }

    const bool fill_with_value_int = b_dtype == DataType::INT32 || b_dtype == DataType::UINT32;
    if (op_type == BinaryOpType::WHERE_TTS || op_type == BinaryOpType::WHERE_TST) {
        // Add common fill defines
        compute_kernel_defines["FILL_LLK"] = "fill_tile";
        if (b_dtype == DataType::INT32) {
            compute_kernel_defines["FILL_LLK"] = "fill_tile_int<DataFormat::Int32>";
        } else if (b_dtype == DataType::UINT32) {
            compute_kernel_defines["FILL_LLK"] = "fill_tile_int<DataFormat::UInt32>";
        } else {
            compute_kernel_defines["FILL_WITH_VALUE_FLOAT"] = "1";
        }
        if (fill_with_value_int && compute_kernel != CMAKE_UNIQUE_NAMESPACE::KernelName::ComputeNoBcast) {
            compute_kernel_defines["FILL_WITH_VALUE_INT"] = "1";
        }
        // where_tile<DataFormat::X> selector for the eltwise_chain `Where` element; the same format as the
        // BINARY_SFPU_OP define from as_defines.
        compute_kernel_defines["WHERE_DATA_FORMAT"] = where_data_format(a_dtype, fp32_dest_acc_en);
    }
    compute_kernel_defines["WHERE_TTS"] = (op_type == BinaryOpType::WHERE_TTS) ? "1" : "0";
    compute_kernel_defines["WHERE_TST"] = (op_type == BinaryOpType::WHERE_TST) ? "1" : "0";
    compute_kernel_defines["SCALAR_IS_LHS"] = operation_attributes.scalar_is_lhs ? "1" : "0";

    // Scalar RHS (a python-number b) on the FPU kernel: ADD and SUB run through the LLK SCALAR broadcast
    // (bcast_init / any_tiles_bcast<op, BroadcastType::SCALAR>), which unpacks only datum 0 of the scalar tile
    // instead of the whole tile for every output tile. Measured on one p150b (tt-metal 634b62a + this change):
    // add bf16 -8.6% / -8.7% energy per op (two replicates), add bfp8_b -11.9%, time per op -0.16% / -0.61%,
    // bit-identical over 768 cases (shapes, bf16/bfp8_b, DRAM/L1, scalars incl. +-0, inf, nan, denormal).
    // MUL measured +0.74% energy per op, so it stays on the element-wise path. Restricted to the measured
    // configuration: Blackhole, tile layout, 16-bit Dst (the SCALAR broadcast under an fp32 Dst is not trusted, see the
    // use_llk_bcast fallback above), bf16 / bfp8_b operands, no activations, scalar on the right.
    const bool scalar_rhs_llk_bcast = [&] {
        if (arch != tt::ARCH::BLACKHOLE || b.has_value() || is_sfpu_op || is_where_op ||
            operation_attributes.scalar_is_lhs || inputs_row_major || fp32_dest_acc_en || has_compute_activations) {
            return false;
        }
        const auto* fpu_op = std::get_if<OpConfig::FpuBinaryOp>(&op_config.binary_op);
        if (fpu_op == nullptr || (*fpu_op != OpConfig::FpuBinaryOp::ADD && *fpu_op != OpConfig::FpuBinaryOp::SUB)) {
            return false;
        }
        const auto is_measured_dtype = [](DataType dt) {
            return dt == DataType::BFLOAT16 || dt == DataType::BFLOAT8_B;
        };
        return is_measured_dtype(a_dtype) && b_dtype == DataType::BFLOAT16 && is_measured_dtype(c_dtype);
    }();
    compute_kernel_defines["SCALAR_RHS_LLK_BCAST"] = scalar_rhs_llk_bcast ? "1" : "0";

    // The compute kernel consumes in_a / in_b and produces out. It binds the activation (lhs, rhs) and LLK-broadcast
    // staging (bcast_a, bcast_b) DFBs as both producer and consumer, since it fills and reads each of them.
    Group<DFBBinding> compute_dfb_bindings = {
        DFBBinding{
            .dfb_spec_name = IN_A_DFB, .accessor_name = IN_A_DFB.get(), .endpoint_type = DFBEndpointType::CONSUMER},
        DFBBinding{
            .dfb_spec_name = IN_B_DFB, .accessor_name = IN_B_DFB.get(), .endpoint_type = DFBEndpointType::CONSUMER},
        DFBBinding{
            .dfb_spec_name = OUT_DFB, .accessor_name = OUT_DFB.get(), .endpoint_type = DFBEndpointType::PRODUCER},
    };
    const auto bind_both_ends = [&](const DFBSpecName& name) {
        for (const auto endpoint : {DFBEndpointType::PRODUCER, DFBEndpointType::CONSUMER}) {
            compute_dfb_bindings.push_back(
                DFBBinding{.dfb_spec_name = name, .accessor_name = name.get(), .endpoint_type = endpoint});
        }
    };
    if (has_lhs_dfb) {
        bind_both_ends(LHS_DFB);
    }
    if (has_rhs_dfb) {
        bind_both_ends(RHS_DFB);
    }
    if (has_bcast_a_dfb) {
        bind_both_ends(BCAST_A_DFB);
    }
    if (has_bcast_b_dfb) {
        bind_both_ends(BCAST_B_DFB);
    }

    KernelSpec compute_spec{
        .unique_id = COMPUTE_KERNEL,
        .source = get_kernel_file_path(compute_kernel, is_sfpu_op, is_where_op),
        // A compute kernel built from a ComputeConfigDescriptor defaulted to O3; a KernelSpec defaults to O2.
        .compiler_options =
            {
                .defines = KernelSpec::CompilerOptions::Defines(compute_kernel_defines),
                .opt_level = KernelBuildOptLevel::O3,
            },
        .dfb_bindings = std::move(compute_dfb_bindings),
        .compile_time_args =
            {
                {"num_tiles_per_cycle", num_tiles_per_cycle},
                {"fill_with_value_int", static_cast<uint32_t>(fill_with_value_int)},
            },
        .runtime_arg_schema = runtime_arg_schema(arg_names.compute, arg_names.sharded),
        // The legacy config set only fp32_dest_acc_en and unpack_to_dest_mode. Every other field's default equals
        // the legacy default (HiFi4, precise SFPU, double-buffered Dest, approximate BFP8 packing).
        .hw_config =
            ComputeHardwareConfig{
                .enable_32_bit_dest = fp32_dest_acc_en,
                .unpack_modes = std::move(unpack_modes),
            },
    };

    // ---- Reader kernel ----
    // The reader produces in_a, reading a through src_a, and in_b when b is a tensor (through src_b) or when the
    // row-major scalar-op reader fills the scalar tile. A reader reads a natively sharded operand without its
    // accessor (SRC_SHARDED / SRC_SHARDED_B), but every tensor is bound anyway, as every accessor's args used to
    // be passed.
    Group<DFBBinding> reader_dfb_bindings = {
        DFBBinding{
            .dfb_spec_name = IN_A_DFB, .accessor_name = IN_A_DFB.get(), .endpoint_type = DFBEndpointType::PRODUCER},
    };
    if (b.has_value() || kernel_config.reader_kernel == KernelName::ReaderRmScalarOpNg) {
        reader_dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = IN_B_DFB, .accessor_name = IN_B_DFB.get(), .endpoint_type = DFBEndpointType::PRODUCER});
    }
    Group<TensorBinding> reader_tensor_bindings = {
        TensorBinding{.tensor_parameter_name = INPUT_A_TENSOR, .accessor_name = "src_a"},
    };
    if (b.has_value()) {
        reader_tensor_bindings.push_back(
            TensorBinding{.tensor_parameter_name = INPUT_B_TENSOR, .accessor_name = "src_b"});
    }
    Group<ScratchpadBinding> reader_scratchpad_bindings;
    if (has_held_b) {
        reader_scratchpad_bindings.push_back(
            ScratchpadBinding{.scratchpad_spec_name = HELD_B_SCRATCHPAD, .accessor_name = HELD_B_SCRATCHPAD.get()});
    }

    KernelSpec reader_spec{
        .unique_id = READER_KERNEL,
        .source = get_kernel_file_path(kernel_config.reader_kernel, is_sfpu_op, is_where_op),
        .compiler_options = {.defines = KernelSpec::CompilerOptions::Defines(reader_defines)},
        .dfb_bindings = std::move(reader_dfb_bindings),
        .scratchpad_bindings = std::move(reader_scratchpad_bindings),
        .tensor_bindings = std::move(reader_tensor_bindings),
        .compile_time_args = {{"has_sharding", static_cast<uint32_t>(has_sharding)}},
        .runtime_arg_schema = runtime_arg_schema(arg_names.reader, arg_names.sharded),
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    spec.kernels.push_back(std::move(reader_spec));
    spec.kernels.push_back(std::move(writer_spec));
    spec.kernels.push_back(std::move(compute_spec));

    spec.work_units.push_back(WorkUnitSpec{
        .name = "binary_ng",
        .kernels = {READER_KERNEL, WRITER_KERNEL, COMPUTE_KERNEL},
        .target_nodes = all_device_cores,
    });

    // ---- Per-core runtime args and tensor arguments ----
    // Built by the same builder override_runtime_arguments() (cache hit) uses, so the two paths stay identical.
    auto run_args =
        build_program_run_args(operation_attributes, a, b, c, get_shard_specs(a, b, c), activation_scalars, arg_names);

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

ProgramRunArgs BinaryNgDeviceOperation::ProgramFactory::override_runtime_arguments(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& c,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // Re-apply ALL per-dispatch state to the cached program on a program-cache hit. compute_program_hash leaves out
    // the interleaved operands' shapes, so one cached program is reused across differently-shaped and
    // differently-allocated (in-place, out=x, included) calls. Every shape- and work-split-dependent per-core arg is
    // re-derived for the current tensors by the same builder create_program_artifacts() uses.
    //
    // On this factory concept the framework applies exactly the ProgramRunArgs returned here: every per-core runtime
    // arg on every core of the worker grid (a core can switch between work and noop across hits, so noop cores get
    // zeros), every common runtime arg, and a TensorArgument for every TensorParameter. The tensor arguments carry the
    // accessors' addresses and shapes, and a DFB borrowed from a tensor follows its own TensorParameter's argument to
    // the tensor's current shard, so an output that aliases an input still lands in the output's DFB.
    const auto& a = tensor_args.input_tensor_a;
    const auto& b = tensor_args.input_tensor_b;
    const auto shard_specs = get_shard_specs(a, b, c);
    const auto activation_scalars = get_activation_scalar_values(operation_attributes, a, b, c);
    return build_program_run_args(
        operation_attributes,
        a,
        b,
        c,
        shard_specs,
        activation_scalars,
        kernel_arg_names(operation_attributes, b, shard_specs.has_value(), activation_scalars.size()));
}

}  // namespace ttnn::operations::binary_ng
