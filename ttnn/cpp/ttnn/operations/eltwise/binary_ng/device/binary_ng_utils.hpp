// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <functional>

#include "binary_ng_device_operation.hpp"
#include "ttnn/operations/eltwise/binary_ng/types.hpp"
#include "ttnn/tensor/types.hpp"

#include <array>
#include <initializer_list>
#include <optional>
#include <string>
#include <cstdint>

namespace ttnn::operations::unary::utils {
struct RuntimeScalars;
}  // namespace ttnn::operations::unary::utils

namespace ttnn::operations::binary_ng {

enum class KernelName {
    ReaderNoBcast,
    WriterScalar,
    ComputeNoBcast,
    ComputeBcast,
    ComputeScalar,
    ReaderNoBcastNg,
    WriterNoBcastNg,
    ReaderRowBcastNg,
    ReaderColBcastNg,
    ReaderRowBColABcastNg,
    ReaderScalarBcastNg,
    ReaderRmNoBcastNg,
    ReaderRmRowBcastNg,
    ReaderRmColBcastNg,
    ReaderRmRowBColABcastNg,
    ReaderRmScalarBcastNg,
    ReaderRmScalarOpNg,
    WriterRmNoBcastNg,
    ComputeRowBcastNg,
    ComputeColBcastNg,
    ComputeScalarBcastNg,
    ComputeRowColBcastNg,
};

struct BinaryNgKernelConfig {
    BinaryNgKernelConfig(SubtileBroadcastType subtile_broadcast_type);

    std::string bcast_input_str() const;

    KernelName reader_kernel;
    KernelName compute_kernel;
    KernelName writer_kernel;
    std::optional<std::uint32_t> bcast_input;
};

std::string get_kernel_file_path(KernelName kernel_name, bool is_sfpu, bool is_where_op);

struct OpConfig {
    enum class FpuBinaryOp { ADD, SUB, MUL };
    enum class SfpuBinaryOp {
        ADD,
        SUB,
        MUL,
        DIV,
        DIV_FLOOR,
        DIV_TRUNC,
        REMAINDER,
        FMOD,
        POWER,
        RSUB,
        GCD,
        LCM,
        LOGADDEXP,
        LOGADDEXP2,
        LDEXP,
        LEFT_SHIFT,
        RIGHT_SHIFT,
        LOGICAL_RIGHT_SHIFT,
        BITWISE_AND,
        BITWISE_OR,
        BITWISE_XOR,
        QUANT,
        REQUANT,
        DEQUANT,
        MAXIMUM,
        MINIMUM,
        XLOGY,
        ATAN2,
        NEXTAFTER,
        LT,
        GT,
        GE,
        LE,
        HYPOT,
        WHERE,
        EQ,
        NE,
        ISCLOSE,
        SITU_GLU,
        GEGLU_TANH,
        SILU_GLU,
    };

    template <class EnumT>
    OpConfig(
        BinaryOpType binary_op_type,
        std::in_place_type_t<EnumT>,
        std::optional<DataType> dtype = std::nullopt,
        const std::optional<binary::BinaryOpParams>& op_params = std::nullopt);

    std::map<std::string, std::string> as_defines(DataType dtype, bool fp32_dest_acc_en) const;

    std::optional<unary::UnaryOpType> process_lhs;
    std::optional<unary::UnaryOpType> process_rhs;
    // Carries a parameter: a bare UnaryOpType reaches get_op_init_and_func_default, which emits the
    // paramless form and so inherits the compute API's default template argument.
    std::optional<unary::EltwiseUnaryWithParam> postprocess;
    std::variant<FpuBinaryOp, SfpuBinaryOp> binary_op;
    bool is_sfpu_op() const;
};

void add_activation_defines(
    std::map<std::string, std::string>& defines,
    ttsl::Span<const unary::EltwiseUnaryWithParam> activations,
    std::string_view operand,
    std::optional<DataType> dtype = std::nullopt,
    unary::utils::RuntimeScalars* runtime_scalars = nullptr);

std::uint32_t pack_scalar_runtime_arg(unary::ScalarVariant scalar, DataType dtype, bool is_quant_op);

// The DataFormat where_tile is instantiated with for inputs of dtype: DEST's format, so Float32 under fp32 DEST.
const char* where_data_format(DataType dtype, bool fp32_dest_acc_en);

std::map<std::string, std::string> make_dataflow_defines(
    DataType dtype, std::optional<DataType> b_dtype = std::nullopt);

struct AllShardSpecs {
    tt::tt_metal::ShardSpec a_shard_spec;
    tt::tt_metal::ShardSpec b_shard_spec;
    tt::tt_metal::ShardSpec c_shard_spec;
};

tt::tt_metal::ShardSpec adjust_to_shape(
    const tt::tt_metal::ShardSpec& shard_spec, const ttnn::Shape& from_shape, const ttnn::Shape& to_shape);

struct AllShardVolumes {
    std::optional<std::uint32_t> a_shard_volume;
    std::optional<std::uint32_t> b_shard_volume;
    std::optional<std::uint32_t> c_shard_volume;
};

std::optional<AllShardVolumes> get_shard_volumes(
    const tt::tt_metal::TensorSpec& a,
    const std::optional<tt::tt_metal::TensorSpec>& b,
    const tt::tt_metal::TensorSpec& c);

const std::optional<tt::tt_metal::ShardSpec>& get_shard_spec(const tt::tt_metal::TensorSpec& tensor_spec);

bool is_uneven(const tt::tt_metal::TensorSpec& t);

// True when both configs are 2D-sharded and place the same tensor region on every core: equal ShardSpec
// (grid, shard shape, orientation) and equal memory layout. Required before a sharded input may be
// aliased in place against the output.
bool sharded_layout_matches(const MemoryConfig& input, const MemoryConfig& output);

// b == nullptr is a scalar operand. The optional overload forwards a spec the caller already owns.
bool is_native_L1_sharding(const tt::tt_metal::TensorSpec& a, const tt::tt_metal::TensorSpec* b, const MemoryConfig& c);

inline bool is_native_L1_sharding(
    const tt::tt_metal::TensorSpec& a, const std::optional<tt::tt_metal::TensorSpec>& b, const MemoryConfig& c) {
    return is_native_L1_sharding(a, b.has_value() ? &*b : nullptr, c);
}

struct RmRowSplit {
    uint32_t units_per_row = 1;
    uint32_t unit_width = 0;
    std::array<uint32_t, 3> units_per_page = {1, 1, 1};
    bool supported = true;
};

RmRowSplit get_rm_row_split(
    const tt::tt_metal::TensorSpec& a, const tt::tt_metal::TensorSpec* b, const tt::tt_metal::TensorSpec& c);

// Null entries are skipped, so a missing operand or a missing preallocated output does not count.
inline bool any_memory_config_sharded(std::initializer_list<const MemoryConfig*> configs) {
    for (const MemoryConfig* config : configs) {
        if (config != nullptr && config->is_sharded()) {
            return true;
        }
    }
    return false;
}

ttnn::Shape compute_broadcasted_output(const ttnn::Shape& shape_a, const ttnn::Shape& shape_b);

// Which tile grid a reader walks an operand by: the operand's own in H and W, as the binary readers without a subtile
// broadcast do, or the output's, as the other binary readers and all the ternary ones do.
enum class OperandGrid { Own, Output };

// Whether an op whose output has the logical shape `output_shape` has to rebuild `operand` on the default tile grid
// because its whole padding tiles would be read as data.
bool operand_needs_rebuild(const Tensor& operand, const ttnn::Shape& output_shape, OperandGrid grid);

// Whether an op has to compute into a temporary output on the default tile grid: `output` has whole padding tiles, and
// not every operand has its logical and padded shape. The readers go over the output's tiles, so with different grids
// they would shift an operand's tiles or read past its end. Operands that do share the output's grid need no rebuild.
bool output_needs_temporary(const std::optional<Tensor>& output, std::initializer_list<const Tensor*> operands);

// Runs `launch` with a temporary output on the default tile grid and copies the result into `output`.
Tensor write_padded_output(
    const Tensor& output,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::function<Tensor(const Tensor&)>& launch);

MemoryConfig compute_mem_config_actual(const ttnn::Tensor& input_tensor_a, const ttnn::Shape& shape_b);
}  // namespace ttnn::operations::binary_ng
