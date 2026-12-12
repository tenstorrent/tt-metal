// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "binary_ng_utils.hpp"
#include <tt-metalium/utils/work_split.hpp>
#include "ttnn/operations/cb_utils.hpp"
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include "ttnn/operations/eltwise/binary/common/binary_op_utils.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_op_utils.hpp"
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/experimental/program_descriptor_patching.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/legacy/circular_buffer.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/data_formats/bfloat16.hpp>

#include <algorithm>
#include <array>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <numeric>
#include <variant>
#include <vector>
using namespace tt::tt_metal;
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

bool is_int8_sub(BinaryOpType op, DataType a_dtype) {
    return op == BinaryOpType::SUB && (a_dtype == DataType::UINT8 || a_dtype == DataType::INT8);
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

// LLK 2.0 (regen run wan22_t2v_qb2-20261211-2106): seven 1.0 compute sources (five under kernels/, two under
// kernels_ng/) have 2.0 twins under tt_metal/tt-llk/llk2/kernels/binary_ng/ (same file names), driven by the same CBs
// (c_0 a, c_1 b or the scalar tile, c_2 out, c_5 / c_6 the row-broadcast staging), compile-time and runtime args. With
// the switch stored in operation_attributes.llk2 on, the factory swaps only the compute source for the forms the twins
// were tested with: Blackhole, half-sync Dest, one tile per cycle, no activations, no ReLU / isclose / quant /
// scalar-first; FPU add / sub / mul with every CB Float16_b and a 16-bit Dest; SFPU add / sub (NearestEven) / mul with
// every CB Float32 and a 32-bit Dest (UnpackToDestFp32 on the inputs) or every CB Float16_b and a 16-bit Dest; the LLK
// column broadcast only the latter, without BCAST_FLUSH_ZEROS; eltwise_binary_sfpu.cpp only the former. It adds the
// Dest mode, fidelity and op as defines and the CB formats as named compile-time args. Anything else keeps the 1.0
// kernel, which the detection hook reports as LLK2_SWITCH_MISS.
enum class Llk2BcastDefines {
    None,       // BCAST_INPUT ""
    Input,      // BCAST_INPUT "0" or "1" (eltwise_binary_sfpu.cpp)
    LlkSource,  // kernels_ng LLK broadcast: SRC_BCAST / SRC_BCAST_B one-hot, BCAST_FLUSH_ZEROS "0", any BCAST_INPUT
};

struct Llk2BinaryNgTwin {
    std::string_view dir;   // kernels/compute/ or kernels_ng/compute/ under binary_ng/device
    std::string_view name;  // file name of the 1.0 source and of its twin
    bool sfpu;
    Llk2BcastDefines bcast;
};

constexpr std::array<Llk2BinaryNgTwin, 7> kLlk2BinaryNgTwins{{
    {"kernels/compute/", "eltwise_binary_no_bcast.cpp", false, Llk2BcastDefines::None},
    {"kernels/compute/", "eltwise_binary_scalar.cpp", false, Llk2BcastDefines::None},
    {"kernels/compute/", "eltwise_binary_sfpu_no_bcast.cpp", true, Llk2BcastDefines::None},
    {"kernels/compute/", "eltwise_binary_sfpu_scalar.cpp", true, Llk2BcastDefines::None},
    {"kernels/compute/", "eltwise_binary_sfpu.cpp", true, Llk2BcastDefines::Input},
    {"kernels_ng/compute/", "eltwise_binary_row_bcast.cpp", false, Llk2BcastDefines::LlkSource},
    {"kernels_ng/compute/", "eltwise_binary_sfpu_col_bcast.cpp", true, Llk2BcastDefines::LlkSource},
}};

// The op of a supported define set: 0 add, 1 sub, 2 mul (the twins' LLK2_BINARY_OP); -1 when not supported.
int llk2_binary_ng_op(const std::map<std::string, std::string>& defines, bool sfpu) {
    static const std::array<std::pair<std::string_view, std::string_view>, 3> fpu_ops{{
        {"add_tiles", "EltwiseBinaryType::ELWADD"},
        {"sub_tiles", "EltwiseBinaryType::ELWSUB"},
        {"mul_tiles", "EltwiseBinaryType::ELWMUL"},
    }};
    static const std::array<std::pair<std::string_view, std::string_view>, 3> sfpu_ops{{
        {"add_binary_tile_init();", "add_binary_tile<ckernel::DstRoundingMode::NearestEven>"},
        {"sub_binary_tile_init();", "sub_binary_tile<ckernel::DstRoundingMode::NearestEven>"},
        {"mul_binary_tile_init();", "mul_binary_tile"},
    }};
    const char* first_key = sfpu ? "BINARY_SFPU_INIT" : "BINARY_OP";
    const char* second_key = sfpu ? "BINARY_SFPU_OP" : "BINARY_OP_TYPE";
    const auto first = defines.find(first_key);
    const auto second = defines.find(second_key);
    if (first == defines.end() || second == defines.end()) {
        return -1;
    }
    const auto& ops = sfpu ? sfpu_ops : fpu_ops;
    for (size_t i = 0; i < ops.size(); ++i) {
        if (first->second == ops[i].first && second->second == ops[i].second) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

std::optional<tt::DataFormat> llk2_cb_format(const ProgramDescriptor& desc, tt::CBIndex index) {
    for (const auto& cb : desc.cbs) {
        for (const auto& f : cb.format_descriptors) {
            if (f.buffer_index == static_cast<uint8_t>(index)) {
                return f.data_format;
            }
        }
    }
    return std::nullopt;
}

void select_llk2_compute(
    KernelDescriptor& compute,
    const ProgramDescriptor& desc,
    const BinaryNgDeviceOperation::operation_attributes_t& operation_attributes,
    tt::ARCH arch) {
    namespace llk2 = tt::tt_metal::experimental::llk2;
    if (!operation_attributes.llk2.on || arch != tt::ARCH::BLACKHOLE) {
        return;
    }
    constexpr std::string_view root = "ttnn/cpp/ttnn/operations/eltwise/binary_ng/device/";
    const std::string_view source = compute.kernel_source;
    if (!source.starts_with(root)) {
        return;
    }
    const auto twin = std::find_if(kLlk2BinaryNgTwins.begin(), kLlk2BinaryNgTwins.end(), [&](const auto& t) {
        const std::string_view rest = source.substr(root.size());
        return rest.size() == t.dir.size() + t.name.size() && rest.starts_with(t.dir) && rest.ends_with(t.name);
    });
    if (twin == kLlk2BinaryNgTwins.end()) {
        return;
    }
    const auto* config = std::get_if<ComputeConfigDescriptor>(&compute.config);
    if (config == nullptr || config->dst_full_sync_en || compute.compile_time_args.size() != 2 ||
        compute.compile_time_args[0] != 1 || !compute.named_compile_time_args.empty()) {
        return;
    }

    const std::map<std::string, std::string> defines(compute.defines.begin(), compute.defines.end());
    const int op = llk2_binary_ng_op(defines, twin->sfpu);
    const bool llk_source = twin->bcast == Llk2BcastDefines::LlkSource;
    if (op < 0 || defines.size() != (llk_source ? 12u : 9u)) {
        return;
    }
    const std::array<std::pair<std::string_view, std::string_view>, 6> plain{{
        {"PROCESS_LHS_ACTIVATIONS(i)", ""},
        {"PROCESS_POST_ACTIVATIONS(i)", ""},
        {"PROCESS_RHS_ACTIVATIONS(i)", ""},
        {"SCALAR_IS_LHS", "0"},
        {"WHERE_TST", "0"},
        {"WHERE_TTS", "0"},
    }};
    for (const auto& [key, value] : plain) {
        const auto it = defines.find(std::string(key));
        if (it == defines.end() || it->second != value) {
            return;
        }
    }
    const auto bcast_input = defines.find("BCAST_INPUT");
    if (bcast_input == defines.end() ||
        (twin->bcast == Llk2BcastDefines::Input && bcast_input->second != "0" && bcast_input->second != "1") ||
        (twin->bcast == Llk2BcastDefines::None && !bcast_input->second.empty())) {
        return;
    }
    if (llk_source) {
        const auto flush = defines.find("BCAST_FLUSH_ZEROS");
        const auto src_a = defines.find("SRC_BCAST");
        const auto src_b = defines.find("SRC_BCAST_B");
        if (flush == defines.end() || src_a == defines.end() || src_b == defines.end() || flush->second != "0" ||
            !((src_a->second == "1" && src_b->second == "0") || (src_a->second == "0" && src_b->second == "1"))) {
            return;
        }
    }

    const auto a_format = llk2_cb_format(desc, tt::CBIndex::c_0);
    const auto b_format = llk2_cb_format(desc, tt::CBIndex::c_1);
    const auto c_format = llk2_cb_format(desc, tt::CBIndex::c_2);
    if (!a_format || !b_format || !c_format || *a_format != *b_format || *a_format != *c_format) {
        return;
    }
    const bool fp32_dest = config->fp32_dest_acc_en;
    if (twin->sfpu) {
        const bool fp32 = *a_format == tt::DataFormat::Float32 && fp32_dest;
        const bool bf16 = *a_format == tt::DataFormat::Float16_b && !fp32_dest;
        // The LLK column broadcast twin is tested with bf16 only. eltwise_binary_sfpu.cpp is tested with Float32
        // only: on Blackhole a bf16 (16-bit Dest) scalar or column broadcast takes the kernels_ng LLK path, so its
        // bf16 form is not reached by add / sub / mul and stays 1.0.
        if ((!fp32 && !bf16) || (llk_source && !bf16) || (twin->bcast == Llk2BcastDefines::Input && !fp32)) {
            return;
        }
        // Float32 goes straight to Dest in the twins (2.0 copy's default), as 1.0's UnpackToDestFp32.
        const auto& modes = config->unpack_to_dest_mode;
        if (fp32 && (modes.size() <= tt::CBIndex::c_1 ||
                     modes[tt::CBIndex::c_0] != tt::tt_metal::UnpackToDestMode::UnpackToDestFp32 ||
                     modes[tt::CBIndex::c_1] != tt::tt_metal::UnpackToDestMode::UnpackToDestFp32)) {
            return;
        }
    } else if (*a_format != tt::DataFormat::Float16_b || fp32_dest) {
        return;
    }

    const std::string id = llk2::kernel_id(ttsl::get_type_name<BinaryNgDeviceOperation>(), compute);
    if (!operation_attributes.llk2.use_llk2(id)) {
        return;
    }
    const auto fidelity = config->math_fidelity;
    compute.kernel_source = fmt::format("tt_metal/tt-llk/llk2/kernels/binary_ng/{}", twin->name);
    compute.defines.emplace_back("LLK2_DEST_FP32", fp32_dest ? "1" : "0");
    compute.defines.emplace_back(
        "LLK2_MATH_FIDELITY", std::to_string(fidelity == MathFidelity::LoFi ? 0u : static_cast<uint32_t>(fidelity)));
    compute.defines.emplace_back("LLK2_BINARY_OP", std::to_string(op));
    compute.named_compile_time_args.emplace_back("a_format", static_cast<uint32_t>(*a_format));
    compute.named_compile_time_args.emplace_back("b_format", static_cast<uint32_t>(*b_format));
    compute.named_compile_time_args.emplace_back("c_format", static_cast<uint32_t>(*c_format));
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

// One core's runtime-arg list for one kernel: Buffer* entries are buffer base addresses (bindings),
// uint32_t entries are plain values.
using RuntimeArgList = std::vector<std::variant<uint32_t, Buffer*>>;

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
    if (operation_attributes.is_quant_op) {
        return DataType::FLOAT32;
    }
    if (CMAKE_UNIQUE_NAMESPACE::is_int8_sub(operation_attributes.binary_op_type, a.dtype())) {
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

unary::utils::RuntimeScalars make_activation_runtime_scalars(BinaryOpType op_type) {
    return {
        .arg_format = "get_arg_val<uint32_t>({})",
        .first_index = static_cast<uint32_t>(base_compute_args_len(op_type))};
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
    const bool int8_sub = CMAKE_UNIQUE_NAMESPACE::is_int8_sub(op_type, a_dtype);
    const bool is_integer_division =
        (op_type == BinaryOpType::DIV && a_dtype == DataType::INT32 && b_dtype == DataType::INT32);
    // The post activations read DST as the binary LLK leaves it: int8 sub works in an int32 lane, and int32
    // division writes fp32.
    std::optional<DataType> post_dtype = operation_attributes.input_dtype;
    if (int8_sub) {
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

    // Subtract runs in an int32 lane and a negative result is not packed as its low byte. The UInt8
    // packer returns 255 for every lane below -1. Since Torch wraps modulo 256 instead, we mask
    // the lane to its low byte before the pack.
    // A caller's post activations must see the wrapped result and not the raw difference.
    //   uint8: (d & 0xFF)
    //   int8:  ((d + 128) & 0xFF) - 128, which also sign-extends the byte for relu, abs and other such ops.
    if (int8_sub) {
        if (!post_activations.empty()) {
            ttsl::SmallVector<unary::EltwiseUnaryWithParam> wrap_first;
            if (a_dtype == DataType::INT8) {
                wrap_first.emplace_back(unary::UnaryOpType::ADD_UNARY_SFPU, std::int32_t{128});
                wrap_first.emplace_back(unary::UnaryOpType::BITWISE_AND, std::uint32_t{0xFF});
                wrap_first.emplace_back(unary::UnaryOpType::ADD_UNARY_SFPU, std::int32_t{-128});
            } else {
                wrap_first.emplace_back(unary::UnaryOpType::BITWISE_AND, std::uint32_t{0xFF});
            }
            post_activations.insert(post_activations.begin(), wrap_first.begin(), wrap_first.end());
        }
        post_activations.emplace_back(unary::UnaryOpType::BITWISE_AND, std::uint32_t{0xFF});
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
    // Runs on every dispatch. Of the activations get_compute_activations adds, only the int8 sub wrap takes runtime
    // scalars; create_descriptor checks this against the defines it generates.
    if (!CMAKE_UNIQUE_NAMESPACE::is_int8_sub(op_type, a_dtype) &&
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
    auto runtime_scalars = make_activation_runtime_scalars(op_type);
    std::map<std::string, std::string> defines;
    add_activation_defines(defines, activations.lhs, "LHS", a_dtype, &runtime_scalars);
    add_activation_defines(defines, activations.rhs, "RHS", b_dtype, &runtime_scalars);
    add_activation_defines(defines, activations.post, "POST", activations.post_dtype, &runtime_scalars);
    return std::move(runtime_scalars.values);
}

// SINGLE SOURCE OF TRUTH for binary_ng per-core runtime args.  Run by BOTH create_descriptor()
// (cache miss) and BinaryNgDeviceOperation::override_runtime_arguments() (cache hit).
//
// binary_ng's compute_program_hash intentionally EXCLUDES the tensor volume, so one cached program
// is shared across differently-shaped calls.  On a cache hit the descriptor is NOT rebuilt, so every
// shape/work-split-dependent per-core arg (c_start_id, per-core tile counts, strides, D/N/C/Ht/Wt,
// compute_tiles, freq/counter, packed scalar, ...) would otherwise stay frozen at the first-miss
// shape and corrupt results.  override_runtime_arguments() re-runs THIS builder for the current
// tensors and re-applies each arg every dispatch.  Because the work-core set itself changes with
// volume (a core can flip between work and noop across hits), the builder emits args for ALL
// num_cores_total cores -- noop cores get zero-filled lists sized to match the work-core layout -- and
// override_runtime_arguments re-applies every slot (buffer slots via their current address), so nothing
// is left frozen regardless of how the partition shifts.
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

// Calls fn(core, reader_args, writer_args, compute_args, has_work) once per core, in the order create_descriptor()
// populates them.  The three lists are scratch buffers reused across cores (no per-core allocation on
// the cache-hit path), so they are only valid for the duration of each call.
template <typename Fn>
void for_each_core_runtime_args(
    const BinaryNgDeviceOperation::operation_attributes_t& operation_attributes,
    const Tensor& a,
    const std::optional<Tensor>& b,
    const Tensor& c,
    const Fn& fn,
    bool fill_noop_args = true) {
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

    // get_shard_specs() is nullopt unless some operand is sharded. Testing that first avoids copying
    // b's TensorSpec into an optional when every operand is interleaved.
    const bool any_sharded = any_memory_config_sharded(
        {&a.memory_config(), b.has_value() ? &b->memory_config() : nullptr, &c.memory_config()});
    const auto shard_specs = any_sharded
                                 ? CMAKE_UNIQUE_NAMESPACE::get_shard_specs(
                                       a.tensor_spec(),
                                       b.has_value() ? b->tensor_spec() : std::optional<tt::tt_metal::TensorSpec>{},
                                       c.tensor_spec())
                                 : std::nullopt;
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

    if (row_major_inputs) {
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
        common_row_width_elements = std::max<uint32_t>(1u, common_row_width_elements);

        num_rows_per_tile = std::max<uint32_t>(1u, tile_hw / common_row_width_elements);
        const bool aligned_for_a =
            (aWt_r == cWt_r) ? ((common_row_width_elements * a.element_size()) == a_aligned_page_size) : true;
        const bool aligned_for_b = (b.has_value() && bWt_r == cWt_r)
                                       ? ((common_row_width_elements * b->element_size()) == b_aligned_page_size)
                                       : true;
        const bool aligned_for_c = (common_row_width_elements * c.element_size()) == c_aligned_page_size;
        if (!aligned_for_a || !aligned_for_b || !aligned_for_c) {
            num_rows_per_tile = 1;
        }

        row_blocks_per_channel = tt::div_up(cHt_r, num_rows_per_tile);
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
    // An 8-bit sub packs its scalar as INT32 and reads the 8-bit tensor as a zero-extended byte since the
    // result is masked with & 0xFF. For example, int8 -5 - (-5):
    //   1. The scalar -5 is packed as 0xFFFFFFFB.
    //   2. The tensor value -5 is read as the byte 0xFB, which is 251.
    //   3. The sub computes 251 - (-5) = 256.
    //   4. The mask & 0xFF turns 256 into 0.
    const uint32_t packed_scalar =
        b.has_value()
            ? 0u
            : pack_scalar_runtime_arg(
                  *operation_attributes.scalar,
                  CMAKE_UNIQUE_NAMESPACE::is_int8_sub(operation_attributes.binary_op_type, a.dtype()) ? DataType::INT32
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
    const size_t noop_reader_len = row_major_inputs ? 26 : 24;
    const size_t noop_writer_len = row_major_inputs ? 14 : (b.has_value() ? 11 : 12);
    const size_t base_compute_len = base_compute_args_len(op_type);
    const auto activation_scalars = get_activation_scalar_values(operation_attributes, a, b, c);
    const size_t noop_compute_len = base_compute_len + activation_scalars.size();
    const auto append_activation_scalars = [&](RuntimeArgList& compute_args) {
        TT_FATAL(
            compute_args.size() <= base_compute_len,
            "compute_args.size() ({}) should be at most base_compute_len ({}) but isn't",
            compute_args.size(),
            base_compute_len);
        compute_args.resize(base_compute_len, uint32_t{0});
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
            if (fill_noop_args) {
                reader_runtime_args.assign(noop_reader_len, std::variant<uint32_t, Buffer*>{uint32_t{0}});
                writer_runtime_args.assign(noop_writer_len, std::variant<uint32_t, Buffer*>{uint32_t{0}});
                compute_runtime_args.assign(noop_compute_len, std::variant<uint32_t, Buffer*>{uint32_t{0}});
            }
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
                    c.buffer(),
                    common_row_width_elements,
                    c_num_tiles_core,
                    cD,
                    cN,
                    cC,
                    cHt_r,
                    cND,
                    current_block,
                    num_rows_per_tile,
                    static_cast<uint32_t>(c.mesh_buffer().aligned_page_size()),
                    c_alignment,
                    tiles_per_row_width,
                    writer_stride_size_bytes};
            } else {
                writer_runtime_args = {
                    c.buffer(),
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
                    c.buffer(),
                    common_row_width_elements,
                    c_num_tiles_core,
                    cD,
                    cN,
                    cC,
                    cHt_r,
                    cND,
                    current_block,
                    num_rows_per_tile,
                    static_cast<uint32_t>(c.mesh_buffer().aligned_page_size()),
                    c_alignment,
                    tiles_per_row_width,
                    writer_stride_size_bytes};
            } else {
                writer_runtime_args = {
                    packed_scalar,
                    c.buffer(),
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
            const std::variant<uint32_t, Buffer*> b_addr =
                b.has_value() ? std::variant<uint32_t, Buffer*>{b->buffer()} : std::variant<uint32_t, Buffer*>{0u};
            const uint32_t b_page_size = b.has_value() ? static_cast<uint32_t>(b->mesh_buffer().aligned_page_size())
                                                       : static_cast<uint32_t>(a.mesh_buffer().aligned_page_size());
            const uint32_t bD_arg = b.has_value() ? bD : 1u;
            const uint32_t bN_arg = b.has_value() ? bN : 1u;
            const uint32_t bC_arg = b.has_value() ? bC : 1u;
            const uint32_t bHt_r_arg = b.has_value() ? bHt_r : 1u;
            reader_runtime_args = {
                a.buffer(),
                c_num_tiles_core,
                aD,
                aN,
                aC,
                aHt_r,
                aND,
                b_addr,
                bD_arg,
                bN_arg,
                bC_arg,
                bHt_r_arg,
                bND,
                cHt_r,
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
                packed_scalar};
        } else {
            reader_runtime_args = {
                a.buffer(),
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
                b.has_value() ? std::variant<uint32_t, Buffer*>{b->buffer()} : std::variant<uint32_t, Buffer*>{0u},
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

}  // namespace

// Implements c = a op b
tt::tt_metal::ProgramDescriptor BinaryNgDeviceOperation::ProgramFactory::create_descriptor(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args, tensor_return_value_t& c) {
    using namespace tt;
    using namespace tt::tt_metal;

    ProgramDescriptor desc;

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

    Buffer* a_buffer = a.buffer();
    Buffer* b_buffer = b.has_value() ? b->buffer() : nullptr;
    Buffer* c_buffer = c.buffer();

    auto op_type = operation_attributes.binary_op_type;

    // TODO: when handling mixed types, we must identify the appropriate dtype and pass it here to define the respective
    // LLK APIs
    const auto& op_params = operation_attributes.op_params;
    const auto op_config = is_sfpu_op
                               ? OpConfig(op_type, std::in_place_type<OpConfig::SfpuBinaryOp>, a_dtype, op_params)
                               : OpConfig(op_type, std::in_place_type<OpConfig::FpuBinaryOp>, a_dtype, op_params);

    auto compute_kernel_defines = op_config.as_defines(a_dtype);

    // Quant/requant round to nearest even for every output dtype. The init picks the clamp range:
    // [0, 255] for uint8 and [-128, 127] otherwise. The packer narrows the int32 SFPU result to uint8.
    // For int8 output, the SFPU crafts an offset-128 byte and stores through the UInt8 packer path.
    const char* quant_zp_arg = "(get_arg_val<uint32_t>(QUANT_ZERO_POINT_RT_ARGS_IDX));";
    // Requant also takes the output zero point, added after rounding.
    const char* requant_zp_args =
        "(get_arg_val<uint32_t>(QUANT_ZERO_POINT_RT_ARGS_IDX), "
        "get_arg_val<uint32_t>(QUANT_OUT_ZERO_POINT_RT_ARGS_IDX));";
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

    // Indices 3 and 4 in the compute runtime args vector are reserved for rtol and atol bits.
    if (operation_attributes.binary_op_type == BinaryOpType::ISCLOSE) {
        compute_kernel_defines["ISCLOSE_OP"] = "1";
        compute_kernel_defines["ISCLOSE_EQUAL_NAN"] = operation_attributes.equal_nan ? "1" : "0";
        compute_kernel_defines["ISCLOSE_RTOL_RT_ARG_IDX"] = "3";
        compute_kernel_defines["ISCLOSE_ATOL_RT_ARG_IDX"] = "4";
    }

    {
        const auto activations = get_compute_activations(operation_attributes, op_config, a_dtype, b_dtype, c_dtype);
        const auto& lhs_activations = activations.lhs;
        const auto& rhs_activations = activations.rhs;
        const auto& post_activations = activations.post;
        // Scalars of the activations are read from compute runtime args, which get_activation_scalar_values fills.
        auto runtime_scalars = make_activation_runtime_scalars(op_type);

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
                // Zero-point is passed as the 4th run-time kernel argument
                compute_kernel_defines["QUANT_ZERO_POINT_RT_ARGS_IDX"] = "3";
                // Requant also passes its output zero point as the 5th run-time kernel argument
                compute_kernel_defines["QUANT_OUT_ZERO_POINT_RT_ARGS_IDX"] = "4";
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
            runtime_scalars.values == get_activation_scalar_values(operation_attributes, a, b, c),
            "binary_ng {}: compute runtime args do not match the activation scalars the kernel defines read",
            op_type);
    }

    // fp32 dest accumulation must be enabled whenever any input or output is fp32, otherwise
    // loading fp32 tiles into a DST configured for bf16 produces tile-aligned corruption
    // for broadcast multiply (issue 43196). Computed here because it also bounds the number of
    // tiles a compute batch may hold in DST (below), not only the compute kernel config.
    const bool fp32_dest_acc_en =
        c_data_format == tt::DataFormat::UInt32 || c_data_format == tt::DataFormat::Int32 ||
        c_data_format == tt::DataFormat::Float32 || a_data_format == tt::DataFormat::Float32 ||
        b_data_format == tt::DataFormat::Float32 ||
        (a_data_format == tt::DataFormat::Int32 && b_data_format == tt::DataFormat::Int32) ||
        (a_data_format == tt::DataFormat::UInt32 && b_data_format == tt::DataFormat::UInt32) ||
        // Quant SFPU kernels compute on the fp32 input in DST; keep fp32 dest
        // accumulation regardless of the (possibly narrow, e.g. uint8) output format.
        operation_attributes.is_quant_op ||
        CMAKE_UNIQUE_NAMESPACE::is_int8_sub(operation_attributes.binary_op_type, a_dtype) || uint8_out_typecast;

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
    if (use_llk_bcast && fp32_dest_acc_en) {
        if (arch == tt::ARCH::BLACKHOLE) {
            auto sbt = operation_attributes.subtile_broadcast_type;
            bool falls_back =
                (sbt == SubtileBroadcastType::SCALAR_A || sbt == SubtileBroadcastType::SCALAR_B ||
                 sbt == SubtileBroadcastType::ROW_A || sbt == SubtileBroadcastType::ROW_B ||
                 sbt == SubtileBroadcastType::ROW_A_COL_B || sbt == SubtileBroadcastType::ROW_B_COL_A);
            if (falls_back) {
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

    // CB: a (c_0)
    {
        uint32_t a_num_pages = a_num_tiles_per_shard.value_or(2);
        desc.cbs.push_back(CBDescriptor{
            .total_size = a_single_tile_size * a_num_pages,
            .core_ranges = all_device_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(tt::CBIndex::c_0),
                .data_format = a_data_format,
                .page_size = a_single_tile_size,
            }}},
            .buffer = a_sharded ? a_buffer : nullptr,
        });
    }

    if (not compute_kernel_defines["PROCESS_LHS_ACTIVATIONS(i)"].empty()) {
        auto a_intermediate_format = is_sfpu_op   ? a_data_format
                                     : op_has_exp ? tt::DataFormat::Float16_b
                                                  : a_data_format;
        uint32_t a_intermediate_single_tile_size = tt::tile_size(a_intermediate_format);
        desc.cbs.push_back(CBDescriptor{
            .total_size = a_intermediate_single_tile_size * num_tiles_per_cycle,
            .core_ranges = all_device_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(tt::CBIndex::c_3),
                .data_format = a_intermediate_format,
                .page_size = a_intermediate_single_tile_size,
            }}},
        });
    }

    // CB: b (c_1)
    {
        uint32_t b_num_pages = b_buffer == nullptr ? 1 : b_num_tiles_per_shard.value_or(2);
        desc.cbs.push_back(CBDescriptor{
            .total_size = b_single_tile_size * b_num_pages,
            .core_ranges = all_device_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(tt::CBIndex::c_1),
                .data_format = b_data_format,
                .page_size = b_single_tile_size,
            }}},
            .buffer = b_sharded ? b_buffer : nullptr,
        });
    }

    if (not compute_kernel_defines["PROCESS_RHS_ACTIVATIONS(i)"].empty()) {
        auto b_intermediate_format = is_sfpu_op   ? b_data_format
                                     : op_has_exp ? tt::DataFormat::Float16_b
                                                  : b_data_format;
        uint32_t b_intermediate_single_tile_size = tt::tile_size(b_intermediate_format);
        desc.cbs.push_back(CBDescriptor{
            .total_size = b_intermediate_single_tile_size * num_tiles_per_cycle,
            .core_ranges = all_device_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(tt::CBIndex::c_4),
                .data_format = b_intermediate_format,
                .page_size = b_intermediate_single_tile_size,
            }}},
        });
    }

    if (needs_bcast_staging_cb && (operation_attributes.subtile_broadcast_type == SubtileBroadcastType::ROW_A ||
                                   operation_attributes.subtile_broadcast_type == SubtileBroadcastType::ROW_A_COL_B ||
                                   operation_attributes.subtile_broadcast_type == SubtileBroadcastType::COL_A ||
                                   operation_attributes.subtile_broadcast_type == SubtileBroadcastType::SCALAR_A)) {
        desc.cbs.push_back(CBDescriptor{
            .total_size = a_single_tile_size * 2,
            .core_ranges = all_device_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(tt::CBIndex::c_5),
                .data_format = a_data_format,
                .page_size = a_single_tile_size,
            }}},
        });
    }
    if (needs_bcast_staging_cb && (operation_attributes.subtile_broadcast_type == SubtileBroadcastType::ROW_B ||
                                   operation_attributes.subtile_broadcast_type == SubtileBroadcastType::ROW_B_COL_A ||
                                   operation_attributes.subtile_broadcast_type == SubtileBroadcastType::COL_B ||
                                   operation_attributes.subtile_broadcast_type == SubtileBroadcastType::SCALAR_B)) {
        desc.cbs.push_back(CBDescriptor{
            .total_size = b_single_tile_size * 2,
            .core_ranges = all_device_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(tt::CBIndex::c_6),
                .data_format = b_data_format,
                .page_size = b_single_tile_size,
            }}},
        });
    }

    // CB: c (c_2)
    {
        uint32_t c_num_pages = c_num_tiles_per_shard.value_or(2);
        desc.cbs.push_back(CBDescriptor{
            .total_size = c_single_tile_size * c_num_pages,
            .core_ranges = all_device_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(tt::CBIndex::c_2),
                .data_format = c_pack_data_format,
                .page_size = c_single_tile_size,
            }}},
            .buffer = c_sharded ? c_buffer : nullptr,
        });
    }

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
    } else if (b.has_value()) {
        kernel_config.reader_kernel = CMAKE_UNIQUE_NAMESPACE::get_reader_kernel_name_and_defines(
            operation_attributes.subtile_broadcast_type, reader_defines);
        writer_kernel = KernelName::WriterNoBcastNg;
    }

    // Interleaved row broadcast: walk C in column groups and hold one B tile per column in L1 (c_7), so each B tile
    // is read once per core. Flat 32x32 tiles hold only row 0 (two face rows); block-float tiles are held whole.
    if (!inputs_row_major && !has_sharding && b.has_value() &&
        operation_attributes.subtile_broadcast_type == SubtileBroadcastType::ROW_B) {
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
        desc.cbs.push_back(CBDescriptor{
            .total_size = slot_bytes * CMAKE_UNIQUE_NAMESPACE::kMaxColGroup,
            .core_ranges = all_device_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(tt::CBIndex::c_7),
                .data_format = b_data_format,
                .page_size = slot_bytes,
            }}},
        });
    }

    // WRITER KERNEL DESCRIPTOR
    std::vector<uint32_t> writer_compile_time_args;
    std::vector<uint32_t> writer_common_runtime_args;
    tt::tt_metal::TensorAccessorArgs(*c_buffer, tensor_accessor::ArgConfig::RuntimeTensorShape)
        .append_to(writer_compile_time_args, writer_common_runtime_args);
    writer_compile_time_args.push_back(static_cast<uint32_t>(has_sharding));

    KernelDescriptor writer_desc;
    writer_desc.kernel_source = get_kernel_file_path(writer_kernel, is_sfpu_op, is_where_op);
    writer_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    writer_desc.core_ranges = all_device_cores;
    writer_desc.compile_time_args = writer_compile_time_args;
    writer_desc.defines = {writer_defines.begin(), writer_defines.end()};
    writer_desc.config = WriterConfigDescriptor{};
    writer_desc.common_runtime_args = writer_common_runtime_args;

    // COMPUTE KERNEL
    // (fp32_dest_acc_en is computed above, next to the batch-size selection it also bounds.)

    uint32_t src0_cb_index = tt::CBIndex::c_0;
    uint32_t src1_cb_index = tt::CBIndex::c_1;
    uint32_t src0interim_cb_index = tt::CBIndex::c_3;
    uint32_t src1interim_cb_index = tt::CBIndex::c_4;

    std::vector<tt::tt_metal::UnpackToDestMode> unpack_to_dest_mode(
        NUM_CIRCULAR_BUFFERS, tt::tt_metal::UnpackToDestMode::Default);

    if (is_sfpu_op) {
        if (op_type != BinaryOpType::POWER) {
            unpack_to_dest_mode[src0_cb_index] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
            unpack_to_dest_mode[src1_cb_index] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
            unpack_to_dest_mode[src0interim_cb_index] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
            unpack_to_dest_mode[src1interim_cb_index] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
            unpack_to_dest_mode[tt::CBIndex::c_5] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
            unpack_to_dest_mode[tt::CBIndex::c_6] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
        } else {
            unpack_to_dest_mode[src0_cb_index] = (a_dtype == DataType::FLOAT32)
                                                     ? tt::tt_metal::UnpackToDestMode::UnpackToDestFp32
                                                     : tt::tt_metal::UnpackToDestMode::Default;
            unpack_to_dest_mode[src1_cb_index] = (b_dtype == DataType::FLOAT32)
                                                     ? tt::tt_metal::UnpackToDestMode::UnpackToDestFp32
                                                     : tt::tt_metal::UnpackToDestMode::Default;
            unpack_to_dest_mode[src0interim_cb_index] = (a_dtype == DataType::FLOAT32)
                                                            ? tt::tt_metal::UnpackToDestMode::UnpackToDestFp32
                                                            : tt::tt_metal::UnpackToDestMode::Default;
            unpack_to_dest_mode[src1interim_cb_index] = (b_dtype == DataType::FLOAT32)
                                                            ? tt::tt_metal::UnpackToDestMode::UnpackToDestFp32
                                                            : tt::tt_metal::UnpackToDestMode::Default;
            unpack_to_dest_mode[tt::CBIndex::c_5] = (a_dtype == DataType::FLOAT32)
                                                        ? tt::tt_metal::UnpackToDestMode::UnpackToDestFp32
                                                        : tt::tt_metal::UnpackToDestMode::Default;
            unpack_to_dest_mode[tt::CBIndex::c_6] = (b_dtype == DataType::FLOAT32)
                                                        ? tt::tt_metal::UnpackToDestMode::UnpackToDestFp32
                                                        : tt::tt_metal::UnpackToDestMode::Default;
        }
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
        // where_tile<DataFormat::X> selector — mirrors get_sfpu_init_fn(WHERE, a_dtype)
        // in binary_ng_utils.cpp so the eltwise_chain `Where` element can pick the
        // exact same DataFormat the legacy BINARY_SFPU_OP macro baked in.
        // Match DEST: with fp32 DEST (e.g. a float32 output), bf16 inputs are held as Float32.
        const char* where_df = (a_dtype == DataType::INT32)                         ? "Int32"
                               : (a_dtype == DataType::UINT32)                      ? "UInt32"
                               : (a_dtype == DataType::FLOAT32 || fp32_dest_acc_en) ? "Float32"
                                                                                    : "Float16_b";
        compute_kernel_defines["WHERE_DATA_FORMAT"] = where_df;
    }
    compute_kernel_defines["WHERE_TTS"] = (op_type == BinaryOpType::WHERE_TTS) ? "1" : "0";
    compute_kernel_defines["WHERE_TST"] = (op_type == BinaryOpType::WHERE_TST) ? "1" : "0";
    compute_kernel_defines["SCALAR_IS_LHS"] = operation_attributes.scalar_is_lhs ? "1" : "0";

    KernelDescriptor compute_desc;
    compute_desc.kernel_source = get_kernel_file_path(compute_kernel, is_sfpu_op, is_where_op);
    compute_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    compute_desc.core_ranges = all_device_cores;
    compute_desc.defines = {compute_kernel_defines.begin(), compute_kernel_defines.end()};
    compute_desc.compile_time_args = {num_tiles_per_cycle, static_cast<uint32_t>(fill_with_value_int)};
    compute_desc.config = ComputeConfigDescriptor{
        .fp32_dest_acc_en = fp32_dest_acc_en,
        .unpack_to_dest_mode = {unpack_to_dest_mode.begin(), unpack_to_dest_mode.end()},
    };

    // READER KERNEL DESCRIPTOR
    std::vector<uint32_t> reader_compile_time_args;
    std::vector<uint32_t> reader_common_runtime_args;
    tt::tt_metal::TensorAccessorArgs(*a_buffer, tensor_accessor::ArgConfig::RuntimeTensorShape)
        .append_to(reader_compile_time_args, reader_common_runtime_args);
    tt::tt_metal::TensorAccessorArgs(
        b_buffer != nullptr ? *b_buffer : *a_buffer, tensor_accessor::ArgConfig::RuntimeTensorShape)
        .append_to(reader_compile_time_args, reader_common_runtime_args);
    reader_compile_time_args.push_back(static_cast<uint32_t>(has_sharding));

    KernelDescriptor reader_desc;
    reader_desc.kernel_source = get_kernel_file_path(kernel_config.reader_kernel, is_sfpu_op, is_where_op);
    reader_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    reader_desc.core_ranges = all_device_cores;
    reader_desc.compile_time_args = reader_compile_time_args;
    reader_desc.defines = {reader_defines.begin(), reader_defines.end()};
    reader_desc.config = ReaderConfigDescriptor{};
    reader_desc.common_runtime_args = reader_common_runtime_args;

    // === Per-core runtime arguments ===
    // Built via the shared single-source-of-truth builder so create_descriptor() (cache miss, here)
    // and BinaryNgDeviceOperation::override_runtime_arguments() (cache hit) stay byte-identical.
    for_each_core_runtime_args(
        operation_attributes,
        a,
        b,
        c,
        [&](const CoreCoord& core,
            const RuntimeArgList& reader_args,
            const RuntimeArgList& writer_args,
            const RuntimeArgList& compute_args,
            bool /*has_work*/) {
            reader_desc.emplace_runtime_args(core, reader_args);
            writer_desc.emplace_runtime_args(core, writer_args);
            compute_desc.emplace_runtime_args(core, compute_args);
        });

    // LLK 2.0: with the switch on, a supported variant compiles its 2.0 twin (compute source only).
    CMAKE_UNIQUE_NAMESPACE::select_llk2_compute(compute_desc, desc, operation_attributes, arch);

    // Push kernel descriptors: reader (index 0), writer (index 1), compute (index 2)
    desc.kernels.push_back(std::move(reader_desc));
    desc.kernels.push_back(std::move(writer_desc));
    desc.kernels.push_back(std::move(compute_desc));
    return desc;
}

void BinaryNgDeviceOperation::ProgramFactory::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& c,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // Re-apply ALL per-dispatch state to the cached program on a program-cache hit (the descriptor-era
    // override_runtime_arguments()).  compute_program_hash EXCLUDES the tensor volume, so one cached
    // program is reused across differently-shaped and differently-allocated (incl. in-place, out=x)
    // calls; every shape-/work-split-dependent per-core arg AND every tensor-backed CB base address
    // would otherwise stay frozen at the first miss.  We re-derive them for the CURRENT tensors from
    // the SAME shared builder create_descriptor() uses, so the two stay byte-identical by construction.
    //
    // This is correct where address inference (resolve_bindings' std::find) was not: nothing is guessed
    // from Buffer* identity, so an in-place alias (input_a == output) or a mixed in-place/out-of-place
    // reuse of one cache entry writes each slot from the tensor it actually belongs to.
    //
    // Kernel push order in create_descriptor(): reader(0), writer(1), compute(2).  The work-core
    // partition shifts with the volume (a core can flip between work and noop), so the builder emits
    // args for ALL cores; we re-apply every one, buffer-address slots included (via the current Buffer
    // address), so a core promoted to a work core on this hit is never left with a stale base address.
    const auto& a = tensor_args.input_tensor_a;
    const auto& b = tensor_args.input_tensor_b;

    constexpr uint32_t kReaderKernelIdx = 0;
    constexpr uint32_t kWriterKernelIdx = 1;
    constexpr uint32_t kComputeKernelIdx = 2;

    // One table per kernel, addressed by logical core. The table is sized to the kernel core box;
    // a slot inside that box can still be empty when the core is outside the kernel's core set.
    auto& reader_args_by_core = tt::tt_metal::GetRuntimeArgs(program, kReaderKernelIdx);
    auto& writer_args_by_core = tt::tt_metal::GetRuntimeArgs(program, kWriterKernelIdx);
    auto& compute_args_by_core = tt::tt_metal::GetRuntimeArgs(program, kComputeKernelIdx);

    auto core_args = [](std::vector<std::vector<tt::tt_metal::RuntimeArgsData>>& table,
                        const CoreCoord& core) -> tt::tt_metal::RuntimeArgsData& {
        TT_FATAL(
            core.x < table.size() && core.y < table[core.x].size(),
            "binary_ng runtime-arg table has no entry for core ({}, {})",
            core.x,
            core.y);
        return table[core.x][core.y];
    };

    // One size check, then raw writes: runs for every core on every call.
    auto apply = [](tt::tt_metal::RuntimeArgsData& data, const RuntimeArgList& args) {
        TT_FATAL(
            args.size() <= data.size(),
            "binary_ng runtime-arg override writes {} args into a slot of {}",
            args.size(),
            data.size());
        uint32_t* dst = data.data();
        for (const auto& slot : args) {
            *dst++ = std::holds_alternative<tt::tt_metal::Buffer*>(slot)
                         ? static_cast<uint32_t>(std::get<tt::tt_metal::Buffer*>(slot)->address())
                         : std::get<uint32_t>(slot);
        }
    };
    for_each_core_runtime_args(
        operation_attributes,
        a,
        b,
        c,
        [&](const CoreCoord& core,
            const RuntimeArgList& reader_args,
            const RuntimeArgList& writer_args,
            const RuntimeArgList& compute_args,
            bool has_work) {
            // Idle cores only need zeroed args.
            const auto write = [&](auto& table, const RuntimeArgList& args) {
                auto& data = core_args(table, core);
                if (has_work) {
                    apply(data, args);
                } else {
                    std::fill_n(data.data(), data.size(), 0u);
                }
            };
            write(reader_args_by_core, reader_args);
            write(writer_args_by_core, writer_args);
            write(compute_args_by_core, compute_args);
        },
        /*fill_noop_args=*/false);

    // Re-point tensor-backed (globally-allocated) circular buffers at the CURRENT buffers, by CBIndex.
    // binary_ng convention: c_0 = input_a, c_1 = input_b, c_2 = output.  Addressing by CBIndex (not by
    // enumeration order) is what makes the in-place alias correct: the output CB always tracks the
    // output buffer even when it shares a Buffer* with an input.
    tt::tt_metal::Buffer* a_buffer = a.buffer();
    tt::tt_metal::Buffer* b_buffer = b.has_value() ? b->buffer() : nullptr;
    tt::tt_metal::Buffer* c_buffer = c.buffer();
    for (const auto& cb : program.circular_buffers()) {
        if (!cb->globally_allocated()) {
            continue;
        }
        const auto& indices = cb->buffer_indices();
        if (indices.contains(static_cast<uint8_t>(tt::CBIndex::c_0)) && a_buffer != nullptr) {
            tt::tt_metal::UpdateDynamicCircularBufferAddress(program, cb->id(), *a_buffer);
        } else if (indices.contains(static_cast<uint8_t>(tt::CBIndex::c_1)) && b_buffer != nullptr) {
            tt::tt_metal::UpdateDynamicCircularBufferAddress(program, cb->id(), *b_buffer);
        } else if (indices.contains(static_cast<uint8_t>(tt::CBIndex::c_2)) && c_buffer != nullptr) {
            tt::tt_metal::UpdateDynamicCircularBufferAddress(program, cb->id(), *c_buffer);
        }
    }
}

}  // namespace ttnn::operations::binary_ng
