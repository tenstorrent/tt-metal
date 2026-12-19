// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "moe_routing_device_operation.hpp"

#include <cstdlib>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_constants.h>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/utils/math.hpp>

#include "kernels/moe_router_split.hpp"
#include "ttnn/operations/ccl/ccl_op_fusion.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::experimental::moe_block::per_core_routed_expert {

using namespace tt::tt_metal;

namespace {

constexpr uint32_t TILE_DIM = tt::constants::TILE_HEIGHT;
constexpr uint32_t BF16_TILE = TILE_DIM * TILE_DIM * 2;
constexpr uint32_t FP32_TILE = TILE_DIM * TILE_DIM * 4;
constexpr uint32_t ROUTING_L1_MARGIN = 16 * 1024;
constexpr uint32_t MAX_TOP_K = 16;  // one 64-byte L1 row per token's ids / weights
constexpr uint32_t ROW_STRIDE = 64;
constexpr const char* KERNELS =
    "ttnn/cpp/ttnn/operations/experimental/moe_block/per_core_routed_expert/device/kernels/";

struct Grid {
    CoreRangeSet cores;
    uint32_t num_cores;
    uint32_t grid_y;
};

// The cores [0, size.x) x [0, size.y) (default: the whole compute grid); kernels number them x * size.y + y.
Grid compute_grid(const Tensor& t, std::optional<CoreCoord> size = std::nullopt) {
    const auto grid = size.value_or(t.device()->compute_with_storage_grid_size());
    return {
        CoreRangeSet(CoreRange(CoreCoord(0, 0), CoreCoord(grid.x - 1, grid.y - 1))),
        static_cast<uint32_t>(grid.x * grid.y),
        static_cast<uint32_t>(grid.y)};
}

uint64_t l1_budget(const Tensor& t) {
    return ttnn::operations::data_movement::get_static_l1_space(t) - ROUTING_L1_MARGIN;
}

void add_cb(
    ProgramDescriptor& desc,
    const CoreRangeSet& cores,
    uint32_t index,
    uint32_t pages,
    tt::DataFormat format,
    uint32_t page_size) {
    desc.cbs.push_back(CBDescriptor{
        .total_size = pages * page_size,
        .core_ranges = cores,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(index), .data_format = format, .page_size = page_size}}},
    });
}

KernelDescriptor kernel(
    const char* name,
    const Grid& grid,
    const KernelDescriptor::NamedCompileTimeArgs& named_args,
    KernelDescriptor::ConfigDescriptor config) {
    KernelDescriptor k;
    k.kernel_source = std::string(KERNELS) + name;
    k.core_ranges = grid.cores;
    k.named_compile_time_args = named_args;
    k.config = std::move(config);
    return k;
}

ComputeConfigDescriptor compute_config(MathFidelity fidelity, bool full_sync, const std::vector<uint32_t>& fp32_cbs) {
    std::vector<UnpackToDestMode> modes(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    for (uint32_t cb : fp32_cbs) {
        modes[cb] = UnpackToDestMode::UnpackToDestFp32;
    }
    return ComputeConfigDescriptor{
        .math_fidelity = fidelity,
        .fp32_dest_acc_en = true,
        .dst_full_sync_en = full_sync,
        .unpack_to_dest_mode = {modes.begin(), modes.end()},
        .math_approx_mode = false,
    };
}

void validate_device(const char* name, const Tensor& t) {
    TT_FATAL(t.storage_type() == StorageType::DEVICE, "{} must be on device", name);
    TT_FATAL(
        t.device()->arch() == tt::ARCH::BLACKHOLE,
        "the MoE routing ops are implemented for Blackhole only, got {}",
        t.device()->arch());
    TT_FATAL(!t.memory_config().is_sharded(), "{} must be interleaved", name);
}

void validate_rows(const char* name, const Tensor& t, DataType dtype) {
    validate_device(name, t);
    TT_FATAL(
        t.layout() == Layout::ROW_MAJOR && t.dtype() == dtype,
        "{} must be ROW_MAJOR {}, got {} {}",
        name,
        dtype,
        t.layout(),
        t.dtype());
}

// the router's routing: UINT16 TILE [..., T, 3 k]
void validate_routing(const char* name, const Tensor& t) {
    validate_device(name, t);
    TT_FATAL(
        t.layout() == Layout::TILE && t.dtype() == DataType::UINT16 && t.logical_shape()[-1] % 3 == 0 &&
            t.logical_shape().rank() >= 2,
        "{} must be moe_router's UINT16 TILE routing [..., T, 3 k], got {} {} {}",
        name,
        t.layout(),
        t.dtype(),
        t.logical_shape());
}

TensorSpec rows_spec(const ttnn::Shape& shape, DataType dtype) {
    return TensorSpec(
        shape,
        TensorLayout(
            dtype, PageConfig(Layout::ROW_MAJOR), MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM}));
}

TensorSpec tiles_spec(const ttnn::Shape& shape, DataType dtype) {
    return TensorSpec(
        shape,
        TensorLayout(dtype, PageConfig(Layout::TILE), MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM}));
}

}  // namespace

void MoeRouterScoresDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t&, const tensor_args_t& t) {
    validate_device("x", t.x);
    validate_device("gate", t.gate);
    validate_device("bias", t.bias);
    const auto& xs = t.x.padded_shape();
    const auto& gs = t.gate.padded_shape();
    TT_FATAL(
        t.x.layout() == Layout::TILE && t.x.dtype() == DataType::BFLOAT16 && xs.rank() == 3,
        "x must be a TILE_DIM BFLOAT16 [heads, tokens, d] tensor, got {} {} {}",
        t.x.layout(),
        t.x.dtype(),
        t.x.logical_shape());
    TT_FATAL(
        t.gate.layout() == Layout::TILE && t.gate.dtype() == DataType::BFLOAT16 && gs.rank() == 3 && gs[0] == xs[0] &&
            gs[1] == moe_router::kGatePieces * xs[2],
        "gate must be prepare_moe_router_gate's TILE_DIM BFLOAT16 [{}, {} * {}, experts], got {} {} {}",
        xs[0],
        moe_router::kGatePieces,
        xs[2],
        t.gate.layout(),
        t.gate.dtype(),
        t.gate.logical_shape());
    const uint32_t experts = t.gate.logical_shape()[-1];
    TT_FATAL(experts % TILE_DIM == 0, "the number of experts ({}) must be a multiple of {}", experts, TILE_DIM);
    TT_FATAL(
        t.bias.layout() == Layout::TILE && t.bias.dtype() == DataType::FLOAT32 &&
            t.bias.logical_shape() == ttnn::Shape({xs[0], 1, experts}),
        "bias must be a TILE_DIM FLOAT32 [{}, 1, {}] tensor, got {} {} {}",
        xs[0],
        experts,
        t.bias.layout(),
        t.bias.dtype(),
        t.bias.logical_shape());
}

MoeRouterScoresDeviceOperation::spec_return_value_t MoeRouterScoresDeviceOperation::compute_output_specs(
    const operation_attributes_t& op, const tensor_args_t& t) {
    const auto& xs = t.x.logical_shape();
    if (op.top_k > 0) {
        // the packed routing (moe_router_topk's spec), and one unused tile: the program cache patches buffer
        // addresses per tensor slot, so the two slots must not share a buffer
        return {
            tiles_spec(ttnn::Shape({xs[0], xs[1], 3 * op.top_k}), DataType::UINT16),
            tiles_spec(ttnn::Shape({1, TILE_DIM, TILE_DIM}), DataType::UINT16)};
    }
    const TensorSpec spec(
        ttnn::Shape({xs[0], xs[1], t.gate.logical_shape()[-1]}),
        TensorLayout(
            DataType::FLOAT32,
            PageConfig(Layout::TILE),
            MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM}));
    return {spec, spec};
}

MoeRouterScoresDeviceOperation::tensor_return_value_t MoeRouterScoresDeviceOperation::create_output_tensors(
    const operation_attributes_t& op, const tensor_args_t& t) {
    const auto [spec, biased_spec] = compute_output_specs(op, t);
    return {create_device_tensor(spec, t.x.device()), create_device_tensor(biased_spec, t.x.device())};
}

ProgramDescriptor MoeRouterScoresDeviceOperation::create_descriptor(
    const operation_attributes_t& op, const tensor_args_t& t, tensor_return_value_t& out) {
    return router_scores_descriptor(op, t, out, t.x.device()->compute_with_storage_grid_size());
}

namespace {

// The fused router's L1 per core: x (2 units), K_0, the head's gate pieces, the x pieces, the head's bias, absmax,
// scaler, scores and biased scores (`buffers` units each), the selected scores, the scale, the weights, the writer's
// staging (one unit's routing tiles and two units' ids).
constexpr uint32_t FUSED_SUB_TILES = 4;  // expert tiles per matmul pass: scores + biased fill the 8 fp32 dest tiles
constexpr uint32_t FUSED_IDS_BYTES = TILE_DIM * ROW_STRIDE;  // a unit's ids, a 64-byte row each

uint64_t fused_footprint(uint32_t d_tiles, uint32_t expert_tiles, uint32_t top_k, uint32_t buffers) {
    constexpr uint32_t NG = moe_router::kGatePieces, NX = moe_router::kXPieces;
    const uint64_t routing_tiles = tt::div_up(3 * top_k, TILE_DIM);
    return uint64_t{d_tiles} * (2 + NG * expert_tiles + NX) * BF16_TILE +
           (2ull + expert_tiles + 2ull * buffers * expert_tiles + top_k + 2 + top_k) * FP32_TILE + 3ull * BF16_TILE +
           routing_tiles * (TILE_DIM * TILE_DIM * 2) + 2ull * FUSED_IDS_BYTES;
}

}  // namespace

bool router_topk_fused_supported(
    const Tensor& x, const Tensor& gate, uint32_t top_k, bool apply_sigmoid, CoreCoord grid_size) {
    const auto& xs = x.padded_shape();
    if (!apply_sigmoid || top_k == 0 || top_k > MAX_TOP_K || xs.rank() != 3 || grid_size.x * grid_size.y == 0) {
        return false;
    }
    const uint32_t experts = gate.logical_shape()[-1];
    const uint32_t expert_tiles = experts / TILE_DIM;
    if (experts % TILE_DIM != 0 || expert_tiles % std::min(FUSED_SUB_TILES, expert_tiles) != 0 || top_k >= experts ||
        xs[0] * experts >= 0xFFFF) {
        return false;
    }
    return fused_footprint(xs[2] / TILE_DIM, expert_tiles, top_k, 1) <= l1_budget(x);
}

namespace {

// The fused router: units (head, row tile) over the cores; the compute kernel's scores and biased scores of all the
// head's experts stay in L1, the reader and writer select each row's top-k from them (rows 0-15 / 16-31) and the
// writer writes the packed routing.
ProgramDescriptor router_fused_descriptor(
    const MoeRouterScoresDeviceOperation::operation_attributes_t& op,
    const MoeRouterScoresDeviceOperation::tensor_args_t& t,
    Tensor& routing,
    CoreCoord grid_size) {
    TT_FATAL(
        router_topk_fused_supported(t.x, t.gate, op.top_k, op.apply_sigmoid, grid_size),
        "moe_router: the fused top-k does not run this shape ({} x, {} experts, top_k {})",
        t.x.logical_shape(),
        t.gate.logical_shape()[-1],
        op.top_k);
    ProgramDescriptor desc;
    const Grid grid = compute_grid(t.x, grid_size);
    const auto& xs = t.x.padded_shape();
    const uint32_t heads = xs[0], row_tiles = xs[1] / TILE_DIM, d_tiles = xs[2] / TILE_DIM;
    const uint32_t experts = t.gate.logical_shape()[-1];
    const uint32_t expert_tiles = experts / TILE_DIM;
    const uint32_t sub_tiles = std::min(FUSED_SUB_TILES, expert_tiles);
    const uint32_t top_k = op.top_k;
    constexpr uint32_t NG = moe_router::kGatePieces, NX = moe_router::kXPieces;
    // two units of scores when they fit (the compute kernel runs a unit ahead of the selection)
    const uint32_t buffers = fused_footprint(d_tiles, expert_tiles, top_k, 2) <= l1_budget(t.x) ? 2 : 1;
    const uint32_t routing_tiles = tt::div_up(3 * top_k, TILE_DIM);
    const uint32_t routing_bytes = routing_tiles * (TILE_DIM * TILE_DIM * 2);
    const uint32_t num_units = heads * row_tiles;

    enum : uint32_t {
        CB_X,
        CB_K0,
        CB_GATE,
        CB_PIECES,
        CB_BIAS,
        CB_ABSMAX,
        CB_SCALER,
        CB_SELECTED,
        CB_SCALE,
        CB_STAGING,
        CB_SCORES = 16,
        CB_BIASED,
        CB_WEIGHTS
    };
    add_cb(desc, grid.cores, CB_X, 2 * d_tiles, tt::DataFormat::Float16_b, BF16_TILE);
    add_cb(desc, grid.cores, CB_K0, 2, tt::DataFormat::Float32, FP32_TILE);
    add_cb(desc, grid.cores, CB_GATE, NG * d_tiles * expert_tiles, tt::DataFormat::Float16_b, BF16_TILE);
    add_cb(desc, grid.cores, CB_PIECES, NX * d_tiles, tt::DataFormat::Float16_b, BF16_TILE);
    add_cb(desc, grid.cores, CB_BIAS, expert_tiles, tt::DataFormat::Float32, FP32_TILE);
    add_cb(desc, grid.cores, CB_ABSMAX, 2, tt::DataFormat::Float16_b, BF16_TILE);
    add_cb(desc, grid.cores, CB_SCALER, 1, tt::DataFormat::Float16_b, BF16_TILE);
    add_cb(desc, grid.cores, CB_SCORES, buffers * expert_tiles, tt::DataFormat::Float32, FP32_TILE);
    add_cb(desc, grid.cores, CB_BIASED, buffers * expert_tiles, tt::DataFormat::Float32, FP32_TILE);
    add_cb(desc, grid.cores, CB_SELECTED, top_k, tt::DataFormat::Float32, FP32_TILE);
    add_cb(desc, grid.cores, CB_SCALE, 2, tt::DataFormat::Float32, FP32_TILE);
    add_cb(desc, grid.cores, CB_WEIGHTS, top_k, tt::DataFormat::Float32, FP32_TILE);
    // the writer's staging: one unit's routing tiles, then two units' ids
    add_cb(desc, grid.cores, CB_STAGING, 1, tt::DataFormat::UInt32, routing_bytes + 2 * FUSED_IDS_BYTES);
    const uint32_t sem_reserved = ttnn::experimental::ccl::add_semaphore_descriptor(desc, grid.cores);
    const uint32_t sem_selected = ttnn::experimental::ccl::add_semaphore_descriptor(desc, grid.cores);

    const KernelDescriptor::NamedCompileTimeArgs named = {
        {"cb_x", CB_X},
        {"cb_k0", CB_K0},
        {"cb_gate", CB_GATE},
        {"cb_pieces", CB_PIECES},
        {"cb_bias", CB_BIAS},
        {"cb_absmax", CB_ABSMAX},
        {"cb_scaler", CB_SCALER},
        {"cb_scores", CB_SCORES},
        {"cb_biased", CB_BIASED},
        {"cb_selected", CB_SELECTED},
        {"cb_scale", CB_SCALE},
        {"cb_weights", CB_WEIGHTS},
        {"cb_staging", CB_STAGING},
        {"d_tiles", d_tiles},
        {"expert_tiles", expert_tiles},
        {"group_tiles", expert_tiles},  // the reader's gate group: the whole head
        {"sub_tiles", sub_tiles},
        {"row_tiles", row_tiles},
        {"rows_per_head", static_cast<uint32_t>(t.x.logical_shape()[1])},
        {"num_units", num_units},
        {"num_cores", grid.num_cores},
        {"grid_y", grid.grid_y},
        {"apply_sigmoid", 1u},
        {"top_k", top_k},
        {"num_experts", experts},
        {"routing_tiles", routing_tiles},
        {"route_scale_bits", std::bit_cast<uint32_t>(op.route_scale)},
        {"fused", 1u},
        {"sem_reserved", sem_reserved},
        {"sem_selected", sem_selected},
        {"ids_offset", routing_bytes},
        {"score_buffers", buffers},
    };

    auto reader = kernel("reader_moe_router_scores.cpp", grid, named, ReaderConfigDescriptor{});
    for (auto* b : {t.x.buffer(), t.gate.buffer(), t.bias.buffer()}) {
        TensorAccessorArgs(b).append_to(reader.compile_time_args);
    }
    reader.emplace_common_runtime_args({t.x.buffer(), t.gate.buffer(), t.bias.buffer()});

    auto writer = kernel("writer_moe_router_fused.cpp", grid, named, WriterConfigDescriptor{});
    TensorAccessorArgs(routing.buffer()).append_to(writer.compile_time_args);
    writer.emplace_common_runtime_args({routing.buffer()});

    // full sync: the split needs 2 + kXPieces fp32 dest tiles at once; the weights' inputs unpack to dest as fp32
    auto compute = kernel(
        "compute_moe_router_fused.cpp",
        grid,
        named,
        compute_config(MathFidelity::LoFi, true, {CB_K0, CB_BIAS, CB_SELECTED, CB_SCALE}));

    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

}  // namespace

ProgramDescriptor router_scores_descriptor(
    const MoeRouterScoresDeviceOperation::operation_attributes_t& op,
    const MoeRouterScoresDeviceOperation::tensor_args_t& t,
    MoeRouterScoresDeviceOperation::tensor_return_value_t& out,
    CoreCoord grid_size) {
    if (op.top_k > 0) {
        return router_fused_descriptor(op, t, std::get<0>(out), grid_size);
    }
    ProgramDescriptor desc;
    const Grid grid = compute_grid(t.x, grid_size);
    const auto& xs = t.x.padded_shape();
    const uint32_t heads = xs[0], row_tiles = xs[1] / TILE_DIM, d_tiles = xs[2] / TILE_DIM;
    const uint32_t expert_tiles = t.gate.logical_shape()[-1] / TILE_DIM;
    constexpr uint32_t NG = moe_router::kGatePieces, NX = moe_router::kXPieces;

    // Expert tiles per unit: the most (up to 4: scores and biased scores fill the 8 fp32 dest tiles) whose gate
    // pieces stay resident in L1 while the core runs that group's rows.
    const auto footprint = [&](uint64_t group_tiles) -> uint64_t {
        return d_tiles * (2ull + NG * group_tiles + NX) * BF16_TILE + 4ull * group_tiles * FP32_TILE +
               group_tiles * FP32_TILE + 2ull * FP32_TILE + 3ull * BF16_TILE;
    };
    uint32_t group_tiles = 4;
    while (group_tiles > 1 && (expert_tiles % group_tiles != 0 || footprint(group_tiles) > l1_budget(t.x))) {
        group_tiles /= 2;
    }
    TT_FATAL(
        footprint(group_tiles) <= l1_budget(t.x),
        "moe_router: d {} is too large for one expert tile's gate pieces in a core's L1",
        xs[2]);
    const uint32_t num_units = heads * (expert_tiles / group_tiles) * row_tiles;

    enum : uint32_t { CB_X, CB_K0, CB_GATE, CB_PIECES, CB_BIAS, CB_ABSMAX, CB_SCALER, CB_SCORES = 16, CB_BIASED };
    add_cb(desc, grid.cores, CB_X, 2 * d_tiles, tt::DataFormat::Float16_b, BF16_TILE);
    add_cb(desc, grid.cores, CB_K0, 2, tt::DataFormat::Float32, FP32_TILE);
    add_cb(desc, grid.cores, CB_GATE, NG * d_tiles * group_tiles, tt::DataFormat::Float16_b, BF16_TILE);
    add_cb(desc, grid.cores, CB_PIECES, NX * d_tiles, tt::DataFormat::Float16_b, BF16_TILE);
    add_cb(desc, grid.cores, CB_BIAS, group_tiles, tt::DataFormat::Float32, FP32_TILE);
    add_cb(desc, grid.cores, CB_ABSMAX, 2, tt::DataFormat::Float16_b, BF16_TILE);
    add_cb(desc, grid.cores, CB_SCALER, 1, tt::DataFormat::Float16_b, BF16_TILE);
    add_cb(desc, grid.cores, CB_SCORES, 2 * group_tiles, tt::DataFormat::Float32, FP32_TILE);
    add_cb(desc, grid.cores, CB_BIASED, 2 * group_tiles, tt::DataFormat::Float32, FP32_TILE);

    const KernelDescriptor::NamedCompileTimeArgs named = {
        {"cb_x", CB_X},
        {"cb_k0", CB_K0},
        {"cb_gate", CB_GATE},
        {"cb_pieces", CB_PIECES},
        {"cb_bias", CB_BIAS},
        {"cb_absmax", CB_ABSMAX},
        {"cb_scaler", CB_SCALER},
        {"cb_scores", CB_SCORES},
        {"cb_biased", CB_BIASED},
        {"d_tiles", d_tiles},
        {"expert_tiles", expert_tiles},
        {"group_tiles", group_tiles},
        {"row_tiles", row_tiles},
        {"num_units", num_units},
        {"num_cores", grid.num_cores},
        {"grid_y", grid.grid_y},
        {"apply_sigmoid", op.apply_sigmoid ? 1u : 0u},
        // (the fused router's selection: unused here)
        {"fused", 0u},
        {"sem_reserved", 0u},
        {"sem_selected", 0u},
        {"cb_selected", CB_SCORES},
        {"cb_staging", CB_SCORES},
        {"ids_offset", 0u},
        {"score_buffers", 1u},
        {"top_k", 1u},
        {"num_experts", 1u},
        {"rows_per_head", 1u},
    };
    auto& [scores, biased] = out;

    auto reader = kernel("reader_moe_router_scores.cpp", grid, named, ReaderConfigDescriptor{});
    for (auto* b : {t.x.buffer(), t.gate.buffer(), t.bias.buffer()}) {
        TensorAccessorArgs(b).append_to(reader.compile_time_args);
    }
    reader.emplace_common_runtime_args({t.x.buffer(), t.gate.buffer(), t.bias.buffer()});

    auto writer = kernel("writer_moe_router_scores.cpp", grid, named, WriterConfigDescriptor{});
    for (auto* b : {scores.buffer(), biased.buffer()}) {
        TensorAccessorArgs(b).append_to(writer.compile_time_args);
    }
    writer.emplace_common_runtime_args({scores.buffer(), biased.buffer()});

    // full sync: the split needs 2 + kXPieces fp32 dest tiles at once
    auto compute = kernel(
        "compute_moe_router_scores.cpp", grid, named, compute_config(MathFidelity::LoFi, true, {CB_K0, CB_BIAS}));

    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

void MoeRouterTopkDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& op, const tensor_args_t& t) {
    validate_device("scores", t.scores);
    TT_FATAL(
        t.scores.layout() == Layout::TILE && t.scores.dtype() == DataType::FLOAT32 &&
            t.scores.padded_shape().rank() == 3,
        "scores must be TILE_DIM FLOAT32 [heads, tokens, experts]");
    validate_device("selected", t.selected);
    const auto& ss = t.scores.padded_shape();
    const auto& is = t.selected.padded_shape();
    TT_FATAL(
        t.selected.layout() == Layout::TILE && t.selected.dtype() == DataType::UINT32 && is.rank() == 3 &&
            is[0] == ss[0] && is[1] == ss[1] && is[2] == TILE_DIM && t.selected.logical_shape()[-1] == op.top_k + 1,
        "selected must be ttnn.topk's UINT32 TILE ids [heads, tokens, top_k + 1], got {} {} {}",
        t.selected.layout(),
        t.selected.dtype(),
        t.selected.logical_shape());
    TT_FATAL(
        t.selected_values.layout() == Layout::TILE && t.selected_values.dtype() == DataType::FLOAT32 &&
            t.selected_values.padded_shape() == is,
        "selected_values must be ttnn.topk's FLOAT32 TILE values, the shape of the ids");
    validate_device("biased_scores", t.biased_scores);
    TT_FATAL(
        t.biased_scores.dtype() == DataType::FLOAT32 && t.biased_scores.layout() == Layout::TILE &&
            t.biased_scores.padded_shape() == ss,
        "biased_scores must be FLOAT32 TILE, the shape of the scores");
    const uint32_t experts = t.scores.logical_shape()[-1];
    TT_FATAL(
        op.top_k < experts, "n_activated_experts ({}) must be below the number of experts ({})", op.top_k, experts);
    TT_FATAL(
        t.scores.logical_shape()[0] * experts < 0xFFFF,
        "the routing holds 16-bit ids: heads x experts ({} x {}) must be below 65535",
        t.scores.logical_shape()[0],
        experts);
    TT_FATAL(
        op.top_k > 0 && op.top_k <= std::min(MAX_TOP_K, experts),
        "n_activated_experts ({}) must be in [1, min({}, experts {})]",
        op.top_k,
        MAX_TOP_K,
        experts);
}

MoeRouterTopkDeviceOperation::spec_return_value_t MoeRouterTopkDeviceOperation::compute_output_specs(
    const operation_attributes_t& op, const tensor_args_t& t) {
    return tiles_spec(ttnn::Shape({t.scores.logical_shape()[0], op.rows_per_head, 3 * op.top_k}), DataType::UINT16);
}

MoeRouterTopkDeviceOperation::tensor_return_value_t MoeRouterTopkDeviceOperation::create_output_tensors(
    const operation_attributes_t& op, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(op, t), t.scores.device());
}

ProgramDescriptor MoeRouterTopkDeviceOperation::create_descriptor(
    const operation_attributes_t& op, const tensor_args_t& t, tensor_return_value_t& routing) {
    ProgramDescriptor desc;
    const Grid grid = compute_grid(t.scores);
    const auto& ss = t.scores.padded_shape();
    const uint32_t experts = t.scores.logical_shape()[-1];
    const uint32_t row_tiles = ss[1] / TILE_DIM;
    const uint32_t num_units = 2 * ss[0] * row_tiles;  // half row tiles, alternately on the reader and the writer

    enum : uint32_t { CB_TILES, CB_SELECTED, CB_IDS, CB_EXP, CB_SCALE, CB_ROWS, CB_SELECTED_ODD, CB_WEIGHTS = 16 };
    const uint32_t ids_bytes = TILE_DIM / 2 * ROW_STRIDE;
    // per data-movement RISC: a unit's half tiles of scores and biased scores (2 x 2 KB per expert tile)
    // per RISC: scores, ttnn.topk's ids and values, biased scores (moe_router_topk_select.hpp)
    add_cb(desc, grid.cores, CB_TILES, 2 * experts / TILE_DIM + 1, tt::DataFormat::Float32, FP32_TILE);
    add_cb(desc, grid.cores, CB_SELECTED, 2 * op.top_k, tt::DataFormat::Float32, FP32_TILE);
    add_cb(desc, grid.cores, CB_SELECTED_ODD, op.top_k, tt::DataFormat::Float32, FP32_TILE);
    add_cb(desc, grid.cores, CB_IDS, 2, tt::DataFormat::UInt32, ids_bytes);
    add_cb(desc, grid.cores, CB_EXP, op.top_k, tt::DataFormat::Float32, FP32_TILE);
    add_cb(desc, grid.cores, CB_SCALE, 2, tt::DataFormat::Float32, FP32_TILE);
    // the writer's: the output staging (2 KB), then its own units' ids
    add_cb(desc, grid.cores, CB_ROWS, 1, tt::DataFormat::UInt32, FP32_TILE);
    add_cb(desc, grid.cores, CB_WEIGHTS, 2 * op.top_k, tt::DataFormat::Float32, FP32_TILE);

    const KernelDescriptor::NamedCompileTimeArgs named = {
        {"cb_tiles", CB_TILES},
        {"cb_selected", CB_SELECTED},
        {"cb_selected_odd", CB_SELECTED_ODD},
        {"cb_ids", CB_IDS},
        {"cb_exp", CB_EXP},
        {"cb_scale", CB_SCALE},
        {"cb_rows", CB_ROWS},
        {"cb_weights", CB_WEIGHTS},
        {"num_experts", experts},
        {"top_k", op.top_k},
        {"row_tiles", row_tiles},
        {"rows_per_head", op.rows_per_head},
        {"num_units", num_units},
        {"num_cores", grid.num_cores},
        {"grid_y", grid.grid_y},
        {"ids_row_words", ROW_STRIDE / 4},
        {"route_scale_bits", std::bit_cast<uint32_t>(op.route_scale)},
        {"softmax", op.softmax ? 1u : 0u},
    };

    auto reader = kernel("reader_moe_router_topk.cpp", grid, named, ReaderConfigDescriptor{});
    for (auto* b : {t.scores.buffer(), t.selected.buffer(), t.selected_values.buffer(), t.biased_scores.buffer()}) {
        TensorAccessorArgs(b).append_to(reader.compile_time_args);
    }
    reader.emplace_common_runtime_args(
        {t.scores.buffer(), t.selected.buffer(), t.selected_values.buffer(), t.biased_scores.buffer()});

    auto writer = kernel("writer_moe_router_topk.cpp", grid, named, WriterConfigDescriptor{});
    for (auto* b :
         {t.scores.buffer(),
          t.selected.buffer(),
          t.selected_values.buffer(),
          t.biased_scores.buffer(),
          routing.buffer()}) {
        TensorAccessorArgs(b).append_to(writer.compile_time_args);
    }
    writer.emplace_common_runtime_args(
        {t.scores.buffer(),
         t.selected.buffer(),
         t.selected_values.buffer(),
         t.biased_scores.buffer(),
         routing.buffer()});

    auto compute = kernel(
        "compute_moe_router_topk.cpp",
        grid,
        named,
        compute_config(MathFidelity::HiFi4, false, {CB_SELECTED, CB_SELECTED_ODD, CB_EXP, CB_SCALE}));

    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

namespace {

constexpr uint32_t INDEX_BATCH_ROWS = 32;
constexpr uint32_t GATHER_ENTRIES = 1024;  // x_row_index entries written per NoC write (a multiple of 16)
constexpr uint32_t REGION_ALIGN = 16;      // region offsets: 64-byte aligned x_row_index writes

uint32_t index_rows(const Tensor& indices) {
    return static_cast<uint32_t>(indices.logical_shape().volume() / indices.logical_shape()[-1]);
}

// k: a third of the routing's width (ids, then the weights' two halves)
uint32_t index_top_k(const Tensor& indices) { return indices.logical_shape()[-1] / 3; }

uint32_t x_row_index_entries(uint32_t rows, uint32_t top_k, uint32_t local) {
    return tt::round_up(rows * top_k, REGION_ALIGN) + REGION_ALIGN * local;
}

}  // namespace

void MoeRoutingIndexDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& op, const tensor_args_t& t) {
    validate_routing("indices", t.indices);
    validate_rows("global_expert_idx_table", t.global_expert_idx_table, DataType::UINT32);
    const uint32_t top_k = index_top_k(t.indices);
    TT_FATAL(top_k > 0 && top_k <= MAX_TOP_K, "indices' last dim (top-k {}) must be in [1, {}]", top_k, MAX_TOP_K);
    TT_FATAL(
        static_cast<uint64_t>(t.global_expert_idx_table.logical_shape()[-1]) ==
            t.global_expert_idx_table.logical_shape().volume(),
        "global_expert_idx_table must be a single row");
    TT_FATAL(op.num_experts > 0 && op.num_experts < 0xFFFF, "num_experts ({}) must be in [1, 65535)", op.num_experts);
    TT_FATAL(
        t.global_expert_idx_table.logical_shape()[-1] < 0xFFFF, "global_expert_idx_table has too many local experts");
    if (op.ring_size > 1) {
        TT_FATAL(op.ring_size <= 32, "ring_size ({}) must be at most 32", op.ring_size);
        TT_FATAL(op.experts_per_device > 0, "ring balancing needs experts_per_device");
    }
}

MoeRoutingIndexDeviceOperation::spec_return_value_t MoeRoutingIndexDeviceOperation::compute_output_specs(
    const operation_attributes_t& op, const tensor_args_t& t) {
    const uint32_t top_k = index_top_k(t.indices);
    const uint32_t entries =
        x_row_index_entries(index_rows(t.indices), top_k, t.global_expert_idx_table.logical_shape()[-1]);
    ttnn::Shape cri_shape = t.indices.logical_shape();
    cri_shape[-1] = top_k;
    // combine_row_index is tiled like the routing, written and read a tile face at a time
    return {
        rows_spec(ttnn::Shape({1, op.num_experts}), DataType::UINT32),
        rows_spec(ttnn::Shape({1, op.num_experts}), DataType::UINT32),
        rows_spec(ttnn::Shape({1, entries}), DataType::UINT32),
        tiles_spec(cri_shape, DataType::UINT32)};
}

MoeRoutingIndexDeviceOperation::tensor_return_value_t MoeRoutingIndexDeviceOperation::create_output_tensors(
    const operation_attributes_t& op, const tensor_args_t& t) {
    const auto [counts, offsets, x_row_index, combine_row_index] = compute_output_specs(op, t);
    auto* device = t.indices.device();
    return {
        create_device_tensor(counts, device),
        create_device_tensor(offsets, device),
        create_device_tensor(x_row_index, device),
        create_device_tensor(combine_row_index, device)};
}

ProgramDescriptor MoeRoutingIndexDeviceOperation::create_descriptor(
    const operation_attributes_t& op, const tensor_args_t& t, tensor_return_value_t& out) {
    return routing_index_descriptor(op, t, out, t.indices.device()->compute_with_storage_grid_size());
}

ProgramDescriptor routing_index_descriptor(
    const MoeRoutingIndexDeviceOperation::operation_attributes_t& op,
    const MoeRoutingIndexDeviceOperation::tensor_args_t& t,
    MoeRoutingIndexDeviceOperation::tensor_return_value_t& out,
    CoreCoord grid_size) {
    ProgramDescriptor desc;
    const Grid grid = compute_grid(t.indices, grid_size);
    auto& [counts, offsets, x_row_index, combine_row_index] = out;
    const uint32_t top_k = index_top_k(t.indices);
    const uint32_t rows = index_rows(t.indices);
    const uint32_t local = t.global_expert_idx_table.logical_shape()[-1];
    const uint32_t experts = op.num_experts;
    const uint32_t ring = std::max(op.ring_size, 1u);
    // one chunk of rows per worker (both data-movement RISCs of each core); whole tiles per head: tile-aligned chunks,
    // so the kernel reads and writes each batch of 32 rows as two faces
    const uint32_t workers = 2 * grid.num_cores;
    const bool ids_faces = t.indices.logical_shape()[-2] % TILE_DIM == 0;
    const uint32_t chunk_rows =
        ids_faces ? tt::round_up(tt::div_up(rows, workers), TILE_DIM) : tt::div_up(rows, workers);
    const uint32_t num_chunks = tt::div_up(rows, chunk_rows);
    TT_FATAL(chunk_rows < 0x10000, "moe_routing_index: {} rows are too many for the scan's uint16 row offsets", rows);
    const uint32_t count_row_words = tt::round_up(local + (ring > 1 ? ring : 0), 4);

    // scratch layout per worker, every region 64-byte aligned
    uint32_t bytes = 0;
    const auto region = [&](uint64_t size) {
        const uint32_t at = bytes;
        bytes += tt::round_up(static_cast<uint32_t>(size), 64);
        return at;
    };
    const uint32_t counts_stride = tt::round_up(experts * 4, 64);
    const uint32_t list_bytes = chunk_rows * top_k * 2 + 64;
    const uint32_t o_counts = region(count_row_words * 4);
    const uint32_t o_starts = region(tt::round_up(local, 4) * 4);
    const uint32_t o_lists = region(list_bytes);
    const uint32_t o_before = region(count_row_words * 4);
    const uint32_t o_total = region(count_row_words * 4);
    const uint32_t o_pslot = region(chunk_rows * top_k * 2);
    const uint32_t o_map = region(experts * 2);
    const uint32_t o_table = region(local * 4);
    const uint32_t o_out_rows = region(INDEX_BATCH_ROWS * ROW_STRIDE);
    const uint32_t o_column = region(num_chunks * 32ull + 16);
    const uint32_t o_slots = region(4ull * local * 4);
    const uint32_t o_gather_in = region(list_bytes);
    const uint32_t o_gather_out = region(GATHER_ENTRIES * 4);
    const uint32_t o_experts = region(2ull * counts_stride);
    // the ids: the whole chunk at once if it fits, else batches of a multiple of 32 rows
    const uint64_t per_worker = l1_budget(t.indices) / 2;
    const uint32_t chunk_batch = tt::round_up(chunk_rows, INDEX_BATCH_ROWS);
    const uint32_t fit = bytes + INDEX_BATCH_ROWS * ROW_STRIDE <= per_worker
                             ? static_cast<uint32_t>((per_worker - bytes) / (INDEX_BATCH_ROWS * ROW_STRIDE))
                             : 0;
    const uint32_t ids_batch_rows = std::min(chunk_batch, fit * INDEX_BATCH_ROWS);
    const uint32_t o_ids = region(static_cast<uint64_t>(std::max(ids_batch_rows, INDEX_BATCH_ROWS)) * ROW_STRIDE);
    TT_FATAL(
        ids_batch_rows > 0 && bytes <= per_worker,
        "moe_routing_index: the scan needs {} B of L1 per worker ({} rows, {} local experts, {} experts), more than {}",
        bytes,
        rows,
        local,
        experts,
        per_worker);

    constexpr uint32_t CB_SCRATCH = 0, SEM_ARRIVE = 0, SEM_GO = 1;
    add_cb(desc, grid.cores, CB_SCRATCH, 1, tt::DataFormat::UInt32, 2 * bytes);
    for (uint32_t id : {SEM_ARRIVE, SEM_GO}) {
        desc.semaphores.push_back(SemaphoreDescriptor{
            .id = id, .core_type = tt::CoreType::WORKER, .core_ranges = grid.cores, .initial_value = 0});
    }

    KernelDescriptor::NamedCompileTimeArgs named = {
        {"cb_scratch", CB_SCRATCH},
        {"num_rows", rows},
        {"top_k", top_k},
        {"num_local", local},
        {"num_experts", experts},
        {"ring_size", ring},
        {"experts_per_device", std::max(op.experts_per_device, 1u)},
        {"num_cores", grid.num_cores},
        {"grid_y", grid.grid_y},
        {"chunk_rows", chunk_rows},
        {"num_chunks", num_chunks},
        {"count_row_words", count_row_words},
        {"ids_batch_rows", ids_batch_rows},
        {"row_stride", ROW_STRIDE},
        {"x_row_index_entries", static_cast<uint32_t>(x_row_index.logical_shape()[-1])},
        {"gather_entries", GATHER_ENTRIES},
        {"gather_in_bytes", list_bytes},
        {"scratch_bytes", bytes},
        {"o_counts", o_counts},
        {"o_starts", o_starts},
        {"o_lists", o_lists},
        {"o_before", o_before},
        {"o_total", o_total},
        {"o_pslot", o_pslot},
        {"o_map", o_map},
        {"o_table", o_table},
        {"o_ids", o_ids},
        {"o_out_rows", o_out_rows},
        {"o_column", o_column},
        {"o_slots", o_slots},
        {"o_gather_in", o_gather_in},
        {"o_gather_out", o_gather_out},
        {"o_experts", o_experts},
        {"sem_arrive", SEM_ARRIVE},
        {"sem_go", SEM_GO},
        {"counts_stride", counts_stride},
        {"ids_page_bytes", static_cast<uint32_t>(t.indices.buffer()->aligned_page_size())},
        {"ids_rows", static_cast<uint32_t>(t.indices.logical_shape()[-2])},
        {"cri_page_bytes", static_cast<uint32_t>(combine_row_index.buffer()->aligned_page_size())},
        {"risc", 0u},
    };

    std::vector<Buffer*> buffers = {
        t.indices.buffer(),
        t.global_expert_idx_table.buffer(),
        counts.buffer(),
        offsets.buffer(),
        x_row_index.buffer(),
        combine_row_index.buffer()};
    KernelDescriptor::RTArgList args;
    for (auto* b : buffers) {
        args.push_back(b);
    }
    // core c (logical x * grid_y + y): its NoC coordinates, for the barriers and the reads of its L1
    auto* device = t.indices.device();
    for (uint32_t x = 0; x < grid_size.x; ++x) {
        for (uint32_t y = 0; y < grid_size.y; ++y) {
            const auto core = device->worker_core_from_logical_core(CoreCoord{x, y});
            args.push_back(static_cast<uint32_t>(core.x | (core.y << 16)));
        }
    }
    for (uint32_t risc = 0; risc < 2; ++risc) {
        named.back().second = risc;
        auto index = risc == 0 ? kernel("moe_routing_index.cpp", grid, named, ReaderConfigDescriptor{})
                               : kernel("moe_routing_index.cpp", grid, named, WriterConfigDescriptor{});
        for (auto* b : buffers) {
            TensorAccessorArgs(b).append_to(index.compile_time_args);
        }
        index.emplace_common_runtime_args(args);
        desc.kernels.push_back(std::move(index));
    }
    return desc;
}

void MoeRoutedCombineDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& op, const tensor_args_t& t) {
    const auto& y = t.expert_output;
    validate_rows("expert_output", y, DataType::BFLOAT16);
    const uint32_t d = y.logical_shape()[-1];
    TT_FATAL(d % TILE_DIM == 0, "d ({}) must be a multiple of {}", d, TILE_DIM);
    TT_FATAL(y.logical_shape().volume() / d < (1u << 28), "too many expert-output rows");
    validate_device("combine_row_index", t.combine_row_index);
    TT_FATAL(
        t.combine_row_index.layout() == Layout::TILE && t.combine_row_index.dtype() == DataType::UINT32,
        "combine_row_index must be moe_routing_index's UINT32 TILE tensor");
    validate_routing("weights", t.weights);
    const uint32_t weights_k = t.weights.logical_shape()[-1] / 3;
    const uint32_t cri_k = t.combine_row_index.logical_shape()[-1];
    TT_FATAL(
        weights_k == cri_k && t.weights.logical_shape().volume() / t.weights.logical_shape()[-1] ==
                                  t.combine_row_index.logical_shape().volume() / cri_k,
        "weights {} and combine_row_index {} must have the same rows and top-k",
        t.weights.logical_shape(),
        t.combine_row_index.logical_shape());
    const uint32_t top_k = t.combine_row_index.logical_shape()[-1];
    TT_FATAL(top_k > 0 && top_k <= MAX_TOP_K, "top-k ({}) must be in [1, {}]", top_k, MAX_TOP_K);
    TT_FATAL(
        op.output_dtype == DataType::BFLOAT16 || op.output_dtype == DataType::FLOAT32,
        "output dtype must be BFLOAT16 or FLOAT32");
}

MoeRoutedCombineDeviceOperation::spec_return_value_t MoeRoutedCombineDeviceOperation::compute_output_specs(
    const operation_attributes_t& op, const tensor_args_t& t) {
    const uint32_t top_k = t.combine_row_index.logical_shape()[-1];
    const uint32_t rows = t.combine_row_index.logical_shape().volume() / top_k;
    return tiles_spec(ttnn::Shape({rows, t.expert_output.logical_shape()[-1]}), op.output_dtype);
}

MoeRoutedCombineDeviceOperation::tensor_return_value_t MoeRoutedCombineDeviceOperation::create_output_tensors(
    const operation_attributes_t& op, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(op, t), t.combine_row_index.device());
}

ProgramDescriptor MoeRoutedCombineDeviceOperation::create_descriptor(
    const operation_attributes_t& op, const tensor_args_t& t, tensor_return_value_t& out) {
    return routed_combine_descriptor(op, t, out, t.combine_row_index.device()->compute_with_storage_grid_size());
}

ProgramDescriptor routed_combine_descriptor(
    const MoeRoutedCombineDeviceOperation::operation_attributes_t& op,
    const MoeRoutedCombineDeviceOperation::tensor_args_t& t,
    Tensor& out,
    CoreCoord grid_size,
    uint32_t num_batches,
    const std::optional<CombineSignal>& signal) {
    ProgramDescriptor desc;
    const Grid grid = compute_grid(t.combine_row_index, grid_size);
    const auto& y = t.expert_output;
    const uint32_t d = y.logical_shape()[-1];
    const uint32_t d_tiles = d / TILE_DIM;
    const uint32_t expert_rows = y.logical_shape().volume() / d;
    const uint32_t top_k = t.combine_row_index.logical_shape()[-1];
    const uint32_t rows = t.combine_row_index.logical_shape().volume() / top_k;
    const tt::DataFormat out_format = datatype_to_dataformat_converter(op.output_dtype);
    const uint32_t out_tile_bytes = tt::tile_size(out_format);

    constexpr uint32_t MAX_BLOCK_TILES = 8;  // output tiles per acquire (fp32 dest, full sync)
    constexpr uint32_t ZERO_BYTES = TILE_DIM * MAX_BLOCK_TILES * TILE_DIM * 2;  // >= 32 rows of a column block
    uint32_t bytes = 0;
    const auto region = [&](uint32_t size) {
        const uint32_t at = bytes;
        bytes += tt::round_up(size, 64);
        return at;
    };
    const uint32_t routing_column_tiles = tt::div_up(3 * top_k, TILE_DIM);
    // routing tiles a 32-token unit touches: heads of weights_rows (T) rows each, padded to whole tiles
    const uint32_t routing_t = t.weights.logical_shape()[-2];
    const uint32_t routing_tiles = routing_t % TILE_DIM == 0 ? 1
                                   : routing_t > TILE_DIM    ? 3
                                                          : std::min(TILE_DIM, tt::div_up(TILE_DIM - 1, routing_t) + 1);
    // two routing buffers (the reader reads a tile's routing two tiles ahead), each: 32 index rows, routing tiles
    const uint32_t route_bytes = TILE_DIM * ROW_STRIDE + routing_tiles * routing_column_tiles * BF16_TILE;
    const uint32_t o_index = region(2 * route_bytes);
    const uint32_t o_weight = o_index + TILE_DIM * ROW_STRIDE;
    // per pair of a tile: its row, its W entry per W half (uint32 each) and its token / choice (uint16)
    const uint32_t o_pairs = region(TILE_DIM * top_k * (3 * 4 + 2));
    const uint32_t o_zero = region(ZERO_BYTES);
    const uint32_t scratch_bytes = bytes;

    // Output tiles per column block: up to 8, fewer if the K tiles' rows do not fit. The weight matrices: per pair
    // tile (top_k at most) one fp32 tile, double-buffered.
    const uint32_t row_chunks = std::min(top_k, 4u);  // K tiles of rows the reader may run ahead
    const bool step_order = signal.has_value();
    const uint32_t progress_bytes = step_order ? grid.num_cores * 16 : 0;  // the master's progress slots
    const auto footprint = [&](uint64_t block_tiles) -> uint64_t {
        return (2ull * row_chunks + top_k) * block_tiles * BF16_TILE + 2ull * top_k * FP32_TILE +
               2ull * block_tiles * out_tile_bytes + scratch_bytes + progress_bytes + 128;
    };
    uint32_t block_tiles = MAX_BLOCK_TILES;
    while (block_tiles > 1 && (d_tiles % block_tiles != 0 || footprint(block_tiles) > l1_budget(y))) {
        --block_tiles;
    }
    TT_FATAL(footprint(block_tiles) <= l1_budget(y), "moe_routed_combine: top-k {} does not fit in a core's L1", top_k);

    enum : uint32_t { CB_ROWS, CB_WEIGHTS, CB_META, CB_SCRATCH, CB_Y, CB_PROGRESS, CB_OUT = 16 };
    add_cb(desc, grid.cores, CB_ROWS, 2 * row_chunks * block_tiles, tt::DataFormat::Float16_b, BF16_TILE);
    add_cb(desc, grid.cores, CB_WEIGHTS, 2 * top_k, tt::DataFormat::Float32, FP32_TILE);
    add_cb(desc, grid.cores, CB_META, 2, tt::DataFormat::UInt32, 64);
    add_cb(desc, grid.cores, CB_SCRATCH, 1, tt::DataFormat::UInt32, scratch_bytes);
    add_cb(desc, grid.cores, CB_Y, top_k * block_tiles, tt::DataFormat::Float16_b, BF16_TILE);
    add_cb(desc, grid.cores, CB_OUT, 2 * block_tiles, out_format, out_tile_bytes);
    if (step_order) {
        add_cb(desc, grid.cores, CB_PROGRESS, 1, tt::DataFormat::UInt32, progress_bytes);
    }

    const uint32_t num_units = tt::div_up(rows, TILE_DIM);
    TT_FATAL(
        !step_order || (signal->ring_size >= 2 && signal->ring_size % 2 == 0 && num_batches > 0 &&
                        rows % (num_batches * signal->ring_size * TILE_DIM) == 0),
        "moe_routed_combine: step order needs an even ring and {} rows in {} batches of whole tiles per ring position",
        rows,
        num_batches);
    TT_FATAL(
        num_batches == 1 || (num_batches > 0 && rows % (num_batches * TILE_DIM) == 0),
        "moe_routed_combine: {} rows do not split into {} batches of whole tiles",
        rows,
        num_batches);
    // the master's release of the combine cores once it has zeroed its progress slots
    const uint32_t sem_release =
        signal.has_value() ? ttnn::experimental::ccl::add_semaphore_descriptor(desc, grid.cores) : 0;
    const KernelDescriptor::NamedCompileTimeArgs named = {
        {"num_batches", num_batches},
        {"sem_release", sem_release},
        {"rs_sem", signal.has_value() ? signal->semaphore : 0u},
        {"num_rs_cores", signal.has_value() ? static_cast<uint32_t>(signal->cores.size()) : 0u},
        {"step_order", step_order ? 1u : 0u},
        {"ring_size", step_order ? signal->ring_size : 2u},
        {"ring_index", step_order ? signal->ring_index : 0u},
        {"cb_progress", CB_PROGRESS},
        {"cb_rows", CB_ROWS},
        {"cb_weights", CB_WEIGHTS},
        {"cb_meta", CB_META},
        {"cb_scratch", CB_SCRATCH},
        {"cb_y", CB_Y},
        {"cb_out", CB_OUT},
        {"top_k", top_k},
        {"num_rows", rows},
        {"expert_rows", expert_rows},
        {"d_tiles", d_tiles},
        {"block_tiles", block_tiles},
        {"num_units", num_units},
        {"num_cores", grid.num_cores},
        {"grid_y", grid.grid_y},
        {"route_page_bytes", static_cast<uint32_t>(t.combine_row_index.buffer()->aligned_page_size())},
        {"index_rows", static_cast<uint32_t>(t.combine_row_index.logical_shape()[-2])},
        {"weights_page_bytes", static_cast<uint32_t>(t.weights.buffer()->aligned_page_size())},
        {"weights_rows", static_cast<uint32_t>(t.weights.logical_shape()[-2])},
        {"row_stride", ROW_STRIDE},
        {"o_index", o_index},
        {"o_weight", o_weight},
        {"route_bytes", route_bytes},
        {"o_pairs", o_pairs},
        {"o_zero", o_zero},
        {"zero_bytes", ZERO_BYTES},
        {"row_slots", 2 * row_chunks},
    };

    // EXPERIMENT (per process, not hashed): MOE_COMBINE_NOC=1 swaps the reader's and writer's NoCs on every core,
    // 2 on the first half of the grid rows only
    const char* noc_env = std::getenv("MOE_COMBINE_NOC");
    const uint32_t noc_mode = noc_env != nullptr ? static_cast<uint32_t>(std::atoi(noc_env)) : 0u;
    const auto add_data_movement = [&](const CoreRangeSet& cores, bool swap) {
        Grid g = grid;
        g.cores = cores;
        KernelDescriptor::ConfigDescriptor reader_config = ReaderConfigDescriptor{};
        KernelDescriptor::ConfigDescriptor writer_config = WriterConfigDescriptor{};
        if (swap) {
            reader_config = DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_0};
            writer_config = DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_1};
        }
        auto reader = kernel("reader_moe_routed_combine.cpp", g, named, reader_config);
        for (auto* b : {t.combine_row_index.buffer(), t.weights.buffer(), y.buffer()}) {
            TensorAccessorArgs(b).append_to(reader.compile_time_args);
        }
        reader.emplace_common_runtime_args({t.combine_row_index.buffer(), t.weights.buffer(), y.buffer()});

        auto writer = kernel("writer_moe_routed_combine.cpp", g, named, writer_config);
        TensorAccessorArgs(out.buffer()).append_to(writer.compile_time_args);
        KernelDescriptor::RTArgList writer_args;
        writer_args.push_back(out.buffer());
        if (signal.has_value()) {
            const auto noc_xy = [](CoreCoord c) { return static_cast<uint32_t>(c.x | (c.y << 16)); };
            writer_args.push_back(
                noc_xy(t.combine_row_index.device()->worker_core_from_logical_core(CoreCoord(0, 0))));
            for (const auto& core : signal->cores) {
                writer_args.push_back(noc_xy(core));
            }
            // the combine cores (the master releases them)
            for (const auto& range : grid.cores.ranges()) {
                for (const auto& core : grid_to_cores(range.start_coord, range.end_coord, true)) {
                    writer_args.push_back(noc_xy(t.combine_row_index.device()->worker_core_from_logical_core(core)));
                }
            }
        }
        writer.emplace_common_runtime_args(writer_args);
        desc.kernels.push_back(std::move(reader));
        desc.kernels.push_back(std::move(writer));
    };
    const uint32_t gx = grid.num_cores / grid.grid_y;
    if (noc_mode == 2 && grid.grid_y >= 2) {
        const uint32_t h = grid.grid_y / 2;
        add_data_movement(CoreRangeSet(CoreRange(CoreCoord(0, 0), CoreCoord(gx - 1, h - 1))), true);
        add_data_movement(CoreRangeSet(CoreRange(CoreCoord(0, h), CoreCoord(gx - 1, grid.grid_y - 1))), false);
    } else {
        add_data_movement(grid.cores, noc_mode == 1);
    }

    // the weights go to the matrix unit's source register (no fp32 unpack to dest)
    auto compute = kernel("compute_moe_routed_combine.cpp", grid, named, compute_config(MathFidelity::HiFi4, true, {}));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

}  // namespace

ProgramDescriptor router_scores_descriptor(
    const MoeRouterScoresDeviceOperation::operation_attributes_t& op,
    const MoeRouterScoresDeviceOperation::tensor_args_t& t,
    MoeRouterScoresDeviceOperation::tensor_return_value_t& out,
    CoreCoord grid_size) {
    if (op.top_k > 0) {
        return router_fused_descriptor(op, t, std::get<0>(out), grid_size);
    }
    ProgramDescriptor desc;
    const Grid grid = compute_grid(t.x, grid_size);
    const auto& xs = t.x.padded_shape();
    const uint32_t heads = xs[0], row_tiles = xs[1] / TILE_DIM, d_tiles = xs[2] / TILE_DIM;
    const uint32_t expert_tiles = t.gate.logical_shape()[-1] / TILE_DIM;
    constexpr uint32_t NG = moe_router::kGatePieces, NX = moe_router::kXPieces;

    // Expert tiles per unit: the most (up to 4: scores and biased scores fill the 8 fp32 dest tiles) whose gate
    // pieces stay resident in L1 while the core runs that group's rows.
    const auto footprint = [&](uint64_t group_tiles) -> uint64_t {
        return d_tiles * (2ull + NG * group_tiles + NX) * BF16_TILE + 4ull * group_tiles * FP32_TILE +
               group_tiles * FP32_TILE + 2ull * FP32_TILE + 3ull * BF16_TILE;
    };
    uint32_t group_tiles = 4;
    while (group_tiles > 1 && (expert_tiles % group_tiles != 0 || footprint(group_tiles) > l1_budget(t.x))) {
        group_tiles /= 2;
    }
    TT_FATAL(
        footprint(group_tiles) <= l1_budget(t.x),
        "moe_router: d {} is too large for one expert tile's gate pieces in a core's L1",
        xs[2]);
    const uint32_t num_units = heads * (expert_tiles / group_tiles) * row_tiles;

    enum : uint32_t { CB_X, CB_K0, CB_GATE, CB_PIECES, CB_BIAS, CB_ABSMAX, CB_SCALER, CB_SCORES = 16, CB_BIASED };
    add_cb(desc, grid.cores, CB_X, 2 * d_tiles, tt::DataFormat::Float16_b, BF16_TILE);
    add_cb(desc, grid.cores, CB_K0, 2, tt::DataFormat::Float32, FP32_TILE);
    add_cb(desc, grid.cores, CB_GATE, NG * d_tiles * group_tiles, tt::DataFormat::Float16_b, BF16_TILE);
    add_cb(desc, grid.cores, CB_PIECES, NX * d_tiles, tt::DataFormat::Float16_b, BF16_TILE);
    add_cb(desc, grid.cores, CB_BIAS, group_tiles, tt::DataFormat::Float32, FP32_TILE);
    add_cb(desc, grid.cores, CB_ABSMAX, 2, tt::DataFormat::Float16_b, BF16_TILE);
    add_cb(desc, grid.cores, CB_SCALER, 1, tt::DataFormat::Float16_b, BF16_TILE);
    add_cb(desc, grid.cores, CB_SCORES, 2 * group_tiles, tt::DataFormat::Float32, FP32_TILE);
    add_cb(desc, grid.cores, CB_BIASED, 2 * group_tiles, tt::DataFormat::Float32, FP32_TILE);

    const KernelDescriptor::NamedCompileTimeArgs named = {
        {"cb_x", CB_X},
        {"cb_k0", CB_K0},
        {"cb_gate", CB_GATE},
        {"cb_pieces", CB_PIECES},
        {"cb_bias", CB_BIAS},
        {"cb_absmax", CB_ABSMAX},
        {"cb_scaler", CB_SCALER},
        {"cb_scores", CB_SCORES},
        {"cb_biased", CB_BIASED},
        {"d_tiles", d_tiles},
        {"expert_tiles", expert_tiles},
        {"group_tiles", group_tiles},
        {"row_tiles", row_tiles},
        {"num_units", num_units},
        {"num_cores", grid.num_cores},
        {"grid_y", grid.grid_y},
        {"apply_sigmoid", op.apply_sigmoid ? 1u : 0u},
        // (the fused router's selection: unused here)
        {"fused", 0u},
        {"sem_reserved", 0u},
        {"sem_selected", 0u},
        {"cb_selected", CB_SCORES},
        {"cb_staging", CB_SCORES},
        {"ids_offset", 0u},
        {"score_buffers", 1u},
        {"top_k", 1u},
        {"num_experts", 1u},
        {"rows_per_head", 1u},
    };
    auto& [scores, biased] = out;

    auto reader = kernel("reader_moe_router_scores.cpp", grid, named, ReaderConfigDescriptor{});
    for (auto* b : {t.x.buffer(), t.gate.buffer(), t.bias.buffer()}) {
        TensorAccessorArgs(b).append_to(reader.compile_time_args);
    }
    reader.emplace_common_runtime_args({t.x.buffer(), t.gate.buffer(), t.bias.buffer()});

    auto writer = kernel("writer_moe_router_scores.cpp", grid, named, WriterConfigDescriptor{});
    for (auto* b : {scores.buffer(), biased.buffer()}) {
        TensorAccessorArgs(b).append_to(writer.compile_time_args);
    }
    writer.emplace_common_runtime_args({scores.buffer(), biased.buffer()});

    // full sync: the split needs 2 + kXPieces fp32 dest tiles at once
    auto compute = kernel(
        "compute_moe_router_scores.cpp", grid, named, compute_config(MathFidelity::LoFi, true, {CB_K0, CB_BIAS}));

    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

void MoeRouterTopkDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& op, const tensor_args_t& t) {
    validate_device("scores", t.scores);
    TT_FATAL(
        t.scores.layout() == Layout::TILE && t.scores.dtype() == DataType::FLOAT32 &&
            t.scores.padded_shape().rank() == 3,
        "scores must be TILE_DIM FLOAT32 [heads, tokens, experts]");
    validate_device("selected", t.selected);
    const auto& ss = t.scores.padded_shape();
    const auto& is = t.selected.padded_shape();
    TT_FATAL(
        t.selected.layout() == Layout::TILE && t.selected.dtype() == DataType::UINT32 && is.rank() == 3 &&
            is[0] == ss[0] && is[1] == ss[1] && is[2] == TILE_DIM && t.selected.logical_shape()[-1] == op.top_k + 1,
        "selected must be ttnn.topk's UINT32 TILE ids [heads, tokens, top_k + 1], got {} {} {}",
        t.selected.layout(),
        t.selected.dtype(),
        t.selected.logical_shape());
    TT_FATAL(
        t.selected_values.layout() == Layout::TILE && t.selected_values.dtype() == DataType::FLOAT32 &&
            t.selected_values.padded_shape() == is,
        "selected_values must be ttnn.topk's FLOAT32 TILE values, the shape of the ids");
    validate_device("biased_scores", t.biased_scores);
    TT_FATAL(
        t.biased_scores.dtype() == DataType::FLOAT32 && t.biased_scores.layout() == Layout::TILE &&
            t.biased_scores.padded_shape() == ss,
        "biased_scores must be FLOAT32 TILE, the shape of the scores");
    const uint32_t experts = t.scores.logical_shape()[-1];
    TT_FATAL(
        op.top_k < experts, "n_activated_experts ({}) must be below the number of experts ({})", op.top_k, experts);
    TT_FATAL(
        t.scores.logical_shape()[0] * experts < 0xFFFF,
        "the routing holds 16-bit ids: heads x experts ({} x {}) must be below 65535",
        t.scores.logical_shape()[0],
        experts);
    TT_FATAL(
        op.top_k > 0 && op.top_k <= std::min(MAX_TOP_K, experts),
        "n_activated_experts ({}) must be in [1, min({}, experts {})]",
        op.top_k,
        MAX_TOP_K,
        experts);
}

MoeRouterTopkDeviceOperation::spec_return_value_t MoeRouterTopkDeviceOperation::compute_output_specs(
    const operation_attributes_t& op, const tensor_args_t& t) {
    return tiles_spec(ttnn::Shape({t.scores.logical_shape()[0], op.rows_per_head, 3 * op.top_k}), DataType::UINT16);
}

MoeRouterTopkDeviceOperation::tensor_return_value_t MoeRouterTopkDeviceOperation::create_output_tensors(
    const operation_attributes_t& op, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(op, t), t.scores.device());
}

ProgramDescriptor MoeRouterTopkDeviceOperation::create_descriptor(
    const operation_attributes_t& op, const tensor_args_t& t, tensor_return_value_t& routing) {
    ProgramDescriptor desc;
    const Grid grid = compute_grid(t.scores);
    const auto& ss = t.scores.padded_shape();
    const uint32_t experts = t.scores.logical_shape()[-1];
    const uint32_t row_tiles = ss[1] / TILE_DIM;
    const uint32_t num_units = 2 * ss[0] * row_tiles;  // half row tiles, alternately on the reader and the writer

    enum : uint32_t { CB_TILES, CB_SELECTED, CB_IDS, CB_EXP, CB_SCALE, CB_ROWS, CB_SELECTED_ODD, CB_WEIGHTS = 16 };
    const uint32_t ids_bytes = TILE_DIM / 2 * ROW_STRIDE;
    // per data-movement RISC: a unit's half tiles of scores and biased scores (2 x 2 KB per expert tile)
    // per RISC: scores, ttnn.topk's ids and values, biased scores (moe_router_topk_select.hpp)
    add_cb(desc, grid.cores, CB_TILES, 2 * experts / TILE_DIM + 1, tt::DataFormat::Float32, FP32_TILE);
    add_cb(desc, grid.cores, CB_SELECTED, 2 * op.top_k, tt::DataFormat::Float32, FP32_TILE);
    add_cb(desc, grid.cores, CB_SELECTED_ODD, op.top_k, tt::DataFormat::Float32, FP32_TILE);
    add_cb(desc, grid.cores, CB_IDS, 2, tt::DataFormat::UInt32, ids_bytes);
    add_cb(desc, grid.cores, CB_EXP, op.top_k, tt::DataFormat::Float32, FP32_TILE);
    add_cb(desc, grid.cores, CB_SCALE, 2, tt::DataFormat::Float32, FP32_TILE);
    // the writer's: the output staging (2 KB), then its own units' ids
    add_cb(desc, grid.cores, CB_ROWS, 1, tt::DataFormat::UInt32, FP32_TILE);
    add_cb(desc, grid.cores, CB_WEIGHTS, 2 * op.top_k, tt::DataFormat::Float32, FP32_TILE);

    const KernelDescriptor::NamedCompileTimeArgs named = {
        {"cb_tiles", CB_TILES},
        {"cb_selected", CB_SELECTED},
        {"cb_selected_odd", CB_SELECTED_ODD},
        {"cb_ids", CB_IDS},
        {"cb_exp", CB_EXP},
        {"cb_scale", CB_SCALE},
        {"cb_rows", CB_ROWS},
        {"cb_weights", CB_WEIGHTS},
        {"num_experts", experts},
        {"top_k", op.top_k},
        {"row_tiles", row_tiles},
        {"rows_per_head", op.rows_per_head},
        {"num_units", num_units},
        {"num_cores", grid.num_cores},
        {"grid_y", grid.grid_y},
        {"ids_row_words", ROW_STRIDE / 4},
        {"route_scale_bits", std::bit_cast<uint32_t>(op.route_scale)},
        {"softmax", op.softmax ? 1u : 0u},
    };

    auto reader = kernel("reader_moe_router_topk.cpp", grid, named, ReaderConfigDescriptor{});
    for (auto* b : {t.scores.buffer(), t.selected.buffer(), t.selected_values.buffer(), t.biased_scores.buffer()}) {
        TensorAccessorArgs(b).append_to(reader.compile_time_args);
    }
    reader.emplace_common_runtime_args(
        {t.scores.buffer(), t.selected.buffer(), t.selected_values.buffer(), t.biased_scores.buffer()});

    auto writer = kernel("writer_moe_router_topk.cpp", grid, named, WriterConfigDescriptor{});
    for (auto* b :
         {t.scores.buffer(),
          t.selected.buffer(),
          t.selected_values.buffer(),
          t.biased_scores.buffer(),
          routing.buffer()}) {
        TensorAccessorArgs(b).append_to(writer.compile_time_args);
    }
    writer.emplace_common_runtime_args(
        {t.scores.buffer(),
         t.selected.buffer(),
         t.selected_values.buffer(),
         t.biased_scores.buffer(),
         routing.buffer()});

    auto compute = kernel(
        "compute_moe_router_topk.cpp",
        grid,
        named,
        compute_config(MathFidelity::HiFi4, false, {CB_SELECTED, CB_SELECTED_ODD, CB_EXP, CB_SCALE}));

    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

namespace {

constexpr uint32_t INDEX_BATCH_ROWS = 32;
constexpr uint32_t GATHER_ENTRIES = 1024;  // x_row_index entries written per NoC write (a multiple of 16)
constexpr uint32_t REGION_ALIGN = 16;      // region offsets: 64-byte aligned x_row_index writes

uint32_t index_rows(const Tensor& indices) {
    return static_cast<uint32_t>(indices.logical_shape().volume() / indices.logical_shape()[-1]);
}

// k: a third of the routing's width (ids, then the weights' two halves)
uint32_t index_top_k(const Tensor& indices) { return indices.logical_shape()[-1] / 3; }

uint32_t x_row_index_entries(uint32_t rows, uint32_t top_k, uint32_t local) {
    return tt::round_up(rows * top_k, REGION_ALIGN) + REGION_ALIGN * local;
}

}  // namespace

void MoeRoutingIndexDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& op, const tensor_args_t& t) {
    validate_routing("indices", t.indices);
    validate_rows("global_expert_idx_table", t.global_expert_idx_table, DataType::UINT32);
    const uint32_t top_k = index_top_k(t.indices);
    TT_FATAL(top_k > 0 && top_k <= MAX_TOP_K, "indices' last dim (top-k {}) must be in [1, {}]", top_k, MAX_TOP_K);
    TT_FATAL(
        static_cast<uint64_t>(t.global_expert_idx_table.logical_shape()[-1]) ==
            t.global_expert_idx_table.logical_shape().volume(),
        "global_expert_idx_table must be a single row");
    TT_FATAL(op.num_experts > 0 && op.num_experts < 0xFFFF, "num_experts ({}) must be in [1, 65535)", op.num_experts);
    TT_FATAL(
        t.global_expert_idx_table.logical_shape()[-1] < 0xFFFF, "global_expert_idx_table has too many local experts");
    if (op.ring_size > 1) {
        TT_FATAL(op.ring_size <= 32, "ring_size ({}) must be at most 32", op.ring_size);
        TT_FATAL(op.experts_per_device > 0, "ring balancing needs experts_per_device");
    }
}

MoeRoutingIndexDeviceOperation::spec_return_value_t MoeRoutingIndexDeviceOperation::compute_output_specs(
    const operation_attributes_t& op, const tensor_args_t& t) {
    const uint32_t top_k = index_top_k(t.indices);
    const uint32_t entries =
        x_row_index_entries(index_rows(t.indices), top_k, t.global_expert_idx_table.logical_shape()[-1]);
    ttnn::Shape cri_shape = t.indices.logical_shape();
    cri_shape[-1] = top_k;
    // combine_row_index is tiled like the routing, written and read a tile face at a time
    return {
        rows_spec(ttnn::Shape({1, op.num_experts}), DataType::UINT32),
        rows_spec(ttnn::Shape({1, op.num_experts}), DataType::UINT32),
        rows_spec(ttnn::Shape({1, entries}), DataType::UINT32),
        tiles_spec(cri_shape, DataType::UINT32)};
}

MoeRoutingIndexDeviceOperation::tensor_return_value_t MoeRoutingIndexDeviceOperation::create_output_tensors(
    const operation_attributes_t& op, const tensor_args_t& t) {
    const auto [counts, offsets, x_row_index, combine_row_index] = compute_output_specs(op, t);
    auto* device = t.indices.device();
    return {
        create_device_tensor(counts, device),
        create_device_tensor(offsets, device),
        create_device_tensor(x_row_index, device),
        create_device_tensor(combine_row_index, device)};
}

ProgramDescriptor MoeRoutingIndexDeviceOperation::create_descriptor(
    const operation_attributes_t& op, const tensor_args_t& t, tensor_return_value_t& out) {
    return routing_index_descriptor(op, t, out, t.indices.device()->compute_with_storage_grid_size());
}

ProgramDescriptor routing_index_descriptor(
    const MoeRoutingIndexDeviceOperation::operation_attributes_t& op,
    const MoeRoutingIndexDeviceOperation::tensor_args_t& t,
    MoeRoutingIndexDeviceOperation::tensor_return_value_t& out,
    CoreCoord grid_size) {
    ProgramDescriptor desc;
    const Grid grid = compute_grid(t.indices, grid_size);
    auto& [counts, offsets, x_row_index, combine_row_index] = out;
    const uint32_t top_k = index_top_k(t.indices);
    const uint32_t rows = index_rows(t.indices);
    const uint32_t local = t.global_expert_idx_table.logical_shape()[-1];
    const uint32_t experts = op.num_experts;
    const uint32_t ring = std::max(op.ring_size, 1u);
    // one chunk of rows per worker (both data-movement RISCs of each core); whole tiles per head: tile-aligned chunks,
    // so the kernel reads and writes each batch of 32 rows as two faces
    const uint32_t workers = 2 * grid.num_cores;
    const bool ids_faces = t.indices.logical_shape()[-2] % TILE_DIM == 0;
    const uint32_t chunk_rows =
        ids_faces ? tt::round_up(tt::div_up(rows, workers), TILE_DIM) : tt::div_up(rows, workers);
    const uint32_t num_chunks = tt::div_up(rows, chunk_rows);
    TT_FATAL(chunk_rows < 0x10000, "moe_routing_index: {} rows are too many for the scan's uint16 row offsets", rows);
    const uint32_t count_row_words = tt::round_up(local + (ring > 1 ? ring : 0), 4);

    // scratch layout per worker, every region 64-byte aligned
    uint32_t bytes = 0;
    const auto region = [&](uint64_t size) {
        const uint32_t at = bytes;
        bytes += tt::round_up(static_cast<uint32_t>(size), 64);
        return at;
    };
    const uint32_t counts_stride = tt::round_up(experts * 4, 64);
    const uint32_t list_bytes = chunk_rows * top_k * 2 + 64;
    const uint32_t o_counts = region(count_row_words * 4);
    const uint32_t o_starts = region(tt::round_up(local, 4) * 4);
    const uint32_t o_lists = region(list_bytes);
    const uint32_t o_before = region(count_row_words * 4);
    const uint32_t o_total = region(count_row_words * 4);
    const uint32_t o_pslot = region(chunk_rows * top_k * 2);
    const uint32_t o_map = region(experts * 2);
    const uint32_t o_table = region(local * 4);
    const uint32_t o_out_rows = region(INDEX_BATCH_ROWS * ROW_STRIDE);
    const uint32_t o_column = region(num_chunks * 32ull + 16);
    const uint32_t o_slots = region(4ull * local * 4);
    const uint32_t o_gather_in = region(list_bytes);
    const uint32_t o_gather_out = region(GATHER_ENTRIES * 4);
    const uint32_t o_experts = region(2ull * counts_stride);
    // the ids: the whole chunk at once if it fits, else batches of a multiple of 32 rows
    const uint64_t per_worker = l1_budget(t.indices) / 2;
    const uint32_t chunk_batch = tt::round_up(chunk_rows, INDEX_BATCH_ROWS);
    const uint32_t fit = bytes + INDEX_BATCH_ROWS * ROW_STRIDE <= per_worker
                             ? static_cast<uint32_t>((per_worker - bytes) / (INDEX_BATCH_ROWS * ROW_STRIDE))
                             : 0;
    const uint32_t ids_batch_rows = std::min(chunk_batch, fit * INDEX_BATCH_ROWS);
    const uint32_t o_ids = region(static_cast<uint64_t>(std::max(ids_batch_rows, INDEX_BATCH_ROWS)) * ROW_STRIDE);
    TT_FATAL(
        ids_batch_rows > 0 && bytes <= per_worker,
        "moe_routing_index: the scan needs {} B of L1 per worker ({} rows, {} local experts, {} experts), more than {}",
        bytes,
        rows,
        local,
        experts,
        per_worker);

    constexpr uint32_t CB_SCRATCH = 0, SEM_ARRIVE = 0, SEM_GO = 1;
    add_cb(desc, grid.cores, CB_SCRATCH, 1, tt::DataFormat::UInt32, 2 * bytes);
    for (uint32_t id : {SEM_ARRIVE, SEM_GO}) {
        desc.semaphores.push_back(SemaphoreDescriptor{
            .id = id, .core_type = tt::CoreType::WORKER, .core_ranges = grid.cores, .initial_value = 0});
    }

    KernelDescriptor::NamedCompileTimeArgs named = {
        {"cb_scratch", CB_SCRATCH},
        {"num_rows", rows},
        {"top_k", top_k},
        {"num_local", local},
        {"num_experts", experts},
        {"ring_size", ring},
        {"experts_per_device", std::max(op.experts_per_device, 1u)},
        {"num_cores", grid.num_cores},
        {"grid_y", grid.grid_y},
        {"chunk_rows", chunk_rows},
        {"num_chunks", num_chunks},
        {"count_row_words", count_row_words},
        {"ids_batch_rows", ids_batch_rows},
        {"row_stride", ROW_STRIDE},
        {"x_row_index_entries", static_cast<uint32_t>(x_row_index.logical_shape()[-1])},
        {"gather_entries", GATHER_ENTRIES},
        {"gather_in_bytes", list_bytes},
        {"scratch_bytes", bytes},
        {"o_counts", o_counts},
        {"o_starts", o_starts},
        {"o_lists", o_lists},
        {"o_before", o_before},
        {"o_total", o_total},
        {"o_pslot", o_pslot},
        {"o_map", o_map},
        {"o_table", o_table},
        {"o_ids", o_ids},
        {"o_out_rows", o_out_rows},
        {"o_column", o_column},
        {"o_slots", o_slots},
        {"o_gather_in", o_gather_in},
        {"o_gather_out", o_gather_out},
        {"o_experts", o_experts},
        {"sem_arrive", SEM_ARRIVE},
        {"sem_go", SEM_GO},
        {"counts_stride", counts_stride},
        {"ids_page_bytes", static_cast<uint32_t>(t.indices.buffer()->aligned_page_size())},
        {"ids_rows", static_cast<uint32_t>(t.indices.logical_shape()[-2])},
        {"cri_page_bytes", static_cast<uint32_t>(combine_row_index.buffer()->aligned_page_size())},
        {"risc", 0u},
    };

    std::vector<Buffer*> buffers = {
        t.indices.buffer(),
        t.global_expert_idx_table.buffer(),
        counts.buffer(),
        offsets.buffer(),
        x_row_index.buffer(),
        combine_row_index.buffer()};
    KernelDescriptor::RTArgList args;
    for (auto* b : buffers) {
        args.push_back(b);
    }
    // core c (logical x * grid_y + y): its NoC coordinates, for the barriers and the reads of its L1
    auto* device = t.indices.device();
    for (uint32_t x = 0; x < grid_size.x; ++x) {
        for (uint32_t y = 0; y < grid_size.y; ++y) {
            const auto core = device->worker_core_from_logical_core(CoreCoord{x, y});
            args.push_back(static_cast<uint32_t>(core.x | (core.y << 16)));
        }
    }
    for (uint32_t risc = 0; risc < 2; ++risc) {
        named.back().second = risc;
        auto index = risc == 0 ? kernel("moe_routing_index.cpp", grid, named, ReaderConfigDescriptor{})
                               : kernel("moe_routing_index.cpp", grid, named, WriterConfigDescriptor{});
        for (auto* b : buffers) {
            TensorAccessorArgs(b).append_to(index.compile_time_args);
        }
        index.emplace_common_runtime_args(args);
        desc.kernels.push_back(std::move(index));
    }
    return desc;
}

void MoeRoutedCombineDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& op, const tensor_args_t& t) {
    const auto& y = t.expert_output;
    validate_rows("expert_output", y, DataType::BFLOAT16);
    const uint32_t d = y.logical_shape()[-1];
    TT_FATAL(d % TILE_DIM == 0, "d ({}) must be a multiple of {}", d, TILE_DIM);
    TT_FATAL(y.logical_shape().volume() / d < (1u << 28), "too many expert-output rows");
    validate_device("combine_row_index", t.combine_row_index);
    TT_FATAL(
        t.combine_row_index.layout() == Layout::TILE && t.combine_row_index.dtype() == DataType::UINT32,
        "combine_row_index must be moe_routing_index's UINT32 TILE tensor");
    validate_routing("weights", t.weights);
    const uint32_t weights_k = t.weights.logical_shape()[-1] / 3;
    const uint32_t cri_k = t.combine_row_index.logical_shape()[-1];
    TT_FATAL(
        weights_k == cri_k && t.weights.logical_shape().volume() / t.weights.logical_shape()[-1] ==
                                  t.combine_row_index.logical_shape().volume() / cri_k,
        "weights {} and combine_row_index {} must have the same rows and top-k",
        t.weights.logical_shape(),
        t.combine_row_index.logical_shape());
    const uint32_t top_k = t.combine_row_index.logical_shape()[-1];
    TT_FATAL(top_k > 0 && top_k <= MAX_TOP_K, "top-k ({}) must be in [1, {}]", top_k, MAX_TOP_K);
    TT_FATAL(
        op.output_dtype == DataType::BFLOAT16 || op.output_dtype == DataType::FLOAT32,
        "output dtype must be BFLOAT16 or FLOAT32");
}

MoeRoutedCombineDeviceOperation::spec_return_value_t MoeRoutedCombineDeviceOperation::compute_output_specs(
    const operation_attributes_t& op, const tensor_args_t& t) {
    const uint32_t top_k = t.combine_row_index.logical_shape()[-1];
    const uint32_t rows = t.combine_row_index.logical_shape().volume() / top_k;
    return tiles_spec(ttnn::Shape({rows, t.expert_output.logical_shape()[-1]}), op.output_dtype);
}

MoeRoutedCombineDeviceOperation::tensor_return_value_t MoeRoutedCombineDeviceOperation::create_output_tensors(
    const operation_attributes_t& op, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(op, t), t.combine_row_index.device());
}

ProgramDescriptor MoeRoutedCombineDeviceOperation::create_descriptor(
    const operation_attributes_t& op, const tensor_args_t& t, tensor_return_value_t& out) {
    return routed_combine_descriptor(op, t, out, t.combine_row_index.device()->compute_with_storage_grid_size());
}

ProgramDescriptor routed_combine_descriptor(
    const MoeRoutedCombineDeviceOperation::operation_attributes_t& op,
    const MoeRoutedCombineDeviceOperation::tensor_args_t& t,
    Tensor& out,
    CoreCoord grid_size,
    uint32_t num_batches,
    const std::optional<CombineSignal>& signal) {
    ProgramDescriptor desc;
    const Grid grid = compute_grid(t.combine_row_index, grid_size);
    const auto& y = t.expert_output;
    const uint32_t d = y.logical_shape()[-1];
    const uint32_t d_tiles = d / TILE_DIM;
    const uint32_t expert_rows = y.logical_shape().volume() / d;
    const uint32_t top_k = t.combine_row_index.logical_shape()[-1];
    const uint32_t rows = t.combine_row_index.logical_shape().volume() / top_k;
    const tt::DataFormat out_format = datatype_to_dataformat_converter(op.output_dtype);
    const uint32_t out_tile_bytes = tt::tile_size(out_format);

    constexpr uint32_t MAX_BLOCK_TILES = 8;  // output tiles per acquire (fp32 dest, full sync)
    constexpr uint32_t ZERO_BYTES = TILE_DIM * MAX_BLOCK_TILES * TILE_DIM * 2;  // >= 32 rows of a column block
    uint32_t bytes = 0;
    const auto region = [&](uint32_t size) {
        const uint32_t at = bytes;
        bytes += tt::round_up(size, 64);
        return at;
    };
    const uint32_t routing_column_tiles = tt::div_up(3 * top_k, TILE_DIM);
    // routing tiles a 32-token unit touches: heads of weights_rows (T) rows each, padded to whole tiles
    const uint32_t routing_t = t.weights.logical_shape()[-2];
    const uint32_t routing_tiles = routing_t % TILE_DIM == 0 ? 1
                                   : routing_t > TILE_DIM    ? 3
                                                          : std::min(TILE_DIM, tt::div_up(TILE_DIM - 1, routing_t) + 1);
    // two routing buffers (the reader reads a tile's routing two tiles ahead), each: 32 index rows, routing tiles
    const uint32_t route_bytes = TILE_DIM * ROW_STRIDE + routing_tiles * routing_column_tiles * BF16_TILE;
    const uint32_t o_index = region(2 * route_bytes);
    const uint32_t o_weight = o_index + TILE_DIM * ROW_STRIDE;
    // per pair of a tile: its row, its W entry per W half (uint32 each) and its token / choice (uint16)
    const uint32_t o_pairs = region(TILE_DIM * top_k * (3 * 4 + 2));
    const uint32_t o_zero = region(ZERO_BYTES);
    const uint32_t scratch_bytes = bytes;

    // Output tiles per column block: up to 8, fewer if the K tiles' rows do not fit. The weight matrices: per pair
    // tile (top_k at most) one fp32 tile, double-buffered.
    const uint32_t row_chunks = std::min(top_k, 4u);  // K tiles of rows the reader may run ahead
    const bool step_order = signal.has_value();
    const uint32_t progress_bytes = step_order ? grid.num_cores * 16 : 0;  // the master's progress slots
    const auto footprint = [&](uint64_t block_tiles) -> uint64_t {
        return (2ull * row_chunks + top_k) * block_tiles * BF16_TILE + 2ull * top_k * FP32_TILE +
               2ull * block_tiles * out_tile_bytes + scratch_bytes + progress_bytes + 128;
    };
    uint32_t block_tiles = MAX_BLOCK_TILES;
    while (block_tiles > 1 && (d_tiles % block_tiles != 0 || footprint(block_tiles) > l1_budget(y))) {
        --block_tiles;
    }
    TT_FATAL(footprint(block_tiles) <= l1_budget(y), "moe_routed_combine: top-k {} does not fit in a core's L1", top_k);

    enum : uint32_t { CB_ROWS, CB_WEIGHTS, CB_META, CB_SCRATCH, CB_Y, CB_PROGRESS, CB_OUT = 16 };
    add_cb(desc, grid.cores, CB_ROWS, 2 * row_chunks * block_tiles, tt::DataFormat::Float16_b, BF16_TILE);
    add_cb(desc, grid.cores, CB_WEIGHTS, 2 * top_k, tt::DataFormat::Float32, FP32_TILE);
    add_cb(desc, grid.cores, CB_META, 2, tt::DataFormat::UInt32, 64);
    add_cb(desc, grid.cores, CB_SCRATCH, 1, tt::DataFormat::UInt32, scratch_bytes);
    add_cb(desc, grid.cores, CB_Y, top_k * block_tiles, tt::DataFormat::Float16_b, BF16_TILE);
    add_cb(desc, grid.cores, CB_OUT, 2 * block_tiles, out_format, out_tile_bytes);
    if (step_order) {
        add_cb(desc, grid.cores, CB_PROGRESS, 1, tt::DataFormat::UInt32, progress_bytes);
    }

    const uint32_t num_units = tt::div_up(rows, TILE_DIM);
    TT_FATAL(
        !step_order || (signal->ring_size >= 2 && signal->ring_size % 2 == 0 && num_batches > 0 &&
                        rows % (num_batches * signal->ring_size * TILE_DIM) == 0),
        "moe_routed_combine: step order needs an even ring and {} rows in {} batches of whole tiles per ring position",
        rows,
        num_batches);
    TT_FATAL(
        num_batches == 1 || (num_batches > 0 && rows % (num_batches * TILE_DIM) == 0),
        "moe_routed_combine: {} rows do not split into {} batches of whole tiles",
        rows,
        num_batches);
    // the master's release of the combine cores once it has zeroed its progress slots
    const uint32_t sem_release =
        signal.has_value() ? ttnn::experimental::ccl::add_semaphore_descriptor(desc, grid.cores) : 0;
    const KernelDescriptor::NamedCompileTimeArgs named = {
        {"num_batches", num_batches},
        {"sem_release", sem_release},
        {"rs_sem", signal.has_value() ? signal->semaphore : 0u},
        {"num_rs_cores", signal.has_value() ? static_cast<uint32_t>(signal->cores.size()) : 0u},
        {"step_order", step_order ? 1u : 0u},
        {"ring_size", step_order ? signal->ring_size : 2u},
        {"ring_index", step_order ? signal->ring_index : 0u},
        {"cb_progress", CB_PROGRESS},
        {"cb_rows", CB_ROWS},
        {"cb_weights", CB_WEIGHTS},
        {"cb_meta", CB_META},
        {"cb_scratch", CB_SCRATCH},
        {"cb_y", CB_Y},
        {"cb_out", CB_OUT},
        {"top_k", top_k},
        {"num_rows", rows},
        {"expert_rows", expert_rows},
        {"d_tiles", d_tiles},
        {"block_tiles", block_tiles},
        {"num_units", num_units},
        {"num_cores", grid.num_cores},
        {"grid_y", grid.grid_y},
        {"route_page_bytes", static_cast<uint32_t>(t.combine_row_index.buffer()->aligned_page_size())},
        {"index_rows", static_cast<uint32_t>(t.combine_row_index.logical_shape()[-2])},
        {"weights_page_bytes", static_cast<uint32_t>(t.weights.buffer()->aligned_page_size())},
        {"weights_rows", static_cast<uint32_t>(t.weights.logical_shape()[-2])},
        {"row_stride", ROW_STRIDE},
        {"o_index", o_index},
        {"o_weight", o_weight},
        {"route_bytes", route_bytes},
        {"o_pairs", o_pairs},
        {"o_zero", o_zero},
        {"zero_bytes", ZERO_BYTES},
        {"row_slots", 2 * row_chunks},
    };

    // EXPERIMENT (per process, not hashed): MOE_COMBINE_NOC=1 swaps the reader's and writer's NoCs
    const char* noc_env = std::getenv("MOE_COMBINE_NOC");
    const bool swap_nocs = noc_env != nullptr && noc_env[0] == '1';
    KernelDescriptor::ConfigDescriptor reader_config = ReaderConfigDescriptor{};
    KernelDescriptor::ConfigDescriptor writer_config = WriterConfigDescriptor{};
    if (swap_nocs) {
        reader_config = DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_0};
        writer_config = DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_1};
    }
    auto reader = kernel("reader_moe_routed_combine.cpp", grid, named, reader_config);
    for (auto* b : {t.combine_row_index.buffer(), t.weights.buffer(), y.buffer()}) {
        TensorAccessorArgs(b).append_to(reader.compile_time_args);
    }
    reader.emplace_common_runtime_args({t.combine_row_index.buffer(), t.weights.buffer(), y.buffer()});

    auto writer = kernel("writer_moe_routed_combine.cpp", grid, named, writer_config);
    TensorAccessorArgs(out.buffer()).append_to(writer.compile_time_args);
    KernelDescriptor::RTArgList writer_args;
    writer_args.push_back(out.buffer());
    if (signal.has_value()) {
        const auto noc_xy = [](CoreCoord c) { return static_cast<uint32_t>(c.x | (c.y << 16)); };
        writer_args.push_back(noc_xy(t.combine_row_index.device()->worker_core_from_logical_core(CoreCoord(0, 0))));
        for (const auto& core : signal->cores) {
            writer_args.push_back(noc_xy(core));
        }
        // the combine cores (the master releases them)
        for (const auto& range : grid.cores.ranges()) {
            for (const auto& core : grid_to_cores(range.start_coord, range.end_coord, true)) {
                writer_args.push_back(noc_xy(t.combine_row_index.device()->worker_core_from_logical_core(core)));
            }
        }
    }
    writer.emplace_common_runtime_args(writer_args);

    // the weights go to the matrix unit's source register (no fp32 unpack to dest)
    auto compute = kernel("compute_moe_routed_combine.cpp", grid, named, compute_config(MathFidelity::HiFi4, true, {}));

    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

void MoePackRowsDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& op, const tensor_args_t& t) {
    validate_device("x", t.x);
    const auto& shape = t.x.logical_shape();
    TT_FATAL(
        t.x.layout() == Layout::TILE && t.x.dtype() == DataType::BFLOAT16 && shape.rank() >= 2,
        "x must be a TILE BFLOAT16 [..., rows, d] tensor, got {} {} {}",
        t.x.layout(),
        t.x.dtype(),
        shape);
    const uint32_t d = shape[-1];
    TT_FATAL(
        d % TILE_DIM == 0 && 1024 % d == 0,
        "d ({}) must be a multiple of {} that divides 1024 (whole rows per 2 KB page)",
        d,
        TILE_DIM);
    TT_FATAL(shape[-2] % TILE_DIM == 0, "rows ({}) must be a multiple of {}", shape[-2], TILE_DIM);
    if (op.split_heads > 0) {
        TT_FATAL(shape.rank() >= 3, "a head split needs x [..., heads, rows, d], got {}", shape);
        TT_FATAL(
            op.split_heads < shape[-3], "split_heads ({}) must be below the heads ({})", op.split_heads, shape[-3]);
        TT_FATAL(
            shape.volume() == static_cast<uint64_t>(shape[-3]) * shape[-2] * shape[-1],
            "a head split needs x's dims before the heads to be 1, got {}",
            shape);
    }
}

MoePackRowsDeviceOperation::spec_return_value_t MoePackRowsDeviceOperation::compute_output_specs(
    const operation_attributes_t& op, const tensor_args_t& t) {
    ttnn::Shape shape = t.x.logical_shape();
    shape[-2] = shape[-2] * (shape[-1] / TILE_DIM);
    shape[-1] = TILE_DIM;
    const auto spec = [](const ttnn::Shape& s) {
        return TensorSpec(
            s,
            TensorLayout(
                DataType::BFLOAT16,
                PageConfig(Layout::TILE),
                MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM}));
    };
    if (op.split_heads == 0) {
        return {spec(shape)};
    }
    ttnn::Shape first = shape, rest = shape;
    first[-3] = op.split_heads;
    rest[-3] = shape[-3] - op.split_heads;
    return {spec(first), spec(rest)};
}

MoePackRowsDeviceOperation::tensor_return_value_t MoePackRowsDeviceOperation::create_output_tensors(
    const operation_attributes_t& op, const tensor_args_t& t) {
    std::vector<Tensor> out;
    for (const auto& spec : compute_output_specs(op, t)) {
        out.push_back(create_device_tensor(spec, t.x.device()));
    }
    return out;
}

ProgramDescriptor MoePackRowsDeviceOperation::create_descriptor(
    const operation_attributes_t& op, const tensor_args_t& t, tensor_return_value_t& outs) {
    ProgramDescriptor desc;
    const Grid grid = compute_grid(t.x);
    const uint32_t d_tiles = t.x.logical_shape()[-1] / TILE_DIM;
    const uint32_t num_units = t.x.logical_shape().volume() / (TILE_DIM * TILE_DIM * d_tiles);  // tile-rows
    // tile-rows [0, split_units) go to the first output, the rest to the second (from its page 0)
    const uint32_t split_units =
        op.split_heads == 0 ? num_units : op.split_heads * (t.x.logical_shape()[-2] / TILE_DIM);
    const Tensor& out = outs[0];
    const Tensor& rest = outs.size() > 1 ? outs[1] : outs[0];
    constexpr uint32_t CB_BUF = 0;
    // per data-movement RISC: two input tile-rows and one tile-row of output pages
    add_cb(desc, grid.cores, CB_BUF, 2 * 3 * d_tiles, tt::DataFormat::Float16_b, BF16_TILE);
    for (uint32_t risc = 0; risc < 2; ++risc) {
        const KernelDescriptor::NamedCompileTimeArgs named = {
            {"cb_buf", CB_BUF},
            {"d_tiles", d_tiles},
            {"num_units", num_units},
            {"num_cores", grid.num_cores},
            {"grid_y", grid.grid_y},
            {"risc", risc},
            {"split_units", split_units},
        };
        auto k = risc == 0 ? kernel("moe_pack_rows.cpp", grid, named, ReaderConfigDescriptor{})
                           : kernel("moe_pack_rows.cpp", grid, named, WriterConfigDescriptor{});
        TensorAccessorArgs(t.x.buffer()).append_to(k.compile_time_args);
        TensorAccessorArgs(out.buffer()).append_to(k.compile_time_args);
        TensorAccessorArgs(rest.buffer()).append_to(k.compile_time_args);
        k.emplace_common_runtime_args({t.x.buffer(), out.buffer(), rest.buffer()});
        desc.kernels.push_back(std::move(k));
    }
    return desc;
}

}  // namespace ttnn::operations::experimental::moe_block::per_core_routed_expert

namespace ttnn::prim {

namespace pc = ttnn::operations::experimental::moe_block::per_core_routed_expert;

std::tuple<ttnn::Tensor, ttnn::Tensor> moe_router_scores(
    const ttnn::Tensor& x,
    const ttnn::Tensor& gate,
    const ttnn::Tensor& bias,
    bool apply_sigmoid,
    uint32_t top_k,
    float route_scale) {
    using Op = pc::MoeRouterScoresDeviceOperation;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{.apply_sigmoid = apply_sigmoid, .top_k = top_k, .route_scale = route_scale},
        Op::tensor_args_t{.x = x, .gate = gate, .bias = bias});
}

ttnn::Tensor moe_router_topk(
    const ttnn::Tensor& scores,
    const ttnn::Tensor& selected,
    const ttnn::Tensor& selected_values,
    const ttnn::Tensor& biased_scores,
    uint32_t top_k,
    uint32_t rows_per_head,
    float route_scale,
    bool softmax) {
    using Op = pc::MoeRouterTopkDeviceOperation;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{
            .top_k = top_k, .rows_per_head = rows_per_head, .route_scale = route_scale, .softmax = softmax},
        Op::tensor_args_t{
            .scores = scores,
            .selected = selected,
            .selected_values = selected_values,
            .biased_scores = biased_scores});
}

std::tuple<ttnn::Tensor, ttnn::Tensor, ttnn::Tensor, ttnn::Tensor> moe_routing_index(
    const ttnn::Tensor& indices,
    const ttnn::Tensor& global_expert_idx_table,
    uint32_t num_experts,
    uint32_t ring_size,
    uint32_t experts_per_device) {
    using Op = pc::MoeRoutingIndexDeviceOperation;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{
            .num_experts = num_experts, .ring_size = ring_size, .experts_per_device = experts_per_device},
        Op::tensor_args_t{.indices = indices, .global_expert_idx_table = global_expert_idx_table});
}

ttnn::Tensor moe_routed_combine(
    const ttnn::Tensor& expert_output,
    const ttnn::Tensor& combine_row_index,
    const ttnn::Tensor& weights,
    tt::tt_metal::DataType output_dtype) {
    using Op = pc::MoeRoutedCombineDeviceOperation;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{.output_dtype = output_dtype},
        Op::tensor_args_t{.expert_output = expert_output, .combine_row_index = combine_row_index, .weights = weights});
}

std::vector<ttnn::Tensor> moe_pack_rows(const ttnn::Tensor& x, uint32_t split_heads) {
    using Op = pc::MoePackRowsDeviceOperation;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{.split_heads = split_heads}, Op::tensor_args_t{.x = x});
}

}  // namespace ttnn::prim
