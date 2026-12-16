// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Quasar-native Metal 2.0 / DataflowBuffer program factory for binary_ng.
//
// Starts as a mechanical copy of binary_ng_metal_v2_factory.cpp so later commits read as a diff of
// what "Quasar-native" means (>2 of 6 user DM cores, >1 of 4 Tensix). Four intentional deviations at
// copy time: the out-of-class definition names ProgramFactoryQuasarNative (external linkage, else a
// duplicate symbol); the anonymous namespace is wrapped in CMAKE_UNIQUE_NAMESPACE (unity build);
// kernel paths point at kernels_qsr/ except kComputeIncludeCommon (a shared third tree); and a local
// ProgramSpecFactoryConcept static_assert so a declaration slip blames this file.
//
// Reachable only via matches_quasar_native_slice (on Quasar unless TTNN_QSR_NATIVE=0). kernels_qsr/ holds one reader,
// one writer and one compute kernel per engine, FPU and SFPU, for every operand mode (kernels_qsr/common/
// operand_walk.hpp). The Metal 2.0 factory's kernels per broadcast type have no copy here.

#include "binary_ng_device_operation.hpp"
#include "binary_ng_utils.hpp"
#include "ttnn/operations/experimental/quasar/binary_ng/device/kernels_qsr/common/operand_walk.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_op_utils.hpp"
#include "ttnn/operations/experimental/quasar/binary/common/binary_op_utils.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/utils/work_split.hpp>

#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/kernel_spec.hpp>
#include <tt-metalium/workload/specification/dataflow_buffer_spec.hpp>
#include <tt-metalium/workload/specification/tensor_parameter.hpp>
#include <tt-metalium/workload/specification/compute_hardware_config.hpp>
#include <tt-metalium/workload/specification/data_movement_hardware_config.hpp>
#include <tt-metalium/vocabulary/node_coord.hpp>
// log_debug and log_warning. Included explicitly: this target is a unity build, so a missing include
// here still compiles.
#include <tt-logger/tt-logger.hpp>
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"

using namespace tt::tt_metal;
namespace m2 = tt::tt_metal;

namespace ttnn::operations::experimental::quasar::binary_ng {

// Assert the concept HERE rather than relying on AllFactoriesValid: that concept is checked against
// the whole program_factory_t variant, so any slip in ProgramFactoryQuasarNative's declaration
// surfaces as a failure pointing at BinaryNgDeviceOperation (the operation) instead of at this
// factory. See ttnn/api/ttnn/operation_concepts.hpp.
static_assert(
    ttnn::device_operation::ProgramSpecFactoryConcept<BinaryNgDeviceOperation::ProgramFactoryQuasarNative>,
    "ProgramFactoryQuasarNative does not satisfy ProgramSpecFactoryConcept");

namespace {
// Most of this file's anonymous namespace is a name-for-name copy of
// binary_ng_metal_v2_factory.cpp's. This target is a unity build (TT_ENABLE_UNITY_BUILD in
// quasar/CMakeLists.txt), which concatenates translation units, so the shared names would
// collide. CMAKE_UNIQUE_NAMESPACE expands to a per-source-file unique id under a unity build and to
// a plain (harmless) identifier otherwise.
namespace CMAKE_UNIQUE_NAMESPACE {

using ttnn::device_operation::ProgramArtifacts;

using binary_ng_qsr::OperandMode;

// The native kernels: one reader and one writer for every operand mode, and one compute kernel per engine. A borrowed
// operand publishes its resident shard or slice; any other operand moves over the NoC through a tensor binding.
constexpr const char* kReaderDfb =
    "ttnn/cpp/ttnn/operations/experimental/quasar/binary_ng/device/kernels_qsr/dataflow/reader_binary_dfb.cpp";
constexpr const char* kWriterDfb =
    "ttnn/cpp/ttnn/operations/experimental/quasar/binary_ng/device/kernels_qsr/dataflow/writer_no_bcast_dfb.cpp";
constexpr const char* kComputeFpuDfb =
    "ttnn/cpp/ttnn/operations/experimental/quasar/binary_ng/device/kernels_qsr/compute/eltwise_binary_dfb.cpp";
constexpr const char* kComputeSfpuDfb =
    "ttnn/cpp/ttnn/operations/experimental/quasar/binary_ng/device/kernels_qsr/compute/eltwise_binary_sfpu_dfb.cpp";

// The compute kernel includes eltwise_utils_common.hpp (in kernels/compute) and its DFB preprocess
// helper (in kernels_qsr/compute) by bare name; both directories go on the compute include path.
constexpr const char* kComputeIncludeCommon =
    "ttnn/cpp/ttnn/operations/experimental/quasar/binary_ng/device/kernels/compute";
constexpr const char* kComputeIncludeDfb =
    "ttnn/cpp/ttnn/operations/experimental/quasar/binary_ng/device/kernels_qsr/compute";

struct DfbKernelSources {
    const char* reader = nullptr;
    const char* writer = nullptr;
    const char* compute = nullptr;
};

// One reader and one writer serve every operand mode; the engine that runs the op picks the compute kernel.
DfbKernelSources select_dfb_kernel_sources(bool is_sfpu) {
    return DfbKernelSources{
        .reader = kReaderDfb,
        .writer = kWriterDfb,
        .compute = is_sfpu ? kComputeSfpuDfb : kComputeFpuDfb,
    };
}

// The mode of a and of b (kernels_qsr/common/operand_walk.hpp) for the op's subtile broadcast type. Every type has one.
// A SCALAR operand whose every dim is 1, `a_one_value` or `b_one_value`, is one value for the whole op: VALUE. So is
// the scalar argument of tensor-scalar, which takes b's place.
std::array<OperandMode, 2> operand_modes(
    SubtileBroadcastType subtile_broadcast_type, bool is_scalar, bool a_one_value, bool b_one_value) {
    if (is_scalar) {
        TT_FATAL(
            subtile_broadcast_type == SubtileBroadcastType::NONE,
            "binary_ng Quasar-native: tensor-scalar with subtile broadcast type {}; the gate admits NONE only",
            static_cast<int>(subtile_broadcast_type));
        return {OperandMode::FULL, OperandMode::VALUE};
    }
    switch (subtile_broadcast_type) {
        case SubtileBroadcastType::NONE: return {OperandMode::FULL, OperandMode::FULL};
        case SubtileBroadcastType::ROW_A: return {OperandMode::ROW, OperandMode::FULL};
        case SubtileBroadcastType::ROW_B: return {OperandMode::FULL, OperandMode::ROW};
        case SubtileBroadcastType::COL_A: return {OperandMode::COL, OperandMode::FULL};
        case SubtileBroadcastType::COL_B: return {OperandMode::FULL, OperandMode::COL};
        case SubtileBroadcastType::SCALAR_A:
            return {a_one_value ? OperandMode::VALUE : OperandMode::SCALAR, OperandMode::FULL};
        case SubtileBroadcastType::SCALAR_B:
            return {OperandMode::FULL, b_one_value ? OperandMode::VALUE : OperandMode::SCALAR};
        // A mix: the ROW operand is expanded per tile, and the COL operand is held.
        case SubtileBroadcastType::ROW_A_COL_B: return {OperandMode::ROW, OperandMode::COL};
        case SubtileBroadcastType::ROW_B_COL_A: return {OperandMode::COL, OperandMode::ROW};
    }
    TT_THROW(
        "binary_ng Quasar-native: subtile broadcast type {} is not a SubtileBroadcastType",
        static_cast<int>(subtile_broadcast_type));
}

// --- Small pure helpers. ---

// The dims past the sixth, collapsed into one; the op's validation makes them equal on a and b. Unlike production's
// binary_ng, which collapses from dim -6, dim -6 is a digit of its own (extract_e_dim), so an operand can broadcast it
// at any rank.
uint32_t extract_nD_dims(const Tensor& x, int out_rank) {
    const auto& shape = x.logical_shape();
    uint32_t nD_dim = 1;
    if (out_rank >= 7 && shape.rank() >= 7) {
        // A lower-rank operand has no dims beyond its own rank; they broadcast as 1.
        const int rank = std::min<int>(out_rank, shape.rank());
        for (int i = -7; i >= -rank; --i) {
            nD_dim *= shape[i];
        }
    }
    return nD_dim;
}

// Dim -6, or 1 where x has none.
uint32_t extract_e_dim(const Tensor& x) {
    const auto& shape = x.logical_shape();
    return shape.rank() >= 6 ? shape[-6] : 1u;
}

// (D, N, C, Ht, Wt) with Ht/Wt in tiles. Mirrors get_shape_dims in the descriptor factory.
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

m2::DataflowBufferSpec make_dfb(
    const m2::DFBSpecName& name,
    uint32_t entry_size,
    uint32_t num_entries,
    tt::DataFormat df,
    const tt::tt_metal::Tile& tile,
    std::optional<m2::TensorParamName> borrowed) {
    return m2::DataflowBufferSpec{
        .unique_id = name,
        .entry_size = entry_size,
        .num_entries = num_entries,
        .data_format_metadata = df,
        .tile_format_metadata = tile,
        .borrowed_from = std::move(borrowed),
    };
}

// The anchor of a program: a placement of the output tiles over cores in which some operands already sit, so
// that a core borrows them in place. A shard anchor is the memory config of an L1-sharded operand: core i of the
// allocator's core list computes shard i, and every operand with exactly that memory config is borrowed. The
// slice anchor is the L1 banks: the core of bank i computes the pages i, i + B, i + 2B, ... (B banks), and every
// L1-interleaved operand is borrowed. Without an anchor every operand moves over the NoC. An operand that is
// not borrowed moves in the anchor's tile order.
enum class AnchorKind { kNone, kShard, kSlice };

// Whether a program may send a borrowed shard's last tiles through the tail rings. The tail rings carry no
// activation chain, so a program with activations runs none.
enum class TailRings { kAllowed, kNone };

// Whether the anchor may hold pad slots. Across a pad slot the change of a held operand's page does not show, so a
// program with a held operand (COL, SCALAR) takes no anchor with pad slots: its operands move over the NoC.
enum class PadSlots { kAllowed, kNone };

// The route of an SFPU op type (BINARY_SFPU_OP_TAG). Dest: both operands in DST. SrcS: both from L1 through SrcS.
// Mixed: one operand in DST, the other from L1 through SrcS.
enum class SfpuRoute { kDest, kSrcS, kMixed };

struct BorrowAnchor {
    AnchorKind kind = AnchorKind::kNone;
    std::array<bool, 3> borrowed{};  // a, b, c
    // Tiles per core, pad slots included: a shard, or the reservation of one bank.
    uint32_t tiles = 0;
    // In anchor order: shard i or bank i is on cores[i].
    std::vector<CoreCoord> cores;
    // The tensor in tiles, its height collapsed over every dim but the last; the operands share it.
    uint32_t height_tiles = 0;
    uint32_t width_tiles = 0;
    // A shard anchor's shard in tiles, and the shards across the tensor's width.
    uint32_t shard_height = 0;
    uint32_t shard_width = 0;
    uint32_t shards_per_width = 1;
    // The bank count of a slice anchor: the page step between a core's tiles.
    uint32_t page_stride = 0;
    // Some core computes a slot outside the tensor: an uneven shard, or a bank with one page fewer.
    bool has_pad_slots = false;

    uint32_t num_borrowed() const { return static_cast<uint32_t>(std::count(borrowed.begin(), borrowed.end(), true)); }
};

// The anchor of `holder`'s memory config when it is an L1 2D shard with one shard per core, on cores of the
// worker grid: a sub-device grid may leave a shard's core to another sub-device. `borrowable` marks the operands whose
// Map is the identity; the holder must be one of them.
std::optional<BorrowAnchor> shard_anchor(
    const Tensor& holder,
    const std::array<const Tensor*, 3>& operands,
    const std::array<bool, 3>& borrowable,
    const CoreRangeSet& worker_grid) {
    const MemoryConfig& memory_config = holder.memory_config();
    if (!memory_config.is_sharded() || memory_config.buffer_type() != BufferType::L1 ||
        !memory_config.shard_spec().has_value()) {
        return std::nullopt;
    }
    const std::optional<BufferDistributionSpec>& distribution =
        holder.mesh_buffer().device_local_config().sharding_args.buffer_distribution_spec();
    if (!distribution.has_value() || distribution->max_num_shards_per_core() != 1) {
        return std::nullopt;
    }
    const std::vector<CoreCoord>& cores = distribution->cores_with_data();
    if (!std::all_of(cores.begin(), cores.end(), [&](const CoreCoord& core) { return worker_grid.contains(core); })) {
        return std::nullopt;
    }
    BorrowAnchor result{.kind = AnchorKind::kShard};
    // Full memory-config equality: one ShardSpec in another layout or orientation puts shards on other cores. A
    // broadcast operand with an equal config holds other tiles in its shards, so it is never borrowed.
    for (size_t i = 0; i < operands.size(); ++i) {
        result.borrowed[i] = borrowable[i] && operands[i]->memory_config() == memory_config;
    }
    const ShardSpec& shard = *memory_config.shard_spec();
    const tt::tt_metal::Tile& tile = holder.tensor_spec().tile();
    const auto& shape = holder.padded_shape();
    result.width_tiles = static_cast<uint32_t>(shape[-1] / tile.get_width());
    result.height_tiles = static_cast<uint32_t>(shape.volume() / shape[-1] / tile.get_height());
    result.shard_height = tt::div_up(shard.shape[0], tile.get_height());
    result.shard_width = tt::div_up(shard.shape[1], tile.get_width());
    result.tiles = result.shard_height * result.shard_width;
    // The allocator numbers the shards row-major over the tensor and puts shard i on this list's core i.
    result.cores = cores;
    result.shards_per_width = tt::div_up(result.width_tiles, result.shard_width);
    result.has_pad_slots =
        result.height_tiles % result.shard_height != 0 || result.width_tiles % result.shard_width != 0;
    return result;
}

// The anchor of the L1 banks: bank i holds the pages i, i + B, ... of every L1-interleaved operand, back to back
// from the buffer's address. It needs one bank per core at offset 0, on exactly the cores of the worker grid; a
// sub-device grid is not. It borrows only the operands that `borrowable` marks: their Map is the identity.
std::optional<BorrowAnchor> slice_anchor(
    const std::array<const Tensor*, 3>& operands,
    const std::array<bool, 3>& borrowable,
    const CoreRangeSet& worker_grid) {
    BorrowAnchor result{.kind = AnchorKind::kSlice};
    const Buffer* slice = nullptr;
    for (size_t i = 0; i < operands.size(); ++i) {
        if (!borrowable[i]) {
            continue;
        }
        const Tensor& operand = *operands[i];
        const MemoryConfig& memory_config = operand.memory_config();
        if (memory_config.memory_layout() != TensorMemoryLayout::INTERLEAVED ||
            memory_config.buffer_type() != BufferType::L1 || operand.layout() != Layout::TILE) {
            continue;
        }
        // One slot per tile: the page stride must be the tile size.
        const Buffer* buffer = operand.buffer();
        const uint32_t tile_bytes =
            operand.tensor_spec().tile().get_tile_size(datatype_to_dataformat_converter(operand.dtype()));
        if (buffer->aligned_page_size() != tile_bytes) {
            continue;
        }
        // The slices of one core hold the same pages only with one page count and one bank layout.
        if (slice != nullptr &&
            (buffer->num_pages() != slice->num_pages() || buffer->allocator() != slice->allocator())) {
            return std::nullopt;
        }
        slice = buffer;
        result.borrowed[i] = true;
    }
    if (slice == nullptr) {
        return std::nullopt;
    }
    const Allocator* allocator = slice->allocator();
    const uint32_t num_banks = allocator->get_num_banks(BufferType::L1);
    if (worker_grid.num_cores() != num_banks) {
        return std::nullopt;
    }
    std::set<CoreCoord> bank_cores;
    result.cores.reserve(num_banks);
    for (uint32_t bank = 0; bank < num_banks; ++bank) {
        const CoreCoord core = allocator->get_logical_core_from_bank_id(bank);
        if (allocator->get_bank_offset(BufferType::L1, bank) != 0 || !worker_grid.contains(core) ||
            !bank_cores.insert(core).second) {
            return std::nullopt;
        }
        result.cores.push_back(core);
    }
    // The bank's own reservation, which the runtime also checks the borrowed DFB against. A slice anchor reads the
    // tensor as one column of pages.
    result.tiles = static_cast<uint32_t>(slice->aligned_size_per_bank() / slice->aligned_page_size());
    result.height_tiles = static_cast<uint32_t>(slice->num_pages());
    result.width_tiles = 1;
    result.page_stride = num_banks;
    result.has_pad_slots = slice->num_pages() % num_banks != 0;
    return result;
}

// The borrow decision of the legacy binary_ng in eltwise/binary_ng (its is_native_L1_sharding and get_shard_specs, not
// the copies in this op): the three cases that the design doc lists in its comparison with production. Where it
// borrows, the legacy binary_ng runs on the output's shard grid. A scalar b is nullptr.
bool legacy_borrows_output_shard(const Tensor& a, const Tensor* b, const Tensor& c) {
    const MemoryConfig& a_config = a.memory_config();
    const MemoryConfig& c_config = c.memory_config();
    if (!c_config.is_sharded() || !c_config.shard_spec().has_value()) {
        return false;
    }
    if (b == nullptr) {
        return a_config.is_sharded() && a_config.buffer_type() == BufferType::L1 &&
               c_config.buffer_type() == BufferType::L1 && a_config.shard_spec().has_value() &&
               *a_config.shard_spec() == *c_config.shard_spec() && !is_uneven(a.tensor_spec());
    }
    if (a.logical_shape() != b->logical_shape()) {
        const SubtileBroadcastType type = get_subtile_broadcast_type(
            a.logical_shape()[-2], a.logical_shape()[-1], b->logical_shape()[-2], b->logical_shape()[-1]);
        const bool col_or_scalar_b = type == SubtileBroadcastType::COL_B || type == SubtileBroadcastType::SCALAR_B;
        const bool a_shards_like_c = a_config.memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED &&
                                     a_config.buffer_type() == BufferType::L1 &&
                                     c_config.buffer_type() == BufferType::L1 && a_config.shard_spec().has_value() &&
                                     *a_config.shard_spec() == *c_config.shard_spec();
        return col_or_scalar_b && a.logical_shape() == c.logical_shape() && !b->memory_config().is_sharded() &&
               a_shards_like_c && !is_uneven(a.tensor_spec());
    }
    if (a_config != b->memory_config()) {
        return false;
    }
    const auto in_dram = [](const MemoryConfig& config) { return config.buffer_type() == BufferType::DRAM; };
    const bool a_has_spec = a_config.is_sharded() && a_config.shard_spec().has_value();
    const bool one_spec = a_has_spec && *a_config.shard_spec() == *c_config.shard_spec();
    // b's memory config is a's, so b is uneven exactly when a is.
    if (is_uneven(a.tensor_spec())) {
        return !in_dram(a_config) && !in_dram(c_config) && one_spec;
    }
    if (in_dram(a_config) || in_dram(c_config)) {
        return false;
    }
    if (a_has_spec && a_config.shard_spec()->grid != c_config.shard_spec()->grid) {
        return false;
    }
    return !is_uneven(c.tensor_spec()) || one_spec;
}

// The number of clusters that the legacy binary_ng uses for this op: the clusters that hold the output's shards where
// it borrows them, else its split of the output tiles over the worker grid. No anchor runs on fewer. A cluster's cost
// per tile is about the same borrowed or over the NoC, so a program on fewer clusters takes longer.
uint32_t legacy_cluster_count(const Tensor& a, const Tensor* b, const Tensor& c, const CoreRangeSet& worker_grid) {
    if (legacy_borrows_output_shard(a, b, c)) {
        const std::optional<BufferDistributionSpec>& distribution =
            c.mesh_buffer().device_local_config().sharding_args.buffer_distribution_spec();
        TT_FATAL(distribution.has_value(), "binary_ng Quasar-native: an L1-sharded output has no distribution spec");
        return static_cast<uint32_t>(distribution->cores_with_data().size());
    }
    const uint32_t tiles = static_cast<uint32_t>(c.physical_volume() / c.tensor_spec().tile().get_tile_hw());
    return std::min(tiles, static_cast<uint32_t>(worker_grid.num_cores()));
}

// The anchor that borrows the most operands, among those on at least as many clusters as legacy_cluster_count. A tie
// goes to the anchor that borrows the output, then to the one on more clusters, then to the earlier candidate (the
// output's shard config, a's, b's, the banks). A borrowed ring must divide by its max(producers, consumers).
BorrowAnchor select_borrow_anchor(
    const Tensor& a,
    const Tensor* b,
    const Tensor& c,
    const std::array<bool, 3>& borrowable,
    const CoreRangeSet& worker_grid,
    const NativeTuning& tuning,
    TailRings tail_rings,
    PadSlots pad_slots) {
    // A scalar b is nullptr, which `borrowable` never marks, so no anchor reads it.
    const std::array<const Tensor*, 3> operands{&a, b, &c};
    const uint32_t compute_threads = native_compute_threads(tuning);
    const uint32_t min_clusters = legacy_cluster_count(a, b, c, worker_grid);
    const auto eligible = [&](const BorrowAnchor& anchor) {
        if (anchor.cores.size() < min_clusters) {
            return false;
        }
        // The reader's cursor steps across a shard row's edge only if the shard is no wider than the tensor
        // (operand_walk.hpp), and a mapped program reads its pages through that cursor.
        if (anchor.kind == AnchorKind::kShard && anchor.shard_width > anchor.width_tiles &&
            !(borrowable[0] && borrowable[1])) {
            return false;
        }
        const bool inputs_move = !anchor.borrowed[0] || !anchor.borrowed[1];
        const bool output_moves = !anchor.borrowed[2];
        if (!inputs_move && !output_moves) {
            const bool tails_take_the_rest = anchor.kind == AnchorKind::kShard && tail_rings == TailRings::kAllowed;
            return tails_take_the_rest || anchor.tiles % compute_threads == 0;
        }
        const NativeConfig config = resolve_native_config(tuning, {.inputs = inputs_move, .output = output_moves});
        const uint32_t input_ring = std::max(config.reader_threads, compute_threads);
        const uint32_t output_ring = std::max(compute_threads, config.writer_threads);
        const bool inputs_divide = (!anchor.borrowed[0] && !anchor.borrowed[1]) || anchor.tiles % input_ring == 0;
        return inputs_divide && (output_moves || anchor.tiles % output_ring == 0);
    };
    const auto rank = [](const BorrowAnchor& anchor) {
        return std::tuple{anchor.num_borrowed(), anchor.borrowed[2], anchor.cores.size()};
    };
    std::optional<BorrowAnchor> best;
    // A holder's memory config places the output's tiles only when the holder's Map is the identity.
    for (std::optional<BorrowAnchor> candidate :
         {shard_anchor(c, operands, borrowable, worker_grid),
          borrowable[0] ? shard_anchor(a, operands, borrowable, worker_grid) : std::nullopt,
          borrowable[1] ? shard_anchor(*b, operands, borrowable, worker_grid) : std::nullopt,
          slice_anchor(operands, borrowable, worker_grid)}) {
        if (!candidate.has_value() || candidate->num_borrowed() == 0 || !eligible(*candidate) ||
            (pad_slots == PadSlots::kNone && candidate->has_pad_slots)) {
            continue;
        }
        if (!best.has_value() || rank(*candidate) > rank(*best)) {
            best = std::move(candidate);
        }
    }
    return std::move(best).value_or(BorrowAnchor{});
}

// Core i's tiles that lie in the tensor, as (rows, columns) of its anchor tiles: a shard is a block of
// shard_height x shard_width tiles, and a bank slice a column of pages. The last shard row or column, and a bank
// with one page fewer, hold pad slots past them.
std::pair<uint32_t, uint32_t> anchor_valid_bounds(const BorrowAnchor& anchor, uint32_t core_index) {
    switch (anchor.kind) {
        case AnchorKind::kShard: {
            const uint32_t first_row = (core_index / anchor.shards_per_width) * anchor.shard_height;
            const uint32_t first_col = (core_index % anchor.shards_per_width) * anchor.shard_width;
            return {
                std::min(anchor.shard_height, anchor.height_tiles - first_row),
                std::min(anchor.shard_width, anchor.width_tiles - first_col)};
        }
        case AnchorKind::kSlice: {
            const uint32_t pages = anchor.height_tiles;
            return {core_index < pages ? tt::div_up(pages - core_index, anchor.page_stride) : 0u, 1u};
        }
        case AnchorKind::kNone: break;
    }
    TT_THROW("binary_ng Quasar-native: a program without an anchor has no anchor bounds");
}

// The page of core i's tile 0 under the anchor: its shard's top-left tile, or its bank's first page.
uint32_t anchor_first_page(const BorrowAnchor& anchor, uint32_t core_index) {
    switch (anchor.kind) {
        case AnchorKind::kShard:
            return (core_index / anchor.shards_per_width) * anchor.shard_height * anchor.width_tiles +
                   (core_index % anchor.shards_per_width) * anchor.shard_width;
        case AnchorKind::kSlice: return core_index;
        case AnchorKind::kNone: break;
    }
    TT_THROW("binary_ng Quasar-native: a program without an anchor has no anchor order");
}

ProgramArtifacts create_native_artifacts(
    const BinaryNgDeviceOperation::operation_attributes_t& op,
    const BinaryNgDeviceOperation::tensor_args_t& tensor_args,
    Tensor& c) {
    const Tensor& a = tensor_args.input_tensor_a;
    // Tensor-scalar: no input_tensor_b. b is the scalar argument, one value for the whole op (VALUE): the reader fills
    // one full tile per compute thread of in1 from the packed scalar. Every b-derived value below is guarded on
    // is_scalar: b_dtype is derived, and b has no tensor binding.
    const bool is_scalar = !tensor_args.input_tensor_b.has_value();
    TT_FATAL(
        !is_scalar || op.scalar.has_value(), "binary_ng Quasar-native: a tensor-scalar op requires a scalar value");
    // A one-element MX operand is not VALUE: the reader's first-element fill writes a full bf16 tile (2048 B) into the
    // ring entry, which an MX entry (1056 B for 8-bit MX) cannot hold. It takes the SCALAR mode instead, which the
    // compute expands into a Float16_b held ring.
    // Fires before any JIT work on a type that matches_quasar_native_slice, the only admitting caller, refuses.
    const std::array<OperandMode, 2> modes = operand_modes(
        op.subtile_broadcast_type,
        is_scalar,
        a.logical_shape().volume() == 1 && !is_mx(a.dtype()),
        !is_scalar && tensor_args.input_tensor_b->logical_shape().volume() == 1 &&
            !is_mx(tensor_args.input_tensor_b->dtype()));
    // A held operand (COL, SCALAR) is expanded once per page change. It runs its activation chain while it expands,
    // so it has no post ring. A held or VALUE operand is read at one ring entry for a run of tiles.
    const auto held = [](OperandMode mode) { return mode == OperandMode::COL || mode == OperandMode::SCALAR; };
    const bool held_a = held(modes[0]);
    const bool held_b = held(modes[1]);
    const bool value_a = modes[0] == OperandMode::VALUE;
    const bool value_b = modes[1] == OperandMode::VALUE;
    const std::optional<Tensor>& b_opt = tensor_args.input_tensor_b;

    // The knobs: the same cached instance matches_quasar_native_slice gated on. Every knob left unset takes the
    // rule's value for what this program moves (resolve_native_config). The compute count is the same on
    // both paths, and the borrow decision needs it first.
    const NativeTuning& t = native_tuning();
    const uint32_t compute_threads = native_compute_threads(t);

    const bool is_sfpu = op.is_sfpu;
    const DataType input_dtype = op.input_dtype;
    const auto op_type = op.binary_op_type;
    // where with two tensors and one scalar (WHERE_TST, WHERE_TTS): a is the condition, b the tensor value, and the
    // scalar the other value, which the SFPU kernel's where branch fills into DST.
    const bool is_where = op.is_where_op;
    TT_FATAL(
        !is_where || (is_sfpu && !is_scalar && op.scalar.has_value()),
        "binary_ng Quasar-native: where needs the SFPU kernel, a tensor b and a scalar");

    const auto* a_buffer = &a.mesh_buffer();
    Buffer* b_buffer = is_scalar ? nullptr : b_opt->buffer();
    const auto* c_buffer = &c.mesh_buffer();
    TT_FATAL(
        a_buffer != nullptr && (is_scalar || b_buffer != nullptr) && c_buffer != nullptr,
        "binary_ng Quasar-native requires allocated device buffers");

    // --- Dtypes / data formats / tile sizes (mirrors the descriptor factory). For a scalar there is no
    // `b`, so b_dtype is derived as follows: the
    // scalar is packed as bf16 for block-float a, else the sfpu path keeps a_dtype, else bf16. b_tile
    // borrows a's tile geometry. ---
    const DataType a_dtype = a.dtype();
    const DataType b_dtype =
        is_scalar ? ((op.is_sfpu && !is_block_float(a_dtype)) ? a_dtype : DataType::BFLOAT16) : b_opt->dtype();
    const DataType c_dtype = c.dtype();
    const tt::DataFormat a_df = datatype_to_dataformat_converter(a_dtype);
    const tt::DataFormat b_df = datatype_to_dataformat_converter(b_dtype);
    const tt::DataFormat c_df = datatype_to_dataformat_converter(c_dtype);
    // The DST mode, as in the descriptor factory. It sets the compute batch: a 32-bit DST section holds half the tiles.
    const bool fp32_dest_acc_en = c_df == tt::DataFormat::UInt32 || c_df == tt::DataFormat::Int32 ||
                                  c_df == tt::DataFormat::Float32 || a_df == tt::DataFormat::Float32 ||
                                  b_df == tt::DataFormat::Float32 ||
                                  (a_df == tt::DataFormat::Int32 && b_df == tt::DataFormat::Int32) ||
                                  (a_df == tt::DataFormat::UInt32 && b_df == tt::DataFormat::UInt32);
    const tt::tt_metal::Tile a_tile = a.tensor_spec().tile();
    const tt::tt_metal::Tile b_tile = is_scalar ? a_tile : b_opt->tensor_spec().tile();
    const tt::tt_metal::Tile c_tile = c.tensor_spec().tile();
    const uint32_t a_tile_bytes = static_cast<uint32_t>(a_tile.get_tile_size(a_df));
    const uint32_t b_tile_bytes = static_cast<uint32_t>(b_tile.get_tile_size(b_df));
    const uint32_t c_tile_bytes = static_cast<uint32_t>(c_tile.get_tile_size(c_df));

    // --- OpConfig + compute defines (mirrors the descriptor factory). ---
    const auto& op_params = op.op_params;
    OpConfig op_config = is_sfpu ? OpConfig(op_type, std::in_place_type<OpConfig::SfpuBinaryOp>, a_dtype, op_params)
                                 : OpConfig(op_type, std::in_place_type<OpConfig::FpuBinaryOp>, a_dtype, op_params);
    std::map<std::string, std::string> compute_defines = op_config.as_defines(a_dtype);

    // ISCLOSE: the DFB SFPU kernel reads rtol/atol as named args (args::rtol_bits/atol_bits), so the
    // positional ISCLOSE_*_RT_ARG_IDX defines the descriptor emits are not needed here (mirrors the
    // descriptor factory's ISCLOSE handling, minus the positional-index defines).
    if (op_type == BinaryOpType::ISCLOSE) {
        compute_defines["ISCLOSE_OP"] = "1";
        compute_defines["ISCLOSE_EQUAL_NAN"] = op.equal_nan ? "1" : "0";
    }
    // The form of where: the scalar is the true value (WHERE_TST) or the false value (WHERE_TTS). The kernel checks
    // its DST layout against the slot count that sized the batch.
    if (is_where) {
        compute_defines[op_type == BinaryOpType::WHERE_TST ? "WHERE_TST" : "WHERE_TTS"] = "1";
        compute_defines["WHERE_DST_SLOTS"] = std::to_string(kNativeWhereDstSlots);
    }

    // --- Activation assembly (faithful copy of the descriptor factory). ---
    {
        ttsl::SmallVector<unary::EltwiseUnaryWithParam> lhs_activations = op.lhs_activations;
        ttsl::SmallVector<unary::EltwiseUnaryWithParam> rhs_activations = op.rhs_activations;
        ttsl::SmallVector<unary::EltwiseUnaryWithParam> post_activations = op.post_activations;

        if (op_config.process_lhs.has_value()) {
            lhs_activations.push_back(*op_config.process_lhs);
        }
        if (op_config.process_rhs.has_value()) {
            rhs_activations.push_back(*op_config.process_rhs);
        }

        // LDEXP on the FPU path leaves LHS in its block-float format while RHS becomes Float16_b; force
        // LHS through a Float16_b intermediate so both operands share a format (as in the descriptor factory).
        if (!is_sfpu && lhs_activations.empty() && !rhs_activations.empty() && op_type == BinaryOpType::LDEXP &&
            (a_dtype == DataType::BFLOAT8_B || a_dtype == DataType::BFLOAT4_B)) {
            lhs_activations.push_back({
                unary::UnaryOpType::TYPECAST,
                {static_cast<int>(a_dtype), static_cast<int>(DataType::BFLOAT16)},
            });
        }

        if (op_config.postprocess.has_value()) {
            post_activations.insert(post_activations.begin(), *op_config.postprocess);
        }

        const bool is_integer_division =
            (op_type == BinaryOpType::DIV && a_dtype == DataType::INT32 && b_dtype == DataType::INT32);
        // The unpacker and the packer convert MX, never a fused TYPECAST: its define carries host DataFormat values,
        // and the device numbers MxInt8, MxInt4 and MxInt2 differently.
        const bool involves_mx = is_mx(a_dtype) || is_mx(c_dtype);
        if (binary::utils::is_typecast(a_dtype, c_dtype) && !is_integer_division && !involves_mx) {
            post_activations.push_back({
                unary::UnaryOpType::TYPECAST,
                {static_cast<int>(a_dtype), static_cast<int>(c_dtype)},
            });
        }

        add_activation_defines(compute_defines, lhs_activations, "LHS", a_dtype);
        add_activation_defines(compute_defines, rhs_activations, "RHS", b_dtype);

        // PACK_RELU stays off beside a subtile broadcast: an expansion that packs into its own ring (the FPU kernel's
        // staging ring, a held ring) reconfigures the packer and clears its ZERO_RELU state, which drops the RELU clip
        // on the final pack. The SFPU kernel's ROW expansion packs nothing, but the guard holds there too.
        const bool is_subtile_broadcast = op.subtile_broadcast_type != SubtileBroadcastType::NONE;

        // PACK_RELU fast path (no-broadcast only). Other single post-acts expand to the SFPU post chain
        // (ZERO_POINT/quant is not supported).
        if (lhs_activations.empty() && rhs_activations.empty() && post_activations.size() == 1) {
            compute_defines["PROCESS_POST_ACTIVATIONS(i)"] = "";
            if (post_activations[0].type() == unary::UnaryOpType::RELU && !is_subtile_broadcast) {
                compute_defines["PACK_RELU"] = "1";
                unary::utils::update_macro_defines(unary::UnaryOpType::RELU, compute_defines);
            } else {
                add_activation_defines(compute_defines, post_activations, "POST", input_dtype);
            }
        } else {
            add_activation_defines(compute_defines, post_activations, "POST", input_dtype);
        }
    }

    // The chains as the compute kernel sees them: an activation that emits no text (IDENTITY) is no chain.
    const bool has_lhs_act = !compute_defines["PROCESS_LHS_ACTIVATIONS(i)"].empty();
    const bool has_rhs_act = !compute_defines["PROCESS_RHS_ACTIVATIONS(i)"].empty();
    const bool has_post_act =
        !compute_defines["PROCESS_POST_ACTIVATIONS(i)"].empty() || compute_defines.contains("PACK_RELU");

    // --- The SFPU route of an op type. SrcS: both operands and the output in float32, in bfloat16 or, for add, in
    // int32, no chain, no held operand, no ROW operand to expand, no post activation or RELU. Mixed: the same, with a
    // chain on exactly one operand, which is not VALUE and is a unless the op is commutative. Dest: the rest. The gate
    // admits int32 only where the route is SrcS. ---
    // In bfloat16 the compute expands a ROW operand into DST; in float32 the reader fills it.
    const auto expands_row = [](OperandMode mode, tt::DataFormat df) {
        return mode == OperandMode::ROW && df != tt::DataFormat::Float32;
    };
    // One format for both operands and the output. A float32 result with a bfloat16 output takes the Dest route, where
    // the packer narrows it from the float32 Dest.
    const bool srcs_formats =
        a_df == b_df && c_df == a_df &&
        (a_df == tt::DataFormat::Float32 || a_df == tt::DataFormat::Float16_b || a_df == tt::DataFormat::Int32);
    const bool sfpu_pipeline_ok = compute_defines.contains("BINARY_SFPU_OP_TAG") && !has_post_act && !held_a &&
                                  !held_b && !expands_row(modes[0], a_df) && !expands_row(modes[1], b_df) &&
                                  srcs_formats;
    const bool one_chain = has_lhs_act != has_rhs_act;
    const bool chain_on_value = has_lhs_act ? value_a : value_b;
    // The operand with the chain is input 0 of the mixed op, so a chain on b swaps the operands.
    const bool mixed_ok = sfpu_pipeline_ok && one_chain && !chain_on_value &&
                          (has_lhs_act || compute_defines.contains("BINARY_SFPU_COMMUTATIVE"));
    const SfpuRoute sfpu_route = mixed_ok                                             ? SfpuRoute::kMixed
                                 : (sfpu_pipeline_ok && !has_lhs_act && !has_rhs_act) ? SfpuRoute::kSrcS
                                                                                      : SfpuRoute::kDest;
    TT_FATAL(
        a_df != tt::DataFormat::Int32 || sfpu_route == SfpuRoute::kSrcS, "int32 runs only on the SrcS route of add");

    // On the mixed route the chain's result stays in DST, so its operand has no post ring.
    const bool post_a = has_lhs_act && !held_a && sfpu_route != SfpuRoute::kMixed;
    const bool post_b = has_rhs_act && !held_b && sfpu_route != SfpuRoute::kMixed;
    const bool op_has_exp =
        op_type == BinaryOpType::LOGADDEXP || op_type == BinaryOpType::LDEXP || op_type == BinaryOpType::LOGADDEXP2;

    // --- Operand Maps. Each operand's dims in tiles; its Map is the identity where its mode is FULL and its dims are
    // the output's, and only such an operand is borrowed. A unit outer dim where the output's is above 1 is an
    // outer-dim broadcast, in any dim through -6 (E). The dims past it collapse into ND, equal on all three. ---
    const int out_rank = c.logical_shape().rank();
    const uint32_t aND = extract_nD_dims(a, out_rank);
    const uint32_t aE = extract_e_dim(a);
    // Scalar has no `b`: its dims are all 1 so every b stride below collapses to 0.
    const uint32_t bND = is_scalar ? 1u : extract_nD_dims(*b_opt, out_rank);
    const uint32_t bE = is_scalar ? 1u : extract_e_dim(*b_opt);
    const uint32_t cND = extract_nD_dims(c, out_rank);
    const uint32_t cE = extract_e_dim(c);
    const auto [aD, aN, aC, aHt, aWt] = get_shape_dims(a);
    uint32_t bD = 1, bN = 1, bC = 1, bHt = 1, bWt = 1;
    if (!is_scalar) {
        std::tie(bD, bN, bC, bHt, bWt) = get_shape_dims(*b_opt);
    }
    const auto [cD, cN, cC, cHt, cWt] = get_shape_dims(c);
    // A VALUE operand has no Map, so no outer broadcast either.
    const bool a_outer_bcast = !value_a && (aND != cND || aE != cE || aD != cD || aN != cN || aC != cC);
    const bool b_outer_bcast = !value_b && (bND != cND || bE != cE || bD != cD || bN != cN || bC != cC);
    const bool a_identity = modes[0] == OperandMode::FULL && !a_outer_bcast;
    const bool b_identity = modes[1] == OperandMode::FULL && !b_outer_bcast;
    // A mapped program reads some operand through a Map that is not the identity.
    const bool mapped = !a_identity || !b_identity;

    // --- Borrow vs NoC routing: the anchor (select_borrow_anchor) borrows what sits in its placement, and every
    // other operand moves through its own sharding-aware TensorAccessor in the anchor's tile order, or, without
    // an anchor, over a linear page-id walk, which is correct for any mix. ---
    // An activation as the compute kernels' tail blocks see it: a chain on a, on b or on the result, or PACK_RELU.
    const bool has_activations = has_lhs_act || has_rhs_act || has_post_act;
    const BorrowAnchor anchor = select_borrow_anchor(
        a,
        is_scalar ? nullptr : &*b_opt,
        c,
        {a_identity, b_identity, true},
        op.worker_grid,
        t,
        has_activations ? TailRings::kNone : TailRings::kAllowed,
        held_a || held_b ? PadSlots::kNone : PadSlots::kAllowed);
    const bool a_borrowed = anchor.borrowed[0];
    const bool b_borrowed = anchor.borrowed[1];
    const bool c_borrowed = anchor.borrowed[2];
    const bool borrow_all = a_borrowed && b_borrowed && c_borrowed;
    // Tiles of every core under the anchor, pad slots included: a shard, or a bank's slice.
    const uint32_t borrowed_tiles = anchor.tiles;
    const uint32_t c_num_tiles = c.physical_volume() / c.tensor_spec().tile().get_tile_hw();

    // The values this program runs with. Where both inputs are borrowed the reader runs one thread, and where
    // the output is borrowed the writer does; a borrowed ring's stride is then max(R, C) or max(C, W), which the
    // anchor's tile count divides.
    // The SFPU kernel holds a tile in two DST slots only on the Dest route, and where in three. Its mixed route runs
    // one tile at a time in slot 0, and its batch is sized with one slot per tile.
    const uint32_t dst_slots_per_tile = is_where                                      ? kNativeWhereDstSlots
                                        : (is_sfpu && sfpu_route == SfpuRoute::kDest) ? kNativeSfpuDstSlots
                                                                                      : kNativeFpuDstSlots;
    const NativeConfig cfg = resolve_native_config(
        t,
        {.inputs = !a_borrowed || !b_borrowed,
         .output = !c_borrowed,
         .dst_slots_per_tile = dst_slots_per_tile,
         .dst_32bit = fp32_dest_acc_en,
         .srcs = sfpu_route == SfpuRoute::kSrcS});
    const uint32_t reader_threads = cfg.reader_threads;
    // A held or VALUE operand needs each compute thread to own one tile counter of its input ring, as the gate checks.
    TT_FATAL(
        !(held_a || held_b || value_a || value_b) || reader_threads <= compute_threads,
        "binary_ng Quasar-native: a COL, SCALAR or VALUE operand needs R <= C, so that each compute thread owns one "
        "tile counter of its input ring, got R={} C={}",
        describe_native_value(t.reader_threads, reader_threads),
        describe_native_value(t.compute_threads, compute_threads));
    const uint32_t writer_threads = cfg.writer_threads;
    // A borrowed ring must divide by the compute count, so, until the DFB can give each tile counter its own
    // capacity, the tiles past its largest multiple go through three owned tail rings of one entry per compute
    // thread. A shard smaller than the count has no borrowed ring: all of it uses the tail rings. The tail rings
    // run only with all three operands borrowed and no activation; otherwise the anchor is borrowed only when the
    // count divides.
    // The tail rings are temporary. When the DFB gives each tile counter its own capacity, remove them: the tail DFBs,
    // TAIL_TILES, HAS_MAIN_RING and the tail blocks of the reader, the writer and both compute kernels. The reader's
    // publish and the compute already take uneven shares. The divisibility checks in select_borrow_anchor come from the
    // same DFB rule.
    const uint32_t tail_tiles = borrow_all ? borrowed_tiles % compute_threads : 0u;
    const bool has_main_ring = !borrow_all || borrowed_tiles > tail_tiles;
    if (anchor.kind != AnchorKind::kNone) {
        log_debug(
            tt::LogOp,
            "binary_ng Quasar-native: the {} anchor borrows a={} b={} c={}, {} tiles per core on {} cores, R={} C={} "
            "W={}, {} in the tail rings",
            anchor.kind == AnchorKind::kShard ? "shard" : "slice",
            a_borrowed,
            b_borrowed,
            c_borrowed,
            borrowed_tiles,
            anchor.cores.size(),
            reader_threads,
            compute_threads,
            writer_threads,
            tail_tiles);
    }

    // HAS_SHARDING mirrors the descriptor's define for a borrowed shard; kernels_qsr/ does not read it.
    const bool has_sharding = anchor.kind == AnchorKind::kShard;

    // --- num_tiles_per_cycle: tiles per tile_regs_acquire, which the DST capacity bounds; resolve_native_config
    // gives the rule's value. Neither batch has to divide a thread's share: the kernels run a short last batch. A
    // borrowed ring is the shard or slice, walked once, so a batch there never wraps, and the ring holds the thread's
    // whole share. A compute batch is exact at any ring stride: the unpack and the pack both step it by the stride. ---
    // in0/in1 endpoints are (R, C); out endpoints are (C, W).
    const uint32_t in_producers_consumers = std::max(reader_threads, compute_threads);
    const uint32_t out_producers_consumers = std::max(compute_threads, writer_threads);
    // Every core processes borrowed_tiles, including a partial end core under an uneven shard and a bank
    // with one real page fewer: the buffer allocates the full count on every core, so computing on the pad
    // slots is in bounds and never reaches the logical output. The borrowed rings hold the first
    // c_main_tiles of it, and the tail rings the rest.
    const uint32_t c_main_tiles = borrowed_tiles - tail_tiles;
    const uint32_t num_tiles_per_cycle = cfg.tiles_per_cycle;
    // A batch must fit one DST section, so a larger set batch is refused.
    const uint32_t max_tiles_per_cycle = native_max_tiles_per_cycle(dst_slots_per_tile, fp32_dest_acc_en);
    TT_FATAL(
        num_tiles_per_cycle <= max_tiles_per_cycle,
        "binary_ng Quasar-native: tiles_per_cycle={} exceeds {}, the most the {} kernel runs in a {}-bit DST",
        describe_native_value(t.tiles_per_cycle, num_tiles_per_cycle),
        max_tiles_per_cycle,
        is_where                          ? "SFPU where"
        : !is_sfpu                        ? "FPU"
        : sfpu_route == SfpuRoute::kMixed ? "mixed-route SFPU"
                                          : "SFPU",
        fp32_dest_acc_en ? 32 : 16);
    // Capacity rules for the NoC rings; the borrowed path builds none. reserve_back(n) and wait_front(n)
    // cannot complete if n exceeds a thread's capacity, entries_per_thread, and the ring must hold two batches
    // for double buffering, so check here rather than let the op hang. A batch occupies n consecutive slots
    // from the write pointer and the ring wraps only AFTER the batch, so a batch that straddles the counter's
    // end writes past it: the depth must be a multiple of the batch. The rule's values pass; a set knob may
    // not, so each message names every value's source.
    if (!borrow_all) {
        const auto check_batch = [&](std::string_view label, const NativeKnob& knob, uint32_t batch) {
            TT_FATAL(
                cfg.entries_per_thread >= 2 * batch,
                "binary_ng Quasar-native: {}={} needs entries_per_thread >= {} for double buffering, got "
                "entries_per_thread={}",
                label,
                describe_native_value(knob, batch),
                2 * batch,
                describe_native_value(t.entries_per_thread, cfg.entries_per_thread));
            TT_FATAL(
                cfg.entries_per_thread % batch == 0,
                "binary_ng Quasar-native: {}={} must divide entries_per_thread={}, or a batch straddles the ring end",
                label,
                describe_native_value(knob, batch),
                describe_native_value(t.entries_per_thread, cfg.entries_per_thread));
        };
        check_batch("tiles_per_cycle", t.tiles_per_cycle, cfg.tiles_per_cycle);
        check_batch("dm_batch", t.dm_batch, cfg.dm_batch);
        // A compute thread beside more reader or writer threads owns several tile counters of that ring, and a
        // compute batch reads or fills one counter: it takes the wrong tiles, or waits for tiles that never
        // come. The rule gives 1 there; a set batch must be refused.
        TT_FATAL(
            cfg.tiles_per_cycle == 1 || (reader_threads <= compute_threads && writer_threads <= compute_threads),
            "binary_ng Quasar-native: tiles_per_cycle={} needs R <= C and W <= C, so that each compute thread "
            "owns one tile counter of each ring, got R={} C={} W={}",
            describe_native_value(t.tiles_per_cycle, cfg.tiles_per_cycle),
            describe_native_value(t.reader_threads, reader_threads),
            describe_native_value(t.compute_threads, compute_threads),
            describe_native_value(t.writer_threads, writer_threads));
    }

    // --- DFB names. compute uses pre_lhs/pre_rhs/out (+post_lhs/post_rhs when activations); reader/
    // writer use in0/in1/out. The SAME DFBSpecs (c_0/c_1/c_2) are bound under per-kernel accessor
    // names. ---
    const m2::TensorParamName T_A{"binary_ng_a"};
    const m2::TensorParamName T_B{"binary_ng_b"};
    const m2::TensorParamName T_C{"binary_ng_c"};
    const m2::DFBSpecName IN0{"binary_ng_in0_dfb"};                    // CBIndex::c_0
    const m2::DFBSpecName IN1{"binary_ng_in1_dfb"};                    // CBIndex::c_1
    const m2::DFBSpecName OUT{"binary_ng_out_dfb"};                    // CBIndex::c_2
    const m2::DFBSpecName POST_LHS{"binary_ng_post_lhs_dfb"};          // CBIndex::c_3 (LHS activations)
    const m2::DFBSpecName POST_RHS{"binary_ng_post_rhs_dfb"};          // CBIndex::c_4 (RHS activations)
    const m2::DFBSpecName STAGE_LHS{"binary_ng_stage_lhs_dfb"};        // a ROW a, expanded on the FPU kernel
    const m2::DFBSpecName STAGE_RHS{"binary_ng_stage_rhs_dfb"};        // a ROW b, expanded on the FPU kernel
    const m2::DFBSpecName HELD_LHS{"binary_ng_held_lhs_dfb"};          // a COL or SCALAR a, expanded
    const m2::DFBSpecName HELD_RHS{"binary_ng_held_rhs_dfb"};          // a COL or SCALAR b, expanded
    const m2::DFBSpecName IN0_TAIL{"binary_ng_in0_tail_dfb"};          // borrowed shard tiles past the ring
    const m2::DFBSpecName IN1_TAIL{"binary_ng_in1_tail_dfb"};
    const m2::DFBSpecName OUT_TAIL{"binary_ng_out_tail_dfb"};
    const m2::KernelSpecName READER{"binary_ng_reader"};
    const m2::KernelSpecName WRITER{"binary_ng_writer"};
    const m2::KernelSpecName COMPUTE{"binary_ng_compute"};

    const DfbKernelSources kernel_sources = select_dfb_kernel_sources(is_sfpu);

    // --- DataflowBuffers (mirrors the descriptor factory's CB block). A BORROWED operand backs the DFB
    // with its resident L1 shard or slice (num_entries == its borrowed part, borrowed_from set); any
    // NoC-read operand is a derived-depth ring filled over the NoC.
    // post_lhs/post_rhs exist only when that operand has activations; their format is Float16_b for an MX operand
    // and for the op_has_exp intermediate on the FPU path, else the operand's own format. ---
    // capacity = num_entries / max(producers, consumers) is what reaches the credit register, so the
    // knob is PER-THREAD and num_entries is derived. A global depth is meaningless: depth 2 is illegal
    // at R=4 (must divide by max(R,C)) and depth 4 at R=C=4 gives capacity 1, i.e. no double buffering.
    const uint32_t in_entries = cfg.entries_per_thread * in_producers_consumers;
    const uint32_t out_entries = cfg.entries_per_thread * out_producers_consumers;
    // threshold and num_entries_per_txn_id are uint8_t with NO guard, and the only TT_FATAL there checks
    // divisibility, which 0 % anything == 0 passes. num_txn_ids falls back to 1 when no n in [2,4]
    // divides, so the cliff is at 255 entries -- not 510 as a "num_txn_ids >= 2" assumption would suggest.
    // Only a NoC operand gets a ring of these sizes.
    TT_FATAL(
        ((a_borrowed && b_borrowed) || in_entries <= 255) && (c_borrowed || out_entries <= 255),
        "binary_ng Quasar-native: num_entries must be <= 255 (unguarded uint8_t threshold), got in={} out={} from "
        "entries_per_thread={} x max(R,C)={} and x max(C,W)={}",
        in_entries,
        out_entries,
        describe_native_value(t.entries_per_thread, cfg.entries_per_thread),
        in_producers_consumers,
        out_producers_consumers);
    // Tile counters each DM role round-robins, mirroring the DFB's calculate_num_tile_counters for a
    // STRIDED ring: the reader produces into the in DFB and the writer consumes from the out DFB, so
    // each owns the ratio when compute is the wider side. A batch strides within one counter by it.
    const uint32_t reader_num_tcs = compute_threads >= reader_threads ? compute_threads / reader_threads : 1u;
    const uint32_t writer_num_tcs = compute_threads >= writer_threads ? compute_threads / writer_threads : 1u;

    // A VALUE operand's ring holds one full tile per compute thread, as a tail ring does; its reader threads fill one
    // entry per tile counter. Never borrowed.

    // A borrowed ring is the first tiles of the anchor's shard or slice, which divide by the ring's
    // max(producers, consumers) as the DFB host asserts, so the reader's publish fills each counter exactly.
    // Every borrowed operand holds the anchor's tile count.
    const uint32_t a_entries = value_a ? compute_threads : (a_borrowed ? c_main_tiles : in_entries);
    const uint32_t b_entries = value_b ? compute_threads : (b_borrowed ? c_main_tiles : in_entries);
    const uint32_t c_entries = c_borrowed ? c_main_tiles : out_entries;

    // The FPU kernel expands a ROW operand into its staging ring; the SFPU kernel expands it straight into DST.
    const bool stage_a = !is_sfpu && modes[0] == OperandMode::ROW;
    const bool stage_b = !is_sfpu && modes[1] == OperandMode::ROW;

    std::vector<m2::DataflowBufferSpec> dfbs;
    constexpr uint32_t num_main_dfbs = 3;  // in0, in1, out
    constexpr uint32_t num_tail_dfbs = 3;  // in0_tail, in1_tail, out_tail
    dfbs.reserve(
        (has_main_ring ? num_main_dfbs : 0) + (tail_tiles > 0 ? num_tail_dfbs : 0) + (post_a ? 1 : 0) +
        (post_b ? 1 : 0) + (stage_a ? 1 : 0) + (stage_b ? 1 : 0) + (held_a ? 1 : 0) + (held_b ? 1 : 0));
    if (has_main_ring) {
        dfbs.push_back(
            make_dfb(IN0, a_tile_bytes, a_entries, a_df, a_tile, a_borrowed ? std::optional{T_A} : std::nullopt));
        dfbs.push_back(
            make_dfb(IN1, b_tile_bytes, b_entries, b_df, b_tile, b_borrowed ? std::optional{T_B} : std::nullopt));
        dfbs.push_back(
            make_dfb(OUT, c_tile_bytes, c_entries, c_df, c_tile, c_borrowed ? std::optional{T_C} : std::nullopt));
    }
    // One entry per compute thread, so each thread takes exactly one; the reader copies the shard's tail
    // tiles in, and entries past tail_tiles stay padding that the writer drops.
    if (tail_tiles > 0) {
        dfbs.push_back(make_dfb(IN0_TAIL, a_tile_bytes, compute_threads, a_df, a_tile, std::nullopt));
        dfbs.push_back(make_dfb(IN1_TAIL, b_tile_bytes, compute_threads, b_df, b_tile, std::nullopt));
        dfbs.push_back(make_dfb(OUT_TAIL, c_tile_bytes, compute_threads, c_df, c_tile, std::nullopt));
    }

    // An MX intermediate would quantize again between the activation and the binary op, so keep it in Float16_b.
    const tt::DataFormat a_inter_df = (is_mx(a_dtype) || (!is_sfpu && op_has_exp)) ? tt::DataFormat::Float16_b : a_df;
    const tt::DataFormat b_inter_df = (is_mx(b_dtype) || (!is_sfpu && op_has_exp)) ? tt::DataFormat::Float16_b : b_df;
    // post_lhs/post_rhs intermediate rings (c_3/c_4), allocated only when that operand has an activation chain.
    // Each compute thread produces (PREPROCESS) and consumes (binary op) its own tile counter of the ring, in
    // program order, so the ring holds one batch per compute thread.
    if (post_a) {
        dfbs.push_back(make_dfb(
            POST_LHS,
            static_cast<uint32_t>(a_tile.get_tile_size(a_inter_df)),
            compute_threads * num_tiles_per_cycle,
            a_inter_df,
            a_tile,
            std::nullopt));
    }
    if (post_b) {
        dfbs.push_back(make_dfb(
            POST_RHS,
            static_cast<uint32_t>(b_tile.get_tile_size(b_inter_df)),
            compute_threads * num_tiles_per_cycle,
            b_inter_df,
            b_tile,
            std::nullopt));
    }
    // A staging ring, like a post ring, holds one batch per compute thread: each thread expands a batch into its own
    // tile counter, and the binary op reads it.
    // The expansion rings of an MX operand hold Float16_b: an MX ring would quantize the expanded tile again.
    const tt::DataFormat a_ring_df = is_mx(a_dtype) ? tt::DataFormat::Float16_b : a_df;
    const tt::DataFormat b_ring_df = is_mx(b_dtype) ? tt::DataFormat::Float16_b : b_df;
    const uint32_t a_ring_bytes = static_cast<uint32_t>(a_tile.get_tile_size(a_ring_df));
    const uint32_t b_ring_bytes = static_cast<uint32_t>(b_tile.get_tile_size(b_ring_df));
    if (stage_a) {
        dfbs.push_back(
            make_dfb(STAGE_LHS, a_ring_bytes, compute_threads * num_tiles_per_cycle, a_ring_df, a_tile, std::nullopt));
    }
    if (stage_b) {
        dfbs.push_back(
            make_dfb(STAGE_RHS, b_ring_bytes, compute_threads * num_tiles_per_cycle, b_ring_df, b_tile, std::nullopt));
    }
    // A held ring holds two entries per compute thread: each thread expands its new page before it pops the old one.
    if (held_a) {
        dfbs.push_back(make_dfb(HELD_LHS, a_ring_bytes, 2 * compute_threads, a_ring_df, a_tile, std::nullopt));
    }
    if (held_b) {
        dfbs.push_back(make_dfb(HELD_RHS, b_ring_bytes, 2 * compute_threads, b_ring_df, b_tile, std::nullopt));
    }

    // --- Dataflow defines. SRC_SHARDED[_B]/DST_SHARDED select the BORROWED (publish/drain a resident
    // shard or L1-interleaved slice, no NoC) vs NoC-read code path per operand; for a slice they mean
    // borrowed, not sharded. HAS_SHARDING mirrors the descriptor's define; kernels_qsr/ does not read it. ---
    std::map<std::string, std::string> reader_defines = make_dataflow_defines(a_dtype, b_dtype);
    reader_defines["SRC_SHARDED"] = a_borrowed ? "1" : "0";
    reader_defines["SRC_SHARDED_B"] = b_borrowed ? "1" : "0";
    reader_defines["HAS_SHARDING"] = has_sharding ? "1" : "0";
    // The VALUE of tensor-scalar comes from the packed scalar, not from a tensor's page 0.
    if (is_scalar) {
        reader_defines["B_VALUE_FROM_SCALAR"] = "1";
    }
    std::map<std::string, std::string> writer_defines = make_dataflow_defines(b_dtype);
    writer_defines["DST_SHARDED"] = c_borrowed ? "1" : "0";
    writer_defines["HAS_SHARDING"] = has_sharding ? "1" : "0";

    // An operand that moves beside borrowed ones walks the anchor's tile order. Tile k of a core is page
    // start_tile_id + (k / w) * Wt + k % w in a shard, with w = SHARD_WALK_WIDTH, and
    // start_tile_id + k * BANK_WALK_STRIDE in the bank walk. Otherwise both are 0, and the walk is linear: an
    // even height shard, and the NoC path. With pad slots, WALK_PADS checks each tile against the core's
    // valid_rows and valid_cols, and a height shard takes the shard walk, which holds the check. The kernels
    // take w from this define, not from the dst_shard_width arg.
    const bool anchor_walk = anchor.kind != AnchorKind::kNone && !borrow_all;
    const bool walk_pads = anchor_walk && anchor.has_pad_slots;
    const uint32_t shard_walk_width =
        (anchor_walk && anchor.kind == AnchorKind::kShard && (anchor.shard_width < cWt || walk_pads))
            ? anchor.shard_width
            : 0u;
    const uint32_t bank_walk_stride = (anchor_walk && anchor.kind == AnchorKind::kSlice) ? anchor.page_stride : 0u;
    for (auto* defines : {&reader_defines, &writer_defines}) {
        (*defines)["SHARD_WALK_WIDTH"] = std::to_string(shard_walk_width);
        (*defines)["BANK_WALK_STRIDE"] = std::to_string(bank_walk_stride);
        (*defines)["WALK_PADS"] = walk_pads ? "1" : "0";
    }
    // Beside a held operand the compute follows the walk too, to see each change of the held page; the anchor then
    // has no pad slots.
    TT_FATAL(
        !(held_a || held_b) || !walk_pads, "binary_ng Quasar-native: an anchor with pad slots beside a held operand");
    if (held_a || held_b) {
        compute_defines["SHARD_WALK_WIDTH"] = std::to_string(shard_walk_width);
        compute_defines["BANK_WALK_STRIDE"] = std::to_string(bank_walk_stride);
    }

    // TAIL_TILES > 0 compiles in the tail-ring code of all three kernels; HAS_MAIN_RING = 0 compiles out
    // every use of the in0/in1/out DFBs, which then do not exist.
    for (auto* defines : {&reader_defines, &writer_defines, &compute_defines}) {
        (*defines)["TAIL_TILES"] = std::to_string(tail_tiles);
        (*defines)["HAS_MAIN_RING"] = has_main_ring ? "1" : "0";
    }

    // A ROW, COL or SCALAR operand in fp32 is filled: unary_bcast takes no 32-bit operand on Quasar, so the reader
    // expands it in software and the compute copies it, as production fills where its LLK lacks a format.
    const auto filled = [](OperandMode mode, tt::DataFormat df) {
        return mode != OperandMode::FULL && mode != OperandMode::VALUE && df == tt::DataFormat::Float32;
    };
    const bool filled_a = filled(modes[0], a_df);
    const bool filled_b = filled(modes[1], b_df);
    // fp32 runs only the SFPU kernel, which has the copy; the FPU kernel has none.
    TT_FATAL(!(filled_a || filled_b) || is_sfpu, "binary_ng Quasar-native: a filled operand on the FPU kernel");

    // The route of the op type; Dest where neither is defined.
    if (sfpu_route == SfpuRoute::kSrcS) {
        compute_defines["BINARY_SFPU_SRCS"] = "1";
    } else if (sfpu_route == SfpuRoute::kMixed) {
        compute_defines["BINARY_SFPU_MIXED"] = "1";
    }

    // A mapped program names each operand's mode and outer broadcast, for the reader and the compute. A dense program
    // defines none of them, and its kernels compile to their dense form.
    if (mapped) {
        for (auto* defines : {&reader_defines, &compute_defines}) {
            (*defines)["A_MODE"] = std::to_string(static_cast<uint32_t>(modes[0]));
            (*defines)["B_MODE"] = std::to_string(static_cast<uint32_t>(modes[1]));
            (*defines)["A_OUTER_BCAST"] = a_outer_bcast ? "1" : "0";
            (*defines)["B_OUTER_BCAST"] = b_outer_bcast ? "1" : "0";
            (*defines)["A_FILLED"] = filled_a ? "1" : "0";
            (*defines)["B_FILLED"] = filled_b ? "1" : "0";
        }
    }

    // --- Compute config (mirrors the descriptor factory). ---

    // unpack_modes: the descriptor sets UnpackToDest on all SFPU consumer CBs, but that is inert for
    // non-Float32 entries (and the DFB validator rejects UnpackToDest on a 32-bit format unless
    // enable_32_bit_dest is true). So set it only on compute-consumer DFBs whose format is Float32
    // (which forces fp32_dest_acc_en true). A Float32 FPU consumer must still carry an explicit entry,
    // which is UnpackToSrc. compute consumers: in0(pre_lhs), in1(pre_rhs), post_lhs, post_rhs.
    m2::ComputeHardwareConfig::ComputeUnpackModes unpack_modes;
    auto set_unpack_mode = [&](const m2::DFBSpecName& dfb, tt::DataFormat df) {
        if (df == tt::DataFormat::Float32) {
            unpack_modes.emplace(dfb, is_sfpu ? UnpackMode::UnpackToDest : UnpackMode::UnpackToSrc);
        }
    };
    // The rings the SFPU pipeline reads and writes (config_2xx); a listed ring takes no unpack mode.
    const bool a_through_srcs = sfpu_route == SfpuRoute::kSrcS || (sfpu_route == SfpuRoute::kMixed && !has_lhs_act);
    const bool b_through_srcs = sfpu_route == SfpuRoute::kSrcS || (sfpu_route == SfpuRoute::kMixed && has_lhs_act);
    m2::ComputeHardwareConfig::Compute2XXConfig sfpu_pipeline;
    const auto consume = [&](const m2::DFBSpecName& dfb, tt::DataFormat df, bool through_srcs) {
        if (through_srcs) {
            sfpu_pipeline.sfpu_pipeline_consumed_dfbs.push_back(dfb);
        } else {
            set_unpack_mode(dfb, df);
        }
    };
    if (has_main_ring) {
        consume(IN0, a_df, a_through_srcs);
        consume(IN1, b_df, b_through_srcs);
        if (sfpu_route != SfpuRoute::kDest) {
            sfpu_pipeline.sfpu_pipeline_produced_dfbs.push_back(OUT);
        }
    }
    if (tail_tiles > 0) {
        consume(IN0_TAIL, a_df, a_through_srcs);
        consume(IN1_TAIL, b_df, b_through_srcs);
        if (sfpu_route != SfpuRoute::kDest) {
            sfpu_pipeline.sfpu_pipeline_produced_dfbs.push_back(OUT_TAIL);
        }
    }
    if (post_a) {
        set_unpack_mode(POST_LHS, a_inter_df);
    }
    if (post_b) {
        set_unpack_mode(POST_RHS, b_inter_df);
    }
    // The SFPU kernel copies a held operand from its held ring, which in fp32 needs the same mode.
    if (held_a) {
        set_unpack_mode(HELD_LHS, a_df);
    }
    if (held_b) {
        set_unpack_mode(HELD_RHS, b_df);
    }

    // --- Kernels. ---
    m2::KernelSpec::CompilerOptions::Defines reader_defines_tbl;
    for (const auto& [k, v] : reader_defines) {
        reader_defines_tbl.emplace(k, v);
    }
    m2::KernelSpec::CompilerOptions::Defines writer_defines_tbl;
    for (const auto& [k, v] : writer_defines) {
        writer_defines_tbl.emplace(k, v);
    }
    m2::KernelSpec::CompilerOptions::Defines compute_defines_tbl;
    for (const auto& [k, v] : compute_defines) {
        compute_defines_tbl.emplace(k, v);
    }

    // Reader: publishes a borrowed shard or slice (borrowed operand) or reads it over the NoC (via
    // TensorAccessor(tensor::in0/in1)). A borrowed operand borrows via the DFB and needs a tensor binding
    // only for the tail copy, whose LocalTensorAccessor gives the shard's L1 base; every NoC-read operand is
    // bound — including a sharded input with a different shard spec, whose accessor is sharding-aware.
    m2::Group<m2::TensorBinding> reader_tensor_bindings;
    if (!a_borrowed || tail_tiles > 0) {
        reader_tensor_bindings.push_back(m2::TensorBinding{T_A, "in0"});
    }
    // A scalar b has no tensor, so no T_B binding; the reader still produces in1, with the scalar.
    if (!is_scalar && (!b_borrowed || tail_tiles > 0)) {
        reader_tensor_bindings.push_back(m2::TensorBinding{T_B, "in1"});
    }
    m2::Group<m2::DFBBinding> reader_dfb_bindings;
    if (has_main_ring) {
        reader_dfb_bindings.push_back(m2::ProducerOf(IN0, "in0"));
        reader_dfb_bindings.push_back(m2::ProducerOf(IN1, "in1"));
    }
    if (tail_tiles > 0) {
        reader_dfb_bindings.push_back(m2::ProducerOf(IN0_TAIL, "in0_tail"));
        reader_dfb_bindings.push_back(m2::ProducerOf(IN1_TAIL, "in1_tail"));
    }
    m2::Group<std::string> reader_rt_names = {
        "start_tile_id",
        "src_num_tiles",
        "dst_num_tiles",
        "dst_shard_width",
        "nD_stride",
        "d_stride",
        "n_stride",
        "c_stride",
        "D",
        "N",
        "C",
        "Ht",
        "Wt",
        "cND",
        "nD_stride_b",
        "d_stride_b",
        "n_stride_b",
        "c_stride_b",
        "src_num_tiles_b"};
    if (is_scalar) {
        reader_rt_names.push_back("packed_scalar");
    }
    // A mapped program's reader also takes the tile-dim and dim -6 strides of both Maps, and the output's dim -6.
    if (mapped) {
        for (const char* name :
             {"wt_stride", "ht_stride", "wt_stride_b", "ht_stride_b", "e_stride", "e_stride_b", "E"}) {
            reader_rt_names.push_back(name);
        }
    }
    // The bounds of a walk past pad slots, last, so that the other args keep their places.
    if (walk_pads) {
        reader_rt_names.push_back("valid_rows");
        reader_rt_names.push_back("valid_cols");
    }
    m2::KernelSpec reader_spec{
        .unique_id = READER,
        .source = std::filesystem::path(kernel_sources.reader),
        .num_threads = reader_threads,
        .compiler_options = {.defines = reader_defines_tbl},
        .dfb_bindings = reader_dfb_bindings,
        .tensor_bindings = reader_tensor_bindings,
        .compile_time_args = {{"dm_batch", cfg.dm_batch}, {"num_tcs", reader_num_tcs}},
        .runtime_arg_schema = {.runtime_arg_names = reader_rt_names},
        .hw_config = ttnn::create_reader_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    };

    m2::Group<m2::TensorBinding> writer_tensor_bindings;
    if (!c_borrowed || tail_tiles > 0) {
        writer_tensor_bindings.push_back(m2::TensorBinding{T_C, "out"});
    }
    m2::Group<m2::DFBBinding> writer_dfb_bindings;
    if (has_main_ring) {
        writer_dfb_bindings.push_back(m2::ConsumerOf(OUT, "out"));
    }
    if (tail_tiles > 0) {
        writer_dfb_bindings.push_back(m2::ConsumerOf(OUT_TAIL, "out_tail"));
    }
    m2::Group<std::string> writer_rt_names = {
        "start_tile_id", "dst_num_tiles", "dst_shard_width", "D", "N", "C", "Ht", "Wt", "cND"};
    if (walk_pads) {
        writer_rt_names.push_back("valid_rows");
        writer_rt_names.push_back("valid_cols");
    }
    m2::KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = std::filesystem::path(kernel_sources.writer),
        .num_threads = writer_threads,
        .compiler_options = {.defines = writer_defines_tbl},
        .dfb_bindings = writer_dfb_bindings,
        .tensor_bindings = writer_tensor_bindings,
        .compile_time_args = {{"dm_batch", cfg.dm_batch}, {"num_tcs", writer_num_tcs}},
        .runtime_arg_schema = {.runtime_arg_names = writer_rt_names},
        .hw_config = ttnn::create_writer_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    };

    // Compute: consumes pre_lhs/pre_rhs, produces out. When an operand has activations, the kernel both
    // produces (PREPROCESS writes) and consumes (binary op reads) its post DFB — a self-loop pair
    // (one PRODUCER + one CONSUMER binding on the same DFB, resolved intra-thread by default).
    m2::Group<m2::DFBBinding> compute_dfb_bindings;
    if (has_main_ring) {
        compute_dfb_bindings.push_back(m2::ConsumerOf(IN0, "pre_lhs"));
        compute_dfb_bindings.push_back(m2::ConsumerOf(IN1, "pre_rhs"));
        compute_dfb_bindings.push_back(m2::ProducerOf(OUT, "out"));
    }
    if (tail_tiles > 0) {
        compute_dfb_bindings.push_back(m2::ConsumerOf(IN0_TAIL, "pre_lhs_tail"));
        compute_dfb_bindings.push_back(m2::ConsumerOf(IN1_TAIL, "pre_rhs_tail"));
        compute_dfb_bindings.push_back(m2::ProducerOf(OUT_TAIL, "out_tail"));
    }
    if (post_a) {
        compute_dfb_bindings.push_back(m2::ProducerOf(POST_LHS, "post_lhs"));
        compute_dfb_bindings.push_back(m2::ConsumerOf(POST_LHS, "post_lhs"));
    }
    if (post_b) {
        compute_dfb_bindings.push_back(m2::ProducerOf(POST_RHS, "post_rhs"));
        compute_dfb_bindings.push_back(m2::ConsumerOf(POST_RHS, "post_rhs"));
    }
    // A staging ring is the same kind of self-loop pair.
    if (stage_a) {
        compute_dfb_bindings.push_back(m2::ProducerOf(STAGE_LHS, "stage_lhs"));
        compute_dfb_bindings.push_back(m2::ConsumerOf(STAGE_LHS, "stage_lhs"));
    }
    if (stage_b) {
        compute_dfb_bindings.push_back(m2::ProducerOf(STAGE_RHS, "stage_rhs"));
        compute_dfb_bindings.push_back(m2::ConsumerOf(STAGE_RHS, "stage_rhs"));
    }
    if (held_a) {
        compute_dfb_bindings.push_back(m2::ProducerOf(HELD_LHS, "held_lhs"));
        compute_dfb_bindings.push_back(m2::ConsumerOf(HELD_LHS, "held_lhs"));
    }
    if (held_b) {
        compute_dfb_bindings.push_back(m2::ProducerOf(HELD_RHS, "held_rhs"));
        compute_dfb_bindings.push_back(m2::ConsumerOf(HELD_RHS, "held_rhs"));
    }

    // Beside a held operand the compute follows the walk and both Maps: the reader's args of these names.
    constexpr std::array<const char*, 21> kWalkArgNames{
        "start_tile_id", "E",          "D",          "N",          "C",          "Ht",          "Wt",
        "nD_stride",     "e_stride",   "d_stride",   "n_stride",   "c_stride",   "ht_stride",   "wt_stride",
        "nD_stride_b",   "e_stride_b", "d_stride_b", "n_stride_b", "c_stride_b", "ht_stride_b", "wt_stride_b"};
    m2::Group<std::string> compute_rt_names = {"num_tiles"};
    if (held_a || held_b) {
        for (const char* name : kWalkArgNames) {
            compute_rt_names.push_back(name);
        }
    }
    if (op_type == BinaryOpType::ISCLOSE) {
        compute_rt_names.push_back("rtol_bits");
        compute_rt_names.push_back("atol_bits");
    }
    if (is_where) {
        compute_rt_names.push_back("where_scalar_bits");
    }

    // to_compute_hardware_config maps the common knobs; it deliberately leaves the per-DFB unpack_modes
    // default, so set it here.
    auto compute_hw = ttnn::to_compute_hardware_config(ttnn::ComputeKernelConfig{
        .math_fidelity = MathFidelity::HiFi4,
        .math_approx_mode = false,
        .fp32_dest_acc_en = fp32_dest_acc_en,
    });
    compute_hw.unpack_modes = unpack_modes;
    if (sfpu_route != SfpuRoute::kDest) {
        compute_hw.config_2xx = sfpu_pipeline;
    }

    m2::KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = std::filesystem::path(kernel_sources.compute),
        .num_threads = compute_threads,
        .compiler_options =
            {.include_paths = {std::filesystem::path(kComputeIncludeCommon), std::filesystem::path(kComputeIncludeDfb)},
             .defines = compute_defines_tbl},
        .dfb_bindings = compute_dfb_bindings,
        .compile_time_args = {{"num_tiles_per_cycle", num_tiles_per_cycle}},
        .runtime_arg_schema = {.runtime_arg_names = compute_rt_names},
        .hw_config = compute_hw,
    };

    // --- Placement + per-core runtime args (mirrors the descriptor factory's per-core loop). With an anchor:
    // its cores, each with the anchor's tile count. NoC path: split_work_to_cores over the worker grid, with
    // per-node num_tiles by group. Either way target_nodes is exactly the active cores (no dummy args). ---

    // Each operand's Map: its page stride per output dim, 0 for a dim of 1 (operand_walk.hpp). Same on every core.
    const uint32_t nD_stride = aHt * aWt * aC * aN * aD * aE * (aND > 1);
    const uint32_t e_stride = aHt * aWt * aC * aN * aD * (aE > 1);
    const uint32_t d_stride = aHt * aWt * aC * aN * (aD > 1);
    const uint32_t n_stride = aHt * aWt * aC * (aN > 1);
    const uint32_t c_stride = aHt * aWt * (aC > 1);
    const uint32_t nD_stride_b = bHt * bWt * bC * bN * bD * bE * (bND > 1);
    const uint32_t e_stride_b = bHt * bWt * bC * bN * bD * (bE > 1);
    const uint32_t d_stride_b = bHt * bWt * bC * bN * (bD > 1);
    const uint32_t n_stride_b = bHt * bWt * bC * (bN > 1);
    const uint32_t c_stride_b = bHt * bWt * (bC > 1);

    // The tile dims: a ROW operand has no tile rows to step, and a COL operand no tile columns.
    const uint32_t ht_stride = aWt * (aHt > 1);
    const uint32_t wt_stride = aWt > 1 ? 1u : 0u;
    const uint32_t ht_stride_b = bWt * (bHt > 1);
    const uint32_t wt_stride_b = bWt > 1 ? 1u : 0u;

    std::vector<CoreCoord> cores;
    CoreRangeSet core_group_1, core_group_2;
    uint32_t num_tiles_per_core_group_1 = 0, num_tiles_per_core_group_2 = 0;

    // Placement follows the anchor. A shard anchor places shard i on core i of the allocator's own core list,
    // which holds only the cores with a shard; the slice anchor places bank i on its core, every core of
    // op.worker_grid. Without an anchor, split_work_to_cores spreads the output tiles linearly across all of
    // op.worker_grid (the full sub-device TENSIX worker set returned by get_worker_grid, NOT a shard grid); for
    // a NoC-written sharded output the sharding-aware TensorAccessor maps each global output tile id to its
    // shard core, so the linear split need not be shard-aligned. Equal-shape no-broadcast means each core
    // processes the same tile count of all three operands: the anchor's, or its split_work_to_cores share.
    if (anchor.kind != AnchorKind::kNone) {
        cores = anchor.cores;
    } else {
        CoreRangeSet all_cores;
        std::tie(
            std::ignore,
            all_cores,
            core_group_1,
            core_group_2,
            num_tiles_per_core_group_1,
            num_tiles_per_core_group_2) = tt::tt_metal::split_work_to_cores(op.worker_grid, c_num_tiles, true);
        cores = corerange_to_cores(all_cores, std::nullopt, true);
    }
    TT_FATAL(!cores.empty(), "binary_ng Quasar-native: empty core set");

    m2::KernelRunArgs::RuntimeArgValues reader_args, writer_args, compute_args;

    const uint32_t isclose_rtol_bits = std::bit_cast<uint32_t>(op.rtol);
    const uint32_t isclose_atol_bits = std::bit_cast<uint32_t>(op.atol);

    // The scalar, packed in a's format, which the gate makes the format of in1, for the reader's fill (as
    // production's binary_ng packs it). The same value on every cluster. Quant never reaches this factory (gated out).
    const uint32_t packed_scalar = is_scalar ? pack_scalar_runtime_arg(*op.scalar, a.dtype(), /*is_quant*/ false) : 0u;
    // The scalar of where, rounded to bf16 to nearest even (torch's result for a Python scalar beside a bf16 tensor),
    // as fp32 bits for fill_tile_bitcast. A bf16 value fills a 16-bit DST exactly. The program hash holds the scalar: a
    // cache hit sets the tensor bindings only, not this arg.
    uint32_t where_scalar_bits = 0;
    if (is_where) {
        const float scalar = std::visit([](auto value) { return static_cast<float>(value); }, *op.scalar);
        where_scalar_bits = std::bit_cast<uint32_t>(static_cast<float>(bfloat16(scalar)));
    }

    std::set<CoreRange> target_ranges;
    uint32_t start_tile_id = 0;
    for (uint32_t i = 0; i < cores.size(); ++i) {
        const CoreCoord& core = cores[i];
        target_ranges.insert(CoreRange(core, core));
        const m2::NodeCoord node{static_cast<uint32_t>(core.x), static_cast<uint32_t>(core.y)};

        uint32_t a_num_tiles = 0, b_num_tiles = 0, c_num_tiles_core = 0;
        uint32_t c_start_id = 0, c_current_shard_width = 0;
        if (anchor.kind != AnchorKind::kNone) {
            // Each core computes its anchor's shard or bank slice. The count is the borrowed part, the same for
            // a, b and c; the tail tiles start right after it. c_start_id is the page of the core's tile 0, where
            // the walk of an operand that moves starts; the borrowed kernels do not read it.
            c_num_tiles_core = c_main_tiles;
            a_num_tiles = c_num_tiles_core;
            b_num_tiles = c_num_tiles_core;
            c_current_shard_width = anchor.shard_width;
            c_start_id = anchor_first_page(anchor, i);
            if (walk_pads) {
                const auto [valid_rows, valid_cols] = anchor_valid_bounds(anchor, i);
                for (auto* args : {&reader_args, &writer_args}) {
                    (*args)["valid_rows"][node] = valid_rows;
                    (*args)["valid_cols"][node] = valid_cols;
                }
            }
        } else {
            // Off the borrow path: split_work_to_cores gives this core's output tile count, walked
            // linearly from start_tile_id. Nothing is borrowed here, so every operand is NoC-read/written
            // and ignores src_num_tiles, walking dst_num_tiles instead; src_num_tiles is still set to the
            // per-core count for arg-shape parity. (c_current_shard_width stays 0, which the kernels read
            // only under HAS_SHARDING, i.e. never off the borrow path.)
            c_num_tiles_core = core_group_1.contains(core) ? num_tiles_per_core_group_1 : num_tiles_per_core_group_2;
            a_num_tiles = c_num_tiles_core;
            b_num_tiles = c_num_tiles_core;
            c_start_id = start_tile_id;
            start_tile_id += c_num_tiles_core;
        }

        reader_args["start_tile_id"][node] = c_start_id;
        reader_args["src_num_tiles"][node] = a_num_tiles;
        reader_args["dst_num_tiles"][node] = c_num_tiles_core;
        reader_args["dst_shard_width"][node] = c_current_shard_width;
        reader_args["nD_stride"][node] = nD_stride;
        reader_args["d_stride"][node] = d_stride;
        reader_args["n_stride"][node] = n_stride;
        reader_args["c_stride"][node] = c_stride;
        reader_args["D"][node] = cD;
        reader_args["N"][node] = cN;
        reader_args["C"][node] = cC;
        reader_args["Ht"][node] = cHt;
        reader_args["Wt"][node] = cWt;
        reader_args["cND"][node] = cND;
        reader_args["nD_stride_b"][node] = nD_stride_b;
        reader_args["d_stride_b"][node] = d_stride_b;
        reader_args["n_stride_b"][node] = n_stride_b;
        reader_args["c_stride_b"][node] = c_stride_b;
        reader_args["src_num_tiles_b"][node] = b_num_tiles;
        if (mapped) {
            reader_args["wt_stride"][node] = wt_stride;
            reader_args["ht_stride"][node] = ht_stride;
            reader_args["wt_stride_b"][node] = wt_stride_b;
            reader_args["ht_stride_b"][node] = ht_stride_b;
            reader_args["e_stride"][node] = e_stride;
            reader_args["e_stride_b"][node] = e_stride_b;
            reader_args["E"][node] = cE;
        }

        if (is_scalar) {
            reader_args["packed_scalar"][node] = packed_scalar;
        }
        writer_args["start_tile_id"][node] = c_start_id;
        writer_args["dst_num_tiles"][node] = c_num_tiles_core;
        writer_args["dst_shard_width"][node] = c_current_shard_width;
        writer_args["D"][node] = cD;
        writer_args["N"][node] = cN;
        writer_args["C"][node] = cC;
        writer_args["Ht"][node] = cHt;
        writer_args["Wt"][node] = cWt;
        writer_args["cND"][node] = cND;

        compute_args["num_tiles"][node] = c_num_tiles_core;
        if (held_a || held_b) {
            for (const char* name : kWalkArgNames) {
                compute_args[name][node] = reader_args[name][node];
            }
        }
        if (op_type == BinaryOpType::ISCLOSE) {
            compute_args["rtol_bits"][node] = isclose_rtol_bits;
            compute_args["atol_bits"][node] = isclose_atol_bits;
        }
        if (is_where) {
            compute_args["where_scalar_bits"][node] = where_scalar_bits;
        }
    }
    m2::NodeRangeSet target_nodes(target_ranges);

    // --- Assemble the spec. ---
    m2::WorkUnitSpec wu{
        .name = "binary_ng_quasar_native",
        .kernels = {READER, WRITER, COMPUTE},
        .target_nodes = target_nodes,
    };

    // A scalar has no b tensor, so it declares only T_A and T_C: the reader fills the in1 DFB from the packed
    // scalar, and no TensorParameter backs it.
    m2::Group<m2::TensorParameter> tensor_params = {{.unique_id = T_A, .spec = a.tensor_spec()}};
    if (!is_scalar) {
        tensor_params.push_back({.unique_id = T_B, .spec = b_opt->tensor_spec()});
    }
    tensor_params.push_back({.unique_id = T_C, .spec = c.tensor_spec()});

    m2::ProgramSpec spec{
        .name = "binary_ng_quasar_native",
        .kernels = {reader_spec, writer_spec, compute_spec},
        .dataflow_buffers = dfbs,
        .tensor_parameters = tensor_params,
        .work_units = {wu},
    };

    m2::ProgramRunArgs run_params;
    run_params.kernel_run_args = {
        m2::ProgramRunArgs::KernelRunArgs{.kernel = READER, .runtime_arg_values = std::move(reader_args)},
        m2::ProgramRunArgs::KernelRunArgs{.kernel = WRITER, .runtime_arg_values = std::move(writer_args)},
        m2::ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE, .runtime_arg_values = std::move(compute_args)},
    };
    // Bind each TensorParameter to its MeshTensor. For in-place add_ (a aliases c) both bindings
    // resolve to the same MeshTensor; the borrowed DFBs alias the same shard (permitted).
    run_params.tensor_args.emplace(T_A, m2::ProgramRunArgs::TensorArgument{a.mesh_tensor()});
    if (!is_scalar) {
        run_params.tensor_args.emplace(T_B, m2::ProgramRunArgs::TensorArgument{b_opt->mesh_tensor()});
    }
    run_params.tensor_args.emplace(T_C, m2::ProgramRunArgs::TensorArgument{c.mesh_tensor()});

    return ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_params),
        .op_owned_tensors = {},
    };
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

ttnn::device_operation::ProgramArtifacts BinaryNgDeviceOperation::ProgramFactoryQuasarNative::create_program_artifacts(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args, tensor_return_value_t& c) {
    return CMAKE_UNIQUE_NAMESPACE::create_native_artifacts(operation_attributes, tensor_args, c);
}

}  // namespace ttnn::operations::experimental::quasar::binary_ng
