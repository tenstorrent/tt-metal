// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <concepts>
#include <functional>
#include <optional>
#include <type_traits>
#include <utility>

#include <tt-metalium/data_formats/data_format.hpp>

#include "ttnn/operations/data_movement/squeeze/squeeze.hpp"
#include "ttnn/operations/data_movement/pad/pad.hpp"

#include <tt-metalium/utils/math.hpp>

#include "ttnn/tensor/types.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/operations/core/work_split/work_split_tilize.hpp"

namespace tt::tt_metal {
struct ProgramDescriptor;
struct TileDescriptor;
}  // namespace tt::tt_metal

namespace ttnn::operations::data_movement {

// 32-bit Dest covers true 32-bit datums and the 8-bit integer formats BH reconstructs via int-FPU.
inline bool requires_32bit_dest(tt::DataFormat fmt) {
    return fmt == tt::DataFormat::Float32 || fmt == tt::DataFormat::Int32 || fmt == tt::DataFormat::UInt32 ||
           fmt == tt::DataFormat::UInt8 || fmt == tt::DataFormat::Int8;
}
inline bool requires_32bit_dest(tt::tt_metal::DataType dtype) {
    return dtype == tt::tt_metal::DataType::FLOAT32 || dtype == tt::tt_metal::DataType::INT32 ||
           dtype == tt::tt_metal::DataType::UINT32 || dtype == tt::tt_metal::DataType::UINT8 ||
           dtype == tt::tt_metal::DataType::INT8;
}

// UnpackMode::UnpackToDest lowers to UnpackToDestFp32 which bypasses SrcA; only 32-bit formats
// are safe. 8-bit integer formats must stay on the SrcA/int-FPU path.
inline bool requires_unpack_to_dest(tt::DataFormat fmt) {
    return fmt == tt::DataFormat::Float32 || fmt == tt::DataFormat::Int32 || fmt == tt::DataFormat::UInt32;
}
inline bool requires_unpack_to_dest(tt::tt_metal::DataType dtype) {
    return dtype == tt::tt_metal::DataType::FLOAT32 || dtype == tt::tt_metal::DataType::INT32 ||
           dtype == tt::tt_metal::DataType::UINT32;
}

// A tilize compute kernel on Quasar needs a 32-bit Dest for an INT32 input, which Quasar unpacks only into Dest,
// and for a FLOAT32 output, since Quasar's packer can't write a 16-bit Dest into a Float32 tile (#68925).
inline bool quasar_tilize_needs_32_bit_dest(tt::tt_metal::DataType input, tt::tt_metal::DataType output) {
    return input == tt::tt_metal::DataType::INT32 || output == tt::tt_metal::DataType::FLOAT32;
}

// The bytes a tensor-args slice reader reads from page 0 of its start or end index tensor: the num_dims 4-byte
// indices, rounded up to the index buffer's alignment. The read then stays inside page 0's allocation, which is
// aligned_page_size() bytes, instead of running past a small index buffer (and past the end of L1 when that buffer
// sits at the top of an L1 bank, #69788).
inline uint32_t slice_index_tensor_read_bytes(const Tensor& index_tensor, uint32_t num_dims, const char* name) {
    const uint32_t index_bytes = num_dims * static_cast<uint32_t>(sizeof(uint32_t));
    TT_FATAL(
        index_tensor.dtype() == tt::tt_metal::DataType::INT32 || index_tensor.dtype() == tt::tt_metal::DataType::UINT32,
        "Tensor-args slice: the {} tensor must be INT32 or UINT32 (the reader takes its words as integers), but has "
        "dtype {}",
        name,
        index_tensor.dtype());
    const auto* buffer = index_tensor.buffer();
    TT_FATAL(
        buffer->page_size() >= index_bytes,
        "Tensor-args slice: the {} tensor's first page must hold all {} indices ({} B), but its page is {} B",
        name,
        num_dims,
        index_bytes,
        buffer->page_size());
    return tt::round_up(index_bytes, buffer->alignment());
}

// Datacopy ops (clone/copy/sharding/tilize) convert dtype via the unpack/pack format conversion,
// which reinterprets integer<->float bits instead of converting the value. Only pairs listed here
// preserve values; others must go through ttnn.typecast's SFPU kernel.
inline bool is_datacopy_safe_dtype_conversion(tt::tt_metal::DataType src, tt::tt_metal::DataType dst) {
    using tt::tt_metal::DataType;
    if (src == dst) {
        return true;
    }
    // Float formats convert between each other through the packer (precision only, no value drift).
    if (tt::tt_metal::is_floating_point(src) && tt::tt_metal::is_floating_point(dst)) {
        return true;
    }
    // Same-bit-width integer aliases: packer keeps the bit pattern and the value is preserved.
    const bool int32_uint32 =
        (src == DataType::INT32 && dst == DataType::UINT32) || (src == DataType::UINT32 && dst == DataType::INT32);
    const bool uint8_wide_int = src == DataType::UINT8 && (dst == DataType::INT32 || dst == DataType::UINT32);
    return int32_uint32 || uint8_wide_int;
}

// SrcA turns a BFLOAT16 NaN into inf and -0.0 into +0.0 (#67719); as UInt16 the same bits pass through unchanged.
// Only for compute kernels that move data without arithmetic (tilize, transpose, untilize): never use it where the
// FPU/SFPU does math on the values. Quasar has no UInt16 unpack, so it keeps Float16_b.
inline tt::DataFormat bit_exact_compute_format(tt::DataFormat fmt, tt::ARCH arch) {
    return fmt == tt::DataFormat::Float16_b && arch != tt::ARCH::QUASAR ? tt::DataFormat::UInt16 : fmt;
}

// Deprecated: use requires_unpack_to_dest(fmt) directly. Kept until all callers migrate.
inline bool needs_fp32_unpack_to_dest(bool fp32_dest_acc_en, tt::tt_metal::DataType dtype) {
    return fp32_dest_acc_en && requires_unpack_to_dest(dtype);
}

// fp32 -> bf16 datacopy: a 32-bit DEST makes the packer round to nearest instead of the 16-bit-DEST
// unpacker truncating. Side effect: the packer saturates NaN -> inf and -0.0 -> +0.0 (SFPU typecast too).
// TODO(#70123): packer rounds ties away from zero; unify with the ties-to-even of typecast/moreh_arange/host.
inline bool datacopy_rounds_fp32_to_bf16(tt::ARCH arch, tt::DataFormat input_format, tt::DataFormat output_format) {
    return arch != tt::ARCH::QUASAR && input_format == tt::DataFormat::Float32 &&
           output_format == tt::DataFormat::Float16_b;
}

ttnn::Shape squeeze_shape_to_ND(const ttnn::Shape& output_shape, uint32_t);
ttnn::Shape squeeze_shape_to_4D(const ttnn::Shape& output_shape);
ttnn::Shape squeeze_shape_to_3D(const ttnn::Shape& output_shape);
ttnn::Tensor squeeze_from_ND_to_4D(
    const ttnn::Tensor& tensor, const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt);
ttnn::Shape unsqueeze_shape_to_3D(const ttnn::Shape& shape);
ttnn::Shape unsqueeze_shape_to_4D(const ttnn::Shape& shape);

ttnn::Shape unsqueeze_shape_to_nd(const ttnn::Shape& shape, uint32_t n);

ttnn::Shape squeeze_or_unsqueeze_shape_to_ND(const ttnn::Shape& shape, uint32_t n);

// True when a MemoryConfig is genuinely ND-sharded: ND_SHARDED, or an nd_shard_spec with no 2D
// shard_spec. Reshape stages these through an interleaved intermediate rather than the 2D paths.
bool is_nd_sharded_memory_config(const tt::tt_metal::MemoryConfig& mem_config);

// True when two configs describe the same physical layout, ignoring how they were built.
// MemoryConfig::operator== is provenance-sensitive: on mixed creation paths it compares both the 2D
// shard_spec and the nd_shard_spec, so a tensor whose ND spec normalized to 2D (both specs
// populated) never compares equal to an explicit 2D-sharded config with the same resolved
// shard_spec, and a no-op gate keyed on operator== reshards into a byte-identical layout. Only that
// mixed 2D case is relaxed; a genuinely ND config is still compared by operator== alone.
bool is_functionally_same_memory_config(
    const tt::tt_metal::MemoryConfig& config_a, const tt::tt_metal::MemoryConfig& config_b);

// Drop a normalized config's nd_shard_spec, keeping the equivalent 2D shard_spec. A config built
// from an NdShardSpec that TensorSpec normalized to 2D keeps both specs, and buffer creation always
// prefers the nd spec, so a shape-changing op must drop the one sized for the old shape or
// allocation aborts on its rank. Only fires when both specs are present; the allocation flags are
// carried over by hand because the 3-arg MemoryConfig ctor does not.
tt::tt_metal::MemoryConfig drop_normalized_nd_shard_spec(const tt::tt_metal::MemoryConfig& mem_config);

// Re-derive an ND shard spec for a reshaped output when the ND config was inherited from the input.
// The input's per-core shard was sized for the input shape, so reusing it over-pads a differently
// shaped output; instead keep the grid/orientation/strategy and split the output into the same
// number of shards per dim, adapting rank via squeeze/unsqueeze if the reshape changes rank. Tiled
// inner dims are tile-aligned and clamped to the padded dim.
tt::tt_metal::MemoryConfig derive_nd_shard_spec_for_reshaped_output(
    const tt::tt_metal::MemoryConfig& src_cfg,
    const ttnn::Shape& src_padded_shape,
    const ttnn::Shape& out_padded_shape,
    bool is_tiled);

// Estimate NOC transfer cycles for a batch of transactions.
// Returns {bw_cycles, latency_cycles} — BW is the steady-state transfer time,
// latency is the per-transaction pipeline startup cost. Callers can model
// pipelining by separating these: max(bw_terms...) + sum(latency_terms).
std::pair<uint32_t, uint32_t> get_cycles_for_transaction_size(
    uint32_t transaction_size, bool is_dram, bool is_local, uint32_t num_transactions, tt::ARCH arch, bool is_read);
int common_tm_bw_model(
    const Tensor& input_tensor,
    const Tensor& output_tensor,
    bool output_only = false,
    int compute_cycles = 0,
    bool per_faceline = false,
    bool split_op = false,
    bool bcast_local = false,
    bool concat_op = false);

// Extra staging CBs (e.g. tilize block factory's c_1) must pass staging_bytes_per_tile / fixed_staging_bytes.
uint32_t get_estimated_size_of_cbs(
    const Tensor& input_tensor_a,
    uint32_t input_single_tile_size,
    uint32_t output_single_tile_size,
    uint32_t num_tiles_per_row,
    uint32_t staging_bytes_per_tile = 0,
    uint32_t fixed_staging_bytes = 0);

uint32_t get_max_l1_space(const Tensor& input_tensor_a);

// L1 per worker core the allocator can ever hand out, independent of current occupancy.
uint32_t get_static_l1_space(const Tensor& input_tensor_a);

// One set of buffers, sized for a single block width.
//
// The `_multi_core_block[_interleaved]` tilize and untilize factories split work into blocks and
// hand cores one of two block widths (the full width, and a narrower cliff-row width). A block's
// width fixes the size of the buffers that carry it, and that size is a *correctness* property
// rather than a performance one, because one endpoint of the block buffer walks a whole block as
// raw contiguous L1 rather than page by page:
//
//   * tilize: the reader fills a whole block through one raw linear write starting at
//     `get_write_ptr()`, and `cb_push_back` requires the producer to write contiguously -- it only
//     wraps when the write pointer lands exactly on `fifo_limit` ("producer always writes into
//     contiguous memory, it cannot wrap").
//   * untilize: the writer takes `get_read_ptr()` once per block and walks the block's rows
//     forward from it, so the consumer likewise reads a contiguous run and cannot wrap mid-block.
//
// Either way, a buffer whose size is not an exact multiple of the block pushed into it overruns
// into its neighbour instead of wrapping.
//
// So each block width gets its own set of buffers, with its own indices, sized for that width,
// rather than one set of indices re-used at different sizes on disjoint cores (issue #51305). The
// sets live on disjoint core ranges, so L1 usage is unchanged: a core allocates only the set
// belonging to its own block width.
//
// This is shared rather than private to each factory because every factory using the model must
// apply the *same* index and sizing rules -- a private copy can drift and reintroduce the
// corruption the split prevents.
struct BlockBufferSet {
    // Per-row DRAM-alignment staging buffer (a reader-private scratchpad). Only the tilize
    // direction needs it: there the *reader* touches DRAM and must fix up alignment before the
    // block lands in L1. Untilize reads whole tile pages in and writes sticks out, so it has no
    // staging buffer and leaves this unset -- `push_buffer_set` then emits only input and output.
    std::optional<uint8_t> staging_index;
    uint8_t input_index = 0;   // row-major block the reader fills and compute tilizes (untilize: the
                               // tilized block the reader fills and compute untilizes)
    uint8_t output_index = 0;  // block compute produces and the writer drains
    uint32_t block_tiles = 0;  // block width in tiles -- the page count of input/output
    tt::tt_metal::CoreRangeSet core_ranges;

    bool empty() const { return core_ranges.empty(); }
};

// The block work split plus the two buffer sets derived from it.
//
// Shared so every `_multi_core_block[_interleaved]` factory -- tilize, tilize_with_val_padding,
// untilize and untilize_with_unpadding -- applies one set of index and sizing rules. A private copy
// per factory drifts, and a CB-index or sizing change landing in only some of them silently
// reintroduces the overrun BlockBufferSet exists to prevent. What legitimately differs between the
// callers is passed in, not forked: see BlockDirection and BlockCoreOrder.
//
// Tile sizes are passed in rather than derived from a Tile: the factories compute them differently
// (`Tile::get_tile_size`, which folds in runtime L1 alignment, versus the constexpr
// `tt::tile_size`) and unifying that here would quietly change CB sizes.
//
// Call this only on a cache miss. It is **not** reproducible on a later cache hit: the block-size
// limit folds in `get_max_l1_space`, which reads live L1 occupancy
// (`lowest_occupied_compute_l1_address`), and the program cache does not key on that. Two calls
// with identical attributes and tensor specs can therefore split differently, so anything the
// cache-hit hook needs must be recorded in the program at miss time rather than recomputed.
struct BlockPlan {
    ttnn::BlockSplitWH split;
    BlockBufferSet full;
    BlockBufferSet cliffrow;

    // Reader/writer kernels are emitted as one (reader, writer) pair per non-empty set, in
    // full-then-cliffrow order, ahead of the compute kernels.
    uint32_t num_dm_pairs() const { return (full.empty() ? 0u : 1u) + (cliffrow.empty() ? 0u : 1u); }
};

// Which way the block factory runs. This selects the two things that genuinely differ between the
// directions, both of which are correctness-relevant:
//
//   * Staging. Only the tilize direction's reader touches DRAM row by row and has to fix up
//     alignment before the block lands in L1, so only it gets a staging buffer -- and only it has
//     to reserve room for one when computing the block-size limit. Untilize reads whole tile pages
//     in and writes sticks out, so its sets leave `staging_index` unset.
//   * Which shape drives the split. Tilize splits over the *output* (tiled) shape, untilize over
//     the *input* (tiled) shape. For plain untilize the two are the same, but for
//     untilize_with_unpadding the output is smaller, and splitting over it would under-count the
//     tiles that actually have to be read.
enum class BlockDirection : uint8_t {
    Tilize,
    Untilize,
};

// The order the work split hands cores out in. A factory's runtime-arg loop must walk its cores in
// the SAME order the split assigned them, or a core's args land on another core's buffer set. The
// two orders are not interchangeable, so each factory passes the one its loop already uses:
//
//   ColumnMajor - `corerange_to_cores(grid)`, i.e. the CoreRangeSet work-split overload. Pair with
//                 a loop over `corerange_to_cores(available_grid)`.
//   RowMajor    - the CoreCoord work-split overload, which walks (x, y) across the full grid. Pair
//                 with a loop over `grid_to_cores(ncores, x, y, /*row_wise=*/true)`.
//
// RowMajor cannot be combined with `sub_core_grids`, since the CoreCoord overload has no way to
// honour a restricted grid.
enum class BlockCoreOrder : uint8_t {
    ColumnMajor,
    RowMajor,
};

BlockPlan make_block_plan(
    BlockDirection direction,
    BlockCoreOrder core_order,
    const Tensor& input_tensor,
    const Tensor& output_tensor,
    uint32_t input_single_tile_size,
    uint32_t output_single_tile_size,
    uint32_t tile_height,
    uint32_t tile_width,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids,
    std::optional<uint32_t> max_block_tiles = std::nullopt);

// Widest row-major block the Quasar unpacker may tilize in one pass. On the RTL emulator a
// tilize_with_val_padding block of 191 or more tiles never completes (176 does; emu-quasar-2x3
// sweep, #56622), so Quasar keeps every tilize block at or under this width.
constexpr uint32_t QUASAR_MAX_TILIZE_BLOCK_TILES = 128;

// The part of make_block_plan's split that free L1 (and `max_block_tiles`) decides. When the
// unconstrained block is over that limit, the split falls back to the smaller `sizes` (nullopt if
// none fits); everything else in the plan follows from the shapes and the grid. Two calls with
// equal attributes and tensor specs build the same plan exactly when this is equal, so a
// compute_program_hash can key on it per dispatch without building the plan. Pass the same
// `max_block_tiles` as to make_block_plan. The output is given by its padded shape, since a hash has
// no output tensor.
struct BlockL1Fit {
    bool limited = false;
    std::optional<ttnn::NcoresWHsb> sizes;
};

BlockL1Fit block_l1_fit(
    BlockDirection direction,
    BlockCoreOrder core_order,
    const Tensor& input_tensor,
    const ttnn::Shape& output_padded_shape,
    uint32_t input_single_tile_size,
    uint32_t output_single_tile_size,
    uint32_t tile_height,
    uint32_t tile_width,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids,
    std::optional<uint32_t> max_block_tiles = std::nullopt);

// The buffer set whose block width this core was assigned. Asserts the core belongs to exactly one
// set: an unmatched core silently defaulting to `full_set` would bind the wrong-width buffers, and
// a downstream size check only catches that when the widths happen to differ numerically.
const BlockBufferSet& buffer_set_for_core(const BlockPlan& plan, const tt::tt_metal::CoreCoord& core);

// Append the CBDescriptors for one buffer set: input, output, and -- only if the set declares a
// `staging_index` -- the staging buffer ahead of them. `dram_alignment` and `tile_height` size the
// staging buffer and are unused by a set without one.
//
// `tile` is the only other factory-specific piece -- a factory that supports non-default tile
// shapes passes its TileDescriptor so the input/output buffers carry it; one that is fixed to the
// standard tile leaves it unset.
void push_buffer_set(
    tt::tt_metal::ProgramDescriptor& desc,
    const BlockBufferSet& set,
    uint32_t input_single_tile_size,
    uint32_t output_single_tile_size,
    tt::DataFormat input_cb_data_format,
    tt::DataFormat output_cb_data_format,
    uint32_t dram_alignment,
    uint32_t tile_height,
    const std::optional<tt::tt_metal::TileDescriptor>& tile = std::nullopt);

// reserved_l1_bytes_per_core: per-core L1 that is not yet allocated at the time of this
// call but provably will be before the program's circular buffers are placed -- most
// notably the op's own output buffer. Interleaved L1 buffers are allocated top-down while
// static CBs grow bottom-up from the allocator base, so ignoring the pending output
// buffer overestimates the room available to the CBs and can route to a factory whose
// CBs then collide with it.
bool is_enough_space(
    const Tensor& input_tensor_a,
    uint32_t input_single_tile_size,
    uint32_t output_single_tile_size,
    uint32_t num_tiles_per_row,
    uint32_t staging_bytes_per_tile = 0,
    uint32_t fixed_staging_bytes = 0,
    uint32_t reserved_l1_bytes_per_core = 0);

// Per-core L1 footprint that `output_memory_config` will require for a tensor of
// `output_padded_shape`/`output_dtype`, or 0 if it will not live in L1. Mirrors what the L1
// allocator will actually take for the buffer (see the definition), so that a routing decision
// made on this reservation is never more permissive than the program factory it predicts.
//
// If the TensorSpec cannot be constructed (unsupported dtype/layout combination) and
// `require_constructible` is false, this falls back to reserving nothing -- the pre-existing
// behavior for callers that treat a failed reservation as advisory. Callers that use the return
// value to decide eligibility for a path with no other correctness backstop (e.g. concat's
// unaligned-width routing) should pass `require_constructible = true` so an unconstructible spec
// throws instead of silently making the eligibility check more permissive than it should be.
uint32_t get_pending_l1_output_reservation(
    const Tensor& input_tensor_a,
    const ttnn::Shape& output_padded_shape,
    const MemoryConfig& output_memory_config,
    DataType output_dtype,
    Layout output_layout,
    bool require_constructible = false);

// The dtype the untilize family (untilize, untilize_with_unpadding and the codegen untilize) emits
// for `input_dtype`: block floats cannot exist in ROW_MAJOR, so a BFLOAT8_B input is written out as
// BFLOAT16. The device operations' compute_output_specs and the composites' L1 accounting (output
// tile size, pending L1 output reservation) must all agree on this, so they all go through here.
// MX tiles (Quasar) are expanded to Float16_b by the unpacker and cannot exist in ROW_MAJOR either, so they
// also come out as BFLOAT16.
constexpr DataType untilize_output_dtype(DataType input_dtype) {
    return (input_dtype == DataType::BFLOAT8_B || tt::tt_metal::is_mx(input_dtype)) ? DataType::BFLOAT16 : input_dtype;
}

ttnn::Tensor pad_to_tile_vol(
    const ttnn::Tensor& tensor, float value, bool use_multicore, const std::optional<MemoryConfig>& memory_config);

uint32_t wrap_index(int index, int size);

uint16_t float_to_uint16(float f);

uint32_t pack_two_uint16_into_uint32(std::pair<uint16_t, uint16_t> two_uint16s);

// Packs `value` as `dtype` into a 32-bit word; 16-bit types fill both halves, UINT8 fills all four bytes,
// UINT8 and 32-bit integers truncate, integer types saturate.
uint32_t pack_scalar_into_uint32(DataType dtype, float value);

// Whether an interleaved TILE tensor's padded shape differs from the default one for its logical shape, as after
// tilize_with_val_padding to a larger padded shape. Copies that walk its tiles in order onto a layout with the
// default padding, such as a sharded one, then misplace every tile row after the first. Only 32x32 tiles count, since
// the rebuild takes no other tile.
bool has_non_default_tile_padding(const ttnn::Tensor& tensor);

// Whether such a tensor has a whole padding tile before a data tile in page order. When all of them come last, as
// with only extra tile rows in a single-batch tensor or extra entries in its outermost dim, the pages of the default
// tile grid are a prefix of its pages and copying that prefix in order is already right.
bool padding_tiles_precede_data(const ttnn::Tensor& tensor);

// Rebuilds a tensor with non-default tile padding on the default tile grid of its logical shape, on sub_core_grids when
// given; other tensors are returned as they are.
ttnn::Tensor with_default_tile_padding(
    const ttnn::Tensor& tensor, const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids = std::nullopt);

// For a preallocated `output` with whole padding tiles past its logical shape, which a device op that writes its pages
// in the order of the default tile grid cannot fill: a tensor of the same shape, dtype, layout and memory config with
// the default padding for the op to write, and the copy of that result into `output`, which keeps every value's bits.
// The copy uses the whole device grid, so a caller given sub_core_grids has to reject such an output.
ttnn::Tensor allocate_with_default_padding(const ttnn::Tensor& output);
void copy_into_padded_output(const ttnn::Tensor& result, const ttnn::Tensor& output);

// transpose and permute take an INT32 pad value as the int32's bit pattern carried in the float, which is how the
// INT32 max/min reductions pass their sentinels. Converts a numeric pad value, as a Python caller gives it, to that
// form; other dtypes pass through.
float numeric_pad_value_to_op_pad_value(DataType dtype, float value);

template <typename OpOutputType, typename... OpInputTypes>
struct MassagedOperationParams {
    using OwnedArgsType = std::tuple<std::decay_t<OpInputTypes>...>;
    using PredicateFunc = std::function<bool(OpInputTypes...)>;
    using PreTransformFunc = std::function<OwnedArgsType(OpInputTypes...)>;
    using PostTransformFunc = std::function<OpOutputType(const OpOutputType&)>;
    using OpType = std::function<OpOutputType(OpInputTypes...)>;

    PredicateFunc predicate;           // Function to determine if formatting should be applied
    PreTransformFunc pre_transform;    // Function to pre-process input arguments
    PostTransformFunc post_transform;  // Function to post-process the operation output
    OpType operation;                  // The main operation to be performed
};

template <typename OpOutputType, typename... OpInputTypes>
class MassagedOperation {
public:
    using OwnedArgsType = std::tuple<std::decay_t<OpInputTypes>...>;
    using PredicateFunc = std::function<bool(OpInputTypes...)>;
    using PreTransformFunc = std::function<OwnedArgsType(OpInputTypes...)>;
    // post transform takes the output and optionally the args; it may use
    // the args in order to know if it needs to post process the output.
    using PostTransformFunc = std::function<OpOutputType(const OpOutputType&)>;
    using OpType = std::function<OpOutputType(OpInputTypes...)>;

    MassagedOperation(const MassagedOperationParams<OpOutputType, OpInputTypes...>& params) :
        predicate_(params.predicate),
        pre_transform_(params.pre_transform),
        post_transform_(params.post_transform),
        operation_(params.operation) {}

    bool should_format(OpInputTypes... args) const { return predicate_(args...); }

    OwnedArgsType pre_format(OpInputTypes... args) const { return pre_transform_(args...); }

    OpOutputType post_format(const OpOutputType& output) const { return post_transform_(output); }

    OpOutputType operator()(OpInputTypes... args) const {
        if (should_format(args...)) {
            auto formatted_input = pre_format(args...);
            auto op_output = std::apply(operation_, formatted_input);
            return post_format(op_output);
        }
        return operation_(args...);
    }

    MassagedOperation sequence(const MassagedOperation& other) {
        std::shared_ptr<bool> t1_required = std::make_shared<bool>(false);
        std::shared_ptr<bool> t2_required = std::make_shared<bool>(false);
        std::shared_ptr<bool> t1_then_t2_required = std::make_shared<bool>(false);

        auto merged_predicate =
            [p1 = this->predicate_, p2 = other.predicate_, t1_required, t2_required](OpInputTypes... args) -> bool {
            if (p1(args...)) {
                *t1_required = true;
            }
            if (p2(args...)) {
                *t2_required = true;
            }
            return *t1_required or * t2_required;
        };

        auto merged_pre_transform = [t1 = this->pre_transform_,
                                     t2 = other.pre_transform_,
                                     p1 = this->predicate_,
                                     p2 = other.predicate_,
                                     t1_required,
                                     t2_required,
                                     t1_then_t2_required](OpInputTypes... args) -> OwnedArgsType {
            if (*t1_required) {
                auto transformed_args = t1(args...);
                if (std::apply(p2, transformed_args)) {
                    *t1_then_t2_required = true;
                    return std::apply(t2, transformed_args);
                }
                return transformed_args;
            }
            if (*t2_required) {
                return t2(args...);
            }
            return std::make_tuple(args...);
        };

        auto merged_post_transform =
            [t1 = this->post_transform_, t2 = other.post_transform_, t1_then_t2_required, t1_required, t2_required](
                OpOutputType output) -> OpOutputType {
            if (*t1_then_t2_required) {
                // we go backwards for post-transform
                auto t2_output = t2(output);
                auto t1_output = t1(t2_output);
                return t1_output;
            }
            if (*t1_required) {
                return t1(output);
            }
            if (*t2_required) {
                return t2(output);
            }
            return output;
        };

        return MassagedOperation(MassagedOperationParams<OpOutputType, OpInputTypes...>{
            .predicate = merged_predicate,
            .pre_transform = merged_pre_transform,
            .post_transform = merged_post_transform,
            .operation = this->operation_});
    }

    // getters for all private members
    PredicateFunc get_predicate() const { return predicate_; }
    PreTransformFunc get_pre_transform() const { return pre_transform_; }
    PostTransformFunc get_post_transform() const { return post_transform_; }
    OpType get_operation() const { return operation_; }

    // setters for all private members
    void set_predicate(PredicateFunc predicate) { predicate_ = std::move(predicate); }
    void set_pre_transform(PreTransformFunc pre_transform) { pre_transform_ = pre_transform; }
    void set_post_transform(PostTransformFunc post_transform) { post_transform_ = post_transform; }
    void set_operation(OpType operation) { operation_ = operation; }

private:
    PredicateFunc predicate_;
    PreTransformFunc pre_transform_;
    PostTransformFunc post_transform_;
    OpType operation_;
};

ttnn::Shape compute_padded_shape(
    ttnn::Shape logical_shape,
    uint32_t tile_height = tt::constants::TILE_HEIGHT,
    uint32_t tile_width = tt::constants::TILE_WIDTH);

/**
 * Pads a shape to align with tile dimensions
 * @param unpadded_shape Original shape to be padded
 * @return Padded shape aligned to tile dimensions
 */
ttnn::Shape pad_to_tile_shape(const ttnn::Shape& unpadded_shape);

enum class ShardStrategy { BLOCK, HEIGHT, WIDTH };

// Helper function for creating a sharded memory configuration for a tensor
// based on its logical shape, a shard strategy and orientation, and a core
// grid. Optionally, you may pass a preferred shard shape to use. If not
// provided, the shard shape will be inferred from the tensor shape and the
// shard strategy.
ttnn::MemoryConfig create_sharded_memory_config(
    const ttnn::Shape& logical_shape,
    const tt::tt_metal::CoreRangeSet& core_grid,
    const ShardStrategy& strategy,
    const tt::tt_metal::ShardOrientation& orientation,
    std::optional<std::array<uint32_t, 2>> shard_shape = std::nullopt,
    const tt::tt_metal::Layout& layout = tt::tt_metal::Layout::ROW_MAJOR);

std::pair<uint32_t, std::array<uint32_t, 2>> tensor_coord_to_height_sharded_coord(
    const std::span<const uint32_t>& tensor_shape,
    const std::span<const uint32_t>& shard_shape,
    const std::span<const uint32_t>& tensor_coord);

uint32_t get_num_pages(const ttnn::Tensor& tensor);

// B/W-sh → shard_W*E (feeds split branch); other sharded → buffer->aligned_page_size() (16-aligned L1 stride).
uint32_t per_shard_page_size_bytes(const ttnn::Tensor& tensor, uint32_t row_bytes);

// True for a BLOCK/WIDTH-sharded memory config whose shard row (shard width * element_size) is not a
// multiple of the buffer alignment. For an RM buffer with such a config, one page is one shard row,
// and the device stores pages at the aligned page size. The kernel-side TensorAccessor uses a single
// page size both as the distance between pages and, in `noc_async_*_sharded`, as the bytes moved per
// page, so one value is correct for both uses only when the shard row is a multiple of the alignment.
// Always false for HEIGHT sharding. TensorSpec requires a HEIGHT-sharded tensor's shard width to equal
// the tensor width, so for RM one page is a whole tensor row, which `noc_async_*_sharded` moves in a
// single transfer of the size the caller asks for, using the page size only as the distance between pages.
bool has_subaligned_shard_row(
    const tt::tt_metal::distributed::MeshDevice& device,
    const tt::tt_metal::MemoryConfig& memory_config,
    uint32_t element_size);

// has_subaligned_shard_row on `tensor`'s device. False for a host or deallocated tensor, which has no device to
// read the alignment from: it never reaches a device program, and the operation's validation rejects it.
bool has_subaligned_shard_row(
    const ttnn::Tensor& tensor, const tt::tt_metal::MemoryConfig& memory_config, uint32_t element_size);

// True for a ROW_MAJOR tensor whose rows each span several pages (BLOCK or WIDTH sharding, or an ND shard
// narrower than the row) when one page, a shard row, is not a multiple of the buffer alignment. That is
// has_subaligned_shard_row for the tensor's actual spec: it also covers ND shard specs, and it is false for a
// shard as wide as the row, which `noc_async_*_sharded` move in one transfer.
bool has_subaligned_split_row(
    const tt::tt_metal::distributed::MeshDevice& device, const tt::tt_metal::TensorSpec& spec);

// True for a ROW_MAJOR tensor whose squeezed page grid no longer says how many pages a row has, so
// `noc_async_*_sharded` place every row after the first at the wrong pages. Either the rows span several pages
// and the buffer folds the shard's outer dims into them (e.g. a BLOCK/WIDTH shard one row high on two or more
// shard columns), or a shard as wide as the row leaves the row count as the grid's innermost dim (an ND shard
// whose height doesn't divide the tensor's).
bool has_folded_split_row(const tt::tt_metal::TensorSpec& spec);

// True when `noc_async_*_sharded` can't move this tensor's rows correctly: has_subaligned_split_row or
// has_folded_split_row.
bool needs_interleaved_row_staging(
    const tt::tt_metal::distributed::MeshDevice& device, const tt::tt_metal::TensorSpec& spec);

namespace detail {

// False when no ROW_MAJOR tensor with this config has rows that span several pages. An ND shard spec can be
// HEIGHT sharding for one shape and split the rows of the output an operation reindexes it to, so it counts.
bool may_split_rows(const tt::tt_metal::MemoryConfig& memory_config);

using ShardRowLaunch = std::function<Tensor(const Tensor&, const std::optional<tt::tt_metal::MemoryConfig>&)>;

Tensor launch_through_interleaved(
    const Tensor& input,
    const tt::tt_metal::TensorSpec& output_spec,
    const std::optional<Tensor>& preallocated_output,
    const ShardRowLaunch& launch,
    bool stage_input,
    bool stage_output);

}  // namespace detail

// compute_output_spec() returns the spec the operation gives its output.
template <typename F>
concept OutputSpecFn = std::invocable<F&> && std::convertible_to<std::invoke_result_t<F&>, tt::tt_metal::TensorSpec>;

// launch(input, explicit_output_config) launches the operation and returns its output.
template <typename F>
concept ShardRowLaunchFn =
    std::invocable<F&, const Tensor&, const std::optional<tt::tt_metal::MemoryConfig>&> &&
    std::convertible_to<
        std::invoke_result_t<F&, const Tensor&, const std::optional<tt::tt_metal::MemoryConfig>&>,
        Tensor>;

// Launches a device operation whose kernels move ROW_MAJOR rows with `noc_async_{read,write}_sharded` so that
// it never gets a tensor whose rows those helpers can't move (needs_interleaved_row_staging). They move a full
// aligned page per shard row, so for a sub-aligned split row they drop or misplace part of every row (#58402
// item 17), and on a folded page grid they misplace every row after the first (#67023). Such an input is copied
// to interleaved memory of its buffer type first. Such an output is written to interleaved memory of its buffer
// type, then copied into the memory config the operation would have given it, or into `preallocated_output`.
// - `output_memory_config`: the output config the operation was given. Only used to skip the check cheaply.
// - `compute_output_spec()`: the spec the operation gives its output for `input` when there is no
//   `preallocated_output`.
// - `launch(input, std::nullopt)` launches the operation as requested. `launch(input, config)` launches it with
//   `config` as its explicit output config and without the preallocated output.
template <OutputSpecFn ComputeOutputSpec, ShardRowLaunchFn Launch>
Tensor launch_with_aligned_shard_rows(
    const Tensor& input,
    const tt::tt_metal::MemoryConfig& output_memory_config,
    const std::optional<Tensor>& preallocated_output,
    ComputeOutputSpec&& compute_output_spec,
    Launch&& launch) {
    // A host or deallocated input has no device to read the alignment from. Launch it as requested, so the
    // operation's own validation rejects it.
    const auto* device = input.device();
    if (device != nullptr && input.layout() == tt::tt_metal::Layout::ROW_MAJOR &&
        (detail::may_split_rows(input.memory_config()) || detail::may_split_rows(output_memory_config) ||
         (preallocated_output.has_value() && detail::may_split_rows(preallocated_output->memory_config())))) {
        // Some operations' compute_output_specs ignore a preallocated output, which is what they write to.
        const tt::tt_metal::TensorSpec output_spec =
            preallocated_output.has_value() ? preallocated_output->tensor_spec() : compute_output_spec();
        const bool stage_input = needs_interleaved_row_staging(*device, input.tensor_spec());
        const bool stage_output = needs_interleaved_row_staging(*device, output_spec);
        if (stage_input || stage_output) {
            return detail::launch_through_interleaved(
                input, output_spec, preallocated_output, launch, stage_input, stage_output);
        }
    }
    // Skipping the output-spec check when neither config may split rows relies on no operation deriving a WIDTH,
    // BLOCK or ND output from a HEIGHT or interleaved config. None of the wrapped operations does: they keep the
    // given config's layout and reindex into ND only from an ND config. Fold passes its input's config here as a
    // stand-in for the output config it synthesizes, which keeps the input's layout. The output is checked in every
    // build, so an operation that breaks this fails instead of returning wrong values.
    Tensor output = launch(input, std::nullopt);
    TT_FATAL(
        input.layout() != tt::tt_metal::Layout::ROW_MAJOR ||
            !needs_interleaved_row_staging(*output.device(), output.tensor_spec()),
        "An operation launched without staging produced a row-major output with sub-aligned or folded split rows");
    return output;
}

bool codegen_supported_on_arch(const ttnn::Tensor& input);

// Rejects an empty sub_core_grids before any host work: the work splits divide by its core count.
void validate_sub_core_grids_not_empty(const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids);

// Rejects a TILE tensor whose tile is not 32x32: the kernels behind op_name address 32x32 tiles only.
void validate_default_tile(
    const ttnn::Tensor& tensor, std::string_view op_name, std::string_view tensor_label = "the input");

}  // namespace ttnn::operations::data_movement
