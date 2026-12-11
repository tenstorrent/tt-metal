// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "update_padded_kv_cache_device_operation.hpp"
#include "ttnn/operations/experimental/quasar/deepseek_prefill/pack_scaled_fp8_kv_cache/pack_scaled_fp8_kv_cache.hpp"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <utility>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/specification/tensor_spec_relaxations.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/ccl/common/host/mesh_ring_plan.hpp"
#include "ttnn/operations/experimental/quasar/deepseek_prefill/chip_position/chip_position_table.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::quasar::deepseek_prefill::update_padded_kv_cache {

using namespace tt::tt_metal;
using namespace tt::constants;

namespace {

// Mesh extent along a shard axis (0 = rows, 1 = cols). Both the SP factor and the TP factor are this
// lookup; validate_runtime_args already rejects a non-2D mesh, so there are only the two axes.
uint32_t mesh_axis_extent(const ttnn::distributed::MeshDeviceView& mesh_view, uint32_t axis) {
    return (axis == 0) ? mesh_view.num_rows() : mesh_view.num_cols();
}

// TP dedup factor: the extent of the TP axis, or 1 when the cache is TP-replicated (tp_axis unset).
// Every site that needs it goes through here so validation and the program factory cannot disagree.
uint32_t tp_dedup_factor(const ttnn::distributed::MeshDeviceView& mesh_view, const std::optional<uint32_t>& tp_axis) {
    return tp_axis.has_value() ? mesh_axis_extent(mesh_view, *tp_axis) : 1;
}

// Input rows this call writes: the window, or every row from the offset on. Validation and the program factory
// share it so they agree.
uint32_t written_input_rows(
    const UpdatePaddedKvCacheDeviceOperation::operation_attributes_t& args, uint32_t input_seq) {
    return args.input_rows.value_or(input_seq - std::min(input_seq, args.input_row_offset));
}

bool has_input_window(const UpdatePaddedKvCacheDeviceOperation::operation_attributes_t& args, uint32_t input_seq) {
    return args.input_row_offset != 0 || written_input_rows(args, input_seq) != input_seq;
}

// A tensor's key as Metal 2.0 matches it under match_padded_shape_only: its whole TensorLayout (Alignment
// included) plus its padded shape. An absent tensor keys as nullopt, so presence is keyed too.
std::optional<std::uint64_t> padded_key(const std::optional<Tensor>& tensor) {
    if (!tensor.has_value()) {
        return std::nullopt;
    }
    return tt::tt_metal::hash_tensorspec_with_relaxation(tensor->tensor_spec(), {.match_padded_shape_only = true});
}

// Window offset in page-rows. A windowed call is a plain page copy (no rope / scales), so a page-row is one token
// row for a ROW_MAJOR cache and one tile row otherwise. The cache-miss and cache-hit paths both use this, so a hit
// patches the same value the miss set.
uint32_t input_row_offset_page_rows(
    const UpdatePaddedKvCacheDeviceOperation::operation_attributes_t& args, const Tensor& cache) {
    return args.input_row_offset / (cache.layout() == Layout::ROW_MAJOR ? 1 : TILE_HEIGHT);
}

// Reader kernel is reused from the kv_cache fill path — purely (input, num_tiles, src_start).
// Writer is a forked variant that derives `start_id` on-device from the per-request `slot_idx` and
// `kv_actual_global` plus the structural common rt-args (`my_sp_coord`/`sp_factor`/`layer_idx` etc.).
// Those per-request values reach the writer one of two ways (chosen by whether the slot_idx /
// kv_actual_global tensors are supplied; both keep them out of the program hash so one cached program
// per layer is reused):
//   - metadata path: read on-device from 1-element uint32 tensors (tensor bindings, so their addresses
//     are refreshed on cache hits) — off the host dispatch path, so the op is traceable.
//   - scalar path: passed as the slot_idx / kv_actual_global common runtime args and patched on cache hits by
//     MeshWorkloadFactory::override_runtime_arguments.
constexpr auto kReaderKernelPath =
    "ttnn/cpp/ttnn/operations/experimental/quasar/deepseek_prefill/update_padded_kv_cache/device/kernels/dataflow/"
    "reader_update_padded_kv_cache.cpp";
constexpr auto kWriterKernelPath =
    "ttnn/cpp/ttnn/operations/experimental/quasar/deepseek_prefill/update_padded_kv_cache/device/kernels/dataflow/"
    "writer_update_padded_kv_cache.cpp";

constexpr auto kComputeKernelPath =
    "ttnn/cpp/ttnn/operations/experimental/quasar/untilize_with_unpadding/device/kernels/compute/"
    "untilize_variable_num_blocks.cpp";

const KernelSpecName READER{"reader"};
const KernelSpecName WRITER{"writer"};
const KernelSpecName COMPUTE{"compute"};
const DFBSpecName SRC_DFB{"src"};
const DFBSpecName UNTILIZED_DFB{"untilized"};
const DFBSpecName ROPE_DFB{"rope"};
const TensorParamName CACHE{"cache"};
const TensorParamName INPUT{"input"};
const TensorParamName SLOT_IDX{"slot_idx"};
const TensorParamName KV_ACTUAL_GLOBAL{"kv_actual_global"};
const TensorParamName VALID_GLOBAL{"valid_global"};
const TensorParamName ROPE{"rope"};
const TensorParamName SCALES{"scales"};

constexpr uint32_t kNumInputPagesDoubleBuffered = 2;
// L1 scratch the writer reads each 1-element metadata tensor into (element [0], 4 bytes): slot_idx,
// kv_actual_global, then valid_global, one after another. Sized to hold a 4B uint32 page; rounded up to a 16B
// alignment-friendly size.
const ScratchpadSpecName META_SCRATCH{"meta"};
// The reader needs its OWN scratch: under tp_axis it reads kv_actual_global on-device to derive its
// source-row mapping, and it runs concurrently with the writer on the same core -- sharing META_SCRATCH
// would race the writer's own metadata reads.
const ScratchpadSpecName READER_META_SCRATCH{"reader_meta"};
constexpr uint32_t kMetadataBytes = 16;
// The kernels' chip table entry for `coord`: its position on the linearized sp*tp axis.
uint32_t linear_coord_of(
    const UpdatePaddedKvCacheDeviceOperation::operation_attributes_t& args,
    const UpdatePaddedKvCacheDeviceOperation::tensor_args_t& tensor_args,
    const ttnn::MeshCoordinate& coord) {
    const auto& cache = tensor_args.cache;
    uint32_t sp_coord;
    if (args.cluster_axis.has_value()) {
        sp_coord = ::ttnn::ccl::get_linearized_index_from_physical_coord(cache, coord, args.cluster_axis);
    } else {
        // Complete-mesh cache ownership follows the tensor's declared canonical row-major topology. An
        // allocate-on-device tensor's storage coordinate vector may use a different internal order;
        // using that order would rotate the wrong cache shard after a nonzero kv_actual_global.
        //
        // This value is ALREADY the linearized sp*tp position the block-cyclic math wants:
        // row-major over the full mesh is exactly sp_coord*tp + tp_coord. tp_axis is rejected in this
        // mode, so tp_factor collapses to 1 and linear_coord reduces to this index unchanged.
        const auto& topology_coords = cache.tensor_topology().mesh_coords();
        const auto it = std::find(topology_coords.begin(), topology_coords.end(), coord);
        TT_FATAL(it != topology_coords.end(), "cache mesh coordinate {} is absent from its tensor topology", coord);
        sp_coord = static_cast<uint32_t>(std::distance(topology_coords.begin(), it));
    }
    // KV dedup: linearize sp and tp into ONE block-cyclic axis of size sp*tp (linear = sp_coord*tp + tp_coord).
    // tp_axis==nullopt => tp_factor=1 collapses this.
    const uint32_t tp_factor = tp_dedup_factor(cache.device()->get_view(), args.tp_axis);
    const uint32_t tp_coord = args.tp_axis.has_value()
                                  ? ::ttnn::ccl::get_linearized_index_from_physical_coord(cache, coord, args.tp_axis)
                                  : 0;
    return sp_coord * tp_factor + tp_coord;
}

// The whole-mesh chip table, if any; create_program_artifacts_at and create_mesh_workload_artifacts both decide
// through this.
std::optional<std::vector<uint32_t>> whole_mesh_chip_table(
    const UpdatePaddedKvCacheDeviceOperation::operation_attributes_t& args,
    const UpdatePaddedKvCacheDeviceOperation::tensor_args_t& tensor_args) {
    const auto& cache = tensor_args.cache;
    return chip_lookup_table(
        *cache.device(), cache.device_storage().get_coords(), [&](const ttnn::MeshCoordinate& coord) {
            return linear_coord_of(args, tensor_args, coord);
        });
}

// The window offset is not hashed, so its bounds are checked on every call, before anything divides by the
// window's rows.
void validate_input_window(
    const UpdatePaddedKvCacheDeviceOperation::operation_attributes_t& args,
    const UpdatePaddedKvCacheDeviceOperation::tensor_args_t& tensor_args) {
    const uint32_t rows = tensor_args.input.padded_shape()[-2];
    if (!has_input_window(args, rows)) {
        return;
    }
    const uint32_t window = written_input_rows(args, rows);
    // Compare without adding: offset + window can wrap in uint32_t.
    TT_FATAL(
        args.input_row_offset % TILE_HEIGHT == 0 && window > 0 && window <= rows &&
            args.input_row_offset <= rows - window,
        "input row window [{}, {}) must be non-empty, 32-row aligned and inside the input's {} rows",
        args.input_row_offset,
        uint64_t{args.input_row_offset} + window,
        rows);
}

// Runtime-arg checks shared by the cache-miss and cache-hit paths. The structural checks
// (cluster_axis, tp_axis, layer_idx, 2D mesh) run on both paths. The slot_idx/kv_actual_global value
// checks run only on the SCALAR path: there those are host values, so range/alignment/overflow can be
// enforced; on the METADATA path they live in device tensors (can't be read host-side without a
// device read-back) and are the caller's responsibility (host-side, where the payload is packed).
void validate_runtime_args(
    const UpdatePaddedKvCacheDeviceOperation::operation_attributes_t& args,
    const UpdatePaddedKvCacheDeviceOperation::tensor_args_t& tensor_args) {
    validate_input_window(args, tensor_args);
    TT_FATAL(
        !args.cluster_axis.has_value() || *args.cluster_axis < 2,
        "cluster_axis must be 0, 1, or None for a complete-mesh row-major cache; got {}",
        args.cluster_axis);
    if (args.tp_axis.has_value()) {
        const uint32_t tp_axis = args.tp_axis.value();
        // Complete-mesh mode already linearizes BOTH mesh axes into one block-cyclic order, so a
        // separately named TP axis has nothing left to describe and would double-count the extent.
        TT_FATAL(
            args.cluster_axis.has_value(),
            "tp_axis ({}) requires an explicit cluster_axis; complete-mesh mode (cluster_axis=None) already "
            "spans both mesh axes",
            tp_axis);
        TT_FATAL(tp_axis == 0 || tp_axis == 1, "tp_axis ({}) must be 0 or 1", tp_axis);
        TT_FATAL(
            tp_axis != *args.cluster_axis,
            "tp_axis ({}) must differ from cluster_axis ({})",
            tp_axis,
            *args.cluster_axis);
        // tp_axis used to be scalar-only here: the reader took this chip's 1/tp source window from the
        // HOST kv_actual_global, which the metadata path leaves at 0 while the writer reads the real value
        // on-device -- the two disagreed for any chunk start that was not window-aligned. The reader now
        // performs the SAME on-device read (see reader_update_padded_kv_cache.cpp), so both derive the
        // start from one value and the combination is sound.
        TT_FATAL(
            !tensor_args.slot_idx.has_value() || tensor_args.kv_actual_global.has_value(),
            "tp_axis on the metadata path needs the kv_actual_global tensor: the reader derives its "
            "source-row mapping from it on-device.");
    }
    TT_FATAL(
        args.layer_idx < args.num_layers,
        "layer_idx {} out of range for num_layers {}",
        args.layer_idx,
        args.num_layers);
    // The cache is sharded across a 2D mesh; the kernel derives sp_factor from the mesh extent.
    const auto& cache = tensor_args.cache;
    // Checked here rather than only in the miss validator because device() is dereferenced on the next
    // line and returns nullptr for host storage, so on a hit the fault would land there instead.
    TT_FATAL(
        cache.storage_type() == StorageType::DEVICE,
        "cache must be on device, but its storage type is {}",
        cache.storage_type());
    const auto& mesh_view = cache.device()->get_view();
    TT_FATAL(mesh_view.is_mesh_2d(), "update_padded_kv_cache requires a 2D mesh");
    if (!args.cluster_axis.has_value()) {
        const uint32_t mesh_size = mesh_view.num_rows() * mesh_view.num_cols();
        TT_FATAL(
            ttnn::operations::ccl::common::has_row_major_mesh_coordinates(cache) &&
                ttnn::operations::ccl::common::has_row_major_mesh_coordinates(tensor_args.input),
            "update_padded_kv_cache cluster_axis=None requires row-major tensor coordinates");
        const uint32_t cache_shard_factor = ttnn::operations::ccl::common::tensor_dim_shard_factor(cache, 2);
        const uint32_t input_shard_factor =
            ttnn::operations::ccl::common::tensor_dim_shard_factor(tensor_args.input, 2);
        TT_FATAL(
            cache_shard_factor == mesh_size && input_shard_factor == mesh_size,
            "update_padded_kv_cache cluster_axis=None requires cache and input sequence dim 2 sharded across all "
            "{} mesh devices (got cache factor {}, input factor {}; cache distribution {}, placements {}, rank {})",
            mesh_size,
            cache_shard_factor,
            input_shard_factor,
            cache.tensor_topology().distribution_shape(),
            cache.tensor_topology().placements(),
            cache.logical_shape().rank());
    }

    // One clamp form per path; mixing them would silently ignore one.
    TT_FATAL(
        !tensor_args.valid_global.has_value() || tensor_args.slot_idx.has_value(),
        "valid_global tensor requires the metadata path (pass slot_idx/kv_actual_global as tensors too)");
    TT_FATAL(
        !(args.valid_global.has_value() && tensor_args.slot_idx.has_value()),
        "scalar valid_global cannot be combined with the metadata path; pass the valid_global TENSOR instead");

    // create_descriptor's TILE branch derives its page size, Wt/input_Ht/cache_HtWt and the
    // writer_tile_height compile arg from the architectural 32x32 constants, and the tile is absent
    // from compute_program_hash. Checked here rather than in the miss validator so it also runs on the
    // cache-hit path, where a non-standard tile would otherwise alias onto a cached 32x32 program.
    const auto require_standard_tile = [](const Tensor& tensor, const char* name, bool untilize = false) {
        if (tensor.layout() != Layout::TILE) {
            return;
        }
        const auto tile = tensor.tensor_spec().tile();
        if (untilize) {
            TT_FATAL(
                !tile.get_transpose_within_face() && !tile.get_transpose_of_faces(),
                "split-input untilize requires ordinary face order for {}",
                name);
        }
        TT_FATAL(
            tile.get_height() == TILE_HEIGHT && tile.get_width() == TILE_WIDTH,
            "update_padded_kv_cache does not currently support tiles other than 32x32, but {} has a {}x{} "
            "tile",
            name,
            tile.get_height(),
            tile.get_width());
    };
    require_standard_tile(cache, "cache");
    require_standard_tile(tensor_args.input, "input", tensor_args.rope.has_value() && !tensor_args.scales.has_value());

    // The copy path requires matching dtype/layout; the split-input path validates its
    // tiled BF16 inputs or row-major scaled-FP8 fields below. Check these on hits too.
    TT_FATAL(
        cache.dtype() == tensor_args.input.dtype(),
        "cache and input dtype must match (got {} and {})",
        cache.dtype(),
        tensor_args.input.dtype());
    TT_FATAL(
        tensor_args.rope.has_value() || cache.layout() == tensor_args.input.layout(),
        "cache and input layout must match (got {} and {})",
        cache.layout(),
        tensor_args.input.layout());

    TT_FATAL(!tensor_args.scales.has_value() || tensor_args.rope.has_value(), "scales requires a RoPE input");
    if (tensor_args.scales.has_value()) {
        namespace packed = ttnn::operations::experimental::quasar::deepseek_prefill::pack_scaled_fp8_kv_cache;
        const auto& input = tensor_args.input;
        TT_FATAL(
            cache.layout() == Layout::ROW_MAJOR && cache.dtype() == DataType::FP8_E4M3,
            "scaled split write requires ROW_MAJOR FP8 cache");
        TT_FATAL(
            cache.padded_shape()[-1] == packed::PACKED_ROW_BYTES, "scaled cache row width must match packed format");
        TT_FATAL(
            input.padded_shape().rank() == 4 && input.padded_shape()[0] == 1 && input.padded_shape()[1] == 1,
            "scaled split inputs must be 4D single-batch, single-head");
        const auto validate_field = [&](const Tensor& field, DataType dtype, uint32_t width, Layout layout) {
            TT_FATAL(
                field.storage_type() == StorageType::DEVICE && field.device() == cache.device() && field.is_allocated(),
                "scaled split inputs must be allocated on the cache device");
            TT_FATAL(
                field.layout() == layout && field.dtype() == dtype && !field.is_sharded(),
                "scaled split input has incorrect layout, dtype or memory layout");
            TT_FATAL(
                field.padded_shape().rank() == 4 && field.logical_shape()[-1] == width &&
                    field.padded_shape()[-1] == width,
                "scaled split input width must match packed format without padding");
            for (uint32_t dim = 0; dim < 3; ++dim) {
                TT_FATAL(
                    field.padded_shape()[dim] == input.padded_shape()[dim] &&
                        field.logical_shape()[dim] == input.logical_shape()[dim],
                    "scaled split inputs must have identical leading shapes");
            }
        };
        validate_field(input, DataType::FP8_E4M3, packed::LATENT_WIDTH, Layout::ROW_MAJOR);
        validate_field(*tensor_args.scales, DataType::FLOAT32, packed::SCALE_WIDTH, Layout::ROW_MAJOR);
        TT_FATAL(
            tensor_args.rope->layout() == Layout::ROW_MAJOR || tensor_args.rope->layout() == Layout::TILE,
            "scaled split RoPE must be ROW_MAJOR or TILE");
        require_standard_tile(*tensor_args.rope, "rope", true);
        validate_field(*tensor_args.rope, DataType::BFLOAT16, packed::ROPE_WIDTH, tensor_args.rope->layout());
    } else if (tensor_args.rope.has_value()) {
        const auto& input = tensor_args.input;
        const auto& rope = *tensor_args.rope;
        TT_FATAL(
            cache.layout() == Layout::ROW_MAJOR && cache.dtype() == DataType::BFLOAT16,
            "split-input cache write requires ROW_MAJOR BF16 cache");
        TT_FATAL(
            input.layout() == Layout::TILE && input.dtype() == DataType::BFLOAT16,
            "split-input cache write requires TILE BF16 latent");
        TT_FATAL(
            rope.storage_type() == StorageType::DEVICE && rope.device() == cache.device() &&
                input.device() == cache.device(),
            "split inputs must be on the cache device");
        TT_FATAL(
            rope.layout() == Layout::TILE && rope.dtype() == DataType::BFLOAT16,
            "split-input cache write requires TILE BF16 RoPE");
        require_standard_tile(rope, "rope", true);
        TT_FATAL(!input.is_sharded() && !rope.is_sharded(), "split inputs must be interleaved");
        const auto& shape = input.padded_shape();
        const auto& rope_shape = rope.padded_shape();
        TT_FATAL(
            shape.rank() == 4 && rope_shape.rank() == 4 && shape[0] == 1 && shape[1] == 1,
            "split inputs must be 4D single-batch, single-head tensors");
        for (uint32_t dim = 0; dim < 3; ++dim) {
            TT_FATAL(
                shape[dim] == rope_shape[dim] && input.logical_shape()[dim] == rope.logical_shape()[dim],
                "split inputs must have identical leading shapes");
        }
        TT_FATAL(
            shape[3] % TILE_WIDTH == 0 && rope_shape[3] % TILE_WIDTH == 0 && input.logical_shape()[3] == shape[3] &&
                rope.logical_shape()[3] == rope_shape[3],
            "split input widths must be tile-aligned without padding");
        TT_FATAL(cache.padded_shape()[3] == shape[3] + rope_shape[3], "cache width must equal latent plus RoPE width");
    }

    // Metadata-path invariant: the two per-request tensors are supplied together or not at all.
    // The path is selected on `slot_idx.has_value()`, but create_descriptor / override_runtime_arguments
    // dereference `kv_actual_global` unconditionally whenever slot_idx is set — a mismatched optional
    // state would crash there, so reject it up front with a clear message.
    TT_FATAL(
        tensor_args.slot_idx.has_value() == tensor_args.kv_actual_global.has_value(),
        "metadata tensors slot_idx and kv_actual_global must be supplied together (got slot_idx={}, "
        "kv_actual_global={})",
        tensor_args.slot_idx.has_value(),
        tensor_args.kv_actual_global.has_value());
    // Validate the structural properties the writer kernel assumes of each metadata tensor (device,
    // UINT32, ROW_MAJOR, single-element, non-sharded) here, so a malformed tensor fails host-side with a
    // clear message instead of a hard-to-debug device-side read. Values stay off the host dispatch path.
    if (tensor_args.slot_idx.has_value()) {
        auto validate_meta = [&cache](const Tensor& meta, const char* name) {
            TT_FATAL(meta.storage_type() == StorageType::DEVICE, "metadata tensor {} must be on device", name);
            TT_FATAL(meta.dtype() == DataType::UINT32, "metadata tensor {} must be UINT32", name);
            TT_FATAL(meta.layout() == Layout::ROW_MAJOR, "metadata tensor {} must be ROW_MAJOR", name);
            TT_FATAL(
                meta.logical_volume() == 1,
                "metadata tensor {} must be a single element (got {})",
                name,
                meta.logical_volume());
            TT_FATAL(!meta.is_sharded(), "metadata tensor {} must not be sharded", name);
            // The writer resolves meta.mesh_buffer().address() against cache.device(); a tensor on a
            // different mesh device would bake the wrong address and fail obscurely downstream.
            TT_FATAL(meta.device() == cache.device(), "metadata tensor {} must be on the same device as cache", name);
            // Each metadata tensor has its own TensorAccessorArgs, so their memory configs may differ.
        };
        validate_meta(tensor_args.slot_idx.value(), "slot_idx");
        validate_meta(tensor_args.kv_actual_global.value(), "kv_actual_global");
        if (tensor_args.valid_global.has_value()) {
            validate_meta(tensor_args.valid_global.value(), "valid_global");
        }
    }

    if (!tensor_args.slot_idx.has_value()) {
        // The writer divides kv_actual_global by TILE_HEIGHT to get its tile offset, so it must be aligned.
        TT_FATAL(
            args.kv_actual_global % TILE_HEIGHT == 0,
            "kv_actual_global ({}) must be tile-aligned (a multiple of {})",
            args.kv_actual_global,
            TILE_HEIGHT);
        const uint32_t num_slots = cache.padded_shape()[0] / args.num_layers;
        TT_FATAL(args.slot_idx < num_slots, "slot_idx ({}) out of range for num_slots ({})", args.slot_idx, num_slots);

        // This chunk is written at a per-chip offset derived from kv_actual_global; what must fit the
        // global cache capacity (sp_factor*tp_factor slabs of cache_seq tokens each) is what the write
        // stores: the whole padded slab without a clamp, only the real tokens (rounded up to 32) with
        // one. sp_factor = mesh extent along cluster_axis, or the whole mesh when it is nullopt.
        // tp_factor is 1 unless the cache is TP-deduped (TP is rejected in complete-mesh mode, so the
        // two never stack).
        const uint32_t sp_factor = ttnn::ccl::get_topological_dimension(cache, args.cluster_axis);
        const uint32_t tp_factor = tp_dedup_factor(mesh_view, args.tp_axis);

        const uint32_t input_seq = written_input_rows(args, tensor_args.input.padded_shape()[-2]);
        if (tp_factor > 1) {
            // A chip's 1/tp window is contiguous in the flattened (head, seq) page space only for a single
            // head -- which is what both GLM KV caches (KVPE width 576, index width 128) are.
            TT_FATAL(
                tensor_args.input.padded_shape()[1] == 1,
                "TP-sharding (tp_axis set) requires a single head dim (got {})",
                tensor_args.input.padded_shape()[1]);
            TT_FATAL(
                input_seq % tp_factor == 0, "input seq ({}) must be divisible by tp_factor ({})", input_seq, tp_factor);
        }

        // chunk_global uses PHYSICAL sp: TP chips share the same input rows (they are replicated), they
        // do not add tokens. But the cache is sharded across sp*tp, so its global capacity multiplies both.
        const uint32_t chunk_global_tokens = sp_factor * input_seq;
        const uint32_t global_cache_capacity = sp_factor * tp_factor * cache.padded_shape()[-2];
        if (args.valid_global.has_value()) {
            const uint32_t valid_global = args.valid_global.value();
            TT_FATAL(
                valid_global >= args.kv_actual_global,
                "valid_global ({}) must be >= kv_actual_global ({}): the real tokens end at or after the "
                "chunk's write offset",
                valid_global,
                args.kv_actual_global);
            TT_FATAL(
                valid_global <= args.kv_actual_global + chunk_global_tokens,
                "valid_global ({}) exceeds this chunk's window [{}, {}); one call writes at most one chunk",
                valid_global,
                args.kv_actual_global,
                args.kv_actual_global + chunk_global_tokens);
            const uint32_t write_end = tt::round_up(valid_global, TILE_HEIGHT);
            TT_FATAL(
                write_end <= global_cache_capacity,
                "valid_global ({} tok, {} written after page-row rounding) would overflow global cache "
                "capacity ({})",
                valid_global,
                write_end,
                global_cache_capacity);
        } else {
            TT_FATAL(
                args.kv_actual_global + chunk_global_tokens <= global_cache_capacity,
                "kv_actual_global ({}) + chunk_global ({}) would overflow global cache capacity ({}). Pass "
                "valid_global to clamp the write to the real tokens and keep the padded tail out of the cache.",
                args.kv_actual_global,
                chunk_global_tokens,
                global_cache_capacity);
        }
    }
}

}  // namespace

UpdatePaddedKvCacheDeviceOperation::program_factory_t UpdatePaddedKvCacheDeviceOperation::select_program_factory(
    const operation_attributes_t& /*args*/, const tensor_args_t& /*tensor_args*/) {
    return MeshWorkloadFactory{};
}

void UpdatePaddedKvCacheDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    validate_input_window(args, tensor_args);
    const auto& cache = tensor_args.cache;
    const auto& input = tensor_args.input;

    // cache storage is pinned in validate_runtime_args so it also runs on hits.
    TT_FATAL(input.storage_type() == StorageType::DEVICE, "input must be on device");

    // Layout / dtype gating. The op is a pure page copy, so it supports both TILE and ROW_MAJOR;
    // the page-unit math in create_descriptor branches on layout. The two formats are mutually
    // exclusive per dtype family:
    //   - block-float (bfloat8_b/bfloat4_b) carries a per-face shared exponent and is tile-only.
    //   - fp8_e4m3 is ROW_MAJOR-only (Blackhole) in ttnn today.
    // cache-vs-input dtype and layout agreement lives in validate_runtime_args so it also runs on hits.
    TT_FATAL(input.layout() == Layout::TILE || input.layout() == Layout::ROW_MAJOR, "layout must be TILE or ROW_MAJOR");
    if (tt::tt_metal::is_block_float(input.dtype())) {
        TT_FATAL(input.layout() == Layout::TILE, "block-float dtypes (bfloat8_b/bfloat4_b) require TILE layout");
    }
    if (input.dtype() == DataType::FP8_E4M3) {
        TT_FATAL(input.layout() == Layout::ROW_MAJOR, "FP8_E4M3 requires ROW_MAJOR layout");
    }
    if (has_input_window(args, input.padded_shape()[-2])) {
        TT_FATAL(
            !tensor_args.rope.has_value() && !tensor_args.scales.has_value() && !args.tp_axis.has_value() &&
                !input.is_sharded(),
            "an input row window supports only the plain page copy of an interleaved input (no rope/scales/tp_axis)");
    }
    // The per-element-tensor (metadata) path works in both layouts: the writer's page-row unit is the
    // `writer_tile_height` compile arg (TILE_HEIGHT for TILE, 1 for ROW_MAJOR), so no layout guard is
    // needed here.

    const auto& cache_shape = cache.padded_shape();
    const auto& input_shape = input.padded_shape();
    TT_FATAL(cache_shape.rank() == 4, "cache must be 4D (got rank {})", cache_shape.rank());
    TT_FATAL(input_shape.rank() == 4, "input must be 4D (got rank {})", input_shape.rank());
    TT_FATAL(tensor_args.rope.has_value() || cache_shape[-1] == input_shape[-1], "cache and input head dim must match");
    TT_FATAL(cache_shape[1] == input_shape[1], "cache and input num-heads dim must match");

    const uint32_t cache_seq = cache_shape[-2];
    // With an input row window the written chunk is the window, not the whole input.
    const uint32_t input_seq = written_input_rows(args, input_shape[-2]);
    // Seq / offset arithmetic stays tile-granular (multiples of 32) in BOTH layouts: the writer's
    // update_idxt boundary math counts tile-rows even when ROW_MAJOR makes each page a single token
    // row, so input/cache seq must be 32-aligned regardless of layout.
    TT_FATAL(input_seq % TILE_HEIGHT == 0, "input seq dim ({}) must be tile-aligned", input_seq);
    TT_FATAL(cache_seq % TILE_HEIGHT == 0, "cache seq dim ({}) must be tile-aligned", cache_seq);
    // The input is TP-replicated, so only input_seq/tp rows are WRITTEN per chip: the block-cyclic invariant
    // is on that written chunk. tp_factor==1 reduces this to the original cache_seq % input_seq == 0.
    const auto& mesh_view = cache.device()->get_view();
    const uint32_t tp_factor = tp_dedup_factor(mesh_view, args.tp_axis);
    const uint32_t written_seq = input_seq / tp_factor;
    TT_FATAL(
        (input_seq / TILE_HEIGHT) % tp_factor == 0,
        "input seq in tiles ({}) must be divisible by tp_factor ({}) so each chip writes whole tiles",
        input_seq / TILE_HEIGHT,
        tp_factor);
    TT_FATAL(
        cache_seq % written_seq == 0,
        "cache seq ({}) must be a multiple of the per-chip written chunk ({} = input_seq {} / tp {})",
        cache_seq,
        written_seq,
        input_seq,
        tp_factor);

    TT_FATAL(args.num_layers > 0, "num_layers must be positive");
    TT_FATAL(
        cache_shape[0] % args.num_layers == 0,
        "cache batch dim ({}) must be a multiple of num_layers ({})",
        cache_shape[0],
        args.num_layers);
    // The 2D-mesh and cluster/tp_axis/layer_idx structural checks are enforced by validate_runtime_args,
    // run on both the cache-miss and cache-hit paths. slot_idx / kv_actual_global value checks (range,
    // tile-alignment, capacity) now live in the metadata tensor and are the caller's responsibility.
    validate_runtime_args(args, tensor_args);
}

void UpdatePaddedKvCacheDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    // Re-run the non-hashed structural checks on every hit. slot_idx and kv_actual_global are no longer
    // host attributes — they live in the metadata tensor and are validated host-side by the caller.
    validate_runtime_args(args, tensor_args);
}

UpdatePaddedKvCacheDeviceOperation::spec_return_value_t UpdatePaddedKvCacheDeviceOperation::compute_output_specs(
    const operation_attributes_t& /*args*/, const tensor_args_t& tensor_args) {
    // In-place: output spec = cache spec.
    return tensor_args.cache.tensor_spec();
}

UpdatePaddedKvCacheDeviceOperation::topology_return_value_t
UpdatePaddedKvCacheDeviceOperation::compute_output_topologies(
    const operation_attributes_t& /*args*/, const tensor_args_t& tensor_args) {
    // In-place: preserve the cache's exact distribution. The generic output-topology inference sees
    // both cache and update inputs and otherwise collapses a valid Shard(2),Shard(2) cache to the
    // cache allocator's legacy Shard(2),Replicate projection before validation and launch.
    return {tensor_args.cache.tensor_topology()};
}

UpdatePaddedKvCacheDeviceOperation::tensor_return_value_t UpdatePaddedKvCacheDeviceOperation::create_output_tensors(
    const operation_attributes_t& /*args*/, const tensor_args_t& tensor_args) {
    // In-place: return a handle to the cache.
    return tensor_args.cache;
}

ttsl::hash::hash_t UpdatePaddedKvCacheDeviceOperation::compute_program_hash(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    // slot_idx and kv_actual_global are NEVER hashed on either path (metadata: read on-device; scalar:
    // common runtime args patched on cache hits), so successive users/chunks reuse the cached program.
    // The metadata-vs-scalar choice DOES change the program (compile args, common args, which kernel
    // path compiles); keying each metadata tensor's presence keeps the two variants
    // distinct (the slot_idx and kv_actual_global tensors are always present together).
    // layer_idx IS hashed: it takes only num_layers distinct values, so one program per layer is reused
    // across users/chunks. num_layers, cluster_axis and tp_axis stay IN: all structural — they govern
    // the cache slot linearization and which mesh dims are sp/tp — not per-call data.
    const auto& cache = tensor_args.cache;
    const auto& input = tensor_args.input;
    // Every tensor is keyed as Metal 2.0 matches it under match_padded_shape_only: its whole TensorLayout
    // plus its padded shape. The full padded shapes, not just their volumes, matter:
    // the descriptor derives Wt, input_Ht, cache_HtWt/CHtWt and the work split from specific
    // dimensions, so two differently-shaped tensors that happen to share a volume must NOT collide onto
    // the same cached program. Layout matters too (TILE vs ROW_MAJOR drives the page-unit math), and the
    // rest of each layout (Alignment included) is keyed because Metal 2.0 requires it to match exactly on
    // every cache hit (#59915). Logical shapes are left out: the descriptor works only from padded shapes,
    // and the logical-shape checks run in validate_runtime_args, on hits too. So a caller whose true
    // sequence length varies under a fixed padded size still reuses one program.
    // On the metadata path the writer bakes one TensorAccessorArgs per metadata tensor (slot_idx,
    // kv_actual_global, valid_global) and the reader one for kv_actual_global into their compile-time
    // args, so the bank tables they select cannot be refreshed on a cache hit; each metadata tensor's
    // layout and padded shape is keyed, never its values.
    // has_valid is a writer compile arg, so it is hashed; the VALUE stays out (patched runtime arg).
    return tt::tt_metal::operation::hash_operation<UpdatePaddedKvCacheDeviceOperation>(
        tensor_args.valid_global.has_value() || args.valid_global.has_value(),
        args.layer_idx,
        args.num_layers,
        args.cluster_axis,
        args.tp_axis.has_value(),
        args.tp_axis.value_or(0),
        padded_key(cache),
        padded_key(input),
        padded_key(tensor_args.slot_idx),
        padded_key(tensor_args.kv_actual_global),
        padded_key(tensor_args.valid_global),
        padded_key(tensor_args.rope),
        padded_key(tensor_args.scales),
        // A window's row count shapes the work split; its offset is a runtime arg patched on cache hits.
        has_input_window(args, input.padded_shape()[-2]),
        written_input_rows(args, input.padded_shape()[-2]),
        chip_mapping_hash(*cache.device(), cache.device_storage().get_coords()));
}

namespace {

ttnn::device_operation::ProgramArtifacts create_program_artifacts_at(
    const UpdatePaddedKvCacheDeviceOperation::operation_attributes_t& args,
    const UpdatePaddedKvCacheDeviceOperation::tensor_args_t& tensor_args,
    const ttnn::MeshCoordinate& coord) {
    const auto& cache = tensor_args.cache;
    const auto& input = tensor_args.input;
    auto* device = input.device();
    const bool has_metadata = tensor_args.slot_idx.has_value();
    const bool has_valid = tensor_args.valid_global.has_value() || args.valid_global.has_value();
    // linear_coord comes from the whole-mesh chip table, else (a per-chip program) the linear_coord common arg, which
    // keeps it out of the compile-time args so every chip shares one kernel binary. Nothing else uses `coord`.
    const std::vector<uint32_t> chip_table = whole_mesh_chip_table(args, tensor_args).value_or(std::vector<uint32_t>{});
    const uint32_t linear_coord = chip_table.empty() ? linear_coord_of(args, tensor_args, coord) : 0;

    const auto& cache_shape = cache.padded_shape();
    const auto& input_shape = input.padded_shape();

    const tt::DataFormat data_format = datatype_to_dataformat_converter(input.dtype());

    // The op moves the cache as opaque pages: in TILE layout a page is a 32x32 tile; in ROW_MAJOR a
    // page is one token row (head_dim wide). All of the writer's start_id / update_idxt arithmetic is
    // expressed in pages, so switching layout is purely a reinterpretation of these page-unit counts
    // (plus the page byte size and the writer's tile_height compile arg). The seq/offset asserts keep
    // everything 32-row-aligned in both layouts, so the boundary math is identical.
    const bool has_scaled = tensor_args.scales.has_value();
    const bool has_rope = tensor_args.rope.has_value() && !has_scaled;
    const bool tiled_rope = has_scaled && tensor_args.rope->layout() == Layout::TILE;
    const bool is_row_major = cache.layout() == Layout::ROW_MAJOR;

    uint32_t single_page_size;  // bytes per page / DFB entry
    uint32_t Wt;                // width pages per (head, seq-row)
    uint32_t input_Ht;          // input seq in page-rows
    uint32_t cache_HtWt;        // cache page-rows per head
    uint32_t writer_tile_height;
    if (has_rope) {
        // Split tiled inputs are streamed in complete 32-row blocks through untilize.
        single_page_size = tt::tile_size(data_format);
        Wt = 1;
        input_Ht = input_shape[-2] / TILE_HEIGHT;
        cache_HtWt = cache_shape[-2] / TILE_HEIGHT;
        writer_tile_height = TILE_HEIGHT;
    } else if (tiled_rope) {
        // A work block covers 32 tokens, with separate aligned latent and scale staging pages.
        namespace packed = ttnn::operations::experimental::quasar::deepseek_prefill::pack_scaled_fp8_kv_cache;
        single_page_size = packed::LATENT_WIDTH;
        Wt = 1;
        input_Ht = input_shape[-2] / TILE_HEIGHT;
        cache_HtWt = cache_shape[-2] / TILE_HEIGHT;
        writer_tile_height = TILE_HEIGHT;
    } else if (is_row_major) {
        // ROW_MAJOR: page = one token row; use the buffer's aligned page size (handles row padding).
        single_page_size = cache.mesh_buffer().aligned_page_size();
        Wt = 1;
        input_Ht = input_shape[-2];
        cache_HtWt = cache_shape[-2];
        writer_tile_height = 1;
    } else {
        single_page_size = tt::tile_size(data_format);
        Wt = cache_shape[-1] / TILE_WIDTH;
        input_Ht = input_shape[-2] / TILE_HEIGHT;
        cache_HtWt = cache_shape[-2] * Wt / TILE_HEIGHT;
        writer_tile_height = TILE_HEIGHT;
    }
    const uint32_t cache_CHtWt = cache_shape[1] * cache_HtWt;
    // Page-rows per head this call writes: the input row window, or the whole input.
    const uint32_t window_Ht = written_input_rows(args, input_shape[-2]) / writer_tile_height;

    // Per-chip kernel inputs: kernel does the update_idxt + start_id math itself from these.
    // sp_factor is the mesh extent along the cluster axis (validated 2D in validate_runtime_args).
    const auto& mesh_view = device->get_view();
    const uint32_t sp_factor = ttnn::ccl::get_topological_dimension(cache, args.cluster_axis);
    // KV dedup: sp and tp linearize to ONE block-cyclic axis of size sp*tp (tp_factor=1 without tp_axis).
    const uint32_t tp_factor = tp_dedup_factor(mesh_view, args.tp_axis);
    const uint32_t linear_factor = sp_factor * tp_factor;  // effective block-cyclic chip count
    const uint32_t chunk_local_t = window_Ht / tp_factor;  // tile-rows THIS chip actually writes

    // Work split: one tile per "block", over the rows this chip WRITES (chunk_local_t == window_Ht at tp=1).
    const uint32_t num_blocks_of_work = input_shape[1] * chunk_local_t;

    const auto compute_grid = device->compute_with_storage_grid_size();
    auto [num_cores, all_cores, core_group_1, core_group_2, num_blocks_per_core_g1, num_blocks_per_core_g2] =
        tt::tt_metal::split_work_to_cores(compute_grid, num_blocks_of_work, /*row_wise=*/true);

    const uint32_t block_tiles =
        has_rope ? cache_shape[-1] / TILE_WIDTH : (tiled_rope ? 2 * TILE_HEIGHT : (has_scaled ? 3 : 1));
    const uint32_t untilize_tiles =
        has_rope ? block_tiles : (tiled_rope ? tensor_args.rope->padded_shape()[-1] / TILE_WIDTH : 0);

    // DFB for the input pages (a page is a tile in TILE layout, a token row in ROW_MAJOR).
    std::vector<DataflowBufferSpec> dfbs = {DataflowBufferSpec{
        .unique_id = SRC_DFB,
        .entry_size = single_page_size,
        .num_entries = kNumInputPagesDoubleBuffered * block_tiles,
        .data_format_metadata = data_format,
    }};

    if (has_rope) {
        dfbs.push_back(DataflowBufferSpec{
            .unique_id = UNTILIZED_DFB,
            .entry_size = single_page_size,
            .num_entries = kNumInputPagesDoubleBuffered * block_tiles,
            .data_format_metadata = data_format,
        });
    }

    if (tiled_rope) {
        const uint32_t rope_tile_size = tt::tile_size(tt::DataFormat::Float16_b);
        for (const auto& dfb_name : {ROPE_DFB, UNTILIZED_DFB}) {
            dfbs.push_back(DataflowBufferSpec{
                .unique_id = dfb_name,
                .entry_size = rope_tile_size,
                .num_entries = kNumInputPagesDoubleBuffered * untilize_tiles,
                .data_format_metadata = tt::DataFormat::Float16_b,
            });
        }
    }

    // L1 scratch the kernels read each metadata tensor's element into (each reused across its own
    // reads). Metadata path only; the reader gets a separate one because both kernels read
    // concurrently on the same core.
    std::vector<ScratchpadSpec> scratchpads;
    if (has_metadata) {
        for (const auto& scratch_name : {META_SCRATCH, READER_META_SCRATCH}) {
            scratchpads.push_back(ScratchpadSpec{.unique_id = scratch_name, .size_per_node = kMetadataBytes});
        }
    }

    // Every tensor is matched as compute_program_hash keys it: padded shape plus the whole TensorLayout.
    const TensorSpecRelaxations padded_shape_only{.match_padded_shape_only = true};
    std::vector<TensorParameter> tensor_params = {
        TensorParameter{.unique_id = CACHE, .spec = cache.tensor_spec(), .relaxations = padded_shape_only},
        TensorParameter{.unique_id = INPUT, .spec = input.tensor_spec(), .relaxations = padded_shape_only},
    };
    ProgramRunArgs run_args;
    run_args.tensor_args.emplace(CACHE, cache.mesh_tensor());
    run_args.tensor_args.emplace(INPUT, input.mesh_tensor());
    for (const auto& [name, tensor] :
         {std::pair{SLOT_IDX, &tensor_args.slot_idx},
          std::pair{KV_ACTUAL_GLOBAL, &tensor_args.kv_actual_global},
          std::pair{VALID_GLOBAL, &tensor_args.valid_global},
          std::pair{ROPE, &tensor_args.rope},
          std::pair{SCALES, &tensor_args.scales}}) {
        if (tensor->has_value()) {
            tensor_params.push_back(
                TensorParameter{.unique_id = name, .spec = (*tensor)->tensor_spec(), .relaxations = padded_shape_only});
            run_args.tensor_args.emplace(name, (*tensor)->mesh_tensor());
        }
    }

    // Reader: row height and the two split widths in tiles; tensors input, optional RoPE/scales, and the optional
    // kv_actual_global metadata tensor.
    KernelSpec::CompilerOptions::Defines defines{
        {"HAS_METADATA", has_metadata ? "1" : "0"},
        {"HAS_VALID", has_valid ? "1" : "0"},
        {"HAS_ROPE", has_rope ? "1" : "0"},
        {"HAS_SCALED", has_scaled ? "1" : "0"},
        {"TILED_ROPE", tiled_rope ? "1" : "0"}};
    if (!chip_table.empty()) {
        defines.emplace("CHIP_LOOKUP", "1");
    }
    KernelSpec::CompilerOptions::Defines reader_defines = defines;
    std::vector<TensorBinding> reader_tensors = {
        TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"}};
    if (tensor_args.rope.has_value()) {
        reader_tensors.push_back(TensorBinding{.tensor_parameter_name = ROPE, .accessor_name = "rope"});
    }
    if (has_scaled) {
        reader_tensors.push_back(TensorBinding{.tensor_parameter_name = SCALES, .accessor_name = "scales"});
    }
    std::vector<ScratchpadBinding> reader_scratchpads;
    if (has_metadata) {
        reader_tensors.push_back(
            TensorBinding{.tensor_parameter_name = KV_ACTUAL_GLOBAL, .accessor_name = "kv_actual_global"});
        reader_scratchpads.push_back(
            ScratchpadBinding{.scratchpad_spec_name = READER_META_SCRATCH, .accessor_name = "meta"});
    }
    std::vector<DFBBinding> reader_dfbs = {
        DFBBinding{.dfb_spec_name = SRC_DFB, .accessor_name = "in0", .endpoint_type = DFBEndpointType::PRODUCER}};
    if (tiled_rope) {
        reader_dfbs.push_back(
            DFBBinding{.dfb_spec_name = ROPE_DFB, .accessor_name = "rope", .endpoint_type = DFBEndpointType::PRODUCER});
    }

    // Reader common args: the TP-linearization quantities its source-row mapping needs, plus kv_actual_global
    // -- which rows this chip owns depends on the chunk start. Metadata path -> the kv_actual_global tensor,
    // which the reader reads element [0] of on-device; scalar path -> the value itself, patched on cache hits.
    // Same dual use as the writer's slot_idx / kv_actual_global.
    KernelSpec::RuntimeArgSchema reader_schema{
        .runtime_arg_names = {"num_pages", "core_blocks_written"},
        .common_runtime_arg_names = {
            "linear_coord", "linear_factor", "chunk_local_t", "input_Ht", "sp_factor", "tp_factor", "Wt"}};
    KernelRunArgs reader_run{.kernel = READER};
    reader_run.common_runtime_arg_values = {
        {"linear_coord", linear_coord},
        {"linear_factor", linear_factor},
        {"chunk_local_t", chunk_local_t},
        {"input_Ht", window_Ht},
        {"sp_factor", sp_factor},
        {"tp_factor", tp_factor},
        {"Wt", Wt}};
    if (!has_metadata) {
        reader_schema.common_runtime_arg_names.push_back("kv_actual_global");
        reader_run.common_runtime_arg_values.emplace("kv_actual_global", args.kv_actual_global);
    }
    if (has_input_window(args, input_shape[-2])) {
        // Window row r of head h reads input row h * INPUT_ROW_STRIDE_T + offset + r.
        reader_defines.emplace("INPUT_ROW_STRIDE_T", std::to_string(input_Ht));
        reader_schema.common_runtime_arg_names.push_back("input_row_offset_t");
        reader_run.common_runtime_arg_values.emplace("input_row_offset_t", input_row_offset_page_rows(args, cache));
    }

    KernelSpec reader_spec{
        .unique_id = READER,
        .source = std::filesystem::path{kReaderKernelPath},
        .compiler_options = {.defines = reader_defines},
        .dfb_bindings = reader_dfbs,
        .scratchpad_bindings = reader_scratchpads,
        .tensor_bindings = reader_tensors,
        .compile_time_args =
            {{"tile_height", writer_tile_height},
             {"latent_wt", has_rope ? input_shape[-1] / TILE_WIDTH : 0u},
             {"rope_wt", (has_rope || tiled_rope) ? tensor_args.rope->padded_shape()[-1] / TILE_WIDTH : 0u}},
        .runtime_arg_schema = reader_schema,
        .hw_config = ttnn::create_reader_datamovement_config()};

    // Writer: page-row unit (TILE_HEIGHT for TILE, 1 for ROW_MAJOR) and pages per block; tensors cache and (metadata
    // path only) slot_idx, kv_actual_global, and valid_global when clamping. On the metadata path the writer reads
    // element [0] of each through its own accessor; on the scalar path it reads the values from the slot_idx /
    // kv_actual_global / valid_global common args.
    std::vector<TensorBinding> writer_tensors = {
        TensorBinding{.tensor_parameter_name = CACHE, .accessor_name = "cache"}};
    std::vector<ScratchpadBinding> writer_scratchpads;
    if (has_metadata) {
        writer_tensors.push_back(TensorBinding{.tensor_parameter_name = SLOT_IDX, .accessor_name = "slot_idx"});
        writer_tensors.push_back(
            TensorBinding{.tensor_parameter_name = KV_ACTUAL_GLOBAL, .accessor_name = "kv_actual_global"});
        if (has_valid) {
            writer_tensors.push_back(
                TensorBinding{.tensor_parameter_name = VALID_GLOBAL, .accessor_name = "valid_global"});
        }
        writer_scratchpads.push_back(ScratchpadBinding{.scratchpad_spec_name = META_SCRATCH, .accessor_name = "meta"});
    }
    std::vector<DFBBinding> writer_dfbs = {DFBBinding{
        .dfb_spec_name = has_rope ? UNTILIZED_DFB : SRC_DFB,
        .accessor_name = "out",
        .endpoint_type = DFBEndpointType::CONSUMER}};
    if (tiled_rope) {
        writer_dfbs.push_back(DFBBinding{
            .dfb_spec_name = UNTILIZED_DFB, .accessor_name = "rope", .endpoint_type = DFBEndpointType::CONSUMER});
    }

    // Common rt-args: per-chip kernel inputs for on-device update_idxt + start_id derivation. The first eight are
    // structural (constant for this cached program): linear_coord (0 with a chip table, which then holds it)/
    // sp_factor (= linear_factor)/chunk_local_t are this chip's position on the linearized sp*tp axis, layer_idx is
    // hashed. Scalar path -> slot_idx, kv_actual_global and valid_global (0 when not clamping) follow, patched by
    // override_runtime_arguments on cache hits; the metadata path reads them on-device (trace-safe; the values stay
    // out of the program hash). The kernel composes batch_idx = slot_idx*num_layers + layer_idx.
    KernelSpec::RuntimeArgSchema writer_schema{
        .runtime_arg_names = {"num_pages", "core_blocks_written"},
        .common_runtime_arg_names = {
            "linear_coord",
            "sp_factor",
            "chunk_local_t",
            "layer_idx",
            "num_layers",
            "Wt",
            "cache_HtWt",
            "cache_CHtWt"}};
    KernelRunArgs writer_run{.kernel = WRITER};
    writer_run.common_runtime_arg_values = {
        {"linear_coord", linear_coord},
        {"sp_factor", linear_factor},
        {"chunk_local_t", chunk_local_t},
        {"layer_idx", args.layer_idx},
        {"num_layers", args.num_layers},
        {"Wt", Wt},
        {"cache_HtWt", cache_HtWt},
        {"cache_CHtWt", cache_CHtWt}};
    if (!has_metadata) {
        for (const auto& [name, value] :
             {std::pair{"slot_idx", args.slot_idx},
              std::pair{"kv_actual_global", args.kv_actual_global},
              std::pair{"valid_global", args.valid_global.value_or(0)}}) {
            writer_schema.common_runtime_arg_names.push_back(name);
            writer_run.common_runtime_arg_values.emplace(name, value);
        }
    }

    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = std::filesystem::path{kWriterKernelPath},
        .compiler_options = {.defines = defines},
        .dfb_bindings = writer_dfbs,
        .scratchpad_bindings = writer_scratchpads,
        .tensor_bindings = writer_tensors,
        .compile_time_args = {{"tile_height", writer_tile_height}, {"block_pages", block_tiles}},
        .runtime_arg_schema = writer_schema,
        .hw_config = ttnn::create_writer_datamovement_config()};
    // The chip table follows the kernels' other compile-time args (cache_dataflow_helpers.hpp).
    if (!chip_table.empty()) {
        for (KernelSpec* kernel : {&reader_spec, &writer_spec}) {
            kernel->compile_time_array_args.emplace("chip_table", chip_table);
        }
    }

    const uint32_t g1_numcores = core_group_1.num_cores();

    const auto cores = corerange_to_cores(all_cores, num_cores, /*row_wise=*/true);

    KernelRunArgs compute_run{.kernel = COMPUTE};
    uint32_t num_blocks_written = 0;
    for (uint32_t i = 0; i < num_cores; ++i) {
        const CoreCoord& core = cores.at(i);
        const uint32_t num_blocks_per_core = (i < g1_numcores) ? num_blocks_per_core_g1 : num_blocks_per_core_g2;

        // Reader: (num_pages, core_blocks_written) -- it derives its source rows from the common
        // args, since a TP-sharded chip's rows depend on the chunk start, not just its mesh position.
        AddRuntimeArgsForNode(
            reader_run.runtime_arg_values,
            core,
            {{"num_pages", num_blocks_per_core * Wt}, {"core_blocks_written", num_blocks_written}});

        // Writer: (num_pages, core_blocks_written) — kernel derives update_idxt + head
        // offset from the slot_idx/kv_actual_global it reads (metadata tensors or common-arg scalars).
        AddRuntimeArgsForNode(
            writer_run.runtime_arg_values,
            core,
            {{"num_pages", num_blocks_per_core * Wt}, {"core_blocks_written", num_blocks_written}});

        if (has_rope || tiled_rope) {
            AddRuntimeArgsForNode(compute_run.runtime_arg_values, core, {{"per_core_block_cnt", num_blocks_per_core}});
        }
        num_blocks_written += num_blocks_per_core;
    }

    ProgramSpec spec{
        .name = "update_padded_kv_cache",
        .kernels = {std::move(reader_spec), std::move(writer_spec)},
        .dataflow_buffers = std::move(dfbs),
        .scratchpads = std::move(scratchpads),
        .tensor_parameters = std::move(tensor_params),
        .work_units = {WorkUnitSpec{.name = "main", .kernels = {READER, WRITER}, .target_nodes = all_cores}},
    };
    run_args.kernel_run_args = {std::move(reader_run), std::move(writer_run)};

    if (has_rope || tiled_rope) {
        // The FP8 staging DFB shares this core with BF16 untilize; FP8 requires 32-bit DEST mode.
        spec.kernels.push_back(KernelSpec{
            .unique_id = COMPUTE,
            .source = std::filesystem::path{kComputeKernelPath},
            .dfb_bindings =
                {DFBBinding{
                     .dfb_spec_name = tiled_rope ? ROPE_DFB : SRC_DFB,
                     .accessor_name = "in",
                     .endpoint_type = DFBEndpointType::CONSUMER},
                 DFBBinding{
                     .dfb_spec_name = UNTILIZED_DFB,
                     .accessor_name = "out",
                     .endpoint_type = DFBEndpointType::PRODUCER}},
            .compile_time_args = {{"per_core_block_tile_cnt", untilize_tiles}},
            .runtime_arg_schema = {.runtime_arg_names = {"per_core_block_cnt"}},
            .hw_config = ComputeHardwareConfig{.enable_32_bit_dest = tiled_rope}});
        spec.work_units[0].kernels.push_back(COMPUTE);
        run_args.kernel_run_args.push_back(std::move(compute_run));
    }
    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace

ttnn::device_operation::MeshWorkloadArtifacts
UpdatePaddedKvCacheDeviceOperation::MeshWorkloadFactory::create_mesh_workload_artifacts(
    const operation_attributes_t& args,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& /*output*/,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    ttnn::device_operation::MeshWorkloadArtifacts artifacts;
    const auto add_program = [&](const ttnn::MeshCoordinateRange& range) {
        auto program = create_program_artifacts_at(args, tensor_args, range.start_coord());
        artifacts.programs.push_back(
            {.range = range, .spec = std::move(program.spec), .run_params = std::move(program.run_params)});
    };
    // With a whole-mesh chip table the program does not depend on the coordinate: one program per range.
    if (whole_mesh_chip_table(args, tensor_args).has_value()) {
        for (const auto& range : tensor_coords.ranges()) {
            add_program(range);
        }
        return artifacts;
    }
    for (const auto& coord : tensor_coords.coords()) {
        add_program(ttnn::MeshCoordinateRange(coord));
    }
    return artifacts;
}

tt::tt_metal::ProgramRunArgs UpdatePaddedKvCacheDeviceOperation::MeshWorkloadFactory::override_runtime_arguments(
    const operation_attributes_t& args,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& /*output*/,
    const ttnn::MeshCoordinateRange& /*range*/) {
    // Every tensor binding, including the metadata tensors read on the metadata path. On the scalar path the
    // per-call values are common args, not bindings, so patch them too: writer slot_idx, kv_actual_global and
    // valid_global (0 when not clamping), and the reader's kv_actual_global. The values are the same on every range.
    ProgramRunArgs run_args;
    run_args.tensor_args.emplace(CACHE, tensor_args.cache.mesh_tensor());
    run_args.tensor_args.emplace(INPUT, tensor_args.input.mesh_tensor());
    for (const auto& [name, tensor] :
         {std::pair{SLOT_IDX, &tensor_args.slot_idx},
          std::pair{KV_ACTUAL_GLOBAL, &tensor_args.kv_actual_global},
          std::pair{VALID_GLOBAL, &tensor_args.valid_global},
          std::pair{ROPE, &tensor_args.rope},
          std::pair{SCALES, &tensor_args.scales}}) {
        if (tensor->has_value()) {
            run_args.tensor_args.emplace(name, (*tensor)->mesh_tensor());
        }
    }
    KernelRunArgs reader_run{.kernel = READER};
    if (!tensor_args.slot_idx.has_value()) {
        KernelRunArgs writer_run{.kernel = WRITER};
        writer_run.common_runtime_arg_values = {
            {"slot_idx", args.slot_idx},
            {"kv_actual_global", args.kv_actual_global},
            {"valid_global", args.valid_global.value_or(0)}};
        run_args.kernel_run_args.push_back(std::move(writer_run));
        reader_run.common_runtime_arg_values.emplace("kv_actual_global", args.kv_actual_global);
    }
    // Window offset in page-rows; matches the value create_program_artifacts_at sets.
    if (has_input_window(args, tensor_args.input.padded_shape()[-2])) {
        reader_run.common_runtime_arg_values.emplace(
            "input_row_offset_t", input_row_offset_page_rows(args, tensor_args.cache));
    }
    if (!reader_run.common_runtime_arg_values.empty()) {
        run_args.kernel_run_args.push_back(std::move(reader_run));
    }
    return run_args;
}

}  // namespace ttnn::operations::experimental::quasar::deepseek_prefill::update_padded_kv_cache

namespace ttnn::prim::qsr {

ttnn::Tensor update_padded_kv_cache(
    const ttnn::Tensor& cache,
    const ttnn::Tensor& input,
    const std::optional<ttnn::Tensor>& slot_idx_tensor,
    const std::optional<ttnn::Tensor>& kv_actual_global_tensor,
    uint32_t slot_idx,
    uint32_t kv_actual_global,
    uint32_t layer_idx,
    uint32_t num_layers,
    std::optional<uint32_t> cluster_axis,
    const std::optional<ttnn::Tensor>& valid_global_tensor,
    std::optional<uint32_t> valid_global,
    std::optional<uint32_t> tp_axis,
    const std::optional<ttnn::Tensor>& rope,
    const std::optional<ttnn::Tensor>& scales,
    uint32_t input_row_offset,
    std::optional<uint32_t> input_rows) {
    using OperationType = ttnn::operations::experimental::quasar::deepseek_prefill::update_padded_kv_cache::
        UpdatePaddedKvCacheDeviceOperation;
    auto attrs = OperationType::operation_attributes_t{
        .slot_idx = slot_idx,
        .kv_actual_global = kv_actual_global,
        .layer_idx = layer_idx,
        .num_layers = num_layers,
        .cluster_axis = cluster_axis,
        .valid_global = valid_global,
        .tp_axis = tp_axis,
        .input_row_offset = input_row_offset,
        .input_rows = input_rows,
    };
    auto tensor_args = OperationType::tensor_args_t{
        .cache = cache,
        .input = input,
        .slot_idx = slot_idx_tensor,
        .kv_actual_global = kv_actual_global_tensor,
        .valid_global = valid_global_tensor,
        .rope = rope,
        .scales = scales,
    };
    return ttnn::device_operation::launch<OperationType>(attrs, tensor_args);
}

}  // namespace ttnn::prim::qsr
