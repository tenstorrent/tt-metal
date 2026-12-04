// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "update_padded_kv_cache_device_operation.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/pack_scaled_fp8_kv_cache/pack_scaled_fp8_kv_cache.hpp"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <utility>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/utils/work_split.hpp>

#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/common/host/mesh_ring_plan.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/chip_position/chip_position_table.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::bringup::ds41::update_padded_kv_cache {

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

// Option targets (PF.4): [slot, kv_actual_global, valid_global, input_row_offset] per target.
constexpr uint32_t kTargetFields = 4;
uint32_t num_targets(const UpdatePaddedKvCacheDeviceOperation::operation_attributes_t& args) {
    return static_cast<uint32_t>(args.targets.size() / kTargetFields);
}

bool has_input_window(const UpdatePaddedKvCacheDeviceOperation::operation_attributes_t& args, uint32_t input_seq) {
    // A multi-target call always reads through the window (each target's rows at its own offset).
    return !args.targets.empty() || args.input_row_offset != 0 || written_input_rows(args, input_seq) != input_seq;
}

// Window offset in page-rows. A windowed call is a plain page copy (no rope / scales), so a page-row is one token
// row for a ROW_MAJOR cache and one tile row otherwise. The cache-miss and cache-hit paths both use this, so a hit
// patches the same value the miss set.
uint32_t input_row_offset_page_rows(
    const UpdatePaddedKvCacheDeviceOperation::operation_attributes_t& args, const Tensor& cache) {
    return args.input_row_offset / (cache.layout() == Layout::ROW_MAJOR ? 1 : TILE_HEIGHT);
}

// Reader kernel is reused from the kv_cache fill path — purely (src_addr, num_tiles, src_start) rt-args.
// Writer is a forked variant that derives `start_id` on-device from the per-request `slot_idx` and
// `kv_actual_global` plus the structural common rt-args (`my_sp_coord`/`sp_factor`/`layer_idx` etc.).
// Those per-request values reach the writer one of two ways (chosen by whether the slot_idx /
// kv_actual_global tensors are supplied; both keep them out of the program hash so one cached program
// per layer is reused):
//   - metadata path: read on-device from two 1-element uint32 DRAM tensors (raw addresses are common
//     runtime args patched on cache hits) — off the host dispatch path, so the op is traceable.
//   - scalar path: passed as common runtime args 8/9 and patched on cache hits.
// MeshWorkloadFactory::override_runtime_arguments patches whichever applies so the buffer-binding fast
// cache-hit path stays correct.
constexpr auto kReaderKernelPath =
    "ttnn/ttnn/bringup/ds41/update_padded_kv_cache/device/kernels/dataflow/"
    "reader_update_padded_kv_cache.cpp";
constexpr auto kWriterKernelPath =
    "ttnn/ttnn/bringup/ds41/update_padded_kv_cache/device/kernels/dataflow/"
    "writer_update_padded_kv_cache.cpp";

constexpr uint32_t kSrcCbIndex = 0;
constexpr uint32_t kUntilizedCbIndex = 16;
constexpr uint32_t kRopeCbIndex = 3;
constexpr uint32_t kNumInputPagesDoubleBuffered = 2;
// L1-scratch CB the writer reads each 1-element metadata tensor into (element [0], 4 bytes). Both the
// slot_idx and kv_actual_global tensors share this scratch slot (read sequentially): the writer reads
// the slot_idx tensor's element [0] then the kv_actual_global tensor's element [0]. Sized to hold a
// 4B uint32 page; rounded up to a 16B alignment-friendly slot.
constexpr uint32_t kMetaCbIndex = 1;
// The reader needs its OWN scratch: under tp_axis it reads kv_actual_global on-device to derive its
// source-row mapping, and it runs concurrently with the writer on the same core -- sharing kMetaCbIndex
// would race the writer's own metadata reads.
constexpr uint32_t kReaderMetaCbIndex = 2;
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

// The whole-mesh chip table, if any; create_descriptor and create_mesh_workload both decide through this.
std::optional<std::vector<uint32_t>> whole_mesh_chip_table(
    const UpdatePaddedKvCacheDeviceOperation::operation_attributes_t& args,
    const UpdatePaddedKvCacheDeviceOperation::tensor_args_t& tensor_args) {
    const auto& cache = tensor_args.cache;
    return ::ttnn::operations::experimental::deepseek_prefill::chip_lookup_table(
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

// Option targets (PF.4): the per-target values are host values (common runtime args), checked on every call as the
// scalar form checks its one target: alignment, slot range, the clamp inside the target's chunk and the cache, the
// window inside the input. Two targets never share a slot (their pages could overlap: no write order is defined).
void validate_targets(
    const UpdatePaddedKvCacheDeviceOperation::operation_attributes_t& args,
    const UpdatePaddedKvCacheDeviceOperation::tensor_args_t& tensor_args) {
    if (args.targets.empty()) {
        return;
    }
    const auto& cache = tensor_args.cache;
    const auto& input = tensor_args.input;
    TT_FATAL(
        args.targets.size() % kTargetFields == 0,
        "targets holds [slot, kv_actual_global, valid_global, input_row_offset] per target (got {} values)",
        args.targets.size());
    TT_FATAL(
        !tensor_args.slot_idx.has_value() && !tensor_args.kv_actual_global.has_value() &&
            !tensor_args.valid_global.has_value() && !args.valid_global.has_value(),
        "targets carries every target's slot / kv_actual_global / valid_global: no metadata tensors, no scalar clamp");
    TT_FATAL(
        !tensor_args.rope.has_value() && !tensor_args.scales.has_value() && !input.is_sharded(),
        "targets supports only the plain page copy of an interleaved input (no rope/scales)");
    TT_FATAL(args.input_rows.has_value(), "targets needs input_rows (every target's window rows)");
    TT_FATAL(args.input_row_offset == 0, "targets carries each target's input_row_offset; the scalar one must be 0");
    const uint32_t rows = input.padded_shape()[-2];
    const uint32_t window = *args.input_rows;
    const uint32_t page_row_unit = cache.layout() == Layout::ROW_MAJOR ? 1u : TILE_HEIGHT;
    const uint32_t num_slots = cache.padded_shape()[0] / std::max(1u, args.num_layers);
    const uint32_t sp_factor = ttnn::ccl::get_topological_dimension(cache, args.cluster_axis);
    const uint32_t tp_factor = tp_dedup_factor(cache.device()->get_view(), args.tp_axis);
    const uint64_t chunk_global_tokens = uint64_t{sp_factor} * window;
    const uint64_t global_cache_capacity = uint64_t{sp_factor} * tp_factor * cache.padded_shape()[-2];
    const uint32_t n = num_targets(args);
    for (uint32_t t = 0; t < n; ++t) {
        const uint32_t slot = args.targets[kTargetFields * t];
        const uint32_t kv = args.targets[kTargetFields * t + 1];
        const uint32_t valid = args.targets[kTargetFields * t + 2];
        const uint32_t offset = args.targets[kTargetFields * t + 3];
        TT_FATAL(slot < num_slots, "target {}: slot_idx ({}) out of range for num_slots ({})", t, slot, num_slots);
        for (uint32_t u = 0; u < t; ++u) {
            TT_FATAL(args.targets[kTargetFields * u] != slot, "targets {} and {} share slot {}", u, t, slot);
        }
        TT_FATAL(
            kv % page_row_unit == 0, "target {}: kv_actual_global ({}) must be a multiple of {}", t, kv, page_row_unit);
        TT_FATAL(
            offset % TILE_HEIGHT == 0 && window > 0 && window <= rows && offset <= rows - window,
            "target {}: input row window [{}, {}) must be non-empty, 32-row aligned and inside the input's {} rows",
            t,
            offset,
            uint64_t{offset} + window,
            rows);
        TT_FATAL(
            valid >= kv && uint64_t{valid} <= kv + chunk_global_tokens,
            "target {}: valid_global ({}) must lie in this chunk's window [{}, {}]",
            t,
            valid,
            kv,
            kv + chunk_global_tokens);
        TT_FATAL(
            tt::round_up(valid, TILE_HEIGHT) <= global_cache_capacity,
            "target {}: valid_global ({}) would overflow global cache capacity ({})",
            t,
            valid,
            global_cache_capacity);
    }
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
    validate_targets(args, tensor_args);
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
        namespace packed = ttnn::operations::experimental::deepseek_prefill::pack_scaled_fp8_kv_cache;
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
        const auto& meta_memory_config = tensor_args.slot_idx->memory_config();
        auto validate_meta = [&cache, &meta_memory_config](const Tensor& meta, const char* name) {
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
            // create_descriptor emits a single TensorAccessorArgs built from slot_idx and the writer uses
            // it for every metadata read, so a tensor carrying a different memory config would have its
            // address resolved through the wrong bank table.
            TT_FATAL(
                meta.memory_config() == meta_memory_config,
                "update_padded_kv_cache does not currently support metadata tensors with different memory "
                "configs: one TensorAccessor serves every metadata read, so {} must match slot_idx (got "
                "buffer types {} and {})",
                name,
                meta.memory_config().buffer_type(),
                meta_memory_config.buffer_type());
        };
        validate_meta(tensor_args.slot_idx.value(), "slot_idx");
        validate_meta(tensor_args.kv_actual_global.value(), "kv_actual_global");
        if (tensor_args.valid_global.has_value()) {
            validate_meta(tensor_args.valid_global.value(), "valid_global");
        }
    }

    if (!tensor_args.slot_idx.has_value() && args.targets.empty()) {  // (targets: validate_targets)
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
        // deepseek_v41_flash_d_p PB.GAP: tp_axis allowed. The reader's TP source-row mapping runs on the window's
        // rows (common arg 3 = window_Ht, chunk_local_t = window_Ht / tp) and adds the offset to a row below
        // window_Ht, so a windowed TP-dedup call writes what the same call on the sliced window would.
        TT_FATAL(
            !tensor_args.rope.has_value() && !tensor_args.scales.has_value() && !input.is_sharded(),
            "an input row window supports only the plain page copy of an interleaved input (no rope/scales)");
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
    // bringup: the ROW_MAJOR copy path (no RoPE / scales) moves one token row per page and its reader / writer count
    // page-rows (writer_tile_height 1), so its per-chip stripe and cache depth need only be whole rows: a TP-deduped
    // ratio-2 compressed cache on a 4-column mesh writes 80 rows a chip (DeepSeek-V4.1 chunk 5120 on 8x4). The TILE
    // and split-input paths keep their 32-row unit.
    const uint32_t page_row_unit =
        (input.layout() == Layout::ROW_MAJOR && !tensor_args.rope.has_value()) ? 1u : TILE_HEIGHT;
    TT_FATAL(cache_seq % page_row_unit == 0, "cache seq dim ({}) must be tile-aligned", cache_seq);
    // The input is TP-replicated, so only input_seq/tp rows are WRITTEN per chip: the block-cyclic invariant
    // is on that written chunk. tp_factor==1 reduces this to the original cache_seq % input_seq == 0.
    const auto& mesh_view = cache.device()->get_view();
    const uint32_t tp_factor = tp_dedup_factor(mesh_view, args.tp_axis);
    const uint32_t written_seq = input_seq / tp_factor;
    TT_FATAL(
        (input_seq / page_row_unit) % tp_factor == 0,
        "input seq in page-rows ({}) must be divisible by tp_factor ({}) so each chip writes whole page-rows",
        input_seq / page_row_unit,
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
    if (args.max_grid.has_value()) {  // FIX.15: the hash below, then the grid; absent: the hash it always was
        auto off = args;
        off.max_grid.reset();
        return tt::tt_metal::operation::hash_operation<UpdatePaddedKvCacheDeviceOperation>(
            compute_program_hash(off, tensor_args), args.max_grid->x, args.max_grid->y);
    }
    // slot_idx and kv_actual_global are NEVER hashed on either path (metadata: read on-device; scalar:
    // common runtime args patched on cache hits), so successive users/chunks reuse the cached program.
    // The metadata-vs-scalar choice DOES change the program (compile args, common args, which kernel
    // path compiles), so `slot_idx.has_value()` is hashed to keep the two variants distinct (the
    // slot_idx and kv_actual_global tensors are always present together).
    // layer_idx IS hashed: it takes only num_layers distinct values, so one program per layer is reused
    // across users/chunks. num_layers, cluster_axis and tp_axis stay IN: all structural — they govern
    // the cache slot linearization and which mesh dims are sp/tp — not per-call data.
    const auto& cache = tensor_args.cache;
    const auto& input = tensor_args.input;
    // Hash the full padded shapes, not just their volumes: the descriptor derives Wt, input_Ht,
    // cache_HtWt/CHtWt and the work split from specific dimensions, so two differently-shaped
    // tensors that happen to share a volume must NOT collide onto the same cached program.
    // has_valid is a writer compile arg, so it is hashed; the VALUE stays out (patched runtime arg).
    return tt::tt_metal::operation::hash_operation<UpdatePaddedKvCacheDeviceOperation>(
        tensor_args.slot_idx.has_value(),
        tensor_args.valid_global.has_value() || args.valid_global.has_value(),
        args.layer_idx,
        args.num_layers,
        args.cluster_axis,
        args.tp_axis.has_value(),
        args.tp_axis.value_or(0),
        tensor_args.rope.has_value(),
        tensor_args.rope.has_value() ? tensor_args.rope->memory_config() : MemoryConfig{},
        tensor_args.rope.has_value() ? tensor_args.rope->layout() : Layout::ROW_MAJOR,
        tensor_args.scales.has_value(),
        tensor_args.scales.has_value() ? tensor_args.scales->memory_config() : MemoryConfig{},
        cache.dtype(),
        cache.layout(),
        input.dtype(),
        input.layout(),  // TILE vs ROW_MAJOR drives the page-unit math; must not collide
        input.memory_config(),
        input.padded_shape(),
        cache.memory_config(),
        cache.padded_shape(),
        // On the metadata path the writer bakes a TensorAccessorArgs built from slot_idx into its
        // compile-time args, so the bank table it selects cannot be refreshed on a cache hit. Only the
        // config is keyed, never the value; kv_actual_global is pinned to match by validate_runtime_args.
        tensor_args.slot_idx.has_value() ? tensor_args.slot_idx->memory_config() : MemoryConfig{},
        // A window's row count shapes the work split; its offset is a runtime arg patched on cache hits.
        has_input_window(args, input.padded_shape()[-2]),
        written_input_rows(args, input.padded_shape()[-2]),
        // Option targets (PF.4): the count shapes the kernels' loop and common args; the values are runtime args.
        num_targets(args),
        ::ttnn::operations::experimental::deepseek_prefill::chip_mapping_hash(
            *cache.device(), cache.device_storage().get_coords()));
}

tt::tt_metal::ProgramDescriptor UpdatePaddedKvCacheDeviceOperation::ProgramFactory::create_descriptor(
    const operation_attributes_t& args,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& /*output*/,
    const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate) {
    TT_FATAL(
        mesh_dispatch_coordinate.has_value(),
        "UpdatePaddedKvCache::create_descriptor requires a mesh dispatch coordinate");
    const auto& coord = mesh_dispatch_coordinate.value();

    const auto& cache = tensor_args.cache;
    const auto& input = tensor_args.input;
    auto* device = input.device();
    const bool has_metadata = tensor_args.slot_idx.has_value();
    const uint32_t targets = num_targets(args);  // option targets (PF.4): 0 = the single forms
    // (targets: every target is clamped at its own valid_global)
    const bool has_valid = tensor_args.valid_global.has_value() || args.valid_global.has_value() || targets > 0;
    // linear_coord comes from the whole-mesh chip table, else (a per-chip program) common arg 0, which keeps it out
    // of the compile-time args so every chip shares one kernel binary. Nothing else uses `coord`.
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

    uint32_t single_page_size;  // bytes per page / CB page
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
        namespace packed = ttnn::operations::experimental::deepseek_prefill::pack_scaled_fp8_kv_cache;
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

    auto compute_grid = device->compute_with_storage_grid_size();
    if (args.max_grid.has_value()) {  // bring-up option max_grid (FIX.15): a sub-rectangle of the grid
        compute_grid.x = std::max<std::size_t>(1, std::min<std::size_t>(compute_grid.x, args.max_grid->x));
        compute_grid.y = std::max<std::size_t>(1, std::min<std::size_t>(compute_grid.y, args.max_grid->y));
    }
    auto [num_cores, all_cores, core_group_1, core_group_2, num_blocks_per_core_g1, num_blocks_per_core_g2] =
        tt::tt_metal::split_work_to_cores(compute_grid, num_blocks_of_work, /*row_wise=*/true);

    tt::tt_metal::ProgramDescriptor desc;

    const uint32_t block_tiles =
        has_rope ? cache_shape[-1] / TILE_WIDTH : (tiled_rope ? 2 * TILE_HEIGHT : (has_scaled ? 3 : 1));
    const uint32_t untilize_tiles =
        has_rope ? block_tiles : (tiled_rope ? tensor_args.rope->padded_shape()[-1] / TILE_WIDTH : 0);

    // CB for the input pages (a page is a tile in TILE layout, a token row in ROW_MAJOR).
    desc.cbs.push_back(CBDescriptor{
        .total_size = kNumInputPagesDoubleBuffered * block_tiles * single_page_size,
        .core_ranges = all_cores,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = kSrcCbIndex,
            .data_format = data_format,
            .page_size = single_page_size,
        }}},
    });

    if (has_rope) {
        desc.cbs.push_back(CBDescriptor{
            .total_size = kNumInputPagesDoubleBuffered * block_tiles * single_page_size,
            .core_ranges = all_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = kUntilizedCbIndex,
                .data_format = data_format,
                .page_size = single_page_size,
            }}},
        });
    }

    if (tiled_rope) {
        const uint32_t rope_tile_size = tt::tile_size(tt::DataFormat::Float16_b);
        for (const auto cb_index : {kRopeCbIndex, kUntilizedCbIndex}) {
            desc.cbs.push_back(CBDescriptor{
                .total_size = kNumInputPagesDoubleBuffered * untilize_tiles * rope_tile_size,
                .core_ranges = all_cores,
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = cb_index,
                    .data_format = tt::DataFormat::Float16_b,
                    .page_size = rope_tile_size,
                }}},
            });
        }
    }

    // L1-scratch CBs the kernels read each metadata tensor's element into (each reused across its own
    // reads). Metadata path only; the reader gets a separate index because both kernels read
    // concurrently on the same core.
    if (has_metadata) {
        for (const uint32_t meta_cb : {kMetaCbIndex, kReaderMetaCbIndex}) {
            desc.cbs.push_back(CBDescriptor{
                .total_size = kMetadataBytes,
                .core_ranges = all_cores,
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = meta_cb,
                    .data_format = tt::DataFormat::UInt32,
                    .page_size = kMetadataBytes,
                }}},
            });
        }
    }

    // Reader compile args: row height, metadata flag/CB, BF16 untilize flag, two tile widths,
    // scaled packing flag, tiled RoPE input CB.
    // Accessors follow for input, optional RoPE/scales, and optional kv_actual_global metadata.
    KernelDescriptor::CompileTimeArgs reader_compile_args = {
        writer_tile_height,
        static_cast<uint32_t>(has_metadata),
        has_metadata ? kReaderMetaCbIndex : 0u,
        static_cast<uint32_t>(has_rope),
        has_rope ? input_shape[-1] / TILE_WIDTH : 0u,
        (has_rope || tiled_rope) ? tensor_args.rope->padded_shape()[-1] / TILE_WIDTH : 0u,
        static_cast<uint32_t>(has_scaled),
        tiled_rope ? kRopeCbIndex : 0u};
    TensorAccessorArgs(input.buffer()).append_to(reader_compile_args);
    if (tensor_args.rope.has_value()) {
        TensorAccessorArgs(tensor_args.rope->buffer()).append_to(reader_compile_args);
    }
    if (has_scaled) {
        TensorAccessorArgs(tensor_args.scales->buffer()).append_to(reader_compile_args);
    }
    if (has_metadata) {
        TensorAccessorArgs(tensor_args.kv_actual_global->buffer()).append_to(reader_compile_args);
    }

    KernelDescriptor reader_kernel;
    reader_kernel.kernel_source = kReaderKernelPath;
    reader_kernel.source_type = KernelDescriptor::SourceType::FILE_PATH;
    reader_kernel.core_ranges = all_cores;
    reader_kernel.compile_time_args = std::move(reader_compile_args);
    reader_kernel.config = ReaderConfigDescriptor{};

    // Writer kernel descriptor. Compile args (uniform leading layout so the kernel offsets are fixed):
    // [0]=kSrcCbIndex, [1]=has_metadata, [2]=kMetaCbIndex (placeholder 0 on scalar path),
    // [3]=writer_tile_height, [4]=has_valid, [5]=BF16 untilize, [6]=block_pages, [7]=scaled packing,
    // [8]=tiled RoPE output CB, [9..]=cache accessor, then (metadata path only) ONE metadata accessor
    // (the slot_idx and kv_actual_global tensors share an identical 1-element uint32 replicated-DRAM
    // layout, so the same TensorAccessorArgs serves both reads). writer_tile_height divides kv tokens
    // into the page-row unit (TILE_HEIGHT for TILE, 1 for ROW_MAJOR). On the metadata path the writer
    // reads slot_idx then kv_actual_global (each element [0]) via this accessor against the two raw
    // addresses in common args 8/9; on the scalar path it reads them directly from common args 8/9.
    KernelDescriptor::CompileTimeArgs writer_compile_args = {
        has_rope ? kUntilizedCbIndex : kSrcCbIndex,
        static_cast<uint32_t>(has_metadata),
        has_metadata ? kMetaCbIndex : 0u,
        writer_tile_height,
        static_cast<uint32_t>(has_valid),
        static_cast<uint32_t>(has_rope),
        block_tiles,
        static_cast<uint32_t>(has_scaled),
        tiled_rope ? kUntilizedCbIndex : 0u};
    TensorAccessorArgs(cache.buffer()).append_to(writer_compile_args);
    if (has_metadata) {
        // One accessor reused for both 1-element tensors (identical layout).
        TensorAccessorArgs(tensor_args.slot_idx->buffer()).append_to(writer_compile_args);
    }

    KernelDescriptor writer_kernel;
    writer_kernel.kernel_source = kWriterKernelPath;
    writer_kernel.source_type = KernelDescriptor::SourceType::FILE_PATH;
    writer_kernel.core_ranges = all_cores;
    writer_kernel.compile_time_args = std::move(writer_compile_args);
    writer_kernel.config = WriterConfigDescriptor{};

    // Common rt-args: per-chip kernel inputs for on-device update_idxt + start_id derivation. Indices
    // 0-7 are structural (constant for this cached program): linear_coord (0 with a chip table, which then holds
    // it)/linear_factor/chunk_local_t are this chip's position on the linearized sp*tp axis, layer_idx is hashed.
    // Indices 8 and 9 carry the per-call values that override_runtime_arguments patches on cache hits (the
    // buffer-binding fast path leaves them stale otherwise): metadata path -> [8]=slot_idx tensor's raw DRAM address,
    // [9]=kv_actual_global tensor's raw DRAM address; scalar path -> [8]=slot_idx, [9]=kv_actual_global.
    // The kernel composes batch_idx = slot_idx*num_layers + layer_idx.
    if (has_metadata) {
        const uint32_t slot_idx_addr = tensor_args.slot_idx->mesh_buffer().address();
        const uint32_t kv_actual_global_addr = tensor_args.kv_actual_global->mesh_buffer().address();
        writer_kernel.emplace_common_runtime_args({
            linear_coord,
            linear_factor,
            chunk_local_t,
            args.layer_idx,
            args.num_layers,
            Wt,
            cache_HtWt,
            cache_CHtWt,
            slot_idx_addr,          // smuggled-rta-ok: 1-element metadata tensor DRAM addr; the writer reads
                                    // slot_idx on-device from it (trace-safe; value kept out of the program hash)
            kv_actual_global_addr,  // smuggled-rta-ok: 1-element metadata tensor DRAM addr; read on-device
            // Arg 10: valid_global's DRAM addr when clamping, else an inert 0 (always present so the
            // indices never shift).
            has_valid ? tensor_args.valid_global->mesh_buffer().address() : 0u,  // smuggled-rta-ok: as above
        });
    } else {
        writer_kernel.emplace_common_runtime_args({
            linear_coord,
            linear_factor,
            chunk_local_t,
            args.layer_idx,
            args.num_layers,
            Wt,
            cache_HtWt,
            cache_CHtWt,
            args.slot_idx,
            args.kv_actual_global,
            args.valid_global.value_or(0),  // arg 10; read only by the has_valid program
        });
    }

    // Reader common args: the TP-linearization quantities its source-row mapping needs, plus index 7
    // (patched on cache hits) -- which rows this chip owns depends on the chunk start. Metadata path ->
    // the kv_actual_global tensor's raw DRAM address, which the reader reads element [0] of on-device;
    // scalar path -> the value itself. Same dual use as the writer's args 8/9.
    const uint32_t reader_kv_actual =
        has_metadata ? tensor_args.kv_actual_global->mesh_buffer().address() : args.kv_actual_global;
    reader_kernel.emplace_common_runtime_args({
        linear_coord,
        linear_factor,
        chunk_local_t,
        window_Ht,
        sp_factor,
        tp_factor,
        Wt,
        reader_kv_actual,  // smuggled-rta-ok: metadata path -> 1-element tensor DRAM addr, read on-device;
                           // override_runtime_arguments patches this common arg (index 7) on every cache hit
    });

    // Bind each shared buffer once per kernel. Cache hits refresh these common bindings and the
    // metadata controls above; per-core work assignments depend only on the hashed tensor specs.
    auto* src_buffer = input.buffer();
    auto* dst_buffer = cache.buffer();
    reader_kernel.emplace_common_runtime_args({src_buffer});
    if (has_input_window(args, input_shape[-2])) {
        // Window row r of head h reads input row h * INPUT_ROW_STRIDE_T + offset + r. A windowed call has no
        // rope / scales bindings, so the offset sits right after the source binding (index 9).
        reader_kernel.defines.emplace_back("INPUT_ROW_STRIDE_T", std::to_string(input_Ht));
        reader_kernel.emplace_common_runtime_args({input_row_offset_page_rows(args, cache)});
    }
    if (tensor_args.rope.has_value()) {
        reader_kernel.emplace_common_runtime_args({tensor_args.rope->buffer()});
    }
    if (has_scaled) {
        reader_kernel.emplace_common_runtime_args({tensor_args.scales->buffer()});
    }
    writer_kernel.emplace_common_runtime_args({dst_buffer});
    if (targets > 0) {
        // Option targets (PF.4): NUM_TARGETS loops of the single-target body. Reader common args 10 + 2 t =
        // (kv_actual_global, input_row_offset in page-rows) of target t; writer common args 12 + 3 t = (slot,
        // kv_actual_global, valid_global). override_runtime_arguments patches them on cache hits.
        for (KernelDescriptor* kernel : {&reader_kernel, &writer_kernel}) {
            kernel->defines.emplace_back("NUM_TARGETS", std::to_string(targets));
        }
        const uint32_t row_unit = is_row_major ? 1u : TILE_HEIGHT;
        for (uint32_t t = 0; t < targets; ++t) {
            const uint32_t* v = &args.targets[kTargetFields * t];
            reader_kernel.emplace_common_runtime_args({v[1], v[3] / row_unit});
            writer_kernel.emplace_common_runtime_args({v[0], v[1], v[2]});
        }
    }
    // The chip table (size 0 without one) follows the other compile-time args (cache_dataflow_helpers.hpp).
    for (KernelDescriptor* kernel : {&reader_kernel, &writer_kernel}) {
        kernel->named_compile_time_args.emplace_back(
            "chip_table_offset", static_cast<uint32_t>(kernel->compile_time_args.size()));
        kernel->named_compile_time_args.emplace_back("chip_table_size", static_cast<uint32_t>(chip_table.size()));
        kernel->compile_time_args.insert(kernel->compile_time_args.end(), chip_table.begin(), chip_table.end());
    }
    const uint32_t g1_numcores = core_group_1.num_cores();

    const auto cores = corerange_to_cores(all_cores, num_cores, /*row_wise=*/true);
    reader_kernel.runtime_args.reserve(num_cores);
    writer_kernel.runtime_args.reserve(num_cores);

    KernelDescriptor compute_kernel;
    if (has_rope || tiled_rope) {
        compute_kernel.kernel_source =
            "ttnn/cpp/ttnn/operations/data_movement/untilize/device/kernels/compute/untilize_variable_num_blocks.cpp";
        compute_kernel.core_ranges = all_cores;
        compute_kernel.compile_time_args = {untilize_tiles, tiled_rope ? kRopeCbIndex : kSrcCbIndex, kUntilizedCbIndex};
        // The FP8 staging CB shares this core with BF16 untilize; FP8 requires 32-bit DEST mode.
        compute_kernel.config = ComputeConfigDescriptor{.fp32_dest_acc_en = tiled_rope};
    }
    uint32_t num_blocks_written = 0;
    for (uint32_t i = 0; i < num_cores; ++i) {
        const CoreCoord& core = cores.at(i);
        const uint32_t num_blocks_per_core = (i < g1_numcores) ? num_blocks_per_core_g1 : num_blocks_per_core_g2;

        // Reader: (num_pages, core_blocks_written) -- it derives its source rows from the common
        // args, since a TP-sharded chip's rows depend on the chunk start, not just its mesh position.
        reader_kernel.emplace_runtime_args(core, {num_blocks_per_core * Wt, num_blocks_written});

        // Writer: (num_pages, core_blocks_written) — kernel derives update_idxt + head
        // offset from the slot_idx/kv_actual_global it reads (metadata tensors or common-arg scalars).
        writer_kernel.emplace_runtime_args(core, {num_blocks_per_core * Wt, num_blocks_written});

        if (has_rope || tiled_rope) {
            compute_kernel.emplace_runtime_args(core, {num_blocks_per_core});
        }
        num_blocks_written += num_blocks_per_core;
    }

    desc.kernels.push_back(std::move(reader_kernel));
    desc.kernels.push_back(std::move(writer_kernel));
    if (has_rope || tiled_rope) {
        desc.kernels.push_back(std::move(compute_kernel));
    }
    return desc;
}

UpdatePaddedKvCacheDeviceOperation::MeshWorkloadFactory::cached_mesh_workload_t
UpdatePaddedKvCacheDeviceOperation::MeshWorkloadFactory::create_mesh_workload(
    const operation_attributes_t& args,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& output) {
    if (!whole_mesh_chip_table(args, tensor_args).has_value()) {
        return descriptor_adapter_t::create_mesh_workload(args, tensor_coords, tensor_args, output);
    }
    // One program per range, built as the adapter builds its per-coordinate ones (same cache-hit path).
    tt::tt_metal::distributed::MeshWorkload workload;
    std::unordered_map<ttnn::MeshCoordinateRange, descriptor_adapter_t::shared_variables_t> shared_variables;
    const tt::tt_metal::WorkloadDescriptor no_workload_descriptor;
    // Bind each program to its mesh's context, as the adapter does.
    auto& mesh_device = *ttnn::device_operation::mesh_device_operation_utils::get_mesh_device(args, tensor_args);
    for (const auto& range : tensor_coords.ranges()) {
        auto desc = ProgramFactory::create_descriptor(args, tensor_args, output, range.start_coord());
        tt::tt_metal::Program program{mesh_device, desc};
        auto collected = descriptor_adapter_t::collect_tensor_buffers(tensor_args, output, no_workload_descriptor);
        auto bindings = tt::tt_metal::resolve_bindings(program, desc, collected.buffers, collected.num_input_buffers);
        workload.add_program(range, std::move(program));
        shared_variables[range] = descriptor_adapter_t::shared_variables_t{.resolved_bindings = std::move(bindings)};
    }
    return cached_mesh_workload_t{std::move(workload), std::move(shared_variables)};
}

void UpdatePaddedKvCacheDeviceOperation::MeshWorkloadFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached_workload,
    const operation_attributes_t& args,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& output) {
    // Default adapter behaviour: patch operand buffer-binding addresses on cache hits.
    descriptor_adapter_t::apply_descriptor(cached_workload, args, tensor_args, output);
    // The writer's per-call common runtime args are raw scalars (not Buffer* bindings), so the
    // buffer-binding fast path would leave them stale across calls. Patch BOTH on every cached
    // program: metadata path -> arg 8 = slot_idx tensor's raw DRAM address, arg 9 = kv_actual_global
    // tensor's raw DRAM address (kernel reads element [0] of each on-device); scalar path ->
    // arg 8 = slot_idx, arg 9 = kv_actual_global.
    constexpr uint32_t kReaderKernelHandle = 0;  // reader is pushed first in create_descriptor
    constexpr uint32_t kWriterKernelHandle = 1;  // writer is pushed second
    constexpr uint32_t kArg8 = 8;
    constexpr uint32_t kArg9 = 9;
    constexpr uint32_t kArg10 = 10;
    // The reader derives its source rows from kv_actual_global too, so patch its copy or a cache hit at a
    // new chunk start would re-read the previous call's rows.
    constexpr uint32_t kReaderKvActualGlobalCommonArgIdx = 7;
    // Window offset in page-rows; matches the index set in create_descriptor.
    constexpr uint32_t kReaderInputRowOffsetCommonArgIdx = 9;
    const bool window = has_input_window(args, tensor_args.input.padded_shape()[-2]);
    const uint32_t input_row_offset_t = input_row_offset_page_rows(args, tensor_args.cache);
    const bool has_metadata = tensor_args.slot_idx.has_value();
    const uint32_t arg8 = has_metadata ? tensor_args.slot_idx->mesh_buffer().address() : args.slot_idx;
    const uint32_t arg9 = has_metadata ? tensor_args.kv_actual_global->mesh_buffer().address() : args.kv_actual_global;
    // Arg 10: valid_global's address (metadata) or token count (scalar); 0 when not clamping.
    const uint32_t arg10 = tensor_args.valid_global.has_value() ? tensor_args.valid_global->mesh_buffer().address()
                                                                : args.valid_global.value_or(0);
    // Option targets (PF.4): per-target values after the reader's window offset (index 10 on) and the writer's
    // destination binding (index 12 on), as create_descriptor placed them.
    constexpr uint32_t kReaderTargetArgs = 10;
    constexpr uint32_t kWriterTargetArgs = 12;
    const uint32_t targets = num_targets(args);
    const uint32_t row_unit = tensor_args.cache.layout() == Layout::ROW_MAJOR ? 1u : TILE_HEIGHT;
    for (auto& [coordinate_range, program] : cached_workload.workload.get_programs()) {
        if (targets > 0) {
            auto& reader_t = GetCommonRuntimeArgs(program, kReaderKernelHandle);
            auto& writer_t = GetCommonRuntimeArgs(program, kWriterKernelHandle);
            TT_FATAL(
                reader_t.size() == kReaderTargetArgs + 2 * targets &&
                    writer_t.size() == kWriterTargetArgs + 3 * targets,
                "update_padded_kv_cache targets: common runtime args out of sync with create_descriptor");
            for (uint32_t t = 0; t < targets; ++t) {
                const uint32_t* v = &args.targets[kTargetFields * t];
                reader_t[kReaderTargetArgs + 2 * t] = v[1];
                reader_t[kReaderTargetArgs + 2 * t + 1] = v[3] / row_unit;
                writer_t[kWriterTargetArgs + 3 * t] = v[0];
                writer_t[kWriterTargetArgs + 3 * t + 1] = v[1];
                writer_t[kWriterTargetArgs + 3 * t + 2] = v[2];
            }
        }
        auto& writer_common = GetCommonRuntimeArgs(program, kWriterKernelHandle);
        TT_FATAL(
            kArg10 < writer_common.size(), "update_padded_kv_cache writer is missing its per-call common runtime args");
        writer_common[kArg8] = arg8;
        writer_common[kArg9] = arg9;
        writer_common[kArg10] = arg10;

        auto& reader_common = GetCommonRuntimeArgs(program, kReaderKernelHandle);
        TT_FATAL(
            kReaderKvActualGlobalCommonArgIdx < reader_common.size(),
            "update_padded_kv_cache reader is missing the kv_actual_global common arg");
        // arg9 already resolves to the address on the metadata path and the value on the scalar path.
        reader_common[kReaderKvActualGlobalCommonArgIdx] = arg9;
        if (window) {
            reader_common[kReaderInputRowOffsetCommonArgIdx] = input_row_offset_t;
        }
    }
}

}  // namespace ttnn::operations::bringup::ds41::update_padded_kv_cache

namespace ttnn::prim::bringup::ds41 {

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
    std::optional<uint32_t> input_rows,
    std::optional<CoreCoord> max_grid,
    const std::vector<uint32_t>& targets) {
    using OperationType = ttnn::operations::bringup::ds41::update_padded_kv_cache::UpdatePaddedKvCacheDeviceOperation;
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
        .max_grid = max_grid,
        .targets = targets,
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

}  // namespace ttnn::prim::bringup::ds41
