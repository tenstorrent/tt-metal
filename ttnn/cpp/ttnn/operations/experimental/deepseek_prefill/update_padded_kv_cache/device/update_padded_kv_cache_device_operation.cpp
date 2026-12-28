// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "update_padded_kv_cache_device_operation.hpp"
#include "kv_cache_mesh_workload.hpp"
#include "kv_cache_linearization.hpp"
#include "kv_cache_metadata.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/pack_scaled_fp8_kv_cache/pack_scaled_fp8_kv_cache.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/per_token_cast_to_fp8/per_token_cast_to_fp8.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <tuple>
#include <utility>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/utils/work_split.hpp>

#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/common/host/mesh_ring_plan.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::update_padded_kv_cache {

using namespace tt::tt_metal;
using namespace tt::constants;
namespace packed = ttnn::operations::experimental::deepseek_prefill::pack_scaled_fp8_kv_cache;

namespace {

// Input rows this call writes: the window, or every row from the offset on. Validation and the program factory
// share it so they agree.
uint32_t written_input_rows(
    const UpdatePaddedKvCacheDeviceOperation::operation_attributes_t& args, uint32_t input_seq) {
    return args.input_rows.value_or(input_seq - std::min(input_seq, args.input_row_offset));
}

bool has_input_window(const UpdatePaddedKvCacheDeviceOperation::operation_attributes_t& args, uint32_t input_seq) {
    return args.input_row_offset != 0 || written_input_rows(args, input_seq) != input_seq;
}

// Window offset in page-rows. A windowed call is a plain page copy (no rope), so a page-row is one token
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
    "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/update_padded_kv_cache/device/kernels/dataflow/"
    "reader_update_padded_kv_cache.cpp";
constexpr auto kWriterKernelPath =
    "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/update_padded_kv_cache/device/kernels/dataflow/"
    "writer_update_padded_kv_cache.cpp";
constexpr auto kQuantizeComputeKernelPath =
    "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/update_padded_kv_cache/device/kernels/compute/"
    "quantize_kv_cache_block.cpp";
constexpr auto kLimitKeysComputeKernelPath =
    "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/update_padded_kv_cache/device/kernels/compute/"
    "limit_bfp4_keys.cpp";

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
// Quantizing write (BF16 latent into a scaled-FP8 cache): fp32 staging for the per-block quantization.
constexpr uint32_t kQuantTileCbIndex = 4;
constexpr uint32_t kQuantScalerCbIndex = 5;
constexpr uint32_t kQuantAbsCbIndex = 6;
constexpr uint32_t kQuantScaleTilesCbIndex = 7;
constexpr uint32_t kQuantInvScaleTilesCbIndex = 8;
constexpr uint32_t kQuantScaleScratchCbIndex = 9;
constexpr uint32_t kQuantRopeOutCbIndex = 17;

// A scaled-FP8 cache written from a BF16 latent: the op quantizes the latent itself.
bool quantizes_latent(const UpdatePaddedKvCacheDeviceOperation::tensor_args_t& tensor_args) {
    return tensor_args.cache.dtype() == DataType::FP8_E4M3 && tensor_args.input.dtype() == DataType::BFLOAT16 &&
           tensor_args.rope.has_value();
}
// The device's position on the linearized sp*tp axis.
uint32_t linear_coord_of(
    const UpdatePaddedKvCacheDeviceOperation::operation_attributes_t& args,
    const UpdatePaddedKvCacheDeviceOperation::tensor_args_t& tensor_args,
    const ttnn::MeshCoordinate& coord) {
    return kv_cache_linear_coord(tensor_args.cache, coord, args.cluster_axis, args.tp_axis);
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
    const bool quantize = quantizes_latent(tensor_args);
    require_standard_tile(tensor_args.input, "input", tensor_args.rope.has_value() && !quantize);

    if (args.key_limit.has_value()) {
        TT_FATAL(
            std::isfinite(*args.key_limit) && *args.key_limit > 0.0f,
            "key_limit must be positive and finite, got {}",
            *args.key_limit);
        TT_FATAL(
            cache.dtype() == DataType::BFLOAT4_B && tensor_args.input.dtype() == DataType::BFLOAT16 &&
                tensor_args.input.layout() == Layout::TILE && !tensor_args.rope.has_value(),
            "key_limit takes a TILE BFLOAT16 input and a BFLOAT4_B cache without rope (got {} {} and {})",
            tensor_args.input.layout(),
            tensor_args.input.dtype(),
            cache.dtype());
    }

    // The copy path requires matching dtype/layout; the split-input and quantizing paths validate their
    // tiled BF16 inputs below. Check these on hits too.
    // A plain copy into an FP8 cache also takes UINT8 rows: the same bytes, in the form FP8 rows travel in where
    // FP8 has no path (D2D stream services, host mappers), e.g. read_padded_kv_cache's output.
    const bool fp8_rows_as_bytes = cache.dtype() == DataType::FP8_E4M3 &&
                                   tensor_args.input.dtype() == DataType::UINT8 && !tensor_args.rope.has_value();
    TT_FATAL(
        quantize || args.key_limit.has_value() || cache.dtype() == tensor_args.input.dtype() || fp8_rows_as_bytes,
        "cache and input dtype must match (got {} and {})",
        cache.dtype(),
        tensor_args.input.dtype());
    TT_FATAL(
        tensor_args.rope.has_value() || cache.layout() == tensor_args.input.layout(),
        "cache and input layout must match (got {} and {})",
        cache.layout(),
        tensor_args.input.layout());

    // The quantizing write places each field at a fixed byte offset inside one cache page per token.
    const auto holds_packed_rows = [](const Tensor& t) {
        return t.logical_shape()[-1] == packed::PACKED_ROW_BYTES && t.padded_shape()[-1] == packed::PACKED_ROW_BYTES &&
               t.mesh_buffer().page_size() == packed::PACKED_ROW_BYTES;
    };
    if (quantize) {
        const auto& input = tensor_args.input;
        const auto& rope = *tensor_args.rope;
        TT_FATAL(
            cache.layout() == Layout::ROW_MAJOR && holds_packed_rows(cache),
            "quantizing write requires a ROW_MAJOR scaled-FP8 cache whose pages each hold one {}-byte packed row",
            packed::PACKED_ROW_BYTES);
        for (const auto& [field, name, width] :
             {std::tuple{&input, "latent", packed::LATENT_WIDTH}, std::tuple{&rope, "rope", packed::ROPE_WIDTH}}) {
            TT_FATAL(
                field->storage_type() == StorageType::DEVICE && field->device() == cache.device() &&
                    field->is_allocated(),
                "quantizing write {} must be allocated on the cache device",
                name);
            TT_FATAL(
                field->layout() == Layout::TILE && field->dtype() == DataType::BFLOAT16 && !field->is_sharded(),
                "quantizing write {} must be an interleaved TILE BF16 tensor",
                name);
            require_standard_tile(*field, name, true);
            const auto& shape = field->padded_shape();
            TT_FATAL(
                shape.rank() == 4 && shape[0] == 1 && shape[1] == 1 && shape[-1] == width &&
                    field->logical_shape()[-1] == width,
                "quantizing write {} must be [1, 1, seq, {}] without width padding",
                name,
                width);
        }
        TT_FATAL(
            rope.padded_shape()[2] == input.padded_shape()[2] && rope.logical_shape()[2] == input.logical_shape()[2],
            "quantizing write latent and rope must have identical sequence lengths");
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
            validate_kv_cache_metadata_tensor(meta, cache, meta_memory_config, name);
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
    if (args.sub_core_grids.has_value()) {
        const auto& cores = *args.sub_core_grids;
        const auto grid = input.device()->compute_with_storage_grid_size();
        TT_FATAL(
            cores.num_cores() > 0 && cores.bounding_box().end_coord.x < grid.x &&
                cores.bounding_box().end_coord.y < grid.y,
            "update_padded_kv_cache: sub_core_grids {} must be non-empty and within the {}x{} worker grid",
            cores.str(),
            grid.x,
            grid.y);
    }

    // Layout / dtype gating. Without rope or key_limit the op is a pure page copy, for TILE and ROW_MAJOR;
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
            !tensor_args.rope.has_value() && !args.tp_axis.has_value() && !input.is_sharded(),
            "an input row window supports only the page-by-page write of an interleaved input (no rope/tp_axis)");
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
        args.sub_core_grids,
        args.key_limit,
        args.tp_axis.has_value(),
        args.tp_axis.value_or(0),
        tensor_args.rope.has_value(),
        tensor_args.rope.has_value() ? tensor_args.rope->memory_config() : MemoryConfig{},
        tensor_args.rope.has_value() ? tensor_args.rope->layout() : Layout::ROW_MAJOR,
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
        written_input_rows(args, input.padded_shape()[-2]));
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
    const bool has_valid = tensor_args.valid_global.has_value() || args.valid_global.has_value();
    const uint32_t linear_coord = linear_coord_of(args, tensor_args, coord);

    const auto& cache_shape = cache.padded_shape();
    const auto& input_shape = input.padded_shape();

    const tt::DataFormat data_format = datatype_to_dataformat_converter(input.dtype());

    // The op moves the cache as opaque pages: in TILE layout a page is a 32x32 tile; in ROW_MAJOR a
    // page is one token row (head_dim wide). All of the writer's start_id / update_idxt arithmetic is
    // expressed in pages, so switching layout is purely a reinterpretation of these page-unit counts
    // (plus the page byte size and the writer's tile_height compile arg). The seq/offset asserts keep
    // everything 32-row-aligned in both layouts, so the boundary math is identical.
    const bool quantize = quantizes_latent(tensor_args);
    const bool has_rope = tensor_args.rope.has_value() && !quantize;
    const bool is_row_major = cache.layout() == Layout::ROW_MAJOR;
    namespace fp8 = ttnn::operations::experimental::deepseek_prefill::per_token_cast_to_fp8;
    // Quantizing write: one work unit per (tile row, 128-wide latent block), so a short chunk spreads over cores.
    const uint32_t quant_blocks_per_row = quantize ? input_shape[-1] / fp8::BLOCK_W : 1;
    const uint32_t quant_block_wt = fp8::BLOCK_W / TILE_WIDTH;
    const uint32_t rope_wt = tensor_args.rope.has_value() ? tensor_args.rope->padded_shape()[-1] / TILE_WIDTH : 0;

    uint32_t single_page_size;  // bytes per page / CB page
    uint32_t Wt;                // width pages per (head, seq-row)
    uint32_t input_Ht;          // input seq in page-rows
    uint32_t cache_HtWt;        // cache page-rows per head
    uint32_t writer_tile_height;
    if (has_rope || quantize) {
        // Split tiled inputs are streamed in complete 32-row blocks through untilize.
        single_page_size = tt::tile_size(data_format);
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
    // effective block-cyclic chip count
    const uint32_t linear_factor = kv_cache_linear_factor(cache, args.cluster_axis, args.tp_axis);
    const uint32_t chunk_local_t = window_Ht / tp_factor;  // tile-rows THIS chip actually writes

    // Work split: one tile per "block", over the rows this chip WRITES (chunk_local_t == window_Ht at tp=1).
    // A quantizing write splits each block into quant_blocks_per_row units.
    const uint32_t num_blocks_of_work = input_shape[1] * chunk_local_t * quant_blocks_per_row;

    const auto compute_grid = device->compute_with_storage_grid_size();
    auto [num_cores, all_cores, core_group_1, core_group_2, num_blocks_per_core_g1, num_blocks_per_core_g2] =
        args.sub_core_grids.has_value()
            ? tt::tt_metal::split_work_to_cores(*args.sub_core_grids, num_blocks_of_work, /*row_wise=*/true)
            : tt::tt_metal::split_work_to_cores(compute_grid, num_blocks_of_work, /*row_wise=*/true);

    tt::tt_metal::ProgramDescriptor desc;

    const uint32_t block_tiles = quantize ? quant_block_wt : (has_rope ? cache_shape[-1] / TILE_WIDTH : 1);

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

    if (args.key_limit.has_value()) {
        const tt::DataFormat cache_format = datatype_to_dataformat_converter(cache.dtype());
        const uint32_t cache_page_size = tt::tile_size(cache_format);
        desc.cbs.push_back(CBDescriptor{
            .total_size = kNumInputPagesDoubleBuffered * cache_page_size,
            .core_ranges = all_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = kUntilizedCbIndex,
                .data_format = cache_format,
                .page_size = cache_page_size,
            }}},
        });
    }

    if (quantize) {
        const auto add_cb = [&](uint32_t index, tt::DataFormat format, uint32_t pages, uint32_t page_size) {
            desc.cbs.push_back(CBDescriptor{
                .total_size = pages * page_size,
                .core_ranges = all_cores,
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = static_cast<uint8_t>(index),
                    .data_format = format,
                    .page_size = page_size,
                }}},
            });
        };
        const uint32_t fp32_tile = tt::tile_size(tt::DataFormat::Float32);
        const uint32_t bf16_tile = tt::tile_size(tt::DataFormat::Float16_b);
        const uint32_t e4m3_tile = TILE_HEIGHT * TILE_WIDTH;
        add_cb(kRopeCbIndex, tt::DataFormat::Float16_b, kNumInputPagesDoubleBuffered * rope_wt, bf16_tile);
        add_cb(kQuantRopeOutCbIndex, tt::DataFormat::Float16_b, kNumInputPagesDoubleBuffered * rope_wt, bf16_tile);
        add_cb(kQuantTileCbIndex, tt::DataFormat::Float32, quant_block_wt, fp32_tile);
        add_cb(kQuantScalerCbIndex, tt::DataFormat::Float32, 1, fp32_tile);
        // The abs and 1/scale tiles are produced and consumed within one compute unit: single-buffered.
        add_cb(kQuantAbsCbIndex, tt::DataFormat::Float32, quant_block_wt, fp32_tile);
        add_cb(kQuantScaleTilesCbIndex, tt::DataFormat::Float32, kNumInputPagesDoubleBuffered, fp32_tile);
        add_cb(kQuantInvScaleTilesCbIndex, tt::DataFormat::Float32, 1, fp32_tile);
        // One packed scale field per token row of a tile row.
        add_cb(kQuantScaleScratchCbIndex, tt::DataFormat::Float32, 1, TILE_HEIGHT * packed::SCALE_BYTES);
        add_cb(kUntilizedCbIndex, tt::DataFormat::Fp8_e4m3, kNumInputPagesDoubleBuffered * quant_block_wt, e4m3_tile);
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

    // Reader compile args: row height, metadata flag/CB, BF16 untilize flag, two tile widths.
    // Accessors follow for input, optional RoPE, and optional kv_actual_global metadata.
    KernelDescriptor::CompileTimeArgs reader_compile_args = {
        writer_tile_height,
        static_cast<uint32_t>(has_metadata),
        has_metadata ? kReaderMetaCbIndex : 0u,
        static_cast<uint32_t>(has_rope),
        (has_rope || quantize) ? input_shape[-1] / TILE_WIDTH : 0u,
        (has_rope || quantize) ? rope_wt : 0u};
    TensorAccessorArgs(input.mesh_tensor()).append_to(reader_compile_args);
    if (tensor_args.rope.has_value()) {
        TensorAccessorArgs(tensor_args.rope->mesh_tensor()).append_to(reader_compile_args);
    }
    if (has_metadata) {
        TensorAccessorArgs(tensor_args.kv_actual_global->mesh_tensor()).append_to(reader_compile_args);
    }

    KernelDescriptor reader_kernel;
    reader_kernel.kernel_source = kReaderKernelPath;
    reader_kernel.source_type = KernelDescriptor::SourceType::FILE_PATH;
    reader_kernel.core_ranges = all_cores;
    reader_kernel.compile_time_args = std::move(reader_compile_args);
    reader_kernel.config = ReaderConfigDescriptor{};

    // Writer kernel descriptor. Compile args (uniform leading layout so the kernel offsets are fixed):
    // [0]=kUntilizedCbIndex behind a compute kernel, else kSrcCbIndex, [1]=has_metadata, [2]=kMetaCbIndex (placeholder
    // 0 on scalar path), [3]=writer_tile_height, [4]=has_valid, [5]=BF16 untilize, [6]=block_pages, [7..]=cache
    // accessor, then (metadata path only) ONE metadata accessor (the slot_idx and kv_actual_global tensors share an
    // identical 1-element uint32 replicated-DRAM layout, so the same TensorAccessorArgs serves both reads).
    // writer_tile_height divides kv tokens into the page-row unit (TILE_HEIGHT for TILE, 1 for ROW_MAJOR). On the
    // metadata path the writer reads slot_idx then kv_actual_global (each element [0]) via this accessor against the
    // two raw addresses in common args 8/9; on the scalar path it reads them directly from common args 8/9.
    KernelDescriptor::CompileTimeArgs writer_compile_args = {
        (has_rope || quantize || args.key_limit.has_value()) ? kUntilizedCbIndex : kSrcCbIndex,
        static_cast<uint32_t>(has_metadata),
        has_metadata ? kMetaCbIndex : 0u,
        writer_tile_height,
        static_cast<uint32_t>(has_valid),
        static_cast<uint32_t>(has_rope),
        block_tiles};
    TensorAccessorArgs(cache.mesh_tensor()).append_to(writer_compile_args);
    if (has_metadata) {
        // One accessor reused for both 1-element tensors (identical layout).
        TensorAccessorArgs(tensor_args.slot_idx->mesh_tensor()).append_to(writer_compile_args);
    }

    KernelDescriptor writer_kernel;
    writer_kernel.kernel_source = kWriterKernelPath;
    writer_kernel.source_type = KernelDescriptor::SourceType::FILE_PATH;
    writer_kernel.core_ranges = all_cores;
    writer_kernel.compile_time_args = std::move(writer_compile_args);
    writer_kernel.config = WriterConfigDescriptor{};

    // Common rt-args: per-chip kernel inputs for on-device update_idxt + start_id derivation.
    // Word 0 is the device rank. Words 1-7 are shared across the range.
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
    const auto& src_tensor = input.mesh_tensor();
    const auto& dst_tensor = cache.mesh_tensor();
    reader_kernel.emplace_common_runtime_args({src_tensor});
    if (has_input_window(args, input_shape[-2])) {
        // Window row r of head h reads input row h * INPUT_ROW_STRIDE_T + offset + r. A windowed call has no
        // rope binding, so the offset sits right after the source binding (index 9).
        reader_kernel.defines.emplace_back("INPUT_ROW_STRIDE_T", std::to_string(input_Ht));
        reader_kernel.emplace_common_runtime_args({input_row_offset_page_rows(args, cache)});
    }
    if (tensor_args.rope.has_value()) {
        reader_kernel.emplace_common_runtime_args({tensor_args.rope->mesh_tensor()});
    }
    writer_kernel.emplace_common_runtime_args({dst_tensor});
    // Quantizing-write args, defined (and ignored) in every program.
    reader_kernel.named_compile_time_args.emplace_back("quantize_scaler_cb", kQuantScalerCbIndex);
    reader_kernel.named_compile_time_args.emplace_back("quantize_rope_cb", kRopeCbIndex);
    writer_kernel.named_compile_time_args.emplace_back("quantize_scale_tiles_cb", kQuantScaleTilesCbIndex);
    writer_kernel.named_compile_time_args.emplace_back("quantize_scale_scratch_cb", kQuantScaleScratchCbIndex);
    writer_kernel.named_compile_time_args.emplace_back("quantize_rope_cb", kQuantRopeOutCbIndex);
    for (KernelDescriptor* kernel : {&reader_kernel, &writer_kernel}) {
        kernel->named_compile_time_args.emplace_back("quantize_latent", static_cast<uint32_t>(quantize));
        kernel->named_compile_time_args.emplace_back("quantize_blocks_per_row", quant_blocks_per_row);
    }
    const uint32_t g1_numcores = core_group_1.num_cores();

    const auto cores = corerange_to_cores(all_cores, num_cores, /*row_wise=*/true);
    reader_kernel.runtime_args.reserve(num_cores);
    writer_kernel.runtime_args.reserve(num_cores);

    KernelDescriptor compute_kernel;
    if (quantize) {
        compute_kernel.kernel_source = kQuantizeComputeKernelPath;
        compute_kernel.core_ranges = all_cores;
        compute_kernel.compile_time_args = {
            kSrcCbIndex,
            kQuantTileCbIndex,
            kQuantScalerCbIndex,
            kQuantAbsCbIndex,
            kQuantScaleTilesCbIndex,
            kQuantInvScaleTilesCbIndex,
            kUntilizedCbIndex,
            kRopeCbIndex,
            kQuantRopeOutCbIndex,
            std::bit_cast<uint32_t>(fp8::SCALE_CLAMP_MIN),
            std::bit_cast<uint32_t>(fp8::SCALE_CLAMP_MAX),
            std::bit_cast<uint32_t>(1.0f / fp8::E4M3_MAX_NORMAL),
            quant_block_wt,
            quant_blocks_per_row,
            rope_wt};
        // FP8 CBs need 32-bit DEST; it also keeps the reduce and divide in fp32.
        compute_kernel.config = ComputeConfigDescriptor{.fp32_dest_acc_en = true};
    } else if (has_rope) {
        compute_kernel.kernel_source =
            "ttnn/cpp/ttnn/operations/data_movement/untilize/device/kernels/compute/untilize_variable_num_blocks.cpp";
        compute_kernel.core_ranges = all_cores;
        compute_kernel.compile_time_args = {block_tiles, kSrcCbIndex, kUntilizedCbIndex};
        compute_kernel.config = ComputeConfigDescriptor{};
    } else if (args.key_limit.has_value()) {
        compute_kernel.kernel_source = kLimitKeysComputeKernelPath;
        compute_kernel.core_ranges = all_cores;
        compute_kernel.compile_time_args = {kSrcCbIndex, kUntilizedCbIndex, std::bit_cast<uint32_t>(*args.key_limit)};
        compute_kernel.config = ComputeConfigDescriptor{};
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

        if (quantize) {
            compute_kernel.emplace_runtime_args(core, {num_blocks_per_core, num_blocks_written});
        } else if (has_rope) {
            compute_kernel.emplace_runtime_args(core, {num_blocks_per_core});
        } else if (args.key_limit.has_value()) {
            compute_kernel.emplace_runtime_args(core, {num_blocks_per_core * Wt});
        }
        num_blocks_written += num_blocks_per_core;
    }

    desc.kernels.push_back(std::move(reader_kernel));
    desc.kernels.push_back(std::move(writer_kernel));
    if (quantize || has_rope || args.key_limit.has_value()) {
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
    return create_kv_mesh_workload<descriptor_adapter_t, ProgramFactory>(args, tensor_coords, tensor_args, output, 2);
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
    for (auto& [coordinate_range, program] : cached_workload.workload.get_programs()) {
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

namespace {

constexpr auto kRingWriterKernelPath =
    "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/update_padded_kv_cache/device/kernels/dataflow/"
    "write_sliding_window_kv_cache.cpp";
constexpr uint32_t kRingSrcCbIndex = 0;
constexpr uint32_t kRingDstCbIndex = 1;
constexpr uint32_t kRingMetaCbIndex = 2;
constexpr uint32_t kRingMetadataBytes = 16;
constexpr uint32_t kRingSlotArg = 4;
constexpr uint32_t kRingKvActualArg = 5;
constexpr uint32_t kRingValidArg = 6;

using RingOp = WriteSlidingWindowKvCacheDeviceOperation;

bool ring_has_metadata(const RingOp::tensor_args_t& tensor_args) { return tensor_args.slot_idx.has_value(); }

std::array<uint32_t, 3> ring_metadata_args(
    const RingOp::operation_attributes_t& args, const RingOp::tensor_args_t& tensor_args) {
    if (ring_has_metadata(tensor_args)) {
        return {
            tensor_args.slot_idx->mesh_buffer().address(),
            tensor_args.kv_actual_global->mesh_buffer().address(),
            tensor_args.valid_global->mesh_buffer().address(),
        };
    }
    return {args.slot_idx, args.kv_actual_global, args.valid_global};
}

void validate_ring_structure(const RingOp::operation_attributes_t& args, const RingOp::tensor_args_t& tensor_args) {
    const auto& cache = tensor_args.cache;
    const auto& input = tensor_args.input;
    TT_FATAL(
        cache.storage_type() == StorageType::DEVICE && input.storage_type() == StorageType::DEVICE,
        "write_sliding_window_kv_cache requires device tensors");
    TT_FATAL(cache.device() == input.device(), "cache and input must be on the same device");
    TT_FATAL(
        cache.layout() == Layout::TILE && input.layout() == Layout::TILE,
        "write_sliding_window_kv_cache requires TILE layout");
    TT_FATAL(
        cache.dtype() == DataType::BFLOAT8_B && input.dtype() == DataType::BFLOAT8_B,
        "write_sliding_window_kv_cache requires bfloat8_b tensors (got cache={}, input={})",
        cache.dtype(),
        input.dtype());
    for (const auto* tensor : {&cache, &input}) {
        const auto tile = tensor->tensor_spec().tile();
        TT_FATAL(
            tile.get_height() == TILE_HEIGHT && tile.get_width() == TILE_WIDTH && !tile.get_transpose_within_face() &&
                !tile.get_transpose_of_faces(),
            "write_sliding_window_kv_cache requires standard 32x32 tiles in ordinary face order");
        TT_FATAL(
            tensor->logical_shape() == tensor->padded_shape(),
            "write_sliding_window_kv_cache requires unpadded tensors");
    }
    const auto& cshape = cache.padded_shape();
    const auto& ishape = input.padded_shape();
    TT_FATAL(cshape.rank() == 4 && cshape[1] == 1, "cache must be [entries, 1, ring_size, width], got {}", cshape);
    TT_FATAL(
        ishape.rank() == 4 && ishape[0] == 1 && ishape[1] == 1,
        "input must be [1, 1, chunk_size, width], got {}",
        ishape);
    TT_FATAL(cshape[-1] == ishape[-1], "cache width {} != input width {}", cshape[-1], ishape[-1]);
    TT_FATAL(
        cshape[-1] % TILE_WIDTH == 0 && cshape[-2] >= TILE_HEIGHT && cshape[-2] % TILE_HEIGHT == 0 &&
            ishape[-2] >= TILE_HEIGHT && ishape[-2] % TILE_HEIGHT == 0,
        "write_sliding_window_kv_cache requires 32-aligned dims (cache={}, input={})",
        cshape,
        ishape);
    TT_FATAL(
        args.num_layers > 0 && args.layer_idx < args.num_layers && cshape[0] % args.num_layers == 0,
        "layer_idx {} / num_layers {} incompatible with cache entries {}",
        args.layer_idx,
        args.num_layers,
        cshape[0]);
    TT_FATAL(
        args.sp_factor > 0 && (ishape[-2] / TILE_HEIGHT) % args.sp_factor == 0,
        "input tile rows must divide evenly across {} SP shards",
        args.sp_factor);
    const bool has_slot = tensor_args.slot_idx.has_value();
    const bool has_actual = tensor_args.kv_actual_global.has_value();
    const bool has_valid = tensor_args.valid_global.has_value();
    TT_FATAL(
        has_slot == has_actual && has_slot == has_valid,
        "write_sliding_window_kv_cache metadata tensors (slot_idx, kv_actual_global, valid_global) must all be "
        "present or all absent");
}

void validate_ring_runtime(const RingOp::operation_attributes_t& args, const RingOp::tensor_args_t& tensor_args) {
    const auto& cache = tensor_args.cache;
    if (ring_has_metadata(tensor_args)) {
        const auto& meta_mem = tensor_args.slot_idx->memory_config();
        validate_kv_cache_metadata_tensor(*tensor_args.slot_idx, cache, meta_mem, "slot_idx");
        validate_kv_cache_metadata_tensor(*tensor_args.kv_actual_global, cache, meta_mem, "kv_actual_global");
        validate_kv_cache_metadata_tensor(*tensor_args.valid_global, cache, meta_mem, "valid_global");
    } else {
        TT_FATAL(
            args.valid_global >= args.kv_actual_global &&
                args.valid_global - args.kv_actual_global <= tensor_args.input.logical_shape()[-2],
            "valid_global must be within the input chunk");
        const uint32_t num_slots = cache.padded_shape()[0] / args.num_layers;
        TT_FATAL(args.slot_idx < num_slots, "slot_idx {} out of range [0, {})", args.slot_idx, num_slots);
        TT_FATAL(
            args.kv_actual_global % TILE_HEIGHT == 0,
            "kv_actual_global ({}) must be 32-token tile-aligned",
            args.kv_actual_global);
    }
}

}  // namespace

RingOp::program_factory_t RingOp::select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
    return MeshWorkloadFactory{};
}

void RingOp::validate_on_program_cache_miss(const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    validate_ring_structure(args, tensor_args);
    validate_ring_runtime(args, tensor_args);
}

void RingOp::validate_on_program_cache_hit(const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    // Tile geometry and face order are absent from the program hash.
    validate_ring_structure(args, tensor_args);
    validate_ring_runtime(args, tensor_args);
}

RingOp::spec_return_value_t RingOp::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& tensor_args) {
    return tensor_args.cache.tensor_spec();
}

RingOp::topology_return_value_t RingOp::compute_output_topologies(
    const operation_attributes_t&, const tensor_args_t& tensor_args) {
    return {tensor_args.cache.tensor_topology()};
}

RingOp::tensor_return_value_t RingOp::create_output_tensors(
    const operation_attributes_t&, const tensor_args_t& tensor_args) {
    return tensor_args.cache;
}

ttsl::hash::hash_t RingOp::compute_program_hash(const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& cache = tensor_args.cache;
    const auto& input = tensor_args.input;
    const bool has_meta = ring_has_metadata(tensor_args);
    return tt::tt_metal::operation::hash_operation<RingOp>(
        args.layer_idx,
        args.num_layers,
        args.sp_factor,
        has_meta,
        cache.dtype(),
        cache.layout(),
        cache.memory_config(),
        cache.padded_shape(),
        input.dtype(),
        input.layout(),
        input.memory_config(),
        input.padded_shape(),
        has_meta ? std::optional<MemoryConfig>{tensor_args.slot_idx->memory_config()} : std::nullopt);
}

tt::tt_metal::ProgramDescriptor RingOp::ProgramFactory::create_descriptor(
    const operation_attributes_t& args,
    const tensor_args_t& tensor_args,
    tensor_return_value_t&,
    const std::optional<ttnn::MeshCoordinate>&) {
    const auto& cache = tensor_args.cache;
    const auto& input = tensor_args.input;
    auto* device = cache.device();
    const bool has_meta = ring_has_metadata(tensor_args);
    const uint32_t Wt = cache.padded_shape()[-1] / TILE_WIDTH;
    const uint32_t cache_Ht = cache.padded_shape()[-2] / TILE_HEIGHT;
    const uint32_t input_Ht = input.padded_shape()[-2] / TILE_HEIGHT;
    const uint32_t tile_bytes = cache.mesh_buffer().aligned_page_size();

    auto [num_cores, all_cores, core_group_1, core_group_2, cols_g1, cols_g2] =
        tt::tt_metal::split_work_to_cores(device->compute_with_storage_grid_size(), Wt, /*row_wise=*/true);

    tt::tt_metal::ProgramDescriptor desc;
    const auto data_fmt = datatype_to_dataformat_converter(cache.dtype());
    desc.cbs.push_back(CBDescriptor{
        .total_size = tile_bytes,
        .core_ranges = all_cores,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = kRingSrcCbIndex,
            .data_format = data_fmt,
            .page_size = tile_bytes,
        }}},
    });
    desc.cbs.push_back(CBDescriptor{
        .total_size = tile_bytes,
        .core_ranges = all_cores,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = kRingDstCbIndex,
            .data_format = data_fmt,
            .page_size = tile_bytes,
        }}},
    });
    if (has_meta) {
        desc.cbs.push_back(CBDescriptor{
            .total_size = kRingMetadataBytes,
            .core_ranges = all_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = kRingMetaCbIndex,
                .data_format = tt::DataFormat::UInt32,
                .page_size = kRingMetadataBytes,
            }}},
        });
    }

    KernelDescriptor kernel;
    kernel.kernel_source = kRingWriterKernelPath;
    kernel.source_type = KernelDescriptor::SourceType::FILE_PATH;
    kernel.core_ranges = all_cores;
    kernel.config = ReaderConfigDescriptor{};
    kernel.compile_time_args = {
        kRingSrcCbIndex,
        kRingDstCbIndex,
        has_meta ? 1u : 0u,
        kRingMetaCbIndex,
        args.sp_factor,
        cache.padded_shape()[0] / args.num_layers};
    TensorAccessorArgs(input.buffer()).append_to(kernel.compile_time_args);
    TensorAccessorArgs(cache.buffer()).append_to(kernel.compile_time_args);
    if (has_meta) {
        TensorAccessorArgs(tensor_args.slot_idx->buffer()).append_to(kernel.compile_time_args);
    }

    const auto [arg4, arg5, arg6] = ring_metadata_args(args, tensor_args);
    kernel.emplace_common_runtime_args({
        args.layer_idx,
        args.num_layers,
        Wt,
        cache_Ht,
        arg4,
        arg5,
        arg6,
        input_Ht,
    });
    kernel.emplace_common_runtime_args({input.buffer()});
    kernel.emplace_common_runtime_args({cache.buffer()});

    const uint32_t g1_cores = core_group_1.num_cores();
    uint32_t col = 0;
    uint32_t core_idx = 0;
    for (const auto& core : corerange_to_cores(all_cores, num_cores, /*row_wise=*/true)) {
        const uint32_t count = (core_idx < g1_cores) ? cols_g1 : cols_g2;
        kernel.emplace_runtime_args(core, {col, count});
        col += count;
        ++core_idx;
    }
    desc.kernels.push_back(std::move(kernel));
    return desc;
}

RingOp::MeshWorkloadFactory::cached_mesh_workload_t RingOp::MeshWorkloadFactory::create_mesh_workload(
    const operation_attributes_t& args,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& output) {
    return descriptor_adapter_t::create_mesh_workload(args, tensor_coords, tensor_args, output);
}

void RingOp::MeshWorkloadFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached_workload,
    const operation_attributes_t& args,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& output) {
    descriptor_adapter_t::apply_descriptor(cached_workload, args, tensor_args, output);
    constexpr uint32_t kKernelHandle = 0;
    const auto [arg4, arg5, arg6] = ring_metadata_args(args, tensor_args);
    for (auto& [range, program] : cached_workload.workload.get_programs()) {
        auto& common = GetCommonRuntimeArgs(program, kKernelHandle);
        TT_FATAL(kRingValidArg < common.size(), "write_sliding_window_kv_cache kernel missing metadata args");
        common[kRingSlotArg] = arg4;
        common[kRingKvActualArg] = arg5;
        common[kRingValidArg] = arg6;
    }
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::update_padded_kv_cache

namespace ttnn::prim {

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
    uint32_t input_row_offset,
    std::optional<uint32_t> input_rows,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids,
    std::optional<float> key_limit) {
    using OperationType =
        ttnn::operations::experimental::deepseek_prefill::update_padded_kv_cache::UpdatePaddedKvCacheDeviceOperation;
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
        .sub_core_grids = sub_core_grids,
        .key_limit = key_limit,
    };
    auto tensor_args = OperationType::tensor_args_t{
        .cache = cache,
        .input = input,
        .slot_idx = slot_idx_tensor,
        .kv_actual_global = kv_actual_global_tensor,
        .valid_global = valid_global_tensor,
        .rope = rope,
    };
    return ttnn::device_operation::launch<OperationType>(attrs, tensor_args);
}

ttnn::Tensor write_sliding_window_kv_cache(
    const ttnn::Tensor& cache,
    const ttnn::Tensor& input,
    const std::optional<ttnn::Tensor>& slot_idx_tensor,
    const std::optional<ttnn::Tensor>& kv_actual_global_tensor,
    const std::optional<ttnn::Tensor>& valid_global_tensor,
    uint32_t slot_idx,
    uint32_t kv_actual_global,
    uint32_t valid_global,
    uint32_t layer_idx,
    uint32_t num_layers,
    uint32_t sp_factor) {
    using OperationType = ttnn::operations::experimental::deepseek_prefill::update_padded_kv_cache::
        WriteSlidingWindowKvCacheDeviceOperation;
    auto attrs = OperationType::operation_attributes_t{
        .slot_idx = slot_idx,
        .kv_actual_global = kv_actual_global,
        .valid_global = valid_global,
        .layer_idx = layer_idx,
        .num_layers = num_layers,
        .sp_factor = sp_factor,
    };
    auto tensor_args = OperationType::tensor_args_t{
        .cache = cache,
        .input = input,
        .slot_idx = slot_idx_tensor,
        .kv_actual_global = kv_actual_global_tensor,
        .valid_global = valid_global_tensor,
    };
    return ttnn::device_operation::launch<OperationType>(attrs, tensor_args);
}

}  // namespace ttnn::prim
