// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "rotary_embedding_indexed_device_operation.hpp"

#include <cstdint>
#include <variant>
#include <unordered_map>
#include <utility>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "ttnn/device.hpp"
#include "ttnn/device_operation_detail.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/experimental/transformer/rotary_embedding_llama/device/rotary_embedding_llama_metal2_common.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::rotary_embedding_indexed {

using namespace tt::tt_metal;
using namespace tt::constants;
using namespace tt::tt_metal;
// Reused-kernel binding vocabulary (CB / tensor names, writer+compute sources) — single-sourced here.
using namespace ttnn::experimental::prim::rope_metal2;

namespace {

// Reuse llama's rotary compute and binding vocabulary. The indexed reader selects
// the SP/TP position and rotary channel region; our writer places the rotated tiles
// into the full-width output and copies the remaining channels directly.
constexpr auto kReaderKernelPath =
    "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/rotary_embedding_indexed/device/kernels/dataflow/"
    "reader_rotary_embedding_indexed_interleaved_start_id.cpp";

// Metadata path only: L1-scratch CB the reader reads the metadata page into. The metadata tensor is a
// dedicated 1-element uint32 tensor holding kv_actual_global directly at element [0]; the reader
// NoC-reads only that one element (4 bytes). kMetadataBytes is the CB page size, kept at the 16-byte
// L1 page-alignment floor -- the read itself is 4 bytes.
constexpr uint32_t kMetadataBytes = 16;  // CB page size (16B L1 alignment floor); only 4B (element [0]) is read

// Metadata-path-only names (everything else comes from rope_metal2).
const ScratchpadSpecName META_SCRATCH{"meta"};
const TensorParamName METADATA_PARAM{"metadata"};
const TensorParamName CONCAT_PREFIX_PARAM{"concat_prefix"};
// row_major_output only: the prefix tiles the reader hands compute, and the untilized rows compute hands the writer.
const DFBSpecName PREFIX_DFB{"prefix"};
const DFBSpecName ROWS_DFB{"rows"};

uint32_t axis_extent(const distributed::MeshDeviceView& mesh_view, uint32_t axis) {
    return axis == 0 ? mesh_view.num_rows() : mesh_view.num_cols();
}

uint32_t subshard_extent(const distributed::MeshDeviceView& mesh_view, const std::optional<uint32_t>& axis) {
    return axis.has_value() ? axis_extent(mesh_view, *axis) : 1;
}

// Cos/sin retain the full SP slab; recover its tile height from the query subshard for both
// host bounds validation and the reader's compile-time geometry.
uint32_t full_sp_slab_tiles(
    const Tensor& input, const distributed::MeshDeviceView& mesh_view, const std::optional<uint32_t>& axis) {
    return (input.padded_shape()[-2] / TILE_HEIGHT) * subshard_extent(mesh_view, axis);
}

// Structural + per-call checks shared by the cache-miss and cache-hit paths. The structural checks
// (cluster_axis, 2D mesh, chunk height) run on both paths; the kv_actual_global VALUE checks run only
// on the SCALAR path — on the METADATA path kv_actual_global lives in the 1-element device tensor
// (read on-device, so its value can't be checked host-side) and is the caller's responsibility. The
// metadata TENSOR itself is still validated (storage/device/dtype/shape) on both paths below.
void validate_runtime_args(
    const RotaryEmbeddingIndexedDeviceOperation::operation_attributes_t& args,
    const RotaryEmbeddingIndexedDeviceOperation::tensor_args_t& tensor_args) {
    // cluster_axis selects which mesh dim is the SP axis (num_rows vs num_cols); any other value
    // would silently pick the wrong extent and corrupt the per-device sharding math.
    TT_FATAL(args.cluster_axis == 0 || args.cluster_axis == 1, "cluster_axis ({}) must be 0 or 1", args.cluster_axis);

    const auto& input = tensor_args.input;
    const auto& cos = tensor_args.cos;
    // Dereferenced on the next line, and Tensor::device() returns nullptr for host storage. The miss
    // validator's storage pins do not run on hits, so without this a host-storage cos faults here
    // instead of reporting.
    TT_FATAL(
        cos.storage_type() == StorageType::DEVICE,
        "rotary_embedding_indexed requires cos to be on device, but its storage type is {}",
        cos.storage_type());
    const auto& mesh_view = cos.device()->get_view();
    TT_FATAL(mesh_view.is_mesh_2d(), "rotary_embedding_indexed requires a 2D mesh");
    if (args.seq_subshard_axis.has_value()) {
        TT_FATAL(
            args.seq_subshard_axis.value() < 2 && args.seq_subshard_axis.value() != args.cluster_axis,
            "seq_subshard_axis must be a different mesh axis from cluster_axis");
        TT_FATAL(input.logical_shape()[-2] % TILE_HEIGHT == 0, "sequence subshards must contain whole query tiles");
    }
    const uint32_t chunk_local_t = full_sp_slab_tiles(input, mesh_view, args.seq_subshard_axis);
    // chunk_local_t is the per-chip chunk height in tiles and is used by the reader as a
    // divisor/modulus to derive the boundary chip; a zero-height input chunk would divide by zero.
    TT_FATAL(chunk_local_t > 0, "input chunk seq dim ({}) must be at least one tile", input.padded_shape()[-2]);

    // create_at sizes every DFB entry with tt::tile_size, derives its tile counts from the
    // architectural 32x32 constants and passes TILE_HEIGHT as the tile_height compile arg, and the tile
    // is absent from compute_program_hash. Runs on both paths so a non-standard tile is reported here
    // rather than as a mis-sized program on a miss or a TensorSpec mismatch on a hit.
    const auto require_standard_tile = [](const Tensor& tensor, const char* name) {
        // Assert the layout rather than skipping non-TILE tensors. All four operands are required to be
        // TILE, but that pin lives in the miss validator and so does not run on a hit; without this a
        // ROW_MAJOR operand would reach the framework's TensorSpec comparison and throw there instead of
        // being reported here. The layout is already being read, so this costs one comparison.
        TT_FATAL(
            tensor.layout() == Layout::TILE,
            "rotary_embedding_indexed does not currently support non-TILE layouts, but {} has {} layout",
            name,
            tensor.layout());
        const auto tile = tensor.tensor_spec().tile();
        TT_FATAL(
            tile.get_height() == TILE_HEIGHT && tile.get_width() == TILE_WIDTH,
            "rotary_embedding_indexed does not currently support tiles other than 32x32, but {} has a {}x{} "
            "tile",
            name,
            tile.get_height(),
            tile.get_width());
        TT_FATAL(
            !tile.get_transpose_within_face() && !tile.get_transpose_of_faces(),
            "rotary_embedding_indexed requires ordinary face order for {}",
            name);
    };
    if (input.layout() != Layout::ROW_MAJOR) {
        require_standard_tile(input, "input");
    }
    require_standard_tile(cos, "cos");
    require_standard_tile(tensor_args.sin, "sin");
    require_standard_tile(tensor_args.trans_mat, "trans_mat");
    if (tensor_args.concat_prefix.has_value()) {
        const auto& prefix = *tensor_args.concat_prefix;
        require_standard_tile(prefix, "concat_prefix");
        TT_FATAL(
            prefix.storage_type() == StorageType::DEVICE && prefix.is_allocated(), "concat_prefix must be on device");
        TT_FATAL(prefix.device() == input.device(), "concat_prefix must be on the input device");
        TT_FATAL(prefix.dtype() == input.dtype(), "concat_prefix dtype must match input");
        TT_FATAL(prefix.logical_shape().rank() == 4, "concat_prefix must be rank 4");
        for (uint32_t dim = 0; dim < 3; ++dim) {
            TT_FATAL(
                prefix.logical_shape()[dim] == input.logical_shape()[dim],
                "concat_prefix leading shape must match input");
            // The writer indexes both inputs with the input tensor's physical row stride.
            TT_FATAL(
                prefix.padded_shape()[dim] == input.padded_shape()[dim],
                "concat_prefix padded leading shape must match input");
        }
        TT_FATAL(prefix.logical_shape()[-1] % TILE_WIDTH == 0, "concat_prefix width must be tile-aligned");
        TT_FATAL(
            prefix.padded_shape()[-1] == prefix.logical_shape()[-1], "concat_prefix width must not have extra padding");
    }

    if (tensor_args.metadata.has_value()) {
        // Metadata path: kv_actual_global is read on-device from element [0] of the metadata tensor, so
        // its VALUE is the caller's responsibility. But the tensor is bound as tensor::metadata and read
        // on-device as uint32, so validate the tensor itself here (runs on both cache miss and hit,
        // since the metadata tensor can differ per call). dtype is NOT part of the program hash, so
        // without this guard a uint32-then-bf16 sequence would silently reuse the cached program.
        const auto& metadata = tensor_args.metadata.value();
        TT_FATAL(metadata.storage_type() == StorageType::DEVICE, "metadata must be on device");
        TT_FATAL(metadata.is_allocated(), "metadata must be allocated in a buffer on device");
        TT_FATAL(metadata.device() == input.device(), "metadata must be on the same device as input");
        TT_FATAL(
            metadata.dtype() == DataType::UINT32,
            "metadata must be uint32 (holds kv_actual_global, read on-device as uint32), got {}",
            metadata.dtype());
        TT_FATAL(
            metadata.logical_shape().volume() == 1,
            "metadata must be a single-element tensor (kv_actual_global at element [0]), got {} elements",
            metadata.logical_shape().volume());
        return;
    }

    // The reader divides kv_actual_global by TILE_HEIGHT to get its tile offset into the cos/sin
    // shard, so it must be tile-aligned.
    TT_FATAL(
        args.kv_actual_global % TILE_HEIGHT == 0,
        "kv_actual_global ({}) must be tile-aligned (a multiple of {})",
        args.kv_actual_global,
        TILE_HEIGHT);

    // Bound the largest update_idxt any chip reads from by the per-device cos/sin shard height.
    // Mirror the reader kernel's per-chip update_idxt exactly: each chip reads chunk_local_t tiles
    // starting at update_idxt, where chips before the boundary chip jump to the next slab
    // ((boundary_slab+1)*chunk_local_t), the boundary chip starts at boundary_slab*chunk_local_t +
    // offset, and chips after it stay on this slab. The max is the pre-boundary value WHEN a
    // pre-boundary chip exists (boundary_chip > 0); when kv_actual_global is exactly slab-aligned
    // (boundary_chip == 0) no chip jumps ahead, so a flat (+1 slab) bound would be off by a slab.
    const uint32_t sp_factor = axis_extent(mesh_view, args.cluster_axis);
    const uint32_t kv_actual_global_t = args.kv_actual_global / TILE_HEIGHT;
    const uint32_t cos_shard_Ht = cos.padded_shape()[-2] / TILE_HEIGHT;
    const uint32_t chunk_global_t = sp_factor * chunk_local_t;
    const uint32_t boundary_slab_t = (kv_actual_global_t / chunk_global_t) * chunk_local_t;
    const uint32_t boundary_chip = (kv_actual_global_t / chunk_local_t) % sp_factor;
    const uint32_t boundary_offset_t = kv_actual_global_t % chunk_local_t;
    const uint32_t max_update_idxt =
        (boundary_chip > 0) ? boundary_slab_t + chunk_local_t : boundary_slab_t + boundary_offset_t;
    TT_FATAL(
        max_update_idxt + chunk_local_t <= cos_shard_Ht,
        "kv_actual_global ({} tok) + chunk would index past the per-device cos/sin shard ({} tiles)",
        args.kv_actual_global,
        cos_shard_Ht);
}

// The reader's packed rank for `coord`: SP index | query-subshard index << 16.
uint32_t chip_entry(
    const RotaryEmbeddingIndexedDeviceOperation::operation_attributes_t& args,
    const RotaryEmbeddingIndexedDeviceOperation::tensor_args_t& tensor_args,
    const ttnn::MeshCoordinate& coord) {
    // Use the cache tensor for the SP coordinate and the query tensor for its subshard coordinate.
    const uint32_t sp_coord =
        ::ttnn::ccl::get_linearized_index_from_physical_coord(tensor_args.cos, coord, args.cluster_axis);
    const uint32_t subshard_coord =
        args.seq_subshard_axis.has_value()
            ? ::ttnn::ccl::get_linearized_index_from_physical_coord(tensor_args.input, coord, args.seq_subshard_axis)
            : 0;
    TT_FATAL(sp_coord <= 0xFFFF && subshard_coord <= 0xFFFF, "mesh coordinate {} does not fit the packed rank", coord);
    return sp_coord | (subshard_coord << 16);
}

ProgramRunArgs rank_args(uint32_t rank) {
    KernelRunArgs reader{.kernel = READER};
    reader.common_runtime_arg_values = {{"chip_rank", rank}};
    ProgramRunArgs values;
    values.kernel_run_args = {std::move(reader)};
    return values;
}

}  // namespace

RotaryEmbeddingIndexedDeviceOperation::program_factory_t RotaryEmbeddingIndexedDeviceOperation::select_program_factory(
    const operation_attributes_t& /*args*/, const tensor_args_t& /*tensor_args*/) {
    return MeshWorkloadFactory{};
}

void RotaryEmbeddingIndexedDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& input = tensor_args.input;
    const auto& cos = tensor_args.cos;
    const auto& sin = tensor_args.sin;
    const auto& trans_mat = tensor_args.trans_mat;

    TT_FATAL(input.storage_type() == StorageType::DEVICE, "input must be on device");
    TT_FATAL(cos.storage_type() == StorageType::DEVICE, "cos must be on device");
    TT_FATAL(sin.storage_type() == StorageType::DEVICE, "sin must be on device");
    TT_FATAL(trans_mat.storage_type() == StorageType::DEVICE, "trans_mat must be on device");
    if (args.sub_core_grids.has_value()) {
        const auto& cores = *args.sub_core_grids;
        const auto grid = input.device()->compute_with_storage_grid_size();
        TT_FATAL(
            cores.num_cores() > 0 && cores.bounding_box().end_coord.x < grid.x &&
                cores.bounding_box().end_coord.y < grid.y,
            "rotary_embedding_indexed: sub_core_grids {} must be non-empty and within the {}x{} worker grid",
            cores.str(),
            grid.x,
            grid.y);
    }

    // Every operand is bound as a tensor parameter and accessed on the input's mesh device, so all
    // must be allocated and live on that same device.
    TT_FATAL(input.is_allocated(), "input must be allocated in a buffer on device");
    TT_FATAL(cos.is_allocated(), "cos must be allocated in a buffer on device");
    TT_FATAL(sin.is_allocated(), "sin must be allocated in a buffer on device");
    TT_FATAL(trans_mat.is_allocated(), "trans_mat must be allocated in a buffer on device");
    TT_FATAL(cos.device() == input.device(), "cos must be on the same device as input");
    TT_FATAL(sin.device() == input.device(), "sin must be on the same device as input");
    TT_FATAL(trans_mat.device() == input.device(), "trans_mat must be on the same device as input");

    const bool rm_input = tensor_args.input.layout() == Layout::ROW_MAJOR;
    TT_FATAL(cos.layout() == Layout::TILE, "cos must be TILE layout");
    TT_FATAL(sin.layout() == Layout::TILE, "sin must be TILE layout");
    TT_FATAL(trans_mat.layout() == Layout::TILE, "trans_mat must be TILE layout");

    const auto& input_shape = input.padded_shape();
    const auto& cos_shape = cos.padded_shape();
    const auto& sin_shape = sin.padded_shape();
    const auto& trans_mat_shape = trans_mat.padded_shape();
    TT_FATAL(input_shape.rank() == 4, "input must be 4D (got rank {})", input_shape.rank());
    TT_FATAL(cos_shape.rank() == 4, "cos must be 4D (got rank {})", cos_shape.rank());
    // The reader pushes trans_mat as a single page (page 0) into a one-tile CB, so it must be exactly
    // one tile -- a larger tensor would be silently truncated to its first tile.
    TT_FATAL(
        trans_mat_shape.rank() == 4 && trans_mat_shape[0] == 1 && trans_mat_shape[1] == 1 &&
            trans_mat_shape[-2] == TILE_HEIGHT && trans_mat_shape[-1] == TILE_WIDTH,
        "trans_mat must be a single tile [1, 1, {}, {}] (got {})",
        TILE_HEIGHT,
        TILE_WIDTH,
        trans_mat_shape);
    TT_FATAL(cos.dtype() == sin.dtype(), "cos and sin dtype must match");
    TT_FATAL(cos_shape == sin_shape, "cos and sin must have the same shape");
    TT_FATAL(args.rotary_dim > 0 && args.rotary_dim % TILE_WIDTH == 0, "rotary_dim must be positive and tile-aligned");
    TT_FATAL(args.rotary_offset % TILE_WIDTH == 0, "rotary_offset must be tile-aligned");
    // Omitted dimensions preserve the legacy full padded-width operation. Explicit regions
    // must stay inside the supplied logical data, including both frequency tensors.
    const auto input_width =
        (args.rotary_dim_explicit ? input.logical_shape()[-1] : input_shape[-1]) / args.input_heads_per_group;
    const bool flash_tail = input_width == 512 && args.rotary_offset == 448 && args.rotary_dim == 64;
    // A 512-channel Flash head uses the same tiled prefix and rotary tail assembler
    // whether the input contains one head (window KV) or several (attention Q).
    const bool tail_to_rows = args.row_major_output && !tensor_args.concat_prefix && args.output_heads_per_group == 1 &&
                              (args.input_heads_per_group > 1 || flash_tail);
    if (args.input_heads_per_group != 1 || args.output_heads_per_group != 1) {
        TT_FATAL(
            !tensor_args.concat_prefix && (!args.row_major_output || tail_to_rows),
            "head grouping requires no external prefix");
        TT_FATAL(
            input.logical_shape() == input_shape && input_shape[-1] / TILE_WIDTH % args.input_heads_per_group == 0,
            "head grouping requires unpadded input and tile-aligned head width");
        const uint64_t heads = uint64_t{input_shape[1]} * args.input_heads_per_group;
        TT_FATAL(
            heads > 0 && heads <= UINT32_MAX && heads % args.output_heads_per_group == 0,
            "output groups must contain whole heads");
        TT_FATAL(
            uint64_t{input_shape[-1] / args.input_heads_per_group} * args.output_heads_per_group <= UINT32_MAX,
            "output group width too large");
        TT_FATAL(cos_shape[1] == 1 || cos_shape[1] == heads, "expected shared or per-head frequencies");
    }
    TT_FATAL(
        args.rotary_dim <= input_width && args.rotary_offset <= input_width - args.rotary_dim,
        "rotary region must fit within input head dim");
    TT_FATAL(args.rotary_dim == cos_shape[-1], "rotary_dim and cos head dim must match");
    if (args.rotary_dim_explicit) {
        TT_FATAL(
            args.rotary_dim == cos.logical_shape()[-1] && args.rotary_dim == sin.logical_shape()[-1],
            "rotary_dim must match logical cos and sin head dims");
    }

    if (args.round_bfp4) {
        TT_FATAL(
            input.device()->arch() == tt::ARCH::BLACKHOLE && input.dtype() == DataType::BFLOAT16 &&
                cos.dtype() == input.dtype() && sin.dtype() == input.dtype() && trans_mat.dtype() == input.dtype() &&
                !rm_input && !args.row_major_output && !args.pack_bfp8 && !tensor_args.concat_prefix &&
                input_width == 128 && args.rotary_offset == 64 && args.rotary_dim == 64 &&
                args.output_heads_per_group == 1 &&
                input.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED &&
                args.output_mem_config.memory_layout() == TensorMemoryLayout::INTERLEAVED,
            "round_bfp4 requires tiled interleaved Blackhole BF16 index heads with a 64-channel rotary tail");
    }
    if (tail_to_rows) {
        TT_FATAL(input.logical_shape() == input_shape, "tail-to-row output requires unpadded input");
    }
    if (args.pack_bfp8 || rm_input || tail_to_rows) {
        const bool pack_heads = args.input_heads_per_group == 1 && args.output_heads_per_group > 1;
        TT_FATAL(
            input.device()->arch() == tt::ARCH::BLACKHOLE && input.dtype() == DataType::BFLOAT16 &&
                cos.dtype() == input.dtype() && trans_mat.dtype() == input.dtype() &&
                input.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED &&
                (pack_heads || (tail_to_rows && !args.pack_bfp8 && !rm_input && args.output_heads_per_group == 1)) &&
                flash_tail && args.output_mem_config.memory_layout() == TensorMemoryLayout::INTERLEAVED,
            "row layout conversion or pack_bfp8 requires Blackhole BF16 head grouping and a 64-channel tail of a "
            "512-channel head");
    }
    const uint32_t input_seq = input_shape[-2];
    TT_FATAL(input_seq % TILE_HEIGHT == 0, "input seq dim ({}) must be tile-aligned", input_seq);
    if (args.row_major_output && !tail_to_rows) {
        TT_FATAL(
            tensor_args.concat_prefix.has_value(), "rotary_embedding_indexed row_major_output needs concat_prefix");
        TT_FATAL(
            args.rotary_offset == 0 && args.rotary_dim == input_shape[-1],
            "rotary_embedding_indexed row_major_output needs the input rotated across its whole width (rotary_offset "
            "{}, rotary_dim {}, input width {})",
            args.rotary_offset,
            args.rotary_dim,
            input_shape[-1]);
        TT_FATAL(
            tensor_args.concat_prefix->padded_shape()[-1] % args.rotary_dim == 0,
            "rotary_embedding_indexed row_major_output needs a concat_prefix width ({}) that is a multiple of "
            "rotary_dim ({})",
            tensor_args.concat_prefix->padded_shape()[-1],
            args.rotary_dim);
        TT_FATAL(
            input.dtype() == DataType::BFLOAT16,
            "rotary_embedding_indexed row_major_output needs a bfloat16 input, got {}",
            input.dtype());
        // The writer writes every padded row, one full-width row per output page.
        TT_FATAL(
            input.logical_shape() == input_shape &&
                tensor_args.concat_prefix->logical_shape() == tensor_args.concat_prefix->padded_shape(),
            "rotary_embedding_indexed row_major_output needs an unpadded input and concat_prefix (input {} padded to "
            "{})",
            input.logical_shape(),
            input_shape);
        TT_FATAL(
            args.output_mem_config.memory_layout() == TensorMemoryLayout::INTERLEAVED,
            "rotary_embedding_indexed row_major_output needs an interleaved output, got {}",
            args.output_mem_config.memory_layout());
    }

    validate_runtime_args(args, tensor_args);
}

void RotaryEmbeddingIndexedDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    // kv_actual_global is not hashed and can differ from the compiled program's call; re-validate
    // every hit. Structural specs are hashed wholesale, so a structural change misses rather than
    // arriving here -- but note the checks above the delegation in validate_on_program_cache_miss are
    // miss-only, so anything that must hold on a hit belongs in validate_runtime_args.
    validate_runtime_args(args, tensor_args);
}

RotaryEmbeddingIndexedDeviceOperation::spec_return_value_t RotaryEmbeddingIndexedDeviceOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& input = tensor_args.input;
    auto output_shape = input.logical_shape();
    if (args.input_heads_per_group != 1 || args.output_heads_per_group != 1) {
        output_shape = ttnn::Shape(
            {output_shape[0],
             output_shape[1] * args.input_heads_per_group / args.output_heads_per_group,
             output_shape[2],
             output_shape[3] / args.input_heads_per_group * args.output_heads_per_group});
    }
    if (tensor_args.concat_prefix.has_value()) {
        ttsl::SmallVector<uint32_t> dims;
        for (uint32_t i = 0; i < output_shape.rank(); ++i) {
            dims.push_back(output_shape[i]);
        }
        dims.back() += tensor_args.concat_prefix->logical_shape()[-1];
        output_shape = ttnn::Shape(dims);
    }
    return tt::tt_metal::TensorSpec(
        output_shape,
        tt::tt_metal::TensorLayout(
            args.round_bfp4 ? DataType::BFLOAT4_B : (args.pack_bfp8 ? DataType::BFLOAT8_B : input.dtype()),
            tt::tt_metal::PageConfig(args.row_major_output ? Layout::ROW_MAJOR : Layout::TILE),
            args.output_mem_config));
}

RotaryEmbeddingIndexedDeviceOperation::tensor_return_value_t
RotaryEmbeddingIndexedDeviceOperation::create_output_tensors(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    return create_device_tensor(compute_output_specs(args, tensor_args), tensor_args.input.device());
}

ttsl::hash::hash_t RotaryEmbeddingIndexedDeviceOperation::compute_program_hash(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    // The cache key must cover every structural spec the program is built from -- in particular every
    // TensorParameter's declared TensorSpec -- because on a cache hit Program::update_program_run_args REJECTS (does
    // not recompile) a tensor whose spec doesn't match the one baked at creation. Those parameters are
    // declared with default relaxations, so that comparison is Strict over the whole spec: logical shape,
    // padded shape, dtype, page config and alignment.
    //
    // Hash tensor_spec() wholesale rather than a projection of it, so the key and the framework's
    // accept/reject predicate agree by construction. Under a projection, two tensors differing only in a
    // field the projection drops (logical shape, or alignment) would share a key, hit, and then throw
    // from report_tensor_arg_mismatch instead of rebuilding. output_mem_config covers the output spec;
    // its dtype, shape and layout all follow the input.
    //
    // Only kv_actual_global is excluded: it is a reader runtime arg patched on cache hits, so successive
    // chunks reuse one cached program.
    auto hash = tt::tt_metal::operation::hash_operation<RotaryEmbeddingIndexedDeviceOperation>(
        tensor_args.metadata.has_value(),
        tensor_args.concat_prefix.has_value(),
        args.cluster_axis,
        args.seq_subshard_axis,
        args.rotary_dim,
        args.rotary_dim_explicit,
        args.rotary_offset,
        args.input_heads_per_group,
        args.output_heads_per_group,
        args.pack_bfp8,
        args.round_bfp4,
        args.compute_kernel_config,
        args.output_mem_config,
        args.row_major_output,
        args.sub_core_grids,
        tensor_args.input.tensor_spec(),
        tensor_args.cos.tensor_spec(),
        tensor_args.sin.tensor_spec(),
        tensor_args.trans_mat.tensor_spec());
    if (tensor_args.concat_prefix.has_value()) {
        hash = ttsl::hash::hash_objects(hash, tensor_args.concat_prefix->tensor_spec());
    }
    if (tensor_args.metadata.has_value()) {
        // metadata is an optional TensorParameter, compared just as strictly when it is present.
        hash = ttsl::hash::hash_objects(hash, tensor_args.metadata->tensor_spec());
    }
    return hash;
}

RotaryEmbeddingIndexedDeviceOperation::MeshWorkloadFactory::cached_program_t
RotaryEmbeddingIndexedDeviceOperation::MeshWorkloadFactory::create_at(
    const operation_attributes_t& args,
    const ttnn::MeshCoordinate& coord,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& output) {
    const auto& input = tensor_args.input.mesh_tensor();
    const auto& cos = tensor_args.cos.mesh_tensor();
    const auto& sin = tensor_args.sin.mesh_tensor();
    const auto& trans_mat = tensor_args.trans_mat.mesh_tensor();
    const auto& out = output.mesh_tensor();
    const bool has_metadata = tensor_args.metadata.has_value();
    const bool has_concat_prefix = tensor_args.concat_prefix.has_value();

    auto* mesh_device = tensor_args.input.device();

    const tt::DataFormat input_cb_data_format = datatype_to_dataformat_converter(input.dtype());
    const uint32_t input_single_tile_size = tt::tile_size(input_cb_data_format);
    const tt::DataFormat cos_cb_data_format = datatype_to_dataformat_converter(cos.dtype());
    const uint32_t cos_single_tile_size = tt::tile_size(cos_cb_data_format);
    const tt::DataFormat sin_cb_data_format = datatype_to_dataformat_converter(sin.dtype());
    const uint32_t sin_single_tile_size = tt::tile_size(sin_cb_data_format);
    const tt::DataFormat trans_mat_cb_data_format = datatype_to_dataformat_converter(trans_mat.dtype());
    const uint32_t trans_mat_single_tile_size = tt::tile_size(trans_mat_cb_data_format);
    const tt::DataFormat output_cb_data_format = datatype_to_dataformat_converter(out.dtype());
    const uint32_t output_single_tile_size = tt::tile_size(output_cb_data_format);

    const uint32_t batch = input.padded_shape()[0];
    const uint32_t n_heads = input.padded_shape()[1] * args.input_heads_per_group;
    const uint32_t seq_len_t = input.padded_shape()[2] / TILE_HEIGHT;
    const uint32_t input_head_dim_t = input.padded_shape()[3] / TILE_WIDTH / args.input_heads_per_group;
    const uint32_t prefix_head_dim_t =
        has_concat_prefix ? tensor_args.concat_prefix->mesh_tensor().padded_shape()[3] / TILE_WIDTH : 0;
    const uint32_t output_head_dim_t = input_head_dim_t + prefix_head_dim_t;
    const bool rm_input = tensor_args.input.layout() == Layout::ROW_MAJOR;
    const bool assemble = args.row_major_output || args.pack_bfp8 || args.round_bfp4 || rm_input;
    const uint32_t copy_width = assemble && !has_concat_prefix ? args.rotary_offset / TILE_WIDTH : prefix_head_dim_t;
    const uint32_t head_dim_t = args.rotary_dim / TILE_WIDTH;
    const uint32_t rotary_offset_t = args.rotary_offset / TILE_WIDTH;
    const uint32_t cos_seq_len_t = cos.padded_shape()[2] / TILE_HEIGHT;
    const uint32_t sin_seq_len_t = sin.padded_shape()[2] / TILE_HEIGHT;
    // cos/sin are the (much taller) per-device shards, so rotary coverage is bounded by the input.
    const uint32_t rotary_seq_len_t = seq_len_t;
    // Flag for whether or not sin/cos vary per head. If false, they will be broadcasted across heads.
    const bool freq_per_head = cos.padded_shape()[1] == n_heads;

    const auto& mesh_view = mesh_device->get_view();
    const uint32_t sp_factor = axis_extent(mesh_view, args.cluster_axis);

    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(mesh_device->arch(), args.compute_kernel_config);

    const auto grid = mesh_device->compute_with_storage_grid_size();
    const CoreRangeSet available =
        args.sub_core_grids.value_or(CoreRangeSet(CoreRange({0, 0}, {grid.x - 1, grid.y - 1})));

    const uint32_t num_input_tiles = 2 * head_dim_t;
    const uint32_t num_output_tiles = num_input_tiles;

    const bool row_major = true;
    const uint32_t num_cores = available.num_cores();
    const uint32_t batch_parallel_factor = std::min(batch, num_cores);
    const uint32_t seq_parallel_factor = std::min(num_cores / batch_parallel_factor, seq_len_t);
    const uint32_t head_parallel_factor = std::min(n_heads, num_cores / (batch_parallel_factor * seq_parallel_factor));
    const uint32_t heads_per_core = (n_heads + head_parallel_factor - 1) / head_parallel_factor;
    const uint32_t batch_per_core = (batch + batch_parallel_factor - 1) / batch_parallel_factor;
    const uint32_t seq_per_core = (seq_len_t + seq_parallel_factor - 1) / seq_parallel_factor;

    const uint32_t num_sin_cos_rows_per_core = (seq_len_t + seq_parallel_factor - 1) / seq_parallel_factor;
    const uint32_t num_rows_per_core = num_sin_cos_rows_per_core * heads_per_core;

    uint32_t num_cos_sin_tiles = 2 * head_dim_t * num_sin_cos_rows_per_core;
    uint32_t input_cb_num_tiles = num_sin_cos_rows_per_core * num_input_tiles;

    // The tiled writer's staging of the channels it copies through; the row-major writer copies none.
    const uint32_t zero_scratch_tiles = assemble ? 1u : std::max(1u, prefix_head_dim_t + input_head_dim_t - head_dim_t);
    // Without reload only for a few rows a core (it saves re-reading sin/cos) and only when its buffers below take at
    // most half the core's L1 above the allocator base, leaving the rest to L1-resident tensors: on few cores
    // (sub_core_grids) or with a wide row-major prefix they would not fit.
    uint64_t no_reload_l1_bytes =
        static_cast<uint64_t>(input_single_tile_size) * (input_cb_num_tiles + head_dim_t) +
        static_cast<uint64_t>(cos_single_tile_size + sin_single_tile_size) * (num_cos_sin_tiles + head_dim_t) +
        trans_mat_single_tile_size +
        static_cast<uint64_t>(input_single_tile_size) * (num_output_tiles + zero_scratch_tiles) +
        (has_metadata ? kMetadataBytes : 0);
    if (assemble) {
        // The prefix and rows buffers (two buffered tile rows, see below).
        no_reload_l1_bytes +=
            static_cast<uint64_t>(input_single_tile_size) * std::max(2u, num_sin_cos_rows_per_core) * copy_width +
            static_cast<uint64_t>(output_single_tile_size) * 2 * output_head_dim_t;
    }
    const uint64_t buffer_l1_bytes = mesh_device->l1_size_per_core() -
                                     mesh_device->allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1);
    const bool use_reload_impl =
        rm_input || num_rows_per_core > 8 || freq_per_head || no_reload_l1_bytes > buffer_l1_bytes / 2;
    if (use_reload_impl) {
        input_cb_num_tiles = rm_input ? 2 * input_head_dim_t : num_input_tiles;
        num_cos_sin_tiles = num_input_tiles;
    }

    // ------------------------------------------------------------------ dataflow buffers
    std::vector<DataflowBufferSpec> dfbs = {
        DataflowBufferSpec{
            .unique_id = INPUT_DFB,
            .entry_size = input_single_tile_size,
            .num_entries = input_cb_num_tiles,
            .data_format_metadata = input_cb_data_format},
        DataflowBufferSpec{
            .unique_id = COS_DFB,
            .entry_size = cos_single_tile_size,
            .num_entries = num_cos_sin_tiles,
            .data_format_metadata = cos_cb_data_format},
        DataflowBufferSpec{
            .unique_id = SIN_DFB,
            .entry_size = sin_single_tile_size,
            .num_entries = num_cos_sin_tiles,
            .data_format_metadata = sin_cb_data_format},
        DataflowBufferSpec{
            .unique_id = TRANS_MAT_DFB,
            .entry_size = trans_mat_single_tile_size,
            .num_entries = 1,
            .data_format_metadata = trans_mat_cb_data_format},
        DataflowBufferSpec{
            .unique_id = ROTATED_INTERM_DFB,
            .entry_size = input_single_tile_size,
            .num_entries = head_dim_t,
            .data_format_metadata = input_cb_data_format},
        DataflowBufferSpec{
            .unique_id = COS_INTERM_DFB,
            .entry_size = cos_single_tile_size,
            .num_entries = head_dim_t,
            .data_format_metadata = cos_cb_data_format},
        DataflowBufferSpec{
            .unique_id = SIN_INTERM_DFB,
            .entry_size = sin_single_tile_size,
            .num_entries = head_dim_t,
            .data_format_metadata = sin_cb_data_format},
        DataflowBufferSpec{
            .unique_id = OUT_DFB,
            .entry_size = input_single_tile_size,
            .num_entries = num_output_tiles,
            .data_format_metadata = input_cb_data_format},
    };

    const bool row_major_output = args.row_major_output;
    if (assemble) {
        // Two tile rows of each, so the reader and writer overlap compute.
        constexpr uint32_t buffered_tile_rows = 2;
        // Without reload, compute waits for all of a core's sin/cos rows before it takes any prefix, and the reader
        // pushes each row's sin/cos after that row's prefix, so the prefix buffer holds all of them.
        const uint32_t prefix_tile_rows =
            use_reload_impl ? buffered_tile_rows : std::max(buffered_tile_rows, num_sin_cos_rows_per_core);
        dfbs.push_back(DataflowBufferSpec{
            .unique_id = PREFIX_DFB,
            .entry_size = input_single_tile_size,
            // The row-major input is tilized locally into one complete head.
            .num_entries = rm_input ? input_head_dim_t : prefix_tile_rows * copy_width,
            .data_format_metadata = input_cb_data_format});
        dfbs.push_back(DataflowBufferSpec{
            .unique_id = ROWS_DFB,
            .entry_size = output_single_tile_size,
            .num_entries = buffered_tile_rows * output_head_dim_t,
            .data_format_metadata = output_cb_data_format});
    }

    std::vector<ScratchpadSpec> scratchpads = {
        ScratchpadSpec{.unique_id = ZERO_SCRATCH, .size_per_node = output_single_tile_size * zero_scratch_tiles},
    };
    if (has_metadata) {
        scratchpads.push_back(ScratchpadSpec{.unique_id = META_SCRATCH, .size_per_node = kMetadataBytes});
    }
    // ------------------------------------------------------------------ tensor parameters
    std::vector<TensorParameter> tensor_params = {
        TensorParameter{.unique_id = INPUT_PARAM, .spec = input.tensor_spec()},
        TensorParameter{.unique_id = COS_PARAM, .spec = cos.tensor_spec()},
        TensorParameter{.unique_id = SIN_PARAM, .spec = sin.tensor_spec()},
        TensorParameter{.unique_id = TRANS_MAT_PARAM, .spec = trans_mat.tensor_spec()},
        TensorParameter{.unique_id = OUTPUT_PARAM, .spec = out.tensor_spec()},
    };
    if (has_metadata) {
        tensor_params.push_back(
            TensorParameter{.unique_id = METADATA_PARAM, .spec = tensor_args.metadata->mesh_tensor().tensor_spec()});
    }
    // Bind input as the zero-width prefix fallback, so the writer can select its
    // path from prefix_Wt without a kernel preprocessor branch.
    const auto& prefix = has_concat_prefix ? tensor_args.concat_prefix->mesh_tensor() : input;
    tensor_params.push_back(TensorParameter{.unique_id = CONCAT_PREFIX_PARAM, .spec = prefix.tensor_spec()});

    ComputeHardwareConfig compute_hw_config =
        ComputeHardwareConfig{.fpu_math_fidelity = math_fidelity, .enable_32_bit_dest = fp32_dest_acc_en};
    if (mesh_device->arch() == tt::ARCH::QUASAR) {
        // Quasar sets the same common fields (gen2_hardware_configs.md shape 4).
        // TODO(#52269): Quasar unpack_modes are copied from TT-1.x.x and not yet optimized for Quasar.
        compute_hw_config = ComputeHardwareConfig{
            .fpu_math_fidelity = math_fidelity,
            .enable_32_bit_dest = fp32_dest_acc_en,
        };
    }

    if (args.pack_bfp8) {
        compute_hw_config.config_1xx =
            ComputeHardwareConfig::Compute1XXConfig{.bfp_pack_precision_mode = tt::tt_metal::Precision::Precise};
    }
    KernelSpec::CompilerOptions::Defines kernel_defines{
        {"RELOAD_IMPL", use_reload_impl ? "1" : "0"}, {"ROW_MAJOR_OUTPUT", row_major_output ? "1" : "0"}};
    if (rm_input) {
        kernel_defines.emplace("INDEXED_RM_INPUT", "1");
    }
    if (args.round_bfp4) {
        kernel_defines.emplace("INDEXED_ROUND_BFP4", "1");
    }
    if (rm_input || args.pack_bfp8 || args.round_bfp4) {
        kernel_defines.emplace("INDEXED_PACK_HEADS", "1");
    }
    KernelSpec::CompilerOptions::Defines reader_defines = kernel_defines;
    if (has_metadata) {
        reader_defines.emplace("HAS_METADATA", "1");
    }

    // ------------------------------------------------------------------ reader spec (this op's own)
    std::vector<DFBBinding> reader_dfbs = {
        DFBBinding{.dfb_spec_name = INPUT_DFB, .accessor_name = "input", .endpoint_type = DFBEndpointType::PRODUCER},
        DFBBinding{.dfb_spec_name = COS_DFB, .accessor_name = "cos", .endpoint_type = DFBEndpointType::PRODUCER},
        DFBBinding{.dfb_spec_name = SIN_DFB, .accessor_name = "sin", .endpoint_type = DFBEndpointType::PRODUCER},
        DFBBinding{
            .dfb_spec_name = TRANS_MAT_DFB, .accessor_name = "trans_mat", .endpoint_type = DFBEndpointType::PRODUCER},
    };
    std::vector<TensorBinding> reader_tensors = {
        TensorBinding{.tensor_parameter_name = INPUT_PARAM, .accessor_name = "input"},
        TensorBinding{.tensor_parameter_name = COS_PARAM, .accessor_name = "cos"},
        TensorBinding{.tensor_parameter_name = SIN_PARAM, .accessor_name = "sin"},
        TensorBinding{.tensor_parameter_name = TRANS_MAT_PARAM, .accessor_name = "trans_mat"},
    };
    if (assemble && !rm_input) {
        reader_dfbs.push_back(DFBBinding{
            .dfb_spec_name = PREFIX_DFB, .accessor_name = "prefix", .endpoint_type = DFBEndpointType::PRODUCER});
        reader_tensors.push_back(
            TensorBinding{.tensor_parameter_name = CONCAT_PREFIX_PARAM, .accessor_name = "concat_prefix"});
    }
    // meta is a reader-private staging region (fill + read back), so it is a Scratchpad, not a self-loop DFB.
    std::vector<ScratchpadBinding> reader_scratchpads;
    if (has_metadata) {
        reader_scratchpads.push_back(ScratchpadBinding{.scratchpad_spec_name = META_SCRATCH, .accessor_name = "meta"});
        reader_tensors.push_back(TensorBinding{.tensor_parameter_name = METADATA_PARAM, .accessor_name = "metadata"});
    }

    KernelSpec::RuntimeArgSchema reader_schema{
        .runtime_arg_names = {"batch_start", "batch_end", "seq_t_start", "seq_t_end", "head_start", "head_end"}};
    reader_schema.common_runtime_arg_names = {"chip_rank"};
    if (!has_metadata) {
        reader_schema.common_runtime_arg_names.push_back("kv_actual_global");
    }

    KernelSpec reader_spec{
        .unique_id = READER,
        .source = std::filesystem::path{kReaderKernelPath},
        .compiler_options = {.defines = reader_defines},
        .dfb_bindings = reader_dfbs,
        .scratchpad_bindings = reader_scratchpads,
        .tensor_bindings = reader_tensors,
        .compile_time_args =
            {{"n_heads", n_heads},
             {"Ht", seq_len_t},
             {"Wt", head_dim_t},
             {"input_Wt", input_head_dim_t},
             {"input_heads_per_group", args.input_heads_per_group},
             {"rotary_offset_t", rotary_offset_t},
             {"freq_per_head", static_cast<uint32_t>(freq_per_head)},
             {"cos_Ht", cos_seq_len_t},
             {"sin_Ht", sin_seq_len_t},
             {"rotary_Ht", rotary_seq_len_t},
             {"tile_height", TILE_HEIGHT},  // reader divides kv_actual_global (tokens) into tiles
             {"sp_factor", sp_factor},
             {"chunk_local_t", full_sp_slab_tiles(tensor_args.input, mesh_view, args.seq_subshard_axis)},
             {"prefix_Wt", copy_width}},
        .runtime_arg_schema = reader_schema,
        .hw_config = create_reader_datamovement_config()};

    // ------------------------------------------------------------------ indexed writer + reused llama compute
    TT_FATAL(
        rotary_seq_len_t == seq_len_t,
        "Indexed RoPE writer requires compute to produce rotary tiles for every input row");
    // Row-major output hands the writer untilized rows instead of the rotated tiles.
    const DFBBinding writer_output_binding =
        assemble
            ? DFBBinding{.dfb_spec_name = ROWS_DFB, .accessor_name = "rows", .endpoint_type = DFBEndpointType::CONSUMER}
            : DFBBinding{.dfb_spec_name = OUT_DFB, .accessor_name = "out", .endpoint_type = DFBEndpointType::CONSUMER};
    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/rotary_embedding_indexed/device/kernels/dataflow/"
            "writer_rotary_embedding_indexed.cpp",
        .compiler_options = {.defines = kernel_defines},
        .dfb_bindings = {writer_output_binding},
        // Reuse the shared "zero" scratchpad slot for the writer-only passthrough-tile staging.
        .scratchpad_bindings = {ScratchpadBinding{.scratchpad_spec_name = ZERO_SCRATCH, .accessor_name = "copy"}},
        .tensor_bindings =
            {TensorBinding{.tensor_parameter_name = OUTPUT_PARAM, .accessor_name = "output"},
             TensorBinding{.tensor_parameter_name = INPUT_PARAM, .accessor_name = "input"},
             TensorBinding{.tensor_parameter_name = CONCAT_PREFIX_PARAM, .accessor_name = "concat_prefix"}},
        .compile_time_args =
            {{"n_heads", n_heads},
             {"Wt", head_dim_t},
             {"Ht", seq_len_t},
             {"input_Wt", input_head_dim_t},
             {"input_heads_per_group", args.input_heads_per_group},
             {"rotary_offset_t", rotary_offset_t},
             {"prefix_Wt", copy_width},
             {"output_heads_per_group", args.output_heads_per_group},
             {"output_Wt", output_head_dim_t}},
        .runtime_arg_schema =
            {.runtime_arg_names = {"batch_start", "batch_end", "seq_t_start", "seq_t_end", "head_start", "head_end"}},
        .hw_config = create_writer_datamovement_config()};

    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = kComputeSource,
        .compiler_options = {.defines = kernel_defines, .opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {DFBBinding{
                 .dfb_spec_name = INPUT_DFB, .accessor_name = "input", .endpoint_type = DFBEndpointType::CONSUMER},
             DFBBinding{.dfb_spec_name = COS_DFB, .accessor_name = "cos", .endpoint_type = DFBEndpointType::CONSUMER},
             DFBBinding{.dfb_spec_name = SIN_DFB, .accessor_name = "sin", .endpoint_type = DFBEndpointType::CONSUMER},
             DFBBinding{
                 .dfb_spec_name = TRANS_MAT_DFB,
                 .accessor_name = "trans_mat",
                 .endpoint_type = DFBEndpointType::CONSUMER},
             DFBBinding{.dfb_spec_name = OUT_DFB, .accessor_name = "out", .endpoint_type = DFBEndpointType::PRODUCER},
             // Intermediate CBs: compute is the sole toucher -> each is a self-loop (PRODUCER + CONSUMER).
             DFBBinding{
                 .dfb_spec_name = ROTATED_INTERM_DFB,
                 .accessor_name = "rotated_interm",
                 .endpoint_type = DFBEndpointType::PRODUCER},
             DFBBinding{
                 .dfb_spec_name = ROTATED_INTERM_DFB,
                 .accessor_name = "rotated_interm",
                 .endpoint_type = DFBEndpointType::CONSUMER},
             DFBBinding{
                 .dfb_spec_name = COS_INTERM_DFB,
                 .accessor_name = "cos_interm",
                 .endpoint_type = DFBEndpointType::PRODUCER},
             DFBBinding{
                 .dfb_spec_name = COS_INTERM_DFB,
                 .accessor_name = "cos_interm",
                 .endpoint_type = DFBEndpointType::CONSUMER},
             DFBBinding{
                 .dfb_spec_name = SIN_INTERM_DFB,
                 .accessor_name = "sin_interm",
                 .endpoint_type = DFBEndpointType::PRODUCER},
             DFBBinding{
                 .dfb_spec_name = SIN_INTERM_DFB,
                 .accessor_name = "sin_interm",
                 .endpoint_type = DFBEndpointType::CONSUMER}},
        .compile_time_args = {{"Wt", head_dim_t}, {"rotary_Ht", rotary_seq_len_t}, {"prefix_Wt", copy_width}},
        .runtime_arg_schema =
            {.runtime_arg_names = {"batch_start", "batch_end", "seq_t_start", "seq_t_end", "n_heads"}},
        .hw_config = compute_hw_config};

    if (rm_input) {
        compute_spec.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = PREFIX_DFB, .accessor_name = "prefix", .endpoint_type = DFBEndpointType::PRODUCER});
    }
    if (assemble) {
        // Compute also consumes its rotated tiles (untilizing them with the prefix) and produces the rows.
        compute_spec.dfb_bindings.push_back(
            DFBBinding{.dfb_spec_name = OUT_DFB, .accessor_name = "out", .endpoint_type = DFBEndpointType::CONSUMER});
        compute_spec.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = PREFIX_DFB, .accessor_name = "prefix", .endpoint_type = DFBEndpointType::CONSUMER});
        compute_spec.dfb_bindings.push_back(
            DFBBinding{.dfb_spec_name = ROWS_DFB, .accessor_name = "rows", .endpoint_type = DFBEndpointType::PRODUCER});
    }

    // ------------------------------------------------------------------ per-node runtime args
    const auto cores = corerange_to_cores(available, num_cores, row_major);

    struct CoreArgs {
        uint32_t start_batch = 0;
        uint32_t end_batch = 0;
        uint32_t start_seq = 0;
        uint32_t end_seq = 0;
        uint32_t start_head = 0;
        uint32_t end_head = 0;
    };
    std::vector<CoreArgs> per_core_args(cores.size());
    for (uint32_t batch_parallel = 0; batch_parallel < batch_parallel_factor; ++batch_parallel) {
        for (uint32_t seq_parallel = 0; seq_parallel < seq_parallel_factor; ++seq_parallel) {
            for (uint32_t head_parallel = 0; head_parallel < head_parallel_factor; ++head_parallel) {
                uint32_t core_idx =
                    (batch_parallel * seq_parallel_factor + seq_parallel) * head_parallel_factor + head_parallel;
                uint32_t start_batch = batch_parallel * batch_per_core;
                uint32_t end_batch = std::min(start_batch + batch_per_core, batch);
                uint32_t start_seq = seq_parallel * seq_per_core;
                uint32_t end_seq = std::min(start_seq + seq_per_core, seq_len_t);
                uint32_t start_head = head_parallel * heads_per_core;
                uint32_t end_head = std::min(start_head + heads_per_core, n_heads);
                if (start_seq >= seq_len_t || start_batch >= batch || start_head >= n_heads) {
                    continue;
                }
                per_core_args[core_idx] = CoreArgs{start_batch, end_batch, start_seq, end_seq, start_head, end_head};
            }
        }
    }

    KernelRunArgs reader_run{.kernel = READER};
    KernelRunArgs writer_run{.kernel = WRITER};
    KernelRunArgs compute_run{.kernel = COMPUTE};
    reader_run.common_runtime_arg_values = {{"chip_rank", chip_entry(args, tensor_args, coord)}};
    if (!has_metadata) {
        reader_run.common_runtime_arg_values.emplace("kv_actual_global", args.kv_actual_global);
    }
    for (uint32_t i = 0; i < cores.size(); ++i) {
        const auto& a = per_core_args[i];
        const NodeCoord node = cores[i];
        AddRuntimeArgsForNode(
            reader_run.runtime_arg_values,
            node,
            {{"batch_start", a.start_batch},
             {"batch_end", a.end_batch},
             {"seq_t_start", a.start_seq},
             {"seq_t_end", a.end_seq},
             {"head_start", a.start_head},
             {"head_end", a.end_head}});
        AddRuntimeArgsForNode(
            writer_run.runtime_arg_values,
            node,
            {{"batch_start", a.start_batch},
             {"batch_end", a.end_batch},
             {"seq_t_start", a.start_seq},
             {"seq_t_end", a.end_seq},
             {"head_start", a.start_head},
             {"head_end", a.end_head}});
        AddRuntimeArgsForNode(
            compute_run.runtime_arg_values,
            node,
            {{"batch_start", a.start_batch},
             {"batch_end", a.end_batch},
             {"seq_t_start", a.start_seq},
             {"seq_t_end", a.end_seq},
             {"n_heads", a.end_head - a.start_head}});
    }

    // ------------------------------------------------------------------ assemble + compile
    ProgramSpec spec{
        .name = "rotary_embedding_indexed",
        .kernels = {reader_spec, writer_spec, compute_spec},
        .dataflow_buffers = dfbs,
        .scratchpads = scratchpads,
        .tensor_parameters = tensor_params,
        .work_units = {WorkUnitSpec{.name = "main", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = available}}};

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {reader_run, writer_run, compute_run};
    run_args.tensor_args = {
        {INPUT_PARAM, TensorArgument{input}},
        {COS_PARAM, TensorArgument{cos}},
        {SIN_PARAM, TensorArgument{sin}},
        {TRANS_MAT_PARAM, TensorArgument{trans_mat}},
        {OUTPUT_PARAM, TensorArgument{out}}};
    if (has_metadata) {
        run_args.tensor_args.emplace(METADATA_PARAM, TensorArgument{tensor_args.metadata->mesh_tensor()});
    }
    run_args.tensor_args.emplace(CONCAT_PREFIX_PARAM, TensorArgument{prefix});

    tt::tt_metal::Program program(*mesh_device, spec);
    program.set_program_run_args(run_args);
    return {std::move(program), SharedVariables{}};
}

RotaryEmbeddingIndexedDeviceOperation::MeshWorkloadFactory::cached_mesh_workload_t
RotaryEmbeddingIndexedDeviceOperation::MeshWorkloadFactory::create_mesh_workload(
    const operation_attributes_t& args,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& output) {
    tt::tt_metal::distributed::MeshWorkload workload;
    std::unordered_map<ttnn::MeshCoordinateRange, shared_variables_t> shared_variables;
    const auto add_program = [&](const ttnn::MeshCoordinateRange& range) {
        auto cached = create_at(args, range.start_coord(), tensor_args, output);
        workload.add_program(range, std::move(cached.program));
        shared_variables.emplace(range, std::move(cached.shared_variables));
    };
    for (const auto& range : tensor_coords.ranges()) {
        if (!tt::tt_metal::distributed::ArePerDeviceRuntimeArgsSupported(*tensor_args.input.device(), range)) {
            for (const auto& coord : range) {
                add_program(ttnn::MeshCoordinateRange(coord));
            }
            continue;
        }
        add_program(range);
        // Cache hits update tensors and kv_actual_global only. The packed rank stays fixed.
        for (const auto& coord : range) {
            if (coord != range.start_coord()) {
                workload.update_program_run_args_for_device(
                    range, coord, rank_args(chip_entry(args, tensor_args, coord)));
            }
        }
    }
    return cached_mesh_workload_t{std::move(workload), std::move(shared_variables)};
}

void RotaryEmbeddingIndexedDeviceOperation::MeshWorkloadFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached_workload,
    const operation_attributes_t& args,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& output) {
    // kv_actual_global is not hashed and can change per chunk; per-core RTAs and the rank are stable
    // (same shapes / same coordinates), so a cache hit only refreshes tensor addresses and, on the scalar
    // path, the kv_actual_global common arg. The metadata path advances the value on-device (the reader
    // re-reads element [0]), so only its tensor address needs refreshing. has_metadata is hashed, so it
    // matches the cached program on every hit -- read it straight from tensor_args. The run args are
    // coordinate-independent, so build them once and apply to every stamped program.
    //
    // These usually repeat call to call, so skip the update when they match the last applied ones (kept on the
    // first program; every program gets the same args). Specs and optional-tensor presence are hashed, so equal
    // (lockstep-allocated) addresses mean equal bindings. Command-list recording always updates: it reads each
    // binding's buffer identity, which a skip leaves stale.
    const auto address_of = [](const Tensor& tensor) -> uint64_t { return tensor.buffer()->address(); };
    std::vector<uint64_t> key = {
        address_of(tensor_args.input),
        address_of(tensor_args.cos),
        address_of(tensor_args.sin),
        address_of(tensor_args.trans_mat),
        address_of(output),
        tensor_args.metadata.has_value() ? address_of(*tensor_args.metadata) : args.kv_actual_global,
        tensor_args.concat_prefix.has_value() ? address_of(*tensor_args.concat_prefix) : 0};
    TT_FATAL(!cached_workload.shared_variables.empty(), "rotary_embedding_indexed: cached workload has no programs");
    auto& record = cached_workload.shared_variables.begin()->second.applied_run_args;
    if (record == key && !ttnn::device_operation::detail::is_recording_command_list()) {
        return;
    }
    // Cleared first so a throw part-way cannot leave a record matching half-patched programs.
    record.clear();

    ProgramRunArgs run_args;
    run_args.tensor_args = {
        {INPUT_PARAM, TensorArgument{tensor_args.input.mesh_tensor()}},
        {COS_PARAM, TensorArgument{tensor_args.cos.mesh_tensor()}},
        {SIN_PARAM, TensorArgument{tensor_args.sin.mesh_tensor()}},
        {TRANS_MAT_PARAM, TensorArgument{tensor_args.trans_mat.mesh_tensor()}},
        {OUTPUT_PARAM, TensorArgument{output.mesh_tensor()}}};
    if (tensor_args.metadata.has_value()) {
        run_args.tensor_args.emplace(METADATA_PARAM, TensorArgument{tensor_args.metadata->mesh_tensor()});
    } else {
        KernelRunArgs reader_run{.kernel = READER};
        reader_run.common_runtime_arg_values = {{"kv_actual_global", args.kv_actual_global}};
        run_args.kernel_run_args = {reader_run};
    }
    run_args.tensor_args.emplace(
        CONCAT_PREFIX_PARAM,
        TensorArgument{
            tensor_args.concat_prefix.has_value() ? tensor_args.concat_prefix->mesh_tensor()
                                                  : tensor_args.input.mesh_tensor()});

    // All programs share tensor specs and runtime schemas: validate once, then patch each without re-checking.
    tt::tt_metal::ValidationMode validation = tt::tt_metal::ValidationMode::FULL;
    for (auto& [coordinate_range, program] : cached_workload.workload.get_programs()) {
        program.update_program_run_args(run_args, validation);
        validation = tt::tt_metal::ValidationMode::SKIP;
    }
    record = std::move(key);
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::rotary_embedding_indexed

namespace ttnn::prim {

ttnn::Tensor rotary_embedding_indexed(
    const ttnn::Tensor& input,
    const ttnn::Tensor& cos,
    const ttnn::Tensor& sin,
    const ttnn::Tensor& trans_mat,
    const std::optional<ttnn::Tensor>& metadata,
    uint32_t kv_actual_global,
    uint32_t cluster_axis,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<const ttnn::DeviceComputeKernelConfig>& compute_kernel_config,
    const std::optional<uint32_t>& seq_subshard_axis,
    const std::optional<uint32_t>& rotary_dim,
    uint32_t rotary_offset,
    const std::optional<ttnn::Tensor>& concat_prefix,
    bool row_major_output,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids,
    uint32_t input_heads_per_group,
    uint32_t output_heads_per_group,
    bool pack_bfp8,
    bool round_bfp4) {
    using OperationType = ttnn::operations::experimental::deepseek_prefill::rotary_embedding_indexed::
        RotaryEmbeddingIndexedDeviceOperation;

    auto arch = input.storage_type() == StorageType::DEVICE ? input.device()->arch() : ttnn::GetDefaultDevice()->arch();
    auto kernel_config_val = init_device_compute_kernel_config(
        arch, compute_kernel_config, tt::tt_metal::MathFidelity::HiFi4, true, false, false);

    MemoryConfig out_mem_config = tt::tt_metal::operation::DEFAULT_OUTPUT_MEMORY_CONFIG;
    if (input.storage_type() == StorageType::DEVICE) {
        out_mem_config = input.memory_config();
    }
    if (memory_config.has_value()) {
        out_mem_config = memory_config.value();
    }

    TT_FATAL(input_heads_per_group && output_heads_per_group, "heads per group must be positive");
    auto attrs = OperationType::operation_attributes_t{
        .cluster_axis = cluster_axis,
        .seq_subshard_axis = seq_subshard_axis,
        .kv_actual_global = kv_actual_global,
        .rotary_dim = rotary_dim.value_or(input.padded_shape()[-1] / input_heads_per_group),
        .rotary_dim_explicit = rotary_dim.has_value(),
        .rotary_offset = rotary_offset,
        .input_heads_per_group = input_heads_per_group,
        .output_heads_per_group = output_heads_per_group,
        .pack_bfp8 = pack_bfp8,
        .round_bfp4 = round_bfp4,
        .output_mem_config = out_mem_config,
        .compute_kernel_config = kernel_config_val,
        .row_major_output = row_major_output,
        .sub_core_grids = sub_core_grids,
    };
    auto tensor_args = OperationType::tensor_args_t{
        .input = input,
        .cos = cos,
        .sin = sin,
        .trans_mat = trans_mat,
        .metadata = metadata,
        .concat_prefix = concat_prefix};
    return ttnn::device_operation::launch<OperationType>(attrs, tensor_args);
}

}  // namespace ttnn::prim
