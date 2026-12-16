// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <bit>
#include <cstdint>
#include <string>
#include <vector>

#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "fused_msda_device_operation.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/experimental/fused_msda/device/kernels/msda_tiled_geometry.hpp"
#include "ttnn/operations/experimental/fused_msda/device/kernels/msda_work_list.hpp"
#include "ttnn/operations/experimental/fused_msda/device/kernels/msda_value_layout.hpp"

namespace ttnn::operations::experimental::fused_msda {

using namespace tt::tt_metal;

namespace {

constexpr std::string_view kKernelDir = "ttnn/cpp/ttnn/operations/experimental/fused_msda/device/kernels/";

uint32_t aligned_page_size(
    const tt::tt_metal::distributed::MeshDevice& device, uint32_t raw_bytes, BufferType buffer_type) {
    // Takes the buffer type rather than a tensor: the L1 fit check plans value's CBs for L1 before value moves there.
    return tt::align(raw_bytes, tt::tt_metal::experimental::get_device_properties(device).alignment(buffer_type));
}

uint32_t aligned_page_size(const Tensor& tensor, uint32_t raw_bytes) {
    return tt::align(raw_bytes, tensor.mesh_buffer().alignment());
}

// The normalized -> pixel mapping for one axis of one level, folded into the
// three constants the SFPU geometry applies:
//
//     px = primary * primary_scale + secondary * secondary_scale + bias
//
// `primary` is the sampling location (V1) or the reference point (V2);
// `secondary` is the raw sampling offset and only exists for V2. Folding
// align_corners and locations_in_grid_space in here keeps the compute kernel
// branch-free on them and keeps the int -> float conversion of the extent off
// the device entirely.
//
// The four (locations_in_grid_space, align_corners) cases are README.md §3;
// V2's two rows follow from substituting loc = ref + off * scale_l into the
// [0, 1] rows, which is why `secondary_scale` is 1 except on a singleton
// align_corners axis.
//
// `extent` is the axis' W or H, which bounds the floored corner on the SFPU
// (kernels/msda_corner_word.hpp).
//
// Must stay in step with `AxisConstants` in msda_geometry.hpp, which consumes
// them, and with kAxisConstantsPerLevel below, which is how many uint32 one
// level ships as.
struct AxisConstants {
    uint32_t primary_scale;    // fp32 bit pattern
    uint32_t secondary_scale;  // fp32 bit pattern
    uint32_t bias;             // fp32 bit pattern
    uint32_t extent;           // fp32 bit pattern
};

constexpr uint32_t kAxisConstantsPerLevel = 8;  // (primary, secondary, bias, extent) x (x, y)
static_assert(kAxisConstantsPerLevel == fused_msda_tiled_geometry::CONSTANTS_PER_LEVEL);

// Appends each level's constants in kAxisConstantsPerLevel order, the layout
// both the compute kernel and the tiled-geometry reader read.
template <typename Args>
void append_axis_constants(Args& args, const std::vector<AxisConstants>& kx, const std::vector<AxisConstants>& ky) {
    for (size_t l = 0; l < kx.size(); ++l) {
        for (const auto& k : {kx[l], ky[l]}) {
            args.push_back(k.primary_scale);
            args.push_back(k.secondary_scale);
            args.push_back(k.bias);
            args.push_back(k.extent);
        }
    }
}

AxisConstants axis_constants(uint32_t extent, bool align_corners, bool grid_space, bool from_offsets) {
    // The from-offsets branch has no grid-space row. Silently applying the
    // [0, 1] mapping to a grid-space caller would sample the wrong pixel.
    TT_FATAL(
        !(from_offsets && grid_space),
        "fused_msda: grid-space sampling offsets are not supported; there is no from-offsets row for "
        "locations_in_grid_space=true in the coordinate table");

    const float e = static_cast<float>(extent);
    float primary_scale = 0.0f;
    float secondary_scale = 0.0f;
    float bias = 0.0f;
    if (from_offsets) {
        // loc = ref + off * scale_l, then the [0, 1] mapping. scale_l is the
        // mapping's pixel spacing, so one offset unit is one pixel; a singleton
        // axis under align_corners collapses onto pixel 0 and scale_l is 0.
        if (align_corners) {
            primary_scale = e - 1.0f;
            secondary_scale = extent > 1u ? 1.0f : 0.0f;
        } else {
            primary_scale = e;
            secondary_scale = 1.0f;
            bias = -0.5f;
        }
    } else if (grid_space) {
        if (align_corners) {
            primary_scale = 0.5f * (e - 1.0f);
            bias = 0.5f * (e - 1.0f);
        } else {
            primary_scale = 0.5f * e;
            bias = 0.5f * e - 0.5f;
        }
    } else {
        if (align_corners) {
            primary_scale = e - 1.0f;
        } else {
            primary_scale = e;
            bias = -0.5f;
        }
    }
    return {
        std::bit_cast<uint32_t>(primary_scale),
        std::bit_cast<uint32_t>(secondary_scale),
        std::bit_cast<uint32_t>(bias),
        std::bit_cast<uint32_t>(e)};
}

// CB depths for the geometry pipeline. Both the reader and the compute kernel
// run at most one sampling point ahead of the work they are feeding (where the
// reader's push sits depends on the split gather; see the pipelining note in
// fused_msda_reader_common.hpp), so the pipes between them hold up to two
// points' worth; each depth below is that pipe's floor plus any slack, as noted.
//
// kScalarCbPages is a hard deadlock floor: the geometry of point j+1 reserves
// its four scalar pages at once while point j's four are still outstanding,
// and UNPACK cannot free one until the reduction of point j runs, so 7 hangs
// the kernel.
// kInputCbGroups is only a throughput floor — the reader's pushes are never
// gated behind work the compute kernel has not already issued, so halving it
// costs overlap but cannot hang. kCornerCbPages carries one page of slack over
// its maximum outstanding (2).
// Deepening the lookahead means scaling all of them.
constexpr uint32_t kGeomCbPages = 4;    // reader -> compute operand tiles
constexpr uint32_t kCornerCbPages = 3;  // compute -> reader corner words
constexpr uint32_t kScalarCbPages = 8;  // two points of four corners each
// The geometry reserves a point's four scalar pages in one reservation, which
// must not wrap the CB.
static_assert(kScalarCbPages >= 8 && kScalarCbPages % 4 == 0);
constexpr uint32_t kInputCbGroups = 8;  // ditto, in corner groups of n_d_tiles
// The tiled geometry's depths are in msda_tiled_geometry.hpp, which the
// kernels read too.

bool bf16_exact(uint32_t fp32_bits) { return (fp32_bits & 0xFFFFu) == 0; }

constexpr uint32_t kTileMaxRows = 32;
static_assert(kTileMaxRows == fused_msda_work::TILE_ROWS);
constexpr uint32_t kTileWidth = 32;

constexpr std::string_view reader_kernel = "reader";
constexpr std::string_view compute_kernel = "compute";
constexpr std::string_view writer_kernel = "writer";

constexpr std::string_view value_tensor = "value";
constexpr std::string_view attn_tensor = "attn";
// sampling_locations (V1) or sampling_offsets (V2).
constexpr std::string_view loc_tensor = "loc";
constexpr std::string_view ref_tensor = "ref";
constexpr std::string_view counts_tensor = "counts";
constexpr std::string_view output_tensor = "output";

// Bound in every program so the kernels can always name them; only the split
// gather uses them.
constexpr std::string_view gather_ready_sem = "gather_ready";
constexpr std::string_view gather_done_sem = "gather_done";

// Reader-private L1 arenas (scratchpads).
constexpr std::string_view value_scratch = "value_scratch";
constexpr std::string_view attn_scratch = "attn_scratch";
constexpr std::string_view loc_scratch = "loc_scratch";
constexpr std::string_view ref_scratch = "ref_scratch";
constexpr std::string_view input_tile_cb = "input_tile";
constexpr std::string_view scalar_tile_cb = "scalar";
// The geometry pipeline (README.md §6). geom/attn go reader -> compute, the
// corner words come back compute -> reader.
constexpr std::string_view geom_x_cb = "geom_x";
constexpr std::string_view geom_y_cb = "geom_y";
constexpr std::string_view attn_tile_cb = "attn_tile";
constexpr std::string_view corner_cb = "corner";
constexpr std::string_view output_tile_cb = "output_tile";
constexpr std::string_view tiled_input_cb = "tiled_input";
// Reader and writer scratchpad.
constexpr std::string_view gather_mailbox = "gather_mailbox";
// Tiled geometry only, in place of geom_x/geom_y/attn_tile and the offset/attn
// arenas (kernels/msda_tiled_geometry.hpp).
constexpr std::string_view geom_rm_cb = "geom_rm";
constexpr std::string_view geom_operand_cb = "geom_operand";
constexpr std::string_view ref_tile_cb = "ref_tile";
constexpr std::string_view const_cb = "consts";
constexpr std::string_view weight_cb = "weights";
// float32 reference points only: the reference tile split into bf16 parts.
constexpr std::string_view ref_parts_cb = "ref_parts";
// Device valid query counts only: the reader's and the writer's copies of the
// counts (scratchpads), and the reader's tile count handed to compute.
constexpr std::string_view reader_counts = "reader_counts";
constexpr std::string_view writer_counts = "writer_counts";
constexpr std::string_view tile_count_cb = "tile_count";

// Row-major staging: when D is a whole number of tile widths, the reader
// lands the four corners of a point side by side as a row-major block and
// compute tilizes it on the unpacker, so the reader copies nothing. Other
// D fall back to the reader scattering sticks into tile faces.
bool uses_rm_staging(const MSDAShapes& s) { return s.head_dim % kTileWidth == 0; }

// Split gather (msda_gather_rows.hpp): the writer RISC takes part of every
// row-major block. Blackhole only, as Wormhole has not been measured; the
// scatter path (D % 32 != 0) is always reader-only. Decided only here, by the
// plan; create_program_artifacts reads the decision back from the plan.
bool uses_split_gather(const MSDAShapes& s, tt::ARCH arch) { return uses_rm_staging(s) && arch == tt::ARCH::BLACKHOLE; }

struct LevelConstants {
    std::vector<AxisConstants> kx;
    std::vector<AxisConstants> ky;
};

LevelConstants level_constants(const FusedMSDAOperation::operation_attributes_t& attrs, const MSDAShapes& s) {
    LevelConstants c;
    for (uint32_t l = 0; l < s.num_levels; ++l) {
        c.kx.push_back(axis_constants(
            attrs.spatial_shapes_hw[2 * l + 1],
            attrs.align_corners,
            attrs.locations_in_grid_space,
            attrs.from_offsets));
        c.ky.push_back(axis_constants(
            attrs.spatial_shapes_hw[2 * l], attrs.align_corners, attrs.locations_in_grid_space, attrs.from_offsets));
    }
    return c;
}

// Tiled geometry (kernels/msda_tiled_geometry.hpp): compute solves a whole
// block from tiles, so the reader hands the operands over once per block. The
// layout puts point J in lane J % 16 of group J / 16, and a block's attention
// weights in one tile row, which bounds L * P at 32; the compute kernel solves
// the next block during a block, which bounds it below at MIN_POINTS. The FPU
// applies the per-level constants as bf16 matrix entries, so each must be exact
// in bf16. Blackhole only: like the split gather, it has been validated and
// measured nowhere else, and offset columns no point uses rely on Blackhole's
// FPU multiplying inf and NaN by zero to zero.
bool uses_tiled_geometry(
    const FusedMSDAOperation::operation_attributes_t& attrs,
    const FusedMSDAOperation::tensor_args_t& args,
    const MSDAShapes& s,
    uint32_t loc_stick_aligned,
    uint32_t attn_stick_aligned) {
    namespace tg = fused_msda_tiled_geometry;
    if (!attrs.from_offsets || args.value.device()->arch() != tt::ARCH::BLACKHOLE) {
        return false;
    }
    const auto c = level_constants(attrs, s);
    bool constants_exact = true;
    for (uint32_t l = 0; l < s.num_levels; ++l) {
        for (const auto& k : {c.kx[l], c.ky[l]}) {
            constants_exact = constants_exact && bf16_exact(k.primary_scale) && bf16_exact(k.secondary_scale) &&
                              bf16_exact(k.bias) && bf16_exact(k.extent);
        }
    }
    const uint32_t points = s.num_levels * s.num_points;
    return s.locations_packed && s.weights_packed && points >= tg::MIN_POINTS && points <= tg::MAX_POINTS &&
           s.num_refs <= tg::MAX_REFS && loc_stick_aligned <= tg::rm_attn_offset(points) &&
           attn_stick_aligned <= tg::TILE_ROW_NBYTES && constants_exact;
}

bool planned(const MSDACircularBufferPlan& plan, std::string_view name) {
    return std::any_of(plan.begin(), plan.end(), [name](const auto& spec) { return spec.name == name; });
}

uint32_t page_size_for_cb(const MSDACircularBufferPlan& plan, std::string_view name) {
    const auto* const it =
        std::find_if(plan.begin(), plan.end(), [name](const auto& spec) { return spec.name == name; });
    TT_FATAL(it != plan.end(), "fused_msda: internal error, missing circular buffer {}", name);
    return it->page_size;
}

// Work split. A tile is up to 32 consecutive queries of one (batch, head); its
// whole 4 * L * P reduction stays on its core, so there is no cross-core
// reduction. The cores are sized for every query, so they do not depend on
// num_valid_queries, which is excluded from the program hash. Each core gets
// its index in `cores`; the kernels derive its tiles from the valid query
// counts with kernels/msda_work_list.hpp, so a cache hit changes no per-core
// arg.
struct MSDAWorkSplit {
    CoreRangeSet all_cores;
    std::vector<CoreCoord> cores;
};

MSDAWorkSplit msda_work_split(const MSDAShapes& s, const CoreCoord& grid) {
    const uint32_t q_blocks = (s.num_queries + kTileMaxRows - 1) / kTileMaxRows;
    const uint32_t total_tiles = s.batch * s.num_heads * q_blocks;
    auto [num_cores, all_cores, core_group_1, core_group_2, tiles_group_1, tiles_group_2] =
        tt::tt_metal::split_work_to_cores(grid, total_tiles);
    (void)core_group_1;
    (void)core_group_2;
    (void)tiles_group_1;
    (void)tiles_group_2;
    return MSDAWorkSplit{.all_cores = all_cores, .cores = corerange_to_cores(all_cores, num_cores, /*row_wise=*/true)};
}

// The valid_counts common arg: num_valid_queries, or every query.
std::vector<uint32_t> valid_counts(const FusedMSDAOperation::operation_attributes_t& attrs, const MSDAShapes& s) {
    if (attrs.num_valid_queries.empty()) {
        return std::vector<uint32_t>(s.batch, s.num_queries);
    }
    return std::vector<uint32_t>(attrs.num_valid_queries.begin(), attrs.num_valid_queries.end());
}

// The kernels take the counts as the valid_counts common arg, so that changing them (or dropping them) is a cache
// hit; past max_host_valid_counts batches every query is valid and the kernels need no counts.
bool host_valid_counts(const FusedMSDAOperation::operation_attributes_t& attrs, const MSDAShapes& s) {
    return !attrs.device_valid_counts && s.batch <= FusedMSDAOperation::max_host_valid_counts;
}

// The tensor bindings, rebound on every hit.
void append_tensor_args(
    ProgramRunArgs& run_args,
    const FusedMSDAOperation::operation_attributes_t& attrs,
    const FusedMSDAOperation::tensor_args_t& tensor_args,
    const Tensor& output) {
    const Tensor& loc = attrs.from_offsets ? *tensor_args.sampling_offsets : *tensor_args.sampling_locations;
    run_args.tensor_args.emplace(TensorParamName{std::string(value_tensor)}, tensor_args.value.mesh_tensor());
    run_args.tensor_args.emplace(
        TensorParamName{std::string(attn_tensor)}, tensor_args.attention_weights.mesh_tensor());
    run_args.tensor_args.emplace(TensorParamName{std::string(loc_tensor)}, loc.mesh_tensor());
    if (attrs.from_offsets) {
        run_args.tensor_args.emplace(
            TensorParamName{std::string(ref_tensor)}, tensor_args.reference_points->mesh_tensor());
    }
    if (attrs.device_valid_counts) {
        run_args.tensor_args.emplace(
            TensorParamName{std::string(counts_tensor)}, tensor_args.num_valid_queries_tensor->mesh_tensor());
    }
    run_args.tensor_args.emplace(TensorParamName{std::string(output_tensor)}, output.mesh_tensor());
}

// One split-gather point's arguments, reader -> writer. Both kernels get the
// allocated size as a compile-time arg and static_assert that PointArgs fits
// it.
constexpr uint32_t kGatherMailboxNbytes = 64;

}  // namespace

// Every CB the program allocates. can_use_fused_msda_from_offsets_l1_value sums
// this same plan, so a CB added anywhere else is invisible to that L1 check.
MSDACircularBufferPlan derive_circular_buffer_plan(
    const FusedMSDAOperation::operation_attributes_t& attrs,
    const FusedMSDAOperation::tensor_args_t& args,
    const MSDAShapes& s,
    BufferType value_buffer_type,
    DataType output_dtype) {
    const auto& value = args.value;
    const auto& attn = args.attention_weights;
    const Tensor& loc = attrs.from_offsets ? *args.sampling_offsets : *args.sampling_locations;

    const uint32_t n_d_tiles = (s.head_dim + kTileWidth - 1) / kTileWidth;
    const uint32_t attn_sticks_per_row = s.weights_packed ? 1u : s.num_levels;
    const uint32_t loc_sticks_per_row = s.locations_packed ? 1u : (s.num_levels * s.num_points);

    const uint32_t value_stick_raw = s.head_dim * value.element_size();
    const uint32_t attn_stick_raw =
        (s.weights_packed ? s.num_levels * s.num_points : s.num_points) * attn.element_size();
    const uint32_t loc_stick_raw = (s.locations_packed ? s.num_levels * s.num_points * 2u : 2u) * loc.element_size();

    const auto& device = *value.device();
    const uint32_t value_stick_aligned = aligned_page_size(device, value_stick_raw, value_buffer_type);
    const uint32_t attn_stick_aligned = aligned_page_size(attn, attn_stick_raw);
    const uint32_t loc_stick_aligned = aligned_page_size(loc, loc_stick_raw);

    uint32_t ref_stick_aligned = 0;
    if (attrs.from_offsets) {
        const auto& ref = *args.reference_points;
        ref_stick_aligned = aligned_page_size(ref, 2u * ref.element_size());
    }

    const auto data_format = datatype_to_dataformat_converter(DataType::BFLOAT16);
    const auto output_format = datatype_to_dataformat_converter(output_dtype);
    const uint32_t tile_nbytes = tt::tile_size(data_format);

    const bool rm_staging = uses_rm_staging(s);
    // Row-major staging packs the four corner slots of a row back to back, so a
    // slot must be exactly D*2 bytes; alignment padding would shift the tile
    // columns compute tilizes.
    TT_FATAL(
        !rm_staging || value_stick_aligned == value_stick_raw,
        "fused_msda: row-major staging needs an unpadded value stick ({} B aligned vs {} B raw)",
        value_stick_aligned,
        value_stick_raw);

    MSDACircularBufferPlan plan;
    auto push = [&](std::string_view name, uint32_t pages, uint32_t page_size, tt::DataFormat data_format) {
        plan.push_back(MSDACircularBufferSpec{
            .name = name,
            .total_size = pages * page_size,
            .page_size = page_size,
            .data_format = data_format,
        });
    };
    // A kernel-private L1 arena (scratchpad); page_size is its stick.
    auto push_scratch = [&](std::string_view name, uint32_t pages, uint32_t page_size) {
        plan.push_back(MSDACircularBufferSpec{
            .name = name,
            .scratch = true,
            .total_size = pages * page_size,
            .page_size = page_size,
        });
    };

    const bool tiled_geometry = uses_tiled_geometry(attrs, args, s, loc_stick_aligned, attn_stick_aligned);

    // Reader-only staging arenas, flat L1 space.
    // The tiled geometry stages offsets and attn into its own row-major page.
    push_scratch(value_scratch, kTileMaxRows, value_stick_aligned);
    if (!tiled_geometry) {
        push_scratch(attn_scratch, kTileMaxRows * attn_sticks_per_row, attn_stick_aligned);
        push_scratch(loc_scratch, kTileMaxRows * loc_sticks_per_row, loc_stick_aligned);
    }
    if (attrs.from_offsets) {
        push_scratch(ref_scratch, kTileMaxRows * s.num_refs, ref_stick_aligned);
    }
    // The sample stream, sized so that reader and compute can each run one
    // sampling point ahead of the other (see kGeomCbPages and friends).
    push(input_tile_cb, kInputCbGroups * n_d_tiles, tile_nbytes, data_format);
    if (rm_staging) {
        push(tiled_input_cb, kInputCbGroups * n_d_tiles, tile_nbytes, data_format);
    }
    push(scalar_tile_cb, kScalarCbPages, tile_nbytes, data_format);
    // The geometry pipeline. On V2 the sampling offset rides in column 16 of
    // the geom tiles.
    //
    // float32 reference points use float32 geom_x/geom_y tiles, or a float32
    // reference tile. Packing them to bf16 first would round the point.
    const bool ref_fp32 = attrs.from_offsets && args.reference_points->dtype() == DataType::FLOAT32;
    const auto primary_format = ref_fp32 ? datatype_to_dataformat_converter(DataType::FLOAT32) : data_format;
    const uint32_t primary_tile_nbytes = tt::tile_size(primary_format);
    // The corner word needs 24 exact bits (kernels/msda_corner_word.hpp).
    const auto corner_format = datatype_to_dataformat_converter(DataType::FLOAT32);
    const uint32_t corner_tile_nbytes = tt::tile_size(corner_format);
    if (tiled_geometry) {
        namespace tg = fused_msda_tiled_geometry;
        const uint32_t points = s.num_levels * s.num_points;
        push(geom_rm_cb, tg::rm_cb_pages(points), tile_nbytes, data_format);
        push(geom_operand_cb, tg::rm_tiles(points), tile_nbytes, data_format);
        push(ref_tile_cb, tg::REF_TILE_CB_PAGES, primary_tile_nbytes, primary_format);
        if (ref_fp32) {
            push(ref_parts_cb, tg::FP32_REF_PARTS, tile_nbytes, data_format);
        }
        push(const_cb, tg::const_tiles(points), tile_nbytes, data_format);
        push(weight_cb, tg::weight_cb_pages(points), tile_nbytes, data_format);
        push(corner_cb, tg::corner_cb_pages(points), corner_tile_nbytes, corner_format);
    } else {
        push(geom_x_cb, kGeomCbPages, primary_tile_nbytes, primary_format);
        push(geom_y_cb, kGeomCbPages, primary_tile_nbytes, primary_format);
        push(attn_tile_cb, kGeomCbPages, tile_nbytes, data_format);
        push(corner_cb, kCornerCbPages, corner_tile_nbytes, corner_format);
    }
    // Compute -> writer, double-buffered.
    push(output_tile_cb, 2 * n_d_tiles, tile_nbytes, output_format);
    if (uses_split_gather(s, value.device()->arch())) {
        // Reader -> writer, one point's gather arguments at a time.
        push_scratch(gather_mailbox, 1, kGatherMailboxNbytes);
    }
    if (attrs.device_valid_counts) {
        const uint32_t l1_alignment =
            tt::tt_metal::experimental::get_device_properties(device).node_local_mem_alignment();
        const uint32_t counts_page = tt::align(s.batch * static_cast<uint32_t>(sizeof(uint32_t)), l1_alignment);
        push_scratch(reader_counts, 1, counts_page);
        push_scratch(writer_counts, 1, counts_page);
        // UInt32: compute reads the count with read_tile_value, whose indexing
        // follows the DFB format; a float format would misread the raw word.
        push(tile_count_cb, 1, l1_alignment, tt::DataFormat::UInt32);
    }
    return plan;
}

uint64_t circular_buffer_bytes_per_core(const MSDACircularBufferPlan& plan) {
    uint64_t total = 0;
    for (const auto& spec : plan) {
        total += spec.total_size;
    }
    return total;
}

ttnn::device_operation::ProgramArtifacts FusedMSDAOperation::ProgramFactory::create_program_artifacts(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args, Tensor& output) {
    const auto s = derive_shapes(attrs, tensor_args);

    const auto& value = tensor_args.value;
    const auto& attn = tensor_args.attention_weights;
    const Tensor& loc = attrs.from_offsets ? *tensor_args.sampling_offsets : *tensor_args.sampling_locations;

    auto* device = value.device();
    const auto compute_grid = device->compute_with_storage_grid_size();

    const uint32_t n_d_tiles = (s.head_dim + kTileWidth - 1) / kTileWidth;

    const auto split = msda_work_split(s, compute_grid);
    const auto& all_cores = split.all_cores;

    // ---- page / stick sizes ----
    const auto cb_plan =
        derive_circular_buffer_plan(attrs, tensor_args, s, value.buffer()->buffer_type(), output.dtype());
    const uint32_t value_stick_raw = s.head_dim * value.element_size();
    const uint32_t value_stick_aligned = page_size_for_cb(cb_plan, value_scratch);
    // Not read back from the plan: the tiled geometry allocates no attn / offset
    // arena, but its reader still reads sticks of these sizes.
    const uint32_t attn_stick_aligned =
        aligned_page_size(attn, (s.weights_packed ? s.num_levels * s.num_points : s.num_points) * attn.element_size());
    const uint32_t loc_stick_aligned =
        aligned_page_size(loc, (s.locations_packed ? s.num_levels * s.num_points * 2u : 2u) * loc.element_size());
    const uint32_t ref_stick_aligned = attrs.from_offsets ? page_size_for_cb(cb_plan, ref_scratch) : 0;

    // Packed value stores the heads back to back in one (b, s) page, so head h
    // is read at byte offset h * D * elem_size, which must be a multiple of
    // value's buffer alignment. Checked here, on the buffer the program reads,
    // not in derive_shapes: can_use_fused_msda_from_offsets_l1_value runs
    // derive_shapes on a DRAM value it has yet to stage in L1. The writer's
    // per-head output offsets need only the NoC write alignment, which
    // writer_msda.cpp static_asserts.
    if (s.num_heads > 1 && s.value_layout == ValueLayout::Packed) {
        TT_FATAL(
            value_stick_aligned == value_stick_raw,
            "fused_msda: packed value (B, S, H*D) reads head h at byte offset h * {} B, which must be a multiple "
            "of value's {} B buffer alignment; pass value as (B, S, H, D) or place it in L1",
            value_stick_raw,
            value.mesh_buffer().alignment());
    }
    if (s.value_layout == ValueLayout::HeadMajor) {
        // Keys sit back to back inside a page, so a key's read starts at a
        // multiple of the raw stick: that has to be a legal NoC source address.
        TT_FATAL(
            value_stick_aligned == value_stick_raw,
            "fused_msda: head-major value stores keys back to back, so each key's D*2 = {} B must be a multiple of "
            "value's {} B buffer alignment; place value in L1, or pass it as (B, S, H, D)",
            value_stick_raw,
            value.mesh_buffer().alignment());
    }

    ProgramSpec spec;
    spec.name = "fused_msda";

    // ---- DFBs and scratchpads (see README.md §6) ----
    for (const auto& entry : cb_plan) {
        if (entry.scratch) {
            spec.scratchpads.push_back(ScratchpadSpec{
                .unique_id = ScratchpadSpecName{std::string(entry.name)},
                .size_per_node = entry.total_size,
                // The reader posts each split-gather point to the writer through it.
                .advanced_options = {.allow_instance_multi_binding = entry.name == gather_mailbox},
            });
        } else {
            spec.dataflow_buffers.push_back(DataflowBufferSpec{
                .unique_id = DFBSpecName{std::string(entry.name)},
                .entry_size = entry.page_size,
                .num_entries = entry.total_size / entry.page_size,
                .data_format_metadata = entry.data_format,
            });
        }
    }
    const bool rm_staging = uses_rm_staging(s);
    const bool ref_fp32 = attrs.from_offsets && tensor_args.reference_points->dtype() == DataType::FLOAT32;
    // The mailbox, the semaphores and both kernels' SPLIT_GATHER must agree,
    // so all of them follow the plan.
    const bool split_gather = planned(cb_plan, gather_mailbox);
    const uint32_t gather_mailbox_nbytes = split_gather ? page_size_for_cb(cb_plan, gather_mailbox) : 0u;
    // The tiled geometry's DFBs, decided by the plan like the split gather.
    const bool tiled_geometry = planned(cb_plan, geom_rm_cb);
    const bool tiled_ref_fp32 = planned(cb_plan, ref_parts_cb);
    spec.semaphores.push_back(
        SemaphoreSpec{.unique_id = SemaphoreSpecName{std::string(gather_ready_sem)}, .target_nodes = all_cores});
    spec.semaphores.push_back(
        SemaphoreSpec{.unique_id = SemaphoreSpecName{std::string(gather_done_sem)}, .target_nodes = all_cores});

    // ---- tensors ----
    spec.tensor_parameters.push_back(
        TensorParameter{.unique_id = TensorParamName{std::string(value_tensor)}, .spec = value.tensor_spec()});
    spec.tensor_parameters.push_back(
        TensorParameter{.unique_id = TensorParamName{std::string(attn_tensor)}, .spec = attn.tensor_spec()});
    spec.tensor_parameters.push_back(
        TensorParameter{.unique_id = TensorParamName{std::string(loc_tensor)}, .spec = loc.tensor_spec()});
    if (attrs.from_offsets) {
        spec.tensor_parameters.push_back(TensorParameter{
            .unique_id = TensorParamName{std::string(ref_tensor)},
            .spec = tensor_args.reference_points->tensor_spec()});
    }
    if (attrs.device_valid_counts) {
        spec.tensor_parameters.push_back(TensorParameter{
            .unique_id = TensorParamName{std::string(counts_tensor)},
            .spec = tensor_args.num_valid_queries_tensor->tensor_spec()});
    }
    spec.tensor_parameters.push_back(
        TensorParameter{.unique_id = TensorParamName{std::string(output_tensor)}, .spec = output.tensor_spec()});

    // Accessor names are the spec names.
    auto dfb = [](std::string_view name, DFBEndpointType endpoint_type) {
        return DFBBinding{
            .dfb_spec_name = DFBSpecName{std::string(name)},
            .accessor_name = std::string(name),
            .endpoint_type = endpoint_type,
        };
    };
    auto scratch = [](std::string_view name, std::string_view accessor_name) {
        return ScratchpadBinding{
            .scratchpad_spec_name = ScratchpadSpecName{std::string(name)},
            .accessor_name = std::string(accessor_name),
        };
    };
    auto tensor = [](std::string_view name, std::string_view accessor_name) {
        return TensorBinding{
            .tensor_parameter_name = TensorParamName{std::string(name)},
            .accessor_name = std::string(accessor_name),
        };
    };
    const Group<SemaphoreBinding> gather_semaphores = {
        SemaphoreBinding{
            .semaphore_spec_name = SemaphoreSpecName{std::string(gather_ready_sem)}, .accessor_name = "gather_ready"},
        SemaphoreBinding{
            .semaphore_spec_name = SemaphoreSpecName{std::string(gather_done_sem)}, .accessor_name = "gather_done"},
    };

    const auto value_layout = static_cast<uint32_t>(s.value_layout);
    const auto level_k = level_constants(attrs, s);
    std::vector<uint32_t> axis_constants;
    append_axis_constants(axis_constants, level_k.kx, level_k.ky);

    // With device valid counts the kernels read every count with one B * 4-byte
    // read of page 0, the single page validation guarantees.
    KernelSpec::CompilerOptions::Defines counts_defines = {{"MSDA_BATCH", std::to_string(s.batch)}};
    if (attrs.device_valid_counts) {
        counts_defines.emplace("MSDA_DEVICE_COUNTS", "1");
    } else if (host_valid_counts(attrs, s)) {
        counts_defines.emplace("MSDA_HOST_COUNTS", "1");
    }
    // Every kernel derives its core's tiles from the valid query counts: the
    // counts tensor, this common arg, or Q for every batch.
    const ArrayArgDecl valid_counts_arg{.name = "valid_counts", .size = s.batch};

    // ---- reader ----
    KernelSpec reader{
        .unique_id = KernelSpecName{std::string(reader_kernel)},
        .source = std::string(kKernelDir) +
                  (attrs.from_offsets ? "dataflow/reader_msda_v2.cpp" : "dataflow/reader_msda_v1.cpp"),
        .compiler_options = {.defines = counts_defines},
        .dfb_bindings =
            {
                dfb(input_tile_cb, DFBEndpointType::PRODUCER),
                dfb(corner_cb, DFBEndpointType::CONSUMER),
            },
        .semaphore_bindings = gather_semaphores,
        .scratchpad_bindings = {scratch(value_scratch, value_scratch)},
        .tensor_bindings =
            {
                tensor(value_tensor, "value"),
                tensor(attn_tensor, "attn"),
                tensor(loc_tensor, attrs.from_offsets ? "off" : "loc"),
            },
        .compile_time_args =
            {
                {"head_dim", s.head_dim},
                {"num_queries", s.num_queries},
                {"num_heads", s.num_heads},
                {"num_levels", s.num_levels},
                {"num_points", s.num_points},
                {"num_keys", s.num_keys},
                {"num_refs", s.num_refs},
                {"value_stick_nbytes", value_stick_aligned},
                {"attn_stick_nbytes", attn_stick_aligned},
                {"loc_stick_nbytes", loc_stick_aligned},
                {"ref_stick_nbytes", ref_stick_aligned},
                {"loc_packed", static_cast<uint32_t>(s.locations_packed)},
                {"attn_packed", static_cast<uint32_t>(s.weights_packed)},
                {"ref_mode", static_cast<uint32_t>(attrs.reference_mode == MSDAReferenceMode::Level ? 0 : 1)},
                {"value_layout", value_layout},
                {"from_offsets", static_cast<uint32_t>(attrs.from_offsets)},
                {"geom_cb_pages", kGeomCbPages},
                {"rm_staging", static_cast<uint32_t>(rm_staging)},
                {"split_gather", static_cast<uint32_t>(split_gather)},
                {"gather_mailbox_nbytes", gather_mailbox_nbytes},
                {"tiled_geometry", static_cast<uint32_t>(tiled_geometry)},
                {"loc_heads_in_page", static_cast<uint32_t>(s.locations_heads_packed)},
            },
        // axis_constants: the tiled geometry's reader writes the per-level
        // constants into its matrices. Declared in every mode, as the kernel
        // names it in every mode.
        .runtime_arg_schema =
            {.runtime_arg_names = {"core_index"},
             .common_runtime_arg_names = {"num_cores"},
             .common_runtime_array_args =
                 {{.name = "levels", .size = 2 * s.num_levels},
                  {.name = "axis_constants", .size = kAxisConstantsPerLevel * s.num_levels}}},
        .hw_config = ttnn::create_reader_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    };
    if (tiled_geometry) {
        reader.dfb_bindings.push_back(dfb(geom_rm_cb, DFBEndpointType::PRODUCER));
        reader.dfb_bindings.push_back(dfb(ref_tile_cb, DFBEndpointType::PRODUCER));
        reader.dfb_bindings.push_back(dfb(const_cb, DFBEndpointType::PRODUCER));
    } else {
        reader.dfb_bindings.push_back(dfb(geom_x_cb, DFBEndpointType::PRODUCER));
        reader.dfb_bindings.push_back(dfb(geom_y_cb, DFBEndpointType::PRODUCER));
        reader.dfb_bindings.push_back(dfb(attn_tile_cb, DFBEndpointType::PRODUCER));
        reader.scratchpad_bindings.push_back(scratch(attn_scratch, attn_scratch));
        reader.scratchpad_bindings.push_back(scratch(loc_scratch, loc_scratch));
    }
    if (attrs.from_offsets) {
        reader.scratchpad_bindings.push_back(scratch(ref_scratch, ref_scratch));
        reader.tensor_bindings.push_back(tensor(ref_tensor, "ref"));
    }
    if (split_gather) {
        reader.scratchpad_bindings.push_back(scratch(gather_mailbox, gather_mailbox));
    }
    if (attrs.device_valid_counts) {
        reader.dfb_bindings.push_back(dfb(tile_count_cb, DFBEndpointType::PRODUCER));
        reader.scratchpad_bindings.push_back(scratch(reader_counts, "counts"));
        reader.tensor_bindings.push_back(tensor(counts_tensor, "counts"));
    } else if (host_valid_counts(attrs, s)) {
        reader.runtime_arg_schema.common_runtime_array_args.push_back(valid_counts_arg);
    }
    if (ref_fp32) {
        reader.compiler_options.defines.emplace("REF_FP32", "1");
    }

    // ---- compute (shared by V1 and V2) ----
    // fp32 destination: the geometry builds px, which reaches the feature map's
    // extent. In a 16-bit destination the ulp at 200 is 1.0, so floor(px) and
    // the fraction it feeds are lost outright on the larger levels and bilinear
    // degrades to nearest-neighbour. The geometry uses all four DST slots a
    // 32-bit destination allows; there is no spare.
    //
    // This kernel also drives packer L1 accumulation, which #28800 records as
    // unsupported alongside a 32-bit destination (docs/L1_ACCUMULATION_FP32_ANALYSIS.md;
    // sdpa_fw disables L1 acc when the flag is on). Validated on Blackhole;
    // Wormhole is unverified.
    //
    // HiFi4 is required by the tiled geometry: its matmuls must reproduce bf16
    // data exactly, and only HiFi4 multiplies every mantissa bit of both
    // sources: in0 (the data) is SrcB, in1 (the bf16-exact constants) is SrcA
    // (tech_reports/matrix_engine/matrix_engine.md).
    ComputeHardwareConfig compute_hw{
        .fpu_math_fidelity = MathFidelity::HiFi4,
        .enable_32_bit_dest = true,
    };
    // copy_tile through SrcA keeps 10 of a float32 reference point's 23 mantissa
    // bits; unpacking straight into the 32-bit destination keeps all of them.
    if (ref_fp32) {
        if (tiled_geometry) {
            compute_hw.unpack_modes.emplace(DFBSpecName{std::string(ref_tile_cb)}, UnpackMode::UnpackToDest);
        } else {
            compute_hw.unpack_modes.emplace(DFBSpecName{std::string(geom_x_cb)}, UnpackMode::UnpackToDest);
            compute_hw.unpack_modes.emplace(DFBSpecName{std::string(geom_y_cb)}, UnpackMode::UnpackToDest);
        }
    }
    KernelSpec compute{
        .unique_id = KernelSpecName{std::string(compute_kernel)},
        .source = std::string(kKernelDir) + "compute/compute_msda.cpp",
        // -O3: the level this kernel is tuned at (the Metal 2.0 default is -O2).
        .compiler_options = {.defines = counts_defines, .opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {
                dfb(input_tile_cb, DFBEndpointType::CONSUMER),
                dfb(scalar_tile_cb, DFBEndpointType::PRODUCER),
                dfb(scalar_tile_cb, DFBEndpointType::CONSUMER),
                dfb(corner_cb, DFBEndpointType::PRODUCER),
                dfb(output_tile_cb, DFBEndpointType::PRODUCER),
            },
        .compile_time_args =
            {
                {"n_d_tiles", n_d_tiles},
                {"num_heads", s.num_heads},
                {"num_queries", s.num_queries},
                {"num_levels", s.num_levels},
                {"num_points", s.num_points},
                {"from_offsets", static_cast<uint32_t>(attrs.from_offsets)},
                {"rm_staging", static_cast<uint32_t>(rm_staging)},
                {"tiled_geometry", static_cast<uint32_t>(tiled_geometry)},
                {"tiled_ref_fp32", static_cast<uint32_t>(tiled_ref_fp32)},
            },
        .runtime_arg_schema =
            {.common_runtime_array_args = {{.name = "axis_constants", .size = kAxisConstantsPerLevel * s.num_levels}}},
        .hw_config = std::move(compute_hw),
    };
    if (rm_staging) {
        compute.dfb_bindings.push_back(dfb(tiled_input_cb, DFBEndpointType::PRODUCER));
        compute.dfb_bindings.push_back(dfb(tiled_input_cb, DFBEndpointType::CONSUMER));
    }
    if (tiled_geometry) {
        compute.dfb_bindings.push_back(dfb(geom_rm_cb, DFBEndpointType::CONSUMER));
        compute.dfb_bindings.push_back(dfb(geom_operand_cb, DFBEndpointType::PRODUCER));
        compute.dfb_bindings.push_back(dfb(geom_operand_cb, DFBEndpointType::CONSUMER));
        compute.dfb_bindings.push_back(dfb(ref_tile_cb, DFBEndpointType::CONSUMER));
        compute.dfb_bindings.push_back(dfb(const_cb, DFBEndpointType::CONSUMER));
        compute.dfb_bindings.push_back(dfb(weight_cb, DFBEndpointType::PRODUCER));
        compute.dfb_bindings.push_back(dfb(weight_cb, DFBEndpointType::CONSUMER));
        if (tiled_ref_fp32) {
            compute.dfb_bindings.push_back(dfb(ref_parts_cb, DFBEndpointType::PRODUCER));
            compute.dfb_bindings.push_back(dfb(ref_parts_cb, DFBEndpointType::CONSUMER));
        }
    } else {
        compute.dfb_bindings.push_back(dfb(geom_x_cb, DFBEndpointType::CONSUMER));
        compute.dfb_bindings.push_back(dfb(geom_y_cb, DFBEndpointType::CONSUMER));
        compute.dfb_bindings.push_back(dfb(attn_tile_cb, DFBEndpointType::CONSUMER));
    }
    if (attrs.device_valid_counts) {
        compute.dfb_bindings.push_back(dfb(tile_count_cb, DFBEndpointType::CONSUMER));
    } else {
        compute.runtime_arg_schema.runtime_arg_names = {"core_index"};
        compute.runtime_arg_schema.common_runtime_arg_names = {"num_cores"};
        if (host_valid_counts(attrs, s)) {
            compute.runtime_arg_schema.common_runtime_array_args.push_back(valid_counts_arg);
        }
    }

    // ---- writer (shared by V1 and V2) ----
    KernelSpec writer{
        .unique_id = KernelSpecName{std::string(writer_kernel)},
        .source = std::string(kKernelDir) + "dataflow/writer_msda.cpp",
        .compiler_options = {.defines = counts_defines},
        .dfb_bindings = {dfb(output_tile_cb, DFBEndpointType::CONSUMER)},
        .semaphore_bindings = gather_semaphores,
        .tensor_bindings =
            {
                tensor(output_tensor, "output"),
                tensor(value_tensor, "value"),
            },
        .compile_time_args =
            {
                {"head_dim", s.head_dim},
                {"split_gather", static_cast<uint32_t>(split_gather)},
                {"gather_mailbox_nbytes", gather_mailbox_nbytes},
                {"points_per_block", s.num_levels * s.num_points},
                {"num_heads", s.num_heads},
                {"num_keys", s.num_keys},
                {"value_layout", value_layout},
                {"value_stick_nbytes", value_stick_aligned},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"core_index"}, .common_runtime_arg_names = {"num_cores"}},
        .hw_config = ttnn::create_writer_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    };
    if (split_gather) {
        writer.scratchpad_bindings.push_back(scratch(gather_mailbox, gather_mailbox));
    }
    if (attrs.device_valid_counts) {
        writer.scratchpad_bindings.push_back(scratch(writer_counts, "counts"));
        writer.tensor_bindings.push_back(tensor(counts_tensor, "counts"));
    } else if (host_valid_counts(attrs, s)) {
        writer.runtime_arg_schema.common_runtime_array_args.push_back(valid_counts_arg);
    }
    writer.compiler_options.defines.emplace("MSDA_NUM_QUERIES", std::to_string(s.num_queries));

    // ---- run args ----
    // Every core-invariant arg is common; per core only the work split's.
    ProgramRunArgs::KernelRunArgs reader_run_args{.kernel = reader.unique_id};
    ProgramRunArgs::KernelRunArgs compute_run_args{.kernel = compute.unique_id};
    ProgramRunArgs::KernelRunArgs writer_run_args{.kernel = writer.unique_id};
    std::vector<uint32_t> levels;
    levels.reserve(2 * s.num_levels);
    for (uint32_t l = 0, level_start = 0; l < s.num_levels; ++l) {
        const uint32_t h = attrs.spatial_shapes_hw[2 * l];
        const uint32_t w = attrs.spatial_shapes_hw[2 * l + 1];
        levels.insert(levels.end(), {w, level_start});
        level_start += h * w;
    }
    reader_run_args.common_runtime_array_arg_values["levels"] = levels;
    reader_run_args.common_runtime_array_arg_values["axis_constants"] = axis_constants;
    compute_run_args.common_runtime_array_arg_values["axis_constants"] = axis_constants;
    // core_index and num_cores never change on a cache hit.
    const auto num_cores = static_cast<uint32_t>(split.cores.size());
    reader_run_args.common_runtime_arg_values["num_cores"] = num_cores;
    writer_run_args.common_runtime_arg_values["num_cores"] = num_cores;
    auto& reader_core_index = reader_run_args.runtime_arg_values["core_index"];
    auto& writer_core_index = writer_run_args.runtime_arg_values["core_index"];
    for (uint32_t i = 0; i < num_cores; ++i) {
        reader_core_index[split.cores[i]] = i;
        writer_core_index[split.cores[i]] = i;
    }
    if (!attrs.device_valid_counts) {
        compute_run_args.common_runtime_arg_values["num_cores"] = num_cores;
        compute_run_args.runtime_arg_values["core_index"] = reader_core_index;
    }
    if (host_valid_counts(attrs, s)) {
        const auto counts = valid_counts(attrs, s);
        reader_run_args.common_runtime_array_arg_values["valid_counts"] = counts;
        compute_run_args.common_runtime_array_arg_values["valid_counts"] = counts;
        writer_run_args.common_runtime_array_arg_values["valid_counts"] = counts;
    }

    spec.kernels.push_back(std::move(reader));
    spec.kernels.push_back(std::move(compute));
    spec.kernels.push_back(std::move(writer));
    spec.work_units.push_back(WorkUnitSpec{
        .name = "fused_msda",
        .kernels =
            {KernelSpecName{std::string(reader_kernel)},
             KernelSpecName{std::string(compute_kernel)},
             KernelSpecName{std::string(writer_kernel)}},
        .target_nodes = all_cores,
    });

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(compute_run_args), std::move(writer_run_args)};
    append_tensor_args(run_args, attrs, tensor_args, output);

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

ProgramRunArgs FusedMSDAOperation::ProgramFactory::override_runtime_arguments(
    const operation_attributes_t& attrs,
    const tensor_args_t& tensor_args,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    ProgramRunArgs run_args;
    const auto s = derive_shapes(attrs, tensor_args);
    if (host_valid_counts(attrs, s)) {
        const auto counts = valid_counts(attrs, s);
        for (const auto name : {reader_kernel, compute_kernel, writer_kernel}) {
            ProgramRunArgs::KernelRunArgs kernel_run_args{.kernel = KernelSpecName{std::string(name)}};
            kernel_run_args.common_runtime_array_arg_values["valid_counts"] = counts;
            run_args.kernel_run_args.push_back(std::move(kernel_run_args));
        }
    }
    append_tensor_args(run_args, attrs, tensor_args, output);
    return run_args;
}

}  // namespace ttnn::operations::experimental::fused_msda
