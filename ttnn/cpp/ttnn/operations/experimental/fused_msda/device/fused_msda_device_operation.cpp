// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "fused_msda_device_operation.hpp"

#include <algorithm>
#include <cstdlib>
#include <string_view>

#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include "ttnn/operations/core/program_cache_l1.hpp"
#include "ttnn/operations/experimental/fused_msda/device/kernels/msda_corner_word.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/operations/experimental/fused_msda/device/kernels/msda_value_layout.hpp"
#include "ttnn/operations/experimental/untilize_and_split_heads/device/untilize_and_split_heads_device_operation.hpp"

namespace ttnn::operations::experimental::fused_msda {

// The L1 fit check sizes head-major value by untilize_and_split_heads' output
// spec, whose pages hold one tile row of a head; this op's paging must match.
static_assert(fused_msda_value_layout::HEAD_MAJOR_KEYS_PER_PAGE == tt::constants::TILE_HEIGHT);

namespace {

using tt::tt_metal::TensorMemoryLayout;

// The reader holds per-level (H, W, level_start) in a fixed-size array so the
// staging loops can be unrolled against a compile-time bound. Bumping this is a
// one-line change in the kernels, but it has to stay in sync, so it is checked
// here rather than discovered as a stack smash on device.
constexpr uint32_t MAX_LEVELS = 8;
// The reader's runtime args: the counts plus 2 + 10 words per level, within a kernel's 4096.
static_assert(FusedMSDAOperation::max_host_valid_counts + 2 + 10 * MAX_LEVELS <= 4096);

// Largest H_l or W_l the op accepts: the largest it is tested at. Neither path
// needs it lower: the corner word's index field holds extents up to 361 (see
// device/kernels/msda_corner_word.hpp), and an extent the tiled geometry cannot
// carry as an exact bf16 matrix entry falls back to the per-point geometry.
constexpr uint32_t MAX_SPATIAL_EXTENT = fused_msda_corner_word::MAX_EXTENT;

void check_common_tensor(
    const Tensor& t,
    std::string_view name,
    const Tensor& ref,
    bool allow_float32 = false,
    bool require_row_major = true) {
    TT_FATAL(t.storage_type() == StorageType::DEVICE, "fused_msda: {} must be on device", name);
    TT_FATAL(t.device() == ref.device(), "fused_msda: {} must be on the same device as value", name);
    TT_FATAL(
        t.dtype() == DataType::BFLOAT16 || (allow_float32 && t.dtype() == DataType::FLOAT32),
        "fused_msda: {} must be BFLOAT16{}, got {}",
        name,
        allow_float32 ? " or FLOAT32" : "",
        t.dtype());
    TT_FATAL(
        !require_row_major || t.layout() == Layout::ROW_MAJOR,
        "fused_msda: {} must be ROW_MAJOR, got {}",
        name,
        t.layout());
    TT_FATAL(
        t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
        "fused_msda: {} memory_layout must be INTERLEAVED (sharded inputs are not supported)",
        name);
}

}  // namespace

MSDAShapes derive_shapes(
    const FusedMSDAOperation::operation_attributes_t& attrs,
    const FusedMSDAOperation::tensor_args_t& args,
    bool require_value_row_major) {
    MSDAShapes s;

    const auto& value = args.value;
    const auto& attn = args.attention_weights;

    TT_FATAL(value.storage_type() == StorageType::DEVICE, "fused_msda: value must be on device");
    TT_FATAL(value.device()->arch() != tt::ARCH::QUASAR, "fused_msda is not supported on Quasar");
    check_common_tensor(value, "value", value, /*allow_float32=*/false, require_value_row_major);
    if (require_value_row_major) {
        // Page ids are computed from value's logical shape, so any padding in its
        // buffer (e.g. a ttnn.reshape view with a padded_shape) misplaces every
        // page after it. The L1 fit check skips this: it sees value before the
        // op lays it out row-major, possibly still tile-padded.
        TT_FATAL(
            value.padded_shape() == value.logical_shape(),
            "fused_msda: value's padded shape {} must equal its logical shape {}; pass an unpadded tensor, not a "
            "padded view",
            value.padded_shape(),
            value.logical_shape());
    }
    check_common_tensor(attn, "attention_weights", value);

    // ---- spatial_shapes ----
    const auto& hw = attrs.spatial_shapes_hw;
    TT_FATAL(hw.size() % 2 == 0, "fused_msda: internal error, spatial_shapes_hw must have even length");
    s.num_levels = static_cast<uint32_t>(hw.size() / 2);
    TT_FATAL(s.num_levels >= 1, "fused_msda: spatial_shapes must contain at least one level");
    TT_FATAL(
        s.num_levels <= MAX_LEVELS,
        "fused_msda: at most {} feature levels are supported, got {}",
        MAX_LEVELS,
        s.num_levels);

    uint32_t total_keys = 0;
    for (uint32_t l = 0; l < s.num_levels; ++l) {
        const uint32_t h = hw[2 * l];
        const uint32_t w = hw[2 * l + 1];
        TT_FATAL(h > 0 && w > 0, "fused_msda: spatial_shapes[{}] must be positive, got ({}, {})", l, h, w);
        TT_FATAL(
            h <= MAX_SPATIAL_EXTENT && w <= MAX_SPATIAL_EXTENT,
            "fused_msda: spatial_shapes[{}] = ({}, {}) exceeds the {}-pixel per-axis limit the op is tested at",
            l,
            h,
            w,
            MAX_SPATIAL_EXTENT);
        total_keys += h * w;
    }

    // ---- value: (B, S, H, D), packed (B, S, H*D) or head-major (B, H, ceil(S/32), 32*D) ----
    // Packed is the layout a Linear over embed_dims emits; D is recovered from
    // attention_weights' head dim after that tensor is parsed below. Head-major
    // holds 32 consecutive keys of one head per page, so the row-major gather
    // (D % 32 == 0) fetches a horizontal corner pair in one read; rows past S in
    // a head's last page are unused. The caller declares head-major: its rank-4 shape can
    // coincide with a canonical one, so it is never inferred.
    using namespace fused_msda_value_layout;
    const auto& vs = value.logical_shape();
    s.batch = vs[0];
    TT_FATAL(s.batch > 0, "fused_msda: batch must be > 0");
    if (attrs.value_layout == MSDAValueLayout::HeadMajor) {
        s.value_layout = ValueLayout::HeadMajor;
        TT_FATAL(
            vs.rank() == 4 && static_cast<uint32_t>(vs[2]) == head_major_pages_per_head(total_keys) &&
                vs[3] % HEAD_MAJOR_KEYS_PER_PAGE == 0,
            "fused_msda: value_layout=\"head_major\" but value {} is not head-major (B, H, {}, {}*D) for "
            "S = sum of H_l * W_l = {}",
            vs,
            head_major_pages_per_head(total_keys),
            HEAD_MAJOR_KEYS_PER_PAGE,
            total_keys);
        s.num_keys = total_keys;
        s.num_heads = vs[1];
        s.head_dim = vs[3] / HEAD_MAJOR_KEYS_PER_PAGE;
        TT_FATAL(s.num_heads > 0, "fused_msda: num_heads must be > 0");
    } else {
        TT_FATAL(
            vs.rank() == 4 || vs.rank() == 3,
            "fused_msda: value rank must be 4 (B, S, H, D) or 3 (B, S, H*D), got shape {}; pass "
            "value_layout=\"head_major\" for (B, H, ceil(S/32), 32*D)",
            vs);
        s.value_layout = vs.rank() == 3 ? ValueLayout::Packed : ValueLayout::Canonical;
        s.num_keys = vs[1];
        TT_FATAL(
            s.num_keys == total_keys,
            "fused_msda: value's S dim ({}) must equal sum of H_l * W_l over spatial_shapes ({}){}",
            s.num_keys,
            total_keys,
            vs.rank() == 4 ? "; pass value_layout=\"head_major\" if value is head-major (B, H, ceil(S/32), 32*D)" : "");
        if (s.value_layout == ValueLayout::Canonical) {
            s.num_heads = vs[2];
            s.head_dim = vs[3];
            TT_FATAL(s.num_heads > 0, "fused_msda: num_heads must be > 0");
        }
    }

    // ---- attention_weights: (B, Q, H, L, P) or (B, Q, H, L*P) ----
    const auto& as = attn.logical_shape();
    TT_FATAL(
        as.rank() == 5 || as.rank() == 4,
        "fused_msda: attention_weights rank must be 5 (B, Q, H, L, P) or 4 (B, Q, H, L*P), got shape {}",
        as);
    TT_FATAL(
        static_cast<uint32_t>(as[0]) == s.batch,
        "fused_msda: attention_weights batch ({}) != value batch ({})",
        as[0],
        s.batch);
    if (s.value_layout == ValueLayout::Packed) {
        s.num_heads = as[2];
        TT_FATAL(s.num_heads > 0, "fused_msda: num_heads must be > 0");
        TT_FATAL(
            vs[2] % s.num_heads == 0,
            "fused_msda: packed value last dim ({}) must be divisible by attention_weights heads ({})",
            vs[2],
            s.num_heads);
        s.head_dim = vs[2] / s.num_heads;
    } else {
        TT_FATAL(
            static_cast<uint32_t>(as[2]) == s.num_heads,
            "fused_msda: attention_weights heads ({}) != value heads ({})",
            as[2],
            s.num_heads);
    }
    // A D-wide stick is scattered across ceil(D/32) tiles in 16-value face
    // halves, and the writer places head h at byte offset h * D * 2 inside the
    // output page — a multiple of 16 keeps both exact and the offset 32-B aligned.
    TT_FATAL(
        s.head_dim > 0 && s.head_dim % 16 == 0,
        "fused_msda: head_dim D must be a positive multiple of 16, got {}",
        s.head_dim);
    s.num_queries = as[1];
    TT_FATAL(s.num_queries > 0, "fused_msda: num_queries Q must be > 0");
    if (as.rank() == 5) {
        s.weights_packed = false;
        TT_FATAL(
            static_cast<uint32_t>(as[3]) == s.num_levels,
            "fused_msda: attention_weights levels ({}) != spatial_shapes levels ({})",
            as[3],
            s.num_levels);
        s.num_points = as[4];
    } else {
        s.weights_packed = true;
        const uint32_t lp = as[3];
        TT_FATAL(
            lp % s.num_levels == 0,
            "fused_msda: packed attention_weights last dim ({}) must be divisible by num_levels ({})",
            lp,
            s.num_levels);
        s.num_points = lp / s.num_levels;
    }
    TT_FATAL(s.num_points > 0, "fused_msda: num_points P must be > 0");

    // ---- sampling_locations (V1) / sampling_offsets (V2) ----
    const std::string_view loc_name = attrs.from_offsets ? "sampling_offsets" : "sampling_locations";
    const Tensor& loc = attrs.from_offsets ? *args.sampling_offsets : *args.sampling_locations;
    check_common_tensor(loc, loc_name, value);

    const auto& ls = loc.logical_shape();
    TT_FATAL(
        ls.rank() == 6 || ls.rank() == 4 || ls.rank() == 3,
        "fused_msda: {} rank must be 6 (B, Q, H, L, P, 2), 4 (B, Q, H, L*P*2) or 3 (B, Q, H*L*P*2), got shape {}",
        loc_name,
        ls);
    if (ls.rank() == 3) {
        // The heads of one (b, q) share a row-major page; the reader reads head h's L*P*2 values at
        // byte offset h * L*P*2 * elem_size inside it, so that offset has to be a legal NoC source
        // address.
        s.locations_packed = true;
        s.locations_heads_packed = true;
        const uint32_t per_head = s.num_levels * s.num_points * 2;
        TT_FATAL(
            static_cast<uint32_t>(ls[0]) == s.batch && static_cast<uint32_t>(ls[1]) == s.num_queries &&
                static_cast<uint32_t>(ls[2]) == s.num_heads * per_head,
            "fused_msda: heads-packed {} shape {} does not match (B, Q, H*L*P*2) = ({}, {}, {})",
            loc_name,
            ls,
            s.batch,
            s.num_queries,
            s.num_heads * per_head);
        // mesh_buffer() rejects a host or deallocated input, which has no buffer to read the alignment from.
        // can_use_fused_msda_from_offsets_l1_value reaches here before any device op validates the inputs.
        const uint32_t alignment = loc.mesh_buffer().alignment();
        TT_FATAL(
            (per_head * loc.element_size()) % alignment == 0,
            "fused_msda: heads-packed {} needs each head's L*P*2 values ({} B) to be a multiple of the buffer's "
            "alignment ({} B); pass (B, Q, H, L*P*2) instead",
            loc_name,
            per_head * loc.element_size(),
            alignment);
    } else {
        TT_FATAL(
            static_cast<uint32_t>(ls[0]) == s.batch && static_cast<uint32_t>(ls[1]) == s.num_queries &&
                static_cast<uint32_t>(ls[2]) == s.num_heads,
            "fused_msda: {} leading dims {} do not match (B, Q, H) = ({}, {}, {})",
            loc_name,
            ls,
            s.batch,
            s.num_queries,
            s.num_heads);
        if (ls.rank() == 6) {
            s.locations_packed = false;
            TT_FATAL(
                static_cast<uint32_t>(ls[3]) == s.num_levels && static_cast<uint32_t>(ls[4]) == s.num_points,
                "fused_msda: {} (L, P) = ({}, {}) does not match attention_weights (L, P) = ({}, {})",
                loc_name,
                ls[3],
                ls[4],
                s.num_levels,
                s.num_points);
            TT_FATAL(ls[5] == 2, "fused_msda: {} last dim must be 2 (x, y), got {}", loc_name, ls[5]);
        } else {
            s.locations_packed = true;
            const uint32_t expected = s.num_levels * s.num_points * 2;
            TT_FATAL(
                static_cast<uint32_t>(ls[3]) == expected,
                "fused_msda: packed {} last dim ({}) must equal L*P*2 = {}",
                loc_name,
                ls[3],
                expected);
        }
    }

    // ---- reference_points (V2 only) ----
    if (attrs.from_offsets) {
        const Tensor& ref = *args.reference_points;
        // float32 reference points keep the sampling position sub-pixel on wide maps: a bf16
        // point in [0, 1] moves in steps of up to 2^-8, 0.8 px at W = 200.
        check_common_tensor(ref, "reference_points", value, /*allow_float32=*/true);
        const auto& rs = ref.logical_shape();
        TT_FATAL(rs.rank() == 4, "fused_msda: reference_points rank must be 4 (B, Q, R, 2), got shape {}", rs);
        TT_FATAL(
            static_cast<uint32_t>(rs[0]) == s.batch && static_cast<uint32_t>(rs[1]) == s.num_queries,
            "fused_msda: reference_points leading dims {} do not match (B, Q) = ({}, {})",
            rs,
            s.batch,
            s.num_queries);
        TT_FATAL(
            rs[3] == 2,
            "fused_msda: reference_points last dim must be 2 (normalized x, y), got {}. The 4-D box form "
            "(cx, cy, w, h), which scales offsets by ref_wh / (2*P) instead of 1 / [W_l, H_l], is a different "
            "operator and is not supported — compute sampling_locations on host and call fused_msda instead",
            rs[3]);
        s.num_refs = rs[2];
        TT_FATAL(s.num_refs > 0, "fused_msda: reference_points R dim must be > 0");
        if (attrs.reference_mode == MSDAReferenceMode::Level) {
            TT_FATAL(
                s.num_refs == s.num_levels,
                "fused_msda: reference_mode=\"level\" requires one reference point per level: R ({}) != L ({})",
                s.num_refs,
                s.num_levels);
        } else {
            TT_FATAL(
                s.num_points % s.num_refs == 0,
                "fused_msda: reference_mode=\"pillar\" requires P ({}) to be divisible by R ({})",
                s.num_points,
                s.num_refs);
        }
    }

    return s;
}

void FusedMSDAOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& args) {
    TT_FATAL(
        attrs.from_offsets == args.sampling_offsets.has_value(),
        "fused_msda: internal error, from_offsets does not match the supplied tensors");
    TT_FATAL(
        attrs.from_offsets == args.reference_points.has_value(),
        "fused_msda: internal error, from_offsets does not match the supplied tensors");
    TT_FATAL(
        attrs.from_offsets != args.sampling_locations.has_value(),
        "fused_msda: internal error, from_offsets does not match the supplied tensors");
    TT_FATAL(
        attrs.output_memory_config.memory_layout() == TensorMemoryLayout::INTERLEAVED,
        "fused_msda: output_memory_config memory_layout must be INTERLEAVED");
    const auto s = derive_shapes(attrs, args);
    if (!attrs.num_valid_queries.empty()) {
        TT_FATAL(
            attrs.num_valid_queries.size() <= max_host_valid_counts,
            "fused_msda: a num_valid_queries list covers at most {} batches, got {}; pass num_valid_queries_tensor "
            "instead",
            max_host_valid_counts,
            attrs.num_valid_queries.size());
        TT_FATAL(
            attrs.num_valid_queries.size() == s.batch,
            "fused_msda: num_valid_queries needs one count per batch ({}), got {}",
            s.batch,
            attrs.num_valid_queries.size());
        uint32_t total = 0;
        for (const uint32_t n : attrs.num_valid_queries) {
            TT_FATAL(
                n <= s.num_queries, "fused_msda: num_valid_queries entry {} exceeds num_queries {}", n, s.num_queries);
            total += n;
        }
        TT_FATAL(total > 0, "fused_msda: num_valid_queries leaves no query to compute");
    }
    TT_FATAL(
        attrs.device_valid_counts == args.num_valid_queries_tensor.has_value(),
        "fused_msda: internal error, device_valid_counts does not match the supplied tensors");
    if (attrs.device_valid_counts) {
        TT_FATAL(
            attrs.num_valid_queries.empty(), "fused_msda: pass num_valid_queries as a list or as a tensor, not both");
        const Tensor& counts = *args.num_valid_queries_tensor;
        TT_FATAL(
            counts.storage_type() == StorageType::DEVICE && counts.is_allocated(),
            "fused_msda: num_valid_queries tensor must be allocated on device");
        TT_FATAL(
            counts.device() == args.value.device(),
            "fused_msda: num_valid_queries tensor must be on the same device as value");
        TT_FATAL(
            counts.dtype() == DataType::UINT32,
            "fused_msda: num_valid_queries tensor must be UINT32, got {}",
            counts.dtype());
        TT_FATAL(
            counts.layout() == Layout::ROW_MAJOR,
            "fused_msda: num_valid_queries tensor must be ROW_MAJOR, got {}",
            counts.layout());
        TT_FATAL(
            counts.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
            "fused_msda: num_valid_queries tensor must be INTERLEAVED");
        // One page holding all B counts: the kernels read it with a single NoC read.
        const auto& cs = counts.logical_shape();
        TT_FATAL(
            cs.volume() == s.batch && cs[-1] == s.batch,
            "fused_msda: num_valid_queries tensor needs its B ({}) counts in the last dim, got shape {}",
            s.batch,
            cs);
        TT_FATAL(
            counts.buffer()->page_size() == s.batch * sizeof(uint32_t),
            "fused_msda: num_valid_queries tensor must hold its {} counts in one unpadded {}-byte page, got {}-byte "
            "pages",
            s.batch,
            s.batch * sizeof(uint32_t),
            counts.buffer()->page_size());
    }
}

void FusedMSDAOperation::validate_on_program_cache_hit(const operation_attributes_t& attrs, const tensor_args_t& args) {
    validate_on_program_cache_miss(attrs, args);
}

FusedMSDAOperation::spec_return_value_t FusedMSDAOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& args) {
    const auto s = derive_shapes(attrs, args);
    // Heads are concatenated by the writer, which places head h at byte offset
    // h * D * 2 inside query (b, q)'s page — so (B, Q, H*D) costs nothing extra
    // and saves every consumer a reshape + permute. See README.md §2.3.
    Shape out_shape({s.batch, s.num_queries, s.num_heads * s.head_dim});
    return tt::tt_metal::TensorSpec(
        out_shape,
        tt::tt_metal::TensorLayout(
            DataType::BFLOAT16, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), attrs.output_memory_config));
}

FusedMSDAOperation::tensor_return_value_t FusedMSDAOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& args) {
    return create_device_tensor(compute_output_specs(attrs, args), args.value.device());
}

}  // namespace ttnn::operations::experimental::fused_msda

namespace ttnn::prim {

namespace {

using OperationType = ttnn::operations::experimental::fused_msda::FusedMSDAOperation;

bool hybrid_allocator_enabled() {
    // Allocator mode is process-wide and fixed during MetalContext initialization.
    static const bool enabled = [] {
        const char* value = std::getenv("TT_METAL_ALLOCATOR_MODE_HYBRID");
        return value != nullptr && value[0] == '1';
    }();
    return enabled;
}

ttsl::SmallVector<uint32_t> flatten_spatial_shapes(const std::vector<std::array<uint32_t, 2>>& spatial_shapes) {
    TT_FATAL(!spatial_shapes.empty(), "fused_msda: spatial_shapes must not be empty");
    ttsl::SmallVector<uint32_t> flat;
    flat.reserve(2 * spatial_shapes.size());
    for (const auto& hw : spatial_shapes) {
        flat.push_back(hw[0]);
        flat.push_back(hw[1]);
    }
    return flat;
}

// Bytes `spec` takes in its fullest L1 bank. The L1 free lists hand out blocks
// in DRAM-alignment granules, so even a small tensor costs a whole granule.
uint64_t allocation_bytes_per_bank(const tt::tt_metal::TensorSpec& spec, const tt::tt_metal::Allocator& allocator) {
    using tt::tt_metal::BufferType;

    const uint64_t page_alignment = allocator.get_alignment(BufferType::L1);
    const uint64_t allocation_granule = allocator.get_alignment(BufferType::DRAM);
    const uint64_t num_banks = allocator.get_num_banks(BufferType::L1);
    const uint64_t page_bytes = spec.compute_consumed_memory_bytes_per_bank(page_alignment, num_banks);
    return tt::align(std::max(page_bytes, allocation_granule), allocation_granule);
}

}  // namespace

ttnn::Tensor fused_msda(
    const Tensor& value,
    const Tensor& sampling_locations,
    const Tensor& attention_weights,
    const std::vector<std::array<uint32_t, 2>>& spatial_shapes,
    bool align_corners,
    bool locations_in_grid_space,
    const std::optional<MemoryConfig>& memory_config,
    ttnn::experimental::MSDAValueLayout value_layout) {
    auto attrs = OperationType::operation_attributes_t{
        .output_memory_config = memory_config.value_or(value.memory_config()),
        .spatial_shapes_hw = flatten_spatial_shapes(spatial_shapes),
        .align_corners = align_corners,
        .locations_in_grid_space = locations_in_grid_space,
        .from_offsets = false,
        .reference_mode = ttnn::experimental::MSDAReferenceMode::Level,
        .value_layout = value_layout,
    };
    auto args = OperationType::tensor_args_t{
        .value = value,
        .attention_weights = attention_weights,
        .sampling_locations = sampling_locations,
        .reference_points = std::nullopt,
        .sampling_offsets = std::nullopt,
    };
    return ttnn::device_operation::launch<OperationType>(attrs, args);
}

ttnn::Tensor fused_msda_from_offsets(
    const Tensor& value,
    const Tensor& reference_points,
    const Tensor& sampling_offsets,
    const Tensor& attention_weights,
    const std::vector<std::array<uint32_t, 2>>& spatial_shapes,
    ttnn::experimental::MSDAReferenceMode reference_mode,
    bool align_corners,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<std::vector<uint32_t>>& num_valid_queries,
    const std::optional<Tensor>& num_valid_queries_tensor,
    ttnn::experimental::MSDAValueLayout value_layout) {
    auto attrs = OperationType::operation_attributes_t{
        .output_memory_config = memory_config.value_or(value.memory_config()),
        .spatial_shapes_hw = flatten_spatial_shapes(spatial_shapes),
        .align_corners = align_corners,
        // V2 forms locations as ref + offset / [W, H], which is by construction
        // the MSDA [0, 1] space. A grid-space variant would need a different
        // reference-point convention too, so it is not offered here.
        .locations_in_grid_space = false,
        .from_offsets = true,
        .reference_mode = reference_mode,
        .value_layout = value_layout,
        .device_valid_counts = num_valid_queries_tensor.has_value(),
    };
    if (num_valid_queries.has_value()) {
        // An empty list would read as "every query"; reject it instead of guessing.
        TT_FATAL(
            !num_valid_queries->empty(),
            "fused_msda: num_valid_queries needs one count per batch, got an empty list; pass None to compute every "
            "query");
        attrs.num_valid_queries.assign(num_valid_queries->begin(), num_valid_queries->end());
    }
    auto args = OperationType::tensor_args_t{
        .value = value,
        .attention_weights = attention_weights,
        .sampling_locations = std::nullopt,
        .reference_points = reference_points,
        .sampling_offsets = sampling_offsets,
        .num_valid_queries_tensor = num_valid_queries_tensor,
    };
    return ttnn::device_operation::launch<OperationType>(attrs, args);
}

bool can_use_fused_msda_from_offsets_l1_value(
    const Tensor& value,
    const Tensor& reference_points,
    const Tensor& sampling_offsets,
    const Tensor& attention_weights,
    const std::vector<std::array<uint32_t, 2>>& spatial_shapes,
    ttnn::experimental::MSDAReferenceMode reference_mode,
    bool align_corners,
    bool device_valid_counts,
    ttnn::experimental::MSDAValueLayout value_layout) {
    using tt::tt_metal::BufferType;
    using tt::tt_metal::Layout;
    using tt::tt_metal::PageConfig;
    using tt::tt_metal::TensorLayout;
    using tt::tt_metal::TensorMemoryLayout;
    using tt::tt_metal::TensorSpec;

    const MemoryConfig l1_memory_config{TensorMemoryLayout::INTERLEAVED, BufferType::L1};
    // A packed value the caller will turn head-major with
    // untilize_and_split_heads: shapes and circular buffers follow from the
    // packed value, but what lands in L1 is that op's output.
    const bool produced_head_major =
        value_layout == ttnn::experimental::MSDAValueLayout::HeadMajor && value.logical_shape().rank() == 3;
    auto attrs = OperationType::operation_attributes_t{
        .output_memory_config = l1_memory_config,
        .spatial_shapes_hw = flatten_spatial_shapes(spatial_shapes),
        .align_corners = align_corners,
        .locations_in_grid_space = false,
        .from_offsets = true,
        .reference_mode = reference_mode,
        .value_layout = produced_head_major ? ttnn::experimental::MSDAValueLayout::Auto : value_layout,
        .device_valid_counts = device_valid_counts,
    };
    auto args = OperationType::tensor_args_t{
        .value = value,
        .attention_weights = attention_weights,
        .sampling_locations = std::nullopt,
        .reference_points = reference_points,
        .sampling_offsets = sampling_offsets,
    };
    auto shapes = derive_shapes(attrs, args, /*require_value_row_major=*/false);
    if (produced_head_major) {
        // The packed and head-major parses agree on every dimension; the circular
        // buffers below are planned for the layout the op will actually read.
        shapes.value_layout = ttnn::operations::experimental::fused_msda::ValueLayout::HeadMajor;
    }

    if (hybrid_allocator_enabled()) {
        return false;
    }
    auto* device = value.device();
    const auto& allocator = *device->allocator();
    const uint64_t num_banks = allocator.get_num_banks(BufferType::L1);
    if (num_banks == 0) {
        return false;
    }

    // untilize_and_split_heads' output is a new tensor, always charged. A value already in
    // ROW_MAJOR L1 is part of the allocator state below; counting it again
    // would double-charge it.
    uint64_t pending_tensor_bytes = 0;
    if (produced_head_major) {
        pending_tensor_bytes += allocation_bytes_per_bank(
            ttnn::experimental::prim::untilize_and_split_heads_output_spec(
                value.logical_shape(), shapes.num_heads, l1_memory_config),
            allocator);
    } else if (!(value.layout() == Layout::ROW_MAJOR && value.memory_config() == l1_memory_config)) {
        const TensorSpec value_spec(
            value.logical_shape(), TensorLayout(value.dtype(), PageConfig(Layout::ROW_MAJOR), l1_memory_config));
        pending_tensor_bytes += allocation_bytes_per_bank(value_spec, allocator);
    }

    const Shape output_shape({shapes.batch, shapes.num_queries, shapes.num_heads * shapes.head_dim});
    const TensorSpec output_spec(
        output_shape, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), l1_memory_config));
    pending_tensor_bytes += allocation_bytes_per_bank(output_spec, allocator);

    // Conservative: both tensors are charged against the single largest free block.
    const auto stats = allocator.get_statistics(BufferType::L1);
    if (pending_tensor_bytes > stats.largest_free_block_bytes) {
        return false;
    }

    // L1 is allocated top-down, so the new tensors land below the current frontier
    // and take the space this program's CBs would otherwise use.
    const uint64_t usable_program_l1 = ttnn::operations::core::usable_program_l1_capacity(device);
    if (pending_tensor_bytes >= usable_program_l1) {
        return false;
    }

    const auto cb_plan = derive_circular_buffer_plan(attrs, args, shapes, BufferType::L1, output_spec.data_type());
    return usable_program_l1 - pending_tensor_bytes > circular_buffer_bytes_per_core(cb_plan);
}

}  // namespace ttnn::prim
