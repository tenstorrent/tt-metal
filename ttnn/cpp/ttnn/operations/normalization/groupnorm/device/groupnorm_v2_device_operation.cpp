// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "groupnorm_v2_device_operation.hpp"

#include <stdexcept>
#include <string>
#include <string_view>

#include <fmt/format.h>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>

#include "ttnn/tensor/tensor_utils.hpp"

namespace ttnn::operations::normalization::group_norm {

using namespace tt::tt_metal;

namespace {

constexpr std::string_view kOp = "group_norm";

void refuse_axis(std::string_view axis, std::string_view value, std::string_view allowed) {
    throw UnsupportedAxisValue(fmt::format("{}: {}={} not in SUPPORTED [{}]", kOp, axis, value, allowed));
}

bool is_sharded_layout(TensorMemoryLayout layout) {
    return layout == TensorMemoryLayout::BLOCK_SHARDED || layout == TensorMemoryLayout::HEIGHT_SHARDED;
}

// Whether a sharded output with config `out` occupies exactly the L1 the input's shards do, so the kernels write it as
// they write the input's own: same buffer type, layout and shard shape, and shard k on the input's k-th core. Another
// orientation passes only where it leaves that core order unchanged (a one-row or one-column grid). Block sharding maps
// a shard's (row, column) onto the grid by orientation rather than through one core list, so it needs the same one.
bool same_shard_placement(const MemoryConfig& in, const MemoryConfig& out) {
    if (in.buffer_type() != out.buffer_type() || in.memory_layout() != out.memory_layout() ||
        !in.shard_spec().has_value() || !out.shard_spec().has_value()) {
        return false;
    }
    const ShardSpec& a = *in.shard_spec();
    const ShardSpec& b = *out.shard_spec();
    if (a.shape != b.shape) {
        return false;
    }
    if (in.memory_layout() == TensorMemoryLayout::BLOCK_SHARDED && a.orientation != b.orientation) {
        return false;
    }
    return corerange_to_cores(a.grid, std::nullopt, a.orientation == ShardOrientation::ROW_MAJOR) ==
           corerange_to_cores(b.grid, std::nullopt, b.orientation == ShardOrientation::ROW_MAJOR);
}

// An interleaved input's output config: L1 interleaved when the caller asked for it, else DRAM interleaved.
const MemoryConfig& interleaved_output_config(bool out_l1) {
    return out_l1 ? ttnn::L1_MEMORY_CONFIG : ttnn::DRAM_MEMORY_CONFIG;
}

// The shard fit of the shard grid's bounding box for the spec's own shard shape: "none", "even", "ragged",
// "illegal" (a block-shard row or column of the grid left without data) or "sparse" (a height-shard core without
// rows).
std::string_view shard_fit(
    uint32_t rows,
    uint32_t C,
    uint32_t grid_x,
    uint32_t grid_y,
    uint32_t sh,
    uint32_t sw,
    bool height,
    bool col_major) {
    if (height) {
        const uint64_t n = uint64_t{grid_x} * grid_y;
        if ((n - 1) * sh >= rows) {
            return "sparse";
        }
        return sh * n == rows ? "even" : "ragged";
    }
    uint32_t gx = grid_x;
    uint32_t gy = grid_y;
    if (col_major) {
        std::swap(gx, gy);
    }
    if (uint64_t{gy - 1} * sh >= rows || uint64_t{gx - 1} * sw >= C) {
        return "illegal";
    }
    return (uint64_t{sh} * gy == rows && uint64_t{sw} * gx == C) ? "even" : "ragged";
}

// The kernels write output_tensor by address on the input's device; checked on cache hits too.
void validate_output_placement(const GroupNormInputs& t) {
    if (!t.output.has_value()) {
        return;
    }
    const Tensor& out = *t.output;
    TT_FATAL(
        out.storage_type() == StorageType::DEVICE && out.is_allocated() && out.device() == t.input.device(),
        "{}: output_tensor must be an allocated tensor on the input's device",
        kOp);
}

void validate_output(const GroupNormParams& attrs, const GroupNormInputs& t) {
    if (!t.output.has_value()) {
        return;
    }
    validate_output_placement(t);
    const Tensor& out = *t.output;
    const TensorSpec expected = GroupNormDeviceOperation::compute_output_specs(attrs, t);
    TT_FATAL(
        out.logical_shape() == expected.logical_shape(),
        "{}: output_tensor shape {} does not match {}",
        kOp,
        out.logical_shape(),
        expected.logical_shape());
    TT_FATAL(
        out.dtype() == expected.data_type(),
        "{}: output_tensor dtype {} does not match {}",
        kOp,
        out.dtype(),
        expected.data_type());
    TT_FATAL(
        out.layout() == expected.layout(),
        "{}: output_tensor layout {} does not match {}",
        kOp,
        out.layout(),
        expected.layout());
    TT_FATAL(
        out.memory_config() == expected.memory_config(),
        "{}: output_tensor memory config does not match the op's output memory config",
        kOp);
    TT_FATAL(
        out.tensor_spec() == expected, "{}: output_tensor spec {} does not match {}", kOp, out.tensor_spec(), expected);
}

// Whether two buffers share memory: the same buffer type and overlapping per-bank address ranges (a view wraps the
// same address in a Buffer of its own, so Buffer pointers are not compared).
bool shares_memory(const Buffer& a, const Buffer& b) {
    if (a.buffer_type() != b.buffer_type()) {
        return false;
    }
    const uint64_t a_begin = a.address();  // smuggled-rta-ok: alias check, never an argument
    const uint64_t b_begin = b.address();  // smuggled-rta-ok: alias check, never an argument
    return a_begin < b_begin + b.aligned_size_per_bank() && b_begin < a_begin + a.aligned_size_per_bank();
}

// In place through output_tensor is refused: members read the pilot from other cores' shards and interleaved pass 2
// re-reads its input, so a shared buffer could be overwritten before it is read (inplace=True is the safe route).
// gamma and beta are read by every core while others write their output, so sharing memory with them is refused too.
// Root writers emit mean and rstd at the end of pass 1 while pass 2 still reads operands and writes output, so
// mean and rstd must not alias each other or any other operand.
void validate_no_alias(const GroupNormInputs& t) {
    if (t.output.has_value()) {
        const Buffer& out = *t.output->buffer();
        TT_FATAL(
            !shares_memory(out, *t.input.buffer()),
            "{}: output_tensor must not share the input's memory (use inplace=True on a sharded input)",
            kOp);
        TT_FATAL(
            !t.gamma.has_value() || !shares_memory(out, *t.gamma->buffer()),
            "{}: output_tensor must not share gamma's memory",
            kOp);
        TT_FATAL(
            !t.beta.has_value() || !shares_memory(out, *t.beta->buffer()),
            "{}: output_tensor must not share beta's memory",
            kOp);
    }
    for (const auto* stat : {&t.mean, &t.rstd}) {
        if (!stat->has_value()) {
            continue;
        }
        const Buffer& sb = *(*stat)->buffer();
        TT_FATAL(!shares_memory(sb, *t.input.buffer()), "{}: mean/rstd must not share the input's memory", kOp);
        TT_FATAL(
            !t.output.has_value() || !shares_memory(sb, *t.output->buffer()),
            "{}: mean/rstd must not share output_tensor's memory",
            kOp);
        TT_FATAL(
            !t.gamma.has_value() || !shares_memory(sb, *t.gamma->buffer()),
            "{}: mean/rstd must not share gamma's memory",
            kOp);
        TT_FATAL(
            !t.beta.has_value() || !shares_memory(sb, *t.beta->buffer()),
            "{}: mean/rstd must not share beta's memory",
            kOp);
    }
    if (t.mean.has_value() && t.rstd.has_value()) {
        TT_FATAL(
            !shares_memory(*t.mean->buffer(), *t.rstd->buffer()), "group_norm mean and rstd must be different tensors");
    }
}

void validate_stats_placement(const GroupNormInputs& t) {
    for (const auto* stat : {&t.mean, &t.rstd}) {
        if (!stat->has_value()) {
            continue;
        }
        const Tensor& s = stat->value();
        TT_FATAL(
            s.storage_type() == StorageType::DEVICE && s.is_allocated() && s.device() == t.input.device(),
            "{}: mean/rstd must be allocated device tensors on the input's device",
            kOp);
    }
}

// mean / rstd: preallocated [1, 1, N, num_groups] interleaved TILE tensors in the input's dtype. The root writers
// place each element at its face-ordered offset in tiles of round_up(num_groups, 32) columns, so a padded width or
// another tile shape would misplace them. The entry runs a sharded input on an interleaved copy, so the input here is
// interleaved.
void validate_stats(const GroupNormParams& attrs, const GroupNormInputs& t) {
    validate_stats_placement(t);
    const Tensor& a = t.input;
    for (const auto* stat : {&t.mean, &t.rstd}) {
        if (!stat->has_value()) {
            continue;
        }
        const Tensor& s = stat->value();
        TT_FATAL(!a.is_sharded(), "group_norm: mean/rstd require an interleaved input");
        TT_FATAL(
            a.dtype() == DataType::BFLOAT16 || a.dtype() == DataType::FLOAT32,
            "group_norm mean/rstd need a bfloat16 or float32 input, got dtype={}",
            a.dtype());
        const ttnn::Shape expected_shape({1, 1, a.logical_shape()[0], attrs.num_groups});
        const bool valid_output = s.layout() == Layout::TILE && !s.is_sharded() && s.tensor_spec().tile() == Tile() &&
                                  s.dtype() == a.dtype() && s.logical_shape() == expected_shape &&
                                  s.padded_shape()[-1] == tt::round_up(attrs.num_groups, tt::constants::TILE_WIDTH);
        TT_FATAL(
            valid_output,
            "group_norm mean/rstd must be interleaved TILE tensors of shape {} in the input dtype ({}) on its device, "
            "got shape={} (padded {}) dtype={} layout={} memory_layout={}",
            expected_shape,
            a.dtype(),
            s.logical_shape(),
            s.padded_shape(),
            s.dtype(),
            s.layout(),
            s.memory_config().memory_layout());
    }
}

}  // namespace

bool rm_shard_sticks_padded(const Tensor& input) {
    if (input.layout() != Layout::ROW_MAJOR || !input.is_sharded() || !input.memory_config().shard_spec().has_value()) {
        return false;
    }
    const uint32_t stick_bytes = input.memory_config().shard_spec()->shape[1] * input.element_size();
    return stick_bytes % input.buffer()->alignment() != 0;
}

bool rm_shard_under_one_tile(const Tensor& input) {
    if (input.layout() != Layout::ROW_MAJOR || !input.is_sharded() || !input.memory_config().shard_spec().has_value()) {
        return false;
    }
    const auto& shape = input.memory_config().shard_spec()->shape;
    return uint64_t{shape[0]} * shape[1] < uint64_t{tt::constants::TILE_HW};
}

GroupNormParams check_support(
    const Tensor& input,
    int64_t num_groups,
    const std::optional<Tensor>& gamma,
    const std::optional<Tensor>& beta,
    double eps,
    bool in_place,
    const std::optional<MemoryConfig>& memory_config,
    bool allow_padded_sticks) {
    // (1) Structural ValueErrors.
    if (input.storage_type() != StorageType::DEVICE || !input.is_allocated()) {
        throw std::invalid_argument(fmt::format("{}: input must be an allocated device tensor", kOp));
    }
    // The planner and the CB page sizes assume 32x32 tiles.
    auto check_tile = [](std::string_view name, const Tensor& t) {
        if (t.layout() == Layout::TILE) {
            const auto& tile = t.tensor_spec().tile();
            if (tile.get_height() != tt::constants::TILE_HEIGHT || tile.get_width() != tt::constants::TILE_WIDTH) {
                throw std::invalid_argument(fmt::format(
                    "{}: {} must use {}x{} tiles, got {}x{}",
                    kOp,
                    name,
                    tt::constants::TILE_HEIGHT,
                    tt::constants::TILE_WIDTH,
                    tile.get_height(),
                    tile.get_width()));
            }
        }
    };
    check_tile("input", input);
    const auto& shape = input.logical_shape();
    if (shape.rank() != 4) {
        throw std::invalid_argument(
            fmt::format("{}: input rank must be 4 (N, 1, HW, C), got rank {}", kOp, shape.rank()));
    }
    if (shape[1] != 1) {
        throw std::invalid_argument(fmt::format("{}: input shape[1] must be 1, got shape {}", kOp, shape));
    }
    // The planner and the kernels address rows and images by the logical shape: a TILE tensor holds only the padding
    // to whole tiles, a ROW_MAJOR one none. A sharded tensor may also pad its width to the shard grid (ragged shard
    // columns), which the shard spec describes.
    auto check_padding = [](std::string_view name, const Tensor& t) {
        const auto& logical = t.logical_shape();
        const auto& padded = t.padded_shape();
        const bool tile = t.layout() == Layout::TILE;
        bool minimal = logical.rank() == padded.rank();
        const int checked_dims = static_cast<int>(logical.rank()) - (t.is_sharded() ? 1 : 0);
        for (int i = 0; minimal && i < checked_dims; ++i) {
            const bool tiled_dim = tile && i >= static_cast<int>(logical.rank()) - 2;
            const uint32_t want = tiled_dim ? tt::round_up(logical[i], tt::constants::TILE_HEIGHT) : logical[i];
            minimal = padded[i] == want;
        }
        if (!minimal) {
            throw std::invalid_argument(fmt::format(
                "{}: {} must carry only the padding of its layout (logical shape {}, padded shape {})",
                kOp,
                name,
                logical,
                padded));
        }
    };
    check_padding("input", input);
    const uint32_t N = shape[0];
    const uint32_t HW = shape[2];
    const uint32_t C = shape[3];
    if (num_groups < 1 || C % static_cast<uint64_t>(num_groups) != 0) {
        throw std::invalid_argument(fmt::format("{}: num_groups={} must be >= 1 and divide C={}", kOp, num_groups, C));
    }
    for (const auto& [name, t] :
         {std::pair<std::string_view, const std::optional<Tensor>*>{"gamma", &gamma},
          std::pair<std::string_view, const std::optional<Tensor>*>{"beta", &beta}}) {
        if (t->has_value()) {
            // Every core reads gamma and beta by address on the input's device.
            if ((*t)->storage_type() != StorageType::DEVICE || !(*t)->is_allocated() ||
                (*t)->device() != input.device()) {
                throw std::invalid_argument(
                    fmt::format("{}: {} must be an allocated tensor on the input's device", kOp, name));
            }
            // The reader takes a ROW_MAJOR affine row as one page, so all its channels must sit in one shard.
            const auto& affine_shard = (*t)->memory_config().shard_spec();
            if ((*t)->is_sharded() && (*t)->layout() == Layout::ROW_MAJOR &&
                (!affine_shard.has_value() || affine_shard->shape[1] < (*t)->logical_shape()[-1])) {
                throw std::invalid_argument(fmt::format(
                    "{}: a sharded ROW_MAJOR {} must hold all its channels in one shard; pass it interleaved",
                    kOp,
                    name));
            }
            check_tile(name, **t);
            check_padding(name, **t);
            const auto& s = (*t)->logical_shape();
            if (s.rank() != 4 || s[0] != 1 || s[1] != 1 || s[2] != 1 || s[3] != C) {
                throw std::invalid_argument(
                    fmt::format("{}: {} must have shape (1, 1, 1, {}), got {}", kOp, name, C, s));
            }
        }
    }
    const MemoryConfig& in_mc = input.memory_config();
    const bool sharded = input.is_sharded();
    const bool placed = sharded && in_mc.shard_spec().has_value();
    if (in_place && !placed) {
        throw std::invalid_argument(fmt::format("{}: inplace=True requires a sharded (L1) input", kOp));
    }
    // In place, the output is the input whatever memory_config says (native ignored it there too).
    const bool requested_out_mc = sharded && !in_place && memory_config.has_value() && *memory_config != in_mc;
    if (requested_out_mc && !same_shard_placement(in_mc, *memory_config)) {
        throw std::invalid_argument(fmt::format(
            "{}: with inplace=False, memory_config must be None, the sharded input's own memory config, or one that "
            "places every shard on the same core (same buffer type, memory layout, shard shape and core order); "
            "convert the result with ttnn.to_memory_config instead",
            kOp));
    }

    // (2) Axes.
    const auto* ref = gamma.has_value() ? &*gamma : (beta.has_value() ? &*beta : nullptr);
    if (gamma.has_value() && beta.has_value() &&
        (gamma->dtype() != beta->dtype() || gamma->layout() != beta->layout())) {
        throw UnsupportedAxisValue(fmt::format(
            "{}: gamma and beta must share dtype and layout (gamma {}/{}, beta {}/{})",
            kOp,
            gamma->dtype(),
            gamma->layout(),
            beta->dtype(),
            beta->layout()));
    }
    const DataType dtype = input.dtype();
    const bool is_tile = input.layout() == Layout::TILE;
    const char* alignment = (HW % tt::constants::TILE_HEIGHT == 0 && C % tt::constants::TILE_WIDTH == 0)
                                ? "tile_aligned"
                                : (C % tt::constants::TILE_WIDTH != 0 ? "c_non_aligned" : "hw_non_aligned");
    const TensorMemoryLayout mem_layout = in_mc.memory_layout();

    // (3) SUPPORTED, in a fixed axis order.
    if (dtype != DataType::BFLOAT16 && dtype != DataType::FLOAT32 && dtype != DataType::BFLOAT8_B) {
        refuse_axis("dtype", fmt::format("{}", dtype), "BFLOAT16, FLOAT32, BFLOAT8_B");
    }
    if (!is_tile && input.layout() != Layout::ROW_MAJOR) {
        refuse_axis("layout", fmt::format("{}", input.layout()), "TILE, ROW_MAJOR");
    }
    if (ref != nullptr) {
        const DataType adt = ref->dtype();
        if (adt != DataType::BFLOAT16 && adt != DataType::FLOAT32 && adt != DataType::BFLOAT8_B) {
            refuse_axis("affine_dtype", fmt::format("{}", adt), "BFLOAT16, FLOAT32, BFLOAT8_B, none");
        }
        if (ref->layout() != Layout::TILE && ref->layout() != Layout::ROW_MAJOR) {
            refuse_axis("affine_layout", fmt::format("{}", ref->layout()), "ROW_MAJOR, TILE, none");
        }
    }
    if (mem_layout != TensorMemoryLayout::INTERLEAVED && !is_sharded_layout(mem_layout)) {
        refuse_axis("memory_layout", fmt::format("{}", mem_layout), "INTERLEAVED, BLOCK_SHARDED, HEIGHT_SHARDED");
    }
    if (placed) {
        const auto& spec = *in_mc.shard_spec();
        const auto bbox = spec.grid.bounding_box();
        // A TILE image keeps its pad rows in the shard: ceil(HW / 32) * 32 rows each.
        const uint32_t shard_rows_per_image = is_tile ? tt::round_up(HW, tt::constants::TILE_HEIGHT) : HW;
        const std::string_view fit = shard_fit(
            N * shard_rows_per_image,
            C,
            bbox.end_coord.x - bbox.start_coord.x + 1,
            bbox.end_coord.y - bbox.start_coord.y + 1,
            spec.shape[0],
            spec.shape[1],
            mem_layout == TensorMemoryLayout::HEIGHT_SHARDED,
            spec.orientation == ShardOrientation::COL_MAJOR);
        if (fit != "even" && fit != "ragged") {
            refuse_axis("shard_fit", fmt::format("'{}'", fit), "none, even, ragged");
        }
    }
    // out_mem: on an interleaved input, an interleaved DRAM / L1 config (the entry reshards the result for a sharded
    // one); anything else is no cell.
    bool out_l1 = false;
    if (!sharded && memory_config.has_value()) {
        const bool interleaved = memory_config->memory_layout() == TensorMemoryLayout::INTERLEAVED;
        out_l1 = interleaved && memory_config->buffer_type() == BufferType::L1;
        if (!out_l1 && !(interleaved && memory_config->buffer_type() == BufferType::DRAM)) {
            refuse_axis(
                "out_mem",
                fmt::format("{} {}", memory_config->buffer_type(), memory_config->memory_layout()),
                "default, DRAM_INTERLEAVED, L1_INTERLEAVED (ttnn.group_norm also takes a sharded config)");
        }
    }
    // The output's config, referenced rather than copied and reassigned: for a sharded input the requested one (placed
    // as the input, checked above) or the input's own, else DRAM or L1 interleaved. The attributes below take their one
    // copy of it.
    const MemoryConfig& out_mc =
        sharded ? (requested_out_mc ? *memory_config : in_mc) : interleaved_output_config(out_l1);

    // (4) EXCLUSIONS (the sharded cells), in list order.
    if (is_sharded_layout(mem_layout)) {
        const bool block = mem_layout == TensorMemoryLayout::BLOCK_SHARDED;
        const auto aff_dtype = ref != nullptr ? std::optional<DataType>(ref->dtype()) : std::nullopt;
        const bool aff_tile = ref != nullptr && ref->layout() == Layout::TILE;
        // The message is formatted only when a cell refuses: a call that passes formats nothing.
        auto excluded = [&](std::string_view cell) {
            throw ExcludedCell(
                fmt::format("{}: unsupported combination: {{'memory_layout': {}, {}}}", kOp, mem_layout, cell));
        };
        if (block) {
            if (aff_tile) {
                excluded("'affine_layout': TILE");
            }
            if (dtype == DataType::BFLOAT8_B) {
                excluded("'dtype': BFLOAT8_B");
            }
            if (aff_dtype == DataType::BFLOAT8_B) {
                excluded("'affine_dtype': BFLOAT8_B");
            }
        } else {
            if (dtype == DataType::BFLOAT8_B) {
                excluded("'dtype': BFLOAT8_B");
            }
            if (aff_dtype == DataType::BFLOAT8_B) {
                excluded("'affine_dtype': BFLOAT8_B");
            }
            if (aff_tile) {
                excluded("'affine_layout': TILE");
            }
        }
        // TILE shards exclude an image's pad rows in compute (GN_PAD_HR); ROW_MAJOR shards are not verified there.
        if (std::string_view(alignment) == "hw_non_aligned" && !is_tile) {
            excluded("'alignment': 'hw_non_aligned', 'layout': ROW_MAJOR");
        }
        // C % 32 != 0 runs on ROW_MAJOR shards: compute tilizes lcm(sw, 32) / sw consecutive sticks as one tile row.
        // TILE shards and HW % 32 != 0 images stay refused.
        if (std::string_view(alignment) == "c_non_aligned" &&
            (is_tile || HW % tt::constants::TILE_HEIGHT != 0 || !placed)) {
            excluded("'alignment': 'c_non_aligned'");
        }
        if (!allow_padded_sticks && rm_shard_sticks_padded(input)) {
            throw ExcludedCell(fmt::format(
                "{}: unsupported combination: {{'memory_layout': {}, 'layout': ROW_MAJOR}}: a shard stick of {} "
                "channels is {} B, not a multiple of the {} B L1 alignment, so the shard's sticks are padded and not "
                "contiguous",
                kOp,
                mem_layout,
                in_mc.shard_spec()->shape[1],
                in_mc.shard_spec()->shape[1] * input.element_size(),
                input.buffer()->alignment()));
        }
    }

    return GroupNormParams{
        .num_groups = static_cast<uint32_t>(num_groups),
        .eps = eps,
        .in_place = in_place,
        .output_memory_config = out_mc,
        .out_l1 = out_l1,
    };
}

GroupNormDeviceOperation::program_factory_t GroupNormDeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {
    return GroupNormProgramFactory{};
}

void GroupNormDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    // The entry checked the support contract and the key solved the plan (PlanNotImplemented there).
    TT_FATAL(!attrs.in_place || t.input.is_sharded(), "{}: inplace=True requires a sharded (L1) input", kOp);
    validate_output(attrs, t);
    validate_stats(attrs, t);
    validate_no_alias(t);
}

void GroupNormDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& t) {
    validate_output_placement(t);
    validate_stats_placement(t);
    validate_no_alias(t);
}

ttsl::hash::hash_t GroupNormDeviceOperation::compute_program_hash(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    // The plan is solved against the free L1 the entry measured; the key holds the plan, never the budget (l1_budget,
    // footprint and K_max are left out: they change no program). eps is left out too: override_runtime_arguments
    // re-applies it (compute's common eps_bits).
    const planner::Plan p = planner::solve_plan(plan_inputs(attrs, t));
    auto hash = tt::tt_metal::operation::hash_operation<GroupNormDeviceOperation>(
        attrs.num_groups,
        attrs.in_place,
        attrs.output_memory_config,
        attrs.out_l1,
        t.input.tensor_spec(),
        t.gamma.has_value(),
        t.beta.has_value(),
        t.mean.has_value(),
        t.rstd.has_value());
    // Specs, not addresses: a tensor binding fixes its accessor layout (buffer type, page size) at compile time.
    for (const auto* opt : {&t.gamma, &t.beta, &t.mean, &t.rstd}) {
        if (opt->has_value()) {
            hash = ttsl::hash::hash_objects(hash, (*opt)->tensor_spec());
        }
    }
    hash = ttsl::hash::hash_objects(
        hash, p.N, p.HW, p.C, p.G, p.Ht, p.Wt, p.Cg, p.span_tiles, p.gps, p.S, p.gx, p.W, p.G_core, p.U, p.P, p.cpi);
    hash = ttsl::hash::hash_objects(
        hash,
        p.h,
        p.T,
        p.R,
        p.rows_core_max,
        p.B_max,
        p.K_alloc,
        p.stream,
        p.is_rm,
        p.has_gamma,
        p.has_beta,
        p.gamma_one,
        p.grid_x,
        p.grid_y,
        p.out_writer_chunks,
        p.out_l1,
        p.sharded,
        p.in_place);
    hash = ttsl::hash::hash_objects(
        hash,
        p.map_period,
        p.vc_last,
        p.NU,
        p.NSEG,
        p.ops_path,
        p.stage_pages,
        p.col_mask,
        p.mcast_row_major,
        p.ring_pages,
        p.pilot_cols,
        p.gather_rows,
        p.exact_moments,
        p.sfpu_shift,
        p.in_depth,
        p.map_aliased,
        p.stats);
    return hash;
}

GroupNormDeviceOperation::spec_return_value_t GroupNormDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    if (attrs.in_place) {
        return t.input.tensor_spec();
    }
    // The output: the input's shape and dtype, the input's layout when sharded, else TILE.
    const Layout layout = t.input.is_sharded() ? t.input.layout() : Layout::TILE;
    return TensorSpec(
        t.input.logical_shape(), TensorLayout(t.input.dtype(), PageConfig(layout), attrs.output_memory_config));
}

GroupNormDeviceOperation::tensor_return_value_t GroupNormDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    if (attrs.in_place) {
        return t.input;
    }
    if (t.output.has_value()) {
        return *t.output;
    }
    return create_device_tensor(compute_output_specs(attrs, t), t.input.device());
}

bool program_cached(const GroupNormParams& attrs, const GroupNormInputs& t) {
    using Adapter = ttnn::device_operation::MeshDeviceOperationAdapter<GroupNormDeviceOperation>;
    auto* mesh_device = t.input.device();
    auto& cache = mesh_device->get_program_cache();
    if (!cache.is_enabled()) {
        return false;
    }
    try {
        return cache.contains(
            ttnn::device_operation::detail::compute_program_cache_key<Adapter>(attrs, t, mesh_device));
    } catch (const PlanNotImplemented&) {
        return false;
    }
}

bool plan_fits_free_l1(const GroupNormParams& attrs, const GroupNormInputs& t) {
    const std::optional<planner::Plan> plan = planner::try_solve_plan(plan_inputs(attrs, t));
    return plan.has_value() && planner::plan_need(attrs.l1_budget, *plan) <= l1_budget_before_output(t.input);
}

}  // namespace ttnn::operations::normalization::group_norm

namespace ttnn::prim {

Tensor group_norm(
    const Tensor& input,
    const std::optional<Tensor>& gamma,
    const std::optional<Tensor>& beta,
    const std::optional<Tensor>& output,
    const ttnn::operations::normalization::group_norm::GroupNormParams& params,
    const std::optional<Tensor>& mean,
    const std::optional<Tensor>& rstd) {
    using OperationType = ttnn::operations::normalization::group_norm::GroupNormDeviceOperation;
    // The plan is solved before the output is allocated, so the L1 budget never counts the output's own
    // buffer (the planner takes the output's bytes off the budget itself). The entry measured params.l1_budget before
    // this point; the output is allocated here, from compute_output_specs, so it needs no check. A given output is
    // checked here, before the key solves the plan, so a plan that cannot fit beside it never refuses first.
    std::optional<Tensor> out = output;
    if (out.has_value()) {
        ttnn::operations::normalization::group_norm::validate_output(
            params,
            OperationType::tensor_args_t{
                .input = input, .gamma = gamma, .beta = beta, .output = output, .mean = mean, .rstd = rstd});
    } else if (!params.in_place) {
        out = OperationType::create_output_tensors(
            params,
            OperationType::tensor_args_t{
                .input = input, .gamma = gamma, .beta = beta, .output = output, .mean = mean, .rstd = rstd});
    }
    return ttnn::device_operation::launch<OperationType>(
        params,
        OperationType::tensor_args_t{
            .input = input, .gamma = gamma, .beta = beta, .output = out, .mean = mean, .rstd = rstd});
}

}  // namespace ttnn::prim
