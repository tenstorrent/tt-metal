// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "groupnorm_sc_N_1_HW_C_b_device_operation.hpp"

#include <stdexcept>
#include <string>
#include <string_view>

#include <fmt/format.h>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/math.hpp>

#include "ttnn/tensor/tensor_utils.hpp"

namespace ttnn::operations::groupnorm_sc_N_1_HW_C_b {

using namespace tt::tt_metal;

namespace {

constexpr std::string_view kOp = "groupnorm_sc_N_1_HW_C_b";

void refuse_axis(std::string_view axis, std::string_view value, std::string_view allowed) {
    throw UnsupportedAxisValue(fmt::format("{}: {}={} not in SUPPORTED [{}]", kOp, axis, value, allowed));
}

bool is_sharded_layout(TensorMemoryLayout layout) {
    return layout == TensorMemoryLayout::BLOCK_SHARDED || layout == TensorMemoryLayout::HEIGHT_SHARDED;
}

// An interleaved input's output config: L1 interleaved when the caller asked for it, else DRAM interleaved.
const MemoryConfig& interleaved_output_config(bool out_l1) {
    return out_l1 ? ttnn::L1_MEMORY_CONFIG : ttnn::DRAM_MEMORY_CONFIG;
}

// Python tag_shard_fit on the shard grid's bounding box: "none", "even", "ragged", "illegal" or "sparse".
std::string_view shard_fit(
    uint32_t rows, uint32_t C, uint32_t grid_x, uint32_t grid_y, bool tile, bool height, bool col_major) {
    const uint32_t hg = tile ? tt::constants::TILE_HEIGHT : 1u;
    const uint32_t wg = tile ? tt::constants::TILE_WIDTH : 8u;
    if (height) {
        const uint64_t n = uint64_t{grid_x} * grid_y;
        const uint64_t sh = tt::round_up(tt::div_up(uint64_t{rows}, n), uint64_t{hg});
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
    const uint64_t sh = tt::round_up(tt::div_up(uint64_t{rows}, uint64_t{gy}), uint64_t{hg});
    const uint64_t sw = tt::round_up(tt::div_up(uint64_t{C}, uint64_t{gx}), uint64_t{wg});
    if ((gy - 1) * sh >= rows || (gx - 1) * sw >= C) {
        return "illegal";
    }
    return (sh * gy == rows && sw * gx == C) ? "even" : "ragged";
}

void validate_output(const GroupnormScN1HwCbParams& attrs, const GroupnormScN1HwCbInputs& t) {
    if (!t.output.has_value()) {
        return;
    }
    const Tensor& out = *t.output;
    const TensorSpec expected = GroupnormScN1HwCbDeviceOperation::compute_output_specs(attrs, t);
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
// re-reads its input, so a shared buffer could be overwritten before it is read (in_place=True is the safe route).
// gamma and beta are read by every core while others write their output, so sharing memory with them is refused too.
void validate_no_alias(const GroupnormScN1HwCbInputs& t) {
    if (!t.output.has_value()) {
        return;
    }
    const Buffer& out = *t.output->buffer();
    TT_FATAL(
        !shares_memory(out, *t.input.buffer()),
        "{}: output_tensor must not share the input's memory (use in_place=True on a sharded input)",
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

}  // namespace

GroupnormScN1HwCbParams check_support(
    const Tensor& input,
    int64_t num_groups,
    const std::optional<Tensor>& gamma,
    const std::optional<Tensor>& beta,
    double eps,
    bool in_place,
    const std::optional<MemoryConfig>& memory_config) {
    // (1) Structural ValueErrors, in the Python's order.
    const auto& shape = input.logical_shape();
    if (shape.rank() != 4) {
        throw std::invalid_argument(
            fmt::format("{}: input rank must be 4 (N, 1, HW, C), got rank {}", kOp, shape.rank()));
    }
    if (shape[1] != 1) {
        throw std::invalid_argument(fmt::format("{}: input shape[1] must be 1, got shape {}", kOp, shape));
    }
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
            const auto& s = (*t)->logical_shape();
            if (s.rank() != 4 || s[0] != 1 || s[1] != 1 || s[2] != 1 || s[3] != C) {
                throw std::invalid_argument(
                    fmt::format("{}: {} must have shape (1, 1, 1, {}), got {}", kOp, name, C, s));
            }
        }
    }
    if (!(eps > 0)) {
        throw std::invalid_argument(fmt::format("{}: eps must be > 0, got {}", kOp, eps));
    }
    const MemoryConfig& in_mc = input.memory_config();
    const bool sharded = input.is_sharded();
    const bool placed = sharded && in_mc.shard_spec().has_value();
    if (in_place && !placed) {
        throw std::invalid_argument(fmt::format("{}: in_place=True requires a sharded (L1) input", kOp));
    }
    if (sharded && memory_config.has_value() && *memory_config != in_mc) {
        throw std::invalid_argument(fmt::format(
            "{}: memory_config must be None or the sharded input's own memory config (the output keeps the input's "
            "shard spec{})",
            kOp,
            in_place ? "; in_place=True writes the input itself" : ""));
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

    // (3) SUPPORTED, in dict order.
    if (dtype != DataType::BFLOAT16 && dtype != DataType::FLOAT32 && dtype != DataType::BFLOAT8_B) {
        refuse_axis("dtype", fmt::format("{}", dtype), "BFLOAT16, FLOAT32, BFLOAT8_B");
    }
    if (!is_tile && input.layout() != Layout::ROW_MAJOR) {
        refuse_axis("layout", fmt::format("{}", input.layout()), "TILE, ROW_MAJOR");
    }
    if (!gamma.has_value() && beta.has_value()) {
        refuse_axis("affine", "'beta_only'", "gamma_beta, gamma_only, no_affine");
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
        const std::string_view fit = shard_fit(
            N * HW,
            C,
            bbox.end_coord.x - bbox.start_coord.x + 1,
            bbox.end_coord.y - bbox.start_coord.y + 1,
            is_tile,
            mem_layout == TensorMemoryLayout::HEIGHT_SHARDED,
            spec.orientation == ShardOrientation::COL_MAJOR);
        if (fit != "even" && fit != "ragged") {
            refuse_axis("shard_fit", fmt::format("'{}'", fit), "none, even, ragged");
        }
    }
    // out_mem: on an interleaved input, an interleaved DRAM / L1 config; anything else is no cell.
    bool out_l1 = false;
    if (!sharded && memory_config.has_value()) {
        const bool interleaved = memory_config->memory_layout() == TensorMemoryLayout::INTERLEAVED;
        out_l1 = interleaved && memory_config->buffer_type() == BufferType::L1;
        if (!out_l1 && !(interleaved && memory_config->buffer_type() == BufferType::DRAM)) {
            refuse_axis("out_mem", "the requested memory_config", "default, L1_INTERLEAVED");
        }
    }
    // The output's config, referenced rather than copied and reassigned: the sharded input's own, else DRAM or L1
    // interleaved. The attributes below take their one copy of it.
    const MemoryConfig& out_mc = sharded ? in_mc : interleaved_output_config(out_l1);

    // (4) EXCLUSIONS (the sharded cells), in list order.
    if (is_sharded_layout(mem_layout)) {
        const bool block = mem_layout == TensorMemoryLayout::BLOCK_SHARDED;
        const auto aff_dtype = ref != nullptr ? std::optional<DataType>(ref->dtype()) : std::nullopt;
        const bool aff_tile = ref != nullptr && ref->layout() == Layout::TILE;
        // The message is formatted only when a cell refuses: a call that passes formats nothing.
        auto excluded = [&](std::string_view cell) {
            throw ExcludedCell(fmt::format(
                "{}: unsupported combination (refinement candidate): {{'memory_layout': {}, {}}}",
                kOp,
                mem_layout,
                cell));
        };
        const auto check_dtype = [&] {
            if (dtype == DataType::FLOAT32) {
                excluded("'dtype': FLOAT32");
            }
        };
        if (block) {
            check_dtype();
            if (aff_dtype == DataType::FLOAT32) {
                excluded("'affine_dtype': FLOAT32");
            }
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
            check_dtype();
            if (dtype == DataType::BFLOAT8_B) {
                excluded("'dtype': BFLOAT8_B");
            }
            if (aff_dtype == DataType::FLOAT32) {
                excluded("'affine_dtype': FLOAT32");
            }
            if (aff_dtype == DataType::BFLOAT8_B) {
                excluded("'affine_dtype': BFLOAT8_B");
            }
            if (aff_tile) {
                excluded("'affine_layout': TILE");
            }
        }
        if (std::string_view(alignment) == "hw_non_aligned") {
            excluded("'alignment': 'hw_non_aligned'");
        }
        if (std::string_view(alignment) == "c_non_aligned") {
            excluded("'alignment': 'c_non_aligned'");
        }
    }

    return GroupnormScN1HwCbParams{
        .num_groups = static_cast<uint32_t>(num_groups),
        .eps = eps,
        .in_place = in_place,
        .output_memory_config = out_mc,
        .out_l1 = out_l1,
        .tuning = current_tuning(),
    };
}

GroupnormScN1HwCbDeviceOperation::program_factory_t GroupnormScN1HwCbDeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {
    return GroupnormScN1HwCbMeshWorkloadFactory{};
}

void GroupnormScN1HwCbDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    // The entry checked the support contract and the key solved the plan (PlanNotImplemented there).
    TT_FATAL(!attrs.in_place || t.input.is_sharded(), "{}: in_place=True requires a sharded (L1) input", kOp);
    validate_output(attrs, t);
    validate_no_alias(t);
}

void GroupnormScN1HwCbDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& t) {
    validate_no_alias(t);
}

ttsl::hash::hash_t GroupnormScN1HwCbDeviceOperation::compute_program_hash(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    // The plan is solved against the free L1 the entry measured; the key holds the plan, never the budget (l1_budget,
    // footprint and K_max are left out: they change no program). eps is left out too: override_runtime_arguments
    // re-applies it (compute EPS_BITS). The tuning overrides reach the program only through the plan.
    const planner::Plan& p = planner::solve_plan(plan_inputs(attrs, t));
    auto hash = tt::tt_metal::operation::hash_operation<GroupnormScN1HwCbDeviceOperation>(
        attrs.num_groups,
        attrs.in_place,
        attrs.output_memory_config,
        attrs.out_l1,
        t.input.tensor_spec(),
        t.gamma.has_value(),
        t.beta.has_value());
    if (t.gamma.has_value()) {
        hash = ttsl::hash::hash_objects(hash, t.gamma->tensor_spec());
    }
    if (t.beta.has_value()) {
        hash = ttsl::hash::hash_objects(hash, t.beta->tensor_spec());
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
        p.chunk_zones);
    return hash;
}

GroupnormScN1HwCbDeviceOperation::spec_return_value_t GroupnormScN1HwCbDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    if (attrs.in_place) {
        return t.input.tensor_spec();
    }
    // As the Python allocated it: the input's shape and dtype, the input's layout when sharded, else TILE.
    const Layout layout = t.input.is_sharded() ? t.input.layout() : Layout::TILE;
    return TensorSpec(
        t.input.logical_shape(), TensorLayout(t.input.dtype(), PageConfig(layout), attrs.output_memory_config));
}

GroupnormScN1HwCbDeviceOperation::tensor_return_value_t GroupnormScN1HwCbDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    if (attrs.in_place) {
        return t.input;
    }
    if (t.output.has_value()) {
        return *t.output;
    }
    return create_device_tensor(compute_output_specs(attrs, t), t.input.device());
}

}  // namespace ttnn::operations::groupnorm_sc_N_1_HW_C_b

namespace ttnn::prim {

Tensor groupnorm_sc_N_1_HW_C_b(
    const Tensor& input,
    const std::optional<Tensor>& gamma,
    const std::optional<Tensor>& beta,
    const std::optional<Tensor>& output,
    const ttnn::operations::groupnorm_sc_N_1_HW_C_b::GroupnormScN1HwCbParams& params) {
    using OperationType = ttnn::operations::groupnorm_sc_N_1_HW_C_b::GroupnormScN1HwCbDeviceOperation;
    // The Python solved the plan before it allocated the output, so the L1 budget never counted the output's own
    // buffer (the planner takes the output's bytes off the budget itself). The entry measured params.l1_budget before
    // this point; the output is allocated here, from compute_output_specs, so it needs no check. A given output is
    // checked here, before the key solves the plan, so a plan that cannot fit beside it never refuses first.
    std::optional<Tensor> out = output;
    if (out.has_value()) {
        ttnn::operations::groupnorm_sc_N_1_HW_C_b::validate_output(
            params, OperationType::tensor_args_t{.input = input, .gamma = gamma, .beta = beta, .output = output});
    } else if (!params.in_place) {
        out = OperationType::create_output_tensors(
            params, OperationType::tensor_args_t{.input = input, .gamma = gamma, .beta = beta, .output = output});
    }
    return ttnn::device_operation::launch<OperationType>(
        params, OperationType::tensor_args_t{.input = input, .gamma = gamma, .beta = beta, .output = out});
}

}  // namespace ttnn::prim
