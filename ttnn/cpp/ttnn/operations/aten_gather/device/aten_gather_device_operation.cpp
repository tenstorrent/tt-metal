// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_gather_device_operation.hpp"

#include <stdexcept>
#include <utility>
#include <variant>

#include <fmt/format.h>

#include <tt-metalium/tensor/tensor_types.hpp>

#include "aten_gather_planner.hpp"
#include "ttnn/tensor/tensor_utils.hpp"

namespace ttnn::operations::aten_gather {

using namespace tt::tt_metal;

namespace {

// A contract violation is a ValueError (std::invalid_argument). The message is formatted only when the check fails:
// the public entry runs these checks on every call, so a call that passes them builds no string.
template <typename... Args>
void refuse_contract(bool ok, fmt::format_string<Args...> message, Args&&... args) {
    if (!ok) {
        throw std::invalid_argument(fmt::format(message, std::forward<Args>(args)...));
    }
}

ttsl::SmallVector<uint32_t> gather_output_dims(const AtenGatherParams& attrs, const Tensor& x, const Tensor& index) {
    const auto& xs = x.logical_shape();
    const auto& is = index.logical_shape();
    ttsl::SmallVector<uint32_t> dims;
    if (attrs.mode == GatherMode::Embedding) {
        for (uint32_t k = 0; k < is.rank(); ++k) {
            dims.push_back(is[k]);
        }
        dims.push_back(xs[-1]);
    } else if (attrs.mode == GatherMode::IndexSelect) {
        for (uint32_t k = 0; k < xs.rank(); ++k) {
            dims.push_back(k == attrs.dim ? is[0] : xs[k]);
        }
    } else {
        for (uint32_t k = 0; k < is.rank(); ++k) {
            dims.push_back(is[k]);
        }
    }
    return dims;
}

}  // namespace

AtenGatherParams check_support(
    const Tensor& x,
    int32_t dim,
    const Tensor& index,
    const std::string& mode,
    const std::optional<MemoryConfig>& memory_config) {
    GatherMode gather_mode = GatherMode::Gather;
    if (mode == "gather") {
        gather_mode = GatherMode::Gather;
    } else if (mode == "index_select") {
        gather_mode = GatherMode::IndexSelect;
    } else if (mode == "embedding") {
        gather_mode = GatherMode::Embedding;
    } else {
        throw std::invalid_argument(
            fmt::format("aten_gather: mode must be one of ('gather', 'index_select', 'embedding'), got '{}'", mode));
    }
    const DataType xd = x.dtype();
    refuse_contract(
        xd == DataType::BFLOAT16 || xd == DataType::FLOAT32 || xd == DataType::INT32,
        "aten_gather: x must be held in bfloat16, float32 or int32, got {}",
        xd);
    refuse_contract(
        index.dtype() == DataType::INT32, "aten_gather: index must be held in int32, got {}", index.dtype());
    refuse_contract(is_device_tensor(x) && is_device_tensor(index), "aten_gather: x and index must be on device");
    const auto& xs = x.logical_shape();
    const auto& is = index.logical_shape();
    const auto rank = static_cast<int32_t>(xs.rank());
    refuse_contract(
        rank != 0 && rank <= static_cast<int32_t>(planner::MAX_RANK),
        "aten_gather: x must have rank 1..{}, got {}",
        planner::MAX_RANK,
        rank);
    refuse_contract(is.rank() != 0, "aten_gather: index must have rank >= 1");
    bool any_zero = false;
    for (uint32_t k = 0; k < xs.rank(); ++k) {
        any_zero = any_zero || xs[k] == 0;
    }
    for (uint32_t k = 0; k < is.rank(); ++k) {
        any_zero = any_zero || is[k] == 0;
    }
    refuse_contract(!any_zero, "aten_gather: x {} and index {} must have no dim of size 0", xs, is);
    refuse_contract(
        -rank <= dim && dim < rank, "aten_gather: dim {} outside [{}, {}) for x of rank {}", dim, -rank, rank, rank);
    const auto d = static_cast<uint32_t>(dim < 0 ? dim + rank : dim);
    if (gather_mode == GatherMode::Gather) {
        refuse_contract(
            static_cast<int32_t>(is.rank()) == rank,
            "aten_gather: gather index of rank {} for x of rank {}",
            is.rank(),
            rank);
        for (uint32_t k = 0; k < xs.rank(); ++k) {
            refuse_contract(
                k == d || is[k] <= xs[k],
                "aten_gather: gather index {} larger than x {} along dim {} (dim is {})",
                is,
                xs,
                k,
                d);
        }
    } else if (gather_mode == GatherMode::IndexSelect) {
        refuse_contract(is.rank() == 1, "aten_gather: index_select index must be 1-D, got shape {}", is);
    } else {
        refuse_contract(rank == 2, "aten_gather: embedding table must be 2-D, got shape {}", xs);
        refuse_contract(d == 0, "aten_gather: embedding dim must be 0 (or -2), got {}", dim);
    }
    refuse_contract(
        !x.memory_config().is_sharded() && !index.memory_config().is_sharded(),
        "aten_gather: x and index must be interleaved, not sharded");
    if (memory_config.has_value()) {
        refuse_contract(
            !memory_config->is_sharded(), "aten_gather: the output memory_config must be interleaved, not sharded");
    }

    // SUPPORTED: dtype is already the contract's set; the layout axis (index's layout when x is tiled, else x's).
    const Layout layout = x.layout() == Layout::TILE ? index.layout() : x.layout();
    if (layout != Layout::TILE) {
        throw UnsupportedAxisValue(fmt::format("aten_gather: layout={} not in SUPPORTED [Layout.TILE]", layout));
    }

    // select_variant's resident budget (throws SupportRefusal).
    planner::select_variant(gather_mode, xs, is, d, datum_size(datatype_to_dataformat_converter(xd)));

    return AtenGatherParams{
        .mode = gather_mode,
        .dim = d,
        .output_memory_config = memory_config.has_value() ? *memory_config : ttnn::DRAM_MEMORY_CONFIG,
    };
}

TensorSpec aten_gather_output_spec(const AtenGatherParams& attrs, const Tensor& x, const Tensor& index) {
    return TensorSpec(
        ttnn::Shape(gather_output_dims(attrs, x, index)),
        TensorLayout(x.dtype(), PageConfig(Layout::TILE), attrs.output_memory_config));
}

AtenGatherDeviceOperation::program_factory_t AtenGatherDeviceOperation::select_program_factory(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    // The framework calls this on a program-cache hit too (and keeps the cached alternative), so the
    // choice comes from integers alone, never from the planner; a miss's create_descriptor checks the plan agrees.
    const planner::RealizationChoice choice = planner::choose_realization(attrs, t.x, t.index);
    switch (choice.realization) {
        case planner::Realization::RowGatherSpan:
            if (choice.split_read_nocs) {
                return RowGatherSpanSplitProgramFactory{};
            }
            return RowGatherSpanProgramFactory{};
        case planner::Realization::RowGatherColumn: return RowGatherColumnProgramFactory{};
        case planner::Realization::TileGather: return TileGatherProgramFactory{};
        case planner::Realization::ColSelect: return ColSelectProgramFactory{};
        case planner::Realization::GatherStaged: return GatherStagedProgramFactory{};
        case planner::Realization::GatherDirect: return GatherDirectProgramFactory{};
    }
    TT_THROW("aten_gather: unknown realization");
}

void AtenGatherDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    TT_FATAL(t.output.has_value(), "aten_gather: the output tensor is resolved by the public entry");
    const Tensor& output = *t.output;
    const TensorSpec expected = compute_output_specs(attrs, t);
    TT_FATAL(
        output.logical_shape() == expected.logical_shape(),
        "aten_gather: output_tensor shape {} does not match {}",
        output.logical_shape(),
        expected.logical_shape());
    TT_FATAL(
        output.dtype() == expected.data_type(),
        "aten_gather: output_tensor dtype {} does not match {}",
        output.dtype(),
        expected.data_type());
    TT_FATAL(
        output.layout() == expected.layout(),
        "aten_gather: output_tensor layout {} does not match {}",
        output.layout(),
        expected.layout());
    TT_FATAL(
        output.memory_config() == expected.memory_config(),
        "aten_gather: output_tensor memory_config {} does not match {}",
        output.memory_config(),
        expected.memory_config());
    TT_FATAL(
        output.tensor_spec() == expected,
        "aten_gather: output_tensor spec {} does not match {}",
        output.tensor_spec(),
        expected);
    TT_FATAL(output.device() == t.x.device(), "aten_gather: output_tensor must be on x's device");
    // In place is refused: every core reads x tiles (and index tiles) that other cores' output writes could cover.
    for (const Tensor* input : {&t.x, &t.index}) {
        const Buffer* in = input->buffer();
        const Buffer* out = output.buffer();
        TT_FATAL(
            in != out && !(in->buffer_type() == out->buffer_type() &&
                           in->address() == out->address()),  // smuggled-rta-ok: aliasing check, no runtime arg
            "aten_gather: output_tensor must not share memory with x or index (in place is not supported)");
    }
}

AtenGatherDeviceOperation::spec_return_value_t AtenGatherDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    return aten_gather_output_spec(attrs, t.x, t.index);
}

AtenGatherDeviceOperation::tensor_return_value_t AtenGatherDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    if (t.output.has_value()) {
        return *t.output;
    }
    return create_device_tensor(compute_output_specs(attrs, t), t.x.device());
}

}  // namespace ttnn::operations::aten_gather

namespace ttnn::prim {

Tensor aten_gather(
    const Tensor& x,
    const Tensor& index,
    const std::optional<Tensor>& output,
    const ttnn::operations::aten_gather::AtenGatherParams& params) {
    using OperationType = ttnn::operations::aten_gather::AtenGatherDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        params, OperationType::tensor_args_t{.x = x, .index = index, .output = output});
}

}  // namespace ttnn::prim
