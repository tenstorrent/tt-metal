// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "flat_expert_backend.hpp"

#include <fmt/format.h>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt_stl/assert.hpp>
#include <tt_stl/optional_reference.hpp>

#include "routed_experts_combine_device_operation_types.hpp"
#include "ttnn/operations/experimental/moe_block/common/moe_block_config.hpp"
#include "ttnn/operations/experimental/moe_block/common/moe_block_resources.hpp"
#include "ttnn/operations/experimental/moe_block/flat_routed_expert/device/flat_program.hpp"

namespace ttnn::operations::experimental::moe_block::routed_experts_combine {

namespace fre = flat_routed_expert;
using tt::tt_metal::CoreCoord;

FlatExpertBackend::FlatExpertBackend(
    MoEBlockResources& resources,
    tt::tt_metal::distributed::MeshDevice& mesh_device,
    uint32_t max_tokens_per_expert,
    const fre::FlatLayoutOptions& layout) :
    requested_layout_(layout) {
    const auto& dims = resources.dims();
    const uint32_t N = resources.topology().num_chips();
    TT_FATAL(dims.num_experts % N == 0, "routed_experts_combine: {} experts over {} chips", dims.num_experts, N);
    config_ = fre::make_flat_routed_expert_config(
        dims.routed_width(),
        dims.routed_expert_hidden_dim,
        dims.num_experts / N,
        dims.num_experts,
        max_tokens_per_expert,
        resources.dtypes().routed_weights == DataType::BFLOAT8_B,
        1,
        layout);
    config_.activation = routed_activation_code(dims.routed_expert_activation);  // (the model's, from the resources)
    config_.down_fp32 = true;
    plan_ = fre::flat_routed_expert_plan(mesh_device, config_);
}

std::vector<CoreCoord> FlatExpertBackend::cores() const {
    const auto cs = plan_->arena_cores();
    return {cs.begin(), cs.end()};
}

uint32_t FlatExpertBackend::static_l1_bytes() const { return plan_->static_l1_bytes; }

uint32_t FlatExpertBackend::arena_bytes() const { return plan_->arena_tiles * 2048; }

bool FlatExpertBackend::fit_arena(tt::tt_metal::distributed::MeshDevice& mesh_device, uint32_t arena_bytes) {
    if (requested_layout_.arena_bytes > 0) {
        return false;  // (a caller's own budget is kept: the combine checks it)
    }
    config_.layout.arena_bytes = static_cast<int32_t>(arena_bytes);
    plan_ = fre::flat_routed_expert_plan(mesh_device, config_);
    return true;
}

std::vector<BackendFreeL1> FlatExpertBackend::free_l1(uint32_t arena_end) const {
    std::vector<BackendFreeL1> out;
    for (auto& f : plan_->free_l1(arena_end)) {
        out.push_back({{f.cores.begin(), f.cores.end()}, std::move(f.spans)});
    }
    return out;
}

std::vector<uint32_t> FlatExpertBackend::arena_layout() const {
    const auto& p = *plan_;
    return {
        p.schedule_page_offset,
        p.dynamic_counts_offset,
        p.gate_up_arena_bytes,
        p.relay_landing_offset,
        p.relay_arena_bytes,
        p.arena_tiles};
}

std::shared_ptr<const ExpertBackend> FlatExpertBackend::with_combine(MoEBlockResources& resources) const {
    auto out = std::shared_ptr<FlatExpertBackend>(new FlatExpertBackend(*this));
    out->resources_ = fre::ensure_flat_routed_expert_resources(resources, config_);
    out->config_ = fre::with_combine_overlap(config_, *out->resources_->plan, true);
    out->plan_ = fre::flat_routed_expert_plan(resources.mesh_device(), out->config_);
    return out;
}

std::vector<CoreCoord> FlatExpertBackend::y_writers() const {
    // (with_combine: the writers of the plan its resources were made for)
    return fre::flat_y_writers(resources_ ? *resources_->plan : *plan_);
}

uint32_t FlatExpertBackend::num_sources() const { return static_cast<uint32_t>(fre::FlatAddr::Count); }

std::vector<uint32_t> FlatExpertBackend::source_addresses(const RoutedExpertsCombineInputs& t) const {
    const auto a = fre::flat_source_addresses(t.flat);
    return {a.begin(), a.end()};
}

BackendProgramHandles FlatExpertBackend::add_program(
    tt::tt_metal::ProgramDescriptor& program,
    tt::tt_metal::distributed::MeshDevice& mesh_device,
    const RoutedExpertsCombineInputs& t) const {
    auto f = fre::add_flat_routed_expert_program(
        program,
        mesh_device,
        config_,
        *plan_,
        t.flat,
        config_.y_l1 ? ttsl::optional_reference<const tt::tt_metal::MeshTensor>(t.table.mesh_tensor()) : std::nullopt);
    BackendProgramHandles h;
    h.patches.reserve(f.patches.size());
    for (const auto& pa : f.patches) {
        h.patches.push_back({pa.kernel, pa.core, pa.index, static_cast<uint32_t>(pa.src), pa.offset});
    }
    h.y_writers = std::move(f.y_writers);
    h.y_widx_arg = f.y_widx_arg;
    h.y_report_arg = f.y_report_arg;
    return h;
}

void FlatExpertBackend::set_report(
    tt::tt_metal::ProgramDescriptor& program, const BackendProgramHandles& handles, const HandoffReport& report) const {
    fre::FlatProgramHandles f;
    f.y_writers = handles.y_writers;
    f.y_widx_arg = handles.y_widx_arg;
    f.y_report_arg = handles.y_report_arg;
    fre::set_flat_combine_report(
        program,
        f,
        config_,
        fre::FlatCombineReport{
            .collector = report.collector, .counts_addr = report.counts_addr, .l1_args = report.l1_args});
}

void FlatExpertBackend::check_inputs(const RoutedExpertsCombineInputs& /*t*/) const {
    TT_FATAL(plan_ != nullptr, "routed_experts_combine: no flat expert plan");
    TT_FATAL(config_.cmb_rt > 0 && config_.y_l1, "routed_experts_combine: the flat config's combine overlap");
}

ttsl::hash::hash_t FlatExpertBackend::hash(const RoutedExpertsCombineInputs& t) const {
    const auto& f = t.flat;
    return ttsl::hash::hash_objects_with_default_seed(
        // (the flat expert's per-call choices: not in the resources' plan_key; its plan, cores and y writers follow
        // from them and it)
        config_.max_tokens,
        config_.activation,
        config_.layout,
        f.x.tensor_spec(),
        f.counts.tensor_spec(),
        f.regions.tensor_spec(),
        f.global_expert_ids.tensor_spec(),
        f.gate_up_weights.tensor_spec(),
        f.down_weights.tensor_spec(),
        f.done_words.tensor_spec(),
        f.arena.tensor_spec(),
        f.words.tensor_spec(),
        f.output.tensor_spec(),
        f.token_index.has_value() ? std::optional(f.token_index->tensor_spec()) : std::nullopt);
}

std::vector<uint32_t> FlatExpertBackend::request_key(
    uint32_t max_tokens_per_expert, const fre::FlatLayoutOptions& layout) {
    std::vector<uint32_t> k = {(max_tokens_per_expert + 31) / 32 * 32};  // (make_flat_routed_expert_config's rounding)
    const auto l = layout.key();
    k.insert(k.end(), l.begin(), l.end());
    return k;
}

std::vector<uint32_t> FlatExpertBackend::request_key() const {
    return request_key(config_.max_tokens, requested_layout_);
}

std::string FlatExpertBackend::str() const {
    return fmt::format("flat (m {}, {})", config_.max_tokens, config_.layout.str());
}

}  // namespace ttnn::operations::experimental::moe_block::routed_experts_combine
