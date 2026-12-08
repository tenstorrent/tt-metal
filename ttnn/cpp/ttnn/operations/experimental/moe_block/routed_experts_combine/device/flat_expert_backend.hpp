// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The flat routed expert (moe_block/flat_routed_expert) as routed_experts_combine's expert backend
// (expert_backend.hpp): its config from the block's resources, fitted into the combine's arena; its program fragment
// (flat_program.hpp) with the combine overlap; its tensors in RoutedExpertsCombineInputs::flat.

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "expert_backend.hpp"
#include "ttnn/operations/experimental/moe_block/flat_routed_expert/device/flat_routed_expert_device_operation_types.hpp"
#include "ttnn/operations/experimental/moe_block/flat_routed_expert/device/flat_routed_expert_plan.hpp"
#include "ttnn/operations/experimental/moe_block/flat_routed_expert/flat_routed_expert.hpp"

namespace ttnn::operations::experimental::moe_block::routed_experts_combine {

class FlatExpertBackend final : public ExpertBackend {
public:
    // The block's flat expert (its dims, weights' format and activation from `resources`) for max_tokens_per_expert
    // tokens an expert, with the caller's layout (layout.arena_bytes > 0: the caller's own arena budget, kept by
    // fit_arena).
    FlatExpertBackend(
        MoEBlockResources& resources,
        tt::tt_metal::distributed::MeshDevice& mesh_device,
        uint32_t max_tokens_per_expert,
        const flat_routed_expert::FlatLayoutOptions& layout);

    // the flat expert's config (with_combine: with the combine overlap) and plan
    const flat_routed_expert::FlatRoutedExpertConfig& config() const { return config_; }
    const flat_routed_expert::FlatRoutedExpertPlan& plan() const { return *plan_; }
    const std::shared_ptr<const flat_routed_expert::FlatRoutedExpertPlan>& plan_ptr() const { return plan_; }

    std::vector<tt::tt_metal::CoreCoord> cores() const override;
    uint32_t static_l1_bytes() const override;
    uint32_t arena_bytes() const override;
    bool fit_arena(tt::tt_metal::distributed::MeshDevice& mesh_device, uint32_t arena_bytes) override;
    std::vector<BackendFreeL1> free_l1(uint32_t arena_end) const override;
    std::vector<uint32_t> arena_layout() const override;

    std::shared_ptr<const ExpertBackend> with_combine(MoEBlockResources& resources) const override;
    std::vector<tt::tt_metal::CoreCoord> y_writers() const override;
    uint32_t num_sources() const override;
    std::vector<uint32_t> source_addresses(const RoutedExpertsCombineInputs& t) const override;
    BackendProgramHandles add_program(
        tt::tt_metal::ProgramDescriptor& program,
        tt::tt_metal::distributed::MeshDevice& mesh_device,
        const RoutedExpertsCombineInputs& t) const override;
    void set_report(
        tt::tt_metal::ProgramDescriptor& program,
        const BackendProgramHandles& handles,
        const HandoffReport& report) const override;
    void check_inputs(const RoutedExpertsCombineInputs& t) const override;
    ttsl::hash::hash_t hash(const RoutedExpertsCombineInputs& t) const override;
    std::vector<uint32_t> request_key() const override;
    // the request key of a backend constructed for (max_tokens_per_expert, layout), without planning it
    static std::vector<uint32_t> request_key(
        uint32_t max_tokens_per_expert, const flat_routed_expert::FlatLayoutOptions& layout);
    std::string str() const override;

    // with_combine's: its persistent tensors (done words, relay words)
    const std::optional<flat_routed_expert::FlatRoutedExpertResources>& resources() const { return resources_; }

private:
    flat_routed_expert::FlatRoutedExpertConfig config_;
    std::shared_ptr<const flat_routed_expert::FlatRoutedExpertPlan> plan_;
    flat_routed_expert::FlatLayoutOptions requested_layout_;  // (as the caller passed it)
    std::optional<flat_routed_expert::FlatRoutedExpertResources> resources_;
};

}  // namespace ttnn::operations::experimental::moe_block::routed_experts_combine
