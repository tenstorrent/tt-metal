// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The per-core routed experts (moe_block/per_core_routed_expert: every core runs whole units of one expert) as
// routed_experts_combine's expert backend (expert_backend.hpp): bf16 weights ([E, d, H] gate / up, [E, H, d] down),
// HiFi2 with fp32 accumulation, its CBs in the arena on its cores. It leaves the port cores and `combine_cores` more
// free for the combine; each expert core's writer hands its rows to the combine through its own rings
// (writer_ring_slots), so any number of expert cores. Its tensors: RoutedExpertsCombineInputs::flat's x, counts,
// regions, global ids, token index and arena, and RoutedExpertsCombineInputs::per_core's weights.

#pragma once

#include "expert_backend.hpp"
#include "ttnn/operations/experimental/moe_block/per_core_routed_expert/device/per_core_routed_expert_ffn_program_factory.hpp"

namespace ttnn::operations::experimental::moe_block::routed_experts_combine {

struct PerCoreBackendOptions {
    uint32_t ring_slots = 2;  // slots of each expert core's ring at each destination
    // cores left free besides the ports (the accumulators); 0: the combine's accumulator count if pinned, else 16
    uint32_t combine_cores = 0;
    bool operator==(const PerCoreBackendOptions&) const = default;
};

class PerCoreExpertBackend final : public ExpertBackend {
public:
    PerCoreExpertBackend(MoEBlockResources& resources, uint32_t max_tokens_per_expert, const PerCoreBackendOptions& o);

    std::vector<tt::tt_metal::CoreCoord> cores() const override { return cores_; }
    uint32_t static_l1_bytes() const override { return 0; }
    uint32_t arena_bytes() const override;
    bool fit_arena(tt::tt_metal::distributed::MeshDevice& mesh_device, uint32_t arena_bytes) override;
    std::vector<BackendFreeL1> free_l1(uint32_t /*arena_end*/) const override { return {}; }
    std::vector<uint32_t> arena_layout() const override { return {unit_tiles_, arena_bytes()}; }
    std::shared_ptr<const ExpertBackend> with_combine(MoEBlockResources& resources) const override;
    std::vector<tt::tt_metal::CoreCoord> y_writers() const override { return cores_; }
    uint32_t writer_ring_slots() const override { return options_.ring_slots; }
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
    static std::vector<uint32_t> request_key(uint32_t max_tokens_per_expert, const PerCoreBackendOptions& o);
    std::string str() const override;

private:
    per_core_routed_expert::PerCoreRoutedExpertFfnParams op_;
    per_core_routed_expert::PerCoreExpertShape shape_;
    PerCoreBackendOptions options_;
    std::vector<tt::tt_metal::CoreCoord> cores_;
    uint32_t unit_tiles_ = 0;
};

}  // namespace ttnn::operations::experimental::moe_block::routed_experts_combine
