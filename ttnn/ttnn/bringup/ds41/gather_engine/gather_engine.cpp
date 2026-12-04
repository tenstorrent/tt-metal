// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "gather_engine.hpp"

#include "device/gather_engine_device_operation.hpp"

namespace ttnn::operations::bringup::ds41::gather_engine {

std::shared_ptr<const EnginePlan> gather_engine_plan(
    uint32_t kind,
    uint32_t rows,
    uint32_t cols,
    const std::vector<uint32_t>& consts,
    const std::vector<std::vector<uint32_t>>& groups,
    const std::vector<uint32_t>& sems) {
    TT_FATAL(kind <= static_cast<uint32_t>(EngineKind::SIGNAL), "gather_engine_plan: unknown kind {}", kind);
    auto p = std::make_shared<EnginePlan>();
    p->kind = static_cast<EngineKind>(kind);
    p->rows = rows;
    p->cols = cols;
    p->consts = consts;
    p->groups = groups;
    p->sems = sems;
    std::vector<uint32_t> flat;
    for (const auto& g : groups) {
        flat.push_back(static_cast<uint32_t>(g.size()));
        flat.insert(flat.end(), g.begin(), g.end());
    }
    p->hash = ttsl::hash::hash_objects_with_default_seed(
        ttsl::hash::type_hash<GatherEngineDeviceOperation>, kind, rows, cols, consts, flat, sems);
    return p;
}

Tensor gather_engine(
    const std::vector<Tensor>& io,
    const std::shared_ptr<const EnginePlan>& plan,
    const std::vector<uint32_t>& values,
    bool mesh_program) {
    return ttnn::prim::bringup::ds41::gather_engine(io, plan, values, mesh_program);
}

}  // namespace ttnn::operations::bringup::ds41::gather_engine
