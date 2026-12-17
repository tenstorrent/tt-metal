// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// USE2 (DESIGN.md 2.53): a planned call as JSON, for amm.export_plans / amm.import_plans. Every field of the plan
// structs (PlanC, the 2D / 1D configurations, the BANDS variant, the L1S choice) is written and read back exactly, so an
// imported plan builds the programs the planner's own would. The field lists are structured bindings of the whole
// struct: a field added to one of them fails to compile here until it is listed (the binding's count is the tripwire),
// so an export never drops a field silently. A file is only imported into the tree that wrote it (the identity check in
// native_matmul.cpp), so the lists never have to read another tree's fields.

#pragma once

#include <nlohmann/json.hpp>

#include "call_path.hpp"

namespace ttnn::experimental::prim::automatmul::cost::plan_json {

nlohmann::json encode(const CallPlan& p);
nlohmann::json encode(const L1sChoice& c);
// throw std::invalid_argument on a missing or mistyped field
CallPlan decode_call(const nlohmann::json& j);
L1sChoice decode_l1s(const nlohmann::json& j);

}  // namespace ttnn::experimental::prim::automatmul::cost::plan_json
