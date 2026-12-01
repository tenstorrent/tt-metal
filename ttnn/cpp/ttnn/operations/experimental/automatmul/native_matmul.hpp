// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// automatmul's call path in C++ (port of automatmul.matmul / _matmul / _l1s.matmul's choice): the plan of a call
// signature is made once by the C++ planner (cost models, cb_room from the allocator, the th = 16 alternative, the
// L1S choice) and cached; every call launches the C++ program factories. A launch refused for a CB region that
// reaches the caller's L1 buffers re-plans with the room left (as _CB_CLASH). No Python on any path.

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "device/automatmul_weight_layout.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::automatmul {

struct MatmulStats {
    uint64_t calls = 0, planned = 0, replanned = 0;
};

// y = act(a @ W). force: nullopt, "BANDS", "2D", "ROWS", "P<P>c<cs>k<ks>" (experiments)
Tensor matmul(
    const Tensor& a,
    const Tensor& w,
    const std::shared_ptr<const ttnn::experimental::prim::automatmul::WeightLayout>& layout,
    const std::optional<std::string>& activation,
    bool fp32_out,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    const std::optional<std::string>& force,
    const std::string& kernel_dir,
    bool arg_tables = true);

// The decode MLP y = (silu(a @ W_gate) * (a @ W_up)) @ W_down (port of _mlp.mlp): plan "fused" runs the fused
// program with mlp_price's configuration (FUSED_AUTO is off in the Python op: the split pair is the default), else two
// matmuls through the hidden activation in L1.
Tensor mlp(
    const Tensor& a,
    const Tensor& w_gu,
    const std::shared_ptr<const ttnn::experimental::prim::automatmul::WeightLayout>& layout_gu,
    const Tensor& w_dn,
    const std::shared_ptr<const ttnn::experimental::prim::automatmul::WeightLayout>& layout_dn,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
    const std::optional<std::string>& plan,
    const std::string& kernel_dir,
    bool arg_tables = true);

MatmulStats matmul_stats();
void clear_plans();  // drops every cached call plan (new contour, debug switch): a new generation

// What the last call on a weight ran (the Python op's w.last_info): the mode and its configuration.
struct CallInfo {
    std::string mode;  // "BANDS" | "2D" | "1D" | "ROWS" | "L1S_GATHER" | "MLP_FUSED" | "MLP_SPLIT"
    double t_us = 0;   // the model's price (0 where none applies)
    std::optional<uint32_t> P, cs, ks, tile_h, wslot, m_r, kb, NB, chunks, pcn, ibw, cores, s_force;
    std::optional<bool> spill, half32, corner, swap, compact;
    std::optional<std::string> in0, place, w_read, act_groups;
    std::optional<std::pair<uint32_t, uint32_t>> sub;
};
std::optional<CallInfo> last_info(const ttnn::experimental::prim::automatmul::WeightLayout& w);

// The planner on one weight (w.plan): -> (pick, candidates) for an epilogue (activation key as given, no implementation
// bits applied); throws std::invalid_argument where no config exists.
struct PlanInfo {
    std::string mode;
    double t_us = 0;
    uint32_t tile_h = 32, Mt = 0, blocks = 1, P = 1, cs = 1, ks = 1;
};
std::pair<PlanInfo, std::vector<PlanInfo>> plan_info(
    const ttnn::experimental::prim::automatmul::WeightLayout& w,
    uint32_t M,
    std::optional<uint32_t> th,
    const std::optional<std::string>& force,
    bool in_l1,
    bool out_l1,
    const std::optional<std::string>& activation,
    bool fp32_out,
    std::optional<uint32_t> cb_room);

}  // namespace ttnn::experimental::automatmul
