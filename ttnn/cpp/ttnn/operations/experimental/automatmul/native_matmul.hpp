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
#if __has_include(<tt-metalium/mesh/sub_device_types.hpp>)  // tt-metal main
#include <tt-metalium/mesh/sub_device_types.hpp>
#else
#include <tt-metalium/sub_device_types.hpp>
#endif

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
    ttnn::experimental::prim::automatmul::Dt odt,  // the output dtype the kernels pack (the input's: a.dtype())
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    const std::optional<std::string>& force,
    const std::string& kernel_dir,
    bool arg_tables = true,
    const std::optional<Tensor>& bias = std::nullopt,
    bool transpose_a = false);  // NAT-4: a is [..., K, M], read transposed by the 1D / 2D programs
// NAT: whether the weight's last matmul() fused its bias (BANDS / GATHER: added in the kernels before the activation).
// false: the call ran without the bias and without the activation; the caller adds both after (matmul_io).
bool last_bias_fused(const ttnn::experimental::prim::automatmul::WeightLayout& w);
// NAT-4: the last call recorded on a sub-device view, recorded on its weight too (last_info of the weight)
void share_last(const ttnn::experimental::prim::automatmul::WeightLayout& from,
                const ttnn::experimental::prim::automatmul::WeightLayout& to);

// The public matmul entry (ttnn.experimental.automatmul_matmul; IO, 2026-12-01): every input / output configuration
// is served by matmul() as it is (native), converted by one ttnn op to what matmul() reads or to what the caller asked
// for (converted), or refused with std::invalid_argument (SUPPORT_MATRIX.md, DESIGN.md §2.22).
//   a: [..., M, K], bf16 / bf8 / bf4 / fp32 (native in 32x32 tiles; NAT), TILE (8/16/32 x 32 tiles) or ROW_MAJOR
//      (tilized), DRAM / L1 interleaved or L1 sharded at any M (native), DRAM sharded (made interleaved); leading dims
//      against one weight are folded into M as a view (no copy).
//   dtype: the output dtype; nullopt = the input's dtype (as ttnn.matmul). All four packed by the kernels (32x32
//      tiles); block-float in tiny tiles or with a bias: bf16, then typecast.
//   memory_config / output: as matmul(); DRAM-sharded or L1 shard specs the writers do not address are converted from
//      an interleaved result; a preallocated output of another dtype / placement / layout is filled by a copy.
//   bias: added after the matmul (ttnn::add, the activation applied after it: act(a W + b), as ttnn.linear).
//   transpose_a: NAT-4: read in place (1D / 2D) for an interleaved [K, M] input in 32x32 tiles of one batch with an
//      interleaved output; otherwise a's last two dims are transposed first (ttnn::transpose).
//   sub_device_id: NAT-4: planned and run on that sub-device's worker rectangle (1D / 2D plans; a view of the weight
//      layout whose grid is the rectangle, the programs translated to it).
Tensor matmul_io(
    const Tensor& a,
    const Tensor& w,
    const std::shared_ptr<const ttnn::experimental::prim::automatmul::WeightLayout>& layout,
    const std::optional<std::string>& activation,
    const std::optional<tt::tt_metal::DataType>& dtype,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    const std::optional<Tensor>& bias,
    bool transpose_a,
    const std::optional<std::string>& force,
    const std::string& kernel_dir,
    bool arg_tables = true,
    std::optional<tt::tt_metal::SubDeviceId> sub_device_id = std::nullopt);

// records the conversions matmul_io ran on the weight's last call (last_info().io)
void set_last_io(
    const ttnn::experimental::prim::automatmul::WeightLayout& w, const std::vector<std::string>& io);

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
    std::vector<std::string> io;  // the conversions matmul_io ran around the call (empty: all native)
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
