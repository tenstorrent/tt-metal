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

// GCL5 (C9, DESIGN.md 2.76): tt-metal's fused addcmul after the matmul and its bias, out = a + s (x W + bias) b: a
// [..., M, N] (the output's shape), b [..., M, N] or one row [1, N] (every leading dim 1); TILE 32x32, bf16 / bf8_b /
// bf4_b / fp32. Only the 2D plans apply it (in their kernels); with one the planners offer 2D plans only (never a
// ttnn.addcmul after the call)
struct Tern {
    Tensor a, b;
    float s = 1.0f;
    bool brow() const;  // b is one row
};

struct MatmulStats {
    uint64_t calls = 0, planned = 0, replanned = 0;
    // USE (DESIGN §2.40): host time spent planning new call signatures (sum and largest, ns), and plan-cache entries
    // dropped by the per-weight LRU bound (PLAN_CACHE_MAX)
    uint64_t plan_ns = 0, plan_max_ns = 0, evicted = 0;
    // USE2 (DESIGN §2.51): call signatures served by a plan read with import_plans (not planned)
    uint64_t imported = 0;
};
// USE (DESIGN §2.40): call signatures kept per weight layout (least recently used dropped past it; a dropped one is
// planned again on its next call: host time only, the same plan)
inline constexpr size_t PLAN_CACHE_MAX = 256;
// the bound in use (PLAN_CACHE_MAX; tests lower it to exercise the eviction: automatmul_plan_cache_limit)
size_t plan_cache_max();
void set_plan_cache_max(size_t n);
// USE (DESIGN §2.40): the rows a call signature is planned and keyed on: whole input tiles (Mt * th), with the
// half-tile class M <= 16 of 32-row tiles kept apart (call_path's 16-row view of a 32-row tile needs M <= 16)
inline uint32_t plan_rows(uint32_t M, uint32_t th) {
    if (th == 32 && M <= 16) {
        return 16;
    }
    return (M + th - 1) / th * th;
}

// GCL4 (C8): tt-metal's chunks: the output as n equal column chunks, each its own tensor, written by one 2D program
// (every core's output block inside one chunk); outs receives them (the result is outs[0]). Refused (invalid_argument)
// where that does not apply (no 2D plan, a preallocated / sharded output, tiny tiles, SwiGLU, ...): the caller then
// slices.
struct OutChunks {
    uint32_t n = 1;
    std::vector<Tensor> outs;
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
    bool transpose_a = false,  // NAT-4: a is [..., K, M], read transposed by the 1D / 2D programs
    std::optional<uint32_t> in0_column_offset = std::nullopt,  // NAT5: a's K columns from this one (read in place)
    OutChunks* out_chunks = nullptr,  // GCL4 (C8)
    bool rm = false,  // NAT12b: a row-major output (the untilize pass in compute, row-page writers)
    bool* rm_native_out = nullptr,  // NAT13: set: whether the programs wrote it row-major (else the tiled route ran:
                                    // the caller converts; plan_rm_entry prices both)
    const std::optional<Tern>& tern = std::nullopt,            // GCL5 (C9): applied by a 2D plan only
    // GCL4 (two-tensor input): a is the K prefix [.., M, Kp] (Kp whole tiles) and a2 the K suffix [.., M, K - Kp]
    // (tt-metal's two-tensor reduce-scatter x, concatenated over K): read in place by the 2D program's own in0 sender
    const std::optional<Tensor>& a2 = std::nullopt);
// GCL5 (C9): whether the weight's last matmul() applied its addcmul in the kernels (always, when it had one: checked)
bool last_tern_fused(const ttnn::experimental::prim::automatmul::WeightLayout& w);
// NAT: whether the weight's last matmul() fused its bias (BANDS / GATHER: added in the kernels before the activation).
// false: the call ran without the bias and without the activation; the caller adds both after (matmul_io).
bool last_bias_fused(const ttnn::experimental::prim::automatmul::WeightLayout& w);
// GCL4: matmul() runs a bias its plan does not fuse (without it and without the activation that follows it) only
// inside this scope, which a caller that adds both after the call opens (matmul_io, through last_bias_fused). Outside
// it such a call is a TT_FATAL before anything runs, so a bias / activation is never dropped silently (the collectives'
// split paths called matmul() directly and did: REL side finding 1). Every other caller goes through matmul_io.
class BiasAfterScope {
public:
    BiasAfterScope();
    ~BiasAfterScope();
    BiasAfterScope(const BiasAfterScope&) = delete;
    BiasAfterScope& operator=(const BiasAfterScope&) = delete;
};
// NAT13: inside this scope (matmul_io) a plan priced cheaper with its UNARY activation after the call
// (cost::CallPlan::act_after) runs without it, and last_act_after() says so: the caller runs ttnn.unary_chain. Outside
// it the plan runs with the activation fused (no activation is ever dropped).
class ActAfterScope {
public:
    ActAfterScope();
    ~ActAfterScope();
    ActAfterScope(const ActAfterScope&) = delete;
    ActAfterScope& operator=(const ActAfterScope&) = delete;
};
bool last_act_after(const ttnn::experimental::prim::automatmul::WeightLayout& w);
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
//   bias: act(a W + b), as ttnn.linear: fused into the kernels (BANDS, GATHER, 2D, 1D, ROWS; NAT / NAT5), else added
//      after the call by ttnn::add with the activation after it (SwiGLU, a full [M, N] bias).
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
    std::optional<tt::tt_metal::SubDeviceId> sub_device_id = std::nullopt,
    std::optional<uint32_t> in0_column_offset = std::nullopt,  // NAT5: read in place
    bool untilize_out = false,  // NAT12b: program_config.untilize_out (a row-major output)
    const std::optional<Tern>& tern = std::nullopt,            // GCL5 (C9): applied by a 2D plan only
    // GCL4 (two-tensor input): the K suffix of a two-tensor activation (a the prefix): both interleaved TILE 32x32 in
    // one buffer type and dtype, the same rows, a's K whole tiles; 2D only (refused with transpose_a,
    // in0_column_offset, a batched or sparse weight, the fused addcmul)
    const std::optional<Tensor>& a2 = std::nullopt);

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

// NWT R1 (DESIGN.md §2.43 R1): ttnn.sparse_matmul's semantics, native. b: [..., E, K, N] (layout: its batched wrap,
// batch E). Modes as ttnn: b-sparse (a [..., M, K] batches x E experts, sparsity [..., E] per a batch), a-sparse
// (a [..., E, M, K], sparsity over its batches), both (a [1, E, M, K], sparsity [E]), indexed (indices: one UINT16
// stick of k expert ids; a one batch, or k batches with is_input_a_sparse). Output: the expanded shape as ttnn (the
// inactive slots zero, written by the program itself), the indexed shape, or a caller's compact [1, nnz, M, N] (with
// nnz). nnz: the active count when known (priced exactly; None: priced at every item). Throws std::invalid_argument
// for what it does not take.
Tensor sparse_matmul(
    const Tensor& a,
    const Tensor& b,
    const std::shared_ptr<const ttnn::experimental::prim::automatmul::WeightLayout>& layout,
    const std::optional<Tensor>& sparsity,
    const std::optional<Tensor>& indices,
    std::optional<uint32_t> nnz,
    bool is_input_a_sparse,
    bool is_input_b_sparse,
    const std::optional<tt::tt_metal::DataType>& dtype,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    const std::string& kernel_dir,
    bool arg_tables = true,
    std::optional<tt::tt_metal::SubDeviceId> sub_device_id = std::nullopt,  // SPM: the sub-device's rectangle
    const std::optional<Tensor>& bias = std::nullopt);                      // SPM: the indexed mode's per-group bias

MatmulStats matmul_stats();

// USE2 (DESIGN §2.51): every call signature planned in this generation (and every plan imported and not used yet) as
// JSON text: {"format": "automatmul-plans", "version", "identity" (tree, firmware, grid, Galaxy settings, clock-contour
// fingerprint, debug hooks, AMM_* switches: of this process with `device`), "plans": [{"layout" (the weight layout's
// fingerprint), "key" (the call key), "cb_room", "l1s", "call", "l1s_choice"}]}.
std::string export_plans(tt::tt_metal::distributed::MeshDevice* device);
// reads a file export_plans wrote; std::invalid_argument when its format version or any identity field differs from
// this process's on `device` (nothing is read then). The plans serve their signatures' first calls in this generation
// (a debug hook, a new die or a pinned clock afterwards: planned again). -> the number of plans read.
size_t import_plans(tt::tt_metal::distributed::MeshDevice* device, const std::string& text);
void clear_plans();  // drops every cached call plan (new contour, debug switch): a new generation

// What the last call on a weight ran (the Python op's w.last_info): the mode and its configuration.
struct CallInfo {
    std::string mode;  // "BANDS" | "2D" | "1D" | "ROWS" | "L1S_GATHER" | "MLP_FUSED" | "MLP_SPLIT"
    double t_us = 0;   // the model's price (0 where none applies)
    std::optional<uint32_t> P, cs, ks, tile_h, wslot, m_r, kb, NB, chunks, pcn, ibw, cores, s_force;
    std::optional<bool> spill, half32, corner, swap, compact;
    std::optional<std::string> in0, place, w_read, act_groups;
    std::optional<std::string> fence;  // KRN7: 1D DRAM output's fence, "early" | "flush" (the planner's pick)
    std::optional<std::pair<uint32_t, uint32_t>> sub;
    std::vector<std::string> io;  // the conversions matmul_io ran around the call (empty: all native)
    // USE2 (DESIGN §2.51): the plan's price terms as its model reports them (cost::PlanC::terms; empty for GATHER, the
    // fused MLP and a conversion route's outer call)
    std::vector<std::pair<std::string, double>> terms;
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
