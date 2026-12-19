// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// automatmul with the tensor-parallel collectives fused in, on every group of one axis of a 2D mesh (QB2's (1, 4);
// a Galaxy 8 x 4 on axis 0 or 1, GCL), each group a ring where the fabric closes it, else a line (port of _ccl.py's
// public API, X8 state): all_gather_matmul (y_r = act(gather(x) @ W_r)) and matmul_reduce_scatter (out_r = columns
// r N/n.. of sum_q x_q @ W_q, n dies per group). Each call shape is priced once (choose_ag / choose_rs: fused vs split, FusedRS1 vs FusedRSD), its
// per-die programs built (device/ccl), converted to per-die argument tables and launched as one SPMD program per
// launch where the dies' descriptors agree after conversion (_dispatch.MeshLauncher), else per die.

#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "device/automatmul_weight_layout.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::automatmul {

struct CclCall;  // one call shape's chosen path and launches

struct CollectiveWeight {
    std::string kind;  // "ag" | "rs"
    Tensor W;
    std::shared_ptr<const ttnn::experimental::prim::automatmul::WeightLayout> layout;
    tt::tt_metal::distributed::MeshDevice* mesh = nullptr;
    // IO-6 (NAT): MeshDevice::id() of the mesh it was prepared on (unique per opened mesh). A call checks it against
    // the input's (open) mesh before touching `mesh`: after that mesh closes, `mesh` dangles (the next mesh may even be
    // allocated at the same address) and the weight's buffers are gone
    int mesh_id = -1;
    uint32_t Ktl = 0, kbw = 0, ilv = 2;  // "ag": the slice width in tiles, the gather's K block, the K interleave
    uint32_t Nb = 0;                     // "rs": the output block width per die
    uint32_t axis = 1;                   // GCL: the mesh axis the collective runs on (its groups: ring_of)
    bool force_line = false;             // GCL: prepared under the debug hook CCL_LINE=1 (line schedule on a ring)
    // GCL2 (DESIGN.md 2.52): a ttnn weight read in place in its natural K order (wrap_ag_weight / wrap_rs_weight), not
    // a prepared one. W is then the caller's tensor of the current call only (bound by the call, never kept)
    bool natural = false;
    std::map<std::string, std::shared_ptr<CclCall>> calls;
};
using CollectiveWeightPtr = std::shared_ptr<CollectiveWeight>;

// per_die[r]: die r's weight, row-major [K, N'] (all_gather_matmul: K = 4 x the slice; natural K order, permuted here
// to the die's ring order); swiglu: gates / ups [K, n] each
CollectiveWeightPtr prepare_ag_weight(
    tt::tt_metal::distributed::MeshDevice* mesh, const std::vector<std::vector<float>>& per_die, uint32_t K,
    uint32_t N, tt::tt_metal::DataType dtype, ttnn::experimental::prim::automatmul::Fidelity fid, uint32_t kbw = 0,
    uint32_t ilv = 2, std::optional<uint32_t> axis = std::nullopt);
CollectiveWeightPtr prepare_ag_swiglu_weight(
    tt::tt_metal::distributed::MeshDevice* mesh, const std::vector<std::vector<float>>& gates,
    const std::vector<std::vector<float>>& ups, uint32_t K, uint32_t n, tt::tt_metal::DataType dtype,
    ttnn::experimental::prim::automatmul::Fidelity fid, uint32_t kbw = 0, uint32_t ilv = 2,
    std::optional<uint32_t> axis = std::nullopt);
// per_die[r]: the row-parallel shard W_r, row-major [K_r, N]
CollectiveWeightPtr prepare_rs_weight(
    tt::tt_metal::distributed::MeshDevice* mesh, const std::vector<std::vector<float>>& per_die, uint32_t K,
    uint32_t N, tt::tt_metal::DataType dtype, ttnn::experimental::prim::automatmul::Fidelity fid,
    std::optional<uint32_t> axis = std::nullopt);

// GCL2 (DESIGN.md 2.52): a ttnn weight read in place, as tt-metal's fused ops take it: per die [K, N'] (AG: K the
// gathered width, N' the die's columns; swiglu: N' = 2 n in gate / up tile pairs, tt-metal's fuse_swiglu layout) or
// [K_r, N] (RS: the row-parallel shard), bf16 / bf8_b / bf4_b / fp32 TILE, DRAM interleaved or DRAM WIDTH_SHARDED
// (wrap_weight's layouts). The weight object holds the layout only; each call passes the tensor (w_tensor).
// GCL7 (DESIGN.md 2.83): line = the caller's topology=Linear (tt-metal's signatures): the axis' groups run as lines
// even where the fabric closes them into rings (tt-metal's semantics: the requested topology is never changed)
CollectiveWeightPtr wrap_ag_weight(
    const Tensor& t, ttnn::experimental::prim::automatmul::Fidelity fid, uint32_t kbw = 0,
    std::optional<uint32_t> axis = std::nullopt, bool swiglu = false, bool line = false);
CollectiveWeightPtr wrap_rs_weight(
    const Tensor& t, ttnn::experimental::prim::automatmul::Fidelity fid, std::optional<uint32_t> axis = std::nullopt,
    bool line = false);

// GCL2: a call's I/O options (tt-metal's fused ops' arguments)
struct CclOpts {
    std::optional<tt::tt_metal::DataType> dtype;              // output dtype (default: x's, as tt-metal)
    std::optional<tt::tt_metal::MemoryConfig> memory_config;  // output placement (default DRAM interleaved)
    std::optional<Tensor> bias;    // per die [..., 1, N'] (RS: added to the die's partial before the reduction)
    std::optional<Tensor> output;  // persistent output: written in place (its dtype, TILE, interleaved)
    std::optional<Tensor> gather_buffer;  // AG: the gathered x (tt-metal's persistent_output_buffer)
    std::optional<Tensor> w_tensor;       // a natural weight's tensor for this call (wrap_*_weight)
    // GCL5 (C9, DESIGN.md 2.76): AG: tt-metal's fused addcmul, y = a + s (x W + bias) b per die: a [..., S, N'] (the
    // output's shape), b that or one row [..., 1, N'] (every other dim 1); the 2D programs apply it in their kernels
    std::optional<Tensor> tern_a, tern_b;
    float tern_s = 1.0f;
    // GCL4 (C8): AG: the output as `chunks` equal column chunks (tt-metal's chunks), returned in *chunk_outs (the
    // result is chunk 0): written natively by the split path's 2D program, else sliced (recorded in last_info io)
    uint32_t chunks = 1;
    std::vector<Tensor>* chunk_outs = nullptr;
};

// path: nullopt (priced), "fused" | "split" (AG); "decoupled" | "fused" | "split" (RS)
Tensor all_gather_matmul(
    const Tensor& x, CollectiveWeight& w, const std::optional<std::string>& activation,
    const std::optional<std::string>& path, const std::string& kernel_dir, const CclOpts& opts = {});
Tensor matmul_reduce_scatter(
    const Tensor& x, CollectiveWeight& w, const std::optional<std::string>& path, const std::string& kernel_dir,
    const CclOpts& opts = {});

// GCL2: tt-metal's reduce_scatter_minimal_async of a matmul output p [..., S, N] over the weight's groups
// GCL5 (C9): with addcmul a / b (and s) the RS output is a + s RS(p) b, applied in the reduce-scatter's last step
// (rs_tern: tt-metal's ring strided reduce-scatter program, as tt-metal's MMRS applies it); off a closed ring (beyond
// tt-metal's Ring-only MMRS), or operands not in p's dtype (DESIGN.md 2.76), one ttnn.addcmul after the RS (in the
// weight's last_info()["io"])
Tensor ccl_tt_rs(const Tensor& p, CollectiveWeight& w, const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
                 const std::optional<Tensor>& output, const std::optional<Tensor>& tern_a = std::nullopt,
                 const std::optional<Tensor>& tern_b = std::nullopt, float tern_s = 1.0f);

// the prices of a call shape (diagnostics): AG {fused, split, gather, stall, ...}; RS {split, fused, decoupled}
std::vector<std::pair<std::string, double>> ccl_prices(
    CollectiveWeight& w, uint32_t S, const std::optional<std::string>& activation);
// the path a call shape runs ("fused" / "split" / "decoupled" and the program kind) after its first call
std::string ccl_path(const CollectiveWeight& w, uint32_t S, const std::optional<std::string>& activation);

// host-side: die r's weight rows in its ring K order (_ccl.permute_k), [4 K, N'] row-major in and out
// the path an unforced call takes (choose_ag / choose_rs on the priced paths)
std::string ccl_choose(CollectiveWeight& w, uint32_t S, const std::optional<std::string>& activation);

// tests / experiments: a weight's planned calls (key, path, program, launches: SPMD or per die, per-core address slots),
// dropping them (the next call plans and builds again), and the persistent buffers (mesh, name, shape)
struct CclLaunchInfo {
    bool spmd = false;
    size_t core_slots = 0;
};
struct CclCallInfo {
    std::string path, program;
    std::vector<CclLaunchInfo> launchers;
};
std::vector<std::pair<std::string, CclCallInfo>> ccl_calls(const CollectiveWeight& w);
// GCL: the groups of a mesh axis as the collectives see them: (dies per group, ring (else line), links, groups)
std::tuple<uint32_t, bool, uint32_t, uint32_t> ccl_topology(tt::tt_metal::distributed::MeshDevice* mesh, uint32_t axis);
void ccl_clear_calls(CollectiveWeight& w);
std::vector<std::tuple<uint64_t, std::string, std::vector<uint32_t>, Tensor>> ccl_bufs();
bool ccl_drop_buf(uint64_t mesh, const std::string& name, const std::vector<uint32_t>& shape);

std::vector<float> permute_k(const std::vector<float>& w_full, uint32_t r, uint32_t K, uint32_t N, uint32_t kbw_rows,
                             uint32_t ilv);
// GCL: the same in a group's G order (ccl::ring_order(geo, r)), [n K, N'] in and out
std::vector<float> permute_k_order(const std::vector<float>& w_full, const std::vector<uint32_t>& order, uint32_t K,
                                   uint32_t N, uint32_t kbw_rows, uint32_t ilv);

}  // namespace ttnn::experimental::automatmul
