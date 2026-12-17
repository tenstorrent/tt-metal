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

// path: nullopt (priced), "fused" | "split" (AG); "decoupled" | "fused" | "split" (RS)
Tensor all_gather_matmul(
    const Tensor& x, CollectiveWeight& w, const std::optional<std::string>& activation,
    const std::optional<std::string>& path, const std::string& kernel_dir);
Tensor matmul_reduce_scatter(
    const Tensor& x, CollectiveWeight& w, const std::optional<std::string>& path, const std::string& kernel_dir);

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
