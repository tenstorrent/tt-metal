// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>
#include <tt-metalium/workload/specification/compute_modes.hpp>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::matmul_reduce_scatter {

// The Python package's PLAN_OVERRIDES dict (regime pinning, measurement), read by the binding from the package on
// every call (a test mutates it in place) and passed here. One field per key of the Python planner's PLAN_KEYS; an
// absent key is std::nullopt. Numeric keys are integers; "landing" ("l1" / "dram"), "strip" ("col" / "row"),
// "sd2_stack" ("x" / "y"), "sb_split" ("h0,w0,rh,rw" / "auto" / "0") and "fs_r" ("n/d") are strings. Part of the
// program key (it changes the plan) through the default reflection hash.
struct PlanOverrides {
    std::optional<int32_t> fold, fold_rule, reread, kb_rule, col_sb, kb_res0, ro, bal, vw, narrow, chunks, ncol, res_kt,
        kb, port_batch, feed_ahead, d_stream, stagger, finish_lag, half_sync, push_depth, push_order, push_async,
        res_spread, sh_ahead, st_ahead, d_shared, d_land, d_fin, sh_last, p4f, sh_stagger, ms, dest_res, dr_half,
        row_mop, dr_spill, fs, ff, ff_ahead, fpm;
    std::optional<std::string> landing, strip, sd2_stack, sb_split, fs_r;
    bool operator==(const PlanOverrides&) const = default;
};

// Everything the public entry resolved before launch, as scalars. The plan derived from them is not an attribute:
// it is memoized behind plan_for() / strip_plan_for() (matmul_reduce_scatter_planner.hpp) and looked up by const&.
struct MatmulReduceScatterParams {
    uint32_t cluster_axis = 1;
    int32_t scatter_dim = -2;  // canonical (negative) form, -1 or -2
    // What the caller asked for (stays in the key: Linear and Ring select different programs) and what the entry
    // resolved from the mesh's per-mesh state: whether the ring schedule runs, and the links in use.
    tt::tt_fabric::Topology topology = tt::tt_fabric::Topology::Linear;
    bool ring = false;
    uint32_t num_links = 0;
    // The caller's compute config, as the Python reads it: math fidelity and approx mode pass through, fp32 DEST is
    // always on, and half sync is allowed when the caller did not ask for full sync (dst_full_sync_en false).
    tt::tt_metal::MathFidelity math_fidelity = tt::tt_metal::MathFidelity::HiFi2;
    bool math_approx_mode = false;
    bool half_ok = true;
    // Output placement (default DRAM interleaved); with a split, the second output's (default: the first's).
    tt::tt_metal::MemoryConfig output_memory_config;
    std::optional<uint32_t> split_width;                            // elements; a positive multiple of the tile width
    std::optional<tt::tt_metal::MemoryConfig> split_memory_config;  // resolved: set whenever split_width is
    PlanOverrides overrides;
};

struct MatmulReduceScatterInputs {
    const Tensor& input_tensor;
    const Tensor& weight;
    // Preallocated outputs, one per output in return order (1 without a split, 2 with one); empty: allocate.
    const std::vector<std::optional<Tensor>>& output_tensors;
    // DRAM landing pages of this call (landing_spec_of), allocated by the entry; none when the plan lands in L1.
    std::optional<Tensor> landing;
};

// One output, or two with split_width (lo, hi).
using MatmulReduceScatterSpecs = std::vector<tt::tt_metal::TensorSpec>;
using MatmulReduceScatterOutputs = std::vector<Tensor>;

// Refusal of the support contract (SUPPORTED of ttnn/ttnn/operations/matmul_reduce_scatter/matmul_reduce_scatter.py),
// raised in Python by the binding as ttnn.operations._op_contract.UnsupportedAxisValue. EXCLUSIONS is empty, so there
// is no ExcludedCell. Caller errors the Python raises as ValueError are std::invalid_argument; mismatches it fails on
// are TT_FATAL.
struct UnsupportedAxisValue : std::runtime_error {
    using std::runtime_error::runtime_error;
};

}  // namespace ttnn::operations::matmul_reduce_scatter
