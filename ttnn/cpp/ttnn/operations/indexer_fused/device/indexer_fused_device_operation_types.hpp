// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

#include <tt-metalium/workload/specification/compute_modes.hpp>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::indexer_fused {

// What the public entry resolved before launch. Every field is a scalar.
//
// Key (IndexerFusedDeviceOperation::compute_program_hash): every field below except layer_idx and
// num_layers, which the A writer reads as common runtime args (a_writer_common::LAYER_IDX / NUM_LAYERS) and
// the factory's override_runtime_arguments re-applies on every hit, plus the tensor specs of every input.
// kb_q / rope_rows / depth_wp are the blocking the entry solved against the mesh's free L1 (planner header),
// so the key holds the solved plan and never the device state.
struct IndexerFusedParams {
    uint32_t layer_idx = 0;   // per call: runtime arg, out of the key
    uint32_t num_layers = 1;  // per call: runtime arg, out of the key
    uint32_t sp_axis = 0;
    uint32_t tp_axis = 1;
    double epsilon = 1e-6;  // Python float; packed to fp32 bits for the A compute (compile-time)
    bool rope = false;      // variant rope_hadamard (rope tensors + rotation given)
    bool ring = false;      // topology == Ring and G >= 3
    uint32_t num_links = 1;
    tt::tt_metal::MathFidelity math_fidelity = tt::tt_metal::MathFidelity::HiFi2;
    bool fp32_dest_acc_en = true;
    // Mesh shape (rows, cols) the plan was solved for.
    uint32_t mesh_rows = 1;
    uint32_t mesh_cols = 1;
    // Blocking solved against free L1 (solve_blocking in indexer_fused_planner.hpp).
    uint32_t kb_q = 1;
    uint32_t rope_rows = 1;
    uint32_t depth_wp = 2;
};

struct IndexerFusedInputs {
    const Tensor& hidden_states;
    const Tensor& qr;
    const Tensor& wk;
    const Tensor& k_norm_weight;
    const Tensor& k_norm_bias;
    const Tensor& wq_b;
    const Tensor& weights_proj;
    const Tensor& index_kv_cache;
    const Tensor& slot_idx;
    const Tensor& kv_actual_global;
    const Tensor& valid_global;
    // rope_hadamard only (all four present, or all absent).
    const std::optional<Tensor>& cos_matrix;
    const std::optional<Tensor>& sin_matrix;
    const std::optional<Tensor>& trans_matrix;
    const std::optional<Tensor>& rotation;
    // Exchange scratch on the A cells (exchange_scratch_spec): the caller's scratch_tensor, or one the entry
    // allocated for this call.
    const Tensor& scratch;
    // Preallocated outputs in return order: q (1, H, S/G, 128) bf8, weights (1, 1, S/G, H) bf16.
    const std::optional<Tensor>& q_output;
    const std::optional<Tensor>& weights_output;
};

// Outputs in return order: q, weights.
using IndexerFusedSpecs = std::vector<tt::tt_metal::TensorSpec>;
using IndexerFusedOutputs = std::vector<Tensor>;

// The one way the Python support contract refuses (EXCLUSIONS is empty, so no ExcludedCell): raised in Python as
// ttnn.operations._op_contract.UnsupportedAxisValue. Python ValueErrors are std::invalid_argument.
struct UnsupportedAxisValue : std::runtime_error {
    using std::runtime_error::runtime_error;
};

}  // namespace ttnn::operations::indexer_fused
