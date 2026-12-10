// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

#include <tt-metalium/memory/cross_program/global_semaphore.hpp>
#include <tt-metalium/workload/specification/compute_modes.hpp>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::experimental::indexer_fused {

// The caller-owned state of indexer_fused on one mesh (ttnn.experimental.indexer_fused_resources): the four arrival
// counters on the A region [(k, fwd), (k, bwd), (w, fwd), (w, bwd)], the port ready counter and the port mailboxes on
// the port row. Created zeroed outside trace capture; every call returns the counters to zero, so one object serves any
// number of calls on its mesh, one at a time. It must outlive every call that uses it.
struct IndexerFusedResources {
    Tensor mailbox;  // uint32 ROW_MAJOR, HEIGHT_SHARDED on the port row
    std::array<tt::tt_metal::GlobalSemaphore, 4> arrive;
    tt::tt_metal::GlobalSemaphore ready;
};

// What the public entry resolved before launch. Every field is a scalar.
//
// Key (IndexerFusedDeviceOperation::compute_program_hash): every field below except layer_idx, num_layers and the
// three position values, which the kernels read as common runtime args (a_writer_common::LAYER_IDX / NUM_LAYERS, the
// position slots) and the factory's override_runtime_arguments re-applies on every hit, plus the tensor specs of every
// input (the position tensors' only in tensor mode). Hashing a position value would build a program per position.
// kb_q / rope_rows / depth_wp / row_blocks are the blocking the entry solved against the mesh's free L1 (planner
// header), so the key holds the solved plan and never the device state. The resources' addresses are in the key: a call
// with another resources object builds its own program.
struct IndexerFusedParams {
    uint32_t layer_idx = 0;   // per call: runtime arg, out of the key
    uint32_t num_layers = 1;  // per call: runtime arg, out of the key
    // Positions given as host ints (scalar mode): the kernels take the values from their common args instead of
    // reading the position tensors. The flag is in the key; the values are per call, out of the key.
    bool pos_scalar = false;
    uint32_t slot_value = 0;   // scalar mode: slot_idx
    uint32_t kv_value = 0;     // scalar mode: kv_actual_global
    uint32_t valid_value = 0;  // scalar mode: valid_global
    uint32_t sp_axis = 0;
    uint32_t tp_axis = 1;
    double epsilon = 1e-6;  // packed to fp32 bits for the A compute (compile-time)
    bool rope = false;      // variant rope_hadamard (rope tensors + rotation given)
    bool ring = false;      // the open fabric rings the TP axis (planner::discover_tp_fabric)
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
    uint32_t row_blocks = 1;  // passes over the rows (Blocking::row_blocks)
    // Addresses of the caller's IndexerFusedResources (the same on every chip of the mesh).
    uint32_t arrive_k_fwd_addr = 0;
    uint32_t arrive_k_bwd_addr = 0;
    uint32_t arrive_w_fwd_addr = 0;
    uint32_t arrive_w_bwd_addr = 0;
    uint32_t ready_addr = 0;
    uint32_t mailbox_addr = 0;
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
    // Position tensors (uint32 ROW_MAJOR DRAM, element 0 read on device): all three given, or all absent in scalar
    // mode (IndexerFusedParams::pos_scalar).
    const std::optional<Tensor>& slot_idx;
    const std::optional<Tensor>& kv_actual_global;
    const std::optional<Tensor>& valid_global;
    // rope_hadamard only (all four present, or all absent).
    const std::optional<Tensor>& cos_matrix;
    const std::optional<Tensor>& sin_matrix;
    const std::optional<Tensor>& trans_matrix;
    const std::optional<Tensor>& rotation;
    // Preallocated outputs in return order: q (1, H, S/G, 128) bf8, weights (1, 1, S/G, H) bf16.
    const std::optional<Tensor>& q_output;
    const std::optional<Tensor>& weights_output;
    // The mailbox of the caller's IndexerFusedResources.
    const Tensor& mailbox;
};

// Outputs in return order: q, weights.
using IndexerFusedSpecs = std::vector<tt::tt_metal::TensorSpec>;
using IndexerFusedOutputs = std::vector<Tensor>;

// An input outside the support contract: raised in Python as NotImplementedError. Caller errors (Python ValueError)
// are std::invalid_argument.
struct UnsupportedAxisValue : std::runtime_error {
    using std::runtime_error::runtime_error;
};

}  // namespace ttnn::operations::experimental::indexer_fused
