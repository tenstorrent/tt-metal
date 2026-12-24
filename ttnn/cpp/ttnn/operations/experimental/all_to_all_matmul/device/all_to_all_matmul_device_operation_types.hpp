// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>

#include <tt-metalium/workload/specification/compute_modes.hpp>
#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::experimental::all_to_all_matmul {

// What the caller chose and the entry resolved. The default key hashes all of it with the tensor specs. The plan solved
// from it (and from the mesh topology) is memoized in device/all_to_all_matmul_planner.hpp and never an attribute.
struct AllToAllMatmulParams {
    uint32_t cluster_axis = 1;
    tt::tt_fabric::Topology topology = tt::tt_fabric::Topology::Ring;
    uint32_t num_links = 2;
    tt::tt_metal::MemoryConfig output_memory_config;
    // From the caller's ttnn.ComputeConfigDescriptor (default: HiFi4, fp32 DEST, no approximation).
    tt::tt_metal::MathFidelity math_fidelity = tt::tt_metal::MathFidelity::HiFi4;
    bool fp32_dest_acc_en = true;
    bool math_approx_mode = false;
    // q-stem mode (MLA early-Q): 0 = off (the input is (B, Hl, S, K)). Else the input is the unsplit q_b_proj output
    // (1, 1, S, Hl * (K + qk_rope_head_dim)) and the op also returns rope_seq (1, H, S/G, qk_rope_head_dim): the
    // rope columns of every head moved by the same exchange, no matmul, placed by rope_memory_config.
    uint32_t qk_rope_head_dim = 0;
    tt::tt_metal::MemoryConfig rope_memory_config;
    // q-stem mode: each device's S/G rows go through the exchange + matmul as row_blocks blocks of S/G/row_blocks rows
    // inside the one launch, so a block's matmul overlaps the next block's exchange. 1 = one block (the default).
    uint32_t row_blocks = 1;
    // Direction: in_dim=1, out_dim=2 (heads -> sequence, then the matmul; the default) or in_dim=2, out_dim=1 (the
    // converse: the matmul first, then sequence -> heads; AllToAllMatmulConverseProgramFactory).
    uint32_t in_dim = 1;
    uint32_t out_dim = 2;
    // Converse only: the output is (1, 1, T*G, H/G*V), this chip's heads concatenated along the width
    // (nlp_concat_heads of the per-head (1, H/G, T*G, V) output).
    bool concat_heads = false;
    // L1 address of the caller's ready_semaphore, the op's only state across calls (the ports' / fabric_tx cores' ready
    // handshake; everything else is the call's program's). Kernels take it as a runtime arg, which a program-cache hit
    // does not refresh, so it is part of the key: a semaphore at another address gets its own program.
    uint32_t ready_semaphore_address = 0;
    // Forward only: the cores the program may use (every worker core when empty), e.g. one sub-device's.
    std::optional<tt::tt_metal::CoreRangeSet> core_grid;

    bool is_converse() const { return in_dim == 2 && out_dim == 1; }
};

struct AllToAllMatmulInputs {
    // (B, Hl, S, K), bf16 TILE DRAM interleaved; q-stem mode: (1, 1, S, Hl * (K + R)), DRAM or L1 interleaved;
    // converse: (1, H, T, L) bf16 ROW_MAJOR, DRAM or L1 interleaved (all heads, this chip's tokens)
    const Tensor& input;
    const Tensor& weight;  // (1, H, K, N), replicated, TILE interleaved
};

// A valid call outside what the op supports today (dtype, layout, placement, topology, ring size, num_links): raised
// in Python as NotImplementedError. Malformed calls (shape mismatches, bad values) raise std::invalid_argument.
struct UnsupportedConfiguration : std::runtime_error {
    using std::runtime_error::runtime_error;
};

}  // namespace ttnn::operations::experimental::all_to_all_matmul
