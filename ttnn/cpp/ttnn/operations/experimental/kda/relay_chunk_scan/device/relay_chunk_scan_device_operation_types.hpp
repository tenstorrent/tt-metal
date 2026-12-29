// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <optional>
#include <variant>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt_stl/assert.hpp>

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::prim {

// The relay's persistent counters: its entry-state arrivals and its final-state arrivals (the relayed final state on
// the first rank, the final carry on every other).
inline constexpr uint32_t relay_semaphores = 2;

struct RelayGate {
    uint32_t num_heads;
    tt::tt_metal::MathFidelity math_fidelity;
    float epsilon;

    uint32_t batches(uint32_t heads) const {
        TT_FATAL(
            num_heads > 0 && heads % num_heads == 0,
            "relay_chunk_scan: num_heads {} must be positive and divide B*H = {}",
            num_heads,
            heads);
        return heads / num_heads;
    }
};

struct RelayRawOutput {
    uint32_t value_dim;
    uint32_t updates_per_token;
};

using RelayOutput = std::variant<RelayGate, RelayRawOutput>;

struct RelayChunkScanParams {
    uint32_t sequence_parallel_axis;
    uint32_t local_rows;
    uint32_t num_links;
    // The same number of correction cores per head, head by head (core j of a head forms the output gate of and
    // corrects its j-th share of the chunks), then two sender cores per link: the relay's, and the final carry's
    // second, then the relay cores (RelayPlacement::slot: each runs the hop of up to two heads of one link).
    std::vector<tt::tt_metal::CoreCoord> cores;
    RelayOutput output;
    tt::tt_metal::DataType output_dtype;
    tt::tt_metal::MemoryConfig output_mem_config;
    DeviceComputeKernelConfig compute_kernel_config;
    // L1 addresses of the caller's relay_semaphores counters, kept alive across calls: a peer counts into them before
    // this rank's call starts, and each call subtracts what it consumed.
    std::array<uint32_t, relay_semaphores> semaphore_addresses{};
    uint32_t slab_index_scale = 1;
    uint32_t slab_index_offset = 0;
};

struct RelayChunkScanInputs {
    Tensor packed;
    // Per chunk, the output for a zero seed F(0) and an identity seed F(I): height-sharded so each core's F(0) rows,
    // then its F(I) rows, are in its own L1, or interleaved [B*H, 2, local rows, K] and streamed.
    Tensor terms;
    Tensor initial_state;
    Tensor actual_start;
    // L1, height-sharded over the relay cores. Each shard holds the entries, then the final carries.
    // A barrier across the SP line separates successive calls: a predecessor can write the next entry at launch.
    Tensor landing;
    // L1, height-sharded over the correction cores, the same bytes on each: the output gate's K blocks of x and W. Only
    // used within the call: allocated right before it, it lands in whatever L1 the layer has freed by then.
    std::optional<Tensor> gate_workspace = std::nullopt;
    // The rank's final transition in complement form, which the first rank applies to the relayed final state when
    // the interval ends in a separated tail, and the optional exclusive valid end that decides it.
    Tensor final_e;
    Tensor final_b;
    std::optional<Tensor> actual_end;
    // The gated output norm: its gate x @ W from the [B, T, X] input x and the [X, H*V] weight W, and the [V] weight.
    // With gate_local, x's columns of this rank's TP slice are read from gate_local's [B, T, X / TP] instead.
    std::optional<Tensor> gate_input = std::nullopt;
    std::optional<Tensor> gate_local = std::nullopt;
    std::optional<Tensor> gate_weight = std::nullopt;
    std::optional<Tensor> norm_weight = std::nullopt;
    // initial_state is then an SP-sharded [entries, H / SP, K, V] slab (SP rank r holds heads [r * H / SP, (r + 1) * H
    // / SP)), read at its entry (zeros at actual_start == 0); the final carry is written back into the same entry, in
    // place, and the slab is returned as the carry. The other ranks send their heads of the entry to the
    // chronologically first rank over the fabric, and the final carry goes to each head's rank only.
    std::optional<Tensor> slab_index;
};

// The heads and K of a relay. A slab may hold just the V live columns of a raw K x V state.
// The K x K transition still acts on all K rows. Packed is always [B*H, K, 2K].
struct RelayStateGeometry {
    uint32_t heads;
    uint32_t key_dim;
    uint32_t state_dim;

    // A split's K x K transition replaces the consumed entry. The final K x V carry can use
    // either native or square storage. Since 0 < V <= K, the two head counts cannot overlap.
    uint32_t landing_heads(uint32_t rows) const {
        for (uint32_t count : {1U, 2U}) {
            if (rows == count * (key_dim + state_dim) || rows == count * 2 * key_dim) {
                return count;
            }
        }
        return 0;
    }
};
inline RelayStateGeometry relay_state_geometry(const RelayChunkScanInputs& in) {
    const auto& state = in.initial_state.logical_shape();
    if (!in.slab_index) {
        return {state[0], state[1], state[2]};
    }
    TT_FATAL(state.rank() == 4 && state[2] > 0, "relay_chunk_scan: slab must be [entries, H, K, V] with K > 0");
    const uint32_t key_dim = state[2];
    return {static_cast<uint32_t>(in.packed.physical_volume() / (2ull * key_dim * key_dim)), key_dim, state[3]};
}

}  // namespace ttnn::experimental::prim
