// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <tuple>
#include <vector>

#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>
#include <tt-metalium/memory/cross_program/global_semaphore.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::experimental {

// Fused all-to-all (head-sharded -> sequence-sharded) + per-head matmul over a ring of G devices along
// cluster_axis: device q ends with rows [q*S/G, (q+1)*S/G) of every source's chunk for all H = G*Hl heads, each
// head multiplied by its own (K, N) matrix of a replicated weight.
//
//   input_tensor           (B, Hl, S, K), bfloat16, TILE, DRAM interleaved
//   weight                 (1, H, K, N), bfloat16 or bfloat8_b, TILE, interleaved, replicated
//   memory_config          output placement (interleaved, DRAM or L1; default DRAM)
//   compute_kernel_config  default HiFi4, fp32 DEST, no approximation
//   ready_semaphore        the op's one counter kept across calls (below; required)
//   core_grid              the cores the call may use, e.g. one sub-device's (default: every worker core)
//
// Returns (B, H, S/G, N) per device, bfloat16, TILE.
//
// in_dim, out_dim: the direction of the exchange. (1, 2), the default, is the above. (2, 1) is the converse, the matmul
// first and then sequence -> heads (MLA's sparse_sdpa output through wkv_b2), for the chip at ring position r with
// attn_j the input of ring chip j:
//     out_r[0, h, T*j + t, :] = attn_j[0, H/G*r + h, t, :] @ W[0, H/G*r + h, :, :]
//   input_tensor           (1, H, T, L) per device: all heads, this chip's tokens; bfloat16 ROW_MAJOR, DRAM or L1
//                          interleaved
//   weight                 (1, H, L, V) replicated: ALL heads; bfloat8_b TILE DRAM interleaved
//   topology               of the chips along cluster_axis (cluster_axis 0 or 1; the other mesh axis may be anything):
//                          Ring if the fabric wraps that axis, Linear if it does not; num_links: 2
//   memory_config          L1 interleaved (the default for this direction) or DRAM interleaved
//   compute_kernel_config  default HiFi2, no fp32 DEST (fp32_dest_acc_en=True is refused), exact math
//   ready_semaphore        as below (required); core_grid is refused
//   concat_heads           return (1, 1, T*G, H/G*V) instead: this chip's heads concatenated along the width, as
//                          nlp_concat_heads of the per-head output would (default false)
// Returns (1, H/G, T*G, V) per device, bfloat8_b, TILE, in memory_config. Shapes: H divisible by G, T/L/V multiples of
// 32, V <= 256 (e.g. Kimi K3.1 (1, 96, 160, 512) x (1, 96, 512, 128), GLM-5.3 (1, 64, 160, 512) x (1, 64, 512, 256)),
// on a 4-chip ring.
//
// ready_semaphore: the op's only state across calls, the ready handshake of the cores that send over the fabric (a
// neighbour's ready can land before this chip's program has started, so its word stays reserved between calls): a
// GlobalSemaphore of the input's mesh, initial value 0, in L1 or L1_SMALL, on cores covering the op's port cores
// (forward) and fabric_tx cores (converse), e.g. every worker core of the sub-device the calls run on; dedicated to
// this op. Every call returns it to zero. Its word has one field per ring position, keyed by the chip that sends the
// ready, so one semaphore serves every call on one cluster_axis of the mesh, both directions and any shape; calls on
// the other axis need their own (or a device sync between them). Calls sharing it must not run concurrently. Making a
// GlobalSemaphore writes to the device, so make it before begin_trace_capture. Everything else a call uses in L1 (the
// landing ring, the arrival and done counters) is its own program's, set up at the start of every call.
Tensor all_to_all_matmul(
    const Tensor& input_tensor,
    const Tensor& weight,
    int32_t cluster_axis,
    const tt::tt_metal::GlobalSemaphore& ready_semaphore,
    tt::tt_fabric::Topology topology = tt::tt_fabric::Topology::Ring,
    int32_t num_links = 2,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config = std::nullopt,
    int32_t in_dim = 1,
    int32_t out_dim = 2,
    int32_t row_blocks = 1,
    bool concat_heads = false,
    const std::optional<tt::tt_metal::CoreRangeSet>& core_grid = std::nullopt);

// q-stem mode (MLA early-Q stem in one call): the input is the unsplit q_b_proj output, per device
//   input_tensor           (1, 1, S, Hl * (K + qk_rope_head_dim)), bfloat16, TILE, DRAM or L1 interleaved; head j's
//                          columns are [j*(K+R), (j+1)*(K+R)): nope (K = weight.shape[2]) then rope
// Returns (prefix, rope_seq) per device:
//   prefix    (1, H, S/G, N): all_to_all_matmul of the nope columns (as if split into (1, Hl, S, K) first)
//   rope_seq  (1, H, S/G, qk_rope_head_dim): the rope columns moved by the same exchange (no matmul), placed by
//             rope_memory_config (interleaved, default DRAM)
// Ring only, tile-aligned S/G; qk_rope_head_dim a positive multiple of 32.
// row_blocks: each device's S/G rows go through the exchange + matmul as row_blocks blocks inside the one launch, so a
// block's matmul overlaps the next block's exchange; S/G a multiple of 32 * row_blocks. Default 1. The caller picks it
// (measured on a 1x4 Blackhole ring: 2 for 5120-token chunks, 4 for GLM-5.3 at 10240, 1 for shorter ones; see
// row_blocks in the Python docstring); on a line it does not pay.
// The converse (all_to_all_matmul with in_dim=2, out_dim=1) takes row_blocks too: there it bounds L1 (each core holds
// two row blocks of its output instead of all T tokens), for chunks too large otherwise; T/32 a multiple of it.
std::tuple<Tensor, Tensor> all_to_all_matmul_qstem(
    const Tensor& input_tensor,
    const Tensor& weight,
    int32_t cluster_axis,
    int32_t qk_rope_head_dim,
    const tt::tt_metal::GlobalSemaphore& ready_semaphore,
    tt::tt_fabric::Topology topology = tt::tt_fabric::Topology::Ring,
    int32_t num_links = 2,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config = std::nullopt,
    const std::optional<MemoryConfig>& rope_memory_config = std::nullopt,
    int32_t row_blocks = 1,
    const std::optional<tt::tt_metal::CoreRangeSet>& core_grid = std::nullopt);

}  // namespace ttnn::experimental
