// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt-metalium/program_descriptors.hpp>

#include "aten_mm_device_operation_types.hpp"

namespace ttnn::operations::aten_mm {

// Height-sharded mode (A in L1, height-sharded): A (M_total x K), the residual and the output (M_total x N) are
// height-sharded on one grid with the same shard height (M_total = A's leading dims folded into M), so core i owns
// rows [i * S, (i + 1) * S) of all three. Their CBs are globally allocated on the shards: A and the residual are read
// in place and the output is packed in place, with no copies. Each core computes its rows over the whole K and N:
// relu?(A_rows @ B + bias + residual_rows), rounded once. B (+ the bias row) streams through every core in chunks of
// output columns, multicast over up to four channels in turn, each from a fixed sender that reads its next chunk
// from DRAM while the others send.
struct AtenMmShardedProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const AtenMmParams& attrs, const AtenMmInputs& t, Tensor& output);

    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const AtenMmParams& attrs,
        const AtenMmInputs& t,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

// L1, height-sharded, with a shard spec: A's (and then the residual's and the output's) sharded form.
bool is_l1_height_sharded(const tt::tt_metal::MemoryConfig& mc);

// The sharded mode's chunking of B, from the per-core tile counts: nc output columns per chunk (B's K x nc tiles plus,
// with a bias, the nc bias tiles: about a quarter of the total, 24 to 128 KB), num_chunks = Nt / nc, and the
// sub-block width w_max (fp32 DEST: 4 tiles, 8 with full-sync DEST).
struct ShardedChunking {
    uint32_t nc = 0, num_chunks = 0, w_max = 0, chunk_tiles = 0;
};
ShardedChunking sharded_chunking(uint32_t kt, uint32_t nt, bool has_bias, bool full_sync, uint32_t tile_bytes);

}  // namespace ttnn::operations::aten_mm
