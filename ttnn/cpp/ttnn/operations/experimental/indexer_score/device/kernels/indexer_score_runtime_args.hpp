// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

// Common arguments shared by the single-chip and fused-ring factories and kernels.
namespace indexer_common {
namespace reader {
enum : uint32_t {
    Q,
    K,
    W,
    KLocal,
    BatchOffset,
    KvLength,
    LocalBatchOffset,
    ChunkMetadata,
    DeviceIndex,
    TpIndex,
    SlotMetadata,
    NumLayers,
    LayerIndex,
    ValidEnd,
    PageTable,
    ValidLength,
    Count
};
}
namespace writer {
// BlockMaxFrom: the valid length (tiles) from which the block maxima are written (block maxima output only).
enum : uint32_t { Output, KvLength, ChunkStart, StraddleQ, StraddleJump, BlockMaxFrom, Count };
}
namespace compute {
enum : uint32_t { KvLength, ChunkStart, StraddleQ, StraddleJump, BlockMaxFrom, Count };
}
}  // namespace indexer_common

// The metadata compile-time argument of compute and the writer: what the reader's mailbox carries.
namespace indexer_metadata_kind {
enum : uint32_t {
    Off,
    ChunkStart,    // all four causal values, derived from the on-device chunk start (fused ring)
    ValidEndOnly,  // kv_len capped at the on-device valid key end; the causal values stay runtime args
};
}

// The only per-core argument is the row-major core identity. Reader common
// arguments append ring metadata (fused only), then physical X/Y multicast axes.
namespace indexer_rt::reader {
constexpr uint32_t FusedRingWidth = 9;
}  // namespace indexer_rt::reader
