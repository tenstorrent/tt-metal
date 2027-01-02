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
    Count
};
}
namespace writer {
// BlockMaxFrom: the valid length (tiles) from which the block maxima are written (block maxima output only).
enum : uint32_t { Output, KvLength, ChunkStart, StraddleQ, StraddleJump, BlockMaxFrom, Count };
}  // namespace writer
namespace compute {
enum : uint32_t { KvLength, ChunkStart, StraddleQ, StraddleJump, BlockMaxFrom, Count };
}
namespace gather {
// The two kernels share the prefix fields. Reader arguments continue with the slot, sender arguments with K receivers.
enum : uint32_t { Scratch, Arrived, Started, ValidPages, Prefix, Receivers };
enum : uint32_t { Local = Receivers, LocalOffset, Layers, Layer, Slot };
}  // namespace gather
}  // namespace indexer_common

// The only per-core argument is the row-major core identity. Reader common
// arguments append ring metadata (fused only), then physical X/Y multicast axes.
namespace indexer_rt::reader {
constexpr uint32_t FusedRingWidth = 9;
}  // namespace indexer_rt::reader
