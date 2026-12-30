// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Shared by the host program factory and device kernels. TensorAccessorArgs
// remain positional and start at offset zero in the order the host appends them.
#pragma once

namespace moe_tail_named_args {

// ---- row blocks (every kernel; each kernel loops over them itself) ----
inline constexpr const char* kRowBlocks = "row_blocks";
inline constexpr const char* kBlockCapacity = "block_capacity";
inline constexpr const char* kRowsBlockStrideBytes = "rows_block_stride_bytes";  // y_own's rows a block further, bytes
inline constexpr const char* kSharedExpertBlockStrideBytes = "shared_expert_block_stride_bytes";
inline constexpr const char* kOutputBlockStrideBytes = "output_block_stride_bytes";

// ---- a padded forward (padded_row_tiles.hpp; every all-to-all kernel) ----
inline constexpr const char* kSkipPadding = "skip_padding";  // 1: the padding row tiles are skipped

// ---- the latent engine (engine_common.hpp, the engine's kernels) ----
inline constexpr const char* kKHalfTiles = "k_half_tiles";               // the latent's K tiles a K half
inline constexpr const char* kRowTilesPerChunk = "row_tiles_per_chunk";  // a chip's own row tiles
inline constexpr const char* kNumChunks = "num_chunks";                  // the TP group's chips
inline constexpr const char* kEngineColumns = "engine_columns";
inline constexpr const char* kWTileBytes = "w_tile_bytes";  // W' is bfloat8_b or bfloat16
inline constexpr const char* kRingSlots = "ring_slots";
inline constexpr const char* kLatentTiles = "latent_tiles";
inline constexpr const char* kExchangeTiles = "exchange_tiles";
inline constexpr const char* kNumPairs = "num_pairs";
inline constexpr const char* kOutputTiles = "output_tiles";
// The second output group starts here. Zero selects a single group.
inline constexpr const char* kSecondFinishTile = "second_finish_tile";
inline constexpr const char* kReductionColumn = "reduction_column";
inline constexpr const char* kPanelColumns = "panel_columns";
inline constexpr const char* kResidentBlocks = "resident_blocks";
inline constexpr const char* kMaxSteps = "max_steps";
inline constexpr const char* kMaxShareTiles = "max_share_tiles";
inline constexpr const char* kInverseLatentDimBits = "inverse_latent_dim_bits";  // 1 / latent_dim, fp32 bits
inline constexpr const char* kNormEpsBits = "norm_eps_bits";                     // the rmsnorm's eps, fp32 bits

// ---- the latent engine's gather ports (gather_port_common.hpp) ----
inline constexpr const char* kTransportMask = "transport_mask";  // 0 uses the standard whole-tile schedule
inline constexpr const char* kTilesPerPacket = "tiles_per_packet";
inline constexpr const char* kLandedGroupColumns = "landed_group_columns";

// ---- the all-to-all (the workers; port_common.hpp, the ports) ----
inline constexpr const char* kOutputSlots = "output_slots";
inline constexpr const char* kRecycleSlots = "recycle_slots";
inline constexpr const char* kReadyWords = "ready_words";
inline constexpr const char* kTailLinks = "tail_links";
inline constexpr const char* kWorkerColumns = "worker_columns";
inline constexpr const char* kHasSharedExpert = "has_shared_expert";  // 1: the workers add the shared expert
inline constexpr const char* kPageBytes = "page_bytes";               // the ports' pages: bfloat16 tiles
inline constexpr const char* kPagesPerRun = "pages_per_run";
inline constexpr const char* kNumDramBanks = "num_dram_banks";

}  // namespace moe_tail_named_args
