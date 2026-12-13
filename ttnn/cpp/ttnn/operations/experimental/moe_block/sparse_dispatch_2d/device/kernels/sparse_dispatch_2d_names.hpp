// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Named arguments for the ports and optional codec workers. Mesh geometry is shared.
// The dataflow kernels also use worker_x/y (virtual origin). The compute kernel uses
// mesh_rows/columns, waves, pieces and groups_per_piece to size each codec pass.
// Only the reader takes plan_cb and plan_bytes. The sender additionally needs stage_cb,
// manifest_batch, straight_batch, raw_packets, encoded_packets and rows_per_packet.
// Positional arguments hold the X and Y span tables followed by tensor accessors.
#pragma once

namespace sparse_dispatch_2d_names {

inline constexpr const char* kMeshRows = "mesh_rows";
inline constexpr const char* kMeshColumns = "mesh_columns";
inline constexpr const char* kRowsPerChip = "rows_per_chip";
inline constexpr const char* kWaves = "waves";
inline constexpr const char* kPieces = "pieces";
inline constexpr const char* kGroupsPerPiece = "groups_per_piece";
inline constexpr const char* kWorkerX = "worker_x";
inline constexpr const char* kWorkerY = "worker_y";
inline constexpr const char* kXHops = "x_hops";
inline constexpr const char* kYHops = "y_hops";
inline constexpr const char* kRouteWords = "route_words";
inline constexpr const char* kWrapX = "wrap_x";
inline constexpr const char* kWrapY = "wrap_y";
inline constexpr const char* kIncomingCb = "incoming_cb";
inline constexpr const char* kInputCb = "input_cb";
inline constexpr const char* kQueueCb = "queue_cb";
inline constexpr const char* kEncodedCb = "encoded_cb";
inline constexpr const char* kOutputCb = "output_cb";
inline constexpr const char* kRelaySem = "relay_sem";
inline constexpr const char* kRelayReadSem = "relay_read_sem";
inline constexpr const char* kWaveSem = "wave_sem";
inline constexpr const char* kWaveReadSem = "wave_read_sem";
inline constexpr const char* kManifestCb = "manifest_cb";
inline constexpr const char* kRowsCb = "rows_cb";
inline constexpr const char* kMetaCb = "meta_cb";
inline constexpr const char* kRowBytes = "row_bytes";
inline constexpr const char* kGroup = "group";
inline constexpr const char* kPlanCb = "plan_cb";
inline constexpr const char* kPlanBytes = "plan_bytes";
inline constexpr const char* kStageCb = "stage_cb";
inline constexpr const char* kManifestBatch = "manifest_batch";
inline constexpr const char* kStraightBatch = "straight_batch";
inline constexpr const char* kRowsPerPacket = "rows_per_packet";
inline constexpr const char* kRawPackets = "raw_packets";
inline constexpr const char* kEncodedPackets = "encoded_packets";

}  // namespace sparse_dispatch_2d_names
