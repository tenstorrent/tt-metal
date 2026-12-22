// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The plan rule of the codegen conv2d (plan_of and the plan rules it calls). It decides which design a call gets and
// every field of its plan: the base design (regimes WS2D, BAND, UNBAND, TAPS and its spans: PlanKind::Base), PADGRID
// (PlanKind::Pad, with STAIR and BLOCKS, and its row pass for a tiled input), PLANES (PlanKind::Planes, with its
// wave), NEO_CHANNELS (PlanKind::NeoChannels, with its head-first wave), KSPLIT (PlanKind::Ksplit: its K groups, the
// K slice's geometry and the call's own), LANES (PlanKind::Lanes: the weights as two lanes the engines follow),
// SPANS in place (PlanKind::Spans) and COLUMNS (PlanKind::Columns: the output's channel tiles dealt to the grid's
// columns, a weight stream each). Each design's program is built by its factory (conv2d_codegen_program_factory.cpp,
// conv2d_codegen_padgrid.cpp, conv2d_codegen_planes.cpp, conv2d_codegen_neo_channels.cpp, conv2d_codegen_ksplit.cpp,
// conv2d_codegen_lanes.cpp and at stride 2 conv2d_codegen_lanes_s2.cpp and conv2d_codegen_lanes_s2p.cpp,
// conv2d_codegen_spans.cpp, conv2d_codegen_columns.cpp and at stride 2 conv2d_codegen_columns_s2.cpp, both over the
// streams of conv2d_codegen_stream.cpp).
//
// Every quantity is a function of the call's static parameters (shapes, dtypes, layouts, placements, the device's
// grid and its static L1 sizes). The arithmetic is in double precision, term by term in a fixed order, each operation
// rounded on its own (no fused multiply-adds: conv2d_codegen_plan.cpp), so that ties between plans fall one way.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ttnn::operations::experimental::quasar::conv2d_codegen {

using i64 = std::int64_t;

inline constexpr i64 kTile = 32;
inline constexpr i64 kFace = 16;
// The largest ring on the compute side: a uint16 extent in 16 B units.
inline constexpr i64 kRingCap = 1'048'560;
// The most tiles of a block of a BLOCKED ring that a NEO packs or unpacks (the count of one tile-counter operation)
inline constexpr i64 kRingBlockTiles = 1023;
// L1 kept back from the unreserved region for the runtime's own use.
inline constexpr i64 kL1ReserveBytes = 65536;
// An output sent to the native op's shards by the writers (Plan::out_through_writer): the most tiles of one write. A
// cluster's writer issues a block's writes as the block comes and waits for all of them at its end.
inline constexpr i64 kOutWriteMostTiles = 16;

// The thread plan: 4 gather readers (thread t feeds NEO t), 1 weight reader, 4 NEOs, 1 writer.
inline constexpr i64 kReaders = 4;
inline constexpr i64 kWeightReaders = 1;
inline constexpr i64 kCompute = 4;
inline constexpr i64 kWriters = 1;

// The block knobs and the rule's constants, each defined once here.
inline constexpr i64 kUnitTileRows = 1;
inline constexpr i64 kOutDepthSubblocks = 2;
inline constexpr i64 kWindowTilesDepth = 1;
inline constexpr i64 kWindowDepthUnits = 2;
inline constexpr i64 kTapsWindowDepthUnits = 3;
// TAPS with spans: a NEO runs its units as spans first, from the cluster's band, and the gather reader gathers the
// units over the padded taps alone: a ring of as many of them as a NEO's run mostly has, so that its reader thread has
// them gathered while the NEO is in its spans units.
inline constexpr i64 kSpansWindowDepthUnits = 4;
inline constexpr i64 kBandStageInflight = 8192;
inline constexpr i64 kBandStageBatchMin = 8;
inline constexpr i64 kBandStageBatchMax = 256;
inline constexpr i64 kBandReadBytes = 4096;
// TAPS with spans: the rounds of cb_band in a step. A gather thread stages a step's rows of its own and waits for them
// before the next step, and the writer hart pushes a step once every thread's rows have landed: few rounds, so that a
// NEO's first units find their rows while the rest of the band is on its way.
inline constexpr i64 kBandPushRounds = 2;
// TAPS with spans: the bytes of the word in which the writer hart hands the gather reader the L1 address of the band's
// ring (a scratchpad of the program).
inline constexpr i64 kBandBaseBytes = sizeof(std::uint32_t);
inline constexpr i64 kBandChunkMinStagedBytes = 2560 * 1024;
inline constexpr i64 kGatherInflight = 8192;
inline constexpr i64 kGatherInflightMin = 8;
inline constexpr i64 kGatherInflightMax = 256;
inline constexpr i64 kLeanBandStickBytes = 2048;
inline constexpr i64 kLeanShardStickBytes = 512;
inline constexpr i64 kUnbandInDepth = 2;
inline constexpr i64 kWmcMinSliceTiles = 16;
inline constexpr i64 kWmcShareTiles = 64;
inline constexpr i64 kWmcShareTilesTaps = 48;
inline constexpr i64 kWmcShareMinTiles = 16;
inline constexpr i64 kWmcBiasInjectMinTiles = 64;
inline constexpr i64 kWmcMaxRects = 3;
// The head-first wave: the most shares a group, one landing word each (the semaphores wmc_w<j>). The weight reader is
// built with it (CONV2D_WMC_HEAD_MAX_SHARES) and checks it against the words it declares.
inline constexpr i64 kHeadMaxShares = 9;
inline constexpr i64 kWmcDramReaders = 6;
// The injectors reading at once up to which each reads its share bank by bank (the DRAM's banks: one a reader).
inline constexpr i64 kWmcBankReaders = 2;
// PADGRID's STAIR: the most passes a NEO runs. The compute kernel keeps a table of them (it is built with the cap,
// stair_max_passes, and checks that the table fits its stack).
inline constexpr i64 kPadgridStairMaxPasses = 8;
// PADGRID's STAIR: the most pieces of the compaction a padded tile-row may have (Plan::row_pieces). The writer keeps a
// pass's tile-rows of pieces a thread (it is built with the cap, stair_row_pieces, and checks that the tables of the
// longest pass fit its data segment).
inline constexpr i64 kPadgridStairRowPieces = 10;
inline constexpr i64 kMinWindowDepthBlocks = 1;
inline constexpr i64 kWmcSelfMax = 1;
// PADGRID's row pass (Geometry::in_untilize). A cluster's ready block is one more entry of its band's ring, behind
// the band (the one buffer whose place in L1 both a NEO and the band reader know): the cluster's word, then a word a
// NEO, which the NEO sets to the launch's nonce once it has converted its tile-rows of the cluster's shard (the
// cluster's word follows when all have), then a landing slot of kRowPassReadyWords words for each shard a band reader
// asks about: a band takes its sticks from kRowPassMaxSources shards at most.
inline constexpr i64 kRowPassReadyWords = kCompute;
inline constexpr i64 kRowPassMaxSources = 15;
inline constexpr i64 kRowPassReadyEntries = 1;
// The most tiles of a Dest section the pass fills: a half of a 16-bit Dest, so that the next section is unpacked while
// this one is packed. A tile-row of the input must fit one section.
inline constexpr i64 kRowPassSectionTiles = 8;
// LANES: the weights' parts travel as streams, a lane a DRAM bank or one stream of both banks.
inline constexpr i64 kLanes = 2;
// The channel tiles an engine takes a pass, over a row group of its cluster's shard.
inline constexpr i64 kLanesNeoChannelTiles = 2;
// A part: the tiles of one K tile for a pass or two of every engine of a cluster (a group of a bank's channel tiles,
// or both banks' tiles where the call has fewer).
inline constexpr i64 kLanesPartTiles = kCompute / kLanes * kLanesNeoChannelTiles;
// The most tile-rows of a row group: with an engine's two channel tiles of 16-bit accumulators, half of DEST.
inline constexpr i64 kLanesMostRows = 4;
// The grid the lanes' map is made for.
inline constexpr i64 kLanesGridX = 8;
inline constexpr i64 kLanesGridY = 4;
// The slots whose reads a reader keeps in flight: a plan's default, which the reader of one stream keeps at stride 2;
// the readers of the one sender and of its feeder; and the reader of one stream at stride 1.
inline constexpr i64 kLanesReadWindow = 5;
inline constexpr i64 kLanesOneSenderReadWindow = 6;
inline constexpr i64 kLanesOneStreamReadWindow = 8;
// The packets a sender hart keeps unacknowledged.
inline constexpr i64 kLanesLoneSendWindow = 4;
// LANES, the spread (Plan::lanes_spread). The most tile-rows of other clusters' shards a cluster computes: a cluster
// without a shard takes one of each grid row above it, six accumulators a NEO.
inline constexpr i64 kLanesForeignRows = 3;
// The K tiles of such a row that its mover hart reads at a time and counts as one turn.
inline constexpr i64 kLanesTurnTiles = 4;
// The packets of results a mover keeps unacknowledged on their way home: of the rows of a lane's last group, which
// travel when the lanes have ended, and of the rows of every group before it, which travel while the lanes still
// stream.
inline constexpr i64 kLanesMoveWindow = 4;
inline constexpr i64 kLanesMoveStreamWindow = 2;
// The most foreign rows a NEO counts as packed over a call (the kernels' count has four bits: conv2d_lanes.hpp).
inline constexpr i64 kLanesMostPackedRows = 15;
// LANES: how the weights' parts reach the clusters.
//   OneStream   the parts of both banks as one stream, read by one core and multicast by one of its harts into the
//               whole grid; a cluster's engines share the stream's groups over the row groups of its shard.
// The other is two streams, a lane a bank, an engine pair of a cluster a lane:
//   OneSender   one core sends both lanes to every core, a multicast channel and a hart a lane; it reads one bank
//               itself and gets the other lane from the core beside it, the feeder, which reads that bank.
enum class LanesMode { OneStream, OneSender };
const char* lanes_mode_name(LanesMode mode);
// LANES, OneSender: the cores (x, y) of the one sender and of its feeder on a grid: side by side in the middle of its
// last row.
constexpr std::array<std::pair<i64, i64>, 2> lanes_one_sender_seats(i64 grid_x, i64 grid_y) {
    return {{{grid_x / 2, grid_y - 1}, {grid_x / 2 - 1, grid_y - 1}}};
}
// LANES at stride 2, a 3x3 window: the call is computed WHERE ITS INPUT LIES (Plan::lanes_local: the cores of the
// input's shards compute, each the output rows about its own shard, and the cores of the output's shards read their
// rows home). The most tile-rows of a core (a bit each in the kernels' masks of a band's tiles), and the bytes of
// one read.
inline constexpr i64 kLanesLocalMostRows = 16;
inline constexpr i64 kLanesLocalReadBytes = 8192;
// SPANS in place (PlanKind::Spans): the most tile-rows of a pass (a pass holds them x two channel tiles in half of
// DEST); the most input rows a cluster stages ahead of its own rows, and behind them (its seam rows), where it reads
// its own rows in place; the most reads that stage a cluster's rows; the tiles of a packet of the weights' multicast,
// and the most packets of it (the mark rides in the last one, alone); the sticks a load may read past its input row
// (a crossing tile-row's first half is unpacked as a whole tile, whose second half reads that far on): kept free
// behind the staged rows, and inside the shard behind every row a cluster reads in place.
inline constexpr i64 kSpansPassRows = 4;
inline constexpr i64 kSpansSeamRows = 3;
inline constexpr i64 kSpansSeamPieces = 8;
inline constexpr i64 kSpansPacketTiles = 4;
inline constexpr i64 kSpansMaxPackets = 7;
inline constexpr i64 kSpansSlackSticks = 16;
// COLUMNS: the grid its map is made for. Every core computes, a part of the padded tile-rows each, a part a grid
// row; the cores of the last row are the columns' injectors too.
inline constexpr i64 kColumnsGridX = 8;
inline constexpr i64 kColumnsGridY = 4;
// The slots whose reads a column's reader keeps in flight.
inline constexpr i64 kColumnsReadWindow = 5;
// The packets a column's sender keeps unacknowledged: multicast packets, and packets that are a unicast write.
inline constexpr i64 kColumnsSendWindow = 4;
inline constexpr i64 kColumnsUnicastSendWindow = 2;
// The harts of a core that bring the real rows of its shard of the output home (the first of them gathers the band
// before): every data-movement hart of a core that only computes (one fewer where the columns are relayed: the
// relay's), and on an injector those its reader and sender leave.
inline constexpr i64 kColumnsMoveThreads = 6;
inline constexpr i64 kColumnsInjectorMoveThreads = 4;
// The NoC transaction ids of those harts' requests on the way home, a hexadecimal digit a hart from the first one up:
// of a core that only computes, and of an injector. An id's count of unacknowledged requests is a core's, and the
// runtime leaves kernels the ids 1 to 7, so the harts of a core take different ones among those, and none that the
// column's stream takes there (device/kernels_codegen/conv2d_lanes.hpp: its reader 1 and 4, its sender 2, which a
// core that passes the stream on takes too). The band's reads take 6, a chain's 6 and 7: the hart that gathered the
// band keeps 6 for its way home, and a hart beside a chain's takes one of the two only once the band is whole.
// So the harts of a core that only computes take 6, 1, 3, 4, 5 and, where no core passes a stream on and there is a
// sixth, 2; an injector's take 6, 3, 5 and 7. The movers' kernel checks what it is dealt
// (device/kernels_codegen/conv2d_columns_move.cpp).
inline constexpr i64 kColumnsHomeTrids = 0x254316;
inline constexpr i64 kColumnsInjectorHomeTrids = 0x7536;
// The most sweeps of a column's engines along K (a pair of the column's channel tiles a sweep).
inline constexpr i64 kColumnsMostSweeps = 2;
// COLUMNS at stride 2: the most sweeps of a column's engines along K. A NEO counts the sweeps it has
// packed in a field of a few bits (conv2d_lanes.hpp: lanes::packed_count_mask), and a column's slots are a sweep's
// K tiles and bias for every sweep.
inline constexpr i64 kColumnsStridedMostSweeps = 4;
// COLUMNS, the 3x3 window at stride 2: the bands of a core's store (a parity class of the input each). And the
// channel tiles of a unit of the holders' pass of every plan at stride 2, the LanesPlan's too (half of DEST:
// device/kernels_codegen/conv2d_s2_pass.hpp).
inline constexpr i64 kColumnsStridedBands = 4;
inline constexpr i64 kColumnsPassUnitTiles = 8;
// A slot's mark, and the most bytes of a slot's packet: a column of more channel tiles has more groups, not larger
// packets (twice the firmware's packet, which the sender's hart sets its command buffer to: conv2d_lanes_send.cpp).
inline constexpr i64 kColumnsMarkBytes = 64;
inline constexpr i64 kColumnsPacketCap = 16384;
// COLUMNS: how an injector's packets reach the other clusters of its column.
//   Multicast        one multicast a packet, every column's injector on the runtime's multicast channel.
//   Relay            a unicast write to the next cluster of the column alone, on the runtime's unicast write channel:
//                    every cluster but the last sends a packet on to the next one once it is whole in its own store.
// The relay is the plan's: a NIU sends a packet once whatever the column's length, and the stream takes no multicast
// reservation.
enum class ColumnsDelivery { Multicast, Relay };
const char* columns_delivery_name(ColumnsDelivery delivery);
inline constexpr ColumnsDelivery kColumnsDelivery = ColumnsDelivery::Relay;
// COLUMNS: the real output rows go from the cores' stagings into the output's shards by reads: the core of each shard
// reads its rows from the stagings, a column at a time as the columns pack. The stream's packets are then the only
// writes of the program while engines still follow the stream's marks.
// COLUMNS: the band down a CHAIN (device/kernels_codegen/conv2d_columns_store.hpp). The cores of a grid row hold the
// same band. With a chain the cores of two columns side by side in the middle of the grid gather it from the
// holders, each the head of a line of cores that goes outward along its row, and every other core copies it from
// the core before it in its line, in blocks of about kColumnsChainBlockBytes of the band region. A core answers its
// readers one at a time, so every core has one copier at most: a head gathers for one line.
// The calls at stride 2 take their bands so (a band is what their engines wait for). The 3x3 window at stride 1
// does not: its band is a fifth of its column's stream, and the stream's end is what its engines end on.
inline constexpr i64 kColumnsChainHeadWest = 3;  // the head of the line that goes to column 0
inline constexpr i64 kColumnsChainHeadEast = 4;  // the head of the line that goes to the grid's last column
inline constexpr i64 kColumnsChainBlockBytes = 16384;

enum class Source { Shard, L1, Dram };
// Where the op puts an input that comes from the host: None for an input on the device.
enum class HostUpload { None, L1Shards, Dram };

// Everything the call fixes, independent of the plan.
struct Geometry {
    i64 n = 0, h = 0, w = 0, c_in = 0, c_out = 0;
    i64 kh = 0, kw = 0, sh = 0, sw = 0, pt = 0, pb = 0, pl = 0, pr = 0, dh = 0, dw = 0;
    i64 h_out = 0, w_out = 0;
    i64 tile_bytes = 0;
    i64 elem_bytes = 0;
    i64 in_shard_rows = 0;
    i64 in_shard_bytes = 0;
    bool fp32_dest_acc_en = false;
    bool has_bias = false;
    Source source = Source::Shard;
    i64 in_pitch = 0;
    bool tiled = false;
    i64 in_w_stride = 0;
    HostUpload host_upload = HostUpload::None;
    // PADGRID's row pass: the input came in tile layout, in L1 height shards of whole tile-rows that the call gives up.
    // Every cluster's NEOs untilize their own shard in place before anything reads it, and the plan is the one of the
    // same sticks row-major (tiled is false, in_pitch a stick's bytes): the band readers take their sticks from the
    // converted shards once the shards' clusters say they are ready.
    bool in_untilize = false;
    // The cores (x, y) of a height-sharded input's shards, in shard order.
    std::vector<std::pair<i64, i64>> in_shard_cores;
    // The shards in which the native op returns the call's output, where those are height shards in L1 on the grid's
    // first cores row by row: a shard's tile-rows, and the cores of their grid (a trailing core may hold no shard).
    // 0: the native op's output is not that. A plan that packs exactly these shards returns the native op's output,
    // and so does one whose writers send what its clusters pack there (Plan::out_through_writer); a plan that does
    // neither is not the call's (the route leaves the call to the native op).
    i64 native_out_rows = 0, native_out_cores = 0;
    bool in_shards_by_plan = false;
    bool taps_regime = false;
    // TAPS with spans (conv2d_taps_spans.hpp): a unit whose tile-rows each lie in one output row reads the spans of
    // its window rows in the cluster's band, which is staged row by row at a pitch of band_row_sticks sticks, and is
    // multiplied with the window's dense K tiles; any other unit is gathered as TAPS gathers it, with the padded taps.
    // The prepared weight holds both: the dense K tiles (span_tiles), then the padded taps.
    bool spans_regime = false;
    // TAPS with spans: the sticks from one row to the next in the cluster's band (0 without spans): the input row, up
    // to whole L1 rows of 32 values, the unit in which the fused unit's unpack addresses a tile, and to a round of
    // the band (a row of each thread) of whole tiles, the unit in which the ring is pushed and waited for.
    i64 band_row_sticks() const;

    bool banded() const;
    bool unband() const { return tiled; }
    i64 source_sticks() const;
    i64 m() const { return n * h_out * w_out; }
    i64 m_t() const;
    i64 taps() const { return kh * kw; }
    i64 c_in_t() const;
    bool dense() const;
    i64 stick_bytes() const { return c_in * elem_bytes; }
    i64 stick_faces() const;
    i64 entry_slack_bytes() const;
    // TAPS with spans: the dense K tiles of the window (0 without spans), the share of the units read as spans,
    // the share of the tile-rows gathered as shared runs (those in one output row of the other units), and the K
    // tiles a tile-row is multiplied with on average (k_t() without spans).
    i64 span_tiles() const;
    double span_share() const;
    double shared_runs_share() const;
    double product_tiles() const;
    double window_tiles() const;
    i64 gather_reads() const;
    double gather_runs() const;
    i64 k() const { return taps() * c_in; }
    i64 k_t() const;
    i64 entry_tiles() const;
    i64 row_entries() const;
    i64 n_t() const;
};

// NeoChannels: a cluster's NEOs (its compute engines) split its output channels (N) between them, each NEO over all
// of the cluster's rows; in the base design each NEO takes its own rows over all of the cluster's channels. A cluster
// takes rounds_per_group units of m_b tile-rows: row-pairs (m_b = 2), or single tile-rows (m_b = 1) where an odd count
// of them leaves the busiest cluster less work than whole row-pairs do. With g_n N groups the clusters (m, 0) ..
// (m, g_n - 1) take the same tile-rows, cluster (m, n) on N group n's n_b() channel tiles: each takes in that part of
// the weight slice only, N group 0's clusters hold the output's shards, and the others send their tiles there.
// Lanes (a matrix product on an input in L1, tiled or row-major in shards of whole tile-rows, whose height shards
// are the output's): every cluster that holds a shard computes its own tile-rows where they lie, in passes of two
// channel tiles over up to four tile-rows, each one sweep along K; the weights reach it as two lanes (the DRAM's two
// banks, each read by one injector core) or as one stream of both banks, multicast part by part in the order the
// engines' passes take them (conv2d_codegen_lanes.hpp). With the spread a holder's last tile-row is computed by
// another cluster, or half of it, and written to its place (LanesWork), for the first groups of a lane's channel
// tiles. At stride 2 (lanes_strided: a 1x1 or a 3x3 window on a tiled input) the engines of the input's cores copy
// the kept sticks into planes and the cores of the output's shards gather their rows of them and compute
// (conv2d_codegen_lanes_s2.cpp), or (lanes_local, a 3x3 window) the cores of the input's shards compute and the
// cores of the output's shards read their rows home (conv2d_codegen_lanes_s2p.cpp).
// Columns (a 3x3 window at stride 1 with one zero of padding on a tiled input in L1, one tile-row a shard, whose
// weights are far more than a cluster's interface takes while the DRAM's banks give them; and at stride 2 a 1x1 or
// such a 3x3 window, columns_strided): the output's channel tiles are dealt to the grid's columns; the core of a
// column in the grid's last row reads the column's weight tiles from both banks and sends them, K tile by K tile, to
// the column's other cores; every core of the column computes a part of the output positions in one sweep along K
// (at stride 1 its window tiles tilized from a padded band that it gathers from row-major copies of the input's
// shards); the real output rows go from where they were computed into the output's shards (conv2d_codegen_columns.hpp,
// conv2d_codegen_columns_s2.cpp).
enum class PlanKind { Base, NeoChannels, Ksplit, Planes, Pad, Lanes, Spans, Columns };

// SPANS in place: a cluster's tile-rows of the output and the input rows they read (counted over the whole input,
// image after image): in_count rows from in_first, of which local_count from local_first are the cluster's own: they
// lie whole in its shard of the input. top_last is the last row that the first half of a crossing tile-row of the
// cluster reads (-1: none): the tilize of that half reads kSpansSlackSticks sticks past its row, so a row up to
// top_last is the cluster's own only with as many sticks of the shard behind it. The rows before the cluster's own
// (head) and behind them (tail) are its seam rows, which it stages. Staged (Plan::spans_staged): no row is the
// cluster's own, all are head rows.
struct SpansCluster {
    i64 first_row = 0, rows = 0;
    i64 in_first = 0, in_count = 0;
    i64 local_first = 0, local_count = 0;
    i64 top_last = -1;
    i64 head() const { return local_first - in_first; }
    i64 tail() const { return in_first + in_count - local_first - local_count; }
};

// SPANS in place: one read that stages seam rows of a cluster: `sticks` sticks of the input from stick `first` on
// (they lie in one shard), `to` sticks into the store's room for the seam rows. A cluster's head rows are staged from
// the room's start on, its tail rows from the plan's spans_head rows on, a row an input row's sticks after the other.
struct SpansPiece {
    i64 first = 0, sticks = 0, to = 0;
};

const char* plan_kind_name(PlanKind kind);

// The terms of a plan's limit, by name (absent terms are not part of the limit).
struct LimitTerms {
    double engine = 0, gather = 0, weight = 0, stage = 0, part = 0;
    std::optional<double> deliver, land, compact;
    double max() const;
};

// LANES: what a cluster computes (Plan::lanes_work). `rows` whole tile-rows: the first `own_rows` of them of its own
// shard, where they lie, the others FOREIGN: tile-rows of other clusters' shards, which its mover hart reads into its
// store and whose output it writes to their homes. `half`: one more tile-row of which each of its NEOs has one
// channel tile: 1, the next row of its own shard (the row's home; the holder beside it computes the other channel
// tiles); 2, a foreign row (that holder). `foreign`: the foreign tile-rows as tile-rows of the call: the whole ones,
// or the one half row.
struct LanesWork {
    std::pair<i64, i64> core;  // (x, y)
    i64 rows = 0;
    i64 own_rows = 0;
    i64 half = 0;
    std::vector<i64> foreign;
};

// LANES computed where the input lies: the rows a core of the input's shards computes (Plan::lanes_local_deal).
// `rows` padded rows of its own grid: the output's rows from row `row0` on (counted over the whole output, image
// after image), with the local row `zero_row` a row of zeros where the run crosses from an image into the next
// (-1: it crosses none). No rows: the core computes nothing.
struct LanesLocalRows {
    i64 row0 = 0;
    i64 rows = 0;
    i64 zero_row = -1;
};

// A plan of any design: the base plan's fields, with the fields of the other designs where `kind` says. Each method
// is the base design's, with each other design's override chosen by `kind`.
struct Plan {
    PlanKind kind = PlanKind::Base;
    Geometry geo;
    i64 g_m = 1, g_n = 1, rounds_per_group = 1, m_b = 1;
    // A base plan with its window in place: the tile-rows of an M group, not whole rounds (rounds_per_group is then
    // the rounds that would hold them). 0: the plan deals rounds. A group of a multiple of C tile-rows is dealt to the
    // group's NEOs in runs of tile-rows (NEO t takes tile-rows [t q, (t + 1) q) of the group, q = neo_tile_rows()); a
    // group of any other count of tile-rows is dealt in runs of cells (cells_dealt)
    i64 group_rows_dealt = 0;
    // A base plan that deals cells of a gathered window (window_block without window_in_place): the gather reader
    // fills cb_window_rows with the group's tile-rows, one entry each, and every NEO sees them all. Its cells are
    // dealt by channel tiles: NEO t takes a C-th of the cluster's strips of channel tiles on all the group's
    // tile-rows; the block lies in groups of tile-rows, one a reader thread (conv2d_cells::group_rows), and a strip's
    // cells on each are cut into passes as a run
    bool window_gathered = false;
    bool out_dram = false;
    bool weight_mcast = false;
    i64 grid_x = 0;
    // PADGRID: wp, the padded row's sticks; group_rows_pad, an M group's padded tile-rows where they are not whole
    // rounds (whole images, or a cut of STAIR's own), else 0; stair, the group's tiles dealt to the NEOs as passes of
    // one staircase path (STAIR) instead of the slots of its rounds; blocks, a STAIR plan whose passes are blocks of
    // whole tile-rows instead of runs of that path (BLOCKS, block_deal). head_first: the plan as the head-first wave
    // reads it (its own shares, readers, pipe and bias injector: head_rows, head_readers, wmc_pipe, wmc_bias_inject),
    // set by the program factory only
    i64 wp = 0, grid_cores = 0, group_rows_pad = 0;
    bool stair = false;
    bool blocks = false;
    bool head_first = false;
    // KSPLIT: the K groups and the call's own geometry (geo is the K slice's)
    i64 g_k = 2;
    std::optional<Geometry> full;
    // LANES: its parameters. lanes_mode: how the weights' parts travel (LanesMode). lanes_read_window: the DRAM
    // reads a reader keeps in flight. lanes_send_window: the packets a sender hart keeps unacknowledged.
    // lanes_spread: the tile-rows are spread (lanes_work): a holder of a full shard computes all its tile-rows but the
    // last in place, and the last ones are computed by the clusters without a shard, by a holder of fewer rows, or
    // half by their home and half by the holder beside it. lanes_spread_groups: the groups of a lane's channel tiles
    // for which they are spread so: every group of it (none without the spread).
    LanesMode lanes_mode = LanesMode::OneSender;
    i64 lanes_read_window = kLanesReadWindow;
    i64 lanes_send_window = kLanesLoneSendWindow;
    // lanes_bias_rows: only a lane's first group has a bias slot; a later group's bias rows ride in the slot before
    // its first K tile (with two lanes that every core gets by multicast).
    bool lanes_bias_rows = false;
    // LANES at stride 2 (conv2d_codegen_lanes_s2.cpp): a 1x1 window at stride 2 on a tiled input.
    // The cores that compute are the OUTPUT's (lanes_out_cores, the native op's shards of lanes_out_rows tile-rows):
    // the engines of every core that holds input first copy the even sticks of its shard into rows of the store,
    // each computing core gathers the sticks of its positions from those, and the lanes' loop runs on what it
    // gathered.
    bool lanes_strided = false;
    i64 lanes_out_rows = 0;
    std::vector<std::pair<i64, i64>> lanes_out_cores;
    // LANES at stride 2 with a 3x3 window, computed where the input lies (conv2d_codegen_lanes_s2p.cpp, the
    // kernels' conv2d_lanes_s2p.hpp): the cores of the input's shards compute, each a run of the output's rows about
    // its own shard on a padded grid of its own (lanes_local_deal), at most lanes_local_cap tile-rows; the engines lay
    // their bands out from the core's own shard, and the cores of the output's shards (lanes_out_cores) read their rows
    // from the cores that computed them.
    bool lanes_local = false;
    i64 lanes_local_cap = 0;
    bool lanes_spread = false;
    i64 lanes_spread_groups = 0;
    // SPANS in place (conv2d_codegen_spans.hpp): the output's shards lie on spans_cores, in their order
    // (the native op's), spans_rows tile-rows each (the native op's even height); spans_head / spans_tail: the most
    // seam rows any cluster stages ahead of / behind its own rows. In place, spans_cores are the cores of the input's
    // shards, shard for shard, and a cluster reads its own rows where they lie. spans_staged: the input's shards lie
    // elsewhere (or hold too few of their clusters' rows), so every cluster stages all the rows it reads, as head
    // rows, and unpacks them from its store.
    i64 spans_rows = 0, spans_head = 0, spans_tail = 0;
    bool spans_staged = false;
    std::vector<std::pair<i64, i64>> spans_cores;
    // COLUMNS: how an injector's packets reach its column (its reader's and sender's windows are lanes_read_window
    // and lanes_send_window).
    ColumnsDelivery columns_delivery = kColumnsDelivery;
    // COLUMNS at stride 2. With a 1x1 window (columns_s2_choice) the tile-rows dealt to a column's clusters are the
    // output's own (no padded grid), a holder's twin is the even sticks of its shard of the input, and a band is a
    // stick a position (conv2d_codegen_columns_s2.cpp). With the 3x3 window (columns_window_s2_choice) the grid is
    // the padded one of the output's positions, a twin both parities of a shard's sticks, and a core's store has
    // four bands, a parity class of the input each (the 3x3 plan's program: conv2d_codegen_columns.cpp).
    bool columns_strided = false;
    // COLUMNS: the band comes down a chain along each grid row, in blocks of about kColumnsChainBlockBytes of the
    // band region.
    bool columns_chain = false;

    i64 C() const { return kCompute; }
    i64 n_b() const;
    i64 num_rounds() const;
    bool mb2() const;
    i64 n_sub() const;
    i64 clusters() const { return g_m * g_n; }
    bool wmc() const;
    bool wmc_dram_bound() const;
    i64 wmc_dram_readers() const;
    bool wmc_bank_reads() const;
    bool wmc_pipe() const;
    bool wmc_bias_inject() const;
    i64 wmc_shares() const;
    i64 window_depth_blocks() const;
    i64 gather_inflight() const;
    // The base plan's window is unpacked in place: cb_window_rows is the cluster's own shard of the input, the fused
    // one-entry unit unpacks every window tile from it, and nothing is gathered (a unit-stride 1x1 window without
    // padding on a host input the plan sharded into its clusters' L1, with one N group and the output packed in
    // place). Such a plan deals tile-rows (group_rows_dealt)
    bool window_in_place() const { return window_block() && !window_gathered; }
    // The base plan's window is one block of its ring: cb_window_rows holds the tile-rows of the cluster's group, an
    // entry each, every NEO sees all of them and takes its run of the group's output tiles (group_rows_dealt). The
    // block is the input's shard itself (window_in_place) or filled by the gather reader (window_gathered: any other
    // 1x1 window, whose gather then reads every tile-row once whichever NEOs take its cells)
    bool window_block() const { return kind == PlanKind::Base && group_rows_dealt != 0; }
    // The most tile-rows of the output a NEO of a base plan takes
    i64 neo_tile_rows() const;
    // A base plan with its window in one block that deals cells (conv2d_cell_runs.hpp): a cell is one output tile, a
    // group's cells (its tile-rows x its channel tiles, row-major) are dealt to its NEOs in runs of neo_cells() and a
    // run is cut into at most cell_passes() passes of at most pass_cells() cells (0 where a run has no such cut),
    // each walked in an order of its own. A NEO then takes a C-th of its group's tiles whatever the group's
    // tile-rows, where runs of whole tile-rows give every NEO as many as the busiest. (A gathered block's cells are
    // dealt by channel tiles instead: window_gathered)
    bool cells_dealt() const { return window_block() && (window_gathered || group_rows_dealt % C() != 0); }
    // The most output tiles a NEO of a base plan with its window in one block takes: its block of the output's shard
    i64 neo_cells() const;
    i64 cell_passes() const;
    i64 pass_cells() const;
    // cb_window_rows: the gather's slots (with a gathered block: the group's tile-rows, rounded up to as many for
    // each reader thread), or with the window in place the tile-rows of the cluster's input shard
    i64 window_rows_entries() const;
    // The gather kernel's threads: kReaders, or with a gathered block one for each group of its tile-rows
    // (conv2d_cells::block_groups): a thread without a group would be one more producer of the block's ring.
    i64 reader_threads() const;
    i64 k_lo() const;
    i64 k_hi() const { return geo.k_t() - k_lo(); }
    i64 kw_lo() const;
    i64 kw_hi() const { return geo.k_t() - kw_lo(); }
    i64 window_tiles_entries() const;
    i64 window_tiles_hi_entries() const;
    i64 weight_entries() const { return kw_lo() * n_b(); }
    i64 weight_hi_entries() const { return kw_hi() * n_b(); }
    i64 bias_entries() const { return n_b(); }
    i64 out_entries() const;
    bool out_in_place() const;
    bool out_shadow() const;
    // A base plan whose shards are not the native op's, of a call that has native shards (Geometry::native_out_rows):
    // its clusters pack as they do in place, into a ring of the program laid out as the plan's shard (out_in_place,
    // out_shadow) or block by block into the writer's ring, and the writer sends every block to the pages of the
    // output, which is allocated in the native op's shards (conv2d_writer.cpp, CONV2D_OUT_NATIVE). The call then
    // returns the native op's output from one program. A NeoChannelsPlan of such a call likewise: every cluster packs
    // block by block into a ring of the program, as the clusters of a second N group do, and its writer sends each
    // block (conv2d_neo_channels_writer.cpp, CONV2D_NEO_CHANNELS_OUT_NATIVE)
    bool out_through_writer() const;
    i64 out_shard_rows() const;
    // PADGRID with the row pass: the cores of the output's shards where the output follows the input as the native
    // op's does (the input's shard cores are the grid's first ones row by row: the output goes on the same cores in
    // shards of ceil(tile-rows / cores) tile-rows, and a trailing core may hold none). 0: the plan's own shards.
    i64 out_cores() const;
    std::pair<i64, i64> group_rounds(i64 m) const;
    std::pair<i64, i64> band_of(i64 m) const;
    i64 band_sticks() const;
    i64 band_rows_of(i64 m) const;
    i64 band_rows_per_neo() const;
    i64 band_rows_entries() const;
    i64 band_tiles_entries() const;
    i64 band_stage_batch() const;
    // TAPS with spans: cb_band is laid out by thread (conv2d_taps_spans.hpp): the rounds of the ring, the most input
    // rows that a thread's run reads in any M group.
    i64 band_rounds() const;
    i64 band_bytes() const;
    i64 band_staged_bytes() const;
    bool band_chunked() const;
    i64 ring_bytes() const;
    i64 footprint_bytes() const;
    // The L1 the plan's program takes in a cluster from the start of the unreserved region up, below every tensor:
    // its rings that are not a tensor's own shard, the band's scratchpad and the word that names the band's ring.
    // None for a LanesPlan: its program has no ring, and its store is a tensor.
    i64 static_bytes() const;
    bool rounds_rotated() const;
    i64 round_rot(i64 n, i64 rounds) const;
    bool gather_own_shard() const;
    LimitTerms limit_terms() const;
    double limit() const;
    double unit_limit() const;
    i64 group_rows(bool self_tail) const;
    i64 wave_rows() const;
    bool wmc_self_tail() const;

    // NEO_CHANNELS: a NEO's channel tiles; a pass's tile-rows (its accumulators are pass_rows x n_sub); the pass
    // groups of a NEO's channel tiles; the passes a pass group makes over a whole cluster's tile-rows, pass_rows each
    // and in the last one what they leave
    i64 n_neo() const;
    // The most tile-rows a pass holds in DEST (a base plan: its unit's, or with the window in place its pass's; where
    // it deals cells, the most tile-rows a pass's cells lie on)
    i64 pass_rows() const;
    // NEO_CHANNELS: the cluster's single tile-rows are one pass on a single-buffered DEST, which holds twice the
    // accumulators a pass has on a double-buffered one (the math thread then waits for the packer at the pass's end;
    // one pass has one end). Taken where the tile-rows, two channel tiles wide, fit the whole DEST and not its half,
    // with a 16-bit accumulator and the band in place (band_shard_local): the pass walks every tile-row for each K
    // tile, so it needs the whole band from its start. Five to eight tile-rows a cluster; a 32-bit accumulator keeps
    // its passes on a double-buffered DEST.
    bool dest_whole() const;
    i64 passes() const;
    // The tile-rows a pass group's passes cover: a NEO's run in a base plan, else the cluster's
    i64 pass_tile_rows() const;
    i64 pass_units() const;
    double land() const;
    double chain() const;
    // NEO_CHANNELS: the tiles the interface of the plan's busiest cluster takes in over the call, one after another.
    // Every cluster takes its weight slice and bias. A cluster of N group 0 has its band in its own L1 (the input's
    // shard is placed on it) and takes the output tiles of the other N groups' clusters on its tile-rows; a cluster of
    // another N group stages its band over the NoC. A term of the rank of a plan with several N groups, and what
    // such a plan must cut against one N group to be listed
    double intake() const;
    // A base plan or a NeoChannelsPlan: whether its clusters pack the output into the native op's shards
    // (Geometry::native_out_rows tile-rows each, on the grid's first cores row by row), as far as the plan alone
    // tells: such a call returns what its clusters packed. And the weight of the output's way into those shards for
    // any other plan of a call that has them: through the plan's own writers (out_through_writer) its tiles cross
    // the NoC once, inside the plan's program, and what holds them is the interface of a core that takes a native
    // shard in while it sends its own cluster's tiles out; a plan that cannot send them so does not return the
    // native op's output, the route does not run it, and it weighs a fixed part and a part a tile of the output (0
    // where nothing crosses). A term of the rank by which NEO_CHANNELS takes its cut and is set against the base
    // design's plan, so that a cut the native op has is taken over another one that is ahead of it by less than its
    // output's way weighs
    bool packs_native_shards() const;
    double move() const;
    // NEO_CHANNELS, one N group, on an input in L1 shards of the device, its shards of the native op's height: the
    // band a cluster stages is larger than the output it packs, and does not lie on the native op's cores already.
    // Such a plan keeps its clusters beside their bands (shard_local_cores) and sends the output to the native op's
    // shards through its writers; any other takes the native op's cores, packs in place and reads its bands from the
    // cores that hold them. The smaller of the two crosses the NoC
    bool band_outweighs_output() const;
    std::pair<double, double> rank() const;
    // The weight ring's slots pass-major (CONV2D_WSLOT) where a NEO's channel tiles take several passes: a K tile of
    // one pass group is every NEO's N_sub channel tiles (a run of N_sub, runs N_neo columns apart)
    i64 wslot_group_tiles() const;
    bool wslot() const { return passes() > 1; }
    // The slots of one row of the head-first wave's shares: a K tile of a pass group (NEO_CHANNELS), else a K tile-row
    i64 head_unit() const;
    // What the band reader hands over at a time, whatever m_b is: a row-pair's sticks, and their cb_band entries
    i64 band_unit_sticks() const;
    i64 band_unit_entries() const;
    // The plan stages its clusters' bands from the input's shards (the shard-local placement, shard_local_cores)
    bool band_from_shards() const { return kind == PlanKind::NeoChannels; }
    // NEO_CHANNELS: cb_band is the cluster's own shard of the input and nothing is staged. Taken by the plans of one
    // pass a cluster (dest_whole), which need the whole band from the start; every other plan stages its band
    bool band_in_place() const;
    // NEO_CHANNELS: the input's shards are the clusters' bands, what a band in place needs: the op uploads the input
    // itself, one N group, every cluster's shard exactly its tile-rows' sticks back to back, the positions whole
    // tile-rows
    bool band_shard_local() const;
    // The shares of the wave a shard-local placement is made for: the head-first wave's where the plan takes it
    i64 placed_shares() const;
    // KSPLIT
    i64 n_blk() const;
    i64 units_per_neo() const;
    i64 blk() const;
    i64 band_entries() const;
    i64 send_entries() const;
    // PLANES: a cluster takes consecutive output tile-rows (m_b is 1, rounds_per_group the most tile-rows a cluster
    // holds, group_rounds(m) M group m's first tile-row and its count: the call's tile-rows dealt to the M groups as
    // evenly as whole rows allow), and its NEOs deal them among themselves and cut them into passes
    // (conv2d_planes_rows.hpp, which the kernels follow too).
    i64 group_sticks() const;
    i64 shard_sticks() const;
    i64 shard_bytes() const;
    // The tiles a pass of every NEO hands to the store on average, and their store: a term of the rank that sets a
    // PLANES plan against the other designs' plan
    i64 last_tiles() const;
    double store() const;
    // The most tile-rows a NEO takes, the tile-rows of a pass and the most a pass takes (a block of the output ring),
    // the passes of the busiest NEO (the blocks every NEO pushes for each run of N_sub channel tiles), and the
    // tile-rows of each pass of a NEO with `rows` tile-rows in a cluster of `passes` passes
    i64 planes_neo_rows() const;
    i64 planes_pass_rows() const;
    i64 planes_block_rows() const;
    i64 planes_neo_passes() const;
    std::vector<i64> planes_passes(i64 rows, i64 passes) const;
    // The work of such a NEO through each of its blocks (its chain at the block's end), when the wave has landed a
    // cluster's slice, and the limit the output's store sets: the NEOs' passes hand their tiles to one store, which
    // takes them at DRAM's rate. choose_planes_plan orders the PLANES plans by this limit
    std::vector<double> planes_chain(i64 rows, i64 passes) const;
    double planes_wave() const;
    double planes_store_limit() const;
    double deliver() const;
    // A K-ordered cut of the slice in K tile-rows: about `share_tiles` tiles a piece, at most `most` pieces
    std::vector<i64> planes_rows(i64 most, i64 share_tiles) const;
    // The plan's wave is the streamed head-first one (else the PIPE wave)
    bool planes_head() const;
    // PADGRID
    i64 hp() const;
    i64 img_out() const;
    i64 img_in() const;
    i64 m_pad_t() const;
    i64 group_tile_rows() const;
    std::pair<i64, i64> group_span(i64 m) const;
    i64 reach() const;
    i64 padded_base(i64 p) const;
    // The head of M group m's band, which its reader hands over ahead of the rest: what the NEOs' first units read
    // (the slots' first round, or the first pass of every NEO on STAIR's path). {rows, entries}: once the band's
    // first `rows` image rows (real_runs_of's, in its order) have landed, the first `entries` entries of the band's
    // ring are in place, and they hold all that the first units read. {0, 0}: no head (it reaches the band's last
    // image row).
    std::pair<i64, i64> band_head_of(i64 m) const;
    i64 compact_landing() const;
    // The most pieces of the compaction a padded tile-row of the plan has (the writer's piece table a tile-row)
    i64 row_pieces() const;
    // STAIR: a whole group's path of group_tile_rows() x n_b() tiles in passes of stair_len() tiles, dealt to the NEOs
    // in turn (NEO t's pass u is the path's pass u * C() + t). stair_len: the length, at most DEST's tiles
    // (stair_len_cap), that costs the busiest NEO least, a pass's fixed work included. The busiest NEO is the first:
    // its passes (stair_passes), the tiles of its last pass (stair_last) and of all its passes (stair_tiles).
    // stair_group_passes: the passes of M group m's NEOs.
    // BLOCKS (`blocks`; conv2d_padgrid_stair.hpp): the group's tile-rows in rounds of row groups instead, a pass one
    // row group x one strip of two channel tiles, whose products are a sweep (conv2d_sweep.hpp). block_deal: the row
    // groups' heights (`rows` tile-rows in the rounds before `late_round`, `late_rows` from it on) that cost the
    // busiest NEO least, its rounds, and that NEO's cost with its passes' fixed work; none where the plan cannot
    // take BLOCKS (an odd count of channel tiles, strips that do not divide the NEOs, a 32-bit accumulator, no
    // bias, more rounds than the kernels' tables hold). blocks_cheaper: BLOCKS costs the busiest NEO less than
    // STAIR's path does. With `blocks` the stair_* values are the blocks': stair_len the tiles of the tallest
    // block, stair_passes the rounds.
    struct BlockDeal {
        i64 rows = 0, late_rows = 0, late_round = 0, rounds = 0;
        double rate = 0.0, cost = 0.0;
    };
    std::optional<BlockDeal> block_deal() const;
    bool blocks_cheaper() const;
    i64 stair_path_len() const;
    i64 stair_len_cap() const;
    i64 stair_len() const;
    i64 stair_passes() const;
    i64 stair_last() const;
    i64 stair_tiles() const;
    i64 stair_group_passes(i64 m) const;
    double stair_engine_weight() const;
    double slot_engine_weight() const;
    double compact_exposed() const;
    i64 out_block() const { return stair ? stair_len() : m_b * n_b(); }
    // [(first input stick, sticks)] of M group m's band that its reader reads, and {input shard core: bytes} of them
    std::vector<std::pair<i64, i64>> real_runs_of(i64 m) const;
    std::map<std::pair<i64, i64>, i64> band_sources(i64 m) const;
    i64 out_shards() const;
    // LANES: the tile-rows of a cluster's shard; the banks a part's tiles come from (one, or both where the call has
    // fewer channel tiles than two groups), a part's tiles and a bank's groups; the streams, a stream's groups and
    // its slots (each group's bias tiles and tiles of every K tile, and the end mark's); the foreign tile-rows the
    // store of a core has room for (the spread's); the tiles of the store every core of the program holds (the
    // kernels' layout: conv2d_lanes.hpp); the clusters that compute and what each computes: every holder its shard,
    // or with the spread the deal of the rows (the cores of the shards first, in shard order)
    i64 lanes_rows() const { return geo.in_shard_rows / kTile; }
    i64 lanes_part_banks() const { return geo.n_t() < kLanes * kLanesPartTiles ? kLanes : 1; }
    i64 lanes_part_tiles() const { return std::min(geo.n_t(), kLanesPartTiles); }
    i64 lanes_groups() const { return lanes_part_banks() == 1 ? geo.n_t() / (kLanes * kLanesPartTiles) : 1; }
    i64 lanes_streams() const { return lanes_mode == LanesMode::OneStream ? 1 : kLanes; }
    i64 lanes_stream_groups() const { return lanes_part_banks() == 1 ? lanes_groups() * kLanes / lanes_streams() : 1; }
    i64 lanes_slots() const {
        return lanes_bias_rows ? 1 + lanes_stream_groups() * geo.k_t() + 1
                               : lanes_stream_groups() * (geo.k_t() + 1) + 1;
    }
    i64 lanes_foreign_rows() const { return lanes_spread ? kLanesForeignRows : 0; }
    i64 lanes_store_tiles() const;
    // The tile-rows of a shard of the cores that compute: the output's (at stride 1 the input's shards are the
    // output's). At stride 2: the store's tiles of the lanes' own part (the streams' slots: what the lanes' kernels
    // know of it), the rows of an export (the sticks of one parity of a shard of the input), the rows of the band
    // (the positions of a computing core's tile-rows), and the kept positions [first, end) of the input's shard
    // `shard`.
    i64 lanes_holder_rows() const { return lanes_strided ? lanes_out_rows : lanes_rows(); }
    i64 lanes_stream_store_tiles() const;
    i64 lanes_export_rows() const;
    i64 lanes_band_rows() const;
    std::pair<i64, i64> lanes_kept(i64 shard) const;
    std::vector<LanesWork> lanes_work() const;
    // LANES computed where the input lies: the positions of a padded row of a core's grid (a tile-row, or half of
    // one) and the padded rows of a tile-row; the tiles of a band of the store (a tile-row of the input wide: the
    // halo's and one for each tile-row a core computes); the rows each core of the input's shards computes, in shard
    // order (nullopt where the output's rows cannot be dealt so); and whether band tile `tile` (1 + tile-row) of the
    // band of the row parity `row_parity` lies whole in the core's own shard, so that its engines lay it out.
    // (The kernels' arithmetic: conv2d_lanes_s2p.hpp.)
    i64 lanes_local_wp() const { return geo.w_out + 1 > kTile / 2 ? kTile : kTile / 2; }
    i64 lanes_local_rows_per_tile() const { return kTile / lanes_local_wp(); }
    i64 lanes_local_band_tiles() const { return (1 + lanes_local_cap) * geo.c_in_t(); }
    std::optional<std::vector<LanesLocalRows>> lanes_local_deal() const;
    // (the first even-column stick, counted from the first stick of the core's own shard, of the input row that the
    // band row `row` of the row parity reads: row -1 the row above the core's first; nullopt for a row of zeros)
    std::optional<i64> lanes_local_row_stick(i64 shard, const LanesLocalRows& rows, i64 row, i64 row_parity) const;
    bool lanes_local_engine_tile(i64 shard, const LanesLocalRows& rows, i64 tile, i64 row_parity) const;
    // SPANS in place. Cluster m's tile-rows and input rows; a NEO's run of a cluster's tile-rows (NEO t takes
    // tile-rows [t q, (t + 1) q) of the cluster, q = spans_neo_rows()); the tiles of the weights' multicast (the bias
    // tiles and the weight's, up to whole packets); the sticks from one staged row to the next (an input row) and of
    // the store's room for them; the store's tiles (conv2d_spans.hpp has its layout); the sticks by which the
    // unpacker's descriptor of the input's shard lies below it, so that every stick a cluster reads has a position
    // of zero or more (staged: none, the positions count from the store's room).
    SpansCluster spans_cluster(i64 m) const;
    std::vector<SpansPiece> spans_pieces(i64 m) const;
    i64 spans_neo_rows() const;
    i64 spans_payload_tiles() const;
    i64 spans_seam_sticks() const;
    i64 spans_store_tiles() const;
    i64 spans_under_sticks() const { return spans_staged ? 0 : spans_head * geo.w; }
    // COLUMNS: the columns (g_n: the grid's) and the parts of the padded tile-rows a column's clusters take (g_m); a
    // sweep's channel tiles, of each bank and of both (a pair), a column's sweeps and its channel tiles; the slots of
    // its stream (a sweep's bias tiles and its tiles of every K tile, sweep after sweep, and the end mark's) and the
    // stream's tiles of the store (the signal page and the slots, each a tile of room for its mark and a sweep's
    // tiles); the padded tile-rows of the call and of the largest part; the band's, the staging's and the twin's
    // tiles of the store, and the store's (the kernels' layout: conv2d_columns_store.hpp, conv2d_columns.hpp).
    i64 columns_run_tiles() const { return 1; }
    i64 columns_tiles() const { return kLanes * columns_run_tiles(); }
    i64 columns_sweeps() const { return geo.n_t() / (columns_tiles() * g_n); }
    i64 columns_column_tiles() const { return columns_sweeps() * columns_tiles(); }
    i64 columns_slots() const { return columns_sweeps() * (geo.k_t() + 1) + 1; }
    i64 columns_stream_tiles() const { return 1 + columns_slots() * (columns_tiles() + 1); }
    i64 columns_tile_rows() const;
    i64 columns_part_rows() const;
    i64 columns_band_tiles() const;
    i64 columns_stage_tiles() const { return columns_part_rows() * columns_column_tiles(); }
    i64 columns_twin_tiles() const;
    i64 columns_store_tiles() const {
        return columns_stream_tiles() + columns_band_tiles() + columns_stage_tiles() + columns_twin_tiles();
    }
    // A chain's block of the band region, in sticks (0: no chain); the store shard of the core that a core of grid
    // column x in grid row y copies its band from (-1: the core is a head, or there is no chain), and that of the
    // core that copies from it (-1: none: the core is the last of its line).
    i64 columns_chain_block_sticks() const {
        return columns_chain ? std::max<i64>(1, kColumnsChainBlockBytes / geo.stick_bytes()) : 0;
    }
    i64 columns_chain_source(i64 x, i64 y) const {
        if (!columns_chain || x == kColumnsChainHeadWest || x == kColumnsChainHeadEast) {
            return -1;
        }
        return y * g_n + (x < kColumnsChainHeadWest ? x + 1 : x - 1);
    }
    i64 columns_chain_next(i64 x, i64 y) const {
        if (!columns_chain || x == 0 || x == g_n - 1) {
            return -1;
        }
        return y * g_n + (x <= kColumnsChainHeadWest ? x - 1 : x + 1);
    }
    // Where a core of grid column x starts its band, of `turns` of the way round it. Without a chain every core
    // gathers and starts a column's share further round than its neighbour; with one a line's cores take the band's
    // blocks in the line's order, the two lines half a band apart (a holder answers one reader at a time, and the
    // lines' heads read the same twins).
    i64 columns_band_turn(i64 x, i64 turns) const {
        return !columns_chain ? x * turns / g_n : (x >= kColumnsChainHeadEast ? turns / 2 : 0);
    }
    // The head-first wave: its shares in K tile-rows (PLANES: its own cut of the slice), their count, its DRAM readers
    // a group, and whether the plan's wave is the head-first one for N groups of `rects` rectangles each
    std::vector<i64> head_rows() const;
    i64 head_shares() const { return static_cast<i64>(head_rows().size()); }
    i64 head_readers() const;
    bool head_wave(i64 rects) const;
};

// The tilizing helpers of the base plan (wmc_progressive, wmc_sub_major, fused_tilize).
bool wmc_progressive(const Plan& plan);
bool wmc_sub_major(const Plan& plan);
bool fused_tilize(const Plan& plan);
bool lean_gather(const Geometry& geo, i64 page_pitch, bool from_band);
std::vector<std::array<i64, 4>> wmc_group_rects(i64 first, i64 count, i64 grid_x);
std::vector<std::size_t> wmc_tail_rects(const std::vector<std::array<i64, 4>>& rects);

// The output's shard layout a call asks for (conv_config.shard_layout).
enum class OutputRequest { None, Height, Block };

// What the rule needs of a call beside its geometries.
struct PlanInputs {
    bool host = false;
    // An input on the device: its one geometry. A host input: the geometry of each place the op may put it, the L1
    // shards first, then DRAM (HostUpload::L1Shards, HostUpload::Dram).
    std::vector<Geometry> geos;
    // A prepared weight's rows (a device weight an earlier call returned); nullopt for a host weight.
    std::optional<i64> weight_rows;
    // The output goes to DRAM, interleaved (plan_of_call: an input not in L1, and not a matrix product that asks for
    // a shard layout).
    bool out_dram = false;
    // The call is one matrix product (call_is_matmul, with the call's shard_layout).
    bool is_matmul = false;
    i64 grid_x = 0, grid_y = 0;
    i64 l1_budget = 0;
    i64 host_l1_budget = 0;
    // KSPLIT and PLANES: bfloat16 prepared weights.
    bool weight_bf16 = false;
    // A matrix product's output is height-sharded in L1 for Height, block-sharded in L1 (KSPLIT) for Block.
    OutputRequest request = OutputRequest::None;
    i64 l1_alignment = 16;
    // The call gives up its input (conv_config.deallocate_activation on an input in L1): a plan may overwrite it.
    bool input_freed = false;
    // SPANS in place and the LanesPlan at stride 2: the cores (x, y), in shard order, of the shards in which the
    // native op returns the call's output and their tile-rows (empty / 0 where the native op's output is not
    // height-sharded in L1, 0 tile-rows where its shards are not whole tile-rows): the plan packs the output into
    // exactly those.
    std::vector<std::pair<i64, i64>> native_out_cores;
    i64 native_out_rows = 0;
};

// The design and plan the rule gives a call, or the reason no plan fits.
struct PlanChoice {
    std::optional<Plan> plan;
    std::string refusal;
};

PlanChoice plan_of(const PlanInputs& inputs);

// The base plan's host-input shard and its shard count.
Geometry host_shards_for(const Geometry& geo, i64 out_shard_rows, i64 g_n = 1);
i64 host_shard_count(const Geometry& geo);

}  // namespace ttnn::operations::experimental::quasar::conv2d_codegen
