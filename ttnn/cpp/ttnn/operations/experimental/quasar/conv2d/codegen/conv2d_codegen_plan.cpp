// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_plan.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <tuple>

#include <tt_stl/assert.hpp>

#include "ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_cell_runs.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_columns_grid.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_padgrid_stair.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_planes_rows.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_taps_spans.hpp"

// The rule ranks plans by sums and products of doubles and compares them: a fused multiply-add rounds once where a
// multiply and an add round twice, which can turn a tie into an order. Every expression here rounds each operation.
#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace ttnn::operations::experimental::quasar::conv2d_codegen {

namespace {

// Relative weights of the plan rule, per tile of each kind of work against one matmul tile pair on one NEO.
constexpr double kWMm = 1.0;
constexpr double kWTilize = 1.0;
constexpr double kWCopy = 1.0;
constexpr double kWDramCluster = 1.0;
constexpr double kWDramPart = 0.375;
constexpr double kWMcastRow = 0.375;
constexpr double kWMmSnake = 0.7;
constexpr double kWCopyFused = 0.6;
constexpr double kWCopyRemote = 1.7;
constexpr double kWDenseRead = 0.14;
constexpr double kWTapsRun = 0.18;
constexpr double kWDramHart = 1.4;
constexpr double kWmcPipeMinRatio = 0.55;
constexpr double kWmcDramBoundRatio = 1.5;
// NEO_CHANNELS, KSPLIT, PLANES and PADGRID's STAIR: a pass's fixed work; KSPLIT: an identity product; PADGRID: its
// fixed cost and one NoC write of its compaction.
constexpr double kWFusedPass = 290.0 / 32.0;
// PLANES: the fixed work of one multicast of the wave (a share, the bias).
constexpr double kWMulticast = 400.0 / 32.0;
constexpr double kWAdd = 1.0;
constexpr double kPadgridFixedTiles = 47.0;
constexpr double kWNocWrite = 6.0 / 32.0;
// A window dealt in place by cells (Plan::cells_dealt): what a pass of a NEO's run costs beyond a pass of whole
// tile-rows (its walk is chosen and its bias loaded pass by pass, and its hand-over is longer for it).
constexpr double kWCellPass = 96.0 / 32.0;

// NEO_CHANNELS deals a cluster's tile-rows in row-pairs, or one by one (kNeoChannelsSingleTileRows) where that leaves
// its busiest cluster fewer of them: its passes are then kNeoChannelsWidePassTiles channel tiles wide and hold more
// than a row-pair, and the last pass of a cluster holds what the full passes leave, down to one tile-row. A cluster's
// single tile-rows that fit the whole DEST, and not the half a double-buffered DEST gives a pass, are one pass on a
// single-buffered DEST (Plan::dest_whole).
constexpr i64 kNeoChannelsUnitTileRows = 2;
constexpr i64 kNeoChannelsSingleTileRows = 1;
constexpr i64 kNeoChannelsWidePassTiles = 2;
// NEO_CHANNELS cuts the output's channel tiles into at most this many N groups: a cluster takes one N group's channel
// tiles of its tile-rows, so its weight slice is that part of the whole, and only N group 0's clusters hold the output.
constexpr i64 kNeoChannelsMaxChannelGroups = 2;
// N groups are taken where the busiest cluster's intake (Plan::intake) is at most this part of what a cluster of one
// N group takes in: at about the same intake the groups' own costs (the band staged over the NoC, the output sent to
// the holder) leave nothing.
constexpr double kNeoChannelsGroupIntakeNum = 9.0;
constexpr double kNeoChannelsGroupIntakeDen = 10.0;
// A plan that packs other shards than the native op's and cannot send its output there through its writers
// (Plan::move): the route runs no such plan, and in the rank it stands behind a plan that returns the native op's
// output by a fixed weight and a weight a tile of the output.
constexpr double kWMoveFixed = 170.0;
constexpr double kWMoveTile = 0.1;
constexpr i64 kKsplitUnitTileRows = 2;
constexpr i64 kKsplitMaxGroups = 4;
constexpr i64 kKsplitDramReaders = 2;
// PLANES deals single tile-rows; a pass is kPlanesPassTileRows of them, and a NEO's last pass takes one more (its odd
// row) where DEST has room for it and the pass is more than one channel tile wide (conv2d_planes_rows.hpp).
constexpr i64 kPlanesUnitTileRows = 1;
constexpr i64 kPlanesPassTileRows = 2;
// The tile-rows of a pass one channel tile wide where the output's store outlasts the products
// (Plan::planes_pass_rows).
constexpr i64 kPlanesStoreLedPassTileRows = 1;
constexpr i64 kPlanesDramReaders = 2;
// PLANES's wave: a share of the PIPE wave and of the head-first wave, in tiles, and the head-first wave's first shares
// where a unit has one channel tile, in sixths of a whole share.
constexpr i64 kPlanesShareTiles = 24;
constexpr i64 kPlanesHeadShareTiles = 20;
constexpr std::array<i64, 3> kPlanesHeadRamp = {3, 4, 5};
constexpr i64 kPadgridOutDepthUnits = 2;
// STAIR, in the unit of the slots' snake's rate kSnakeRate: a product, a load of an unpacker, and what a product of a
// pass walked by its tables costs beyond them (stair_pass_rate).
constexpr double kStairProduct = 18.0;
constexpr double kStairLoad = 32.0;
constexpr double kStairTableProduct = 2.5;
constexpr double kSnakeRate = 18.9;
// BLOCKS, in the same unit: a product of a sweep (its instructions queue with nothing written between two of them),
// and what a K tile's second weight tile adds to a K tile of two tile-rows or more (it streams behind the first
// through one unpacker and is in place after the product that takes it is due). A strip is two channel tiles.
constexpr double kSweepProduct = 16.0;
constexpr double kSweepSecondWeight = 8.0;
constexpr i64 kBlockStripTiles = 2;
// The head-first wave: a share in tiles, the injectors of the part reading DRAM at a time (the most shares a group:
// kHeadMaxShares, conv2d_codegen_plan.hpp).
constexpr i64 kHeadShareTiles = 32;
constexpr i64 kHeadReadersPart = 6;
// When a share of the head-first wave has landed at its injector, in the rule's relative weights (the rule takes
// the order of the landings from them): share 0's multicast (Go), a tile on the stream, a read's wait at DRAM, and
// a tile page's landing at an injector whose interface also takes in its cluster's band.
constexpr double kHeadGo = 2000.0;
constexpr double kHeadStream = 33.0;
constexpr double kHeadLanding = 250.0;
constexpr double kHeadIssue = 85.0;
// NEO_CHANNELS's head-first wave (kNeoChannelsHead*), in the rule's relative weights: a tile page's DRAM issue and
// what a share's send waits for beside its issue (Landing: the read's wait at DRAM and the injector's own send); a
// tile of a multicast where the next multicast follows at once (the receivers' L1 takes the tiles in), or a tile on
// the link and a multicast's fixed weight where the next injector first has to see the landing word (a short
// share); a bias tile's rows read and what the bias weighs beside its tiles; the most shares read from DRAM at
// once; a last share of more tiles is halved where a reader is free; the first pass group goes out in two halves
// where a member is free.
constexpr double kNeoChannelsHeadIssue = 53.0;
constexpr double kNeoChannelsHeadLanding = 500.0;
constexpr double kNeoChannelsHeadStream = 33.0;
constexpr double kNeoChannelsHeadLink = 20.0;
constexpr double kNeoChannelsHeadFixed = 400.0;
constexpr double kNeoChannelsHeadBiasIssue = 17.0;
constexpr double kNeoChannelsHeadBiasFixed = 700.0;
constexpr i64 kNeoChannelsHeadReaders = 6;
constexpr i64 kNeoChannelsHeadTailTiles = 96;
constexpr bool kNeoChannelsHeadFirstHalves = true;
// The most tiles of a share of a plan that runs a cluster's tile-rows as one pass (Plan::dest_whole), where a member
// is free to inject the share more that halving a larger one makes.
constexpr i64 kNeoChannelsHeadOnePassTiles = 48;
// NEO_CHANNELS's wave is the streamed head-first one where the group is one rectangle and the slice fits its packed
// words.
constexpr i64 kNeoChannelsHeadMaxSliceTiles = 1024;

i64 ceil_div(i64 a, i64 b) { return (a + b - 1) / b; }

double neo_channels_sum(const std::vector<double>& values) {
    double sum = 0.0;
    for (const double v : values) {
        sum += v;
    }
    return sum;
}

// The head-first wave's shares of a slice of `total` rows of `row_tiles` slots, in rows, at most `most` shares: the
// stream's first item is the group's bias; share j + 1 is the largest that has landed from DRAM, and can be sent, when
// the multicast of share j is delivered (every share is issued from the start). The fewest shares whose ramp covers
// the slice, the last one the rest; where `most` shares do not cover it, the first share as much larger as makes the
// ramp cover it exactly. A last share over kNeoChannelsHeadTailTiles is halved where a reader is free. A slice that has
// landed whole a multicast's fixed cost after the bias is one share.
std::vector<i64> neo_channels_head_ramp(i64 total, i64 row_tiles, i64 bias_tiles, i64 most) {
    const double issue = kNeoChannelsHeadIssue, landing = kNeoChannelsHeadLanding;
    const double tiles = static_cast<double>(total * row_tiles);
    const double bias_done =
        bias_tiles ? static_cast<double>(bias_tiles) * (kNeoChannelsHeadBiasIssue + kNeoChannelsHeadStream) +
                         kNeoChannelsHeadBiasFixed
                   : 0.0;
    // The tiles of a share that has landed and can be sent at `t`, and when the multicast after a share of `n` tiles
    // sent at `t` can go.
    auto landed = [&](double t) { return std::max(0.0, t - landing) / issue; };
    auto next = [&](double t, double n) {
        return std::max(t, landing + issue * n) +
               std::max(kNeoChannelsHeadStream * n, kNeoChannelsHeadLink * n + kNeoChannelsHeadFixed);
    };
    auto ramp = [&](double first, i64 count) {
        std::vector<double> sizes;
        double t = bias_done;
        double n = first;
        for (i64 i = 0; i < count; ++i) {
            sizes.push_back(n);
            t = next(t, n);
            n = landed(t);
        }
        return sizes;
    };
    // A share more costs a multicast's fixed cost: a slice that has landed whole within that of the bias is one share.
    if (landed(bias_done + kNeoChannelsHeadFixed) >= tiles) {
        return {total};
    }
    const double least = std::max(static_cast<double>(row_tiles), landed(bias_done));
    i64 count = most;
    for (i64 c = 1; c <= most; ++c) {
        if (neo_channels_sum(ramp(least, c)) >= tiles) {
            count = c;
            break;
        }
    }
    std::vector<i64> rows;
    if (neo_channels_sum(ramp(least, count)) >= tiles) {
        double t = bias_done;
        i64 left = total;
        for (i64 j = 0; j < count - 1; ++j) {
            const i64 fit = static_cast<i64>(landed(t) / static_cast<double>(row_tiles));
            const i64 r = std::max<i64>(1, std::min(fit, left - (count - 1 - j)));
            rows.push_back(r);
            left -= r;
            t = next(t, static_cast<double>(r * row_tiles));
        }
        rows.push_back(left);
    } else {
        double lo = least, hi = tiles;
        for (int i = 0; i < 40; ++i) {
            const double mid = (lo + hi) / 2;
            if (neo_channels_sum(ramp(mid, count)) < tiles) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        const std::vector<double> sizes = ramp(hi, count);
        std::vector<i64> ends;
        double sum = 0.0;
        for (i64 j = 0; j < count; ++j) {
            sum += sizes[j];
            // Rounds halves to even, as nearbyint does in the default rounding mode
            const i64 end =
                j == count - 1 ? total : static_cast<i64>(std::nearbyint(sum / static_cast<double>(row_tiles)));
            ends.push_back(std::max((ends.empty() ? 0 : ends.back()) + 1, std::min(end, total - (count - 1 - j))));
        }
        i64 begin = 0;
        for (const i64 end : ends) {
            rows.push_back(end - begin);
            begin = end;
        }
    }
    if (static_cast<i64>(rows.size()) < most && rows.back() >= 2 &&
        rows.back() * row_tiles > kNeoChannelsHeadTailTiles) {
        const i64 last = rows.back();
        rows.pop_back();
        rows.push_back(last - last / 2);
        rows.push_back(last / 2);
    }
    return rows;
}

// The shares `rows` of a slice of pass groups of `group` rows, as whole pass groups where the slice has at least as
// many groups as shares: every share's end moves to the group end nearest to it. With fewer groups than shares every
// group's end takes the share end nearest to it (the later of two as near), so no share holds the end of one pass
// group and rows of the next: a pass group is whole at its members as soon as its own rows are.
std::vector<i64> neo_channels_head_snap(const std::vector<i64>& rows, i64 group) {
    i64 total = 0;
    for (const i64 r : rows) {
        total += r;
    }
    std::vector<i64> ends;
    for (std::size_t j = 0; j + 1 < rows.size(); ++j) {
        ends.push_back((ends.empty() ? 0 : ends.back()) + rows[j]);
    }
    std::vector<i64> marks;
    for (i64 m = group; m < total; m += group) {
        marks.push_back(m);
    }
    if (ends.empty()) {
        return rows;
    }
    auto shares_of = [&](const std::vector<i64>& share_ends) {
        std::vector<i64> out;
        i64 begin = 0;
        for (const i64 end : share_ends) {
            out.push_back(end - begin);
            begin = end;
        }
        out.push_back(total - begin);
        return out;
    };
    if (marks.size() < ends.size()) {
        auto is_mark = [&](i64 e) { return std::find(marks.begin(), marks.end(), e) != marks.end(); };
        for (const i64 m : marks) {
            if (std::find(ends.begin(), ends.end(), m) != ends.end()) {
                continue;
            }
            std::optional<std::size_t> best;
            for (std::size_t j = 0; j < ends.size(); ++j) {
                if (is_mark(ends[j])) {
                    continue;
                }
                if (!best || std::make_pair(std::abs(ends[j] - m), -ends[j]) <
                                 std::make_pair(std::abs(ends[*best] - m), -ends[*best])) {
                    best = j;
                }
            }
            ends[*best] = m;
            std::sort(ends.begin(), ends.end());
        }
        return shares_of(ends);
    }
    std::vector<i64> snapped;
    i64 last = 0;
    for (std::size_t j = 0; j < ends.size(); ++j) {
        const i64 e = ends[j];
        std::optional<std::pair<i64, i64>> best;
        for (std::size_t k = 0; k < marks.size(); ++k) {
            const i64 m = marks[k];
            const i64 later = static_cast<i64>(marks.size() - k - 1);
            if (m > last && later >= static_cast<i64>(ends.size() - 1 - j)) {
                const std::pair<i64, i64> key{std::abs(m - e), m};
                if (!best || key < *best) {
                    best = key;
                }
            }
        }
        last = best->second;
        snapped.push_back(last);
    }
    return shares_of(snapped);
}

// The shares `rows` with every share that holds rows of two pass groups of `group` rows cut at the groups' boundary,
// from the first share on, while there are fewer than `most` shares: a NEO sees a share when all of it has landed, so
// a pass group whose last rows lie in such a share waits for the next pass group's rows in it.
std::vector<i64> neo_channels_head_cut(const std::vector<i64>& rows, i64 group, i64 most) {
    std::vector<i64> out;
    i64 spare = most - static_cast<i64>(rows.size());
    i64 begin = 0;
    for (const i64 r : rows) {
        const i64 boundary = (begin / group + 1) * group;
        if (spare > 0 && begin + r > boundary) {
            out.push_back(boundary - begin);
            out.push_back(begin + r - boundary);
            --spare;
        } else {
            out.push_back(r);
        }
        begin += r;
    }
    return out;
}

// The accumulators a pass has in a double-buffered DEST (the packer takes one half while the math thread fills the
// other), and in a single-buffered one.
i64 dest_tiles(bool fp32_dest_acc_en) { return fp32_dest_acc_en ? 4 : 8; }
i64 dest_whole_tiles(bool fp32_dest_acc_en) { return 2 * dest_tiles(fp32_dest_acc_en); }

// The largest divisor of `n` that is at most `cap` (at least 1).
i64 largest_divisor_at_most(i64 n, i64 cap) {
    i64 best = 1;
    for (i64 d = 1; d <= n; ++d) {
        if (n % d == 0 && d <= cap) {
            best = d;
        }
    }
    return best;
}

i64 k_split_point(const Geometry& geo) {
    if (geo.row_entries() == 1) {
        return geo.k_t();
    }
    return ceil_div(geo.row_entries(), 2) * geo.entry_tiles();
}

i64 k_ring_split(const Geometry& geo, i64 compute, i64 m_b, bool fused) {
    if (fused) {
        return geo.k_t();
    }
    if (compute * m_b * geo.k_t() * geo.tile_bytes <= kRingCap) {
        return geo.k_t();
    }
    return k_split_point(geo);
}

i64 k_weight_split(const Geometry& geo, i64 compute, i64 m_b, i64 n_b, bool fused) {
    const i64 k_lo = k_ring_split(geo, compute, m_b, fused);
    if (k_lo < geo.k_t()) {
        return k_lo;
    }
    if (geo.k_t() * n_b * geo.tile_bytes > kRingCap) {
        return k_split_point(geo);
    }
    return geo.k_t();
}

// Whether the call's window can feed the fused two-tile-row unit (not a tile-layout input; a one-entry window only
// where it is not DENSE and is not gathered straight from DRAM).
bool mb2_geometry(const Geometry& geo) {
    if (geo.unband()) {
        return false;
    }
    if (geo.row_entries() > 1) {
        return true;
    }
    return !geo.dense() && (geo.source != Source::Dram || geo.banded());
}

bool mb2_resident(const Geometry& geo) { return geo.row_entries() == 1; }

bool taps_geometry(const Geometry& geo) { return geo.c_in % kTile == kFace && !geo.unband(); }

// An argument of conv2d_taps_spans.hpp, which the kernels share.
std::uint32_t spans_u32(i64 value) {
    TT_FATAL(
        value >= 0 && value <= static_cast<i64>(std::numeric_limits<std::uint32_t>::max()),
        "conv2d codegen: {} does not fit an argument of the spans' rule",
        value);
    return static_cast<std::uint32_t>(value);
}

// Whether a TAPS form of the call can take units as spans (conv2d_taps_spans.hpp): a window row is whole K tiles,
// consecutive positions of an output row read consecutive sticks that lie back to back in the source, no window reads
// the padding, and some unit lies in one output row. A span is unpacked where it lies in the cluster's band, which is
// staged from a height-sharded input, and the unpack addresses whole L1 rows of 32 values: every
// tile-row's first output column is a whole number of them (the columns are multiples of gcd(32, w_out)).
bool spans_geometry(const Geometry& geo) {
    if (!taps_geometry(geo) || !conv2d_spans::window_rows_are_tiles(spans_u32(geo.kw), spans_u32(geo.c_in))) {
        return false;
    }
    if (geo.sw != 1 || geo.dw != 1 || geo.pt || geo.pb || geo.pl || geo.pr || geo.in_pitch != geo.stick_bytes()) {
        return false;
    }
    if (geo.source != Source::Shard || std::gcd(kTile, geo.w_out) * geo.c_in % kTile != 0) {
        return false;
    }
    // The gather reader reads the band on its lean path (lean_gather).
    if (geo.stick_bytes() >= kLeanBandStickBytes) {
        return false;
    }
    Geometry with_spans = geo;
    with_spans.taps_regime = true;
    with_spans.spans_regime = true;
    return with_spans.span_share() > 0.0;
}

// One tile product of the fused unit's snake with 2 x n_sub accumulators, in the rule's tile weights.
double snake_rate(i64 n) {
    return n == 1 ? 32.0 : std::max(18.0, 8.0 * static_cast<double>(2 * n + 1) / static_cast<double>(n));
}
double snake_weight(i64 n_sub) { return kWMmSnake * snake_rate(n_sub) / snake_rate(4); }

// A product of a PLANES pass of `rows` tile-rows x n_sub channel tiles in the rule's tile weights. A line of
// accumulators (one tile-row or one channel tile) loads the same operand for every product, as the snake of one
// channel tile does; any other pass is a walk of rows * n_sub products that loads one tile more than it has products
// a K tile, as the snake of rows * n_sub / 2 channel tiles does.
double planes_pass_weight(i64 rows, i64 n_sub) {
    return rows == 1 || n_sub == 1 ? snake_weight(1) : snake_weight(rows * n_sub / 2);
}

// The dealing's arithmetic (conv2d_planes_rows.hpp) is the kernels': 32 bits.
std::uint32_t planes_u32(i64 value) {
    TT_FATAL(
        value >= 0 && value <= static_cast<i64>(std::numeric_limits<std::uint32_t>::max()),
        "conv2d codegen: {} is not a count of the PLANES dealing",
        value);
    return static_cast<std::uint32_t>(value);
}

// STAIR's path over a group of `rows` tile-rows x `n_b` channel tiles (stair_tile in conv2d_padgrid_compute.cpp):
// strips of two channel tiles, a last strip of one where n_b is odd. Whether the move from position q to q + 1 keeps
// the tile-row, so that the next product loads a fresh weight only; any other move keeps the channel tile and loads a
// fresh window only. A strip of two keeps the tile-row after its even positions and where it hands over to the next
// strip; a strip of one changes its tile-row at every move.
bool stair_move_keeps_row(i64 q, i64 rows, i64 n_b) {
    const i64 strip = q / (2 * rows);
    const i64 within = q - strip * 2 * rows;
    if (n_b - 2 * strip < 2) {
        return false;
    }
    return within % 2 == 0 || within == 2 * rows - 1;
}

// One K tile of the STAIR pass over positions [first, first + count) of that path, in kSnakeRate's unit: its products,
// or the loads of the busier unpacker, whichever is more. A pass of `length` tiles whose moves alternate is walked at
// compile time; any other pass by its tables, which costs every product kStairTableProduct more.
double stair_pass_rate(i64 first, i64 count, i64 length, i64 rows, i64 n_b) {
    i64 windows = 1;
    i64 weights = 1;
    bool alternate = true;
    for (i64 q = first; q + 1 < first + count; ++q) {
        const bool keeps_row = stair_move_keeps_row(q, rows, n_b);
        (keeps_row ? weights : windows) += 1;
        if (q > first && keeps_row == stair_move_keeps_row(q - 1, rows, n_b)) {
            alternate = false;
        }
    }
    const bool compiled = count == length && length > 1 && alternate;
    const double products = static_cast<double>(count);
    return std::max(kStairProduct * products, kStairLoad * static_cast<double>(std::max(windows, weights))) +
           (compiled ? 0.0 : kStairTableProduct * products);
}

// The products of the busiest NEO of a STAIR group of `rows` tile-rows x `n_b` channel tiles x `k_t` K tiles, in the
// rule's tile weights: the path's passes of `length` tiles are dealt to the NEOs in turn (NEO t's pass u is the path's
// pass u * compute + t).
double stair_products_weight(i64 rows, i64 n_b, i64 k_t, i64 length, i64 compute) {
    const i64 tiles = rows * n_b;
    double most = 0.0;
    for (i64 neo = 0; neo < compute; ++neo) {
        double rate = 0.0;
        for (i64 first = neo * length; first < tiles; first += compute * length) {
            rate += stair_pass_rate(first, std::min(length, tiles - first), length, rows, n_b);
        }
        most = std::max(most, rate);
    }
    return static_cast<double>(k_t) * kWMmSnake * most / kSnakeRate;
}

// One K tile of a BLOCKS pass of `rows` tile-rows x a strip, in kSnakeRate's unit: its products, the window loads of
// its tile-rows or the K tile's two weight loads, whichever is more, and the second weight tile's wait.
double block_rate(i64 rows) {
    const double products = static_cast<double>(rows * kBlockStripTiles);
    const double loads = static_cast<double>(std::max(rows, kBlockStripTiles));
    return std::max(kSweepProduct * products, kStairLoad * loads) + (rows > 1 ? kSweepSecondWeight : 0.0);
}

// A dealing argument of conv2d_padgrid_stair.hpp, which the kernels share: 32 bits.
std::uint32_t stair_u32(i64 value) {
    TT_FATAL(
        value >= 0 && value <= static_cast<i64>(std::numeric_limits<std::uint32_t>::max()),
        "conv2d codegen: {} is not a count of the PADGRID dealing",
        value);
    return static_cast<std::uint32_t>(value);
}

// A pass of a base plan that deals tile-rows (Plan::group_rows_dealt) holds rows x columns accumulators in DEST: by
// pairs, two tile-rows over as many channel tiles as DEST takes, or by rows, as many tile-rows as DEST takes over two
// channel tiles.
constexpr i64 kPairPassRows = 2;
constexpr i64 kRowPassColumns = 2;

// (tile-rows, channel tiles) of a pass for NEOs of at most `neo_rows` tile-rows over n_b channel tiles: by rows where
// that takes the busiest NEO fewer passes than by pairs, or as many while its tile-rows are odd (a pass by pairs would
// then run one tile-row alone, every product on a fresh weight tile).
std::pair<i64, i64> dealt_pass_shape(i64 neo_rows, i64 n_b, bool fp32_dest_acc_en) {
    const i64 dest = dest_tiles(fp32_dest_acc_en);
    const i64 pair_columns = largest_divisor_at_most(n_b, dest / kPairPassRows);
    const i64 pair_passes = ceil_div(neo_rows, kPairPassRows) * (n_b / pair_columns);
    const i64 row_pass_rows = dest / kRowPassColumns;
    if (n_b % kRowPassColumns == 0 && row_pass_rows > kPairPassRows) {
        const i64 row_passes = ceil_div(neo_rows, row_pass_rows) * (n_b / kRowPassColumns);
        if (row_passes < pair_passes || (row_passes == pair_passes && neo_rows % kPairPassRows)) {
            return {row_pass_rows, kRowPassColumns};
        }
    }
    return {kPairPassRows, pair_columns};
}

std::pair<i64, i64> band_range(const Geometry& geo, i64 row_lo, i64 row_hi) {
    const i64 p_lo = row_lo * kTile;
    const i64 p_hi = std::min(row_hi * kTile, geo.m()) - 1;
    if (p_hi < p_lo) {
        return {0, 0};
    }
    auto input_row = [&](i64 p, bool last) {
        const i64 img = p / (geo.h_out * geo.w_out);
        const i64 rem = p % (geo.h_out * geo.w_out);
        const i64 ii = (rem / geo.w_out) * geo.sh - geo.pt + (last ? geo.dh * (geo.kh - 1) : 0);
        return img * geo.h + std::min(std::max<i64>(ii, 0), geo.h - 1);
    };
    const i64 r0 = input_row(p_lo, false);
    const i64 r1 = std::max(input_row(p_hi, true), r0);
    const i64 stride = geo.in_w_stride ? geo.in_w_stride : geo.w;
    i64 first = r0 * stride;
    i64 end = (r1 + 1) * stride;
    if (geo.unband()) {
        first = first / kTile * kTile;
        end = ceil_div(end, kTile) * kTile;
    }
    return {first, end - first};
}

using Rect = std::array<i64, 4>;  // (x0, y0, x1, y1), logical

i64 host_shard_rows(const Geometry& geo, i64 out_shard_rows, i64 g_n) {
    const i64 sticks = geo.source_sticks();
    const i64 group = ceil_div(out_shard_rows * sticks, geo.m());
    const i64 rows = std::min(sticks, ceil_div(group, g_n));
    return geo.tiled ? ceil_div(rows, kTile) * kTile : rows;
}

std::optional<std::string> ws2d_predicate(const Geometry& geo, i64 compute, i64 m_b) {
    const i64 k_lo = k_ring_split(geo, compute, m_b, false);
    if (!geo.taps_regime && compute * m_b * std::max(k_lo, geo.k_t() - k_lo) * geo.tile_bytes > kRingCap) {
        return std::string("WS2D: the window of a round exceeds a ring");
    }
    if (compute * kMinWindowDepthBlocks * geo.entry_tiles() * geo.tile_bytes > kRingCap) {
        return std::string("WS2D: one window block per NEO exceeds a ring");
    }
    return std::nullopt;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------------------------------------------

bool Geometry::banded() const { return unband() || taps() > 1; }

i64 Geometry::source_sticks() const { return n * h * (in_w_stride ? in_w_stride : w); }

i64 Geometry::m_t() const { return ceil_div(m(), kTile); }

i64 Geometry::c_in_t() const { return ceil_div(c_in, kTile); }

bool Geometry::dense() const { return c_in % kTile != 0 && !taps_regime; }

i64 Geometry::stick_faces() const { return taps_regime ? c_in / kFace : entry_tiles() * kTile / kFace; }

i64 Geometry::entry_slack_bytes() const { return taps_regime ? (c_in_t() * kTile - c_in) * elem_bytes : 0; }

i64 Geometry::span_tiles() const { return spans_regime ? kh * (kw * c_in / kTile) : 0; }

i64 Geometry::band_row_sticks() const {
    if (!spans_regime) {
        return 0;
    }
    i64 sticks = w;
    while (sticks * c_in % kTile != 0 ||
           !conv2d_spans::band_rounds_are_tiles(spans_u32(kCompute), spans_u32(sticks), spans_u32(c_in))) {
        ++sticks;
    }
    return sticks;
}

namespace {
// The units of the first tile-rows of the output as one run (conv2d_spans::Run): the units' kinds repeat within w_out
// units, so the shares are counted over the first of them. Returns {units, units as spans, tile-rows of shared runs}.
std::array<i64, 3> spans_unit_counts(const Geometry& geo) {
    const i64 rows = std::min(geo.m_t(), 2 * geo.w_out);
    conv2d_spans::Run run = conv2d_spans::run_of(0, spans_u32(rows), spans_u32(geo.w_out));
    const i64 units = conv2d_spans::run_units(spans_u32(rows));
    i64 as_spans = 0, shared = 0;
    for (i64 unit = 0; unit < units; ++unit) {
        const conv2d_spans::Unit u = conv2d_spans::next_unit(run, spans_u32(geo.m()), spans_u32(geo.w_out));
        if (u.in_output_row[0] && u.in_output_row[1]) {
            ++as_spans;
        } else {
            shared += u.in_output_row[0] + u.in_output_row[1];
        }
    }
    return {units, as_spans, shared};
}
}  // namespace

double Geometry::span_share() const {
    if (!spans_regime) {
        return 0.0;
    }
    const auto [units, as_spans, shared] = spans_unit_counts(*this);
    return static_cast<double>(as_spans) / static_cast<double>(units);
}

double Geometry::shared_runs_share() const {
    if (!spans_regime) {
        return 0.0;
    }
    constexpr i64 unit_rows = 2;
    const auto [units, as_spans, shared] = spans_unit_counts(*this);
    return static_cast<double>(shared) / static_cast<double>(units * unit_rows);
}

double Geometry::product_tiles() const {
    if (!spans_regime) {
        return static_cast<double>(k_t());
    }
    const double share = span_share();
    return share * static_cast<double>(span_tiles()) + (1.0 - share) * static_cast<double>(taps() * c_in_t());
}

double Geometry::window_tiles() const {
    if (!taps_regime) {
        return static_cast<double>(k_t());
    }
    const double tap_tiles = static_cast<double>(taps() * c_in) / static_cast<double>(kTile);
    if (!spans_regime) {
        return tap_tiles;
    }
    // A unit as spans gathers nothing (it reads the band); a tile-row of shared runs a window row's runs.
    const double share = span_share();
    const double shared = shared_runs_share();
    const double tile_values = static_cast<double>(kTile * kTile);
    const double shared_values = static_cast<double>(kh * conv2d_spans::shared_row_sticks(spans_u32(kw)) * c_in);
    return shared * shared_values / tile_values + (1.0 - share - shared) * tap_tiles;
}

i64 Geometry::gather_reads() const {
    if (c_in % kTile == 0) {
        return 0;
    }
    const bool back_to_back = in_pitch == stick_bytes();
    if (taps_regime) {
        return back_to_back && sw == 1 ? 0 : kTile * taps();
    }
    return kTile * (back_to_back && dw == 1 ? kh : taps());
}

double Geometry::gather_runs() const {
    if (!taps_regime || gather_reads()) {
        return 0.0;
    }
    const double tap_runs =
        static_cast<double>(taps()) * (1.0 + static_cast<double>(kTile) / static_cast<double>(w_out));
    if (!spans_regime) {
        return tap_runs;
    }
    const double share = span_share();
    const double shared = shared_runs_share();
    return shared * static_cast<double>(kh * conv2d_spans::shared_runs(spans_u32(kw))) +
           (1.0 - share - shared) * tap_runs;
}

i64 Geometry::k_t() const { return dense() ? ceil_div(k(), kTile) : taps() * c_in_t() + span_tiles(); }

i64 Geometry::entry_tiles() const {
    if (taps_regime) {
        return ceil_div(taps() * kTile * stick_bytes() + entry_slack_bytes(), tile_bytes);
    }
    return dense() ? k_t() : c_in_t();
}

i64 Geometry::row_entries() const { return dense() || taps_regime ? 1 : taps(); }

i64 Geometry::n_t() const { return ceil_div(c_out, kTile); }

Geometry host_shards_for(const Geometry& geo, i64 out_shard_rows, i64 g_n) {
    if (geo.host_upload != HostUpload::L1Shards) {
        return geo;
    }
    Geometry out = geo;
    const i64 rows = host_shard_rows(geo, out_shard_rows, g_n);
    out.in_shard_rows = rows;
    out.in_shard_bytes = geo.tiled ? rows / kTile * geo.c_in_t() * geo.tile_bytes : rows * geo.in_pitch;
    return out;
}

i64 host_shard_count(const Geometry& geo) {
    const i64 sticks = geo.tiled ? ceil_div(geo.source_sticks(), kTile) * kTile : geo.source_sticks();
    return ceil_div(sticks, geo.in_shard_rows);
}

const char* lanes_mode_name(LanesMode mode) {
    switch (mode) {
        case LanesMode::OneStream: return "one_stream";
        case LanesMode::OneSender: return "one_sender";
    }
    return "";
}

const char* columns_delivery_name(ColumnsDelivery delivery) {
    switch (delivery) {
        case ColumnsDelivery::Multicast: return "multicast";
        case ColumnsDelivery::Relay: return "relay";
    }
    return "";
}

const char* plan_kind_name(PlanKind kind) {
    switch (kind) {
        case PlanKind::Base: return "Plan";
        case PlanKind::NeoChannels: return "NeoChannelsPlan";
        case PlanKind::Ksplit: return "KsplitPlan";
        case PlanKind::Planes: return "PlanesPlan";
        case PlanKind::Pad: return "PadPlan";
        case PlanKind::Lanes: return "LanesPlan";
        case PlanKind::Spans: return "SpansPlan";
        case PlanKind::Columns: return "ColumnsPlan";
    }
    return "Plan";
}

double LimitTerms::max() const {
    double most = std::max({engine, gather, weight, stage, part});
    for (const auto& term : {deliver, land, compact}) {
        if (term.has_value()) {
            most = std::max(most, *term);
        }
    }
    return most;
}

// ---------------------------------------------------------------------------------------------------------------
// Plan: the base plan's methods, with each design's overrides
// ---------------------------------------------------------------------------------------------------------------

i64 Plan::n_b() const { return kind == PlanKind::Ksplit ? geo.n_t() : geo.n_t() / g_n; }

i64 Plan::num_rounds() const {
    switch (kind) {
        case PlanKind::Base: return ceil_div(geo.m_t(), C() * m_b);
        case PlanKind::Pad: return ceil_div(m_pad_t(), C() * m_b);
        default: return ceil_div(geo.m_t(), m_b);
    }
}

bool Plan::mb2() const {
    if (kind != PlanKind::Base) {
        return true;
    }
    if (!(m_b == 2 && mb2_geometry(geo) && (wmc() || mb2_resident(geo)))) {
        return false;
    }
    if (kRingCap / (C() * geo.entry_tiles() * geo.tile_bytes) < m_b) {
        return false;
    }
    if (geo.row_entries() == 1) {
        return true;
    }
    return 2 * n_b() <= dest_tiles(geo.fp32_dest_acc_en);
}

i64 Plan::n_sub() const {
    if (kind == PlanKind::NeoChannels) {
        if (m_b == kNeoChannelsSingleTileRows || pass_rows() > m_b) {
            return kNeoChannelsWidePassTiles;
        }
        return largest_divisor_at_most(n_neo(), dest_tiles(geo.fp32_dest_acc_en) / m_b);
    }
    if (kind == PlanKind::Ksplit) {
        return n_blk();
    }
    if (kind == PlanKind::Planes) {
        return largest_divisor_at_most(n_b(), dest_tiles(geo.fp32_dest_acc_en) / kPlanesPassTileRows);
    }
    if (cells_dealt()) {  // a pass's cells are on one strip of the cluster's channel tiles
        return std::min<i64>(n_b(), conv2d_cells::kStripColumns);
    }
    if (window_block()) {
        return dealt_pass_shape(neo_tile_rows(), n_b(), geo.fp32_dest_acc_en).second;
    }
    const i64 cap = dest_tiles(geo.fp32_dest_acc_en) / (mb2() ? m_b : 1);
    return largest_divisor_at_most(n_b(), cap);
}

i64 Plan::neo_tile_rows() const { return group_rows_dealt ? ceil_div(group_rows_dealt, C()) : rounds_per_group * m_b; }

i64 Plan::neo_cells() const { return cells_dealt() ? group_rows_dealt * n_b() / C() : neo_tile_rows() * n_b(); }

namespace {
// The cuts of the NEOs' runs of cells (conv2d_cell_runs.hpp, the kernels' definition): whether every NEO's run has
// one, and the most passes, cells of a pass and tile-rows of a pass among them.
struct CellCuts {
    bool found = false;
    i64 passes = 0;
    i64 pass_cells = 0;
    i64 pass_rows = 0;
};

CellCuts cell_cuts(const Plan& plan) {
    const i64 run = plan.neo_cells();
    const i64 n_b = plan.n_b();
    if (run < 1 || run > static_cast<i64>(conv2d_cells::kMaxRunCells) || n_b < 1 ||
        (!plan.window_gathered && n_b > static_cast<i64>(conv2d_cells::kMaxColumns))) {
        return {};
    }
    CellCuts cuts{.found = true};
    if (plan.window_gathered) {  // by channel tiles: a strip's cells on each group of the block's tile-rows
        const i64 strip = static_cast<i64>(conv2d_cells::kStripColumns);
        const i64 neo_strips = n_b / (plan.C() * strip);
        if (neo_strips < 1 || neo_strips * plan.C() * strip != n_b) {
            return {};
        }
        const auto block_rows = static_cast<std::uint32_t>(plan.group_rows_dealt);
        for (std::uint32_t group = 0; group < conv2d_cells::block_groups(block_rows); ++group) {
            const conv2d_cells::RunCut cut = conv2d_cells::run_cut(
                0,
                conv2d_cells::group_rows(group, block_rows) * conv2d_cells::kStripColumns,
                conv2d_cells::kStripColumns,
                static_cast<std::uint32_t>(dest_tiles(plan.geo.fp32_dest_acc_en)));
            if (!cut.found) {
                return {};
            }
            cuts.passes += static_cast<i64>(cut.passes) * neo_strips;
            cuts.pass_cells = std::max<i64>(cuts.pass_cells, cut.most);
            cuts.pass_rows = std::max<i64>(cuts.pass_rows, cut.rows);
        }
        return cuts;
    }
    for (i64 neo = 0; neo < plan.C(); ++neo) {
        const auto run_cells = static_cast<std::uint32_t>(run);
        const auto columns = static_cast<std::uint32_t>(n_b);
        const conv2d_cells::RunCut cut = conv2d_cells::run_cut(
            conv2d_cells::run_first_col(static_cast<std::uint32_t>(neo), run_cells, columns),
            run_cells,
            columns,
            static_cast<std::uint32_t>(dest_tiles(plan.geo.fp32_dest_acc_en)));
        if (!cut.found) {
            return {};
        }
        cuts.passes = std::max<i64>(cuts.passes, cut.passes);
        cuts.pass_cells = std::max<i64>(cuts.pass_cells, cut.most);
        cuts.pass_rows = std::max<i64>(cuts.pass_rows, cut.rows);
    }
    return cuts;
}
}  // namespace

i64 Plan::cell_passes() const { return cell_cuts(*this).passes; }

i64 Plan::pass_cells() const { return cell_cuts(*this).pass_cells; }

bool Plan::wmc() const { return weight_mcast && g_m > 1 && geo.k_t() * n_b() >= kWmcMinSliceTiles; }

bool Plan::wmc_dram_bound() const {
    const LimitTerms terms = limit_terms();
    double others = std::max({terms.engine, terms.gather, terms.weight, terms.stage});
    for (const auto& term : {terms.deliver, terms.land, terms.compact}) {
        if (term.has_value()) {
            others = std::max(others, *term);
        }
    }
    return terms.part >= kWmcDramBoundRatio * others;
}

// Whether the base design's injectors read their shares bank by bank (the weight reader's CONV2D_WMC_BANK_READS):
// the PIPE wave, with no more injectors reading at once, over all N groups, than kWmcBankReaders.
bool Plan::wmc_bank_reads() const {
    if (!(kind == PlanKind::Base && wmc() && wmc_pipe() && !head_first)) {
        return false;
    }
    return g_n * std::min(wmc_shares(), wmc_dram_readers()) <= kWmcBankReaders;
}

i64 Plan::wmc_dram_readers() const {
    if (head_first) {
        return kind == PlanKind::NeoChannels ? head_shares() : head_readers();
    }
    if (kind == PlanKind::Ksplit) {
        return kKsplitDramReaders;
    }
    if (kind == PlanKind::Planes) {
        return kPlanesDramReaders;
    }
    // Rounds halves to even, as nearbyint does in the default rounding mode
    const double readers = std::nearbyint(kWDramHart / kWDramPart / static_cast<double>(g_n));
    return std::max<i64>(1, static_cast<i64>(readers));
}

bool Plan::wmc_pipe() const {
    if (head_first) {
        return true;
    }
    if (kind == PlanKind::Planes) {
        return wmc();
    }
    if (!wmc()) {
        return false;
    }
    const LimitTerms terms = limit_terms();
    return terms.weight >= kWmcPipeMinRatio * (terms.stage + terms.gather);
}

bool Plan::wmc_bias_inject() const {
    if (head_first || (kind == PlanKind::Planes && planes_head())) {
        return geo.has_bias;
    }
    return wmc() && geo.has_bias && !wmc_dram_bound() && g_m * n_b() >= kWmcBiasInjectMinTiles;
}

i64 Plan::wmc_shares() const {
    if (head_first) {
        return head_shares();
    }
    if (kind == PlanKind::Ksplit) {
        return std::max<i64>(1, std::min(g_m, geo.k_t() * n_b() / kWmcShareMinTiles));
    }
    if (!wmc()) {
        return 0;
    }
    if (kind == PlanKind::Planes) {
        if (planes_head()) {
            return head_shares();
        }
        return std::max<i64>(1, std::min(g_m, ceil_div(geo.k_t() * n_b(), kPlanesShareTiles)));
    }
    const bool one_unit_split = kw_hi() > 0 && k_hi() == 0 && rounds_per_group == 1;
    if (wmc_dram_bound() && !one_unit_split) {
        return 1;
    }
    const i64 tiles = geo.k_t() * n_b();
    const i64 per = geo.row_entries() > 1 ? kWmcShareTilesTaps : kWmcShareTiles;
    return std::max<i64>(1, std::min(g_m, std::max(ceil_div(tiles, per), std::min<i64>(2, tiles / kWmcShareMinTiles))));
}

i64 Plan::window_depth_blocks() const {
    if (kind != PlanKind::Base) {
        return 0;
    }
    if (window_gathered) {  // a reader thread's slots hold one group of the block's tile-rows
        return static_cast<i64>(conv2d_cells::group_depth(static_cast<std::uint32_t>(group_rows_dealt)));
    }
    const i64 cap = kRingCap / (C() * geo.entry_tiles() * geo.tile_bytes);
    const i64 units =
        geo.spans_regime ? kSpansWindowDepthUnits : geo.taps_regime ? kTapsWindowDepthUnits : kWindowDepthUnits;
    const i64 depth = std::min(units * geo.row_entries() * m_b, cap);
    // Whole units a NEO where a NEO pops a unit's entries at once (several entries a tile-row, or spans).
    return mb2() && (geo.row_entries() > 1 || geo.spans_regime) ? depth - depth % m_b : depth;
}

i64 Plan::window_rows_entries() const {
    return window_in_place() ? geo.in_shard_rows / kTile : window_depth_blocks() * reader_threads();
}

i64 Plan::reader_threads() const {
    return window_gathered ? static_cast<i64>(conv2d_cells::block_groups(static_cast<std::uint32_t>(group_rows_dealt)))
                           : kReaders;
}

i64 Plan::gather_inflight() const {
    const i64 ids = window_depth_blocks() >= 3 ? 2 : 1;
    const i64 share = kGatherInflight / (reader_threads() * clusters() * ids);
    return std::max(kGatherInflightMin, std::min(kGatherInflightMax, share));
}

i64 Plan::k_lo() const { return k_ring_split(geo, C(), m_b, mb2()); }

i64 Plan::kw_lo() const { return k_weight_split(geo, C(), m_b, n_b(), mb2()); }

i64 Plan::window_tiles_entries() const { return mb2() ? 0 : kWindowTilesDepth * m_b * k_lo() * C(); }

i64 Plan::window_tiles_hi_entries() const { return kWindowTilesDepth * m_b * k_hi() * C(); }

i64 Plan::out_entries() const {
    switch (kind) {
        case PlanKind::Base: return kOutDepthSubblocks * (mb2() ? m_b : 1) * n_sub() * C();
        case PlanKind::NeoChannels: return out_shard_rows() / kTile * geo.n_t();
        case PlanKind::Ksplit: return rounds_per_group * blk();
        case PlanKind::Planes: return C() * planes_neo_passes() * passes() * blk();
        case PlanKind::Pad: {
            const i64 units = stair ? stair_passes() : rounds_per_group;
            return std::min(kPadgridOutDepthUnits, units) * C() * out_block();
        }
        // No ring: the output is packed into its shard (the LanesPlan, the SpansPlan), or into the store and
        // brought home (the ColumnsPlan).
        case PlanKind::Lanes:
        case PlanKind::Spans:
        case PlanKind::Columns: return 0;
    }
    return 0;
}

bool Plan::out_in_place() const {
    switch (kind) {
        case PlanKind::Base: return !out_dram && g_n == 1 && kWriters == 1;
        case PlanKind::NeoChannels:
        case PlanKind::Ksplit:
        case PlanKind::Spans: return true;
        default: return false;
    }
}

bool Plan::out_shadow() const {
    if (kind != PlanKind::Base) {
        return false;
    }
    return !out_dram && g_n > 1 && kWriters == 1 && out_shard_rows() / kTile * geo.n_t() * geo.tile_bytes <= kRingCap;
}

bool Plan::out_through_writer() const {
    if ((kind != PlanKind::Base && kind != PlanKind::NeoChannels) || out_dram || geo.native_out_rows == 0 ||
        packs_native_shards()) {
        return false;
    }
    if (kind == PlanKind::NeoChannels) {
        return true;  // (its ring of the plan's shard is one ring: choose_neo_channels_plan lists no other plan)
    }
    // The ring that stands for the plan's shard is one ring.
    return !(out_in_place() || out_shadow()) || out_shard_rows() / kTile * geo.n_t() * geo.tile_bytes <= kRingCap;
}

i64 Plan::out_shard_rows() const {
    switch (kind) {
        case PlanKind::Lanes: return lanes_strided ? lanes_out_rows * kTile : geo.in_shard_rows;
        case PlanKind::Columns: return columns_strided ? kTile : geo.in_shard_rows;
        case PlanKind::NeoChannels:
        case PlanKind::Ksplit: return rounds_per_group * m_b * kTile;
        case PlanKind::Pad: {
            // The native op's shards where the call has them on the grid's first cores (the writer sends every tile to
            // its shard's core, so the clusters pack any cut of the tile-rows). A plan with the row pass has its own
            // count of them (out_cores).
            if (!geo.in_untilize && geo.native_out_rows) {
                return geo.native_out_rows * kTile;
            }
            const i64 holders = out_cores() ? out_cores() : grid_cores ? grid_cores : g_m;
            return ceil_div(geo.m_t(), holders) * kTile;
        }
        case PlanKind::Spans: return spans_rows * kTile;
        default: return (group_rows_dealt ? group_rows_dealt : rounds_per_group * C() * m_b) * kTile;
    }
}

std::pair<i64, i64> Plan::group_rounds(i64 m) const {
    const i64 first = m * rounds_per_group;
    if (kind == PlanKind::Pad) {
        return {first, ceil_div(group_span(m).second, C() * m_b)};
    }
    if (kind == PlanKind::Planes) {  // tile-rows: the call's, dealt to the M groups as evenly as whole rows allow
        const auto run = conv2d_planes::EvenCut(planes_u32(geo.m_t()), planes_u32(g_m)).part(planes_u32(m));
        return {run.first, run.count};
    }
    return {first, std::max<i64>(0, std::min(rounds_per_group, num_rounds() - first))};
}

std::pair<i64, i64> Plan::band_of(i64 m) const {
    switch (kind) {
        case PlanKind::NeoChannels: {
            const auto [first, units] = group_rounds(m);
            return {first * m_b * kTile, units * m_b * kTile};
        }
        case PlanKind::Planes: return {0, 0};
        case PlanKind::Pad: {
            const auto [first, rows] = group_span(m);
            if (rows == 0) {
                return {0, 0};
            }
            const i64 lo = padded_base(first);
            const i64 hi = padded_base(first + rows - 1) + kTile + reach();
            return {lo, hi - lo};
        }
        default: {
            const auto [first, rounds] = group_rounds(m);
            if (!geo.banded() || rounds == 0) {
                return {0, 0};
            }
            const i64 unit_rows = C() * m_b;
            return band_range(geo, first * unit_rows, std::min((first + rounds) * unit_rows, geo.m_t()));
        }
    }
}

i64 Plan::band_sticks() const {
    if (kind == PlanKind::Planes) {
        return 0;
    }
    i64 most = 0;
    for (i64 m = 0; m < g_m; ++m) {
        most = std::max(most, band_of(m).second);
    }
    return most;
}

i64 Plan::band_rows_of(i64 m) const { return geo.unband() ? ceil_div(band_of(m).second, kTile * C()) : 0; }

i64 Plan::band_rows_per_neo() const {
    i64 most = 0;
    for (i64 m = 0; m < g_m; ++m) {
        most = std::max(most, band_rows_of(m));
    }
    return most;
}

i64 Plan::band_rows_entries() const { return band_rows_per_neo() * C() * geo.c_in_t(); }

i64 Plan::band_tiles_entries() const { return geo.unband() ? kUnbandInDepth * C() * geo.c_in_t() : 0; }

i64 Plan::band_rounds() const {
    std::uint32_t most = 0;
    for (i64 m = 0; m < g_m; ++m) {
        const auto [first, rounds] = group_rounds(m);
        most = std::max(
            most,
            conv2d_spans::band_rounds(
                spans_u32(first * C() * m_b),
                conv2d_spans::cluster_tile_rows(
                    spans_u32(first), spans_u32(rounds), spans_u32(C()), spans_u32(m_b), spans_u32(geo.m_t())),
                spans_u32(C()),
                spans_u32(rounds_per_group * m_b),
                spans_u32(geo.m()),
                spans_u32(geo.h_out),
                spans_u32(geo.w_out),
                spans_u32(geo.h),
                spans_u32(geo.sh),
                spans_u32(geo.dh * (geo.kh - 1))));
    }
    return most;
}

i64 Plan::band_stage_batch() const {
    const i64 share = kBandStageInflight / (2 * kReaders * clusters());
    return std::max(kBandStageBatchMin, std::min(kBandStageBatchMax, share));
}

i64 Plan::band_entries() const {
    switch (kind) {
        case PlanKind::Ksplit: return rounds_per_group * m_b * geo.k_t();
        case PlanKind::Planes: return std::min(shard_bytes(), kRingCap) / geo.tile_bytes;
        default:
            if (kind == PlanKind::Base && geo.spans_regime) {  // cb_band: rounds of one row of each thread
                return band_rounds() * C() * geo.band_row_sticks() * geo.stick_bytes() / geo.tile_bytes;
            }
            return ceil_div(band_sticks() * geo.stick_bytes(), geo.tile_bytes);
    }
}

i64 Plan::band_bytes() const {
    switch (kind) {
        case PlanKind::Base:
            if (geo.spans_regime) {
                return band_entries() * geo.tile_bytes;
            }
            return geo.unband() ? 0 : band_sticks() * geo.in_pitch;
        case PlanKind::NeoChannels:
        case PlanKind::Pad: return band_entries() * geo.tile_bytes;
        default: return 0;
    }
}

bool Plan::band_shard_local() const {
    const Geometry& g = geo;
    // The op uploads the input itself, a shard a cluster of exactly the cluster's sticks, each a stick's bytes apart;
    // the positions are whole tile-rows, so the last shard ends on a tile-row too; and one N group, where every
    // cluster holds a shard.
    return kind == PlanKind::NeoChannels && g_n == 1 && g.host_upload == HostUpload::L1Shards &&
           g.source == Source::Shard && !g.tiled && g.m() % kTile == 0 && g.in_pitch == g.stick_bytes() &&
           g.in_shard_rows == rounds_per_group * m_b * kTile && g.in_shard_bytes == band_entries() * g.tile_bytes;
}

bool Plan::band_in_place() const { return dest_whole(); }

i64 Plan::band_staged_bytes() const {
    i64 sticks = 0;
    for (i64 m = 0; m < g_m; ++m) {
        sticks += band_of(m).second;
    }
    return g_n * sticks * geo.in_pitch;
}

bool Plan::band_chunked() const {
    return geo.banded() && !geo.unband() && geo.source == Source::Shard && geo.in_pitch == geo.stick_bytes() &&
           band_staged_bytes() >= kBandChunkMinStagedBytes;
}

i64 Plan::ring_bytes() const {
    const i64 bias = geo.has_bias ? bias_entries() : 0;
    switch (kind) {
        case PlanKind::Base:
            // With the window in place cb_window_rows is the input's shard, which footprint_bytes counts itself.
            return (window_in_place() ? 0 : window_rows_entries() * geo.entry_tiles() * geo.tile_bytes) +
                   geo.tile_bytes *
                       (window_tiles_entries() + window_tiles_hi_entries() + weight_entries() + weight_hi_entries() +
                        bias + out_entries() + band_rows_entries() + band_tiles_entries());
        case PlanKind::NeoChannels:
            // With the band in place cb_band is the input's shard, which footprint_bytes counts itself.
            return (band_in_place() ? 0 : band_bytes()) + geo.tile_bytes * (weight_entries() + bias);
        case PlanKind::Ksplit: return geo.tile_bytes * (weight_entries() + bias + send_entries() + send_entries() + 1);
        case PlanKind::Planes: return geo.tile_bytes * (weight_entries() + weight_hi_entries() + bias + out_entries());
        case PlanKind::Pad:
            // With the row pass: the ready block behind the band too.
            return band_bytes() + geo.tile_bytes * (weight_entries() + bias + out_entries() +
                                                    (geo.in_untilize ? kRowPassReadyEntries : 0));
        case PlanKind::Lanes: return lanes_store_tiles() * geo.tile_bytes;  // no ring: the store
        case PlanKind::Spans: return spans_store_tiles() * geo.tile_bytes;  // no ring: the store
        case PlanKind::Columns: return columns_store_tiles() * geo.tile_bytes;  // no ring: the store
    }
    return 0;
}

i64 Plan::footprint_bytes() const {
    switch (kind) {
        case PlanKind::Base: {
            const i64 out_shard = out_dram ? 0 : out_shard_rows() * geo.n_t() * kTile * geo.elem_bytes;
            // Through the writer the plan's shard is a ring of the program, and the output's own shard, the native
            // op's, lies beside it.
            const i64 native_shard =
                out_through_writer() ? geo.native_out_rows * kTile * geo.n_t() * kTile * geo.elem_bytes : 0;
            return ring_bytes() + band_bytes() + geo.in_shard_bytes + out_shard + native_shard;
        }
        case PlanKind::NeoChannels:
            // (through the writer the plan's shard is a ring of the program, and the native op's lies beside it)
            return ring_bytes() + geo.in_shard_bytes + out_shard_rows() * geo.n_t() * kTile * geo.elem_bytes +
                   (out_through_writer() ? geo.native_out_rows * kTile * geo.n_t() * kTile * geo.elem_bytes : 0);
        case PlanKind::Pad:
        case PlanKind::Lanes:
        case PlanKind::Spans:
        case PlanKind::Columns:
            return ring_bytes() + geo.in_shard_bytes + out_shard_rows() * geo.n_t() * kTile * geo.elem_bytes;
        case PlanKind::Ksplit:
            return ring_bytes() + band_entries() * geo.tile_bytes +
                   out_shard_rows() * n_blk() * kTile * full->elem_bytes;
        case PlanKind::Planes: return ring_bytes() + shard_bytes();
    }
    return 0;
}

i64 Plan::static_bytes() const {
    if (kind == PlanKind::Lanes || kind == PlanKind::Spans || kind == PlanKind::Columns) {
        return 0;  // no ring and no scratchpad: the store is a tensor, which ring_bytes counts for the footprint
    }
    if (kind != PlanKind::Base) {
        // (a NeoChannelsPlan through the writer packs into a ring of the program instead of the output's shard)
        return ring_bytes() +
               (kind == PlanKind::NeoChannels && out_through_writer() ? out_entries() * geo.tile_bytes : 0);
    }
    // ring_bytes counts cb_out_tiles, which is the output's own shard where the NEOs pack it in place or through its
    // shadow (through the writer, out_through_writer, a ring of the program of that size instead); the band is a ring
    // or a scratchpad of the program, and with spans a word names it.
    const bool shard_ring = out_in_place() || out_shadow();
    const i64 out_ring = shard_ring ? out_entries() * geo.tile_bytes : 0;
    const i64 own_shard =
        shard_ring && out_through_writer() ? out_shard_rows() * geo.n_t() * kTile * geo.elem_bytes : 0;
    return ring_bytes() - out_ring + own_shard + band_bytes() + (geo.spans_regime ? kBandBaseBytes : 0);
}

SpansCluster Plan::spans_cluster(i64 m) const {
    const Geometry& g = geo;
    SpansCluster cluster;
    cluster.first_row = m * spans_rows;
    cluster.rows = std::max<i64>(0, std::min(spans_rows, g.m_t() - cluster.first_row));
    if (cluster.rows == 0) {
        return cluster;
    }
    // The input row that window row 0 of an output position reads (no padding above the image).
    const i64 image = g.h_out * g.w_out;
    const auto input_row = [&](i64 position) { return position / image * g.h + position % image / g.w_out * g.sh; };
    cluster.in_first = input_row(cluster.first_row * kTile);
    const i64 in_last = input_row(std::min((cluster.first_row + cluster.rows) * kTile, g.m()) - 1) + g.kh - 1;
    cluster.in_count = in_last - cluster.in_first + 1;
    if (spans_staged) {
        // Every row is staged: none is the cluster's own.
        cluster.local_first = cluster.in_first + cluster.in_count;
        return cluster;
    }
    // The rows that the first half of a crossing tile-row reads: the window's rows of the output row it ends.
    for (i64 row = cluster.first_row; row < cluster.first_row + cluster.rows; ++row) {
        const i64 position = row * kTile;
        if (position % image % g.w_out + kTile > g.w_out) {
            cluster.top_last = std::max(cluster.top_last, input_row(position) + g.kh - 1);
        }
    }
    // The cluster's shard holds sticks [m * in_shard_rows, ...) of the input, an input row g.w of them. A row is the
    // cluster's own where the shard holds it whole; the last of them is not, where a crossing tile-row's first half
    // reads it and the shard ends less than the slack behind it: what a load reads lies in the shard. (A row before
    // the last has a whole row of the shard behind it.)
    const i64 shard_lo = m * g.in_shard_rows;
    const i64 shard_hi = shard_lo + g.in_shard_rows;
    cluster.local_first = std::max(cluster.in_first, ceil_div(shard_lo, g.w));
    i64 own_last = std::min(in_last, std::min(shard_hi, g.n * g.h * g.w) / g.w - 1);
    if (own_last <= cluster.top_last && (own_last + 1) * g.w + kSpansSlackSticks > shard_hi) {
        --own_last;
    }
    cluster.local_count = std::max<i64>(0, own_last - cluster.local_first + 1);
    return cluster;
}

std::vector<SpansPiece> Plan::spans_pieces(i64 m) const {
    const Geometry& g = geo;
    const SpansCluster cluster = spans_cluster(m);
    std::vector<SpansPiece> pieces;
    if (cluster.rows == 0) {
        return pieces;
    }
    // A run of consecutive rows, staged back to back from `to` on: one read for each shard it lies in.
    const auto stage = [&](i64 first_row, i64 rows, i64 to) {
        for (i64 at = first_row * g.w, end = (first_row + rows) * g.w; at < end;) {
            const i64 stop = std::min(end, (at / g.in_shard_rows + 1) * g.in_shard_rows);
            pieces.push_back(SpansPiece{.first = at, .sticks = stop - at, .to = to + at - first_row * g.w});
            at = stop;
        }
    };
    stage(cluster.in_first, cluster.head(), 0);
    stage(cluster.local_first + cluster.local_count, cluster.tail(), spans_head * g.w);
    return pieces;
}

i64 Plan::spans_neo_rows() const { return ceil_div(spans_rows, C()); }

i64 Plan::spans_payload_tiles() const {
    const i64 tiles = geo.n_t() * (geo.k_t() + (geo.has_bias ? 1 : 0));
    return ceil_div(tiles, kSpansPacketTiles) * kSpansPacketTiles;
}

i64 Plan::spans_seam_sticks() const { return (spans_head + spans_tail) * geo.w + kSpansSlackSticks; }

i64 Plan::spans_store_tiles() const {
    // The signal page, the weights' multicast, its mark's page, the seam rows.
    return 2 + spans_payload_tiles() + ceil_div(spans_seam_sticks() * geo.stick_bytes(), geo.tile_bytes);
}

bool Plan::rounds_rotated() const {
    return g_n > 1 && rounds_per_group > 1 && !geo.banded() && !geo.unband() && geo.source == Source::Shard;
}

i64 Plan::round_rot(i64 n, i64 rounds) const {
    if (!rounds_rotated() || rounds <= 1) {
        return 0;
    }
    return g_n >= rounds ? n % rounds : n * rounds / g_n;
}

bool Plan::gather_own_shard() const {
    if (geo.banded() || geo.in_shards_by_plan) {
        return true;
    }
    if (geo.source != Source::Shard || geo.in_shard_cores.empty() || !grid_x) {
        return false;
    }
    i64 own = 0;
    i64 total = 0;
    const i64 unit_rows = C() * m_b;
    for (i64 m = 0; m < g_m; ++m) {
        const auto [first, rounds] = group_rounds(m);
        const auto [lo, count] = band_range(geo, first * unit_rows, std::min((first + rounds) * unit_rows, geo.m_t()));
        total += count * g_n;
        const std::pair<i64, i64> core{m % grid_x, m / grid_x};
        for (std::size_t k = 0; k < geo.in_shard_cores.size(); ++k) {
            if (geo.in_shard_cores[k] == core) {
                const i64 kk = static_cast<i64>(k);
                own += std::max<i64>(
                    0, std::min(lo + count, (kk + 1) * geo.in_shard_rows) - std::max(lo, kk * geo.in_shard_rows));
            }
        }
    }
    return total > 0 && 2 * own >= total;
}

LimitTerms Plan::limit_terms() const {
    const Geometry& g = geo;
    LimitTerms terms;
    switch (kind) {
        case PlanKind::Base: {
            const double untilize = static_cast<double>(band_rows_per_neo() * g.c_in_t()) * kWTilize;
            if (mb2() && g.spans_regime) {
                terms.engine = static_cast<double>(neo_tile_rows() * n_b()) * g.product_tiles() * kWMmSnake;
            } else if (mb2()) {
                terms.engine =
                    static_cast<double>((window_block() ? neo_cells() : neo_tile_rows() * n_b()) * g.k_t()) * kWMmSnake;
                if (cells_dealt()) {
                    terms.engine += static_cast<double>(cell_passes()) * kWCellPass;
                }
            } else {
                terms.engine = static_cast<double>(rounds_per_group * m_b * g.k_t()) *
                                   (static_cast<double>(n_b()) * kWMm + kWTilize) +
                               untilize;
            }
            double w_copy = kWCopy;
            if (mb2()) {
                const bool remote = g.row_entries() == 1 && !gather_own_shard();
                w_copy = remote ? kWCopyRemote : kWCopyFused;
            }
            // The gather's term is the gathered window's for every base plan. A plan whose window is in place
            // (window_in_place) gathers nothing and keeps the term: its clusters and its wave are chosen as for the
            // gathered window.
            const i64 lanes = out_shard_rows() / kTile;
            if (g.taps_regime) {
                terms.gather = static_cast<double>(lanes) * g.window_tiles() * w_copy;
            } else {
                terms.gather = static_cast<double>(lanes * g.k_t()) * w_copy;
            }
            if (g.gather_reads() || g.gather_runs() != 0.0) {
                terms.gather += static_cast<double>(lanes) *
                                (static_cast<double>(g.gather_reads()) * kWDenseRead + g.gather_runs() * kWTapsRun);
            }
            terms.weight = static_cast<double>(g.k_t() * n_b()) * kWDramCluster;
            terms.stage =
                static_cast<double>(band_sticks() * g.in_pitch) / static_cast<double>(g.tile_bytes) * kWDramCluster;
            const i64 weight_tiles = (wmc() ? 1 : g_m) * g.k_t() * g.n_t();
            if (g.source != Source::Dram) {
                terms.part = static_cast<double>(weight_tiles + g_n * 0) * kWDramPart;
            } else if (g.banded()) {
                i64 sticks = 0;
                for (i64 m = 0; m < g_m; ++m) {
                    sticks += band_of(m).second;
                }
                const double source_tiles =
                    static_cast<double>(sticks * g.in_pitch) / static_cast<double>(g.tile_bytes);
                terms.part = (static_cast<double>(weight_tiles) + static_cast<double>(g_n) * source_tiles) * kWDramPart;
            } else {
                const i64 source_tiles = num_rounds() * C() * m_b * g.k_t();
                terms.part = static_cast<double>(weight_tiles + g_n * source_tiles) * kWDramPart;
            }
            const i64 rows = wave_rows();
            if (rows) {
                terms.deliver = static_cast<double>(g.k_t() * n_b() * rows) * kWMcastRow;
                if (wmc_self_tail()) {
                    terms.part += static_cast<double>(g.k_t() * n_b()) * kWDramPart;
                }
            }
            return terms;
        }
        case PlanKind::NeoChannels: {
            terms.engine = static_cast<double>(rounds_per_group * m_b * g.k_t() * n_neo()) *
                           snake_weight(pass_rows() * n_sub() / 2);
            terms.stage = static_cast<double>(band_sticks() * g.stick_bytes()) / static_cast<double>(g.tile_bytes) *
                          kWDramCluster;
            terms.weight = static_cast<double>(g.k_t() * n_b()) * kWDramCluster;
            terms.part = static_cast<double>((wmc() ? 1 : g_m) * g.k_t() * g.n_t()) * kWDramPart;
            return terms;
        }
        case PlanKind::Ksplit: {
            terms.engine =
                static_cast<double>(units_per_neo() * g_k * m_b * g.k_t() * n_blk()) * snake_weight(n_sub()) +
                static_cast<double>(units_per_neo() * (g_k - 1) * blk()) * kWAdd;
            terms.weight = static_cast<double>(g.k_t() * n_b()) * kWDramCluster;
            terms.part = static_cast<double>(full->k_t() * full->n_t()) * kWDramPart;
            return terms;
        }
        case PlanKind::Planes: {
            // the busiest NEO's products: each of its passes over every run of N_sub channel tiles
            terms.engine = 0.0;
            for (const i64 rows : planes_passes(planes_neo_rows(), planes_neo_passes())) {
                terms.engine += static_cast<double>(rows * g.k_t() * n_b()) * planes_pass_weight(rows, n_sub());
            }
            terms.weight = static_cast<double>(g.k_t() * n_b()) * kWDramCluster;
            terms.part = static_cast<double>(g.k_t() * g.n_t()) * kWDramPart;
            return terms;
        }
        case PlanKind::Spans: {
            // Not ranked against the other plans (spans_choice takes its one form): its engines' term alone.
            terms.engine = static_cast<double>(spans_neo_rows() * n_b() * g.k_t()) * kWMmSnake;
            return terms;
        }
        case PlanKind::Pad: {
            terms.engine = stair ? stair_engine_weight() : slot_engine_weight();
            terms.stage = static_cast<double>(band_sticks() * g.stick_bytes()) / static_cast<double>(g.tile_bytes) *
                          kWDramCluster;
            terms.weight = static_cast<double>(g.k_t() * n_b()) * kWDramCluster;
            terms.part = static_cast<double>((wmc() ? 1 : g_m) * g.k_t() * g.n_t()) * kWDramPart;
            const i64 out_tiles = out_shard_rows() / kTile * g.n_t();
            terms.land = (terms.stage + terms.weight + static_cast<double>(g.has_bias ? n_b() : 0) +
                          static_cast<double>(out_tiles)) *
                         kWCopy;
            terms.compact = static_cast<double>(compact_landing()) * kWNocWrite * compact_exposed();
            return terms;
        }
        case PlanKind::Lanes: {
            // A LanesPlan is not ranked against the other plans (lanes_choice takes its one form): its engines' term
            // and its lanes' parts only.
            terms.engine =
                static_cast<double>(lanes_holder_rows() * g.n_t() * g.k_t()) / static_cast<double>(C()) * kWMmSnake;
            terms.part = static_cast<double>(g.k_t() * g.n_t()) * kWDramPart;
            return terms;
        }
        case PlanKind::Columns: {
            // A ColumnsPlan is not ranked against the other plans either (columns_choice takes its one form): a
            // cluster's engines' term and the banks' time for the call's weight tiles.
            terms.engine = static_cast<double>(columns_part_rows() * columns_column_tiles() * g.k_t()) /
                           static_cast<double>(C()) * kWMmSnake;
            terms.part = static_cast<double>(g.k_t() * g.n_t()) * kWDramPart;
            return terms;
        }
    }
    return terms;
}

double Plan::limit() const {
    if (kind == PlanKind::Pad) {
        const LimitTerms t = limit_terms();
        return std::max(t.stage + std::max({t.engine, t.weight, t.part}) + *t.compact, *t.land);
    }
    return limit_terms().max();
}

double Plan::unit_limit() const {
    if (kind == PlanKind::Pad) {
        return limit();
    }
    LimitTerms terms = limit_terms();
    if (kind == PlanKind::Base && fused_tilize(*this)) {
        terms.engine -= static_cast<double>(m_b * geo.k_t()) * kWTilize;
    }
    return terms.max();
}

i64 Plan::group_rows(bool self_tail) const {
    i64 most = 0;
    for (i64 n = 0; n < g_n; ++n) {
        const auto rects = wmc_group_rects(n * g_m, g_m, grid_x);
        std::vector<std::size_t> selfs;
        if (self_tail) {
            selfs = wmc_tail_rects(rects);
        }
        std::set<i64> rows;
        for (std::size_t i = 0; i < rects.size(); ++i) {
            if (std::find(selfs.begin(), selfs.end(), i) != selfs.end()) {
                continue;
            }
            for (i64 y = rects[i][1]; y <= rects[i][3]; ++y) {
                rows.insert(y);
            }
        }
        most = std::max(most, static_cast<i64>(rows.size()));
    }
    return most;
}

i64 Plan::wave_rows() const {
    if (!(wmc() && grid_x && kw_hi() > 0 && k_hi() == 0)) {
        return 0;
    }
    return group_rows(wmc_self_tail());
}

bool Plan::wmc_self_tail() const {
    if (!(wmc() && grid_x && kw_hi() > 0 && k_hi() == 0)) {
        return false;
    }
    const double engine =
        static_cast<double>(rounds_per_group * m_b * geo.k_t()) * (static_cast<double>(n_b()) * kWMm + kWTilize);
    const double full_delivery = static_cast<double>(geo.k_t() * n_b() * group_rows(false)) * kWMcastRow;
    return full_delivery > engine && group_rows(true) < group_rows(false);
}

// --- NEO_CHANNELS ---

i64 Plan::n_neo() const { return n_b() / C(); }

i64 Plan::pass_rows() const {
    if (kind == PlanKind::Base) {
        if (cells_dealt()) {
            return cell_cuts(*this).pass_rows;
        }
        return window_block() ? dealt_pass_shape(neo_tile_rows(), n_b(), geo.fp32_dest_acc_en).first : m_b;
    }
    const i64 rows = rounds_per_group * m_b;
    const i64 dest = dest_tiles(geo.fp32_dest_acc_en);
    if (kind == PlanKind::NeoChannels && m_b == kNeoChannelsSingleTileRows) {
        return dest_whole() ? rows : std::min(rows, dest / kNeoChannelsWidePassTiles);
    }
    if (rows <= m_b || n_neo() % 2) {
        return m_b;
    }
    if (rows * 2 <= dest) {
        return rows;
    }
    const i64 pair_sub = largest_divisor_at_most(n_neo(), dest / m_b);
    return 2 * m_b * 2 <= dest && m_b * pair_sub * 2 <= dest ? 2 * m_b : m_b;
}

bool Plan::dest_whole() const {
    if (kind != PlanKind::NeoChannels || m_b != kNeoChannelsSingleTileRows || n_neo() % kNeoChannelsWidePassTiles) {
        return false;
    }
    // Not with a 32-bit accumulator (three or four tile-rows a cluster would fit its single-buffered DEST): such a
    // call keeps its passes on a double-buffered DEST.
    if (geo.fp32_dest_acc_en) {
        return false;
    }
    // The one pass walks every tile-row of the cluster for each K tile, so it starts when the cluster's whole band is
    // there: only with the band in place, which is there from the start.
    if (!band_shard_local()) {
        return false;
    }
    // More accumulators than a pass has in a double-buffered DEST (fewer are one pass there), no more than the
    // single-buffered DEST holds.
    const i64 accumulators = rounds_per_group * m_b * kNeoChannelsWidePassTiles;
    return accumulators > dest_tiles(geo.fp32_dest_acc_en) && accumulators <= dest_whole_tiles(geo.fp32_dest_acc_en);
}

i64 Plan::passes() const { return kind == PlanKind::NeoChannels ? n_neo() / n_sub() : n_b() / n_sub(); }

i64 Plan::wslot_group_tiles() const { return C() * n_sub(); }

i64 Plan::head_unit() const { return kind == PlanKind::NeoChannels ? wslot_group_tiles() : n_b(); }

i64 Plan::band_unit_sticks() const { return kNeoChannelsUnitTileRows * kTile; }

i64 Plan::band_unit_entries() const { return band_unit_sticks() * geo.stick_bytes() / geo.tile_bytes; }

i64 Plan::placed_shares() const {
    if (kind != PlanKind::NeoChannels) {
        return wmc_shares();
    }
    if (head_wave(1)) {
        return head_shares();
    }
    Plan wave = *this;
    wave.head_first = false;
    return wave.wmc_shares();
}

i64 Plan::pass_tile_rows() const { return kind == PlanKind::Base ? neo_tile_rows() : rounds_per_group * m_b; }

i64 Plan::pass_units() const { return ceil_div(pass_tile_rows(), pass_rows()); }

double Plan::land() const {
    const Geometry& g = geo;
    switch (kind) {
        case PlanKind::NeoChannels: {
            // The rank counts a band in place as one staged, and of the one pass on a single-buffered DEST the
            // tile-rows a pass has on a double-buffered one: the plan is ranked as the same cut in passes on half of
            // DEST, so which cut the rule takes for a call does not depend on whether its tile-rows are then one pass.
            const double band =
                static_cast<double>(band_sticks() * g.stick_bytes()) / static_cast<double>(g.tile_bytes);
            const i64 first_rows =
                dest_whole() ? dest_tiles(g.fp32_dest_acc_en) / kNeoChannelsWidePassTiles : pass_rows();
            const double first = std::min(
                band, static_cast<double>(first_rows * kTile * g.stick_bytes()) / static_cast<double>(g.tile_bytes));
            const i64 wave = g.k_t() * n_b() + (g.has_bias ? n_b() : 0);
            return (n_neo() >= 2 ? std::max(band, first + static_cast<double>(wave))
                                 : band + static_cast<double>(wave)) *
                   kWCopy;
        }
        case PlanKind::Ksplit:
            return static_cast<double>(g.k_t() * n_b() + (g.has_bias ? n_b() : 0) + send_entries()) * kWCopy;
        case PlanKind::Planes: return static_cast<double>(g.k_t() * n_b() + (g.has_bias ? n_b() : 0)) * kWCopy;
        default: return 0.0;
    }
}

double Plan::chain() const {
    switch (kind) {
        case PlanKind::NeoChannels:
            return limit_terms().engine + static_cast<double>(pass_units() * passes()) * kWFusedPass;
        case PlanKind::Ksplit: return limit_terms().engine + static_cast<double>(units_per_neo() * g_k) * kWFusedPass;
        case PlanKind::Planes: return planes_chain(planes_neo_rows(), planes_neo_passes()).back();
        default: return 0.0;
    }
}

double Plan::intake() const {
    const Geometry& g = geo;
    const double wave = static_cast<double>(g.k_t() * n_b() + (g.has_bias ? n_b() : 0));
    if (g_n == 1) {
        return wave * kWCopy;
    }
    const double band = static_cast<double>(band_sticks() * g.stick_bytes()) / static_cast<double>(g.tile_bytes);
    const double output = static_cast<double>((g_n - 1) * pass_tile_rows() * n_b());
    return (wave + std::max(band, output)) * kWCopy;
}

bool Plan::packs_native_shards() const {
    if ((kind != PlanKind::Base && kind != PlanKind::NeoChannels) || out_dram || geo.native_out_rows == 0 ||
        out_shard_rows() != geo.native_out_rows * kTile) {
        return false;
    }
    // The shards lie on N group 0's clusters. With one N group those are the grid's first cores row by row (the
    // clusters row-major; a NeoChannelsPlan of the native op's shard height is kept there, shard_local_cores, unless
    // its band outweighs its output: that one stays beside its bands and sends). With several, where the N group's
    // clusters are one grid row or whole grid rows: on rows of their own (compact_placement) or row-major over the
    // grid, N group 0 then starts at the grid's first core and fills its rows. Any other shape depends on the placement
    // and counts as not the native op's.
    if (g_n == 1) {
        return !band_outweighs_output();
    }
    if (grid_x <= 0) {
        return false;
    }
    const i64 rows = ceil_div(g_m, grid_x);
    return rows == 1 || ceil_div(g_m, rows) == grid_x;
}

bool Plan::band_outweighs_output() const {
    if (!(kind == PlanKind::NeoChannels && g_n == 1 && geo.source == Source::Shard && !geo.in_shard_cores.empty() &&
          !geo.in_shards_by_plan && geo.native_out_rows == rounds_per_group * m_b && band_entries() > out_entries())) {
        return false;
    }
    // Not where the input's shards are the plan's own cut on the native op's cores: every cluster's band then lies
    // on the core that holds its tile-rows of the output, and nothing crosses.
    bool bands_at_home =
        geo.in_shard_rows == out_shard_rows() && grid_x > 0 && static_cast<i64>(geo.in_shard_cores.size()) >= g_m;
    for (i64 m = 0; bands_at_home && m < g_m; ++m) {
        bands_at_home = geo.in_shard_cores[static_cast<std::size_t>(m)] == std::pair<i64, i64>{m % grid_x, m / grid_x};
    }
    return !bands_at_home;
}

double Plan::move() const {
    if (out_dram || geo.native_out_rows == 0 || packs_native_shards()) {
        return 0.0;
    }
    if (out_through_writer()) {
        // The plan's own writers send it, inside its program. A core that holds a native shard and is one of the
        // plan's clusters takes that shard in and sends its cluster's tiles out through one interface: a copy each.
        const i64 tiles = geo.native_out_rows * geo.n_t() + out_shard_rows() / kTile * n_b();
        return static_cast<double>(tiles) * kWCopy;
    }
    return kWMoveFixed + static_cast<double>(geo.m_t() * geo.n_t()) * kWMoveTile;
}

std::pair<double, double> Plan::rank() const {
    const double c = chain();
    if (kind == PlanKind::Planes) {
        return {std::max({c, land(), deliver(), limit_terms().part}) + store(), c};
    }
    if (kind == PlanKind::NeoChannels) {
        // The plan's own limit, then the move of its output where its shards are not the native op's.
        const double limit =
            g_n > 1 ? std::max({c, land(), limit_terms().part, intake()}) : std::max({c, land(), limit_terms().part});
        return {limit + move(), c};
    }
    return {std::max({c, land(), limit_terms().part}), c};
}

// --- KSPLIT ---

i64 Plan::n_blk() const { return geo.n_t() / g_k; }

i64 Plan::units_per_neo() const { return rounds_per_group / C(); }

i64 Plan::blk() const {
    return kind == PlanKind::Planes ? planes_block_rows() * n_sub()
                                    : m_b * (kind == PlanKind::Ksplit ? n_blk() : n_sub());
}

i64 Plan::send_entries() const { return (g_k - 1) * rounds_per_group * blk(); }

// --- PLANES ---

i64 Plan::group_sticks() const { return rounds_per_group * m_b * kTile; }

i64 Plan::shard_sticks() const {
    i64 sticks = 0;
    for (i64 r = 0; r < std::min(geo.kh, geo.sh); ++r) {
        const i64 q = (geo.kh - 1 - r) / geo.sh;
        sticks += geo.kw * (group_sticks() + q * geo.w_out);
    }
    return sticks;
}

i64 Plan::shard_bytes() const { return shard_sticks() * geo.in_pitch; }

i64 Plan::last_tiles() const { return ceil_div(geo.m_t() * geo.n_t(), planes_neo_passes() * passes()); }

i64 Plan::planes_neo_rows() const { return ceil_div(rounds_per_group, C()); }

i64 Plan::planes_pass_rows() const {
    // A pass one channel tile wide loads a window tile for every product, so its products take as long in passes of
    // one tile-row as in longer ones. Where the store of the call's output takes longer than the products of the
    // plan's busiest NEO, the store sets the call's end, and it starts with the first pass's tiles: such a plan's
    // passes take one tile-row each, which hands the first tiles over soonest and the later ones as the store takes
    // them.
    if (n_sub() == 1) {
        const double store = static_cast<double>(geo.m_t() * geo.n_t()) * kWDramPart;
        const double products = static_cast<double>(planes_neo_rows() * geo.k_t() * n_b()) * kWTilize;
        if (store > products) {
            return kPlanesStoreLedPassTileRows;
        }
    }
    return kPlanesPassTileRows;
}

i64 Plan::planes_block_rows() const {
    const i64 dest_rows = dest_tiles(geo.fp32_dest_acc_en) / n_sub();
    // A pass takes a NEO's odd tile-row with it where its walk then loads fewer tiles a product. A pass one channel
    // tile wide loads a window tile for every product whatever its tile-rows, so its odd tile-row is a pass of its
    // own, which hands the full passes' tiles to the store without waiting for it.
    const i64 most = n_sub() == 1 ? planes_pass_rows() : planes_pass_rows() + 1;
    return std::min({dest_rows, most, planes_neo_rows()});
}

std::vector<i64> Plan::planes_passes(i64 rows, i64 passes) const {
    const conv2d_planes::PassCut cut(
        planes_u32(rows), planes_u32(passes), planes_u32(planes_pass_rows()), planes_u32(planes_block_rows()));
    std::vector<i64> pass_rows;
    pass_rows.reserve(static_cast<std::size_t>(passes));
    for (i64 p = 0; p < passes; ++p) {
        const i64 count = cut.count(planes_u32(p));
        TT_FATAL(
            count <= planes_block_rows(),
            "conv2d codegen: pass {} of a PLANES run of {} tile-rows in {} passes takes {} tile-rows, a block holds {}",
            p,
            rows,
            passes,
            count,
            planes_block_rows());
        pass_rows.push_back(count);
    }
    return pass_rows;
}

i64 Plan::planes_neo_passes() const {
    return conv2d_planes::run_passes(
        planes_u32(planes_neo_rows()), planes_u32(planes_pass_rows()), planes_u32(planes_block_rows()));
}

std::vector<double> Plan::planes_chain(i64 rows, i64 passes) const {
    std::vector<double> ends;
    ends.reserve(static_cast<std::size_t>(passes * this->passes()));
    double work = 0.0;
    for (const i64 pass : planes_passes(rows, passes)) {
        for (i64 s = 0; s < this->passes(); ++s) {
            if (pass) {  // a pass without rows is a block pushed unwritten
                work +=
                    static_cast<double>(pass * geo.k_t() * n_sub()) * planes_pass_weight(pass, n_sub()) + kWFusedPass;
            }
            ends.push_back(work);
        }
    }
    return ends;
}

double Plan::deliver() const {
    if (!grid_x) {
        return 0.0;
    }
    return static_cast<double>(geo.k_t() * n_b() * ceil_div(g_m, grid_x)) * kWMcastRow;
}

double Plan::store() const { return static_cast<double>(last_tiles()) * kWDramPart; }

double Plan::planes_wave() const {
    // The slice's multicasts follow one another, each with its fixed cost (the bias's before the shares').
    const i64 shares = wmc_shares();
    const double stream = land() + static_cast<double>(shares + (wmc_bias_inject() ? 1 : 0)) * kWMulticast;
    // The last share is multicast once the device has read every slice from DRAM.
    const i64 last_rows = planes_head() ? head_rows().back() : ceil_div(geo.k_t(), shares);
    const double last = limit_terms().part + static_cast<double>(last_rows * n_b()) * kWCopy + kWMulticast;
    return std::max({stream, deliver(), last});
}

double Plan::planes_store_limit() const {
    // The NEOs of each (tile-rows, passes): a plan has a few, its clusters and their NEOs differ by a tile-row.
    std::map<std::pair<i64, i64>, i64> neos;
    for (i64 m = 0; m < g_m; ++m) {
        const std::uint32_t rows = planes_u32(group_rounds(m).second);
        const std::uint32_t passes = conv2d_planes::cluster_passes(
            rows, planes_u32(C()), planes_u32(planes_pass_rows()), planes_u32(planes_block_rows()));
        const conv2d_planes::EvenCut cut = conv2d_planes::neo_cut(rows, planes_u32(C()));
        for (i64 t = 0; t < C(); ++t) {
            neos[{cut.part(planes_u32(t)).count, passes}] += g_n;
        }
    }
    // A pass hands its tiles over when its products are done; the wave holds a NEO's first pass back.
    const double wave = planes_wave();
    std::vector<std::pair<double, i64>> handed;  // (when, tiles)
    for (const auto& [shape, count] : neos) {
        const auto [rows, passes] = shape;
        const std::vector<i64> pass_rows = planes_passes(rows, passes);
        const std::vector<double> ends = planes_chain(rows, passes);
        // The NEO's first block of products follows the wave and ends no earlier than it; the later ones follow on.
        double held = 0.0;
        for (std::size_t b = 0; b < ends.size(); ++b) {
            const i64 pass = pass_rows[b / static_cast<std::size_t>(this->passes())];
            if (pass && held == 0.0) {
                held = std::max(0.0, wave - ends[b]);
            }
            handed.emplace_back(ends[b] + held, count * pass * n_sub());
        }
    }
    // The store takes the tiles one after another: it ends no earlier than any hand-over plus everything handed over
    // from then on.
    std::sort(handed.begin(), handed.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    double limit = wave;
    i64 tiles = 0;
    for (const auto& [when, count] : handed) {
        tiles += count;
        limit = std::max(limit, when + static_cast<double>(tiles) * kWDramPart);
    }
    return limit;
}

std::vector<i64> Plan::planes_rows(i64 most, i64 share_tiles) const {
    const i64 k_t = geo.k_t();
    i64 count = ceil_div(k_t * n_b() + share_tiles / 2, share_tiles);
    count = std::max<i64>(1, std::min({count, most, k_t}));
    if (count == 1) {
        return {k_t};
    }
    const i64 ramp_len = static_cast<i64>(kPlanesHeadRamp.size());
    if (n_b() == 1 && count > ramp_len) {  // one channel tile a unit: the first shares ramp up
        std::vector<i64> weights(kPlanesHeadRamp.begin(), kPlanesHeadRamp.end());
        weights.resize(static_cast<std::size_t>(count), 6);
        i64 total = 0;
        for (const i64 w : weights) {
            total += w;
        }
        std::vector<i64> ramp;
        i64 sum = 0, begin = 0;
        bool whole = true;
        for (i64 j = 0; j < count; ++j) {
            sum += weights[j];
            // Rounds halves to even, as nearbyint does in the default rounding mode
            const i64 end =
                static_cast<i64>(std::nearbyint(static_cast<double>(k_t * sum) / static_cast<double>(total)));
            ramp.push_back(end - begin);
            whole = whole && end - begin >= 1;
            begin = end;
        }
        if (whole) {
            return ramp;
        }
    }
    i64 per = std::min(k_t - (count - 1), ceil_div(2 * k_t, 2 * count - 1));  // K tile-rows a whole piece
    while (k_t - (count - 1) * per < 1) {
        per -= 1;
    }
    std::vector<i64> rows = {k_t - (count - 1) * per};
    for (i64 i = 0; i < count - 1; ++i) {
        rows.push_back(per);
    }
    return rows;
}

bool Plan::planes_head() const {
    const i64 shares = static_cast<i64>(planes_rows(std::min(g_m, kHeadMaxShares), kPlanesHeadShareTiles).size());
    return shares < g_m || shares > wmc_dram_readers();
}

// --- PADGRID ---

i64 Plan::hp() const { return geo.h + geo.pt + geo.pb; }

i64 Plan::img_out() const { return geo.h_out * wp; }

i64 Plan::img_in() const { return hp() * wp; }

i64 Plan::m_pad_t() const { return geo.n * img_out() / kTile; }

i64 Plan::group_tile_rows() const { return group_rows_pad ? group_rows_pad : rounds_per_group * C() * m_b; }

std::pair<i64, i64> Plan::group_span(i64 m) const {
    const i64 first = m * group_tile_rows();
    return {first, std::max<i64>(0, std::min(group_tile_rows(), m_pad_t() - first))};
}

i64 Plan::reach() const { return (geo.kh - 1) * wp + geo.kw - 1; }

i64 Plan::padded_base(i64 p) const {
    const i64 n = p * kTile / img_out();
    return p * kTile + n * (img_in() - img_out());
}

std::pair<i64, i64> Plan::band_head_of(i64 m) const {
    const auto [first, rows] = group_span(m);
    if (rows == 0) {
        return {0, 0};
    }
    const Geometry& g = geo;
    const auto [lo, count] = band_of(m);
    // The tile-rows of the NEOs' first units: a round of the slots, or the C() passes that open STAIR's path, which
    // walks its first strip (two channel tiles wide where the group has two) top-down. They read the band up to the
    // last tap of their last tile-row: `need` entries of its ring, whose last one ends at padded stick `end`.
    // (BLOCKS: the first round's row groups.)
    const i64 opening = blocks  ? C() / (n_b() / kBlockStripTiles) * block_deal()->rows
                        : stair ? ceil_div(C() * stair_len(), std::min<i64>(2, n_b()))
                                : C() * m_b;
    const i64 reads_to = padded_base(first + std::min(rows, opening) - 1) + kTile + reach();
    const i64 need = ceil_div((reads_to - lo) * g.stick_bytes(), g.tile_bytes);
    const i64 end = lo + ceil_div(need * g.tile_bytes, g.stick_bytes());
    // The band's image rows (real_runs_of's walk) whose run starts before `end`, and the first one after them: the
    // padding up to its run is zero, so the entries wholly before it are in place when those rows have landed.
    i64 head_runs = 0;
    std::optional<i64> next;
    for (i64 row = lo / wp; row < ceil_div(lo + count, wp) && !next; ++row) {
        const i64 n = row / hp();
        const i64 prow = row % hp();
        if (n >= g.n || !(g.pt <= prow && prow < g.pt + g.h)) {
            continue;
        }
        const i64 run = row * wp + g.pl;
        if (std::max(run, lo) >= std::min(run + g.w, lo + count)) {
            continue;
        }
        if (run < end) {
            ++head_runs;
        } else {
            next = run;
        }
    }
    if (head_runs == 0 || !next) {
        return {0, 0};
    }
    const i64 entries = (*next - lo) * g.stick_bytes() / g.tile_bytes;
    TT_FATAL(
        need <= entries && entries < band_entries(),
        "conv2d codegen: M group {}'s band head of {} entries, its first units read {} of the band's {}",
        m,
        entries,
        need,
        band_entries());
    return {head_runs, entries};
}

i64 Plan::compact_landing() const {
    const Geometry& g = geo;
    const i64 shard_rows = out_shard_rows();
    std::map<i64, i64> landed;
    i64 issued = 0;
    for (i64 m = 0; m < g_m; ++m) {
        const auto [first, rows] = group_span(m);
        i64 mine = 0;
        for (i64 p = first; p < first + rows; ++p) {
            const i64 n = p * kTile / img_out();
            const i64 q0 = p * kTile - n * img_out();
            i64 r = 0;
            while (r < kTile) {
                const i64 row = (q0 + r) / wp;
                const i64 j = (q0 + r) % wp;
                if (j >= g.w_out) {
                    r += wp - j;
                    continue;
                }
                i64 length = std::min(g.w_out - j, kTile - r);
                i64 o = n * g.h_out * g.w_out + row * g.w_out + j;
                while (length) {
                    const i64 piece = std::min({length, kFace - r % kFace, kFace - o % kFace});
                    landed[o / shard_rows] += 2 * n_b() * g_n;
                    mine += 2 * n_b();
                    r += piece;
                    o += piece;
                    length -= piece;
                }
            }
        }
        issued = std::max(issued, mine);
    }
    i64 most = 0;
    for (const auto& [shard, writes] : landed) {
        most = std::max(most, writes);
    }
    return std::max(most, issued);
}

i64 Plan::row_pieces() const {
    const Geometry& g = geo;
    i64 most = 1;
    for (i64 p = 0; p < m_pad_t(); ++p) {
        const i64 n = p * kTile / img_out();
        const i64 q0 = p * kTile - n * img_out();
        i64 r = 0;
        i64 count = 0;
        while (r < kTile) {
            const i64 row = (q0 + r) / wp;
            const i64 j = (q0 + r) % wp;
            if (j >= g.w_out) {
                r += wp - j;
                continue;
            }
            i64 length = std::min(g.w_out - j, kTile - r);
            i64 o = n * g.h_out * g.w_out + row * g.w_out + j;
            while (length) {
                const i64 piece = std::min({length, kFace - r % kFace, kFace - o % kFace});
                ++count;
                r += piece;
                o += piece;
                length -= piece;
            }
        }
        most = std::max(most, count);
    }
    return most;
}

i64 Plan::stair_len_cap() const { return dest_tiles(geo.fp32_dest_acc_en); }

i64 Plan::stair_path_len() const {
    const i64 rows = group_tile_rows();
    const i64 tiles = rows * n_b();
    i64 best = 1;
    double least = 0.0;
    for (i64 length = stair_len_cap(); length >= 1; --length) {
        const i64 passes = ceil_div(ceil_div(tiles, length), C());
        const double cost =
            stair_products_weight(rows, n_b(), geo.k_t(), length, C()) + static_cast<double>(passes) * kWFusedPass;
        if (length == stair_len_cap() || cost < least) {
            best = length;
            least = cost;
        }
    }
    return best;
}

std::optional<Plan::BlockDeal> Plan::block_deal() const {
    if (!stair || !geo.has_bias || geo.fp32_dest_acc_en || n_b() % kBlockStripTiles) {
        return std::nullopt;
    }
    const i64 strips = n_b() / kBlockStripTiles;
    if (C() % strips) {
        return std::nullopt;
    }
    const i64 group_rows = group_tile_rows();
    const i64 round_groups = C() / strips;                // the row groups of a round
    const i64 most = stair_len_cap() / kBlockStripTiles;  // a block's tile-rows: DEST's tiles of a pass
    std::optional<BlockDeal> best;
    for (i64 rows = most; rows >= 1; --rows) {
        for (i64 late_rows = rows; late_rows >= 1; --late_rows) {
            // One deal for each sequence of heights: a late height of its own from a round the first ones leave
            // tile-rows for, or the same height throughout (late_round 0).
            for (i64 late_round = late_rows == rows ? 0 : 1; late_round <= kPadgridStairMaxPasses; ++late_round) {
                const i64 first_rows = late_round * round_groups * rows;
                if (late_rows != rows && first_rows >= group_rows) {
                    break;
                }
                const i64 rounds =
                    late_round + ceil_div(std::max<i64>(0, group_rows - first_rows), round_groups * late_rows);
                if (rounds < 1 || rounds > kPadgridStairMaxPasses) {
                    continue;
                }
                // The busiest NEO is the first: its row group is the first of every round.
                double rate = 0.0;
                for (i64 round = 0; round < rounds; ++round) {
                    const conv2d_padgrid::Block block = conv2d_padgrid::block_of(
                        stair_u32(round),
                        stair_u32(C()),
                        0,
                        stair_u32(strips),
                        stair_u32(rows),
                        stair_u32(late_rows),
                        stair_u32(late_round),
                        stair_u32(group_rows));
                    rate += block_rate(block.rows);
                }
                const double cost = static_cast<double>(geo.k_t()) * kWMmSnake * rate / kSnakeRate +
                                    static_cast<double>(rounds) * kWFusedPass;
                // The least cost; of equal ones the first found: the taller blocks first, then the more even ones.
                if (!best || cost < best->cost) {
                    best = BlockDeal{rows, late_rows, late_round, rounds, rate, cost};
                }
                if (late_rows == rows) {
                    break;
                }
            }
        }
    }
    return best;
}

bool Plan::blocks_cheaper() const {
    const auto deal = block_deal();
    if (!deal) {
        return false;
    }
    const i64 length = stair_path_len();
    const i64 passes = ceil_div(ceil_div(group_tile_rows() * n_b(), length), C());
    const double path = stair_products_weight(group_tile_rows(), n_b(), geo.k_t(), length, C()) +
                        static_cast<double>(passes) * kWFusedPass;
    return deal->cost < path;
}

i64 Plan::stair_len() const { return blocks ? kBlockStripTiles * block_deal()->rows : stair_path_len(); }

i64 Plan::stair_passes() const {
    if (blocks) {
        return block_deal()->rounds;
    }
    return ceil_div(ceil_div(group_tile_rows() * n_b(), stair_len()), C());
}

namespace {
// The tiles of the first NEO's block of round `round` of a BLOCKS deal on a group of `group_rows` tile-rows.
i64 block_tiles(const Plan::BlockDeal& deal, i64 round, i64 compute, i64 n_b, i64 group_rows) {
    const conv2d_padgrid::Block block = conv2d_padgrid::block_of(
        stair_u32(round),
        stair_u32(compute),
        0,
        stair_u32(n_b / kBlockStripTiles),
        stair_u32(deal.rows),
        stair_u32(deal.late_rows),
        stair_u32(deal.late_round),
        stair_u32(group_rows));
    return static_cast<i64>(block.rows) * kBlockStripTiles;
}
}  // namespace

i64 Plan::stair_last() const {
    if (blocks) {
        const BlockDeal deal = *block_deal();
        return block_tiles(deal, deal.rounds - 1, C(), n_b(), group_tile_rows());
    }
    const i64 tiles = group_tile_rows() * n_b();
    return std::min(stair_len(), tiles - (stair_passes() - 1) * C() * stair_len());
}

i64 Plan::stair_tiles() const {
    if (blocks) {
        const BlockDeal deal = *block_deal();
        i64 tiles = 0;
        for (i64 round = 0; round < deal.rounds; ++round) {
            tiles += block_tiles(deal, round, C(), n_b(), group_tile_rows());
        }
        return tiles;
    }
    return (stair_passes() - 1) * stair_len() + stair_last();
}

i64 Plan::stair_group_passes(i64 m) const {
    const i64 rows = group_span(m).second;
    if (blocks) {
        // The rounds in which the group's first NEO still has a tile-row.
        const BlockDeal deal = *block_deal();
        i64 rounds = 0;
        while (rounds < deal.rounds && block_tiles(deal, rounds, C(), n_b(), rows) != 0) {
            ++rounds;
        }
        return rounds;
    }
    return ceil_div(ceil_div(rows * n_b(), stair_len()), C());
}

double Plan::stair_engine_weight() const {
    if (blocks) {
        return static_cast<double>(geo.k_t()) * kWMmSnake * block_deal()->rate / kSnakeRate;
    }
    return stair_products_weight(group_tile_rows(), n_b(), geo.k_t(), stair_len(), C());
}

double Plan::slot_engine_weight() const {
    return static_cast<double>(rounds_per_group * m_b * geo.k_t() * n_b()) * snake_weight(n_sub());
}

double Plan::compact_exposed() const {
    if (!stair) {
        return 1.0;
    }
    return static_cast<double>(stair_last()) / static_cast<double>(stair_tiles());
}

std::vector<std::pair<i64, i64>> Plan::real_runs_of(i64 m) const {
    const auto [lo, count] = band_of(m);
    const Geometry& g = geo;
    std::vector<std::pair<i64, i64>> runs;
    for (i64 row = lo / wp; row < ceil_div(lo + count, wp); ++row) {
        const i64 n = row / hp();
        const i64 prow = row % hp();
        if (n >= g.n || !(g.pt <= prow && prow < g.pt + g.h)) {
            continue;
        }
        const i64 first = row * wp + g.pl;
        const i64 g0 = std::max(first, lo);
        const i64 g1 = std::min(first + g.w, lo + count);
        if (g0 < g1) {
            runs.emplace_back(n * g.h * g.w + (prow - g.pt) * g.w + (g0 - first), g1 - g0);
        }
    }
    return runs;
}

std::map<std::pair<i64, i64>, i64> Plan::band_sources(i64 m) const {
    const Geometry& g = geo;
    std::map<std::pair<i64, i64>, i64> out;
    if (g.in_shard_cores.empty()) {
        return out;
    }
    const i64 shards = static_cast<i64>(g.in_shard_cores.size());
    for (const auto& [start, count] : real_runs_of(m)) {
        const i64 end = start + count;
        for (i64 s = start; s < end;) {
            const i64 k = s / g.in_shard_rows;
            const i64 stop = std::min((k + 1) * g.in_shard_rows, end);
            out[g.in_shard_cores[std::min(k, shards - 1)]] += (stop - s) * g.stick_bytes();
            s = stop;
        }
    }
    return out;
}

i64 Plan::out_shards() const { return ceil_div(geo.m_t() * kTile, out_shard_rows()); }

i64 Plan::out_cores() const {
    if (kind != PlanKind::Pad || !geo.in_untilize || geo.in_shard_cores.empty() || grid_x <= 0) {
        return 0;
    }
    for (std::size_t i = 0; i < geo.in_shard_cores.size(); ++i) {
        const i64 at = static_cast<i64>(i);
        if (geo.in_shard_cores[i] != std::make_pair(at % grid_x, at / grid_x)) {
            return 0;
        }
    }
    return static_cast<i64>(geo.in_shard_cores.size());
}

std::vector<i64> Plan::head_rows() const {
    if (kind == PlanKind::Planes) {
        return planes_rows(std::min(g_m, kHeadMaxShares), kPlanesHeadShareTiles);
    }
    if (kind == PlanKind::NeoChannels) {
        const i64 total = passes() * geo.k_t();
        const i64 bias = static_cast<i64>(geo.has_bias);
        const i64 most = std::max<i64>(1, std::min({kNeoChannelsHeadReaders, kHeadMaxShares, total, g_m - bias}));
        const i64 members = std::min(kHeadMaxShares, g_m - bias);  // one share a member at most
        std::vector<i64> ramp = neo_channels_head_ramp(total, wslot_group_tiles(), geo.has_bias ? n_b() : 0, most);
        // With N groups a pass group's end becomes a share's end by a cut while a member is free for the share more:
        // the ramp's shares stay what has landed when their turn comes, where the snap below would move a share's end
        // to the pass group's and make that share larger than that.
        if (g_n > 1) {
            ramp = neo_channels_head_cut(ramp, geo.k_t(), members);
        }
        std::vector<i64> rows = neo_channels_head_snap(ramp, geo.k_t());
        // A cluster's tile-rows as one pass (dest_whole): the pass runs a K tile's products when the share that holds
        // it has landed whole, and keeps up with the wave, so what is left after the wave's end is the last share's
        // products. The ramp's late shares are the largest: each share over kNeoChannelsHeadOnePassTiles is halved,
        // from the last one back, while a member is free to inject the share more.
        if (dest_whole()) {
            for (std::size_t j = rows.size(); j-- > 0;) {
                while (static_cast<i64>(rows.size()) < members && rows[j] >= 2 &&
                       rows[j] * wslot_group_tiles() > kNeoChannelsHeadOnePassTiles) {
                    const i64 whole = rows[j];
                    rows[j] = whole - whole / 2;
                    rows.insert(rows.begin() + static_cast<std::ptrdiff_t>(j) + 1, whole / 2);
                }
            }
        }
        const i64 shares = static_cast<i64>(rows.size());
        if (kNeoChannelsHeadFirstHalves && passes() >= shares && shares > 1 && rows[0] >= 2 && shares < members) {
            const i64 first = rows[0];
            rows[0] = first - first / 2;
            rows.insert(rows.begin() + 1, first / 2);
        }
        return rows;
    }
    const i64 k_t = geo.k_t();
    const i64 per = std::max<i64>(1, kHeadShareTiles / n_b());
    const i64 first = std::max<i64>(1, per / 2);
    if (k_t <= first || g_m < 2) {
        return {k_t};
    }
    const i64 rest = k_t - first;
    const i64 count = std::max<i64>(1, std::min({rest / per, g_m - 1, kHeadMaxShares - 1}));
    // A share between the first and the last: a whole share, or what has landed at its injector when the stream reaches
    // it if that is less (never less than the first share); the rows it leaves go to the shares after it as they have
    // landed there, and what is then left to the last share.
    std::vector<i64> rows = {first};
    i64 before = first;
    i64 owed = 0;
    for (i64 i = 0; i < count - 1; ++i) {
        const double landed = (kHeadGo + kHeadStream * static_cast<double>(before * n_b()) - kHeadLanding) / kHeadIssue;
        const i64 r = std::clamp(static_cast<i64>(landed) / n_b(), first, per + owed);
        owed += per - r;
        rows.push_back(r);
        before += r;
    }
    rows.push_back(k_t - before);
    return rows;
}

i64 Plan::head_readers() const { return std::max<i64>(1, kHeadReadersPart / g_n); }

bool Plan::head_wave(i64 rects) const {
    if (kind == PlanKind::NeoChannels) {
        return wmc() && rects == 1 && geo.k_t() * n_b() < kNeoChannelsHeadMaxSliceTiles;
    }
    const i64 shares = head_shares();
    return wmc() && rects == 1 && shares <= kHeadMaxShares && (shares < g_m || shares > head_readers());
}

// ---------------------------------------------------------------------------------------------------------------
// The base plan's helpers
// ---------------------------------------------------------------------------------------------------------------

bool wmc_progressive(const Plan& plan) {
    return plan.wmc() && plan.m_b == 1 && plan.n_sub() == plan.n_b() && plan.k_hi() == 0;
}

bool wmc_sub_major(const Plan& plan) { return plan.wmc() && !plan.mb2() && plan.n_sub() < plan.n_b(); }

bool fused_tilize(const Plan& plan) { return wmc_progressive(plan) && plan.geo.row_entries() > 1; }

bool lean_gather(const Geometry& geo, i64 page_pitch, bool from_band) {
    if (geo.dense()) {
        return true;
    }
    if (from_band) {
        return geo.stick_bytes() < kLeanBandStickBytes;
    }
    const bool per_stick = !(page_pitch == geo.stick_bytes() && geo.sw == 1);
    return per_stick && geo.stick_bytes() < kLeanShardStickBytes;
}

std::vector<Rect> wmc_group_rects(i64 first, i64 count, i64 grid_x) {
    const i64 last = first + count - 1;
    const i64 r0 = first / grid_x;
    const i64 r1 = last / grid_x;
    if (r0 == r1) {
        return {Rect{first % grid_x, r0, last % grid_x, r0}};
    }
    std::vector<Rect> rects;
    i64 top = r0;
    i64 bottom = r1;
    if (first % grid_x) {
        rects.push_back(Rect{first % grid_x, r0, grid_x - 1, r0});
        top += 1;
    }
    std::optional<Rect> tail;
    if (last % grid_x != grid_x - 1) {
        tail = Rect{0, r1, last % grid_x, r1};
        bottom -= 1;
    }
    if (top <= bottom) {
        rects.push_back(Rect{0, top, grid_x - 1, bottom});
    }
    if (tail) {
        rects.push_back(*tail);
    }
    return rects;
}

std::vector<std::size_t> wmc_tail_rects(const std::vector<Rect>& rects) {
    if (rects.size() < 2) {
        return {};
    }
    auto size = [](const Rect& r) { return (r[2] - r[0] + 1) * (r[3] - r[1] + 1); };
    std::size_t largest = 0;
    for (std::size_t i = 1; i < rects.size(); ++i) {
        if (size(rects[i]) > size(rects[largest])) {
            largest = i;
        }
    }
    auto overlap = [](const Rect& a, const Rect& b) { return a[1] <= b[3] && b[1] <= a[3]; };
    std::vector<std::size_t> out;
    for (std::size_t i = 0; i < rects.size(); ++i) {
        if (i == largest || size(rects[i]) > kWmcSelfMax) {
            continue;
        }
        bool shares_row = false;
        for (std::size_t j = 0; j < rects.size(); ++j) {
            if (j != i && overlap(rects[i], rects[j])) {
                shares_row = true;
            }
        }
        if (!shares_row) {
            out.push_back(i);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------------------
// The rules
// ---------------------------------------------------------------------------------------------------------------

namespace {

// The ordering key of the base rule: (limit, clusters, -N_b).
using BaseKey = std::tuple<double, i64, i64>;

struct BaseResult {
    std::optional<Plan> plan;
    std::string refusal;
};

Plan base_plan(
    const Geometry& geo,
    i64 g_m,
    i64 g_n,
    i64 rounds_per_group,
    i64 m_b,
    bool out_dram,
    bool weight_mcast,
    i64 grid_x) {
    Plan plan;
    plan.kind = PlanKind::Base;
    plan.geo = geo;
    plan.g_m = g_m;
    plan.g_n = g_n;
    plan.rounds_per_group = rounds_per_group;
    plan.m_b = m_b;
    plan.out_dram = out_dram;
    plan.weight_mcast = weight_mcast;
    plan.grid_x = grid_x;
    return plan;
}

struct Slot {
    bool taps;
    i64 mb;
    BaseKey key;
    Plan plan;
};

// Whether a base plan that deals tile-rows (group_rows_dealt set) can unpack its window in place
// (Plan::window_in_place).
bool window_fits_in_place(const Plan& plan) {
    const Geometry& g = plan.geo;
    // The op puts the input into the plan's clusters, one shard a cluster, and the NEOs pack the output in place.
    if (g.host_upload != HostUpload::L1Shards || !g.in_shards_by_plan || plan.g_n != 1 || plan.out_dram) {
        return false;
    }
    // The input sticks are the output positions, in order: tile-row r of the output is sticks [32 r, 32 r + 32).
    if (g.taps() != 1 || g.sh != 1 || g.sw != 1 || g.pt || g.pb || g.pl || g.pr || g.m() % kTile) {
        return false;
    }
    // A stick is a row of whole tiles, the sticks of a shard lie back to back, and the unit reads row-major entries.
    if (g.tiled || g.c_in % kTile || g.in_pitch != g.stick_bytes() || !plan.mb2()) {
        return false;
    }
    // A NEO's run of the output is one block of its ring.
    if (plan.neo_cells() > kRingBlockTiles) {
        return false;
    }
    // A group that is not a whole number of tile-rows for each NEO deals cells (Plan::cells_dealt): the NEOs' runs are
    // the same whole number of cells, each with a cut into passes whose walks keep both unpackers in step
    // (conv2d_cell_runs.hpp). A run of one pass is not dealt so: its NEO takes every K tile as the wave's share of it
    // lands, and is no sooner done for fewer cells. Nor is a cluster of a single strip of channel tiles: the engines'
    // term is not the limit of its plans (choose_unit_plans).
    if (plan.cells_dealt()) {
        if (plan.group_rows_dealt * plan.n_b() % plan.C() || plan.neo_cells() <= dest_tiles(g.fp32_dest_acc_en) ||
            plan.n_b() <= static_cast<i64>(conv2d_cells::kStripColumns) || !cell_cuts(plan).found) {
            return false;
        }
    }
    // Every cluster's shard holds exactly its own tile-rows, and one ring spans it.
    return g.in_shard_rows == std::min(plan.out_shard_rows(), g.m()) && g.in_shard_bytes <= kRingCap;
}

// Whether a base plan can take its window as one gathered block and deal its cells by channel tiles
// (Plan::window_gathered, with group_rows_dealt set).
bool window_fits_block(const Plan& plan) {
    const Geometry& g = plan.geo;
    // The input is on the device in shards, read straight from them, and the NEOs pack the output in place.
    if (g.host_upload != HostUpload::None || g.source != Source::Shard || g.banded() || plan.g_n != 1 ||
        plan.out_dram) {
        return false;
    }
    // The fused unit of one row-major entry a tile-row: a 1x1 window on whole channel tiles.
    if (g.taps() != 1 || g.row_entries() != 1 || g.taps_regime || g.dense() || g.c_in % kTile || !plan.mb2()) {
        return false;
    }
    // A NEO's cells: whole strips of channel tiles, more than one pass, each strip with a cut into passes, the kernel's
    // table holding them all, and one block of the output's ring.
    if (plan.neo_cells() <= dest_tiles(g.fp32_dest_acc_en) || plan.neo_cells() > kRingBlockTiles ||
        !cell_cuts(plan).found || cell_cuts(plan).passes > static_cast<i64>(conv2d_cells::kMaxRunPasses)) {
        return false;
    }
    // One ring holds the group's tile-rows.
    return plan.window_rows_entries() * g.entry_tiles() * g.tile_bytes <= kRingCap;
}

// choose_plan's enumeration of one form of the call: the best plan of each unit into `best_of`, in the order the
// slots are first filled. A refusal of the form's ring predicate comes back as its reason.
std::optional<std::string> choose_unit_plans(
    const Geometry& geo,
    i64 num_clusters,
    i64 budget,
    bool out_dram,
    bool weight_mcast,
    i64 grid_x,
    std::vector<Slot>& best_of) {
    const i64 m_b = kUnitTileRows;
    if (auto why = ws2d_predicate(geo, kCompute, m_b)) {
        return why;
    }
    std::vector<i64> unit_rows{m_b};
    if (m_b == 1 && (weight_mcast || mb2_resident(geo)) && mb2_geometry(geo)) {
        unit_rows.push_back(2);
    }
    if (geo.taps_regime) {
        if (std::find(unit_rows.begin(), unit_rows.end(), 2) == unit_rows.end()) {
            return std::nullopt;
        }
        unit_rows = {2};
    }
    auto find_slot = [&](bool taps, i64 mb) -> Slot* {
        for (auto& slot : best_of) {
            if (slot.taps == taps && slot.mb == mb && slot.plan.geo.spans_regime == geo.spans_regime) {
                return &slot;
            }
        }
        return nullptr;
    };
    for (const i64 mb : unit_rows) {
        const i64 r_m = ceil_div(geo.m_t(), kCompute * mb);
        for (i64 g_n = 1; g_n <= geo.n_t(); ++g_n) {
            if (geo.n_t() % g_n || g_n > num_clusters) {
                continue;
            }
            if (mb == 2 && geo.row_entries() == 1 && find_slot(geo.taps_regime, mb) != nullptr) {
                break;
            }
            const i64 n_b = geo.n_t() / g_n;
            if (mb == 2 && 2 * n_b > dest_tiles(geo.fp32_dest_acc_en) && geo.row_entries() > 1) {
                continue;
            }
            const i64 kw_lo = k_weight_split(geo, kCompute, mb, n_b, mb == 2);
            const i64 k_ring = std::max(kw_lo, geo.k_t() - kw_lo);
            if (k_ring * n_b * geo.tile_bytes > kRingCap) {
                continue;
            }
            // A plan that passes the unit's checks (offer returns whether it does) takes the unit's slot where its key
            // is smaller than the slot's.
            auto offer = [&](const Plan& plan) {
                if (mb == 2 && !plan.mb2()) {
                    return false;
                }
                if (plan.band_rows_entries() * geo.tile_bytes > kRingCap) {
                    return false;
                }
                if (plan.footprint_bytes() > budget) {
                    return false;
                }
                // TAPS with spans deals a cluster's tile-rows to its NEOs in runs, each one block of the output's
                // shard: the output packed in place.
                if (geo.spans_regime && !plan.out_in_place()) {
                    return false;
                }
                // And its band is a ring of the compute side, which the NEOs unpack the spans from.
                if (geo.spans_regime && plan.band_bytes() > kRingCap) {
                    return false;
                }
                const BaseKey key{plan.limit(), plan.clusters(), -n_b};
                Slot* slot = find_slot(geo.taps_regime, mb);
                if (slot == nullptr) {
                    best_of.push_back(Slot{geo.taps_regime, mb, key, plan});
                } else if (key < slot->key) {
                    slot->key = key;
                    slot->plan = plan;
                }
                return true;
            };
            // The plans that deal tile-rows (their window in place), before the plans of whole rounds: of two plans
            // with the same key the first stays, and a group of tile-rows is never larger than the rounds that hold
            // them. A group is as many tile-rows for each of the cluster's NEOs, a NEO's run one block of the group's
            // output shard; then the groups of the fewest tile-rows that are as many cells for each NEO
            // (Plan::cells_dealt), which leave the busiest NEO fewer tiles where the first are more than a cluster's
            // share of the call. A plan that deals cells is offered only against the best of those that deal
            // tile-rows, where its groups are smaller, its limit is lower and that limit is its engines' term (which
            // counts the run's passes, kWCellPass: a few cells fewer over a short window do not pay for them): more
            // clusters at work for a term the engines do not set, or fewer clusters with more cells a NEO, is not what
            // cells are dealt for.
            if (mb == 2 && g_n == 1) {
                std::set<i64> seen_rows;
                std::optional<Plan> best_rows;                             // the best plan that deals tile-rows
                const i64 cell_rows = kCompute / std::gcd(kCompute, n_b);  // the tile-rows of whole cells a NEO
                for (const i64 unit : {kCompute, cell_rows}) {
                    for (i64 g = 1; g <= num_clusters; ++g) {
                        const i64 rows = ceil_div(ceil_div(geo.m_t(), g), unit) * unit;
                        if (!seen_rows.insert(rows).second) {
                            continue;
                        }
                        Plan plan = base_plan(
                            host_shards_for(geo, rows * kTile, g_n),
                            ceil_div(geo.m_t(), rows),
                            g_n,
                            ceil_div(rows, kCompute * mb),
                            mb,
                            out_dram,
                            weight_mcast,
                            grid_x);
                        plan.group_rows_dealt = rows;
                        if (!window_fits_in_place(plan)) {
                            continue;
                        }
                        if (plan.cells_dealt()) {
                            const LimitTerms terms = plan.limit_terms();
                            if (best_rows && rows < best_rows->group_rows_dealt && terms.engine >= terms.max() &&
                                plan.limit() < best_rows->limit()) {
                                offer(plan);
                            }
                        } else if (offer(plan)) {
                            const auto key_of = [&](const Plan& of) {
                                return BaseKey{of.limit(), of.clusters(), -n_b};
                            };
                            if (!best_rows || key_of(plan) < key_of(*best_rows)) {
                                best_rows = plan;
                            }
                        }
                    }
                }
            }
            std::set<i64> seen;
            std::optional<Plan> best_rounds;  // the best plan of whole rounds
            for (i64 g = 1; g <= num_clusters / g_n; ++g) {
                const i64 rpg = ceil_div(r_m, g);
                if (!seen.insert(rpg).second) {
                    continue;
                }
                const i64 g_m = ceil_div(r_m, rpg);
                const Plan plan = base_plan(
                    host_shards_for(geo, rpg * kCompute * mb * kTile, g_n),
                    g_m,
                    g_n,
                    rpg,
                    mb,
                    out_dram,
                    weight_mcast,
                    grid_x);
                if (offer(plan) && (!best_rounds || plan.limit() < best_rounds->limit())) {
                    best_rounds = plan;
                }
            }
            // The plans that deal cells of a gathered window (Plan::window_gathered): groups of any count of tile-rows,
            // the NEOs taking them by channel tiles and the gather reading every tile-row of a group once. Offered as
            // the cells of a window in place are: only where the plan's limit is lower than that of the best plan of
            // whole rounds and is its engines' term.
            if (mb == 2 && g_n == 1 && best_rounds) {
                std::set<i64> seen_rows;
                for (i64 g = 1; g <= num_clusters; ++g) {
                    const i64 rows = ceil_div(geo.m_t(), g);
                    if (!seen_rows.insert(rows).second) {
                        continue;
                    }
                    Plan plan = base_plan(
                        geo,
                        ceil_div(geo.m_t(), rows),
                        g_n,
                        ceil_div(rows, kCompute * mb),
                        mb,
                        out_dram,
                        weight_mcast,
                        grid_x);
                    plan.group_rows_dealt = rows;
                    plan.window_gathered = true;
                    if (!window_fits_block(plan)) {
                        continue;
                    }
                    const LimitTerms terms = plan.limit_terms();
                    if (terms.engine >= terms.max() && plan.limit() < best_rounds->limit()) {
                        offer(plan);
                    }
                }
            }
        }
    }
    return std::nullopt;
}

// The base rule, unpinned: `taps` nullopt lets the rule pick the window's form,
// true / false takes only TAPS / only the form `geo` has (a returned weight's rows); `spans` likewise TAPS with spans
// or without.
BaseResult choose_plan(
    const Geometry& geo,
    i64 num_clusters,
    i64 budget,
    bool out_dram,
    bool weight_mcast,
    i64 grid_x,
    std::optional<bool> taps,
    std::optional<bool> spans) {
    std::vector<Geometry> forms;
    if (geo.taps_regime) {
        forms.push_back(geo);
    } else {
        if (!(taps.has_value() && *taps)) {
            forms.push_back(geo);
        }
        if (!(taps.has_value() && !*taps) && taps_geometry(geo)) {
            Geometry with_taps = geo;
            with_taps.taps_regime = true;
            if (!(spans.has_value() && *spans)) {
                forms.push_back(with_taps);
            }
            if (!(spans.has_value() && !*spans) && spans_geometry(geo)) {
                with_taps.spans_regime = true;
                forms.push_back(with_taps);
            }
        }
    }
    if (forms.empty()) {
        return {std::nullopt, "TAPS: the input channels are not a multiple of 16 that is no multiple of 32"};
    }
    std::vector<Slot> best_of;
    std::string refusal;
    for (const auto& form : forms) {
        if (auto why = choose_unit_plans(form, num_clusters, budget, out_dram, weight_mcast, grid_x, best_of)) {
            if (forms.size() == 1) {
                return {std::nullopt, *why};
            }
            refusal = *why;
        }
    }
    const Slot* best = nullptr;
    std::tuple<double, i64, i64> best_key;
    for (const auto& slot : best_of) {
        const std::tuple<double, i64, i64> key{slot.plan.unit_limit(), slot.plan.clusters(), -slot.plan.n_b()};
        if (best == nullptr || key < best_key) {
            best = &slot;
            best_key = key;
        }
    }
    if (best == nullptr) {
        return {std::nullopt, "no WS2D plan fits" + (refusal.empty() ? std::string() : ": " + refusal)};
    }
    return {best->plan, ""};
}

// --- NEO_CHANNELS ---

bool neo_channels_reason(const Geometry& geo) {
    if (geo.taps() != 1 || geo.sh != 1 || geo.sw != 1 || geo.pt || geo.pb || geo.pl || geo.pr) {
        return true;
    }
    if (geo.c_in % kTile) {
        return true;
    }
    if (geo.tiled || geo.source != Source::Shard) {
        return true;
    }
    if (geo.in_pitch != geo.stick_bytes()) {
        return true;
    }
    if (geo.n_t() % kCompute) {
        return true;
    }
    return geo.k_t() * geo.n_t() * geo.tile_bytes > kRingCap;
}

// Whether a plan that deals single tile-rows is one the kernel runs and the rule lists: an odd count of them a
// cluster, or any count that is one pass on a single-buffered DEST (Plan::dest_whole); any other even count is whole
// row-pairs, the row-pair plan. Its passes are kNeoChannelsWidePassTiles channel tiles wide and hold more than a
// row-pair (three tile-rows a cluster at least, and a DEST that holds more than two of them that wide).
bool neo_channels_single_rows(const Plan& plan) {
    if (plan.n_neo() % kNeoChannelsWidePassTiles) {
        return false;
    }
    if (plan.rounds_per_group % 2 == 0 && !plan.dest_whole()) {
        return false;
    }
    return plan.pass_rows() > kNeoChannelsUnitTileRows;
}

std::optional<Plan> choose_neo_channels_plan(const Geometry& geo, i64 num_clusters, i64 budget, i64 grid_x) {
    std::optional<std::pair<std::tuple<double, double, i64>, Plan>> best;
    const i64 grid_y = num_clusters / grid_x;
    for (i64 g_n = 1; g_n <= kNeoChannelsMaxChannelGroups; ++g_n) {
        if (geo.n_t() % (g_n * kCompute)) {
            continue;
        }
        for (const i64 m_b : {kNeoChannelsUnitTileRows, kNeoChannelsSingleTileRows}) {
            const i64 units = ceil_div(geo.m_t(), m_b);
            std::set<i64> seen;
            for (i64 g = 1; g <= num_clusters / g_n; ++g) {
                const i64 rpg = ceil_div(units, g);
                if (!seen.insert(rpg).second) {
                    continue;
                }
                const i64 g_m = ceil_div(units, rpg);
                // Several N groups lie on grid rows of their own (compact_placement).
                if (g_n > 1 && g_n * ceil_div(g_m, grid_x) > grid_y) {
                    continue;
                }
                Plan plan =
                    base_plan(host_shards_for(geo, rpg * m_b * kTile, 1), g_m, g_n, rpg, m_b, false, true, grid_x);
                plan.kind = PlanKind::NeoChannels;
                if (m_b == kNeoChannelsSingleTileRows && !neo_channels_single_rows(plan)) {
                    continue;
                }
                if (!plan.wmc()) {
                    continue;
                }
                // Several N groups only where they cut the busiest cluster's intake.
                if (g_n > 1) {
                    Plan one = plan;
                    one.g_n = 1;
                    if (plan.intake() * kNeoChannelsGroupIntakeDen > one.intake() * kNeoChannelsGroupIntakeNum) {
                        continue;
                    }
                }
                if (plan.band_bytes() > kRingCap) {
                    continue;
                }
                if (plan.out_entries() * geo.tile_bytes > kRingCap) {
                    continue;
                }
                if (plan.footprint_bytes() > budget) {
                    continue;
                }
                const auto [limit, chain] = plan.rank();
                const std::tuple<double, double, i64> key{limit, chain, plan.clusters()};
                if (!best || key < best->first) {
                    best = std::make_pair(key, plan);
                }
            }
        }
    }
    if (!best) {
        return std::nullopt;
    }
    return best->second;
}

double op_land_neo_channels(const Plan& plan) {
    const Geometry& g = plan.geo;
    const i64 lanes = plan.out_shard_rows() / kTile;
    const double gather =
        g.taps_regime ? static_cast<double>(lanes) * g.window_tiles() : static_cast<double>(lanes * g.k_t());
    double out = 0.0;
    if (!plan.out_dram) {
        const auto out_tiles = plan.out_shard_rows() / kTile * g.n_t() * (plan.g_n - 1);
        out = static_cast<double>(out_tiles) / static_cast<double>(plan.g_n);
    }
    return (gather + static_cast<double>(g.k_t() * plan.n_b()) + static_cast<double>(g.has_bias ? plan.n_b() : 0) +
            out) *
           kWCopy;
}

// The base design's plan as NEO_CHANNELS and PLANES rank it against theirs: its limit, and the move of its output where
// its shards are not the native op's (Plan::move), as in their own rank.
std::pair<double, double> op_rank(const Plan& plan) {
    const LimitTerms terms = plan.limit_terms();
    if (plan.mb2()) {
        const auto fused_passes = plan.pass_units() * plan.passes();
        const double chain = terms.engine + static_cast<double>(fused_passes) * kWFusedPass;
        return {std::max({plan.unit_limit(), chain, op_land_neo_channels(plan)}) + plan.move(), chain};
    }
    return {op_land_neo_channels(plan) + terms.engine + plan.move(), terms.engine};
}

std::optional<Plan> neo_channels_choice(
    const Geometry& geo, const std::optional<Plan>& theirs, i64 num_clusters, i64 budget, i64 grid_x) {
    if (neo_channels_reason(geo)) {
        return std::nullopt;
    }
    auto plan = choose_neo_channels_plan(geo, num_clusters, budget, grid_x);
    if (!plan) {
        return std::nullopt;
    }
    if (!theirs) {
        return plan;
    }
    if (plan->rank() < op_rank(*theirs)) {
        return plan;
    }
    return std::nullopt;
}

// --- KSPLIT ---

bool ksplit_reason(const Geometry& geo) {
    if (geo.taps() != 1 || geo.sh != 1 || geo.sw != 1 || geo.pt || geo.pb || geo.pl || geo.pr) {
        return true;
    }
    if (geo.c_in % kTile) {
        return true;
    }
    if (geo.tiled || geo.host_upload != HostUpload::L1Shards) {
        return true;
    }
    if (geo.elem_bytes != 2 || geo.tile_bytes != 2048) {
        return true;
    }
    if (geo.fp32_dest_acc_en) {
        return true;
    }
    return geo.m() % kTile != 0;
}

std::optional<Plan> choose_ksplit_plan(const Geometry& geo, i64 grid_x, i64 grid_y, i64 budget, i64 l1_alignment) {
    const i64 m_b = kKsplitUnitTileRows;
    const i64 units = ceil_div(geo.m_t(), m_b);
    const i64 dest = dest_tiles(geo.fp32_dest_acc_en);
    std::optional<std::pair<std::tuple<double, double, i64>, Plan>> best;
    for (i64 gk = 2; gk <= kKsplitMaxGroups; ++gk) {
        // k_groups_of
        if (!(geo.c_in_t() % gk == 0 && geo.n_t() % gk == 0 && 2 * (geo.n_t() / gk) <= dest)) {
            continue;
        }
        if (gk > grid_y) {
            continue;
        }
        std::set<i64> seen;
        for (i64 u = 1; u <= units; ++u) {
            const i64 q = u * kCompute;
            const i64 g_m = ceil_div(units, q);
            if (seen.contains(g_m) || g_m > grid_x) {
                continue;
            }
            seen.insert(g_m);
            // slice_geometry: C_in / g_k channels a stick at the shard's aligned pitch, q row-pairs of sticks a shard
            Geometry sgeo = geo;
            sgeo.c_in = geo.c_in / gk;
            const i64 pitch = ceil_div(sgeo.c_in * geo.elem_bytes, l1_alignment) * l1_alignment;
            const i64 rows = q * m_b * kTile;
            sgeo.in_pitch = pitch;
            sgeo.in_shard_rows = rows;
            sgeo.in_shard_bytes = rows * pitch;
            sgeo.in_shards_by_plan = true;
            Plan plan = base_plan(sgeo, g_m, gk, q, m_b, false, true, grid_x);
            plan.kind = PlanKind::Ksplit;
            plan.g_k = gk;
            plan.full = geo;
            if (!plan.wmc()) {
                continue;
            }
            if (plan.weight_entries() * sgeo.tile_bytes > kRingCap) {
                continue;
            }
            if (std::max({plan.send_entries(), plan.band_entries(), plan.out_entries()}) * sgeo.tile_bytes > kRingCap) {
                continue;
            }
            if (plan.footprint_bytes() > budget) {
                continue;
            }
            const auto [limit, chain] = plan.rank();
            const std::tuple<double, double, i64> key{limit, chain, plan.clusters()};
            if (!best || key < best->first) {
                best = std::make_pair(key, plan);
            }
        }
    }
    if (!best) {
        return std::nullopt;
    }
    return best->second;
}

std::optional<Plan> ksplit_choice(const Geometry& geo, const PlanInputs& inputs) {
    if (ksplit_reason(geo) || !inputs.weight_bf16 || !inputs.host || inputs.request != OutputRequest::Block) {
        return std::nullopt;
    }
    return choose_ksplit_plan(geo, inputs.grid_x, inputs.grid_y, inputs.host_l1_budget, inputs.l1_alignment);
}

// --- PLANES ---

bool planes_reason(const Geometry& geo) {
    if (geo.dh != 1 || geo.dw != 1) {
        return true;
    }
    if (geo.c_in % kTile) {
        return true;
    }
    if (geo.tiled || geo.host_upload != HostUpload::L1Shards) {
        return true;
    }
    if (geo.elem_bytes != 2 || geo.in_pitch != geo.stick_bytes()) {
        return true;
    }
    if (geo.n != 1) {
        for (i64 r = 0; r < std::min(geo.kh, geo.sh); ++r) {
            if ((geo.kh - 1 - r) / geo.sh) {
                return true;
            }
        }
    }
    return false;
}

// Every PLANES plan the call can take on the grid within the budget.
std::vector<Plan> planes_plans(const Geometry& geo, i64 grid_x, i64 grid_y, i64 budget) {
    const i64 m_b = kPlanesUnitTileRows;
    std::vector<Plan> plans;
    for (i64 g_n = 1; g_n <= std::min(geo.n_t(), grid_y); ++g_n) {
        if (geo.n_t() % g_n) {
            continue;
        }
        // Every count of clusters an N group can have as one rectangle on grid rows of its own (compact_cores,
        // linear_cores): up to a grid row's clusters in one row, or whole columns over more rows (the whole grid
        // rows where the plan has one N group). A group of one cluster has no multicast and is refused below (wmc).
        for (i64 g_m = 1; g_m <= grid_x * (grid_y / g_n); ++g_m) {
            const i64 rows = ceil_div(g_m, grid_x);
            if (g_n > 1 ? g_m % rows != 0 : (g_m > grid_x && g_m % grid_x != 0)) {
                continue;
            }
            // rounds_per_group: the most tile-rows a cluster takes (group_rounds deals them)
            Plan plan = base_plan(geo, g_m, g_n, ceil_div(geo.m_t(), g_m), m_b, true, true, grid_x);
            plan.kind = PlanKind::Planes;
            // plane_geometry: the plan's plane shard as its input shard
            const i64 shard = plan.shard_sticks();
            plan.geo.in_shard_rows = shard;
            plan.geo.in_shard_bytes = shard * geo.in_pitch;
            plan.geo.in_shards_by_plan = true;
            if (!plan.wmc()) {
                continue;
            }
            if (plan.kw_hi()) {
                continue;
            }
            if (plan.out_entries() * geo.tile_bytes > kRingCap) {
                continue;
            }
            if (plan.footprint_bytes() > budget) {
                continue;
            }
            plans.push_back(std::move(plan));
        }
    }
    return plans;
}

// The PLANES plan of a call, of `plans`: the one whose store ends first; of equals the one whose wave lands first (the
// first passes follow the wave), then the one whose busiest NEO has less work, then the one of fewer clusters.
std::optional<Plan> choose_planes_plan(const std::vector<Plan>& plans) {
    std::optional<std::pair<std::tuple<double, double, double, i64>, Plan>> best;
    for (const Plan& plan : plans) {
        const std::tuple<double, double, double, i64> key{
            plan.planes_store_limit(), plan.planes_wave(), plan.chain(), plan.clusters()};
        if (!best || key < best->first) {
            best = std::make_pair(key, plan);
        }
    }
    if (!best) {
        return std::nullopt;
    }
    return best->second;
}

std::optional<Plan> planes_choice(const Geometry& geo, const std::optional<Plan>& theirs, const PlanInputs& inputs) {
    if (planes_reason(geo) || !inputs.weight_bf16 || !inputs.out_dram) {
        return std::nullopt;
    }
    const std::vector<Plan> plans = planes_plans(geo, inputs.grid_x, inputs.grid_y, inputs.host_l1_budget);
    auto plan = choose_planes_plan(plans);
    if (!plan) {
        return std::nullopt;
    }
    // A matrix product stored to DRAM is PLANES' where it has a plan: its N groups take the weight in at once and
    // every cluster stores its own tiles.
    if (!theirs || inputs.is_matmul) {
        return plan;
    }
    // Another window: the design is PLANES where a PLANES plan ranks before the other designs' plan, on the rank
    // they share (it counts a plan's own last store only). The call's plan is then the one choose_planes_plan orders
    // first, by the whole output's store, which that rank does not see.
    for (const Plan& candidate : plans) {
        if (candidate.rank() < op_rank(*theirs)) {
            return plan;
        }
    }
    return std::nullopt;
}

// --- PADGRID ---

bool padgrid_reason(const Geometry& geo) {
    if (geo.sh != 1 || geo.sw != 1 || geo.dh != 1 || geo.dw != 1) {
        return true;
    }
    if (geo.taps() < 2) {
        return true;
    }
    if (geo.c_in % kTile) {
        return true;
    }
    if (geo.tiled || geo.source != Source::Shard || geo.host_upload != HostUpload::None) {
        return true;
    }
    if (geo.in_pitch != geo.stick_bytes()) {
        return true;
    }
    return geo.h_out != geo.h + geo.pt + geo.pb - geo.kh + 1;
}

i64 padded_pitch(const Geometry& geo) {
    const i64 need = geo.pl + geo.w + geo.pr;
    const i64 step = kTile / std::gcd(geo.h_out, kTile);
    return ceil_div(need, step) * step;
}

// PADGRID's plans of a call: `slots`, the best plan in the slots' form, on which the rule decides between PADGRID and
// the base design, and `best`, the plan the call runs: the better of `slots` and the best plan in the STAIR form.
struct PadgridPlans {
    Plan slots;
    Plan best;
};

// The cuts of the padded grid into M groups, for each split of the channel tiles: whole rounds, whole images where an
// image is not whole rounds (regime IMG), and, for STAIR alone, any number of tile-rows a group (a STAIR pass takes
// tiles, not rounds, so its groups need not be whole rounds). Each cut is ranked in the slots' form by (limit,
// clusters, -N_b) and, where the kernels' tables hold the plan (a NEO's passes, a tile-row's pieces), in the STAIR
// form by the same key.
std::optional<PadgridPlans> choose_padgrid_plans(const Geometry& geo, i64 num_clusters, i64 budget, i64 grid_x) {
    const i64 wp = padded_pitch(geo);
    Plan probe = base_plan(geo, 1, 1, 1, 2, false, true, grid_x);
    probe.kind = PlanKind::Pad;
    probe.wp = wp;
    probe.grid_cores = num_clusters;
    const i64 r_m = probe.num_rounds();
    const i64 m_pad_t = probe.m_pad_t();
    const i64 round_rows = kCompute * 2;
    // STAIR's writer holds a pass's tile-rows of pieces: the call's most pieces a tile-row must fit its table.
    const bool stair_fits = probe.row_pieces() <= kPadgridStairRowPieces;
    struct Cut {
        i64 g_m, rounds_per_group, group_rows;
        bool stair_only;
    };
    using Key = std::tuple<double, i64, i64>;
    std::optional<std::pair<Key, Plan>> best_slots;
    std::optional<std::pair<Key, Plan>> best_stair;
    for (i64 g_n = 1; g_n <= geo.n_t(); ++g_n) {
        if (geo.n_t() % g_n || g_n > num_clusters) {
            continue;
        }
        const i64 n_b = geo.n_t() / g_n;
        if (geo.k_t() * n_b * geo.tile_bytes > kRingCap) {
            continue;
        }
        std::vector<Cut> cuts;
        auto add_cut = [&](const Cut& cut) {
            const bool seen = std::any_of(cuts.begin(), cuts.end(), [&](const Cut& c) {
                return c.g_m == cut.g_m && c.rounds_per_group == cut.rounds_per_group && c.group_rows == cut.group_rows;
            });
            if (!seen) {
                cuts.push_back(cut);
            }
        };
        for (i64 g = 1; g <= num_clusters / g_n; ++g) {
            const i64 rpg = ceil_div(r_m, g);
            add_cut({ceil_div(r_m, rpg), rpg, 0, false});
        }
        const i64 img_t = probe.img_out() / kTile;
        for (i64 i = 1; i <= geo.n; ++i) {
            const i64 rows = i * img_t;
            const i64 g_m = ceil_div(geo.n, i);
            if (rows % round_rows && g_m * g_n <= num_clusters) {
                add_cut({g_m, ceil_div(rows, round_rows), rows, false});
            }
        }
        for (i64 g = 1; g <= num_clusters / g_n; ++g) {
            const i64 rows = ceil_div(m_pad_t, g);
            if (rows % round_rows) {
                add_cut({ceil_div(m_pad_t, rows), ceil_div(rows, round_rows), rows, true});
            }
        }
        for (const Cut& cut : cuts) {
            Plan plan = base_plan(geo, cut.g_m, g_n, cut.rounds_per_group, 2, false, true, grid_x);
            plan.kind = PlanKind::Pad;
            plan.wp = wp;
            plan.grid_cores = num_clusters;
            plan.group_rows_pad = cut.group_rows;
            if (!plan.wmc()) {
                continue;
            }
            if (plan.band_bytes() > kRingCap) {
                continue;
            }
            if (!cut.stair_only && plan.footprint_bytes() <= budget) {
                const Key key{plan.limit(), plan.clusters(), -n_b};
                if (!best_slots || key < best_slots->first) {
                    best_slots = std::make_pair(key, plan);
                }
            }
            plan.stair = true;
            if (stair_fits && plan.stair_passes() <= kPadgridStairMaxPasses && plan.footprint_bytes() <= budget) {
                const Key key{plan.limit(), plan.clusters(), -n_b};
                if (!best_stair || key < best_stair->first) {
                    best_stair = std::make_pair(key, plan);
                }
            }
        }
    }
    if (!best_slots) {
        return std::nullopt;
    }
    const bool stair = best_stair && best_stair->first < best_slots->first;
    Plan best = stair ? best_stair->second : best_slots->second;
    // A STAIR plan takes its passes as blocks where that costs its busiest NEO less and the plan still fits: the cut
    // and the choice between STAIR and the slots are made on STAIR's path, as before BLOCKS.
    if (best.stair && best.blocks_cheaper()) {
        Plan with_blocks = best;
        with_blocks.blocks = true;
        if (with_blocks.footprint_bytes() <= budget) {
            best = with_blocks;
        }
    }
    return PadgridPlans{best_slots->second, best};
}

double op_land_pad(const Plan& plan) {
    const Geometry& g = plan.geo;
    const i64 lanes = plan.out_shard_rows() / kTile;
    const double gather =
        g.taps_regime ? static_cast<double>(lanes) * g.window_tiles() : static_cast<double>(lanes * g.k_t());
    const double band =
        g.unband() ? 0.0 : static_cast<double>(plan.band_sticks() * g.in_pitch) / static_cast<double>(g.tile_bytes);
    const i64 out = plan.out_dram ? 0 : plan.out_shard_rows() / kTile * g.n_t();
    return (band + gather + static_cast<double>(g.k_t() * plan.n_b()) +
            static_cast<double>(g.has_bias ? plan.n_b() : 0) + static_cast<double>(out)) *
           kWCopy;
}

std::optional<Plan> padgrid_choice(
    const Geometry& geo, const std::optional<Plan>& theirs, i64 num_clusters, i64 budget, i64 grid_x) {
    if (padgrid_reason(geo)) {
        return std::nullopt;
    }
    const auto plans = choose_padgrid_plans(geo, num_clusters, budget, grid_x);
    if (!plans) {
        return std::nullopt;
    }
    if (!theirs) {
        return plans->best;
    }
    // The rule decides between the designs on the slots' form; STAIR is taken only where it makes PADGRID faster.
    if (plans->slots.limit() + kPadgridFixedTiles < std::max(theirs->unit_limit(), op_land_pad(*theirs))) {
        return plans->best;
    }
    return std::nullopt;
}

// PADGRID's row pass: a tiled input in L1 height shards of whole tile-rows, which the call gives up, is the same
// sticks row-major once every cluster has untilized its own shard in place (Geometry::in_untilize). The plan is
// PADGRID's of that row-major input, taken against `theirs` as PADGRID is, and only where
// - a tile-row of the input fits one section of the pass (kRowPassSectionTiles tiles),
// - every cluster of the grid runs the plan's compute kernel, so that every shard has its NEOs, and
// - a band's sticks come from kRowPassMaxSources shards at most (the reader's landing slots).
// Anything else falls through to the call's other plans. Whether the plan's program fits below what L1 holds is the
// call's to check, as for every plan (the route's run).
std::optional<Plan> row_pass_choice(
    const Geometry& geo, const std::optional<Plan>& theirs, i64 num_clusters, const PlanInputs& inputs) {
    if (!geo.tiled || geo.source != Source::Shard || geo.host_upload != HostUpload::None || !inputs.input_freed) {
        return std::nullopt;
    }
    if (geo.in_shard_rows % kTile || geo.c_in % kTile || geo.c_in_t() > kRowPassSectionTiles ||
        geo.in_w_stride != geo.w || geo.elem_bytes != 2 || geo.tile_bytes != kTile * kTile * geo.elem_bytes) {
        return std::nullopt;
    }
    Geometry rows = geo;
    rows.tiled = false;
    rows.in_untilize = true;
    rows.in_pitch = rows.stick_bytes();
    auto plan = padgrid_choice(rows, theirs, num_clusters, inputs.l1_budget, inputs.grid_x);
    if (!plan || plan->clusters() != num_clusters) {
        return std::nullopt;
    }
    for (i64 m = 0; m < plan->g_m; ++m) {
        if (static_cast<i64>(plan->band_sources(m).size()) > kRowPassMaxSources) {
            return std::nullopt;
        }
    }
    return plan;
}

// --- LANES ---

// What keeps a call from the LanesPlan: it takes one form only. A matrix product (a 1x1 window at stride 1 without
// padding) with a bias and bfloat16 operands on whole channel tiles, its input on the device in L1, in tile layout
// or row-major (rows of sticks, which the engines tilize as they unpack them; such tile-rows are not spread),
// height-sharded in shards of whole tile-rows on the grid's first cores in row-major order, its output asked
// height-sharded: the output's shards are then the input's shards with data, and a cluster computes where its
// tile-rows lie. The output's channel tiles are whole groups of each bank (two a pass), or one part of both banks'
// tiles; the grid is the one the lanes' map is made for.
bool lanes_reason(const Geometry& geo, const PlanInputs& inputs) {
    if (inputs.host || !inputs.is_matmul || inputs.request != OutputRequest::Height || inputs.out_dram) {
        return true;
    }
    if (geo.taps() != 1 || geo.sh != 1 || geo.sw != 1 || geo.pt || geo.pb || geo.pl || geo.pr) {
        return true;
    }
    if (geo.source != Source::Shard || geo.c_in % kTile) {
        return true;
    }
    // A tile-row of the input is a tile-row of the call: 32 of its positions, in their order. An [N, H, W, C] tensor
    // in tile layout pads every image row to whole tiles, so where the width is not whole tiles its tile-rows hold
    // padded sticks between the positions, and the output's tile-rows are not the input's.
    if (geo.in_w_stride != geo.w) {
        return true;
    }
    // A row-major input is read where it lies too, tilized tile by tile as the engines unpack it: its sticks back to
    // back in a shard, and every tile-row of the call 32 whole sticks (a tiled input pads its last tile-row; rows of
    // sticks have nothing behind the last stick).
    if (!geo.tiled && (geo.in_pitch != geo.stick_bytes() || geo.host_upload != HostUpload::None || geo.m() % kTile)) {
        return true;
    }
    if (!geo.has_bias || geo.fp32_dest_acc_en || !inputs.weight_bf16 || geo.elem_bytes != 2) {
        return true;
    }
    if (geo.n_t() % (kLanes * kLanesPartTiles) && geo.n_t() != kLanesPartTiles && geo.n_t() != kLanesNeoChannelTiles) {
        return true;
    }
    const i64 rows = geo.in_shard_rows / kTile;
    if (geo.in_shard_rows % kTile || rows < 1) {
        return true;
    }
    if (inputs.grid_x != kLanesGridX || inputs.grid_y != kLanesGridY) {
        return true;
    }
    // The holders are the shards with data: the input's first cores. A core of its grid past them has an empty
    // shard (the grid of the tensor before it had more tile-rows a core).
    const i64 holders = ceil_div(geo.m_t(), rows);
    if (holders > static_cast<i64>(geo.in_shard_cores.size()) || holders > kLanesGridX * kLanesGridY) {
        return true;
    }
    for (i64 m = 0; m < holders; ++m) {
        if (geo.in_shard_cores[m] != std::pair<i64, i64>{m % kLanesGridX, m / kLanesGridX}) {
            return true;
        }
    }
    return false;
}

// What each cluster of a LanesPlan computes (LanesWork; the holders first, in shard order), or nothing where the plan
// spreads its tile-rows and its call has no deal for that.
//
// Without the spread every holder computes its shard. The spread is the deal of every group of the lanes' channel
// tiles (Plan::lanes_spread_groups). It is for engines that have both lanes and one pass a group, and each condition
// below is one thing its kernels are built on:
//   - two lanes from one sender: both lanes reach every core, and the cores without a shard are free to compute,
//     but the sender's seat and its feeder's, which take no rows;
//   - a part of one bank's tiles: a lane is a bank, and a pair of a cluster's NEOs takes a lane;
//   - shards of kLanesMostRows tile-rows, so that the accumulators of a NEO with the rows a full holder keeps and
//     with one channel tile of another row are its half of DEST less one;
//   - a tile-row's K tiles in whole turns: a mover reads and counts a foreign row a turn at a time;
//   - a lane's groups, which are all spread, are few enough for a NEO's count of the foreign rows it has packed,
//     which goes on from group to group: a cluster packs kLanesForeignRows rows a group at most.
// A holder of a full shard then keeps all its tile-rows but the last, and its last one goes to the core of its
// column in the grid's last row: a helper, if that core holds no shard and is no seat (kLanesForeignRows rows at
// most); the holder there, if it lies right below, has fewer rows than a full holder keeps and no foreign row yet.
// Else the row is split with a holder beside it in its grid row that has a full shard and neither a half nor a
// foreign row: the home keeps one channel tile a NEO, that holder computes the others.
std::optional<std::vector<LanesWork>> lanes_deal(const Plan& plan) {
    using Core = std::pair<i64, i64>;
    const Geometry& geo = plan.geo;
    const std::vector<Core> holders(geo.in_shard_cores.begin(), geo.in_shard_cores.begin() + plan.g_m);
    const i64 count = plan.g_m;
    const i64 shard_rows = plan.lanes_rows();
    auto rows_of = [&](i64 m) { return std::min(shard_rows, geo.m_t() - m * shard_rows); };
    std::vector<LanesWork> work;
    work.reserve(static_cast<std::size_t>(count + kLanesGridX));
    for (i64 m = 0; m < count; ++m) {
        work.push_back(LanesWork{.core = holders[m], .rows = rows_of(m), .own_rows = rows_of(m)});
    }
    if (!plan.lanes_spread) {
        return work;
    }
    if (plan.lanes_mode != LanesMode::OneSender || plan.lanes_part_banks() != 1 || shard_rows != kLanesMostRows ||
        geo.k_t() % kLanesTurnTiles != 0 || plan.lanes_spread_groups != plan.lanes_stream_groups() ||
        plan.lanes_spread_groups * kLanesForeignRows > kLanesMostPackedRows) {
        return std::nullopt;
    }
    const auto seats = lanes_one_sender_seats(kLanesGridX, kLanesGridY);
    const i64 last_y = kLanesGridY - 1;
    const i64 keep = shard_rows - 1;
    auto holder_of = [&](const Core& core) {
        const auto at = std::find(holders.begin(), holders.end(), core);
        return at == holders.end() ? i64{-1} : static_cast<i64>(at - holders.begin());
    };
    std::vector<LanesWork> helpers;
    std::vector<i64> split;
    for (i64 m = 0; m < count; ++m) {
        if (rows_of(m) != shard_rows) {
            continue;
        }
        work[m].rows = work[m].own_rows = keep;
        const i64 last = m * shard_rows + keep;  // the holder's last tile-row, as a tile-row of the call
        const Core below{holders[m].first, last_y};
        const i64 below_holder = holder_of(below);
        if (below_holder < 0 && below != seats[0] && below != seats[1]) {
            auto at = std::find_if(helpers.begin(), helpers.end(), [&](const LanesWork& h) { return h.core == below; });
            if (at == helpers.end()) {
                helpers.push_back(LanesWork{.core = below});
                at = helpers.end() - 1;
            }
            if (at->rows == kLanesForeignRows) {
                return std::nullopt;
            }
            at->rows += 1;
            at->foreign.push_back(last);
        } else if (
            below_holder >= 0 && holders[m].second + 1 == last_y && rows_of(below_holder) < keep &&
            work[below_holder].foreign.empty()) {
            work[below_holder].rows += 1;
            work[below_holder].foreign.push_back(last);
        } else {
            split.push_back(m);
        }
    }
    for (const i64 m : split) {
        i64 beside = -1;
        for (const i64 dx : {i64{1}, i64{-1}}) {
            const i64 n = holder_of(Core{holders[m].first + dx, holders[m].second});
            if (n >= 0 && rows_of(n) == shard_rows && work[n].half == 0 && work[n].foreign.empty() &&
                std::find(split.begin(), split.end(), n) == split.end()) {
                beside = n;
                break;
            }
        }
        if (beside < 0) {
            return std::nullopt;
        }
        work[m].half = 1;
        work[beside].half = 2;
        work[beside].foreign.push_back(m * shard_rows + keep);
    }
    work.insert(work.end(), helpers.begin(), helpers.end());
    return work;
}

std::optional<Plan> lanes_choice(const Geometry& geo, const PlanInputs& inputs) {
    if (lanes_reason(geo, inputs)) {
        return std::nullopt;
    }
    Plan plan;
    plan.kind = PlanKind::Lanes;
    plan.geo = geo;
    plan.g_m = ceil_div(geo.m_t(), geo.in_shard_rows / kTile);  // the shards with data
    plan.g_n = 1;
    plan.rounds_per_group = geo.in_shard_rows / kTile;
    plan.m_b = 1;
    plan.weight_mcast = true;
    plan.grid_x = inputs.grid_x;
    // Two lanes, one for each engine pair of a cluster, where a shard is one row group: every pass then needs parts
    // of its own, and the two lanes bring them side by side. They need seats for their readers past the shards'
    // cores, in the grid's last row (lanes_map: columns 1 and up). With more row groups a group's parts serve
    // several passes of every engine and one stream brings them in time; one stream also needs no core without a
    // shard, and it alone carries parts of both banks' tiles.
    const bool seats = plan.g_m <= (kLanesGridY - 1) * kLanesGridX + 1;
    const bool one_stream = plan.lanes_rows() > kLanesMostRows || !seats || plan.lanes_part_banks() != 1;
    plan.lanes_mode = one_stream ? LanesMode::OneStream : LanesMode::OneSender;
    // The one sender's reader shares its core's inlet with the feeder's lane and keeps a read more in flight. The
    // one sender's two harts and its feeder's each keep the lone sender's window of packets unacknowledged.
    plan.lanes_read_window =
        plan.lanes_mode == LanesMode::OneSender ? kLanesOneSenderReadWindow : kLanesOneStreamReadWindow;
    plan.lanes_send_window = kLanesLoneSendWindow;
    // The bias of a lane's later groups as rows in the slot ahead of them: with two lanes that every core gets by
    // multicast. One stream keeps a bias slot a group.
    // (Where a lane has a later group at all, and a group two K tiles or more: its reader asks for the next group's
    // rows behind its last two runs.)
    plan.lanes_bias_rows = plan.lanes_stream_groups() >= 2 && geo.k_t() >= 2 && plan.lanes_mode == LanesMode::OneSender;
    // The tile-rows are spread in the one form of shards the spread is made for, where it has a deal: every row of
    // the grid but the last full of shards of kLanesMostRows tile-rows, and one shard of fewer at the last row's
    // start. The clusters without a shard then compute too, and no NEO holds its half of DEST full of accumulators:
    // it takes a K tile in less time. A spread row's output is whole only at its group's end and then travels home,
    // the last group's when the lanes have ended. Every group of a lane is spread.
    const bool spread_form = geo.tiled && plan.lanes_rows() == kLanesMostRows &&
                             plan.g_m == (kLanesGridY - 1) * kLanesGridX + 1 &&
                             geo.m_t() - (plan.g_m - 1) * kLanesMostRows < kLanesMostRows;
    plan.lanes_spread_groups = spread_form ? plan.lanes_stream_groups() : 0;
    plan.lanes_spread = plan.lanes_spread_groups > 0;
    if (plan.lanes_spread && !lanes_deal(plan).has_value()) {
        plan.lanes_spread = false;
        plan.lanes_spread_groups = 0;
    }
    // a slot's index in a byte of its mark (conv2d_lanes.hpp)
    if (plan.lanes_slots() >= 0xFF) {
        return std::nullopt;
    }
    // The plan's tensors in a cluster's L1, the input's shard, the output's and the store (which with the spread has
    // room for a core's foreign tile-rows), fit an L1 that holds nothing else. What L1 holds beside them at the call
    // is the call's to check (the route's run).
    if (plan.footprint_bytes() > inputs.l1_budget) {
        return std::nullopt;
    }
    return plan;
}

// --- COLUMNS ---

// The padded grid of a call's OUTPUT positions (conv2d_columns_grid.hpp; at stride 1 they are the input's): the
// kernels' arithmetic, which is 32 bits.
conv2d_columns::Grid columns_grid(const Geometry& geo) {
    return conv2d_columns::Grid{
        static_cast<std::uint32_t>(geo.n),
        static_cast<std::uint32_t>(geo.h_out),
        static_cast<std::uint32_t>(geo.w_out)};
}

// Whether the pass of the plans at stride 2 takes the input's channel tiles: the engines of a core that holds a shard
// copy them in units of half of DEST (device/kernels_codegen/conv2d_s2_pass.hpp, which the LanesPlan's and the
// ColumnsPlan's compute kernels at stride 2 all run), so a tile-row of the input is one unit or whole units.
bool pass_units_are_whole(const Geometry& geo) {
    return geo.c_in_t() <= kColumnsPassUnitTiles || geo.c_in_t() % kColumnsPassUnitTiles == 0;
}

// Whether the real rows of every tile-row of the output lie in as few parts as the core of the tile-row's shard reads
// them home from (conv2d_columns_grid.hpp: the movers of conv2d_columns_move.cpp have a source for each of
// kMostHomeParts).
bool columns_rows_come_home(const Geometry& geo) {
    return conv2d_columns::most_home_parts(columns_grid(geo), static_cast<std::uint32_t>(kColumnsGridY)) <=
           conv2d_columns::kMostHomeParts;
}

// What keeps a call from the ColumnsPlan: it takes one form only. A 3x3 window at stride 1 with one zero of padding
// on every side, a bias and bfloat16 operands on whole channel tiles; the input on the device in tile layout in L1,
// height-sharded one tile-row a shard on the grid's first cores in row-major order, which then hold the output's
// shards too; a pair of the output's channel tiles a column of the grid the map is made for; a tile-row of the input
// in as many tiles a NEO as one section of DEST holds; a part of the padded tile-rows in one pass a NEO; and the
// real rows of every tile-row of the output in two parts at most.
bool columns_reason(const Geometry& geo, const PlanInputs& inputs) {
    if (inputs.host || inputs.is_matmul || inputs.out_dram || inputs.request == OutputRequest::Block) {
        return true;
    }
    if (geo.kh != conv2d_columns::kWindow || geo.kw != conv2d_columns::kWindow || geo.sh != 1 || geo.sw != 1 ||
        geo.dh != 1 || geo.dw != 1 || geo.pt != 1 || geo.pb != 1 || geo.pl != 1 || geo.pr != 1) {
        return true;
    }
    if (!geo.tiled || geo.source != Source::Shard || geo.c_in % kTile || geo.in_w_stride != geo.w) {
        return true;
    }
    if (!geo.has_bias || geo.fp32_dest_acc_en || !inputs.weight_bf16 || geo.elem_bytes != 2 ||
        geo.tile_bytes != kTile * kTile * geo.elem_bytes) {
        return true;
    }
    if (inputs.grid_x != kColumnsGridX || inputs.grid_y != kColumnsGridY) {
        return true;
    }
    // a column's channel tiles: a pair, one of each bank, for every sweep
    if (geo.n_t() % (kLanes * kColumnsGridX) || geo.n_t() / (kLanes * kColumnsGridX) > kColumnsMostSweeps) {
        return true;
    }
    // a NEO's tiles of a tile-row of the input, in the twin pass
    if (geo.c_in_t() % kCompute || geo.c_in_t() / kCompute > kRowPassSectionTiles) {
        return true;
    }
    if (geo.in_shard_rows != kTile) {
        return true;
    }
    const i64 holders = geo.m_t();
    if (holders != static_cast<i64>(geo.in_shard_cores.size()) || holders > kColumnsGridX * kColumnsGridY) {
        return true;
    }
    for (i64 m = 0; m < holders; ++m) {
        if (geo.in_shard_cores[m] != std::pair<i64, i64>{m % kColumnsGridX, m / kColumnsGridX}) {
            return true;
        }
    }
    // a part's tile-rows: one pass of every NEO
    const i64 part_rows = ceil_div(static_cast<i64>(columns_grid(geo).tile_rows()), kColumnsGridY);
    if (ceil_div(part_rows, kCompute) > kLanesMostRows) {
        return true;
    }
    return !columns_rows_come_home(geo);
}

std::optional<Plan> columns_choice(const Geometry& geo, const PlanInputs& inputs) {
    if (columns_reason(geo, inputs)) {
        return std::nullopt;
    }
    Plan plan;
    plan.kind = PlanKind::Columns;
    plan.geo = geo;
    plan.g_m = kColumnsGridY;  // the parts: a column's clusters
    plan.g_n = kColumnsGridX;  // the columns
    plan.rounds_per_group = plan.columns_part_rows();
    plan.m_b = 1;
    plan.weight_mcast = true;
    plan.grid_x = inputs.grid_x;
    plan.lanes_read_window = kColumnsReadWindow;
    plan.lanes_send_window =
        plan.columns_delivery == ColumnsDelivery::Multicast ? kColumnsSendWindow : kColumnsUnicastSendWindow;
    // a slot's index in a byte of its mark (conv2d_lanes.hpp)
    if (plan.columns_slots() >= 0xFF) {
        return std::nullopt;
    }
    // The plan's tensors in a cluster's L1, the input's shard, the output's and the store, fit an L1 that holds
    // nothing else. What L1 holds beside them at the call is the call's to check (the route's run).
    if (plan.footprint_bytes() > inputs.l1_budget) {
        return std::nullopt;
    }
    return plan;
}

// --- COLUMNS at stride 2 ---

// What keeps a call from the ColumnsPlan at stride 2: it takes one form only. A 1x1 window at stride 2 without
// padding on even image sides, a bias and bfloat16 operands on whole channel tiles; the input on the device in tile
// layout in L1, height-sharded in shards of whole tile-rows on the grid's first cores in row-major order; the output
// returned by the native op a tile-row a shard on those same cores, which the plan fills; as many pairs of the
// output's channel tiles a column of the grid as a NEO counts sweeps; the input's channel tiles in whole units of
// the pass; and a part of the output's tile-rows in one pass a NEO.
bool columns_s2_reason(const Geometry& geo, const PlanInputs& inputs) {
    if (inputs.host || inputs.is_matmul || inputs.out_dram || inputs.request == OutputRequest::Block) {
        return true;
    }
    if (geo.kh != 1 || geo.kw != 1 || geo.sh != 2 || geo.sw != 2 || geo.dh != 1 || geo.dw != 1 || geo.pt || geo.pb ||
        geo.pl || geo.pr || geo.h % 2 || geo.w % 2) {
        return true;
    }
    // (a tiled tensor that keeps the image's [N, H, W, C] shape pads every image row to whole tiles, and its
    // tile-rows are then not the call's sticks back to back, which the pass and the gather take them for)
    if (!geo.tiled || geo.source != Source::Shard || geo.c_in % kTile || geo.in_w_stride != geo.w) {
        return true;
    }
    if (!geo.has_bias || geo.fp32_dest_acc_en || !inputs.weight_bf16 || geo.elem_bytes != 2 ||
        geo.tile_bytes != kTile * kTile * geo.elem_bytes) {
        return true;
    }
    if (inputs.grid_x != kColumnsGridX || inputs.grid_y != kColumnsGridY) {
        return true;
    }
    // a column's channel tiles: pairs, one of each bank, a sweep each
    if (geo.n_t() % (kLanes * kColumnsGridX) || geo.n_t() / (kLanes * kColumnsGridX) > kColumnsStridedMostSweeps) {
        return true;
    }
    if (!pass_units_are_whole(geo)) {
        return true;
    }
    // the input's shards: whole tile-rows on the grid's first cores, row by row, every stick in one of them
    const i64 holders = static_cast<i64>(geo.in_shard_cores.size());
    if (geo.in_shard_rows % kTile || geo.in_shard_rows < kTile || holders < 1 ||
        holders > kColumnsGridX * kColumnsGridY || holders * geo.in_shard_rows < geo.n * geo.h * geo.w) {
        return true;
    }
    for (i64 m = 0; m < holders; ++m) {
        if (geo.in_shard_cores[m] != std::pair<i64, i64>{m % kColumnsGridX, m / kColumnsGridX}) {
            return true;
        }
    }
    // the output's shards: the native op's, a tile-row each on the input's cores
    if (inputs.native_out_rows != 1 || inputs.native_out_cores != geo.in_shard_cores || geo.m_t() != holders) {
        return true;
    }
    // a part's tile-rows: one pass of every NEO
    const i64 part_rows = ceil_div(geo.m_t(), kColumnsGridY);
    return ceil_div(part_rows, kCompute) > kLanesMostRows;
}

std::optional<Plan> columns_s2_choice(const Geometry& geo, const PlanInputs& inputs) {
    if (columns_s2_reason(geo, inputs)) {
        return std::nullopt;
    }
    Plan plan;
    plan.kind = PlanKind::Columns;
    plan.columns_strided = true;
    plan.columns_chain = true;  // the band down a chain along each grid row
    plan.geo = geo;
    plan.g_m = kColumnsGridY;  // the parts: a column's clusters
    plan.g_n = kColumnsGridX;  // the columns
    plan.rounds_per_group = plan.columns_part_rows();
    plan.m_b = 1;
    plan.weight_mcast = true;
    plan.grid_x = inputs.grid_x;
    // The stream's delivery. A relayed packet enters a core through its unicast inlet, as the core's band does, and a
    // core passes a slot on only once it is whole in its own store. Where a core's band is more than a group of its
    // column's stream (a sweep's slots), the stream would stand behind the band at every core of the column's line:
    // the plan then names the multicast delivery. A smaller band is in before the first group has passed, and the
    // plan relays.
    const i64 band_bytes = plan.columns_part_rows() * kTile * geo.stick_bytes();
    const i64 group_bytes = (geo.k_t() + 1) * (kColumnsMarkBytes + plan.columns_tiles() * geo.tile_bytes);
    plan.columns_delivery = band_bytes > group_bytes ? ColumnsDelivery::Multicast : ColumnsDelivery::Relay;
    plan.lanes_read_window = kColumnsReadWindow;
    plan.lanes_send_window =
        plan.columns_delivery == ColumnsDelivery::Multicast ? kColumnsSendWindow : kColumnsUnicastSendWindow;
    // a slot's index in a byte of its mark (conv2d_lanes.hpp)
    if (plan.columns_slots() >= 0xFF) {
        return std::nullopt;
    }
    // The plan's tensors in a cluster's L1, the input's shard, the output's and the store, fit an L1 that holds
    // nothing else. What L1 holds beside them at the call is the call's to check (the route's run).
    if (plan.footprint_bytes() > inputs.l1_budget) {
        return std::nullopt;
    }
    return plan;
}

// --- COLUMNS, the 3x3 window at stride 2 ---

// What keeps a call from the ColumnsPlan with its 3x3 window at stride 2: it takes one form only. A 3x3 window at
// stride 2 with one zero of padding on every side on even image sides, a bias and bfloat16 operands on whole channel
// tiles; the input on the device in tile layout in L1, height-sharded in shards of whole tile-rows on the grid's
// first cores in row-major order, its tile-rows the call's sticks back to back; the output returned by the native
// op a tile-row a shard on those same cores, which the plan fills; a pair of the output's channel tiles a column of
// the grid the map is made for; the input's channel tiles in whole units of the pass; a part of the padded
// tile-rows in one pass a NEO; and the real rows of every tile-row of the output in two parts at most.
bool columns_window_s2_reason(const Geometry& geo, const PlanInputs& inputs) {
    if (inputs.host || inputs.is_matmul || inputs.out_dram || inputs.request == OutputRequest::Block) {
        return true;
    }
    if (geo.kh != conv2d_columns::kWindow || geo.kw != conv2d_columns::kWindow || geo.sh != 2 || geo.sw != 2 ||
        geo.dh != 1 || geo.dw != 1 || geo.pt != 1 || geo.pb != 1 || geo.pl != 1 || geo.pr != 1 || geo.h % 2 ||
        geo.w % 2) {
        return true;
    }
    // (a tiled tensor that keeps the image's [N, H, W, C] shape pads every image row to whole tiles, and its
    // tile-rows are then not the call's sticks back to back, which the pass and the bands' runs take them for)
    if (!geo.tiled || geo.source != Source::Shard || geo.c_in % kTile || geo.in_w_stride != geo.w) {
        return true;
    }
    if (!geo.has_bias || geo.fp32_dest_acc_en || !inputs.weight_bf16 || geo.elem_bytes != 2 ||
        geo.tile_bytes != kTile * kTile * geo.elem_bytes) {
        return true;
    }
    if (inputs.grid_x != kColumnsGridX || inputs.grid_y != kColumnsGridY) {
        return true;
    }
    // a column's channel tiles: a pair, one of each bank, for every sweep
    if (geo.n_t() % (kLanes * kColumnsGridX) || geo.n_t() / (kLanes * kColumnsGridX) > kColumnsMostSweeps) {
        return true;
    }
    if (!pass_units_are_whole(geo)) {
        return true;
    }
    // the input's shards: whole tile-rows on the grid's first cores, row by row, every stick in one of them
    const i64 holders = static_cast<i64>(geo.in_shard_cores.size());
    if (geo.in_shard_rows % kTile || geo.in_shard_rows < kTile || holders < 1 ||
        holders > kColumnsGridX * kColumnsGridY || holders * geo.in_shard_rows < geo.n * geo.h * geo.w) {
        return true;
    }
    for (i64 m = 0; m < holders; ++m) {
        if (geo.in_shard_cores[m] != std::pair<i64, i64>{m % kColumnsGridX, m / kColumnsGridX}) {
            return true;
        }
    }
    // the output's shards: the native op's, a tile-row each on the input's cores
    if (inputs.native_out_rows != 1 || inputs.native_out_cores != geo.in_shard_cores || geo.m_t() != holders) {
        return true;
    }
    // a part's padded tile-rows: one pass of every NEO
    const i64 part_rows = ceil_div(static_cast<i64>(columns_grid(geo).tile_rows()), kColumnsGridY);
    if (ceil_div(part_rows, kCompute) > kLanesMostRows) {
        return true;
    }
    return !columns_rows_come_home(geo);
}

std::optional<Plan> columns_window_s2_choice(const Geometry& geo, const PlanInputs& inputs) {
    if (columns_window_s2_reason(geo, inputs)) {
        return std::nullopt;
    }
    Plan plan;
    plan.kind = PlanKind::Columns;
    plan.columns_strided = true;
    // A core's bands are every stick of its part's images: they come down a chain, and the engines take them band
    // by band as they come.
    plan.columns_chain = true;
    plan.geo = geo;
    plan.g_m = kColumnsGridY;  // the parts: a column's clusters
    plan.g_n = kColumnsGridX;  // the columns
    plan.rounds_per_group = plan.columns_part_rows();
    plan.m_b = 1;
    plan.weight_mcast = true;
    plan.grid_x = inputs.grid_x;
    // The stream's delivery: a core's bands are more than its column's stream, and a relayed packet would enter a
    // core through the inlet that takes them (as columns_s2_choice weighs it).
    plan.columns_delivery = ColumnsDelivery::Multicast;
    plan.lanes_read_window = kColumnsReadWindow;
    plan.lanes_send_window =
        plan.columns_delivery == ColumnsDelivery::Multicast ? kColumnsSendWindow : kColumnsUnicastSendWindow;
    // a slot's index in a byte of its mark (conv2d_lanes.hpp)
    if (plan.columns_slots() >= 0xFF) {
        return std::nullopt;
    }
    // The plan's tensors in a cluster's L1, the input's shard, the output's and the store, fit an L1 that holds
    // nothing else. What L1 holds beside them at the call is the call's to check (the route's run).
    if (plan.footprint_bytes() > inputs.l1_budget) {
        return std::nullopt;
    }
    return plan;
}

// --- SPANS in place ---

// The window's spans read where the input lies. A call whose input is row-major in L1 in sticks of 16 values (one
// face row of a tile), back to back, under a window of even width at unit stride without padding: window row a of a
// tile-row's 32 positions is 32 + kW - 1 consecutive sticks of one input row, and tile row q of its K tile j is the
// 32 values from value 32 j of stick q on, so the unpacker tilizes every window tile straight from the input at the
// stick's pitch and the K tiles are the window's dense ones (rows (a * kW + b) * C_in + c: the layout this route
// prepares without padded taps, and the native op's). Taken where the input's shards are where the native op's
// output shards go, shard for shard, and each holds all but a few (kSpansSeamRows ahead, as many behind) of the
// input rows its cluster reads: the cluster computes its shard's tile-rows from its own shard, stages only those few
// rows from its neighbours, and packs the output in place. A tile-row of 16 positions of one output row and 16 of the
// next (an output row of a whole number of tiles and a half) takes its two halves from two input rows; any other cut
// of a tile-row is not taken. Two output channel tiles (a pass is up to kSpansPassRows tile-rows x 2 in half of DEST)
// and a 16-bit accumulator. The weights and the bias go to every core in one multicast of at most kSpansMaxPackets
// packets. Not ranked against the other plans: where it is taken nothing of the input but the seam rows moves.
std::optional<Plan> spans_choice(const Geometry& geo, const PlanInputs& inputs) {
    if (inputs.host || inputs.out_dram || geo.source != Source::Shard || geo.tiled || geo.taps_regime) {
        return std::nullopt;
    }
    if (geo.c_in != kFace || geo.elem_bytes != 2 || geo.in_pitch != geo.stick_bytes()) {
        return std::nullopt;
    }
    if (geo.kw % 2 || geo.sh != 1 || geo.sw != 1 || geo.dh != 1 || geo.dw != 1 || geo.pt || geo.pb || geo.pl ||
        geo.pr) {
        return std::nullopt;
    }
    if (geo.w_out < kTile || (geo.w_out % kTile != 0 && geo.w_out % kTile != kFace) || geo.m() % kTile) {
        return std::nullopt;
    }
    if (geo.n_t() != 2 || geo.fp32_dest_acc_en || !geo.has_bias) {
        return std::nullopt;
    }
    // A prepared weight: its first rows are the dense K tiles (alone, or with TAPS with spans' padded taps behind).
    if (inputs.weight_rows) {
        const i64 own = geo.k_t() * kTile;
        const i64 tap_rows = geo.taps() * geo.c_in_t() * kTile;
        if (*inputs.weight_rows != own && *inputs.weight_rows != own + tap_rows) {
            return std::nullopt;
        }
    }
    // The output's shards are the native op's.
    const i64 clusters = static_cast<i64>(inputs.native_out_cores.size());
    if (clusters == 0 || geo.in_shard_cores.empty() || inputs.native_out_rows != ceil_div(geo.m_t(), clusters)) {
        return std::nullopt;
    }
    // The input rows a pass's tile-rows read lie within so many consecutive ones: those of the output rows its
    // positions touch and the window's reach.
    const i64 pass_rows = ceil_div(kSpansPassRows * kTile, geo.w_out) + 1 + geo.kh;
    const auto form = [&](bool staged) -> std::optional<Plan> {
        Plan plan = base_plan(geo, clusters, 1, inputs.native_out_rows, 1, false, true, inputs.grid_x);
        plan.kind = PlanKind::Spans;
        plan.spans_rows = inputs.native_out_rows;
        plan.spans_cores = inputs.native_out_cores;
        plan.spans_staged = staged;
        for (i64 m = 0; m < clusters; ++m) {
            const SpansCluster cluster = plan.spans_cluster(m);
            if (cluster.rows == 0) {
                continue;
            }
            // In place a pass reads seam rows of one side only (the unpacker has one descriptor for them at a
            // time): the shard holds as many of the cluster's rows as a pass spans.
            if (!staged && cluster.local_count < pass_rows) {
                return std::nullopt;
            }
            plan.spans_head = std::max(plan.spans_head, cluster.head());
            plan.spans_tail = std::max(plan.spans_tail, cluster.tail());
        }
        if (!staged && (plan.spans_head > kSpansSeamRows || plan.spans_tail > kSpansSeamRows)) {
            return std::nullopt;
        }
        for (i64 m = 0; m < clusters; ++m) {
            if (static_cast<i64>(plan.spans_pieces(m).size()) > kSpansSeamPieces) {
                return std::nullopt;
            }
        }
        // The weights' multicast: its packets and the one that carries the mark.
        if (plan.spans_payload_tiles() / kSpansPacketTiles + 1 > kSpansMaxPackets) {
            return std::nullopt;
        }
        // A pass's sticks lie within the reach of the unpacker's face counter (11 bits) from the pass's first: the
        // input rows of the output rows its tile-rows touch, the window's reach and a tile's own sticks. And a
        // stick's position from the descriptor's base fits the kernel's 16-bit tables.
        const i64 reach = (staged ? 0 : geo.in_shard_rows) + (plan.spans_head + plan.spans_tail + geo.kh + 1) * geo.w;
        if (pass_rows * geo.w + kTile + geo.kw > 2047 || reach > 65535) {
            return std::nullopt;
        }
        if (plan.footprint_bytes() > inputs.l1_budget) {
            return std::nullopt;
        }
        return plan;
    };
    // In place where the output's shards are on the input's shards' cores, shard for shard, and each shard holds
    // nearly all its cluster reads; staged otherwise.
    if (inputs.native_out_cores == geo.in_shard_cores) {
        if (auto plan = form(false)) {
            return plan;
        }
    }
    return form(true);
}

}  // namespace

namespace {

// What keeps a call from the LanesPlan at stride 2: a 1x1 window without padding or a 3x3 window with a
// padding of 1, at stride 2 on even image sides, with a bias and bfloat16 operands on whole channel tiles; its input on
// the device in tile layout in L1, height-sharded in shards of whole tile-rows on the grid's first cores in row-major
// order; its output asked height-sharded, and returned by the native op in shards of whole tile-rows on the grid's
// first cores in row-major order: the plan packs into exactly those. The output's channel tiles as the LanesPlan takes
// them; the input's in whole units of the pass; the lanes' grid.
bool lanes_s2_reason(const Geometry& geo, const PlanInputs& inputs) {
    if (inputs.host || inputs.request != OutputRequest::Height || inputs.out_dram) {
        return true;
    }
    const bool point = geo.kh == 1 && geo.kw == 1 && !geo.pt && !geo.pb && !geo.pl && !geo.pr;
    const bool window = geo.kh == 3 && geo.kw == 3 && geo.pt == 1 && geo.pb == 1 && geo.pl == 1 && geo.pr == 1;
    if ((!point && !window) || geo.sh != 2 || geo.sw != 2 || geo.h % 2 || geo.w % 2) {
        return true;
    }
    // (a tiled tensor that keeps the image's [N, H, W, C] shape pads every image row to whole tiles, and its
    // tile-rows are then not the call's sticks back to back, which the pass and the gather take them for)
    if (!geo.tiled || geo.source != Source::Shard || geo.c_in % kTile || geo.in_w_stride != geo.w) {
        return true;
    }
    if (!geo.has_bias || geo.fp32_dest_acc_en || !inputs.weight_bf16 || geo.elem_bytes != 2) {
        return true;
    }
    if (geo.n_t() % (kLanes * kLanesPartTiles) && geo.n_t() != kLanesPartTiles && geo.n_t() != kLanesNeoChannelTiles) {
        return true;
    }
    if (!pass_units_are_whole(geo)) {
        return true;
    }
    if (geo.in_shard_rows % kTile || geo.in_shard_rows < kTile || geo.in_shard_cores.empty()) {
        return true;
    }
    if (inputs.grid_x != kLanesGridX || inputs.grid_y != kLanesGridY) {
        return true;
    }
    const auto row_walk = [](const std::vector<std::pair<i64, i64>>& cores) {
        for (std::size_t m = 0; m < cores.size(); ++m) {
            const i64 at = static_cast<i64>(m);
            if (cores[m] != std::pair<i64, i64>{at % kLanesGridX, at / kLanesGridX}) {
                return false;
            }
        }
        return !cores.empty() && cores.size() <= static_cast<std::size_t>(kLanesGridX * kLanesGridY);
    };
    if (!row_walk(geo.in_shard_cores) || !row_walk(inputs.native_out_cores) || inputs.native_out_rows < 1) {
        return true;
    }
    // every stick lies in a shard, every tile-row of the output in a shard
    if (static_cast<i64>(geo.in_shard_cores.size()) * geo.in_shard_rows < geo.n * geo.h * geo.w ||
        static_cast<i64>(inputs.native_out_cores.size()) * inputs.native_out_rows < geo.m_t()) {
        return true;
    }
    return false;
}

std::optional<Plan> lanes_s2_choice(const Geometry& geo, const PlanInputs& inputs) {
    // (a 3x3 window, which lanes_s2_reason passes for lanes_local_choice, is that rule's alone: this plan, computed
    // on the cores of the output's shards, takes the 1x1 window)
    if (lanes_s2_reason(geo, inputs) || geo.kh != 1) {
        return std::nullopt;
    }
    Plan plan;
    plan.kind = PlanKind::Lanes;
    plan.geo = geo;
    plan.lanes_strided = true;
    plan.lanes_out_rows = inputs.native_out_rows;
    plan.lanes_out_cores = inputs.native_out_cores;
    plan.g_m = ceil_div(geo.m_t(), plan.lanes_out_rows);  // the cores that compute: those with tile-rows
    plan.g_n = 1;
    plan.rounds_per_group = plan.lanes_out_rows;
    plan.m_b = 1;
    plan.weight_mcast = true;
    plan.grid_x = inputs.grid_x;
    // The mode as lanes_choice takes it, on the tile-rows of a core that computes.
    const bool seats = plan.g_m <= (kLanesGridY - 1) * kLanesGridX + 1;
    const bool one_stream = plan.lanes_out_rows > kLanesMostRows || !seats || plan.lanes_part_banks() != 1;
    plan.lanes_mode = one_stream ? LanesMode::OneStream : LanesMode::OneSender;
    plan.lanes_read_window = plan.lanes_mode == LanesMode::OneSender ? kLanesOneSenderReadWindow : kLanesReadWindow;
    plan.lanes_send_window = kLanesLoneSendWindow;
    if (plan.lanes_slots() >= 0xFF) {
        return std::nullopt;
    }
    if (plan.footprint_bytes() > inputs.l1_budget) {
        return std::nullopt;
    }
    return plan;
}

// The LanesPlan at stride 2 computed where the input lies: the calls of lanes_s2_reason with the 3x3 window, where
// the output's rows can be dealt to the cores of the input's shards: a padded row of the output is a tile-row at
// most; a band row's sticks, and an output row, are one read each; every core computes at most kLanesLocalMostRows
// tile-rows; the sticks a core's rows read lie in its own shard and in those of the cores before and after it; and a
// shard of the output takes its rows from three cores at most (the kernels' arguments).
std::optional<Plan> lanes_local_choice(const Geometry& geo, const PlanInputs& inputs) {
    if (lanes_s2_reason(geo, inputs) || geo.kh != 3) {
        return std::nullopt;
    }
    if (geo.w_out + 1 > kTile || geo.w_out * geo.stick_bytes() > kLanesLocalReadBytes ||
        geo.w_out * geo.n_t() * kTile * geo.elem_bytes > kLanesLocalReadBytes) {
        return std::nullopt;
    }
    Plan plan;
    plan.kind = PlanKind::Lanes;
    plan.geo = geo;
    plan.lanes_strided = true;
    plan.lanes_local = true;
    plan.lanes_out_rows = inputs.native_out_rows;
    plan.lanes_out_cores = inputs.native_out_cores;
    plan.g_m = ceil_div(geo.m_t(), plan.lanes_out_rows);  // the cores of the output's shards with tile-rows
    plan.g_n = 1;
    plan.rounds_per_group = plan.lanes_out_rows;
    plan.m_b = 1;
    plan.weight_mcast = true;
    plan.grid_x = inputs.grid_x;
    // The fewest tile-rows a core with which the rows are dealt.
    const i64 sticks = geo.n * geo.h * geo.w;
    const i64 shards = ceil_div(sticks, geo.in_shard_rows);
    const i64 rpt = plan.lanes_local_rows_per_tile();
    std::optional<std::vector<LanesLocalRows>> deal;
    for (plan.lanes_local_cap = ceil_div(ceil_div(geo.n * geo.h_out, shards), rpt); !deal; ++plan.lanes_local_cap) {
        if (plan.lanes_local_cap > kLanesLocalMostRows) {
            return std::nullopt;
        }
        deal = plan.lanes_local_deal();
        if (deal) {
            break;
        }
    }
    // A core's rows of every band lie in its own shard and its neighbours'.
    std::vector<i64> first_row;  // the first output row of each core with rows, in their order
    for (i64 c = 0; c < shards; ++c) {
        const LanesLocalRows& rows = (*deal)[static_cast<std::size_t>(c)];
        if (rows.rows == 0) {
            continue;
        }
        first_row.push_back(rows.row0);
        for (i64 row = -1; row < rows.rows; ++row) {
            for (i64 row_parity = 0; row_parity < 2; ++row_parity) {
                const auto stick = plan.lanes_local_row_stick(c, rows, row, row_parity);
                if (!stick) {
                    continue;
                }
                const i64 first = c * geo.in_shard_rows + *stick, last = first + geo.w - 1;
                if (first < std::max<i64>(c - 1, 0) * geo.in_shard_rows || last >= sticks ||
                    last >= (c + 2) * geo.in_shard_rows) {
                    return std::nullopt;
                }
            }
        }
    }
    // A shard of the output: the cores that computed its rows.
    constexpr i64 kMostSources = 3;
    for (i64 m = 0; m < plan.g_m; ++m) {
        const i64 first = m * plan.lanes_out_rows * kTile;
        const i64 last = std::min(first + plan.lanes_out_rows * kTile, geo.m()) - 1;
        const auto source_of = [&](i64 position) {
            return std::upper_bound(first_row.begin(), first_row.end(), position / geo.w_out) - first_row.begin();
        };
        if (source_of(last) - source_of(first) + 1 > kMostSources) {
            return std::nullopt;
        }
    }
    // The mode as lanes_choice takes it, on the tile-rows of a core that computes.
    const bool seats = plan.g_m <= (kLanesGridY - 1) * kLanesGridX + 1;
    const bool one_stream = plan.lanes_local_cap > kLanesMostRows || !seats || plan.lanes_part_banks() != 1;
    plan.lanes_mode = one_stream ? LanesMode::OneStream : LanesMode::OneSender;
    plan.lanes_read_window = plan.lanes_mode == LanesMode::OneSender ? kLanesOneSenderReadWindow : kLanesReadWindow;
    plan.lanes_send_window = kLanesLoneSendWindow;
    if (plan.lanes_slots() >= 0xFF) {
        return std::nullopt;
    }
    if (plan.footprint_bytes() > inputs.l1_budget) {
        return std::nullopt;
    }
    return plan;
}

}  // namespace

// A ColumnsPlan's padded tile-rows, those of its largest part, and its band's tiles of the store: the largest part's
// sticks (conv2d_columns_grid.hpp), a tile-row of the input a stick wide.
// (With the 1x1 window at stride 2 the tile-rows are the output's own, a band is a stick a position of the largest
// part, and a twin has a stick for every even stick of a shard of the input, in whole tile-rows. With the 3x3
// window at stride 2 the tile-rows are the padded output grid's, a twin has both parities of a shard's sticks, and
// the band region is four bands, a parity class of the input each: the largest part's sticks and a halo ahead of
// them, each band from a chain block's first stick on: device/kernels_codegen/conv2d_columns.hpp.)
i64 Plan::columns_tile_rows() const {
    return columns_strided && geo.kh == 1 ? geo.m_t() : static_cast<i64>(columns_grid(geo).tile_rows());
}

i64 Plan::columns_part_rows() const { return ceil_div(columns_tile_rows(), g_m); }

i64 Plan::columns_twin_tiles() const {
    if (!columns_strided) {
        return geo.c_in_t();
    }
    return (geo.kh == 1 ? 1 : 2) * ceil_div(geo.in_shard_rows / kTile, 2) * geo.c_in_t();
}

i64 Plan::columns_band_tiles() const {
    if (columns_strided && geo.kh == 1) {
        return columns_part_rows() * geo.c_in_t();
    }
    const conv2d_columns::Grid grid = columns_grid(geo);
    i64 sticks = static_cast<i64>(grid.band_sticks(static_cast<std::uint32_t>(columns_part_rows())));
    if (columns_strided) {
        const i64 band = columns_part_rows() * kTile + static_cast<i64>(grid.halo());
        const i64 pitch = ceil_div(band, columns_chain_block_sticks()) * columns_chain_block_sticks();
        sticks = (kColumnsStridedBands - 1) * pitch + band;
    }
    return ceil_div(sticks * geo.stick_bytes(), geo.tile_bytes);
}

// The store of a LanesPlan's core, in tiles: a signal page, then each stream's slots, a slot being a tile of room for
// its mark and a part's tiles (conv2d_lanes.hpp).
i64 Plan::lanes_stream_store_tiles() const { return 1 + lanes_streams() * lanes_slots() * (lanes_part_tiles() + 1); }

// The store of a LanesPlan's core, in tiles: the streams' part, then the input and the output of the foreign
// tile-rows a core has room for (conv2d_lanes.hpp). At stride 2: behind the streams' part the store holds a page of
// words (the engines' READY words, the gather's PROGRESS word), the export rows and the band rows, each a row-major
// run of the input's width (conv2d_lanes_s2.hpp): 32 of its rows are a row of K_t tiles.
i64 Plan::lanes_store_tiles() const {
    if (!lanes_strided) {
        return lanes_stream_store_tiles() + lanes_foreign_rows() * (geo.c_in_t() + geo.n_t());
    }
    if (lanes_local) {
        // Computed where the input lies (conv2d_lanes_s2p.hpp): a page of words, both exports and the zero block
        // (rows of the input's width), the four bands, the staging (a core's tile-rows of the output) and the home
        // buffer (a shard of the output, row-major).
        return lanes_stream_store_tiles() + 1 + geo.c_in_t() * (kLanes * lanes_export_rows() + kTile) / kTile +
               4 * lanes_local_band_tiles() + (lanes_local_cap + lanes_out_rows) * geo.n_t();
    }
    return lanes_stream_store_tiles() + 1 + geo.c_in_t() * (lanes_export_rows() + lanes_band_rows()) / kTile;
}

// The LanesPlan at stride 2: the rows of a computing core's band (conv2d_lanes_s2.hpp), a row a position of its
// tile-rows.
i64 Plan::lanes_band_rows() const { return lanes_out_rows * kTile; }

std::vector<LanesWork> Plan::lanes_work() const {
    auto work = lanes_deal(*this);
    TT_FATAL(
        work.has_value(),
        "conv2d codegen: the LanesPlan spreads the {} tile-rows of {} shards of {} and has no deal for them",
        geo.m_t(),
        g_m,
        lanes_rows());
    return std::move(*work);
}

// The LanesPlan at stride 2: the positions the window keeps of the input's shard `shard` (the sticks [shard,
// shard + 1) x in_shard_rows): position p reads stick n H W + 2 oh W + 2 ow, so the positions below a stick are the
// even rows above its own and, in an even row, the even columns before it.
std::pair<i64, i64> Plan::lanes_kept(i64 shard) const {
    const i64 sticks = geo.n * geo.h * geo.w;
    auto below = [&](i64 stick) {
        const i64 image = stick / (geo.h * geo.w), rest = stick % (geo.h * geo.w);
        const i64 row = rest / geo.w, column = rest % geo.w;
        return image * geo.h_out * geo.w_out + ceil_div(row, 2) * geo.w_out + (row % 2 == 0 ? ceil_div(column, 2) : 0);
    };
    return {
        below(std::min(shard * geo.in_shard_rows, sticks)), below(std::min((shard + 1) * geo.in_shard_rows, sticks))};
}

// The LanesPlan at stride 2: an export row for every stick of one parity of a shard of the input, in whole pairs of
// tile-rows (a pair's sticks of one parity are one tile's rows).
i64 Plan::lanes_export_rows() const { return ceil_div(geo.in_shard_rows / kTile, 2) * kTile; }

// LANES computed where the input lies: the deal of the output's rows to the cores of the input's shards. The padded
// rows are every image's output rows with a row of zeros behind each image (the window's padding above the next
// image's first row). Core after core, in shard order, takes them from where the one before stopped up to the last
// output row whose window's middle row starts in its own shard, at most lanes_local_cap tile-rows of them; zero rows
// at a run's start or end are left out (the halo of the run behind is the padding). No deal where rows stay over, or
// a run crosses two images' ends.
std::optional<std::vector<LanesLocalRows>> Plan::lanes_local_deal() const {
    const i64 sticks = geo.n * geo.h * geo.w;
    const i64 shards = ceil_div(sticks, geo.in_shard_rows);
    const i64 cap = lanes_local_cap * lanes_local_rows_per_tile();
    const i64 image_rows = geo.h_out + 1;
    const i64 padded = geo.n * image_rows;
    const auto zero = [&](i64 p) { return p % image_rows == geo.h_out; };
    // (the padded rows up to the last output row whose middle input row, 2 W sticks an output row, starts in the
    // shards 0 .. c)
    const auto natural_end = [&](i64 c) {
        const i64 rows = std::min(geo.n * geo.h_out, ceil_div((c + 1) * geo.in_shard_rows, 2 * geo.w));
        return rows == 0 ? i64{0} : ((rows - 1) / geo.h_out) * image_rows + (rows - 1) % geo.h_out + 1;
    };
    std::vector<LanesLocalRows> deal(static_cast<std::size_t>(shards));
    i64 at = 0;
    for (i64 c = 0; c < shards; ++c) {
        while (at < padded && zero(at)) {
            ++at;
        }
        i64 end = std::min(c + 1 == shards ? padded : std::max(natural_end(c), at), at + cap);
        while (end > at && zero(end - 1)) {
            --end;
        }
        LanesLocalRows rows;
        if (end > at) {
            rows.row0 = (at / image_rows) * geo.h_out + at % image_rows;
            rows.rows = end - at;
            for (i64 p = at; p < end; ++p) {
                if (zero(p)) {
                    if (rows.zero_row >= 0) {
                        return std::nullopt;
                    }
                    rows.zero_row = p - at;
                }
            }
        }
        deal[static_cast<std::size_t>(c)] = rows;
        at = end;
    }
    while (at < padded && zero(at)) {
        ++at;
    }
    if (at != padded) {
        return std::nullopt;
    }
    return deal;
}

std::optional<i64> Plan::lanes_local_row_stick(i64 shard, const LanesLocalRows& rows, i64 row, i64 row_parity) const {
    const i64 stick0 = 2 * geo.w * rows.row0 - shard * geo.in_shard_rows;
    if (row == -1) {
        // The row above the core's first: a row of the same image (a band of even rows is never read a row up).
        if (rows.row0 % geo.h_out == 0 || row_parity == 0) {
            return std::nullopt;
        }
        return stick0 - geo.w;
    }
    if (row < 0 || row >= rows.rows || row == rows.zero_row) {
        return std::nullopt;
    }
    const i64 real = rows.zero_row >= 0 && row > rows.zero_row ? row - 1 : row;
    return stick0 + 2 * geo.w * real + row_parity * geo.w;
}

bool Plan::lanes_local_engine_tile(i64 shard, const LanesLocalRows& rows, i64 tile, i64 row_parity) const {
    if (tile < 1) {
        return false;  // the halo is the hart's
    }
    const i64 valid = std::min(geo.in_shard_rows, geo.n * geo.h * geo.w - shard * geo.in_shard_rows);
    const i64 rpt = lanes_local_rows_per_tile();
    for (i64 i = 0; i < rpt; ++i) {
        const auto stick = lanes_local_row_stick(shard, rows, (tile - 1) * rpt + i, row_parity);
        if (stick && (*stick < 0 || *stick + geo.w > valid)) {
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// plan_of, unpinned
// ---------------------------------------------------------------------------------------------------------------

PlanChoice plan_of(const PlanInputs& inputs) {
    const auto& geos = inputs.geos;
    const i64 num_clusters = inputs.grid_x * inputs.grid_y;

    // A weight that comes back prepared: its rows say which form laid it out.
    std::optional<bool> taps;
    std::optional<bool> spans;
    if (inputs.weight_rows) {
        const Geometry& geo = geos.front();
        const i64 rows = *inputs.weight_rows;
        const i64 own = geo.k_t() * kTile;
        const i64 tap_rows = geo.taps() * geo.c_in_t() * kTile;
        if (rows == own && own == tap_rows) {
            taps = std::nullopt;
        } else if (rows == tap_rows) {
            taps = true;
            spans = false;
        } else if (rows == own + tap_rows && spans_geometry(geo)) {
            // the dense K tiles, then the padded taps
            taps = true;
            spans = true;
        } else if (rows == own) {
            taps = false;
        } else {
            return {std::nullopt, "the prepared weight's rows are not this call's window"};
        }
    }

    auto budget_of = [&](const Geometry& geo) {
        return geo.host_upload == HostUpload::L1Shards ? inputs.host_l1_budget : inputs.l1_budget;
    };
    // SPANS in place takes its calls ahead of every other design.
    if (inputs.request != OutputRequest::Block) {
        if (auto in_place = spans_choice(geos.front(), inputs)) {
            return {in_place, ""};
        }
    }
    // A block-sharded output is KSPLIT's alone.
    if (inputs.request == OutputRequest::Block) {
        auto ksplit = ksplit_choice(geos.front(), inputs);
        return {ksplit, ksplit ? "" : "no plan with a block-sharded output"};
    }
    // The forms the LanesPlan takes, at stride 1 and at stride 2; every other call goes on to the plans
    // below. Its rules read a tiled input's tile-rows as the call's rows back to back. A tensor in tile layout that
    // keeps the image's [N, H, W, C] shape pads every image row to whole tiles (Geometry::in_w_stride), and no
    // rule of them nor their kernels account for that pitch: such a call is not theirs.
    if (geos.front().in_w_stride == geos.front().w) {
        if (auto lanes = lanes_choice(geos.front(), inputs)) {
            return {lanes, ""};
        }
        if (auto lanes = lanes_local_choice(geos.front(), inputs)) {
            return {lanes, ""};
        }
        if (auto lanes = lanes_s2_choice(geos.front(), inputs)) {
            return {lanes, ""};
        }
    }
    // The forms the ColumnsPlan takes: a 3x3 window at stride 1, and at stride 2 a 1x1 and a 3x3 window.
    if (auto columns = columns_choice(geos.front(), inputs)) {
        return {columns, ""};
    }
    if (auto columns = columns_s2_choice(geos.front(), inputs)) {
        return {columns, ""};
    }
    if (auto columns = columns_window_s2_choice(geos.front(), inputs)) {
        return {columns, ""};
    }
    auto plan_for = [&](const Geometry& geo) -> BaseResult {
        return choose_plan(geo, num_clusters, budget_of(geo), inputs.out_dram, true, inputs.grid_x, taps, spans);
    };

    // host_upload_of: the place whose plan has the smaller unit_limit, the L1 shards on a tie.
    std::optional<Plan> theirs;
    std::string refusal;
    for (const auto& geo : geos) {
        BaseResult result = plan_for(geo);
        if (!result.plan) {
            refusal = result.refusal;
            continue;
        }
        if (!theirs || result.plan->unit_limit() < theirs->unit_limit()) {
            theirs = result.plan;
        }
    }

    if (!inputs.out_dram && (!theirs || !theirs->out_dram)) {
        const Geometry* place = &geos.front();
        if (theirs) {
            for (const auto& geo : geos) {
                if (geo.host_upload == theirs->geo.host_upload) {
                    place = &geo;
                    break;
                }
            }
        }
        auto neo_channels = neo_channels_choice(*place, theirs, num_clusters, budget_of(*place), inputs.grid_x);
        if (neo_channels) {
            return {neo_channels, ""};
        }
    }
    if (inputs.host && inputs.out_dram) {
        auto planes = planes_choice(geos.front(), theirs, inputs);
        if (planes) {
            return {planes, ""};
        }
    }
    if (!inputs.host && !inputs.out_dram) {
        auto pad = padgrid_choice(geos.front(), theirs, num_clusters, inputs.l1_budget, inputs.grid_x);
        if (pad) {
            return {pad, ""};
        }
        auto row_pass = row_pass_choice(geos.front(), theirs, num_clusters, inputs);
        if (row_pass) {
            return {row_pass, ""};
        }
    }
    if (!theirs) {
        return {std::nullopt, refusal};
    }
    return {theirs, ""};
}

}  // namespace ttnn::operations::experimental::quasar::conv2d_codegen
