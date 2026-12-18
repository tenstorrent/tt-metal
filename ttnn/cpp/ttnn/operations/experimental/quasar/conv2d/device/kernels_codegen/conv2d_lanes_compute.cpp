// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, regime LANES (the host's conv2d_codegen_lanes.cpp): the engines of a cluster that computes.
//
// The call is one matrix product Out = In . W + bias on whole tiles. The input is in tile layout in L1, height-sharded
// in whole tile-rows, and the output's shards are the input's: without the spread (below) a cluster computes the
// `rows` tile-rows it holds, where they lie, and nothing but the weights moves: the input tiles are unpacked from the
// tensor's shard (read only), the output tiles are packed into the output's shard. No dataflow buffer is in the
// program.
//
// The weights come as one or two STREAMS of groups of channel tiles, part by part (conv2d_lanes.hpp). A PASS of a NEO
// is one pair of a group's channel tiles over one ROW GROUP (up to four tile-rows of the shard): up to eight
// accumulators in DEST, each started from its channel tile's bias row, summed over K in ascending order in ONE sweep
// (conv2d_lanes_walk.hpp has the sweep: its loads, its bias rows and its products) and packed, with the ReLU by the
// packer, while the next pass fills the other half of DEST. Every accumulator sums K in the same order on every
// cluster, whatever arrives when.
//
// The passes are dealt so that the NEOs of a stream take its groups in the stream's order. A stream's TURNS are its
// (group, row group) pairs, group after group; a turn is a pass for each pair of the group's tiles. A stream's NEOs
// are dealt over the pairs, and those of a pair share the turns: of a group each takes every turn_step-th row group,
// and its first one moves on by one with each group. With two streams NEOs 0 and 1 take the cluster's `own_lane`
// and NEOs 2 and 3 the other one, a pair each, every turn; with one stream of two pairs a group NEOs 0 and 1 take
// the even row groups of the stream's even groups and the odd ones of its odd groups, NEOs 2 and 3 the others; with
// one pair a group every NEO takes each fourth row group. So a group's parts serve every NEO of the stream before
// the next group's are asked for, and with more than one row group most passes find their weights in the store
// already. The shard's tile-rows are cut into as few row groups as give the NEOs that share the turns equally many,
// of heights that differ by one tile-row at most; where the heights differ, the moving start gives those NEOs as
// many tile-rows over turn_step groups.
//
// A NEO's unpack thread follows its stream itself: before the loads of a slot that it has not seen proven yet it
// waits for the mark that says the slot is whole in the store (lanes::usable_mark): a word that the NoC writes with
// the stream's next packet. The marks of a stream arrive in the slots' order, so a proven slot proves every slot
// before it. The math thread issues the same products whatever arrives when.
//
// THE SPREAD (conv2d_lanes.hpp). Every NEO then has ONE pass a group of its lane, over the cluster's `rows` whole
// tile-rows: the first `own_rows` of the cluster's own shard, where they lie, and the others FOREIGN, tile-rows of
// other clusters' shards: their input tiles are unpacked from the store's foreign input, where the cluster's mover hart
// reads them once for the call, and their output tiles of the group are packed into the store's foreign output, from
// where the mover writes them home. `half`: the cluster has one more tile-row of which each NEO has ONE channel tile of
// its pair, a seventh accumulator: 1, the next row of its own shard (the row's home; another cluster computes the
// pair's other tile); 2, the next foreign row (that other cluster). Before a turn of foreign input that it has not seen
// whole the unpack thread waits for the mover's count of whole turns, which the mover stores once the turn's reads are
// acknowledged. The pack thread packs the foreign tiles first, with the packer on the store, and counts a foreign row
// as packed only when the packer is idle, on from the count of the groups before; then it points the packer at the
// output's shard for the cluster's own tiles.
//
// THE TILE CHAIN (kTileChain; not with the spread). A NEO's threads then hand DEST over a tile at a time instead of a
// section at a time (llk_dest_tile_chain.h), and the NEO's fourth thread writes the bias: the pack thread packs a
// pass's accumulators in the order of their Dest tiles and hands each on when its pack has ended; the fourth thread
// then copies the bias row of the tile's next channel tile down it with the SFPU, from the store through unpacker 2
// and SrcS, while the packer works on the tiles behind it and the math thread sums the other section's products; the
// math thread takes a section when every accumulator of it has its start value, and copies nothing. The fourth
// thread follows the stream for the bias as the unpack thread does for the weights. Every accumulator still starts
// from an exact copy of its bias row and sums K in ascending order. A NEO's FIRST pass alone starts as without the
// chain, from the rows that the math thread copies out of SrcB: nothing is being summed or packed then.
//
// LLK direct, each for the lack of a compute-API call that works on a region of L1 without a dataflow buffer: the
// formats and buffer descriptors of both unpackers and the packer, the product's set-up, the bias broadcast, the
// loads, the packs, the wait for the packer. (compute_kernel_hw_startup, mm_tilize_in0_init, mm_tilize_in0_bcast_row*,
// pack_init and pack_tile take dataflow buffers.) And with the tile chain: its hand-overs (tile_regs_acquire,
// tile_regs_commit, tile_regs_wait and tile_regs_release hand a section over) and the fourth thread's row broadcast
// (the compute API has no call for that thread but SfpuOp's, on dataflow buffers).

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_lanes.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_lanes_walk.hpp"
#ifdef TRISC_UNPACK
#include "ckernel_buf_desc.h"
#include "llk_unpack_common.h"
#include "risc_common.h"
#endif
#ifdef TRISC_MATH
#include "experimental/llk_math_dest_section_post.h"
#include "experimental/llk_math_dest_tiles.h"
#include "llk_math_common.h"
#endif
#ifdef TRISC_PACK
#include "ckernel_buf_desc.h"
#include "experimental/llk_pack_dest_tiles.h"
#include "llk_pack.h"
#include "llk_pack_common.h"
#endif
#ifdef TRISC_ISOLATE_SFPU
#include "experimental/llk_sfpu_bcast_rows.h"
#include "risc_common.h"
#endif

constexpr uint32_t ACT_NONE = 0, ACT_RELU = 1;

// Whether a NEO's threads hand DEST over tile by tile, with the bias written by the NEO's fourth thread (THE TILE
// CHAIN above); false: a section at a time, the bias rows copied out of SrcB by the math thread.
constexpr bool kTileChain = true;

// THE SEAM BETWEEN TWO PASSES, with the tile chain and without it:
//   - the math thread points the Dest address at a pass's section itself (the halves of Dest in turn) and takes it
//     back to the section's first tile at every K tile's end by the instructions' own address modes: the Dest section
//     base stays where the init left it, and nothing is stored between two passes;
//   - it hands a section over without a wait in its own path beyond the one that says the last result is written:
//     with the tile chain the accumulators of a pass's earlier tile-rows as their last products are issued, in the
//     pass's last K tile (a unit behind the next product's closing instruction: sweep_products_at), and those of its
//     last two tile-rows at the pass's end; without the chain one post, and the LLK's wait for the next section;
//   - the unpack thread issues a pass's first loads in the order a K tile's follow the K tile before, so that the
//     unpackers start on them while the pass before still runs (the thread's TRISC is ahead of its thread by then
//     and has issued them behind that pass's last loads). The engine's first pass has no pass before it: its first
//     loads are the sweep's own.
// LLK direct: the compute API has no section hand-over that leaves the Dest base alone.
//
// The accumulators of a pass's last two tile-rows (the tile chain) are handed over with ONE unit for all of them,
// and no wait for the math unit. The unit follows the pass's last product in the thread's order. The first of these
// accumulators had its last product a product or more before that one, as an accumulator has that gets a unit of its
// own behind the next product; the packer reads the others in the order of their tiles, each a whole tile's pack
// behind the one before, so the accumulator of the pass's last product is read later behind its last MVMUL than any
// of those. Between two passes the math thread then issues the block's address, this unit and the take of the next
// section, and nothing else.

// The channel tile (0: the NEO's first of its pair) of the accumulator at Dest tile q of a sweep that leads with
// channel tile `lead`: the inverse of lanes_walk::dest_tile, whose tile-row is q / kCols.
constexpr uint32_t channel_of(uint32_t q, uint32_t lead) { return (q ^ (q >> 1) ^ lead) & 1; }
static_assert(
    lanes_walk::dest_tile(0, channel_of(0, 0), 0) == 0 && lanes_walk::dest_tile(0, channel_of(1, 0), 0) == 1 &&
        lanes_walk::dest_tile(1, channel_of(2, 0), 0) == 2 && lanes_walk::dest_tile(1, channel_of(3, 0), 0) == 3 &&
        lanes_walk::dest_tile(3, channel_of(6, 1), 1) == 6 && lanes_walk::dest_tile(3, channel_of(7, 1), 1) == 7,
    "channel_of names the channel tile whose accumulator lies at a Dest tile");

#if defined(TRISC_UNPACK) || defined(TRISC_ISOLATE_SFPU)
// A thread's waits for a word that another writer stores (conv2d_lanes.hpp).
using lanes::wait_count;
using lanes::wait_word;
#endif

void kernel_main() {
    constexpr uint32_t K_t = lanes::k_tiles;
    constexpr uint32_t in_row_tiles = lanes::in_row_tiles;    // tiles of a tile-row of the input (K_t)
    constexpr uint32_t out_row_tiles = lanes::out_row_tiles;  // tiles of a tile-row of the output
    static_assert(in_row_tiles == K_t, "a 1x1 window: K tile k is tile column k of the input");
    static_assert(
        out_row_tiles == lanes::part_tiles * (lanes::part_banks == 1 ? lanes::num_banks * lanes::bank_groups : 1),
        "the output's channel tiles are the banks' groups', or one part's");
    // A stream's NEOs are dealt over the pairs of channel tiles of a part; those of a pair share the stream's turns.
    static_assert(lanes::pair_tiles == lanes_walk::kCols, "a NEO's pair of a part's tiles are its channel tiles");
    constexpr uint32_t pairs = lanes::part_tiles / lanes_walk::kCols;
    static_assert(pairs >= 1 && pairs * lanes_walk::kCols == lanes::part_tiles, "a part is whole pairs of tiles");
    constexpr uint32_t stream_neos = lanes::neos / lanes::streams;
    static_assert(stream_neos * lanes::streams == lanes::neos, "the streams have as many NEOs each");
    constexpr uint32_t turn_step = stream_neos / pairs;  // a NEO takes every turn_step-th turn of its stream
    static_assert(turn_step >= 1 && turn_step * pairs == stream_neos, "the pairs have as many NEOs each");
    constexpr uint32_t activation = get_arg(args::activation);
    static_assert(activation <= ACT_RELU, "unknown activation code");
    static_assert(!DST_ACCUM_MODE, "a 16-bit accumulator: a pass's are half of DEST at most");
    constexpr DataFormat format = DataFormat::Float16_b;
    // The spread: a NEO takes its pair of every group of its lane (conv2d_lanes.hpp), and the host gives a cluster
    // one row group of rows: the NEO has one pass a group.
    constexpr bool spread = lanes::spread;
    static_assert(!spread || turn_step == 1, "with the spread every NEO takes every turn of its lane");
    // The input in row-major layout: a shard is rows of sticks, K_t tile widths a stick, and the engines tilize a
    // tile of it as they unpack it. (Not with the spread: a mover reads a foreign row's tiles.)
    constexpr bool in_row_major = get_arg(args::in_row_major);
    static_assert(!in_row_major || !spread, "the spread moves tile-rows of a tiled input");
    // The tile chain: a pass's accumulators are the first Dest tiles of a section, and the sections take turns, so
    // every thread knows a pass's section by counting its passes.
    constexpr bool tile_chain = kTileChain && !spread;
    constexpr uint32_t section_tiles = lanes_walk::kMostRows * lanes_walk::kCols;
    static_assert(
        !tile_chain || DST_SYNC_MODE == ckernel::DstSync::SyncHalf, "the tile chain's sections are the halves of DEST");
    [[maybe_unused]] uint32_t pass = 0;                        // the NEO's passes so far
    constexpr uint32_t tile_sticks = 32;                       // the sticks of a tile-row
    constexpr uint32_t stick_faces = K_t * lanes_walk::kCols;  // a stick's width in faces of 16 channels
    static_assert(lanes_walk::kCols == 2, "a tile is two faces wide");

    // The whole tile-rows the cluster computes: without the spread the tile-rows of its shard that hold data; with
    // it, its whole tile-rows of a spread group.
    const uint32_t rows = get_arg(args::rows);
    if (rows == 0) {
        return;
    }
    // The row groups: the fewest of up to kMostRows tile-rows with which the stream's turns are as many for each
    // NEO that shares them; the first `tall_groups` of them hold a tile-row more than `group_rows`.
    uint32_t row_groups = (rows + lanes_walk::kMostRows - 1) / lanes_walk::kMostRows;
    while (lanes::stream_groups * row_groups % turn_step != 0) {
        ++row_groups;
    }
    const uint32_t group_rows = rows / row_groups, tall_groups = rows % row_groups;
    const uint32_t neo = get_my_thread_id();
    [[maybe_unused]] const uint32_t own_lane = get_arg(args::own_lane);
    [[maybe_unused]] const uint32_t stream = lanes::streams == 1 ? 0 : neo < stream_neos ? own_lane : 1 - own_lane;
    const uint32_t place = neo % stream_neos;                                  // the NEO among its stream's
    [[maybe_unused]] const uint32_t j0 = (place % pairs) * lanes_walk::kCols;  // the NEO's first tile of a part
    // The spread: the cluster's rows of its own shard, the first of its `rows`; the others are foreign and whole.
    // `half`: the NEO's one accumulator of one more row, row `rows` of its accumulators, of its channel tile
    // half_col. `pass_foreign`: the foreign rows the cluster packs of a group, which is what its NEOs' counts of
    // packed rows go up by a group.
    [[maybe_unused]] const uint32_t own_rows = spread ? get_arg(args::own_rows) : rows;
    [[maybe_unused]] const uint32_t half = spread ? get_arg(args::half) : 0;
    [[maybe_unused]] const uint32_t half_col = half == 2 ? lanes::foreign_half_tile : lanes::home_half_tile;
    [[maybe_unused]] const uint32_t foreign_whole = rows - own_rows;
    [[maybe_unused]] const bool foreign = foreign_whole != 0 || half == 2;  // the cluster has foreign tiles
    [[maybe_unused]] const bool own = own_rows != 0 || half == 1;           // the cluster has tiles of its own shard
    [[maybe_unused]] const uint32_t pass_foreign = foreign_whole + (half == 2 ? 1 : 0);
    // The spread: where the input of each of the NEO's accumulator rows lies.
    [[maybe_unused]] lanes_walk::Inputs inputs{};

#ifdef TRISC_UNPACK
    const uint32_t nonce = get_arg(args::nonce);
    const LocalTensorAccessor<uint32_t> input_tensor(tensor::input);
    const LocalTensorAccessor<uint32_t> store_tensor(tensor::store);
    const uint32_t store = lanes::l1_address(store_tensor);
    // Both unpackers load whole tiles: unpacker 1 the input's into SrcB, from the shard and, on its second
    // descriptor, from the store (the bias rows, and with the spread the foreign rows); unpacker 0 the weight's into
    // SrcA. (A cluster without a shard has the first descriptor on the shards' place and loads nothing from it.)
    _llk_unpack_configure_binary_<ckernel::p_unpacr::UNP_A, ckernel::p_unpacr::UNP_B>(format, format);
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1>(
        ckernel::DEFAULT_TENSOR_SHAPE, lanes::l1_address(input_tensor) >> 4, static_cast<uint32_t>(format));
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(
        ckernel::DEFAULT_TENSOR_SHAPE, store >> 4, static_cast<uint32_t>(format));
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1_ALT>(
        ckernel::DEFAULT_TENSOR_SHAPE, store >> 4, static_cast<uint32_t>(format));
    if constexpr (in_row_major) {
        // Unpacker 1 tilizes the shard's sticks; the bias rows' loads from its second descriptor leave that as it is.
        // LLK direct: mm_tilize_in0_init takes dataflow buffers.
        _llk_unpack_matmul_tilize_in0_init_(ckernel::DEFAULT_TENSOR_SHAPE, ckernel::DEFAULT_TENSOR_SHAPE, stick_faces);
    } else {
        // (as _llk_unpack_matmul_init_ leaves the unpackers for single tile loads)
        ckernel::cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_NO_WRITE_RMW, 0);
        ckernel::cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_ROW_MASK1_RMW, 0);
        ckernel::cfg_rmw(THCON_UNPACKER0_REG0_TRANSPOSE_RMW, 0);
        ckernel::cfg_rmw(THCON_UNPACKER1_REG0_TRANSPOSE_RMW, 0);
        TTI_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_FACE_ROW_SEL, ckernel::p_unpacr::UNP_B, 0 /*Value*/);
        TTI_SET_DST_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_FACE_ROW_SEL, ckernel::p_unpacr::UNP_B, 0 /*Value*/);
    }
    if constexpr (spread) {
        for (uint32_t i = 0; i < own_rows; ++i) {
            inputs.bfd[i] = ckernel::trisc::BFD_ID_UNP1;
            inputs.tile0[i] = i * in_row_tiles;
        }
        for (uint32_t f = 0; f < foreign_whole; ++f) {
            inputs.bfd[own_rows + f] = ckernel::trisc::BFD_ID_UNP1_ALT;
            inputs.tile0[own_rows + f] = lanes::in_tile(f);
        }
        if (half == 1) {
            inputs.bfd[rows] = ckernel::trisc::BFD_ID_UNP1;
            inputs.tile0[rows] = own_rows * in_row_tiles;
        } else if (half == 2) {
            inputs.bfd[rows] = ckernel::trisc::BFD_ID_UNP1_ALT;
            inputs.tile0[rows] = lanes::in_tile(foreign_whole);
        }
    }
#endif
#ifdef TRISC_MATH
    if constexpr (tile_chain) {
        _llk_math_dest_tiles_init_();
    } else {
        _llk_math_pack_sync_init_<DST_SYNC_MODE>();
    }
    _llk_math_srcAB_hw_configure_<DST_ACCUM_MODE>(format, format);
    _configure_alu_cfg_<AluCfgType::DEFAULT, DST_ACCUM_MODE>(format, format);
    _llk_math_matmul_reuse_init_<MATH_FIDELITY>(format, format);
    // The seam: the block-closing address modifier is programmed once, for the accumulators of the pass shape that
    // most of the cluster's row groups have (the taller one where it is as many).
    [[maybe_unused]] const uint32_t block_tiles =
        (group_rows + (group_rows == 0 || 2 * tall_groups >= row_groups ? 1 : 0)) * lanes_walk::kCols +
        (spread && half != 0 ? 1 : 0);
    _llk_math_matmul_reuse_block_rel_init_<DST_ACCUM_MODE>(block_tiles);
    _llk_math_matmul_reuse_bcast_rows_init_<DST_ACCUM_MODE>();
#endif
#ifdef TRISC_PACK
    const LocalTensorAccessor<uint32_t> output_tensor(tensor::output);
    // The spread: the packer's one descriptor is on the store while a spread pass's foreign tiles are packed, and
    // on the output's shard for every other pack (`packer_on_store`: where it is).
    [[maybe_unused]] uint32_t pack_store = 0, pack_nonce = 0;
    [[maybe_unused]] bool packer_on_store = spread && foreign;
    if constexpr (spread) {
        const LocalTensorAccessor<uint32_t> pack_store_tensor(tensor::store);
        pack_store = lanes::l1_address(pack_store_tensor);
        pack_nonce = get_arg(args::nonce);
    }
    _llk_pack_hw_configure_<ckernel::p_pacr::PACK0, DST_ACCUM_MODE>(format, ckernel::ReluConfig::none());
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(
        ckernel::DEFAULT_TENSOR_SHAPE,
        (spread && foreign ? pack_store : lanes::l1_address(output_tensor)) >> 4,
        static_cast<uint32_t>(format));
    _llk_pack_init_(ckernel::trisc::BFD_ID_PACK0, ckernel::DEFAULT_TENSOR_SHAPE);
    if constexpr (tile_chain) {
        const LocalTensorAccessor<uint32_t> end_store_tensor(tensor::store);
        _llk_pack_dest_tiles_init_<ckernel::p_pacr::PACK0>(
            format, (lanes::l1_address(end_store_tensor) + lanes::Signal::pack_end) >> 4);
    } else {
        _llk_pack_dest_init_<ckernel::p_pacr::PACK0, DST_SYNC_MODE>();
    }
#endif
#ifdef TRISC_ISOLATE_SFPU
    // The tile chain: the fourth thread reads the bias rows out of the store, a row of 16 values at a time.
    [[maybe_unused]] uint32_t nonce = 0, store = 0;
    // The tiles of each section's last pass: what the packer hands on of it, a unit a tile, for this thread to take.
    [[maybe_unused]] uint32_t packed[2] = {0, 0};
    // The group whose bias rows the SFPU's registers hold (none yet): a group's passes all start from the same rows.
    [[maybe_unused]] uint32_t loaded = lanes::stream_groups;
    if constexpr (tile_chain) {
        const LocalTensorAccessor<uint32_t> store_tensor(tensor::store);
        nonce = get_arg(args::nonce);
        store = lanes::l1_address(store_tensor);
        // LLK direct: no compute-API call broadcasts a row of a region of L1 on this thread.
        _llk_sfpu_bcast_rows_init_(format, store >> 4);
    }
#endif
    if constexpr (activation == ACT_RELU) {
        pack_relu_config(ReluConfig::zero());  // the ReLU by the packer: every pack of this kernel is an output tile
    }

#if defined(TRISC_UNPACK) || defined(TRISC_ISOLATE_SFPU)
    uint32_t proven = 0;  // the stream's slots this thread has seen proven whole: slots 0 .. proven - 1
    // Holds the thread until `slot` of the NEO's stream is whole in the store.
    [[maybe_unused]] auto await = [&](uint32_t slot) {
        if (slot >= proven) {
            const uint32_t proof = lanes::usable_mark(slot);
            wait_word(store + lanes::mark_at(stream, proof), lanes::mark_word(nonce, proof));
            proven = slot + 1;
        }
    };
#endif
#ifdef TRISC_UNPACK
    // The spread: the turns of foreign input this thread has seen whole in the store.
    [[maybe_unused]] uint32_t turns_in = 0;
    [[maybe_unused]] bool first_pass = true;  // the seam: whether the pass is the engine's first
#endif

    // The NEO's passes: its turns (group u of the stream, row group g of the shard), each with its pair of the tiles.
    // Of a group it takes every turn_step-th row group, from a start that moves on by one with each group: where the
    // row groups differ in height, the NEOs that share them then have as many tile-rows over turn_step groups.
    uint32_t first = place / pairs;  // the NEO's first row group of group u
    for (uint32_t u = 0; u < lanes::stream_groups; ++u, first = (first + 1) % turn_step) {
        for (uint32_t g = first; g < row_groups; g += turn_step) {
            // the pass's tile-rows of the shard (with the spread: of the cluster's rows, all of them)
            const uint32_t row0 = g * group_rows + (g < tall_groups ? g : tall_groups);
            const uint32_t pass_rows = group_rows + (g < tall_groups ? 1 : 0);
            if (pass_rows == 0) {
                continue;
            }

            // The pass's sweep (conv2d_lanes_walk.hpp): in a spread pass of a cluster with a half row every NEO has
            // one accumulator of that row, of its channel tile half_col, beside those of its whole rows. The
            // accumulators lie in DEST in the order the sweep's products take them.
            [[maybe_unused]] const bool one = spread && half != 0;
            [[maybe_unused]] const uint32_t lead = lanes_walk::lead_of(one, half_col);

#ifdef TRISC_MATH
            // The seam: the pass's section is a half of Dest, the halves in turn, and its accumulators are a block from
            // the half's first tile on. `closes`: the block-closing modifier is the one programmed for them. What is
            // owed for the pass before goes to the pack thread AHEAD of the wait for this pass's section or its bias
            // rows: a pass whose data is late does not hold what the packer can take.
            [[maybe_unused]] const uint32_t dest_row = (pass & 1) * ckernel::trisc::DEST_REGISTER_HALF_SIZE;
            [[maybe_unused]] const uint32_t products = pass_rows * lanes_walk::kCols + (one ? 1 : 0);
            [[maybe_unused]] const bool closes = products == block_tiles;
            _llk_math_matmul_reuse_block_at_(dest_row);
            if (pass != 0) {
                if constexpr (tile_chain) {
                    _llk_math_dest_tiles_post_();
                } else {
                    _llk_math_dest_section_post_<true /*DRAIN*/>();
                }
            }
#endif
            if constexpr (tile_chain) {
#ifdef TRISC_MATH
                // (the first pass's section is free, and its start values are the math thread's own copies)
                // LLK direct: tile_regs_acquire waits for a section that the pack thread released.
                if (pass != 0) {
                    _llk_math_dest_tiles_start_();
                }
#endif
            } else {
#ifdef TRISC_MATH
                // LLK direct: tile_regs_acquire, by its LLK name beside the post above.
                _llk_math_wait_for_dest_available_();
#endif
            }
            // The bias row of each of the pass's channel tiles, broadcast down the 32 rows of its accumulators of every
            // tile-row (and in a spread pass of the half row, where the NEO has that channel tile of it): an exact
            // copy, onto which the products add. Both rows are loaded at once, the lead channel tile's first; the
            // sweep's products copy them (conv2d_lanes_walk.hpp).
#ifdef TRISC_UNPACK
            if (!tile_chain || pass == 0) {
                if (lanes::bias_rows && u != 0) {
                    // The bias rows (conv2d_lanes.hpp): a later group's rows lie packed in the room tile of the slot
                    // before its first K tile, a channel tile's two half rows one behind the other.
                    // LLK direct: mm_tilize_in0_bcast_row loads a whole tile's first row out of a dataflow buffer.
                    await(lanes::rows_slot(u));
                    _llk_unpack_matmul_tilize_in0_load_packed_bcast_rows_<DST_ACCUM_MODE>(
                        ckernel::trisc::BFD_ID_UNP1_ALT,
                        lanes::room_tile(stream, lanes::rows_slot(u)),
                        lanes::rows_face,
                        lanes::rows_row(j0 + lead),
                        lanes::rows_row(j0 + (lead ^ 1)));
                } else {
                    await(lanes::bias_slot(u));
                    _llk_unpack_matmul_tilize_in0_load_bcast_rows_<DST_ACCUM_MODE>(
                        ckernel::trisc::BFD_ID_UNP1_ALT,
                        lanes::tile_at(stream, lanes::bias_slot(u), j0 + lead),
                        lanes::tile_at(stream, lanes::bias_slot(u), j0 + (lead ^ 1)));
                }
                _llk_unpack_matmul_tilize_in0_bcast_row_done_();
            }
#endif
#ifdef TRISC_ISOLATE_SFPU
            if constexpr (tile_chain) {
                // The tile chain: the fourth thread writes the pass's start values into its section's tiles, in the
                // order of the Dest tiles, each once the packer has read what the section's pass before left in it.
                // The two channel tiles' rows are loaded together, the lead one's first, each as its two halves: of
                // a bias tile the first rows of its two top faces, of a later group's packed rows two rows of the
                // room tile's face.
                constexpr uint32_t face_rows = 16, tile_face_rows = 4 * face_rows;  // rows of 16 values
                const uint32_t section = pass % 2;
                const uint32_t tiles = pass_rows * lanes_walk::kCols;
                // (the NEO's first pass is the math thread's to start: THE TILE CHAIN above)
                if (pass != 0) {
                    if (loaded != u) {
                        // The rows' place in the store, in rows of 16 values from its start: where the left half
                        // of each channel tile's row lies, and how far behind it the right half.
                        const bool packed_rows = lanes::bias_rows && u != 0;
                        await(packed_rows ? lanes::rows_slot(u) : lanes::bias_slot(u));
                        uint32_t lead_row, other_row;
                        if (packed_rows) {
                            const uint32_t face = lanes::room_tile(stream, lanes::rows_slot(u)) * tile_face_rows +
                                                  lanes::rows_face * face_rows;
                            lead_row = face + lanes::rows_row(j0 + lead);
                            other_row = face + lanes::rows_row(j0 + (lead ^ 1));
                        } else {
                            lead_row = lanes::tile_at(stream, lanes::bias_slot(u), j0 + lead) * tile_face_rows;
                            other_row = lanes::tile_at(stream, lanes::bias_slot(u), j0 + (lead ^ 1)) * tile_face_rows;
                        }
                        const uint32_t right = packed_rows ? 1 : face_rows;
                        _llk_sfpu_bcast_rows_load_(lead_row, lead_row + right, other_row, other_row + right);
                        loaded = u;
                    }
                    _llk_sfpu_bcast_rows_start_(section * section_tiles);
                    for (uint32_t q = 0; q < tiles; ++q) {
                        // (the load's row 0 is the lead channel tile's, whose accumulators are the Dest tiles q of
                        // channel_of(q, lead) == lead)
                        _llk_sfpu_bcast_rows_tile_(channel_of(q, 0), q < packed[section]);
                    }
                    _llk_sfpu_bcast_rows_done_();
                    // The units of the tiles that the section's pass before had beyond this pass's.
                    for (uint32_t q = tiles; q < packed[section]; ++q) {
                        _llk_sfpu_bcast_rows_skip_tile_();
                    }
                }
                packed[section] = tiles;
            }
#endif

        // One sweep along K: the products of K tile k once its slot is whole in the store and, with foreign input,
        // once the turn of it that holds K tile k is: the foreign input is read once for the call, so the turns this
        // thread has seen whole in a pass before are not asked about again.
#ifdef TRISC_UNPACK
        {
            const auto await_weights = [&](uint32_t k)
                                           __attribute__((always_inline)) { await(lanes::part_slot(u, k)); };
            const auto weights = [&](uint32_t k) __attribute__((always_inline)) {
                return lanes::tile_at(stream, lanes::part_slot(u, k), j0);
            };
            const auto await_inputs = [&]([[maybe_unused]] uint32_t k) __attribute__((always_inline)) {
                if constexpr (spread) {
                    if (foreign && k >= turns_in * lanes::turn_tiles) {
                        turns_in = wait_count(store + lanes::Signal::foreign_in, nonce, k / lanes::turn_tiles + 1);
                    }
                }
            };
            const auto load = [&](uint32_t k, uint32_t i) __attribute__((always_inline)) {
                if constexpr (spread) {
                    lanes_walk::RowInput{inputs, k}.load(i);
                } else if constexpr (in_row_major) {
                    lanes_walk::RowMajorInput{row0 * tile_sticks * K_t + k, tile_sticks * K_t}.load(i);
                } else {
                    lanes_walk::ShardInput{row0 * in_row_tiles + k, in_row_tiles}.load(i);
                }
            };
            // The seam: the pass's first loads from here, in the order a K tile's follow the K tile before. Where
            // the bias rows are in SrcB (no tile chain) they hold the bank that the pass before's last tile-row but
            // one releases: the lead weight tile, then the first input tile, which takes the bank that pass's last
            // product releases, the other weight tile, and the second input tile, which takes the rows' bank.
            // With the tile chain no row is in SrcB: the first input tile goes ahead of both weight tiles. (The
            // engine's first pass: the sweep's own order, both weight tiles first.)
            const bool input_first = tile_chain && !first_pass;
            conv2d_sweep::loads_start();
            await_weights(0);
            await_inputs(0);
            const uint32_t w0 = weights(0);
            if (input_first) {
                load(0, 0);
            }
            lanes_walk::load_weight(w0 + lead);
            if (first_pass) {
                lanes_walk::load_weight(w0 + (lead ^ 1));
            }
            if (!input_first) {
                load(0, 0);
            }
            if (!first_pass) {
                lanes_walk::load_weight(w0 + (lead ^ 1));
            }
            first_pass = false;
            if (pass_rows + (one ? 1 : 0) >= 2) {
                load(0, 1);
            }
            lanes_walk::sweep_loads(
                pass_rows,
                one,
                K_t,
                lead,
                await_weights,
                weights,
                await_inputs,
                load,
                lanes_walk::NoRelease{},
                false /*head*/);
        }
#endif
#ifdef TRISC_MATH
        if (!tile_chain || pass == 0) {
            // (the bias rows out of SrcB, as the sweep's products copy them, into the block where it lies: every
            // pass's without the tile chain, the first pass's with it)
            _llk_math_matmul_reuse_bcast_rows_wait_<DST_ACCUM_MODE>();
            lanes_walk::sweep_bias_tiles(products);
            _llk_math_matmul_reuse_bcast_rows_done_at_<DST_ACCUM_MODE>(dest_row);
        }
        // The accumulators handed over as their last products are issued: those of every tile-row but the pass's
        // last two; the others are owed at the pass's end.
        const uint32_t early = tile_chain && pass_rows > 2 ? (pass_rows - 2) * lanes_walk::kCols : 0;
        lanes_walk::sweep_products_at(pass_rows, one, K_t, format, dest_row, closes, early);
#endif

        if constexpr (!tile_chain) {
            tile_regs_wait();
        }
#ifdef TRISC_PACK
        if constexpr (spread) {
            // The channel tile of the NEO's accumulators d.
            auto channel = [&](uint32_t d)
                               __attribute__((always_inline)) { return lanes::channel_tile(stream, u, j0 + d); };
            // Puts the packer on the store, or on the output's shard, where it is not there (a store to its
            // descriptor waits for the packs under way that use it).
            // LLK direct: the packer has one buffer descriptor, and no compute-API call moves it.
            auto point_packer = [&](bool on_store) __attribute__((always_inline)) {
                if (packer_on_store != on_store) {
                    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(
                        ckernel::DEFAULT_TENSOR_SHAPE,
                        (on_store ? pack_store : lanes::l1_address(output_tensor)) >> 4,
                        static_cast<uint32_t>(format));
                    packer_on_store = on_store;
                }
            };
            if (foreign) {
                // The foreign tiles first, row by row, into the store's foreign output: accumulator
                // (row own_rows + f, d) is channel tile channel(d) of foreign row f. The mover takes a row's tiles
                // of the group home once every NEO has counted the row for the group: the thread counts a row when
                // its PACRs have run and the packer is idle, so the row's tiles are in the store when the count has
                // it. The count goes on from the groups before: pass_foreign rows each.
                volatile uint16_t* const packed =
                    reinterpret_cast<volatile uint16_t*>(static_cast<uintptr_t>(pack_store + lanes::packed_at(neo)));
                static_assert(sizeof(*packed) == lanes::packed_field_bytes, "a NEO stores its own field alone");
                auto count_packed = [&](uint32_t foreign_packed) __attribute__((always_inline)) {
                    conv2d_l1::wait_packed();
                    *packed = static_cast<uint16_t>(lanes::packed_field(pack_nonce, u * pass_foreign + foreign_packed));
                };
                // (the packer is on the output's shard where the cluster's own tiles of the group before went there)
                point_packer(true);
                for (uint32_t f = 0; f < foreign_whole; ++f) {
                    for (uint32_t d = 0; d < lanes_walk::kCols; ++d) {
                        _llk_pack_(
                            lanes_walk::dest_tile(own_rows + f, d, lead),
                            lanes::out_tile(f, channel(d)),
                            ckernel::DEFAULT_TENSOR_SHAPE);
                    }
                    count_packed(f + 1);
                }
                if (half == 2) {
                    _llk_pack_(
                        lanes_walk::dest_tile(pass_rows, half_col, lead),
                        lanes::out_tile(foreign_whole, channel(half_col)),
                        ckernel::DEFAULT_TENSOR_SHAPE);
                    count_packed(foreign_whole + 1);
                }
            }
            // The tiles of the cluster's own shard: accumulator (tile-row i, d) is its output tile (i, channel(d)).
            if (own) {
                point_packer(false);
            }
            for (uint32_t i = 0; i < own_rows; ++i) {
                for (uint32_t d = 0; d < lanes_walk::kCols; ++d) {
                    _llk_pack_(
                        lanes_walk::dest_tile(i, d, lead),
                        i * out_row_tiles + channel(d),
                        ckernel::DEFAULT_TENSOR_SHAPE);
                }
            }
            if (half == 1) {
                _llk_pack_(
                    lanes_walk::dest_tile(pass_rows, half_col, lead),
                    own_rows * out_row_tiles + channel(half_col),
                    ckernel::DEFAULT_TENSOR_SHAPE);
            }
        } else if constexpr (tile_chain) {
            // The tile chain: the pass's accumulators in the order of their Dest tiles, each once the math thread
            // has handed it over. The accumulator at Dest tile q of the pass's section is output tile (row0 + i, the
            // channel tile of the group's tile j0 + d) of the shard, i its tile-row and d its channel tile. A tile
            // is handed on when the packer has accepted the pack behind it: the next tile's, or behind the pass's
            // last tile a pack of one row into the store's signal page (Signal::pack_end), since the next pass's
            // accumulators may still be being summed. With the seam's one unit for the pass's last two tile-rows
            // a unit is taken for the first accumulator of those, and for each one before them.
            // LLK direct: tile_regs_wait and tile_regs_release take and release a section.
            const uint32_t section = pass % 2;
            for (uint32_t q = 0; q < pass_rows * lanes_walk::kCols; ++q) {
                const uint32_t i = q / lanes_walk::kCols, d = channel_of(q, lead);
                const bool take = q == 0 || q + 2 * lanes_walk::kCols <= pass_rows * lanes_walk::kCols;
                _llk_pack_dest_tile_(
                    section * section_tiles + q,
                    (row0 + i) * out_row_tiles + lanes::channel_tile(stream, u, j0 + d),
                    ckernel::DEFAULT_TENSOR_SHAPE,
                    q != 0 /*free_previous*/,
                    take);
            }
            _llk_pack_dest_tiles_done_();
        } else {
            // Accumulator (tile-row i of the pass, its channel tile d) is output tile (row0 + i, the channel tile of
            // the group's tile j0 + d) of the shard.
            for (uint32_t i = 0; i < pass_rows; ++i) {
                for (uint32_t d = 0; d < lanes_walk::kCols; ++d) {
                    _llk_pack_(
                        lanes_walk::dest_tile(i, d, lead),
                        (row0 + i) * out_row_tiles + lanes::channel_tile(stream, u, j0 + d),
                        ckernel::DEFAULT_TENSOR_SHAPE);
                }
            }
        }
#endif
        if constexpr (!tile_chain) {
            tile_regs_release();
        }
        ++pass;
        }
    }
#ifdef TRISC_MATH
    // The seam: what is owed for the last pass.
    if (pass != 0) {
        if constexpr (tile_chain) {
            _llk_math_dest_tiles_post_();
        } else {
            _llk_math_dest_section_post_<true /*DRAIN*/>();
        }
    }
#endif
#ifdef TRISC_ISOLATE_SFPU
    if constexpr (tile_chain) {
        // The units of the last passes' tiles, which no start value follows.
        for (uint32_t q = 0; q < packed[0] + packed[1]; ++q) {
            _llk_sfpu_bcast_rows_skip_tile_();
        }
    }
#endif
}
