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
// LLK direct, each for the lack of a compute-API call that works on a region of L1 without a dataflow buffer: the
// formats and buffer descriptors of both unpackers and the packer, the product's set-up, the bias broadcast, the
// loads, the packs, the wait for the packer. (compute_kernel_hw_startup, mm_tilize_in0_init, mm_tilize_in0_bcast_row*,
// pack_init and pack_tile take dataflow buffers.)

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
#include "llk_math_common.h"
#endif
#ifdef TRISC_PACK
#include "ckernel_buf_desc.h"
#include "llk_pack.h"
#include "llk_pack_common.h"
#endif

constexpr uint32_t ACT_NONE = 0, ACT_RELU = 1;

#ifdef TRISC_UNPACK
// The unpack thread's waits for a word that another writer stores (conv2d_lanes.hpp).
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
    _llk_math_pack_sync_init_<DST_SYNC_MODE>();
    _llk_math_srcAB_hw_configure_<DST_ACCUM_MODE>(format, format);
    _configure_alu_cfg_<AluCfgType::DEFAULT, DST_ACCUM_MODE>(format, format);
    _llk_math_matmul_reuse_init_<MATH_FIDELITY>(format, format);
    _llk_math_matmul_reuse_block_init_<DST_ACCUM_MODE>();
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
    _llk_pack_dest_init_<ckernel::p_pacr::PACK0, DST_SYNC_MODE>();
#endif
    if constexpr (activation == ACT_RELU) {
        pack_relu_config(ReluConfig::zero());  // the ReLU by the packer: every pack of this kernel is an output tile
    }

#ifdef TRISC_UNPACK
    uint32_t proven = 0;  // the stream's slots this thread has seen proven whole: slots 0 .. proven - 1
    // Holds the thread until `slot` of the NEO's stream is whole in the store.
    auto await = [&](uint32_t slot) {
        if (slot >= proven) {
            const uint32_t proof = lanes::usable_mark(slot);
            wait_word(store + lanes::mark_at(stream, proof), lanes::mark_word(nonce, proof));
            proven = slot + 1;
        }
    };
    // The spread: the turns of foreign input this thread has seen whole in the store.
    [[maybe_unused]] uint32_t turns_in = 0;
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

            tile_regs_acquire();
            // The bias row of each of the pass's channel tiles, broadcast down the 32 rows of its accumulators of every
            // tile-row (and in a spread pass of the half row, where the NEO has that channel tile of it): an exact
            // copy, onto which the products add. Both rows are loaded at once, the lead channel tile's first; the
            // sweep's products copy them (conv2d_lanes_walk.hpp).
#ifdef TRISC_UNPACK
            if (lanes::bias_rows && u != 0) {
                // The bias rows (conv2d_lanes.hpp): a later group's rows lie packed in the room tile of the slot before
                // its first K tile, a channel tile's two half rows one behind the other.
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
            lanes_walk::sweep_loads(pass_rows, one, K_t, lead, await_weights, weights, await_inputs, load);
        }
#endif
#ifdef TRISC_MATH
        lanes_walk::sweep_products(pass_rows, one, K_t, format);
#endif

        tile_regs_commit();
        tile_regs_wait();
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
        tile_regs_release();
        }
    }
}
