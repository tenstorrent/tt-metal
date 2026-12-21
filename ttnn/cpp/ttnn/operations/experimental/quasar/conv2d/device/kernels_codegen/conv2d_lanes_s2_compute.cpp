// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, regime LANES at stride 2 (the host's conv2d_codegen_lanes_s2.cpp): the engines of a core that holds a shard
// of the input (a source), tile-rows of the output (a holder), or both. conv2d_lanes_s2.hpp has the call, the export,
// the band and the store.
//
// THE PASS (a source; conv2d_s2_pass.hpp). The NEOs copy every even stick of the core's shard, the ones the window
// reads, into the export, a row-major tensor of the input's width. Which of them a position reads is the gather
// hart's to know. When a NEO's packs are written its pack thread stores the launch's READY word, and the cluster's
// once all four NEOs have theirs: the holders' gather harts read that word before they read a row.
//
// THE LOOP (a holder). The LanesPlan's passes (conv2d_lanes_compute.cpp), on the band that the core's gather hart
// fills: the input tile of (tile-row, K tile k) is 32 rows of the band at tile column k, loaded by a tilizing unpack.
// A pass is ONE SWEEP along K, as the LanesPlan's own (conv2d_lanes_walk.hpp: sweep_loads, sweep_products): the
// accumulators lie in DEST in the order the products take them, both bias rows come in one load, a K tile's two
// weight tiles are unpacked once, and nothing is written between two products. Before the pass's first input tile a
// NEO's unpack thread waits for the hart's PROGRESS word to count the pass's row group: the band is then whole for
// it.
//
// LLK direct, each for the lack of a compute-API call: as conv2d_lanes_compute.cpp and conv2d_s2_pass.hpp.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/experimental/matmul_tilize_in0.h"
#include "api/compute/experimental/wait_drained.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_lanes.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_lanes_s2.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_lanes_walk.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_s2_pass.hpp"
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
#include "llk_pack_untilize.h"
#include "risc_common.h"
#endif

constexpr uint32_t ACT_NONE = 0, ACT_RELU = 1;

using lanes::fresh_word;
using lanes::wait_word;

namespace {

// Where the input tiles of one K tile lie for the lanes' walk (conv2d_lanes_walk.hpp), by the pass's tile-row: in
// the band, a row-major tensor on unpacker 1's first descriptor, tile-row i's at `at[i] + c` in tile widths from the
// band's start (at[i] the place of the row's first tile column, c the K tile's channel tile): a tilizing load.
// LLK direct: no compute-API call tilizes a tile at a place of a region of L1 that no dataflow buffer describes.
struct BandInput {
    const uint32_t* at;
    uint32_t c;
    ALWI void load([[maybe_unused]] uint32_t row) const {
#ifdef TRISC_UNPACK
        _llk_unpack_matmul_tilize_in0_load_in0_(
            ckernel::DEFAULT_TENSOR_SHAPE, ckernel::trisc::BFD_ID_UNP1, at[row] + c);
#endif
    }
};

}  // namespace

void kernel_main() {
    constexpr uint32_t C_t = lanes::in_row_tiles;             // the input's channel tiles: a row's width in tiles
    constexpr uint32_t out_row_tiles = lanes::out_row_tiles;  // tiles of a tile-row of the output
    static_assert(!lanes::spread, "no tile-row of this plan is computed on another core");
    static_assert(
        out_row_tiles == lanes::part_tiles * (lanes::part_banks == 1 ? lanes::num_banks * lanes::bank_groups : 1),
        "the output's channel tiles are the banks' groups', or one part's");
    constexpr uint32_t pairs = lanes::part_tiles / lanes_walk::kCols;
    static_assert(pairs >= 1 && pairs * lanes_walk::kCols == lanes::part_tiles, "a part is whole pairs of tiles");
    constexpr uint32_t stream_neos = lanes::neos / lanes::streams;
    static_assert(stream_neos * lanes::streams == lanes::neos, "the streams have as many NEOs each");
    static_assert(lanes::neos == lanes_s2::kNeos, "a READY word a NEO");
    static_assert(
        lanes_walk::kCols == lanes_s2::kPairTiles && lanes_walk::kMostRows == lanes_s2::kMostRows,
        "the gather hart cuts the row groups as the walk does");
    constexpr uint32_t turn_step = stream_neos / pairs;
    static_assert(turn_step >= 1 && turn_step * pairs == stream_neos, "the pairs have as many NEOs each");
    constexpr uint32_t activation = get_arg(args::activation);
    static_assert(activation <= ACT_RELU, "unknown activation code");
    static_assert(!DST_ACCUM_MODE, "a 16-bit accumulator: a pass's are half of DEST at most");
    constexpr DataFormat format = DataFormat::Float16_b;
    static_assert(lanes_s2::tile_rows == s2_pass::kPairRows, "a pair's sticks of one parity are a tile-row of rows");
    // A band row is the input's width in face rows.
    constexpr uint32_t kBandRowFaces = 2 * C_t;
    // A pass is one sweep along K: K tile k is tile column k of the band.
    static_assert(lanes::k_tiles == C_t, "a sweep's K tiles are the band's tile columns");
    // (a sweep's lead channel tile: every NEO has both tiles of its pair for every tile-row of a pass)
    [[maybe_unused]] constexpr uint32_t kLead = lanes_walk::lead_of(false, 0);

    const uint32_t rows = get_arg(args::rows);        // the tile-rows of the output this core computes (0: none)
    const uint32_t in_rows = get_arg(args::in_rows);  // the tile-rows of this core's shard of the input (0: none)
    const uint32_t neo = get_my_thread_id();
    [[maybe_unused]] const uint32_t own_lane = get_arg(args::own_lane);
    [[maybe_unused]] const uint32_t stream = lanes::streams == 1 ? 0 : neo < stream_neos ? own_lane : 1 - own_lane;
    const uint32_t place = neo % stream_neos;
    [[maybe_unused]] const uint32_t j0 = (place % pairs) * lanes_walk::kCols;

#if defined(TRISC_UNPACK) || defined(TRISC_PACK)
    const uint32_t nonce = get_arg(args::nonce);
    const LocalTensorAccessor<uint32_t> store_tensor(tensor::store);
    const uint32_t store = lanes::l1_address(store_tensor);
#endif

    // The engine's set-up for both steps.
#ifdef TRISC_UNPACK
    _llk_unpack_configure_binary_<ckernel::p_unpacr::UNP_A, ckernel::p_unpacr::UNP_B>(format, format);
#endif
#ifdef TRISC_MATH
    _llk_math_pack_sync_init_<DST_SYNC_MODE>();
    _llk_math_srcAB_hw_configure_<DST_ACCUM_MODE>(format, format);
    _configure_alu_cfg_<AluCfgType::DEFAULT, DST_ACCUM_MODE>(format, format);
#endif
#ifdef TRISC_PACK
    _llk_pack_hw_configure_<ckernel::p_pacr::PACK0, DST_ACCUM_MODE>(format, ckernel::ReluConfig::none());
    _llk_pack_dest_init_<ckernel::p_pacr::PACK0, DST_SYNC_MODE>();
#endif

    // --- the pass (a source) ---
    if (in_rows != 0) {
#ifdef TRISC_UNPACK
        s2_pass::init_unpack(lanes::l1_address(LocalTensorAccessor<uint32_t>(tensor::input)), format);
#endif
#ifdef TRISC_MATH
        s2_pass::init_math();
#endif
#ifdef TRISC_PACK
        // The packer on the export.
        s2_pass::init_pack<C_t>(store + lanes_s2::export_at, format);
#endif
        // The units: each pair of tile-rows, each unit of its width.
        s2_pass::units<C_t>(neo, lanes_s2::kNeos, in_rows, 1, 0, lanes_s2::export_rows);
#ifdef TRISC_PACK
        // The NEO's READY word behind pack_wait_drained (everything this thread issued has run, and the packer has
        // written the last of it), then the cluster's once every NEO's is there (each NEO stores it: the same value).
        pack_wait_drained();
        *reinterpret_cast<volatile uint32_t*>(static_cast<uintptr_t>(store + lanes_s2::Words::neo_ready(neo))) =
            lanes_s2::ready_word(nonce);
        for (uint32_t t = 0; t < lanes_s2::kNeos; ++t) {
            while (fresh_word(store + lanes_s2::Words::neo_ready(t)) != lanes_s2::ready_word(nonce)) {
            }
        }
        *reinterpret_cast<volatile uint32_t*>(static_cast<uintptr_t>(store + lanes_s2::Words::ready)) =
            lanes_s2::ready_word(nonce);
#endif
        // Every unpack of the pass is taken before the loop gives the unpacker another row stride.
        unpack_wait_drained();
    }
    if (rows == 0) {
        return;
    }

    // --- the loop ---
    const lanes_s2::RowGroups groups =
        lanes_s2::row_groups(rows, lanes::stream_groups, turn_step, lanes_walk::kMostRows);
#ifdef TRISC_UNPACK
    // Unpacker 1 on the band (and, on its second descriptor, the bias rows); unpacker 0 on the weights.
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1>(
        ckernel::DEFAULT_TENSOR_SHAPE, (store + lanes_s2::band_at) >> 4, static_cast<uint32_t>(format));
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(
        ckernel::DEFAULT_TENSOR_SHAPE, store >> 4, static_cast<uint32_t>(format));
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1_ALT>(
        ckernel::DEFAULT_TENSOR_SHAPE, store >> 4, static_cast<uint32_t>(format));
    _llk_unpack_matmul_tilize_in0_init_(ckernel::DEFAULT_TENSOR_SHAPE, ckernel::DEFAULT_TENSOR_SHAPE, kBandRowFaces);
#endif
#ifdef TRISC_MATH
    _llk_math_matmul_reuse_init_<MATH_FIDELITY>(format, format);
    mm_tilize_in0_block_init();
    _llk_math_matmul_reuse_bcast_rows_init_<DST_ACCUM_MODE>();
#endif
#ifdef TRISC_PACK
    const LocalTensorAccessor<uint32_t> output_tensor(tensor::output);
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(
        ckernel::DEFAULT_TENSOR_SHAPE, lanes::l1_address(output_tensor) >> 4, static_cast<uint32_t>(format));
    _llk_pack_init_(ckernel::trisc::BFD_ID_PACK0, ckernel::DEFAULT_TENSOR_SHAPE);
#endif
    if constexpr (activation == ACT_RELU) {
        pack_relu_config(ReluConfig::zero());  // the ReLU by the packer: every pack of the loop is an output tile
    }

#ifdef TRISC_UNPACK
    uint32_t proven = 0;  // the stream's slots this thread has seen proven whole: slots 0 .. proven - 1
    auto await = [&](uint32_t slot) {
        if (slot >= proven) {
            const uint32_t proof = lanes::usable_mark(slot);
            wait_word(store + lanes::mark_at(stream, proof), lanes::mark_word(nonce, proof));
            proven = slot + 1;
        }
    };
    uint32_t in_band = 0;  // the units this thread has seen whole in the band: units 0 .. in_band - 1
    auto await_band = [&](uint32_t units) {
        while (in_band < units) {
            in_band = lanes_s2::whole_by(nonce, fresh_word(store + lanes_s2::Words::progress));
        }
    };
#endif

    // The NEO's passes: its turns (group u of the stream, row group g), each with its pair of the group's tiles. The
    // lanes deal them a row group every turn_step, and the stream's next group when the row groups are through.
    // Where that gives the NEO the same row groups for every group of the stream (by_rows), it takes them row group
    // by row group instead: the band arrives in the row groups' order and the weights in the stream groups' order,
    // well ahead, so a pass on a row group that is in never waits for tile-rows that are still on their way.
    const bool by_rows = groups.by_rows();
    uint32_t u = 0, g = place / pairs;
    for (;;) {
        if (by_rows) {
            if (g >= groups.count) {
                break;
            }
        } else {
            for (; g >= groups.count && u < lanes::stream_groups; g -= groups.count) {
                ++u;
            }
            if (u >= lanes::stream_groups) {
                break;
            }
        }
        const uint32_t row0 = groups.first(g), pass_rows = groups.height(g);
        const uint32_t pass_u = u;
        [[maybe_unused]] const uint32_t pass_g = g;
        // (the turn after this one)
        if (!by_rows) {
            g += turn_step;
        } else if (++u == lanes::stream_groups) {
            u = 0;
            g += turn_step;
        }
        if (pass_rows == 0) {
            continue;
        }

        tile_regs_acquire();
#ifdef TRISC_UNPACK
        await(lanes::bias_slot(pass_u));
#endif
        // One sweep along K (conv2d_lanes_walk.hpp). Both bias rows in one load, the lead channel tile's first; then
        // the sweep's loads: K tile k's weight tiles once its slot is whole in the store, and its input tiles, tile
        // column k of the band's rows of the pass's tile-rows, once the hart has counted the pass's row group (the
        // row groups are the band's units, in their order). The math thread copies the bias rows and issues the
        // products.
#ifdef TRISC_UNPACK
        _llk_unpack_matmul_tilize_in0_load_bcast_rows_<DST_ACCUM_MODE>(
            ckernel::trisc::BFD_ID_UNP1_ALT,
            lanes::tile_at(stream, lanes::bias_slot(pass_u), j0 + kLead),
            lanes::tile_at(stream, lanes::bias_slot(pass_u), j0 + (kLead ^ 1)));
        _llk_unpack_matmul_tilize_in0_bcast_row_done_();
        // Tile-row i's first tile column, in tile widths from the band's start.
        uint32_t at[lanes_walk::kMostRows];
        for (uint32_t i = 0; i < pass_rows; ++i) {
            at[i] = (row0 + i) * lanes_s2::tile_rows * C_t;
        }
        const uint32_t pass_units = pass_g + 1;
        const auto await_weights = [&](uint32_t k)
                                       __attribute__((always_inline)) { await(lanes::part_slot(pass_u, k)); };
        const auto weights = [&](uint32_t k) __attribute__((always_inline)) {
            return lanes::tile_at(stream, lanes::part_slot(pass_u, k), j0);
        };
        const auto await_inputs = [&]([[maybe_unused]] uint32_t k)
                                      __attribute__((always_inline)) { await_band(pass_units); };
        const auto load = [&](uint32_t k, uint32_t i) __attribute__((always_inline)) { BandInput{at, k}.load(i); };
        lanes_walk::sweep_loads(pass_rows, false, lanes::k_tiles, kLead, await_weights, weights, await_inputs, load);
#endif
#ifdef TRISC_MATH
        lanes_walk::sweep_products(pass_rows, false, lanes::k_tiles, format);
#endif

        tile_regs_commit();
        tile_regs_wait();
#ifdef TRISC_PACK
        // Accumulator (tile-row i of the pass, its channel tile d) is output tile (row0 + i, the channel tile of the
        // group's tile j0 + d) of the shard; in DEST a sweep's accumulators lie in the order of its products.
        for (uint32_t i = 0; i < pass_rows; ++i) {
            for (uint32_t d = 0; d < lanes_walk::kCols; ++d) {
                _llk_pack_(
                    lanes_walk::dest_tile(i, d, kLead),
                    (row0 + i) * out_row_tiles + lanes::channel_tile(stream, pass_u, j0 + d),
                    ckernel::DEFAULT_TENSOR_SHAPE);
            }
        }
#endif
        tile_regs_release();
    }
}
