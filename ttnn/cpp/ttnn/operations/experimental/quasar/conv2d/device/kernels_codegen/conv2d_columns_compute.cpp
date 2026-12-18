// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, regime COLUMNS (conv2d_columns.hpp): the engines of a core.
//
// THE TWIN PASS (a holder: a core with a shard of the input, `twin_rows` its tile-rows). Before anything else NEO t
// copies its tiles of the shard's tile-row, the tile-row's tiles neos apart in blocks of twin_block, row-major into
// the twin: the math thread lends its DEST section to the unpacker, which unpacks the tiles straight into it; the
// loan's return waits for those writes; the packer packs the section untilized as the NEO's block of the twin's 32
// sticks. The input is only read. The NEO's pack thread then says so (columns::twin_written, conv2d_columns_store.hpp).
// No dataflow buffer takes part: the descriptors are programmed on the shard and on the store by their addresses.
// At stride 2 the pass is conv2d_s2_pass.hpp's with two exports: the NEOs copy the shard's even sticks and its odd
// ones into the twin's two halves, a unit of register fills at a time.
//
// THE SWEEPS (`part` names the core's part of the padded tile-rows). NEO t takes its tile-rows of the part
// (consecutive ones, columns::neo_rows) on a pair of the column's channel tiles at a time: rows x 2 accumulators in
// DEST, each started from its channel tile's bias row and summed over K in ascending order in one pass, a SWEEP; a
// column of more than a pair takes as many sweeps, each on its own group of the stream. K tile k = (tap (a, b), tile
// column c of the input): its window tile of a tile-row is tilized by the unpacker straight from the core's band, 32
// consecutive sticks from the tile-row's first one + the tap's offset on, c tiles into the stick; its weight tiles are
// the stream's slot of K tile k. The walk is LANES' (conv2d_lanes_walk.hpp) with the band as the input's place. The
// unpack thread waits for the band (columns::Signal::band_ready) before its first window tile, or at stride 2,
// where a tap reads one of four bands that come in one after the other, for the blocks of the tap's band before the
// tap's first tile (columns::wait_blocks); and for each slot's proof before the slot's loads (conv2d_lanes.hpp).
// The accumulators are packed in tile layout, with the ReLU by the packer, into the staging, and the NEO's pack thread
// counts them as packed once the packer has run them: the movers of the output's shards' cores then read the real rows
// home (conv2d_columns_move.cpp).
//
// LLK direct, each for the lack of a compute-API call that works on a region of L1 without a dataflow buffer: the
// formats and buffer descriptors of both unpackers and the packer, the unpack to DEST and its loan, the untilizing
// pack, the product's set-up, the bias broadcast, the loads, the packs, the wait for the packer.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_columns.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_lanes_walk.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_s2_pass.hpp"
#ifdef TRISC_UNPACK
#include "ckernel_buf_desc.h"
#include "llk_unpack_common.h"
#include "llk_unpack_unary_operand_to_dest.h"
#endif
#ifdef TRISC_MATH
#include "llk_math_common.h"
#endif
#ifdef TRISC_PACK
#include "ckernel_buf_desc.h"
#include "llk_pack.h"
#include "llk_pack_common.h"
#include "llk_pack_untilize.h"
#endif

constexpr uint32_t ACT_NONE = 0, ACT_RELU = 1;

namespace {

// Where the window tiles of one K tile lie, by the NEO's accumulator row: in the core's band, on unpacker 1's first
// descriptor, row i's tile tilized from L1 row row0 + i * pitch on (rows one tile wide).
struct BandInput {
    uint32_t row0, pitch;
    ALWI void load([[maybe_unused]] uint32_t row) const {
#ifdef TRISC_UNPACK
        _llk_unpack_matmul_tilize_in0_load_in0_(
            ckernel::DEFAULT_TENSOR_SHAPE, ckernel::trisc::BFD_ID_UNP1, row0 + row * pitch);
#endif
    }
};

}  // namespace

void kernel_main() {
    constexpr uint32_t K_t = lanes::k_tiles;
    constexpr uint32_t C_in_t = columns::stick_tiles;
    constexpr uint32_t window = conv2d_columns::kWindow;
    constexpr uint32_t neos = columns::neos;
    constexpr uint32_t activation = get_arg(args::activation);
    static_assert(activation <= ACT_RELU, "unknown activation code");
    static_assert(!DST_ACCUM_MODE, "16-bit tiles through a 16-bit DEST; a pass's accumulators are half of it at most");
    static_assert(lanes_walk::kCols == columns::sweep_tiles, "a NEO's channel tiles of a sweep are a pair");
    static_assert(lanes_walk::kMostRows == columns::neo_most_rows, "the walk's most tile-rows");
    // The twin pass at stride 1: a NEO's tiles of the tile-row are one DEST section at most.
    constexpr uint32_t twin_block = C_in_t / neos;
    static_assert(
        columns::stride != 1 || twin_block * neos == C_in_t, "the NEOs take as many tiles of a tile-row each");
    static_assert(
        columns::stride != 1 || twin_block <= lanes_walk::kMostRows * lanes_walk::kCols,
        "a NEO's tiles of the twin: one section");
    constexpr DataFormat format = DataFormat::Float16_b;

    const uint32_t neo = get_my_thread_id();
    const uint32_t twin_rows = get_arg(args::twin_rows);  // the tile-rows of the input the core holds (0: none)
    const uint32_t part = get_arg(args::part);            // the core's part of the padded tile-rows
    [[maybe_unused]] const uint32_t nonce = get_arg(args::nonce);
    [[maybe_unused]] const LocalTensorAccessor<uint32_t> store_tensor(tensor::store);
    [[maybe_unused]] const uint32_t store = lanes::l1_address(store_tensor);

#ifdef TRISC_MATH
    _llk_math_pack_sync_init_<DST_SYNC_MODE>();
#endif
#ifdef TRISC_PACK
    _llk_pack_hw_configure_<ckernel::p_pacr::PACK0, DST_ACCUM_MODE>(format, ckernel::ReluConfig::none());
    _llk_pack_dest_init_<ckernel::p_pacr::PACK0, DST_SYNC_MODE>();
#endif
#ifdef TRISC_UNPACK
    _llk_unpack_configure_binary_<ckernel::p_unpacr::UNP_A, ckernel::p_unpacr::UNP_B>(format, format);
#endif

    // --- the twin pass ---
    if constexpr (columns::stride == 2) {
#ifdef TRISC_MATH
        // (the pass's copy goes through the source register: its configuration, which the sweeps keep)
        _llk_math_srcAB_hw_configure_<DST_ACCUM_MODE>(format, format);
        _configure_alu_cfg_<AluCfgType::DEFAULT, DST_ACCUM_MODE>(format, format);
#endif
        if (twin_rows != 0) {
#ifdef TRISC_UNPACK
            s2_pass::init_unpack(lanes::l1_address(LocalTensorAccessor<uint32_t>(tensor::input)), format);
#endif
#ifdef TRISC_MATH
            s2_pass::init_math();
#endif
#ifdef TRISC_PACK
            s2_pass::init_pack<C_in_t>(store + columns::twin_tile * columns::tile_bytes, format);
#endif
            // Two exports: the even sticks from the twin's first stick on, the odd ones behind them.
            s2_pass::units<C_in_t>(neo, neos, twin_rows, 2, 0, columns::export_sticks);
#ifdef TRISC_PACK
            // LLK direct, missing: a kernel-visible "the packer has written what this thread's engine packed".
            columns::twin_written(store, neo, nonce);
#endif
#ifdef TRISC_UNPACK
            // Every unpack of the pass is issued before the sweeps give the unpacker another row stride.
            ckernel::tensix_sync();
#endif
        }
    } else if (twin_rows != 0) {
#ifdef TRISC_UNPACK
        const LocalTensorAccessor<uint32_t> input_tensor(tensor::input);
        // LLK direct, missing: an unpack straight to DEST from an L1 region that is no dataflow buffer.
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(
            ckernel::DEFAULT_TENSOR_SHAPE, lanes::l1_address(input_tensor) >> 4, static_cast<uint32_t>(format));
        _llk_unpack_dest_init_();
        _llk_unpack_unary_operand_to_dest_init_(ckernel::trisc::BFD_ID_UNP0);
#endif
#ifdef TRISC_PACK
        // LLK direct, missing: an untilizing pack of a block of a row of tiles into an L1 region with no buffer.
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(
            ckernel::DEFAULT_TENSOR_SHAPE,
            (store + columns::twin_tile * columns::tile_bytes) >> 4,
            static_cast<uint32_t>(format));
        _llk_pack_untilize_init_<C_in_t, twin_block>(ckernel::trisc::BFD_ID_PACK0, ckernel::DEFAULT_TENSOR_SHAPE);
#endif
        tile_regs_acquire();
        _llk_tile_regs_borrow_<ckernel::DstClient::MATH, ckernel::DstClient::UNPACK>();
#ifdef TRISC_UNPACK
        for (uint32_t c = 0; c < twin_block; ++c) {
            _llk_unpack_unary_operand_to_dest_tile_(neo * twin_block + c, c);
        }
#endif
        _llk_tile_regs_return_<ckernel::DstClient::MATH, ckernel::DstClient::UNPACK>();
        tile_regs_commit();
        tile_regs_wait();
#ifdef TRISC_PACK
        // The NEO's block of the twin's one row of tiles: its first tile, in rows one tile wide.
        _llk_pack_untilize_(0, neo * twin_block, ckernel::DEFAULT_TENSOR_SHAPE);
#endif
        tile_regs_release();
#ifdef TRISC_PACK
        // LLK direct, missing: a kernel-visible "the packer has written what this thread's engine packed".
        columns::twin_written(store, neo, nonce);
#endif
    }

    // --- the sweep ---
    const uint32_t part_rows = conv2d_columns::dealt_count(columns::grid.tile_rows(), columns::parts, part);
    const uint32_t rows = columns::neo_rows(part_rows, neo);   // the NEO's tile-rows of the part,
    const uint32_t row0 = columns::neo_first(part_rows, neo);  // from this one of the part on
    [[maybe_unused]] constexpr uint32_t stream = 0;

#ifdef TRISC_UNPACK
    // Unpacker 1 tilizes the window tiles from the band, a stick's pitch from row to row, and loads the bias rows on
    // its second descriptor; unpacker 0 loads the weight tiles. Both of those from the stream's slots in the store.
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1>(
        ckernel::DEFAULT_TENSOR_SHAPE,
        (store + columns::band_tile * columns::tile_bytes) >> 4,
        static_cast<uint32_t>(format));
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(
        ckernel::DEFAULT_TENSOR_SHAPE, store >> 4, static_cast<uint32_t>(format));
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1_ALT>(
        ckernel::DEFAULT_TENSOR_SHAPE, store >> 4, static_cast<uint32_t>(format));
    _llk_unpack_matmul_tilize_in0_init_(
        ckernel::DEFAULT_TENSOR_SHAPE,
        ckernel::DEFAULT_TENSOR_SHAPE,
        C_in_t * ckernel::DEFAULT_TENSOR_SHAPE.num_faces_c_dim);
#endif
#ifdef TRISC_MATH
    if constexpr (columns::stride == 1) {
        _llk_math_srcAB_hw_configure_<DST_ACCUM_MODE>(format, format);
        _configure_alu_cfg_<AluCfgType::DEFAULT, DST_ACCUM_MODE>(format, format);
    }
    _llk_math_matmul_reuse_init_<MATH_FIDELITY>(format, format);
    _llk_math_matmul_reuse_bcast_row_init_<DST_ACCUM_MODE>();
#endif
#ifdef TRISC_PACK
    // Every pack from here on is an output tile into the staging: tile indices from the store's start.
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(
        ckernel::DEFAULT_TENSOR_SHAPE, store >> 4, static_cast<uint32_t>(format));
    _llk_pack_init_(ckernel::trisc::BFD_ID_PACK0, ckernel::DEFAULT_TENSOR_SHAPE);
#endif
    if constexpr (activation == ACT_RELU) {
        pack_relu_config(ReluConfig::zero());  // the ReLU by the packer
    }

    if (rows != 0) {
#ifdef TRISC_UNPACK
        uint32_t proven = 0;  // the stream's slots this thread has seen proven whole: slots 0 .. proven - 1
        // Holds the thread until `slot` of the stream is whole in the store.
        auto await = [&](uint32_t slot) {
            if (slot >= proven) {
                const uint32_t proof = lanes::usable_mark(slot);
                lanes::wait_word(store + lanes::mark_at(stream, proof), lanes::mark_word(nonce, proof));
                proven = slot + 1;
            }
        };
#endif
        // A sweep along K for each pair of the column's channel tiles, following the pair's group of the stream.
        for (uint32_t u = 0; u < columns::sweeps; ++u) {
            tile_regs_acquire();
            // The bias row of each channel tile, broadcast down the 32 rows of its accumulators of every tile-row: an
            // exact copy, onto which the products add.
#ifdef TRISC_UNPACK
            await(lanes::bias_slot(u));
#endif
            for (uint32_t d = 0; d < lanes_walk::kCols; ++d) {
#ifdef TRISC_UNPACK
                _llk_unpack_matmul_tilize_in0_load_bcast_row_<DST_ACCUM_MODE>(
                    ckernel::trisc::BFD_ID_UNP1_ALT, lanes::tile_at(stream, lanes::bias_slot(u), d));
#endif
#ifdef TRISC_MATH
                _llk_math_matmul_reuse_bcast_row_<DST_ACCUM_MODE>(d, lanes_walk::kCols, rows);
#endif
            }
#ifdef TRISC_UNPACK
            _llk_unpack_matmul_tilize_in0_bcast_row_done_();
            if constexpr (columns::stride == 1) {
                // The band, whole: every stick the window tiles read.
                columns::wait_band(store, nonce);
            }
            [[maybe_unused]] uint32_t whole = 0;  // the band region's blocks this thread has seen whole
#endif
            // A tile-row's first stick lies 32 sticks a tile-row into its band, a tap's stick its offset from there
            // (columns::tap_first); in L1 rows one tile wide a stick is C_in_t of them.
            constexpr uint32_t row_pitch = conv2d_columns::kTile * C_in_t;
            uint32_t k = 0;
            for (uint32_t a = 0; a < window; ++a) {
                for (uint32_t b = 0; b < window; ++b) {
                    // The turn's tap: the weight's (a, b), or where the stream brings the taps of a band together
                    // (lanes::tap_at, stride 2: the bands come in one after the other) the stream's.
                    uint32_t tap_a = a, tap_b = b;
                    if constexpr (lanes::tap_tiles != 0) {
                        tap_a = lanes::tap_at(a * window + b) / window;
                        tap_b = lanes::tap_at(a * window + b) % window;
                    }
                    const uint32_t tap_row = row0 * row_pitch + columns::tap_first(tap_a, tap_b) * C_in_t;
#ifdef TRISC_UNPACK
                    if constexpr (columns::stride == 2) {
                        // The tap's band, whole: its blocks and those before them.
                        if (whole < columns::tap_blocks(tap_a, tap_b)) {
                            whole = columns::wait_blocks(store, nonce, columns::tap_blocks(tap_a, tap_b));
                        }
                    }
#endif
                    for (uint32_t c = 0; c < C_in_t; ++c, ++k) {
#ifdef TRISC_UNPACK
                        await(lanes::part_slot(u, k));
#endif
                        lanes_walk::k_step_in(
                            rows,
                            k,
                            BandInput{tap_row + c, row_pitch},
                            lanes::tile_at(stream, lanes::part_slot(u, k), 0));
                    }
                }
            }
            static_assert(K_t == window * window * C_in_t, "a sweep takes every K tile once");

            tile_regs_commit();
            tile_regs_wait();
#ifdef TRISC_PACK
            // Accumulator (tile-row i of the NEO, tile d of the sweep's pair) is the staging's tile (row0 + i, the
            // pair's tile d of the column's).
            for (uint32_t i = 0; i < rows; ++i) {
                for (uint32_t d = 0; d < lanes_walk::kCols; ++d) {
                    _llk_pack_(
                        i * lanes_walk::kCols + d,
                        columns::stage_tile + (row0 + i) * columns::column_tiles + u * columns::sweep_tiles + d,
                        ckernel::DEFAULT_TENSOR_SHAPE);
                }
            }
#endif
            tile_regs_release();
        }
    }
#ifdef TRISC_PACK
    // The NEO's tiles are in the staging once its packs have run and the packer is idle: then its field says so (a
    // NEO without tile-rows says so at once: the movers wait for every NEO).
    conv2d_l1::wait_packed();
    *reinterpret_cast<volatile uint16_t*>(static_cast<uintptr_t>(store + lanes::packed_at(neo))) =
        static_cast<uint16_t>(lanes::packed_field(nonce, 1));
#endif
}
