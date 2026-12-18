// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, regime COLUMNS at stride 2 (conv2d_columns_s2.hpp): the engines of a core.
//
// THE PASS (a holder: a core with a shard of the input, `in_rows` its tile-rows). Before anything else the NEOs copy
// the even sticks of the shard row-major into the twin (conv2d_s2_pass.hpp: strided unpacks by a fixed stream, a
// register-to-DEST copy, an untilizing pack; the input is only read). Each NEO's pack thread then says so
// (columns::twin_written), also a NEO that had no unit of the pass.
//
// THE SWEEPS (`part` names the core's part of the output's tile-rows). NEO t takes its tile-rows of the part
// (consecutive ones, columns_s2::neo_rows) on a pair of the column's channel tiles at a time: rows x 2 accumulators in
// DEST, each started from its channel tile's bias row and summed over K in ascending order in one pass, a SWEEP; the
// column's pairs take as many sweeps, each on its own group of the stream. K tile k is the input's channel tile k: its
// tile of a tile-row is tilized by the unpacker straight from the core's band, 32 consecutive sticks from the
// tile-row's first one on, k tiles into the stick; its weight tiles are the stream's slot of K tile k. The walk is
// LANES' (conv2d_lanes_walk.hpp) with the band as the input's place. The unpack thread waits for the band
// (columns::Signal::band_ready) before its first input tile and for each slot's proof before the slot's loads
// (conv2d_lanes.hpp). A sweep's accumulators are packed in tile layout, with the ReLU by the packer where the call
// has one, into the staging, and the NEO's pack thread counts the sweep as packed once the packer has run it
// (lanes::Signal::packed: the sweeps packed so far): the output's shards' cores bring the tiles home from there.
//
// LLK direct, each for the lack of a compute-API call that works on a region of L1 without a dataflow buffer: as
// conv2d_columns_compute.cpp and conv2d_s2_pass.hpp.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_columns_s2.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_lanes_walk.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_s2_pass.hpp"
#ifdef TRISC_UNPACK
#include "ckernel_buf_desc.h"
#include "llk_unpack_common.h"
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

namespace {

// Where the input tiles of one K tile lie, by the NEO's accumulator row: in the core's band, on unpacker 1's first
// descriptor, row i's tile tilized from L1 row row0 + i * pitch on (rows one tile wide).
// LLK direct: no compute-API call tilizes a tile at a place of a region of L1 that no dataflow buffer describes.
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
    constexpr uint32_t neos = columns::neos;
    constexpr uint32_t activation = get_arg(args::activation);
    static_assert(activation <= ACT_RELU, "unknown activation code");
    static_assert(!DST_ACCUM_MODE, "16-bit tiles through a 16-bit DEST; a pass's accumulators are half of it at most");
    static_assert(lanes_walk::kCols == columns_s2::sweep_tiles, "a NEO's channel tiles of a sweep are a pair");
    static_assert(lanes_walk::kMostRows == columns_s2::neo_most_rows, "the walk's most tile-rows");
    static_assert(K_t == C_in_t, "a sweep takes every K tile once: the input's channel tiles");
    constexpr DataFormat format = DataFormat::Float16_b;

    const uint32_t neo = get_my_thread_id();
    const uint32_t in_rows = get_arg(args::in_rows);  // the tile-rows of this core's shard of the input (0: none)
    const uint32_t part = get_arg(args::part);        // the core's part of the output's tile-rows
    [[maybe_unused]] const uint32_t nonce = get_arg(args::nonce);
    [[maybe_unused]] const LocalTensorAccessor<uint32_t> store_tensor(tensor::store);
    [[maybe_unused]] const uint32_t store = lanes::l1_address(store_tensor);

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

    // --- the pass ---
    if (in_rows != 0) {
#ifdef TRISC_UNPACK
        s2_pass::init_unpack(lanes::l1_address(LocalTensorAccessor<uint32_t>(tensor::input)), format);
#endif
#ifdef TRISC_MATH
        s2_pass::init_math();
#endif
#ifdef TRISC_PACK
        s2_pass::init_pack<C_in_t>(store + columns::twin_tile * columns::tile_bytes, format);
#endif
        // One export, the even sticks, from the twin's first stick on.
        s2_pass::units<C_in_t>(neo, neos, in_rows, 1, 0, columns_s2::twin_sticks);
#ifdef TRISC_PACK
        // LLK direct, missing: a kernel-visible "the packer has written what this thread's engine packed".
        columns::twin_written(store, neo, nonce);
#endif
#ifdef TRISC_UNPACK
        // Every unpack of the pass is issued before the sweeps give the unpacker another row stride.
        ckernel::tensix_sync();
#endif
    }

    // --- the sweeps ---
    const uint32_t part_rows = columns_s2::part_rows(part);
    const uint32_t rows = columns_s2::neo_rows(part_rows, neo);   // the NEO's tile-rows of the part,
    const uint32_t row0 = columns_s2::neo_first(part_rows, neo);  // from this one of the part on
    [[maybe_unused]] constexpr uint32_t stream = 0;

#ifdef TRISC_UNPACK
    // Unpacker 1 tilizes the input tiles from the band, a stick's pitch from row to row, and loads the bias rows on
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
    for (uint32_t u = 0; u < columns_s2::sweeps; ++u) {
        if (rows != 0) {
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
            // The band, whole: every stick the input tiles read.
            columns::wait_band(store, nonce);
#endif
            // A tile-row's first stick lies 32 sticks a tile-row into the band; in L1 rows one tile wide a stick is
            // C_in_t of them.
            constexpr uint32_t row_pitch = columns_s2::kTile * C_in_t;
            for (uint32_t k = 0; k < K_t; ++k) {
#ifdef TRISC_UNPACK
                await(lanes::part_slot(u, k));
#endif
                lanes_walk::k_step_in(
                    rows,
                    k,
                    BandInput{row0 * row_pitch + k, row_pitch},
                    lanes::tile_at(stream, lanes::part_slot(u, k), 0));
            }

            tile_regs_commit();
            tile_regs_wait();
#ifdef TRISC_PACK
            // Accumulator (tile-row i of the NEO, tile d of the sweep's pair) is the staging's tile (row0 + i, the
            // pair's tile d of the column's).
            for (uint32_t i = 0; i < rows; ++i) {
                for (uint32_t d = 0; d < lanes_walk::kCols; ++d) {
                    _llk_pack_(
                        i * lanes_walk::kCols + d,
                        columns::stage_tile + (row0 + i) * columns_s2::column_tiles + u * columns_s2::sweep_tiles + d,
                        ckernel::DEFAULT_TENSOR_SHAPE);
                }
            }
#endif
            tile_regs_release();
        }
#ifdef TRISC_PACK
        // The sweep's tiles are in the staging once its packs have run and the packer is idle: then the NEO's field
        // counts it (a NEO without tile-rows counts every sweep at once: the readers wait for every NEO).
        conv2d_l1::wait_packed();
        *reinterpret_cast<volatile uint16_t*>(static_cast<uintptr_t>(store + lanes::packed_at(neo))) =
            static_cast<uint16_t>(lanes::packed_field(nonce, u + 1));
#endif
    }
}
