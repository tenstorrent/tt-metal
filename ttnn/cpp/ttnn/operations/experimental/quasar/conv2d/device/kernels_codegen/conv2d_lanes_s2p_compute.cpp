// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, regime LANES at stride 2, a 3x3 window computed where the input lies (conv2d_lanes_s2p.hpp
// has the call, the padded grid, the bands and the store): the engines of a core of the program.
//
// THE FIRST PASS (a core with a shard of the input; conv2d_s2_pass.hpp). The NEOs copy every stick of the shard into
// the two exports, row-major. The last NEO of a core that computes (no NEO has fewer units of the pass) also packs the
// zero block: sections of DEST that nothing was written to, which a section's release leaves zero. Each NEO's pack
// thread then stores its ready1 word.
//
// THE SECOND PASS (a core that computes). When all four ready1 words are there, the NEO writes its tile columns of
// every band (tile column c of the bands: NEO c % 4), band after band, the halo and every tile-row: for each half of
// the register, 16 sticks, two strided unpacks of 8 export rows for each half of the 32 channels, from the first
// export row of the half's band row on where the row has a stick in the core's own shard (the sticks of it that lie
// in another shard come out as what lies about the exports, and the hart reads them over), from the zero block where
// it has none or is a row of zeros; for a band of odd columns a row of the zero block over the last pad stick of each
// band row; the register copied to DEST; DEST packed untilized, one tile wide, at the band tile's place. After a
// band's last tile the pack thread counts the band in the NEO's ready2 word, once the packer has run it.
//
// THE SWEEPS (a core that computes). The LanesPlan's passes (conv2d_lanes_compute.cpp) on the core's padded grid: a
// NEO takes a pair of a part's channel tiles over a row group of up to four tile-rows, each accumulator started from
// its channel tile's bias row and summed over K in one sweep (conv2d_lanes_walk.hpp). The input tile of (tile-row,
// K tile (tap, channel tile c)) is 32 sticks of the tap's band, the tap's sticks back from the tile-row's own, at tile
// column c: one tilizing unpack, its place the unpacker's offset (the K tile's place of the pass's first tile-row,
// written once a K tile) and the source's face counter (the tile-row of the pass). Before a K tile's loads the unpack
// thread waits for the hart's count of whole bands to have the tap's band, and before a slot's loads for the slot's
// proof (conv2d_lanes.hpp). A sweep's accumulators are packed untilized into the staging, with the ReLU by the
// packer, and counted once the packer has run them (lanes::Signal::packed).
//
// THE TILIZE (a core with a shard of the output). The core's hart counts the tile-rows of the home buffer that are
// whole, in the order they become so, which it writes beside the count. A NEO takes them in that order, each when
// the count has it: its tile columns of the tile-row (tile column n: NEO n % 4), tilized into the output's shard.
//
// LLK direct, each for the lack of a compute-API call: as conv2d_lanes_compute.cpp and conv2d_s2_pass.hpp, and
//   - strided unpacks of 8 rows of a row-major region and a row unpack into the same register before it is handed
//     over (no compute-API call lays rows out in a register);
//   - a tilizing unpack placed by the source's face counter (the compute API's writes the offset register a load);
//   - an untilizing pack of one DEST tile at a tile column of a row-major region with no dataflow buffer.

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
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_lanes_s2p.hpp"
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

namespace {

#ifdef TRISC_PACK
// (the pack thread) Stores the word at `addr` once the packer has written what the thread issued.
ALWI void store_when_packed(uint32_t addr, uint32_t word) {
    pack_wait_drained();
    *reinterpret_cast<volatile uint32_t*>(static_cast<uintptr_t>(addr)) = word;
}
#endif

#ifdef TRISC_UNPACK
// SrcB's next 8 rows of 16 values <- 8 rows of the region on unpacker 1's first descriptor, the row stride apart, from
// the source counter on; with `hand_over` the register is handed to the math thread behind it.
// LLK direct: no compute-API call unpacks rows of a row-major region side by side into a register.
template <bool hand_over>
ALWI void eight_rows() {
    TTI_UNPACR1_STRIDE(
        8 /*Src_Reg_Y_Cntr_Incr*/,
        0 /*L1_Tile_Idx_or_Tile_Idx_Inc*/,
        0 /*Tile_Idx_Inc*/,
        0 /*Row_Mask_Reg_Sel*/,
        0 /*L1_16datums_Row_Index*/,
        ckernel::trisc::BFD_ID_UNP1,
        hand_over ? 1 : 0 /*SetDatValid*/);
}
// Half of the register, 16 sticks of both halves of the 32 channels, <- 16 consecutive rows of the exports' region
// from row `row16` on (counted in rows of 16 values from the region's start, at the tile column's first half): the
// first half of the channels, then the second. `row_faces`: a row's width in rows of 16 values.
template <uint32_t row_faces, bool hand_over>
ALWI void half_of_register(uint32_t row16) {
    constexpr int32_t eight = static_cast<int32_t>(8 * row_faces);
    TT_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, ckernel::p_unpacr::UNP_B, row16);
    eight_rows<false>();
    s2_pass::move_source<eight>();
    eight_rows<false>();
    s2_pass::move_source<1 - eight>();
    eight_rows<false>();
    s2_pass::move_source<eight>();
    eight_rows<hand_over>();
}
// A row of zeros over stick 15 of `half` of the register, both halves of the channels, from the first row of tile
// `zero_tile` on unpacker 1's second descriptor; the register's row counter is put back to its first row before it
// (the strided unpacks walked it), and with `hand_over` the register is handed over behind the second row.
// LLK direct: no compute-API call writes one row of a register that other unpacks filled.
template <bool hand_over>
ALWI void zero_last_stick(uint32_t half, uint32_t zero_tile) {
    constexpr uint32_t kLastRow = 15;
    TTI_SET_DST_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_FACE_ROW_SEL, ckernel::p_unpacr::UNP_B, 0 /*Value*/);
    TT_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, ckernel::p_unpacr::UNP_B, zero_tile);
    TT_UNPACR1_ROW(
        kLastRow /*Dst_Row_Idx*/,
        0 /*Src_Row_Idx*/,
        2 * half /*Dst_Face_Idx*/,
        0 /*Src_Face_Idx*/,
        0 /*Dst_Tile_Offset_Idx_Inc*/,
        0 /*Src_Tile_Offset_Idx_Inc*/,
        ckernel::trisc::BFD_ID_UNP1_ALT,
        0 /*SetDatValid*/);
    TT_UNPACR1_ROW(
        kLastRow /*Dst_Row_Idx*/,
        0 /*Src_Row_Idx*/,
        2 * half + 1 /*Dst_Face_Idx*/,
        0 /*Src_Face_Idx*/,
        0 /*Dst_Tile_Offset_Idx_Inc*/,
        0 /*Src_Tile_Offset_Idx_Inc*/,
        ckernel::trisc::BFD_ID_UNP1_ALT,
        hand_over ? 1 : 0 /*SetDatValid*/);
}
#endif

}  // namespace

void kernel_main() {
    constexpr uint32_t C_t = lanes_s2p::in_tiles;   // the input's channel tiles: a stick's width in tiles
    constexpr uint32_t N_t = lanes_s2p::out_tiles;  // the output's channel tiles
    constexpr uint32_t K_t = lanes::k_tiles;
    constexpr uint32_t kNeos = lanes_s2p::kNeos;
    constexpr uint32_t kTile = lanes_s2p::kTile;
    static_assert(!lanes::spread, "no tile-row of this plan is the lanes' spread's");
    static_assert(
        N_t == lanes::part_tiles * (lanes::part_banks == 1 ? lanes::num_banks * lanes::bank_groups : 1),
        "the output's channel tiles are the banks' groups', or one part's");
    static_assert(
        lanes_walk::kCols == lanes_s2p::kPairTiles && lanes_walk::kMostRows == lanes_s2p::kMostRows,
        "the row groups are the walk's");
    constexpr uint32_t pairs = lanes_s2p::pairs;
    constexpr uint32_t stream_neos = lanes_s2p::stream_neos;
    constexpr uint32_t turn_step = lanes_s2p::turn_step;
    constexpr uint32_t activation = get_arg(args::activation);
    static_assert(activation <= ACT_RELU, "unknown activation code");
    static_assert(!DST_ACCUM_MODE, "a 16-bit accumulator: a pass's are half of DEST at most");
    constexpr DataFormat format = DataFormat::Float16_b;
    // The first pass's units, and a row's width in rows of 16 values (the exports', the bands').
    constexpr uint32_t unit_tiles = s2_pass::unit_tiles(C_t);
    constexpr uint32_t pair_units = s2_pass::pair_units(C_t);
    constexpr uint32_t kRowFaces = 2 * C_t;
    static_assert(kTile == s2_pass::kPairRows, "a pair's sticks of one parity are a tile-row of rows");
    // A fill of the second pass is one DEST tile; a section of DEST holds so many.
    constexpr uint32_t kSection = s2_pass::kDestTiles;

    const uint32_t rows = get_arg(args::rows);            // the padded rows this core computes (0: none)
    const uint32_t in_rows = get_arg(args::in_rows);      // the tile-rows of its shard of the input (0: none)
    const uint32_t home_rows = get_arg(args::home_rows);  // the tile-rows of its shard of the output (0: none)
    const uint32_t neo = get_my_thread_id();
    [[maybe_unused]] const uint32_t own_lane = get_arg(args::own_lane);
    [[maybe_unused]] const uint32_t stream = lanes::streams == 1 ? 0 : neo < stream_neos ? own_lane : 1 - own_lane;
    const uint32_t place = neo % stream_neos;
    [[maybe_unused]] const uint32_t j0 = (place % pairs) * lanes_walk::kCols;

    [[maybe_unused]] const uint32_t nonce = get_arg(args::nonce);
    [[maybe_unused]] const LocalTensorAccessor<uint32_t> store_tensor(tensor::store);
    [[maybe_unused]] const uint32_t store = lanes::l1_address(store_tensor);
    [[maybe_unused]] const uint32_t done = lanes::count_word(nonce, 1);

    // The engine's set-up for every step.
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

    // --- the first pass (a core with a shard), and the zero block (a core that computes) ---
    if (in_rows != 0 || rows != 0) {
#ifdef TRISC_UNPACK
        if (in_rows != 0) {
            s2_pass::init_unpack(lanes::l1_address(LocalTensorAccessor<uint32_t>(tensor::input)), format);
        }
#endif
#ifdef TRISC_MATH
        s2_pass::init_math();
#endif
#ifdef TRISC_PACK
        // The packer on the exports and the zero block behind them.
        s2_pass::init_pack<C_t>(store + lanes_s2p::export_at, format);
#endif
        if (rows != 0 && neo == kNeos - 1) {
            // The zero block: sections of DEST that nothing is written to. A section's release leaves its half of
            // DEST zero, so two sections first, one for each half, and then one for each unit of the rows' width.
            for (uint32_t section = 0; section < 2 + pair_units; ++section) {
                tile_regs_acquire();
                tile_regs_commit();
                tile_regs_wait();
#ifdef TRISC_PACK
                if (section >= 2) {
                    _llk_pack_untilize_(
                        0,
                        2 * lanes_s2p::export_rows * C_t + (section - 2) * unit_tiles,
                        ckernel::DEFAULT_TENSOR_SHAPE);
                }
#endif
                tile_regs_release();
            }
        }
        // Both exports: the even sticks from the region's first row on, the odd ones behind them.
        s2_pass::units<C_t>(neo, kNeos, in_rows, 2, 0, lanes_s2p::export_rows);
#ifdef TRISC_PACK
        store_when_packed(store + lanes_s2p::Words::ready1 + neo * sizeof(uint32_t), done);
#endif
        // Every unpack of the pass is taken before the next step gives the unpacker another region and row stride.
        unpack_wait_drained();
    }

    if (rows != 0) {
        const lanes_s2p::Rows core{
            rows, get_arg(args::zero_row), static_cast<int32_t>(get_arg(args::stick0)), get_arg(args::halo) != 0};
        const uint32_t tile_rows = core.tile_rows();

        // --- the second pass: the band tiles of the NEO's tile columns, band after band ---
        // The exports' rows are counted from kAhead rows before the first export's first: a row of a tile may begin
        // in the shard before the core's.
        constexpr uint32_t kAhead = kTile;
        static_assert(
            lanes_s2p::out_w <= kAhead && lanes_s2p::export_at >= kAhead * lanes_s2p::stick_bytes,
            "a row with a stick in the core's shard begins less than a row before it, inside the store");
#ifdef TRISC_UNPACK
        // Unpacker 1 on the exports and the zero block as rows of 16 values, a row of the region from one unpacked
        // row to the next; its second descriptor on the store, for a row of the zero block.
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1, ckernel::trisc::L1AccessMode::Strided>(
            ckernel::DEFAULT_TENSOR_SHAPE,
            (store + lanes_s2p::export_at - kAhead * lanes_s2p::stick_bytes) >> 4,
            static_cast<uint32_t>(format));
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1_ALT>(
            ckernel::DEFAULT_TENSOR_SHAPE, store >> 4, static_cast<uint32_t>(format));
        _llk_unpack_matmul_tilize_in0_init_(ckernel::DEFAULT_TENSOR_SHAPE, ckernel::DEFAULT_TENSOR_SHAPE, kRowFaces);
        // The exports are whole: every NEO's rows of them, and the zero block.
        for (uint32_t t = 0; t < kNeos; ++t) {
            lanes::wait_count(store + lanes_s2p::Words::ready1 + t * sizeof(uint32_t), nonce, 1);
        }
#endif
#ifdef TRISC_PACK
        // The packer on the bands, a DEST tile at a time.
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(
            ckernel::DEFAULT_TENSOR_SHAPE, (store + lanes_s2p::band_at) >> 4, static_cast<uint32_t>(format));
        _llk_pack_untilize_init_<C_t, 1>(ckernel::trisc::BFD_ID_PACK0, ckernel::DEFAULT_TENSOR_SHAPE);
#endif
        {
            // The fills in sections of DEST: `filled` of the open section, each fill's place in the bands (in tile
            // widths from the bands' start) kept for the section's packs.
            uint32_t filled = 0;
            [[maybe_unused]] uint32_t at[kSection];
            auto close_section = [&]() __attribute__((always_inline)) {
                tile_regs_commit();
                tile_regs_wait();
#ifdef TRISC_PACK
                for (uint32_t i = 0; i < filled; ++i) {
                    _llk_pack_untilize_(i, at[i], ckernel::DEFAULT_TENSOR_SHAPE);
                }
#endif
                tile_regs_release();
                filled = 0;
            };
            for (uint32_t band = 0; band < lanes_s2p::kBands; ++band) {
                [[maybe_unused]] const uint32_t rp = lanes_s2p::row_parity(band);
                [[maybe_unused]] const uint32_t cp = lanes_s2p::column_parity(band);
#ifdef TRISC_UNPACK
                // The band's row of the next row, from the halo tile's first on: where its first stick lies in its
                // export, in export rows (a row that begins in the shard before: under zero). The row of local row 0
                // is row_stick's; a row on is the input's width on, a zero row none.
                constexpr int32_t kRowSticks = static_cast<int32_t>(lanes_s2p::in_w);
                int32_t export_row = (core.stick0 + static_cast<int32_t>(rp) * kRowSticks) / 2 -
                                     static_cast<int32_t>(lanes_s2p::rows_per_tile) * kRowSticks;
                int32_t r = -static_cast<int32_t>(lanes_s2p::rows_per_tile);
#endif
                // Band tile u: the halo, then the tile-rows. (Nothing reads the halo of EE.)
                for (uint32_t u = 0; u <= tile_rows; ++u) {
#ifdef TRISC_UNPACK
                    // Where each half of the register comes from: the export rows of the half's band row (one row a
                    // tile: its first 16 sticks and its last) where the row has a stick in the core's own shard, the
                    // zero block where it has none (the hart reads it) or is a row of zeros.
                    uint32_t half_row[2];
                    for (uint32_t i = 0; i < lanes_s2p::rows_per_tile; ++i, ++r) {
                        const bool real =
                            r < 0 ? r == -1 && rp != 0 && core.halo
                                  : r < static_cast<int32_t>(core.rows) && r != static_cast<int32_t>(core.zero_row);
                        const bool own = real && export_row > -static_cast<int32_t>(lanes_s2p::out_w) &&
                                         export_row < static_cast<int32_t>(lanes_s2p::shard_sticks / 2);
                        const uint32_t from =
                            own ? static_cast<uint32_t>(
                                      static_cast<int32_t>(kAhead + cp * lanes_s2p::export_rows) + export_row)
                                : kAhead + 2 * lanes_s2p::export_rows;
                        export_row += r < 0 || real ? kRowSticks : 0;
                        if constexpr (lanes_s2p::rows_per_tile == 1) {
                            half_row[0] = from;
                            half_row[1] = own ? from + kTile / 2 : from;
                        } else {
                            half_row[i] = from;
                        }
                    }
#endif
                    if (u == 0 && band == lanes_s2p::EE) {
                        continue;
                    }
                    for (uint32_t c = neo; c < C_t; c += kNeos) {
                        if (filled == 0) {
                            tile_regs_acquire();
                        }
#ifdef TRISC_UNPACK
                        half_of_register<kRowFaces, false>(half_row[0] * kRowFaces + 2 * c);
                        if (cp == 0) {
                            half_of_register<kRowFaces, true>(half_row[1] * kRowFaces + 2 * c);
                        } else {
                            half_of_register<kRowFaces, false>(half_row[1] * kRowFaces + 2 * c);
                            // The last pad stick of each band row of the tile: stick 15 of a half of the register.
                            constexpr uint32_t zero_tile = lanes_s2p::zero_at / lanes::tile_bytes;
                            if constexpr (lanes_s2p::rows_per_tile == 2) {
                                zero_last_stick<false>(0, zero_tile);
                            }
                            zero_last_stick<true>(1, zero_tile);
                        }
#endif
#ifdef TRISC_MATH
                        s2_pass::copy_to_dest(filled);
#endif
#ifdef TRISC_PACK
                        at[filled] = (band * lanes_s2p::band_sticks + u * kTile) * C_t + c;
#endif
                        if (++filled == kSection) {
                            close_section();
                        }
                    }
                }
                // The NEO's tiles of the band are written once the packer has run them: its count has the band.
                if (filled != 0) {
                    close_section();
                }
#ifdef TRISC_PACK
                store_when_packed(
                    store + lanes_s2p::Words::ready2 + neo * sizeof(uint32_t), lanes::count_word(nonce, band + 1));
#endif
            }
        }
        // Every unpack of the second pass is taken before the sweeps set the unpackers up for their loads.
        unpack_wait_drained();

        // --- the sweeps ---
        const lanes_s2p::RowGroups groups =
            lanes_s2p::row_groups(tile_rows, lanes::stream_groups, turn_step, lanes_walk::kMostRows);
#ifdef TRISC_UNPACK
        // Unpacker 1 tilizes the input tiles from the bands, counted from the zero block ahead of them (a tap of the
        // first tile-row reads a stick before its band's first), and loads the bias rows on its second descriptor;
        // unpacker 0 loads the weight tiles. Both of those from the lanes' slots in the store.
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1>(
            ckernel::DEFAULT_TENSOR_SHAPE, (store + lanes_s2p::zero_at) >> 4, static_cast<uint32_t>(format));
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(
            ckernel::DEFAULT_TENSOR_SHAPE, store >> 4, static_cast<uint32_t>(format));
        _llk_unpack_matmul_tilize_in0_init_(ckernel::DEFAULT_TENSOR_SHAPE, ckernel::DEFAULT_TENSOR_SHAPE, kRowFaces);
        {
            // The source's face counter counts rows of 16 values (the init's Z stride is a tile's two): an input load
            // names its tile-row of the pass by it, from the K tile's place in the unpacker's offset.
            ckernel::unpack::unpack_tilize_cfg_u cfg = {};
            cfg.f.src_z_stride = 1;
            cfg.f.dst_z_stride = 1;
            cfg.f.stride_val_source = 0;
            ckernel::trisc::cfg[THCON_UNPACKER1_REG1_UNPACK_TILIZE_SRC_Z_STRIDE_ADDR32] = cfg.val[0];
        }
        static_assert(
            (lanes_walk::kMostRows - 1) * kTile * kRowFaces < ckernel::trisc::FACE_SEL_IDX_LIMIT,
            "a pass's last tile-row is within the face counter's reach of its first");
        static_assert(
            (lanes_s2p::zero_rows + lanes_s2p::kBands * lanes_s2p::band_sticks) * kRowFaces <=
                (THCON_UNPACKER1_REG0_TILIZE_SRC_ADDR_OFFSET_MASK >> THCON_UNPACKER1_REG0_TILIZE_SRC_ADDR_OFFSET_SHAMT),
            "every place in the bands is within the offset register's reach");
#endif
#ifdef TRISC_MATH
        _llk_math_matmul_reuse_init_<MATH_FIDELITY>(format, format);
        mm_tilize_in0_block_init();
        _llk_math_matmul_reuse_bcast_rows_init_<DST_ACCUM_MODE>();
#endif
#ifdef TRISC_PACK
        // The packer on the staging: a DEST tile at a time, untilized at its tile column.
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(
            ckernel::DEFAULT_TENSOR_SHAPE, (store + lanes_s2p::stage_at) >> 4, static_cast<uint32_t>(format));
        _llk_pack_untilize_init_<N_t, 1>(ckernel::trisc::BFD_ID_PACK0, ckernel::DEFAULT_TENSOR_SHAPE);
#endif
        if constexpr (activation == ACT_RELU) {
            pack_relu_config(ReluConfig::zero());  // the ReLU by the packer: every pack from here on is of the output
        }

#ifdef TRISC_UNPACK
        uint32_t proven = 0;  // the stream's slots this thread has seen proven whole: slots 0 .. proven - 1
        auto await = [&](uint32_t slot) {
            if (slot >= proven) {
                const uint32_t proof = lanes::usable_mark(slot);
                lanes::wait_word(store + lanes::mark_at(stream, proof), lanes::mark_word(nonce, proof));
                proven = slot + 1;
            }
        };
        uint32_t whole = 0;  // the bands this thread has seen whole: bands 0 .. whole - 1
#endif
        [[maybe_unused]] uint32_t packed = 0;  // the sweeps this NEO has packed

        // The NEO's passes: a round of row groups after another, a row group every turn_step NEOs of a pair, and of a
        // row group every group of the stream.
        for (uint32_t g = place / pairs; g < groups.count; g += turn_step) {
            const uint32_t row0 = groups.first(g), pass_rows = groups.height(g);
            for (uint32_t u = 0; u < lanes::stream_groups; ++u) {
                if (pass_rows != 0) {
                    constexpr uint32_t lead = 0;
                    tile_regs_acquire();
                    // The bias row of each of the pass's two channel tiles, loaded at once; the sweep's products copy
                    // them down their accumulators (conv2d_lanes_walk.hpp).
#ifdef TRISC_UNPACK
                    await(lanes::bias_slot(u));
                    _llk_unpack_matmul_tilize_in0_load_bcast_rows_<DST_ACCUM_MODE>(
                        ckernel::trisc::BFD_ID_UNP1_ALT,
                        lanes::tile_at(stream, lanes::bias_slot(u), j0 + lead),
                        lanes::tile_at(stream, lanes::bias_slot(u), j0 + (lead ^ 1)));
                    _llk_unpack_matmul_tilize_in0_bcast_row_done_();
                    {
                        const auto await_weights = [&](uint32_t k) __attribute__((always_inline)) {
                            await(lanes::part_slot(u, k));
                        };
                        const auto weights = [&](uint32_t k) __attribute__((always_inline)) {
                            return lanes::tile_at(stream, lanes::part_slot(u, k), j0);
                        };
                        // (a K tile's tap: its band, whole)
                        const auto await_inputs = [&](uint32_t k) __attribute__((always_inline)) {
                            const uint32_t need =
                                ((lanes_s2p::kTapBands >> (2 * (k / C_t))) & (lanes_s2p::kBands - 1)) + 1;
                            if (whole < need) {
                                whole = lanes::wait_count(store + lanes_s2p::Words::progress, nonce, need);
                            }
                        };
                        // K tile k = (tap, channel tile c) of tile-row i of the pass: 32 sticks of the tap's band
                        // from the tile-row's first one, the tap's sticks back, at tile column c. The unpacker's
                        // offset is the K tile's place of the pass's first tile-row, in rows of 16 values from the
                        // zero block's first: written when a load is of another K tile than the one before it.
                        uint32_t placed = K_t;  // the K tile the offset is of (none yet)
                        const auto place = [&](uint32_t k) __attribute__((noinline)) {
                            ckernel::cfg_rmw(
                                THCON_UNPACKER1_REG0_TILIZE_SRC_ADDR_OFFSET_RMW,
                                (lanes_s2p::tap_first_stick(k / C_t) + row0 * kTile) * kRowFaces + 2 * (k % C_t));
                            placed = k;
                        };
                        // LLK direct: the compute API's tilizing load writes the offset register a load.
                        const auto load = [&](uint32_t k, uint32_t i) __attribute__((always_inline)) {
                            if (k != placed) {
                                place(k);
                            }
                            TT_SET_SRC_TILE_FACE_ROW_IDX(
                                ckernel::p_set_inc_sel::FACE_SEL, ckernel::p_unpacr::UNP_B, i * kTile * kRowFaces);
                            // A product that reads it takes no wait on SrcB's valid bit: see llk_math_matmul_reuse.h.
                            TTI_UNPACR_TILIZE(
                                0 /*Reserved*/,
                                1 /*Cntr_Reset_mask*/,
                                0 /*Dst_Z_Cntr_inc*/,
                                0 /*Src_Z_Cntr_inc*/,
                                ckernel::p_unpacr::UNP_B,
                                ckernel::trisc::BFD_ID_UNP1,
                                1 /*SetDatValid*/);
                        };
                        lanes_walk::sweep_loads(
                            pass_rows, false, K_t, lead, await_weights, weights, await_inputs, load);
                    }
#endif
#ifdef TRISC_MATH
                    lanes_walk::sweep_products(pass_rows, false, K_t, format);
#endif
                    tile_regs_commit();
                    tile_regs_wait();
#ifdef TRISC_PACK
                    // Accumulator (tile-row i of the pass, its channel tile d) is the staging's rows of tile-row
                    // row0 + i at the tile column of the group's tile j0 + d.
                    for (uint32_t i = 0; i < pass_rows; ++i) {
                        for (uint32_t d = 0; d < lanes_walk::kCols; ++d) {
                            _llk_pack_untilize_(
                                lanes_walk::dest_tile(i, d, lead),
                                (row0 + i) * kTile * N_t + lanes::channel_tile(stream, u, j0 + d),
                                ckernel::DEFAULT_TENSOR_SHAPE);
                        }
                    }
#endif
                    tile_regs_release();
                }
#ifdef TRISC_PACK
                // The sweep is in the staging once the packer has run it: then the NEO's field counts it (a turn
                // without tile-rows too: the cores that read the staging wait for every NEO's count).
                pack_wait_drained();
                *reinterpret_cast<volatile uint16_t*>(static_cast<uintptr_t>(store + lanes::packed_at(neo))) =
                    static_cast<uint16_t>(lanes::packed_field(nonce, ++packed));
#endif
            }
        }
    }

    // --- the tilize (a core with a shard of the output) ---
    if (home_rows != 0 && neo < N_t) {
        static_assert(
            (N_t + kNeos - 1) / kNeos <= kSection, "a NEO's tile columns of a tile-row are one section of DEST");
#ifdef TRISC_UNPACK
        // Every unpack issued so far is taken before unpacker 1 moves to the home buffer and its row pitch.
        unpack_wait_drained();
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1>(
            ckernel::DEFAULT_TENSOR_SHAPE, (store + lanes_s2p::home_at) >> 4, static_cast<uint32_t>(format));
        _llk_unpack_matmul_tilize_in0_init_(ckernel::DEFAULT_TENSOR_SHAPE, ckernel::DEFAULT_TENSOR_SHAPE, 2 * N_t);
#endif
#ifdef TRISC_MATH
        s2_pass::init_math();
#endif
#ifdef TRISC_PACK
        const LocalTensorAccessor<uint32_t> output_tensor(tensor::output);
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(
            ckernel::DEFAULT_TENSOR_SHAPE, lanes::l1_address(output_tensor) >> 4, static_cast<uint32_t>(format));
        _llk_pack_init_(ckernel::trisc::BFD_ID_PACK0, ckernel::DEFAULT_TENSOR_SHAPE);
#endif
#if defined(TRISC_UNPACK) || defined(TRISC_PACK)
        // The shard's tile-row that became whole as the `turn`-th: the hart's byte of it, written before its count.
        const auto whole_row = [&](uint32_t turn) __attribute__((always_inline)) {
            const uint32_t word = lanes::fresh_word(store + lanes_s2p::Words::home_order + (turn & ~3u));
            return (word >> (8 * (turn & 3u))) & 0xFFu;
        };
#endif
        // The shard's tile-rows in the order they become whole, a section of DEST each: the NEO's tile columns of the
        // tile-row, each tilized from the buffer's 32 rows of the tile-row, copied to DEST and packed as a tile.
        for (uint32_t turn = 0; turn < home_rows; ++turn) {
#ifdef TRISC_UNPACK
            // The home buffer's rows of this tile-row, whole: every read into them is acknowledged.
            lanes::wait_count(store + lanes_s2p::Words::home, nonce, turn + 1);
            const uint32_t y = whole_row(turn);
#endif
            tile_regs_acquire();
            for (uint32_t i = 0; neo + i * kNeos < N_t; ++i) {
#ifdef TRISC_UNPACK
                _llk_unpack_matmul_tilize_in0_load_in0_(
                    ckernel::DEFAULT_TENSOR_SHAPE, ckernel::trisc::BFD_ID_UNP1, y * kTile * N_t + neo + i * kNeos);
#endif
#ifdef TRISC_MATH
                s2_pass::copy_to_dest(i);
#endif
            }
            tile_regs_commit();
            tile_regs_wait();
#ifdef TRISC_PACK
            // The pack thread looks for the count itself: a thread's own load of the store is not behind what it has
            // issued to the engine, and the order's byte of this turn is there once the count has the turn.
            lanes::wait_count(store + lanes_s2p::Words::home, nonce, turn + 1);
            const uint32_t y = whole_row(turn);
            for (uint32_t i = 0; neo + i * kNeos < N_t; ++i) {
                _llk_pack_(i, y * N_t + neo + i * kNeos, ckernel::DEFAULT_TENSOR_SHAPE);
            }
#endif
            tile_regs_release();
        }
    }
}
