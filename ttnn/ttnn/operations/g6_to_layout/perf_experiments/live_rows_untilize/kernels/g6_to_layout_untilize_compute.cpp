// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// live_rows_untilize experiment copy of the op's untilize compute (R1 staged_reorder, R3 packer_untilize,
// R4 sharded_in_place). Host knobs of lr_program_descriptor.py, one define each, select how a tile-row with
// fewer than 32 live rows (the last tile-row of an image whose H % 32 != 0) is moved:
//   G6_LIVE_ROWS 0: the op's code, every tile-row whole (32 rows unpacked, copied and pack-untilized).
//                1: pack-untilize only the live rows: the packer MOP's rows per run (its outer loop) is cut
//                   to the live rows and the bottom face pair is skipped when <= 16 rows are live.
//   G6_LIVE_FACES 1: also unpack and MOVA2D only the top face pair (faces 0 and 1) of each tile when <= 16
//                   rows are live: the unpack and datacopy MOPs' face loop (their outer loop) cut from 4 to 2.
//   G6_LIVE_ONCE 1: when every tile-row has the same live count (H <= 16: H rows each), the MOP outer loops
//                   are written once, right after the init programmed them (no MOP has run since, so no
//                   mop_sync), instead of per tile-row behind a mop_sync.
//   G6_LIVE_FAST 1: a bfloat8_b block >= 2 tiles wide takes this pack-untilize path instead of the helper's
//                   fast untilize (only when the tensor has partial tile-rows).
// A program whose tensor has no partial tile-row (H % 32 == 0) compiles the op's code under every knob.
// The writer reads only a tile-row's live stage rows, so the stage rows left unwritten are never read.
//
// Raw LLK (helper bypassed: compute_kernel_lib::untilize -> pack_untilize_block -> llk_pack_untilize, and on
// R3/R4 blocks >= 2 tiles wide at mode 3 the helper's fast_untilize): the helper and pack_untilize_block move
// every tile-row as 32 rows; neither takes a per-tile-row row count. What is missing is a rows-per-tile-row
// argument: the pack-untilize MOP's outer loop (rows per face-pair run, fixed at face_r_dim = 16 by
// _llk_pack_untilize_init_) and the number of face-pair runs (_llk_pack_untilize_ runs both when the tile
// has 4 faces), and on the unpack / math side the face count of the unpack_A and A2D datacopy MOPs (fixed at
// init from the CB's tile shape). Here each thread rewrites only its own MOP's outer-loop register
// (mop_cfg[0], after mop_sync, exactly what ckernel_template::program writes first) when a tile-row's live
// rows change it, and restores it before the uninit. Unpack / math / pack instruction streams are otherwise
// pack_untilize_block's.

#include <cstdint>

// (Zone names hash with their file and line into 16 bits: this line shifts this copy's zone lines off a
// collision with another kernel's zone under G6_TO_LAYOUT_STAGE_ZONES=1.)
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"
#include "g6_to_layout_block_walk.hpp"
#include "g6_to_layout_bank_run_order.hpp"
#include "g6_to_layout_zones.hpp"

#ifndef G6_LIVE_ROWS
#define G6_LIVE_ROWS 0
#endif
#ifndef G6_LIVE_FACES
#define G6_LIVE_FACES 0
#endif
#ifndef G6_LIVE_ONCE
#define G6_LIVE_ONCE 0
#endif
#ifndef G6_LIVE_FAST
#define G6_LIVE_FAST 0
#endif

using namespace g6_to_layout;
namespace ucfg = compute_kernel_lib::untilize_config;

namespace {

constexpr bool knob_rows = G6_LIVE_ROWS != 0;
constexpr bool knob_faces = G6_LIVE_FACES != 0;
constexpr bool knob_once = G6_LIVE_ONCE != 0;
constexpr bool knob_fast = G6_LIVE_FAST != 0;

// Outer-loop count of this thread's MOP (unpack_A: faces per tile; A2D datacopy: faces per tile;
// pack-untilize: rows per face-pair run). mop_sync waits until the MOPs already issued have expanded.
FORCE_INLINE void lr_set_mop_outer(uint32_t count) {
    volatile uint32_t* mop_cfg = reinterpret_cast<volatile uint32_t*>(TENSIX_MOP_CFG_BASE);
    ckernel::mop_sync();
    mop_cfg[0] = count;
}

// One thread's MOP outer-loop value, rewritten only when it changes.
struct MopOuter {
    uint32_t now;
    uint32_t nominal;
    FORCE_INLINE void set(uint32_t count) {
        if (count != now) {
            lr_set_mop_outer(count);
            now = count;
        }
    }
    // Only right after the init's ckernel_template::program (no MOP issued since): no mop_sync needed.
    FORCE_INLINE void set_after_init(uint32_t count) {
        if (count != now) {
            volatile uint32_t* mop_cfg = reinterpret_cast<volatile uint32_t*>(TENSIX_MOP_CFG_BASE);
            mop_cfg[0] = count;
            now = count;
        }
    }
    FORCE_INLINE void restore() { set(nominal); }
};

#ifdef TRISC_PACK
// Per-row L1 stride of the untilize MOP, in 16-B units (the scratch slot the MOP's replay adds per row).
FORCE_INLINE void brw_set_row_stride(uint32_t stride16) {
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::PACK);
    TT_SETDMAREG(0, LOWER_HALFWORD(stride16), 0, LO_16(p_gpr_pack::OUTPUT_ADDR_OFFSET));
    TT_SETDMAREG(0, UPPER_HALFWORD(stride16), 0, HI_16(p_gpr_pack::OUTPUT_ADDR_OFFSET));
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
    TTI_WRCFG(p_gpr_pack::OUTPUT_ADDR_OFFSET, 0, SCRATCH_SEC2_val_ADDR32);
    TTI_NOP;
}

// One tile-row of sub_w tiles from Dest to L1, rows in the order above. base16: the group's (sub-block's)
// L1 address in 16-B units (packer convention: the CB's write pointer - 1); row16: one stage row in 16-B
// units; k: slots per run (1: row order); t: the tile-row's index in its group (k = 8: 0 or 1).
// Mirrors _llk_pack_untilize_ with four 8-row MOP runs.
FORCE_INLINE void brw_pack_tile_row(uint32_t base16, uint32_t row16, uint32_t k, uint32_t t) {
    TTI_SETADCZW(p_setadc::PAC, 0, 0, 0, 0, 0b0001);
    TT_SETADC(p_setadc::PAC, p_setadc::CH_0, p_setadc::SET_W, 15);
    TTI_SETADCXY(p_setadc::PAC, 0, 0, 0, 0, 0b0011);
    for (uint32_t face = 0; face < 2; ++face) {
        for (uint32_t half = 0; half < 2; ++half) {
            const uint32_t m = 4 * t + 2 * face + half;
            const uint32_t start = 8 * k * (m / k) + (m % k);
            program_packer_destination(base16 + start * row16);
            ckernel::ckernel_template::run();
        }
        TTI_INCADCZW(p_setadc::PAC, 0, 0, 0, 1);
        TTI_SETADCXY(p_setadc::PAC, 0, 0, 0, 0, 0b0010);
    }
    TTI_SETADCZW(p_setadc::PAC, 0, 0, 0, 0, 0b0101);
    set_dst_write_addr(0);
}

// brw_pack_tile_row with only the tile-row's `live` first rows packed: run j (0..3) holds the tile-row's
// rows 8j..8j+7, so it packs min(8, live - 8j) rows and the runs past the last live row are skipped.
FORCE_INLINE void brw_pack_tile_row_live(
    uint32_t base16, uint32_t row16, uint32_t k, uint32_t t, uint32_t live, MopOuter& rows) {
    TTI_SETADCZW(p_setadc::PAC, 0, 0, 0, 0, 0b0001);
    TT_SETADC(p_setadc::PAC, p_setadc::CH_0, p_setadc::SET_W, 15);
    TTI_SETADCXY(p_setadc::PAC, 0, 0, 0, 0, 0b0011);
    for (uint32_t face = 0; face < 2; ++face) {
        for (uint32_t half = 0; half < 2; ++half) {
            const uint32_t j = 2 * face + half;
            if (8 * j >= live) {
                face = 2;
                break;
            }
            rows.set(min_u32(8, live - 8 * j));
            const uint32_t m = 4 * t + j;
            const uint32_t start = 8 * k * (m / k) + (m % k);
            program_packer_destination(base16 + start * row16);
            ckernel::ckernel_template::run();
        }
        if (face < 2) {
            TTI_INCADCZW(p_setadc::PAC, 0, 0, 0, 1);
            TTI_SETADCXY(p_setadc::PAC, 0, 0, 0, 0, 0b0010);
        }
    }
    TTI_SETADCZW(p_setadc::PAC, 0, 0, 0, 0, 0b0101);
    set_dst_write_addr(0);
}

// _llk_pack_untilize_ (row order, 16-row MOP runs) with only the tile-row's `live` first rows packed: the top
// face pair's run packs min(16, live) rows, the bottom pair's live - 16 (skipped when live <= 16).
FORCE_INLINE void lr_pack_tile_row(uint32_t addr16, uint32_t live, MopOuter& rows) {
    program_packer_destination(addr16);
    TTI_SETADCZW(p_setadc::PAC, 0, 0, 0, 0, 0b0001);
    TT_SETADC(p_setadc::PAC, p_setadc::CH_0, p_setadc::SET_W, 15);
    TTI_SETADCXY(p_setadc::PAC, 0, 0, 0, 0, 0b0011);
    rows.set(min_u32(FACE_HW, live));
    ckernel::ckernel_template::run();
    if (live > FACE_HW) {
        TTI_INCADCZW(p_setadc::PAC, 0, 0, 0, 1);
        TTI_SETADCXY(p_setadc::PAC, 0, 0, 0, 0, 0b0010);
        rows.set(live - FACE_HW);
        ckernel::ckernel_template::run();
    }
    TTI_SETADCZW(p_setadc::PAC, 0, 0, 0, 0, 0b0101);
    set_dst_write_addr(0);
}
#endif

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_tile_window = get_compile_time_arg_val(Geometry::next_ct_arg + 0);
    constexpr uint32_t cb_row_block = get_compile_time_arg_val(Geometry::next_ct_arg + 1);
    constexpr bool sharded = get_compile_time_arg_val(Geometry::next_ct_arg + 2) != 0;
    constexpr uint32_t run_slots = get_compile_time_arg_val(Geometry::next_ct_arg + 3);
    constexpr uint32_t block_cols_tiles = Geometry::block_cols_tiles;
    // Only an image's last tile-row can be partial.
    constexpr bool partial_rows = Geometry::height % TILE_HW != 0;

    using dispatch = compute_kernel_lib::UntilizeDispatchConfig<block_cols_tiles, cb_tile_window, cb_row_block>;
    constexpr bool live_k1 = knob_rows && partial_rows && run_slots <= 1 && (!dispatch::use_fast || knob_fast);
    constexpr bool live_brw = knob_rows && partial_rows && run_slots > 1;
    constexpr bool live_faces = knob_faces;
    // H <= 16: every tile-row has H live rows (one face pair).
    constexpr bool short_images = Geometry::height <= FACE_HW;
    // An interleaved block's stale tile-rows (moved past its live ones) are never read: give them the live
    // count every other tile-row has when H < 32, else 32 (moved whole, as the op does).
    constexpr uint32_t stale_live = Geometry::height < TILE_HW ? Geometry::height : TILE_HW;

    // Rows the writer reads of tile-row r of the block.
    auto live_rows = [](const Block& block, uint32_t r) __attribute__((always_inline)) -> uint32_t {
        return r < block.rows ? live_rows_of(block.tile_row + r) : stale_live;
    };

    compute_kernel_hw_startup(cb_tile_window, cb_row_block);

    if constexpr (run_slots <= 1 && !live_k1) {
        compute_kernel_lib::untilize_init<block_cols_tiles, cb_tile_window, cb_row_block>();

        CoreBlocks<sharded> blocks;
        Block block;
        G6_ZONE("g6_untilize_compute");
        while (blocks.next(block)) {
            G6_ZONE("untilize_block");
            compute_kernel_lib::untilize<
                block_cols_tiles,
                cb_tile_window,
                cb_row_block,
                ucfg::InitUninitMode::Neither,
                ucfg::WaitMode::WaitBlock,
                ucfg::ReconfigureRegisterDatatypeMode::NoReconfigure>(moved_tile_rows<sharded>(block));
        }

        compute_kernel_lib::untilize_uninit<block_cols_tiles, cb_tile_window, cb_row_block>();
    } else if constexpr (live_k1) {
        // pack_untilize_block per tile-row, with the live rows of each tile-row. Sub-blocks as the helper's
        // pack_untilize dispatch (block-based when wider than DEST_AUTO_LIMIT).
        constexpr uint32_t dest_limit = compute_kernel_lib::DEST_AUTO_LIMIT;
        constexpr uint32_t num_sub =
            block_cols_tiles > dest_limit ? compute_kernel_lib::compute_num_blocks(block_cols_tiles, dest_limit) : 1;
        constexpr uint32_t sub_w = block_cols_tiles / num_sub;
        static_assert(
            sub_w * num_sub == block_cols_tiles && sub_w <= dest_limit, "live-row pack needs DEST-sized sub-blocks");
        constexpr uint32_t sub16 = sub_w * TILE_ROW_BYTES / 16;

        pack_untilize_init<sub_w, block_cols_tiles>(cb_tile_window, cb_row_block);
        MopOuter faces{4, 4};
        MopOuter rows{FACE_HW, FACE_HW};
        if constexpr (knob_once && short_images) {
            if constexpr (live_faces) {
                UNPACK((faces.set_after_init(2)));
                MATH((faces.set_after_init(2)));
            }
            PACK((rows.set_after_init(Geometry::height)));
        }

        CoreBlocks<sharded> blocks;
        Block block;
        G6_ZONE("g6_untilize_compute");
        while (blocks.next(block)) {
            G6_ZONE("untilize_block");
            const uint32_t tile_rows = moved_tile_rows<sharded>(block);
            for (uint32_t r = 0; r < tile_rows; ++r) {
                const uint32_t live = live_rows(block, r);
                if constexpr (live_faces) {
                    const uint32_t n = live <= FACE_HW ? 2 : 4;
                    UNPACK((faces.set(n)));
                    MATH((faces.set(n)));
                }
                cb_reserve_back(cb_row_block, block_cols_tiles);
                for (uint32_t b = 0; b < num_sub; ++b) {
                    cb_wait_front(cb_tile_window, sub_w);
                    UNPACK((llk_unpack_wait_for_dest_available()));
                    MATH((llk_math_wait_for_dest_available()));
                    for (uint32_t c = 0; c < sub_w; ++c) {
                        UNPACK((llk_unpack_A<
                                BroadcastType::NONE,
                                false /*acc_to_dest*/,
                                EltwiseBinaryReuseDestType::NONE,
                                UnpackToDestEn>(cb_tile_window, c)));
                        MATH((llk_math_eltwise_unary_datacopy<
                              DataCopyType::A2D,
                              DST_ACCUM_MODE,
                              BroadcastType::NONE,
                              UnpackToDestEn>(c, cb_tile_window)));
                    }
                    UNPACK((llk_unpack_dest_section_done<DST_ACCUM_MODE>()));
                    MATH((llk_math_dest_section_done<DST_ACCUM_MODE>()));
                    PACK((llk_packer_wait_for_math_done()));
                    PACK((lr_pack_tile_row(
                        get_local_cb_interface(get_output_id(cb_row_block)).fifo_wr_ptr - 1 + b * sub16, live, rows)));
                    PACK((llk_pack_dest_section_done<DST_ACCUM_MODE>()));
                    cb_pop_front(cb_tile_window, sub_w);
                }
                cb_push_back(cb_row_block, block_cols_tiles);
            }
        }
        UNPACK((faces.restore()));
        MATH((faces.restore()));
        PACK((rows.restore()));
        pack_untilize_uninit(cb_row_block);
    } else {
        // The helper's pack_untilize dispatch (no fast untilize for UInt16): sub-blocks of at most
        // DEST_AUTO_LIMIT tiles.
        // Checked against run_slots: a non-template if-constexpr branch is still compiled for R3/R4, whose
        // bfp8 blocks may take the fast untilize.
        static_assert(run_slots <= 1 || !dispatch::use_fast, "bank-run pack needs the pack_untilize path");
        constexpr uint32_t sub_w = dispatch::sub_block_width;
        constexpr uint32_t num_sub = dispatch::num_sub_blocks;
        // One stage row (block_cols_tiles * 64 B of 16-bit datums) in 16-B units.
        constexpr uint32_t row16 = block_cols_tiles * TILE_ROW_BYTES / 16;
        constexpr uint32_t sub16 = sub_w * TILE_ROW_BYTES / 16;

        pack_untilize_init<sub_w, block_cols_tiles>(cb_tile_window, cb_row_block);
        // 8-row MOP runs (the Dest rows of one h) instead of one face's 16.
        PACK((_llk_pack_untilize_mop_config_<sub_w>(8 /*rows per run*/, 4 /*num_faces*/)));
        MopOuter faces{4, 4};
        MopOuter rows{8, 8};
        if constexpr (live_brw && knob_once && short_images) {
            if constexpr (live_faces) {
                UNPACK((faces.set_after_init(2)));
                MATH((faces.set_after_init(2)));
            }
            if constexpr (Geometry::height <= 8) {
                PACK((rows.set_after_init(Geometry::height)));
            }
        }
        uint32_t k_now = 1;
        auto set_k = [&](uint32_t k) {
            if (k != k_now) {
                PACK((brw_set_row_stride(k * row16)));
                k_now = k;
            }
        };
        // T tile-rows (one reserve/push) packed into one span at k slots per run; tile-row t of the group is
        // tile-row r0 + t of the block.
        auto untilize_group = [&](const Block& block, uint32_t r0, uint32_t T, uint32_t k) {
            set_k(k);
            cb_reserve_back(cb_row_block, T * block_cols_tiles);
            for (uint32_t t = 0; t < T; ++t) {
                const uint32_t live = live_brw ? live_rows(block, r0 + t) : TILE_HW;
                if constexpr (live_brw && live_faces) {
                    const uint32_t n = live <= FACE_HW ? 2 : 4;
                    UNPACK((faces.set(n)));
                    MATH((faces.set(n)));
                }
                for (uint32_t b = 0; b < num_sub; ++b) {
                    cb_wait_front(cb_tile_window, sub_w);
                    UNPACK((llk_unpack_wait_for_dest_available()));
                    MATH((llk_math_wait_for_dest_available()));
                    for (uint32_t c = 0; c < sub_w; ++c) {
                        UNPACK((llk_unpack_A<
                                BroadcastType::NONE,
                                false /*acc_to_dest*/,
                                EltwiseBinaryReuseDestType::NONE,
                                UnpackToDestEn>(cb_tile_window, c)));
                        MATH((llk_math_eltwise_unary_datacopy<
                              DataCopyType::A2D,
                              DST_ACCUM_MODE,
                              BroadcastType::NONE,
                              UnpackToDestEn>(c, cb_tile_window)));
                    }
                    UNPACK((llk_unpack_dest_section_done<DST_ACCUM_MODE>()));
                    MATH((llk_math_dest_section_done<DST_ACCUM_MODE>()));
                    PACK((llk_packer_wait_for_math_done()));
                    if constexpr (live_brw) {
                        PACK((brw_pack_tile_row_live(
                            get_local_cb_interface(get_output_id(cb_row_block)).fifo_wr_ptr - 1 + b * sub16,
                            row16,
                            k,
                            t,
                            live,
                            rows)));
                    } else {
                        PACK((brw_pack_tile_row(
                            get_local_cb_interface(get_output_id(cb_row_block)).fifo_wr_ptr - 1 + b * sub16,
                            row16,
                            k,
                            t)));
                    }
                    PACK((llk_pack_dest_section_done<DST_ACCUM_MODE>()));
                    cb_pop_front(cb_tile_window, sub_w);
                }
            }
            cb_push_back(cb_row_block, T * block_cols_tiles);
        };

        CoreBlocks<sharded> blocks;
        Block block;
        G6_ZONE("g6_untilize_compute");
        while (blocks.next(block)) {
            G6_ZONE("untilize_block");
            const uint32_t tile_rows = moved_tile_rows<sharded>(block);
            if (block.cols != Geometry::tensor_cols_tiles) {
                for (uint32_t r = 0; r < tile_rows; ++r) {
                    untilize_group(block, r, 1, 1);
                }
                continue;
            }
            uint32_t r = 0;
            if constexpr (run_slots == 8) {
                while (r < tile_rows) {
                    if (bank_runs::pair_tile_rows(block, r)) {
                        untilize_group(block, r, 2, 8);
                        r += 2;
                    } else {
                        untilize_group(block, r, 1, 4);
                        r += 1;
                    }
                }
            } else {
                for (; r < tile_rows; ++r) {
                    untilize_group(block, r, 1, run_slots);
                }
            }
        }
        if (k_now != 1) {
            PACK((brw_set_row_stride(row16)));
        }
        UNPACK((faces.restore()));
        MATH((faces.restore()));
        PACK((rows.restore()));
        pack_untilize_uninit(cb_row_block);
    }
}
