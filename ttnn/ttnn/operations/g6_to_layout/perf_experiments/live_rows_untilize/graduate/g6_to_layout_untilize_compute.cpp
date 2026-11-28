// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Untilize compute of the untilize regimes (R1 staged_reorder, R3 packer_untilize, R4
// sharded_in_place): untilize_block.
//
// cb_tile_window (tile pages, reader -> compute) -> unpack -> pack-untilize -> cb_row_block (tile
// pages, compute -> writer): per block, moved_tile_rows tile-rows of block_cols_tiles tiles, each
// landing as 32 rows of block_cols_tiles * 64 B, the row stage the shared row-block writer expects.
// R3/R4 unpack bfp8 to bf16. R1's CBs are UInt16 views of bf16 bytes, so unpack, MOVA2D and pack move
// 16-bit integers and every bf16 pattern comes out bit-identical (compute_kernel_hw_startup also keeps
// the Src zero flag disabled for a UInt16 operand).
// The walk is the reader's and the writer's, so all three kernels agree on every block's page count.
// Pack-untilize init/uninit run once per kernel.
//
// Bank runs (run_slots K > 1, R1 with a DRAM output of 8 banks): a full-row block's tile-rows are
// packed in BANK-RUN ORDER instead of row order. Output pages p + R and p + R + 8 sit in consecutive
// slots of one bank, so over a group of T tile-rows (rows R = 32 t + r, bank offset j = R % 8, slot
// m = R / 8 of the bank run) stage position
//     q = 8K * (m / K) + K * j + (m % K)
// holds row R: rows R, R + 8, ..., R + 8(K - 1) are K consecutive stage rows = K consecutive slots of
// one bank, and the writer sends each such run in one NoC write. K <= 4: T = 1 (one tile-row).
// K = 8: T = 2, a pair of tile-rows whose first has 32 live rows (so the second's pages follow on) is
// packed into one 64-row span; a tile-row without a partner (block end, partial first tile-row) is
// packed alone at K = 4. K = 1 is row order.
// Raw LLK (helper bypassed: compute_kernel_lib::untilize -> pack_untilize_block -> llk_pack_untilize):
// the pack-untilize MOP packs one row per outer iteration and advances the L1 address by a fixed
// per-row stride, 16 rows per MOP run. Here the MOP runs 8 rows at a time (the Dest rows of one m:
// stage stride K rows), and each run starts at its own L1 row (program_packer_destination). The unpack
// and math halves are pack_untilize_block's, unchanged; no helper exposes the packer's row order.
// The bypass is what the bank-run writes stand on (Perf 2, whole op, same process, device kernel ns):
// c304 2,684,835 with the helper and per-row writes, 2,375,150 with bank runs; c305 1,563,849 ->
// 1,181,416. Keep it unless a helper can pack rows in this order.
// Column-span blocks (a partial head/tail row, or rows wider than one block) are packed in row order
// (K = 1) because their rows are segments of pages, not whole slots. The writer applies the same
// pairing predicate (bank_runs::pair_tile_rows).
// Live rows (Perf 3, live_rows_untilize): a tile-row with fewer than 32 live rows (the last tile-row of an
// image whose H % 32 != 0) is pack-untilized for its live rows only; the writer reads only those stage rows,
// so the rows left unwritten are never read. Unpack and MOVA2D still move whole tiles.
// Raw LLK (helper bypassed: compute_kernel_lib::untilize -> pack_untilize_block -> llk_pack_untilize, for the
// pack_untilize dispatch of a program with partial tile-rows): the helper and pack_untilize_block always pack
// 32 rows per tile-row; neither takes a rows-per-tile-row count. What is missing is that argument: the
// pack-untilize MOP's outer loop (rows per face-pair run, fixed at face_r_dim = 16 by
// _llk_pack_untilize_init_) and the number of face-pair runs (_llk_pack_untilize_ always runs both of a
// 4-face tile). Here the pack thread rewrites its MOP's outer-loop register (mop_cfg[0] after mop_sync, the
// first word ckernel_template::program writes) when a tile-row's live rows change it and runs only the runs
// holding live rows; the unpack / math halves are pack_untilize_block's. On the bank-run path the same cut
// applies to the 8-row runs. Measured (device kernel ns, op before -> after, same process, A/B form):
// c20 1,193 / 1,209 / 1,189 / 1,199 -> 1,065 / 1,059 / 1,064 / 1,061 (stock 1,162-1,172); c1993 6,920 ->
// 6,464; c2026 3,836 -> 3,465; c269 1,335 -> 1,219; c288 1,330 -> 1,197; c293 / c294 -2.5..-2.7%.
// A program with no partial tile-row (H % 32 == 0) compiles the helper path unchanged, and a bfloat8_b block
// the helper sends to the fast untilize keeps it.
// Zones (G6_STAGE_ZONES builds only): one per block. With K = 1 it wraps the helper, which waits on
// cb_tile_window and reserves cb_row_block itself, so the unpack thread's number includes the wait for
// the reader and the pack thread's the wait for the writer; the bank-run loop waits and reserves inside
// the zone as well. The live-row K = 1 loop has the helper path's two zones; its saving is on the Tensix pack
// pipe, so it shows in the writer's wait_row_block, not in the pack RISC's untilize_block zone.

#include <cstdint>

#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"
#include "g6_to_layout_block_walk.hpp"
#include "g6_to_layout_bank_run_order.hpp"
#include "g6_to_layout_zones.hpp"

using namespace g6_to_layout;
namespace ucfg = compute_kernel_lib::untilize_config;

namespace {

#ifdef TRISC_PACK
// The pack-untilize MOP's rows per run (its outer loop), rewritten only when it changes. mop_sync: the MOPs
// already issued must have expanded before the register changes.
struct PackRows {
    uint32_t now;
    uint32_t nominal;
    FORCE_INLINE void set(uint32_t rows) {
        if (rows != now) {
            volatile uint32_t* mop_cfg = reinterpret_cast<volatile uint32_t*>(TENSIX_MOP_CFG_BASE);
            ckernel::mop_sync();
            mop_cfg[0] = rows;
            now = rows;
        }
    }
    FORCE_INLINE void restore() { set(nominal); }
};
#else
struct PackRows {
    uint32_t now;
    uint32_t nominal;
};
#endif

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
// units; k: slots per run (1: row order); t: the tile-row's index in its group (k = 8: 0 or 1); live: the
// tile-row's live rows. Mirrors _llk_pack_untilize_ with four 8-row MOP runs. With cut (a program with partial
// tile-rows), run j holds the tile-row's rows 8j..8j+7, so it packs min(8, live - 8j) rows and the runs past
// the last live row are skipped; without, every run packs 8 rows (the code before the live-row cut).
template <bool cut>
FORCE_INLINE void brw_pack_tile_row(
    uint32_t base16, uint32_t row16, uint32_t k, uint32_t t, uint32_t live, PackRows& rows) {
    TTI_SETADCZW(p_setadc::PAC, 0, 0, 0, 0, 0b0001);
    TT_SETADC(p_setadc::PAC, p_setadc::CH_0, p_setadc::SET_W, 15);
    TTI_SETADCXY(p_setadc::PAC, 0, 0, 0, 0, 0b0011);
    for (uint32_t face = 0; face < 2 && (!cut || 16 * face < live); ++face) {
        for (uint32_t half = 0; half < 2; ++half) {
            const uint32_t j = 2 * face + half;
            if constexpr (cut) {
                if (8 * j >= live) {
                    break;
                }
                rows.set(min_u32(8, live - 8 * j));
            }
            const uint32_t m = 4 * t + j;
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

// _llk_pack_untilize_ (row order, 16-row MOP runs) for a tile-row with `live` live rows: the top face pair's
// run packs min(16, live) rows, the bottom pair's live - 16 (skipped when live <= 16).
FORCE_INLINE void pack_live_tile_row(uint32_t addr16, uint32_t live, PackRows& rows) {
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
    // The helper's pack_untilize dispatch (no fast untilize for UInt16): sub-blocks of at most
    // DEST_AUTO_LIMIT tiles.
    using dispatch = compute_kernel_lib::UntilizeDispatchConfig<block_cols_tiles, cb_tile_window, cb_row_block>;
    constexpr uint32_t sub_w = dispatch::sub_block_width;
    constexpr uint32_t num_sub = dispatch::num_sub_blocks;
    constexpr uint32_t sub16 = sub_w * TILE_ROW_BYTES / 16;
    // Only an image's last tile-row can be partial.
    constexpr bool partial_rows = Geometry::height % TILE_HW != 0;
    constexpr bool live_k1 = run_slots <= 1 && partial_rows && !dispatch::use_fast;
    // Live rows of tile-row r of the block: an interleaved block's stale tile-rows (moved past its live
    // ones, never read) take H when H < 32, else 32.
    auto live_rows = [](const Block& block, uint32_t r) __attribute__((always_inline)) -> uint32_t {
        constexpr uint32_t stale_live = Geometry::height < TILE_HW ? Geometry::height : TILE_HW;
        return r < block.rows ? live_rows_of(block.tile_row + r) : stale_live;
    };

    compute_kernel_hw_startup(cb_tile_window, cb_row_block);

    if constexpr (live_k1) {
        // pack_untilize_block per tile-row (the helper's init, waits and sub-blocks), packing live rows only.
        pack_untilize_init<sub_w, block_cols_tiles>(cb_tile_window, cb_row_block);
        PackRows rows{FACE_HW, FACE_HW};

        CoreBlocks<sharded> blocks;
        Block block;
        G6_ZONE("g6_untilize_compute");
        while (blocks.next(block)) {
            G6_ZONE("untilize_block");
            const uint32_t tile_rows = moved_tile_rows<sharded>(block);
            for (uint32_t r = 0; r < tile_rows; ++r) {
                const uint32_t live = live_rows(block, r);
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
                    PACK((pack_live_tile_row(
                        get_local_cb_interface(get_output_id(cb_row_block)).fifo_wr_ptr - 1 + b * sub16, live, rows)));
                    PACK((llk_pack_dest_section_done<DST_ACCUM_MODE>()));
                    cb_pop_front(cb_tile_window, sub_w);
                }
                cb_push_back(cb_row_block, block_cols_tiles);
            }
        }
        PACK((rows.restore()));
        pack_untilize_uninit(cb_row_block);
    } else if constexpr (run_slots <= 1) {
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
    } else {
        // Checked against run_slots: a non-template if-constexpr branch is still compiled for R3/R4, whose
        // bfp8 blocks may take the fast untilize.
        static_assert(run_slots <= 1 || !dispatch::use_fast, "bank-run pack needs the pack_untilize path");
        // One stage row (block_cols_tiles * 64 B of 16-bit datums) in 16-B units.
        constexpr uint32_t row16 = block_cols_tiles * TILE_ROW_BYTES / 16;

        pack_untilize_init<sub_w, block_cols_tiles>(cb_tile_window, cb_row_block);
        // 8-row MOP runs (the Dest rows of one h) instead of one face's 16.
        PACK((_llk_pack_untilize_mop_config_<sub_w>(8 /*rows per run*/, 4 /*num_faces*/)));
        PackRows rows{8, 8};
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
                const uint32_t live = partial_rows ? live_rows(block, r0 + t) : TILE_HW;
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
                    PACK((brw_pack_tile_row<partial_rows>(
                        get_local_cb_interface(get_output_id(cb_row_block)).fifo_wr_ptr - 1 + b * sub16,
                        row16,
                        k,
                        t,
                        live,
                        rows)));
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
        PACK((rows.restore()));
        pack_untilize_uninit(cb_row_block);
    }
}
