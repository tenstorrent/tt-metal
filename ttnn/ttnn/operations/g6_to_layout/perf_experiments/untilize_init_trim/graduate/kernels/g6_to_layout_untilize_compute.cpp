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
// Init runs once per kernel, uninit once at its end.
//
// Init, raw LLK (helpers bypassed: compute_kernel_hw_startup + compute_kernel_lib::untilize_init, i.e.
// pack_untilize_init or fast_untilize_init): those two configure the packer each for its own mode, so the
// pack thread programs a Default pack MOP, ADDR_MODs and strides it overwrites at once, writes the
// formats twice (llk_pack_reconfig_data_format: noinline, stalls on PACK|THCON) and selects the dest
// offset registers twice; the fast init also re-runs the math pack-sync init and the pack dest init.
// On a core whose input is resident (sharded) that pack-thread init is the whole wait of the writer
// for its first block. untilize_hw_init / fast_untilize_hw_init write each register once, for the
// untilize mode, ending in the same register state as the helper pair (pack hw configure with the
// untilize strides: Z = two faces of rows, the value _llk_pack_untilize_init_ writes for this op's
// 32x32 tiles). Unpack and math run the helpers' own LLK calls in the helpers' order. Measured (Perf 3,
// untilize_init_trim, A/B form, same process, device kernel ns): c20 1153-1187 with the helpers,
// 1014-1019 raw (stock 1169-1174); c48 3061-3064 -> 2941-2944; c37 4681-4705 -> 4555-4623; every R1/R3
// cell and the bank-run margin group flat. Keep it unless a helper can configure the packer once for
// untilize (a pack-mode compute_kernel_hw_startup, or an untilize_init that skips what hw_startup did).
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
// Zones (G6_STAGE_ZONES builds only): one per block. With K = 1 it wraps the helper, which waits on
// cb_tile_window and reserves cb_row_block itself, so the unpack thread's number includes the wait for
// the reader and the pack thread's the wait for the writer; the bank-run loop waits and reserves inside
// the zone as well.

#include <cstdint>

#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"
#include "g6_to_layout_block_walk.hpp"
#include "g6_to_layout_bank_run_order.hpp"
#include "g6_to_layout_zones.hpp"

using namespace g6_to_layout;
namespace ucfg = compute_kernel_lib::untilize_config;

namespace {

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

// Packer init of the pack_untilize path in one pass (see the header): hw configure with the untilize
// strides, dest init, the untilize ADDR_MODs + MOP (rows_per_run rows per run), the per-row L1 stride, X.
template <uint32_t block_ct_dim, uint32_t full_ct_dim>
FORCE_INLINE void pack_untilize_hw_init(uint32_t ocb, uint32_t rows_per_run) {
    const uint32_t id = get_output_id(ocb);
    const uint32_t num_faces = get_output_num_faces(id);
    _llk_pack_hw_configure_<DST_ACCUM_MODE, PackMode::Untilize>(
        pack_src_format[id],
        pack_dst_format[id],
        get_local_cb_interface(id).fifo_page_size,
        get_output_face_r_dim(id),
        get_output_tile_c_dim(id),
        num_faces,
        get_output_partial_face(id),
        0 /*relu_config*/);
    _llk_pack_dest_init_<DST_SYNC_MODE, DST_ACCUM_MODE>();
    _llk_pack_untilize_configure_addrmod_();
    _llk_pack_untilize_mop_config_<block_ct_dim>(rows_per_run, num_faces);
    const uint32_t row_stride =
        SCALE_DATUM_SIZE(pack_dst_format[id], full_ct_dim * ((num_faces == 1) ? 1 : 2) * FACE_C_DIM);
    TT_SETDMAREG(0, LOWER_HALFWORD(row_stride / 16), 0, LO_16(p_gpr_pack::OUTPUT_ADDR_OFFSET));
    TT_SETDMAREG(0, UPPER_HALFWORD(row_stride / 16), 0, HI_16(p_gpr_pack::OUTPUT_ADDR_OFFSET));
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
    TTI_WRCFG(p_gpr_pack::OUTPUT_ADDR_OFFSET, 0, SCRATCH_SEC2_val_ADDR32);
    TTI_NOP;
    TTI_SETADCXX(p_setadc::PAC, FACE_C_DIM - 1, 0x0);
}
#endif

// compute_kernel_hw_startup + pack_untilize_init<block_ct_dim, full_ct_dim>, one pass (rows_per_run: 16 =
// one face per MOP run, the helper's; 8 = the bank-run pack).
template <uint32_t block_ct_dim, uint32_t full_ct_dim>
FORCE_INLINE void untilize_hw_init(uint32_t icb, uint32_t ocb, uint32_t rows_per_run) {
    UNPACK((llk_unpack_hw_configure<DST_ACCUM_MODE>(icb, icb)));
    UNPACK((llk_unpack_A_init<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, UnpackToDestEn>(
        false /*transpose_of_faces*/, false /*within_face_16x16_transpose*/, icb)));
    MATH((llk_math_pack_sync_init<DST_ACCUM_MODE>()));
    MATH((llk_math_hw_configure<DST_ACCUM_MODE>(icb, icb)));
    MATH((llk_math_eltwise_unary_datacopy_init<DataCopyType::A2D, DST_ACCUM_MODE, BroadcastType::NONE>(icb)));
    MATH((llk_math_reconfig_remap(true)));
    PACK((pack_untilize_hw_init<block_ct_dim, full_ct_dim>(ocb, rows_per_run)));
}

// compute_kernel_hw_startup + fast_untilize_init<full_ct_dim> (BH, full_ct_dim >= 2), one pass: without
// the Default pack init and the parts the fast init repeats (math pack-sync init, pack dest init, pack
// reconfig_data_format, pack dest offset registers).
template <uint32_t full_ct_dim>
FORCE_INLINE void fast_untilize_hw_init(uint32_t icb, uint32_t ocb) {
    UNPACK((llk_unpack_hw_configure<DST_ACCUM_MODE>(icb, icb)));
    MATH((llk_math_pack_sync_init<DST_ACCUM_MODE>()));
    MATH((llk_math_hw_configure<DST_ACCUM_MODE>(icb, icb)));
#ifdef TRISC_PACK
    // The fast init re-enters its own DST sync contract; with dst_full_sync_en off it is this kernel's.
    static_assert(FAST_UNTILIZE_INTERNAL_DST_SYNC_MODE == DST_SYNC_MODE, "fast untilize sync mode differs");
    llk_pack_hw_configure<DST_ACCUM_MODE>(ocb);
    llk_pack_dest_init<DST_ACCUM_MODE, PackMode::Default>(ocb);
#endif
    constexpr uint32_t first_unit_dim = fast_untilize_next_unit_dim(full_ct_dim);
    UNPACK((llk_unpack_fast_untilize_init<DST_ACCUM_MODE>(icb, first_unit_dim)));
    MATH((llk_math_fast_untilize_init()));
    PACK((llk_pack_fast_untilize_init<FAST_UNTILIZE_MAX_UNIT_DIM, full_ct_dim>(ocb)));
}

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_tile_window = get_compile_time_arg_val(Geometry::next_ct_arg + 0);
    constexpr uint32_t cb_row_block = get_compile_time_arg_val(Geometry::next_ct_arg + 1);
    constexpr bool sharded = get_compile_time_arg_val(Geometry::next_ct_arg + 2) != 0;
    constexpr uint32_t run_slots = get_compile_time_arg_val(Geometry::next_ct_arg + 3);
    constexpr uint32_t block_cols_tiles = Geometry::block_cols_tiles;

    if constexpr (run_slots <= 1) {
        using k1_dispatch = compute_kernel_lib::UntilizeDispatchConfig<block_cols_tiles, cb_tile_window, cb_row_block>;
        {
            G6_ZONE("untilize_init");
            if constexpr (k1_dispatch::use_fast) {
                fast_untilize_hw_init<block_cols_tiles>(cb_tile_window, cb_row_block);
            } else {
                untilize_hw_init<k1_dispatch::sub_block_width, block_cols_tiles>(
                    cb_tile_window, cb_row_block, FACE_R_DIM);
            }
        }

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
        // The helper's pack_untilize dispatch (no fast untilize for UInt16): sub-blocks of at most
        // DEST_AUTO_LIMIT tiles.
        using dispatch = compute_kernel_lib::UntilizeDispatchConfig<block_cols_tiles, cb_tile_window, cb_row_block>;
        // Checked against run_slots: a non-template if-constexpr branch is still compiled for R3/R4, whose
        // bfp8 blocks may take the fast untilize.
        static_assert(run_slots <= 1 || !dispatch::use_fast, "bank-run pack needs the pack_untilize path");
        constexpr uint32_t sub_w = dispatch::sub_block_width;
        constexpr uint32_t num_sub = dispatch::num_sub_blocks;
        // One stage row (block_cols_tiles * 64 B of 16-bit datums) in 16-B units.
        constexpr uint32_t row16 = block_cols_tiles * TILE_ROW_BYTES / 16;
        constexpr uint32_t sub16 = sub_w * TILE_ROW_BYTES / 16;

        {
            G6_ZONE("untilize_init");
            // 8-row MOP runs (the Dest rows of one h) instead of one face's 16.
            untilize_hw_init<sub_w, block_cols_tiles>(cb_tile_window, cb_row_block, 8 /*rows per run*/);
        }
        uint32_t k_now = 1;
        auto set_k = [&](uint32_t k) {
            if (k != k_now) {
                PACK((brw_set_row_stride(k * row16)));
                k_now = k;
            }
        };
        // T tile-rows (one reserve/push) packed into one span at k slots per run.
        auto untilize_group = [&](uint32_t T, uint32_t k) {
            set_k(k);
            cb_reserve_back(cb_row_block, T * block_cols_tiles);
            for (uint32_t t = 0; t < T; ++t) {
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
                    PACK((brw_pack_tile_row(
                        get_local_cb_interface(get_output_id(cb_row_block)).fifo_wr_ptr - 1 + b * sub16, row16, k, t)));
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
                    untilize_group(1, 1);
                }
                continue;
            }
            uint32_t r = 0;
            if constexpr (run_slots == 8) {
                while (r < tile_rows) {
                    if (bank_runs::pair_tile_rows(block, r)) {
                        untilize_group(2, 8);
                        r += 2;
                    } else {
                        untilize_group(1, 4);
                        r += 1;
                    }
                }
            } else {
                for (; r < tile_rows; ++r) {
                    untilize_group(1, run_slots);
                }
            }
        }
        if (k_now != 1) {
            PACK((brw_set_row_stride(row16)));
        }
        pack_untilize_uninit(cb_row_block);
    }
}
