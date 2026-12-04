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
//
// Live rows: a tile-row with fewer than 32 live rows (an image's last tile-row when H % 32 != 0) is
// pack-untilized for its live rows only; the writer reads only those stage rows. Unpack and MOVA2D still
// move whole tiles (unpacking only the top faces at <= 16 live rows measured ~4% slower on c20).
// Raw LLK (helper bypassed: compute_kernel_lib::untilize -> pack_untilize_block -> llk_pack_untilize, every
// pack_untilize program): neither takes a rows-per-tile-row count. The pack-untilize MOP's outer loop (rows
// per run) is fixed by its init and _llk_pack_untilize_ always runs both face-pair runs of a 4-face tile, so
// the pack thread rewrites the MOP's outer-loop register (mop_cfg[0], after mop_sync) when a tile-row's live
// rows change it and skips the runs past the last live row; the unpack / math halves are
// pack_untilize_block's. A tile-row with 32 live rows packs exactly as the helper does. Measured (Perf 3,
// live_rows_untilize, device kernel ns, op before -> after, same process): c20 1,189-1,209 -> 1,059-1,065
// (A/B form, stock 1,162-1,172); c1993 6,920 -> 6,464; c2026 3,836 -> 3,465; c269 1,335 -> 1,219; c288
// 1,330 -> 1,197; c293 / c294 -2.5..-2.7%. The bfloat8_b blocks the helper sends to the fast untilize
// (>= 2 tiles wide) keep it, whole tile-rows: the fast untilize LLK has no per-run row count.
// Zones (G6_STAGE_ZONES builds only): the init, then one per block. On the pack_untilize paths the block
// zone holds the waits on cb_tile_window and the reserve of cb_row_block (the unpack thread's number
// includes the wait for the reader, the pack thread's the wait for the writer); with the fast untilize
// the helper waits and reserves inside it. The live-row saving is on the Tensix pack pipe, so it shows in
// the writer's wait_row_block more than in the pack thread's untilize_block.

#include <cstdint>

#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"
#include "g6_to_layout_block_walk.hpp"
#include "g6_to_layout_bank_run_order.hpp"
#include "g6_to_layout_zones.hpp"
#include "g6_to_layout_bfp8_nan_marks.hpp"
#include "g6_to_layout_nan_split.hpp"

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
// tile-row's live rows. Mirrors _llk_pack_untilize_ with four 8-row MOP runs; run j holds rows 8j..8j+7,
// so it packs min(8, live - 8j) rows and the runs past the last live row are skipped.
FORCE_INLINE void brw_pack_tile_row(
    uint32_t base16, uint32_t row16, uint32_t k, uint32_t t, uint32_t live, PackRows& rows) {
    TTI_SETADCZW(p_setadc::PAC, 0, 0, 0, 0, 0b0001);
    TT_SETADC(p_setadc::PAC, p_setadc::CH_0, p_setadc::SET_W, 15);
    TTI_SETADCXY(p_setadc::PAC, 0, 0, 0, 0, 0b0011);
    for (uint32_t face = 0; face < 2 && 16 * face < live; ++face) {
        for (uint32_t half = 0; half < 2; ++half) {
            const uint32_t j = 2 * face + half;
            if (8 * j >= live) {
                break;
            }
            rows.set(min_u32(8, live - 8 * j));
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

// _llk_pack_untilize_ (row order, 16-row MOP runs) for one tile-row of `live` live rows: the top face pair's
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

#ifdef TRISC_UNPACK
// nan_scan_trisc: TRISC_0's share of the bfloat8_b NaN scan (g6_to_layout_nan_split.hpp), after its last pop.
// Its tiles lie in the core's last two blocks, whose cb_tile_window slots the reader never refills, so they are
// still in place. One cb_nan_marks_t page per live tile-row with TRISC columns: this RISC is the CB's only
// producer (its tiles_received counter is stored here, after a fence that orders the page's stores before it),
// the writer its only consumer. Raw sync (the compute API's cb_reserve_back / cb_push_back are the pack thread's,
// with the packer's ordering; this thread has no producer-side CB API): the free-page poll and the counter store
// of a dataflow cb_reserve_back / cb_push_back. On a TRISC the CB interface is in 16-B units.
template <bool sharded>
FORCE_INLINE void trisc_mark_nans(uint32_t cb_window, uint32_t cb_marks_t) {
    G6_ZONE("trisc_mark_nans");
    const uint32_t first = trisc_first_tile<sharded>();
    const LocalCBInterface& win = get_local_cb_interface(cb_window);
    const uint32_t win_base = (win.fifo_limit - win.fifo_size) << cb_addr_shift;
    const uint32_t win_size = win.fifo_size << cb_addr_shift;
    const uint32_t tile_bytes = win.fifo_page_size << cb_addr_shift;
    const LocalCBInterface& mk = get_local_cb_interface(cb_marks_t);
    const uint32_t mk_base = (mk.fifo_limit - mk.fifo_size) << cb_addr_shift;
    const uint32_t mk_end = mk.fifo_limit << cb_addr_shift;
    const uint32_t mk_page = mk.fifo_page_size << cb_addr_shift;
    const uint32_t mk_pages = mk.fifo_size / mk.fifo_page_size;
    volatile uint32_t* received = get_cb_tiles_received_ptr(cb_marks_t);
    volatile uint32_t* acked = get_cb_tiles_acked_ptr(cb_marks_t);
    uint32_t pushed = 0;
    uint32_t page = mk_base;
    uint32_t base = 0;
    uint32_t win_off = 0;
    // The tiles landed through the NoC: no stale line before the scan's plain loads.
    asm volatile("fence" ::: "memory");
    CoreBlocks<sharded> walk;
    Block blk;
    while (walk.next(blk)) {
        const uint32_t block_tiles = blk.rows * blk.cols;
        if (base + block_tiles > first) {
            uint32_t row = win_base + win_off;
            for (uint32_t i = 0; i < blk.rows; ++i) {
                const uint32_t s = reader_cols(first, base, blk.cols);
                if (s < blk.cols) {
                    while (static_cast<uint16_t>(pushed - *acked) >= mk_pages) {
                    }
                    MarksOut out;
                    out.init(page);
                    mark_tile_row_nans_range(row, s, blk.cols, tile_bytes, out);
                    asm volatile("fence" ::: "memory");
                    *received = ++pushed;
                    page += mk_page;
                    if (page == mk_end) {
                        page = mk_base;
                    }
                }
                base += blk.cols;
                row += Geometry::block_cols_tiles * tile_bytes;
            }
        } else {
            base += block_tiles;
        }
        win_off += moved_tile_rows<sharded>(blk) * Geometry::block_cols_tiles * tile_bytes;
        if (win_off >= win_size) {
            win_off -= win_size;
        }
    }
}

// Mode 2: TRISC_0's columns of one tile-row, scanned between the tile-row's unpack issue and its pop (the
// tiles sit at the window's read pointer), onto one cb_nan_marks_t page. Same raw producer sync as above.
struct TriscRowScanner {
    uint32_t tile_bytes, mk_base, mk_end, mk_page, mk_pages, page, pushed;
    volatile uint32_t* received;
    volatile uint32_t* acked;
    uint32_t cb_window;
    FORCE_INLINE void init(uint32_t cb_win, uint32_t cb_marks_t) {
        cb_window = cb_win;
        const LocalCBInterface& win = get_local_cb_interface(cb_win);
        tile_bytes = win.fifo_page_size << cb_addr_shift;
        const LocalCBInterface& mk = get_local_cb_interface(cb_marks_t);
        mk_base = (mk.fifo_limit - mk.fifo_size) << cb_addr_shift;
        mk_end = mk.fifo_limit << cb_addr_shift;
        mk_page = mk.fifo_page_size << cb_addr_shift;
        mk_pages = mk.fifo_size / mk.fifo_page_size;
        page = mk_base;
        pushed = 0;
        received = get_cb_tiles_received_ptr(cb_marks_t);
        acked = get_cb_tiles_acked_ptr(cb_marks_t);
    }
    FORCE_INLINE void tile_row(uint32_t cols) {
        const uint32_t t = trisc_cols_of(cols);
        if (t == 0) {
            return;
        }
        G6_ZONE("trisc_row_nans");
        const uint32_t row = get_local_cb_interface(cb_window).fifo_rd_ptr << cb_addr_shift;
        while (static_cast<uint16_t>(pushed - *acked) >= mk_pages) {
        }
        // The tiles landed through the NoC: no stale line before the scan's plain loads.
        asm volatile("fence" ::: "memory");
        MarksOut out;
        out.init(page);
        mark_tile_row_nans_range(row, cols - t, cols, tile_bytes, out);
        asm volatile("fence" ::: "memory");
        *received = ++pushed;
        page += mk_page;
        if (page == mk_end) {
            page = mk_base;
        }
    }
};

// Mode 3: TRISC_0 unpacks each tile-row as soon as it has landed and scans its columns of the unpacked
// tile-rows in between, one tile at a time, so a scan never holds back an unpack by more than one tile. A
// tile-row's window pages are released (acked) only once its columns are scanned, in order; its read pointer
// moves on at the unpack. Raw sync (helpers bypassed: compute_kernel_lib::untilize's loop and cb_wait_front /
// cb_pop_front, which tie the release of a tile-row to the unpack of the next): the wait is llk_wait_tiles'
// counter test against the pages already unpacked but not released; the release is llk_pop_tiles' Tensix-ordered
// tiles_acked store (after the unpacker is idle) without its read-pointer move.
template <bool sharded, uint32_t W>
FORCE_INLINE void unpack_and_scan(uint32_t cb_window, uint32_t cb_row, uint32_t cb_marks_t) {
    LocalCBInterface& win = get_local_cb_interface(cb_window);
    const uint32_t tile_bytes = win.fifo_page_size << cb_addr_shift;
    const uint32_t row_units = W * win.fifo_page_size;
    volatile uint32_t* win_received = get_cb_tiles_received_ptr(cb_window);
    const uint32_t acked_tensix =
        static_cast<uint32_t>((reinterpret_cast<uintptr_t>(get_cb_tiles_acked_ptr(cb_window)) >> 2) & 0x3ffff);
    const LocalCBInterface& mk = get_local_cb_interface(cb_marks_t);
    const uint32_t mk_base = (mk.fifo_limit - mk.fifo_size) << cb_addr_shift;
    const uint32_t mk_end = mk.fifo_limit << cb_addr_shift;
    const uint32_t mk_page = mk.fifo_page_size << cb_addr_shift;
    const uint32_t mk_pages = mk.fifo_size / mk.fifo_page_size;
    volatile uint32_t* mk_received = get_cb_tiles_received_ptr(cb_marks_t);
    volatile uint32_t* mk_acked = get_cb_tiles_acked_ptr(cb_marks_t);
    uint32_t mk_pushed = 0;
    uint32_t page = mk_base;

    // Unpacked, unreleased tile-rows, oldest first: tiles address, first TRISC column, columns (0: nothing to scan).
    constexpr uint32_t RING = 2 * Geometry::block_rows_tiles + 1;
    uint32_t q_addr[RING], q_s[RING], q_cols[RING];
    uint32_t q_head = 0, q_n = 0;
    uint32_t unreleased = 0;
    bool open = false;
    uint32_t cur_j = 0;
    MarksOut out;

    CoreBlocks<sharded> blocks;
    Block block{};
    uint32_t r = 0, tile_rows = 0;
    bool to_unpack = blocks.next(block);
    if (to_unpack) {
        tile_rows = moved_tile_rows<sharded>(block);
    }
    while (true) {
        if (to_unpack && q_n < RING) {
            const uint16_t avail =
                static_cast<uint16_t>(reg_read(reinterpret_cast<uint32_t>(win_received)) - win.tiles_acked);
            if (avail >= unreleased + W) {
                fast_untilize_block<W>(cb_window, cb_row);
                uint32_t slot = q_head + q_n;
                if (slot >= RING) {
                    slot -= RING;
                }
                const uint32_t t = r < block.rows ? trisc_cols_of(block.cols) : 0;
                q_addr[slot] = win.fifo_rd_ptr << cb_addr_shift;
                q_s[slot] = block.cols - t;
                q_cols[slot] = t == 0 ? 0 : block.cols;
                ++q_n;
                unreleased += W;
                win.fifo_rd_ptr += row_units;
                if (win.fifo_rd_ptr >= win.fifo_limit) {
                    win.fifo_rd_ptr -= win.fifo_size;
                }
                if (++r == tile_rows) {
                    r = 0;
                    to_unpack = blocks.next(block);
                    if (to_unpack) {
                        tile_rows = moved_tile_rows<sharded>(block);
                    }
                }
                continue;
            }
        }
        if (q_n == 0) {
            if (!to_unpack) {
                break;
            }
            continue;
        }
        if (q_cols[q_head] == 0) {
            // Scanned (or nothing to scan): release the tile-row's window pages.
            win.tiles_acked += W;
            TT_SETDMAREG(0, win.tiles_acked, 0, LO_16(4));
            TTI_STALLWAIT(p_stall::STALL_THCON, p_stall::UNPACK);
            TT_STOREREG(4, acked_tensix);
            unreleased -= W;
            if (++q_head == RING) {
                q_head = 0;
            }
            --q_n;
            continue;
        }
        if (!open) {
            if (static_cast<uint16_t>(mk_pushed - *mk_acked) >= mk_pages) {
                continue;
            }
            // The tiles landed through the NoC: no stale line before the scan's plain loads.
            asm volatile("fence" ::: "memory");
            out.init(page);
            cur_j = q_s[q_head];
            open = true;
        }
        {
            G6_ZONE("trisc_tile_nans");
            const uint32_t row = q_addr[q_head];
            const uint32_t j0 = q_s[q_head];
            NanMarksPtr records = row_records(out.page) - j0;
            scan_tile<false>(row + cur_j * tile_bytes, cur_j, records + cur_j, out);
            if (++cur_j == q_cols[q_head]) {
                if (out.overflow && out.rows != 0) {
                    for (uint32_t j = j0; j < cur_j; ++j) {
                        scan_tile<true>(row + j * tile_bytes, j, records + j, out);
                    }
                }
                auto header = header_of(out.page);
                header[1] = out.rows;
                header[0] = out.rows == 0 ? 0 : (out.overflow ? NAN_LIST_OVERFLOW : out.count());
                asm volatile("fence" ::: "memory");
                *mk_received = ++mk_pushed;
                page += mk_page;
                if (page == mk_end) {
                    page = mk_base;
                }
                open = false;
                q_cols[q_head] = 0;
            }
        }
    }
}
#endif

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_tile_window = get_compile_time_arg_val(Geometry::next_ct_arg + 0);
    constexpr uint32_t cb_row_block = get_compile_time_arg_val(Geometry::next_ct_arg + 1);
    constexpr bool sharded = get_compile_time_arg_val(Geometry::next_ct_arg + 2) != 0;
    constexpr uint32_t run_slots = get_compile_time_arg_val(Geometry::next_ct_arg + 3);
    constexpr bool bfp8 = get_compile_time_arg_val(Geometry::next_ct_arg + 4) != 0;
    constexpr uint32_t cb_nan_marks_t = get_compile_time_arg_val(Geometry::next_ct_arg + 5);
    constexpr uint32_t block_cols_tiles = Geometry::block_cols_tiles;
    // nan_scan_trisc: after the untilize, TRISC_0 scans its share of the NaN marks.
    auto trisc_scan = [&]() __attribute__((always_inline)) {
#ifdef TRISC_UNPACK
        if constexpr (bfp8 && NST_MODE == 1 && TRISC_SHARE_EIGHTHS > 0) {
            trisc_mark_nans<sharded>(cb_tile_window, cb_nan_marks_t);
        }
#endif
    };
    // The helper's dispatch: the fast untilize for bfp8 blocks >= 2 tiles wide, else pack_untilize in
    // sub-blocks of at most DEST_AUTO_LIMIT tiles (always for UInt16).
    using dispatch = compute_kernel_lib::UntilizeDispatchConfig<block_cols_tiles, cb_tile_window, cb_row_block>;
    // Checked against run_slots: a non-template if-constexpr branch is still compiled for R3/R4.
    static_assert(run_slots <= 1 || !dispatch::use_fast, "bank-run pack needs the pack_untilize path");
    constexpr uint32_t sub_w = dispatch::sub_block_width;
    constexpr uint32_t num_sub = dispatch::num_sub_blocks;
    constexpr uint32_t sub16 = sub_w * TILE_ROW_BYTES / 16;
    // Mode 2 puts TRISC columns only on the fast path (trisc_cols_of is 0 below 2 tile columns).
    static_assert(
        !bfp8 || block_cols_tiles < 2 || dispatch::use_fast, "bfp8 blocks of >= 2 tiles take the fast untilize");
    // Live rows of tile-row r of the block. Only an image's last tile-row can be partial; an interleaved
    // block's stale tile-rows (moved past its live ones, never read) take H when H < 32, else 32.
    auto live_rows = [](const Block& block, uint32_t r) __attribute__((always_inline)) -> uint32_t {
        if constexpr (Geometry::height % TILE_HW == 0) {
            return TILE_HW;
        } else {
            constexpr uint32_t stale_live = Geometry::height < TILE_HW ? Geometry::height : TILE_HW;
            return r < block.rows ? live_rows_of(block.tile_row + r) : stale_live;
        }
    };

    if constexpr (run_slots <= 1 && dispatch::use_fast) {
        {
            G6_ZONE("untilize_init");
            fast_untilize_hw_init<block_cols_tiles>(cb_tile_window, cb_row_block);
        }

        CoreBlocks<sharded> blocks;
        Block block;
        G6_ZONE("g6_untilize_compute");
        if constexpr (bfp8 && NST_MODE == 3) {
            // Mode 3: TRISC_0 runs its own loop (unpack_and_scan); math and pack run the helper's loop body.
#ifdef TRISC_UNPACK
            unpack_and_scan<sharded, block_cols_tiles>(cb_tile_window, cb_row_block, cb_nan_marks_t);
#else
            while (blocks.next(block)) {
                const uint32_t tile_rows = moved_tile_rows<sharded>(block);
                for (uint32_t r = 0; r < tile_rows; ++r) {
                    cb_reserve_back(cb_row_block, block_cols_tiles);
                    fast_untilize_block<block_cols_tiles>(cb_tile_window, cb_row_block);
                    cb_push_back(cb_row_block, block_cols_tiles);
                }
            }
#endif
        } else if constexpr (bfp8 && NST_MODE == 2) {
            // Mode 2, raw loop (helper bypassed: compute_kernel_lib::untilize, its fast path's own loop, which has
            // no step between a tile-row's unpack and its pop): wait, reserve, fast_untilize_block, pop, push per
            // tile-row as the helper does, with TRISC_0's NaN scan of the tile-row before its pop.
#ifdef TRISC_UNPACK
            TriscRowScanner scanner;
            scanner.init(cb_tile_window, cb_nan_marks_t);
#endif
            while (blocks.next(block)) {
                G6_ZONE("untilize_block");
                const uint32_t tile_rows = moved_tile_rows<sharded>(block);
                for (uint32_t r = 0; r < tile_rows; ++r) {
                    cb_wait_front(cb_tile_window, block_cols_tiles);
                    cb_reserve_back(cb_row_block, block_cols_tiles);
                    fast_untilize_block<block_cols_tiles>(cb_tile_window, cb_row_block);
#ifdef TRISC_UNPACK
                    if (r < block.rows) {
                        scanner.tile_row(block.cols);
                    }
#endif
                    cb_pop_front(cb_tile_window, block_cols_tiles);
                    cb_push_back(cb_row_block, block_cols_tiles);
                }
            }
        } else {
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
        }

        compute_kernel_lib::untilize_uninit<block_cols_tiles, cb_tile_window, cb_row_block>();
        trisc_scan();
    } else {
        // Unpack + MOVA2D of one sub-block, then `pack` (pack_untilize_block with the pack step replaced;
        // `pack` wraps its body in PACK(), the pack thread's helpers exist only there).
        auto untilize_sub_block = [&](auto pack) __attribute__((always_inline)) {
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
            pack();
            PACK((llk_pack_dest_section_done<DST_ACCUM_MODE>()));
            cb_pop_front(cb_tile_window, sub_w);
        };

        if constexpr (run_slots <= 1) {
            {
                G6_ZONE("untilize_init");
                untilize_hw_init<sub_w, block_cols_tiles>(cb_tile_window, cb_row_block, FACE_R_DIM);
            }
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
                        untilize_sub_block([&]() __attribute__((always_inline)) {
                            PACK((pack_live_tile_row(
                                get_local_cb_interface(get_output_id(cb_row_block)).fifo_wr_ptr - 1 + b * sub16,
                                live,
                                rows)));
                        });
                    }
                    cb_push_back(cb_row_block, block_cols_tiles);
                }
            }
            PACK((rows.restore()));
            pack_untilize_uninit(cb_row_block);
            trisc_scan();
        } else {
            // One stage row (block_cols_tiles * 64 B of 16-bit datums) in 16-B units.
            constexpr uint32_t row16 = block_cols_tiles * TILE_ROW_BYTES / 16;
            {
                G6_ZONE("untilize_init");
                // 8-row MOP runs (the Dest rows of one m) instead of one face's 16.
                untilize_hw_init<sub_w, block_cols_tiles>(cb_tile_window, cb_row_block, 8 /*rows per run*/);
            }
            PackRows rows{8, 8};
            uint32_t k_now = 1;
            auto set_k = [&](uint32_t k) {
                if (k != k_now) {
                    PACK((brw_set_row_stride(k * row16)));
                    k_now = k;
                }
            };
            // T tile-rows (one reserve/push) packed into one span at k slots per run; tile-row t of the
            // group is tile-row r0 + t of the block.
            auto untilize_group = [&](const Block& block, uint32_t r0, uint32_t T, uint32_t k) {
                set_k(k);
                cb_reserve_back(cb_row_block, T * block_cols_tiles);
                for (uint32_t t = 0; t < T; ++t) {
                    const uint32_t live = live_rows(block, r0 + t);
                    for (uint32_t b = 0; b < num_sub; ++b) {
                        untilize_sub_block([&]() __attribute__((always_inline)) {
                            PACK((brw_pack_tile_row(
                                get_local_cb_interface(get_output_id(cb_row_block)).fifo_wr_ptr - 1 + b * sub16,
                                row16,
                                k,
                                t,
                                live,
                                rows)));
                        });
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
}
