// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// max_pool2d compute: the fold of a block's window elements and the pack of the pooled sticks (block operations
// `fold_window` and `store_pooled`).
//
// Raw LLK instead of a kernel-library helper. The helpers considered:
//   - eltwise_chain + BinaryMax: eltwise/binary/sfpu/minmax.hpp does not compile for Quasar (BinaryMaxUint32 calls
//     binary_max_uint32_tile, declared only under #ifndef ARCH_QUASAR, binary_max_min.h:85), and the chain's
//     persistent DEST accumulation exists only for FPU binaries, so a running SFPU max over K ring entries held
//     in one DEST window is not expressible;
//   - reduce<PoolType::MAX>: every MAX path collapses rows or columns inside the tile; this op needs an
//     elementwise max across tiles with no within-tile collapse (its internal step
//     detail::sfpu_copy_and_fold<MAX> is exactly one (k, t) step below: copy_tile + binary_max_tile);
//   - copy / eltwise one-liners: they open and close a DEST window per tile.
// Gap that would close it: a Quasar-clean minmax.hpp plus an SFPU-binary DestAccumulation scope in the chain.
//
// The max itself is raw SFPU too, sfpu_max_fold.h beside this file, in place of binary_max_tile: Quasar's
// binary_max_tile compares with SFPSWAP's int32 mode and repairs (negative, negative) rows with a CC-guarded second
// swap, 9 SFPU instructions per row pair; SFPSWAP's fp32 compare (imm12 bit 0) orders floats exactly, so a max is
// 2 SFPLOAD + 1 SFPSWAP + 1 SFPSTORE, and fold_max3_tile folds three DEST tiles with one store (3 loads, 2 swaps,
// 1 store) where two binary maxima take 4 loads and 2 stores. The library has no N-operand max and no fp32-compare max
// on Quasar. It measured much faster on ResNet-50's stem pool (batch 16). Bit-exact against torch with mixed-sign and
// all-negative inputs, bfloat16 and float32, 32-bit and 16-bit DEST.
//
// NEO t sees its own slice of both STRIDED rings: the kernel is the single-threaded loop over this NEO's
// rounds * num_channel_blocks blocks. Per block: bt running maxima in DEST slots 0..bt-1 and one scratch slot
// bt, held for all K window elements (one tile_regs_acquire per block); element 0 seeds the maxima, element
// k >= 1 is copied into the scratch slot and folded with the SFPU compare-swap max. Then bt tiles are packed
// into cb_pooled_sticks. Ring entries hold row-major sticks, not tile-layout tiles: unpack -> DEST -> pack maps
// every byte position to itself and the max is positionwise, so no tilize or untilize is needed.
//
// A float32 input (CARRY defined): SrcA is narrower than 32 bits, so the window ring (and the carry
// ring) are unpacked straight to DEST, which lands every operand of a DEST section before the section's first SFPU
// operation: a slot cannot be reloaded inside a section. The fold then loads up to
// D / bt - 1 window elements into their own slots per section (D / bt in the first), folds them into slots 0..bt-1,
// and carries the running maxima to the next section through cb_carry_sticks, a ring this kernel both packs and
// reloads (copy_init / pack_init switch the unpack and pack targets, library gaps). The last section packs to the
// output ring as before.
//
// Regime `separable_fold` (SEPARABLE defined): the same fold runs twice. First h_blocks blocks of
// row_extent (kw) elements, each an input row of the cluster's box pooled horizontally, packed to cb_hmax_sticks (the
// reader gathers them into the cluster's hband); then the output blocks of window_extent (kh) elements, each a row of
// hband, packed to cb_pooled_sticks. The kernel never reads back a ring it packs (the pooled rows come back through
// cb_window_sticks, unpacked to SrcA like every element). The pack target is switched with pack_init (library gap).
//
// Untilize band (UNTILIZE defined; a TILE input): before its blocks the NEO untilizes the untilize_rows
// tile-rows of ct tiles its reader thread puts into cb_input_tiles, with the kernel-library helper
// compute_kernel_lib::untilize, into cb_rm_rows (BLOCKED, one block of ct tiles = 32 row-major sticks per tile-row);
// the reader gathers its window elements from there. The fold's inits are issued again after the helper's uninit.
//
// Vertical-first (VFIRST defined): before output block b the NEO computes the
// V rows block b reaches that it has not computed yet. A V row is v_slots slots of ct tiles; the reader puts kh operand
// tiles per slot tile into cb_input_tiles (the kh window rows' slot, aligned or recomposed from two half tiles), the
// NEO folds them in DEST (cbw running maxima + one scratch tile per DEST column block) and packs each slot row-major
// into cb_rm_rows with pack_untilize_dest (raw API: the kernel-library untilize unpacks its own input ring, it has no
// mode that packs a DEST the caller filled; going through it would cost a pack to a ring and an unpack per V tile).
// The packer's target is switched back with pack_init before the block's horizontal fold (kw elements gathered by the
// reader from the V rows), whose pack goes to cb_pooled_sticks as before.
// Every NEO of the cluster runs the same schedule (the host makes the NEO ranges whole multiples of W_out apart and
// passes the first output column v_j0 and the nominal range neo_positions), so no thread id is needed here.
//
// Strided horizontal pass (VIP defined, regime `strided_h`, layered on vertical-first): no gather. The NEO
// packs each V row row-major into a frame of cb_vrows, a ring it produces and consumes itself (one frame an entry: a
// guard slot of -inf, then the V row's slots, then tail slots the strided reads of the last tile group may reach; a
// stick of ct*32 channels is ct rows one tile wide). The horizontal pass then unpacks its kw operands straight from the
// frame with a strided tilize unpack: with the row pitch sw sticks (full_ct_dim = sw * ct), output column j's element b
// is stick sw*j + b*dw - left = row j + d_b of the view, tile column s_b*ct + c (d_b = (b*dw - left) / sw rounded down,
// s_b its remainder), so one unpack gives 32 output columns of one element as a tile whose rows are output positions.
// The elements are folded in DEST (cbw running maxima + the scratch slots, the N-operand fold) and each tile group (32
// output columns) is packed row-major with pack_untilize_dest into cb_pooled_sticks (BLOCKED, an output row of
// h_groups*ct entries a block, drained by the writer in one run). A padded column on the left (stick < 0) reads the
// guard: -inf never wins; the host takes the regime only where no real output column reaches past the image
// row on the right. The guard is filled (SFPU fill, packed) the first time each frame position of the NEO is used:
// nothing else writes it. Raw LLK for the unpack: the compute API's llk_unpack_tilize_block addresses whole 32-row
// blocks of the view only (input_tile_index / block), not the one-row offset d_b = -1 of the left element. The
// vertical pass runs vsh_lookahead V rows ahead of the horizontal one, so the unpacker never waits for the packer of
// the frame it reads.
//
// Passes programmed once (raw LLK in vsh_direct.h beside this file): the strided pass re-initializes nothing per row.
// With the library's inits, each of a NEO's switches between a V row and an output row would run copy_init +
// pack_untilize_dest_init, or _llk_unpack_tilize_init_ + the datacopy init + pack_untilize_dest_init, each LLK init
// waiting in mop_sync() for its thread's MOPs to drain and reprogramming a buffer descriptor and stride registers that
// never change; and the first VSH_DEPTH V rows would write their guard in a DEST section of their own between
// fill_tile_init and binary_max_tile_init. Instead the V pass keeps the unpack and pack MOPs (bank 0), the H pass
// issues the instructions its tilize and pack-untilize MOPs expand to (ttsim does not model the MOP decoder's second
// bank), the packer's one buffer descriptor re-programmed at each switch, the datacopy and SFPU inits run once, and the
// guard's -inf is stored (raw SFPU, the fold's addressing) into the scratch slots of the V row's first slot section
// where they hold cbw tiles. Measured faster on ResNet-50's 3x3 stride-2 pool, from 32 x 32 images to its stem at
// batch 16. Bit-exact against torch on those calls, all-negative inputs, C 32/64/96/128, one shard, 16-bit DEST and
// full sync.

// V operands read in place (regime vrow_in_place; raw LLK in vip_inplace.h): where every engaged cluster holds its
// window rows resident (a TILE height shard), the NEO's unpacker reads each V-row operand tile from the shard through a
// buffer descriptor programmed on the shard's L1 address, a mid-tile row's slot composed face by face in SrcA, and only
// the halo tile-rows come through cb_input_tiles (the reader stages them once). A NEO whose leading V rows read the
// halo folds them last (vip_rot; the writer follows). The library's copy_tile addresses a ring's tiles only. And the
// operand copy of strided_h is a MOVA2D (vsh_direct.h, vsh_mov_datacopy_init) where the library's 32-bit DEST datacopy
// is an ELWADD that holds SrcB too. Both measured faster on ResNet-50's stem pool (batch 16).

#include <climits>
#include <cstdint>

#include "api/compute/binary_max_min.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "api/kernel_thread_globals.h"
#include "ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp"
#ifdef UNTILIZE
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"
#endif
#ifdef VFIRST
#include "api/compute/pack_untilize.h"
#endif
#ifdef VIP
#include "api/compute/tilize.h"
#include "api/compute/eltwise_unary/fill.h"

constexpr uint32_t TILE_DIM_VSH = 32;  // rows of a tile: output columns of a tile group, sticks of a slot
template <uint32_t bt, uint32_t out_bt>
constexpr bool block_tiles_vsh_check() {
    return bt == out_bt;  // the host's block_tiles is the output row's entries
}
#endif
#include "sfpu_max_fold.h"
#ifdef VIP
#include "vsh_direct.h"
#endif
#ifdef VINPLACE
#include "vip_inplace.h"
#endif
#ifdef VINPLACE
// No ring on the compute kernel's unpack and math threads under the in-place feed: the firmware's
// setup_local_dfb_interfaces walks every ring a TRISC takes part in before the kernel starts, so the NEO's V-row frames
// live in an L1 scratchpad the compute kernel owns (scratch::vrows, depth frames a NEO; the library semaphore
// sem::vrows_full carries "frame packed" from the packer to the unpacker) and the NEO's halo in an L1 buffer the host
// allocates per call (halo_addr: the NEO's region at thread * halo_neo_bytes, then a flag word a NEO), which the reader
// publishes by writing the call's epoch into the NEO's flag after its read barrier. Raw LLK (helper bypass): the
// start-up, the buffer descriptors and the operand copy take the input's tile and dtype from the scratchpad, as no
// ring of the kernel carries them. Measured faster with both rings gone.
#include "api/scratchpad.h"
#include "api/semaphore.h"
#include "internal/local_mem/address_access.h"
#include "internal/tt-2xx/quasar/overlay/overlay_addresses.h"
constexpr DataFormat vip_fmt = get_dataformat(scratch::vrows);
constexpr ckernel::TensorShape vip_shape{get_face_r_dim(scratch::vrows), get_face_c_dim(scratch::vrows),
                                         get_num_faces_r_dim(scratch::vrows), get_num_faces_c_dim(scratch::vrows)};
// compute_kernel_hw_startup(cb_input_tiles, ocb) with the formats given, not looked up on a ring: the packer's source
// is DEST's (Float32 on a 32-bit DEST, the input's dtype otherwise: the host's rule for a float input on this part),
// its L1 format the result's, which vertical-first keeps the input's; the packer's MOP is the untilize's, set below.
ALWI void vip_hw_startup() {
    UNPACK((_llk_unpack_configure_binary_<p_unpacr::UNP_A, p_unpacr::UNP_B>(vip_fmt, vip_fmt)));
    MATH((llk_math_pack_sync_init()));
    MATH((_llk_math_srcAB_hw_configure_<DST_ACCUM_MODE>(vip_fmt, vip_fmt)));
    PACK((_llk_pack_hw_configure_<p_pacr::PACK0, DST_ACCUM_MODE>(DST_ACCUM_MODE ? DataFormat::Float32 : vip_fmt,
                                                                  ckernel::ReluConfig::none())));
    PACK((llk_pack_dest_init()));
#ifdef COMPUTE_SEMAPHORE_MAX
    PACK((ckernel::trisc::t6_semaphore_init(ckernel::trisc::semaphore::PACK_UNPACK, 0, COMPUTE_SEMAPHORE_MAX)));
#endif
}
#ifdef TRISC_MATH
// llk_math_eltwise_unary_datacopy without its ring operand (which it reads for nothing but the operand's tile).
ALWI void vip_datacopy(const uint32_t dst) {
    if constexpr (!UnpackToDestEn) {
        _llk_math_eltwise_unary_datacopy_(dst);
    }
}
#endif
#endif
// Regime pack_in_place: the NEO's packer writes each output row straight into the result shard on its own cluster, so
// the program has no cb_pooled_sticks and no writer. Raw LLK (helper bypass): the library packs to a ring's entries
// only, not onto an L1 address the caller names, so the pack descriptor on the shard and its PACR_UNTILIZE
// instructions are the op's own (vsh_direct.h pip_pack_untilize). Measured faster than the ring and the writer.
#if defined(PACK_IN_PLACE) && !defined(VINPLACE)
#error "PACK_IN_PLACE is wired for strided_h's in-place V feed (VINPLACE) only"
#endif
#ifdef SFPU_THREAD
#if !defined(VINPLACE)
#error "SFPU_THREAD is wired for strided_h's in-place V feed (VINPLACE) only"
#endif
// The folds on the NEO's SFPU thread (sfpu_thread.h): a DEST section is math's copies -> the SFPU thread's folds
// -> the pack; tile t of a column block keeps all its operands in slots of its own (the running maximum at t, its other
// operands from vsh_scratch(t)), so the FPU never writes a slot the SFPU still reads.
#include "sfpu_thread.h"
#define VSH_COMMIT() MATH((st_math_commit()))
#define VSH_WAIT() PACK((st_pack_wait()))
#define VSH_RELEASE() PACK((st_pack_release()))
#define VSH_SFPU_WAIT() SFPU_T((ckernel::sfpu::st_sfpu_wait_()))
#define VSH_SFPU_DONE() SFPU_T((ckernel::sfpu::st_sfpu_done_()))
#define VSH_FILL(t) st_fill_neg_inf_tile(t)
#else
#define VSH_COMMIT() tile_regs_commit()
#define VSH_WAIT() tile_regs_wait()
#define VSH_RELEASE() tile_regs_release()
#define VSH_SFPU_WAIT()
#define VSH_SFPU_DONE()
#define VSH_FILL(t) vsh_fill_neg_inf_tile(t)
#endif
#ifdef VINPLACE
// A ring handle only on the thread that moves it: the DataflowBuffer constructor runs dfb_ensure_ready on the
// unpack and pack threads, a poll until every producer of the ring has published it from its firmware, so a handle made
// at the top of the kernel on a ring the reader produces holds the NEO's first operand until the reader's firmware has
// walked its rings. The packer alone reserves and pushes the output ring (the only ring left there).
#define VSH_PRODUCER(x) PACK((x))
#else
#define VSH_PRODUCER(x) x
#endif

void kernel_main() {
    constexpr uint32_t bt = get_arg(args::block_tiles);
    constexpr uint32_t K = get_arg(args::window_extent);  // elements of an output block (kh under separable_fold)
    constexpr uint32_t ncb = get_arg(args::num_channel_blocks);
#ifndef VIP  // strided_h folds cbw tiles at a time; bt is the output row's entries there
    static_assert(bt + 1 <= compute_kernel_lib::DEST_AUTO_LIMIT, "bt accumulators + 1 scratch must fit one DEST section");
#endif
    static_assert(K >= 1);
    const uint32_t rounds = get_arg(args::rounds);  // the same for every NEO of the cluster (pad blocks included)

#ifdef VINPLACE
    // strided_h's in-place feed binds no ring but the output's (no cb_window_sticks, no cb_input_tiles,
    // no cb_vrows; pack_in_place: no cb_pooled_sticks either): the start-up takes the input's tile and dtype from the
    // frames' scratchpad, and the packer's output ring gets its handle on the packer alone.
#if defined(TRISC_PACK) && !defined(PACK_IN_PLACE)
    DataflowBuffer pooled(dfb::cb_pooled_sticks);
#endif
    vip_hw_startup();
#else
    DataflowBuffer win(dfb::cb_window_sticks);
    DataflowBuffer pooled(dfb::cb_pooled_sticks);
    compute_kernel_hw_startup(dfb::cb_window_sticks, dfb::cb_pooled_sticks);
#endif
#ifdef UNTILIZE
    {
        constexpr uint32_t ct = get_arg(args::untilize_tiles);
        const uint32_t untilize_rows = get_arg(args::untilize_rows);
        if (untilize_rows != 0) {
            DataflowBuffer tiles(dfb::cb_input_tiles);
            DataflowBuffer rm(dfb::cb_rm_rows);
            compute_kernel_lib::untilize<
                ct,
                dfb::cb_input_tiles,
                dfb::cb_rm_rows,
                compute_kernel_lib::untilize_config::InitUninitMode::InitAndUninit,
                compute_kernel_lib::untilize_config::WaitMode::WaitBlock,
                compute_kernel_lib::untilize_config::ReconfigureRegisterDatatypeMode::NoReconfigure>(
                tiles, rm, untilize_rows);
        }
    }
#endif
#ifndef VINPLACE
    // (strided_h programs its own unpack, datacopy, SFPU and pack state before its first operand: these would be
    // overwritten unused there, each LLK init draining its thread first.)
    copy_init(dfb::cb_window_sticks);
    binary_max_tile_init();
    pack_init(dfb::cb_pooled_sticks);  // the pack target on this part is set only by pack_init (library gap)

    // The window ring's fold (no window ring under strided_h's in-place feed).
#ifdef CARRY
    // Sections of `units` bt-tile groups: group 0 holds the running maxima (the carry, or element 0 of the first
    // section), groups 1.. the section's new window elements, each in its own slots.
    constexpr uint32_t units = compute_kernel_lib::DEST_AUTO_LIMIT / bt;
    static_assert(units >= 2, "a section holds the carried maxima and at least one window element");
    DataflowBuffer carry(dfb::cb_carry_sticks);
    // The carry ring is float32; the output ring's format may differ (a bfloat16 result): the packer's format is then
    // reprogrammed at each switch, pack_init alone programs only the target.
    constexpr bool reformat = get_arg(args::carry_reformat) != 0;
    // A float32 input is unpacked straight to DEST (UnpackToDestEn): the section's copies run under one loan of
    // math's section to the unpacker (tile_regs_borrow / tile_regs_return), the folds after its return.
    auto fold_block = [&](const uint32_t elems, auto& out, const uint32_t out_id) __attribute__((always_inline)) {
        uint32_t k = 0;
        while (true) {
            uint32_t u = 0;
            tile_regs_acquire();
            tile_regs_borrow<ckernel::DstClient::MATH, ckernel::DstClient::UNPACK>();
            if (k != 0) {  // reload the maxima the previous section carried
                copy_init(dfb::cb_carry_sticks);
                carry.wait_front(bt);
                for (uint32_t t = 0; t < bt; ++t) {
                    copy_tile(dfb::cb_carry_sticks, t, t);
                }
                carry.pop_front(bt);
                copy_init(dfb::cb_window_sticks);
                u = 1;
            }
            for (; u < units && k < elems; ++u, ++k) {
                win.wait_front(bt);
                for (uint32_t t = 0; t < bt; ++t) {
                    copy_tile(dfb::cb_window_sticks, t, u * bt + t);
                }
                win.pop_front(bt);
            }
            tile_regs_return<ckernel::DstClient::MATH, ckernel::DstClient::UNPACK>();
            for (uint32_t v = 1; v < u; ++v) {
                for (uint32_t t = 0; t < bt; ++t) {
                    fold_max_tile(t, v * bt + t, t);
                }
            }
            tile_regs_commit();

            if (k == elems) {
                out.reserve_back(bt);
                tile_regs_wait();
                for (uint32_t t = 0; t < bt; ++t) {
                    pack_tile(t, out_id, t);
                }
                tile_regs_release();
                out.push_back(bt);
                return;
            }
            if constexpr (reformat) {
                pack_reconfig_data_format(dfb::cb_carry_sticks);
            }
            pack_init(dfb::cb_carry_sticks);
            carry.reserve_back(bt);
            tile_regs_wait();
            for (uint32_t t = 0; t < bt; ++t) {
                pack_tile(t, dfb::cb_carry_sticks, t);
            }
            tile_regs_release();
            carry.push_back(bt);
            if constexpr (reformat) {
                pack_reconfig_data_format(out_id);
            }
            pack_init(out_id);
        }
    };
#else
    constexpr uint32_t scratch = bt;
    // Window elements folded per SFPU pass (the N-operand fold, knob FOLD_GROUP): up to fold_group, as many as
    // the DEST slots beside the bt maxima hold, at most 3 (fold_max_n_tile), and never across the end of this NEO's
    // slice of cb_window_sticks (wdepth elements of bt entries): a group's tiles are indexed from the ring's front.
    constexpr uint32_t wdepth = get_arg(args::window_depth);
    constexpr uint32_t fold_scratch = compute_kernel_lib::DEST_AUTO_LIMIT - bt;
    constexpr uint32_t fold_group = get_arg(args::fold_group);
    constexpr uint32_t fold_chunk0 = fold_scratch < fold_group ? fold_scratch : fold_group;
    constexpr uint32_t fold_chunk = fold_chunk0 < 3 ? fold_chunk0 : 3;
#ifndef VIP  // strided_h never calls fold_block; its bt is the output row's entries and may fill DEST
    static_assert(fold_chunk >= 1);
#endif
    uint32_t win_pos = 0;  // this NEO's front in cb_window_sticks, in elements, modulo wdepth
    // fold_window over `elems` window elements, then store_pooled to `out` (ring `out_id`).
    auto fold_block = [&](const uint32_t elems, auto& out, const uint32_t out_id) __attribute__((always_inline)) {
        tile_regs_acquire();
        win.wait_front(bt);
        for (uint32_t t = 0; t < bt; ++t) {
            copy_tile(dfb::cb_window_sticks, t, t);
        }
        win.pop_front(bt);
        win_pos = win_pos + 1 == wdepth ? 0 : win_pos + 1;
        for (uint32_t k = 1; k < elems;) {
            uint32_t n = (elems - k) < fold_chunk ? (elems - k) : fold_chunk;
            n = n < wdepth - win_pos ? n : wdepth - win_pos;
            win.wait_front(n * bt);
            for (uint32_t t = 0; t < bt; ++t) {
                for (uint32_t j = 0; j < n; ++j) {
                    copy_tile(dfb::cb_window_sticks, j * bt + t, scratch + j);
                }
                fold_max_n_tile(t, scratch, n);
            }
            win.pop_front(n * bt);
            win_pos += n;
            win_pos = win_pos == wdepth ? 0 : win_pos;
            k += n;
        }
        tile_regs_commit();

        out.reserve_back(bt);
        tile_regs_wait();
        for (uint32_t t = 0; t < bt; ++t) {
            pack_tile(t, out_id, t);
        }
        tile_regs_release();
        out.push_back(bt);
    };
#endif
#endif  // !VINPLACE

#ifdef SEPARABLE
    // The horizontal pass: input rows of the cluster's box, max over kw.
    constexpr uint32_t Kw = get_arg(args::row_extent);
    const uint32_t h_blocks = get_arg(args::h_blocks);
    if (h_blocks != 0) {
        DataflowBuffer hmax(dfb::cb_hmax_sticks);
        pack_init(dfb::cb_hmax_sticks);
        for (uint32_t blk = 0; blk < h_blocks; ++blk) {
            fold_block(Kw, hmax, dfb::cb_hmax_sticks);
        }
        pack_init(dfb::cb_pooled_sticks);
    }
#endif
#ifdef VFIRST
    {
        constexpr uint32_t ct = get_arg(args::untilize_tiles);
        constexpr uint32_t vkh = get_arg(args::vfold_extent);
        constexpr uint32_t slots = get_arg(args::v_slots);
        constexpr uint32_t cbw = get_arg(args::v_block_tiles);  // DEST column block: cbw maxima + 1 scratch tile
        constexpr uint32_t Pb = get_arg(args::block_positions);
        constexpr uint32_t W_out = get_arg(args::out_w);
        static_assert(ncb == 1 && ct % cbw == 0 && cbw + 1 <= compute_kernel_lib::DEST_AUTO_LIMIT, "vertical-first plan");
        constexpr uint32_t row_tiles = vkh * slots * ct;  // operand tiles of one V row: (slot, window row, tile column)
        const uint32_t v_rows = get_arg(args::v_rows);
        const uint32_t v_j0 = get_arg(args::v_j0);
        const uint32_t neo_positions = get_arg(args::neo_positions);
        constexpr uint32_t lookahead = get_arg(args::v_lookahead);
        // V rows output blocks [0, x] reach (the reader's schedule is the same function).
        auto rows_upto = [&](uint32_t x) __attribute__((always_inline)) -> uint32_t {
            const uint32_t end = (x + 1) * Pb < neo_positions ? (x + 1) * Pb : neo_positions;
            const uint32_t rows = (v_j0 + end - 1) / W_out + 1;
            return rows < v_rows ? rows : v_rows;
        };
        // Knob VFIRST_REAL_ROW_FOLDS: slot q holds the image row's columns [32q, 32q + 32) in its tile rows, whole or
        // recomposed, and its rows past the image row (W - 32q of them are real) are never read for a real output, so
        // the SFPU folds only the real ones (W = 112: the last slot's 16).
        constexpr uint32_t img_w = get_arg(args::img_w_vf);
        constexpr bool real_rows_only = get_arg(args::real_row_folds) != 0;
        auto vslot_mode = [&](uint32_t q) __attribute__((always_inline)) -> uint32_t {
            return real_rows_only && img_w < q * 32 + 32 ? img_w - q * 32 : FOLD_ALL_ROWS;
        };
        // N-operand fold: the operands beside the cbw running maxima go to the scratch slots, up to 3 at a
        // time, and one SFPU pass folds them into the maximum's slot.
        constexpr uint32_t vscratch = compute_kernel_lib::DEST_AUTO_LIMIT - cbw;
        constexpr uint32_t chunk = vscratch < 3 ? vscratch : 3;
        static_assert(chunk >= 1);
        // The V fold of one column block of a slot: the slot's operand t0 + a * ct + t is window row a's tile t.
#ifndef VINPLACE  // the in-place feed binds no cb_input_tiles
        auto vfold_block = [&](const uint32_t t0, const uint32_t vq) __attribute__((always_inline)) {
            for (uint32_t t = 0; t < cbw; ++t) {
                copy_tile(dfb::cb_input_tiles, t0 + t, t);
            }
            for (uint32_t t = 0; t < cbw; ++t) {
                for (uint32_t a = 1; a < vkh; a += chunk) {
                    const uint32_t n = (vkh - a) < chunk ? (vkh - a) : chunk;
                    for (uint32_t j = 0; j < n; ++j) {
                        copy_tile(dfb::cb_input_tiles, t0 + (a + j) * ct + t, cbw + j);
                    }
                    fold_max_n_tile(t, cbw, n, vq);
                }
            }
        };
        DataflowBuffer tiles(dfb::cb_input_tiles);
#endif
#ifdef VIP
        {
            constexpr uint32_t fslots = get_arg(args::frame_slots);  // slots of a frame after its guard slot
            constexpr uint32_t F = (1 + fslots) * ct;                 // frame tiles (one ring entry)
            static_assert(F >= 2 * ct, "a frame holds the guard slot and the V row");
            constexpr uint32_t groups = get_arg(args::h_groups);      // tile groups of 32 output columns per output row
            constexpr uint32_t out_bt = groups * ct;                  // pooled entries of an output row
            constexpr uint32_t kw = get_arg(args::row_extent);
            constexpr int32_t sw = get_arg(args::stride_w);
            constexpr int32_t dw = get_arg(args::dilation_w);
            constexpr int32_t left = get_arg(args::pad_left);
            constexpr uint32_t depth = get_arg(args::vsh_depth);      // frames per NEO in cb_vrows
            constexpr uint32_t la = get_arg(args::vsh_lookahead);
            constexpr uint32_t guard = TILE_DIM_VSH * ct;             // the guard slot, in rows one tile wide
            static_assert(la < depth && block_tiles_vsh_check<bt, out_bt>(), "strided-h plan");
            static_assert(left <= static_cast<int32_t>(TILE_DIM_VSH), "the guard slot covers the left padding");
            // The guard slot's -inf is filled in the scratch slots of the V row's first slot section and packed from
            // there: the slots past the cbw maxima hold operand tiles the FPU wrote in that section (the SFPU
            // may write only such a slot), cbw of them when the section has room for 2 cbw tiles and the first fold
            // pass copies at least cbw operands; otherwise the guard keeps a DEST section of its own.
            constexpr uint32_t first_pass = (vkh - 1) < chunk ? (vkh - 1) : chunk;
            constexpr bool guard_in_scratch = 2 * cbw <= compute_kernel_lib::DEST_AUTO_LIMIT && first_pass >= cbw;
#ifdef VINPLACE
            // The NEO's frames: depth frames of F tiles from vr_l1 (bytes) in the frames' scratchpad; a frame's
            // row index (rows one tile wide, the descriptors' unit, whatever the dtype) is its slot * F * 32.
            constexpr uint32_t vr_frame_rows = F * TILE_DIM_VSH;
#if defined(TRISC_PACK) || defined(TRISC_UNPACK)
            Scratchpad<uint32_t> vpad(scratch::vrows);
            const uint32_t vr_l1 = static_cast<uint32_t>(local_mem::detail::AddressAccess::address(vpad.local_mem())) +
                                   get_my_thread_id() * get_arg(args::vrows_neo_bytes);
            Semaphore<> vsem(sem::vrows_full);  // frames packed and not yet read (the packer up, the unpacker down)
#endif
#ifdef TRISC_PACK
            uint32_t vr_frame = 0;  // the frame slot V row k packs: k % depth
#endif
#ifdef TRISC_UNPACK
            const ckernel::TensorShape vshape = vip_shape;
            constexpr uint32_t vr_fmt = static_cast<uint32_t>(vip_fmt);
            // The NEO's halo region and its flag word (after the C regions), both as the host's buffer lays them out.
            constexpr uint32_t halo_neo_bytes = get_arg(args::halo_neo_bytes);
            const uint32_t halo_l1 = get_arg(args::halo_addr) + get_my_thread_id() * halo_neo_bytes;
            const uint32_t halo_flag = get_arg(args::halo_addr) + get_arg(args::compute_threads) * halo_neo_bytes +
                                       get_my_thread_id() * 16;
            uint32_t vbase = 0;  // L1 index (rows one tile wide) of the open frame's stick 0
            uint32_t vr_hframe = 0;  // the frame slot the next H pass reads
#endif
#else
            DataflowBuffer vrows(dfb::cb_vrows);
#ifdef TRISC_UNPACK
            const uint32_t vid = get_operand_id(dfb::cb_vrows);
            const ckernel::TensorShape vshape = get_operand_tensor_shape(vid);
            uint32_t vbase = 0;  // L1 index (rows one tile wide) of the open frame's stick 0
#endif
#endif  // VINPLACE
        // Both passes' programs, set once (vsh_direct.h): the unpacker's MOP (bank 0) the V pass's unary operand
        // unpack of cb_input_tiles, the tilize registers of the H pass's strided unpack of the frames (row pitch sw
        // sticks), whose instructions are issued without the MOP; the math datacopy (A2D, the same format for both)
        // and the SFPU addressing; the packer's MOP the untilize to the frames, its instructions issued without it
        // for the output rows. The unpack thread's two descriptors: BFD_ID_UNP0 the V pass's operands (cb_input_tiles,
        // or the resident shard under the in-place feed), BFD_ID_UNP1 the frames (UNPACKER1 reads no descriptor in
        // this kernel); under the in-place feed BFD_ID_UNP1 also takes the halo for a V row that reads it (vfold), and
        // the frames back before the next H pass (hfold). The packer's one descriptor, BFD_ID_PACK0, is the frames'
        // in a V pass and the output's in an H pass, re-programmed at the start of each.
#ifdef TRISC_UNPACK
            constexpr uint32_t bfd_v = ckernel::trisc::BFD_ID_UNP1;
            {
#ifdef VINPLACE
                ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(
                    vshape, get_arg(args::vip_shard_addr) >> 4, vr_fmt);  // the shard's tile and dtype (the input's)
                // No SrcB clear: the datacopy below is a MOVA2D, which reads SrcA alone. Its MOP is never run here (the
                // operands are unpacked by vip_unpack_*); the init sets the unpacker's registers.
                _llk_unpack_unary_operand_init_<p_unpacr::UNP_A, false, false>(ckernel::trisc::BFD_ID_UNP0, vshape, 1);
                ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1>(vshape, vr_l1 >> 4, vr_fmt);
#else
                const uint32_t in_id = get_operand_id(dfb::cb_input_tiles);
                llk_unpack_program_bfd<ckernel::trisc::BFD_ID_UNP0>(in_id);
                // No SrcB clear: the datacopy below is a MOVA2D, which reads SrcA alone.
                _llk_unpack_unary_operand_init_<p_unpacr::UNP_A, false, false>(
                    ckernel::trisc::BFD_ID_UNP0, get_operand_tensor_shape(in_id), 1);
                llk_unpack_program_bfd<ckernel::trisc::BFD_ID_UNP1>(vid);
#endif
                vsh_unpack_tilize_regs(sw * ct, vshape);
            }
#endif
#ifdef VINPLACE
            MATH((_configure_alu_cfg_<AluCfgType::DEFAULT, DST_ACCUM_MODE>(vip_fmt, vip_fmt)));
            MATH((_llk_math_eltwise_unary_datacopy_init_<DataCopyType::A2D, DST_ACCUM_MODE>(
                vip_shape.num_faces_r_dim * vip_shape.num_faces_c_dim * vip_shape.face_r_dim, 1)));
#else
            MATH((llk_math_eltwise_unary_datacopy_init<
                  DataCopyType::A2D, DST_ACCUM_MODE, BroadcastType::NONE, UnpackToDestEn>(dfb::cb_input_tiles)));
#endif
            binary_max_tile_init();
            MATH((vsh_mov_datacopy_init()));  // the operand copy a MOVA2D, not the 32-bit DEST's ELWADD
#ifdef SFPU_THREAD
            MATH((st_math_init()));
            SFPU_T((ckernel::sfpu::st_sfpu_init_()));
            static_assert(cbw * vkh <= compute_kernel_lib::DEST_AUTO_LIMIT && cbw * kw <= compute_kernel_lib::DEST_AUTO_LIMIT &&
                              vkh >= 2 && kw >= 2 && vkh <= 4 && kw <= 4,
                          "SFPU_THREAD: every tile of a column block holds its whole window in slots of its own");
#endif
            // Tile t's first operand slot past the running maxima: its own window - 1 slots on the SFPU thread (one
            // fold pass a tile), slot cbw's shared chunk otherwise.
            auto vsh_scratch = [&](const uint32_t t, const uint32_t window) __attribute__((always_inline)) -> uint32_t {
#ifdef SFPU_THREAD
                return cbw + t * (window - 1);
#else
                (void)t;
                (void)window;
                return cbw;
#endif
            };
            (void)vsh_scratch;
#ifdef TRISC_PACK
#ifdef VINPLACE
            LLK_ASSERT(!_llk_pack_untilize_is_strided_(vip_shape), "vsh: 32x32 tiles only");
            const ckernel::TensorShape vr_shape = vip_shape;  // the frames' (and the result's) 32x32 tiles
            auto pack_to_frames = [&]() __attribute__((always_inline)) {
                ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(
                    vr_shape, vr_l1 >> 4, static_cast<uint32_t>(vip_fmt));
            };
            pack_to_frames();
            _llk_pack_untilize_init_<ct, cbw>(ckernel::trisc::BFD_ID_PACK0, vr_shape);
#ifdef PACK_IN_PLACE
            // pack_in_place: the packer's descriptor in an H pass on the result shard (its row of this
            // cluster's first output position, a per-call runtime arg), in the result's dtype (the input's). Output
            // row r of the cluster (NEO-local row r - row_off, folded in vip_rot's order) is packed at stick r * W_out,
            // a stick ct tile widths (one aligned result page) apart; the untilize stride registers are the frames'
            // (full_ct_dim = ct for both). A pad row (past the cluster's real output rows) is folded, not packed; a
            // NEO whose bit of neo_mask is clear (a test probe) packs nothing.
            const uint32_t pip_out_16B = get_arg(args::pip_out_addr) >> 4;
            auto pack_to_out = [&]() __attribute__((always_inline)) {
                ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(
                    vip_shape, pip_out_16B, static_cast<uint32_t>(vip_fmt));
            };
            const uint32_t pip_v_rows = get_arg(args::v_rows);
            const uint32_t pip_row_off = get_my_thread_id() * get_arg(args::vr_rows);
            const uint32_t pip_cluster_rows = get_arg(args::vr_real);
            const uint32_t pip_real =
                ((get_arg(args::neo_mask) >> get_my_thread_id()) & 1u) == 0 ? 0
                : pip_cluster_rows > pip_row_off
                    ? (pip_cluster_rows - pip_row_off < pip_v_rows ? pip_cluster_rows - pip_row_off : pip_v_rows)
                    : 0;
            uint32_t pip_r = (get_arg(args::vip_rot) >> (8 * get_my_thread_id())) & 0xffu;  // the next row packed
#else
            const uint32_t po_out = get_output_id(dfb::cb_pooled_sticks);
            LLK_ASSERT(!_llk_pack_untilize_is_strided_(get_output_tensor_shape(po_out)), "vsh: 32x32 tiles only");
            auto pack_to_out = [&]() __attribute__((always_inline)) { llk_pack_program_bfd(po_out); };
#endif
#else
            const uint32_t po_out = get_output_id(dfb::cb_pooled_sticks);
            LLK_ASSERT(!_llk_pack_untilize_is_strided_(get_output_tensor_shape(po_out)), "vsh: 32x32 tiles only");
            auto pack_to_out = [&]() __attribute__((always_inline)) { llk_pack_program_bfd(po_out); };
            const uint32_t vr_out = get_output_id(dfb::cb_vrows);
            auto pack_to_frames = [&]() __attribute__((always_inline)) { llk_pack_program_bfd(vr_out); };
            pack_to_frames();
            _llk_pack_untilize_init_<ct, cbw>(ckernel::trisc::BFD_ID_PACK0, get_output_tensor_shape(vr_out));
#endif
#endif
            // A tile group's first output column: 32 apart, but under pack_in_place the last group of a row whose width
            // is not a multiple of 32 ends at W_out (starts at W_out - 32), so no pack writes past the row; the group
            // before it then folds only its rows up to the last group's first column (the rest is packed over by it).
#ifdef PACK_IN_PLACE
            constexpr bool pip_shift = W_out % TILE_DIM_VSH != 0;
            static_assert(!pip_shift || W_out > TILE_DIM_VSH, "pack_in_place: a row narrower than a tile group");
#else
            constexpr bool pip_shift = false;
#endif
            auto group_col0 = [&](const uint32_t grp) __attribute__((always_inline)) -> uint32_t {
                return pip_shift && grp + 1 == groups ? W_out - TILE_DIM_VSH : grp * TILE_DIM_VSH;
            };
#ifdef VINPLACE
            // V operands read in place (regime vrow_in_place; vip_inplace.h): every operand tile of a V row is unpacked
            // straight from the resident input shard (a buffer descriptor on the shard's L1 address) or, for a window
            // row that is not wholly resident (the halo), from the NEO's region of the halo buffer, where the reader
            // staged the NEO's halo tile-rows (whole tiles, (tr - htr_lo) * ct + c) once at the start. A mid-tile row's
            // slot is composed face by face in SrcA. The NEO walks its V rows from V row `rot` on and wraps (vip_rot, a
            // byte per NEO): the host puts a NEO's halo-dependent leading V rows last, so it starts with the others and
            // not after the reader's halo copy; the writer walks its blocks with the same rotation.
            constexpr int32_t Himg = get_arg(args::img_h_vr);
            constexpr uint32_t Hout = get_arg(args::out_h_vr);
            constexpr int32_t shv = get_arg(args::stride_h_vr);
            constexpr int32_t topv = get_arg(args::pad_top_vr);
            constexpr int32_t dhv = get_arg(args::dilation_h_vip);
            constexpr uint32_t rp = get_arg(args::row_pitch_vip);
            constexpr uint32_t halo_tiles = get_arg(args::vip_halo_tiles);
#ifdef TRISC_UNPACK
            const uint32_t row_off = get_my_thread_id() * get_arg(args::vr_rows);
            const uint32_t cluster_rows = get_arg(args::vr_real);
            const uint32_t real_rows =
                cluster_rows > row_off ? (cluster_rows - row_off < v_rows ? cluster_rows - row_off : v_rows) : 0;
            const uint32_t rot = (get_arg(args::vip_rot) >> (8 * get_my_thread_id())) & 0xffu;
            uint32_t vn0 = get_arg(args::vr_n0), vi0 = get_arg(args::vr_i0) + row_off;  // V row 0's image, output row
            while (vi0 >= Hout) {
                vi0 -= Hout;
                ++vn0;
            }
            const uint32_t res_lo = get_arg(args::vip_res_lo), res_hi = get_arg(args::vip_res_hi);
            constexpr uint32_t bfd_s = ckernel::trisc::BFD_ID_UNP0;  // the resident shard (programmed above)
            constexpr uint32_t bfd_h =
                ckernel::trisc::BFD_ID_UNP1;  // the halo, while a V row reads it; else the frames
            bool unp1_halo = false;           // BFD_ID_UNP1 holds the halo (not the frames)
            // The NEO's halo: the first tile-row of its window rows that are not wholly resident (the reader's range),
            // found when the NEO first reads a halo row (a NEO without halo never walks it).
            uint32_t htr_lo = 0xffffffffu;
            auto find_htr_lo = [&]() {
                uint32_t vn = vn0, vi = vi0;
                for (uint32_t k = 0; k < real_rows; ++k) {
                    for (int32_t a = 0; a < static_cast<int32_t>(vkh); ++a) {
                        const VipRowTiles rt =
                            vip_row_tiles<rp, img_w>(vip_window_row<Himg, shv, topv, dhv>(vn, vi, a));
                        if (!(rt.first >= res_lo && rt.last < res_hi) && rt.first < htr_lo) {
                            htr_lo = rt.first;
                        }
                    }
                    if (++vi == Hout) {
                        vi = 0;
                        ++vn;
                    }
                }
            };
            bool halo_ready = false;
            uint32_t vn = vn0, vi = vi0, kr = 0;  // the next V row to fold: its image, output row, index
            for (; kr < rot; ++kr) {
                if (++vi == Hout) {
                    vi = 0;
                    ++vn;
                }
            }
            uint32_t op_base[vkh] = {}, op_str[vkh] = {}, op_bfd[vkh] = {};  // window row a: (tr0, 0)'s index, stride, descriptor
            bool op_align[vkh] = {};
            // The open slot's operand tiles: window row a, tile column c -> its (first, second-half) tile index.
            uint32_t op_t0[vkh][ct], op_t1[vkh][ct];
            auto slot_table = [&](const uint32_t q) __attribute__((always_inline)) {
                const bool second = q * 32 + 16 < img_w;  // a mid-tile slot's second half lies in the row
                for (uint32_t a = 0; a < vkh; ++a) {
                    uint32_t i = op_base[a] + q * ct * op_str[a];
                    for (uint32_t c = 0; c < ct; ++c, i += op_str[a]) {
                        op_t0[a][c] = i;
                        op_t1[a][c] = second ? i + ct * op_str[a] : i;
                    }
                }
            };
#endif
            // Window row a's operand tile (slot q, tile column c) -> DEST slot dst.
            auto unpack_operand = [&](const uint32_t a, const uint32_t q, const uint32_t c, const uint32_t dst)
                __attribute__((always_inline)) {
#ifdef TRISC_UNPACK
                if (op_align[a]) {
                    vip_unpack_tile(op_bfd[a], op_t0[a][c]);
                } else {
                    vip_unpack_halves(op_bfd[a], op_t0[a][c], op_t1[a][c]);
                }
#endif
                MATH((vip_datacopy(dst)));
            };
#define VR_PACK(blk, dst) vsh_pack_untilize_frame<cbw, ct>(vr_shape, vr_frame * vr_frame_rows, blk, dst)
            auto vfold = [&](uint32_t k) __attribute__((always_inline)) {
                PACK((pack_to_frames()));  // the packer's descriptor on the frames (the H pass had the output's)
#ifdef TRISC_UNPACK
                if (kr == v_rows) {  // the rotation wraps to V row 0
                    kr = 0;
                    vn = vn0;
                    vi = vi0;
                }
                if (kr < real_rows) {
                    bool halo = false;
                    for (int32_t a = 0; a < static_cast<int32_t>(vkh); ++a) {
                        const VipRowTiles rt =
                            vip_row_tiles<rp, img_w>(vip_window_row<Himg, shv, topv, dhv>(vn, vi, a));
                        op_align[a] = rt.aligned;
                        if (rt.first >= res_lo && rt.last < res_hi) {
                            op_bfd[a] = bfd_s;
                            op_str[a] = 1;
                            op_base[a] = (rt.first - res_lo) * ct;
                        } else {
                            if constexpr (halo_tiles != 0) {
                                if (!halo_ready) {
                                    find_htr_lo();
                                    // The reader's flag: this call's epoch once the NEO's halo has landed;
                                    // cleared once seen, so no later buffer at this address finds this call's epoch.
                                    const uint32_t epoch = get_arg(args::halo_epoch);
                                    volatile uint32_t* const flag =
                                        reinterpret_cast<volatile uint32_t*>(halo_flag + MEM_L1_UNCACHED_BASE);
                                    while (*flag != epoch) {
                                    }
                                    *flag = 0;
                                    halo_ready = true;
                                }
                            }
                            op_bfd[a] = bfd_h;
                            op_str[a] = 1;
                            op_base[a] = (rt.first - htr_lo) * ct;
                            halo = true;
                        }
                    }
                    if (halo && !unp1_halo) {
                        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1>(vshape, halo_l1 >> 4, vr_fmt);
                        unp1_halo = true;
                    }
                    if (++vi == Hout) {
                        vi = 0;
                        ++vn;
                    }
                } else {  // a pad row: folded, never written; any resident tile
                    for (uint32_t a = 0; a < vkh; ++a) {
                        op_bfd[a] = bfd_s;
                        op_str[a] = 1;
                        op_base[a] = 0;
                        op_align[a] = true;
                    }
                }
                ++kr;
#endif
                // The guard slot's -inf: filled once, at the NEO's first V row, and packed from there into
                // the guard slot of every frame and every column block (the frames are the NEO's own scratchpad, so a
                // frame no V row has packed yet may be written). No V pack writes a guard slot, so each keeps its -inf
                // for every later use of its frame: one SFPU fill a NEO instead of one per (frame, column block).
                const bool guard_now = k == 0;
#define VR_PACK_GUARD(dst)                                                                 \
    for (uint32_t gf = 0; gf < depth; ++gf) {                                              \
        for (uint32_t gb = 0; gb < ct / cbw; ++gb) {                                       \
            vsh_pack_untilize_frame<cbw, ct>(vr_shape, gf * vr_frame_rows, gb, dst);       \
        }                                                                                  \
    }
                if constexpr (!guard_in_scratch) {
                    if (guard_now) {
#ifdef TRISC_UNPACK
                        slot_table(0);
#endif
                        tile_regs_acquire();
                        for (uint32_t t = 0; t < cbw; ++t) {
                            // A DEST slot the SFPU writes must hold a tile the FPU wrote in this section.
                            unpack_operand(0, 0, t, t);
                        }
                        VSH_SFPU_WAIT();
                        for (uint32_t t = 0; t < cbw; ++t) {
                            VSH_FILL(t);
                        }
                        VSH_SFPU_DONE();
                        VSH_COMMIT();
                        VSH_WAIT();
                        PACK(VR_PACK_GUARD(0));
                        VSH_RELEASE();
                    }
                }
                for (uint32_t q = 0; q < slots; ++q) {
                    const uint32_t vq = vslot_mode(q);
#ifdef TRISC_UNPACK
                    slot_table(q);
#endif
                    for (uint32_t cb = 0; cb < ct / cbw; ++cb) {
                        tile_regs_acquire();
#ifdef SFPU_THREAD
                        // Every operand of the section first (math), then every fold (SFPU thread).
                        for (uint32_t t = 0; t < cbw; ++t) {
                            unpack_operand(0, q, cb * cbw + t, t);
                            for (uint32_t a = 1; a < vkh; ++a) {
                                unpack_operand(a, q, cb * cbw + t, vsh_scratch(t, vkh) + a - 1);
                            }
                        }
                        VSH_SFPU_WAIT();
                        for (uint32_t t = 0; t < cbw; ++t) {
                            st_fold_max_n_tile(t, vsh_scratch(t, vkh), vkh - 1, vq);
                        }
#else
                        for (uint32_t t = 0; t < cbw; ++t) {
                            unpack_operand(0, q, cb * cbw + t, t);
                        }
                        for (uint32_t t = 0; t < cbw; ++t) {
                            for (uint32_t a = 1; a < vkh; a += chunk) {
                                const uint32_t n = (vkh - a) < chunk ? (vkh - a) : chunk;
                                for (uint32_t j = 0; j < n; ++j) {
                                    unpack_operand(a + j, q, cb * cbw + t, cbw + j);
                                }
                                fold_max_n_tile(t, cbw, n, vq);
                            }
                        }
#endif
                        const bool guard_here = guard_in_scratch && q == 0 && cb == 0 && guard_now;
                        if (guard_here) {
                            for (uint32_t t = 0; t < cbw; ++t) {
                                VSH_FILL(cbw + t);
                            }
                        }
                        VSH_SFPU_DONE();
                        VSH_COMMIT();
                        VSH_WAIT();
                        PACK((VR_PACK(((q + 1) * TILE_DIM_VSH * ct) / cbw + cb, 0)));
                        if (guard_here) {
                            PACK(VR_PACK_GUARD(cbw));
                        }
                        VSH_RELEASE();
                    }
                }
#undef VR_PACK_GUARD
                PACK((vsem.up(1)));  // after the packer's writes of the frame (its STALLWAIT on the packer)
                PACK((vr_frame = vr_frame + 1 == depth ? 0 : vr_frame + 1));
            };
#undef VR_PACK
#elif defined(VREUSE)
            // Shared window rows (knob VROW_REUSE): the reader copies each input row the NEO's V rows need
            // once, into the slot batches of the first V row that needs it (a batch per (V row, slot) of vkh*ct
            // entries, the V row's new rows at r*ct). V row k folds its window rows from its own batches and from those
            // of up to vreuse_lag V rows before it. At the end of V row k the NEO pops, a V row's batches a call, those
            // whose rows all end before V row k + 1's first (the front is always a V row's first batch). The ring holds
            // nbv V rows of batches per NEO (nbv*slots batches, so a V row's batches never wrap: the TRISC cursor goes
            // back to the ring's base after an op that reaches its end, so no op may straddle it); an operand's index
            // from the front is taken modulo the ring here, since copy_tile adds it to the front without wrapping (an
            // index past the ring overflows the unpacker's tile-index field).
            constexpr int32_t Himg = get_arg(args::img_h_vr);
            constexpr uint32_t Hout = get_arg(args::out_h_vr);
            constexpr int32_t shv = get_arg(args::stride_h_vr);
            constexpr int32_t topv = get_arg(args::pad_top_vr);
            constexpr int32_t khv = static_cast<int32_t>(vkh);
            constexpr uint32_t nbv = get_arg(args::vr_depth);
            constexpr uint32_t hist = get_arg(args::vr_hist);
            static_assert(nbv >= 1 && hist >= 2 && (hist & (hist - 1)) == 0, "vrow_reuse ring");
            constexpr uint32_t B = vkh * ct;  // entries of a batch
            // Only the unpack thread keeps the feed's state: the window rows' indices, the waits and the pops are its
            // alone (the math and pack threads ignore a copy_tile's source index, wait_front and pop_front).
#ifdef TRISC_UNPACK
            // The NEO's first output row and its real output rows, from the cluster's (no division: v_j0 == 0).
            const uint32_t row_off = get_my_thread_id() * get_arg(args::vr_rows);
            const uint32_t cluster_rows = get_arg(args::vr_real);
            const uint32_t real_rows =
                cluster_rows > row_off ? (cluster_rows - row_off < v_rows ? cluster_rows - row_off : v_rows) : 0;
            uint32_t vn = get_arg(args::vr_n0), vi = get_arg(args::vr_i0) + row_off;  // the next V row's image, row
            while (vi >= Hout) {
                vi -= Hout;
                ++vn;
            }
            int32_t h_nlo[hist], h_hi[hist];  // V row k's new rows [h_nlo, h_hi] at k mod hist
            int32_t prev_hi = -1;
            uint32_t fk = 0;   // the front: the oldest V row whose batches are still in the ring
            uint32_t pvf = 0;  // fk mod nbv: its position in the ring, in V rows of batches
            uint32_t pv = 0;   // k mod nbv
#endif
            // The V fold of one column block of a slot: window row a's tile t at idx[a] + t0 + t from the front.
            auto vfold_block_at = [&](const uint32_t* idx, const uint32_t t0, const uint32_t vq)
                __attribute__((always_inline)) {
                for (uint32_t t = 0; t < cbw; ++t) {
                    copy_tile(dfb::cb_input_tiles, idx[0] + t0 + t, t);
                }
                for (uint32_t t = 0; t < cbw; ++t) {
                    for (uint32_t a = 1; a < vkh; a += chunk) {
                        const uint32_t n = (vkh - a) < chunk ? (vkh - a) : chunk;
                        for (uint32_t j = 0; j < n; ++j) {
                            copy_tile(dfb::cb_input_tiles, idx[a + j] + t0 + t, cbw + j);
                        }
                        fold_max_n_tile(t, cbw, n, vq);
                    }
                }
            };
            auto vfold = [&](uint32_t k) __attribute__((always_inline)) {
                PACK((pack_to_frames()));  // the packer's descriptor on the frames (the H pass had the output's)
                uint32_t base[vkh] = {};  // window row a's tile 0 in slot 0, from the front (modulo 2^32)
                uint32_t w0 = 0;
#ifdef TRISC_UNPACK
                int32_t lo_next = INT32_MAX;
                const uint32_t hk = k & (hist - 1);
                if (k < real_rows) {
                    const int32_t img = static_cast<int32_t>(vn) * Himg;
                    const int32_t r0 = static_cast<int32_t>(vi) * shv - topv;
                    const int32_t lo_k = img + (r0 > 0 ? r0 : 0);
                    const int32_t hi_k = img + (r0 + khv - 1 < Himg - 1 ? r0 + khv - 1 : Himg - 1);
                    h_nlo[hk] = lo_k > prev_hi + 1 ? lo_k : prev_hi + 1;
                    h_hi[hk] = hi_k;
                    prev_hi = hi_k;
                    if (++vi == Hout) {
                        vi = 0;
                        ++vn;
                    }
                    if (k + 1 < real_rows) {
                        const int32_t r1 = static_cast<int32_t>(vi) * shv - topv;
                        lo_next = static_cast<int32_t>(vn) * Himg + (r1 > 0 ? r1 : 0);
                    }
                    for (uint32_t a = 0; a < vkh; ++a) {
                        int32_t g = img + r0 + static_cast<int32_t>(a);
                        g = g < lo_k ? lo_k : (g > hi_k ? hi_k : g);
                        uint32_t dk = 0;  // V rows back to the one that brought row g
                        while (g < h_nlo[(k - dk) & (hist - 1)]) {
                            ++dk;
                        }
                        const uint32_t pk = pv >= dk ? pv - dk : pv + nbv - dk;
                        base[a] = (pk - pvf) * (slots * B) +
                                  static_cast<uint32_t>(g - h_nlo[(k - dk) & (hist - 1)]) * ct;
                    }
                } else {  // a pad row: its own batches, folded and not written
                    h_nlo[hk] = 1;
                    h_hi[hk] = 0;
                    for (uint32_t a = 0; a < vkh; ++a) {
                        base[a] = (pv - pvf) * (slots * B) + a * ct;
                    }
                }
                // Batches up to (k, q) landed: counted from the front.
                w0 = (k - fk) * (slots * B) + B;
#endif
                tiles.wait_front(w0);
                vrows.reserve_back(1);
                const bool guard_now = k < depth;  // the first use of this frame position: its guard slot gets -inf
                if constexpr (!guard_in_scratch) {
                    if (guard_now) {
                        for (uint32_t cb = 0; cb < ct / cbw; ++cb) {
                            tile_regs_acquire();
                            for (uint32_t t = 0; t < cbw; ++t) {
                                // A DEST slot the SFPU writes must hold a tile the FPU wrote in this section (the
                                // simulator stops on a slot of unknown format): copy an operand tile in, then fill.
                                copy_tile(dfb::cb_input_tiles, t, t);
                                vsh_fill_neg_inf_tile(t);
                            }
                            tile_regs_commit();
                            tile_regs_wait();
                            PACK((vsh_pack_untilize<cbw, ct, true>(0, vr_out, cb, 0)));
                            tile_regs_release();
                        }
                    }
                }
                for (uint32_t q = 0; q < slots; ++q) {
                    const uint32_t vq = vslot_mode(q);
                    uint32_t idx[vkh];
                    for (uint32_t a = 0; a < vkh; ++a) {
                        idx[a] = base[a] + q * B;
                    }
#ifdef TRISC_UNPACK
                    if (q != 0) {
                        tiles.wait_front(w0 + q * B);
                    }
#endif
                    for (uint32_t cb = 0; cb < ct / cbw; ++cb) {
                        tile_regs_acquire();
                        vfold_block_at(idx, cb * cbw, vq);
                        const bool guard_here = guard_in_scratch && q == 0 && guard_now;
                        if (guard_here) {
                            for (uint32_t t = 0; t < cbw; ++t) {
                                vsh_fill_neg_inf_tile(cbw + t);
                            }
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        PACK((vsh_pack_untilize<cbw, ct, true>(0, vr_out, ((q + 1) * TILE_DIM_VSH * ct) / cbw + cb, 0)));
                        if (guard_here) {
                            PACK((vsh_pack_untilize<cbw, ct, true>(0, vr_out, cb, cbw)));
                        }
                        tile_regs_release();
                    }
                }
#ifdef TRISC_UNPACK
                // Pop the V rows whose rows all end before V row k + 1's first, a V row's batches a call.
                while (fk <= k) {
                    if (fk < real_rows) {
                        const uint32_t hf = fk & (hist - 1);
                        if (h_nlo[hf] <= h_hi[hf] && h_hi[hf] >= lo_next) {
                            break;
                        }
                    }
                    tiles.pop_front(slots * B);
                    ++fk;
                    pvf = pvf + 1 == nbv ? 0 : pvf + 1;
                }
#endif
                vrows.push_back(1);
#ifdef TRISC_UNPACK
                pv = pv + 1 == nbv ? 0 : pv + 1;
#endif
            };
#else
            auto vfold = [&](uint32_t k) __attribute__((always_inline)) {
                PACK((pack_to_frames()));  // the packer's descriptor on the frames (the H pass had the output's)
                constexpr uint32_t slot_tiles = vkh * ct;  // the reader pushes a slot's operands at a time
                tiles.wait_front(slot_tiles);
                vrows.reserve_back(1);
                const bool guard_now = k < depth;  // the first use of this frame position: its guard slot gets -inf
                if constexpr (!guard_in_scratch) {
                    if (guard_now) {
                        for (uint32_t cb = 0; cb < ct / cbw; ++cb) {
                            tile_regs_acquire();
                            for (uint32_t t = 0; t < cbw; ++t) {
                                // A DEST slot the SFPU writes must hold a tile the FPU wrote in this section (the
                                // simulator stops on a slot of unknown format): copy an operand tile in, then fill.
                                copy_tile(dfb::cb_input_tiles, t, t);
                                vsh_fill_neg_inf_tile(t);
                            }
                            tile_regs_commit();
                            tile_regs_wait();
                            PACK((vsh_pack_untilize<cbw, ct, true>(0, vr_out, cb, 0)));
                            tile_regs_release();
                        }
                    }
                }
                for (uint32_t q = 0; q < slots; ++q) {
                    const uint32_t vq = vslot_mode(q);
                    if (q != 0) {
                        tiles.wait_front(slot_tiles);
                    }
                    for (uint32_t cb = 0; cb < ct / cbw; ++cb) {
                        tile_regs_acquire();
                        vfold_block(cb * cbw, vq);
                        const bool guard_here = guard_in_scratch && q == 0 && guard_now;
                        if (guard_here) {
                            for (uint32_t t = 0; t < cbw; ++t) {
                                vsh_fill_neg_inf_tile(cbw + t);
                            }
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        PACK((vsh_pack_untilize<cbw, ct, true>(0, vr_out, ((q + 1) * TILE_DIM_VSH * ct) / cbw + cb, 0)));
                        if (guard_here) {
                            PACK((vsh_pack_untilize<cbw, ct, true>(0, vr_out, cb, cbw)));
                        }
                        tile_regs_release();
                    }
                    tiles.pop_front(slot_tiles);
                }
                vrows.push_back(1);
            };
#endif  // VREUSE
            // Horizontal element b of tile group grp, column block cb, tile t -> DEST slot dst: a strided tilize unpack
            // of the open frame (row pitch sw sticks, issued without the MOP), then the datacopy.
            auto unpack_element = [&](const uint32_t grp, const uint32_t cb, const uint32_t b, const uint32_t t,
                                      const uint32_t dst) __attribute__((always_inline)) {
#ifdef TRISC_UNPACK
                const int32_t o = static_cast<int32_t>(b) * dw - left;          // stick offset of element b
                const int32_t dv = o >= 0 ? o / sw : -((-o + sw - 1) / sw);     // its view row offset
                const int32_t sv = o - dv * sw;                                 // and its stick in the view row
                const int32_t row = static_cast<int32_t>(group_col0(grp)) + dv;
                vsh_unpack_tilize<false>(  // no SrcB clear: the datacopy is a MOVA2D
                    bfd_v,
                    static_cast<uint32_t>(static_cast<int32_t>(vbase) + row * sw * static_cast<int32_t>(ct)) +
                        static_cast<uint32_t>(sv) * ct + cb * cbw + t,
                    vshape);
#endif
#ifdef VINPLACE
                MATH((vip_datacopy(dst)));
#else
                MATH((llk_math_eltwise_unary_datacopy<
                      DataCopyType::A2D, DST_ACCUM_MODE, BroadcastType::NONE, UnpackToDestEn>(dst, dfb::cb_vrows)));
#endif
            };
            // vru: cb_vrows itself (no handle under VINPLACE: the frames are the scratchpad's).
            auto hfold = [&](auto& vru) __attribute__((always_inline)) {
                (void)vru;
                PACK((pack_to_out()));  // the packer's descriptor on the output (the V pass had the frames')
#ifdef TRISC_UNPACK
                // The tilize walks its own counters from zero (as _llk_unpack_tilize_init_ leaves them); the V pass's
                // unary unpacks set the tile counter.
                TTI_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_unpacr::UNP_A, 0);
                TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_unpacr::UNP_A, 0);
#endif
#ifdef VINPLACE
                UNPACK((vsem.wait_min(1)));  // holds the unpacker until the packer has posted the frame
#ifdef TRISC_UNPACK
                if (unp1_halo) {  // the frames back in BFD_ID_UNP1
                    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1>(vshape, vr_l1 >> 4, vr_fmt);
                    unp1_halo = false;
                }
#endif
                UNPACK((vbase = vr_hframe * vr_frame_rows + guard));
                UNPACK((vr_hframe = vr_hframe + 1 == depth ? 0 : vr_hframe + 1));
#else
                vru.wait_front(1);
#endif
#if defined(TRISC_UNPACK) && !defined(VINPLACE)
                {
                    LLK_TDMA_GUARD_NOTE_TDMA(dfb::cb_vrows);
                    const LocalDFBInterface& d = get_local_dfb_interface(vid);
                    const uint32_t per_entry =
                        d.entry_size / ((SCALE_DATUM_SIZE(unpack_src_format[vid], ckernel::trisc::FACE_C_DIM) >> 4) *
                                        vshape.num_faces_c_dim);
                    vbase = d.tc_slots[d.tc_idx].rd_entry_idx * per_entry + guard;
                }
#endif
#ifdef PACK_IN_PLACE
#ifdef TRISC_PACK
                const bool pip_pack = pip_r < pip_real;  // a pad row is folded, not packed
                const uint32_t pip_row_idx = (pip_row_off + pip_r) * W_out * ct;  // the row's stick 0, in tile widths
                pip_r = pip_r + 1 == pip_v_rows ? 0 : pip_r + 1;
#endif
#else
                VSH_PRODUCER(pooled.reserve_back(out_bt));
#endif
                for (uint32_t grp = 0; grp < groups; ++grp) {
                    // The last group's columns past W_out are padding of the tile group (an output column a tile
                    // row): the SFPU folds only its W_out - 32 * (groups - 1) real rows. Under pack_in_place's shifted
                    // last group the group before it folds that many (its later rows are packed over).
                    constexpr uint32_t last_rows = W_out - (groups - 1) * TILE_DIM_VSH;
                    const uint32_t vm =
                        real_rows_only && grp + 1 + (pip_shift ? 1 : 0) == groups ? last_rows : FOLD_ALL_ROWS;
                    for (uint32_t cb = 0; cb < ct / cbw; ++cb) {
                        tile_regs_acquire();
#ifdef SFPU_THREAD
                        for (uint32_t t = 0; t < cbw; ++t) {
                            unpack_element(grp, cb, 0, t, t);
                            for (uint32_t b = 1; b < kw; ++b) {
                                unpack_element(grp, cb, b, t, vsh_scratch(t, kw) + b - 1);
                            }
                        }
                        VSH_SFPU_WAIT();
                        for (uint32_t t = 0; t < cbw; ++t) {
                            st_fold_max_n_tile(t, vsh_scratch(t, kw), kw - 1, vm);
                        }
                        VSH_SFPU_DONE();
#else
                        for (uint32_t t = 0; t < cbw; ++t) {
                            unpack_element(grp, cb, 0, t, t);
                            for (uint32_t b = 1; b < kw; b += chunk) {
                                const uint32_t n = (kw - b) < chunk ? (kw - b) : chunk;
                                for (uint32_t j = 0; j < n; ++j) {
                                    unpack_element(grp, cb, b + j, t, cbw + j);
                                }
                                fold_max_n_tile(t, cbw, n, vm);
                            }
                        }
#endif
                        VSH_COMMIT();
                        VSH_WAIT();
#ifdef PACK_IN_PLACE
#ifdef TRISC_PACK
                        if (pip_pack) {
                            pip_pack_untilize<cbw>(
                                ckernel::trisc::BFD_ID_PACK0,
                                vip_shape,
                                pip_row_idx + group_col0(grp) * ct + cb * cbw,
                                0);
                        }
#endif
#else
                        PACK((vsh_pack_untilize<cbw, ct, false>(
                            ckernel::trisc::BFD_ID_PACK0, po_out, (grp * TILE_DIM_VSH * ct) / cbw + cb, 0)));
#endif
                        VSH_RELEASE();
                    }
                }
#ifndef PACK_IN_PLACE
                VSH_PRODUCER(pooled.push_back(out_bt));
#endif
#ifdef VINPLACE
                UNPACK((vsem.down(1)));  // after the unpacker's reads of the frame
#else
                vru.pop_front(1);
#endif
            };
            {
#ifdef VINPLACE
                int vru = 0;  // no ring: the frames are the scratchpad's
#else
                auto& vru = vrows;
#endif
                for (uint32_t k = 0; k < v_rows + la; ++k) {
                    if (k < v_rows) {
                        vfold(k);
                    }
                    if (k >= la) {
                        hfold(vru);
                    }
                }
#ifdef SFPU_THREAD
                st_sfpu_finish();  // the last section's post to the packer (posts deferred a section)
#endif
            }
        }
#else
        DataflowBuffer rm(dfb::cb_rm_rows);
        uint32_t v_done = 0;
        for (uint32_t blk = 0; blk < rounds; ++blk) {
            const uint32_t need = rows_upto(blk + lookahead);  // run ahead of the horizontal pass
            if (v_done < need) {
                copy_init(dfb::cb_input_tiles);
                pack_untilize_dest_init<cbw, ct>(dfb::cb_rm_rows);
                for (; v_done < need; ++v_done) {
                    tiles.wait_front(row_tiles);
                    for (uint32_t q = 0; q < slots; ++q) {
                        const uint32_t vq = vslot_mode(q);
                        rm.reserve_back(ct);
                        for (uint32_t cb = 0; cb < ct / cbw; ++cb) {
                            tile_regs_acquire();
                            vfold_block(q * vkh * ct + cb * cbw, vq);  // the V row's operand (q, a, c) at (q*kh + a)*ct + c
                            tile_regs_commit();
                            tile_regs_wait();
                            pack_untilize_dest<cbw, ct>(dfb::cb_rm_rows, 1, cb);
                            tile_regs_release();
                        }
                        rm.push_back(ct);
                    }
                    tiles.pop_front(row_tiles);
                }
                copy_init(dfb::cb_window_sticks);
                pack_init(dfb::cb_pooled_sticks);
            }
            fold_block(K, pooled, dfb::cb_pooled_sticks);
        }
#endif  // VIP
    }
#else
    const uint32_t num_blocks = rounds * ncb;
    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        fold_block(K, pooled, dfb::cb_pooled_sticks);
    }
#endif
}
