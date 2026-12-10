// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d compute: block operations `tilize_window_block`, `wait_weight_slice` and `product_block`. One NEO of C: it
// sees its own slice of the STRIDED rings (cb_window_rows, cb_window_tiles, cb_out_tiles) and every tile of the ALL
// rings (cb_weight, cb_bias), so this is the single-threaded kernel over this NEO's units: one unit per round of the
// cluster.
//
// Per unit (M_b output tile-rows x the cluster's N_b channel tiles x the whole window K_t):
//   tilize_window_block  row_entries x M_b entries of cb_window_rows (row-major, entry_tiles tiles' bytes each) ->
//                        M_b x K_t tiles of cb_window_tiles, one tilize init and one uninit per unit (kernel library
//                        `tilize`, InitOnly / Neither / UninitOnly). An entry is one tap of a tile-row (32 sticks x
//                        C_in, entry_tiles = C_in_t, tile k = tap * C_in_t + c), or with DENSE (C_in not a multiple
//                        of 32) the tile-row's whole window (32 dense rows of K_t*32 values, entry_tiles = K_t).
//   wait_weight_slice    the first unit only: the resident K_t x N_b weight slice and N_b bias tiles. With WMC's wave
//                        (CONV2D_WMC_PROGRESSIVE: one tile-row a unit, one subblock, one weight ring) unit 0's
//                        product runs k-outer instead and waits for the slice share by share as the multicast lands,
//                        so its products run under the wave instead of behind it.
//                        That unit is not tilized at all (CONV2D_FUSED_TILIZE). Its product unpacks the window
//                        straight from the row-major entries of cb_window_rows (UNPACR_TILIZE into SrcB, see
//                        fused_tilize_unpack below), entry by entry as the readers push them, so the tilizes, their
//                        init / uninit, the packer's re-aim and the wait for the whole window leave the NEO's chain.
//                        (Not where a tile-row's window is one entry, a 1x1 window or DENSE, which keeps the
//                        tilize: nothing to overlap there; the host's fused_tilize.)
//                        A wave plan whose unit has SEVERAL subblocks (N_b > N_sub; not the fused unit; CONV2D_WMC_SUB,
//                        the host's wmc_sub_major) has no such unit 0, DEST holding one subblock's
//                        accumulators. Its slice lies N-subblock-major in the rings (subblock s's K x N_sub tiles
//                        together, K-major inside it: slot (s * K + k) * N_sub + d of its ring; the weight reader reads
//                        it so and the wave's shares are runs of slots, so it lands subblock by subblock), and every
//                        unit's product_block runs a subblock k-outer, unit 0 waiting share by share for the tiles a K
//                        tile reads (wait_slice below): the subblocks' passes run under the wave, where a wait for
//                        the whole slice before the first product would leave them behind it. The products go into the
//                        same accumulators in the same K order as with a K-major slice: the same result, bit for bit.
//   product_block        per tile-row i and subblock s of N_sub channel tiles, in DEST:
//                          bias row broadcast into DEST (unary_bcast<ROW>), then
//                          DEST[d] += sum_k window(i, k) x weight(k, s*N_sub + d), the whole K in one pass, then
//                          one pack of N_sub tiles, the fused activation (ReLU after the bias) applied
//                          by the packer on the way out of DEST (see out_relu below).
//
// RAW LLK for the product, NOT the helper:
//   * compute_kernel_lib::matmul_block (matmul_block_helpers.hpp) does not compile for Quasar: buffer_compat.hpp:20
//     and sfpu_activation_helpers.hpp:86-180; an op must not edit them.
//   * compute_kernel_lib::add_bias_bcast_rows (bias_add_helpers.hpp) includes those two headers.
//   * the eltwise chain opens its own DEST window, so it cannot add a broadcast bias to, apply an activation to, or
//     pack a DEST the raw matmul filled; using it would spill each sum to L1 and read it back.
//   What would close the gap: a Quasar-compiling matmul helper with a stride-aware unpack and a bias preload.
//
// The Quasar matmul unpack adds a tile index to the ring cursor WITHOUT the ring's stride (unlike llk_unpack_A,
// which the bias broadcast uses, and the packer): every matmul index into a ring is scaled by its
// get_consumer_stride_tiles() (cb_window_tiles is STRIDED over the C NEOs; the ALL weight ring's stride is 1).
//
// RAW LLK for the progressive unit's unpack, NOT the helpers (fused_tilize_unpack_init / fused_tilize_unpack): the
// matmul's in0 unpacker tilizes the window from row-major L1 itself (UNPACR_TILIZE, the instruction
// compute_kernel_lib::tilize's unpack issues into SrcA), and the weight streams into SrcA N_b tiles a run (the MOP
// shape of matmul_block with ct_dim = N_b, SrcB reused). compute_kernel_lib::tilize can only tilize into a ring
// (through DEST and the packer), and matmul_tiles / matmul_block unpack in0 only from a tiled ring; no API unpacks in0
// with UNPACR_TILIZE. What would close the gap: a matmul init/unpack taking a row-major in0 ring.
//
// The output ring (Conv2dCodegenProgramFactory): with the output in L1, cb_out_tiles is BLOCKED; with g_n = 1 it is the
// output's own shard (borrowed), a block = one unit, and the NEOs pack the output in place: with several subblocks or
// tile-rows a unit (CONV2D_OUT_UNIT) the unit is reserved once, each subblock packed at its place in it (pack_tile with
// an output index), and the unit pushed once. With g_n > 1 (CONV2D_OUT_SHADOW) cb_out_tiles is borrowed from the output
// on every cluster, laid out as M group m's shard: a block = one unit's M_b tile-rows across the whole C_out (N_t tiles
// each), and each NEO packs its N_b columns at col_start in it, in place on N group 0's cluster (which holds the
// shard), at the same offsets of the output's (lockstep, unused) L1 elsewhere, from where the writer stores them into
// the shard.
//
// Pack target: the tilize aims the packer at cb_window_tiles, so each unit re-aims it at cb_out_tiles with pack_init
// before its first pack (pack_reconfig_data_format alone keeps the old target).
//
// tag_threads (a test hook, compile-time): NEO t accumulates every product t + 1 times, so a test reads from the
// output which NEO computed which tile-row (a correct result alone does not show that the threads ran).

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/kernel_thread_globals.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#ifdef CONV2D_UNBAND
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"
#endif

constexpr uint32_t ACT_NONE = 0, ACT_RELU = 1;  // Conv2dCodegenActivation

// The ReLU by the packer (its ZERO_RELU mode, pack_relu_config: tt-metal's own Quasar binary ops apply their ReLU the
// same way) on the way out of DEST, instead of relu_tile on the math thread before the commit: the same max(x, 0), bit
// for bit, off the math thread's chain after the last product.
// The mode is a packer config register, so it is switched with the packer drained (_llk_stall_cfg_on_): on before a
// unit's first output pack, off after its last when a tilize (a pack that must not clamp) follows. The next program's
// compute_kernel_hw_startup sets it back to none (llk_pack_hw_configure).
ALWI void out_relu(bool on) {
    PACK((_llk_stall_cfg_on_<p_stall::PACK>()));
    pack_relu_config(on ? ReluConfig::zero() : ReluConfig::none());
}

// The weight's own K split (k_weight_split_tiles): the slice in cb_weight (KW_lo K tiles) and cb_weight_hi (the rest)
// while the window stays in one ring (CONV2D_SPLIT_W without CONV2D_SPLIT_K: a slice larger than a ring, e.g. the
// whole weight resident with g_n = 1). With the window's split the host defines both and the weight splits at the same
// tile (the CONV2D_SPLIT_K paths below). Without CONV2D_SPLIT_W the slice is in cb_weight alone.
#if defined(CONV2D_SPLIT_W) && !defined(CONV2D_SPLIT_K)
#define CONV2D_W_ONLY 1
#endif

// tilize_window_block's runs: `count` entries of cb_window_rows (entry_tiles tiles wide each)
// into the ring out_dfb, with one tilize init and one uninit for the run (the init aims the packer at out_dfb).
template <uint32_t entry_tiles, uint32_t out_dfb, typename In, typename Out>
ALWI void tilize_entries(In& rows, Out& tiles, uint32_t count) {
    using compute_kernel_lib::tilize_config::InitUninitMode;
    if (count == 1) {
        compute_kernel_lib::tilize<entry_tiles, dfb::cb_window_rows, out_dfb>(rows, tiles, 1, 1);
        return;
    }
    compute_kernel_lib::tilize<entry_tiles, dfb::cb_window_rows, out_dfb, InitUninitMode::InitOnly>(rows, tiles, 1, 1);
    for (uint32_t e = 1; e + 1 < count; ++e) {
        compute_kernel_lib::tilize<entry_tiles, dfb::cb_window_rows, out_dfb, InitUninitMode::Neither>(
            rows, tiles, 1, 1);
    }
    compute_kernel_lib::tilize<entry_tiles, dfb::cb_window_rows, out_dfb, InitUninitMode::UninitOnly>(
        rows, tiles, 1, 1);
}

// --- TAPS (CONV2D_TAPS): the one-entry fused unit over a window gathered at the STICK's pitch ---
// For C_in a multiple of 16 that is not a multiple of 32 the reader fills ONE cb_window_rows entry a tile-row,
// tap-major: the taps' blocks back to back, each the tile-row's 32 sticks back to back, C_in values apart (not padded
// to a tile).
// The fused unit's UNPACR_TILIZE reads it with STRIDE_OFFSET_0 = C_in / 16 faces (window_row_faces) in place of the
// entry's width: K tile k = (tap e, tile column c) starts e * C_in + c L1 rows (one tile wide) into the entry, and its
// tile row r is values [r * C_in + 32 c, r * C_in + 32 c + 32) of the tap's block, i.e. stick r's channels 32 c .. and,
// in the tap's last column, the first ceil32(C_in) - C_in values of what follows stick r (stick r + 1; for r = 31 the
// next tap's first stick, or the reader's zeroed slack behind the last tap). The prepared weight has every tap padded
// to whole tiles (rows (a*kW + b) * ceil32(C_in) + c, zero for c >= C_in), so those foreign values are multiplied by
// zero rows. Everything else is the one-entry fused unit as it is below (CONV2D_MB2_ONE).
// RAW LLK, NOT the helpers: bypassed are compute_kernel_lib::tilize (tilize_window_block) + matmul_tiles, the path of
// DENSE, this channel count's other regime. compute_kernel_lib::tilize takes its row pitch from the ring's entry
// (full_ct_dim tiles: _llk_unpack_tilize_init_ writes STRIDE_OFFSET_0 = full_ct_dim * num_faces_c_dim), so it cannot
// read rows a stick apart; with it the window must be gathered as dense im2col rows, one NoC read per (position,
// window row). No API sets the tilize unpack's row pitch.
// What would close the gap: a tilize / matmul unpack init that takes the row pitch of its row-major source.
#if defined(CONV2D_FUSED_TILIZE) || defined(CONV2D_MB2)
#ifdef TRISC_UNPACK
// The progressive unit's unpack (see RAW LLK above): in0 (rows_cb, row-major entries entry_tiles tiles wide) -> SrcB
// by UNPACR_TILIZE, in1 (w_cb, tiles) -> SrcA, ct_dim tiles a run. The UNPACK_TILIZE strides of UNPACKER1 as
// _llk_unpack_tilize_init_ writes them for the unpacker it uses; the buffer descriptors as llk_unpack_AB_matmul_init.
template <uint32_t entry_tiles>
ALWI void fused_tilize_unpack_init(uint32_t rows_cb, uint32_t w_cb, uint32_t ct_dim) {
    const uint32_t rows_id = get_operand_id(rows_cb);
    const uint32_t w_id = get_operand_id(w_cb);
    const ckernel::TensorShape rows_shape = get_operand_tensor_shape(rows_id);
    llk_unpack_program_bfd<ckernel::trisc::BFD_ID_UNP1>(rows_id);
    constexpr uint8_t bfd_b = ckernel::trisc::BFD_ID_UNP1;
    llk_unpack_program_bfd<ckernel::trisc::BFD_ID_UNP0>(w_id);
    constexpr uint8_t bfd_a = ckernel::trisc::BFD_ID_UNP0;
    cfg_rmw(THCON_UNPACKER0_REG0_TRANSPOSE_RMW, 0);
    cfg_rmw(THCON_UNPACKER1_REG0_TRANSPOSE_RMW, 0);
    TTI_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_unpacr::UNP_B, 0);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_unpacr::UNP_B, 0);
    ckernel::unpack::unpack_tilize_cfg_u unpk_cfg = {};
    unpk_cfg.f.src_z_stride = rows_shape.num_faces_c_dim;  // a tile's column in L1, in faces
    unpk_cfg.f.dst_z_stride = 1;
    unpk_cfg.f.stride_val_source = 0;
#ifdef CONV2D_TAPS
    // TAPS: the entry's rows are the sticks themselves, C_in values apart (window_row_faces = C_in / 16 faces), not
    // the entry's width: tile row r of a tile column reads 32 values from stick r on (see TAPS above).
    unpk_cfg.f.stride_offset_0 = get_arg(args::window_row_faces);
#else
    unpk_cfg.f.stride_offset_0 = entry_tiles * rows_shape.num_faces_c_dim;  // one stick of the entry
#endif
    cfg[THCON_UNPACKER1_REG1_UNPACK_TILIZE_SRC_Z_STRIDE_ADDR32] = unpk_cfg.val[0];
    cfg[THCON_UNPACKER1_REG2_UNPACK_STRIDE_OFFSET_0_ADDR32] = unpk_cfg.val[2];
    // SrcB once (tilized from L1), then ct_dim SrcA tiles, consecutive in the weight ring.
    ckernel::ckernel_template temp(1, ct_dim, TT_OP_UNPACR0_TILE_INC(0, 1, bfd_a, 1 /*SetDatValid*/));
    temp.set_start_op(TT_OP_UNPACR_TILIZE(0, 1 /*Cntr_Reset*/, 0, 0, p_unpacr::UNP_B, bfd_b, 1 /*SetDatValid*/));
    temp.program_bank0_sw_cntl(instrn_buffer);
}

// One K tile: column `col` of the front entry of rows_cb (SrcB, tilized) against w_cb tiles [w_tile, w_tile + ct_dim)
// from its front (SrcA). The L1 position as llk_unpack_tilize_block computes it.
ALWI void fused_tilize_unpack(uint32_t rows_cb, uint32_t w_cb, uint32_t col, uint32_t w_tile) {
    const uint32_t rows_id = get_operand_id(rows_cb);
    const uint32_t w_id = get_operand_id(w_cb);
    const ckernel::TensorShape rows_shape = get_operand_tensor_shape(rows_id);
    const LocalDFBInterface& r = get_local_dfb_interface(rows_id);
    const LocalDFBInterface& w = get_local_dfb_interface(w_id);
    const uint32_t face_row_16B = SCALE_DATUM_SIZE(unpack_src_format[rows_id], ckernel::trisc::FACE_C_DIM) >> 4;
    const uint32_t l1_index_per_entry = r.entry_size / (face_row_16B * rows_shape.num_faces_c_dim);
    const uint32_t l1_idx = r.tc_slots[r.tc_idx].rd_entry_idx * l1_index_per_entry + col;
    _llk_unpack_tilize_set_src_offset_<p_unpacr::UNP_B>(rows_shape, l1_idx);
    TTI_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_unpacr::UNP_B, 0);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_unpacr::UNP_B, 0);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, 0);
    TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, w.tc_slots[w.tc_idx].rd_entry_idx + w_tile);
    ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
}
#endif
#endif

#ifdef CONV2D_MB2
// --- FUSED2 (CONV2D_MB2): the fused two-tile-row unit, RAW LLK (see the head comment) ---
// A unit is M_b = 2 output tile-rows x N_b channel tiles x the whole K. Its window is never tilized into a ring: per K
// tile k (tap e, column c of the tap's entries) the in0 unpacker tilizes tile-row i's tile straight from its row-major
// entry of cb_window_rows (UNPACR_TILIZE into SrcB, as the progressive unit 0 does), and the 2 x N_b products of k run
// as a snake over the accumulators, so consecutive products share one operand and the fresh side alternates. The math
// releases one source register a product (SETRWC CLR_B / CLR_A, CLR_AB at the end of k), so each unpacker has two
// products' time for its tile and the math sets the pace; with one side fresh at every product that side's unpacker
// would set it. The reader pushes the unit's entries tap-major, (tap, i) for i < 2 side by side, so the pair of a tap
// is the front two entries of this NEO's slice of the ring.
// The walk. A K tile's 2 x N_b products need 2 N_b + 1 loads: both operands for the first product, one for every other.
// Walk A changes the window side first, (0,0),(1,0),(1,1),(0,1),(0,2),... in (tile-row, channel): N_b + 1 window loads
// and N_b weight loads, the first and the last window tile used by one product each. Walk B changes the weight side
// first, (0,0),(0,1),(1,1),(1,2),(0,2),...,(1,0): N_b + 1 weight loads and N_b window loads. One walk for every K tile
// makes one unpacker stream three tiles in a row around every K boundary (the last tile of k, then the first two of
// k + 1) while the other idles: that unpacker, not the math, sets the pace. With A and B in turn every K boundary has
// one such tile on each side and the two unpackers stream side by side. The accumulators, the products added to each
// and their order in K are the same: the result is bit for bit the one walk's. (N_b = 1 has no walk B: its two
// products a K tile take a fresh window tile each.)
// Both fused units (this several-entry one and the one-entry one, CONV2D_MB2_ONE) run the walks A and B in turn, take
// their operands' addresses once a unit and a tap (the one-entry unit: once a subblock's pass) instead of once a K
// tile (the unpack thread issues a K tile's loads back to back: what it computes between them is on the chain), and
// issue the window load without its row-index resets.
//
// RAW LLK for the fused unit, NOT the helpers or matmul_tiles (bypassed: matmul_tiles / llk_unpack_AB_matmul +
// llk_math_matmul_tile, which fetch both operands for every product and close each with CLR_A + SETRWC CLR_B;
// llk_math_matmul_block, whose MOP streams one operand side for the whole block; compute_kernel_lib::matmul_block and
// compute_kernel_lib::tilize, which do not compile on Quasar / only tilize into a ring through DEST and the packer).
// No API unpacks in0 by UNPACR_TILIZE nor releases one source register a product. The math keeps matmul_init's replay
// image and address modifiers and only re-programs the MOP's closing MVMUL to keep both registers; the unpack keeps
// fused_tilize_unpack_init's buffer descriptors and tilize strides.
// What would close the gap: a matmul init/unpack taking a row-major in0 ring and a block matmul that alternates the
// released source register.
// The fused units' ring waits on the unpack thread: the WAIT_TILES of DataflowBuffer::wait_front (llk_wait_tiles)
// without its wait_sync_idle(). That call holds the RISC until the WAIT_TILES has resolved, i.e. until every unpack
// queued before it has issued, so that a RISC-side L1 read of the waited entries is safe; then the stream runs dry
// while the RISC queues the next K tile's loads. A fused unit reads no entry from the RISC (the unpackers do, behind
// the WAIT_TILES in the same stream, and a load's L1 offset is set in the stream too: cfg_rmw is RMWCIB), so the stream
// alone is gated. Used for a tap's entries and a share of the weight (the several-entry unit: nine taps and up to g_m
// shares a unit) and the one-entry unit's pair and shares; not for the bias, whose preload is followed by RISC-side
// configuration writes (fused_tilize_unpack_init).
// RAW LLK, NOT DataflowBuffer::wait_front (ergonomics: no wait_front form gates the stream alone).
#if defined(TRISC_UNPACK)
ALWI void wait_stream(uint32_t dfb_id, uint32_t num_tiles) {
    LocalDFBInterface& intf = get_local_dfb_interface(dfb_id);
    if (dfb_op_is_split<dfb::AccessPattern::UNKNOWN, dfb::AccessPattern::UNKNOWN, false>(intf)) {
        const uint32_t per_tc = num_tiles / intf.num_tcs_to_rr;
        for (uint8_t i = 0; i < intf.num_tcs_to_rr; i++) {
            TT_WAIT_TILES(
                ckernel::p_stall::STALL_UNPACK, per_tc, dfb::get_counter_id(intf.tc_slots[i].packed_tile_counter));
        }
    } else {
        TT_WAIT_TILES(
            ckernel::p_stall::STALL_UNPACK,
            num_tiles,
            dfb::get_counter_id(intf.tc_slots[intf.tc_idx].packed_tile_counter));
    }
    LLK_TDMA_GUARD_NOTE_WAIT(dfb_id);
}
#define CONV2D_WAIT(buf, n) wait_stream((buf).get_id(), (n))
#else
#define CONV2D_WAIT(buf, n) (buf).wait_front(n)
#endif
#if defined(TRISC_MATH)
namespace mb2 {
// matmul_init's MOP for one tile pair with a closing MVMUL that keeps SrcA and SrcB: the SETRWC after each product
// releases the register the next product takes afresh.
inline void math_init(std::uint32_t in0, std::uint32_t in1) {
    const DataFormat src_b = static_cast<DataFormat>(get_operand_dst_format(get_operand_id(in0)));
    const DataFormat src_a = static_cast<DataFormat>(get_operand_dst_format(get_operand_id(in1)));
    const auto fidelity = math_fidelity_schedule<MATH_FIDELITY>(src_a, src_b);
    const auto geometry = _llk_math_matmul_execution_geometry_(1, 1, DEFAULT_TENSOR_SHAPE, DEFAULT_TENSOR_SHAPE);
    ckernel_template mop(
        1,
        fidelity.phase_count,
        TT_OP_REPLAY(geometry.replay_start_idx, geometry.replay_len, 0, 0, 0, 0),
        TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_4, 0));
    mop.set_last_outer_loop_instr(TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_5, 0));
    mop.program_bank0_sw_cntl(instrn_buffer);
}

// The 2 x n_b products of one K tile as a snake; accumulator (i, d) at DEST tile i * n_b + d. Product j of walk A
// takes tile-row i = ((j + 1) >> 1) & 1 and channel d = j >> 1: the window (SrcB) is fresh after an even product, the
// weight (SrcA) after an odd one. Product j of walk B takes i = (j >> 1) & 1 and d = ((j + 1) >> 1) % n_b: the other
// way round. Both operands are fresh at the next K tile.
template <uint32_t n_b, bool walk_a>
ALWI void math_walk() {
    constexpr uint32_t P = 2 * n_b;
#pragma GCC unroll 8
    for (uint32_t j = 0; j < P; ++j) {
        const uint32_t i = walk_a ? ((j + 1) >> 1) & 1 : (j >> 1) & 1;
        const uint32_t d = walk_a ? j >> 1 : ((j + 1) >> 1) % n_b;
        _set_dst_write_addr_by_rows_(i * n_b + d);
        ckernel_template::run_bank0_sw_cntl(instrn_buffer);
        if (j + 1 == P) {
            TTI_SETRWC(p_setrwc::CLR_AB, 0, 0, p_setrwc::SET_ABD_F);  // the next K tile: both afresh
        } else if (((j & 1) == 0) == walk_a) {
            TTI_SETRWC(p_setrwc::CLR_B, 0, 0, p_setrwc::SET_ABD_F);  // next: the other tile-row's window tile
        } else {
            TTI_SETRWC(p_setrwc::CLR_A, 0, 0, p_setrwc::SET_ABD_F);  // next: the next channel's weight tile
        }
    }
}

// One K tile's products: walk A (walk = 0) or walk B.
// Walk B's channel index wraps, so it takes every product once only for an even n_b: an odd n_b takes walk A at every
// K tile (walk A's channel index does not wrap).
template <uint32_t n_b>
ALWI void math_k(uint32_t walk) {
    if (n_b % 2 == 1 || walk == 0) {
        math_walk<n_b, true>();
    } else {
        math_walk<n_b, false>();
    }
}
}  // namespace mb2
#endif

#if defined(TRISC_UNPACK)
namespace mb2 {
// Tile-row i's K tile into SrcB, tilized from its row-major entry: `l1_idx` in L1 rows one tile wide from the ring's
// base (the entry's first row plus the column), as fused_tilize_unpack computes it.
// The unpacker's row and tile counters are not set here: fused_tilize_unpack_init clears them for the unit, and every
// load leaves them cleared (Cntr_Reset, no Z step).
ALWI void load_window(const ckernel::TensorShape& shape, uint32_t l1_idx, uint8_t bfd_b) {
    _llk_unpack_tilize_set_src_offset_<p_unpacr::UNP_B>(shape, l1_idx);
    TT_UNPACR_TILIZE(0, 1 /*Cntr_Reset*/, 0, 0, p_unpacr::UNP_B, bfd_b, 1 /*SetDatValid*/);
}

// A weight tile into SrcA: `tile` is the ring index (cursor included).
ALWI void load_weight(uint32_t tile, uint8_t bfd_a) {
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, 0);
    TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, tile);
    TT_UNPACR0_TILE_INC(0, 0, bfd_a, 1 /*SetDatValid*/);
}

// The unpacks of mb2::math_walk in its order: product 0 takes both operands; after it walk A takes the window (SrcB)
// at an odd product and the weight (SrcA) at an even one, walk B the other way round.
// win[i]: tile-row i's tile; w0: the weight ring index of (k, channel 0); s_wt: the ring's stride.
template <uint32_t n_b, bool walk_a>
ALWI void unpack_walk(
    const ckernel::TensorShape& shape,
    uint32_t win0,
    uint32_t win1,
    uint32_t w0,
    uint32_t s_wt,
    uint8_t bfd_b,
    uint8_t bfd_a) {
    constexpr uint32_t P = 2 * n_b;
    load_weight(w0, bfd_a);
    load_window(shape, win0, bfd_b);
#pragma GCC unroll 8
    for (uint32_t j = 1; j < P; ++j) {
        const uint32_t i = walk_a ? ((j + 1) >> 1) & 1 : (j >> 1) & 1;
        const uint32_t d = walk_a ? j >> 1 : ((j + 1) >> 1) % n_b;
        if (((j & 1) == 1) == walk_a) {
            load_window(shape, i ? win1 : win0, bfd_b);
        } else {
            load_weight(w0 + d * s_wt, bfd_a);
        }
    }
}

// One K tile's unpacks for mb2::math_k's walk.
template <uint32_t n_b>
ALWI void unpack_k(
    uint32_t walk,
    const ckernel::TensorShape& shape,
    uint32_t win0,
    uint32_t win1,
    uint32_t w0,
    uint32_t s_wt,
    uint8_t bfd_b,
    uint8_t bfd_a) {
    if (n_b % 2 == 1 || walk == 0) {
        unpack_walk<n_b, true>(shape, win0, win1, w0, s_wt, bfd_b, bfd_a);
    } else {
        unpack_walk<n_b, false>(shape, win0, win1, w0, s_wt, bfd_b, bfd_a);
    }
}
}  // namespace mb2
#endif
#endif  // CONV2D_MB2

#if defined(CONV2D_MB2_ONE)
// --- The fused two-tile-row unit for a window of ONE cb_window_rows entry a tile-row (CONV2D_MB2_ONE:
// a 1x1 window, or DENSE: entry_tiles == K_t) ---
// The unit's two entries (tile-row 0's and tile-row 1's whole windows, pushed in that order by the reader's own loop)
// are waited for once and stay at the front of this NEO's slice of the ring for the whole unit. What that changes
// against the several-entry unit above:
//   * N subblocks inside the unit: the 2 x N_sub accumulators of a subblock in DEST over the whole K, then the next
//     subblock over the same two entries (the window is unpacked from L1 again, never gathered again), so a wide output
//     needs no extra N group (N_sub = the largest divisor of N_b up to DEST / 2).
//   * the second entry is addressed with the ring's wrap (as dfb_step_slot steps the cursor) and the pair is popped one
//     entry at a time, so any number of slots a NEO from two up serves (three 65 KB entries of a 1,024-channel 1x1).
//   * the weight: unit 0's first subblock waits for the slice share by share (the WMC wave), or once for the whole
//     resident slice where the plan has no wave (the host then passes one share).
// RAW LLK as the unit above (mb2::unpack_k / mb2::math_k: the same bypass, for the same reason), NOT the helpers the
// one-tile-row unit runs such a window through: compute_kernel_lib::tilize (one pass of the entry through DEST and the
// packer into cb_window_tiles, one init/uninit a unit) + matmul_tiles (both operands fetched for every product).
// Neither can unpack the matmul's in0 from row-major L1 (UNPACR_TILIZE) nor release one source register a product.
// What would close the gap: a matmul init/unpack taking a row-major in0 ring and a block matmul that alternates the
// released source register.
void kernel_main() {
    constexpr uint32_t M_b = get_arg(args::unit_tile_rows);
    static_assert(M_b == 2, "the fused unit is written for two tile-rows");
    constexpr uint32_t row_entries = get_arg(args::row_entries);
    constexpr uint32_t entry_tiles = get_arg(args::entry_tiles);
    constexpr uint32_t K_t = get_arg(args::k_tiles);
#ifdef CONV2D_TAPS
    // TAPS: K tile k is tile column k % tap_cols of tap k / tap_cols, whose block of 32 sticks starts tap_block_rows
    // L1 rows (one tile wide) after the block of the tap before it (32 sticks x C_in values = C_in rows of 32 values).
    constexpr uint32_t tap_cols = K_t / get_arg(args::taps);
    constexpr uint32_t tap_block_rows = get_arg(args::window_row_faces) * 16;
    static_assert(
        row_entries == 1 && K_t == tap_cols * get_arg(args::taps) && tap_block_rows < tap_cols * 32 &&
            entry_tiles * 32 >= get_arg(args::taps) * tap_block_rows,
        "TAPS: one entry a tile-row, its taps' blocks of 32 sticks back to back");
#else
    static_assert(row_entries == 1 && K_t == entry_tiles, "one entry a tile-row: the tile-row's whole window");
#endif
    constexpr uint32_t N_b = get_arg(args::n_block_tiles);
    constexpr uint32_t N_sub = get_arg(args::n_subblock_tiles);
    static_assert(N_b % N_sub == 0, "a unit's channel tiles are whole subblocks");
    constexpr uint32_t num_sub = N_b / N_sub;
    constexpr uint32_t blk = M_b * N_sub;  // a subblock's accumulators: (i, d) at DEST tile i * N_sub + d
#ifdef CONV2D_OUT_SHADOW
    constexpr uint32_t N_t = get_arg(args::n_tiles);  // a block of the borrowed output spans the whole C_out
    const uint32_t col_start = get_arg(args::col_start);
#endif
    static_assert(blk <= compute_kernel_lib::DEST_AUTO_LIMIT, "a subblock's 2 x N_sub accumulators must fit DEST");
    constexpr uint32_t activation = get_arg(args::activation);
    static_assert(activation <= ACT_RELU, "unknown activation code");
    constexpr uint32_t tag_threads = get_arg(args::tag_threads);
#if defined(CONV2D_SPLIT_K) || defined(CONV2D_SPLIT_W)
    static_assert(false, "a one-entry window has no tap boundary to split a ring at");
#endif
    constexpr uint32_t T = K_t * N_b;

    const uint32_t num_rounds = get_arg(args::num_rounds);
    const uint32_t S = get_arg(args::wmc_shares);  // the wave's shares; 1 on a plan without the wave
    const uint32_t neo = get_my_thread_id();
    const uint32_t reps = tag_threads ? neo + 1 : 1;
    // The next K tile's walk (mb2::math_k, mb2::unpack_k): A and B in turn. The unpack and the math thread each count
    // their own, in step: both make the same calls in the same order.
    [[maybe_unused]] uint32_t walk = 0;

    DataflowBuffer rows(dfb::cb_window_rows);
    DataflowBuffer weight(dfb::cb_weight);
    DataflowBuffer out(dfb::cb_out_tiles);
#ifdef CONV2D_HAS_BIAS
    DataflowBuffer bias(dfb::cb_bias);
#endif
    const uint32_t s_wt = weight.get_consumer_stride_tiles();

    // Matmul maps in0 (the windows) to SrcB and in1 (the weight) to SrcA.
    compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::cb_window_rows, dfb::cb_weight, dfb::cb_out_tiles);

    uint32_t q = 0, landed = 0;  // the wave's shares waited for (unit 0, subblock 0)
    for (uint32_t u = 0; u < num_rounds; ++u) {
#ifdef CONV2D_HAS_BIAS
        if (u == 0) {
            bias.wait_front(N_b);
        }
#endif
        CONV2D_WAIT(rows, M_b);  // both tile-rows' windows
        pack_reconfig_data_format(dfb::cb_out_tiles);
        pack_init(dfb::cb_out_tiles);
#if defined(CONV2D_OUT_SHADOW)
        out.reserve_back(M_b * N_t);  // the unit's block of the borrowed output, across the whole C_out
#elif defined(CONV2D_OUT_UNIT)
        out.reserve_back(M_b * N_b);  // the unit's block of the borrowed output shard
#endif
        for (uint32_t s = 0; s < num_sub; ++s) {
            const uint32_t col0 = s * N_sub;
            tile_regs_acquire();
#ifdef CONV2D_HAS_BIAS
            // The bias row broadcast down the 32 rows of every accumulator: an exact copy, onto which the product adds.
            unary_bcast_init<BroadcastType::ROW>(dfb::cb_bias);
            for (uint32_t i = 0; i < M_b; ++i) {
                for (uint32_t d = 0; d < N_sub; ++d) {
                    unary_bcast<BroadcastType::ROW>(dfb::cb_bias, col0 + d, i * N_sub + d);
                }
            }
#endif
            reconfig_data_format<SrcOrder::Reverse>(dfb::cb_window_rows, dfb::cb_weight);
            UNPACK((fused_tilize_unpack_init<entry_tiles>(dfb::cb_window_rows, dfb::cb_weight, N_sub)));
            MATH((llk_math_matmul_init<MATH_FIDELITY>(dfb::cb_window_rows, dfb::cb_weight, 1, 1)));
            MATH((mb2::math_init(dfb::cb_window_rows, dfb::cb_weight)));
#if defined(TRISC_UNPACK)
            // Where the pass's operands lie, taken once a pass and not once a K tile (the ring cursors do not move
            // inside a unit; the buffer descriptors are the pass's own): the unit's two entries in L1 rows one tile
            // wide, and the weight ring's cursor at the pass's first channel. The unpack thread issues a K tile's
            // loads back to back, and what it computes between them is on the NEO's chain: reading these again for
            // every K tile of a pass would slow every product of the pass.
            const ckernel::TensorShape pass_shape = get_operand_tensor_shape(get_operand_id(dfb::cb_window_rows));
            constexpr uint8_t pass_bfd_b = ckernel::trisc::BFD_ID_UNP1;
            constexpr uint8_t pass_bfd_a = ckernel::trisc::BFD_ID_UNP0;
            uint32_t pass_win0, pass_win1, pass_w0;
            {
                const uint32_t rows_id = get_operand_id(dfb::cb_window_rows);
                const LocalDFBInterface& r = get_local_dfb_interface(rows_id);
                const DFBTCSlot& slot = r.tc_slots[r.tc_idx];
                const uint32_t face_row_16B =
                    SCALE_DATUM_SIZE(unpack_src_format[rows_id], ckernel::trisc::FACE_C_DIM) >> 4;
                const uint32_t per_entry = r.entry_size / (face_row_16B * pass_shape.num_faces_c_dim);
                const uint32_t e0 = slot.rd_entry_idx;
                // this NEO's next entry: where a pop of one entry leaves the cursor (dfb_step_slot)
                uint32_t e1 = e0 + r.jump;
                if (dfb_slot_cursor_offset_units(r, slot, e1) >= slot.ring_size) {
                    e1 = slot.base_entry_idx;
                }
                const LocalDFBInterface& w = get_local_dfb_interface(get_operand_id(dfb::cb_weight));
                pass_win0 = e0 * per_entry;
                pass_win1 = e1 * per_entry;
                pass_w0 = w.tc_slots[w.tc_idx].rd_entry_idx + col0 * s_wt;
            }
#endif
            for (uint32_t k = 0; k < K_t; ++k) {
                if (u == 0 && s == 0 && (k + 1) * N_b > landed) {  // the share holding weight tile-row k
                    while ((q + 1) * T / S < (k + 1) * N_b) {
                        ++q;
                    }
                    landed = (q + 1) * T / S;
                    CONV2D_WAIT(weight, landed);
                }
#if defined(TRISC_UNPACK)
                {
#ifdef CONV2D_TAPS
                    // K tile k: tile column k % tap_cols of tap k / tap_cols' block
                    const uint32_t col = (k / tap_cols) * tap_block_rows + k % tap_cols;
#else
                    const uint32_t col = k;  // K tile k: tile column k of the entry
#endif
                    for (uint32_t rp = 0; rp < reps; ++rp) {
                        mb2::unpack_k<N_sub>(
                            walk,
                            pass_shape,
                            pass_win0 + col,
                            pass_win1 + col,
                            pass_w0 + k * N_b * s_wt,
                            s_wt,
                            pass_bfd_b,
                            pass_bfd_a);
                        walk ^= 1;
                    }
                }
#endif
#if defined(TRISC_MATH)
                for (uint32_t rp = 0; rp < reps; ++rp) {
                    mb2::math_k<N_sub>(walk);
                    walk ^= 1;
                }
#endif
            }
            tile_regs_commit();
            if constexpr (activation == ACT_RELU) {
                if (s == 0) {
                    out_relu(true);  // the packer's ReLU: no tilize packs in this kernel, never turned off
                }
            }
#if defined(CONV2D_OUT_SHADOW)
            // the borrowed output (g_n > 1): the subblock at its place in the unit's block, (i, col_start + col0 + d)
            tile_regs_wait();
            for (uint32_t i = 0; i < M_b; ++i) {
                for (uint32_t d = 0; d < N_sub; ++d) {
                    pack_tile<true>(i * N_sub + d, dfb::cb_out_tiles, i * N_t + col_start + col0 + d);
                }
            }
            tile_regs_release();
#elif defined(CONV2D_OUT_UNIT)
            // the borrowed output shard (g_n = 1): the subblock at its place in the unit's block, (i, col0 + d)
            tile_regs_wait();
            for (uint32_t i = 0; i < M_b; ++i) {
                for (uint32_t d = 0; d < N_sub; ++d) {
                    pack_tile<true>(i * N_sub + d, dfb::cb_out_tiles, i * N_b + col0 + d);
                }
            }
            tile_regs_release();
#elif defined(CONV2D_OUT_BLOCKED)
            // cb_out_tiles BLOCKED by subblock (output in L1, g_n > 1): one block a tile-row of the subblock, in the
            // writer's order (round, subblock, tile-row, NEO: CONV2D_SUB_MAJOR).
            tile_regs_wait();
            for (uint32_t i = 0; i < M_b; ++i) {
                out.reserve_back(N_sub);
                for (uint32_t d = 0; d < N_sub; ++d) {
                    pack_tile(i * N_sub + d, dfb::cb_out_tiles);
                }
                out.push_back(N_sub);
            }
            tile_regs_release();
#else
            // STRIDED tiles (the output in DRAM): the subblock's tiles tile-row major, the writer's order
            out.reserve_back(blk);
            tile_regs_wait();
            for (uint32_t d = 0; d < blk; ++d) {
                pack_tile(d, dfb::cb_out_tiles);
            }
            tile_regs_release();
            out.push_back(blk);
#endif
        }
#if defined(CONV2D_OUT_SHADOW)
        out.push_back(M_b * N_t);
#elif defined(CONV2D_OUT_UNIT)
        out.push_back(M_b * N_b);
#endif
        rows.pop_front(1);  // one entry at a time: the pair may wrap around this NEO's slots
        rows.pop_front(1);
    }
#ifdef CONV2D_WMC_PADS
    // A pad (no rounds: it only receives the wave) waits for the resident rings like any member and frees them below.
    if (num_rounds == 0) {
        weight.wait_front(T);
#ifdef CONV2D_HAS_BIAS
        bias.wait_front(N_b);
#endif
    }
    {
#else
    if (num_rounds != 0) {
#endif
        weight.pop_front(T);
#ifdef CONV2D_HAS_BIAS
        bias.pop_front(N_b);
#endif
    }
}
#elif defined(CONV2D_MB2)
// FUSED2 over a window of several entries a tile-row (one a tap): every unit is the fused two-tile-row unit (see
// above). Unit 0 waits for the WMC wave's shares as they land.
void kernel_main() {
    constexpr uint32_t M_b = get_arg(args::unit_tile_rows);
    static_assert(M_b == 2, "the fused unit is written for two tile-rows");
    constexpr uint32_t row_entries = get_arg(args::row_entries);
    constexpr uint32_t entry_tiles = get_arg(args::entry_tiles);
    constexpr uint32_t K_t = get_arg(args::k_tiles);
    static_assert(K_t == row_entries * entry_tiles && row_entries > 1, "one entry a tap, several taps");
    constexpr uint32_t N_b = get_arg(args::n_block_tiles);
    constexpr uint32_t N_sub = get_arg(args::n_subblock_tiles);
    static_assert(N_sub == N_b, "one subblock: the unit's 2 x N_b accumulators stay in DEST over the whole K");
    constexpr uint32_t blk = M_b * N_b;
    static_assert(blk <= compute_kernel_lib::DEST_AUTO_LIMIT, "the unit's accumulators must fit DEST");
    constexpr uint32_t activation = get_arg(args::activation);
    static_assert(activation <= ACT_RELU, "unknown activation code");
    constexpr uint32_t tag_threads = get_arg(args::tag_threads);
#ifdef CONV2D_SPLIT_K
    static_assert(false, "the fused unit has no window ring to split");
#endif
#ifdef CONV2D_W_ONLY
    constexpr uint32_t KW_lo = get_arg(args::kw_lo_tiles);
#else
    constexpr uint32_t KW_lo = K_t;
#endif
    constexpr uint32_t T = K_t * N_b;
    constexpr uint32_t T_lo = KW_lo * N_b;

    const uint32_t num_rounds = get_arg(args::num_rounds);
    const uint32_t S = get_arg(args::wmc_shares);
    const uint32_t neo = get_my_thread_id();
    const uint32_t reps = tag_threads ? neo + 1 : 1;
    // The next K tile's walk (mb2::math_k, mb2::unpack_k): A and B in turn. The unpack and the math thread each count
    // their own, in step: both make the same calls in the same order.
    [[maybe_unused]] uint32_t walk = 0;

    DataflowBuffer rows(dfb::cb_window_rows);
    DataflowBuffer weight(dfb::cb_weight);
    DataflowBuffer out(dfb::cb_out_tiles);
#ifdef CONV2D_HAS_BIAS
    DataflowBuffer bias(dfb::cb_bias);
#endif
    const uint32_t s_wt = weight.get_consumer_stride_tiles();
#ifdef CONV2D_W_ONLY
    DataflowBuffer weight_hi(dfb::cb_weight_hi);
    const uint32_t s_wt_hi = weight_hi.get_consumer_stride_tiles();
#endif

    // Matmul maps in0 (the windows) to SrcB and in1 (the weight) to SrcA.
    compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::cb_window_rows, dfb::cb_weight, dfb::cb_out_tiles);

    uint32_t q = 0, landed = 0;  // the wave's shares waited for (unit 0)
    for (uint32_t u = 0; u < num_rounds; ++u) {
#ifdef CONV2D_HAS_BIAS
        if (u == 0) {
            bias.wait_front(N_b);
        }
#endif
        pack_reconfig_data_format(dfb::cb_out_tiles);
        pack_init(dfb::cb_out_tiles);
        tile_regs_acquire();
#ifdef CONV2D_HAS_BIAS
        // The bias row broadcast down the 32 rows of every accumulator: an exact copy, onto which the product adds.
        unary_bcast_init<BroadcastType::ROW>(dfb::cb_bias);
        for (uint32_t i = 0; i < M_b; ++i) {
            for (uint32_t d = 0; d < N_b; ++d) {
                unary_bcast<BroadcastType::ROW>(dfb::cb_bias, d, i * N_b + d);
            }
        }
#endif
        reconfig_data_format<SrcOrder::Reverse>(dfb::cb_window_rows, dfb::cb_weight);
        UNPACK((fused_tilize_unpack_init<entry_tiles>(dfb::cb_window_rows, dfb::cb_weight, N_b)));
        MATH((llk_math_matmul_init<MATH_FIDELITY>(dfb::cb_window_rows, dfb::cb_weight, 1, 1)));
        MATH((mb2::math_init(dfb::cb_window_rows, dfb::cb_weight)));
#if defined(TRISC_UNPACK)
        // Where the unit's operands lie, taken once a unit (the tap's entries once a tap) and not once a K tile, as
        // the one-entry unit does once a pass: the window ring's tile shape and an entry's height in L1 rows one tile
        // wide, the unpackers' buffer descriptors, and the weight ring in use (its cursor, its stride, the K tile of
        // its first tile). The ring cursors move with the pops alone: the window's after a tap, the weight's at the
        // kernel's end.
        const uint32_t rows_id = get_operand_id(dfb::cb_window_rows);
        const ckernel::TensorShape shape = get_operand_tensor_shape(rows_id);
        const LocalDFBInterface& r = get_local_dfb_interface(rows_id);
        const uint32_t face_row_16B = SCALE_DATUM_SIZE(unpack_src_format[rows_id], ckernel::trisc::FACE_C_DIM) >> 4;
        const uint32_t per_entry = r.entry_size / (face_row_16B * shape.num_faces_c_dim);
        constexpr uint8_t bfd_b = ckernel::trisc::BFD_ID_UNP1;
        constexpr uint8_t bfd_a = ckernel::trisc::BFD_ID_UNP0;
        uint32_t w_stride = s_wt, w_k0 = 0;
        uint32_t w_cur;
        {
            const LocalDFBInterface& w = get_local_dfb_interface(get_operand_id(dfb::cb_weight));
            w_cur = w.tc_slots[w.tc_idx].rd_entry_idx;
        }
#endif
        for (uint32_t e = 0; e < row_entries; ++e) {
            CONV2D_WAIT(rows, M_b);  // tap e of both tile-rows
#if defined(TRISC_UNPACK)
            // the tap's pair: this NEO's front entry and its next one, in L1 rows one tile wide
            const uint32_t e0 = r.tc_slots[r.tc_idx].rd_entry_idx;
            const uint32_t tap0 = e0 * per_entry;
            const uint32_t tap1 = (e0 + r.stride_size_tiles) * per_entry;
#endif
            for (uint32_t c = 0; c < entry_tiles; ++c) {
                const uint32_t k = e * entry_tiles + c;
                if (u == 0 && (k + 1) * N_b > landed) {  // the wave's share holding weight tile-row k
                    while ((q + 1) * T / S < (k + 1) * N_b) {
                        ++q;
                    }
                    landed = (q + 1) * T / S;
                    CONV2D_WAIT(weight, landed < T_lo ? landed : T_lo);
#ifdef CONV2D_W_ONLY
                    if (landed > T_lo) {
                        CONV2D_WAIT(weight_hi, landed - T_lo);
                    }
#endif
                }
#ifdef CONV2D_W_ONLY
                if (k == KW_lo) {  // the slice's high ring: UNPACKER0's buffer descriptor re-aimed at it
                    UNPACK((fused_tilize_unpack_init<entry_tiles>(dfb::cb_window_rows, dfb::cb_weight_hi, N_b)));
#if defined(TRISC_UNPACK)
                    const LocalDFBInterface& w = get_local_dfb_interface(get_operand_id(dfb::cb_weight_hi));
                    w_cur = w.tc_slots[w.tc_idx].rd_entry_idx;
                    w_stride = s_wt_hi;
                    w_k0 = KW_lo;
#endif
                }
#endif
#if defined(TRISC_UNPACK)
                for (uint32_t rp = 0; rp < reps; ++rp) {
                    mb2::unpack_k<N_b>(
                        walk, shape, tap0 + c, tap1 + c, w_cur + (k - w_k0) * N_b * w_stride, w_stride, bfd_b, bfd_a);
                    walk ^= 1;
                }
#endif
#if defined(TRISC_MATH)
                for (uint32_t rp = 0; rp < reps; ++rp) {
                    mb2::math_k<N_b>(walk);
                    walk ^= 1;
                }
#endif
            }
            rows.pop_front(M_b);
        }
        tile_regs_commit();
        if constexpr (activation == ACT_RELU) {
            out_relu(true);  // the packer's ReLU: no tilize packs in this kernel, so it is never turned off
        }
#if defined(CONV2D_OUT_SHADOW)
        // the borrowed output (g_n > 1): the unit's block, M_b tile-rows across the whole C_out; this NEO's N_b columns
        // at col_start
        {
            constexpr uint32_t N_t = get_arg(args::n_tiles);
            const uint32_t col_start = get_arg(args::col_start);
            out.reserve_back(M_b * N_t);
            tile_regs_wait();
            for (uint32_t i = 0; i < M_b; ++i) {
                for (uint32_t d = 0; d < N_b; ++d) {
                    pack_tile<true>(i * N_b + d, dfb::cb_out_tiles, i * N_t + col_start + d);
                }
            }
            tile_regs_release();
            out.push_back(M_b * N_t);
        }
#elif defined(CONV2D_OUT_BLOCKED) && !defined(CONV2D_OUT_UNIT)
        // cb_out_tiles BLOCKED by subblock (output in L1, g_n > 1): one block a tile-row (N_sub = N_b tiles), in the
        // writer's order (round, tile-row, NEO).
        tile_regs_wait();
        for (uint32_t i = 0; i < M_b; ++i) {
            out.reserve_back(N_b);
            for (uint32_t d = 0; d < N_b; ++d) {
                pack_tile(i * N_b + d, dfb::cb_out_tiles);
            }
            out.push_back(N_b);
        }
        tile_regs_release();
#else
        // the unit at once: STRIDED tiles (output in DRAM), or one block a unit of the borrowed shard (g_n = 1)
        out.reserve_back(blk);
        tile_regs_wait();
        for (uint32_t d = 0; d < blk; ++d) {  // tile-row major: the writer's order (i, d), the shard's order
            pack_tile(d, dfb::cb_out_tiles);
        }
        tile_regs_release();
        out.push_back(blk);
#endif
    }
#ifdef CONV2D_WMC_PADS
    // A pad (no rounds: it only receives the wave) waits for the resident rings like any member and frees them below.
    if (num_rounds == 0) {
        weight.wait_front(T_lo);
#ifdef CONV2D_W_ONLY
        weight_hi.wait_front(T - T_lo);
#endif
#ifdef CONV2D_HAS_BIAS
        bias.wait_front(N_b);
#endif
    }
    {
#else
    if (num_rounds != 0) {
#endif
        weight.pop_front(T_lo);
#ifdef CONV2D_W_ONLY
        weight_hi.pop_front(T - T_lo);
#endif
#ifdef CONV2D_HAS_BIAS
        bias.pop_front(N_b);
#endif
    }
}
#else
void kernel_main() {
    constexpr uint32_t M_b = get_arg(args::unit_tile_rows);
    constexpr uint32_t row_entries = get_arg(args::row_entries);  // entries a tile-row: taps, or 1 (DENSE)
    constexpr uint32_t entry_tiles = get_arg(args::entry_tiles);  // the tilize block: C_in_t, or K_t (DENSE)
    constexpr uint32_t K_t = get_arg(args::k_tiles);
    static_assert(K_t == row_entries * entry_tiles, "a tile-row's window is its entries' tiles");
    constexpr uint32_t N_b = get_arg(args::n_block_tiles);
    constexpr uint32_t N_sub = get_arg(args::n_subblock_tiles);
    static_assert(N_b % N_sub == 0, "a unit's channel tiles are whole subblocks");
    static_assert(N_sub <= compute_kernel_lib::DEST_AUTO_LIMIT, "a subblock's accumulators must fit DEST");
    constexpr uint32_t num_sub = N_b / N_sub;
    constexpr uint32_t activation = get_arg(args::activation);
    static_assert(activation <= ACT_RELU, "unknown activation code");
    constexpr bool pack_relu = activation == ACT_RELU;
#ifdef CONV2D_OUT_SHADOW
    constexpr uint32_t N_t = get_arg(args::n_tiles);  // a block of the borrowed output spans the whole C_out
    const uint32_t col_start = get_arg(args::col_start);
#endif
    constexpr uint32_t tag_threads = get_arg(args::tag_threads);
    // The K split (k_ring_split_tiles): taps [0, taps_lo) of a tile-row in cb_window_tiles (K_lo tiles), the rest in
    // cb_window_tiles_hi (K_hi tiles); the weight slice likewise in cb_weight / cb_weight_hi. K_hi = 0: one ring each.
    constexpr uint32_t K_lo = get_arg(args::k_lo_tiles);
    constexpr uint32_t K_hi = K_t - K_lo;
    static_assert(K_lo % entry_tiles == 0 && K_lo != 0, "the split is at an entry boundary");
    constexpr uint32_t entries_lo = K_lo / entry_tiles;
    constexpr uint32_t entries_hi = row_entries - entries_lo;
    constexpr uint32_t unit_tiles = M_b * K_lo;     // cb_window_tiles tiles of a unit
    constexpr uint32_t unit_tiles_hi = M_b * K_hi;  // cb_window_tiles_hi tiles of a unit
#ifndef CONV2D_SPLIT_K
    static_assert(K_hi == 0, "the high rings exist with the K split only");
#endif
#ifdef CONV2D_W_ONLY
    constexpr uint32_t KW_lo = get_arg(args::kw_lo_tiles);  // K tiles of cb_weight; the rest in cb_weight_hi
    constexpr uint32_t KW_hi = K_t - KW_lo;
    static_assert(KW_lo != 0 && KW_hi != 0, "the weight's own split cuts K");
#endif

    const uint32_t num_rounds = get_arg(args::num_rounds);
    const uint32_t neo = get_my_thread_id();
    const uint32_t reps = tag_threads ? neo + 1 : 1;

    DataflowBuffer rows(dfb::cb_window_rows);
    DataflowBuffer tiles(dfb::cb_window_tiles);
    DataflowBuffer weight(dfb::cb_weight);
    DataflowBuffer out(dfb::cb_out_tiles);
#ifdef CONV2D_HAS_BIAS
    DataflowBuffer bias(dfb::cb_bias);
#endif
    const uint32_t s_win = tiles.get_consumer_stride_tiles();
    const uint32_t s_wt = weight.get_consumer_stride_tiles();
#ifdef CONV2D_SPLIT_K
    DataflowBuffer tiles_hi(dfb::cb_window_tiles_hi);
    DataflowBuffer weight_hi(dfb::cb_weight_hi);
    const uint32_t s_win_hi = tiles_hi.get_consumer_stride_tiles();
    const uint32_t s_wt_hi = weight_hi.get_consumer_stride_tiles();
#endif
#ifdef CONV2D_W_ONLY
    DataflowBuffer weight_hi(dfb::cb_weight_hi);
    const uint32_t s_wt_hi = weight_hi.get_consumer_stride_tiles();
#endif

    // Matmul maps in0 (the windows) to SrcB and in1 (the weight) to SrcA.
    compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::cb_window_tiles, dfb::cb_weight, dfb::cb_out_tiles);

#ifdef CONV2D_UNBAND
    // --- untilize_band (UNBAND, a TILE input): this NEO's band_rows tile-rows of the cluster's band (in_c_tiles
    // tiles each, from its reader thread through cb_band_tiles) into cb_band_rows, one block of 32 row-major sticks
    // a tile-row; the readers gather the windows from there. Before the first unit: every unit's windows may read
    // any row of the band. ---
    {
        constexpr uint32_t in_c_tiles = get_arg(args::in_c_tiles);
        const uint32_t band_rows_n = get_arg(args::band_rows);
        if (band_rows_n != 0) {
            DataflowBuffer band_tiles(dfb::cb_band_tiles);
            DataflowBuffer band_rows(dfb::cb_band_rows);
            compute_kernel_lib::untilize<in_c_tiles, dfb::cb_band_tiles, dfb::cb_band_rows>(
                band_tiles, band_rows, band_rows_n);
        }
    }
#endif

#ifdef CONV2D_WMC_SUB
    // --- WMC wave, a unit of several subblocks (CONV2D_WMC_SUB): the slice N-subblock-major ---
    // Subblock s's K x N_sub tiles lie together in their ring, K-major inside it (each ring so with a K split), and
    // the wave delivers the slice in that order (its tiles [0, SL_T_lo) are cb_weight, the rest cb_weight_hi; share q
    // is its tiles [q * T / S, (q + 1) * T / S), the host's split, pushed whole). wait_slice(need): the slice's tiles
    // [0, need) have landed; the share holding tile need - 1 is waited for once, so unit 0 makes one wait a share.
    constexpr uint32_t SL_T = K_t * N_b;
#ifdef CONV2D_W_ONLY
    constexpr uint32_t KR_lo = KW_lo;  // K tiles of cb_weight
#else
    constexpr uint32_t KR_lo = K_lo;
#endif
    constexpr uint32_t SL_T_lo = KR_lo * N_b;
    const uint32_t wmc_S = get_arg(args::wmc_shares);
    uint32_t wmc_q = 0, wmc_landed = 0;
    auto wait_slice = [&](uint32_t need) __attribute__((always_inline)) {
        if (need > wmc_landed) {
            const bool lo_open = wmc_landed < SL_T_lo;  // cb_weight is not waited for in full yet
            while ((wmc_q + 1) * SL_T / wmc_S < need) {
                ++wmc_q;
            }
            wmc_landed = (wmc_q + 1) * SL_T / wmc_S;
            if (lo_open) {
                weight.wait_front(wmc_landed < SL_T_lo ? wmc_landed : SL_T_lo);
            }
#if defined(CONV2D_SPLIT_K) || defined(CONV2D_W_ONLY)
            if (wmc_landed > SL_T_lo) {
                weight_hi.wait_front(wmc_landed - SL_T_lo);
            }
#endif
        }
    };
#endif

    for (uint32_t u = 0; u < num_rounds; ++u) {
        // --- tilize_window_block: one entry (one tap of one tile-row) a call, one init/uninit per ring run ---
#ifdef CONV2D_SPLIT_K
        for (uint32_t i = 0; i < M_b; ++i) {
            tilize_entries<entry_tiles, dfb::cb_window_tiles>(rows, tiles, entries_lo);
            tilize_entries<entry_tiles, dfb::cb_window_tiles_hi>(rows, tiles_hi, entries_hi);
        }
#else
#ifdef CONV2D_FUSED_TILIZE
        if (u != 0)  // the progressive unit 0 tilizes in its product's unpack
#endif
            tilize_entries<entry_tiles, dfb::cb_window_tiles>(rows, tiles, M_b * row_entries);
#endif

#ifdef CONV2D_WMC_PROGRESSIVE
#ifdef CONV2D_FUSED_TILIZE
        // --- WMC wave: unit 0's product k-outer, each weight tile-row waited for as the shares land (one tile-row,
        // one subblock: the N_b accumulators stay in DEST across the whole K), each window entry as the readers push
        // it, tilized by the product's own unpack (no cb_window_tiles) ---
        if (u == 0) {
            static_assert(M_b == 1 && num_sub == 1 && K_hi == 0, "progressive unit 0: one tile-row, one subblock");
#ifdef CONV2D_HAS_BIAS
            bias.wait_front(N_b);
#endif
            // The packer: aimed at cb_out_tiles (an UNBAND untilize may have aimed it elsewhere).
            pack_reconfig_data_format(dfb::cb_out_tiles);
            pack_init(dfb::cb_out_tiles);
            tile_regs_acquire();
#ifdef CONV2D_HAS_BIAS
            unary_bcast_init<BroadcastType::ROW>(dfb::cb_bias);
            for (uint32_t d = 0; d < N_sub; ++d) {
                unary_bcast<BroadcastType::ROW>(dfb::cb_bias, d, d);
            }
#endif
            reconfig_data_format<SrcOrder::Reverse>(dfb::cb_window_rows, dfb::cb_weight);
            UNPACK((fused_tilize_unpack_init<entry_tiles>(dfb::cb_window_rows, dfb::cb_weight, N_b)));
            MATH((llk_math_matmul_init<MATH_FIDELITY>(dfb::cb_window_rows, dfb::cb_weight, N_b, 1)));
            // The wave's shares: share q is slice tiles [q * T / S, (q + 1) * T / S) (the host's split), pushed whole;
            // wait at share boundaries only (one wait a share, not a tile-row). With the weight's own split the
            // slice's tiles [0, T_lo) are in cb_weight, the rest in cb_weight_hi: the weight reader pushes each ring
            // up to every share's end, so a share that straddles the cut is waited for on both rings.
            constexpr uint32_t T = K_t * N_b;
#ifdef CONV2D_W_ONLY
            constexpr uint32_t T_lo = KW_lo * N_b;
#else
            constexpr uint32_t T_lo = T;
#endif
            const uint32_t S = get_arg(args::wmc_shares);
            uint32_t q = 0, landed = 0;
            for (uint32_t e = 0; e < row_entries; ++e) {
                rows.wait_front(1);
                for (uint32_t c = 0; c < entry_tiles; ++c) {
                    const uint32_t k = e * entry_tiles + c;
                    if ((k + 1) * N_b > landed) {
                        while ((q + 1) * T / S < (k + 1) * N_b) {
                            ++q;
                        }
                        landed = (q + 1) * T / S;
                        weight.wait_front(landed < T_lo ? landed : T_lo);
#ifdef CONV2D_W_ONLY
                        if (landed > T_lo) {
                            weight_hi.wait_front(landed - T_lo);
                        }
#endif
                    }
#ifdef CONV2D_W_ONLY
                    if (k == KW_lo) {  // the slice's high ring: UNPACKER0's buffer descriptor re-aimed at it
                        UNPACK((fused_tilize_unpack_init<entry_tiles>(dfb::cb_window_rows, dfb::cb_weight_hi, N_b)));
                    }
                    const bool hi = k >= KW_lo;
#endif
                    for (uint32_t r = 0; r < reps; ++r) {
#ifdef CONV2D_W_ONLY
                        if (hi) {
                            UNPACK((fused_tilize_unpack(
                                dfb::cb_window_rows, dfb::cb_weight_hi, c, (k - KW_lo) * N_b * s_wt_hi)));
                        } else
#endif
                        {
                            UNPACK((fused_tilize_unpack(dfb::cb_window_rows, dfb::cb_weight, c, k * N_b * s_wt)));
                        }
                        MATH((llk_math_matmul_block(N_b, 1)));
                    }
                }
                rows.pop_front(1);
            }
            tile_regs_commit();
            if constexpr (pack_relu) {
                out_relu(true);
            }
#ifdef CONV2D_OUT_SHADOW
            // the borrowed output (g_n > 1): the unit's block, one tile-row across the whole C_out, N_b at col_start
            out.reserve_back(N_t);
            tile_regs_wait();
            for (uint32_t d = 0; d < N_sub; ++d) {
                pack_tile<true>(d, dfb::cb_out_tiles, col_start + d);
            }
            tile_regs_release();
            out.push_back(N_t);
#else
            out.reserve_back(N_sub);
            tile_regs_wait();
            for (uint32_t d = 0; d < N_sub; ++d) {
                pack_tile(d, dfb::cb_out_tiles);
            }
            tile_regs_release();
            out.push_back(N_sub);
#endif
            if constexpr (pack_relu) {
                if (u + 1 < num_rounds) {
                    out_relu(false);
                }
            }
            continue;
        }
#else  // a window of one entry: nothing for the fused unpack to overlap, so unit 0 is tilized like the others
       // --- WMC wave: unit 0's product k-outer, each weight tile-row waited for as the shares land (one tile-row,
       // one subblock: the N_b accumulators stay in DEST across the whole K) ---
        if (u == 0) {
            static_assert(M_b == 1 && num_sub == 1 && K_hi == 0, "progressive unit 0: one tile-row, one subblock");
#ifdef CONV2D_HAS_BIAS
            bias.wait_front(N_b);
#endif
            tiles.wait_front(unit_tiles);
            pack_reconfig_data_format(dfb::cb_out_tiles);
            pack_init(dfb::cb_out_tiles);
            tile_regs_acquire();
#ifdef CONV2D_HAS_BIAS
            unary_bcast_init<BroadcastType::ROW>(dfb::cb_bias);
            for (uint32_t d = 0; d < N_sub; ++d) {
                unary_bcast<BroadcastType::ROW>(dfb::cb_bias, d, d);
            }
#endif
            reconfig_data_format<SrcOrder::Reverse>(dfb::cb_window_tiles, dfb::cb_weight);
            matmul_init(dfb::cb_window_tiles, dfb::cb_weight, 0);
            // The wave's shares: share q is slice tiles [q * T / S, (q + 1) * T / S) (the host's split), pushed whole;
            // wait at share boundaries only (one wait a share, not a tile-row).
#ifdef CONV2D_W_ONLY
            // The slice's tiles [0, T_lo) in cb_weight, the rest in cb_weight_hi: the weight reader pushes each ring
            // up to every share's end, so a share that straddles the cut is waited for on both rings.
            constexpr uint32_t T = K_t * N_b;
            constexpr uint32_t T_lo = KW_lo * N_b;
            const uint32_t S = get_arg(args::wmc_shares);
            uint32_t q = 0, landed = 0;
            for (uint32_t k = 0; k < KW_lo; ++k) {
                if ((k + 1) * N_b > landed) {
                    while ((q + 1) * T / S < (k + 1) * N_b) {
                        ++q;
                    }
                    landed = (q + 1) * T / S;
                    weight.wait_front(landed < T_lo ? landed : T_lo);
                }
                for (uint32_t d = 0; d < N_sub; ++d) {
                    for (uint32_t r = 0; r < reps; ++r) {
                        matmul_tiles(dfb::cb_window_tiles, dfb::cb_weight, k * s_win, (k * N_b + d) * s_wt, d);
                    }
                }
            }
            mm_uninit(dfb::cb_window_tiles, dfb::cb_weight);
            matmul_init(dfb::cb_window_tiles, dfb::cb_weight_hi, 0);
            if (landed > T_lo) {
                weight_hi.wait_front(landed - T_lo);
            }
            for (uint32_t k = KW_lo; k < K_t; ++k) {
                if ((k + 1) * N_b > landed) {
                    while ((q + 1) * T / S < (k + 1) * N_b) {
                        ++q;
                    }
                    landed = (q + 1) * T / S;
                    weight_hi.wait_front(landed - T_lo);
                }
                for (uint32_t d = 0; d < N_sub; ++d) {
                    for (uint32_t r = 0; r < reps; ++r) {
                        matmul_tiles(
                            dfb::cb_window_tiles, dfb::cb_weight_hi, k * s_win, ((k - KW_lo) * N_b + d) * s_wt_hi, d);
                    }
                }
            }
            mm_uninit(dfb::cb_window_tiles, dfb::cb_weight_hi);
#else
            constexpr uint32_t T = K_lo * N_b;
            const uint32_t S = get_arg(args::wmc_shares);
            uint32_t q = 0, landed = 0;
            for (uint32_t k = 0; k < K_lo; ++k) {
                if ((k + 1) * N_b > landed) {
                    while ((q + 1) * T / S < (k + 1) * N_b) {
                        ++q;
                    }
                    landed = (q + 1) * T / S;
                    weight.wait_front(landed);
                }
                for (uint32_t d = 0; d < N_sub; ++d) {
                    for (uint32_t r = 0; r < reps; ++r) {
                        matmul_tiles(dfb::cb_window_tiles, dfb::cb_weight, k * s_win, (k * N_b + d) * s_wt, d);
                    }
                }
            }
            mm_uninit(dfb::cb_window_tiles, dfb::cb_weight);
#endif
            tile_regs_commit();
            if constexpr (pack_relu) {
                out_relu(true);
            }
#ifdef CONV2D_OUT_SHADOW
            // the borrowed output (g_n > 1): the unit's block, one tile-row across the whole C_out, N_b at col_start
            out.reserve_back(N_t);
            tile_regs_wait();
            for (uint32_t d = 0; d < N_sub; ++d) {
                pack_tile<true>(d, dfb::cb_out_tiles, col_start + d);
            }
            tile_regs_release();
            out.push_back(N_t);
#else
            out.reserve_back(N_sub);
            tile_regs_wait();
            for (uint32_t d = 0; d < N_sub; ++d) {
                pack_tile(d, dfb::cb_out_tiles);
            }
            tile_regs_release();
            out.push_back(N_sub);
#endif
            if constexpr (pack_relu) {
                if (u + 1 < num_rounds) {
                    out_relu(false);
                }
            }
            tiles.pop_front(unit_tiles);
            continue;
        }
#endif
#endif
        // --- wait_weight_slice: once; unit 0's gather and tilize ran under the slice's DRAM read ---
        if (u == 0) {
#ifndef CONV2D_WMC_SUB  // with it the slice is waited for share by share inside unit 0's product (wait_slice)
#ifdef CONV2D_W_ONLY
            weight.wait_front(KW_lo * N_b);
            weight_hi.wait_front(KW_hi * N_b);
#else
            weight.wait_front(K_lo * N_b);
#endif
#ifdef CONV2D_SPLIT_K
            weight_hi.wait_front(K_hi * N_b);
#endif
#endif
#ifdef CONV2D_HAS_BIAS
            bias.wait_front(N_b);
#endif
        }

        // --- product_block ---
        tiles.wait_front(unit_tiles);
#ifdef CONV2D_SPLIT_K
        tiles_hi.wait_front(unit_tiles_hi);
#endif
        pack_reconfig_data_format(dfb::cb_out_tiles);
        pack_init(dfb::cb_out_tiles);
#if defined(CONV2D_OUT_SHADOW)
        out.reserve_back(M_b * N_t);  // the unit's block of the borrowed output, across the whole C_out
#elif defined(CONV2D_OUT_UNIT)
        out.reserve_back(M_b * N_b);
#endif
        for (uint32_t i = 0; i < M_b; ++i) {
            for (uint32_t s = 0; s < num_sub; ++s) {
                const uint32_t col0 = s * N_sub;
                tile_regs_acquire();
#ifdef CONV2D_HAS_BIAS
                // The bias row broadcast down the 32 rows: an exact copy, onto which the product accumulates.
                unary_bcast_init<BroadcastType::ROW>(dfb::cb_bias);
                for (uint32_t d = 0; d < N_sub; ++d) {
                    unary_bcast<BroadcastType::ROW>(dfb::cb_bias, col0 + d, d);
                }
#endif
                // The preload reprogrammed the unpacker and the math engine: back to the matmul.
                reconfig_data_format<SrcOrder::Reverse>(dfb::cb_window_tiles, dfb::cb_weight);
                matmul_init(dfb::cb_window_tiles, dfb::cb_weight, 0);
#ifdef CONV2D_WMC_SUB
                // the slice N-subblock-major, k-outer: K tile k of subblock s is slots [row, row + N_sub) of cb_weight
                for (uint32_t k = 0; k < KR_lo; ++k) {
                    const uint32_t row = (s * KR_lo + k) * N_sub;
                    if (u == 0) {
                        wait_slice(row + N_sub);
                    }
                    const uint32_t a_index = (i * K_lo + k) * s_win;
                    for (uint32_t d = 0; d < N_sub; ++d) {
                        for (uint32_t r = 0; r < reps; ++r) {
                            matmul_tiles(dfb::cb_window_tiles, dfb::cb_weight, a_index, (row + d) * s_wt, d);
                        }
                    }
                }
#else
                for (uint32_t d = 0; d < N_sub; ++d) {
#ifdef CONV2D_W_ONLY
                    for (uint32_t k = 0; k < KW_lo; ++k) {  // the low loop stops at the weight's cut
#else
                    for (uint32_t k = 0; k < K_lo; ++k) {
#endif
                        const uint32_t a_index = (i * K_lo + k) * s_win;
                        const uint32_t b_index = (k * N_b + col0 + d) * s_wt;
                        for (uint32_t r = 0; r < reps; ++r) {
                            matmul_tiles(dfb::cb_window_tiles, dfb::cb_weight, a_index, b_index, d);
                        }
                    }
                }
#endif
#ifdef CONV2D_SPLIT_K
                // The rest of K onto the same accumulators. The matmul init programs each operand's buffer
                // descriptor (its ring's base), so the high pair takes an init of its own.
                mm_uninit(dfb::cb_window_tiles, dfb::cb_weight);
                matmul_init(dfb::cb_window_tiles_hi, dfb::cb_weight_hi, 0);
#ifdef CONV2D_WMC_SUB
                for (uint32_t k = 0; k < K_hi; ++k) {  // slots [row, row + N_sub) of cb_weight_hi
                    const uint32_t row = (s * K_hi + k) * N_sub;
                    if (u == 0) {
                        wait_slice(SL_T_lo + row + N_sub);
                    }
                    const uint32_t a_index = (i * K_hi + k) * s_win_hi;
                    for (uint32_t d = 0; d < N_sub; ++d) {
                        for (uint32_t r = 0; r < reps; ++r) {
                            matmul_tiles(dfb::cb_window_tiles_hi, dfb::cb_weight_hi, a_index, (row + d) * s_wt_hi, d);
                        }
                    }
                }
#else
                for (uint32_t d = 0; d < N_sub; ++d) {
                    for (uint32_t k = 0; k < K_hi; ++k) {
                        const uint32_t a_index = (i * K_hi + k) * s_win_hi;
                        const uint32_t b_index = (k * N_b + col0 + d) * s_wt_hi;
                        for (uint32_t r = 0; r < reps; ++r) {
                            matmul_tiles(dfb::cb_window_tiles_hi, dfb::cb_weight_hi, a_index, b_index, d);
                        }
                    }
                }
#endif
                mm_uninit(dfb::cb_window_tiles_hi, dfb::cb_weight_hi);
#elif defined(CONV2D_W_ONLY)
                // The window in one ring, the slice in two: the rest of K onto the same accumulators, the window at its
                // absolute K tile, the weight from cb_weight_hi (its own init: the operand's ring base).
                mm_uninit(dfb::cb_window_tiles, dfb::cb_weight);
                matmul_init(dfb::cb_window_tiles, dfb::cb_weight_hi, 0);
#ifdef CONV2D_WMC_SUB
                for (uint32_t k = KW_lo; k < K_t; ++k) {  // slots [row, row + N_sub) of cb_weight_hi
                    const uint32_t row = (s * KW_hi + k - KW_lo) * N_sub;
                    if (u == 0) {
                        wait_slice(SL_T_lo + row + N_sub);
                    }
                    const uint32_t a_index = (i * K_lo + k) * s_win;
                    for (uint32_t d = 0; d < N_sub; ++d) {
                        for (uint32_t r = 0; r < reps; ++r) {
                            matmul_tiles(dfb::cb_window_tiles, dfb::cb_weight_hi, a_index, (row + d) * s_wt_hi, d);
                        }
                    }
                }
#else
                for (uint32_t d = 0; d < N_sub; ++d) {
                    for (uint32_t k = KW_lo; k < K_t; ++k) {
                        const uint32_t a_index = (i * K_lo + k) * s_win;
                        const uint32_t b_index = ((k - KW_lo) * N_b + col0 + d) * s_wt_hi;
                        for (uint32_t r = 0; r < reps; ++r) {
                            matmul_tiles(dfb::cb_window_tiles, dfb::cb_weight_hi, a_index, b_index, d);
                        }
                    }
                }
#endif
                mm_uninit(dfb::cb_window_tiles, dfb::cb_weight_hi);
#else
                mm_uninit(dfb::cb_window_tiles, dfb::cb_weight);
#endif
                tile_regs_commit();
                if constexpr (pack_relu) {
                    if (i == 0 && s == 0) {
                        out_relu(true);
                    }
                }
#if defined(CONV2D_OUT_SHADOW)
                tile_regs_wait();
                for (uint32_t d = 0; d < N_sub; ++d) {
                    pack_tile<true>(d, dfb::cb_out_tiles, i * N_t + col_start + col0 + d);
                }
                tile_regs_release();
#elif defined(CONV2D_OUT_UNIT)
                tile_regs_wait();
                for (uint32_t d = 0; d < N_sub; ++d) {
                    pack_tile<true>(d, dfb::cb_out_tiles, i * N_b + col0 + d);
                }
                tile_regs_release();
#else
                out.reserve_back(N_sub);
                tile_regs_wait();
                for (uint32_t d = 0; d < N_sub; ++d) {
                    pack_tile(d, dfb::cb_out_tiles);
                }
                tile_regs_release();
                out.push_back(N_sub);
#endif
                if constexpr (pack_relu) {
                    if (i + 1 == M_b && s + 1 == num_sub && u + 1 < num_rounds) {
                        out_relu(false);
                    }
                }
            }
        }
#if defined(CONV2D_OUT_SHADOW)
        out.push_back(M_b * N_t);
#elif defined(CONV2D_OUT_UNIT)
        out.push_back(M_b * N_b);
#endif
        tiles.pop_front(unit_tiles);
#ifdef CONV2D_SPLIT_K
        tiles_hi.pop_front(unit_tiles_hi);
#endif
    }
#ifdef CONV2D_WMC_PADS
    // A pad (wmc_pad_groups: a core with no rounds that only receives the wave) waits for the resident rings like any
    // member and frees them below: a ring left holding entries at the program's end keeps the cluster from finishing.
    if (num_rounds == 0) {
#ifdef CONV2D_W_ONLY
        weight.wait_front(KW_lo * N_b);
        weight_hi.wait_front(KW_hi * N_b);
#else
        weight.wait_front(K_lo * N_b);
#endif
#ifdef CONV2D_SPLIT_K
        weight_hi.wait_front(K_hi * N_b);
#endif
#ifdef CONV2D_HAS_BIAS
        bias.wait_front(N_b);
#endif
    }
    {
#else
    if (num_rounds != 0) {
#endif
#ifdef CONV2D_W_ONLY
        weight.pop_front(KW_lo * N_b);
        weight_hi.pop_front(KW_hi * N_b);
#else
        weight.pop_front(K_lo * N_b);
#endif
#ifdef CONV2D_SPLIT_K
        weight_hi.pop_front(K_hi * N_b);
#endif
#ifdef CONV2D_HAS_BIAS
        bias.pop_front(N_b);
#endif
    }
}
#endif  // CONV2D_MB2
