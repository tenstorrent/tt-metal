// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// scaled_dot_product_attention compute (regime `resident`): one NEO of C. It sees its own slice of
// every STRIDED ring and the whole of every ALL ring (the segment's keys and values, the constants), so it reads
// like a single-threaded kernel over this NEO's rows (sdpa_deal.hpp), q_block_tiles rows a block:
//
//   scale_q_block       cb_q_tiles -> cb_q_scaled            q * scale              (copy, SFPU multiply: front::)
//   qk_scores_block     cb_q_scaled x cb_k_residentᵀ -> cb_scores   S = (q*scale) Kᵀ, + mask on the diagonal
//   row_max_block       cb_scores -> cb_row_max              m = max_j S            (FPU reduce, column 0)
//   exp_block           cb_scores -> cb_scores, in place     P = exp(S - m)         (m held in SrcB, exp_tile body)
//                       -> cb_row_sum_acc                    E = sum_j P[j]         (packer L1 accumulation)
//   pv_normalize_block  cb_scores x cb_v_resident, cb_row_sum_acc x cb_ones -> cb_out_tiles
//                                                            O = (P V) / (E 1)      (1/l fused, SFPU)
//
// Ring windows are nominal: every row pushes and pops exactly kv_block_tiles (= S_t) entries of cb_scores and
// D_t of cb_q_scaled, and a short block pads its missing rows. A causal row computes only its kv_valid = qt + 1
// score tiles and pads the rest. So a block's window always starts at its slice's slot 0: indexed reads never
// straddle the ring end (the LLK address does not wrap), and the in-place exponential packs P[j] into the slot
// S[j] has just left. Padding entries hold no result, but Quasar forbids a push with no pack since its reserve
// and a pop with no unpack since its wait (TEN-4746, DataflowBuffer.md C8): each padded push carries one real
// pack into the first padded entry (push_padding), and every pop follows an unpack of the ring.
//
// WHY RAW LLK. Where a stage below drives the LLK or the Tensix instruction stream directly instead of calling a
// compute API or a kernel-library helper, the call it replaces and the reason are given here. No bypass changes an
// engine instruction: where one is said to be bit-identical, the same instructions run on the same operands in the
// same order as in the call it replaces.
//
// The stages:
//  - qk_scores_block / pv_normalize_block: the kernel library has no matmul block helper. The block ops are
//    one-side-release product loops over the planned DEST subblocks (next paragraph). The matmul unpack adds its tile
//    index to the ring cursor without the ring's stride (llk_unpack_AB_matmul_api.h), so every index into a STRIDED
//    ring (cb_q_scaled, cb_scores) is scaled by get_consumer_stride_tiles(); ALL rings have stride 1.
//  - row_max_block: compute_kernel_lib::reduce's indexed policies read other NEOs' tiles under a thread plan
//    (llk_unpack_AB_reduce_api.h: no stride), and WaitAndPopPerTile would pop the scores exp_block needs. The row max
//    is a raw reduce with index j * stride (the row maximum, below).
//  - the causal mask and the normalisation act on DEST the product loops filled: an eltwise_chain owns its own DEST
//    window and cannot join it. The mask tile is copied into a free DEST slot and added by the SFPU in float32
//    (add_binary_tile); 1/l and the row broadcast are SFPU work on the same section (back::normalize, below).
//  - scale_q_block is a raw copy and a replayed SFPU multiply (the front half of a row, below).
// Every change of output ring re-aims the packer with pack_init (the helpers and pack_reconfig_data_format keep the
// previous target); every change of input rings re-arms the stage after an unpack format reconfig.
//
// The product loops. matmul_tiles (api/compute/matmul.h) unpacks both operands for every product, and Quasar's
// matmul_block keeps one operand only for consecutive in1 tiles of one ring (K[j0+s, d] is D_t apart, and the row-sum
// column comes from another ring, cb_ones), so neither can keep the shared operand in its source register here. The
// loops below keep it: the math releases SrcA alone (SETRWC CLR_A) between the products that share SrcB, and the
// unpack thread refills SrcA alone (UNPACR0).
//   QK: per DEST subblock and d, Q[d] (float32) is unpacked once into SrcB and the n key tiles stream
//       through SrcA, transposed.
//   PV: per key tile j, P[j] (float32) is unpacked once into SrcB and the nd value columns stream through SrcA;
//       the row-sum product (E into SrcB, the ones column into SrcA) follows the row's value products.
// Same products into the same DEST slots in the same order as matmul_tiles loops would make: bit-identical results.
// QK's MOP is matmul_init's with a closing MVMUL that clears neither source register (reuse::mop_keep_operands, armed
// by front::matmul_arm); PV's products are direct-index MVMULDIs (back::arm, below).
//
// The row sum and the normalisation (bit-identical to matmul + recip_tile + sfpu_mul_bcast_col on every shape
// tested):
//  - recip_tile + sfpu_mul_bcast_col (api/compute/eltwise_unary/recip.h, sfpu_binary_bcast.h) are bypassed for
//    back::normalize: the reciprocal runs over the whole row-sum tile (32 SFPU passes, 4 of which hold the values
//    used) and the broadcast re-folds column 0 per band for every output tile and re-records its replay per call; no
//    compute API takes 1/l once per band and scales several DEST tiles with it. With the ones tile filled in columns
//    0-15, the row sum is already broadcast across a pass's lanes, so no fold is needed at all.
//  - the full-tile matmul MOP is bypassed for the row-sum product (back::pv_products): only output faces 0 and 2
//    (columns 0-15) are read, and no matmul call computes a subset of a tile's output faces; MVMULDI with absolute
//    indices does it in 8 MVMULs a fidelity phase instead of 16. The ones tile is unpacked as faces 0 and 2 only
//    (unpack_ones).
//
// The row sum out of the key-tile loop:
//  - the chain's PackTile and pack_tile are bypassed for a second pack of each probability tile: no compute API packs
//    one DEST tile to two rings with L1 accumulation on one of them, and eltwise_chain refuses a chain whose packs do
//    not all accumulate (chain.inl, all_writers_l1_accumulation). exp_block's per-tile loop (the subtract/
//    exponential loop below: the pop right after the unpack, the push right after the pack of P) does, after the
//    push, a PACR0_TILE_INC into the row's cb_row_sum_acc entry (the packer's one buffer descriptor re-programmed
//    with that ring around it, llk_pack_program_bfd, in place of a pack_init and its MOP a tile), with
//    _llk_pack_set_l1_acc_ on around it for j > 0 (after a STALLWAIT on the packer, as Blackhole's
//    reconfigure_packer_l1_acc does). The entry holds E = sum_j P[j] in float32 at the end of the row. The pack thread
//    does it while the math thread runs the next exponential, so the second pack does not lengthen the row.
//  - pv_normalize_block then makes one row-sum product a row and subblock, E x ones on output faces 0/2 (the same
//    MVMULDI replay), after the row's value products, so E is waited for last; the key-tile loop unpacks P[j] and the
//    value tiles only. Not bit-identical to a row sum per key tile: l adds over j first (packer, float32) and then
//    over the columns (E in SrcB as Tf32), where the per-key-tile form adds each P[j]'s Tf32 columns per j in DEST.
//    Same accuracy against torch on every shape tested; up to 3.4% of the output elements differ from it by one
//    bfloat16 ulp.
//
// The row maximum (bit-identical to reduce_tile per score tile): reduce_tile<MAX, REDUCE_ROW> (api/compute/reduce.h)
// unpacks the scaler face into SrcB again for every tile and runs the row-to-column tail (ZEROSRC, MOVD2B, ELWADDDI)
// every time; the tail is idempotent and only the last tile's is needed (GMPOOL accumulates the max into DEST rows 0
// and 32, the tail copies them into column 0). The row max here unpacks the scaler once a row and holds SrcB
// (front::rowmax_part), runs the replay's four GMPOOLs for each tile but the last, and the whole reduce MOP for the
// last (front::rowmax_row). The experimental block reduce (llk_math_reduce_runtime_custom.h) is the same idea but
// static_asserts a 16-bit DEST. Max is exact under any order: column 0 of the m tile is bit-identical to
// reduce_tile's.
//
// The subtract/exponential loop (bit-identical to the eltwise_chain BinaryFpu<Sub, bcast Col> -> Exp -> PackTile on
// every shape tested):
//  - sub_tiles_bcast<COL> (api/compute/bcast.h: llk_unpack_AB<COL> + the broadcast MOP, what the chain's BinaryFpu
//    calls) unpacks m's faces 0, 0, 2, 2 into SrcB for every score tile, one dvalid and one SrcB clear per face, so
//    output faces 2 and 3 of each tile wait for an unpack the math has just made room for. No compute API keeps a
//    broadcast operand in SrcB across tiles. ecr::unpack_m_held unpacks m once per row as one SrcB tile laid out F0,
//    F0, F2, F2; the subtract (back::arm's MOP, the same ELWSUB with the column broadcast, eight per tile) then reads
//    SrcB in step with SrcA and its last ELWSUB clears SrcA alone (the one-side release of the product loops). Same
//    instruction, same operands per output face, same DEST rows: bit-identical.
//  - exp_tile<approx>(0) (api/compute/eltwise_unary/exp.h) calls calculate_exponential once per face through a face
//    loop that is kept a loop (unroll 0); back::sub_exp_tile runs the same calculate_exponential with the same
//    template arguments for each of the four faces, between _llk_math_eltwise_sfpu_start_'s STALLWAIT and
//    _llk_math_eltwise_sfpu_done_, with the face loop unrolled. The SFPU instruction sequence is the library's: the
//    accurate float32 exponential under a 32-bit DEST unless approximation was asked for, the hardware table
//    otherwise.
//
// The back half's arms (bit-identical to the calls named below on every shape tested). A RISC write to a config
// register (an address modifier, a buffer descriptor, the DEST section base) waits until the thread's queued
// instructions have drained. At the seam between a row's last exponential and its PV products matmul_init makes 12 of
// them on the math thread, loads a replay image and programs two MOPs, with the FPU idle meanwhile; the unpack thread
// sits in a wait for the row's last P tile and makes its own behind it. exp_block and pv_normalize_block arm
// themselves instead, once a block, and read nothing the stages before them left:
//  - matmul_init + reuse::mop_keep_operands (api/compute/matmul.h) are bypassed for PV: no compute API arms a product
//    in state another stage does not overwrite, and matmul_init programs an unpack MOP and replay that the
//    one-side-release loops never run. back::arm programs, at exp_block's entry, four address modifiers
//    (ADDR_MOD_3..6) and the subtract's MOP; the math thread does it under the hand-off of m from the row max, where
//    it is free. The products are direct-index MVMULDIs (the row sum's form) that read those modifiers and the SFPU's
//    ADDR_MOD_7; their replay image, a whole product with its closing MVMULDIs (16 slots a fidelity phase), is
//    recorded at the PV seam, because the compiler records the SFPU bodies into the same replay bank (ttreplay 0,32
//    for the exponential): a product is one REPLAY, its closing MVMULDI releases SrcA (and SrcB behind a key tile's
//    last product) and steps the DEST counter to the next slot, so the value tiles are in slots 0.. and l behind
//    them. Same MVMUL terms into every DEST element in the same order as matmul_init's image (per phase, K face 0
//    then K face 1): bit-identical.
//  - llk_math_eltwise_binary_init<ELWSUB, COL> + llk_unpack_AB_init<COL> (api/compute/bcast.h) are bypassed for the
//    subtract: its MOP sits on ADDR_MOD_5/6, where it and the products' modifiers coexist, and back::arm_exp programs
//    the two buffer descriptors and the transpose bits only (the init's unpack MOP and replay are never run). The
//    row's first score tile is unpacked in front of the wait for m.
//  - _set_dst_write_addr_by_rows_ and _llk_math_eltwise_sfpu_start_'s base write are bypassed in the per-tile loop
//    and in PV: tile_regs_commit leaves the section's DEST base on slot 0, where the subtract and the exponential
//    work; each of those RISC writes would wait for the instructions queued before it (two a tile and a GPR read).
//  - tile_regs_commit's math side (llk_math_dest_section_done, api/compute/reg_api.h) is bypassed for
//    back::commit_section in both block ops: the library writes the next section's DEST base from the RISC, behind a
//    STALLWAIT, so the RISC would sit in that write until the exponential had drained and push the next tile's
//    subtract, exponential image and replays only then. commit_section issues the same SEMPOST and STALLWAIT and
//    writes the same register with a WRCFG from a GPR that holds the bank's base (the math thread's DEST_REGW_OFFSET
//    / DEST_REGW_OFFSET2, unused by this part's LLK; loaded by back::arm). The RISC queues the next tile under the
//    running exponential. The exponential's SFPU instructions are the library's, issued by the same
//    calculate_exponential call per face.
//  - pv_normalize_block waits for the block's P tiles but the last, which were pushed before the block's last
//    exponential started: the unpack thread arms PV (formats, P's and V's buffer descriptors) and unpacks P[0] and V[0,
//    ..] under that exponential (P[0] into SrcB's other bank while m is held), and waits for the last P tile in front
//    of its own unpack. Two ring calls a block, not one a tile.
//
// The front half of a row (bit-identical to the calls named below on every shape tested). Between two stages the RISC
// work of an init is what the engines wait for; each bypass removes RISC work or a RISC-side wait, none changes an
// engine instruction.
//  - DataflowBuffer::wait_front (llk_wait_tiles) is bypassed in scale_q_block, qk_scores_block and row_max_block for
//    front::wait_stream: wait_front issues WAIT_TILES and then polls the SYNC busy bit until it resolves
//    (wait_sync_idle), and the unpack pipeline runs dry meanwhile; no ring call gates the unpack stream alone.
//    Nothing here reads a waited entry from the RISC side, so the UNPACRs queue behind the WAIT_TILES. QK would also
//    wait for the keys once a DEST subblock; front::wait_keys waits for each key tile once a segment. The row max
//    waits in two steps, starting on the score tiles QK pushed long ago.
//  - matmul_init (api/compute/matmul.h) is bypassed in qk_scores_block. Its math side (llk_math_matmul_init) derives
//    six address modifiers from the operands' shapes at run time, out of line; front::matmul_arm is the same builders
//    inlined (flatten) on compile-time shapes, with reuse::mop_keep_operands' MOP. Its unpack side
//    (llk_unpack_AB_matmul_init) programs two buffer descriptors and an unpack MOP the product loops never run, after
//    the wait for the scaled Q; front::qk_unpack_arm sets the transpose bit and records the four face unpacks of a K
//    tile, before that wait. No matmul init leaves the MOP out or takes compile-time shapes.
//  - reduce_init<MAX, REDUCE_ROW> (api/compute/reduce.h) is bypassed in row_max_block: front::rowmax_arm is its
//    address modifiers and replay image without the reduce MOP (the one tile a row that needs the row-to-column tail
//    issues the MOP's six instructions itself, front::rowmax_row); the unpack side is the transpose bit. The pack
//    side (llk_pack_reduce_mask_config) is the library's.
//  - the buffer descriptors of the operands (llk_unpack_program_bfd: unpacker 1's for Q or the scaler, unpacker 0's
//    for K or the scores) are programmed by the stage's own re-arm (front::qk_unpack_arm a row, front::rowmax_bfds a
//    block) and named in the UNPACRs (front::qk_subblock, front::rowmax_part); the inits above would also program an
//    unpack MOP the loops never run.
//  - eltwise_chain (CopyTile, ScaleByScalar, PackTile) and mul_unary_tile (eltwise_unary/binop_with_scalar.h) are
//    bypassed in scale_q_block: the chain takes one tile a DEST section with a blocking wait each, and mul_unary_tile
//    pushes four instructions a pass from the RISC (SFPLOAD, SFPMUL, SFPSTORE, INCRWC). front::scale_tile replays the
//    same four instructions for four passes at a time; a row's Q tiles share a DEST section and are packed in one
//    burst (front::pack_burst, in place of a pack_tile call a tile). No scalar-multiply call takes more than one pass
//    a push.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/kernel_thread_globals.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp"
#include "sdpa_deal.hpp"

using namespace sdpa;

namespace {

constexpr uint32_t cb_q_tiles = dfb::cb_q_tiles;
constexpr uint32_t cb_k = dfb::cb_k_resident;
constexpr uint32_t cb_v = dfb::cb_v_resident;
constexpr uint32_t cb_q_scaled = dfb::cb_q_scaled;
constexpr uint32_t cb_scores = dfb::cb_scores;
constexpr uint32_t cb_row_max = dfb::cb_row_max;
constexpr uint32_t cb_out = dfb::cb_out_tiles;
constexpr uint32_t cb_causal_mask = dfb::cb_causal_mask;
constexpr uint32_t cb_ones = dfb::cb_ones;
constexpr uint32_t cb_reduce_scaler = dfb::cb_reduce_scaler;
constexpr uint32_t cb_row_sum_acc = dfb::cb_row_sum_acc;

constexpr uint32_t kv_block_tiles = get_arg(args::kv_block_tiles);  // nominal score tiles of a row
constexpr uint32_t dest_slots = get_arg(args::dest_slots);
constexpr uint32_t qk_subblock_tiles = get_arg(args::qk_subblock_tiles);
constexpr uint32_t pv_subblock_tiles = get_arg(args::pv_subblock_tiles);
constexpr uint32_t out_depth_tiles = get_arg(args::out_depth_tiles);  // cb_out_tiles entries of this NEO
constexpr bool exp_approx = get_arg(args::exp_approx) != 0;

static_assert(kv_block_tiles == S_t, "regime `resident`: the whole key axis of a row is one block");
static_assert(dest_slots <= compute_kernel_lib::DEST_AUTO_LIMIT, "dest_slots must fit one DEST section");
static_assert(qk_subblock_tiles >= 2 && qk_subblock_tiles <= dest_slots, "a QK subblock (+ the mask slot) fits DEST");
static_assert(pv_subblock_tiles >= 1 && pv_subblock_tiles + 1 <= dest_slots, "PV subblock + the row-sum slot fit DEST");
static_assert(pv_subblock_tiles <= 7, "back::normalize covers nd up to 7");
static_assert(out_depth_tiles >= pv_subblock_tiles, "cb_out_tiles holds a whole PV subblock");
// Every push is a whole subblock when pv_subblock_tiles divides D_t, and the ring (OUT_DEPTH_SUBBLOCKS subblocks) is
// then a multiple of the push: no push can reach the ring's end, and pv_normalize_block does no bookkeeping.
constexpr bool out_push_may_wrap = (D_t % pv_subblock_tiles != 0) || (out_depth_tiles % pv_subblock_tiles != 0);

constexpr uint32_t ONE_TILE = 1;

// Whether this NEO has waited for the ones tile yet (pv_normalize_block waits where PV first needs it).
// thread_local: a compute kernel's .bss is one image shared by the four NEOs, TLS is per NEO (see out_pos).
thread_local bool ones_waited = false;

// ---------------------------------------------------------------------------------------------------------------
// The one-side-release product loops. Unpack side: one tile into one source register at a time.
// ---------------------------------------------------------------------------------------------------------------
#if defined(TRISC_UNPACK)
namespace reuse {
// The unpack thread's two buffer descriptors: unpacker 0's (SrcA) and unpacker 1's (SrcB).
constexpr uint32_t BFD_A = ckernel::trisc::BFD_ID_UNP0;
constexpr uint32_t BFD_B = ckernel::trisc::BFD_ID_UNP1;

// The ring's read cursor in buffer-descriptor tiles: the base an unpack index is added to (llk_unpack_AB_matmul).
inline uint32_t cursor(uint32_t cb) {
    const LocalDFBInterface& d = get_local_dfb_interface(get_operand_id(cb));
    return d.tc_slots[d.tc_idx].rd_entry_idx;
}
// in0 side: SrcB from unpacker 1, as the matmul MOP's UNPACR1_TILE_INC.
inline void unpack_b(uint32_t bfd, uint32_t l1_idx) {
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_B, 0);
    TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_B, l1_idx);
    TT_UNPACR1_TILE_INC(0, 0, bfd, 1 /*Set Dvalid*/);
}
// in1 side: SrcA from unpacker 0, as the matmul MOP's UNPACR0_TILE_INC.
inline void unpack_a(uint32_t bfd, uint32_t l1_idx) {
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, 0);
    TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, l1_idx);
    TT_UNPACR0_TILE_INC(0, 0, bfd, 1 /*Set Dvalid*/);
}

// The ones tile into SrcA, faces 0 and 2 only: the faces that hold its columns 0-15, the only ones the row-sum
// MVMULDIs (math side, rowsum) read.
inline void unpack_ones(uint32_t bfd, uint32_t l1_idx) {
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, 0);
    TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, l1_idx);
    TT_UNPACR0_FACE(0, 0, 0, 0, bfd, 0);
    TT_UNPACR0_FACE(2, 2, 0, 0, bfd, 1 /*Set Dvalid*/);
}

// The row-sum product's operands, after the value products: E (the row's sum of P tiles) into SrcB, the ones faces
// 0 and 2 into SrcA, through the descriptors back::pv_select_rowsum programmed for them.
inline void rowsum_operands(uint32_t cb_e, uint32_t e_idx, uint32_t cb_one) {
    unpack_b(BFD_B, cursor(cb_e) + e_idx);
    unpack_ones(BFD_A, cursor(cb_one));
    LLK_TDMA_GUARD_NOTE_TDMA(cb_e);
    LLK_TDMA_GUARD_NOTE_TDMA(cb_one);
}
}  // namespace reuse
#endif

// Math side: the matmul MOP with a closing MVMUL that keeps both source registers, then one SETRWC per product
// that releases SrcA alone, or both after the last product that shares SrcB.
#if defined(TRISC_MATH)
namespace reuse {
// matmul_init's MOP (_llk_math_matmul_mop_config_, 1 x 1 tile) with CLR_NONE on the closing MVMUL; the replay
// image, the address modifiers and the fidelity schedule are the ones matmul_init(in0, in1) programmed.
inline void mop_keep_operands(uint32_t in0, uint32_t in1) {
    const DataFormat src_b = static_cast<DataFormat>(get_operand_dst_format(get_operand_id(in0)));
    const DataFormat src_a = static_cast<DataFormat>(get_operand_dst_format(get_operand_id(in1)));
    const auto fidelity = math_fidelity_schedule<MATH_FIDELITY>(src_a, src_b);
    const auto geometry = _llk_math_matmul_execution_geometry_(1, 1, DEFAULT_TENSOR_SHAPE, DEFAULT_TENSOR_SHAPE);
    ckernel_template mop(
        1, fidelity.phase_count, TT_OP_REPLAY(geometry.replay_start_idx, geometry.replay_len, 0, 0, 0, 0),
        TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_4, 0));
    mop.set_last_outer_loop_instr(TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_5, 0));
    mop.program_bank0_sw_cntl(instrn_buffer);
}
inline void product(uint32_t dst, bool release_b) {
    _set_dst_write_addr_by_rows_(dst);
    ckernel_template::run_bank0_sw_cntl(instrn_buffer);
    if (release_b) {
        TTI_SETRWC(p_setrwc::CLR_AB, 0, 0, p_setrwc::SET_ABD_F);
    } else {
        TTI_SETRWC(p_setrwc::CLR_A, 0, 0, p_setrwc::SET_ABD_F);
    }
}
// QK: for d, n products into slots 0..n-1 sharing SrcB (Q[d]).
inline void qk_subblock(uint32_t n, uint32_t d_t) {
    for (uint32_t d = 0; d < d_t; ++d) {
        for (uint32_t s = 0; s < n; ++s) {
            product(s, s + 1 == n);
        }
    }
}
}  // namespace reuse
#endif

// The subtract/exponential loop: m held in SrcB for the row, the exponential's face loop unrolled.
#if defined(TRISC_UNPACK)
namespace ecr {
// m into SrcB: faces 0, 0, 2, 2 of the m tile into SrcB faces 0..3 (the column-broadcast operand of output faces
// 0..3), one dvalid. bfd_b is unpacker 1's descriptor, cb_row_max's (back::arm_exp).
inline void unpack_m_held(uint32_t bfd_b, uint32_t l1_idx) {
    TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_B, l1_idx);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_B, 0);
    TT_UNPACR1_FACE(0, 0, 0, 0, bfd_b, 0);
    TT_UNPACR1_FACE(1, 0, 0, 0, bfd_b, 0);
    TT_UNPACR1_FACE(2, 2, 0, 0, bfd_b, 0);
    TT_UNPACR1_FACE(3, 2, 0, 0, bfd_b, 1 /*Set Dvalid*/);
}
}  // namespace ecr
#endif

// ---------------------------------------------------------------------------------------------------------------
// The back half's arms: exp_block and pv_normalize_block program the Tensix state they read, once a block.
// ---------------------------------------------------------------------------------------------------------------
#if defined(TRISC_UNPACK)
namespace back {
// exp_block: S through unpacker 0 into SrcA, m through unpacker 1 into SrcB, neither transposed. The gasket formats
// are reconfig_data_format's (the caller's). llk_unpack_AB_init<COL> less the MOP and replay the loops never run.
inline void arm_exp() {
    cfg_rmw(THCON_UNPACKER0_REG0_TRANSPOSE_RMW, 0);
    cfg_rmw(THCON_UNPACKER1_REG0_TRANSPOSE_RMW, 0);
    llk_unpack_program_bfd<reuse::BFD_A>(get_operand_id(cb_scores));
    llk_unpack_program_bfd<reuse::BFD_B>(get_operand_id(cb_row_max));
}
// pv_normalize_block: P and E through unpacker 1 into SrcB, V and the ones through unpacker 0 into SrcA. Each unpacker
// has one descriptor, so a subblock programs P and V for its key tiles (pv_select_key_tiles), then E and the ones for
// its row-sum product (pv_select_rowsum).
inline void arm_pv() {
    cfg_rmw(THCON_UNPACKER0_REG0_TRANSPOSE_RMW, 0);
    cfg_rmw(THCON_UNPACKER1_REG0_TRANSPOSE_RMW, 0);
}
inline void pv_select_key_tiles() {
    llk_unpack_program_bfd<reuse::BFD_B>(get_operand_id(cb_scores));
    llk_unpack_program_bfd<reuse::BFD_A>(get_operand_id(cb_v));
}
inline void pv_select_rowsum() {
    llk_unpack_program_bfd<reuse::BFD_B>(get_operand_id(cb_row_sum_acc));
    llk_unpack_program_bfd<reuse::BFD_A>(get_operand_id(cb_ones));
}
// Key tiles [j0, j1) of a PV subblock: P[j] into SrcB once, then its nd value columns V[j, d0 + c] through SrcA.
// p_l1 / v_l1 are the buffer-descriptor tile indices of P[0] and V[0, d0].
inline void pv_key_tiles(
    uint32_t p_l1, uint32_t sp, uint32_t v_l1, uint32_t j0, uint32_t j1, uint32_t nd, uint32_t d_t) {
    for (uint32_t j = j0; j < j1; ++j) {
        reuse::unpack_b(reuse::BFD_B, p_l1 + j * sp);
        for (uint32_t c = 0; c < nd; ++c) {
            reuse::unpack_a(reuse::BFD_A, v_l1 + j * d_t + c);
        }
    }
    LLK_TDMA_GUARD_NOTE_TDMA(cb_scores);
    LLK_TDMA_GUARD_NOTE_TDMA(cb_v);
}
}  // namespace back
#endif

#if defined(TRISC_MATH)
namespace back {
// The math state of the back half. Armed once a block at exp_block's entry, behind exp_tile_init and recip_tile_init
// (which program the SFPU's ADDR_MOD_7 with no increment), under the hand-off of m:
//   ADDR_MOD_6  SrcA, SrcB and DEST += 8 rows: the subtract's step
//   ADDR_MOD_5  counters and fidelity cleared: closes the subtract of a tile, the last product of a key tile and
//               the row-sum product
//   ADDR_MOD_4  no increment, fidelity += the schedule's step: closes a fidelity phase of a product
//   ADDR_MOD_3  DEST += one tile, fidelity cleared: closes a product that is not the last of its key tile
//   MOP bank 0  S - m for one tile: 8 ELWSUB with the column broadcast, the last releases SrcA alone and clears the
//               counters
// The exponential leaves all of it alone. What it does not leave is the replay bank, into which the compiler records
// the SFPU bodies: the products' image is recorded per PV subblock (pv_products).
static_assert(ELTWISE_MATH_ROWS == 8, "the direct-index image below is written for the 8-row FPU");
constexpr uint32_t ROWS_PER_TILE = 64;
// The products' ALU formats (P in SrcB, V in SrcA, as matmul_init(in0, in1) programs them; the row-sum product's E and
// ones share them) and the fidelity phases of their schedule. Every library init programs its own ALU formats, so the
// ones exp_block's subtract left are replaced here.
inline uint32_t pv_formats(uint32_t in0, uint32_t in1) {
    const DataFormat src_b = static_cast<DataFormat>(get_operand_dst_format(get_operand_id(in0)));
    const DataFormat src_a = static_cast<DataFormat>(get_operand_dst_format(get_operand_id(in1)));
    _configure_alu_cfg_<AluCfgType::DEFAULT, DST_ACCUM_MODE>(src_a, src_b);
    return math_fidelity_schedule<MATH_FIDELITY>(src_a, src_b).phase_count;
}
inline void arm(uint32_t in0, uint32_t in1) {
    const DataFormat src_b = static_cast<DataFormat>(get_operand_dst_format(get_operand_id(in0)));
    const DataFormat src_a = static_cast<DataFormat>(get_operand_dst_format(get_operand_id(in1)));
    const auto fidelity = math_fidelity_schedule<MATH_FIDELITY>(src_a, src_b);
    // The subtract's ALU formats (S in SrcA, m in SrcB), as the eltwise binary init programs them.
    _configure_alu_cfg_<AluCfgType::DEFAULT, DST_ACCUM_MODE>(
        static_cast<DataFormat>(get_operand_dst_format(get_operand_id(cb_scores))),
        static_cast<DataFormat>(get_operand_dst_format(get_operand_id(cb_row_max))));
    addr_mod_t{
        .srca = {.incr = 0, .clr = 0, .cr = 0},
        .srcb = {.incr = 0, .clr = 0, .cr = 0},
        .dest = {.incr = ROWS_PER_TILE, .clr = 0, .cr = 0},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(ADDR_MOD_3);
    addr_mod_t{
        .srca = {.incr = 0, .clr = 0, .cr = 0},
        .srcb = {.incr = 0, .clr = 0, .cr = 0},
        .dest = {.incr = 0, .clr = 0, .cr = 0},
        .fidelity = {.incr = fidelity.phase_increment, .clr = 0},
    }
        .set(ADDR_MOD_4);
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 0},
        .srcb = {.incr = 0, .clr = 1, .cr = 0},
        .dest = {.incr = 0, .clr = 1, .cr = 0},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set(ADDR_MOD_5);
    addr_mod_t{
        .srca = {.incr = ELTWISE_MATH_ROWS, .clr = 0, .cr = 0},
        .srcb = {.incr = ELTWISE_MATH_ROWS, .clr = 0, .cr = 0},
        .dest = {.incr = ELTWISE_MATH_ROWS, .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_6);
    constexpr uint32_t n = (4 * 16) / ELTWISE_MATH_ROWS;
    ckernel_template mop(n, 1, TT_OP_ELWSUB(p_elwise::CLR_NONE, 0, p_elwise::SRCB_BCAST_COL, ADDR_MOD_6, 0));
    mop.set_last_outer_loop_instr(TT_OP_ELWSUB(p_elwise::CLR_SRCA_VLD, 0, p_elwise::SRCB_BCAST_COL, ADDR_MOD_5, 0));
    mop.program_bank0_sw_cntl(instrn_buffer);
    // The two DEST banks' bases for commit_section's WRCFG.
    ckernel::regfile[p_gpr_math::DEST_REGW_OFFSET] = 0;
    ckernel::regfile[p_gpr_math::DEST_REGW_OFFSET2] =
        DST_ACCUM_MODE ? ckernel::trisc::DEST_REGISTER_HALF_SIZE >> 1 : ckernel::trisc::DEST_REGISTER_HALF_SIZE;
    // The section's DEST base on slot 0 (where tile_regs_commit leaves it), every counter at zero: neither block op
    // writes the base again.
    ckernel::trisc::_set_dest_section_base_<ckernel::TRISC_ID>(ckernel::trisc::_get_dest_buffer_base_());
    _reset_counters_<p_setrwc::SET_ABD_F>();
}
// tile_regs_commit's math side (llk_math_dest_section_done) with the next section's DEST base written by the
// instruction stream (a WRCFG from the GPR that holds the bank's base, behind the same STALLWAIT) instead of by the
// RISC, which would wait in that write until the exponential had drained.
inline void commit_section() {
    static_assert(ckernel::TRISC_ID == 1 && !UnpackToDestEn);
    _llk_sync_post_<p_stall::MATH, p_stall::WAIT_SFPU>(semaphore::MATH_PACK);
    if constexpr (DST_SYNC_MODE == DstSync::SyncHalf) {
        ckernel::trisc::_update_dest_register_offset_<DST_ACCUM_MODE>();
        _llk_stall_cfg_on_<p_stall::WAIT_SFPU, p_stall::MATH>();
        if (ckernel::trisc::_get_dest_buffer_base_() == 0) {
            TTI_WRCFG(p_gpr_math::DEST_REGW_OFFSET, p_cfg::WRCFG_32b, DEST_TARGET_REG_CFG_MATH_SEC1_Offset_ADDR32);
        } else {
            TTI_WRCFG(p_gpr_math::DEST_REGW_OFFSET2, p_cfg::WRCFG_32b, DEST_TARGET_REG_CFG_MATH_SEC1_Offset_ADDR32);
        }
    }
}
// S - m into DEST slot 0 and the exponential over it: the subtract's MOP (its last ELWSUB clears the counters), then
// exp_tile<exp_approx>(0) with its face loop unrolled and without the DEST-base write of its start: the same
// calculate_exponential with the same template arguments, once per face.
inline void sub_exp_tile() {
    ckernel_template::run_bank0_sw_cntl(instrn_buffer);
    TTI_STALLWAIT(p_stall::STALL_SFPU, 0, 0, p_stall::MATH);  // _llk_math_eltwise_sfpu_start_ less its base write
#pragma GCC unroll 4
    for (int face = 0; face < 4; face++) {
        ckernel::sfpu::calculate_exponential<exp_approx, DST_ACCUM_MODE, false, 8, true>();
        _llk_math_eltwise_sfpu_inc_dst_face_addr_();
    }
    _llk_math_eltwise_sfpu_done_();
}

// A product, addressed directly: MVMULDI takes SrcB, SrcA and DEST row indices in four-row units (relative to the
// counters, which stay at zero but for the DEST counter, the slot). Out face 0 = B0 A0 + B1 A2, out face 2 = B2 A0 +
// B3 A2, out face 1 = B0 A1 + B1 A3, out face 3 = B2 A1 + B3 A3 (SrcB = faces B0..B3, SrcA = faces A0..A3): K face 0
// then K face 1 into each output face, as the full tile's MVMUL image, with the output faces of columns 0-15 first.
// So the first 7 MVMULDIs are the row-sum product (E x ones, 1.0 in columns 0-15: faces 0 and 2 only) less its
// closing one. emit_phase is a fidelity phase less the closing MVMULDI (rows 8-15 of B3 A3).
constexpr uint32_t MM_REPLAY = 0;
constexpr uint32_t MM_LEN = 15;
constexpr uint32_t RS_LEN = 7;
inline void emit_phase() {
    TTI_MVMULDI(p_setrwc::CLR_NONE, 0, 0x0, 0x0, ADDR_MOD_7, 0x0);  // B0 A0 -> out face 0, rows 0-7
    TTI_MVMULDI(p_setrwc::CLR_NONE, 0, 0x2, 0x0, ADDR_MOD_7, 0x2);  //                     rows 8-15
    TTI_MVMULDI(p_setrwc::CLR_NONE, 0, 0x8, 0x0, ADDR_MOD_7, 0x8);  // B2 A0 -> out face 2
    TTI_MVMULDI(p_setrwc::CLR_NONE, 0, 0xA, 0x0, ADDR_MOD_7, 0xA);
    TTI_MVMULDI(p_setrwc::CLR_NONE, 0, 0x4, 0x8, ADDR_MOD_7, 0x0);  // B1 A2 -> out face 0
    TTI_MVMULDI(p_setrwc::CLR_NONE, 0, 0x6, 0x8, ADDR_MOD_7, 0x2);
    TTI_MVMULDI(p_setrwc::CLR_NONE, 0, 0xC, 0x8, ADDR_MOD_7, 0x8);  // B3 A2 -> out face 2, rows 0-7
    TTI_MVMULDI(p_setrwc::CLR_NONE, 0, 0xE, 0x8, ADDR_MOD_7, 0xA);  //                     rows 8-15
    TTI_MVMULDI(p_setrwc::CLR_NONE, 0, 0x0, 0x4, ADDR_MOD_7, 0x4);  // B0 A1 -> out face 1
    TTI_MVMULDI(p_setrwc::CLR_NONE, 0, 0x2, 0x4, ADDR_MOD_7, 0x6);
    TTI_MVMULDI(p_setrwc::CLR_NONE, 0, 0x8, 0x4, ADDR_MOD_7, 0xC);  // B2 A1 -> out face 3
    TTI_MVMULDI(p_setrwc::CLR_NONE, 0, 0xA, 0x4, ADDR_MOD_7, 0xE);
    TTI_MVMULDI(p_setrwc::CLR_NONE, 0, 0x4, 0xC, ADDR_MOD_7, 0x4);  // B1 A3 -> out face 1
    TTI_MVMULDI(p_setrwc::CLR_NONE, 0, 0x6, 0xC, ADDR_MOD_7, 0x6);
    TTI_MVMULDI(p_setrwc::CLR_NONE, 0, 0xC, 0xC, ADDR_MOD_7, 0xC);  // B3 A3 -> out face 3, rows 0-7
}
// The closing MVMULDI of a product: `last` of its key tile releases SrcA and SrcB and clears the counters (the next
// key tile starts on slot 0), another releases SrcA alone and steps the DEST counter a slot.
inline void close_product(bool last) {
    if (last) {
        TTI_MVMULDI(p_setrwc::CLR_AB, 0, 0xE, 0xC, ADDR_MOD_5, 0xE);
    } else {
        TTI_MVMULDI(p_setrwc::CLR_A, 0, 0xE, 0xC, ADDR_MOD_3, 0xE);
    }
}
// PV: for j, nd value products into slots 0..nd-1 sharing SrcB (P[j]); then the row-sum product E x ones into slot
// nd. With one or two fidelity phases (every call of the op today: a bfloat16 V has no low mantissa bits) the replay
// image holds the whole product, closing MVMULDIs included, 16 slots a phase: a product is one REPLAY, and the last
// of a key tile, where there are several, a REPLAY short of the closing MVMULDI and its own. With more phases the
// image is one phase and its phase-closing MVMULDI.
inline void pv_products(uint32_t kv, uint32_t nd, uint32_t phases) {
    const bool one_slot = nd == 1;
    if (phases <= 2) {
        const uint32_t len = 16 * phases;
        TT_REPLAY(MM_REPLAY, len, 0, 0, 0, 1 /*load*/);
        if (phases == 2) {
            emit_phase();
            TTI_MVMULDI(p_setrwc::CLR_NONE, 0, 0xE, 0xC, ADDR_MOD_4, 0xE);  // next phase
        }
        emit_phase();
        close_product(one_slot);
        for (uint32_t j = 0; j < kv; ++j) {
            for (uint32_t c = 0; c < nd; ++c) {
                if (one_slot || c + 1 < nd) {
                    TT_REPLAY(MM_REPLAY, len, 0, 0, 0, 0);
                } else {
                    TT_REPLAY(MM_REPLAY, len - 1, 0, 0, 0, 0);
                    close_product(true);
                }
            }
        }
    } else {
        TTI_REPLAY(MM_REPLAY, MM_LEN + 1, 0, 0, 0, 1 /*load*/);
        emit_phase();
        TTI_MVMULDI(p_setrwc::CLR_NONE, 0, 0xE, 0xC, ADDR_MOD_4, 0xE);  // next phase
        for (uint32_t j = 0; j < kv; ++j) {
            for (uint32_t c = 0; c < nd; ++c) {
                for (uint32_t ph = 1; ph < phases; ++ph) {
                    TTI_REPLAY(MM_REPLAY, MM_LEN + 1, 0, 0, 0, 0);
                }
                TTI_REPLAY(MM_REPLAY, MM_LEN, 0, 0, 0, 0);
                close_product(c + 1 == nd);
            }
        }
    }
    // The row sum, behind the value tiles: 8 MVMULDIs a phase, the image's first 7 and the closing one (rows
    // 8-15 of B3 A2), which releases E and the ones and clears the counters at the end.
    TT_SETRWC(p_setrwc::CLR_NONE, 0, nd * ROWS_PER_TILE, p_setrwc::SET_D);
    for (uint32_t ph = 1; ph < phases; ++ph) {
        TTI_REPLAY(MM_REPLAY, RS_LEN, 0, 0, 0, 0);
        TTI_MVMULDI(p_setrwc::CLR_NONE, 0, 0xE, 0x8, ADDR_MOD_4, 0xA);
    }
    TTI_REPLAY(MM_REPLAY, RS_LEN, 0, 0, 0, 0);
    TTI_MVMULDI(p_setrwc::CLR_AB, 0, 0xE, 0x8, ADDR_MOD_5, 0xA);
}

// O[:, c] *= 1 / l for the ND value tiles in slots 0..ND-1, with l in every column 0-15 of slot ND (the ones tile
// holds 1.0 in its faces 0 and 2). sfpi dst_reg[] counts SFPU passes, 8 per face and 32 per tile; a pass reads 4 rows
// x 8 even or odd columns. Pass 16 fp + 2 b (face 0 or 2, even columns) of slot ND holds l of band b's four rows in
// all its lanes: its reciprocal is the band's factor, already broadcast along the row. 8 reciprocals, then loads,
// multiplies and stores grouped by four independent registers per pass of the value tiles. The same
// _sfpu_reciprocal_<2> of the same l, the same product: bit-identical to recip_tile + sfpu_mul_bcast_col.
template <uint32_t ND>
inline void normalize_tiles() {
    constexpr uint32_t T = 32;
#pragma GCC unroll 2
    for (uint32_t fp = 0; fp < 2; ++fp) {
#pragma GCC unroll 4
        for (uint32_t b = 0; b < 4; ++b) {
            const uint32_t o = 16 * fp + 2 * b;
            const sfpi::vFloat r = ckernel::sfpu::_sfpu_reciprocal_<2>(sfpi::dst_reg[ND * T + o]);
#pragma GCC unroll 7
            for (uint32_t c = 0; c < ND; ++c) {
                sfpi::vFloat d0 = sfpi::dst_reg[c * T + o + 0];
                sfpi::vFloat d1 = sfpi::dst_reg[c * T + o + 1];
                sfpi::vFloat d2 = sfpi::dst_reg[c * T + o + 8];
                sfpi::vFloat d3 = sfpi::dst_reg[c * T + o + 9];
                d0 = d0 * r;
                d1 = d1 * r;
                d2 = d2 * r;
                d3 = d3 * r;
                sfpi::dst_reg[c * T + o + 0] = d0;
                sfpi::dst_reg[c * T + o + 1] = d1;
                sfpi::dst_reg[c * T + o + 8] = d2;
                sfpi::dst_reg[c * T + o + 9] = d3;
            }
        }
    }
}
template <uint32_t ND>
inline void normalize_call() {
    TTI_STALLWAIT(p_stall::STALL_SFPU, 0, 0, p_stall::MATH);  // _llk_math_eltwise_sfpu_start_ less its base write
    normalize_tiles<ND>();
    _llk_math_eltwise_sfpu_done_();
}
inline void normalize(uint32_t nd) {
    switch (nd) {
        case 1: normalize_call<1>(); break;
        case 2: normalize_call<2>(); break;
        case 3: normalize_call<3>(); break;
        case 4: normalize_call<4>(); break;
        case 5: normalize_call<5>(); break;
        case 6: normalize_call<6>(); break;
        default: normalize_call<7>(); break;
    }
}
}  // namespace back
#endif

// tile_regs_commit with the math side's back::commit_section (no unpack-to-dest: the unpack side has no part).
inline void commit_dest_section() { MATH((back::commit_section())); }

// The second pack of exp_block: DEST tile 0 into the row's cb_row_sum_acc entry, accumulating into L1 when `acc`
// (every tile of the row but the first). The packer has one buffer descriptor, the scores' (the pack MOP's): it is
// re-programmed with cb_row_sum_acc for the PACR and back with `back_to` behind it.
#if defined(TRISC_PACK)
namespace row_sum_acc {
inline uint32_t write_index(uint32_t cb) {
    LocalDFBInterface& d = get_local_dfb_interface(get_output_id(cb));
    return d.tc_slots[d.tc_idx].wr_entry_idx;
}
inline void set_l1_acc(uint32_t on) {
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::NOTHING, p_stall::NOTHING, p_stall::PACK);
    _llk_pack_set_l1_acc_<p_pacr::PACK0>(on != 0);
}
inline void pack(uint32_t l1_idx, bool acc, uint32_t back_to) {
    llk_pack_program_bfd(get_output_id(cb_row_sum_acc));
    if (acc) {
        set_l1_acc(1);
    }
    TTI_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_pacr::PACK0, 0);
    TT_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_pacr::PACK0, l1_idx);
    TT_PACR0_TILE_INC(1, 0, ckernel::trisc::BFD_ID_PACK0, 0);
    if (acc) {
        set_l1_acc(0);
    }
    llk_pack_program_bfd(get_output_id(back_to));
    LLK_TDMA_GUARD_NOTE_TDMA(cb_row_sum_acc);
}
}  // namespace row_sum_acc
#endif

// ---------------------------------------------------------------------------------------------------------------
// The front half of a row with lean re-arms: scale_q_block, qk_scores_block and row_max_block.
//
// Tensix state. On entry scale_q_block needs only what compute_kernel_hw_startup left (the ALU formats it latched):
// every row re-arms all it uses, so nothing is assumed of what exp_block and pv_normalize_block leave behind, and
// nothing is kept across them but one thread_local record (k_waited). The three stages leave overwritten, for
// exp_block: on the math thread ADDR_MOD_0-5 (the reduce's), ADDR_MOD_7 (all zero, the SFPU's), replay slots 0-14
// (0-8 the reduce's image, 9-14 the matmul's tail) and 16-28 (the scalar multiply), MOP bank 0 (the matmul's
// keep-operands MOP, or the mask copy's after a causal row: no reduce MOP), LREG0-4, the tile-shape GPR (64 rows),
// counters cleared, no source register held; on the unpack thread the transpose bit of unpacker 0 set and
// unpacker 1's clear, the formats of (cb_scores, cb_reduce_scaler), replay slots 0-3 (a K tile's faces), both buffer
// descriptors (the scores' and the scaler's), unpack MOP bank 0 as
// copy_init left it; on the pack thread the packer aimed at cb_row_max, the reduce's edge mask cleared
// (reduce_uninit).
// ---------------------------------------------------------------------------------------------------------------
namespace front {
#if defined(TRISC_PACK)
// n DEST tiles (slots 0..n-1) into the next n entries of the ring the packer is aimed at (pack_init), as n pack_tile
// calls in order would put them, with one pair of index sets and the PACRs. The entries of one NEO are `stride`
// tiles apart; the destination step is its own instruction (ttsim implements PACR0_TILE_INC with a destination
// increment of 0 or 1 only).
inline void pack_burst(uint32_t cb, uint32_t n) {
    LocalDFBInterface& d = get_local_dfb_interface(get_output_id(cb));
    const uint32_t stride = d.stride_size_tiles;
    TTI_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_pacr::PACK0, 0);
    TT_SET_DST_TILE_FACE_ROW_IDX(
        p_set_inc_sel::TILE_SEL, p_pacr::PACK0, d.tc_slots[d.tc_idx].wr_entry_idx + d.wr_entry_ptr);
    for (uint32_t s = 0; s < n; ++s) {
        TT_PACR0_TILE_INC(0, 1, ckernel::trisc::BFD_ID_PACK0, 0);  // the descriptor pack_init programmed
        TT_INC_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_pacr::PACK0, stride);
    }
    d.wr_entry_ptr += n * stride;  // the in-order cursor pack_tile keeps (push_back clears it)
    LLK_TDMA_GUARD_NOTE_TDMA(cb);
}
#endif

// Tiles of the resident key segment this NEO has already waited for (thread_local: see ones_waited).
thread_local uint32_t k_waited = 0;

#if defined(TRISC_UNPACK)
// WAIT_TILES holds its count in ten bits.
static_assert(kv_segment_tiles < 1024 && q_block_tiles * kv_block_tiles < 1024, "front::wait_stream: count field");
// A ring wait that gates the unpack instruction stream only: the WAIT_TILES of DataflowBuffer::wait_front without
// its RISC-side poll for the wait to resolve.
inline void wait_stream(uint32_t cb, uint32_t n) {
    const LocalDFBInterface& d = get_local_dfb_interface(get_operand_id(cb));
    TT_WAIT_TILES(ckernel::p_stall::STALL_UNPACK, n, dfb::get_counter_id(d.tc_slots[d.tc_idx].packed_tile_counter));
    LLK_TDMA_GUARD_NOTE_WAIT(cb);
}
// The keys up to `need` tiles of the segment: waited once. qk_scores_block clears the count when its block is the
// last of the segment (kernel_main releases the segment after it).
inline void wait_keys(uint32_t need) {
    if (need > k_waited) {
        wait_stream(dfb::cb_k_resident, need);
        k_waited = need;
    }
}
// The row max's descriptors: the scaler through unpacker 1, the scores through unpacker 0.
inline void rowmax_bfds() {
    llk_unpack_program_bfd<reuse::BFD_B>(get_operand_id(dfb::cb_reduce_scaler));
    llk_unpack_program_bfd<reuse::BFD_A>(get_operand_id(dfb::cb_scores));
}
// Unpacker 0 transposes (K for the products, the scores for REDUCE_ROW), unpacker 1 does not: what the unpack sides
// of matmul_init(transpose) and reduce_init<MAX, REDUCE_ROW> set.
inline void transpose_unp0() {
    cfg_rmw(THCON_UNPACKER0_REG0_TRANSPOSE_RMW, 1);
    cfg_rmw(THCON_UNPACKER1_REG0_TRANSPOSE_RMW, 0);
}
// QK's unpack side: the transpose bit, the descriptors (Q through unpacker 1, K through unpacker 0; a causal row's
// mask copy re-programs unpacker 0's, so they are programmed a row) and the four face unpacks of a transposed K tile in
// replay slots 0-3 (as _llk_unpack_matmul_mop_config_ records them), replayed per tile by qk_subblock.
inline void qk_unpack_arm() {
    transpose_unp0();
    llk_unpack_program_bfd<reuse::BFD_B>(get_operand_id(dfb::cb_q_scaled));
    llk_unpack_program_bfd<reuse::BFD_A>(get_operand_id(dfb::cb_k_resident));
    constexpr uint32_t bfd_k = reuse::BFD_A;
    load_replay_buf<0, 4>([] {
        TT_UNPACR0_FACE(0, 0, 0, 0, bfd_k, 0);
        TT_UNPACR0_FACE(1, 2, 0, 0, bfd_k, 0);
        TT_UNPACR0_FACE(2, 1, 0, 0, bfd_k, 0);
        TT_UNPACR0_FACE(3, 3, 0, 0, bfd_k, 1 /*Set Dvalid*/);
    });
}
// QK subblock of row i (reuse::qk_subblock's unpacks in its order): for d, Q[i, d] into SrcB once, then
// K[j0 + s, d] transposed for s < n through SrcA.
inline void qk_subblock(uint32_t cb_q, uint32_t cb_kk, uint32_t q_idx0, uint32_t sq, uint32_t k_idx0, uint32_t n,
                        uint32_t d_t) {
    const uint32_t q_l1 = reuse::cursor(cb_q) + q_idx0;
    const uint32_t k_l1 = reuse::cursor(cb_kk) + k_idx0;
    for (uint32_t d = 0; d < d_t; ++d) {
        reuse::unpack_b(reuse::BFD_B, q_l1 + d * sq);
        for (uint32_t s = 0; s < n; ++s) {
            TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, 0);
            TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, k_l1 + s * d_t + d);
            TTI_REPLAY(0, 4, 0, 0, 0, 0);
        }
    }
    LLK_TDMA_GUARD_NOTE_TDMA(cb_q);
    LLK_TDMA_GUARD_NOTE_TDMA(cb_kk);
}
// The row max's unpacks for score tiles [j0, j1) of a row (ring indices base + j * stride), the scaler face into
// SrcB first when `with_scaler`: the UNPACRs of the block row max, with the descriptors named.
inline void rowmax_part(uint32_t cb_s, uint32_t cb_scaler, uint32_t base, uint32_t stride, uint32_t j0, uint32_t j1,
                        bool with_scaler) {
    if (with_scaler) {
        TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_B, reuse::cursor(cb_scaler));
        TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_B, 0);
        TT_UNPACR1_FACE_INC(0, 0, 0, 0, reuse::BFD_B, 1 /*Set Dvalid*/);
        LLK_TDMA_GUARD_NOTE_TDMA(cb_scaler);
    }
    const uint32_t l1 = reuse::cursor(cb_s) + base;
    constexpr uint32_t bfd_s = reuse::BFD_A;
    for (uint32_t j = j0; j < j1; ++j) {
        TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, l1 + j * stride);
        TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, 0);
        TT_UNPACR0_FACE_INC(0, 1, 0, 0, bfd_s, 1 /*Set Dvalid*/);
        TT_UNPACR0_FACE_INC(0, 1, 0, 0, bfd_s, 1 /*Set Dvalid*/);
        TT_UNPACR0_FACE_INC(0, 1, 0, 0, bfd_s, 1 /*Set Dvalid*/);
        TT_UNPACR0_FACE_INC(0, 1, 0, 0, bfd_s, 1 /*Set Dvalid*/);
    }
    LLK_TDMA_GUARD_NOTE_TDMA(cb_s);
}
#endif

#if defined(TRISC_MATH)
// x * scale over a DEST tile, as mul_unary_tile computes it (calculate_binop_with_scalar: per SFPU pass one SFPLOAD,
// one SFPMUL by the scalar, one SFPSTORE, the DEST counter stepped by a pass), with the passes taken four at a time
// from the replay buffer: four loads, four multiplies, four stores, one counter step, recorded once a block (slots
// 16-28, past the matmul image). Same instruction per element, same operands: bit-identical. The scalar sits in
// LREG0 for the block (SFPLOADI low half then high half, as sfpi loads a 32-bit constant).
constexpr uint32_t SQ_REPLAY_START = 16;
constexpr uint32_t SQ_REPLAY_LEN = 13;
inline void scale_arm(uint32_t scale_bits) {
    TT_SFPLOADI(p_sfpu::LREG0, 2 /*low 16 bits*/, scale_bits & 0xFFFF);
    TT_SFPLOADI(p_sfpu::LREG0, 8 /*high 16 bits*/, scale_bits >> 16);
    load_replay_buf<SQ_REPLAY_START, SQ_REPLAY_LEN>([] {
        TTI_SFPLOAD(p_sfpu::LREG1, 0, ADDR_MOD_7, 0, 0);
        TTI_SFPLOAD(p_sfpu::LREG2, 0, ADDR_MOD_7, 0, 2);
        TTI_SFPLOAD(p_sfpu::LREG3, 0, ADDR_MOD_7, 0, 4);
        TTI_SFPLOAD(p_sfpu::LREG4, 0, ADDR_MOD_7, 0, 6);
        TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG0, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);
        TTI_SFPMUL(p_sfpu::LREG2, p_sfpu::LREG0, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);
        TTI_SFPMUL(p_sfpu::LREG3, p_sfpu::LREG0, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
        TTI_SFPMUL(p_sfpu::LREG4, p_sfpu::LREG0, p_sfpu::LCONST_0, p_sfpu::LREG4, 0);
        TTI_SFPSTORE(p_sfpu::LREG1, 0, ADDR_MOD_7, 0, 0);
        TTI_SFPSTORE(p_sfpu::LREG2, 0, ADDR_MOD_7, 0, 2);
        TTI_SFPSTORE(p_sfpu::LREG3, 0, ADDR_MOD_7, 0, 4);
        TTI_SFPSTORE(p_sfpu::LREG4, 0, ADDR_MOD_7, 0, 6);
        TTI_INCRWC(0, 0, 0, 8);
    });
}
inline void scale_tile(uint32_t dst) {
    _llk_math_eltwise_sfpu_start_(dst);
#pragma GCC unroll 8
    for (uint32_t g = 0; g < 8; ++g) {  // 32 passes a tile, four a replay
        TTI_REPLAY(SQ_REPLAY_START, SQ_REPLAY_LEN, 0, 0, 0, 0);
    }
    _llk_math_eltwise_sfpu_done_();
}
// What matmul_init's math side leaves for full 32 x 32 operands and a 1 x 1 block (the ALU formats, the six address
// modifiers, the 15-MVMUL replay image at slots 0-14, the tile-shape GPR, cleared counters), then
// reuse::mop_keep_operands' MOP.
// The library's own builders, inlined here (flatten) so that the shapes fold at compile time.
__attribute__((flatten)) inline void matmul_arm(uint32_t in0, uint32_t in1) {
    const DataFormat src_b = static_cast<DataFormat>(get_operand_dst_format(get_operand_id(in0)));
    const DataFormat src_a = static_cast<DataFormat>(get_operand_dst_format(get_operand_id(in1)));
    const auto fidelity = math_fidelity_schedule<MATH_FIDELITY>(src_a, src_b);
    const auto geometry = _llk_math_matmul_execution_geometry_(1, 1, DEFAULT_TENSOR_SHAPE, DEFAULT_TENSOR_SHAPE);
    _configure_alu_cfg_<AluCfgType::DEFAULT, DST_ACCUM_MODE>(src_a, src_b);
    _llk_math_matmul_addrmod_<false>(fidelity, 1, 1, geometry);
    _llk_math_matmul_load_replay_<false>(geometry.use_half_face_replay);
    reuse::mop_keep_operands(in0, in1);
    _set_tile_shape_idx_gpr_(geometry.dst_rows_per_tile);
    _reset_counters_<p_setrwc::SET_ABD_F>();
}
// The row max without the reduce MOP: reduce_init<MAX, REDUCE_ROW>'s address modifiers and its replay image for a
// full tile on the 8-row FPU (_llk_math_reduce_row_max_mop_config_: slots 0-3 the four GMPOOLs, 4 ZEROSRC, 5-6 the
// two MOVD2Bs, 7-8 the two ELWADDDIs), the tile-shape GPR, cleared counters.
static_assert(ELTWISE_MATH_ROWS == 8, "front::rowmax_arm: the reduce replay image of the 8-row FPU");
inline void rowmax_arm() {
    // The ALU formats llk_math_reduce_init<MAX, REDUCE_ROW> programs: the scores in SrcA, the scaler in SrcB, each at
    // the width of a row moved back from DEST.
    constexpr auto alu_format = [](const DataFormat f) { return ckernel::math::dest_src_format<DST_ACCUM_MODE>(f); };
    static_assert(
        !reduce_swaps_operands<PoolType::MAX, ReduceDim::REDUCE_ROW>() &&
            reduce_moves_dest_to_src<PoolType::MAX, ReduceDim::REDUCE_ROW>(),
        "front::rowmax_arm: the reduce's operand order and widths");
    _configure_alu_cfg_<AluCfgType::DEFAULT, DST_ACCUM_MODE>(
        alu_format(static_cast<DataFormat>(get_operand_dst_format(get_operand_id(dfb::cb_scores)))),
        alu_format(static_cast<DataFormat>(get_operand_dst_format(get_operand_id(dfb::cb_reduce_scaler)))));
    _llk_math_reduce_row_max_addrmod_(DEFAULT_TENSOR_SHAPE);
    load_replay_buf<0, 9>([] {
        TTI_GMPOOL(p_gpool::CLR_SRCA_VLD, p_gpool::DIM_16X16, ADDR_MOD_1, p_gpool::INDEX_DIS, 0);
        TTI_GMPOOL(p_gpool::CLR_SRCA_VLD, p_gpool::DIM_16X16, ADDR_MOD_2, p_gpool::INDEX_DIS, 0);
        TTI_GMPOOL(p_gpool::CLR_SRCA_VLD, p_gpool::DIM_16X16, ADDR_MOD_1, p_gpool::INDEX_DIS, 0);
        TTI_GMPOOL(p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_3, p_gpool::INDEX_DIS, 0);
        TTI_ZEROSRC(0, 0, 0, 0, p_zerosrc::READ_BANK, p_zerosrc::CURR_BANK, p_zerosrc::CLR_A);
        TTI_MOVD2B(0, p_movd2b::SRC_ROW32_OFFSET, ADDR_MOD_0, p_movd2b::MOV_1_ROW, 1 /*transpose*/, 0);
        TTI_MOVD2B(0, p_movd2b::SRC_ROW32_OFFSET, ADDR_MOD_0, p_movd2b::MOV_1_ROW, 0 /*transpose*/, 0);
        TTI_ELWADDDI(p_elwise::CLR_NONE, 0x0, p_movd2b::SRC_ROW32_OFFSET >> 2, 0x0, ADDR_MOD_4, 0);
        TTI_ELWADDDI(p_elwise::CLR_NONE, 0x0, p_movd2b::SRC_ROW32_OFFSET >> 2, 0x0, ADDR_MOD_5, 0);
    });
    _set_tile_shape_idx_gpr_(DEFAULT_TENSOR_SHAPE.face_r_dim * DEFAULT_TENSOR_SHAPE.total_num_faces());
    _reset_counters_<p_setrwc::SET_ABD_F>();
}
// The block row max with the last tile's reduce MOP written out (for a full tile: start op REPLAY(0, 5), twice
// REPLAY(5, 2) and REPLAY(7, 2), end op SETRWC CLR_A): the four GMPOOLs for each tile but the last, GMPOOLs and the
// row-to-column tail for the last, into DEST tile 0.
inline void rowmax_row(uint32_t kv) {
    _set_dst_write_addr_by_rows_(0);
    for (uint32_t j = 0; j + 1 < kv; ++j) {
        TTI_REPLAY(0, 4, 0, 0, 0, 0);
        TTI_SETRWC(p_setrwc::CLR_A, 0, 0, p_setrwc::SET_ABD_F);
    }
    TTI_REPLAY(0, 5, 0, 0, 0, 0);
    TTI_REPLAY(5, 2, 0, 0, 0, 0);
    TTI_REPLAY(7, 2, 0, 0, 0, 0);
    TTI_REPLAY(5, 2, 0, 0, 0, 0);
    TTI_REPLAY(7, 2, 0, 0, 0, 0);
    TTI_SETRWC(p_setrwc::CLR_A, 0, 0, p_setrwc::SET_ABD_F);
    TTI_SETRWC(p_setrwc::CLR_B, 0, 0, p_setrwc::SET_ABD_F);  // the scaler, held for the row
}
#endif
}  // namespace front

// Push `count` entries of a compute-owned ring that hold no result (a nominal window's padding). One DEST tile,
// its content unused, is packed into the first of them: the real pack between the reserve and the push that
// Quasar requires (TEN-4746). The packer must already be aimed at the ring.
template <typename Ring>
inline void push_padding(uint32_t ring_id, Ring& ring, uint32_t count) {
    tile_regs_acquire();
    tile_regs_commit();
    ring.reserve_back(count);
    tile_regs_wait();
    pack_tile(0, ring_id);
    tile_regs_release();
    ring.push_back(count);
}

// The query tile-rows of one block: their tile-row within the head and the key tiles each attends.
struct BlockRows {
    uint32_t nb;  // real rows of the block (<= q_block_tiles)
    uint32_t qt[q_block_tiles];
    uint32_t kv[q_block_tiles];
};

// scale_q_block: cb_q_scaled[i, d] = cb_q_tiles[i, d] * scale (float32 bits), for the block's real rows. Up to
// dest_slots Q tiles a DEST section: each is copied into DEST (copy_tile) and multiplied by the scalar there
// (front::scale_tile), and the section is packed in one burst. The Q ring is taken a tile at a time (a window of
// several could straddle the ring's end after a short block).
template <typename QIn, typename QScaled>
inline void scale_q_block(QIn& q_in, QScaled& q_scaled, const BlockRows& rows, uint32_t scale_bits) {
    reconfig_data_format_srca(cb_q_tiles);
    pack_reconfig_data_format(cb_q_scaled);
    pack_init(cb_q_scaled);
    copy_init(cb_q_tiles);
    binop_with_scalar_tile_init();
    MATH((front::scale_arm(scale_bits)));
    const uint32_t total = rows.nb * D_t;
    for (uint32_t t0 = 0; t0 < total; t0 += dest_slots) {
        const uint32_t n = total - t0 < dest_slots ? total - t0 : dest_slots;
        tile_regs_acquire();
        for (uint32_t s = 0; s < n; ++s) {
            UNPACK((front::wait_stream(cb_q_tiles, ONE_TILE)));
            copy_tile(cb_q_tiles, 0, s);
            q_in.pop_front(ONE_TILE);
            MATH((front::scale_tile(s)));
        }
        tile_regs_commit();
        q_scaled.reserve_back(n);
        tile_regs_wait();
        PACK((front::pack_burst(cb_q_scaled, n)));
        tile_regs_release();
        q_scaled.push_back(n);
    }
    const uint32_t pad = (q_block_tiles - rows.nb) * D_t;  // nominal window: the missing rows of a short block
    if (pad) {
        push_padding(cb_q_scaled, q_scaled, pad);
    }
}

// qk_scores_block: S[i, j] = sum_d Qs[i, d] K[j, d]ᵀ for j < kv[i], in DEST subblocks of qk_subblock_tiles; the
// diagonal tile of a causal row gets the causal mask added (SFPU, float32) in a free DEST slot of its subblock.
template <typename QScaled, typename KRing, typename Scores, typename MaskRing>
inline void qk_scores_block(
    QScaled& q_scaled, KRing& k_ring, Scores& scores, MaskRing& mask, const BlockRows& rows, bool last_of_segment) {
    const uint32_t sq = q_scaled.get_consumer_stride_tiles();
    pack_reconfig_data_format(cb_scores);
    pack_init(cb_scores);
    for (uint32_t i = 0; i < rows.nb; ++i) {
        const uint32_t kv = rows.kv[i];
        // The row's re-arm (namespace front) in place of matmul_init: formats, the transposed K unpack, the
        // matmul's math image and keep-operands MOP.
        reconfig_data_format<SrcOrder::Reverse>(cb_q_scaled, cb_k);
        UNPACK((front::qk_unpack_arm()));
        MATH((front::matmul_arm(cb_q_scaled, cb_k)));
        if (i == 0) {
            // Both sides are armed before the wait for the scaled Q (scale_q_block's packs). The waits gate the
            // unpack stream only.
            UNPACK((front::wait_stream(cb_q_scaled, q_block_tiles * D_t)));
            if (last_of_segment) {
                // The segment is released after this block: wait for all of K now, so its pop follows unpacks
                // (TEN-4746).
                UNPACK((front::wait_keys(kv_segment_tiles)));
            }
        }
        for (uint32_t j0 = 0; j0 < kv;) {
            uint32_t n = kv - j0 < qk_subblock_tiles ? kv - j0 : qk_subblock_tiles;
            if (is_causal && j0 + n == kv && n == dest_slots) {
                --n;  // the diagonal tile needs a free slot for the mask: it goes into the next subblock
            }
            const bool diagonal = is_causal && j0 + n == kv;
            // progressive: a segment's first row starts on the first keys; a key tile is waited for once a segment
            UNPACK((front::wait_keys((j0 + n) * D_t)));
            tile_regs_acquire();
            UNPACK((front::qk_subblock(cb_q_scaled, cb_k, (i * D_t) * sq, sq, j0 * D_t, n, D_t)));
            MATH((reuse::qk_subblock(n, D_t)));
            if (diagonal) {
                reconfig_data_format_srca(cb_causal_mask);
                copy_init(cb_causal_mask);
                copy_tile(cb_causal_mask, 0, n);
                add_binary_tile_init();
                add_binary_tile(n - 1, n, n - 1);
            }
            tile_regs_commit();
            // The row's last subblock also covers the keys a causal row does not attend (its padding), with one
            // fence pack of a computed tile into the first of them.
            const uint32_t pad = j0 + n == kv ? kv_block_tiles - kv : 0;
            scores.reserve_back(n + pad);
            tile_regs_wait();
            for (uint32_t s = 0; s < n; ++s) {
                pack_tile(s, cb_scores);
            }
            if (pad) {
                pack_tile(0, cb_scores);
            }
            tile_regs_release();
            scores.push_back(n + pad);
            j0 += n;
        }
    }
    for (uint32_t i = rows.nb; i < q_block_tiles; ++i) {  // missing rows of a short block
        push_padding(cb_scores, scores, kv_block_tiles);
    }
    q_scaled.pop_front(q_block_tiles * D_t);
    if (last_of_segment) {
        UNPACK((front::k_waited = 0));  // kernel_main releases the segment after this block
    }
}

// row_max_block: m[i] = max over j < kv[i] of S[i, j], per row of the tile, in column 0 of a cb_row_max tile.
template <typename Scores, typename RowMax>
inline void row_max_block(Scores& scores, RowMax& row_max, const BlockRows& rows) {
    const uint32_t ss = scores.get_consumer_stride_tiles();
    pack_reconfig_data_format(cb_row_max);
    pack_init(cb_row_max);
    reconfig_data_format(cb_scores, cb_reduce_scaler);
    // The re-arm (namespace front) in place of reduce_init<MAX, REDUCE_ROW>: no reduce MOP.
    UNPACK((front::transpose_unp0()));
    UNPACK((front::rowmax_bfds()));
    MATH((front::rowmax_arm()));
    PACK((llk_pack_reduce_mask_config<ReduceDim::REDUCE_ROW, PackMode::Default>(cb_row_max)));
    for (uint32_t i = 0; i < rows.nb; ++i) {
        // The row max starts on the score tiles QK pushed long ago and waits for the row's last two subblocks (and
        // its padding) only when it gets to them: QK's pack tail runs under the first tiles' pooling. The block's
        // last real row waits for the whole nominal window, so exp_block's pops of a short block's padding rows
        // follow this row's unpacks (TEN-4746). The waits gate the unpack stream only.
        const uint32_t kv = rows.kv[i];
        const uint32_t early = kv > 2 * qk_subblock_tiles ? kv - 2 * qk_subblock_tiles : 0;
        const uint32_t window = i + 1 == rows.nb ? q_block_tiles * kv_block_tiles : (i + 1) * kv_block_tiles;
        tile_regs_acquire();
        if (early) {
            UNPACK((front::wait_stream(cb_scores, i * kv_block_tiles + early)));
            UNPACK((front::rowmax_part(cb_scores, cb_reduce_scaler, i * kv_block_tiles * ss, ss, 0, early, true)));
        }
        UNPACK((front::wait_stream(cb_scores, window)));
        UNPACK((front::rowmax_part(cb_scores, cb_reduce_scaler, i * kv_block_tiles * ss, ss, early, kv, early == 0)));
        MATH((front::rowmax_row(kv)));
        tile_regs_commit();
        row_max.reserve_back(ONE_TILE);
        tile_regs_wait();
        pack_tile(0, cb_row_max);
        tile_regs_release();
        row_max.push_back(ONE_TILE);
    }
    reduce_uninit(cb_scores);
}

// exp_block: P = exp(S - m) for the attended tiles of each row, packed back into the slot S left (in place), and
// accumulated into the row's cb_row_sum_acc entry, E = sum_j P[j]. Per row, m is unpacked once into SrcB and
// held; per tile, in one DEST section: S[j] into SrcA, the subtract into slot 0 (SrcA released), the exponential, the
// pack of P[j] into the slot S[j] has just left, its push, then the accumulating pack (so PV's wait for P never waits
// for it).
//
// Tensix state. On entry it reads none but the ALU formats kernel_main latched and a DEST section base on
// slot 0 (every stage ends a section with a commit, and back::arm writes it again). It programs, once a block: the
// SFPU (exp_tile_init, recip_tile_init: lanes, LREG11, ADDR_MOD_7, 2.0 in the first programmable constant), the math
// thread's ADDR_MOD_3..6 and MOP bank 0 and its GPRs DEST_REGW_OFFSET / DEST_REGW_OFFSET2 (back::arm), the unpack
// thread's gasket formats, transpose bits and two buffer descriptors (back::arm_exp), the pack thread's format,
// descriptor (re-programmed around each accumulating pack) and MOP. The compiler's SFPU bodies record into replay bank
// 0 from slot 0 (math thread). pv_normalize_block runs on what is left: ADDR_MOD_3..5 and 7, the SFPU state, the
// counters at zero.
template <typename Scores, typename RowMax, typename RowSumAcc>
inline void exp_block(Scores& scores, RowMax& row_max, RowSumAcc& acc, const BlockRows& rows) {
    pack_reconfig_data_format(cb_scores);
    reconfig_data_format(cb_scores, cb_row_max);
    // The SFPU inits of the back half first (recip_tile_init last: no later init of the block overwrites its 2.0),
    // then the FPU state of the subtract and of PV's products. The math thread waits for m here anyway.
    exp_tile_init<exp_approx>();
    recip_tile_init();
    MATH((back::arm(cb_scores, cb_v)));
    UNPACK((back::arm_exp()));
    [[maybe_unused]] constexpr uint32_t bfd_s = ckernel::trisc::BFD_ID_UNP0;  // arm_exp's: the scores
    [[maybe_unused]] constexpr uint32_t bfd_m = ckernel::trisc::BFD_ID_UNP1;  // and m
    for (uint32_t i = 0; i < rows.nb; ++i) {
        const uint32_t kv = rows.kv[i];
        acc.reserve_back(ONE_TILE);
        [[maybe_unused]] uint32_t acc_l1 = 0;
        PACK((acc_l1 = row_sum_acc::write_index(cb_row_sum_acc)));
        pack_init(cb_scores);
        // The row's first score tile into SrcA, then m into SrcB: the tile lands while the row max packs m.
        scores.wait_front(ONE_TILE);
        UNPACK((reuse::unpack_a(bfd_s, reuse::cursor(cb_scores))));
        UNPACK((LLK_TDMA_GUARD_NOTE_TDMA(cb_scores)));
        scores.pop_front(ONE_TILE);
        row_max.wait_front(ONE_TILE);
        UNPACK((ecr::unpack_m_held(bfd_m, reuse::cursor(cb_row_max))));
        UNPACK((LLK_TDMA_GUARD_NOTE_TDMA(cb_row_max)));
        for (uint32_t j = 0; j < kv; ++j) {
            tile_regs_acquire();
            if (j != 0) {
                scores.wait_front(ONE_TILE);
                UNPACK((reuse::unpack_a(bfd_s, reuse::cursor(cb_scores))));
                UNPACK((LLK_TDMA_GUARD_NOTE_TDMA(cb_scores)));
                scores.pop_front(ONE_TILE);
            }
            MATH((back::sub_exp_tile()));
            commit_dest_section();
            scores.reserve_back(ONE_TILE);
            tile_regs_wait();
            pack_tile(0, cb_scores);
            scores.push_back(ONE_TILE);
            PACK((row_sum_acc::pack(acc_l1, j != 0, cb_scores)));
            tile_regs_release();
        }
        MATH((TTI_SETRWC(p_setrwc::CLR_B, 0, 0, p_setrwc::SET_ABD_F)));  // m, held for the row
        row_max.pop_front(ONE_TILE);
        acc.push_back(ONE_TILE);
        if (kv < kv_block_tiles) {  // the row's padding moves along with it: the nominal window
            scores.pop_front(kv_block_tiles - kv);
            push_padding(cb_scores, scores, kv_block_tiles - kv);
        }
    }
    for (uint32_t i = rows.nb; i < q_block_tiles; ++i) {
        scores.pop_front(kv_block_tiles);
        push_padding(cb_scores, scores, kv_block_tiles);
    }
}

// pv_normalize_block: per row and per subblock of nd value columns, in one DEST section:
//   slots 0..nd-1  O[:, d] = P x V[:, d]                                             -> O * (1/l) (back::normalize)
//   slot nd        l = E x ones (1.0 in columns 0-15): the row sums in columns 0-15 (faces 0 and 2 only) -> 1/l a band
// then packed to cb_out_tiles. E = sum_j P[j] comes from exp_block (cb_row_sum_acc), so l is one product a subblock.
//
// Tensix state. It runs right behind exp_block and reads what that left on the math thread: ADDR_MOD_3..5
// and 7, the SFPU state (2.0 for the reciprocal), the DEST base on slot 0 and the counters at zero. It programs, once
// a block: the unpack thread's gasket formats and transpose bits (back::arm_pv), the pack
// thread's format, descriptor and MOP; per subblock its two descriptors twice (P and V, then E and the ones) and the
// products' image into replay bank 0, slots 0..31 (the SFPU bodies record over it). It leaves the math thread's MOP
// bank 0 (the subtract's), ADDR_MOD_3..6, replay bank 0, the unpack and pack formats, descriptors and pack MOP
// overwritten, and every counter at zero.
//
// A push must not cross the end of cb_out_tiles: Quasar's pack addresses a reserved window as cursor + offset with
// no wrap (llk_pack_tile_api.h, get_output_tile_index) and the cursor wraps only at the end itself (llk_io.h,
// dfb_step_slot), so a window past the end writes over the rings after it in L1. When pv_subblock_tiles does not
// divide D_t (3 + 1 at D_t = 4 on a 6-entry ring) a subblock can reach the end: it is pushed in two parts, up to
// the end and then from the ring's start, out of the same DEST section. `out_pos` is this NEO's position
// in its slice of the ring: thread_local, because a compute kernel's .bss is one image shared by the four NEOs and
// only TLS is per NEO (firmware trisck.cc, do_crt1 / do_thread_crt1). It lives in the branch that uses it, so a
// call whose pushes cannot wrap compiles to the kernel without it.
template <typename Scores, typename VRing, typename Out, typename Ones, typename RowSumAcc>
inline void pv_normalize_block(
    Scores& scores, VRing& v_ring, Out& out, Ones& ones, RowSumAcc& acc, const BlockRows& rows) {
    const uint32_t ss = scores.get_consumer_stride_tiles();
    [[maybe_unused]] const uint32_t se = acc.get_consumer_stride_tiles();
    // The block's P tiles but the last: they were pushed before the block's last exponential started, so the unpack
    // thread arms PV and unpacks the first operands under that exponential (P[0] into SrcB's other bank while m is
    // held). The last tile is waited in front of its own unpack, below.
    const uint32_t ahead = (rows.nb - 1) * kv_block_tiles + rows.kv[rows.nb - 1] - 1;
    if (ahead) {
        scores.wait_front(ahead);
    }
    // All of V, waited before it is unpacked: it arrived right behind K, long before a row's exponentials end, and
    // the segment's release pop then follows an unpack (TEN-4746).
    v_ring.wait_front(kv_segment_tiles);
    // The ones tile is the constants kernel's last write: wait for it where PV first needs it, once per NEO.
    if (!ones_waited) {
        ones.wait_front(ONE_TILE);
        ones_waited = true;
    }
    pack_reconfig_data_format(cb_out);
    pack_init(cb_out);
    reconfig_data_format<SrcOrder::Reverse>(cb_scores, cb_v);
    UNPACK((back::arm_pv()));
    [[maybe_unused]] uint32_t phases = 0;
    MATH((phases = back::pv_formats(cb_scores, cb_v)));
    for (uint32_t i = 0; i < rows.nb; ++i) {
        const uint32_t kv = rows.kv[i];
        for (uint32_t d0 = 0; d0 < D_t; d0 += pv_subblock_tiles) {
            const uint32_t nd = D_t - d0 < pv_subblock_tiles ? D_t - d0 : pv_subblock_tiles;
            tile_regs_acquire();
            // The unpack side: the key tiles, with the wait for the block's last P tile in front of its unpack.
            const bool last_p = i + 1 == rows.nb && d0 == 0;
            const uint32_t kv_a = last_p ? kv - 1 : kv;
            [[maybe_unused]] uint32_t p_l1 = 0;
            [[maybe_unused]] uint32_t v_l1 = 0;
            UNPACK((p_l1 = reuse::cursor(cb_scores) + (i * kv_block_tiles) * ss));
            UNPACK((v_l1 = reuse::cursor(cb_v) + d0));
            UNPACK((back::pv_select_key_tiles()));
            UNPACK((back::pv_key_tiles(p_l1, ss, v_l1, 0, kv_a, nd, D_t)));
            if (last_p) {
                scores.wait_front(q_block_tiles * kv_block_tiles);
            }
            UNPACK((back::pv_key_tiles(p_l1, ss, v_l1, kv_a, kv, nd, D_t)));
            if (d0 == 0) {
                acc.wait_front(i + 1);  // E is first needed here, after the row's value products
            }
            UNPACK((back::pv_select_rowsum()));
            UNPACK((reuse::rowsum_operands(cb_row_sum_acc, i * se, cb_ones)));
            MATH((back::pv_products(kv, nd, phases)));
            MATH((back::normalize(nd)));
            commit_dest_section();
            if constexpr (!out_push_may_wrap) {
                out.reserve_back(nd);
                tile_regs_wait();
                for (uint32_t c = 0; c < nd; ++c) {
                    pack_tile(c, cb_out);
                }
                tile_regs_release();
                out.push_back(nd);
            } else {
                static thread_local uint32_t out_pos = 0;
                const uint32_t room = out_depth_tiles - out_pos;  // entries before the end of this NEO's slice
                const uint32_t first = nd < room ? nd : room;
                out.reserve_back(first);
                tile_regs_wait();
                for (uint32_t c = 0; c < first; ++c) {
                    pack_tile(c, cb_out);
                }
                if (first < nd) {  // the rest of the subblock goes to the ring's start
                    out.push_back(first);
                    out.reserve_back(nd - first);
                    for (uint32_t c = first; c < nd; ++c) {
                        pack_tile(c, cb_out);
                    }
                }
                tile_regs_release();
                out.push_back(first < nd ? nd - first : nd);
                out_pos += nd;
                if (out_pos >= out_depth_tiles) {
                    out_pos -= out_depth_tiles;
                }
            }
        }
    }
    scores.pop_front(q_block_tiles * kv_block_tiles);
    acc.pop_front(rows.nb);
}

}  // namespace

void kernel_main() {
    const uint32_t first_chunk = get_arg(args::first_chunk);
    const uint32_t num_chunks = get_arg(args::num_chunks);
    const uint32_t scale_bits = get_arg(args::scale_bits);
    const uint32_t t = get_my_thread_id();

    DataflowBuffer q_in(dfb::cb_q_tiles);
    DataflowBuffer k_ring(dfb::cb_k_resident);
    DataflowBuffer v_ring(dfb::cb_v_resident);
    DataflowBuffer q_scaled(dfb::cb_q_scaled);
    DataflowBuffer scores(dfb::cb_scores);
    DataflowBuffer row_max(dfb::cb_row_max);
    DataflowBuffer out(dfb::cb_out_tiles);
    DataflowBuffer mask(dfb::cb_causal_mask);
    DataflowBuffer ones(dfb::cb_ones);
    DataflowBuffer reduce_scaler(dfb::cb_reduce_scaler);
    DataflowBuffer row_sum_acc(dfb::cb_row_sum_acc);

    // The ALU's source formats are latched here for the whole kernel: on Quasar the math side of
    // reconfig_data_format is a no-op and the default ALU state is programmed once. Started from the
    // accumulator-format rings (Tf32 in the source registers under a 32-bit DEST), the ALU reads the float32
    // scores and probabilities at their full register width in every phase of the matmuls' fidelity schedule,
    // and reads the bfloat16 operands (K, V, Q, the constants) exactly. SrcB's format comes from cb_row_max, which is
    // in the accumulator format in every call: cb_q_scaled is bfloat16 when the prescale is exact in it (host,
    // q_scaled_narrow), and a bfloat16 SrcB latch would cut the float32 probabilities PV reads from SrcB.
    compute_kernel_hw_startup(cb_scores, cb_row_max, cb_row_max);

    // The constants: one entry each, held for the whole kernel. The mask carries traffic only for a causal call
    // (each of its rows unpacks it; a pop with no unpack since its wait is not allowed, TEN-4746).
    // A call without a mask waits for the reduce scaler here: it is the constants hart's first tile, there before
    // the first Q. A causal call's first tile is the mask, and its first rows are short: such a NEO waits for each
    // constant where its first row needs it, the mask before the first scores (its Q is prescaled meanwhile) and the
    // scaler before the first row max.
    [[maybe_unused]] bool first_row_waits = is_causal;
    if constexpr (!is_causal) {
        reduce_scaler.wait_front(ONE_TILE);  // the ones tile: in pv_normalize_block, where PV first needs it
    }

    const uint32_t last_chunk = first_chunk + num_chunks - 1;
    for (uint32_t ci = first_chunk; ci < first_chunk + num_chunks; ++ci) {
        const Chunk ch = chunk_of(ci);
        for (uint32_t r0 = 0; r0 < ch.rows_per_neo; r0 += q_block_tiles) {
            BlockRows rows;
            rows.nb = ch.rows_per_neo - r0 < q_block_tiles ? ch.rows_per_neo - r0 : q_block_tiles;
            for (uint32_t i = 0; i < rows.nb; ++i) {
                rows.qt[i] = row_of(ch, t, r0 + i).qt;
                rows.kv[i] = kv_valid(rows.qt[i]);
            }
            const bool last_of_segment = r0 + q_block_tiles >= ch.rows_per_neo && segment_ends_after(ci, last_chunk);
            // Stage zones for the device profiler: they compile to nothing unless the profiler is on. A zone is a
            // RISC-side stamp and includes the thread's waits.
            {
                DeviceZoneScopedN("SDPA-SCALE-Q");
                scale_q_block(q_in, q_scaled, rows, scale_bits);
            }
            if constexpr (is_causal) {
                if (first_row_waits) {
                    mask.wait_front(ONE_TILE);
                }
            }
            {
                DeviceZoneScopedN("SDPA-QK");
                qk_scores_block(q_scaled, k_ring, scores, mask, rows, last_of_segment);
            }
            if constexpr (is_causal) {
                if (first_row_waits) {
                    reduce_scaler.wait_front(ONE_TILE);
                    first_row_waits = false;
                }
            }
            {
                DeviceZoneScopedN("SDPA-ROW-MAX");
                row_max_block(scores, row_max, rows);
            }
            {
                DeviceZoneScopedN("SDPA-EXP");
                exp_block(scores, row_max, row_sum_acc, rows);
            }
            {
                DeviceZoneScopedN("SDPA-PV");
                pv_normalize_block(scores, v_ring, out, ones, row_sum_acc, rows);
            }
        }
        if (segment_ends_after(ci, last_chunk)) {  // release_kv_segment: both were waited whole and unpacked
            k_ring.pop_front(kv_segment_tiles);
            v_ring.pop_front(kv_segment_tiles);
        }
    }

    if constexpr (is_causal) {
        if (first_row_waits) {  // a NEO that ran no row still waits before it pops
            mask.wait_front(ONE_TILE);
            reduce_scaler.wait_front(ONE_TILE);
        }
        mask.pop_front(ONE_TILE);
    }
    if (!ones_waited) {  // a NEO that ran no PV still waits before it pops
        ones.wait_front(ONE_TILE);
    }
    ones.pop_front(ONE_TILE);
    reduce_scaler.pop_front(ONE_TILE);
}
