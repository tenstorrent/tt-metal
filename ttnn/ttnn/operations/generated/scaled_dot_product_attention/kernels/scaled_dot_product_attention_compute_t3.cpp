// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// scaled_dot_product_attention compute, the TRISC3 form: regime `resident`, one NEO of C, for a call whose NEOs have
// two rows or more of a chunk. The host gives a call with one row a NEO the op's other compute kernel
// (scaled_dot_product_attention_compute.cpp), whose math thread exponentiates in DEST: there is no next row to
// overlap the exponential with (t3_applies in the program artifacts).
//
// The exponential runs on the NEO's fourth thread (TRISC3, ISOLATE_SFPU), L1 -> L1 through the SrcS pipeline
// (UNP_S -> SrcS -> SFPU -> PACK1), so that it overlaps the math thread's FPU work instead of running in series with
// it. Per row, alternating between two score rings (cb_scores_0 / cb_scores_1):
//
//   math thread   stage1(r): scale_q_block, qk_scores_block, row_max_block (the op's, on the row's ring), then
//                 sub_block: S - m (FPU subtract, m held in SrcB) packed in place in float32, handed to TRISC3 in
//                 groups of G = ceil(S_t / 7) tiles, the NEO's first row's first tile alone (S_READY, posted by the
//                 pack thread once PACK0 has written them).
//                 stage2(r): pv_normalize_block, each group of P tiles unpacked behind its P_READY.
//                 Order per chunk: stage1(0); for r: stage1(r + 1), stage2(r). While TRISC3 exponentiates row r the
//                 math thread computes row r + 1's scores, then PV(r) trails TRISC3 group by group.
//   TRISC3        per group of row r: wait S_READY, P = exp(S - m) in place, post P_READY once PACK1 has written it.
//   SFPU          one unit per NEO, owned by TRISC3; the math thread borrows it for its one SFPU group of a row, 1/l
//                 (srcs_sync.hpp; TRISC3 serves a request between two tiles), and once a NEO for its parts tile. The
//                 prescale and the causal mask are FPU work on this path.
//   row sum       l = sum_j P[j] x ones, one row-sum product per key tile in PV: P never sits in DEST for the packer
//                 to accumulate E = sum_j P[j], so this kernel has no cb_row_sum_acc. Not bit-identical to the op's
//                 other kernel: l adds the Tf32 columns of each P[j] in DEST, where E adds the float32 P[j] first (up
//                 to 2.3% of the output elements one bfloat16 ulp apart, PCC unchanged).
//
// WHY RAW LLK. Where a stage below drives the LLK or the Tensix instruction stream directly instead of calling a
// compute API or a kernel-library helper, the call it replaces and the reason are given here. No bypass changes an
// engine instruction: where one is said to be bit-identical, the same instructions run on the same operands in the
// same order as in the call it replaces.
//
// The exponential on TRISC3:
//  - exp_tile (api/compute/eltwise_unary/exp.h) and every kernel-library helper run the SFPU from the math thread, on
//    DEST, in series with the math thread's FPU work; no compute API or helper runs an SFPU op on TRISC3 or drives
//    the SrcS pipeline, and on TRISC3 a DataflowBuffer is an id only (dataflow_buffer.h). The exponential is
//    ckernel::sfpu::ExpSrcs (llk_sfpu_srcs_api.h, ckernel_sfpu_exp.h) over the ring's L1 address (the unpack thread
//    mails it, DataflowBuffer::get_tile_address), synchronized with Tensix semaphores (srcs_sync.hpp).
//    ExpSrcs<F32, APPROX=false> is ExpFp32Accurate, the function exp_tile<false> runs under a 32-bit DEST.
//  - DataflowBuffer::wait_front (llk_wait_tiles) is bypassed for front::wait_stream in every wait of the back half
//    (sub_block, pv_normalize_block): its RISC poll of the SYNC busy bit (wait_sync_idle) does not return while
//    TRISC3's SrcS pipeline runs, so one blocking wait a score tile would hold the subtract to one tile an
//    exponential and serialize the two threads.
//
// The reasons for the code this kernel shares with the op's other kernel follow, as there. Where they name exp_block,
// read sub_block less the exponential; where they name the row's E (cb_row_sum_acc), read the row-sum product per key
// tile above.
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
//    window and cannot join it. The mask is one more product of the QK loop; 1/l and the row broadcast are SFPU work
//    on the PV section (back::normalize, back::normalize_both). Both are in the last paragraph below.
//  - scale_q_block is FPU work on this path (the last paragraph below).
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
//   PV: per key tile j, P[j] (float32) is unpacked once into SrcB and the ones column and the nd value
//       columns stream through SrcA (two buffer descriptors on unpacker 0: cb_ones and cb_v_resident).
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
//    exponential started: the unpack thread arms PV (formats, four buffer descriptors) and unpacks P[0] and V[0, ..]
//    under that exponential (P[0] into SrcB's other bank while m is held), and waits for the last P tile in front of
//    its own unpack. Two ring calls a block, not one a tile.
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
//  - the buffer descriptors of the operands (llk_unpack_program_bfd: unpacker 1's for Q, the mask or the scaler,
//    unpacker 0's for K, the mask or the scores) are programmed by the stage's own re-arm (front::qk_unpack_arm a row,
//    front::mask_bfds at a causal row's diagonal, front::rowmax_bfds a row) and named in the UNPACRs
//    (front::qk_subblock, front::rowmax_part); the inits above would also program an unpack MOP the loops never run.
//  - a row's Q tiles share a DEST section and are packed in one burst (front::pack_burst, in place of a pack_tile
//    call a tile).
//
// The math thread's SFPU groups on this path (bit-identical to the SFPU forms named below on every shape and config
// tested). Every SFPU group of the math thread is borrowed from TRISC3 and stops its exponential, so the groups that
// have an exact FPU form take it, and the normalisation, which has none, borrows once a row.
//  - mul_unary_tile (eltwise_unary/binop_with_scalar.h, an SFPU multiply; the other kernel's front::scale_tile) is
//    bypassed for the prescale on the FPU: no compute API multiplies a tile by a float32 scalar on the FPU exactly
//    (an FPU operand holds 8 to 11 mantissa bits). trim::scale_products splits the scale into three bfloat16 parts
//    (host, scale_parts: p1 + p2 + p3 == scale exactly) held in SrcB as rows of a parts tile, and multiplies each
//    bfloat16 Q tile by them with direct-index ELWMULDIs accumulated in the 32-bit DEST, the smallest part first:
//    each product is exact in one fidelity phase (math_fidelity_schedule: no low mantissa bits), so the sum rounds
//    once as the SFPU's float32 multiply did. The parts tile is made once a NEO by the math thread's SFPU
//    (trim::fill_parts: six SFPLOADIs and twelve SFPSTOREs), borrowed while TRISC3 waits for its first hand-off.
//  - copy_tile + add_binary_tile (tile_move_copy.h, eltwise_binary_sfpu.h) are bypassed for the causal mask: QK makes
//    one more product into the diagonal's DEST slot, M (cb_causal_mask entry 0, into SrcB) x I (entry 1, the
//    identity, into SrcA), with QK's own keep-operands MOP; no compute API adds a tile into DEST on the FPU. Every
//    other term is 0 x M[k, j]: the product is M exactly, and float32 S + 0 / S + (-big) are what the SFPU added. The
//    diagonal's subblock does not give up a slot for the mask's copy either.
//  - recip_tile + sfpu_mul_bcast_col twice a row (one a PV subblock) are bypassed with two subblocks for one borrow
//    (back::normalize_both): the second subblock (no row sum) is made in the other DEST section, its DEST base
//    written by the instruction stream (back::to_section, from the GPRs back::arm loads), interleaved with the first
//    group by group, and one SFPU call takes the first subblock's 8 reciprocals and scales all D_t value tiles with
//    absolute DEST addressing: the same reciprocals and products, bit-identical. No compute API holds two DEST
//    sections uncommitted. The two subblocks are interleaved because, made one after the other, the outputs of every
//    row leave later and the call's last write burst grows. It needs D_t <= pv_subblock_tiles + dest_slots (otherwise
//    one borrow a subblock).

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
#include "srcs_sync.hpp"
#if defined(TRISC_ISOLATE_SFPU)
#include "ckernel_sfpu_exp.h"
#include "llk_sfpu_srcs_api.h"
#endif

using namespace sdpa;
using namespace srcs_sync;

namespace {

constexpr uint32_t cb_q_tiles = dfb::cb_q_tiles;
constexpr uint32_t cb_k = dfb::cb_k_resident;
constexpr uint32_t cb_v = dfb::cb_v_resident;
constexpr uint32_t cb_q_scaled = dfb::cb_q_scaled;
constexpr uint32_t cb_scores_0 = dfb::cb_scores_0;
constexpr uint32_t cb_scores_1 = dfb::cb_scores_1;
constexpr uint32_t cb_row_max = dfb::cb_row_max;
constexpr uint32_t cb_out = dfb::cb_out_tiles;
constexpr uint32_t cb_causal_mask = dfb::cb_causal_mask;
constexpr uint32_t cb_ones = dfb::cb_ones;
constexpr uint32_t cb_reduce_scaler = dfb::cb_reduce_scaler;
constexpr uint32_t cb_scale_parts = dfb::cb_scale_parts;

constexpr uint32_t kv_block_tiles = get_arg(args::kv_block_tiles);  // nominal score tiles of a row
constexpr uint32_t dest_slots = get_arg(args::dest_slots);
constexpr uint32_t qk_subblock_tiles = get_arg(args::qk_subblock_tiles);
constexpr uint32_t pv_subblock_tiles = get_arg(args::pv_subblock_tiles);
constexpr uint32_t out_depth_tiles = get_arg(args::out_depth_tiles);  // cb_out_tiles entries of this NEO
constexpr bool exp_approx = get_arg(args::exp_approx) != 0;
constexpr uint32_t G = get_arg(args::t3_group);  // score tiles of one hand-off group
static_assert(kv_block_tiles == S_t, "regime `resident`: the whole key axis of a row is one block");
static_assert(q_block_tiles == 1, "the TRISC3 kernel takes one query tile-row a block");
static_assert(dest_slots <= compute_kernel_lib::DEST_AUTO_LIMIT, "dest_slots must fit one DEST section");
static_assert(qk_subblock_tiles >= 2 && qk_subblock_tiles <= dest_slots, "a QK subblock (+ the mask slot) fits DEST");
static_assert(pv_subblock_tiles >= 1 && pv_subblock_tiles + 1 <= dest_slots, "PV subblock + the row-sum slot fit DEST");
static_assert(pv_subblock_tiles <= 7, "back::normalize covers nd up to 7");
static_assert(out_depth_tiles >= pv_subblock_tiles, "cb_out_tiles holds a whole PV subblock");
static_assert(G >= 1 && (S_t + G - 1) / G <= 7, "two rows of hand-off groups stay within a semaphore's maximum (15)");
// The end of the hand-off group that starts at tile j0 of a row of kv tiles. The NEO's first row hands its first tile
// alone, so TRISC3 starts one subtract after the row max; every other group is G tiles. A row has at most 7 groups (8
// for the first), so two rows of hand-offs stay within a semaphore's maximum of 15: a post at the maximum would stall
// its thread, and the two hand-offs could then wait on each other.
inline uint32_t group_end(uint32_t j0, uint32_t kv, bool first_row) {
    const uint32_t n = (first_row && j0 == 0) ? 1 : G;
    return kv - j0 < n ? kv : j0 + n;
}
constexpr bool out_push_may_wrap = (D_t % pv_subblock_tiles != 0) || (out_depth_tiles % pv_subblock_tiles != 0);

constexpr uint32_t ONE_TILE = 1;

// The math thread's SFPU groups on this path. Each one it runs is borrowed from TRISC3 (srcs_sync.hpp) and stops
// TRISC3's exponential, so the groups that have an exact FPU form take it:
//   the causal mask   one more product in QK, M x I into the diagonal's DEST slot (qk_scores_block)
//   the prescale      Q x (p3 + p2 + p1) by ELWMULDIs, the scale's three bf16 parts (scale_q_block, trim::)
// and the normalisation, which has none (1/l), borrows once a row: with two PV subblocks the second is made in the
// other DEST section, interleaved with the first group by group, and one borrow scales both (pv_normalize_block).
// TRISC3 counts the borrows by the same form: one a row (and the parts tile once a NEO, before its first hand-off).
constexpr uint32_t pv_subblocks = (D_t + pv_subblock_tiles - 1) / pv_subblock_tiles;
// The second subblock (no row-sum slot) fits one DEST section: D_t <= pv_subblock_tiles + dest_slots.
constexpr bool NORM_ONE = pv_subblocks == 2 && D_t - pv_subblock_tiles <= dest_slots;
constexpr uint32_t borrows_per_row = NORM_ONE ? 1 : pv_subblocks;
constexpr uint32_t borrows_per_call = 1;                      // the parts tile, filled once a NEO
constexpr uint32_t mask_entries = is_causal ? 2 : 1;          // cb_causal_mask: M, then I

// The math thread's SFPU groups, each borrowed from TRISC3, which owns the SFPU (srcs_sync.hpp).
inline void sfpu_borrow() { sfpu_acquire(); }
inline void sfpu_return() { sfpu_release(); }

// Whether this NEO has waited for the ones tile yet (thread_local: a compute kernel's .bss is shared by the four NEOs).
thread_local bool ones_waited = false;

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
// 0 and 2 into SrcA, through the descriptors programmed for them.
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
// The back half: S - m (math thread) and PV with a row-sum product per key tile. Armed as in the op's other kernel.
// ---------------------------------------------------------------------------------------------------------------
#if defined(TRISC_UNPACK)
namespace back {
// sub_block: S through unpacker 0 into SrcA, m through unpacker 1 into SrcB, neither transposed.
inline void arm_exp(uint32_t cb_scores) {
    cfg_rmw(THCON_UNPACKER0_REG0_TRANSPOSE_RMW, 0);
    cfg_rmw(THCON_UNPACKER1_REG0_TRANSPOSE_RMW, 0);
    llk_unpack_program_bfd<reuse::BFD_A>(get_operand_id(cb_scores));
    llk_unpack_program_bfd<reuse::BFD_B>(get_operand_id(cb_row_max));
}
// pv_normalize_block: P through unpacker 1 into SrcB (programmed here), V and the ones through unpacker 0 into SrcA
// (one descriptor for both: pv_key_tiles re-programs it between them).
inline void arm_pv(uint32_t cb_scores) {
    cfg_rmw(THCON_UNPACKER0_REG0_TRANSPOSE_RMW, 0);
    cfg_rmw(THCON_UNPACKER1_REG0_TRANSPOSE_RMW, 0);
    llk_unpack_program_bfd<reuse::BFD_B>(get_operand_id(cb_scores));
}
// Key tiles [j0, j1) of a PV subblock: P[j] into SrcB once, its nd value columns V[j, d0 + c] through SrcA, then the
// ones tile's faces 0 and 2 for the row-sum product. p_l1 / v_l1 / ones_l1 are buffer-descriptor tile indices.
// Unpacker 0's descriptor is re-programmed with V before a key tile's value columns and with the ones before its
// ones tile (`with_ones`); without the ones it is programmed with V once.
inline void pv_key_tiles(
    uint32_t ones_l1,
    uint32_t p_l1,
    uint32_t sp,
    uint32_t v_l1,
    uint32_t j0,
    uint32_t j1,
    uint32_t nd,
    uint32_t d_t,
    bool with_ones = true) {
    for (uint32_t j = j0; j < j1; ++j) {
        reuse::unpack_b(reuse::BFD_B, p_l1 + j * sp);
        if (with_ones || j == j0) {
            llk_unpack_program_bfd<reuse::BFD_A>(get_operand_id(cb_v));
        }
        for (uint32_t c = 0; c < nd; ++c) {
            reuse::unpack_a(reuse::BFD_A, v_l1 + j * d_t + c);
        }
        if (with_ones) {
            llk_unpack_program_bfd<reuse::BFD_A>(get_operand_id(cb_ones));
            reuse::unpack_ones(reuse::BFD_A, ones_l1);
        }
    }
    LLK_TDMA_GUARD_NOTE_TDMA(cb_v);
    LLK_TDMA_GUARD_NOTE_TDMA(cb_ones);
}
}  // namespace back
#endif

#if defined(TRISC_MATH)
namespace back {
// The math state of the back half, armed once a row at sub_block's entry:
//   ADDR_MOD_7  no increment (the SFPU's, read by the products' MVMULDIs; the op had exp_tile_init set it)
//   ADDR_MOD_6  SrcA, SrcB and DEST += 8 rows: the subtract's step
//   ADDR_MOD_5  counters and fidelity cleared: closes the subtract of a tile and a key tile's row-sum product
//   ADDR_MOD_4  no increment, fidelity += the schedule's step: closes a fidelity phase of a product
//   ADDR_MOD_3  DEST += one tile, fidelity cleared: closes a value product (the next goes into the next slot)
//   MOP bank 0  S - m for one tile: 8 ELWSUB with the column broadcast, the last releases SrcA alone and clears the
//               counters
static_assert(ELTWISE_MATH_ROWS == 8, "the direct-index image below is written for the 8-row FPU");
constexpr uint32_t ROWS_PER_TILE = 64;
inline uint32_t phases(uint32_t in0, uint32_t in1) {
    const DataFormat src_b = static_cast<DataFormat>(get_operand_dst_format(get_operand_id(in0)));
    const DataFormat src_a = static_cast<DataFormat>(get_operand_dst_format(get_operand_id(in1)));
    return math_fidelity_schedule<MATH_FIDELITY>(src_a, src_b).phase_count;
}
inline void arm(uint32_t in0, uint32_t in1) {
    const DataFormat src_b = static_cast<DataFormat>(get_operand_dst_format(get_operand_id(in0)));
    const DataFormat src_a = static_cast<DataFormat>(get_operand_dst_format(get_operand_id(in1)));
    const auto fidelity = math_fidelity_schedule<MATH_FIDELITY>(src_a, src_b);
    addr_mod_t{
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 0},
    }
        .set(ADDR_MOD_7);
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
    ckernel::regfile[p_gpr_math::DEST_REGW_OFFSET] = 0;
    ckernel::regfile[p_gpr_math::DEST_REGW_OFFSET2] =
        DST_ACCUM_MODE ? ckernel::trisc::DEST_REGISTER_HALF_SIZE >> 1 : ckernel::trisc::DEST_REGISTER_HALF_SIZE;
    ckernel::trisc::_set_dest_section_base_<ckernel::TRISC_ID>(ckernel::trisc::_get_dest_buffer_base_());
    _reset_counters_<p_setrwc::SET_ABD_F>();
}
// tile_regs_commit's math side with the next section's DEST base written by the instruction stream.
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
// S - m into DEST slot 0: the subtract's MOP (its last ELWSUB releases SrcA and clears the counters).
inline void sub_tile() { ckernel_template::run_bank0_sw_cntl(instrn_buffer); }
// A product, addressed directly: MVMULDI takes SrcB, SrcA and DEST row indices in four-row units
// (relative to the counters, which stay at zero but for the DEST counter, the slot). Out face 0 = B0 A0 + B1 A2, out
// face 2 = B2 A0 + B3 A2, out face 1 = B0 A1 + B1 A3, out face 3 = B2 A1 + B3 A3. The first 7 MVMULDIs are the
// row-sum product (P x ones, 1.0 in columns 0-15: SrcA faces 0 and 2 only) less its closing one.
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
// The row sum of one key tile, in the slot the DEST counter has reached behind the value tiles: 8 MVMULDIs a phase,
// the image's first 7 and the closing one (rows 8-15 of B3 A2). The last releases P (SrcB) and the ones (SrcA) and
// clears the counters: the next key tile starts on slot 0.
inline void rowsum_product(uint32_t phases) {
    for (uint32_t ph = 1; ph < phases; ++ph) {
        TTI_REPLAY(MM_REPLAY, RS_LEN, 0, 0, 0, 0);
        TTI_MVMULDI(p_setrwc::CLR_NONE, 0, 0xE, 0x8, ADDR_MOD_4, 0xA);
    }
    TTI_REPLAY(MM_REPLAY, RS_LEN, 0, 0, 0, 0);
    TTI_MVMULDI(p_setrwc::CLR_AB, 0, 0xE, 0x8, ADDR_MOD_5, 0xA);
}
// PV: per key tile j, nd value products into slots 0..nd-1 sharing SrcB (P[j]), each closed by an MVMULDI that
// releases SrcA alone and steps DEST a slot; then P[j] x ones into slot nd. With one or two fidelity phases the
// replay image holds a whole value product, closing MVMULDI included (16 slots a phase): a product is one REPLAY.
inline void pv_products(uint32_t kv, uint32_t nd, uint32_t phases) {
    if (phases <= 2) {
        const uint32_t len = 16 * phases;
        TT_REPLAY(MM_REPLAY, len, 0, 0, 0, 1 /*load*/);
        if (phases == 2) {
            emit_phase();
            TTI_MVMULDI(p_setrwc::CLR_NONE, 0, 0xE, 0xC, ADDR_MOD_4, 0xE);  // next phase
        }
        emit_phase();
        TTI_MVMULDI(p_setrwc::CLR_A, 0, 0xE, 0xC, ADDR_MOD_3, 0xE);  // next slot
        for (uint32_t j = 0; j < kv; ++j) {
            for (uint32_t c = 0; c < nd; ++c) {
                TT_REPLAY(MM_REPLAY, len, 0, 0, 0, 0);
            }
            rowsum_product(phases);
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
                TTI_MVMULDI(p_setrwc::CLR_A, 0, 0xE, 0xC, ADDR_MOD_3, 0xE);  // next slot
            }
            rowsum_product(phases);
        }
    }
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

// --- two PV subblocks, one borrow ------------------------------------------------------------------------------
// The second PV subblock of a row, in the other DEST section: per key tile nd value products, no row-sum product; the
// last product of a key tile releases P (SrcB) and the value (SrcA) and clears the counters (the next key tile starts
// on slot 0). The replay image is the first subblock's (pv_products recorded it; nothing between them records).
inline void pv_products_norow(uint32_t kv, uint32_t nd, uint32_t phases) {
    if (phases <= 2) {
        const uint32_t len = 16 * phases;
        for (uint32_t j = 0; j < kv; ++j) {
            for (uint32_t c = 0; c + 1 < nd; ++c) {
                TT_REPLAY(MM_REPLAY, len, 0, 0, 0, 0);
            }
            TT_REPLAY(MM_REPLAY, len - 1, 0, 0, 0, 0);
            TTI_MVMULDI(p_setrwc::CLR_AB, 0, 0xE, 0xC, ADDR_MOD_5, 0xE);
        }
    } else {
        for (uint32_t j = 0; j < kv; ++j) {
            for (uint32_t c = 0; c < nd; ++c) {
                for (uint32_t ph = 1; ph < phases; ++ph) {
                    TTI_REPLAY(MM_REPLAY, MM_LEN + 1, 0, 0, 0, 0);
                }
                TTI_REPLAY(MM_REPLAY, MM_LEN, 0, 0, 0, 0);
                if (c + 1 < nd) {
                    TTI_MVMULDI(p_setrwc::CLR_A, 0, 0xE, 0xC, ADDR_MOD_3, 0xE);  // next slot
                } else {
                    TTI_MVMULDI(p_setrwc::CLR_AB, 0, 0xE, 0xC, ADDR_MOD_5, 0xE);
                }
            }
        }
    }
}
// pv_products split in its recording and its products, so that a row's key tiles can be issued in groups.
inline void pv_record(uint32_t phases) {
    if (phases <= 2) {
        TT_REPLAY(MM_REPLAY, 16 * phases, 0, 0, 0, 1 /*load*/);
        if (phases == 2) {
            emit_phase();
            TTI_MVMULDI(p_setrwc::CLR_NONE, 0, 0xE, 0xC, ADDR_MOD_4, 0xE);  // next phase
        }
        emit_phase();
        TTI_MVMULDI(p_setrwc::CLR_A, 0, 0xE, 0xC, ADDR_MOD_3, 0xE);  // next slot
    } else {
        TTI_REPLAY(MM_REPLAY, MM_LEN + 1, 0, 0, 0, 1 /*load*/);
        emit_phase();
        TTI_MVMULDI(p_setrwc::CLR_NONE, 0, 0xE, 0xC, ADDR_MOD_4, 0xE);  // next phase
    }
}
inline void pv_products_rec(uint32_t kv, uint32_t nd, uint32_t phases) {
    for (uint32_t j = 0; j < kv; ++j) {
        for (uint32_t c = 0; c < nd; ++c) {
            if (phases <= 2) {
                TT_REPLAY(MM_REPLAY, 16 * phases, 0, 0, 0, 0);
            } else {
                for (uint32_t ph = 1; ph < phases; ++ph) {
                    TTI_REPLAY(MM_REPLAY, MM_LEN + 1, 0, 0, 0, 0);
                }
                TTI_REPLAY(MM_REPLAY, MM_LEN, 0, 0, 0, 0);
                TTI_MVMULDI(p_setrwc::CLR_A, 0, 0xE, 0xC, ADDR_MOD_3, 0xE);  // next slot
            }
        }
        rowsum_product(phases);
    }
}
// The math thread's DEST base at section `sec_gpr` (DEST_REGW_OFFSET: section 0, DEST_REGW_OFFSET2: section 1) once the
// FPU has finished the products issued before.
inline void to_section(uint32_t sec_gpr) {
    _llk_stall_cfg_on_<p_stall::WAIT_SFPU, p_stall::MATH>();
    TT_WRCFG(sec_gpr, p_cfg::WRCFG_32b, DEST_TARGET_REG_CFG_MATH_SEC1_Offset_ADDR32);
}
// Aim the math thread (products and SFPU) at the other DEST section without committing this one: once the packer has
// released every section committed so far (MATH_PACK = 0, so the other section is free and zeroed), and once the
// FPU has finished the products into this one. The DEST base is written by the instruction stream, from the GPR that
// holds the section's base (back::arm), as commit_section writes it.
inline void to_other_section() {
    while (ckernel::semaphore_read(semaphore::MATH_PACK) != 0) {
    }
    _llk_stall_cfg_on_<p_stall::WAIT_SFPU, p_stall::MATH>();
    if (ckernel::trisc::_get_dest_buffer_base_() == 0) {
        TTI_WRCFG(p_gpr_math::DEST_REGW_OFFSET2, p_cfg::WRCFG_32b, DEST_TARGET_REG_CFG_MATH_SEC1_Offset_ADDR32);
    } else {
        TTI_WRCFG(p_gpr_math::DEST_REGW_OFFSET, p_cfg::WRCFG_32b, DEST_TARGET_REG_CFG_MATH_SEC1_Offset_ADDR32);
    }
}
// O[:, c] *= 1 / l over both sections, the DEST base at row 0 (absolute addressing): the first subblock's NA value
// tiles and l (slot NA) in section `A1` (0 or 1), the second subblock's NB value tiles in the other. dst_reg[] counts
// two rows an index, so a 32-bit DEST section (256 rows) is 128 indices. The same reciprocal of the same l, the same
// products as normalize_tiles: bit-identical to two calls, with 8 reciprocals instead of 16.
template <bool A1, uint32_t NA, uint32_t NB>
inline void normalize_two_tiles() {
    constexpr uint32_t T = 32;
    constexpr uint32_t SEC = (DST_ACCUM_MODE ? ckernel::trisc::DEST_REGISTER_HALF_SIZE >> 1
                                             : ckernel::trisc::DEST_REGISTER_HALF_SIZE) / 2;
    constexpr uint32_t a0 = A1 ? SEC : 0;
    constexpr uint32_t b0 = A1 ? 0 : SEC;
#pragma GCC unroll 2
    for (uint32_t fp = 0; fp < 2; ++fp) {
#pragma GCC unroll 4
        for (uint32_t b = 0; b < 4; ++b) {
            const uint32_t o = 16 * fp + 2 * b;
            const sfpi::vFloat r = ckernel::sfpu::_sfpu_reciprocal_<2>(sfpi::dst_reg[a0 + NA * T + o]);
#pragma GCC unroll 7
            for (uint32_t c = 0; c < NA + NB; ++c) {
                const uint32_t base = c < NA ? a0 + c * T : b0 + (c - NA) * T;
                sfpi::vFloat d0 = sfpi::dst_reg[base + o + 0];
                sfpi::vFloat d1 = sfpi::dst_reg[base + o + 1];
                sfpi::vFloat d2 = sfpi::dst_reg[base + o + 8];
                sfpi::vFloat d3 = sfpi::dst_reg[base + o + 9];
                d0 = d0 * r;
                d1 = d1 * r;
                d2 = d2 * r;
                d3 = d3 * r;
                sfpi::dst_reg[base + o + 0] = d0;
                sfpi::dst_reg[base + o + 1] = d1;
                sfpi::dst_reg[base + o + 8] = d2;
                sfpi::dst_reg[base + o + 9] = d3;
            }
        }
    }
}
template <uint32_t NA, uint32_t NB>
inline void normalize_both() {
    _llk_stall_cfg_on_<p_stall::WAIT_SFPU, p_stall::MATH>();
    TTI_WRCFG(p_gpr_math::DEST_REGW_OFFSET, p_cfg::WRCFG_32b, DEST_TARGET_REG_CFG_MATH_SEC1_Offset_ADDR32);  // row 0
    TTI_STALLWAIT(p_stall::STALL_SFPU, 0, 0, p_stall::MATH);
    if (ckernel::trisc::_get_dest_buffer_base_() == 0) {
        normalize_two_tiles<false, NA, NB>();
    } else {
        normalize_two_tiles<true, NA, NB>();
    }
    _llk_math_eltwise_sfpu_done_();
}
}  // namespace back
#endif

// tile_regs_commit with the math side's back::commit_section (no unpack-to-dest: the unpack side has no part).
inline void commit_dest_section() { MATH((back::commit_section())); }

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
inline void rowmax_bfds(uint32_t cb_scores) {
    llk_unpack_program_bfd<reuse::BFD_B>(get_operand_id(dfb::cb_reduce_scaler));
    llk_unpack_program_bfd<reuse::BFD_A>(get_operand_id(cb_scores));
}
// A causal row's diagonal product: cb_causal_mask through both unpackers (M into SrcB, I into SrcA). The row's QK
// subblocks are done with Q's and K's descriptors by then; the next row's qk_unpack_arm programs them again.
inline void mask_bfds() {
    llk_unpack_program_bfd<reuse::BFD_B>(get_operand_id(dfb::cb_causal_mask));
    llk_unpack_program_bfd<reuse::BFD_A>(get_operand_id(dfb::cb_causal_mask));
}
// Unpacker 0 transposes (K for the products, the scores for REDUCE_ROW), unpacker 1 does not: what the unpack sides
// of matmul_init(transpose) and reduce_init<MAX, REDUCE_ROW> set.
inline void transpose_unp0() {
    cfg_rmw(THCON_UNPACKER0_REG0_TRANSPOSE_RMW, 1);
    cfg_rmw(THCON_UNPACKER1_REG0_TRANSPOSE_RMW, 0);
}
// QK's unpack side: the transpose bit, the descriptors (Q through unpacker 1, K through unpacker 0; a causal row's
// diagonal re-programs both, so they are programmed a row) and the four face unpacks of a transposed K tile in replay
// slots 0-3 (as _llk_unpack_matmul_mop_config_ records them), replayed per tile by qk_subblock.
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
// What matmul_init's math side leaves for full 32 x 32 operands and a 1 x 1 block (the six address modifiers, the
// 15-MVMUL replay image at slots 0-14, the tile-shape GPR, cleared counters), then reuse::mop_keep_operands' MOP.
// The library's own builders, inlined here (flatten) so that the shapes fold at compile time.
__attribute__((flatten)) inline void matmul_arm(uint32_t in0, uint32_t in1) {
    const DataFormat src_b = static_cast<DataFormat>(get_operand_dst_format(get_operand_id(in0)));
    const DataFormat src_a = static_cast<DataFormat>(get_operand_dst_format(get_operand_id(in1)));
    const auto fidelity = math_fidelity_schedule<MATH_FIDELITY>(src_a, src_b);
    const auto geometry = _llk_math_matmul_execution_geometry_(1, 1, DEFAULT_TENSOR_SHAPE, DEFAULT_TENSOR_SHAPE);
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

// ---------------------------------------------------------------------------------------------------------------
// The math thread's SFPU groups on this path, trimmed: the prescale on the FPU and its parts tile.
// ---------------------------------------------------------------------------------------------------------------
#if defined(TRISC_MATH)
namespace trim {
// DEST slot s = Q x (p3 + p2 + p1), the smallest part first so that the two small products add exactly.
// ELWMULDI takes SrcB, SrcA and DEST row indices in four-row units (relative to the counters, all zero): eight rows
// an instruction, eight a tile and part. SrcB rows 8k..8k+7 hold part k + 1 in every column (the parts tile); SrcA is
// the query tile. The first part overwrites, the next two accumulate (instr_mod bit 2). A bf16 x bf16 product has no
// low mantissa bits, so one fidelity phase is the whole product (math_fidelity_schedule): exact. The tile's last
// ELWMULDI releases SrcA, the section's last also SrcB.
inline void scale_products(uint32_t s, bool last) {
    const uint32_t dst = 16 * s;
#pragma GCC unroll 3
    for (int k = 2; k >= 0; --k) {
        const uint32_t mod = p_elwise::SRCB_NO_BCAST | ((k == 2 ? 0u : 1u) << 2);
#pragma GCC unroll 8
        for (uint32_t g = 0; g < 8; ++g) {
            const bool end = k == 0 && g == 7;
            const uint32_t clr =
                end ? (last ? (p_elwise::CLR_SRCA_VLD | p_elwise::CLR_SRCB_VLD) : p_elwise::CLR_SRCA_VLD)
                    : p_elwise::CLR_NONE;
            TT_ELWMULDI(clr, mod, 2 * k, 2 * g, ADDR_MOD_7, dst + 2 * g);
        }
    }
}
inline void scale_arm() {
    addr_mod_t{
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 0},
    }
        .set(ADDR_MOD_7);
    _reset_counters_<p_setrwc::SET_ABD_F>();
}
// The parts tile in DEST slot 0: rows 0-7 p1, rows 8-15 p2, rows 16-23 (face 1, rows 0-7) p3, every column. SFPU
// pass address 2 i is dst_reg[i]: four passes a group of eight rows.
inline void fill_parts(uint32_t p1, uint32_t p2, uint32_t p3) {
    _llk_math_eltwise_sfpu_start_(0);
    const uint32_t parts[3] = {p1, p2, p3};
    for (uint32_t k = 0; k < 3; ++k) {
        TT_SFPLOADI(p_sfpu::LREG1, 2 /*low 16 bits*/, parts[k] & 0xFFFF);
        TT_SFPLOADI(p_sfpu::LREG1, 8 /*high 16 bits*/, parts[k] >> 16);
        for (uint32_t q = 0; q < 4; ++q) {
            // The DEST format named: at the kernel's start ALU_FORMAT_SPEC_REG, which the default mode reads, is unset.
            TT_SFPSTORE(p_sfpu::LREG1, DST_ACCUM_MODE ? p_sfpu::sfpmem::FP32 : p_sfpu::sfpmem::FP16B, ADDR_MOD_7, 0,
                        8 * k + 2 * q);
        }
    }
    _llk_math_eltwise_sfpu_done_();
}
}  // namespace trim
#endif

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

// scale_q_block: cb_q_scaled[i, d] = cb_q_tiles[i, d] * scale on the FPU: per DEST section of Q tiles the
// parts tile is unpacked into SrcB once and held, each Q tile streams through SrcA, and trim::scale_products multiplies
// it by p3, p2 and p1 into its DEST slot. No SFPU, so nothing is borrowed from TRISC3.
template <typename QIn, typename QScaled>
inline void scale_q_block(uint32_t cb_scores, QIn& q_in, QScaled& q_scaled, const BlockRows& rows, uint32_t scale_bits) {
    reconfig_data_format(cb_q_tiles, cb_scale_parts);
    pack_reconfig_data_format(cb_q_scaled);
    pack_init(cb_q_scaled);
    [[maybe_unused]] constexpr uint32_t bfd_q = ckernel::trisc::BFD_ID_UNP0;
    [[maybe_unused]] constexpr uint32_t bfd_p = ckernel::trisc::BFD_ID_UNP1;
#if defined(TRISC_UNPACK)
    cfg_rmw(THCON_UNPACKER0_REG0_TRANSPOSE_RMW, 0);
    cfg_rmw(THCON_UNPACKER1_REG0_TRANSPOSE_RMW, 0);
    llk_unpack_program_bfd<bfd_q>(get_operand_id(cb_q_tiles));
    llk_unpack_program_bfd<bfd_p>(get_operand_id(cb_scale_parts));
#endif
    MATH((trim::scale_arm()));
    const uint32_t total = rows.nb * D_t;
    for (uint32_t t0 = 0; t0 < total; t0 += dest_slots) {
        const uint32_t n = total - t0 < dest_slots ? total - t0 : dest_slots;
        tile_regs_acquire();
        UNPACK((front::wait_stream(cb_scale_parts, ONE_TILE)));
        UNPACK((reuse::unpack_b(bfd_p, reuse::cursor(cb_scale_parts))));
        UNPACK((LLK_TDMA_GUARD_NOTE_TDMA(cb_scale_parts)));
        for (uint32_t s = 0; s < n; ++s) {
            UNPACK((front::wait_stream(cb_q_tiles, ONE_TILE)));
            UNPACK((reuse::unpack_a(bfd_q, reuse::cursor(cb_q_tiles))));
            UNPACK((LLK_TDMA_GUARD_NOTE_TDMA(cb_q_tiles)));
            q_in.pop_front(ONE_TILE);
            MATH((trim::scale_products(s, s + 1 == n)));
        }
        tile_regs_commit();
        q_scaled.reserve_back(n);
        tile_regs_wait();
        PACK((front::pack_burst(cb_q_scaled, n)));
        tile_regs_release();
        q_scaled.push_back(n);
    }
    const uint32_t pad = (q_block_tiles - rows.nb) * D_t;
    if (pad) {
        push_padding(cb_q_scaled, q_scaled, pad);
    }
}

// qk_scores_block: the other kernel's, into score ring cb_scores, with the diagonal's mask as one more product.
template <typename QScaled, typename KRing, typename Scores, typename MaskRing>
inline void qk_scores_block(uint32_t cb_scores, QScaled& q_scaled, KRing& k_ring, Scores& scores, MaskRing& mask,
                            const BlockRows& rows, bool last_of_segment) {
    const uint32_t sq = q_scaled.get_consumer_stride_tiles();
    pack_reconfig_data_format(cb_scores);
    pack_init(cb_scores);
    for (uint32_t i = 0; i < rows.nb; ++i) {
        const uint32_t kv = rows.kv[i];
        reconfig_data_format<SrcOrder::Reverse>(cb_q_scaled, cb_k);
        UNPACK((front::qk_unpack_arm()));
        MATH((front::matmul_arm(cb_q_scaled, cb_k)));
        if (i == 0) {
            UNPACK((front::wait_stream(cb_q_scaled, q_block_tiles * D_t)));
            if (last_of_segment) {
                UNPACK((front::wait_keys(kv_segment_tiles)));
            }
        }
        for (uint32_t j0 = 0; j0 < kv;) {
            uint32_t n = kv - j0 < qk_subblock_tiles ? kv - j0 : qk_subblock_tiles;
            const bool diagonal = is_causal && j0 + n == kv;
            UNPACK((front::wait_keys((j0 + n) * D_t)));
            tile_regs_acquire();
            UNPACK((front::qk_subblock(cb_q_scaled, cb_k, (i * D_t) * sq, sq, j0 * D_t, n, D_t)));
            MATH((reuse::qk_subblock(n, D_t)));
            if (diagonal) {
                // One more product into the diagonal's slot, M (SrcB, unpacker 1: as stored) x I (SrcA, unpacker 0:
                // transposed, which leaves the identity as it is). DEST += M x I = M: 0 or the most negative finite
                // bfloat16 per element, exactly (every other term is 0 x M[k, j]); in float32 S + 0 is S and
                // S + (-big) rounds to -big, as the SFPU's add_binary_tile computed it.
                UNPACK((front::mask_bfds()));
                UNPACK((reuse::unpack_b(reuse::BFD_B, reuse::cursor(cb_causal_mask))));
                UNPACK((reuse::unpack_a(reuse::BFD_A, reuse::cursor(cb_causal_mask) + 1)));
                UNPACK((LLK_TDMA_GUARD_NOTE_TDMA(cb_causal_mask)));
                MATH((reuse::product(n - 1, true)));
            }
            tile_regs_commit();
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
    for (uint32_t i = rows.nb; i < q_block_tiles; ++i) {
        push_padding(cb_scores, scores, kv_block_tiles);
    }
    q_scaled.pop_front(q_block_tiles * D_t);
    if (last_of_segment) {
        UNPACK((front::k_waited = 0));
    }
}

// row_max_block: the other kernel's, on score ring cb_scores.
template <typename Scores, typename RowMax>
inline void row_max_block(uint32_t cb_scores, Scores& scores, RowMax& row_max, const BlockRows& rows) {
    const uint32_t ss = scores.get_consumer_stride_tiles();
    pack_reconfig_data_format(cb_row_max);
    pack_init(cb_row_max);
    reconfig_data_format(cb_scores, cb_reduce_scaler);
    UNPACK((front::transpose_unp0()));
    UNPACK((front::rowmax_bfds(cb_scores)));
    MATH((front::rowmax_arm()));
    PACK((llk_pack_reduce_mask_config<ReduceDim::REDUCE_ROW, PackMode::Default>(cb_row_max)));
    for (uint32_t i = 0; i < rows.nb; ++i) {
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

// A wait for n entries of a ring on the unpack thread that gates the unpack stream only (front::wait_stream). The
// back half takes no blocking DataflowBuffer::wait_front: its RISC poll of the SYNC busy bit (wait_sync_idle) does not
// return while TRISC3's SrcS pipeline runs, so a wait a tile would hold the subtract to one tile an exponential.
inline void back_wait(uint32_t cb, uint32_t n) { UNPACK((front::wait_stream(cb, n))); }

// sub_block: S - m for the attended tiles of each row, packed back in float32 into the slot S left (in place), a
// DEST section a tile (the op's exp_block less the exponential and the row-sum pack: m held in SrcB for the row, the
// section committed in the stream). Every G tiles, and at the row's end, the pack thread hands the group to TRISC3
// (S_READY, posted once PACK0 has written it).
template <typename Scores, typename RowMax>
inline void sub_block(uint32_t cb_scores, Scores& scores, RowMax& row_max, const BlockRows& rows, bool first_row) {
    pack_reconfig_data_format(cb_scores);
    reconfig_data_format(cb_scores, cb_row_max);
    MATH((back::arm(cb_scores, cb_v)));
    UNPACK((back::arm_exp(cb_scores)));
    [[maybe_unused]] constexpr uint32_t bfd_s = ckernel::trisc::BFD_ID_UNP0;  // arm_exp's: the scores
    [[maybe_unused]] constexpr uint32_t bfd_m = ckernel::trisc::BFD_ID_UNP1;  // and m
    for (uint32_t i = 0; i < rows.nb; ++i) {
        const uint32_t kv = rows.kv[i];
        pack_init(cb_scores);
        // The row's score tiles were waited whole by the row max, in this unpack stream: no wait a tile.
        UNPACK((reuse::unpack_a(bfd_s, reuse::cursor(cb_scores))));
        UNPACK((LLK_TDMA_GUARD_NOTE_TDMA(cb_scores)));
        scores.pop_front(ONE_TILE);
        back_wait(cb_row_max, ONE_TILE);
        UNPACK((ecr::unpack_m_held(bfd_m, reuse::cursor(cb_row_max))));
        UNPACK((LLK_TDMA_GUARD_NOTE_TDMA(cb_row_max)));
        uint32_t gend = group_end(0, kv, first_row);
        for (uint32_t j = 0; j < kv; ++j) {
            tile_regs_acquire();
            if (j != 0) {
                UNPACK((reuse::unpack_a(bfd_s, reuse::cursor(cb_scores))));
                UNPACK((LLK_TDMA_GUARD_NOTE_TDMA(cb_scores)));
                scores.pop_front(ONE_TILE);
            }
            MATH((back::sub_tile()));
            commit_dest_section();
            scores.reserve_back(ONE_TILE);
            tile_regs_wait();
            pack_tile(0, cb_scores);
            scores.push_back(ONE_TILE);
            if (j + 1 == gend) {
                pack_post_s_ready();
                gend = group_end(j + 1, kv, first_row);
            }
            tile_regs_release();
        }
        MATH((TTI_SETRWC(p_setrwc::CLR_B, 0, 0, p_setrwc::SET_ABD_F)));  // m, held for the row
        row_max.pop_front(ONE_TILE);
        if (kv < kv_block_tiles) {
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
//   slots 0..nd-1  O[:, d] = P x V[:, d]                    -> O * (1/l) (back::normalize, the SFPU borrowed)
//   slot nd        l = sum_j P[j] x ones (columns 0-15)     -> 1/l a band
// P is TRISC3's: in the first subblock each group of G key tiles is unpacked behind its P_READY (a SEMWAIT in the
// unpack stream) and the semaphore is taken after the group's unpacks, so the products trail the exponentials.
template <typename Scores, typename VRing, typename Out, typename Ones>
inline void pv_normalize_block(uint32_t cb_scores, Scores& scores, VRing& v_ring, Out& out, Ones& ones,
                               const BlockRows& rows, bool first_row) {
    const uint32_t ss = scores.get_consumer_stride_tiles();
    back_wait(cb_scores, q_block_tiles * kv_block_tiles);  // S - m (sub_block's); P_READY gates the unpacks
    back_wait(cb_v, kv_segment_tiles);
    if (!ones_waited) {
        back_wait(cb_ones, ONE_TILE);
        ones_waited = true;
    }
    pack_reconfig_data_format(cb_out);
    pack_init(cb_out);
    reconfig_data_format<SrcOrder::Reverse>(cb_scores, cb_v);
    UNPACK((back::arm_pv(cb_scores)));
    [[maybe_unused]] uint32_t phases = 0;
    MATH((phases = back::phases(cb_scores, cb_v)));
    // The output tiles of a subblock, packed and pushed (the push cut in two where it would pass the ring's end).
    auto pack_out = [&](uint32_t nd) __attribute__((always_inline)) {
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
            const uint32_t room = out_depth_tiles - out_pos;
            const uint32_t first = nd < room ? nd : room;
            out.reserve_back(first);
            tile_regs_wait();
            for (uint32_t c = 0; c < first; ++c) {
                pack_tile(c, cb_out);
            }
            if (first < nd) {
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
    };
    for (uint32_t i = 0; i < rows.nb; ++i) {
        const uint32_t kv = rows.kv[i];
        if constexpr (NORM_ONE) {
            // Two subblocks, one borrow: subblock A (pv_subblock_tiles value tiles and l) in this DEST
            // section, subblock B (the rest of the value tiles, no row sum) in the other, both group by group behind
            // TRISC3; then one borrow normalises both (back::normalize_both) and the two sections are committed in
            // order.
            constexpr uint32_t nd_a = pv_subblock_tiles;
            constexpr uint32_t nd_b = D_t - pv_subblock_tiles;
            tile_regs_acquire();
            [[maybe_unused]] uint32_t p_l1 = 0;
            [[maybe_unused]] uint32_t v_l1 = 0;
            [[maybe_unused]] uint32_t ones_l1 = 0;
            UNPACK((p_l1 = reuse::cursor(cb_scores) + (i * kv_block_tiles) * ss));
            UNPACK((v_l1 = reuse::cursor(cb_v)));
            UNPACK((ones_l1 = reuse::cursor(cb_ones)));
            {
                // Per group: A's key tiles (P, A's values, the ones) then B's (P, B's values); the math thread
                // makes A's products in this section and B's in the other, its DEST base moved twice a group.
                [[maybe_unused]] uint32_t gpr_this = 0;
                [[maybe_unused]] uint32_t gpr_other = 0;
                MATH((gpr_this = ckernel::trisc::_get_dest_buffer_base_() == 0 ? p_gpr_math::DEST_REGW_OFFSET
                                                                                 : p_gpr_math::DEST_REGW_OFFSET2));
                MATH((gpr_other = gpr_this == p_gpr_math::DEST_REGW_OFFSET ? p_gpr_math::DEST_REGW_OFFSET2
                                                                           : p_gpr_math::DEST_REGW_OFFSET));
                MATH((back::pv_record(phases)));
                for (uint32_t j0 = 0, j1 = 0; j0 < kv; j0 = j1) {
                    j1 = group_end(j0, kv, first_row);
                    unpack_wait_p_ready();
                    UNPACK((back::pv_key_tiles(ones_l1, p_l1, ss, v_l1, j0, j1, nd_a, D_t)));
                    UNPACK((back::pv_key_tiles(ones_l1, p_l1, ss, v_l1 + nd_a, j0, j1, nd_b, D_t, false)));
                    unpack_take_p_ready();
                    MATH((back::pv_products_rec(j1 - j0, nd_a, phases)));
                    if (j0 == 0) {
                        MATH((back::to_other_section()));  // also waits until the other section is free
                    } else {
                        MATH((back::to_section(gpr_other)));
                    }
                    MATH((back::pv_products_norow(j1 - j0, nd_b, phases)));
                    MATH((back::to_section(gpr_this)));
                }
                UNPACK((LLK_TDMA_GUARD_NOTE_TDMA(cb_scores)));
            }
            sfpu_borrow();
            recip_tile_init();
            MATH((back::normalize_both<nd_a, nd_b>()));
            sfpu_return();
            commit_dest_section();
            pack_out(nd_a);
            tile_regs_acquire();
            commit_dest_section();
            pack_out(nd_b);
            continue;
        }
        for (uint32_t d0 = 0; d0 < D_t; d0 += pv_subblock_tiles) {
            const uint32_t nd = D_t - d0 < pv_subblock_tiles ? D_t - d0 : pv_subblock_tiles;
            tile_regs_acquire();
            [[maybe_unused]] uint32_t p_l1 = 0;
            [[maybe_unused]] uint32_t v_l1 = 0;
            [[maybe_unused]] uint32_t ones_l1 = 0;
            UNPACK((p_l1 = reuse::cursor(cb_scores) + (i * kv_block_tiles) * ss));
            UNPACK((v_l1 = reuse::cursor(cb_v) + d0));
            UNPACK((ones_l1 = reuse::cursor(cb_ones)));
            for (uint32_t j0 = 0, j1 = 0; j0 < kv; j0 = j1) {
                j1 = group_end(j0, kv, first_row);
                if (d0 == 0) {
                    unpack_wait_p_ready();
                }
                UNPACK((back::pv_key_tiles(ones_l1, p_l1, ss, v_l1, j0, j1, nd, D_t)));
                if (d0 == 0) {
                    unpack_take_p_ready();
                }
            }
            UNPACK((LLK_TDMA_GUARD_NOTE_TDMA(cb_scores)));
            MATH((back::pv_products(kv, nd, phases)));
            sfpu_borrow();
            recip_tile_init();
            MATH((back::normalize(nd)));
            sfpu_return();
            commit_dest_section();
            pack_out(nd);
        }
    }
    scores.pop_front(q_block_tiles * kv_block_tiles);
}

}  // namespace

#if defined(TRISC_ISOLATE_SFPU)
// TRISC3: P = exp(S - m) in place, L1 -> L1, over this NEO's slice of a score ring (entries C apart: the ring is
// STRIDED over the C NEOs). The SrcS layout follows the accumulator ring's format: under a 32-bit DEST with APPROX off
// this is ExpFp32Accurate, the exp_tile<false> of the DEST path.
namespace t3 {
constexpr sfpi::DataLayout srcs_layout = DST_ACCUM_MODE ? sfpi::DataLayout::F32 : sfpi::DataLayout::F16b;
using ExpOp = ckernel::sfpu::srcs_op_t<ckernel::op::Exp<exp_approx>, srcs_layout>;
constexpr DataFormat srcs_l1_format = DST_ACCUM_MODE ? DataFormat::Float32 : DataFormat::Float16_b;
constexpr uint32_t slices = ckernel::trisc::srcs_dims::slice_count(DST_ACCUM_MODE);

// The UNP_S and PACK1 buffer descriptors: one each, on the score ring of the row being exponentiated.
constexpr uint8_t BFD_U = ckernel::trisc::BFD_ID_UNP2_SLICE0;
constexpr uint8_t BFD_P = ckernel::trisc::BFD_ID_PACK1;
// The whole SrcS pipeline (UNP_S / PACK1 descriptors and configuration, auto-loops, the SFPU) on the ring at addr.
inline void arm(uint32_t addr) { ExpOp::init(addr >> 4, srcs_l1_format, addr >> 4, srcs_l1_format); }
// The descriptors alone moved to the ring at addr, on the configuration arm() left.
inline void descriptors(uint32_t addr) {
    llk_sfpu_srcs_set_l1<BFD_U>(ExpOp::Layout::format, addr >> 4, srcs_l1_format);
    llk_sfpu_srcs_set_l1<BFD_P>(ExpOp::Layout::format, addr >> 4, srcs_l1_format);
}
// Score tiles [j0, j1) of the row, serving the math thread's SFPU requests between two tiles.
inline void exp_tiles(Owner& owner, uint32_t j0, uint32_t j1) {
    for (uint32_t j = j0; j < j1; ++j) {
        const uint32_t idx = j * C * slices;
        _llk_unpack_srcs_<1>(BFD_U, idx);
        _llk_pack_srcs_<1>(BFD_P, idx);  // before the SFPU: the SFPU loop clogs the instruction buffer otherwise
        for (uint32_t sl = 0; sl < slices; ++sl) {
            ExpOp::calculate();
            if constexpr (!ExpOp::hw_clears_valids) {
                _llk_math_eltwise_sfpu_srcs_clear_vlds_<true, true>();
            }
        }
        owner.serve();
    }
}
}  // namespace t3
#endif

void kernel_main() {
    const uint32_t first_chunk = get_arg(args::first_chunk);
    const uint32_t num_chunks = get_arg(args::num_chunks);
    const uint32_t scale_bits = get_arg(args::scale_bits);
    const uint32_t t = get_my_thread_id();

    DataflowBuffer q_in(dfb::cb_q_tiles);
    DataflowBuffer k_ring(dfb::cb_k_resident);
    DataflowBuffer v_ring(dfb::cb_v_resident);
    DataflowBuffer q_scaled(dfb::cb_q_scaled);
    DataflowBuffer scores0(dfb::cb_scores_0);
    DataflowBuffer scores1(dfb::cb_scores_1);
    DataflowBuffer row_max(dfb::cb_row_max);
    DataflowBuffer out(dfb::cb_out_tiles);
    DataflowBuffer mask(dfb::cb_causal_mask);
    DataflowBuffer ones(dfb::cb_ones);
    DataflowBuffer reduce_scaler(dfb::cb_reduce_scaler);

    // The ALU's source formats are latched here for the whole kernel (the op's reasoning: the float32 rings).
    compute_kernel_hw_startup(cb_scores_0, cb_row_max, cb_row_max);

    // TRISC3 learns where this NEO's slice of each score ring starts (the unpack thread mails it to the other three
    // threads, so every thread makes the two calls); each semaphore is seeded by the thread that posts it.
    [[maybe_unused]] const uint32_t s_addr[2] = {scores0.get_tile_address(0), scores1.get_tile_address(0)};
    pack_init_s_ready();
    sfpu_math_init();

#if defined(TRISC_ISOLATE_SFPU)
    {
        trisc3_init();
        Owner owner;
        uint32_t requests = 0;
        uint32_t g = 0;  // rows so far: the score ring of a row is g % 2 (the math thread's count)
        // The SrcS pipeline once, on ring 0, before the first hand-off: the math thread touches the SFPU only inside a
        // grant of this thread's (Owner::serve), so nothing of it runs here. Each row then moves the two descriptors
        // to its own ring (they alternate).
        t3::arm(s_addr[0]);
        for (uint32_t ci = first_chunk; ci < first_chunk + num_chunks; ++ci) {
            const Chunk ch = chunk_of(ci);
            for (uint32_t r = 0; r < ch.rows_per_neo; ++r, ++g) {
                const uint32_t kv = kv_valid(row_of(ch, t, r).qt);
                requests += borrows_per_row;
                if (g != 0) {
                    t3::descriptors(s_addr[g & 1]);
                }
                for (uint32_t j0 = 0, j1 = 0; j0 < kv; j0 = j1) {
                    j1 = group_end(j0, kv, g == 0);
                    {
                        DeviceZoneScopedN("SDPA-T3-WAIT");
                        owner.wait_s_ready();
                    }
                    {
                        DeviceZoneScopedN("SDPA-T3-EXP");
                        t3::exp_tiles(owner, j0, j1);
                    }
                    owner.post_p_ready();
                }
            }
        }
        owner.finish(requests + borrows_per_call);
    }
    return;
#endif

    // The parts tile of this NEO (trim::fill_parts), once, before the first row; TRISC3 serves the borrow while it waits
    // for the first hand-off.
    DataflowBuffer parts(dfb::cb_scale_parts);
    {
        const uint32_t p1 = get_arg(args::scale_p1);
        const uint32_t p2 = get_arg(args::scale_p2);
        const uint32_t p3 = get_arg(args::scale_p3);
        pack_reconfig_data_format(cb_scale_parts);
        pack_init(cb_scale_parts);
        tile_regs_acquire();
        sfpu_borrow();
        binop_with_scalar_tile_init();
        MATH((trim::fill_parts(p1, p2, p3)));
        sfpu_return();
        tile_regs_commit();
        parts.reserve_back(ONE_TILE);
        tile_regs_wait();
        pack_tile(0, cb_scale_parts);
        tile_regs_release();
        parts.push_back(ONE_TILE);
    }

    [[maybe_unused]] bool first_row_waits = is_causal;
    if constexpr (!is_causal) {
        reduce_scaler.wait_front(ONE_TILE);
    }

    const uint32_t last_chunk = first_chunk + num_chunks - 1;
    auto block_rows = [&](const Chunk& ch, uint32_t r0) __attribute__((always_inline)) {
        BlockRows rows;
        rows.nb = 1;
        rows.qt[0] = row_of(ch, t, r0).qt;
        rows.kv[0] = kv_valid(rows.qt[0]);
        return rows;
    };
    // stage 1 of a row: its scores, row max and S - m in score ring `ring`, handed to TRISC3 group by group.
    auto stage1 = [&](const BlockRows& rows, uint32_t ring, bool last_of_segment, bool first_row)
                      __attribute__((always_inline)) {
        DeviceZoneScopedN("SDPA-STAGE1");
        const uint32_t cbs = ring ? cb_scores_1 : cb_scores_0;
        auto& scores = ring ? scores1 : scores0;
        {
            DeviceZoneScopedN("SDPA-SCALE-Q");
            scale_q_block(cbs, q_in, q_scaled, rows, scale_bits);
        }
        if constexpr (is_causal) {
            if (first_row_waits) {
                mask.wait_front(mask_entries);
            }
        }
        {
            DeviceZoneScopedN("SDPA-QK");
            qk_scores_block(cbs, q_scaled, k_ring, scores, mask, rows, last_of_segment);
        }
        if constexpr (is_causal) {
            if (first_row_waits) {
                reduce_scaler.wait_front(ONE_TILE);
                first_row_waits = false;
            }
        }
        {
            DeviceZoneScopedN("SDPA-ROW-MAX");
            row_max_block(cbs, scores, row_max, rows);
        }
        {
            DeviceZoneScopedN("SDPA-SUB");
            sub_block(cbs, scores, row_max, rows, first_row);
        }
    };
    auto stage2 = [&](const BlockRows& rows, uint32_t ring, bool first_row) __attribute__((always_inline)) {
        DeviceZoneScopedN("SDPA-PV");
        pv_normalize_block(ring ? cb_scores_1 : cb_scores_0, ring ? scores1 : scores0, v_ring, out, ones, rows,
                           first_row);
    };

    uint32_t g = 0;  // rows so far: the score ring of a row is g % 2 (TRISC3's count)
    for (uint32_t ci = first_chunk; ci < first_chunk + num_chunks; ++ci) {
        const Chunk ch = chunk_of(ci);
        const bool seg_end = segment_ends_after(ci, last_chunk);
        // Software pipeline over the chunk's rows: stage1(r + 1) runs before stage2(r), so the math thread computes
        // the next row's scores while TRISC3 exponentiates this one. It drains at the end of the chunk (the segment's
        // keys may be released after it).
        BlockRows cur = block_rows(ch, 0);
        stage1(cur, g & 1, 1 >= ch.rows_per_neo && seg_end, g == 0);
        for (uint32_t r = 0; r < ch.rows_per_neo; ++r, ++g) {
            BlockRows next = cur;
            if (r + 1 < ch.rows_per_neo) {
                next = block_rows(ch, r + 1);
                stage1(next, (g + 1) & 1, r + 2 >= ch.rows_per_neo && seg_end, false);
            }
            stage2(cur, g & 1, g == 0);
            cur = next;
        }
        if (seg_end) {
            k_ring.pop_front(kv_segment_tiles);
            v_ring.pop_front(kv_segment_tiles);
        }
    }

    if constexpr (is_causal) {
        if (first_row_waits) {
            mask.wait_front(mask_entries);
            reduce_scaler.wait_front(ONE_TILE);
        }
        mask.pop_front(mask_entries);
    }
    parts.pop_front(ONE_TILE);
    if (!ones_waited) {
        ones.wait_front(ONE_TILE);
    }
    ones.pop_front(ONE_TILE);
    reduce_scaler.pop_front(ONE_TILE);
}
