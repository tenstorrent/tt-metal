// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
//  Top-K XL — SFPU bitonic sort / merge / rebuild for K = 512, 1024, 2048
// =============================================================================
//
// This header implements the SFPU primitives that the higher-level top-k LLK
// API (`llk_math_eltwise_unary_sfpu_topk_xl_*`) dispatches to. There are three
// public entry points that the user-facing API exposes:
//
//   _topk_xl_local_sort_  : sort K elements in place.
//   _topk_xl_merge_       : bitonic-merge two adjacent K-element sorted
//                           runs into a single K-element top-K run.
//   _topk_xl_rebuild_     : restore the bitonic property of a K-element
//                           run after a merge so the next merge can run.
//
// Everything else in this file is a helper for those three.
//
// Data layout
// -----------
// Every operated-on word is 32 bits in DST. In the "fused" mode used by the
// distributed top-k op, each word carries two pieces of data:
//
//      [ bf16 value (high 16) | u16 index (low 16) ]
//
// Because the bf16 value sits in the high bits of the 32-bit DST word, the
// fused compare acts as a value compare with the index as a deterministic
// tie-breaker. Since that fused word is an opaque sort key, fused load/store
// paths move it with INT32 modes so FP32 store denormal flushing cannot erase
// low index bits. (`fused=false` keeps values and indices in two distinct DST
// regions.)
//
// Bitonic sort, briefly
// ---------------------
// A bitonic sequence is one that first ascends then descends (or vice
// versa). Sorting two such sequences of length N takes log2(N) "merge"
// passes of compare-exchange at stride N/2, N/4, ... 1. We build a fully
// sorted sequence of length 2*N from two sorted halves by a single bitonic
// merge — that's exactly the loop structure here.
//
// The functions `bitonic_sort_len_{2,4,8,16,32,k}` each perform a single
// pass of "step N" compare-exchanges, where step N means a stride of 2^(N-1).
// They build (or merge) a bitonic sequence of length 2^N. The numeric step
// labels in the source map directly to those stride exponents.
//
// SFPU execution model
// --------------------
// The SFPU has 8 lanes operating in parallel. Each `LREG` holds one element
// per lane (4 rows × 8 lanes), and `SFPSWAP` is a 4-lane parallel
// compare-exchange. `SFPTRANSP` rotates between two views of the data (rows
// ↔ columns of the 4-element lane block), and `MOVD2B / MOVB2A / MOVA2D /
// MOVB2D` shuttle 4-row strips between Dst, SrcA, and SrcB so that we can
// transpose larger faces (the `transpose_dest_face_32b` / `transpose_8_faces`
// path used for strides > 256).
//
// Replay buffer + MOP expander
// ----------------------------
// The math thread can record a window of up to 32 instructions into the
// "replay buffer" and re-issue any contiguous sub-range with `lltt::replay`.
// On top of that, the MOP expander can fire a 5-slot template per
// `TTI_MOP` issue, where each slot can itself be a REPLAY(start, len).
// We use:
//
//   * Plain replay buffers for the load/sort/store bodies of small loops
//     (`canonical_big_block_with_replay`, `_topk_xl_local_sort_` body, etc).
//   * The MOP expander for the merge inner loop, so each "column" of the
//     merge fires as a single TTI_MOP issue (`topk_mop_config`).
//   * A 5-slot MOP template for the stride-2048 rebuild whose body
//     (34 instructions) doesn't fit in one replay window, so we split it
//     across two REPLAY ranges plus two inline SFPTRANSPs in the template
//     itself (`topk_rebuild_build2048_mop_config`).
//
// Address-mod recipe (ADDR_MOD_0..7)
// ----------------------------------
// The kernel programs several ADDR_MODs at init time so that SFPSTORE can
// advance Dst by configurable strides without a separate INCRWC issue:
//
//   ADDR_MOD_7 : zero advance (used by SFPLOAD/SFPSTORE that don't move Dst).
//                On MATH it arrives via `_llk_math_eltwise_unary_sfpu_init_`,
//                and PACK gets it through `_topk_xl_remove_msb_values_init_`.
//   ADDR_MOD_6 : +32 (one face row)
//   ADDR_MOD_5 : +16 (half face row)
//   ADDR_MOD_4 : +8     (unfused) / +16 (add_lsb_indices reuses this slot)
//   ADDR_MOD_3 : +40 = 32 + 8     (folds trailing +8 into the last store)
//   ADDR_MOD_2 : +24 = 16 + 8     (same idea at 16-stride)
//   ADDR_MOD_1 : +48 = 32 + 16    (folds trailing +16 into the last store)
//   ADDR_MOD_0 : +2 (one 32-lane group, which is the two Dest rows a single
//                SFPU load/store covers). Used by the post-reduction phases
//                `remove_msb_values` and `separate_indices`.
//
// "Folding" means the trailing INCRWC(0, X, ...) advance that would normally
// follow a store gets absorbed into the store's own ADDR_MOD increment,
// saving one math-thread issue per inner loop iter.
//
// Post-reduction phases (`add_lsb_indices`, `remove_msb_values`,
// `separate_indices`) reprogram a subset of slots for their own use — but
// they all run AFTER the last merge/rebuild has consumed the bitonic
// ADDR_MODs above, so the reprogramming is invisible to the hot loops.

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_template.h"
#include "cmath_common.h"
#include "lltt.h"
#include "sfpi.h"
#include "sfpu/ckernel_sfpu_load_config.h"
#include "sfpu/experimental/ckernel_sfpu_set_dst_write_addr_offset.h"

// SFPLOADMACRO acceleration of the UNFUSED merge / rebuild bodies (TOPK_XL_UNFUSED_MACRO) and of the fused sort,
// merge and rebuild step groups (TOPK_XL_FUSED_MACRO); see the "SFPLOADMACRO acceleration for the UNFUSED merge /
// rebuild" section below for the unfused design, silicon validation, and the opt-out contract. DISABLE_TOPK_XL_SFPLOADMACRO
// turns both off. When TOPK_XL_FUSED_MACRO is enabled, fused step groups, including
// `canonical_big_block_with_replay` at row_scale_factor >= 2, require `topk_xl_fused_macro::configure()` to be in effect.
// Stock entry points and split init configure it; `_topk_xl_rebuild_columns_` relies on the preceding fused merge.
// Any intervening code that overwrites this macro state must restore it before the step groups run.
// Guard explicit configure() calls with #if TOPK_XL_FUSED_MACRO; the namespace is absent when disabled.
// Defined here (before `topk_mop_config`) because the merge MOP body length keys on it.
#if !defined(DISABLE_TOPK_XL_SFPLOADMACRO) && !defined(DISABLE_SFPLOADMACRO)
#define TOPK_XL_UNFUSED_MACRO 1
#define TOPK_XL_FUSED_MACRO   1
#else
#define TOPK_XL_UNFUSED_MACRO 0
#define TOPK_XL_FUSED_MACRO   0
#endif

namespace ckernel
{
namespace sfpu
{

// The Blaze pipeline owns SrcB validity, destination zero flags, and the shared
// SFPU/replay state across MATH and PACK. Select this protocol consistently on
// all three TRISCs. The default remains the standalone Metal protocol.
#ifdef TOPK_XL_BLAZE_COMPAT
constexpr bool topk_xl_blaze_compat = true;
#else
constexpr bool topk_xl_blaze_compat = false;
#endif

// =============================================================================
//  MOP Expander programs
// =============================================================================
//
// The math-thread MOP Expander packs up to 5 instruction slots (A0..A3 + B)
// behind a single `TTI_MOP` issue, with an optional iteration count. We
// program it once at init so the merge's hot loop collapses to one MOP
// issue per "column".

// Program the MOP Expander to issue a single `REPLAY(0, body_len)` per slot.
// `_topk_xl_merge_` uses this to fire its inner loop body — recorded into
// replay slots [0, body_len) — with one MOP issue per column.
//
// Recording window sizes (must match the body recorded by the merge):
//   fused:   8 (load16) + 4 (sort_k) + 4 (store4_top_only) = 16 instructions
//            (15 as `topk_xl_fused_macro::step_group`, plus one SFPNOP)
//   unfused: 8 (load8)  + 2 (sort_k) + 8 (store8)          = 18 instructions
//
// Without the fused macros the fused body drops the 4 SFPSTOREs for LREG4..7 (the per-pair min
// half), which is dead by construction (see `store4_rows_top_only`); the
// macros store that half too.
//
// Nothing else on the math thread touches the MOP Expander, so this
// programming survives across every merge call.
#if TOPK_XL_UNFUSED_MACRO
namespace topk_xl_unfused_macro
{
inline void configure_sequences();
}
#endif

template <bool fused>
inline void topk_mop_config()
{
#if TOPK_XL_UNFUSED_MACRO
    if constexpr (!fused)
    {
        topk_xl_unfused_macro::configure_sequences();
    }
#endif
    // Unfused: the SFPLOADMACRO body is 16 instructions (the two SFPSWAPs and
    // two of the eight stores ride the macros); the plain body is 18. The fused
    // body is 16 either way. Must match what `_topk_xl_merge_` records.
#if TOPK_XL_UNFUSED_MACRO
    constexpr int body_len = 16;
#else
    constexpr int body_len = fused ? 16 : 18;
#endif
    constexpr std::uint32_t replay_body = lltt::replay_insn(0, body_len);
    ckernel_unpack_template tmpl        = ckernel_unpack_template::lA(replay_body, TT_OP_NOP);
    tmpl.program();
}

// _llk_math_topk_xl_copy_init_ rewrites ADDR_MOD_0 and ADDR_MOD_3 for datacopy,
// so ADDR_MOD_3 must be restored here. ADDR_MOD_2 is not clobbered by copy init;
// it is (re)established because the unfused rebuild needs the unfused stride and
// the preceding phase may have been fused. All other TopK state (ADDR_MOD_1/4/5/6,
// index tracking, and formats) remains live, so a full topk_xl_init is unnecessary.
// Caveat: ADDR_MOD_4 stays live only if _topk_xl_add_lsb_indices_init_ (which
// reprograms it to +16; unfused rebuild needs +8) has not run since the last full
// unfused init — callers in that situation need topk_xl_init<false>, not this.
// topk_mop_config<false> also reprograms the unfused Sequence words and Misc
// (a fused phase rewrites them) and clobbers LREG0.
inline void topk_reinit_unfused_rebuild_after_copy()
{
    addr_mod_t {
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 40},
    }
        .set(ADDR_MOD_3);

    addr_mod_t {
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 24},
    }
        .set(ADDR_MOD_2);

    topk_mop_config<false>();
}

// Program the MOP Expander for the stride-2 length-2048 build phase of
// `_topk_xl_rebuild_<fused=true>`. The loop body is
//
//     load16_rows_x2<2> + bitonic_sort_len_16_alt(dir) + store16_rows_x2<2, 16>
//     = 8 + 18 + 8 = 34 instructions
//
// which is too large to fit in the 32-slot replay buffer as one contiguous
// window. The two `SFPTRANSP` instructions inside the sort are natural
// structural break points, so we record only the 32 "data" instructions
// and emit the two SFPTRANSPs from the MOP template itself (slots A1 / A3).
//
//   Replay buffer layout (recorded once at the start of the loop):
//     slots [0..15] : load16_rows_x2<2>           (8)
//                   + first 8 SFPSWAPs of sort    (8)
//     slots [16..23]: second 8 SFPSWAPs of sort   (8)
//     slots [24..31]: store16_rows_x2<2, 16>      (8)
//
//   MOP template (5 slots, unpackB + unpack_halo path):
//     A0 = REPLAY(0, 16)   ← load + first half of sort
//     A1 = SFPTRANSP       ← first transpose of the sort
//     A2 = REPLAY(16, 8)   ← second half of sort
//     A3 = SFPTRANSP       ← second transpose of the sort
//     B  = REPLAY(24, 8)   ← store
//
// One `TTI_MOP` issue per iter replaces 2 REPLAY + 18 inline sort = 20
// math-thread issues. Clobbers the merge MOP setup, so callers must run
// `topk_mop_config<true>()` again before the next `_topk_xl_merge_`.
inline void topk_rebuild_build2048_mop_config()
{
    constexpr std::uint32_t replay_load_and_first_swaps = lltt::replay_insn(0, 16);
    constexpr std::uint32_t replay_second_swaps         = lltt::replay_insn(16, 8);
    constexpr std::uint32_t replay_store                = lltt::replay_insn(24, 8);
    constexpr std::uint32_t sfptransp_op                = TT_OP_SFPTRANSP(0, 0, 0, 0);

    // Build the 5-slot template directly (unpackB + unpack_halo both enabled),
    // bypassing the `lA` / `lBhA` factories whose default A0..A3 / B values
    // are UNPACR instructions — we need arbitrary instruction words here.
    ckernel_unpack_template tmpl(
        /*unpackB=*/true,
        /*unpack_halo=*/true,
        /*A0=*/replay_load_and_first_swaps,
        /*A1=*/sfptransp_op,
        /*A2=*/replay_second_swaps,
        /*A3=*/sfptransp_op,
        /*skipA=*/TT_OP_NOP,
        /*B=*/replay_store,
        /*skipB=*/TT_OP_NOP);
    tmpl.program();
}

// =============================================================================
//  SFPLOADMACRO acceleration for the UNFUSED merge / rebuild
// =============================================================================
//
// The unfused merge body and the unfused rebuild's stride-64/32/16 bodies all
// have the same single-level shape:
//
//     load8_rows_x2_unfused + bitonic_sort_len_k<false> + store8_rows_x2_unfused
//
// with every store going back to the address it was loaded from. That is the
// structure the fused macro work proved on silicon: the two SFPSWAPs ride
// SFPLOADMACRO Simple slots (delay 0) and the store of each macro's own
// register rides its Store slot (delay 2, address latched at load time —
// SFPLOADMACRO.md:140). Under SFPU index-tracking mode (LaneConfig bit [2],
// which the unfused path enables) a macro-scheduled SFPSWAP still performs the
// argmin/argmax companion swap of LReg[4+VC] <-> LReg[4+VD] — verified
// bit-identical against the software swap by
// tests/python_tests/test_topk_unfused_macro_probe.py (arms 1/2/4 green with
// a sensitivity-proven mutation control, Blackhole silicon, 2026-08-16).
//
// The macro body is 16 issues against the shipping 18 issues + 2 two-cycle
// (plus index-tracking stall) SFPSWAPs (~20-22 cycles):
//
//     i0..i3   4x SFPLOAD  (INT32)  index regs LREG4..7 — MUST precede the
//                                    macros: the companion swap reads/writes
//                                    LREG4..7 the cycle after each macro.
//     i4       SFPLOAD  (INT32)     first VC provider
//     i5       SFPLOADMACRO m0      loads first macroVD; Simple: SFPSWAP,
//                                    MAD: SFPNOP (footnote ‡), Store: delay 2
//     i6       SFPLOAD  (INT32)     second VC provider  — the plain load
//                                    between macros IS the 2-slot separation
//                                    rule (a macro-scheduled SFPSWAP owns the
//                                    Simple sub-unit for 2 cycles and is
//                                    exempt from the automatic stall)
//     i7       SFPLOADMACRO m1
//     i8       SFPNOP               m0's store fires here — keep it store-free
//     i9       SFPSTORE (INT32)     first VC register
//     i10      SFPNOP               m1's store fires here
//     i11      SFPSTORE (INT32)     second VC register
//     i12..i14 3x SFPSTORE (INT32)  LREG4/5/6
//     i15      SFPSTORE (INT32)     LREG7 — carries the Dst-advance fold
//                                    (kept in software so every inc_dst_addr
//                                    variant of the shipping loops survives)
//
// Both scheduled stores retire INSIDE the body (delay 2 from i5/i7 fires at
// i8/i10), so no trailing SFPNOPs and no cross-call pending-store state.
//
// Direction maps to which half is macroVD (the macro always overrides Insn.VD
// with the register its own load writes):
//   ascending  (sort_k ASC:  SWAP(VC=LREG2, VD=LREG0)) -> macroVD = LREG0/1,
//              templates' VC = LREG2/3
//   descending (sort_k DESC: SWAP(VC=LREG0, VD=LREG2)) -> macroVD = LREG2/3,
//              templates' VC = LREG0/1
// The merge always takes the descending form (it calls sort_k with false).
// Merge and rebuild program their own two InstructionTemplates at entry
// (2 backdoor writes — self-contained, no cross-call template contract, and
// no collision with the FUSED macro users' templates). The Sequence words and
// Misc are direction- and caller-invariant and are programmed by
// `topk_mop_config<false>`, since fused phases reprogram the Sequence registers.
//
// Index loads/stores stay in software: only 4 macro slots exist, the 2-bit
// Store delay field cannot reach past the swap-macros' store cycles in a
// 16-issue body, and LREG7's store carries the shipping ADDR_MOD fold.
//
// Opt-out: define DISABLE_TOPK_XL_SFPLOADMACRO (or the global
// DISABLE_SFPLOADMACRO) to rebuild the byte-identical pre-macro bodies.
// TOPK_XL_MACRO_MUTATE is a TEST-ONLY hook: it zeroes the Sequence words so
// every SFPLOADMACRO degenerates into a plain SFPLOAD ("schedule nothing"),
// which silently drops the compare-exchanges AND the macro stores — the
// timing-invisible failure mode the correctness suites must be able to see.
// (The TOPK_XL_UNFUSED_MACRO gate itself is defined at the top of this file,
// before `topk_mop_config`, which keys its unfused body length on it.)

#if TOPK_XL_UNFUSED_MACRO || TOPK_XL_FUSED_MACRO

// Sequence and Misc encodings shared by the unfused and the fused macros.
namespace topk_xl_macro
{

// Simple byte: selector 4+m -> InstructionTemplate[m], delay 0. 0x80 SET ->
// Insn.VB = macroVD, leaving Insn.VC at the template's value (with it clear
// the macro would assign Insn.VC = macroVD and the SFPSWAP degenerates to a
// same-register compare — which silicon resolves as garbage, not a no-op).
// 0x40 CLEAR -> Insn.VD = macroVD.
constexpr std::uint32_t seq_simple(std::uint32_t m, std::uint32_t delay = 0)
{
    return 0x80u | (delay << 3) | (4u + m);
}

// MAD byte: SFPNOP at the same delay — required whenever SFPSWAP is scheduled
// to the Simple sub-unit (SFPLOADMACRO.md:11 footnote ‡). Round: nothing.
constexpr std::uint32_t seq_mad_nop(std::uint32_t delay = 0)
{
    return (delay << 3) | 2u;
}

// Store byte: selector 3 = the built-in SFPSTORE, delay 2 — the SFPSWAP
// writes macroVD on its second cycle (macro+2), the store fires at macro+3.
// 0x40/0x80 clear -> Insn.VD = macroVD.
constexpr std::uint32_t seq_store(std::uint32_t delay = 2)
{
    return (delay << 3) | 3u;
}

// Misc (SFPLOADMACRO.md:53-57): 0xF0 -> every macro's store inherits its
// LOAD's Mod0 (INT32 for both the fused words and the unfused value words, so
// the low 16 bits survive the store; see `load8_rows_x2_unfused`). 0xB00 -> Simple/MAD/Store on
// WaitForElapsedInstructions so the delay chain cannot slide if the frontend
// bubbles.
constexpr std::uint32_t MISC_WORD = 0xB00u | 0xF0u;

// TTI_SFPCONFIG(imm16, dest, mod1) fields (SFPCONFIG.md):
//   dest  — target config register: SequenceReg[i] sits at 4+i (:52-55),
//           the Misc register at 8 (:56).
//   mod1  — 0: load the 32-bit word staged in LReg[0] into `dest` (:100);
//           SFPCFG_IMM16_IS_VALUE (1): write imm16 directly (:108).
constexpr std::uint32_t SFPCFG_DEST_SEQUENCE_BASE = 4; // dest of SequenceReg[0]; [1] at +1
constexpr std::uint32_t SFPCFG_DEST_MISC          = 8;
constexpr std::uint32_t SFPCFG_LOAD_FROM_LREG0    = 0;
constexpr std::uint32_t SFPCFG_IMM16_IS_VALUE     = 1; // SFPCONFIG.md:108

} // namespace topk_xl_macro

#endif

#if TOPK_XL_UNFUSED_MACRO

namespace topk_xl_unfused_macro
{

using namespace topk_xl_macro;

#if defined(TOPK_XL_MACRO_MUTATE)
// Mutation control (test-only): schedule nothing.
constexpr std::uint32_t sequence_word(std::uint32_t)
{
    return 0u;
}
#else
constexpr std::uint32_t sequence_word(std::uint32_t m)
{
    return (seq_store() << 24) | (seq_mad_nop() << 8) | seq_simple(m);
}
#endif

// SFPLOADMACRO field packing (ckernel_ops.h:689, SFPLOADMACRO.md:20-26,45):
//   lreg_ind = (MacroIndex << 2) | (VD & 3), dest_reg_addr = (Imm9 << 1) | (VD >> 2).
// VD is u3 and the address low bit is unused (SFPLOAD.md:83), so VD in 0..7
// never perturbs the address.
#define TOPK_XL_UNFUSED_LOADMACRO(macro_idx, vd, off) \
    TTI_SFPLOADMACRO(((macro_idx) << 2) | ((vd) & 3u), InstrModLoadStore::INT32, ADDR_MOD_7, (off) | ((vd) >> 2))

// Program Sequence[0/1] + Misc. Stages each 32-bit word through LReg[0] (the
// _init_mul_int_ idiom — the Store byte does not fit the imm16 path).
// Runs from `topk_mop_config<false>`: every unfused init and post-copy reinit.
// Clobbers LReg[0], which every body reloads.
inline void configure_sequences()
{
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, sequence_word(0) & 0xFFFF);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (sequence_word(0) >> 16) & 0xFFFF);
    TTI_SFPCONFIG(0, SFPCFG_DEST_SEQUENCE_BASE + 0, SFPCFG_LOAD_FROM_LREG0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, sequence_word(1) & 0xFFFF);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (sequence_word(1) >> 16) & 0xFFFF);
    TTI_SFPCONFIG(0, SFPCFG_DEST_SEQUENCE_BASE + 1, SFPCFG_LOAD_FROM_LREG0);
    TTI_SFPCONFIG(MISC_WORD, SFPCFG_DEST_MISC, SFPCFG_IMM16_IS_VALUE);
    // SFPCONFIG writes to the Sequence/Misc registers take two cycles to
    // land before an SFPLOADMACRO may consume them; issuing a macro sooner
    // reads the stale configuration. Two NOPs is the measured minimum on
    // BH silicon (validated by the mutation-control suite: removing either
    // NOP flips the macro-vs-optout differential from bit-identical to
    // divergent).
    TTI_SFPNOP;
    TTI_SFPNOP;
}

// Install InstructionTemplate[0/1] for one direction via the VD >= 12
// backdoor (open: the unfused LaneConfig is 0x4, DISABLE_BACKDOOR_LOAD clear).
// Mod1 stays ALL_ROWS_MAX — both halves are kept and the shipping operand
// order already puts the macro-reachable half in macroVD.
template <bool ascending>
inline void program_templates()
{
    if constexpr (ascending)
    {
        TTI_SFPSWAP(0, p_sfpu::LREG2, 12, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG3, 13, p_sfpswap::ALL_ROWS_MAX);
    }
    else
    {
        TTI_SFPSWAP(0, p_sfpu::LREG0, 12, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG1, 13, p_sfpswap::ALL_ROWS_MAX);
    }
}

// The body minus the LREG7 tail — 15 issues (see the section comment's
// timeline). Kept separate so the split-record loops can emit a per-iter
// LREG7 ADDR_MOD exactly like the shipping `store_first_7_rows_x2_unfused`
// pattern.
template <int indices_offset, int group_2_offset, bool ascending>
inline void ce_first15()
{
    TTI_SFPLOAD(p_sfpu::LREG4, InstrModLoadStore::INT32, ADDR_MOD_7, indices_offset + 0);
    TTI_SFPLOAD(p_sfpu::LREG5, InstrModLoadStore::INT32, ADDR_MOD_7, indices_offset + 4);
    TTI_SFPLOAD(p_sfpu::LREG6, InstrModLoadStore::INT32, ADDR_MOD_7, indices_offset + group_2_offset + 0);
    TTI_SFPLOAD(p_sfpu::LREG7, InstrModLoadStore::INT32, ADDR_MOD_7, indices_offset + group_2_offset + 4);
    if constexpr (ascending)
    {
        TTI_SFPLOAD(p_sfpu::LREG2, InstrModLoadStore::INT32, ADDR_MOD_7, group_2_offset + 0);
        TOPK_XL_UNFUSED_LOADMACRO(0u, p_sfpu::LREG0, 0);
        TTI_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::INT32, ADDR_MOD_7, group_2_offset + 4);
        TOPK_XL_UNFUSED_LOADMACRO(1u, p_sfpu::LREG1, 4);
        TTI_SFPNOP; // m0's store (LREG0 -> 0) fires here
        TTI_SFPSTORE(p_sfpu::LREG2, InstrModLoadStore::INT32, ADDR_MOD_7, group_2_offset + 0);
        TTI_SFPNOP; // m1's store (LREG1 -> 4) fires here
        TTI_SFPSTORE(p_sfpu::LREG3, InstrModLoadStore::INT32, ADDR_MOD_7, group_2_offset + 4);
    }
    else
    {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
        TOPK_XL_UNFUSED_LOADMACRO(0u, p_sfpu::LREG2, group_2_offset + 0);
        TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::INT32, ADDR_MOD_7, 4);
        TOPK_XL_UNFUSED_LOADMACRO(1u, p_sfpu::LREG3, group_2_offset + 4);
        TTI_SFPNOP; // m0's store (LREG2 -> group_2_offset) fires here
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
        TTI_SFPNOP; // m1's store (LREG3 -> group_2_offset + 4) fires here
        TTI_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::INT32, ADDR_MOD_7, 4);
    }
    TTI_SFPSTORE(p_sfpu::LREG4, InstrModLoadStore::INT32, ADDR_MOD_7, indices_offset + 0);
    TTI_SFPSTORE(p_sfpu::LREG5, InstrModLoadStore::INT32, ADDR_MOD_7, indices_offset + 4);
    TTI_SFPSTORE(p_sfpu::LREG6, InstrModLoadStore::INT32, ADDR_MOD_7, indices_offset + group_2_offset + 0);
}

// The LREG7 tail — same inc_dst_addr -> ADDR_MOD mapping as
// `store8_rows_x2_unfused`'s last store, so every shipping fold survives.
template <int indices_offset, int group_2_offset, int inc_dst_addr>
inline void ce_tail()
{
    constexpr int off = indices_offset + group_2_offset + 4;
    if constexpr (inc_dst_addr == 40)
    {
        TTI_SFPSTORE(p_sfpu::LREG7, InstrModLoadStore::INT32, ADDR_MOD_3, off);
    }
    else if constexpr (inc_dst_addr == 32)
    {
        TTI_SFPSTORE(p_sfpu::LREG7, InstrModLoadStore::INT32, ADDR_MOD_6, off);
    }
    else if constexpr (inc_dst_addr == 24)
    {
        TTI_SFPSTORE(p_sfpu::LREG7, InstrModLoadStore::INT32, ADDR_MOD_2, off);
    }
    else if constexpr (inc_dst_addr == 16)
    {
        TTI_SFPSTORE(p_sfpu::LREG7, InstrModLoadStore::INT32, ADDR_MOD_5, off);
    }
    else if constexpr (inc_dst_addr == 8)
    {
        TTI_SFPSTORE(p_sfpu::LREG7, InstrModLoadStore::INT32, ADDR_MOD_4, off);
    }
    else if constexpr (inc_dst_addr == 0)
    {
        TTI_SFPSTORE(p_sfpu::LREG7, InstrModLoadStore::INT32, ADDR_MOD_7, off);
    }
    else
    {
        static_assert(inc_dst_addr == 0, "Invalid inc_dst_addr");
    }
}

// Full 16-issue body.
template <int indices_offset, int group_2_offset, int inc_dst_addr, bool ascending>
inline void ce_full()
{
    ce_first15<indices_offset, group_2_offset, ascending>();
    ce_tail<indices_offset, group_2_offset, inc_dst_addr>();
}

// Record the full body (recording IS the first executed iteration) into
// replay slots [0, 16) for the runtime direction. Fold iterations replay
// [0, 15) and emit their own tail.
template <int indices_offset, int group_2_offset, int inc_dst_addr>
inline void record_ce_full(const bool dir)
{
    if (dir)
    {
        load_replay_buf<Exec>(0, 16, [] { ce_full<indices_offset, group_2_offset, inc_dst_addr, true>(); });
    }
    else
    {
        load_replay_buf<Exec>(0, 16, [] { ce_full<indices_offset, group_2_offset, inc_dst_addr, false>(); });
    }
}

} // namespace topk_xl_unfused_macro

#endif // TOPK_XL_UNFUSED_MACRO

#if TOPK_XL_FUSED_MACRO

// Macro i loads LREG4+i, swaps it with LREG i i instructions later and stores it back once the swap has written it;
// the thread loads and stores LREG0..3 in the slots the scheduled stores leave free.
//
// That describes `step_group` and the merge/rebuild bodies. `stride2_len8_loads` / `stride2_len16_loads`
// deliberately break it: they reprogram the four templates so a macro can host an arbitrary pair, and
// they use the `VDHi = 0` encoding so a macro can load LREG0..3 as well as LREG4..7.
namespace topk_xl_fused_macro
{

using namespace topk_xl_macro;

#if defined(TOPK_XL_FUSED_MACRO_MUTATE)
// Mutation control (test-only): schedule nothing.
constexpr std::uint32_t sequence_word(std::uint32_t)
{
    return 0u;
}
#else
constexpr std::uint32_t sequence_word(std::uint32_t i)
{
    return (seq_store(i == 0 ? 2 : i + 3) << 24) | (seq_mad_nop(i) << 8) | seq_simple(i, i);
}
#endif

template <std::uint32_t M>
inline void set_sequence()
{
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, sequence_word(M) & 0xFFFF);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, sequence_word(M) >> 16);
    TTI_SFPCONFIG(0, SFPCFG_DEST_SEQUENCE_BASE + M, SFPCFG_LOAD_FROM_LREG0);
}

// Programs templates and macros 0 to 3; each fused entry point runs it first.
inline void configure()
{
    TTI_SFPSWAP(0, p_sfpu::LREG0, 12, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG1, 13, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG2, 14, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG3, 15, p_sfpswap::ALL_ROWS_MAX);
    set_sequence<0>();
    set_sequence<1>();
    set_sequence<2>();
    set_sequence<3>();
    TTI_SFPCONFIG(MISC_WORD, SFPCFG_DEST_MISC, SFPCFG_IMM16_IS_VALUE);
    TTI_SFPNOP;
    TTI_SFPNOP;
}

// load16_rows_x2, bitonic_sort_len_k and store16_rows_x2 in 15 instructions. The macro swaps have a fixed operand
// order, so an ascending group loads the second strip into LREG0..3 instead.
template <int group_2_offset, int inc_dst_addr, bool ascending>
inline void step_group()
{
    constexpr int near = ascending ? group_2_offset : 0;
    constexpr int far  = ascending ? 0 : group_2_offset;
    TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, near + 0);
    TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::INT32, ADDR_MOD_7, near + 4);
    TTI_SFPLOAD(p_sfpu::LREG2, InstrModLoadStore::INT32, ADDR_MOD_7, near + 8);
    TTI_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::INT32, ADDR_MOD_7, near + 12);
    TTI_SFPLOADMACRO((0 << 2) | 0, InstrModLoadStore::INT32, ADDR_MOD_7, (far + 0) | 1);
    TTI_SFPLOADMACRO((1 << 2) | 1, InstrModLoadStore::INT32, ADDR_MOD_7, (far + 4) | 1);
    TTI_SFPLOADMACRO((2 << 2) | 2, InstrModLoadStore::INT32, ADDR_MOD_7, (far + 8) | 1);
    TTI_SFPLOADMACRO((3 << 2) | 3, InstrModLoadStore::INT32, ADDR_MOD_7, (far + 12) | 1);
    TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, near + 0);
    TTI_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::INT32, ADDR_MOD_7, near + 4);
    TTI_SFPNOP;
    TTI_SFPSTORE(p_sfpu::LREG2, InstrModLoadStore::INT32, ADDR_MOD_7, near + 8);
    TTI_SFPNOP;
    if constexpr (inc_dst_addr == 48)
    {
        TTI_SFPSTORE(p_sfpu::LREG3, InstrModLoadStore::INT32, ADDR_MOD_1, near + 12);
    }
    else if constexpr (inc_dst_addr == 32)
    {
        TTI_SFPSTORE(p_sfpu::LREG3, InstrModLoadStore::INT32, ADDR_MOD_6, near + 12);
    }
    else if constexpr (inc_dst_addr == 16)
    {
        TTI_SFPSTORE(p_sfpu::LREG3, InstrModLoadStore::INT32, ADDR_MOD_5, near + 12);
    }
    else
    {
        static_assert(inc_dst_addr == 0, "inc_dst_addr must be 0, 16, 32 or 48");
        TTI_SFPSTORE(p_sfpu::LREG3, InstrModLoadStore::INT32, ADDR_MOD_7, near + 12);
    }
    TTI_SFPNOP;
}

// Software-pipelined `step_group`. This group's four plain SFPLOADs were issued by the previous
// iteration (or by `prologue_loads`), and this body prefetches the next group's, so the steady-state
// body costs 12 issue slots.
//
// The three SFPNOPs in `step_group` are not swap padding: they are the slots the macro's own scheduled
// stores land on. With the macros at slots 0..3 those stores fire at `trigger + delay + 1` = 3, 6, 8
// and 10 (store delays {2,4,5,6} from `sequence_word`). A regular instruction that collides with a
// scheduled one on the same sub-unit is silently discarded (SFPLOADMACRO.md:149), so the plain stores
// have to dodge those slots -- but the prefetch loads do not, because they occupy the load sub-unit
// rather than the store sub-unit (SFPLOADMACRO.md:13):
//
//   slot:        0   1   2   3   4   5   6   7   8   9  10  11
//   explicit:   M0  M1  M2  M3  S0  S1  P0  S2  P1  S3  P2  P3
//   macro store:            F0          F1      F2      F3
//
// `LREG_i` is consumable at 2i+3 = 3, 5, 7, 9, so the stores at 4, 5, 7 and 9 are all legal: a
// macro-scheduled SFPSWAP reads on its 1st cycle and writes on its 2nd and has no automatic stalling
// (SFPSWAP.md:115), so no extra margin is owed.
//
// S3 folds the Dst advance, so the prefetches issued ahead of it carry `inc_dst_addr` in their
// immediates and those after it do not. The pending macro stores are indifferent to that advance: a
// macro-scheduled SFPSTORE reuses the address computed at its SFPLOADMACRO, "regardless of whether
// SFPLOADMACRO (or any other intermediate instruction) advanced any RWCs" (SFPLOADMACRO.md:140).
template <int group_2_offset, int inc_dst_addr, bool ascending>
inline void step_group_pipelined()
{
    static_assert(inc_dst_addr != 0, "a group that does not advance Dst has no next group to prefetch");
    constexpr int near = ascending ? group_2_offset : 0;
    constexpr int far  = ascending ? 0 : group_2_offset;
    TTI_SFPLOADMACRO((0 << 2) | 0, InstrModLoadStore::INT32, ADDR_MOD_7, (far + 0) | 1);
    TTI_SFPLOADMACRO((1 << 2) | 1, InstrModLoadStore::INT32, ADDR_MOD_7, (far + 4) | 1);
    TTI_SFPLOADMACRO((2 << 2) | 2, InstrModLoadStore::INT32, ADDR_MOD_7, (far + 8) | 1);
    TTI_SFPLOADMACRO((3 << 2) | 3, InstrModLoadStore::INT32, ADDR_MOD_7, (far + 12) | 1);
    TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, near + 0);
    TTI_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::INT32, ADDR_MOD_7, near + 4);
    // Prefetches ahead of the advancing store address the next group explicitly.
    TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, near + inc_dst_addr + 0);
    TTI_SFPSTORE(p_sfpu::LREG2, InstrModLoadStore::INT32, ADDR_MOD_7, near + 8);
    TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::INT32, ADDR_MOD_7, near + inc_dst_addr + 4);
    if constexpr (inc_dst_addr == 48)
    {
        TTI_SFPSTORE(p_sfpu::LREG3, InstrModLoadStore::INT32, ADDR_MOD_1, near + 12);
    }
    else if constexpr (inc_dst_addr == 32)
    {
        TTI_SFPSTORE(p_sfpu::LREG3, InstrModLoadStore::INT32, ADDR_MOD_6, near + 12);
    }
    else
    {
        static_assert(inc_dst_addr == 16, "inc_dst_addr must be 16, 32 or 48");
        TTI_SFPSTORE(p_sfpu::LREG3, InstrModLoadStore::INT32, ADDR_MOD_5, near + 12);
    }
    // Past the advance, so these address the next group implicitly.
    TTI_SFPLOAD(p_sfpu::LREG2, InstrModLoadStore::INT32, ADDR_MOD_7, near + 8);
    TTI_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::INT32, ADDR_MOD_7, near + 12);
}

constexpr int pipelined_group_len = 12;

// ── Hosting the stride-2 sort's first swap layer on the loads ────────────────────────────────────
//
// `_topk_xl_split_stride2_` loads eight rows and then runs a multi-layer in-register sort. Only the
// FIRST layer can ride the loads -- every later layer has no load left to attach a macro to -- but
// that layer is four explicit `SFPSWAP`s, and an explicit swap costs two cycles because the Vector
// Unit accepts only `SFPNOP` on the cycle after it (`SFPSWAP.md:112`). Hosting it removes those four
// stalls.
//
// Two encoding facts make this work:
//   * A template is "an arbitrary Vector Unit instruction" (`SFPLOADMACRO.md:59`) written by issuing
//     that instruction with `VD >= 12` (`SFPCONFIG.md:118`), so a template's `VC` is not confined to
//     LREG0..3 the way `configure()` happens to leave it.
//   * `VD = (VDHi << 2) | VDLo` with `Imm10 = (Imm9 << 1) | VDHi`, and the address's low bit "goes
//     unused" (`SFPLOAD.md:83`). So `VDHi` rides a bit that does not affect addressing: dropping the
//     `| 1` gives `VDHi = 0`, which lets a macro load LREG0..3 without changing the address.
//
// Step 3 of `bitonic_sort_len_8` is `(VC,VD)` = (L1,L0) (L2,L3) (L5,L4) (L6,L7) ascending, and
// (L0,L1) (L3,L2) (L4,L5) (L7,L6) descending, so all four pairs are hostable once both facts hold.
template <bool ascending>
inline void stride2_len8_templates()
{
    // Macro m's template supplies VC; the macro's own load supplies VD.
    if constexpr (ascending)
    {
        TTI_SFPSWAP(0, p_sfpu::LREG1, 12, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG2, 13, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG5, 14, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG6, 15, p_sfpswap::ALL_ROWS_MAX);
    }
    else
    {
        TTI_SFPSWAP(0, p_sfpu::LREG0, 12, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG3, 13, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG4, 14, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG7, 15, p_sfpswap::ALL_ROWS_MAX);
    }
}

// Restores what `configure()` leaves in place, so every later `step_group` still finds its own
// templates. The Sequence words are untouched throughout, only the four templates move.
//
// Two invariants this relies on. `InstructionTemplate[]` lives in `LoadMacroConfig[Lane]`, which is
// SFPU state shared by all three Tensix threads rather than per-thread; mutating it for the duration
// of a stage is safe only because MATH issues no `SFPLOADMACRO` in the split schedule (it runs
// `_topk_xl_split_transpose_`). And the templates are sampled when a macro is ISSUED, not when its
// scheduled instruction executes, so restoring them with scheduled stores still in flight is safe.
inline void restore_step_group_templates()
{
    TTI_SFPSWAP(0, p_sfpu::LREG0, 12, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG1, 13, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG2, 14, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG3, 15, p_sfpswap::ALL_ROWS_MAX);
}

constexpr int stride2_len8_loads_len = 13;

// `load16_rows_x2<2>` in macro form: the four VC rows load plainly first, then the four VD rows load
// through macros 0..3, whose scheduled swaps fire at slots 5, 7, 9 and 11 (simple delay m, trigger
// 4+m, fire = trigger + delay + 1) -- each after both of its operands have landed. The trailing NOPs
// carry the last swap's second cycle, so the caller's leading SFPTRANSP reads settled registers.
// The macros' scheduled stores write a mid-sort value back to the row each one loaded; the group's
// own `store16_rows_x2` overwrites all eight afterwards, exactly as `len32_loads` relies on.
template <bool ascending>
inline void stride2_len8_loads()
{
    if constexpr (ascending)
    {
        TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::INT32, ADDR_MOD_7, 4);
        TTI_SFPLOAD(p_sfpu::LREG2, InstrModLoadStore::INT32, ADDR_MOD_7, 8);
        TTI_SFPLOAD(p_sfpu::LREG5, InstrModLoadStore::INT32, ADDR_MOD_7, 6);
        TTI_SFPLOAD(p_sfpu::LREG6, InstrModLoadStore::INT32, ADDR_MOD_7, 10);
        TTI_SFPLOADMACRO((0 << 2) | 0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);      // VD = LREG0
        TTI_SFPLOADMACRO((1 << 2) | 3, InstrModLoadStore::INT32, ADDR_MOD_7, 12);     // VD = LREG3
        TTI_SFPLOADMACRO((2 << 2) | 0, InstrModLoadStore::INT32, ADDR_MOD_7, 2 | 1);  // VD = LREG4
        TTI_SFPLOADMACRO((3 << 2) | 3, InstrModLoadStore::INT32, ADDR_MOD_7, 14 | 1); // VD = LREG7
    }
    else
    {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
        TTI_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::INT32, ADDR_MOD_7, 12);
        TTI_SFPLOAD(p_sfpu::LREG4, InstrModLoadStore::INT32, ADDR_MOD_7, 2);
        TTI_SFPLOAD(p_sfpu::LREG7, InstrModLoadStore::INT32, ADDR_MOD_7, 14);
        TTI_SFPLOADMACRO((0 << 2) | 1, InstrModLoadStore::INT32, ADDR_MOD_7, 4);      // VD = LREG1
        TTI_SFPLOADMACRO((1 << 2) | 2, InstrModLoadStore::INT32, ADDR_MOD_7, 8);      // VD = LREG2
        TTI_SFPLOADMACRO((2 << 2) | 1, InstrModLoadStore::INT32, ADDR_MOD_7, 6 | 1);  // VD = LREG5
        TTI_SFPLOADMACRO((3 << 2) | 2, InstrModLoadStore::INT32, ADDR_MOD_7, 10 | 1); // VD = LREG6
    }
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
}

inline NOINLINE void record_stride2_len8_loads(const bool ascending)
{
    if (ascending)
    {
        load_replay_buf<Exec>(0, stride2_len8_loads_len, [] { stride2_len8_loads<true>(); });
    }
    else
    {
        load_replay_buf<Exec>(0, stride2_len8_loads_len, [] { stride2_len8_loads<false>(); });
    }
}

// The same trick for `sort_len == 16`, whose first layer is step 4 of `bitonic_sort_len_16_alt_swaps`:
// (VC,VD) = (L2,L0) (L3,L1) (L6,L4) (L7,L5) ascending and (L0,L2) (L1,L3) (L4,L6) (L5,L7) descending.
// `sort_len == 4` is absent: `_topk_xl_split_stride2_sort_<4>` issues an SFPTRANSP before
// `bitonic_sort_len_4`, so the first thing after the load is a transpose. Scheduling that transpose
// on a macro costs all four Sequence words (three suppressed, one re-delayed) to save one
// instruction.
template <bool ascending>
inline void stride2_len16_templates()
{
    if constexpr (ascending)
    {
        TTI_SFPSWAP(0, p_sfpu::LREG2, 12, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG3, 13, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG6, 14, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG7, 15, p_sfpswap::ALL_ROWS_MAX);
    }
    else
    {
        TTI_SFPSWAP(0, p_sfpu::LREG0, 12, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG1, 13, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG4, 14, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG5, 15, p_sfpswap::ALL_ROWS_MAX);
    }
}

constexpr int stride2_len16_loads_len = 13;

// Slot layout as `stride2_len8_loads`, with one difference worth stating: this tail opens with step
// 3's SWAPS rather than a transpose, so the margin is larger (step 3 reads registers that settled at
// 6/8/10/12 while it issues from 13). The five NOPs are nonetheless MINIMAL, not merely sufficient:
// with four, the tail's first explicit SFPSWAP would issue on the cycle right after macro 3's
// scheduled swap, which the SFPLOADMACRO footnote forbids (Simple and Round must be idle there). A
// future "the tail only needs L0/L1, drop a NOP" cleanup would break this silently.
template <bool ascending>
inline void stride2_len16_loads()
{
    if constexpr (ascending)
    {
        TTI_SFPLOAD(p_sfpu::LREG2, InstrModLoadStore::INT32, ADDR_MOD_7, 8);
        TTI_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::INT32, ADDR_MOD_7, 12);
        TTI_SFPLOAD(p_sfpu::LREG6, InstrModLoadStore::INT32, ADDR_MOD_7, 10);
        TTI_SFPLOAD(p_sfpu::LREG7, InstrModLoadStore::INT32, ADDR_MOD_7, 14);
        TTI_SFPLOADMACRO((0 << 2) | 0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);     // VD = LREG0
        TTI_SFPLOADMACRO((1 << 2) | 1, InstrModLoadStore::INT32, ADDR_MOD_7, 4);     // VD = LREG1
        TTI_SFPLOADMACRO((2 << 2) | 0, InstrModLoadStore::INT32, ADDR_MOD_7, 2 | 1); // VD = LREG4
        TTI_SFPLOADMACRO((3 << 2) | 1, InstrModLoadStore::INT32, ADDR_MOD_7, 6 | 1); // VD = LREG5
    }
    else
    {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
        TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::INT32, ADDR_MOD_7, 4);
        TTI_SFPLOAD(p_sfpu::LREG4, InstrModLoadStore::INT32, ADDR_MOD_7, 2);
        TTI_SFPLOAD(p_sfpu::LREG5, InstrModLoadStore::INT32, ADDR_MOD_7, 6);
        TTI_SFPLOADMACRO((0 << 2) | 2, InstrModLoadStore::INT32, ADDR_MOD_7, 8);      // VD = LREG2
        TTI_SFPLOADMACRO((1 << 2) | 3, InstrModLoadStore::INT32, ADDR_MOD_7, 12);     // VD = LREG3
        TTI_SFPLOADMACRO((2 << 2) | 2, InstrModLoadStore::INT32, ADDR_MOD_7, 10 | 1); // VD = LREG6
        TTI_SFPLOADMACRO((3 << 2) | 3, InstrModLoadStore::INT32, ADDR_MOD_7, 14 | 1); // VD = LREG7
    }
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
}

inline NOINLINE void record_stride2_len16_loads(const bool ascending)
{
    if (ascending)
    {
        load_replay_buf<Exec>(0, stride2_len16_loads_len, [] { stride2_len16_loads<true>(); });
    }
    else
    {
        load_replay_buf<Exec>(0, stride2_len16_loads_len, [] { stride2_len16_loads<false>(); });
    }
}

// The four plain loads `step_group_pipelined` expects to already have been issued, for the first group.
template <int group_2_offset, bool ascending>
inline void prologue_loads()
{
    constexpr int near = ascending ? group_2_offset : 0;
    TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, near + 0);
    TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::INT32, ADDR_MOD_7, near + 4);
    TTI_SFPLOAD(p_sfpu::LREG2, InstrModLoadStore::INT32, ADDR_MOD_7, near + 8);
    TTI_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::INT32, ADDR_MOD_7, near + 12);
}

template <int group_2_offset>
inline void prologue_loads_rt(const bool ascending)
{
    if (ascending)
    {
        prologue_loads<group_2_offset, true>();
    }
    else
    {
        prologue_loads<group_2_offset, false>();
    }
}

template <int group_2_offset, int inc_dst_addr>
inline void step_group_pipelined_rt(const bool ascending)
{
    if (ascending)
    {
        step_group_pipelined<group_2_offset, inc_dst_addr, true>();
    }
    else
    {
        step_group_pipelined<group_2_offset, inc_dst_addr, false>();
    }
}

template <int group_2_offset, int inc_dst_addr>
inline void record_step_group_pipelined(const bool ascending)
{
    if (ascending)
    {
        load_replay_buf<Exec>(0, pipelined_group_len, [] { step_group_pipelined<group_2_offset, inc_dst_addr, true>(); });
    }
    else
    {
        load_replay_buf<Exec>(0, pipelined_group_len, [] { step_group_pipelined<group_2_offset, inc_dst_addr, false>(); });
    }
}

} // namespace topk_xl_fused_macro

#endif // TOPK_XL_FUSED_MACRO

// =============================================================================
//  Init
// =============================================================================
//
// Programs the ADDR_MODs (see "Address-mod recipe" at the top of the file)
// and the merge MOP Expander. Must be called once per query before any of
// the three public entry points. The same set of ADDR_MODs / MOP
// programming is used by every supported K — the generic K=512/1024
// bodies have been ported onto the same replay / MOP / ADDR_MOD recipe
// the K=2048 fast path uses, so they no longer need a separate, lighter
// init.
//
// In `fused` mode values and indices share a single 32-bit DST word, so
// no separate index-tracking path needs to be programmed. The two
// stride-folding ADDR_MODs (`ADDR_MOD_2`, `ADDR_MOD_3`) that only the
// unfused path consumes — plus `ADDR_MOD_4`'s +8 step also unused fused
// — are skipped in that case, saving ~9 CFG writes per init.
template <std::uint32_t K, bool fused>
inline void _topk_xl_init_()
{
    static_assert(K == 512 || K == 1024 || K == 2048, "K must be 512, 1024, or 2048");

    // ADDR_MOD_6 — +32 (one whole face row).
    addr_mod_t {
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 32},
    }
        .set(ADDR_MOD_6);

    // ADDR_MOD_5 — +16 (half a face row).
    addr_mod_t {
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 16},
    }
        .set(ADDR_MOD_5);

    // ADDR_MOD_2/3/4 are only consumed by the unfused path (the unfused
    // store helper plus the unfused rebuild's stride-32 / stride-16 inline
    // LREG7 tails). Fused merge / rebuild / local_sort never reference
    // them, so we skip the writes when fused — saves about 9 CFG writes.
    if constexpr (!fused)
    {
        // ADDR_MOD_4 — +8 (used by the unfused store helper).
        addr_mod_t {
            .srca = {.incr = 0},
            .srcb = {.incr = 0},
            .dest = {.incr = 8},
        }
            .set(ADDR_MOD_4);

        // ADDR_MOD_3 — +40 = 32 + 8. Folds a trailing INCRWC(+8) into the
        // previous SFPSTORE's address increment, saving one math-thread
        // issue per outer iter of the unfused rebuild's stride-32 loop.
        addr_mod_t {
            .srca = {.incr = 0},
            .srcb = {.incr = 0},
            .dest = {.incr = 40},
        }
            .set(ADDR_MOD_3);

        // ADDR_MOD_2 — +24 = 16 + 8. Same idea as ADDR_MOD_3 but for the
        // unfused rebuild's stride-16 loop.
        addr_mod_t {
            .srca = {.incr = 0},
            .srcb = {.incr = 0},
            .dest = {.incr = 24},
        }
            .set(ADDR_MOD_2);
    }

    // ADDR_MOD_1 — +48 = 32 + 16. Folds the trailing +16 advance into the
    // last SFPSTORE of sub-block B's inner pair. Pays off in every spot
    // where sub-block B or the len=64 phase runs (both K=2048 and the
    // optimised K=1024 generic body).
    addr_mod_t {
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 48},
    }
        .set(ADDR_MOD_1);

    if constexpr (fused == false)
    {
        // Enable SFPU index-tracking mode (bit [2] of SFPU_CONTROL_REG)
        // so the unfused path can keep indices in a parallel DST region.
        // Bit [1] (DISABLE_BACKDOOR_LOAD) stays 0, keeping the VD >= 12
        // InstructionTemplate backdoor open for the macro programming below
        // and for the per-call template installs in merge / rebuild.
        _sfpu_load_config32_(0xF, 0x0, 0x4);
    }

    // Program the MOP Expander so the merge's inner loop can fire with a
    // single MOP issue per column — works the same way for every K, only
    // the per-column `n_iters` differs. The unfused form also programs the
    // Sequence words and Misc of the unfused macro bodies.
    topk_mop_config<fused>();
}

// =============================================================================
//  Load / store helpers
// =============================================================================
//
// All load/store helpers fill or drain 8 LREGs (LREG0..LREG7) per call.
// The "x2" variants split the 8 LREGs into two groups of 4 separated by
// `group_2_offset` so a single call covers two interleaved 4-row strips
// (the natural unit at every level of the bitonic sort).
//
// The fused / unfused split:
//   * `load16_rows_x2 / store16_rows_x2` — fused path. All 8 LREGs hold the
//     packed [value | index] INT32 payload.
//   * `load8_rows_x2_unfused / store8_rows_x2_unfused` — unfused path. The
//     first 4 LREGs hold the value words; the last 4 hold the matching INT32
//     indices read from a parallel DST region at `indices_offset`.
//
// `inc_dst_addr` selects which ADDR_MOD the final SFPSTORE uses, so the
// caller can fold a trailing INCRWC into the last store. See "Address-mod
// recipe" at the top of the file.

// set_dst_write_addr_offset (defined in ckernel_sfpu_set_dst_write_addr_offset.h,
// shared with deepseek_top32_rm) rebases the Dst write pointer for subsequent
// SFPSTOREs; here it switches between the even and odd columns of the two-tile
// DST region (offsets +0 and +2 from the tile base).

// Load 16 rows × 2 strips into LREG0..LREG7 (fused path).
//   group 1: LREG0..3 at base+{0,4,8,12}
//   group 2: LREG4..7 at base+group_2_offset+{0,4,8,12}
template <int group_2_offset = 16>
inline void load16_rows_x2()
{
    TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
    TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::INT32, ADDR_MOD_7, 4);
    TTI_SFPLOAD(p_sfpu::LREG2, InstrModLoadStore::INT32, ADDR_MOD_7, 8);
    TTI_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::INT32, ADDR_MOD_7, 12);
    TTI_SFPLOAD(p_sfpu::LREG4, InstrModLoadStore::INT32, ADDR_MOD_7, group_2_offset + 0);
    TTI_SFPLOAD(p_sfpu::LREG5, InstrModLoadStore::INT32, ADDR_MOD_7, group_2_offset + 4);
    TTI_SFPLOAD(p_sfpu::LREG6, InstrModLoadStore::INT32, ADDR_MOD_7, group_2_offset + 8);
    TTI_SFPLOAD(p_sfpu::LREG7, InstrModLoadStore::INT32, ADDR_MOD_7, group_2_offset + 12);
}

// Store LREG0..LREG7 back to Dst (fused path), mirror of `load16_rows_x2`.
//
// `inc_dst_addr` picks the ADDR_MOD used by the LREG7 store, which is what
// folds a trailing Dst advance into the store itself:
//   0  → no advance
//   16 → +16 (one half face row)
//   32 → +32 (one face row)
//   48 → +48 = 32 + 16 (folds the trailing +16 INCRWC into the store)
template <int group_2_offset = 16, int inc_dst_addr = 0>
inline void store16_rows_x2()
{
    TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
    TTI_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::INT32, ADDR_MOD_7, 4);
    TTI_SFPSTORE(p_sfpu::LREG2, InstrModLoadStore::INT32, ADDR_MOD_7, 8);
    TTI_SFPSTORE(p_sfpu::LREG3, InstrModLoadStore::INT32, ADDR_MOD_7, 12);
    TTI_SFPSTORE(p_sfpu::LREG4, InstrModLoadStore::INT32, ADDR_MOD_7, group_2_offset + 0);
    TTI_SFPSTORE(p_sfpu::LREG5, InstrModLoadStore::INT32, ADDR_MOD_7, group_2_offset + 4);
    TTI_SFPSTORE(p_sfpu::LREG6, InstrModLoadStore::INT32, ADDR_MOD_7, group_2_offset + 8);
    if constexpr (inc_dst_addr == 48)
    {
        TTI_SFPSTORE(p_sfpu::LREG7, InstrModLoadStore::INT32, ADDR_MOD_1, group_2_offset + 12);
    }
    else if constexpr (inc_dst_addr == 32)
    {
        TTI_SFPSTORE(p_sfpu::LREG7, InstrModLoadStore::INT32, ADDR_MOD_6, group_2_offset + 12);
    }
    else if constexpr (inc_dst_addr == 16)
    {
        TTI_SFPSTORE(p_sfpu::LREG7, InstrModLoadStore::INT32, ADDR_MOD_5, group_2_offset + 12);
    }
    else if constexpr (inc_dst_addr == 0)
    {
        TTI_SFPSTORE(p_sfpu::LREG7, InstrModLoadStore::INT32, ADDR_MOD_7, group_2_offset + 12);
    }
    else
    {
        static_assert(false, "Invalid inc_dst_addr, must be 0, 16, 32, or 48");
    }
}

// Store only the "top half" of an 8-LREG block — LREG0..LREG3 at offsets
// {0, 4, 8, 12}. Used by `_topk_xl_merge_` (fused) where the bitonic
// compare-exchange has placed the per-pair max into LREG0..LREG3 and the
// per-pair min into LREG4..LREG7. The min half is dead by construction
// — `_topk_xl_rebuild_<fused=true>` only transposes / reads the value
// faces at offsets 0..112 (i.e., DST tiles 0..1), and the next merge
// stage overwrites tiles 2..3 via `topk_xl_copy_tile(recv, 2, ...)` —
// so the 4 SFPSTOREs that would have written the min half to offsets
// 128..140 can be skipped. Saves 4 SFPU instructions per merge body
// iter (20 → 16 instructions), or ~320 SFPU instructions across the
// 5-stage merge tree at N = 65536.
//
// `inc_dst_addr` selects the ADDR_MOD on the LREG3 store so the caller
// can fold the trailing +16 INCRWC into the last SFPSTORE — same idea
// as `store16_rows_x2`'s last-store ADDR_MOD select, just shifted from
// LREG7 to LREG3 because LREG7's store has been dropped.
template <int inc_dst_addr = 0>
inline void store4_rows_top_only()
{
    TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
    TTI_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::INT32, ADDR_MOD_7, 4);
    TTI_SFPSTORE(p_sfpu::LREG2, InstrModLoadStore::INT32, ADDR_MOD_7, 8);
    if constexpr (inc_dst_addr == 16)
    {
        TTI_SFPSTORE(p_sfpu::LREG3, InstrModLoadStore::INT32, ADDR_MOD_5, 12);
    }
    else if constexpr (inc_dst_addr == 0)
    {
        TTI_SFPSTORE(p_sfpu::LREG3, InstrModLoadStore::INT32, ADDR_MOD_7, 12);
    }
    else
    {
        static_assert(false, "store4_rows_top_only: inc_dst_addr must be 0 or 16");
    }
}

// The first 7 stores of `store16_rows_x2`. The 8th store differs only in
// which ADDR_MOD it carries, so the caller emits it inline as a one-issue
// tail after replaying the recorded 7 stores. Used by the rebuild's
// split-record stride-32 / stride-16 loops where each outer iter needs a
// different last-store ADDR_MOD.
template <int group_2_offset = 16>
inline void store_first_7_rows_x2()
{
    TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
    TTI_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::INT32, ADDR_MOD_7, 4);
    TTI_SFPSTORE(p_sfpu::LREG2, InstrModLoadStore::INT32, ADDR_MOD_7, 8);
    TTI_SFPSTORE(p_sfpu::LREG3, InstrModLoadStore::INT32, ADDR_MOD_7, 12);
    TTI_SFPSTORE(p_sfpu::LREG4, InstrModLoadStore::INT32, ADDR_MOD_7, group_2_offset + 0);
    TTI_SFPSTORE(p_sfpu::LREG5, InstrModLoadStore::INT32, ADDR_MOD_7, group_2_offset + 4);
    TTI_SFPSTORE(p_sfpu::LREG6, InstrModLoadStore::INT32, ADDR_MOD_7, group_2_offset + 8);
}

// Unfused-path load: LREG0..3 carry 4 rows of value words, LREG4..7 carry
// the corresponding 4 rows of INT32 indices stored at `indices_offset` in
// the parallel DST region. A value word is an FP32 value whose low 16 bits
// may carry a tie key (topk_large_indices stamps one before each unfused
// merge), so it moves with INT32 modes like a fused word: an FP32-mode store
// flushes a denormal-shaped word (a +-0 or bf16-denormal value with a key)
// and would erase the key. SFPSWAP compares the 32 bits the same either way.
template <int indices_offset = 256, int group_2_offset = 16>
inline void load8_rows_x2_unfused()
{
    TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
    TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::INT32, ADDR_MOD_7, 4);
    TTI_SFPLOAD(p_sfpu::LREG2, InstrModLoadStore::INT32, ADDR_MOD_7, group_2_offset + 0);
    TTI_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::INT32, ADDR_MOD_7, group_2_offset + 4);
    TTI_SFPLOAD(p_sfpu::LREG4, InstrModLoadStore::INT32, ADDR_MOD_7, indices_offset + 0);
    TTI_SFPLOAD(p_sfpu::LREG5, InstrModLoadStore::INT32, ADDR_MOD_7, indices_offset + 4);
    TTI_SFPLOAD(p_sfpu::LREG6, InstrModLoadStore::INT32, ADDR_MOD_7, indices_offset + group_2_offset + 0);
    TTI_SFPLOAD(p_sfpu::LREG7, InstrModLoadStore::INT32, ADDR_MOD_7, indices_offset + group_2_offset + 4);
}

// Split-tail counterpart of `store_first_7_rows_x2` for the unfused path.
// Same rationale: callers that want a different last-store ADDR_MOD per
// outer iter record these 7 stores and emit the LREG7 store inline.
template <int indices_offset = 256, int group_2_offset = 16>
inline void store_first_7_rows_x2_unfused()
{
    TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
    TTI_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::INT32, ADDR_MOD_7, 4);
    TTI_SFPSTORE(p_sfpu::LREG2, InstrModLoadStore::INT32, ADDR_MOD_7, group_2_offset + 0);
    TTI_SFPSTORE(p_sfpu::LREG3, InstrModLoadStore::INT32, ADDR_MOD_7, group_2_offset + 4);
    TTI_SFPSTORE(p_sfpu::LREG4, InstrModLoadStore::INT32, ADDR_MOD_7, indices_offset + 0);
    TTI_SFPSTORE(p_sfpu::LREG5, InstrModLoadStore::INT32, ADDR_MOD_7, indices_offset + 4);
    TTI_SFPSTORE(p_sfpu::LREG6, InstrModLoadStore::INT32, ADDR_MOD_7, indices_offset + group_2_offset + 0);
}

// Unfused-path store, mirror of `load8_rows_x2_unfused`. The LREG7 store
// (the index half) is the one that picks an ADDR_MOD based on
// `inc_dst_addr`, exactly like the fused `store16_rows_x2` does for values.
//   0 / 8 / 16 / 24 / 32 / 40 → no advance / +8 / +16 / +24 / +32 / +40
template <int indices_offset = 256, int group_2_offset = 16, int inc_dst_addr = 0>
inline void store8_rows_x2_unfused()
{
    TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
    TTI_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::INT32, ADDR_MOD_7, 4);
    TTI_SFPSTORE(p_sfpu::LREG2, InstrModLoadStore::INT32, ADDR_MOD_7, group_2_offset + 0);
    TTI_SFPSTORE(p_sfpu::LREG3, InstrModLoadStore::INT32, ADDR_MOD_7, group_2_offset + 4);
    TTI_SFPSTORE(p_sfpu::LREG4, InstrModLoadStore::INT32, ADDR_MOD_7, indices_offset + 0);
    TTI_SFPSTORE(p_sfpu::LREG5, InstrModLoadStore::INT32, ADDR_MOD_7, indices_offset + 4);
    TTI_SFPSTORE(p_sfpu::LREG6, InstrModLoadStore::INT32, ADDR_MOD_7, indices_offset + group_2_offset + 0);
    if constexpr (inc_dst_addr == 40)
    {
        TTI_SFPSTORE(p_sfpu::LREG7, InstrModLoadStore::INT32, ADDR_MOD_3, indices_offset + group_2_offset + 4);
    }
    else if constexpr (inc_dst_addr == 32)
    {
        TTI_SFPSTORE(p_sfpu::LREG7, InstrModLoadStore::INT32, ADDR_MOD_6, indices_offset + group_2_offset + 4);
    }
    else if constexpr (inc_dst_addr == 24)
    {
        TTI_SFPSTORE(p_sfpu::LREG7, InstrModLoadStore::INT32, ADDR_MOD_2, indices_offset + group_2_offset + 4);
    }
    else if constexpr (inc_dst_addr == 16)
    {
        TTI_SFPSTORE(p_sfpu::LREG7, InstrModLoadStore::INT32, ADDR_MOD_5, indices_offset + group_2_offset + 4);
    }
    else if constexpr (inc_dst_addr == 8)
    {
        TTI_SFPSTORE(p_sfpu::LREG7, InstrModLoadStore::INT32, ADDR_MOD_4, indices_offset + group_2_offset + 4);
    }
    else if constexpr (inc_dst_addr == 0)
    {
        TTI_SFPSTORE(p_sfpu::LREG7, InstrModLoadStore::INT32, ADDR_MOD_7, indices_offset + group_2_offset + 4);
    }
    else
    {
        static_assert(false, "Invalid inc_dst_addr");
    }
}

// =============================================================================
//  Bitonic sort primitives
// =============================================================================
//
// Each `bitonic_sort_len_X` performs the compare-exchange passes that turn a
// pair of sorted length-X/2 sub-sequences into a sorted length-X sequence
// (or, when called as part of a build, the bitonic-merge step at distance
// X/2, X/4, ..., 1). The `Step N` comments inside each function refer to
// the bitonic step exponent: Step N means "compare-exchange at stride
// 2^(N-1)". Steps are run from largest to smallest.
//
// All swap directions are encoded by the choice of operand order to
// `SFPSWAP` — `(a, b, MAX)` puts max(a, b) into `b` and min(a, b) into `a`.
// Flipping the operand order flips the sort direction.
//
// Special variants:
//   * `bitonic_sort_len_16_alt`        — the "alt" variant used by the
//     stride-2048 build inside rebuild. Splits the work in half so each
//     half fits in a 32-slot replay buffer (see
//     `topk_rebuild_build2048_mop_config`).
//   * `bitonic_sort_len_k(<fused>)`    — the smallest-step merge body. In
//     fused mode all 8 LREGs participate; in unfused mode only the first 4
//     (values) participate, indices ride along through their parallel DST
//     region.

// Sort length-2: pairwise compare-exchange of 4 lane pairs.
//
// Direction is fixed (`MAX` into the second operand) — direction handling
// is folded into the `bitonic_sort_len_4` call that always follows.
//
// Skips the trailing `SFPTRANSP` because it fuses with `bitonic_sort_len_4`,
// which expects the same SrcA layout.
inline void bitonic_sort_len_2()
{
    TTI_SFPTRANSP(0, 0, 0, 0);

    // Step 1 — stride 1.
    TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG2, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG4, p_sfpu::LREG5, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG7, p_sfpu::LREG6, p_sfpswap::ALL_ROWS_MAX);

    // No trailing SFPTRANSP — `bitonic_sort_len_4` will reuse the layout.
}

// Sort length-4: Step 2 (stride 2) + Step 1 (stride 1), in that order. The
// leading SFPTRANSP is omitted because this routine is only called right
// after `bitonic_sort_len_2`, which left the data in the right layout.
inline void bitonic_sort_len_4(bool ascending)
{
    if (ascending)
    {
        // Step 2 — stride 2.
        TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG0, p_sfpswap::ROWS_02_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG1, p_sfpswap::ROWS_02_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG6, p_sfpu::LREG4, p_sfpswap::ROWS_02_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG7, p_sfpu::LREG5, p_sfpswap::ROWS_02_MAX);

        // Step 1 — stride 1.
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG0, p_sfpswap::ROWS_02_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG2, p_sfpswap::ROWS_02_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG4, p_sfpswap::ROWS_02_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG7, p_sfpu::LREG6, p_sfpswap::ROWS_02_MAX);
    }
    else
    {
        // Step 2 — stride 2.
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG2, p_sfpswap::ROWS_02_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG3, p_sfpswap::ROWS_02_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG4, p_sfpu::LREG6, p_sfpswap::ROWS_02_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG7, p_sfpswap::ROWS_02_MAX);

        // Step 1 — stride 1.
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ROWS_02_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG3, p_sfpswap::ROWS_02_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG4, p_sfpu::LREG5, p_sfpswap::ROWS_02_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG6, p_sfpu::LREG7, p_sfpswap::ROWS_02_MAX);
    }

    TTI_SFPTRANSP(0, 0, 0, 0);
}

// Sort length-8: Step 3 (stride 4) + transpose + Steps 2 & 1.
// The transpose between Step 3 and Step 2 is needed because Step 2 / Step 1
// operate on a different axis of the lane block than Step 3.
inline void bitonic_sort_len_8(bool ascending)
{
    if (ascending)
    {
        // Step 3 — stride 4.
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG0, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG3, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG4, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG6, p_sfpu::LREG7, p_sfpswap::ALL_ROWS_MAX);

        TTI_SFPTRANSP(0, 0, 0, 0);

        // Step 2 — stride 2.
        TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG0, p_sfpswap::ROWS_01_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG1, p_sfpswap::ROWS_01_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG6, p_sfpu::LREG4, p_sfpswap::ROWS_01_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG7, p_sfpu::LREG5, p_sfpswap::ROWS_01_MAX);

        // Step 1 — stride 1.
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG0, p_sfpswap::ROWS_01_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG2, p_sfpswap::ROWS_01_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG4, p_sfpswap::ROWS_01_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG7, p_sfpu::LREG6, p_sfpswap::ROWS_01_MAX);

        TTI_SFPTRANSP(0, 0, 0, 0);
    }
    else
    {
        // Step 3 — stride 4.
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG2, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG4, p_sfpu::LREG5, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG7, p_sfpu::LREG6, p_sfpswap::ALL_ROWS_MAX);

        TTI_SFPTRANSP(0, 0, 0, 0);

        // Step 2 — stride 2.
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG2, p_sfpswap::ROWS_01_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG3, p_sfpswap::ROWS_01_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG4, p_sfpu::LREG6, p_sfpswap::ROWS_01_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG7, p_sfpswap::ROWS_01_MAX);

        // Step 1 — stride 1.
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ROWS_01_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG3, p_sfpswap::ROWS_01_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG4, p_sfpu::LREG5, p_sfpswap::ROWS_01_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG6, p_sfpu::LREG7, p_sfpswap::ROWS_01_MAX);

        TTI_SFPTRANSP(0, 0, 0, 0);
    }
}

// Sort length-16: two passes of (Step 4 + Step 3) separated by a transpose.
// Direction is fixed (used only by the local sort's build phase where
// direction comes from the surrounding loop's ascending/descending toggle).
inline void bitonic_sort_len_16()
{
    // Step 4 — stride 8.
    TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG2, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG3, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG6, p_sfpu::LREG4, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG7, p_sfpu::LREG5, p_sfpswap::ALL_ROWS_MAX);

    // Step 3 — stride 4.
    TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG3, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG4, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG7, p_sfpu::LREG6, p_sfpswap::ALL_ROWS_MAX);

    TTI_SFPTRANSP(0, 0, 0, 0);

    // Step 4 — stride 8 (second half, after the layout flip).
    TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG2, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG3, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG6, p_sfpu::LREG4, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG7, p_sfpu::LREG5, p_sfpswap::ALL_ROWS_MAX);

    // Step 3 — stride 4 (second half).
    TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG3, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG4, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG7, p_sfpu::LREG6, p_sfpswap::ALL_ROWS_MAX);

    TTI_SFPTRANSP(0, 0, 0, 0);
}

// Half of `bitonic_sort_len_16_alt` — performs Step 4 + Step 3 with the
// operand order flipped relative to `bitonic_sort_len_16` (the "alt"
// variant). Emits 8 SFPSWAPs when fused (all 8 LREGs participate) or 4
// when unfused (only the value LREGs participate; indices ride through
// the parallel DST region).
//
// Extracted so the rebuild's stride-2 build can record just the swap
// halves into the replay buffer and emit the two SFPTRANSPs from the MOP
// body itself (see `topk_rebuild_build2048_mop_config`).
template <bool fused = true>
inline void bitonic_sort_len_16_alt_swaps(bool ascending)
{
    if (ascending)
    {
        // Step 4 — stride 8.
        TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG0, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX);
        if constexpr (fused)
        {
            TTI_SFPSWAP(0, p_sfpu::LREG6, p_sfpu::LREG4, p_sfpswap::ALL_ROWS_MAX);
            TTI_SFPSWAP(0, p_sfpu::LREG7, p_sfpu::LREG5, p_sfpswap::ALL_ROWS_MAX);
        }

        // Step 3 — stride 4.
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG0, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG2, p_sfpswap::ALL_ROWS_MAX);
        if constexpr (fused)
        {
            TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG4, p_sfpswap::ALL_ROWS_MAX);
            TTI_SFPSWAP(0, p_sfpu::LREG7, p_sfpu::LREG6, p_sfpswap::ALL_ROWS_MAX);
        }
    }
    else
    {
        // Step 4 — stride 8.
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG2, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG3, p_sfpswap::ALL_ROWS_MAX);
        if constexpr (fused)
        {
            TTI_SFPSWAP(0, p_sfpu::LREG4, p_sfpu::LREG6, p_sfpswap::ALL_ROWS_MAX);
            TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG7, p_sfpswap::ALL_ROWS_MAX);
        }

        // Step 3 — stride 4.
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG3, p_sfpswap::ALL_ROWS_MAX);
        if constexpr (fused)
        {
            TTI_SFPSWAP(0, p_sfpu::LREG4, p_sfpu::LREG5, p_sfpswap::ALL_ROWS_MAX);
            TTI_SFPSWAP(0, p_sfpu::LREG6, p_sfpu::LREG7, p_sfpswap::ALL_ROWS_MAX);
        }
    }
}

// `bitonic_sort_len_8` with step 3 removed, for callers whose loads host that layer through macros
// (see `stride2_len8_loads`). The leading SFPTRANSP is step 3's trailing one.
inline void bitonic_sort_len_8_tail(bool ascending)
{
    TTI_SFPTRANSP(0, 0, 0, 0);
    if (ascending)
    {
        // Step 2 — stride 2.
        TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG0, p_sfpswap::ROWS_01_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG1, p_sfpswap::ROWS_01_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG6, p_sfpu::LREG4, p_sfpswap::ROWS_01_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG7, p_sfpu::LREG5, p_sfpswap::ROWS_01_MAX);

        // Step 1 — stride 1.
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG0, p_sfpswap::ROWS_01_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG2, p_sfpswap::ROWS_01_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG4, p_sfpswap::ROWS_01_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG7, p_sfpu::LREG6, p_sfpswap::ROWS_01_MAX);
    }
    else
    {
        // Step 2 — stride 2.
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG2, p_sfpswap::ROWS_01_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG3, p_sfpswap::ROWS_01_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG4, p_sfpu::LREG6, p_sfpswap::ROWS_01_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG7, p_sfpswap::ROWS_01_MAX);

        // Step 1 — stride 1.
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ROWS_01_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG3, p_sfpswap::ROWS_01_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG4, p_sfpu::LREG5, p_sfpswap::ROWS_01_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG6, p_sfpu::LREG7, p_sfpswap::ROWS_01_MAX);
    }
    TTI_SFPTRANSP(0, 0, 0, 0);
}

// Sort length-16 (alt variant): two halves of (Step 4 + Step 3) separated
// by a transpose, ending with another transpose. See
// `bitonic_sort_len_16_alt_swaps` for why this is split.
template <bool fused = true>
inline void bitonic_sort_len_16_alt(bool ascending)
{
    bitonic_sort_len_16_alt_swaps<fused>(ascending);
    TTI_SFPTRANSP(0, 0, 0, 0);
    bitonic_sort_len_16_alt_swaps<fused>(ascending);
    TTI_SFPTRANSP(0, 0, 0, 0);
}

// `bitonic_sort_len_16_alt` with the first swaps call's step 4 removed, for callers whose loads host
// that layer (see `stride2_len16_loads`).
template <bool fused = true>
inline void bitonic_sort_len_16_alt_tail(bool ascending)
{
    // Unfused step 4 is only two swaps, but `stride2_len16_loads` unconditionally hosts four, so the
    // unfused form of this tail would strip a layer that was never hosted.
    static_assert(fused, "the macro-hosted tail exists only for the fused path");
    if (ascending)
    {
        // Step 3 — stride 4.
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG0, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG2, p_sfpswap::ALL_ROWS_MAX);
        if constexpr (fused)
        {
            TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG4, p_sfpswap::ALL_ROWS_MAX);
            TTI_SFPSWAP(0, p_sfpu::LREG7, p_sfpu::LREG6, p_sfpswap::ALL_ROWS_MAX);
        }
    }
    else
    {
        // Step 3 — stride 4.
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG3, p_sfpswap::ALL_ROWS_MAX);
        if constexpr (fused)
        {
            TTI_SFPSWAP(0, p_sfpu::LREG4, p_sfpu::LREG5, p_sfpswap::ALL_ROWS_MAX);
            TTI_SFPSWAP(0, p_sfpu::LREG6, p_sfpu::LREG7, p_sfpswap::ALL_ROWS_MAX);
        }
    }
    TTI_SFPTRANSP(0, 0, 0, 0);
    bitonic_sort_len_16_alt_swaps<fused>(ascending);
    TTI_SFPTRANSP(0, 0, 0, 0);
}

// Sort length-32 after its step 5: steps 4 and 3, transpose, steps 4 and 3 again.
inline void bitonic_sort_len_32_steps_4_3(bool ascending)
{
    if (ascending)
    {
        // Step 4 — stride 8.
        TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG0, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG6, p_sfpu::LREG4, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG7, p_sfpu::LREG5, p_sfpswap::ALL_ROWS_MAX);

        // Step 3 — stride 4.
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG0, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG2, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG4, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG7, p_sfpu::LREG6, p_sfpswap::ALL_ROWS_MAX);

        TTI_SFPTRANSP(0, 0, 0, 0);

        // Step 4 — stride 8 (second pass).
        TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG0, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG6, p_sfpu::LREG4, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG7, p_sfpu::LREG5, p_sfpswap::ALL_ROWS_MAX);

        // Step 3 — stride 4 (second pass).
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG0, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG2, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG4, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG7, p_sfpu::LREG6, p_sfpswap::ALL_ROWS_MAX);

        TTI_SFPTRANSP(0, 0, 0, 0);
    }
    else
    {
        // Step 4 — stride 8.
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG2, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG3, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG4, p_sfpu::LREG6, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG7, p_sfpswap::ALL_ROWS_MAX);

        // Step 3 — stride 4.
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG3, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG4, p_sfpu::LREG5, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG6, p_sfpu::LREG7, p_sfpswap::ALL_ROWS_MAX);

        TTI_SFPTRANSP(0, 0, 0, 0);

        // Step 4 — stride 8 (second pass).
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG2, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG3, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG4, p_sfpu::LREG6, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG7, p_sfpswap::ALL_ROWS_MAX);

        // Step 3 — stride 4 (second pass).
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG3, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG4, p_sfpu::LREG5, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG6, p_sfpu::LREG7, p_sfpswap::ALL_ROWS_MAX);

        TTI_SFPTRANSP(0, 0, 0, 0);
    }
}

// Step 5 at stride 16, then steps 4 and 3, transpose, steps 4 and 3 again.
inline void bitonic_sort_len_32(bool ascending)
{
    if (ascending)
    {
        // Step 5, stride 16.
        TTI_SFPSWAP(0, p_sfpu::LREG4, p_sfpu::LREG0, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG6, p_sfpu::LREG2, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG7, p_sfpu::LREG3, p_sfpswap::ALL_ROWS_MAX);
    }
    else
    {
        // Step 5, stride 16.
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG4, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG5, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG6, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG7, p_sfpswap::ALL_ROWS_MAX);
    }
    bitonic_sort_len_32_steps_4_3(ascending);
}

#if TOPK_XL_FUSED_MACRO
namespace topk_xl_fused_macro
{

// Loads of a stride-16 sort_len_32 group, ordered so step 5's macro swaps run at the 4th, 6th, 8th and 10th
// instruction, each after its LREG i load; len32_stores overwrites their scheduled store-backs.
template <bool ascending>
inline void len32_loads()
{
    constexpr int group_2_offset = 16;
    constexpr int near           = ascending ? group_2_offset : 0;
    constexpr int far            = ascending ? 0 : group_2_offset;
    TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, near + 0);
    TTI_SFPLOADMACRO((3 << 2) | 3, InstrModLoadStore::INT32, ADDR_MOD_7, (far + 12) | 1);
    TTI_SFPLOADMACRO((0 << 2) | 0, InstrModLoadStore::INT32, ADDR_MOD_7, (far + 0) | 1);
    TTI_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::INT32, ADDR_MOD_7, near + 12);
    TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::INT32, ADDR_MOD_7, near + 4);
    TTI_SFPLOADMACRO((1 << 2) | 1, InstrModLoadStore::INT32, ADDR_MOD_7, (far + 4) | 1);
    TTI_SFPLOADMACRO((2 << 2) | 2, InstrModLoadStore::INT32, ADDR_MOD_7, (far + 8) | 1);
    TTI_SFPLOAD(p_sfpu::LREG2, InstrModLoadStore::INT32, ADDR_MOD_7, near + 8);
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
}

template <bool ascending>
inline void len32_stores()
{
    constexpr int group_2_offset = 16;
    constexpr int near           = ascending ? group_2_offset : 0;
    constexpr int far            = ascending ? 0 : group_2_offset;
    TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, near + 0);
    TTI_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::INT32, ADDR_MOD_7, near + 4);
    TTI_SFPSTORE(p_sfpu::LREG2, InstrModLoadStore::INT32, ADDR_MOD_7, near + 8);
    TTI_SFPSTORE(p_sfpu::LREG3, InstrModLoadStore::INT32, ADDR_MOD_7, near + 12);
    TTI_SFPSTORE(p_sfpu::LREG4, InstrModLoadStore::INT32, ADDR_MOD_7, far + 0);
    TTI_SFPSTORE(p_sfpu::LREG5, InstrModLoadStore::INT32, ADDR_MOD_7, far + 4);
    TTI_SFPSTORE(p_sfpu::LREG6, InstrModLoadStore::INT32, ADDR_MOD_7, far + 8);
    TTI_SFPSTORE(p_sfpu::LREG7, InstrModLoadStore::INT32, ADDR_MOD_6, far + 12);
}

constexpr int len32_loads_len  = 11;
constexpr int len32_stores_len = 8;

// Out of line: the K = 2048 math image has little room.
inline NOINLINE void bitonic_sort_len_32_tail(bool ascending)
{
    bitonic_sort_len_32_steps_4_3(ascending);
}

inline NOINLINE void record_len32_group(const bool dir)
{
    if (dir)
    {
        load_replay_buf<Exec>(0, len32_loads_len, [] { len32_loads<true>(); });
    }
    else
    {
        load_replay_buf<Exec>(0, len32_loads_len, [] { len32_loads<false>(); });
    }
    bitonic_sort_len_32_tail(dir);
    if (dir)
    {
        load_replay_buf<Exec>(len32_loads_len, len32_stores_len, [] { len32_stores<true>(); });
    }
    else
    {
        load_replay_buf<Exec>(len32_loads_len, len32_stores_len, [] { len32_stores<false>(); });
    }
}

inline NOINLINE void replay_len32_group(const bool dir)
{
    lltt::replay(0, len32_loads_len);
    bitonic_sort_len_32_tail(dir);
    lltt::replay(len32_loads_len, len32_stores_len);
}

} // namespace topk_xl_fused_macro
#endif // TOPK_XL_FUSED_MACRO

// Smallest-stride merge step (Step 6 — stride 32). Pairs the lower 4 LREGs
// with the upper 4 LREGs across the full lane block.
//
// In fused mode all 8 LREGs participate (the packed value+index moves
// together). In unfused mode only the value LREGs (0..3) are swapped here;
// the matching index swaps are issued by the surrounding code through the
// parallel DST region at `indices_offset`.
template <bool fused = true>
inline void bitonic_sort_len_k(bool ascending)
{
    if constexpr (fused)
    {
        if (ascending)
        {
            // Step 6 — stride 32.
            TTI_SFPSWAP(0, p_sfpu::LREG4, p_sfpu::LREG0, p_sfpswap::ALL_ROWS_MAX);
            TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX);
            TTI_SFPSWAP(0, p_sfpu::LREG6, p_sfpu::LREG2, p_sfpswap::ALL_ROWS_MAX);
            TTI_SFPSWAP(0, p_sfpu::LREG7, p_sfpu::LREG3, p_sfpswap::ALL_ROWS_MAX);
        }
        else
        {
            // Step 6 — stride 32.
            TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG4, p_sfpswap::ALL_ROWS_MAX);
            TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG5, p_sfpswap::ALL_ROWS_MAX);
            TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG6, p_sfpswap::ALL_ROWS_MAX);
            TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG7, p_sfpswap::ALL_ROWS_MAX);
        }
    }
    else
    {
        if (ascending)
        {
            // Step 6 — stride 32 (values only; indices handled separately).
            TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG0, p_sfpswap::ALL_ROWS_MAX);
            TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX);
        }
        else
        {
            // Step 6 — stride 32 (values only; indices handled separately).
            TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG2, p_sfpswap::ALL_ROWS_MAX);
            TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG3, p_sfpswap::ALL_ROWS_MAX);
        }
    }
}

template <int group_2_offset, int inc_dst_addr>
inline void fused_step_group(const bool ascending)
{
#if TOPK_XL_FUSED_MACRO
    if (ascending)
    {
        topk_xl_fused_macro::step_group<group_2_offset, inc_dst_addr, true>();
    }
    else
    {
        topk_xl_fused_macro::step_group<group_2_offset, inc_dst_addr, false>();
    }
#else
    load16_rows_x2<group_2_offset>();
    bitonic_sort_len_k(ascending);
    store16_rows_x2<group_2_offset, inc_dst_addr>();
#endif
}

// =============================================================================
//  Dst transpose helpers
// =============================================================================
//
// The bitonic build steps for lengths > 256 need to view the same 2048-word
// region with rows and columns swapped (otherwise the stride-2 / stride-8
// compare-exchange would have to address Dst words non-sequentially).
// These helpers transpose a 16×16 face of 32-bit Dst data by shuttling
// half-words through SrcB and back, using TRNSPSRCB to rotate the SrcB
// view between passes.
//
// The 32-bit transpose is done in two passes through SrcB[16:31]:
//   Pass 1 (lo16) : copy the low 16 bits of each Dst word into SrcA via
//                   SrcB+TRNSPSRCB+MOVB2A, then write them back to Dst.
//   Pass 2 (hi16) : same shuffle for the high 16 bits, then write back to
//                   Dst with Fp32_enabled=0 so the writeback preserves the
//                   already-stored hi16 half.
//
// Entry/exit invariant: Fp32_enabled = 1 (needed for 32-bit Dst reads).

// Transpose the 16x16 face RWC.Dst currently points at, then step RWC.Dst on by one face so the next replay
// lands on the next one. Dst addressing sums the instruction immediate, RWC.Dst and
// DEST_TARGET_REG_CFG_MATH_Offset, so keeping the face in RWC.Dst leaves the immediates identical for every
// face and lets one recording serve all eight -- and leaves the MATH offset, which the sort owns, untouched.
// Exactly transpose_face_body_len Tensix instructions. Nothing checks this: the count below is hand
// maintained against this body, and if the two ever disagree the recording captures the wrong number
// of instructions and every replayed face is wrong. Re-count when editing this function.
inline void transpose_dest_face_32b_body()
{
    // Transpose low 16 bits and backup it in SrcA
    cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG0_SrcA_RMW>(to_underlying(DataFormat::Float16_b));
    TTI_MOVD2B(1, 16, ADDR_MOD_7, p_movd2b::MOV_4_ROWS, 0);
    TTI_MOVD2B(1, 20, ADDR_MOD_7, p_movd2b::MOV_4_ROWS, 4);
    TTI_MOVD2B(1, 24, ADDR_MOD_7, p_movd2b::MOV_4_ROWS, 8);
    TTI_MOVD2B(1, 28, ADDR_MOD_7, p_movd2b::MOV_4_ROWS, 12);

    TTI_TRNSPSRCB;

    TTI_MOVB2A(0, ADDR_MOD_7, p_movb2a::MOV_4_ROWS, 16);
    TTI_MOVB2A(4, ADDR_MOD_7, p_movb2a::MOV_4_ROWS, 20);
    TTI_MOVB2A(8, ADDR_MOD_7, p_movb2a::MOV_4_ROWS, 24);
    TTI_MOVB2A(12, ADDR_MOD_7, p_movb2a::MOV_4_ROWS, 28);

    // --- Pass 1: hi16 ---
    cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG0_SrcA_RMW>(to_underlying(DataFormat::Tf32));

    TTI_MOVD2B(0, 16, ADDR_MOD_7, p_movd2b::MOV_4_ROWS, 0);
    TTI_MOVD2B(0, 20, ADDR_MOD_7, p_movd2b::MOV_4_ROWS, 4);
    TTI_MOVD2B(0, 24, ADDR_MOD_7, p_movd2b::MOV_4_ROWS, 8);
    TTI_MOVD2B(0, 28, ADDR_MOD_7, p_movd2b::MOV_4_ROWS, 12);

    TTI_TRNSPSRCB;

    TTI_MOVB2D(0, 16, ADDR_MOD_7, p_movb2d::MOV_4_ROWS, 0);
    TTI_MOVB2D(0, 20, ADDR_MOD_7, p_movb2d::MOV_4_ROWS, 4);
    TTI_MOVB2D(0, 24, ADDR_MOD_7, p_movb2d::MOV_4_ROWS, 8);
    TTI_MOVB2D(0, 28, ADDR_MOD_7, p_movb2d::MOV_4_ROWS, 12);

    // lo16 writeback: Fp32_enabled=0 + SrcA=Float32 -> writes lo16, preserves hi16
    cfg_reg_rmw_tensix<ALU_ACC_CTRL_Fp32_enabled_RMW>(0);
    cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG0_SrcA_RMW>(to_underlying(DataFormat::Float32));

    TTI_MOVA2D(1, 0, ADDR_MOD_7, p_mova2d::MOV_8_ROWS, 0);
    TTI_MOVA2D(1, 8, ADDR_MOD_5, p_mova2d::MOV_8_ROWS, 8); // ADDR_MOD_5 = dest +16: step to the next face

    // Restore Fp32_enabled=1 for subsequent 32-bit Dst access
    cfg_reg_rmw_tensix<ALU_ACC_CTRL_Fp32_enabled_RMW>(1);
}

// 5 x RMWCIB (both CFG fields are single-byte masks, so one instruction each) + 8 x MOVD2B + 2 x TRNSPSRCB
// + 4 x MOVB2A + 4 x MOVB2D + 2 x MOVA2D.
constexpr std::uint32_t transpose_face_body_len = 25;

// The absolute-offset form, for the unfused index faces and transpose_N_faces, where the face count
// varies and a recording cannot be replayed across it.
// Transpose one 16x16 face of 32-bit Dst data at `dst_offset`.
template <int dst_offset>
inline void transpose_dest_face_32b()
{
    // Transpose low 16 bits and backup it in SrcA
    cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG0_SrcA_RMW>(to_underlying(DataFormat::Float16_b));
    TTI_MOVD2B(1, 16, ADDR_MOD_7, p_movd2b::MOV_4_ROWS, dst_offset + 0);
    TTI_MOVD2B(1, 20, ADDR_MOD_7, p_movd2b::MOV_4_ROWS, dst_offset + 4);
    TTI_MOVD2B(1, 24, ADDR_MOD_7, p_movd2b::MOV_4_ROWS, dst_offset + 8);
    TTI_MOVD2B(1, 28, ADDR_MOD_7, p_movd2b::MOV_4_ROWS, dst_offset + 12);

    TTI_TRNSPSRCB;

    TTI_MOVB2A(0, ADDR_MOD_7, p_movb2a::MOV_4_ROWS, 16);
    TTI_MOVB2A(4, ADDR_MOD_7, p_movb2a::MOV_4_ROWS, 20);
    TTI_MOVB2A(8, ADDR_MOD_7, p_movb2a::MOV_4_ROWS, 24);
    TTI_MOVB2A(12, ADDR_MOD_7, p_movb2a::MOV_4_ROWS, 28);

    // --- Pass 1: hi16 ---
    cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG0_SrcA_RMW>(to_underlying(DataFormat::Tf32));

    TTI_MOVD2B(0, 16, ADDR_MOD_7, p_movd2b::MOV_4_ROWS, dst_offset + 0);
    TTI_MOVD2B(0, 20, ADDR_MOD_7, p_movd2b::MOV_4_ROWS, dst_offset + 4);
    TTI_MOVD2B(0, 24, ADDR_MOD_7, p_movd2b::MOV_4_ROWS, dst_offset + 8);
    TTI_MOVD2B(0, 28, ADDR_MOD_7, p_movd2b::MOV_4_ROWS, dst_offset + 12);

    TTI_TRNSPSRCB;

    TTI_MOVB2D(0, 16, ADDR_MOD_7, p_movb2d::MOV_4_ROWS, dst_offset + 0);
    TTI_MOVB2D(0, 20, ADDR_MOD_7, p_movb2d::MOV_4_ROWS, dst_offset + 4);
    TTI_MOVB2D(0, 24, ADDR_MOD_7, p_movb2d::MOV_4_ROWS, dst_offset + 8);
    TTI_MOVB2D(0, 28, ADDR_MOD_7, p_movb2d::MOV_4_ROWS, dst_offset + 12);

    // lo16 writeback: Fp32_enabled=0 + SrcA=Float32 -> writes lo16, preserves hi16
    cfg_reg_rmw_tensix<ALU_ACC_CTRL_Fp32_enabled_RMW>(0);
    cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG0_SrcA_RMW>(to_underlying(DataFormat::Float32));

    TTI_MOVA2D(1, 0, ADDR_MOD_7, p_mova2d::MOV_8_ROWS, dst_offset + 0);
    TTI_MOVA2D(1, 8, ADDR_MOD_7, p_mova2d::MOV_8_ROWS, dst_offset + 8);

    // Restore Fp32_enabled=1 for subsequent 32-bit Dst access
    cfg_reg_rmw_tensix<ALU_ACC_CTRL_Fp32_enabled_RMW>(1);
}

// Transpose `N` consecutive faces starting at the current RWC.Dst, recording the body once and replaying it.
template <std::uint32_t N>
inline void transpose_faces_from_dst()
{
    load_replay_buf<Exec>(0, transpose_face_body_len, [] { transpose_dest_face_32b_body(); });
    for (std::uint32_t face = 1; face < N; face++)
    {
        lltt::replay(0, transpose_face_body_len);
    }
}

// `enter_transpose_cfg_block` / `leave_transpose_cfg_block` wrap a group of
// `transpose_8_faces` calls in a single CFG mode switch. Both `transpose_*`
// helpers need:
//   * `DISABLE_IMPLIED_SRCA_FMT_Base_ADDR32 = 1` so the MOVD2B-style ops
//     read the explicit SrcA format rather than the implied one.
//   * `ALU_ACC_CTRL_Zero_Flag_disabled_src = 1` so the SrcB → SrcA copy
//     preserves the upper half-word during the two-pass transpose.
//
// They do NOT need `ALU_ACC_CTRL_Zero_Flag_disabled_dst`. `alu.h` scopes that
// bit broadly -- "disables zero flag reads in DEST" -- but the only Dst reads
// in this block are the transposes' MOVD2B, and every row they read has just
// been written, so none is flagged. Leaving it clear is also the safer
// reading: a flagged row yields zeros rather than whatever it last held.
//
// The bitonic work that runs between transposes does not touch either bit,
// so wrapping the whole batch saves 4 CFG ops per transpose call.
inline void enter_transpose_cfg_block()
{
    TTI_SETC16(DISABLE_IMPLIED_SRCA_FMT_Base_ADDR32, 1);
    math::_configure_src_zero_flag_(true);
}

inline void leave_transpose_cfg_block()
{
    TTI_SETC16(DISABLE_IMPLIED_SRCA_FMT_Base_ADDR32, 0);
    math::_configure_src_zero_flag_(false);
}

// Transpose all 8 value faces (and, for the unfused path, all 8 index
// faces). When the caller has already opened a transpose CFG block via
// `enter_transpose_cfg_block`, pass `manage_outer_cfg=false` to skip the
// (redundant) CFG ops at the entry and exit of this helper.
template <bool fused = true, int indices_offset = 256, bool manage_outer_cfg = true>
inline void transpose_8_faces()
{
    if constexpr (manage_outer_cfg)
    {
        enter_transpose_cfg_block();
    }

    // 8 value faces at +0, +16, ..., +112, walked through RWC.Dst from one recording. The callers reach here
    // with RWC.Dst == 0; make that explicit rather than implicit, since a stale Dst corrupts silently.
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    if constexpr (!fused && indices_offset == 8 * 16)
    {
        // Unfused mode keeps the indices in a parallel DST region that begins exactly where the eight value
        // faces end, so the sixteen faces are contiguous and one walk covers both.
        transpose_faces_from_dst<16>();
    }
    else if constexpr (!fused)
    {
        transpose_faces_from_dst<8>();
        // The index region does not abut the value faces here, so these keep the absolute-offset form.
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
        transpose_dest_face_32b<indices_offset + 0>();
        transpose_dest_face_32b<indices_offset + 16>();
        transpose_dest_face_32b<indices_offset + 32>();
        transpose_dest_face_32b<indices_offset + 48>();
        transpose_dest_face_32b<indices_offset + 64>();
        transpose_dest_face_32b<indices_offset + 80>();
        transpose_dest_face_32b<indices_offset + 96>();
        transpose_dest_face_32b<indices_offset + 112>();
    }
    else
    {
        transpose_faces_from_dst<8>();
    }
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);

    if constexpr (manage_outer_cfg)
    {
        leave_transpose_cfg_block();
    }
}

// Generalised face-transpose for the K=512 / K=1024 / K=2048 paths. `N`
// is the number of value faces to transpose (2 / 4 / 8 — corresponds to
// `row_scale_factor * 2` in the local_sort / rebuild bodies). With
// `manage_outer_cfg=true` (the default) this helper opens and closes its
// own transpose CFG block; pass `false` when the caller is wrapping
// several `transpose_N_faces` calls in one shared
// `enter_transpose_cfg_block` / `leave_transpose_cfg_block` pair.
//
// `transpose_8_faces<...>` above is a thin alias for the `N=8` instance
// (kept for the K=2048 fast path's existing call sites); the `N != 8`
// instances are reached from the generic paths.
template <int N, bool fused = true, int indices_offset = 256, bool manage_outer_cfg = true>
inline void transpose_N_faces()
{
    if constexpr (manage_outer_cfg)
    {
        enter_transpose_cfg_block();
    }

    transpose_dest_face_32b<0>();
    transpose_dest_face_32b<16>();
    if constexpr (N > 2)
    {
        transpose_dest_face_32b<32>();
        transpose_dest_face_32b<48>();
    }
    if constexpr (N > 4)
    {
        transpose_dest_face_32b<64>();
        transpose_dest_face_32b<80>();
        transpose_dest_face_32b<96>();
        transpose_dest_face_32b<112>();
    }
    if constexpr (!fused)
    {
        transpose_dest_face_32b<indices_offset + 0>();
        transpose_dest_face_32b<indices_offset + 16>();
        if constexpr (N > 2)
        {
            transpose_dest_face_32b<indices_offset + 32>();
            transpose_dest_face_32b<indices_offset + 48>();
        }
        if constexpr (N > 4)
        {
            transpose_dest_face_32b<indices_offset + 64>();
            transpose_dest_face_32b<indices_offset + 80>();
            transpose_dest_face_32b<indices_offset + 96>();
            transpose_dest_face_32b<indices_offset + 112>();
        }
    }

    if constexpr (manage_outer_cfg)
    {
        leave_transpose_cfg_block();
    }
}

// =============================================================================
//  Canonical "big block" (A + B + C)
// =============================================================================
//
// Every bitonic build phase whose per-column "tail" runs through the
// stride-64 / stride-32 / stride-16 cascade ends up calling this helper.
// It is shared between the K=2048 fast path, the K=1024 generic path, and
// the K=512 generic path; which sub-blocks are emitted is controlled by
// `row_scale_factor`:
//
//   row_scale_factor == 4 (K=2048): sub-blocks A + B + C
//   row_scale_factor == 2 (K=1024): sub-blocks B + C
//   row_scale_factor == 1 (K=512):  sub-block C only (single iter)
//
// Sub-block A only kicks in when the per-column run is deep enough to need
// a stride-64 compare-exchange — K=2048 is the only such case. For K=1024
// the column run is half as deep, so stride-32 is the first scale; for
// K=512 only the stride-16 tail runs.
//
// Replay-buffer layout (re-recorded fresh in sub-blocks A and C because
// the load/store immediates differ; sub-block B is left inline since
// recording it doesn't pay back at this size). Recording is `<Exec>` and
// IS iter 0 of each inner loop:
//   sub-block A: slots [0..7]  = load16_rows_x2<64>
//                slots [8..15] = store16_rows_x2<64, 16>
//   sub-block C: slots [0..7]  = load16_rows_x2<16>
//                slots [8..15] = store16_rows_x2<16, 32>
//
// With TOPK_XL_FUSED_MACRO, sub-blocks A and B are software-pipelined: A records
// one `step_group_pipelined<64, 16>` in slots [0..11] behind a `prologue_loads`,
// and B runs `step_group_pipelined` inline behind its own prologue. A K=2048
// sub-block C records its loads in [0..10] and stores in [11..18]; K=1024's C
// keeps the plain [0..15] layout.
//
// `dir` is runtime so the sort calls stay inline (the conditional inside
// them would not fold under replay anyway).
//
// Codegen note: with TOPK_XL_FUSED_MACRO == 0 and `row_scale_factor == 4` the
// body below is bit-for-bit identical to the previous non-templated
// `canonical_big_block_with_replay`.
template <int row_scale_factor>
inline void canonical_big_block_with_replay_body(bool dir)
{
    constexpr int consecutive_32_offset = 16;

    if constexpr (row_scale_factor >= 4)
    {
        // ── Sub-block A: `row_scale_factor` × (load<64> + sort_k + store<64, 16>) ──
#if TOPK_XL_FUSED_MACRO
        // Pipelined; see `step_group_pipelined`. The last iteration prefetches one group past the end, which only writes LREGs that are dead by then.
        topk_xl_fused_macro::prologue_loads_rt<64>(dir);
        topk_xl_fused_macro::record_step_group_pipelined<64, 16>(dir);
        for (int i = 1; i < row_scale_factor; i++)
        {
            lltt::replay(0, topk_xl_fused_macro::pipelined_group_len);
        }
#else
        load_replay_buf<Exec>(0, 8, [] { load16_rows_x2<64>(); });
        bitonic_sort_len_k(dir);
        load_replay_buf<Exec>(8, 8, [] { store16_rows_x2<64, 16>(); });
        for (int i = 1; i < row_scale_factor; i++)
        {
            lltt::replay(0, 8);
            bitonic_sort_len_k(dir);
            lltt::replay(8, 8);
        }
#endif
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    }

    if constexpr (row_scale_factor >= 2)
    {
        // ── Sub-block B: `row_scale_factor / 2` × paired (load<32> + sort_k + store<32, 16/48>) ──
        // The +48 store on the second of each pair uses ADDR_MOD_1 to fold
        // the trailing +16 advance into the last SFPSTORE — saves one
        // math-thread issue per inner iter compared to the original
        // K!=2048 generic body which emitted `store<32, 32> + 2×INCRWC(+8)`.
#if TOPK_XL_FUSED_MACRO
        // Pipelined like sub-block A. Its trailing SETRWC reset Dst, so A's final prefetch is stale and this prologue reloads; within B the groups chain.
        topk_xl_fused_macro::prologue_loads_rt<32>(dir);
        for (int i = 0; i < (row_scale_factor >> 1); i++)
        {
            topk_xl_fused_macro::step_group_pipelined_rt<32, 16>(dir);
            topk_xl_fused_macro::step_group_pipelined_rt<32, 48>(dir);
        }
#else
        for (int i = 0; i < (row_scale_factor >> 1); i++)
        {
            fused_step_group<32, 16>(dir);
            fused_step_group<32, 48>(dir);
        }
#endif
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);

        // ── Sub-block C: `row_scale_factor` × (load<16> + sort_32 + store<16, 32>) ──
#if TOPK_XL_FUSED_MACRO
        // At K = 1024 each recording serves two groups only, too few for the macro loads to pay off.
        if constexpr (row_scale_factor >= 4)
        {
            topk_xl_fused_macro::record_len32_group(dir);
            for (int i = 1; i < row_scale_factor; i++)
            {
                topk_xl_fused_macro::replay_len32_group(dir);
            }
        }
        else
#endif
        {
            load_replay_buf<Exec>(0, 8, [] { load16_rows_x2<consecutive_32_offset>(); });
            bitonic_sort_len_32(dir);
            load_replay_buf<Exec>(8, 8, [] { store16_rows_x2<consecutive_32_offset, 32>(); });
            for (int i = 1; i < row_scale_factor; i++)
            {
                lltt::replay(0, 8);
                bitonic_sort_len_32(dir);
                lltt::replay(8, 8);
            }
        }
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    }
    else
    {
        // K=512 (row_scale_factor=1): single stride-16 sort_32 inline.
        // No replay buffer here because there's nothing to amortise the
        // recording across.
        load16_rows_x2<consecutive_32_offset>();
        bitonic_sort_len_32(dir);
        store16_rows_x2<consecutive_32_offset, 32>();
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    }
}

// Out of line: its call sites are many, and the K = 2048 math image has little room.
inline NOINLINE void canonical_big_block_2048(bool dir)
{
    canonical_big_block_with_replay_body<4>(dir);
}

template <int row_scale_factor>
inline void canonical_big_block_with_replay(bool dir)
{
    if constexpr (row_scale_factor >= 4)
    {
        canonical_big_block_2048(dir);
    }
    else
    {
        canonical_big_block_with_replay_body<row_scale_factor>(dir);
    }
}

// =============================================================================
//  Public entry: local sort
// =============================================================================
//
// Sort 2048 elements (two consecutive 1024-element DST tiles starting at
// `dst_index`) in place. Each element is the packed u32
// `[ bf16 value | u16 index ]`.
//
// The sort proceeds bottom-up, doubling the run length at each phase:
//
//   len  =  32 : build inside each face        (sort_8 + sort_16 + sort_32)
//   len  =  64 : merge two len-32 runs         (sort_k at stride 64)
//   len = 128 : merge two len-64 runs          (canonical A+B+C big block)
//   len = 256 : merge two len-128 runs         (uses SFPCONFIG dir alternation)
//   len = 512 / 1024 / 2048 : need transposes  (data straddles whole faces)
//
// The "two columns" loop variable `col` (= 0, 1) reflects the fact that
// each DST tile has two 16-wide column groups that have to be sorted
// independently before being merged across columns.
//
// `set_dst_write_addr_offset(tile_offset + (col ? 0 : 2))` flips the Dst
// pointer between the even and odd columns of the current pair of DST tiles.
// Forward declaration — defined below the K=2048 optimized body.
template <std::uint32_t K, bool early_exit_K64 = false>
inline void _topk_xl_local_sort_generic_(std::uint32_t dst_index, bool ascending);

template <std::uint32_t K>
inline void _topk_xl_local_sort_(const std::uint32_t dst_index, const bool ascending)
{
    static_assert(K == 512 || K == 1024 || K == 2048, "K must be 512, 1024, or 2048");
    if constexpr (K != 2048)
    {
        _topk_xl_local_sort_generic_<K>(dst_index, ascending);
        return;
    }
#if TOPK_XL_FUSED_MACRO
    topk_xl_fused_macro::configure();
#endif

    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    bool dir                            = ascending;
    const std::uint32_t tile_offset     = dst_index << DstTileSizeLog2[DstTileShape::Tile32x32];
    constexpr int consecutive_32_offset = 16;
    // Kept as a local so the inner `if constexpr (row_scale_factor > 1)`
    // checks below match the historical K=2048 codegen byte-for-byte.
    constexpr int row_scale_factor = 4;

    for (int col = 0; col < 2; col++)
    {
        // ── Phase 1 — build bitonic sequences of length 32 ─────────────────
        //
        // Inner iter i=0 records `sort_8 + sort_16` (14 + 18 = 32 instr)
        // into replay slots [0..31] — an exact fit for the 32-slot replay
        // buffer. Iters 1..3 fire that body from the replay buffer.
        //
        // `sort_4` is left inline because adding it to the recording would
        // overflow the 32-slot buffer. `sort_32` is left inline because
        // `dir` alternates per iter (replaying it would freeze the
        // direction).
        for (int i = 0; i < 4; i++)
        {
            load16_rows_x2<consecutive_32_offset>();
            bitonic_sort_len_2();
            bitonic_sort_len_4(ascending);
            if (i == 0)
            {
                load_replay_buf<Exec>(
                    0,
                    32,
                    [ascending]
                    {
                        bitonic_sort_len_8(ascending);
                        bitonic_sort_len_16();
                    });
            }
            else
            {
                lltt::replay(0, 32);
            }
            bitonic_sort_len_32(dir);
            store16_rows_x2<consecutive_32_offset, 32>();
            if constexpr (row_scale_factor > 1)
            {
                dir = !dir;
            }
        }
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);

        // ── Phase 2 — build bitonic sequences of length 64 ─────────────────
        //
        // Inline — recording the body doesn't pay back at this size. The
        // second store in each pair uses `store16_rows_x2<32, 48>` so
        // ADDR_MOD_1 (+48) folds the trailing +16 advance into the last
        // SFPSTORE, saving one math-thread issue per inner iter.
        for (int i = 0; i < 2; i++)
        {
#if TOPK_XL_FUSED_MACRO
            // Pipelined within the pair, which share `dir`; a prefetch's `near` offset depends on the direction, so each pair re-prologues (see
            // `step_group_pipelined`).
            topk_xl_fused_macro::prologue_loads_rt<32>(dir);
            topk_xl_fused_macro::step_group_pipelined_rt<32, 16>(dir);
            topk_xl_fused_macro::step_group_pipelined_rt<32, 48>(dir);
#else
            fused_step_group<32, 16>(dir);
            fused_step_group<32, 48>(dir);
#endif
            dir = !dir;
        }
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);

        // ── Phase 3 — stride-16 sort_32 (4 effective iters) ────────────────
        // `dir` flips once per outer pass below.
#if TOPK_XL_FUSED_MACRO
        topk_xl_fused_macro::record_len32_group(dir);
        topk_xl_fused_macro::replay_len32_group(dir);
        dir = !dir;
        topk_xl_fused_macro::record_len32_group(dir);
        topk_xl_fused_macro::replay_len32_group(dir);
        dir = !dir;
#else
        load_replay_buf<Exec>(0, 8, [] { load16_rows_x2<consecutive_32_offset>(); });
        bitonic_sort_len_32(dir);
        load_replay_buf<Exec>(8, 8, [] { store16_rows_x2<consecutive_32_offset, 32>(); });
        lltt::replay(0, 8);
        bitonic_sort_len_32(dir);
        lltt::replay(8, 8);
        dir = !dir;
        lltt::replay(0, 8);
        bitonic_sort_len_32(dir);
        lltt::replay(8, 8);
        lltt::replay(0, 8);
        bitonic_sort_len_32(dir);
        lltt::replay(8, 8);
        dir = !dir;
#endif
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);

        // ── Phase 4 — build bitonic sequences of length 128 ────────────────
        // Canonical A + B + C big block (see above).
        canonical_big_block_with_replay<4>(dir);

        // Switch from the even column group to the odd one (and back on
        // iter 2). Flipping `dir` here gives the next len-128 build pass an
        // already-bitonic input across the two columns.
        set_dst_write_addr_offset(tile_offset + (col ? 0 : 2));
        dir = !dir;
    }

    // ── Phase 5 — build bitonic sequences of length 256 ───────────────────
    //
    // Now the runs span across LREGs. We use SFPCONFIG to flip every SFPU
    // instance's swap direction, so a single load+sort_k+store body covers
    // both halves of the merge.
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_USHORT, 0x0100);
    TTI_SFPCONFIG(0x4444, 0xF, 8);

    // Stride-2 (load + sort_k + store<2, 16>), N = 8. Recording IS iter 0.
#if TOPK_XL_FUSED_MACRO
    // Pipelined; see `step_group_pipelined`. The last iteration prefetches one group past the end, which only writes LREGs that are dead by then.
    topk_xl_fused_macro::prologue_loads_rt<2>(dir);
    topk_xl_fused_macro::record_step_group_pipelined<2, 16>(dir);
    for (int i = 1; i < 8; i++)
    {
        lltt::replay(0, topk_xl_fused_macro::pipelined_group_len);
    }
#else
    load_replay_buf<Exec>(0, 8, [] { load16_rows_x2<2>(); });
    bitonic_sort_len_k(dir);
    load_replay_buf<Exec>(8, 8, [] { store16_rows_x2<2, 16>(); });
    for (int i = 1; i < 8; i++)
    {
        lltt::replay(0, 8);
        bitonic_sort_len_k(dir);
        lltt::replay(8, 8);
    }
#endif
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    for (int col = 0; col < 2; col++)
    {
        canonical_big_block_with_replay<4>(dir);
        set_dst_write_addr_offset(tile_offset + (col ? 0 : 2));
    }
    TTI_SFPCONFIG(0x0000, 0xF, 1); // restore default SFPU config

    // ── Phases 6–8 — build bitonic sequences of length 512 / 1024 / 2048 ──
    //
    // Lengths beyond 256 require transposing whole faces of Dst so that
    // adjacent rows in a face represent adjacent elements in the sequence.
    // We open one big transpose CFG block here that covers all 6 transpose
    // calls below — the bitonic work between them doesn't touch the
    // affected CFG bits, so this saves 20 redundant CFG ops vs setting
    // them per call.
    enter_transpose_cfg_block();

    // ── Phase 6 — length 512 ───────────────────────────────────────────────
    // The face moves write SrcA/SrcB, which hardware arbitration does not gate: hold the math
    // class until both banks are math-owned and their in-flight consumers have drained.
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH | p_stall::WAIT_SFPU | p_stall::SRCA_VLD | p_stall::SRCB_VLD);
    transpose_8_faces<true, 256, /*manage_outer_cfg=*/false>();

    // Stride-2 (load + TRANSP + sort_4 + store<2, 16>), N = 8.
    load_replay_buf<Exec>(0, 8, [] { load16_rows_x2<2>(); });
    TTI_SFPTRANSP(0, 0, 0, 0);
    bitonic_sort_len_4(dir);
    load_replay_buf<Exec>(8, 8, [] { store16_rows_x2<2, 16>(); });
    for (int i = 1; i < 8; i++)
    {
        lltt::replay(0, 8);
        TTI_SFPTRANSP(0, 0, 0, 0);
        bitonic_sort_len_4(dir);
        lltt::replay(8, 8);
    }
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    transpose_8_faces<true, 256, /*manage_outer_cfg=*/false>();

    // Flip SFPU swap direction for every 2 lanes.
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_USHORT, 0x0100);
    TTI_SFPCONFIG(0x5050, 0xF, 8);
    for (int col = 0; col < 2; col++)
    {
        canonical_big_block_with_replay<4>(dir);
        set_dst_write_addr_offset(tile_offset + (col ? 0 : 2));
    }
    TTI_SFPCONFIG(0x0000, 0xF, 1); // restore default SFPU config

    // ── Phase 7 — length 1024 ──────────────────────────────────────────────
    transpose_8_faces<true, 256, /*manage_outer_cfg=*/false>();

    // Stride-2 (load + sort_8 + store<2, 16>), N = 8.
    load_replay_buf<Exec>(0, 8, [] { load16_rows_x2<2>(); });
    bitonic_sort_len_8(dir);
    load_replay_buf<Exec>(8, 8, [] { store16_rows_x2<2, 16>(); });
    for (int i = 1; i < 8; i++)
    {
        lltt::replay(0, 8);
        bitonic_sort_len_8(dir);
        lltt::replay(8, 8);
    }
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    transpose_8_faces<true, 256, /*manage_outer_cfg=*/false>();

    // Flip SFPU swap direction for every 4 lanes.
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_USHORT, 0x0100);
    TTI_SFPCONFIG(0x5500, 0xF, 8);
    for (int col = 0; col < 2; col++)
    {
        canonical_big_block_with_replay<4>(dir);
        set_dst_write_addr_offset(tile_offset + (col ? 0 : 2));
    }
    TTI_SFPCONFIG(0x0000, 0xF, 1); // restore default SFPU config

    // ── Phase 8 — length 2048 ──────────────────────────────────────────────
    transpose_8_faces<true, 256, /*manage_outer_cfg=*/false>();

    // Stride-2 (load + sort_16_alt + store<2, 16>), N = 8.
    load_replay_buf<Exec>(0, 8, [] { load16_rows_x2<2>(); });
    bitonic_sort_len_16_alt(dir);
    load_replay_buf<Exec>(8, 8, [] { store16_rows_x2<2, 16>(); });
    for (int i = 1; i < 8; i++)
    {
        lltt::replay(0, 8);
        bitonic_sort_len_16_alt(dir);
        lltt::replay(8, 8);
    }
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    transpose_8_faces<true, 256, /*manage_outer_cfg=*/false>();

    leave_transpose_cfg_block();

    // Final A + B + C pass per column to finish the sort at the new length.
    for (int col = 0; col < 2; col++)
    {
        canonical_big_block_with_replay<4>(dir);
        set_dst_write_addr_offset(tile_offset + (col ? 0 : 2));
    }

    // Clear SrcA and SrcB valids — the next caller might issue a DST
    // transpose, which requires invalid SrcA/SrcB to be safe.
    TTI_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, p_setrwc::SET_ABD);
}

// =============================================================================
//  Generic local_sort for K=512 / K=1024 (optimised in place)
// =============================================================================
//
// Same algorithmic structure as PR #567 (bitonic build phases at lengths
// 32, 64, K/8, K/4, K/2, K) with `row_scale_factor`-driven loop counts,
// but with the same replay-buffer / ADDR_MOD-fold / CFG-block-widening
// optimisations the K=2048 fast path uses:
//
//   * `<Exec>` replay-record on iter 0 of each post-per-col stride-2 loop;
//     iters 1..n_iters-1 reduce to a 3-issue body (replay + sort + replay).
//   * sub-B-style ADDR_MOD_1 fold (`store<32, 48>` in place of
//     `store<32, 32>` + two `INCRWC(+8)`) wherever the K=2048 path uses
//     it. Saves 2 math-thread issues per outer iter.
//   * `canonical_big_block_with_replay<row_scale_factor>(dir)` for the
//     per-col post-transpose stride-32 / stride-16 work, which for
//     rsf=1 and rsf=2 collapses to exactly the same byte-stream as the
//     hand-rolled per-col tail above (sub-A is `if constexpr`'d away
//     unless rsf>=4) but ships the replay-buf / ADDR_MOD-fold versions.
//   * One `enter_transpose_cfg_block` / `leave_transpose_cfg_block` pair
//     wrapping the three transposed phases at the end (K/4, K/2, K).
//
// The K=2048 case continues to be routed to the K=2048 fast path by
// `_topk_xl_local_sort_`'s `if constexpr (K != 2048)` guard, so the
// codegen here is exercised only by K=512 and K=1024.
template <std::uint32_t K, bool early_exit_K64>
inline void _topk_xl_local_sort_generic_(const std::uint32_t dst_index, const bool ascending)
{
    static_assert(K == 512 || K == 1024 || K == 2048, "K must be 512, 1024, or 2048");
    // early_exit_K64 sorts each 64-row column in isolation and returns before the
    // cross-column merge phases (sparse-K reader: sink all-zero packed mask words
    // to the bottom of each column). The length-64 build lives in the K >= 1024
    // block, so a K=512 instantiation would return before it runs.
    static_assert(!early_exit_K64 || K >= 1024, "early_exit_K64 requires K >= 1024: the length-64 build phase lives in the K >= 1024 block");
    // The cross-column phases do not converge at row_scale_factor = 4: they leave the
    // length-64 runs unmerged, so a K=2048 full sort here comes back with each column
    // sorted but the columns out of order with respect to each other.
    static_assert(early_exit_K64 || K != 2048, "K = 2048 has no generic full sort: call _topk_xl_local_sort_, which routes it to the K=2048 fast path");
#if TOPK_XL_FUSED_MACRO
    // K = 512 runs two step groups only, too few to repay the macro programming.
    if constexpr (K >= 1024)
    {
        topk_xl_fused_macro::configure();
    }
#endif
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    bool dir                            = ascending;
    const std::uint32_t tile_offset     = dst_index << DstTileSizeLog2[DstTileShape::Tile32x32];
    constexpr int consecutive_32_offset = 16;
    constexpr int row_scale_factor      = K == 512 ? 1 : K == 1024 ? 2 : 4;
    constexpr int n_iters_stride2       = row_scale_factor * 2;

    for (int col = 0; col < 2; col++)
    {
        // ── build bitonic sequences of len=32 ──────────────────────────────
        //
        // Inner iter i=0 records `sort_8 + sort_16` (14 + 18 = 32 instr)
        // into replay slots [0..31] — an exact fit for the 32-slot
        // replay buffer. Iters 1..rsf-1 fire the recorded body via
        // `lltt::replay`. `sort_4` is left inline because adding it to
        // the recording would overflow the buffer; `sort_32` is left
        // inline because `dir` alternates per iter (replaying it would
        // freeze the direction).
        //
        // For K=512 (rsf=1) only iter 0 runs, so the record is wasted
        // (~1 REPLAY-config issue). At rsf=2 it pays for itself once;
        // at rsf=4 (K=2048 — handled by the fast path) the saving is
        // larger but that branch isn't reached here.
        for (int i = 0; i < row_scale_factor; i++)
        {
            load16_rows_x2<consecutive_32_offset>();
            bitonic_sort_len_2();
            bitonic_sort_len_4(ascending);
            if (i == 0)
            {
                load_replay_buf<Exec>(
                    0,
                    32,
                    [ascending]
                    {
                        bitonic_sort_len_8(ascending);
                        bitonic_sort_len_16();
                    });
            }
            else
            {
                lltt::replay(0, 32);
            }
            bitonic_sort_len_32(dir);
            store16_rows_x2<consecutive_32_offset, 32>();
            if constexpr (row_scale_factor > 1)
            {
                dir = !dir;
            }
        }
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);

        if constexpr (K >= 1024)
        {
            // ── build bitonic sequences of len=64 ──────────────────────────
            //
            // Pair stores using ADDR_MOD_1 (+48) fold to drop the two
            // trailing `TTI_INCRWC(+8)` issues PR #567's version had.
            for (int i = 0; i < (row_scale_factor >> 1); i++)
            {
#if TOPK_XL_FUSED_MACRO
                // Pipelined within the pair, which share `dir`; a prefetch's `near` offset depends on the direction, so each pair re-prologues (see
                // `step_group_pipelined`).
                topk_xl_fused_macro::prologue_loads_rt<32>(dir);
                topk_xl_fused_macro::step_group_pipelined_rt<32, 16>(dir);
                topk_xl_fused_macro::step_group_pipelined_rt<32, 48>(dir);
#else
                fused_step_group<32, 16>(dir);
                fused_step_group<32, 48>(dir);
#endif
                // Early-exit sorts each column in isolation, so it suppresses the
                // inter-pair flip when there is only one pair; the full sort keeps
                // its historical unconditional flip.
                if constexpr ((!topk_xl_blaze_compat && !early_exit_K64) || (row_scale_factor >> 1) > 1)
                {
                    dir = !dir;
                }
            }
            TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);

            // ── stride-16 sort_32 × rsf, dir alternates per pair ───────────
            //
            // Same recording pattern as the K=2048 fast path's Phase 3:
            // iter 0 is recorded into slots [0..7] / [8..15] in Exec mode;
            // remaining iters replay. `dir` flips after iters 1, 3, ...
            // so pairs of iters share a direction.
            load_replay_buf<Exec>(0, 8, [] { load16_rows_x2<consecutive_32_offset>(); });
            bitonic_sort_len_32(dir);
            load_replay_buf<Exec>(8, 8, [] { store16_rows_x2<consecutive_32_offset, 32>(); });
            for (int i = 1; i < row_scale_factor; i++)
            {
                lltt::replay(0, 8);
                bitonic_sort_len_32(dir);
                lltt::replay(8, 8);
                if constexpr ((!topk_xl_blaze_compat && !early_exit_K64) || row_scale_factor > 2)
                {
                    if ((i & 1) == 1)
                    {
                        dir = !dir;
                    }
                }
            }
            TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
        }

        set_dst_write_addr_offset(tile_offset + (col ? 0 : 2));
        if constexpr (!early_exit_K64)
        {
            dir = !dir;
        }
    }

    if constexpr (early_exit_K64)
    {
        // Each column is fully sorted in isolation; skip the cross-column merge.
        return;
    }

    // ── build bitonic sequences of len=(K/8) ──────────────────────────────
    //
    // Cross-column stride-2 sort_k via SFPCONFIG flip. Recording is
    // `<Exec>` and IS iter 0; iters 1..n_iters-1 fire from the replay
    // buffer with the bare-minimum 3-issue body shape.
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_USHORT, 0x0100);
    TTI_SFPCONFIG(0x4444, 0xF, 8);
#if TOPK_XL_FUSED_MACRO
    if constexpr (K >= 1024)
    {
        // Pipelined; see `step_group_pipelined`. The last iteration prefetches one group past the end, which only writes LREGs that are dead by then.
        topk_xl_fused_macro::prologue_loads_rt<2>(dir);
        topk_xl_fused_macro::record_step_group_pipelined<2, 16>(dir);
        for (int i = 1; i < n_iters_stride2; i++)
        {
            lltt::replay(0, topk_xl_fused_macro::pipelined_group_len);
        }
    }
    else
#endif
    {
        load_replay_buf<Exec>(0, 8, [] { load16_rows_x2<2>(); });
        bitonic_sort_len_k(dir);
        load_replay_buf<Exec>(8, 8, [] { store16_rows_x2<2, 16>(); });
        for (int i = 1; i < n_iters_stride2; i++)
        {
            lltt::replay(0, 8);
            bitonic_sort_len_k(dir);
            lltt::replay(8, 8);
        }
    }
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    for (int col = 0; col < 2; col++)
    {
        // Per-col post-stride-2 work = sub-B (stride-32 pair, K>=1024)
        // + sub-C (stride-16 sort_32 × rsf). `canonical_big_block_with_replay`
        // emits exactly that for rsf=1 and rsf=2, with the ADDR_MOD_1
        // fold on sub-B's last store and a replay buffer on sub-C.
        // Sub-A (stride-64) is `if constexpr`'d away for rsf<4.
        canonical_big_block_with_replay<row_scale_factor>(dir);

        set_dst_write_addr_offset(tile_offset + (col ? 0 : 2));
    }
    TTI_SFPCONFIG(0x0000, 0xF, 1); // restore default SFPU config

    // ── Transpose-phase block ─────────────────────────────────────────────
    //
    // The three transposed phases (K/4, K/2, K) all need the same two
    // transpose CFG bits (`DISABLE_IMPLIED_SRCA_FMT_Base_ADDR32` and
    // `ALU_ACC_CTRL_Zero_Flag_disabled_src`). The bitonic / canonical
    // work in between doesn't touch either bit, so we open ONE
    // transpose CFG block and pass `manage_outer_cfg=false` to each
    // `transpose_N_faces` call. Saves a handful of CFG writes per
    // transposed phase.
    enter_transpose_cfg_block();
    // The face moves write SrcA/SrcB, which hardware arbitration does not gate: hold the math
    // class until both banks are math-owned and their in-flight consumers have drained.
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH | p_stall::WAIT_SFPU | p_stall::SRCA_VLD | p_stall::SRCB_VLD);

    // ── build bitonic sequences of len=(K/4) ──────────────────────────────
    transpose_N_faces</*N*/ row_scale_factor * 2, /*fused=*/true, /*indices_offset=*/256, /*manage_outer_cfg=*/false>();
    load_replay_buf<Exec>(0, 8, [] { load16_rows_x2<2>(); });
    TTI_SFPTRANSP(0, 0, 0, 0);
    bitonic_sort_len_4(dir);
    load_replay_buf<Exec>(8, 8, [] { store16_rows_x2<2, 16>(); });
    for (int i = 1; i < n_iters_stride2; i++)
    {
        lltt::replay(0, 8);
        TTI_SFPTRANSP(0, 0, 0, 0);
        bitonic_sort_len_4(dir);
        lltt::replay(8, 8);
    }
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    transpose_N_faces</*N*/ row_scale_factor * 2, /*fused=*/true, /*indices_offset=*/256, /*manage_outer_cfg=*/false>();
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_USHORT, 0x0100);
    TTI_SFPCONFIG(0x5050, 0xF, 8);
    for (int col = 0; col < 2; col++)
    {
        canonical_big_block_with_replay<row_scale_factor>(dir);
        set_dst_write_addr_offset(tile_offset + (col ? 0 : 2));
    }
    TTI_SFPCONFIG(0x0000, 0xF, 1); // restore default SFPU config

    // ── build bitonic sequences of len=(K/2) ──────────────────────────────
    transpose_N_faces</*N*/ row_scale_factor * 2, /*fused=*/true, /*indices_offset=*/256, /*manage_outer_cfg=*/false>();
    load_replay_buf<Exec>(0, 8, [] { load16_rows_x2<2>(); });
    bitonic_sort_len_8(dir);
    load_replay_buf<Exec>(8, 8, [] { store16_rows_x2<2, 16>(); });
    for (int i = 1; i < n_iters_stride2; i++)
    {
        lltt::replay(0, 8);
        bitonic_sort_len_8(dir);
        lltt::replay(8, 8);
    }
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    transpose_N_faces</*N*/ row_scale_factor * 2, /*fused=*/true, /*indices_offset=*/256, /*manage_outer_cfg=*/false>();
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_USHORT, 0x0100);
    TTI_SFPCONFIG(0x5500, 0xF, 8);
    for (int col = 0; col < 2; col++)
    {
        canonical_big_block_with_replay<row_scale_factor>(dir);
        set_dst_write_addr_offset(tile_offset + (col ? 0 : 2));
    }
    TTI_SFPCONFIG(0x0000, 0xF, 1); // restore default SFPU config

    // ── build bitonic sequences of len=K ──────────────────────────────────
    transpose_N_faces</*N*/ row_scale_factor * 2, /*fused=*/true, /*indices_offset=*/256, /*manage_outer_cfg=*/false>();
    load_replay_buf<Exec>(0, 8, [] { load16_rows_x2<2>(); });
    bitonic_sort_len_16_alt(dir);
    load_replay_buf<Exec>(8, 8, [] { store16_rows_x2<2, 16>(); });
    for (int i = 1; i < n_iters_stride2; i++)
    {
        lltt::replay(0, 8);
        bitonic_sort_len_16_alt(dir);
        lltt::replay(8, 8);
    }
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    transpose_N_faces</*N*/ row_scale_factor * 2, /*fused=*/true, /*indices_offset=*/256, /*manage_outer_cfg=*/false>();

    leave_transpose_cfg_block();

    // Final per-column canonical pass to finish the sort at len=K.
    for (int col = 0; col < 2; col++)
    {
        canonical_big_block_with_replay<row_scale_factor>(dir);
        set_dst_write_addr_offset(tile_offset + (col ? 0 : 2));
    }

    // Clear srcA and srcB valids — needed for DST transpose.
    TTI_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, p_setrwc::SET_ABD);
}

// =============================================================================
//  Public entry: merge
// =============================================================================
//
// Bitonic-merge two adjacent sorted runs in DST into a single top-K run.
// For K=2048 each run spans two DST tiles; for K=1024 / K=512 a run spans
// one DST tile (or half a tile for K=512). On entry, the first run sits
// at `dst_index` and the second run sits one sorted-sequence further
// along; on exit the merged top-K replaces the first run and the second
// run's slots are left dead (the next merge stage overwrites them via
// `topk_xl_copy_tile(recv, ...)`).
//
// The same body shape is used for every K — only the load/store distance,
// the parallel-index offset (unfused only), and the per-column iteration
// count change with K:
//
//   distance       = (fused ? 64 : 128) * num_tiles_per_sequence
//   indices_offset = 64 * num_tiles_per_sequence
//   n_iters        = fused ? row_scale_factor * 2 : row_scale_factor * 4
//
// where `num_tiles_per_sequence = (K == 2048) ? 2 : 1` and
// `row_scale_factor = K / 512`. For K=2048 this evaluates to the legacy
// values (`distance=128/256`, `n_iters=8/16`); with TOPK_XL_FUSED_MACRO == 0
// the body below is bit-for-bit identical to the previous K=2048 fast path.
//
// Body lengths fit in a single replay window:
//
//   fused (16 slots):    8 (load16) + 4 (sort_k) + 4 (store4_top_only)
//                        (`topk_xl_fused_macro::step_group` and one SFPNOP)
//   unfused (18 slots):  8 (load8)  + 2 (sort_k) + 8 (store8)
//                        (16 as `topk_xl_unfused_macro::ce_full`)
//
// Fused path: only the "top half" (LREG0..3, the per-pair max) is stored
// back to DST (the fused macros at K >= 1024 store the min half too).
// LREG4..7 hold the per-pair min, which is dead by
// construction — the next-stage `topk_xl_copy_tile(recv, ...)` overwrites
// the slot it lives in before any reader sees it (in K=2048 that's the
// +128-tile region; in K=1024 it's the +64 region within the same tile).
// See `store4_rows_top_only` for the full justification.
//
// We record the body once (recording IS iter 0 of col=0), then fire it
// through the MOP Expander programmed at init: each column collapses to
// a single TTI_MOP issue that re-runs the recorded body N_ITERS times.
template <std::uint32_t K, bool fused>
inline void _topk_xl_merge_(const std::uint32_t dst_index)
{
    static_assert(K == 512 || K == 1024 || K == 2048, "K must be 512, 1024, or 2048");

    [[maybe_unused]] constexpr bool descending    = false; // direction the merge writes
    constexpr int num_tiles_per_sequence          = (K == 2048) ? 2 : 1;
    constexpr int row_scale_factor                = (K == 512) ? 1 : (K == 1024) ? 2 : 4;
    constexpr int distance                        = fused ? (64 * num_tiles_per_sequence) : (128 * num_tiles_per_sequence);
    [[maybe_unused]] constexpr int indices_offset = 64 * num_tiles_per_sequence;
    const std::uint32_t tile_offset               = dst_index << DstTileSizeLog2[DstTileShape::Tile32x32];

#if TOPK_XL_UNFUSED_MACRO
    constexpr int body_len = 16; // must match topk_mop_config's REPLAY length
#else
    constexpr int body_len = fused ? 16 : 18;
#endif
    constexpr int n_iters = fused ? (row_scale_factor * 2) : (row_scale_factor * 4);
    static_assert(n_iters >= 2, "n_iters < 2 would skip the MOP firing of col=0");
    static_assert(n_iters <= 255, "ckernel_unpack_template::run takes a uint8_t count");

    // Record the loop body once into replay slots [0, body_len). The Exec
    // mode means this recording also counts as iter 0 of col=0's work, so
    // col=0 only needs (n_iters - 1) replays below.
    if constexpr (fused)
    {
#if TOPK_XL_FUSED_MACRO
        // The macros also store the minimum half, which is dead after the merge (see `store4_rows_top_only`).
        // K = 512 runs four groups only, too few to repay the macro programming.
        if constexpr (K >= 1024)
        {
            topk_xl_fused_macro::configure();
            load_replay_buf<Exec>(
                0,
                body_len,
                []
                {
                    topk_xl_fused_macro::step_group<distance, 16, descending>();
                    TTI_SFPNOP;
                });
        }
        else
#endif
        {
            load_replay_buf<Exec>(
                0,
                body_len,
                []
                {
                    load16_rows_x2<distance>();
                    bitonic_sort_len_k(descending);
                    store4_rows_top_only<16>();
                });
        }
    }
    else
    {
#if TOPK_XL_UNFUSED_MACRO
        // SFPLOADMACRO body: the two SFPSWAPs ride the loads' Simple slots
        // and the macroVD stores ride their Store slots. The merge always
        // sorts with `descending` (= the ascending=false operand order), so
        // macroVD = LREG2/3 and the templates' VC = LREG0/1. Every scheduled
        // store retires inside the body — no trailing SFPNOPs needed.
        topk_xl_unfused_macro::program_templates<false>();
        load_replay_buf<Exec>(0, body_len, [] { topk_xl_unfused_macro::ce_full<indices_offset, distance, 8 /* inc_dst_addr */, false>(); });
#else
        load_replay_buf<Exec>(
            0,
            body_len,
            []
            {
                load8_rows_x2_unfused<indices_offset, distance>();
                bitonic_sort_len_k<fused>(descending);
                store8_rows_x2_unfused<indices_offset, distance, 8 /* inc_dst_addr */>();
            });
#endif
    }

    // col=0: fire the remaining (n_iters - 1) iters via one MOP issue.
    ckernel_unpack_template::run(n_iters - 1);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);

    // Switch the Dst write pointer to the odd column group.
    set_dst_write_addr_offset(tile_offset + 2);

    // col=1: full n_iters worth of work, again as one MOP issue.
    ckernel_unpack_template::run(n_iters);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    set_dst_write_addr_offset(tile_offset + 0);
}

// =============================================================================
//  Public entry: rebuild
// =============================================================================
//
// After `_topk_xl_merge_` the top-2048 result lives in DST tiles
// dst_index / dst_index+1 but its bitonic structure is broken (the merge
// only guarantees ordering, not the bitonic property the next merge would
// need). Rebuild restores the bitonic property by repeating the length-2048
// build phase of the local sort.
//
// The fused and unfused paths diverge: fused mode uses a 5-slot MOP
// template (the body is 34 instructions and doesn't fit in one 32-slot
// replay window), unfused mode uses straightforward split-record loops.
// Forward declaration — defined below the K=2048 optimized body.
template <std::uint32_t K, bool fused>
inline void _topk_xl_rebuild_generic_(std::uint32_t dst_index, bool ascending);

template <std::uint32_t K, bool fused>
inline void _topk_xl_rebuild_(const std::uint32_t dst_index, const bool ascending)
{
    static_assert(K == 512 || K == 1024 || K == 2048, "K must be 512, 1024, or 2048");
    if constexpr (K != 2048)
    {
        _topk_xl_rebuild_generic_<K, fused>(dst_index, ascending);
        return;
    }
#if TOPK_XL_FUSED_MACRO
    if constexpr (fused)
    {
        topk_xl_fused_macro::configure();
    }
#endif

    bool dir                                             = ascending;
    [[maybe_unused]] constexpr int consecutive_32_offset = 16;
    const std::uint32_t tile_offset                      = dst_index << DstTileSizeLog2[DstTileShape::Tile32x32];

    if constexpr (fused)
    {
        // ── Fused path ─────────────────────────────────────────────────────
        // One CFG block wraps both transposes since the bitonic work between
        // them doesn't touch the transpose CFG bits.
        enter_transpose_cfg_block();
        // The face moves write SrcA/SrcB, which hardware arbitration does not gate: hold the math
        // class until both banks are math-owned and their in-flight consumers have drained.
        TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH | p_stall::WAIT_SFPU | p_stall::SRCA_VLD | p_stall::SRCB_VLD);
        transpose_8_faces<true, 256, /*manage_outer_cfg=*/false>();

        // Length-2048 build phase via the 5-slot MOP template.
        //
        // The body would be 8 (load) + 18 (sort_16_alt) + 8 (store) = 34
        // instructions, which is too large for a contiguous 32-slot replay
        // window. We split on the two SFPTRANSPs inside the sort: record
        // the 32 "data" instructions across three replay ranges and let
        // the MOP template emit the two SFPTRANSPs from its A1 / A3 slots.
        // See `topk_rebuild_build2048_mop_config` for the template layout.
        //
        // Iter 0 is the recording itself (Exec mode); iters 1..7 fire from
        // a single TTI_MOP issue.
        topk_rebuild_build2048_mop_config();
        load_replay_buf<Exec>(
            0,
            16,
            [dir]
            {
                load16_rows_x2<2>();
                bitonic_sort_len_16_alt_swaps<true>(dir);
            });
        TTI_SFPTRANSP(0, 0, 0, 0);
        load_replay_buf<Exec>(16, 8, [dir] { bitonic_sort_len_16_alt_swaps<true>(dir); });
        TTI_SFPTRANSP(0, 0, 0, 0);
        load_replay_buf<Exec>(24, 8, [] { store16_rows_x2<2, 16>(); });
        ckernel_unpack_template::run(7);

        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
        transpose_8_faces<true, 256, /*manage_outer_cfg=*/false>();
        leave_transpose_cfg_block();

        // Final A + B + C pass per column to finish the rebuild.
        for (int col = 0; col < 2; col++)
        {
            canonical_big_block_with_replay<4>(dir);
            set_dst_write_addr_offset(tile_offset + (col ? 0 : 2));
        }

        // The build phase clobbered the MOP Expander config. Restore the
        // merge MOP setup (REPLAY(0, 16)) so the next `_topk_xl_merge_`
        // finds the programming `_topk_xl_init_` left at init time.
        topk_mop_config<true>();
    }
    else
    {
        // ── Unfused path (extended 256K path on main) ──────────────────────
        // Same overall shape as the fused path, but the body is small
        // enough to fit in a single 32-slot replay window so we don't need
        // the 5-slot MOP template. The unfused tile layout has indices
        // sitting at offset +128 inside each value region (vs +256 in the
        // older non-distributed-topk unfused path).
        constexpr int indices_offset = 2 * 64; // 128
        enter_transpose_cfg_block();
        // The face moves write SrcA/SrcB, which hardware arbitration does not gate: hold the math
        // class until both banks are math-owned and their in-flight consumers have drained.
        TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH | p_stall::WAIT_SFPU | p_stall::SRCA_VLD | p_stall::SRCB_VLD);
        transpose_8_faces<fused, indices_offset, /*manage_outer_cfg=*/false>();

        // Stride-8 (load + sort_16_alt<false> + store<8, 16>), N = 8 per
        // col × 2 cols. Recording IS col=0 iter=0; the rest are replays.
        load_replay_buf<Exec>(0, 8, [] { load8_rows_x2_unfused<indices_offset, 8>(); });
        bitonic_sort_len_16_alt<fused>(dir);
        load_replay_buf<Exec>(8, 8, [] { store8_rows_x2_unfused<indices_offset, 8, 16>(); });
        for (int pass = 0; pass < 2; pass++)
        {
            for (int i = 1 - pass; i < 8; i++)
            {
                lltt::replay(0, 8);
                bitonic_sort_len_16_alt<fused>(dir);
                lltt::replay(8, 8);
            }
            TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
            set_dst_write_addr_offset(tile_offset + (pass ? 0 : 2));
        }
        transpose_8_faces<fused, indices_offset, /*manage_outer_cfg=*/false>();
        leave_transpose_cfg_block();

#if TOPK_XL_UNFUSED_MACRO
        // Install the direction's InstructionTemplates once for all three
        // stride phases below (2 backdoor writes; Sequence/Misc were
        // programmed by `_topk_xl_init_<K, false>`).
        if (dir)
        {
            topk_xl_unfused_macro::program_templates<true>();
        }
        else
        {
            topk_xl_unfused_macro::program_templates<false>();
        }
#endif
        for (int col = 0; col < 2; col++)
        {
#if TOPK_XL_UNFUSED_MACRO
            // ── Stride-64 — 16-slot macro body, recording IS iter 0 ────────
            topk_xl_unfused_macro::record_ce_full<indices_offset, 64, 8>(dir);
            for (int i = 1; i < 8; i++)
            {
                lltt::replay(0, 16);
            }
            TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);

            // ── Stride-32 — recorded body carries the ADDR_MOD_4 (+8) tail;
            // the last inner iter of each outer pair replays [0, 15) and
            // emits its own ADDR_MOD_3 (+40) tail, exactly the shipping
            // split-record fold.
            for (int i = 0; i < 2; i++)
            {
                for (int j = 0; j < 4; j++)
                {
                    if (i == 0 && j == 0)
                    {
                        topk_xl_unfused_macro::record_ce_full<indices_offset, 32, 8>(dir);
                    }
                    else if (j < 3)
                    {
                        lltt::replay(0, 16);
                    }
                    else
                    {
                        lltt::replay(0, 15);
                        topk_xl_unfused_macro::ce_tail<indices_offset, 32, 40>();
                    }
                }
            }
            TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);

            // ── Stride-16 — same shape; fold iters take ADDR_MOD_2 (+24) ───
            for (int i = 0; i < 4; i++)
            {
                for (int j = 0; j < 2; j++)
                {
                    if (i == 0 && j == 0)
                    {
                        topk_xl_unfused_macro::record_ce_full<indices_offset, 16, 8>(dir);
                    }
                    else if (j == 0)
                    {
                        lltt::replay(0, 16);
                    }
                    else
                    {
                        lltt::replay(0, 15);
                        topk_xl_unfused_macro::ce_tail<indices_offset, 16, 24>();
                    }
                }
            }
            TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
#else
            // ── Stride-64 — clean N = 8 replay, recording IS iter 0 ────────
            load_replay_buf<Exec>(0, 8, [] { load8_rows_x2_unfused<indices_offset, 64>(); });
            bitonic_sort_len_k<fused>(dir);
            load_replay_buf<Exec>(8, 8, [] { store8_rows_x2_unfused<indices_offset, 64, 8>(); });
            for (int i = 1; i < 8; i++)
            {
                lltt::replay(0, 8);
                bitonic_sort_len_k<fused>(dir);
                lltt::replay(8, 8);
            }
            TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);

            // ── Stride-32 — split-record with inline LREG7 tail ────────────
            // The trailing LREG7 store needs a different ADDR_MOD on the
            // last inner iter of each outer pair so we can fold the +8
            // INCRWC into it:
            //   inner < 3       → ADDR_MOD_4  (incr = 8)
            //   inner == 3 (j=3 → ADDR_MOD_3  (incr = 40 = 32 + 8)
            // So we record the load (slots [0..7]) plus the first 7 stores
            // (slots [8..14]) and emit only the LREG7 store inline.
            for (int i = 0; i < 2; i++)
            {
                for (int j = 0; j < 4; j++)
                {
                    if (i == 0 && j == 0)
                    {
                        load_replay_buf<Exec>(0, 8, [] { load8_rows_x2_unfused<indices_offset, 32>(); });
                        bitonic_sort_len_k<fused>(dir);
                        load_replay_buf<Exec>(8, 7, [] { store_first_7_rows_x2_unfused<indices_offset, 32>(); });
                    }
                    else
                    {
                        lltt::replay(0, 8);
                        bitonic_sort_len_k<fused>(dir);
                        lltt::replay(8, 7);
                    }
                    if (j < 3)
                    {
                        TTI_SFPSTORE(p_sfpu::LREG7, InstrModLoadStore::INT32, ADDR_MOD_4, indices_offset + 32 + 4);
                    }
                    else
                    {
                        TTI_SFPSTORE(p_sfpu::LREG7, InstrModLoadStore::INT32, ADDR_MOD_3, indices_offset + 32 + 4);
                    }
                }
            }
            TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);

            // ── Stride-16 — same split-record pattern as stride-32 ─────────
            // The replay slots are re-recorded fresh because
            // `group_2_offset` is baked into the SFPLOAD/SFPSTORE
            // immediates. LREG7 tail picks ADDR_MOD per inner iter:
            //   inner = 0 → ADDR_MOD_4  (incr = 8)
            //   inner = 1 → ADDR_MOD_2  (incr = 24 = 16 + 8)
            for (int i = 0; i < 4; i++)
            {
                for (int j = 0; j < 2; j++)
                {
                    if (i == 0 && j == 0)
                    {
                        load_replay_buf<Exec>(0, 8, [] { load8_rows_x2_unfused<indices_offset, 16>(); });
                        bitonic_sort_len_k<fused>(dir);
                        load_replay_buf<Exec>(8, 7, [] { store_first_7_rows_x2_unfused<indices_offset, 16>(); });
                    }
                    else
                    {
                        lltt::replay(0, 8);
                        bitonic_sort_len_k<fused>(dir);
                        lltt::replay(8, 7);
                    }
                    if (j == 0)
                    {
                        TTI_SFPSTORE(p_sfpu::LREG7, InstrModLoadStore::INT32, ADDR_MOD_4, indices_offset + 16 + 4);
                    }
                    else
                    {
                        TTI_SFPSTORE(p_sfpu::LREG7, InstrModLoadStore::INT32, ADDR_MOD_2, indices_offset + 16 + 4);
                    }
                }
            }
            TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
#endif // TOPK_XL_UNFUSED_MACRO

            // ── Stride-8 — clean N = 8 replay, recording IS iter 0 ────────
            load_replay_buf<Exec>(0, 8, [] { load8_rows_x2_unfused<indices_offset, 8>(); });
            bitonic_sort_len_16_alt<fused>(dir);
            load_replay_buf<Exec>(8, 8, [] { store8_rows_x2_unfused<indices_offset, 8, 16>(); });
            for (int i = 1; i < 8; i++)
            {
                lltt::replay(0, 8);
                bitonic_sort_len_16_alt<fused>(dir);
                lltt::replay(8, 8);
            }
            TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);

            set_dst_write_addr_offset(tile_offset + (col ? 0 : 2));
        }
    }

    // Clear SrcA / SrcB valids — the next caller might issue a DST
    // transpose, which requires both to be invalid to be safe.
    TTI_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, p_setrwc::SET_ABD);
}

// =============================================================================
//  Generic rebuild for K=512 / K=1024 (optimised in place)
// =============================================================================
//
// Same algorithmic shape as PR #567's parametric rebuild (len=K build via
// transpose + stride-2 + per-col tails), but with the K=2048 fast path's
// optimisations applied where the generic body's structure allows it:
//
//   Fused path:
//     * 5-slot MOP template for the stride-2 + sort_16_alt build (the
//       same `topk_rebuild_build2048_mop_config` the K=2048 fast path
//       uses — the body is 34 instructions, too large for one 32-slot
//       replay window, so the two `SFPTRANSP`s inside `sort_16_alt`
//       are emitted from the MOP template's A1 / A3 slots).
//     * One `enter_transpose_cfg_block` / `leave_transpose_cfg_block`
//       pair wrapping both `transpose_N_faces` calls.
//     * `canonical_big_block_with_replay<row_scale_factor>(dir)` for
//       the per-col post-transpose work (sub-B + sub-C; sub-A is
//       `if constexpr`'d away for rsf<4).
//     * `topk_mop_config<true>()` at the end to restore the merge MOP
//       config (the rebuild template clobbered it).
//
//   Unfused path:
//     * `<Exec>`-record on iter 0 of every stride-N inner loop; iters
//       1..n-1 fire from the replay buffer.
//     * ADDR_MOD_3 fold (`store<X, 40>` in place of `store<X, 32>` +
//       trailing `INCRWC(+8)`) on the last stride-32 / stride-16 sort_k
//       iter of each outer pair. Saves one math-thread issue per outer
//       pair compared to the original PR #567 shape.
//     * Same shared `enter/leave_transpose_cfg_block` pair as above.
//
// The K=2048 case continues to be routed to the K=2048 fast path by
// `_topk_xl_rebuild_`'s `if constexpr (K != 2048)` guard.
template <std::uint32_t K, bool fused>
inline void _topk_xl_rebuild_generic_(const std::uint32_t dst_index, const bool ascending)
{
    static_assert(K == 512 || K == 1024 || K == 2048, "K must be 512, 1024, or 2048");
    bool dir                                             = ascending;
    constexpr int num_tiles_per_sequence                 = K == 512 ? 1 : K == 1024 ? 1 : 2;
    [[maybe_unused]] constexpr int consecutive_32_offset = 16;
    const std::uint32_t tile_offset                      = dst_index << DstTileSizeLog2[DstTileShape::Tile32x32];
    constexpr int row_scale_factor                       = K == 512 ? 1 : K == 1024 ? 2 : 4;
    constexpr int n_iters_stride2                        = row_scale_factor * 2;
#if TOPK_XL_FUSED_MACRO
    // The K = 512 rebuild has no step groups.
    if constexpr (fused && K >= 1024)
    {
        topk_xl_fused_macro::configure();
    }
#endif

    if constexpr (fused)
    {
        enter_transpose_cfg_block();
        // The face moves write SrcA/SrcB, which hardware arbitration does not gate: hold the math
        // class until both banks are math-owned and their in-flight consumers have drained.
        TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH | p_stall::WAIT_SFPU | p_stall::SRCA_VLD | p_stall::SRCB_VLD);
        transpose_N_faces</*N*/ row_scale_factor * 2, /*fused=*/true, /*indices_offset=*/256, /*manage_outer_cfg=*/false>();

        // ── stride-2 + sort_16_alt build phase ─────────────────────────
        //
        // Body is `load(8) + sort_16_alt(18) + store(8)` = 34 instr.
        // Doesn't fit in one 32-slot replay window; we split on the two
        // SFPTRANSPs inside sort_16_alt and let the 5-slot MOP template
        // emit them from A1 / A3. Iter 0 is the recording itself (Exec
        // mode); iters 1..n_iters-1 collapse to a single TTI_MOP issue.
        topk_rebuild_build2048_mop_config();
        load_replay_buf<Exec>(
            0,
            16,
            [dir]
            {
                load16_rows_x2<2>();
                bitonic_sort_len_16_alt_swaps<true>(dir);
            });
        TTI_SFPTRANSP(0, 0, 0, 0);
        load_replay_buf<Exec>(16, 8, [dir] { bitonic_sort_len_16_alt_swaps<true>(dir); });
        TTI_SFPTRANSP(0, 0, 0, 0);
        load_replay_buf<Exec>(24, 8, [] { store16_rows_x2<2, 16>(); });
        ckernel_unpack_template::run(n_iters_stride2 - 1);

        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
        transpose_N_faces</*N*/ row_scale_factor * 2, /*fused=*/true, /*indices_offset=*/256, /*manage_outer_cfg=*/false>();
        leave_transpose_cfg_block();

        // Per-col post-transpose work = sub-B (stride-32 pair, K>=1024) +
        // sub-C (stride-16 sort_32 × rsf), folded into `canonical_big_block_with_replay`
        // exactly as the K=2048 fast path does it (with sub-A disabled
        // for rsf<4 via `if constexpr`).
        for (int col = 0; col < 2; col++)
        {
            canonical_big_block_with_replay<row_scale_factor>(dir);
            set_dst_write_addr_offset(tile_offset + (col ? 0 : 2));
        }

        // The rebuild MOP template clobbered the merge MOP setup; put it
        // back so the next `_topk_xl_merge_` finds the programming
        // `_topk_xl_init_` left.
        topk_mop_config<true>();
    }
    else
    {
        constexpr int indices_offset = num_tiles_per_sequence * 64;
        enter_transpose_cfg_block();
        // The face moves write SrcA/SrcB, which hardware arbitration does not gate: hold the math
        // class until both banks are math-owned and their in-flight consumers have drained.
        TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH | p_stall::WAIT_SFPU | p_stall::SRCA_VLD | p_stall::SRCB_VLD);
        transpose_N_faces</*N*/ row_scale_factor * 2, fused, indices_offset, /*manage_outer_cfg=*/false>();

        // ── stride-8 + sort_16_alt build phase (both columns) ──────────
        //
        // Body is `load8_unfused(8) + sort_16_alt<false>(10) + store8_unfused(8)`
        // = 26 instructions. `sort_16_alt<false>` emits only 8 SFPSWAPs
        // (values only — indices ride along via the parallel DST region
        // at `indices_offset`) plus its two SFPTRANSPs, so the body fits
        // in the 32-slot replay window. We still keep the K=2048 fast
        // path's load / store split into [0..7] / [8..15] with the
        // direction-dependent sort_16_alt inline, so the per-col stride
        // phases below can re-record [0..15] for their own load / store
        // bodies. Both cols fire from the same recording.
        load_replay_buf<Exec>(0, 8, [] { load8_rows_x2_unfused<indices_offset, 8>(); });
        bitonic_sort_len_16_alt<fused>(dir);
        load_replay_buf<Exec>(8, 8, [] { store8_rows_x2_unfused<indices_offset, 8, 16>(); });
        for (int i = 1; i < n_iters_stride2; i++)
        {
            lltt::replay(0, 8);
            bitonic_sort_len_16_alt<fused>(dir);
            lltt::replay(8, 8);
        }
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
        set_dst_write_addr_offset(tile_offset + 2);
        for (int i = 0; i < n_iters_stride2; i++)
        {
            lltt::replay(0, 8);
            bitonic_sort_len_16_alt<fused>(dir);
            lltt::replay(8, 8);
        }
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
        set_dst_write_addr_offset(tile_offset + 0);

        transpose_N_faces</*N*/ row_scale_factor * 2, fused, indices_offset, /*manage_outer_cfg=*/false>();
        leave_transpose_cfg_block();

#if TOPK_XL_UNFUSED_MACRO
        // Install the direction's InstructionTemplates once for the stride-32
        // and stride-16 phases below (2 backdoor writes; Sequence/Misc were
        // programmed by `_topk_xl_init_<K, false>`).
        if (dir)
        {
            topk_xl_unfused_macro::program_templates<true>();
        }
        else
        {
            topk_xl_unfused_macro::program_templates<false>();
        }
#endif
        for (int col = 0; col < 2; col++)
        {
            // The inner loop counts here mirror `row_scale_factor` exactly
            // like the fused branch above. PR #567 ported these from the
            // K=2048 optimized unfused rebuild verbatim (hardcoded 2 / 4 / 8)
            // and never K-scaled them. That was harmless until the kernel
            // actually started taking the unfused path for K=1024 (the
            // (K=1024, cores=64) regression), at which point the rebuild
            // walked off the end of the 1-tile sequence with garbage
            // load/store pointers and the final output came back all zeros.
            //
            // Sanity check: for K=2048 (where this branch is not used today
            // because `_topk_xl_rebuild_` short-circuits to the optimized
            // body) the scaled counts evaluate to 2 / 4 / 8 — identical to
            // the previous hardcoded values, so dispatch behaviour is
            // unchanged in that regime.
            //
            // Each stride-N pair re-records its load / store body fresh
            // because `group_2_offset` is baked into the SFPLOAD/SFPSTORE
            // immediates. Recording is `<Exec>` so iter 0 doubles as the
            // first inline iteration.
            if constexpr (K >= 1024)
            {
#if TOPK_XL_UNFUSED_MACRO
                // ── stride-32 — 16-slot macro body. The recorded body
                // carries the ADDR_MOD_4 (+8) tail; the last body of each
                // outer iter replays [0, 15) and emits the ADDR_MOD_3
                // (+40) fold tail, preserving the shipping stride walk.
                topk_xl_unfused_macro::record_ce_full<indices_offset, 32, 8>(dir);
                for (int i = 0; i < (row_scale_factor >> 1); i++)
                {
                    if (!(i == 0))
                    {
                        lltt::replay(0, 16);
                    }
                    lltt::replay(0, 16);
                    lltt::replay(0, 16);
                    lltt::replay(0, 15);
                    topk_xl_unfused_macro::ce_tail<indices_offset, 32, 40>();
                }
                TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
#else
                // ── stride-32 ─────────────────────────────────────────
                // Four sort_k pairs per outer iter. The last pair folds
                // its trailing `INCRWC(+8)` into the LREG7 store via
                // ADDR_MOD_3 (+40 = +32 + +8); the first three pairs
                // keep ADDR_MOD_4 (+8). Saves one math-thread issue per
                // outer iter compared to PR #567's `store<32,32> + INCRWC`.
                load_replay_buf<Exec>(0, 8, [] { load8_rows_x2_unfused<indices_offset, 32>(); });
                bitonic_sort_len_k<fused>(dir);
                load_replay_buf<Exec>(8, 8, [] { store8_rows_x2_unfused<indices_offset, 32, 8>(); });
                for (int i = 0; i < (row_scale_factor >> 1); i++)
                {
                    if (!(i == 0))
                    {
                        lltt::replay(0, 8);
                        bitonic_sort_len_k<fused>(dir);
                        lltt::replay(8, 8);
                    }
                    lltt::replay(0, 8);
                    bitonic_sort_len_k<fused>(dir);
                    lltt::replay(8, 8);
                    lltt::replay(0, 8);
                    bitonic_sort_len_k<fused>(dir);
                    lltt::replay(8, 8);
                    // Last sort_k of the outer iter: fold +8 into the LREG7 store.
                    load8_rows_x2_unfused<indices_offset, 32>();
                    bitonic_sort_len_k<fused>(dir);
                    store8_rows_x2_unfused<indices_offset, 32, 40 /* inc_dst_addr */>();
                }
                TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
#endif // TOPK_XL_UNFUSED_MACRO
            }

#if TOPK_XL_UNFUSED_MACRO
            // ── stride-16 — 16-slot macro body; every second body replays
            // [0, 15) and emits the ADDR_MOD_2 (+24) fold tail.
            topk_xl_unfused_macro::record_ce_full<indices_offset, 16, 8>(dir);
            lltt::replay(0, 15);
            topk_xl_unfused_macro::ce_tail<indices_offset, 16, 24>();
            for (int i = 1; i < row_scale_factor; i++)
            {
                lltt::replay(0, 16);
                lltt::replay(0, 15);
                topk_xl_unfused_macro::ce_tail<indices_offset, 16, 24>();
            }
            TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
#else
            // ── stride-16 ─────────────────────────────────────────────
            // Two sort_k iters per outer iter. The first uses ADDR_MOD_4
            // (+8); the second folds its trailing +8 INCRWC into the
            // LREG7 store via ADDR_MOD_2 (+24 = +16 + +8). Replay buffer
            // records the load / store bodies fresh because the offset
            // differs from the stride-32 phase.
            load_replay_buf<Exec>(0, 8, [] { load8_rows_x2_unfused<indices_offset, 16>(); });
            bitonic_sort_len_k<fused>(dir);
            load_replay_buf<Exec>(8, 8, [] { store8_rows_x2_unfused<indices_offset, 16, 8>(); });
            // Iter 0 already executed via the recording. Trailing pair (with the
            // ADDR_MOD_2 fold) for iter 0:
            load8_rows_x2_unfused<indices_offset, 16>();
            bitonic_sort_len_k<fused>(dir);
            store8_rows_x2_unfused<indices_offset, 16, 24 /* inc_dst_addr */>();
            for (int i = 1; i < row_scale_factor; i++)
            {
                lltt::replay(0, 8);
                bitonic_sort_len_k<fused>(dir);
                lltt::replay(8, 8);
                load8_rows_x2_unfused<indices_offset, 16>();
                bitonic_sort_len_k<fused>(dir);
                store8_rows_x2_unfused<indices_offset, 16, 24 /* inc_dst_addr */>();
            }
            TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
#endif // TOPK_XL_UNFUSED_MACRO

            // ── stride-8 + sort_16_alt ────────────────────────────────
            // Clean N-iter replay (no LREG7 fold needed; the store's
            // ADDR_MOD_5 (+16) already lands on the right boundary).
            load_replay_buf<Exec>(0, 8, [] { load8_rows_x2_unfused<indices_offset, 8>(); });
            bitonic_sort_len_16_alt<fused>(dir);
            load_replay_buf<Exec>(8, 8, [] { store8_rows_x2_unfused<indices_offset, 8, 16>(); });
            for (int i = 1; i < n_iters_stride2; i++)
            {
                lltt::replay(0, 8);
                bitonic_sort_len_16_alt<fused>(dir);
                lltt::replay(8, 8);
            }
            TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);

            set_dst_write_addr_offset(tile_offset + (col ? 0 : 2));
        }

        // No MOP-Expander reprogramming happened on the unfused path — the
        // stride-8 build phase above just uses a plain replay window, so
        // the merge MOP config from `_topk_xl_init_` is still live and we
        // don't need to call `topk_mop_config<fused>()` here.
    }

    // Clear srcA and srcB valids — needed for DST transpose.
    TTI_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, p_setrwc::SET_ABD);
}

/**
 * Every 64 row column must already be bitonic. Needs _topk_xl_init_<1024, true> and the fused macros of the
 * _topk_xl_merge_<1024, true> run just before it, with no unfused phase between: it does not program them. It
 * overwrites replay slots [0, 16) and issues no CLR_AB, so it must not consume the SrcB dummy valid of _topk_xl_rebuild_.
 */
template <std::uint32_t K>
inline void _topk_xl_rebuild_columns_(const std::uint32_t dst_index, const bool ascending)
{
    static_assert(K == 1024, "K must be 1024: the column rebuild sorts the 64 row columns of one tile");
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    const std::uint32_t tile_offset = dst_index << DstTileSizeLog2[DstTileShape::Tile32x32];
    for (int col = 0; col < 2; col++)
    {
        canonical_big_block_with_replay<2>(ascending);
        set_dst_write_addr_offset(tile_offset + (col ? 0 : 2));
    }
}

// =============================================================================
//  Index injection / extraction
// =============================================================================
//
// These two pairs are what make the "fused" representation work:
//   * `add_lsb_indices`   : write each element's global index into the low
//                           16 bits of its DST word, just after the input
//                           tiles have been copied in.
//   * `remove_msb_values` : strip the high 16 bits (the value bits) at the
//                           end, leaving only the index in each DST word so
//                           the caller can pack the indices to output.

// Programs the ADDR_MODs used by `_topk_xl_add_lsb_indices_`. Reuses
// ADDR_MOD_4 for a +16 advance — the other ADDR_MOD_4 user is the unfused
// topk path, but `distributed_topk` runs fused, so the reuse is safe.
inline void _topk_xl_add_lsb_indices_init_()
{
    // ADDR_MOD_6 — +4 (one element).
    addr_mod_t {
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 4},
    }
        .set(ADDR_MOD_6);

    // ADDR_MOD_4 — +16. Lets the "skip a face pair" no-op SFPLOAD between
    // outer iters collapse from two issues (each +8) into a single +16
    // issue, saving 4 SFPU cycles per query on the final core.
    addr_mod_t {
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 16},
    }
        .set(ADDR_MOD_4);
}

// Builds the per-element global index in LREG0..LREG3 and ORs it into the
// low 16 bits of each fused payload in the first two DST tiles.
//
// The 16-bit index layout is:
//
//   bits [15:11] — core_id (5 bits, up to 32 cores)
//   bits [10: 5] — row    (6 bits, derived from the tile id)
//   bits [ 4: 0] — within-row column (5 bits, lane id)
//
// After this routine each DST word reads as `[ bf16 value | u16 index ]`.
// `row_major` (default false) selects the within-chunk index ordering. The
// default numbers the two [32, 32] tiles as a 64-row x 32-col grid in
// COLUMN-MAJOR order: index(tile, row, col) = col*64 + tile*32 + row. Set
// `row_major = true` for a plain ROW-MAJOR order: index = tile*1024 + row*32 + col.
template <std::uint32_t K, std::uint32_t core_id, bool row_major = false>
inline void _topk_xl_add_lsb_indices_()
{
    static_assert(K == 512 || K == 1024 || K == 2048, "K must be 512, 1024, or 2048");

    if constexpr (row_major)
    {
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);

        // Tile ID into LREG0 (across the 32 lanes: 0, 2, 4, ..., 60, 62).
        TTI_SFPMOV(0, p_sfpu::LTILEID, p_sfpu::LREG0, 0);

        // Load core_id and place it in bits [15:11] of every lane.
        TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_USHORT, core_id);
        TTI_SFPSHFT(11, 0, p_sfpu::LREG1, 1);
        TTI_SFPIADD(0, p_sfpu::LREG1, p_sfpu::LREG0, sfpi::SFPIADD_MOD1_ARG_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE);

        // LREG1 = LREG0 + 1, LREG2 = LREG0 + 256, LREG3 = LREG0 + 257 — give the
        // four index variants we need across the four-row LREG block.
        TTI_SFPIADD(1, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPIADD(256, p_sfpu::LREG0, p_sfpu::LREG2, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPIADD(257, p_sfpu::LREG0, p_sfpu::LREG3, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);

        // ── OR the precomputed indices into the low 16 bits of every DST word.
        // Same 16-slot record/replay shape as the column-major body below.
        load_replay_buf<Exec>(
            0,
            16,
            []
            {
                TTI_SFPLOAD(p_sfpu::LREG4, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
                TTI_SFPLOAD(p_sfpu::LREG5, InstrModLoadStore::INT32, ADDR_MOD_7, 2);
                TTI_SFPLOAD(p_sfpu::LREG6, InstrModLoadStore::INT32, ADDR_MOD_7, 16 + 0);
                TTI_SFPLOAD(p_sfpu::LREG7, InstrModLoadStore::INT32, ADDR_MOD_7, 16 + 2);

                TTI_SFPOR(0, p_sfpu::LREG0, p_sfpu::LREG4, 0);
                TTI_SFPOR(0, p_sfpu::LREG1, p_sfpu::LREG5, 0);
                TTI_SFPOR(0, p_sfpu::LREG2, p_sfpu::LREG6, 0);
                TTI_SFPOR(0, p_sfpu::LREG3, p_sfpu::LREG7, 0);

                TTI_SFPIADD(64, p_sfpu::LREG0, p_sfpu::LREG0, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
                TTI_SFPIADD(64, p_sfpu::LREG1, p_sfpu::LREG1, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
                TTI_SFPIADD(64, p_sfpu::LREG2, p_sfpu::LREG2, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
                TTI_SFPIADD(64, p_sfpu::LREG3, p_sfpu::LREG3, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);

                TTI_SFPSTORE(p_sfpu::LREG4, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
                TTI_SFPSTORE(p_sfpu::LREG5, InstrModLoadStore::INT32, ADDR_MOD_7, 2);
                TTI_SFPSTORE(p_sfpu::LREG6, InstrModLoadStore::INT32, ADDR_MOD_7, 16 + 0);
                TTI_SFPSTORE(p_sfpu::LREG7, InstrModLoadStore::INT32, ADDR_MOD_6, 16 + 2);
            });

        for (int i = 1; i < 4; i++)
        {
            lltt::replay(0, 16);
        }

        // Outer loop over the remaining face-pairs, same shape as the
        // column-major body below; the row-major index advance between
        // face-pairs is +256 (tile*1024 spans two 512-element face-pairs).
        constexpr int row_scale_factor = K == 512 ? 1 : K == 1024 ? 2 : 4;
        for (int j = 1; j < row_scale_factor; j++)
        {
            TTI_SFPIADD(256, p_sfpu::LREG0, p_sfpu::LREG0, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
            TTI_SFPIADD(256, p_sfpu::LREG1, p_sfpu::LREG1, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
            TTI_SFPIADD(256, p_sfpu::LREG2, p_sfpu::LREG2, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
            TTI_SFPIADD(256, p_sfpu::LREG3, p_sfpu::LREG3, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
            TTI_SFPLOAD(topk_xl_blaze_compat ? p_sfpu::LREG4 : p_sfpu::LCONST_0, InstrModLoadStore::INT32, ADDR_MOD_4, 0);

            for (int i = 0; i < 4; i++)
            {
                lltt::replay(0, 16);
            }
        }
        return;
    }

    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);

    // Tile ID into LREG0 (across the 32 lanes: 0, 2, 4, ..., 60, 62).
    TTI_SFPMOV(0, p_sfpu::LTILEID, p_sfpu::LREG0, 0);

    // LREG1 = LREG0 + 1, LREG2 = LREG0 + 16, LREG3 = LREG0 + 17 — give the
    // four index variants we need across the four-row LREG block.
    TTI_SFPIADD(1, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
    TTI_SFPIADD(16, p_sfpu::LREG0, p_sfpu::LREG2, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
    TTI_SFPIADD(17, p_sfpu::LREG0, p_sfpu::LREG3, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);

    TTI_SFPTRANSP(0, 0, 0, 0);

    // Multiply by 64 (one row per 64 lanes), so per-column start values are
    // (0, 64, 128, 192, ..., 1920, 1984).
    // NOTE: SFPSHFT_MOD1_SHIFT_IMM in sfpi is buggy — passing 1 as the imm
    // arg is the documented workaround.
    TTI_SFPSHFT(6, 0, p_sfpu::LREG0, 1);

    // Load core_id and place it in bits [15:11] of every lane.
    TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_USHORT, core_id);
    TTI_SFPSHFT(11, 0, p_sfpu::LREG1, 1);

    // Merge core_id into LREG0, then propagate to LREG1..3 with the same
    // +1 / +16 / +17 offsets so all four LREGs hold their final 16-bit
    // index values.
    TTI_SFPIADD(0, p_sfpu::LREG1, p_sfpu::LREG0, sfpi::SFPIADD_MOD1_ARG_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE);
    TTI_SFPIADD(1, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
    TTI_SFPIADD(2, p_sfpu::LREG0, p_sfpu::LREG2, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
    TTI_SFPIADD(3, p_sfpu::LREG0, p_sfpu::LREG3, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);

    TTI_SFPTRANSP(0, 0, 0, 0);

    // ── OR the precomputed indices into the low 16 bits of every DST word.
    // The body (12 instructions: 4 loads + 4 ORs + 4 stores + 4 IADDs) is
    // recorded into replay slots [0..15] once and replayed for the
    // remaining iters.
    load_replay_buf<Exec>(
        0,
        16,
        []
        {
            TTI_SFPLOAD(p_sfpu::LREG4, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
            TTI_SFPLOAD(p_sfpu::LREG5, InstrModLoadStore::INT32, ADDR_MOD_7, 2);
            TTI_SFPLOAD(p_sfpu::LREG6, InstrModLoadStore::INT32, ADDR_MOD_7, 16 + 0);
            TTI_SFPLOAD(p_sfpu::LREG7, InstrModLoadStore::INT32, ADDR_MOD_7, 16 + 2);

            TTI_SFPOR(0, p_sfpu::LREG0, p_sfpu::LREG4, 0);
            TTI_SFPOR(0, p_sfpu::LREG1, p_sfpu::LREG5, 0);
            TTI_SFPOR(0, p_sfpu::LREG2, p_sfpu::LREG6, 0);
            TTI_SFPOR(0, p_sfpu::LREG3, p_sfpu::LREG7, 0);

            TTI_SFPIADD(4, p_sfpu::LREG0, p_sfpu::LREG0, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
            TTI_SFPIADD(4, p_sfpu::LREG1, p_sfpu::LREG1, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
            TTI_SFPIADD(4, p_sfpu::LREG2, p_sfpu::LREG2, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
            TTI_SFPIADD(4, p_sfpu::LREG3, p_sfpu::LREG3, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);

            TTI_SFPSTORE(p_sfpu::LREG4, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
            TTI_SFPSTORE(p_sfpu::LREG5, InstrModLoadStore::INT32, ADDR_MOD_7, 2);
            TTI_SFPSTORE(p_sfpu::LREG6, InstrModLoadStore::INT32, ADDR_MOD_7, 16 + 0);
            TTI_SFPSTORE(p_sfpu::LREG7, InstrModLoadStore::INT32, ADDR_MOD_6, 16 + 2);
        });

    for (int i = 1; i < 4; i++)
    {
        lltt::replay(0, 16);
    }

    // Outer loop over the remaining face-pairs. We hoist the
    // "skip-a-face-pair" SFPLOAD to the prologue of each subsequent outer
    // iter so the trailing iter doesn't pay for it: the next caller
    // (`_topk_xl_local_sort_`) starts with TTI_SETRWC(SET_D), which would
    // clobber RWC anyway.
    //
    // Using ADDR_MOD_4 (+16) collapses what would otherwise be two +8
    // SFPLOADs into a single issue.
    //
    // Iteration count is K-derived:
    //   K=512  → 1 face-pair total (just the initial recording above); no
    //            extra outer iters needed.
    //   K=1024 → 2 face-pairs total → 1 extra outer iter here.
    //   K=2048 → 4 face-pairs total → 3 extra outer iters here.
    constexpr int row_scale_factor = K == 512 ? 1 : K == 1024 ? 2 : 4;
    for (int j = 1; j < row_scale_factor; j++)
    {
        TTI_SFPLOAD(topk_xl_blaze_compat ? p_sfpu::LREG4 : p_sfpu::LCONST_0, InstrModLoadStore::INT32, ADDR_MOD_4, 0);

        for (int i = 0; i < 4; i++)
        {
            lltt::replay(0, 16);
        }
    }
}

// Runtime-chunk-id variant of `_topk_xl_add_lsb_indices_`: identical body,
// but the 5-bit id in bits [15:11] comes from a RUNTIME argument (composed
// via TT_SFPLOADI) instead of the template parameter — one stamp
// instantiation serves every chunk of a fused end-to-end row. KEEP IN SYNC
// with the template variant above; the ONLY difference is the id load.
template <std::uint32_t K, std::uint8_t advance_mod = ADDR_MOD_6>
inline void _topk_xl_add_lsb_indices_rt_(const std::uint32_t chunk_id)
{
    static_assert(K == 512 || K == 1024 || K == 2048, "K must be 512, 1024, or 2048");
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);

    TTI_SFPMOV(0, p_sfpu::LTILEID, p_sfpu::LREG0, 0);

    TTI_SFPIADD(1, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
    TTI_SFPIADD(16, p_sfpu::LREG0, p_sfpu::LREG2, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
    TTI_SFPIADD(17, p_sfpu::LREG0, p_sfpu::LREG3, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);

    TTI_SFPTRANSP(0, 0, 0, 0);

    TTI_SFPSHFT(6, 0, p_sfpu::LREG0, 1);

    // Load chunk_id (runtime) and place it in bits [15:11] of every lane.
    // Masked to the 5-bit field at composition: an out-of-contract id can
    // only wrap within the index field, never spill into the BF16 value
    // half (the mask is RISC-side arithmetic on the composed immediate —
    // zero SFPU cost).
    TT_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_USHORT, chunk_id & 0x1Fu);
    TTI_SFPSHFT(11, 0, p_sfpu::LREG1, 1);

    TTI_SFPIADD(0, p_sfpu::LREG1, p_sfpu::LREG0, sfpi::SFPIADD_MOD1_ARG_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE);
    TTI_SFPIADD(1, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
    TTI_SFPIADD(2, p_sfpu::LREG0, p_sfpu::LREG2, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
    TTI_SFPIADD(3, p_sfpu::LREG0, p_sfpu::LREG3, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);

    TTI_SFPTRANSP(0, 0, 0, 0);

    load_replay_buf<Exec>(
        0,
        16,
        []
        {
            TTI_SFPLOAD(p_sfpu::LREG4, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
            TTI_SFPLOAD(p_sfpu::LREG5, InstrModLoadStore::INT32, ADDR_MOD_7, 2);
            TTI_SFPLOAD(p_sfpu::LREG6, InstrModLoadStore::INT32, ADDR_MOD_7, 16 + 0);
            TTI_SFPLOAD(p_sfpu::LREG7, InstrModLoadStore::INT32, ADDR_MOD_7, 16 + 2);

            TTI_SFPOR(0, p_sfpu::LREG0, p_sfpu::LREG4, 0);
            TTI_SFPOR(0, p_sfpu::LREG1, p_sfpu::LREG5, 0);
            TTI_SFPOR(0, p_sfpu::LREG2, p_sfpu::LREG6, 0);
            TTI_SFPOR(0, p_sfpu::LREG3, p_sfpu::LREG7, 0);

            TTI_SFPIADD(4, p_sfpu::LREG0, p_sfpu::LREG0, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
            TTI_SFPIADD(4, p_sfpu::LREG1, p_sfpu::LREG1, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
            TTI_SFPIADD(4, p_sfpu::LREG2, p_sfpu::LREG2, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
            TTI_SFPIADD(4, p_sfpu::LREG3, p_sfpu::LREG3, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);

            TTI_SFPSTORE(p_sfpu::LREG4, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
            TTI_SFPSTORE(p_sfpu::LREG5, InstrModLoadStore::INT32, ADDR_MOD_7, 2);
            TTI_SFPSTORE(p_sfpu::LREG6, InstrModLoadStore::INT32, ADDR_MOD_7, 16 + 0);
            TTI_SFPSTORE(p_sfpu::LREG7, InstrModLoadStore::INT32, advance_mod, 16 + 2);
        });

    for (int i = 1; i < 4; i++)
    {
        lltt::replay(0, 16);
    }

    constexpr int row_scale_factor = K == 512 ? 1 : K == 1024 ? 2 : 4;
    for (int j = 1; j < row_scale_factor; j++)
    {
        TTI_SFPLOAD(p_sfpu::LCONST_0, InstrModLoadStore::INT32, ADDR_MOD_4, 0);

        for (int i = 0; i < 4; i++)
        {
            lltt::replay(0, 16);
        }
    }
}

// =============================================================================
//  Post-reduction PACK-thread phases (`remove_msb_values`, `separate_indices`)
// =============================================================================
//
// These two helpers run AFTER all merge/rebuild work has finished, so they
// are free to reprogram ADDR_MODs without disturbing the bitonic hot path.
// To keep that contract explicit they touch ADDR_MOD_0 (which the bitonic
// init never programs) rather than reusing a slot that the +24 / +40 / +48
// folds depend on.
//
// `remove_msb_values` runs on the PACK thread (TRISC2): the >64K (extended
// 256K) flow needs to pack values out first, then overwrite the value half
// of each DST word with zero, then pack out indices.

// Program ADDR_MOD_0 with a +2 increment: the two Dest rows of an SFPU
// load/store. Used by both `remove_msb_values` and `separate_indices`,
// which both walk the K-element region 32 datums at a time. Also sets
// ADDR_MOD_7 (zero advance) for the load part of the sequence.
inline void _topk_xl_remove_msb_values_init_()
{
    // ADDR_MOD_0, +2 (one group of 32 lanes). Not programmed by
    // `_topk_xl_init_`, so this never collides with the unfused +24
    // fold living in ADDR_MOD_2.
    addr_mod_t {
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 2},
    }
        .set(ADDR_MOD_0);

    if constexpr (!topk_xl_blaze_compat)
    {
        // ADDR_MOD_7 with zero advance for the SFPLOAD.
        addr_mod_t {
            .srca = {.incr = 0},
            .srcb = {.incr = 0},
            .dest = {.incr = 0},
        }
            .set(ADDR_MOD_7);
    }
}

// Store zero into the hi16 half of every DST word in the K-sized region.
// Runs on PACK (TRISC2): on the extended 256K path the value half has
// already been packed out by the time we get here, so blanking the hi16
// half leaves clean indices in DST ready for the second pack.
//
// K=2048 → 64 iters; K=1024 → 32 iters; K=512 → 16 iters, 32 lanes each.
template <std::uint32_t K, DstSync Dst>
inline void _topk_xl_remove_msb_values_()
{
    static_assert(K == 512 || K == 1024 || K == 2048, "K must be 512, 1024, or 2048");

    constexpr int row_scale_factor = K == 512 ? 1 : K == 1024 ? 2 : 4;
    if constexpr (topk_xl_blaze_compat)
    {
        // Caller must quiesce MATH and retain ADDR_MOD_7 = zero advance while
        // PACK owns LREG0 and replay slots [0, 3). SyncHalf alone is insufficient.
        load_replay_buf<Exec>(
            0,
            3,
            []
            {
                TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
                TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, 0);
                TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_0, 0);
            });
        for (int i = 1; i < row_scale_factor * 16; i++)
        {
            lltt::replay(0, 3);
        }
    }
    else
    {
        // The loop below holds a value in LREG0 across instructions while running on
        // PACK, and MATH does SFPU work itself, so this is only safe under SyncFull.
        static_assert(Dst == DstSync::SyncFull, "_topk_xl_remove_msb_values_ needs MATH quiesced: SyncFull only");

        // Drain any SFPU work still in flight before touching LREG0.
        TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::WAIT_SFPU);

        for (int i = 0; i < row_scale_factor * 16; i++)
        {
            TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);  // fused [value|index]
            TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, 0);            // clear hi16, keep the index
            TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_0, 0); // [0|index], advance one group
        }

        // Hold the packer until those stores drain.
        TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU);
    }
}

// In addition to programming ADDR_MOD_0, this also stashes the runtime
// `group_id_bit_shift` into LREG12 so that `_topk_xl_separate_indices_`
// can SFPSHFT the (template-static) `group_id` by it at body issue time.
inline void _topk_xl_separate_indices_init_(std::uint32_t group_id_bit_shift)
{
    addr_mod_t {
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 2},
    }
        .set(ADDR_MOD_0);

    // Save the runtime group_id bit shift into a programmable SFPU constant
    // register (LREG12), so _topk_xl_separate_indices_ can SFPSHFT by it.
    _sfpu_load_config32_(p_sfpu::LREG12, /*upper16=*/0, /*lower16=*/group_id_bit_shift);
}

// ============================================================================
// TOPK_LARGE_INDICES ADDITION: row-major UINT32 index split support
// ============================================================================
//
// The base `_topk_xl_separate_indices_` helper keeps the low-16 index field as a
// tile/SFPU coordinate. This TTNN op needs public row-major UINT32 indices, so
// the helpers in this block decode that coordinate to a within-row position,
// track the input chunk base, and write the result into the existing unfused
// INT32 index region consumed by merge/rebuild.
//
inline void _topk_xl_separate_indices_row_major_init_(std::uint32_t chunk_base)
{
    addr_mod_t {
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 2},
    }
        .set(ADDR_MOD_0);

    _sfpu_load_config32_(p_sfpu::LREG12, /*upper16=*/(chunk_base >> 16) & 0xFFFF, /*lower16=*/chunk_base & 0xFFFF);
    _sfpu_load_config32_(p_sfpu::LREG13, /*upper16=*/0, /*lower16=*/0x000F);
    _sfpu_load_config32_(p_sfpu::LREG14, /*upper16=*/0, /*lower16=*/0x0001);
}

template <std::uint32_t chunk_base_upper16>
inline void _topk_xl_separate_indices_row_major_init_upper_(std::uint32_t chunk_base_low16)
{
    addr_mod_t {
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 2},
    }
        .set(ADDR_MOD_0);

    _sfpu_load_config32_(p_sfpu::LREG12, /*upper16=*/chunk_base_upper16, /*lower16=*/chunk_base_low16 & 0xFFFF);
    _sfpu_load_config32_(p_sfpu::LREG13, /*upper16=*/0, /*lower16=*/0x000F);
    _sfpu_load_config32_(p_sfpu::LREG14, /*upper16=*/0, /*lower16=*/0x0001);
}

template <std::uint32_t chunk_base_upper16, std::uint32_t chunk_base_lower16>
inline void _topk_xl_separate_indices_row_major_init_static_()
{
    addr_mod_t {
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 2},
    }
        .set(ADDR_MOD_0);

    _sfpu_load_config32_(p_sfpu::LREG12, /*upper16=*/chunk_base_upper16, /*lower16=*/chunk_base_lower16);
    _sfpu_load_config32_(p_sfpu::LREG13, /*upper16=*/0, /*lower16=*/0x000F);
    _sfpu_load_config32_(p_sfpu::LREG14, /*upper16=*/0, /*lower16=*/0x0001);
}

inline void _topk_xl_separate_indices_row_major_reinit_()
{
    addr_mod_t {
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 2},
    }
        .set(ADDR_MOD_0);
}

template <std::uint32_t K>
inline void _topk_xl_separate_indices_row_major_advance_chunk_base_()
{
    static_assert(K == 512 || K == 1024 || K == 2048, "K must be 512, 1024, or 2048");
    TTI_SFPMOV(0, p_sfpu::LREG12, p_sfpu::LREG0, 0);
    TTI_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_USHORT, K);
    TTI_SFPIADD(0, p_sfpu::LREG2, p_sfpu::LREG0, 4);
    TTI_SFPCONFIG(0, p_sfpu::LREG12, 0);
}

// In:
//   LREG0 raw low bits: [col bits at 10:6 | tile bit at 5 | row bits at 4:0]
// Out:
//   LREG0: row-major within-chunk index.
//
// K=1024 ignores raw bit 5. K=2048 maps raw bit 5 to row-major bit 10.
template <std::uint32_t K>
inline void _topk_xl_decode_row_major_index_()
{
    static_assert(K == 512 || K == 1024 || K == 2048, "K must be 512, 1024, or 2048");

    // part0 = col_low4: ((raw >> 6) & 0xf)
    TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG2, 0);
    TTI_SFPSHFT((-6) & 0xFFF, p_sfpu::LREG2, p_sfpu::LREG2, 1);
    TTI_SFPAND(0, p_sfpu::LREG13, p_sfpu::LREG2, 0);

    // part1 = row_low4 << 4
    TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG3, 0);
    TTI_SFPAND(0, p_sfpu::LREG13, p_sfpu::LREG3, 0);
    TTI_SFPSHFT(4, p_sfpu::LREG3, p_sfpu::LREG3, 1);
    TTI_SFPOR(0, p_sfpu::LREG3, p_sfpu::LREG2, 0);

    // part2 = col_hi << 8
    TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG3, 0);
    TTI_SFPSHFT((-10) & 0xFFF, p_sfpu::LREG3, p_sfpu::LREG3, 1);
    TTI_SFPAND(0, p_sfpu::LREG14, p_sfpu::LREG3, 0);
    TTI_SFPSHFT(8, p_sfpu::LREG3, p_sfpu::LREG3, 1);
    TTI_SFPOR(0, p_sfpu::LREG3, p_sfpu::LREG2, 0);

    // part3 = row_hi << 9
    TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG3, 0);
    TTI_SFPSHFT((-4) & 0xFFF, p_sfpu::LREG3, p_sfpu::LREG3, 1);
    TTI_SFPAND(0, p_sfpu::LREG14, p_sfpu::LREG3, 0);
    TTI_SFPSHFT(9, p_sfpu::LREG3, p_sfpu::LREG3, 1);
    TTI_SFPOR(0, p_sfpu::LREG3, p_sfpu::LREG2, 0);

    if constexpr (K == 2048)
    {
        // part4 = tile_in_sequence << 10
        TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG3, 0);
        TTI_SFPSHFT((-5) & 0xFFF, p_sfpu::LREG3, p_sfpu::LREG3, 1);
        TTI_SFPAND(0, p_sfpu::LREG14, p_sfpu::LREG3, 0);
        TTI_SFPSHFT(10, p_sfpu::LREG3, p_sfpu::LREG3, 1);
        TTI_SFPOR(0, p_sfpu::LREG3, p_sfpu::LREG2, 0);
    }

    TTI_SFPMOV(0, p_sfpu::LREG2, p_sfpu::LREG0, 0);
}

template <std::uint32_t K>
inline void _topk_xl_separate_indices_row_major_()
{
    static_assert(K == 512 || K == 1024 || K == 2048, "K must be 512, 1024, or 2048");
    constexpr int row_scale_factor       = K == 512 ? 1 : K == 1024 ? 2 : 4;
    constexpr int num_tiles_per_sequence = K == 512 ? 1 : K == 1024 ? 1 : 2;
    constexpr int indices_offset         = num_tiles_per_sequence * 64;

    for (int i = 0; i < row_scale_factor * 16; i++)
    {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);

        // Value region: keep BF16 value high half and clear low half.
        TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
        TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_LOWER, 0);

        // Index region: clear high half, decode low tile coordinate, OR chunk base.
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, 0);
        _topk_xl_decode_row_major_index_<K>();
        TTI_SFPOR(0, p_sfpu::LREG12, p_sfpu::LREG0, 0);

        TTI_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_0, indices_offset);
    }
}

// Fused end-to-end variant: like `_topk_xl_separate_indices_row_major_init_`,
// but LREG12 carries the chunk-id FIELD MASK (bits [15:11]) instead of a
// chunk base — the global index is recovered from the stamp itself, so no
// per-chunk base bookkeeping exists at all.
inline void _topk_xl_separate_indices_row_major_global_init_()
{
    addr_mod_t {
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 2},
    }
        .set(ADDR_MOD_0);

    _sfpu_load_config32_(p_sfpu::LREG12, /*upper16=*/0, /*lower16=*/0xF800);
    _sfpu_load_config32_(p_sfpu::LREG13, /*upper16=*/0, /*lower16=*/0x000F);
    _sfpu_load_config32_(p_sfpu::LREG14, /*upper16=*/0, /*lower16=*/0x0001);
}

// Fused end-to-end split: runs ONCE per row on the final fused survivor
// (instead of once per chunk pre-merge). Each u16 payload carries
// [chunk_id 15:11 | within-chunk coordinate 10:0]; the global index is
// chunk_id * K + row-major(within-chunk). For K=2048 the stamp field IS
// chunk_id * 2048; narrower windows shift it down to the right weight.
// Requires `_topk_xl_separate_indices_row_major_global_init_` (LREG12 =
// 0xF800). Only sound for rows of <= 32 chunks (5-bit id) — the factory
// gates FUSED_E2E on the padded chunk count.
template <std::uint32_t K>
inline void _topk_xl_separate_indices_row_major_global_()
{
    static_assert(K == 512 || K == 1024 || K == 2048, "K must be 512, 1024, or 2048");
    constexpr int row_scale_factor       = K == 512 ? 1 : K == 1024 ? 2 : 4;
    constexpr int num_tiles_per_sequence = K == 512 ? 1 : K == 1024 ? 1 : 2;
    constexpr int indices_offset         = num_tiles_per_sequence * 64;
    // chunk_id sits at [15:11] = chunk_id * 2048; rescale to chunk_id * K.
    constexpr int chunk_field_shift = K == 2048 ? 0 : K == 1024 ? -1 : -2;

    for (int i = 0; i < row_scale_factor * 16; i++)
    {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);

        // Value region: keep BF16 value high half and clear low half.
        TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
        TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_LOWER, 0);

        // Index region: clear high half, save the raw u16 (incl. chunk id),
        // decode the within-chunk coordinate, then OR the rescaled chunk
        // field back in.
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, 0);
        TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG4, 0);
        _topk_xl_decode_row_major_index_<K>();
        TTI_SFPAND(0, p_sfpu::LREG12, p_sfpu::LREG4, 0);
        if constexpr (chunk_field_shift != 0)
        {
            TTI_SFPSHFT(chunk_field_shift & 0xFFF, p_sfpu::LREG4, p_sfpu::LREG4, 1);
        }
        TTI_SFPOR(0, p_sfpu::LREG4, p_sfpu::LREG0, 0);

        TTI_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_0, indices_offset);
    }
}

// Segment-base variant of the global split (segmented fusion for rows wider
// than 32 chunks): identical decode, then ORs a runtime segment base into the
// index word. seg_base = seg * 32 * K is a multiple of 2^(5+log2(K)) while the
// decoded local index occupies exactly those low bits, so OR == ADD with zero
// bit overlap. LREG5 is free across the loop (body uses LREG0-4, constants
// LREG12-14) and is loaded once per call.
template <std::uint32_t K>
inline void _topk_xl_separate_indices_row_major_global_base_(std::uint32_t seg_base)
{
    static_assert(K == 512 || K == 1024 || K == 2048, "K must be 512, 1024, or 2048");
    constexpr int row_scale_factor       = K == 512 ? 1 : K == 1024 ? 2 : 4;
    constexpr int num_tiles_per_sequence = K == 512 ? 1 : K == 1024 ? 1 : 2;
    constexpr int indices_offset         = num_tiles_per_sequence * 64;
    constexpr int chunk_field_shift      = K == 2048 ? 0 : K == 1024 ? -1 : -2;

    TT_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_UPPER, (seg_base >> 16) & 0xFFFF);
    TT_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_LOWER, seg_base & 0xFFFF);

    for (int i = 0; i < row_scale_factor * 16; i++)
    {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);

        TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
        TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_LOWER, 0);

        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, 0);
        TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG4, 0);
        _topk_xl_decode_row_major_index_<K>();
        TTI_SFPAND(0, p_sfpu::LREG12, p_sfpu::LREG4, 0);
        if constexpr (chunk_field_shift != 0)
        {
            TTI_SFPSHFT(chunk_field_shift & 0xFFF, p_sfpu::LREG4, p_sfpu::LREG4, 1);
        }
        TTI_SFPOR(0, p_sfpu::LREG4, p_sfpu::LREG0, 0);
        TTI_SFPOR(0, p_sfpu::LREG5, p_sfpu::LREG0, 0);

        TTI_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_0, indices_offset);
    }
}

// ============================================================================
// END TOPK_LARGE_INDICES ADDITION: row-major UINT32 index split support
// ============================================================================

// Split the packed `[ bf16 value | u16 index ]` word into a separate
// values-only region and an index-only region with the "extended"
// index `[group_id << group_id_bit_shift | u16 index]`. Used at stage 5
// of the >64K reduction tree to switch the remaining stages into unfused
// mode. The bit position where `group_id` is placed is set at init time
// via `_topk_xl_separate_indices_init_(group_id_bit_shift)`, which stores
// that shift into LREG12 so this body can SFPSHFT by it.
//
// Body per face-pair (9 instructions):
//   SFPLOAD  LREG0 ← DST[+0]                       (value+index word)
//   SFPMOV   LREG1 ← LREG0                         (copy)
//   SFPLOADI LREG1 imm-low  0                      (zero lo16 of LREG1 → keeps hi16 = value)
//   SFPLOADI LREG0 imm-high 0                      (clear LREG0 hi16; keeps lo16 = u16 index)
//   SFPLOADI LREG2 imm-ushort group_id             (LREG2 = zero-extended group_id, lo16 = group_id)
//   SFPSHFT  LREG2 ← LREG2 << LREG12               (shift group_id by runtime bit position)
//   SFPOR    LREG0 |= LREG2                        (LREG0 = [group_id << shift | u16 index])
//   SFPSTORE LREG1 → DST[+0]                       (values)
//   SFPSTORE LREG0 → DST[+indices_offset]          (extended indices, advances Dst by +2)
//
// `indices_offset` is K-derived: the index region sits one sorted-sequence
// worth of tiles away from the values region. For K=2048 (2 tiles per
// sequence) that's +128; for K=512/1024 (1 tile per sequence) it's +64.
//
// Recording-then-replaying this 9-instruction body saves 8 × (n-1) TRISC1
// issues vs an inline n-iter loop, at zero correctness risk because the
// body is fully template-static (`group_id` is a template parameter) and
// the per-call shift amount has already been latched into LREG12.
template <std::uint32_t K, std::uint32_t group_id>
inline void _topk_xl_separate_indices_()
{
    static_assert(K == 512 || K == 1024 || K == 2048, "K must be 512, 1024, or 2048");
    constexpr int row_scale_factor       = K == 512 ? 1 : K == 1024 ? 2 : 4;
    constexpr int num_tiles_per_sequence = K == 512 ? 1 : K == 1024 ? 1 : 2;
    constexpr int indices_offset         = num_tiles_per_sequence * 64;

    load_replay_buf<Exec>(
        0,
        9,
        []
        {
            TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
            TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
            TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_LOWER, 0);
            TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, 0);
            TTI_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_USHORT, group_id);
            TTI_SFPSHFT(0, p_sfpu::LREG12, p_sfpu::LREG2, 0);
            TTI_SFPOR(0, p_sfpu::LREG2, p_sfpu::LREG0, 0);
            TTI_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
            TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_0, indices_offset);
        });

    for (int i = 1; i < row_scale_factor * 16; i++)
    {
        lltt::replay(0, 9);
    }
}

// Split fused K = 512, 1024 and 2048 chunks: each SFPU segment on PACK is the work between two face transposes of the
// local sort, merge or rebuild, in the same instruction order; MATH runs the transposes and the SrcA/SrcB releases.

// Column passes per sequence, and the sorted-run merge iterations (two per pass).
template <std::uint32_t K>
constexpr int split_row_scale = K == 512    ? 1
                                : K == 1024 ? 2
                                            : 4;
template <std::uint32_t K>
constexpr int split_n_iters = 2 * split_row_scale<K>;

// PACK, once per row: ADDR_MOD_3 takes the stamp's +4 so ADDR_MOD_6 keeps the sort's +32; ADDR_MOD_4 is the K >= 1024
// stamp's face skip. With `macros` (default K >= 1024) the row's segments share one fused macro configuration,
// programmed here. The stride-2 len 8 and len 16 passes swap the four SFPLOADMACRO templates for their own and
// put these back through restore_step_group_templates; MATH must issue no SFPLOADMACRO while they are swapped.
template <std::uint32_t K, bool macros = (K >= 1024)>
inline void _topk_xl_split_sfpu_init_()
{
    static_assert(K == 512 || K == 1024 || K == 2048, "K must be 512, 1024 or 2048");
    _init_sfpu_config_reg();
    addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_7);
    addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 32}}.set(ADDR_MOD_6);
    addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 16}}.set(ADDR_MOD_5);
    addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 48}}.set(ADDR_MOD_1);
    addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 4}}.set(ADDR_MOD_3);
    if constexpr (K >= 1024)
    {
        addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 16}}.set(ADDR_MOD_4);
    }
#if TOPK_XL_FUSED_MACRO
    if constexpr (macros)
    {
        topk_xl_fused_macro::configure();
    }
#endif
}

inline void _topk_xl_split_begin_(const std::uint32_t tile_offset)
{
    set_dst_write_addr_offset(tile_offset);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}

// _topk_xl_add_lsb_indices_rt_<K> with its +4 store on ADDR_MOD_3.
template <std::uint32_t K>
inline void _topk_xl_split_stamp_(const std::uint32_t tile_offset, const std::uint32_t chunk_id)
{
    set_dst_write_addr_offset(tile_offset);
    _topk_xl_add_lsb_indices_rt_<K, ADDR_MOD_3>(chunk_id);
}

// Local sort up to its first transpose; `macros` needs the row's _topk_xl_split_sfpu_init_ to have programmed them.
template <bool macros = false>
inline void _topk_xl_split_sort_head_512_(const std::uint32_t tile_offset, const bool ascending)
{
    _topk_xl_split_begin_(tile_offset);
    constexpr int consecutive_32_offset = 16;
    bool dir                            = ascending;

    for (int col = 0; col < 2; col++)
    {
        load16_rows_x2<consecutive_32_offset>();
        bitonic_sort_len_2();
        bitonic_sort_len_4(ascending);
        load_replay_buf<Exec>(
            0,
            32,
            [ascending]
            {
                bitonic_sort_len_8(ascending);
                bitonic_sort_len_16();
            });
        bitonic_sort_len_32(dir);
        store16_rows_x2<consecutive_32_offset, 32>();
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
        set_dst_write_addr_offset(tile_offset + (col ? 0 : 2));
        dir = !dir;
    }

    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_USHORT, 0x0100);
    TTI_SFPCONFIG(0x4444, 0xF, 8);
#if TOPK_XL_FUSED_MACRO
    if constexpr (macros)
    {
        // Pipelined; see `step_group_pipelined`. The last iteration prefetches one group past the end, which only writes LREGs that are dead by then.
        topk_xl_fused_macro::prologue_loads_rt<2>(dir);
        topk_xl_fused_macro::record_step_group_pipelined<2, 16>(dir);
        lltt::replay(0, topk_xl_fused_macro::pipelined_group_len);
    }
    else
#endif
    {
        load_replay_buf<Exec>(0, 8, [] { load16_rows_x2<2>(); });
        bitonic_sort_len_k(dir);
        load_replay_buf<Exec>(8, 8, [] { store16_rows_x2<2, 16>(); });
        lltt::replay(0, 8);
        bitonic_sort_len_k(dir);
        lltt::replay(8, 8);
    }
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    for (int col = 0; col < 2; col++)
    {
        canonical_big_block_with_replay<1>(dir);
        set_dst_write_addr_offset(tile_offset + (col ? 0 : 2));
    }
    TTI_SFPCONFIG(0x0000, 0xF, 1);
}

// Local sort up to its first transpose: _topk_xl_local_sort_generic_<1024>'s first part, with the macros of the row's
// _topk_xl_split_sfpu_init_.
inline void _topk_xl_split_sort_head_1024_(const std::uint32_t tile_offset, const bool ascending)
{
    _topk_xl_split_begin_(tile_offset);
    constexpr int consecutive_32_offset = 16;
    bool dir                            = ascending;

    for (int col = 0; col < 2; col++)
    {
        for (int i = 0; i < 2; i++)
        {
            load16_rows_x2<consecutive_32_offset>();
            bitonic_sort_len_2();
            bitonic_sort_len_4(ascending);
            if (i == 0)
            {
                load_replay_buf<Exec>(
                    0,
                    32,
                    [ascending]
                    {
                        bitonic_sort_len_8(ascending);
                        bitonic_sort_len_16();
                    });
            }
            else
            {
                lltt::replay(0, 32);
            }
            bitonic_sort_len_32(dir);
            store16_rows_x2<consecutive_32_offset, 32>();
            dir = !dir;
        }
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);

#if TOPK_XL_FUSED_MACRO
        // Pipelined within the pair, which share `dir`; a prefetch's `near` offset depends on the direction, so each pair re-prologues (see
        // `step_group_pipelined`).
        topk_xl_fused_macro::prologue_loads_rt<32>(dir);
        topk_xl_fused_macro::step_group_pipelined_rt<32, 16>(dir);
        topk_xl_fused_macro::step_group_pipelined_rt<32, 48>(dir);
#else
        fused_step_group<32, 16>(dir);
        fused_step_group<32, 48>(dir);
#endif
        if constexpr (!topk_xl_blaze_compat)
        {
            dir = !dir;
        }
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);

        load_replay_buf<Exec>(0, 8, [] { load16_rows_x2<consecutive_32_offset>(); });
        bitonic_sort_len_32(dir);
        load_replay_buf<Exec>(8, 8, [] { store16_rows_x2<consecutive_32_offset, 32>(); });
        lltt::replay(0, 8);
        bitonic_sort_len_32(dir);
        lltt::replay(8, 8);
        if constexpr (!topk_xl_blaze_compat)
        {
            dir = !dir;
        }
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);

        set_dst_write_addr_offset(tile_offset + (col ? 0 : 2));
        dir = !dir;
    }

    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_USHORT, 0x0100);
    TTI_SFPCONFIG(0x4444, 0xF, 8);
#if TOPK_XL_FUSED_MACRO
    // Pipelined; see `step_group_pipelined`. The last iteration prefetches one group past the end, which only writes LREGs that are dead by then.
    topk_xl_fused_macro::prologue_loads_rt<2>(dir);
    topk_xl_fused_macro::record_step_group_pipelined<2, 16>(dir);
    for (int i = 1; i < 4; i++)
    {
        lltt::replay(0, topk_xl_fused_macro::pipelined_group_len);
    }
#else
    load_replay_buf<Exec>(0, 8, [] { load16_rows_x2<2>(); });
    bitonic_sort_len_k(dir);
    load_replay_buf<Exec>(8, 8, [] { store16_rows_x2<2, 16>(); });
    for (int i = 1; i < 4; i++)
    {
        lltt::replay(0, 8);
        bitonic_sort_len_k(dir);
        lltt::replay(8, 8);
    }
#endif
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    for (int col = 0; col < 2; col++)
    {
        canonical_big_block_with_replay<2>(dir);
        set_dst_write_addr_offset(tile_offset + (col ? 0 : 2));
    }
    TTI_SFPCONFIG(0x0000, 0xF, 1);
}

// Local sort up to its first transpose.
inline void _topk_xl_split_sort_head_2048_(const std::uint32_t tile_offset, const bool ascending)
{
    _topk_xl_split_begin_(tile_offset);
    constexpr int consecutive_32_offset = 16;
    bool dir                            = ascending;

    for (int col = 0; col < 2; col++)
    {
        for (int i = 0; i < 4; i++)
        {
            load16_rows_x2<consecutive_32_offset>();
            bitonic_sort_len_2();
            bitonic_sort_len_4(ascending);
            if (i == 0)
            {
                load_replay_buf<Exec>(
                    0,
                    32,
                    [ascending]
                    {
                        bitonic_sort_len_8(ascending);
                        bitonic_sort_len_16();
                    });
            }
            else
            {
                lltt::replay(0, 32);
            }
            bitonic_sort_len_32(dir);
            store16_rows_x2<consecutive_32_offset, 32>();
            dir = !dir;
        }
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);

        for (int i = 0; i < 2; i++)
        {
#if TOPK_XL_FUSED_MACRO
            // Pipelined within the pair, which share `dir`; a prefetch's `near` offset depends on the direction, so each pair re-prologues (see
            // `step_group_pipelined`).
            topk_xl_fused_macro::prologue_loads_rt<32>(dir);
            topk_xl_fused_macro::step_group_pipelined_rt<32, 16>(dir);
            topk_xl_fused_macro::step_group_pipelined_rt<32, 48>(dir);
#else
            fused_step_group<32, 16>(dir);
            fused_step_group<32, 48>(dir);
#endif
            dir = !dir;
        }
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);

#if TOPK_XL_FUSED_MACRO
        topk_xl_fused_macro::record_len32_group(dir);
        topk_xl_fused_macro::replay_len32_group(dir);
        dir = !dir;
        topk_xl_fused_macro::record_len32_group(dir);
        topk_xl_fused_macro::replay_len32_group(dir);
        dir = !dir;
#else
        load_replay_buf<Exec>(0, 8, [] { load16_rows_x2<consecutive_32_offset>(); });
        bitonic_sort_len_32(dir);
        load_replay_buf<Exec>(8, 8, [] { store16_rows_x2<consecutive_32_offset, 32>(); });
        lltt::replay(0, 8);
        bitonic_sort_len_32(dir);
        lltt::replay(8, 8);
        dir = !dir;
        lltt::replay(0, 8);
        bitonic_sort_len_32(dir);
        lltt::replay(8, 8);
        lltt::replay(0, 8);
        bitonic_sort_len_32(dir);
        lltt::replay(8, 8);
        dir = !dir;
#endif
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);

        canonical_big_block_with_replay<4>(dir);
        set_dst_write_addr_offset(tile_offset + (col ? 0 : 2));
        dir = !dir;
    }

    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_USHORT, 0x0100);
    TTI_SFPCONFIG(0x4444, 0xF, 8);
#if TOPK_XL_FUSED_MACRO
    // Pipelined; see `step_group_pipelined`. The last iteration prefetches one group past the end, which only writes LREGs that are dead by then.
    topk_xl_fused_macro::prologue_loads_rt<2>(dir);
    topk_xl_fused_macro::record_step_group_pipelined<2, 16>(dir);
    for (int i = 1; i < 8; i++)
    {
        lltt::replay(0, topk_xl_fused_macro::pipelined_group_len);
    }
#else
    load_replay_buf<Exec>(0, 8, [] { load16_rows_x2<2>(); });
    bitonic_sort_len_k(dir);
    load_replay_buf<Exec>(8, 8, [] { store16_rows_x2<2, 16>(); });
    for (int i = 1; i < 8; i++)
    {
        lltt::replay(0, 8);
        bitonic_sort_len_k(dir);
        lltt::replay(8, 8);
    }
#endif
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    for (int col = 0; col < 2; col++)
    {
        canonical_big_block_with_replay<4>(dir);
        set_dst_write_addr_offset(tile_offset + (col ? 0 : 2));
    }
    TTI_SFPCONFIG(0x0000, 0xF, 1);
}

template <int sort_len>
inline void _topk_xl_split_stride2_sort_(const bool dir)
{
    static_assert(sort_len == 4 || sort_len == 8 || sort_len == 16, "sort_len must be 4, 8 or 16");
    if constexpr (sort_len == 4)
    {
        TTI_SFPTRANSP(0, 0, 0, 0);
        bitonic_sort_len_4(dir);
    }
    else if constexpr (sort_len == 8)
    {
        bitonic_sort_len_8(dir);
    }
    else
    {
        bitonic_sort_len_16_alt(dir);
    }
}

// The stride-2 pass between two transposes.
//
// `macros` must match what `_topk_xl_split_sfpu_init_` was given: the sort_len 8 and 16 paths below
// host their first swap layer on `SFPLOADMACRO`, so they need the Sequence words programmed. With
// them unprogrammed a macro schedules nothing at all (`SFPLOADMACRO.md:79`), which would silently
// drop that layer and corrupt the sort without hanging -- so the default is OFF and a caller that
// has initialised with macros opts in, as `_topk_xl_split_sort_head_512_<macros>` already does.
template <std::uint32_t K, int sort_len, bool macros = false>
inline void _topk_xl_split_stride2_(const std::uint32_t tile_offset, const bool dir)
{
    constexpr int n_iters = split_n_iters<K>;
    _topk_xl_split_begin_(tile_offset);
#if TOPK_XL_FUSED_MACRO
    if constexpr (macros && sort_len == 16)
    {
        // Step 4 of `bitonic_sort_len_16_alt_swaps` rides the loads, same as the sort_len == 8 case.
        // sort_len == 4 is deliberately absent: its dispatch issues an SFPTRANSP before the sort, so
        // the first thing after the load is a transpose and there is no swap for a macro to host.
        constexpr int stores_at = topk_xl_fused_macro::stride2_len16_loads_len;
        if (dir)
        {
            topk_xl_fused_macro::stride2_len16_templates<true>();
        }
        else
        {
            topk_xl_fused_macro::stride2_len16_templates<false>();
        }
        topk_xl_fused_macro::record_stride2_len16_loads(dir);
        bitonic_sort_len_16_alt_tail(dir);
        load_replay_buf<Exec>(stores_at, 8, [] { store16_rows_x2<2, 16>(); });
        for (int i = 1; i < n_iters; i++)
        {
            lltt::replay(0, topk_xl_fused_macro::stride2_len16_loads_len);
            bitonic_sort_len_16_alt_tail(dir);
            lltt::replay(stores_at, 8);
        }
        topk_xl_fused_macro::restore_step_group_templates();
    }
    else if constexpr (macros && sort_len == 8)
    {
        // Step 3 rides the loads instead of costing four explicit swaps, each of which would stall a
        // cycle (`SFPSWAP.md:112`). Only this first layer can be hosted -- the later layers have no
        // load left to attach a macro to. See `stride2_len8_loads` for the two encoding facts it
        // needs, and note the templates must be put back before the next `step_group` runs.
        constexpr int stores_at = topk_xl_fused_macro::stride2_len8_loads_len;
        if (dir)
        {
            topk_xl_fused_macro::stride2_len8_templates<true>();
        }
        else
        {
            topk_xl_fused_macro::stride2_len8_templates<false>();
        }
        topk_xl_fused_macro::record_stride2_len8_loads(dir);
        bitonic_sort_len_8_tail(dir);
        load_replay_buf<Exec>(stores_at, 8, [] { store16_rows_x2<2, 16>(); });
        for (int i = 1; i < n_iters; i++)
        {
            lltt::replay(0, topk_xl_fused_macro::stride2_len8_loads_len);
            bitonic_sort_len_8_tail(dir);
            lltt::replay(stores_at, 8);
        }
        topk_xl_fused_macro::restore_step_group_templates();
    }
    else
#endif
    {
        load_replay_buf<Exec>(0, 8, [] { load16_rows_x2<2>(); });
        _topk_xl_split_stride2_sort_<sort_len>(dir);
        load_replay_buf<Exec>(8, 8, [] { store16_rows_x2<2, 16>(); });
        for (int i = 1; i < n_iters; i++)
        {
            lltt::replay(0, 8);
            _topk_xl_split_stride2_sort_<sort_len>(dir);
            lltt::replay(8, 8);
        }
    }
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}

// The per-column passes between two transposes; a non-zero lane_mask flips the swap direction of those lanes.
template <std::uint32_t K, std::uint32_t lane_mask>
inline void _topk_xl_split_columns_(const std::uint32_t tile_offset, const bool dir)
{
    _topk_xl_split_begin_(tile_offset);
    if constexpr (lane_mask != 0)
    {
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_USHORT, 0x0100);
        TTI_SFPCONFIG(lane_mask, 0xF, 8);
    }
    for (int col = 0; col < 2; col++)
    {
        canonical_big_block_with_replay<split_row_scale<K>>(dir);
        set_dst_write_addr_offset(tile_offset + (col ? 0 : 2));
    }
    if constexpr (lane_mask != 0)
    {
        TTI_SFPCONFIG(0x0000, 0xF, 1);
    }
}

// _topk_xl_merge_<K, true> of the runs at tile_offset and `distance` rows past it (mod 1024 rows), result at tile_offset.
template <std::uint32_t K, int distance, bool macros = (K >= 1024)>
inline void _topk_xl_split_merge_(const std::uint32_t tile_offset)
{
    constexpr int tiles_per_sequence = K == 2048 ? 2 : 1;
    static_assert(
        distance > 0 && distance % (64 * tiles_per_sequence) == 0 && distance < 1024, "the other run sits whole sequences past tile_offset, mod 1024 rows");
    constexpr int n_iters = split_n_iters<K>;
    topk_mop_config<true>();
    _topk_xl_split_begin_(tile_offset);
#if TOPK_XL_FUSED_MACRO
    if constexpr (macros)
    {
        load_replay_buf<Exec>(
            0,
            16,
            []
            {
                topk_xl_fused_macro::step_group<distance, 16, false>();
                TTI_SFPNOP;
            });
    }
    else
#endif
    {
        load_replay_buf<Exec>(
            0,
            16,
            []
            {
                load16_rows_x2<distance>();
                bitonic_sort_len_k(false);
                store4_rows_top_only<16>();
            });
    }
    ckernel_unpack_template::run(n_iters - 1);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    set_dst_write_addr_offset(tile_offset + 2);
    ckernel_unpack_template::run(n_iters);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    set_dst_write_addr_offset(tile_offset);
}

// The rebuild's stride-2 sort_16_alt build between its two transposes.
template <std::uint32_t K>
inline void _topk_xl_split_rebuild_build_(const std::uint32_t tile_offset, const bool dir)
{
    _topk_xl_split_begin_(tile_offset);
    topk_rebuild_build2048_mop_config();
    load_replay_buf<Exec>(
        0,
        16,
        [dir]
        {
            load16_rows_x2<2>();
            bitonic_sort_len_16_alt_swaps<true>(dir);
        });
    TTI_SFPTRANSP(0, 0, 0, 0);
    load_replay_buf<Exec>(16, 8, [dir] { bitonic_sort_len_16_alt_swaps<true>(dir); });
    TTI_SFPTRANSP(0, 0, 0, 0);
    load_replay_buf<Exec>(24, 8, [] { store16_rows_x2<2, 16>(); });
    ckernel_unpack_template::run(split_n_iters<K> - 1);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}

// MATH: one transpose of the K-word run at tile_offset; the caller holds the transpose CFG block open.
template <std::uint32_t K>
inline void _topk_xl_split_transpose_(const std::uint32_t tile_offset)
{
    // A SrcA/SrcB release just before must land before the transpose tests the banks.
    TTI_STALLWAIT(p_stall::STALL_CFG | p_stall::STALL_MATH, p_stall::MATH | p_stall::SRCA_VLD | p_stall::SRCB_VLD);
    set_dst_write_addr_offset(tile_offset);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    transpose_N_faces<2 * split_row_scale<K>, true, 256, false>();
}

// The first fused chunk in each row runs the full TopK init. Later chunks can
// use this hot-path reinit because copy init only clobbers ADDR_MOD_0/3 and the
// MOP, while index stamping additionally changes ADDR_MOD_6 from +32 to +4.
// Fused sort/merge never consumes ADDR_MOD_0/3/4; ADDR_MOD_1/5 and the other
// TopK state remain live. Restoring +32 and the fused MOP therefore avoids the
// two redundant ADDR_MOD writes in every subsequent chunk's full init.
inline void _topk_large_indices_reinit_fused_after_stamp_()
{
    addr_mod_t {
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 32},
    }
        .set(ADDR_MOD_6);
    topk_mop_config<true>();
}

// The final TopK XL survivor stores FP32 value words followed by UINT32 index
// words. Mark indices paired with exact -inf values as invalid without
// disturbing the engine-specific survivor layout.
inline void _topk_large_indices_mark_neginf_indices_init_()
{
    addr_mod_t {
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 2},
    }
        .set(ADDR_MOD_0);
}

template <std::uint32_t K>
inline void _topk_large_indices_mark_neginf_indices_()
{
    static_assert(K == 512 || K == 1024 || K == 2048, "K must be 512, 1024, or 2048");
    constexpr std::uint32_t tiles_per_sequence = K == 2048 ? 2 : 1;
    constexpr std::uint32_t indices_offset     = tiles_per_sequence * 64;
    constexpr std::uint32_t iterations         = (K == 512 ? 1 : K == 1024 ? 2 : 4) * 16;

    // LREG2 = fp32 -inf, LREG3 = the invalid-index marker.
    constexpr std::uint32_t neg_inf_lo         = 0x0000;
    constexpr std::uint32_t neg_inf_hi         = 0xFF80;
    constexpr std::uint32_t invalid_index_half = 0xFFFF;
    TTI_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_LOWER, neg_inf_lo);
    TTI_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_UPPER, neg_inf_hi);
    TTI_SFPLOADI(p_sfpu::LREG3, sfpi::SFPLOADI_MOD0_LOWER, invalid_index_half);
    TTI_SFPLOADI(p_sfpu::LREG3, sfpi::SFPLOADI_MOD0_UPPER, invalid_index_half);

    for (std::uint32_t i = 0; i < iterations; ++i)
    {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
        // A value word that went through an unfused merge carries a tie key in its low 16 bits
        // (_topk_large_indices_stamp_tie_keys_); only the value half decides -inf.
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, 0);
        TTI_SFPXOR(0, p_sfpu::LREG2, p_sfpu::LREG0, 0);
        TTI_SFPSETCC(0, p_sfpu::LREG0, 0, sfpi::SFPSETCC_MOD1_LREG_EQ0);
        TTI_SFPSTORE(p_sfpu::LREG3, InstrModLoadStore::INT32, ADDR_MOD_0, indices_offset);
        TTI_SFPENCC(0, 0, 0, 0);
    }
}

// A K = 2048 segment's unfused result from tiles 0 to 3 to tiles 4 to 7, raw words; ADDR_MOD_0 steps two rows.
inline void _topk_large_indices_move_segment_result_()
{
    constexpr std::uint32_t rows_per_tile      = 64;
    constexpr std::uint32_t result_tiles       = 4;
    constexpr std::uint32_t rows_per_access    = 2;
    constexpr std::uint32_t iterations         = result_tiles * rows_per_tile / rows_per_access;
    constexpr std::uint32_t destination_offset = result_tiles * rows_per_tile;
    for (std::uint32_t i = 0; i < iterations; ++i)
    {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_0, destination_offset);
    }
}

// Tie keys for an unfused merge.
//
// A fused word [bf16 value | chunk 15:11 | tile coordinate 10:0] orders equal values by their stamp: SFPSWAP
// compares the 32 bits sign-magnitude, so among equal positive values the larger stamp comes first and among equal
// negative values the smaller one. Within one 32-chunk block that is the order of the global position (chunk, then
// tile coordinate). The unfused merge that joins two blocks' survivors compared the value alone, so equal values
// came out in whatever order the network left them, and the same row returned its ties in a different order
// depending on how many blocks it spanned (#63408's cause, one level up).
//
// Every entry of the accumulator (blocks before b) precedes every entry of the incoming survivor (block b or later)
// in position, and each operand is already in the right order within itself. So the low 16 bits of each value word
// get
//
//     key = side << 15 | (rank ^ (value >= 0 ? K - 1 : 0))
//
// with side 1 for the later operand and rank the entry's place in its own descending order (0 = first). Equal values
// then compare exactly as the fused path compares them: positive ties put the later side and, within a side, the
// lower rank first; negative ties the reverse. Keys are unique per entry, so the merge has one answer, and that
// answer is the one a single fused reduction of the row would give.
//
// The rank is the sort position of the entry's Dst word: a sorted K-entry sequence leaves rank p at the word whose
// packed offset d (tile, face, face row, face column) has
//     p = face column * K / 16 + tile * 64 + face * 16 + face row
// (the order the output's transposes and untilize turn into rank order). An ascending operand holds rank
// K - 1 - p there. One SFPLOAD covers four Dst rows of eight even or eight odd columns; LTILEID numbers its 32 lanes
// v = 16 * row + 2 * column pair, so the lane part of p is (v & 14) * K / 16 + (v >> 4).
//
// key_xor = side << 15 | (ascending ? K - 1 : 0). Uses LREG0-LREG2 and LREG4-LREG7, and ADDR_MOD_3 / ADDR_MOD_2
// (+4 / +16 rows), which the unfused topk_xl_init that must follow reprograms.
inline void _topk_large_indices_stamp_tie_keys_init_()
{
    addr_mod_t {
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 4},
    }
        .set(ADDR_MOD_3);
    addr_mod_t {
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 16},
    }
        .set(ADDR_MOD_2);
}

template <std::uint32_t K>
inline __attribute__((always_inline)) void _topk_large_indices_stamp_one_load_(const std::uint32_t offset_part)
{
    // LREG0 = value word, LREG1 = key. offset_part < 2048 fits the signed 12-bit immediate.
    TT_SFPIADD(offset_part, p_sfpu::LREG4, p_sfpu::LREG1, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
    TTI_SFPXOR(0, p_sfpu::LREG5, p_sfpu::LREG1, 0);
    TTI_SFPSETCC(0, p_sfpu::LREG0, 0, sfpi::SFPSETCC_MOD1_LREG_GTE0);
    TTI_SFPXOR(0, p_sfpu::LREG6, p_sfpu::LREG1, 0);
    TTI_SFPENCC(0, 0, 0, 0);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, 0);
    TTI_SFPOR(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);
}

// Out of line and not unrolled: the kernel that calls this sits close to the kernel config buffer.
template <std::uint32_t K>
inline NOINLINE void _topk_large_indices_stamp_tie_keys_(const std::uint32_t key_xor)
{
    static_assert(K == 1024 || K == 2048, "tie keys are stamped for the unfused K' 1024 and K' 2048 merges");
    constexpr std::uint32_t column_weight = K / 16;
    constexpr std::uint32_t face_pairs    = K / 512; // 32 Dst rows each
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    // Lane flags on, every lane active: the sign test below masks one XOR.
    TTI_SFPENCC(3, 0, 0, sfpi::SFPENCC_MOD1_EI_RI);

    // LREG4 = lane part of the sort position.
    TTI_SFPMOV(0, p_sfpu::LTILEID, p_sfpu::LREG4, 0);
    TTI_SFPMOV(0, p_sfpu::LREG4, p_sfpu::LREG2, 0);
    TTI_SFPSHFT((-4) & 0xFFF, p_sfpu::LREG2, p_sfpu::LREG2, 1);
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_USHORT, 14);
    TTI_SFPAND(0, p_sfpu::LREG7, p_sfpu::LREG4, 0);
    TTI_SFPSHFT(K == 2048 ? 7 : 6, p_sfpu::LREG4, p_sfpu::LREG4, 1);
    TTI_SFPOR(0, p_sfpu::LREG2, p_sfpu::LREG4, 0);
    // LREG5 = side and direction, LREG6 = the rank mask a non-negative value flips.
    TT_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_USHORT, key_xor & 0xFFFF);
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_USHORT, K - 1);

#pragma GCC unroll 1
    for (std::uint32_t face_pair = 0; face_pair < face_pairs; ++face_pair)
    {
#pragma GCC unroll 1
        for (std::uint32_t group = 0; group < 4; ++group)
        {
            const std::uint32_t base = 32 * face_pair + 4 * group;
            // Even columns, then odd columns, of four rows of the face pair's first face, then of its second.
            TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
            _topk_large_indices_stamp_one_load_<K>(base);
            TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
            TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 2);
            _topk_large_indices_stamp_one_load_<K>(base + column_weight);
            TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 2);
            TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 16);
            _topk_large_indices_stamp_one_load_<K>(base + 16);
            TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 16);
            TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 18);
            _topk_large_indices_stamp_one_load_<K>(base + 16 + column_weight);
            TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_3, 18);
        }
        // The four groups covered rows 0-15 of each face; skip the face pair's second face.
        TTI_SFPLOAD(p_sfpu::LREG7, InstrModLoadStore::INT32, ADDR_MOD_2, 0);
    }
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}

} // namespace sfpu
} // namespace ckernel
