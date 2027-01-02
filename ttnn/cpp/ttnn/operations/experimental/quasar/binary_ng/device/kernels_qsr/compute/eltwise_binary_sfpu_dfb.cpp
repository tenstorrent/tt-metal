// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 / DataflowBuffer (DFB) SFPU compute kernel for binary_ng, Quasar-native: the SFPU op on each output
// tile, with each operand in its mode (A_MODE, B_MODE; kernels_qsr/common/operand_walk.hpp).
//
// Diverges from kernels_dfb/compute/eltwise_binary_sfpu_no_bcast_dfb.cpp as the native FPU kernel diverges
// from its own: thread c of C processes its own share of num_tiles, and a borrowed shard's tiles past the
// largest multiple of C come through the tail rings (TAIL_TILES). Which tiles a thread gets is the DFB's
// assignment. Each tile takes two DST slots, the operands' copies, so a batch holds at most 4 tiles in a 16-bit DST
// and 2 in a 32-bit DST. A ROW operand goes from its row tile straight into its DST slot with unary_bcast<ROW>, in
// place of the copy. A held operand (COL, SCALAR) is expanded once per page change into its held ring, and a VALUE
// operand is one ring entry; each is copied from entry 0 for every tile. In fp32 the reader expands a ROW, COL or
// SCALAR operand in software (A_FILLED, B_FILLED), and this kernel copies it where it would expand it. The where branch
// (WHERE_TST, WHERE_TTS) takes three DST slots per tile, so its batch holds at most 2 tiles in a 16-bit DST. The native
// gate decides which ops run here.
//
// An op type (BINARY_SFPU_OP_TAG) runs on the SFPU TRISC. Dest: both operands in DST, lent per batch. SrcS
// (BINARY_SFPU_SRCS): both operands from L1 through SrcS, with no DST. Mixed (BINARY_SFPU_MIXED): the operand with an
// activation chain in DST, one tile per loan, the other from L1 through SrcS.

#include <cstdint>

#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
// The SFPU binary op headers that compile on Quasar.
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/add_int_sfpu.h"
#include "api/compute/mul_int_sfpu.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/binary_comp.h"
#include "api/compute/binary_remainder.h"
#include "api/compute/atan2.h"
#ifdef BINARY_SFPU_OP_TAG
#include "api/compute/experimental/sfpu.h"
#endif
#include "api/dataflow/dataflow_buffer.h"
#include "api/kernel_thread_globals.h"
#include "experimental/kernel_args.h"
#include "eltwise_utils_common.hpp"
#include "ttnn/operations/experimental/quasar/binary_ng/device/kernels_qsr/common/operand_walk.hpp"
#if A_ROW || B_ROW
#include "api/compute/bcast.h"
#endif

// What the SrcS and mixed routes cannot run.
#if BINARY_SFPU_SRCS || BINARY_SFPU_MIXED
#ifndef BINARY_SFPU_OP_TAG
#error "the SrcS and mixed routes run an op type, and the factory names none"
#endif
#if HAS_ACTIVATIONS(POST) or defined(PACK_RELU)
#error "the SrcS and mixed routes pack the result with packer 1: no post activation and no RELU in the packer"
#endif
#if A_HELD || B_HELD || (A_ROW && !A_FILLED) || (B_ROW && !B_FILLED)
#error "the SrcS and mixed routes take whole tiles from L1: no held operand and no ROW operand to expand"
#endif
#endif
#if BINARY_SFPU_SRCS && (HAS_ACTIVATIONS(LHS) or HAS_ACTIVATIONS(RHS))
#error "the SrcS route uses no DST: an activation chain takes the mixed route or the Dest route"
#endif
#if BINARY_SFPU_MIXED
#if HAS_ACTIVATIONS(LHS) == HAS_ACTIVATIONS(RHS)
#error "the mixed route takes an activation chain on exactly one operand"
#endif
#if TAIL_TILES || !HAS_MAIN_RING
#error "the mixed route runs beside an activation chain, and the tail rings carry none"
#endif
#if (HAS_ACTIVATIONS(LHS) && A_VALUE) || (HAS_ACTIVATIONS(RHS) && B_VALUE)
#error "the mixed route copies its DST operand tile by tile: a VALUE operand with a chain takes the Dest route"
#endif
#endif

#if WHERE_TST || WHERE_TTS
// where with two tensors and one scalar: a is the condition c, and b the tensor value t. where(c, s, t) (WHERE_TST)
// takes the scalar s as its true value, and where(c, t, s) (WHERE_TTS) as its false value. Each tile takes three DST
// slots: c in 3i, the true value in 3i + 1 and the false value in 3i + 2. t goes to the slot of its form, and the
// scalar is filled into the other one. The native gate admits where only for operands of one shape on the main rings,
// with no activation.
#if TAIL_TILES || A_ROW || B_ROW || A_HELD || B_HELD || A_VALUE || B_VALUE
#error "where runs operands of one shape on the main rings: the native gate refuses where with a tail or a broadcast"
#endif
#if HAS_ACTIVATIONS(LHS) or HAS_ACTIVATIONS(RHS) or HAS_ACTIVATIONS(POST) or defined(PACK_RELU)
#error "where runs no activation chain or fused RELU: the native gate refuses where with an activation"
#endif
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/eltwise_unary/where.h"
// The host sizes the batch with its count of slots per tile, so a layout that needs another count must not build.
constexpr uint32_t kWhereSlots = WHERE_DST_SLOTS;
static_assert(kWhereSlots == 3, "the where branch puts c, the true value and the false value in three DST slots");
#if WHERE_TST
constexpr uint32_t kWhereTensorSlot = 2;  // t is the false value
#else
constexpr uint32_t kWhereTensorSlot = 1;  // t is the true value
#endif
constexpr uint32_t kWhereScalarSlot = kWhereTensorSlot == 1 ? 2 : 1;
#endif
#if HAS_MAIN_RING
// Its format reference names dfb::pre_lhs, which a program with no borrowed ring does not have.
#include "eltwise_utils_dfb.hpp"

// The ids are file-scope constants: an op type names the rings of its tiles.
constexpr auto dfb_pre_lhs_id = static_cast<uint32_t>(dfb::pre_lhs);
constexpr auto dfb_pre_rhs_id = static_cast<uint32_t>(dfb::pre_rhs);
constexpr auto dfb_out_id = static_cast<uint32_t>(dfb::out);

// post_lhs/post_rhs DFBs (c_3/c_4) exist only when that operand has an activation chain, so the
// factory binds dfb::post_lhs / dfb::post_rhs only in that case. Guard the references with #if (not
// a ?: ) so the no-activation build, where the accessors are unbound, still compiles. When absent,
// the post id aliases the pre id (PREPROCESS is a no-op and the binary op reads pre directly). A held operand runs
// its chain while it expands, and has no post ring. Nor has the DST operand of the mixed route.
#if HAS_ACTIVATIONS(LHS) && !A_HELD && !BINARY_SFPU_MIXED
constexpr uint32_t dfb_post_lhs_id = static_cast<uint32_t>(dfb::post_lhs);
#else
constexpr uint32_t dfb_post_lhs_id = dfb_pre_lhs_id;
#endif
#if HAS_ACTIVATIONS(RHS) && !B_HELD && !BINARY_SFPU_MIXED
constexpr uint32_t dfb_post_rhs_id = static_cast<uint32_t>(dfb::post_rhs);
#else
constexpr uint32_t dfb_post_rhs_id = dfb_pre_rhs_id;
#endif
// The ring the binary op takes each operand from: a held operand's held ring, else its post ring.
#if A_HELD
constexpr uint32_t dfb_bin_lhs_id = static_cast<uint32_t>(dfb::held_lhs);
#else
constexpr uint32_t dfb_bin_lhs_id = dfb_post_lhs_id;
#endif
#if B_HELD
constexpr uint32_t dfb_bin_rhs_id = static_cast<uint32_t>(dfb::held_rhs);
#else
constexpr uint32_t dfb_bin_rhs_id = dfb_post_rhs_id;
#endif

#ifdef BINARY_SFPU_OP_TAG
#if BINARY_SFPU_SRCS
using SfpuBinary = SfpuOp<BINARY_SFPU_OP_TAG, SfpuReg::SrcS, Unpack<dfb_bin_lhs_id, dfb_bin_rhs_id>, Pack<dfb_out_id>>;
#elif BINARY_SFPU_MIXED
// The operand with the chain is the DST tile, input 0 of the op; the other is its L1 input.
#if HAS_ACTIVATIONS(LHS)
#define MIXED_DST_OPERAND LHS
constexpr uint32_t dfb_mixed_dst_id = dfb_bin_lhs_id;
constexpr uint32_t dfb_mixed_l1_id = dfb_bin_rhs_id;
#else
// b is input 0 of the op here, so the op must not depend on the operand order.
#if !BINARY_SFPU_COMMUTATIVE
#error "the mixed route with the chain on b swaps the operands: a commutative op only"
#endif
#define MIXED_DST_OPERAND RHS
constexpr uint32_t dfb_mixed_dst_id = dfb_bin_rhs_id;
constexpr uint32_t dfb_mixed_l1_id = dfb_bin_lhs_id;
#endif
using SfpuBinary =
    SfpuOp<BINARY_SFPU_OP_TAG, SfpuReg::SrcS, Dest<dfb_mixed_dst_id>, Unpack<dfb_mixed_l1_id>, Pack<dfb_out_id>>;
#else
using SfpuBinary = SfpuOp<BINARY_SFPU_OP_TAG, SfpuReg::Dest, Dest<dfb_bin_lhs_id, dfb_bin_rhs_id>>;
#endif
#endif

#if BINARY_SFPU_SRCS
// One batch on the SrcS route, one entry at a time. kernel_main holds a VALUE operand's entry.
// dfb_pre_lhs and dfb_pre_rhs are unused here: kernel_main calls every route with the same arguments.
template <typename DFBPreLhs, typename DFBPostLhs, typename DFBPreRhs, typename DFBPostRhs, typename DFBOut>
FORCE_INLINE void process_sfpu_tiles(
    uint32_t n,
    [[maybe_unused]] DFBPreLhs& dfb_pre_lhs,
    DFBPostLhs& dfb_post_lhs,
    [[maybe_unused]] DFBPreRhs& dfb_pre_rhs,
    DFBPostRhs& dfb_post_rhs,
    DFBOut& dfb_out) {
    for (uint32_t i = 0; i < n; ++i) {
#if !A_VALUE
        dfb_post_lhs.wait_front(1);
#endif
#if !B_VALUE
        dfb_post_rhs.wait_front(1);
#endif
        dfb_out.reserve_back(1);
        SfpuBinary::unpack(dfb_post_lhs, dfb_post_rhs);
        SfpuBinary::pack(dfb_out);
        SfpuBinary::tile();
#if !A_VALUE
        dfb_post_lhs.pop_front(1);
#endif
#if !B_VALUE
        dfb_post_rhs.pop_front(1);
#endif
        dfb_out.push_back(1);
    }
}
#elif BINARY_SFPU_MIXED
// One batch on the mixed route, one tile at a time in DST slot 0.
// dfb_pre_lhs and dfb_pre_rhs are unused here: kernel_main calls every route with the same arguments.
template <typename DFBPreLhs, typename DFBPostLhs, typename DFBPreRhs, typename DFBPostRhs, typename DFBOut>
FORCE_INLINE void process_sfpu_tiles(
    uint32_t n,
    [[maybe_unused]] DFBPreLhs& dfb_pre_lhs,
    DFBPostLhs& dfb_post_lhs,
    [[maybe_unused]] DFBPreRhs& dfb_pre_rhs,
    DFBPostRhs& dfb_post_rhs,
    DFBOut& dfb_out) {
#if HAS_ACTIVATIONS(LHS)
    auto& dfb_dst = dfb_post_lhs;
    auto& dfb_l1 = dfb_post_rhs;
    constexpr bool l1_one_entry = B_VALUE;
#else
    auto& dfb_dst = dfb_post_rhs;
    auto& dfb_l1 = dfb_post_lhs;
    constexpr bool l1_one_entry = A_VALUE;
#endif
    // One tile per SFPU loan. A bfloat16 copy takes no loan, so nothing holds the unpack thread while the SFPU TRISC
    // has DST, and a loan of a whole batch hangs.
    for (uint32_t i = 0; i < n; ++i) {
        dfb_dst.wait_front(1);
        // kernel_main holds a VALUE operand's entry.
        if constexpr (!l1_one_entry) {
            dfb_l1.wait_front(1);
        }
        dfb_out.reserve_back(1);

        tile_regs_acquire();
        // An activation's init can change the unpack and math setup, so the copy's init runs before each tile.
        copy_init(dfb_mixed_dst_id);
        tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
        copy_tile(dfb_mixed_dst_id, 0, 0);
        tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
        // The activation works on Dest from MATH, so it runs between the two loans.
        PROCESS_ACTIVATIONS(MIXED_DST_OPERAND, 0);

        // The chain's init sets the SFPU config, so the SFPU part of the op's init runs inside the loan, after it.
        tile_regs_borrow<DstClient::MATH, DstClient::SFPU>();
        SfpuBinary::reinit();
        SfpuBinary::unpack(dfb_l1);
        SfpuBinary::pack(dfb_out);
        SfpuBinary::tile(0 /*idst*/);
        tile_regs_return<DstClient::MATH, DstClient::SFPU>();
        tile_regs_commit();

        // Packer 1 wrote the result, so packer 0 packs nothing.
        tile_regs_wait();
        tile_regs_release();

        dfb_dst.pop_front(1);
        if constexpr (!l1_one_entry) {
            dfb_l1.pop_front(1);
        }
        dfb_out.push_back(1);
    }
}
#else
// The DataflowBuffer arguments are kernel_main's objects: an object built here would drain at every return.
template <typename DFBPreLhs, typename DFBPostLhs, typename DFBPreRhs, typename DFBPostRhs, typename DFBOut>
FORCE_INLINE void process_sfpu_tiles(
    uint32_t n,
    DFBPreLhs& dfb_pre_lhs,
    DFBPostLhs& dfb_post_lhs,
    DFBPreRhs& dfb_pre_rhs,
    DFBPostRhs& dfb_post_rhs,
    DFBOut& dfb_out ISCLOSE_RT_ARG_PARAMS) {
    // The ids of the rings this batch is handed, which for a held operand is its held ring.
    const uint32_t dfb_post_lhs_id = dfb_post_lhs.get_id();
    const uint32_t dfb_post_rhs_id = dfb_post_rhs.get_id();
    const uint32_t dfb_out_id = dfb_out.get_id();
#if WHERE_TST || WHERE_TTS
    // The scalar as fp32 bits of a bf16 value, which the host rounded: one load per batch.
    const uint32_t scalar_bits = get_arg(args::where_scalar_bits);
    dfb_post_lhs.wait_front(n);
    dfb_post_rhs.wait_front(n);
    dfb_out.reserve_back(n);

    tile_regs_acquire();
    copy_init(dfb_post_lhs_id);
    tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
    for (uint32_t i = 0; i < n; ++i) {
        copy_tile(dfb_post_lhs_id, i, i * kWhereSlots);
    }
    tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
    reconfig_data_format_srca(dfb_post_lhs_id, dfb_post_rhs_id);
    copy_init(dfb_post_rhs_id);
    tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
    for (uint32_t i = 0; i < n; ++i) {
        copy_tile(dfb_post_rhs_id, i, i * kWhereSlots + kWhereTensorSlot);
    }
    tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
    reconfig_data_format_srca(dfb_post_rhs_id, dfb_post_lhs_id);
    fill_tile_init();
    for (uint32_t i = 0; i < n; ++i) {
        fill_tile_bitcast(i * kWhereSlots + kWhereScalarSlot, scalar_bits);
    }
    // where_tile_init and where_tile<Float16_b>: the result replaces c in slot 3i.
    BINARY_SFPU_INIT;
    for (uint32_t i = 0; i < n; ++i) {
        BINARY_SFPU_OP(i * kWhereSlots, i * kWhereSlots + 1, i * kWhereSlots + 2, i * kWhereSlots);
    }
    tile_regs_commit();

    tile_regs_wait();
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile(i * kWhereSlots, dfb_out_id);
    }
    tile_regs_release();

    dfb_out.push_back(n);
    dfb_post_lhs.pop_front(n);
    dfb_post_rhs.pop_front(n);
#else
    // A held or VALUE operand is ready at entry 0 of its ring before the batch: kernel_main holds it.
    constexpr bool a_one_entry = A_HELD || A_VALUE;
    constexpr bool b_one_entry = B_HELD || B_VALUE;
#if !A_HELD && !A_VALUE
    PREPROCESS(LHS, dfb_pre_lhs, dfb_post_lhs, dfb_out_id, n);
    dfb_post_lhs.wait_front(n);
#endif

#if !B_HELD && !B_VALUE
    PREPROCESS(RHS, dfb_pre_rhs, dfb_post_rhs, dfb_out_id, n);
    dfb_post_rhs.wait_front(n);
#endif

    dfb_out.reserve_back(n);

#if (HAS_ACTIVATIONS(LHS) or HAS_ACTIVATIONS(RHS)) and not(HAS_ACTIVATIONS(POST)) and not defined(BINARY_SFPU_OP_TAG)
    BINARY_SFPU_INIT;
#endif

    tile_regs_acquire();
    // Startup and preprocessing preserve the physical-LHS SrcA format. An activation chain on a ROW operand ran on its
    // row tiles, and the broadcast copies their row 0, so the bits are those of the activation after the broadcast. A
    // filled ROW operand is a whole tile already, and is copied.
#if A_ROW && !A_FILLED
    unary_bcast_init<BroadcastType::ROW>(dfb_post_lhs_id);
    for (uint32_t i = 0; i < n; ++i) {
        unary_bcast<BroadcastType::ROW>(dfb_post_lhs_id, i, i * 2);
    }
#else
    copy_init(dfb_post_lhs_id);
    tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
    for (uint32_t i = 0; i < n; ++i) {
        copy_tile(dfb_post_lhs_id, a_one_entry ? 0u : i, i * 2);
    }
    tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
#endif
    reconfig_data_format_srca(dfb_post_lhs_id, dfb_post_rhs_id);
#if B_ROW && !B_FILLED
    unary_bcast_init<BroadcastType::ROW>(dfb_post_rhs_id);
#else
    copy_init(dfb_post_rhs_id);
#endif
    for (uint32_t i = 0; i < n; ++i) {
#if B_ROW && !B_FILLED
        unary_bcast<BroadcastType::ROW>(dfb_post_rhs_id, i, (i * 2) + 1);
#else
        // One loan per tile: an op without a tag works on Dest from MATH between the copies, outside this loan.
        tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
        copy_tile(dfb_post_rhs_id, b_one_entry ? 0u : i, (i * 2) + 1);
        tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
#endif
#ifndef BINARY_SFPU_OP_TAG
#if HAS_ACTIVATIONS(POST)
        // Each tile's post activation runs its own SFPU init, which can overwrite what the binary op set up (a
        // TANH init rewrites the constant that divide's reciprocal reads), so the binary init runs before every tile.
        BINARY_SFPU_INIT;
#endif
#if ISCLOSE_OP
        BINARY_SFPU_OP(i * 2, i * 2 + 1, i * 2, rtol_bits, atol_bits);
#else
        BINARY_SFPU_OP(i * 2, (i * 2) + 1, i * 2);
#endif
        PROCESS_POST_ACTIVATIONS(i * 2);
#endif
    }
#ifdef BINARY_SFPU_OP_TAG
    // One loan to the SFPU TRISC for the batch. Beside an activation chain the op's init runs inside it, after the
    // chain's; the post activations run on the results, after the loan.
    tile_regs_borrow<DstClient::MATH, DstClient::SFPU>();
#if HAS_ACTIVATIONS(LHS) or HAS_ACTIVATIONS(RHS) or HAS_ACTIVATIONS(POST)
    SfpuBinary::init();
#endif
    for (uint32_t i = 0; i < n; ++i) {
        SfpuBinary::tile(i * 2 /*idst0*/, i * 2 + 1 /*idst1*/, i * 2 /*odst*/);
    }
    tile_regs_return<DstClient::MATH, DstClient::SFPU>();
    for (uint32_t i = 0; i < n; ++i) {
        PROCESS_POST_ACTIVATIONS(i * 2);
    }
#endif
    reconfig_data_format_srca(dfb_post_rhs_id, dfb_post_lhs_id);
    tile_regs_commit();

    tile_regs_wait();
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile(i * 2, dfb_out_id);
    }
    tile_regs_release();

    dfb_out.push_back(n);
#if !A_HELD && !A_VALUE
    dfb_post_lhs.pop_front(n);
#endif
#if !B_HELD && !B_VALUE
    dfb_post_rhs.pop_front(n);
#endif
#endif
}
#endif
#endif

#if TAIL_TILES
constexpr auto dfb_tail_lhs_id = static_cast<uint32_t>(dfb::pre_lhs_tail);
constexpr auto dfb_tail_rhs_id = static_cast<uint32_t>(dfb::pre_rhs_tail);
constexpr auto dfb_tail_out_id = static_cast<uint32_t>(dfb::out_tail);
#ifdef BINARY_SFPU_OP_TAG
// The op on the tail rings; beside a main ring SfpuBinary::init() serves both.
#if BINARY_SFPU_SRCS
using SfpuBinaryTail =
    SfpuOp<BINARY_SFPU_OP_TAG, SfpuReg::SrcS, Unpack<dfb_tail_lhs_id, dfb_tail_rhs_id>, Pack<dfb_tail_out_id>>;
#else
using SfpuBinaryTail = SfpuOp<BINARY_SFPU_OP_TAG, SfpuReg::Dest, Dest<dfb_tail_lhs_id, dfb_tail_rhs_id>>;
#endif
#endif
#endif

void kernel_main() {
#ifdef ISCLOSE_OP
    const uint32_t rtol_bits = get_arg(args::rtol_bits);
    const uint32_t atol_bits = get_arg(args::atol_bits);
#endif
#if HAS_MAIN_RING
    const uint32_t num_tiles = get_arg(args::num_tiles);

    constexpr uint32_t num_tiles_per_cycle = get_arg(args::num_tiles_per_cycle);

    // The SrcS route uses no unpacker 0, DST or packer 0. On the mixed route unpacker 0 reads the DST operand's ring.
#if BINARY_SFPU_MIXED
    compute_kernel_hw_startup(dfb_mixed_dst_id, dfb_out_id);
    copy_init(dfb_mixed_dst_id);
#elif !BINARY_SFPU_SRCS
    compute_kernel_hw_startup(dfb_post_lhs_id, dfb_out_id);
    copy_init(dfb_post_lhs_id);
#endif
#ifdef PACK_RELU
    pack_relu_config(ReluConfig::zero());
#endif

#if BINARY_SFPU_MIXED
    // The mixed route always has a chain. Its one full init is here: no other init changes unpacker 2 and packer 1,
    // and each tile repeats the SFPU part. The chain's inits set the SFPU config from MATH, so this one takes a loan.
    tile_regs_acquire();
    tile_regs_borrow<DstClient::MATH, DstClient::SFPU>();
    SfpuBinary::init();
    tile_regs_return<DstClient::MATH, DstClient::SFPU>();
#elif not(HAS_ACTIVATIONS(LHS) or HAS_ACTIVATIONS(RHS)) and not(HAS_ACTIVATIONS(POST))
#ifdef BINARY_SFPU_OP_TAG
    SfpuBinary::init();
#else
    BINARY_SFPU_INIT
#endif
#endif

    // Each object drains once, at kernel exit. An activation chain reads its operand from the pre ring. Without
    // one, PREPROCESS compiles to nothing, and the pre object is the post one.
    DataflowBuffer dfb_post_lhs(dfb_post_lhs_id);
    DataflowBuffer dfb_post_rhs(dfb_post_rhs_id);
    DataflowBuffer dfb_out(dfb_out_id);
#if HAS_ACTIVATIONS(LHS) && !A_HELD && !BINARY_SFPU_MIXED
    DataflowBuffer dfb_pre_lhs(dfb_pre_lhs_id);
#else
    auto& dfb_pre_lhs = dfb_post_lhs;
#endif
#if HAS_ACTIVATIONS(RHS) && !B_HELD && !BINARY_SFPU_MIXED
    DataflowBuffer dfb_pre_rhs(dfb_pre_rhs_id);
#else
    auto& dfb_pre_rhs = dfb_post_rhs;
#endif
    // The ring each operand is copied from: a held operand's held ring, else its post ring.
#if A_HELD
    DataflowBuffer dfb_held_lhs(static_cast<uint32_t>(dfb::held_lhs));
    bool holding_lhs = false;
    auto& dfb_bin_lhs = dfb_held_lhs;
#else
    auto& dfb_bin_lhs = dfb_post_lhs;
#endif
#if B_HELD
    DataflowBuffer dfb_held_rhs(static_cast<uint32_t>(dfb::held_rhs));
    bool holding_rhs = false;
    auto& dfb_bin_rhs = dfb_held_rhs;
#else
    auto& dfb_bin_rhs = dfb_post_rhs;
#endif

    // A VALUE operand is one entry for the whole op: wait for it once, and pop it at the end. Its activation chain runs
    // once, into its post ring. Every compute thread takes its entry, also with no tiles.
#if A_VALUE
    PREPROCESS(LHS, dfb_pre_lhs, dfb_post_lhs, dfb_out_id, 1);
    dfb_post_lhs.wait_front(1);
#endif
#if B_VALUE
    PREPROCESS(RHS, dfb_pre_rhs, dfb_post_rhs, dfb_out_id, 1);
    dfb_post_rhs.wait_front(1);
#endif

    // Thread c of C consumes its own share, as in the native FPU kernel: the DFB hands consumer thread c the
    // sub-stream {c, c+C, ...}, whose length is floor(n/C) + (c < n mod C).
    const uint32_t num_threads = get_num_threads();
    const uint32_t my_tiles = (num_tiles / num_threads) + ((get_my_thread_id() < (num_tiles % num_threads)) ? 1u : 0u);

#if A_HELD || B_HELD
    // As in the native FPU kernel: a cursor follows this thread's tiles, and a batch ends at the next multiple of the
    // batch size, as in the same-shape loop below, or earlier where a held page changes.
    ComputeWalk walk = compute_walk(get_my_thread_id(), num_threads);
    constexpr uint32_t held_mask = (A_HELD ? 1u : 0u) | (B_HELD ? 2u : 0u);
    binary_ng_qsr::for_each_batch(
        walk.cursor, walk.step, my_tiles, num_tiles_per_cycle, held_mask, [&](uint32_t n, uint32_t batch_changed) {
#if A_HELD
            hold_dfb<
                A_FILLED                 ? BroadcastType::NONE
                : A_MODE == QSR_MODE_COL ? BroadcastType::COL
                                         : BroadcastType::SCALAR,
                (HAS_ACTIVATIONS(LHS) != 0)>(
                dfb_post_lhs,
                dfb_held_lhs,
                dfb_out_id,
                n,
                (batch_changed & 1u) != 0,
                holding_lhs,
                [&]([[maybe_unused]] uint32_t i) { PROCESS_ACTIVATIONS(LHS, i); });
#endif
#if B_HELD
            hold_dfb<
                B_FILLED                 ? BroadcastType::NONE
                : B_MODE == QSR_MODE_COL ? BroadcastType::COL
                                         : BroadcastType::SCALAR,
                (HAS_ACTIVATIONS(RHS) != 0)>(
                dfb_post_rhs,
                dfb_held_rhs,
                dfb_out_id,
                n,
                (batch_changed & 2u) != 0,
                holding_rhs,
                [&]([[maybe_unused]] uint32_t i) { PROCESS_ACTIVATIONS(RHS, i); });
#endif
            process_sfpu_tiles(n, dfb_pre_lhs, dfb_bin_lhs, dfb_pre_rhs, dfb_bin_rhs, dfb_out ISCLOSE_RT_ARG_FWD);
        });
#if A_HELD
    if (holding_lhs) {
        dfb_held_lhs.pop_front(1);
    }
#endif
#if B_HELD
    if (holding_rhs) {
        dfb_held_rhs.pop_front(1);
    }
#endif
#else
    const uint32_t num_full_chunks = my_tiles / num_tiles_per_cycle;
    for (uint32_t chunk = 0; chunk < num_full_chunks; ++chunk) {
        process_sfpu_tiles(
            num_tiles_per_cycle, dfb_pre_lhs, dfb_bin_lhs, dfb_pre_rhs, dfb_bin_rhs, dfb_out ISCLOSE_RT_ARG_FWD);
    }
    // The batch need not divide a thread's share; a remainder left behind would hang the writer or leave
    // borrowed output tiles uncomputed.
    const uint32_t remainder = my_tiles % num_tiles_per_cycle;
    if (remainder > 0) {
        process_sfpu_tiles(remainder, dfb_pre_lhs, dfb_bin_lhs, dfb_pre_rhs, dfb_bin_rhs, dfb_out ISCLOSE_RT_ARG_FWD);
    }
#endif
#if A_VALUE
    dfb_post_lhs.pop_front(1);
#endif
#if B_VALUE
    dfb_post_rhs.pop_front(1);
#endif
#else
    // No borrowed ring: a shard smaller than C lives entirely in the tail rings.
#if !BINARY_SFPU_SRCS
    compute_kernel_hw_startup(static_cast<uint32_t>(dfb::pre_lhs_tail), static_cast<uint32_t>(dfb::out_tail));
#endif
#ifdef BINARY_SFPU_OP_TAG
    SfpuBinaryTail::init();
#else
    BINARY_SFPU_INIT
#endif
#endif
#if TAIL_TILES
#if HAS_ACTIVATIONS(LHS) or HAS_ACTIVATIONS(RHS) or HAS_ACTIVATIONS(POST) or defined(PACK_RELU)
#error "the tail rings carry no activation chain or fused RELU: the factory runs no tail beside one"
#endif
    // A borrowed shard's tiles past the largest multiple of C: one tail entry per compute thread. A thread
    // past TAIL_TILES computes on padding, which the writer drops.
    {
        DataflowBuffer dfb_tail_lhs(dfb_tail_lhs_id);
        DataflowBuffer dfb_tail_rhs(dfb_tail_rhs_id);
        DataflowBuffer dfb_tail_out(dfb_tail_out_id);
#if !BINARY_SFPU_SRCS
        // pack_tile keeps writing to the ring the packer was set up for, whatever id it is given, so
        // retarget it; the format is the output's already.
        pack_init(dfb_tail_out_id);
#endif
        dfb_tail_lhs.wait_front(1);
        dfb_tail_rhs.wait_front(1);
        dfb_tail_out.reserve_back(1);
#if BINARY_SFPU_SRCS
        SfpuBinaryTail::unpack(dfb_tail_lhs, dfb_tail_rhs);
        SfpuBinaryTail::pack(dfb_tail_out);
        SfpuBinaryTail::tile();
#else
        tile_regs_acquire();
        // One Dest loan per copy, as in the main path: on a float32/bfloat16 pair one copy unpacks to Dest and the
        // other is MATH's datacopy from SrcA, and one loan must not cover both writers.
        copy_init(dfb_tail_lhs_id);
        tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
        copy_tile(dfb_tail_lhs_id, 0, 0);
        tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
        reconfig_data_format_srca(dfb_tail_lhs_id, dfb_tail_rhs_id);
        copy_init(dfb_tail_rhs_id);
        tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
        copy_tile(dfb_tail_rhs_id, 0, 1);
        tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
#ifdef BINARY_SFPU_OP_TAG
        tile_regs_borrow<DstClient::MATH, DstClient::SFPU>();
        SfpuBinaryTail::tile(0 /*idst0*/, 1 /*idst1*/, 0 /*odst*/);
        tile_regs_return<DstClient::MATH, DstClient::SFPU>();
#elif ISCLOSE_OP
        BINARY_SFPU_OP(0, 1, 0, rtol_bits, atol_bits);
#else
        BINARY_SFPU_OP(0, 1, 0);
#endif
        reconfig_data_format_srca(dfb_tail_rhs_id, dfb_tail_lhs_id);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, dfb_tail_out_id);
        tile_regs_release();
#endif
        dfb_tail_out.push_back(1);
        dfb_tail_lhs.pop_front(1);
        dfb_tail_rhs.pop_front(1);
    }
#endif
}
