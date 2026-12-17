// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstdint>

#include "ckernel.h"
#include "llk_defs.h"
#include "tensor_shape.h"

// === L1 layout for perf tests ===
//
// Stimuli buffers are addressed through the generated buffer_A/B/Res operands (StimuliConfig.STIMULI_L1_ADDRESS_PERF
// is the first one), the same way as in the functional tests. The perf-counter region below must stay disjoint
// from them. Only the matmul sweeps check that (matmul_fits_l1); the other sweeps are small enough that their
// largest result buffer ends below it, so a wider sweep needs its own check. The perf-counter macros are only
// defined when perf counters are compiled (the counter machinery in counters.h is gated by the same flag).

// Perf-counter shared config + per-zone data. Must stay below the profiler boundary at
// 0x16AFF0 (asserted in counters.h) and must not overlap the stimuli buffers; both builds use it.
// The Tensix inventory must fit the config and data words (counters.h asserts it). The RISC-V monitor keeps one block per
// thread in each zone, four threads for Quasar's four TRISCs (three on the others) of eight words (seven used, one spare);
// the tile counters keep one block per launch (counters.h lays them out).
#define PERF_COUNTERS_BASE_ADDR          0x169000
#define PERF_COUNTERS_CONFIG_WORDS       128
#define PERF_COUNTERS_DATA_WORDS         128
#define PERF_COUNTERS_BANK_CYCLES_WORDS  5
#define PERF_COUNTERS_RISCV_THREADS      4
#define PERF_COUNTERS_RISCV_THREAD_WORDS 8
#define PERF_COUNTERS_TILE_VALUE_WORDS   32
#define PERF_COUNTERS_LAUNCH_BLOCK_WORDS (4 + 2 * PERF_COUNTERS_TILE_VALUE_WORDS)

enum class PerfRunType
{
    L1_TO_L1,
    UNPACK_ISOLATE,
    MATH_ISOLATE,
    PACK_ISOLATE,
    SFPU_ISOLATE
};

// The PACK_ISOLATE and L1_CONGESTION pack loops release every dest section as tile_regs_release does in production
// (Wormhole only for now: without the drain its four packers can lock into their slow pattern for the whole loop)
#if defined(ARCH_WORMHOLE)
constexpr bool PERF_PACK_SECTION_RELEASE = true;
#else
constexpr bool PERF_PACK_SECTION_RELEASE = false;
#endif

// The run types whose source mock goes through the MOP expander: on Wormhole, MATH_ISOLATE's unpack mock and
// UNPACK_ISOLATE's math mock. Every other caller (other run types, Blackhole, Quasar) keeps the RISC-V loop mocks below.
template <PerfRunType RUN_TYPE>
constexpr bool perf_mock_mop()
{
#if defined(ARCH_WORMHOLE)
    return RUN_TYPE == PerfRunType::UNPACK_ISOLATE || RUN_TYPE == PerfRunType::MATH_ISOLATE;
#else
    return false;
#endif
}

#if defined(ARCH_WORMHOLE)
#include "ckernel_template.h"

// Wormhole isolate mocks: the partner that feeds (unpack mock) or drains (math mock) the measured thread hands its
// source handshakes to its own MOP expander: up to 128 per MOP (template 0), or a whole burst and run pattern in a few MOPs
// (template 1 with the burst in the replay buffer). Its RISC-V pushes a few instructions per MOP rather than looping once
// per handshake, so the measured thread waits only for the handshakes themselves. A handshake is the same STALLWAIT +
// SETDVALID / CLEARDVALID pair as in the RISC-V loop mocks below.
namespace llk_perf_mock
{
// The sources one handshake gives (SETDVALID) or takes back (CLEARDVALID): bit 0 SrcA, bit 1 SrcB
constexpr std::uint32_t SRC_A  = 1;
constexpr std::uint32_t SRC_B  = 2;
constexpr std::uint32_t SRC_AB = SRC_A | SRC_B;

constexpr std::uint32_t REPLAY_HANDSHAKES = 32 / 2;        // the replay buffer's 32 instructions, a STALLWAIT and a flip each
constexpr std::uint32_t MOP_LOOP_MAX      = (1u << 7) - 1; // the MOP expander's 7 bit loop counters
constexpr std::uint32_t ZMASK_BITS        = 32;            // template 0's zmask: one handshake kind per iteration
constexpr std::uint32_t MAX_MOPS          = 32;            // template 1 MOPs one segments() pushes back to back

// The producer (unpack mock) waits on TDMA for the sources to be cleared, the consumer (math mock) on MATH for them to be valid
template <bool PRODUCE>
constexpr std::uint32_t stall_unit()
{
    return PRODUCE ? ckernel::p_stall::STALL_TDMA : ckernel::p_stall::STALL_MATH;
}

template <bool PRODUCE>
constexpr std::uint32_t src_a_condition()
{
    return PRODUCE ? ckernel::p_stall::SRCA_CLR : ckernel::p_stall::SRCA_VLD;
}

// SrcB's condition is SrcA's one bit up, so the SRC_A / SRC_B bits times SrcA's condition give the condition for both
static_assert(ckernel::p_stall::SRCB_CLR == ckernel::p_stall::SRCA_CLR << 1 && ckernel::p_stall::SRCB_VLD == ckernel::p_stall::SRCA_VLD << 1);

template <bool PRODUCE>
constexpr std::uint32_t wait_op(const std::uint32_t srcs)
{
    return TT_OP_STALLWAIT(stall_unit<PRODUCE>(), srcs * src_a_condition<PRODUCE>());
}

template <bool PRODUCE>
constexpr std::uint32_t flip_op(const std::uint32_t srcs)
{
    return PRODUCE ? TT_OP_SETDVALID(srcs) : TT_OP_CLEARDVALID(srcs, 0);
}

// Template 0 with one handshake per iteration, of kind0 where the zmask bit is 0 and of kind1 where it is 1, and the
// zmask's high half (an instruction in the stream). Each mock programs it once, before its first MOP.
template <bool PRODUCE>
inline void program(const std::uint32_t kind0, const std::uint32_t kind1, const std::uint32_t mask_hi)
{
    // A0 and B one handshake, skip A and skip B the other; no A1-A3 (program() syncs on the MOPs in flight first)
    ckernel::ckernel_unpack_template(
        true, false, wait_op<PRODUCE>(kind0), TT_OP_NOP, TT_OP_NOP, TT_OP_NOP, wait_op<PRODUCE>(kind1), flip_op<PRODUCE>(kind0), flip_op<PRODUCE>(kind1))
        .program();
    TT_MOP_CFG(mask_hi);
}

// A loop count for the MOP expander's 7 bit loop counters that divides n: n itself up to 127, else its largest power of two
// factor (at most 64), times 3 when that still fits and divides
inline std::uint32_t mop_loops(const std::uint32_t n)
{
    if (n <= MOP_LOOP_MAX)
    {
        return n;
    }
    std::uint32_t loops = std::min(n & (~n + 1), (MOP_LOOP_MAX + 1) / 2);
    if (loops * 3 <= MOP_LOOP_MAX && (n / loops) % 3 == 0)
    {
        loops *= 3;
    }
    return loops;
}

// periods x (a burst of `burst` handshakes of kind `once` and a run of `run` handshakes of kind `each`), the producer giving
// the burst first and the consumer taking it back last, in at most MAX_MOPS MOPs of template 1, pushed back to back: the
// mock's RISC-V is done pushing long before the stream ends. A period of up to REPLAY_HANDSHAKES is replayed whole from the
// replay buffer by the inner loop (up to 127 x 127 periods per MOP). SPLIT (the consumer only) also replays a period of up to
// 2 x REPLAY_HANDSHAKES - burst whole: its period - REPLAY_HANDSHAKES leading `each` handshakes, then the buffer's
// REPLAY_HANDSHAKES suffix. A longer period replays the burst around the run (up to 127 periods per MOP). Returns false if
// it does not fit.
template <bool PRODUCE, bool SPLIT = false>
inline bool segments(const std::uint32_t once, const std::uint32_t burst, const std::uint32_t each, const std::uint32_t run, const std::uint32_t periods)
{
    static_assert(!SPLIT || !PRODUCE, "split replays the run's head before the burst, which only the consumer takes last");
    constexpr std::uint32_t HALF = REPLAY_HANDSHAKES;
    const std::uint32_t period   = burst + run;
    if (run == 0 || burst == 0 || burst > HALF || periods == 0 || (period > HALF && run > MOP_LOOP_MAX))
    {
        return false;
    }
    const bool split = SPLIT && period > HALF && period + burst <= 2 * HALF, whole = period <= HALF || split;
    const std::uint32_t inner = whole ? mop_loops(periods) : run;
    const std::uint32_t outer = whole ? mop_loops(periods / inner) : mop_loops(periods);
    const std::uint32_t mops  = whole ? periods / inner / outer : periods / outer;
    if (mops > MAX_MOPS)
    {
        return false;
    }
    // the replay buffer, slots 0 ..: the whole period (split: HALF handshakes, the run's first period - HALF dropped), or the burst
    const std::uint32_t buffered = whole ? (split ? HALF : period) : burst;
    TT_REPLAY(0, 2 * buffered, 0, 1);
    for (std::uint32_t i = 0; i < buffered; i++)
    {
        const std::uint32_t kind  = !whole ? once : (PRODUCE ? (i < burst ? once : each) : (i < (split ? HALF - burst : run) ? each : once));
        ckernel::instrn_buffer[0] = wait_op<PRODUCE>(kind);
        ckernel::instrn_buffer[0] = flip_op<PRODUCE>(kind);
    }
    const std::uint32_t replay = TT_OP_REPLAY(0, 2 * buffered, 0, 0);
    if (whole) // inner loop: the period, replayed (split: the run's first period - HALF, then the buffer); no start or end instructions
    {
        ckernel::ckernel_template tmpl(outer, inner, split ? TT_OP_REPLAY(0, 2 * (period - HALF), 0, 0) : replay, split ? replay : TT_OP_NOP);
        tmpl.set_last_outer_loop_instr(replay);
        tmpl.set_last_inner_loop_instr(replay);
        tmpl.program(); // syncs on the MOPs in flight first
    }
    else // inner loop: the run, STALLWAIT and flip alternating; the burst replayed before (producer) or after (consumer) it
    {
        ckernel::ckernel_template tmpl(outer, inner, wait_op<PRODUCE>(each), flip_op<PRODUCE>(each));
        tmpl.set_start_op(PRODUCE ? replay : TT_OP_NOP);
        tmpl.set_end_op(PRODUCE ? TT_OP_NOP : replay);
        tmpl.program();
    }
    for (std::uint32_t i = 0; i < mops; i++)
    {
        TTI_MOP(1, 0, 0);
    }
    return true;
}

// count handshakes of one kind, 128 per MOP
template <bool PRODUCE>
inline void run(const std::uint32_t kind, std::uint32_t count)
{
    if (count == 0)
    {
        return; // like the loop mocks: no work leaves the MOP configuration alone
    }
    program<PRODUCE>(kind, kind, 0);
    for (; count >= MOP_LOOP_MAX + 1; count -= MOP_LOOP_MAX + 1)
    {
        TTI_MOP(0, MOP_LOOP_MAX, 0);
    }
    if (count != 0)
    {
        TT_MOP(0, count - 1, 0);
    }
}

// periods x period handshakes, handshake j of each period of kind1 where bit j of pattern is set (period <= 32): as many
// whole periods per MOP as its 32 bit zmask holds
template <bool PRODUCE>
inline void stream(const std::uint32_t kind0, const std::uint32_t kind1, const std::uint32_t pattern, const std::uint32_t period, std::uint32_t periods)
{
    LLK_ASSERT(period >= 1 && period <= ZMASK_BITS, "a period fits the zmask");
    if (periods == 0)
    {
        return;
    }
    const std::uint32_t per_mop = ZMASK_BITS / period;
    std::uint32_t mask          = 0;
    for (std::uint32_t i = 0; i < per_mop; i++)
    {
        mask |= pattern << (i * period);
    }
    program<PRODUCE>(kind0, kind1, mask >> 16);
    const std::uint32_t mop = TT_OP_MOP(0, per_mop * period - 1, mask & 0xFFFF);
    for (; periods >= per_mop; periods -= per_mop)
    {
        ckernel::instrn_buffer[0] = mop;
    }
    if (periods != 0)
    {
        TT_MOP(0, periods * period - 1, mask & 0xFFFF);
    }
}

// periods x (paired handshakes of both sources, then b_only SrcB ones), the same order on both sides
template <bool PRODUCE>
inline void ab_then_b(const std::uint32_t paired, const std::uint32_t b_only, const std::uint32_t periods)
{
    const std::uint32_t period = paired + b_only;
    LLK_ASSERT(period <= ZMASK_BITS, "a period fits the zmask");
    if (period == 0 || period > ZMASK_BITS)
    {
        return; // also without LLK_ASSERT: a period over the zmask would make stream() loop forever
    }
    // SrcB where bit j is set; no shifts by 32 for an all-paired or an all-B period
    const std::uint32_t pattern = b_only == 0 ? 0u : (b_only == ZMASK_BITS ? ~0u : ((1u << b_only) - 1) << paired);
    stream<PRODUCE>(SRC_AB, SRC_B, pattern, period, periods);
}

// The matmul mocks' Wormhole scheme (see _perf_unpack_matmul_mock): per kt step, the reused tiles two at a time, each
// burst followed (unpack) or preceded (math) by the reloaded tiles. kind0 = reload, kind1 = reuse.
template <bool PRODUCE>
inline void matmul(
    const std::uint32_t loop_factor, const std::uint32_t rt_dim, const std::uint32_t kt_dim, const std::uint32_t ct_dim, const std::uint32_t num_blocks)
{
    if (loop_factor == 0 || rt_dim == 0 || kt_dim == 0 || ct_dim == 0 || num_blocks == 0)
    {
        return; // like the loop mocks: no work
    }
    LLK_ASSERT(
        static_cast<std::uint64_t>(loop_factor) * num_blocks * kt_dim * ((std::min(ct_dim, rt_dim) + 1) / 2) <= 0xFFFFFFFFu,
        "the handshake counts fit 32 bits");
    const std::uint32_t reuse       = ct_dim >= rt_dim ? SRC_B : SRC_A;
    const std::uint32_t reload      = ct_dim >= rt_dim ? SRC_A : SRC_B;
    const std::uint32_t reuse_loop  = std::min(ct_dim, rt_dim);
    const std::uint32_t reload_loop = std::max(ct_dim, rt_dim);
    std::uint32_t pattern           = 0;
    std::uint32_t period            = 0;
    for (std::uint32_t reuse_iter = 0; reuse_iter < reuse_loop; reuse_iter += 2)
    {
        const std::uint32_t burst = std::min(static_cast<std::uint32_t>(2), reuse_loop - reuse_iter);
        if (period + burst + reload_loop <= ZMASK_BITS)
        {
            pattern |= ((1u << burst) - 1) << (PRODUCE ? period : period + reload_loop);
        }
        period += burst + reload_loop;
    }
    const std::uint32_t steps = loop_factor * num_blocks * kt_dim;
    if ((reuse_loop == 1 || reuse_loop % 2 == 0) &&
        segments<PRODUCE, !PRODUCE>(reuse, std::min(static_cast<std::uint32_t>(2), reuse_loop), reload, reload_loop, steps * ((reuse_loop + 1) / 2)))
    {
        return;
    }
    if (period <= ZMASK_BITS)
    {
        return stream<PRODUCE>(reload, reuse, pattern, period, steps);
    }
    // a kt step longer than the zmask: one MOP per burst and one per reload run
    program<PRODUCE>(reload, reuse, 0);
    for (std::uint32_t step = 0; step < steps; step++)
    {
        for (std::uint32_t reuse_iter = 0; reuse_iter < reuse_loop; reuse_iter += 2)
        {
            const std::uint32_t burst = std::min(static_cast<std::uint32_t>(2), reuse_loop - reuse_iter);
            if constexpr (PRODUCE)
            {
                TT_MOP(0, burst - 1, (1u << burst) - 1);
            }
            for (std::uint32_t left = reload_loop; left != 0;)
            {
                const std::uint32_t count = std::min(left, static_cast<std::uint32_t>(128));
                TT_MOP(0, count - 1, 0);
                left -= count;
            }
            if constexpr (!PRODUCE)
            {
                TT_MOP(0, burst - 1, (1u << burst) - 1);
            }
        }
    }
}

// periods x (one SrcB handshake and a_count SrcA ones): the producer gives B first, the consumer takes it back last
template <bool PRODUCE>
inline void srcb_reuse(const std::uint32_t a_count, std::uint32_t periods)
{
    if (segments<PRODUCE>(SRC_B, 1, SRC_A, a_count, periods))
    {
        return;
    }
    if (a_count < 32)
    {
        return stream<PRODUCE>(SRC_A, SRC_B, PRODUCE ? 1 : 1u << a_count, a_count + 1, periods);
    }
    program<PRODUCE>(SRC_A, SRC_B, 0);
    for (; periods != 0; periods--)
    {
        if constexpr (PRODUCE)
        {
            TTI_MOP(0, 0, 1);
        }
        for (std::uint32_t left = a_count; left != 0;)
        {
            const std::uint32_t count = std::min(left, static_cast<std::uint32_t>(128));
            TT_MOP(0, count - 1, 0);
            left -= count;
        }
        if constexpr (!PRODUCE)
        {
            TTI_MOP(0, 0, 1);
        }
    }
}
} // namespace llk_perf_mock
#endif

// eltwise_binary_test.cpp's source mock as one stream: COL reuses a SrcB per face row, SCALAR per tile, NONE and ROW hand
// over both sources per face. Wormhole isolate mocks only.
template <bool PRODUCE, ckernel::BroadcastType BTYPE>
inline void _perf_mock_binary_(const std::uint32_t tiles, const std::uint32_t num_faces_r, const std::uint32_t num_faces_c)
{
#if defined(ARCH_WORMHOLE)
    if constexpr (BTYPE == ckernel::BroadcastType::COL)
    {
        llk_perf_mock::srcb_reuse<PRODUCE>(num_faces_c, tiles * num_faces_r);
    }
    else if constexpr (BTYPE == ckernel::BroadcastType::SCALAR)
    {
        llk_perf_mock::srcb_reuse<PRODUCE>(num_faces_r * num_faces_c, tiles);
    }
    else
    {
        llk_perf_mock::run<PRODUCE>(llk_perf_mock::SRC_AB, tiles * num_faces_r * num_faces_c);
    }
#endif
}

// periods x (one SrcB handshake and a_count SrcA ones), the producer giving B first and the consumer taking it back last.
// Wormhole isolate mocks only.
template <bool PRODUCE>
inline void _perf_mock_srcb_reuse_(const std::uint32_t a_count, const std::uint32_t periods)
{
#if defined(ARCH_WORMHOLE)
    llk_perf_mock::srcb_reuse<PRODUCE>(a_count, periods);
#endif
}

#if defined(ARCH_BLACKHOLE)
// Blackhole gives a source with UNPACR_NOP, which waits like an UNPACR for the bank the unpacker writes next, zeroes it
// and sets it valid, as the rest of the Blackhole LLK does. SETDVALID after an unpack to Dest moves the SrcA bank math
// reads without moving the one unpacks write, and gives the bank the format of the last UNPACR rather than
// the unpacker's configured one.
inline void _perf_unpack_zero_set_valid_(const bool set_a, const bool set_b)
{
    using nop = ckernel::p_unpacr_nop;
    if (set_a)
    {
        TTI_UNPACR_NOP(
            ckernel::p_srcs::SrcA,
            0 /*Stream_Id*/,
            0 /*Msg_Clr_Cnt*/,
            nop::SET_DVALID,
            0 /*Clr_to1_fmt_Ctrl*/,
            nop::WAIT_LIKE_UNPACR,
            0 /*Bank_Clr_Ctrl*/,
            0 /*Src_ClrVal_Ctrl*/,
            nop::UNP_ZEROSRC);
    }
    if (set_b)
    {
        TTI_UNPACR_NOP(
            ckernel::p_srcs::SrcB,
            0 /*Stream_Id*/,
            0 /*Msg_Clr_Cnt*/,
            nop::SET_DVALID,
            0 /*Clr_to1_fmt_Ctrl*/,
            nop::WAIT_LIKE_UNPACR,
            0 /*Bank_Clr_Ctrl*/,
            0 /*Src_ClrVal_Ctrl*/,
            nop::UNP_ZEROSRC);
    }
}
#endif

inline void _perf_unpack_set_valid(std::uint32_t source)
{
    std::uint32_t set_a = source == ckernel::p_srcs::SrcA ? 1 : 0;
    std::uint32_t set_b = source == ckernel::p_srcs::SrcB ? 1 : 0;

    std::uint32_t wait_clear_a = set_a ? ckernel::p_stall::SRCA_CLR : 0;
    std::uint32_t wait_clear_b = set_b ? ckernel::p_stall::SRCB_CLR : 0;

#ifdef ARCH_QUASAR
    (void)wait_clear_a;
    (void)wait_clear_b;
    // UNPACR_NOP's set-dvalid-only form (encoding 2) stalling on UNP_STALL_UNP_WR waits for the bank the unpacker
    // writes next to be free and then sets it valid: the same handshake as the STALLWAIT and SETDVALID below, in one
    // instruction that also keeps the unpacker's bank sequencing
    if (set_a)
    {
        TT_UNPACR_NOP(ckernel::p_unpacr::UNP_A, 1 /*Set_Dvalid*/, ckernel::p_unpacr::UNP_STALL_UNP_WR, 0, 0, ckernel::p_unpacr::UNP_SET_DVALID);
    }
    if (set_b)
    {
        TT_UNPACR_NOP(ckernel::p_unpacr::UNP_B, 1 /*Set_Dvalid*/, ckernel::p_unpacr::UNP_STALL_UNP_WR, 0, 0, ckernel::p_unpacr::UNP_SET_DVALID);
    }

#elif defined(ARCH_BLACKHOLE)
    (void)wait_clear_a;
    (void)wait_clear_b;
    _perf_unpack_zero_set_valid_(set_a, set_b);

#else
    TT_STALLWAIT(ckernel::p_stall::STALL_TDMA, wait_clear_a | wait_clear_b);
    TT_SETDVALID((set_b << 1) | set_a);

#endif
}

inline void _perf_math_clear_valid(std::uint32_t source)
{
    std::uint32_t clear_a = source == ckernel::p_srcs::SrcA ? 1 : 0;
    std::uint32_t clear_b = source == ckernel::p_srcs::SrcB ? 1 : 0;

    std::uint32_t wait_valid_a = clear_a ? ckernel::p_stall::SRCA_VLD : 0;
    std::uint32_t wait_valid_b = clear_b ? ckernel::p_stall::SRCB_VLD : 0;

#ifdef ARCH_QUASAR
    TT_STALLWAIT(ckernel::p_stall::STALL_MATH, wait_valid_a, wait_valid_b, 0);
    TT_CLEARDVALID((clear_b << 1) | clear_a, 0, 0, 0, 0, 0);

#else
    TT_STALLWAIT(ckernel::p_stall::STALL_MATH, wait_valid_a | wait_valid_b);
    TT_CLEARDVALID((clear_b << 1) | clear_a, 0);

#endif
}

// The source handshakes as a RISC-V loop, one per iteration. The _stream_ versions below take the run type and use the MOP
// stream where it serves it (perf_mock_mop); a caller that stays on the loop calls these by name.
template <bool set_a, bool set_b>
inline void _perf_unpack_loop_set_valid(std::uint32_t iterations)
{
    while (iterations-- > 0)
    {
        constexpr std::uint32_t cond_clear_a = set_a ? ckernel::p_stall::SRCA_CLR : 0;
        constexpr std::uint32_t cond_clear_b = set_b ? ckernel::p_stall::SRCB_CLR : 0;

#ifdef ARCH_QUASAR
        // See _perf_unpack_set_valid
        (void)cond_clear_a;
        (void)cond_clear_b;
        if constexpr (set_a)
        {
            TTI_UNPACR_NOP(ckernel::p_unpacr::UNP_A, 1 /*Set_Dvalid*/, ckernel::p_unpacr::UNP_STALL_UNP_WR, 0, 0, ckernel::p_unpacr::UNP_SET_DVALID);
        }
        if constexpr (set_b)
        {
            TTI_UNPACR_NOP(ckernel::p_unpacr::UNP_B, 1 /*Set_Dvalid*/, ckernel::p_unpacr::UNP_STALL_UNP_WR, 0, 0, ckernel::p_unpacr::UNP_SET_DVALID);
        }
#elif defined(ARCH_BLACKHOLE)
        (void)cond_clear_a;
        (void)cond_clear_b;
        _perf_unpack_zero_set_valid_(set_a, set_b);
#else
        TTI_STALLWAIT(ckernel::p_stall::STALL_TDMA, cond_clear_a | cond_clear_b);
        TTI_SETDVALID((set_b << 1) | set_a);
#endif
    }
}

template <bool clear_a, bool clear_b>
inline void _perf_math_loop_clear_valid(std::uint32_t iterations)
{
    while (iterations-- > 0)
    {
        constexpr std::uint32_t cond_valid_a = clear_a ? ckernel::p_stall::SRCA_VLD : 0;
        constexpr std::uint32_t cond_valid_b = clear_b ? ckernel::p_stall::SRCB_VLD : 0;
#ifdef ARCH_QUASAR
        TTI_STALLWAIT(ckernel::p_stall::STALL_MATH, cond_valid_a, cond_valid_b, 0);
        TTI_CLEARDVALID((clear_b << 1) | clear_a, 0, 0, 0, 0, 0);
#else
        TTI_STALLWAIT(ckernel::p_stall::STALL_MATH, cond_valid_a | cond_valid_b);
        TTI_CLEARDVALID((clear_b << 1) | clear_a, 0);
#endif
    }
}

// iterations source handshakes for the run type RUN_TYPE: one MOP stream on Wormhole isolate runs, else the RISC-V loop
template <bool set_a, bool set_b, PerfRunType RUN_TYPE>
inline void _perf_unpack_stream_set_valid(std::uint32_t iterations)
{
#if defined(ARCH_WORMHOLE)
    if constexpr (perf_mock_mop<RUN_TYPE>())
    {
        return llk_perf_mock::run<true>((set_b ? llk_perf_mock::SRC_B : 0) | (set_a ? llk_perf_mock::SRC_A : 0), iterations);
    }
#endif
    _perf_unpack_loop_set_valid<set_a, set_b>(iterations);
}

template <bool clear_a, bool clear_b, PerfRunType RUN_TYPE>
inline void _perf_math_stream_clear_valid(std::uint32_t iterations)
{
#if defined(ARCH_WORMHOLE)
    if constexpr (perf_mock_mop<RUN_TYPE>())
    {
        return llk_perf_mock::run<false>((clear_b ? llk_perf_mock::SRC_B : 0) | (clear_a ? llk_perf_mock::SRC_A : 0), iterations);
    }
#endif
    _perf_math_loop_clear_valid<clear_a, clear_b>(iterations);
}

// reuse_dir of the matmul mocks: 0 holds the operand the block shape picks, 1 and 2 force the held operand, 4 holds two rows of in0, 6 two columns of in1
constexpr std::uint32_t PERF_REUSE_SHAPE = 0;
constexpr std::uint32_t PERF_REUSE_B     = 1;
constexpr std::uint32_t PERF_REUSE_A     = 2;
constexpr std::uint32_t PERF_REUSE_B_TWO = 4;
constexpr std::uint32_t PERF_REUSE_A_TWO = 6;

inline bool _perf_matmul_reuse_dir_valid(const std::uint32_t reuse_dir)
{
    return reuse_dir == PERF_REUSE_SHAPE || reuse_dir == PERF_REUSE_B || reuse_dir == PERF_REUSE_A || reuse_dir == PERF_REUSE_B_TWO ||
           reuse_dir == PERF_REUSE_A_TWO;
}

// true when the mocks hold SrcB (reuse_b) and when they hold two tiles at a time (two_row)
inline bool _perf_matmul_reuse_b(const std::uint32_t reuse_dir, const std::uint32_t rt_dim, const std::uint32_t ct_dim)
{
    return reuse_dir == PERF_REUSE_SHAPE ? ct_dim >= rt_dim : (reuse_dir == PERF_REUSE_B || reuse_dir == PERF_REUSE_B_TWO);
}

inline bool _perf_matmul_two_row(const std::uint32_t reuse_dir)
{
    return reuse_dir == PERF_REUSE_B_TWO || reuse_dir == PERF_REUSE_A_TWO;
}

// periods x (paired handshakes of both sources, then b_only SrcB ones): one MOP stream on Wormhole isolate runs, else the RISC-V loop
template <PerfRunType RUN_TYPE>
inline void _perf_unpack_stream_ab_then_b(const std::uint32_t paired, const std::uint32_t b_only, const std::uint32_t periods)
{
#if defined(ARCH_WORMHOLE)
    if constexpr (perf_mock_mop<RUN_TYPE>())
    {
        return llk_perf_mock::ab_then_b<true>(paired, b_only, periods);
    }
#endif
    for (std::uint32_t period = 0; period < periods; ++period)
    {
        _perf_unpack_loop_set_valid<true /*set_a*/, true /*set_b*/>(paired);
        _perf_unpack_loop_set_valid<false /*set_a*/, true /*set_b*/>(b_only);
    }
}

template <PerfRunType RUN_TYPE>
inline void _perf_math_stream_ab_then_b(const std::uint32_t paired, const std::uint32_t b_only, const std::uint32_t periods)
{
#if defined(ARCH_WORMHOLE)
    if constexpr (perf_mock_mop<RUN_TYPE>())
    {
        return llk_perf_mock::ab_then_b<false>(paired, b_only, periods);
    }
#endif
    for (std::uint32_t period = 0; period < periods; ++period)
    {
        _perf_math_loop_clear_valid<true /*clear_a*/, true /*clear_b*/>(paired);
        _perf_math_loop_clear_valid<false /*clear_a*/, true /*clear_b*/>(b_only);
    }
}

#if defined(LLK_TRISC_MATH) && !defined(ARCH_QUASAR)
#include "cmath_common.h"

// UNPACK_ISOLATE math stand-in for unpack to dest with 32-bit input: only the Dest handshake the datacopy does per tile, at
// dst_first + tile % dst_count in each loop. Only called where perf_mock_mop holds (Wormhole): Blackhole's datacopy also zeroes
// Dest per face, so its stand-in keeps it.
inline void _perf_math_unpack_to_dest_handshakes(
    const std::uint32_t loops, const std::uint32_t tiles, const std::uint32_t dst_count, const std::uint32_t dst_first = 0)
{
    for (std::uint32_t loop = 0; loop < loops; ++loop)
    {
        for (std::uint32_t tile = 0; tile < tiles; ++tile)
        {
            ckernel::math::math_unpack_to_dest_math_ready();
            ckernel::math::set_dst_write_addr<ckernel::DstTileShape::Tile32x32, ckernel::UnpackDestination::DestReg>(dst_first + tile % dst_count);
            ckernel::math::math_unpack_to_dest_tile_ready();
        }
    }
}
#endif

#if defined(LLK_TRISC_UNPACK) && !defined(ARCH_QUASAR)
#include "cunpack_common.h"

// MATH_ISOLATE unpack stand-in for unpack to dest with 32-bit input: the unpack thread's half of the per-tile handshake, without
// reading L1 or touching the unpacker config. Takes math's Dest index from the mailbox, waits for the Dest slot, then posts
// UNPACK_TO_DEST to release the tile; the datacopy's math_unpack_to_dest_math_ready / math_unpack_to_dest_tile_ready pair blocks on it.
// math_risc_ack (Blackhole) is the handshake of the real math thread: false waits for the math thread's MATH_DONE post and takes it (the
// default pair of _llk_unpack_A_ and of the datacopy), true is main's wait, paired with a math thread that takes its MATH_DONE post back
// itself (u2d_math_risc_ack, math_unpack_to_dest_math_ready_risc_ack). A stand-in that speaks the other one leaves MATH_DONE posted and
// the math thread's next post never lands.
template <bool math_risc_ack = false>
inline void _perf_unpack_to_dest_handshakes(const std::uint32_t tiles = 1)
{
    for (std::uint32_t tile = 0; tile < tiles; ++tile)
    {
        (void)ckernel::mailbox_read(ckernel::ThreadId::MathThreadId);
#if defined(ARCH_BLACKHOLE)
        if constexpr (math_risc_ack)
        {
            ckernel::unpacker::wait_for_dest_available_unpack_to_dest_max();
        }
        else
        {
            ckernel::unpacker::wait_for_dest_available();
        }
#else
        ckernel::unpacker::wait_for_dest_available();
#endif
        ckernel::t6_semaphore_post<ckernel::p_stall::UNPACK0>(ckernel::semaphore::UNPACK_TO_DEST);
    }
}
#endif

template <PerfRunType RUN_TYPE>
inline void _perf_unpack_matmul_mock(
    std::uint32_t loop_factor, std::uint32_t rt_dim, std::uint32_t kt_dim, std::uint32_t ct_dim, std::uint32_t num_blocks = 1, std::uint32_t reuse_dir = 0)
{
    LLK_ASSERT(_perf_matmul_reuse_dir_valid(reuse_dir), "reuse_dir is 0, 1, 2, 4 or 6");
#if defined(ARCH_WORMHOLE)
    if constexpr (perf_mock_mop<RUN_TYPE>())
    {
        // a forced reuse direction takes the reuse aware loop below: the mock's shortcut follows the block shape
        if (reuse_dir == PERF_REUSE_SHAPE)
        {
            return llk_perf_mock::matmul<true>(loop_factor, rt_dim, kt_dim, ct_dim, num_blocks);
        }
    }
#endif
    for (std::uint32_t loop = 0; loop < loop_factor; loop++)
    {
        for (std::uint32_t block = 0; block < num_blocks; ++block)
        {
            for (std::uint32_t j = 0; j < kt_dim; j++)
            {
                [[maybe_unused]] const bool two_row = _perf_matmul_two_row(reuse_dir);
                const bool reuse_b                  = _perf_matmul_reuse_b(reuse_dir, rt_dim, ct_dim);
                const std::uint32_t reuse_reg       = reuse_b ? ckernel::p_srcs::SrcB : ckernel::p_srcs::SrcA;
                const std::uint32_t reuse_loop      = reuse_b ? rt_dim : ct_dim;

                const std::uint32_t reload_reg  = reuse_b ? ckernel::p_srcs::SrcA : ckernel::p_srcs::SrcB;
                const std::uint32_t reload_loop = reuse_b ? ct_dim : rt_dim;

#ifdef ARCH_WORMHOLE

                /*
                 * WORMHOLE SCHEME:
                 * Utilizes both source register banks to maximize throughput.
                 * IF CT_DIM >= RT_DIM ->
                 *   SRCB, SRCB, SRCA * CT_DIM, SRCB, SRCB, ...
                 * ELSE ->
                 *   SRCA, SRCA, SRCB * RT_DIM, SRCA, SRCA, ...
                 */

                std::uint32_t reuse_iter = 0;
                while (reuse_iter < reuse_loop)
                {
                    const std::uint32_t reuse_burst = std::min(static_cast<std::uint32_t>(2), reuse_loop - reuse_iter);

                    for (std::uint32_t i = 0; i < reuse_burst; i++)
                    {
                        _perf_unpack_set_valid(reuse_reg);
                    }

                    for (std::uint32_t i = 0; i < reload_loop; i++)
                    {
                        _perf_unpack_set_valid(reload_reg);
                    }

                    reuse_iter += reuse_burst;
                }
#endif

#if defined(ARCH_BLACKHOLE) || defined(ARCH_QUASAR)

                /*
                 * BLACKHOLE/QUASAR SCHEME:
                 * Utilizes only one source register bank.
                 * IF CT_DIM >= RT_DIM ->
                 *   SRCB, SRCA * CT_DIM, SRCB, SRCA * CT_DIM, ...
                 * ELSE ->
                 *   SRCA, SRCB * RT_DIM, SRCA, SRCB * RT_DIM, ...
                 */

                // two_row: two held tiles, then the streamed ones (each serves both held tiles); one held tile for an odd last one
                const std::uint32_t reuse_step = two_row ? 2 : 1;
                for (std::uint32_t reuse_iter = 0; reuse_iter < reuse_loop; reuse_iter += reuse_step)
                {
                    for (std::uint32_t i = 0; i < std::min(reuse_step, reuse_loop - reuse_iter); i++)
                    {
                        _perf_unpack_set_valid(reuse_reg);
                    }

                    for (std::uint32_t i = 0; i < reload_loop; i++)
                    {
                        _perf_unpack_set_valid(reload_reg);
                    }
                }
#endif
            }
        }
    }
}

template <PerfRunType RUN_TYPE>
inline void _perf_math_matmul_mock(
    std::uint32_t loop_factor, std::uint32_t rt_dim, std::uint32_t kt_dim, std::uint32_t ct_dim, std::uint32_t num_blocks = 1, std::uint32_t reuse_dir = 0)
{
    LLK_ASSERT(_perf_matmul_reuse_dir_valid(reuse_dir), "reuse_dir is 0, 1, 2, 4 or 6");
#if defined(ARCH_WORMHOLE)
    if constexpr (perf_mock_mop<RUN_TYPE>())
    {
        // a forced reuse direction takes the reuse aware loop below: the mock's shortcut follows the block shape
        if (reuse_dir == PERF_REUSE_SHAPE)
        {
            return llk_perf_mock::matmul<false>(loop_factor, rt_dim, kt_dim, ct_dim, num_blocks);
        }
    }
#endif
    for (std::uint32_t loop = 0; loop < loop_factor; loop++)
    {
        for (std::uint32_t block = 0; block < num_blocks; ++block)
        {
            for (std::uint32_t j = 0; j < kt_dim; j++)
            {
                [[maybe_unused]] const bool two_row = _perf_matmul_two_row(reuse_dir);
                const bool reuse_b                  = _perf_matmul_reuse_b(reuse_dir, rt_dim, ct_dim);
                const std::uint32_t reuse_reg       = reuse_b ? ckernel::p_srcs::SrcB : ckernel::p_srcs::SrcA;
                const std::uint32_t reuse_loop      = reuse_b ? rt_dim : ct_dim;

                const std::uint32_t reload_reg  = reuse_b ? ckernel::p_srcs::SrcA : ckernel::p_srcs::SrcB;
                const std::uint32_t reload_loop = reuse_b ? ct_dim : rt_dim;

#ifdef ARCH_WORMHOLE

                /*
                 * WORMHOLE SCHEME:
                 * Utilizes both source register banks to maximize throughput.
                 * IF CT_DIM >= RT_DIM ->
                 *  SRCA * CT_DIM, SRCB, SRCB, SRCA * CT_DIM, ...
                 * ELSE ->
                 *  SRCB * RT_DIM, SRCA, SRCA, SRCB * RT_DIM, ...
                 */

                std::uint32_t reuse_iter = 0;
                while (reuse_iter < reuse_loop)
                {
                    const std::uint32_t reuse_burst = std::min(static_cast<std::uint32_t>(2), reuse_loop - reuse_iter);

                    for (std::uint32_t i = 0; i < reload_loop; i++)
                    {
                        _perf_math_clear_valid(reload_reg);
                    }

                    for (std::uint32_t i = 0; i < reuse_burst; i++)
                    {
                        _perf_math_clear_valid(reuse_reg);
                    }

                    reuse_iter += reuse_burst;
                }
#endif

#if defined(ARCH_BLACKHOLE) || defined(ARCH_QUASAR)

                /*
                 * BLACKHOLE/QUASAR SCHEME:
                 * Utilizes only one source register bank.
                 * IF CT_DIM >= RT_DIM ->
                 *  SRCA * CT_DIM, SRCB, SRCA * CT_DIM, SRCB, ...
                 * ELSE ->
                 *  SRCB * RT_DIM, SRCA, SRCB * RT_DIM, SRCA, ...
                 */

                // two_row: the streamed tiles, then two held tiles; one held tile for an odd last one
                const std::uint32_t reuse_step = two_row ? 2 : 1;
                for (std::uint32_t reuse_iter = 0; reuse_iter < reuse_loop; reuse_iter += reuse_step)
                {
                    for (std::uint32_t i = 0; i < reload_loop; i++)
                    {
                        _perf_math_clear_valid(reload_reg);
                    }

                    for (std::uint32_t i = 0; i < std::min(reuse_step, reuse_loop - reuse_iter); i++)
                    {
                        _perf_math_clear_valid(reuse_reg);
                    }
                }
#endif
            }
        }
    }
}

// Functional builds take the dimensions from runtime params, so the shape is const.
// Speed-of-light compiles those dimensions in, so the same declaration is constexpr.
#ifdef SPEED_OF_LIGHT
#define TEST_TENSOR_SHAPE(name, face_r_dim, face_c_dim, num_faces_r_dim, num_faces_c_dim) \
    constexpr ckernel::TensorShape name = ckernel::make_tensor_shape(face_r_dim, face_c_dim, num_faces_r_dim, num_faces_c_dim)
#else
#define TEST_TENSOR_SHAPE(name, face_r_dim, face_c_dim, num_faces_r_dim, num_faces_c_dim) \
    const ckernel::TensorShape name = ckernel::make_tensor_shape(face_r_dim, face_c_dim, num_faces_r_dim, num_faces_c_dim)
#endif
