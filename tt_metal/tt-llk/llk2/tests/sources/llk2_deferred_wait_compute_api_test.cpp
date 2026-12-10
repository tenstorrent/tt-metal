// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Compute API test: deferred waits (compute_api/deferred.h, wait_front_deferred), one kernel body for all three
// threads. N_ITER rounds of one op (OP: add, sub, mul, matmul, reduce, copy, copy<.transpose>, copy<.tilize>), each on
// a fresh block of every input from a dataflow buffer, packed to a block of the output buffer. DEFER says which inputs are taken with
// wait_front_deferred (bit 0: in0, bit 1: in1); the others with wait_front. With RELEASE_UNCONSUMED, every round
// first takes an extra in0 block with wait_front_deferred and releases it with no op: release must wait for it, then
// pop it (the host put a block of other values there, which a missing pop hands to the op).
//
// With REFILL, each input buffer holds one block (its ring): every round's block arrives in the same pages, where the
// previous round's block still is until the wait. So from the second round on, an op that unpacks before its wait (or
// without one) reads the previous round's real values, not scrambled ones: the order of every round's wait against
// its op's unpack shows in the result. And every round starts with the unpackers' configuration forgotten
// (llk_lib::unpack_forget_configuration, as at kernel start), so every round's op configures for real and the
// configure-before-wait probe below checks every round's waits, not only the first round's.
//
// The inputs arrive only when waited for (TEST ONLY, ArrivingBuffer below). The host's input blocks are in L1 before
// the kernel starts, but the kernel first scrambles them (XOR with a key) and marks nothing pushed. A wait for pages
// not there yet drains this thread's Tensix instructions (tensix_sync), restores those pages and only then pushes
// them. So:
//   - an op that unpacks a deferred input it did not wait for reads scrambled pages;
//   - an op that waits only after its first unpack read scrambled pages too: the drain finished that unpack before
//     the pages were restored;
//   - every wait is counted, per buffer: an input waited for twice (by the op and again by its release), or not at
//     all, is a count off what the kernel expects;
//   - every wait records whether the unpackers were configured by then (llk_lib::unpack_programmed_for, null at
//     kernel start): the first op's wait on a deferred buffer must find them configured (the op configures, then
//     waits); with wait_front the wait comes before the op and its configure.
// A count or an order off makes the pack thread overwrite the output with NaN after everything was packed, so the
// result fails its golden. The golden is the op's on the restored data.

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "llk_defs.h"
#include "llk_memory_checks.h"
#include "params.h"

// ckernel_globals.h declares these extern; unp_cfg_context is the unpack context unpack.h flips.
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

#define LLK2_DEST_FP32     is_fp32_dest_acc_en
#define LLK2_MATH_FIDELITY static_cast<std::uint32_t>(MATH_FIDELITY)
#include "compute_api/copy.h"
#include "compute_api/dataflow.h"
#include "compute_api/deferred.h"
#include "compute_api/dest.h"
#include "compute_api/eltwise_binary.h"
#include "compute_api/matmul.h"
#include "compute_api/pack.h"
#include "compute_api/reduce.h"
#include "test_dataflow_buffer.h" // TEST ONLY: tt-metal's DataflowBuffer, emulated

namespace
{

constexpr DataFormat in_format  = static_cast<DataFormat>(UNPACK_A_IN);
constexpr DataFormat out_format = static_cast<DataFormat>(PACK_OUT);

enum : std::uint32_t
{
    op_add    = 0,
    op_sub    = 1,
    op_mul    = 2,
    op_matmul = 3,
    op_reduce = 4,
    op_copy   = 5,
    op_copy_transpose = 6, ///< copy<.transpose>: each tile transposed
    op_copy_tilize    = 7, ///< copy<.tilize>: in0 is stored row-major
};

constexpr bool is_copy = OP >= op_copy;

constexpr bool defer0 = (DEFER & 1) != 0;
constexpr bool defer1 = (DEFER & 2) != 0;
static_assert(!is_copy || !defer1, "copy has one input");
static_assert(!RELEASE_UNCONSUMED || defer0, "the unconsumed handle is in0's");

constexpr std::uint32_t td = llk::default_tile_dim;

// in0 [1, X0] tiles, in1 [Y1, X1] tiles, out [1, XO] tiles, per op.
constexpr std::uint32_t in0_cols = OP == op_matmul ? KB_DIM : CT_DIM;
constexpr std::uint32_t in1_rows = OP == op_matmul ? KB_DIM : 1;
constexpr std::uint32_t in1_cols = OP == op_reduce ? 1 : CT_DIM; // reduce: the scaler, one tile
constexpr std::uint32_t out_cols = OP == op_reduce ? 1 : CT_DIM;

inline constexpr auto& in0_spec = llk::l1_spec<td, in0_cols * td, in_format>;
inline constexpr auto& in1_spec = llk::l1_spec<in1_rows * td, in1_cols * td, in_format>;
inline constexpr auto& out_spec = llk::l1_spec<td, out_cols * td, out_format>;
inline constexpr auto& acc_spec = llk::dst_spec<td, out_cols * td, llk::kernel_dest_format>;

using AccRing = llk::DestRing<acc_spec>;

constexpr std::uint32_t in0_blocks = N_ITER * (RELEASE_UNCONSUMED ? 2 : 1);
constexpr std::uint32_t page_bytes(DataFormat f)
{
    return llk::tile_bytes(f, llk::default_tile_datums);
}

constexpr std::uint32_t scramble_key = 0x5a3c96e1u;
constexpr std::uint32_t verdict_ok   = 0x600dcafeu; ///< unpack to pack: every count and order as expected
constexpr std::uint32_t verdict_bad  = 0xbadc0de5u; ///< unpack to pack: something off

/// TEST ONLY: a DataflowBuffer whose pages arrive when the kernel waits for them (see the top of the file). The host's
/// `pages` pages are its stream; the buffer (the ring the kernel reads) is the first ring_pages of them: page p of the
/// stream arrives in ring page p % ring_pages (ring_pages = pages: each page where the host put it).
class ArrivingBuffer
{
public:
    ArrivingBuffer(std::uint16_t id, std::uint32_t base_address, std::uint32_t page_bytes, std::uint32_t pages, std::uint32_t ring_pages) :
        inner_(id, base_address, page_bytes, ring_pages),
        id_(id),
        base_(base_address),
        page_words_(page_bytes / 4),
        pages_(pages),
        ring_pages_(ring_pages)
    {
    }

    /// Unpack, at kernel start: every page scrambled, none pushed.
    void scramble() const
    {
        if constexpr (llk2_test::on_unpack)
        {
            volatile std::uint32_t* const p = reinterpret_cast<volatile std::uint32_t*>(base_);
            for (std::uint32_t i = 0; i < pages_ * page_words_; ++i)
            {
                p[i] = p[i] ^ scramble_key;
            }
            static_cast<void>(p[pages_ * page_words_ - 1]); // the stores done before the counters move
        }
        inner_.preload(0);
    }

    void wait_front(std::uint16_t n) const
    {
        if constexpr (llk2_test::on_unpack)
        {
            if (waits_ < 32 && llk::llk_lib::unpack_programmed_for != nullptr)
            {
                configured_at_ |= 1u << waits_;
            }
            ++waits_;
            arrive(static_cast<std::uint32_t>(consumed_) + n);
        }
        inner_.wait_front(n);
    }

    void pop_front(std::uint16_t n)
    {
        if constexpr (llk2_test::on_unpack)
        {
            consumed_ += n;
        }
        inner_.pop_front(n);
    }

    std::uint32_t get_read_ptr() const
    {
        return inner_.get_read_ptr();
    }

    std::uint32_t get_write_ptr() const
    {
        return inner_.get_write_ptr();
    }

    std::uint32_t waits() const
    {
        return waits_;
    }

    /// Whether the unpackers were configured when wait number k (from 0) on this buffer began.
    bool configured_at(std::uint32_t k) const
    {
        return (configured_at_ >> k) & 1u;
    }

private:
    /// Pages up to `upto` (in push order) restored and pushed, after every Tensix instruction this thread issued.
    void arrive(std::uint32_t upto) const
    {
        if (upto <= arrived_)
        {
            return;
        }
        ckernel::tensix_sync(); // an unpack issued before this wait has read its pages by now
        volatile std::uint32_t* const p = reinterpret_cast<volatile std::uint32_t*>(base_);
        for (std::uint32_t page = arrived_; page < upto; ++page)
        {
            volatile std::uint32_t* const from = p + page * page_words_;                 // the stream's page, scrambled
            volatile std::uint32_t* const to   = p + (page % ring_pages_) * page_words_; // its ring page (the same one without REFILL)
            for (std::uint32_t i = 0; i < page_words_; ++i)
            {
                to[i] = from[i] ^ scramble_key;
            }
        }
        static_cast<void>(p[((upto - 1) % ring_pages_ + 1) * page_words_ - 1]);
        arrived_ = upto;
        *reinterpret_cast<volatile std::uint32_t*>(
            llk2_test::noc_overlay_start_addr + id_ * llk2_test::stream_reg_space_bytes + llk2_test::tiles_received_reg_index * llk2_test::stream_reg_bytes) =
            upto;
    }

    llk2_test::DataflowBuffer inner_;
    std::uint16_t id_;
    std::uint32_t base_;
    std::uint32_t page_words_;
    std::uint32_t pages_;
    std::uint32_t ring_pages_;
    std::uint16_t consumed_                 = 0;
    mutable std::uint32_t arrived_          = 0;
    mutable std::uint32_t waits_            = 0;
    mutable std::uint32_t configured_at_    = 0; ///< bit k: the unpackers were configured at wait k
};

/// Whether every wait on b in the rounds the probe sees (the first; with REFILL every round) found the unpackers
/// configured exactly when it was the op's own wait on a deferred buffer: per round, waits per_round, the op's wait
/// number op_wait among them; a wait_front wait, or the wait of a block released unconsumed, comes before the op.
bool waits_in_order(const ArrivingBuffer& b, bool deferred, std::uint32_t per_round, std::uint32_t op_wait)
{
    for (std::uint32_t round = 0; round < (REFILL ? N_ITER : 1); ++round)
    {
        for (std::uint32_t k = 0; k < per_round; ++k)
        {
            if (b.configured_at(round * per_round + k) != (deferred && k == op_wait))
            {
                return false;
            }
        }
    }
    return true;
}

template <bool Deferred, const auto& S, class Buffer>
auto take(Buffer& buffer)
{
    if constexpr (Deferred)
    {
        return llk::wait_front_deferred<S>(buffer);
    }
    else
    {
        return llk::wait_front<S>(buffer);
    }
}

template <class X, class W, class Acc>
auto run_op(const X& x, const W& w, const Acc& acc)
{
    if constexpr (OP == op_add)
    {
        return llk::add(x, w, acc);
    }
    else if constexpr (OP == op_sub)
    {
        return llk::sub(x, w, acc);
    }
    else if constexpr (OP == op_mul)
    {
        return llk::mul(x, w, acc);
    }
    else if constexpr (OP == op_matmul)
    {
        return llk::matmul(x, w, acc);
    }
    else if constexpr (OP == op_reduce)
    {
        return llk::reduce<llk::reduce_modifiers {.kind = llk::ReduceKind::Max}>(x, w, acc);
    }
    else if constexpr (OP == op_copy)
    {
        static_cast<void>(w);
        return llk::copy(x, acc);
    }
    else if constexpr (OP == op_copy_transpose)
    {
        static_cast<void>(w);
        return llk::copy<llk::copy_modifiers {.transpose = true}>(x, acc);
    }
    else
    {
        static_cast<void>(w);
        return llk::copy<llk::copy_modifiers {.tilize = true}>(x, acc);
    }
}

/// The kernel's rounds (a template, so that only Op's branch is instantiated).
template <std::uint32_t Op>
void rounds(ArrivingBuffer& in0, ArrivingBuffer& in1, llk2_test::DataflowBuffer& out)
{
    for (std::uint32_t i = 0; i < N_ITER; ++i)
    {
        if constexpr (REFILL)
        {
            llk::llk_lib::unpack_forget_configuration(); // this round's op configures, not a configure-once hit
        }
        if constexpr (RELEASE_UNCONSUMED)
        {
            llk::release(llk::wait_front_deferred<in0_spec>(in0)); // waits for the block, pops it; no op reads it
        }
        const auto x   = take<defer0, in0_spec>(in0);
        const auto acc = llk::reserve_back<AccRing>();
        if constexpr (Op >= op_copy)
        {
            const auto y = run_op(x, x, acc);
            llk::release(x);
            llk::release(llk::pack(y, llk::reserve_back<out_spec>(out)));
        }
        else
        {
            const auto w = take<defer1, in1_spec>(in1);
            const auto y = run_op(x, w, acc);
            llk::release(x);
            llk::release(w);
            llk::release(llk::pack(y, llk::reserve_back<out_spec>(out)));
        }
        llk::release(acc);
    }

}

} // namespace

void run_kernel(RUNTIME_PARAMETERS params)
{
    // Ids as tt-metal names its CBs: c_0 and c_1 for the inputs, c_16 for the output. Each holds all its blocks.
    // With REFILL each input buffer is one block: its ring.
    constexpr std::uint32_t in0_pages = in0_blocks * llk::buffer_pages<in0_spec>;
    constexpr std::uint32_t in1_pages = N_ITER * llk::buffer_pages<in1_spec>;
    ArrivingBuffer in0(0, params.buffer_A[0], page_bytes(in_format), in0_pages, REFILL ? llk::buffer_pages<in0_spec> : in0_pages);
    ArrivingBuffer in1(1, params.buffer_B[0], page_bytes(in_format), in1_pages, REFILL ? llk::buffer_pages<in1_spec> : in1_pages);
    llk2_test::DataflowBuffer out(16, params.buffer_Res[0], page_bytes(out_format), N_ITER * llk::buffer_pages<out_spec>);
    in0.scramble();
    if constexpr (!is_copy)
    {
        in1.scramble();
    }
    out.zero_counters();
    llk2_test::harness_barrier(); // every counter written before any thread reads one

    rounds<OP>(in0, in1, out);

    // TEST ONLY: the checks the data cannot show. No harness_barrier here: the Dest ring holds its semaphore (4,
    // the barrier's) by now. The unpack thread, once its unpacks are done, writes a verdict word over in1's first
    // word (all popped by then: copy too has buffer B); pack, once its packer is done, waits for it and overwrites
    // the output if a wait count or the configure-before-wait order is off.
    volatile std::uint32_t* const verdict = reinterpret_cast<volatile std::uint32_t*>(params.buffer_B[0]);
    if constexpr (llk2_test::on_unpack)
    {
        // in0's waits per round: the released block's, then the op's; in1's: the op's.
        const std::uint32_t in0_per_round = RELEASE_UNCONSUMED ? 2 : 1;
        // A deferred buffer's op wait finds the unpackers configured; a wait_front one's does not (it comes before the
        // op), nor does a released block's: the probe tells the orders apart.
        const bool counts_ok = in0.waits() == in0_blocks && (is_copy || in1.waits() == N_ITER);
        const bool order0_ok = waits_in_order(in0, defer0, in0_per_round, in0_per_round - 1);
        const bool order1_ok = is_copy || waits_in_order(in1, defer1, 1, 0);
        const bool ok        = counts_ok && order0_ok && order1_ok;
        ckernel::tensix_sync();
        *verdict = ok ? verdict_ok : verdict_bad;
        static_cast<void>(*verdict);
    }
    if constexpr (llk2_test::on_pack)
    {
        ckernel::tensix_sync(); // the packer has written the output
        std::uint32_t v;
        while ((v = *verdict) != verdict_ok && v != verdict_bad)
        {
        }
        if (v != verdict_ok)
        {
            volatile std::uint32_t* const p = reinterpret_cast<volatile std::uint32_t*>(params.buffer_Res[0]);
            for (std::uint32_t k = 0; k < N_ITER * llk::buffer_pages<out_spec> * page_bytes(out_format) / 4; ++k)
            {
                p[k] = 0x7fc07fc0u; // NaN in every 16-bit and 32-bit lane
            }
            static_cast<void>(p[0]);
        }
    }
}
