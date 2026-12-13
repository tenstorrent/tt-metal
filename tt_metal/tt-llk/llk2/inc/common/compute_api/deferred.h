// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Compute API: a deferred wait for an input tensor (P2-DW1, unit.U17). Additive: wait_front (compute_api/dataflow.h)
// is unchanged.
//
//   const auto x = llk::wait_front_deferred<x_spec>(in0);   // nothing waited for yet: a handle, not a Tensor
//   const auto y = llk::add(x, b, acc);                     // add configures the unpackers, then waits for x, then unpacks
//   llk::release(x);                                        // pops x's pages (waits first if no op waited)
//
// Why: an op configures its units at the op (each op configures itself), so with wait_front the first op's unpack
// configure is issued only after its input arrived, on the critical path of the first tile. LLK 1.0 configures at
// kernel start (compute_kernel_hw_startup), before its first cb_wait_front. With the wait deferred into the op, the
// op issues its configure, which reads no input, and then waits: configure overlaps the input's arrival.
//
// The handle (DeferredFront) is not a Tensor and has no RISC-side access to the data: no address, no views (row,
// cols, tile, ...), no read_value. Those are refused at compile time: until an op or release() waited, the pages may
// not be there. Only the ops that unpack their inputs from L1 take it, as any of their L1 inputs: add, sub, mul,
// matmul, reduce (in and scaler; not the seeded form), copy and untilize. The op waits for each deferred input on every thread
// (as wait_front does; the buffer acts on the threads that own its read side) after the unpack configure and before
// the first unpack; a handle waited for once is not waited for again (an op on it later, or its release).
//
//   wait_front_deferred<S>(buffer)          S's pages, waited for at the first op that takes the handle, or at release
//   wait_front_deferred<S>(buffer, count)   the same for a spec with a run-time size (runtime_rows / runtime_cols)
//   release(handle)                         waits if no op did, then pops the pages; the handle is empty after it
//
// Not ported: the conditional form (`when`), peek forms, an AbsentBuffer (use wait_front there), views of a handle.
//
// A handle is move-only (copy and assignment refused at compile time): one handle per wait. Moving leaves the source
// empty, and so does release(): an op on an empty handle, or its release, is an LLK_ASSERT (no compile-time check can
// follow a move or a release), and with asserts compiled out still a trap (LLK_DEFERRED_EMPTY_TRAP, always on): never
// a read of popped or stale pages (an op after the release), never a second pop (a second release).
//
// The handle's tensor is reachable only through a DeferredKey, which only the ops' deferred entries
// (detail::EltwiseBinaryDeferred, MatmulDeferred, ReduceDeferred, CopyDeferred, UntilizeDeferred) can make: a kernel has no way to its
// address, detail:: included.
//
// The ops' part is compute_api/deferred_ops.h (device only); this file also compiles on the host (tests/host).

#pragma once

#include <cstdint>
#include <type_traits>

#include "compute_api/dataflow.h"
#include "tensor/tensor.h"

namespace llk
{

template <const Spec& S, class Buffer>
class DeferredFront;

/// An empty (moved-from or released) handle used by an op or released: always stops the core, asserts on or off. An
/// empty handle holds no buffer; the op would otherwise unpack from the address it held (pages popped or never waited
/// for), and a second release would pop pages that are not its own.
#ifndef LLK_DEFERRED_EMPTY_TRAP
#define LLK_DEFERRED_EMPTY_TRAP() __builtin_trap()
#endif

namespace detail
{
/// The library's access to a DeferredFront: the wait, the release, and (with a DeferredKey) its tensor for the op.
struct DeferredAccess;

// The ops' deferred entries (defined in their headers): the only holders of a DeferredKey.
struct EltwiseBinaryDeferred;
struct MatmulDeferred;
struct ReduceDeferred;
struct CopyDeferred;
struct UntilizeDeferred;

class DeferredKey;

template <const Spec& S, class Buffer>
constexpr const Tensor<S>& operand_tensor(DeferredKey, const DeferredFront<S, Buffer>& h);

/// The pass to a handle's tensor (DeferredAccess::tensor, operand_tensor). Only the ops' deferred entries can make one
/// (a user-provided private constructor: not an aggregate, so no `DeferredKey {}` from outside either); they use it
/// to hand the tensor to the op's body, which reads it only after the handle's wait.
///
/// Neither copyable nor movable, and taken by value: the only argument a key parameter accepts is a fresh key (a
/// prvalue, C++17 guaranteed elision), which only the friends below can make. So no existing object, a forged one
/// included (`*reinterpret_cast<const DeferredKey*>(&c)`, a union member), can be passed as a key; taking it by
/// reference would accept exactly that. The user-provided destructor makes it not trivially copyable (with every copy
/// and move deleted, GCC still counts it trivially copyable), so no (__builtin_)bit_cast makes a key either.
class DeferredKey final
{
    explicit DeferredKey()
    {
    }

public:
    ~DeferredKey()
    {
    }

    DeferredKey(const DeferredKey&)            = delete;
    DeferredKey(DeferredKey&&)                 = delete;
    DeferredKey& operator=(const DeferredKey&) = delete;
    DeferredKey& operator=(DeferredKey&&)      = delete;

private:
    friend struct EltwiseBinaryDeferred;
    friend struct MatmulDeferred;
    friend struct ReduceDeferred;
    friend struct CopyDeferred;
    friend struct UntilizeDeferred;
    // makes the fresh key it hands to DeferredAccess::tensor (its own parameter cannot be passed on)
    template <const Spec& S, class Buffer>
    friend constexpr const Tensor<S>& operand_tensor(DeferredKey, const DeferredFront<S, Buffer>& h);
};
} // namespace detail

/// An input tensor of spec S at the front of a Buffer whose wait has not been done yet: wait_front_deferred. It holds
/// what the op needs once the pages are there, and nothing a kernel can read data through.
///
/// Move-only: one handle per wait, so the pages are waited for once and popped once. Copying is refused (a copy would
/// carry its own "waited" record and wait again); so is assignment (it would drop the target's pending pages). A
/// moved-from handle is empty (no buffer), and so is a released one: an op on it or its release is an LLK_ASSERT, and
/// a trap with asserts compiled out (LLK_DEFERRED_EMPTY_TRAP); the handle it was moved into waits and pops.
template <const Spec& S, class Buffer>
class DeferredFront
{
public:
    static constexpr const auto& spec = S; ///< the spec of the tensor it stands for (the unpackers')

    DeferredFront(const DeferredFront&)            = delete; ///< one handle per wait: move it instead
    DeferredFront& operator=(const DeferredFront&) = delete;
    DeferredFront& operator=(DeferredFront&&)      = delete; ///< would drop the target's pending pages

    /// Takes over other's pages (waited or not); other is left empty.
    constexpr DeferredFront(DeferredFront&& other) : tensor_(other.tensor_), buffer_(other.buffer_), pages_(other.pages_), waited_(other.waited_)
    {
        other.buffer_ = nullptr;
        other.pages_  = 0;
    }

private:
    using Inner = Tensor<S>; // the tensor the op reads once the pages are there: NoRelease, the handle releases

    friend struct detail::DeferredAccess;

    constexpr DeferredFront(Buffer* buffer, std::uint16_t pages, Inner tensor) : tensor_(tensor), buffer_(buffer), pages_(pages)
    {
    }

    Inner tensor_;
    mutable Buffer* buffer_;      ///< nullptr: empty (moved from, or released: release() empties a const handle too)
    mutable std::uint16_t pages_;
    mutable bool waited_ = false; ///< whether an op (or release) has waited for the pages on this thread
};

/// Whether T is a DeferredFront.
template <class T>
inline constexpr bool is_deferred_front = false;
template <const Spec& S, class Buffer>
inline constexpr bool is_deferred_front<DeferredFront<S, Buffer>> = true;

/// Whether T is an operand an op that unpacks from L1 takes: a Tensor or a DeferredFront.
template <class T>
inline constexpr bool is_tensor_operand = false;
template <const auto& S, class R>
inline constexpr bool is_tensor_operand<Tensor<S, R>> = true;
template <const Spec& S, class Buffer>
inline constexpr bool is_tensor_operand<DeferredFront<S, Buffer>> = true;

/// For the ops' overloads that take deferred inputs: enabled when every T is a Tensor or a DeferredFront and at least
/// one is a DeferredFront, so a call with Tensors only takes the op's own overload, unchanged.
template <class... T>
using if_deferred_operands = std::enable_if_t<(is_tensor_operand<T> && ...) && (is_deferred_front<T> || ...), int>;

namespace detail
{
struct DeferredAccess
{
    /// A handle for the tensor t of spec Owned (S as the unpackers' own it), pages of buffer.
    template <const Spec& S, class Buffer, class Inner>
    static constexpr auto make(Buffer& buffer, std::uint16_t pages, Inner t)
    {
        return DeferredFront<owned_by<S, Thread::Unpack, Exu::Unpacker>, Buffer>(&buffer, pages, t);
    }

    /// The tensor the op reads (valid once waited for). Only with a DeferredKey: the ops' deferred entries.
    template <const Spec& S, class Buffer>
    static constexpr const typename DeferredFront<S, Buffer>::Inner& tensor(DeferredKey, const DeferredFront<S, Buffer>& h)
    {
        return h.tensor_;
    }

    /// Whether h holds pages (it was not moved from or released).
    template <const Spec& S, class Buffer>
    static constexpr bool holds(const DeferredFront<S, Buffer>& h)
    {
        return h.buffer_ != nullptr;
    }

    /// An empty handle: the trap, asserts on or off (one compare of the buffer pointer, folded away for a handle the
    /// compiler sees was not moved from).
    template <const Spec& S, class Buffer>
    static inline __attribute__((always_inline)) void refuse_empty(const DeferredFront<S, Buffer>& h)
    {
        if (__builtin_expect(!holds(h), 0))
        {
            LLK_DEFERRED_EMPTY_TRAP();
        }
    }

    /// Waits for the handle's pages, once per handle. An empty (moved-from or released) handle: LLK_ASSERT, then the
    /// trap.
    template <const Spec& S, class Buffer>
    static inline __attribute__((always_inline)) void wait(const DeferredFront<S, Buffer>& h)
    {
        LLK_ASSERT(holds(h), "a deferred handle used by an op after it was moved from or released");
        refuse_empty(h);
        if (holds(h) && !h.waited_)
        {
            h.buffer_->wait_front(h.pages_);
            h.waited_ = true;
        }
    }

    /// Pops the handle's pages, after waiting for them if nothing has, and empties the handle: an op on it afterwards,
    /// or a second release, is an empty handle's (LLK_ASSERT, then the trap). An empty handle: LLK_ASSERT, then the trap.
    template <const Spec& S, class Buffer>
    static inline __attribute__((always_inline)) void release(const DeferredFront<S, Buffer>& h)
    {
        LLK_ASSERT(holds(h), "a deferred handle released after it was moved from or released");
        refuse_empty(h);
        if (holds(h))
        {
            if (!h.waited_)
            {
                h.buffer_->wait_front(h.pages_);
                h.waited_ = true;
            }
            h.buffer_->pop_front(h.pages_);
            h.buffer_ = nullptr; // empty, as a moved-from handle
            h.pages_  = 0;
        }
    }
};

} // namespace detail

/// The tensor of spec S at the front of buffer, its wait deferred: returns at once with a handle, and the first op
/// that takes the handle waits for S's pages (unpack) after its configure, or release() does. The read pointer is
/// read here, as wait_front reads it: it does not move until this thread pops.
template <const Spec& S, class Buffer>
inline __attribute__((always_inline)) auto wait_front_deferred(Buffer& buffer)
{
    static_assert(S.storage == Storage::L1, "a buffer's pages are in L1");
    static_assert(!std::is_same_v<Buffer, AbsentBuffer>, "wait_front_deferred: not ported for a buffer the build does not have: wait_front<S>(buffer)");
    static_assert(
        !has_runtime_size(S), "wait_front_deferred<S>(buffer): S marks a run-time size: pass the count, wait_front_deferred<S>(buffer, count)");
    return detail::DeferredAccess::make<S>(buffer, buffer_pages<S>, Tensor<owned_by<S, Thread::Unpack, Exu::Unpacker>>(front_address(buffer)));
}

/// wait_front_deferred for a spec with a run-time size: `count` of it, 1..the spec's. Not ported: a conditional
/// deferred wait (a bool there is refused).
template <const Spec& S, class Buffer, class Count>
inline __attribute__((always_inline)) auto wait_front_deferred(Buffer& buffer, Count count)
{
    static_assert(!std::is_same_v<Count, bool>, "wait_front_deferred(buffer, when): not ported (a conditional deferred wait): wait_front<S>(buffer, when)");
    static_assert(std::is_integral_v<Count>, "wait_front_deferred(buffer, count): the count is an integer");
    static_assert(S.storage == Storage::L1, "a buffer's pages are in L1");
    static_assert(!std::is_same_v<Buffer, AbsentBuffer>, "wait_front_deferred: not ported for a buffer the build does not have: wait_front<S>(buffer)");
    static_assert(has_runtime_size(S), "wait_front_deferred(buffer, count): the spec marks no run-time size (runtime_rows<S>, runtime_cols<S>)");
    const std::uint16_t pages = checked_runtime_pages<S>(count);
    return detail::DeferredAccess::make<S>(buffer, pages, Tensor<owned_by<S, Thread::Unpack, Exu::Unpacker>>(front_address(buffer), NoRelease {}, count));
}

namespace detail
{
/// An op's L1 operand as a Tensor: a Tensor as it is, a DeferredFront's tensor (read by the op only after arrive).
/// Only with a DeferredKey: the ops' deferred entries.
template <const auto& S, class R>
constexpr const Tensor<S, R>& operand_tensor(DeferredKey, const Tensor<S, R>& t)
{
    return t;
}
template <const Spec& S, class Buffer>
constexpr const Tensor<S>& operand_tensor(DeferredKey, const DeferredFront<S, Buffer>& h)
{
    return DeferredAccess::tensor(DeferredKey(), h);
}

/// The wait an op does for an operand between its configure and its first unpack: none for a Tensor (its wait, if
/// any, was wait_front's), the deferred wait for a DeferredFront.
template <const auto& S, class R>
inline __attribute__((always_inline)) void arrive(const Tensor<S, R>&)
{
}
template <const Spec& S, class Buffer>
inline __attribute__((always_inline)) void arrive(const DeferredFront<S, Buffer>& h)
{
    DeferredAccess::wait(h);
}

/// The between-configure-and-execute step of an op whose inputs are all Tensors: nothing, and the op issues its
/// unpack as one call, as before deferred waits existed.
struct NoArrive
{
    constexpr void operator()() const
    {
    }
};

template <class T>
inline constexpr bool deferred_false = false;
} // namespace detail

/// Pops the handle's pages (unpack) once the unpackers have read them; waits for them first if no op has. Leaves the
/// handle empty: an op on it afterwards, or a second release, traps (LLK_DEFERRED_EMPTY_TRAP) before any unpack or pop.
template <const Spec& S, class Buffer>
inline __attribute__((always_inline)) void release(const DeferredFront<S, Buffer>& h)
{
    detail::DeferredAccess::release(h);
}

// ---- refused: RISC-side access to a deferred handle's data ----------------------------------------------------------
// Until an op or release() waited, the pages may not be in the buffer. The handle has no address member at all; these
// overloads turn a view or a read of one into a compile-time refusal with the reason, instead of a missing overload.

template <class T = std::uint32_t, const Spec& S, class Buffer>
T read_value(const DeferredFront<S, Buffer>&, std::uint32_t)
{
    static_assert(detail::deferred_false<Buffer>, "read_value: a deferred handle (wait_front_deferred) gives no access to its data. Use wait_front for a tensor read on the RISC side");
    return T {};
}

template <const Spec& S, class Buffer>
auto row(const DeferredFront<S, Buffer>&, std::uint32_t)
{
    static_assert(detail::deferred_false<Buffer>, "row: not ported for a deferred handle (wait_front_deferred): no views of it; an op takes it whole");
}

template <std::uint32_t N, const Spec& S, class Buffer>
auto rows(const DeferredFront<S, Buffer>&, std::uint32_t)
{
    static_assert(detail::deferred_false<Buffer>, "rows: not ported for a deferred handle (wait_front_deferred): no views of it; an op takes it whole");
}

template <std::uint32_t N, const Spec& S, class Buffer>
auto cols(const DeferredFront<S, Buffer>&, std::uint32_t)
{
    static_assert(detail::deferred_false<Buffer>, "cols: not ported for a deferred handle (wait_front_deferred): no views of it; an op takes it whole");
}

template <const Spec& S, class Buffer>
auto tile(const DeferredFront<S, Buffer>&, std::uint32_t)
{
    static_assert(detail::deferred_false<Buffer>, "tile: not ported for a deferred handle (wait_front_deferred): no views of it; an op takes it whole");
}

template <std::uint32_t N, const Spec& S, class Buffer>
auto tiles(const DeferredFront<S, Buffer>&, std::uint32_t)
{
    static_assert(detail::deferred_false<Buffer>, "tiles: not ported for a deferred handle (wait_front_deferred): no views of it; an op takes it whole");
}

template <Dim Along, std::uint32_t Length, const Spec& S, class Buffer>
auto narrow(const DeferredFront<S, Buffer>&, std::uint32_t)
{
    static_assert(detail::deferred_false<Buffer>, "narrow: not ported for a deferred handle (wait_front_deferred): no views of it; an op takes it whole");
}

template <Dim Along, std::uint32_t Length, std::uint32_t Start, const Spec& S, class Buffer>
auto narrow(const DeferredFront<S, Buffer>&)
{
    static_assert(detail::deferred_false<Buffer>, "narrow: not ported for a deferred handle (wait_front_deferred): no views of it; an op takes it whole");
}

template <Dim Along, std::uint32_t Bound, const Spec& S, class Buffer>
auto narrow_up_to(const DeferredFront<S, Buffer>&, std::uint32_t, std::uint32_t)
{
    static_assert(detail::deferred_false<Buffer>, "narrow_up_to: not ported for a deferred handle (wait_front_deferred): no views of it; an op takes it whole");
}

template <Dim Along, const Spec& S, class Buffer>
auto select(const DeferredFront<S, Buffer>&, std::uint32_t)
{
    static_assert(detail::deferred_false<Buffer>, "select: not ported for a deferred handle (wait_front_deferred): no views of it; an op takes it whole");
}

template <std::uint32_t Bound, const Spec& S, class Buffer>
auto rows_up_to(const DeferredFront<S, Buffer>&, std::uint32_t, std::uint32_t)
{
    static_assert(detail::deferred_false<Buffer>, "rows_up_to: not ported for a deferred handle (wait_front_deferred): no views of it; an op takes it whole");
}

template <std::uint32_t Bound, const Spec& S, class Buffer>
auto cols_up_to(const DeferredFront<S, Buffer>&, std::uint32_t, std::uint32_t)
{
    static_assert(detail::deferred_false<Buffer>, "cols_up_to: not ported for a deferred handle (wait_front_deferred): no views of it; an op takes it whole");
}

template <std::uint32_t N, const Spec& S, class Buffer>
auto row_major_cols(const DeferredFront<S, Buffer>&, std::uint32_t)
{
    static_assert(detail::deferred_false<Buffer>, "row_major_cols: not ported for a deferred handle (wait_front_deferred): no views of it; an op takes it whole");
}

template <std::uint32_t N, std::uint32_t I0, const Spec& S, class Buffer>
auto tiles(const DeferredFront<S, Buffer>&)
{
    static_assert(detail::deferred_false<Buffer>, "tiles: not ported for a deferred handle (wait_front_deferred): no views of it; an op takes it whole");
}

} // namespace llk
