// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Dataflow buffers stay tt-metal's DataflowBuffer: this file calls only the buffer's wait_front, pop_front,
// reserve_back, push_back and pointer getters, and turns the pointer into a Tensor whose release pops or pushes the
// spec's page count. Buf is a template parameter: any type with those methods works. The buffer does each call
// only on the thread that owns that side (wait/pop on unpack, reserve/push on pack); no llk-lib part.
//
//   wait_front<S>(buf)          the front S.tiles pages as a Tensor owned by Unpack·Unpacker; release pops them
//   peek_front<S>(buf)          the same without popping on release; pop_front<S>(buf) later
//   reserve_back<S>(buf)        the back pages as a Tensor nobody has written yet; release pushes them
//   ... (buf, when)             a wait or reservation only some passes take: release then does nothing
//   ... (buf, n)                a run-time page count n (the spec marks a run-time size); release frees n
//
// One page is one tile. A pointer counts 16-byte words on a TRISC; the Tensor holds the byte address.

#include <cstdint>

#include "tensor/tensor.h"

namespace llk
{

// Pages of a spec: its tiles (a run-time size counts at its bound here).
template <const auto& S>
inline constexpr std::uint32_t pages_of = tile_count(S.shape);

template <class Buf>
inline std::uint32_t read_address(const Buf& buf)
{
    return buf.get_read_ptr() * l1_word_bytes;
}

template <class Buf>
inline std::uint32_t write_address(const Buf& buf)
{
    return buf.get_write_ptr() * l1_word_bytes;
}

template <const auto& S>
inline constexpr const Spec& front_spec = owned_by<S, Thread::Unpack, Exu::Unpacker>;

template <const auto& S, class Buf>
inline Tensor<spec_object<with_owner(S, Thread::Unpack, Exu::Unpacker)>, BufferPop<Buf, pages_of<S>>> wait_front(Buf& buf)
{
    static_assert(!has_runtime_size(S), "a run-time size: give the page count");
    buf.wait_front(pages_of<S>);
    return Tensor<spec_object<with_owner(S, Thread::Unpack, Exu::Unpacker)>, BufferPop<Buf, pages_of<S>>>(
        read_address(buf), BufferPop<Buf, pages_of<S>> {&buf});
}

template <const auto& S, class Buf>
inline Tensor<spec_object<with_owner(S, Thread::Unpack, Exu::Unpacker)>, BufferPopIf<Buf, pages_of<S>>> wait_front(Buf& buf, const bool when)
{
    static_assert(!has_runtime_size(S), "a run-time size: give the page count");
    if (when)
    {
        buf.wait_front(pages_of<S>);
    }
    return Tensor<spec_object<with_owner(S, Thread::Unpack, Exu::Unpacker)>, BufferPopIf<Buf, pages_of<S>>>(
        read_address(buf), BufferPopIf<Buf, pages_of<S>> {&buf, when});
}

template <const auto& S, class Buf>
inline Tensor<spec_object<with_owner(S, Thread::Unpack, Exu::Unpacker)>, BufferPopCount<Buf>> wait_front(Buf& buf, const std::uint32_t n)
{
    static_assert(has_runtime_size(S), "wait_front(buf, n) is for a spec with a run-time size");
    constexpr std::uint32_t per_unit = pages_of<S> / S.shape.sizes[S.shape.runtime - 1];
    buf.wait_front(n * per_unit);
    return Tensor<spec_object<with_owner(S, Thread::Unpack, Exu::Unpacker)>, BufferPopCount<Buf>>(
        read_address(buf), BufferPopCount<Buf> {&buf, n * per_unit}, n);
}

template <const auto& S, class Buf>
inline Tensor<spec_object<with_owner(S, Thread::Unpack, Exu::Unpacker)>> peek_front(Buf& buf)
{
    static_assert(!has_runtime_size(S), "a run-time size is not ported for peek_front");
    buf.wait_front(pages_of<S>);
    return Tensor<spec_object<with_owner(S, Thread::Unpack, Exu::Unpacker)>>(read_address(buf));
}

template <const auto& S, class Buf>
inline void pop_front(Buf& buf)
{
    buf.pop_front(pages_of<S>);
}

template <const auto& S, class Buf>
inline Tensor<S, BufferPush<Buf, pages_of<S>>> reserve_back(Buf& buf)
{
    static_assert(!has_runtime_size(S), "a run-time size: give the page count");
    buf.reserve_back(pages_of<S>);
    return Tensor<S, BufferPush<Buf, pages_of<S>>>(write_address(buf), BufferPush<Buf, pages_of<S>> {&buf});
}

template <const auto& S, class Buf>
inline Tensor<S, BufferPushIf<Buf, pages_of<S>>> reserve_back(Buf& buf, const bool when)
{
    static_assert(!has_runtime_size(S), "a run-time size: give the page count");
    if (when)
    {
        buf.reserve_back(pages_of<S>);
    }
    return Tensor<S, BufferPushIf<Buf, pages_of<S>>>(write_address(buf), BufferPushIf<Buf, pages_of<S>> {&buf, when});
}

template <const auto& S, class Buf>
inline Tensor<S, BufferPushCount<Buf>> reserve_back(Buf& buf, const std::uint32_t n)
{
    static_assert(has_runtime_size(S), "reserve_back(buf, n) is for a spec with a run-time size");
    constexpr std::uint32_t per_unit = pages_of<S> / S.shape.sizes[S.shape.runtime - 1];
    buf.reserve_back(n * per_unit);
    return Tensor<S, BufferPushCount<Buf>>(write_address(buf), BufferPushCount<Buf> {&buf, n * per_unit}, n);
}

} // namespace llk
