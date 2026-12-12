// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The Dest ring (one per kernel) and its typed views. DestRing<S> is a view: reserve_back<Ring>() takes the ring's
// next section, whichever view it goes through, and returns a Dest tensor of spec S at the section's first row,
// owned by Math·Fpu (the reserve already waited for the section). release(t) gives the section back: on pack it
// waits for the packer, zeroes the section and returns it to math; every thread counts it.

#include <cstdint>

#include "kernel_settings.h"
#include "llk_lib/dest.h"
#include "tensor/tensor.h"

namespace llk
{

template <const auto& S>
struct DestRing
{
    static_assert(S.storage == Storage::Dest, "DestRing: a Dest spec");
    static constexpr const Spec& spec = S;
};

// Release action of a ring tensor: the section holding its first row.
struct DestRingRelease
{
    std::uint32_t row;

    void operator()() const
    {
        llk_lib::dest_ring_release(row);
    }
};

template <const auto& S>
inline constexpr const Spec& ring_spec = owned_by<S, Thread::Math, Exu::Fpu>;

template <class Ring>
inline Tensor<spec_object<with_owner(Ring::spec, Thread::Math, Exu::Fpu)>, DestRingRelease> reserve_back()
{
    constexpr const Spec& S = Ring::spec;
    static_assert(dest_rows(S) <= llk_lib::dest_section_space, "DestRing: the spec does not fit a Dest section in this Dest mode");
    static_assert(!is_32bit_format(S.format) || kernel_settings.dest_fp32, "DestRing: a 32-bit Dest format needs LLK2_DEST_FP32");
    const std::uint32_t row = llk_lib::dest_ring_reserve();
    return Tensor<spec_object<with_owner(S, Thread::Math, Exu::Fpu)>, DestRingRelease>(row, DestRingRelease {row});
}

} // namespace llk
