// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The driver. An op plugs in with four constexpr functions bundled in an OpApi<Mods>:
//   accepts  can it run at all? one bool per part of the op's rule
//   options  which register each operand goes to, in what format, the fidelity, the result spec
//   work     loop counts and tile geometry, and where each count comes from at run time
//   plan     what each unit does
// The Compute API asserts every part of accepted_parts with the op's sentence, then reads resolved.

#include "kernel_settings.h"
#include "resolver/plan.h"
#include "tensor/tensor.h"

namespace llk
{

struct Accepts
{
    bool storage   = true;
    bool tiles     = true;
    bool shapes    = true;
    bool layout    = true;
    bool formats   = true;
    bool modifiers = true;
    bool dest_mode = true;
    bool runtime   = true;

    constexpr bool all() const
    {
        return storage && tiles && shapes && layout && formats && modifiers && dest_mode && runtime;
    }
};

template <class Mods>
struct OpApi
{
    Accepts (*accepts)(const Spec& in0, const Spec& in1, const Mods&, const KernelSettings&);
    OpConfig (*options)(const Spec& in0, const Spec& in1, const Mods&, const KernelSettings&);
    Work (*work)(const Spec& in0, const Spec& in1, const OpConfig&);
    Plan (*plan)(const Spec& in0, const Spec& in1, const Mods&, const OpConfig&, const Work&);
};

struct Resolved
{
    OpConfig config;
    Work work;
    Plan plan;
};

template <class Mods>
constexpr Resolved resolve(const OpApi<Mods>& api, const Spec& a, const Spec& b, const Mods& mods, const KernelSettings& k)
{
    const OpConfig config = api.options(a, b, mods, k);
    const Work work       = api.work(a, b, config);
    return Resolved {config, work, api.plan(a, b, mods, config, work)};
}

template <const auto& Api, const Spec& A, const Spec& B, auto Mods>
inline constexpr Accepts accepted_parts = Api.accepts(A, B, Mods, kernel_settings);

template <const auto& Api, const Spec& A, const Spec& B, auto Mods>
inline constexpr bool accepted = accepted_parts<Api, A, B, Mods>.all();

template <const auto& Api, const Spec& A, const Spec& B, auto Mods>
inline constexpr Resolved resolved = resolve(Api, A, B, Mods, kernel_settings);

// Shared parts of the rules.
constexpr bool is_l1(const Spec& s)
{
    return s.storage == Storage::L1;
}

constexpr bool is_dest(const Spec& s)
{
    return s.storage == Storage::Dest;
}

constexpr CountSource count_source(const Spec& s, const Dim d, const bool in0)
{
    if (!is_runtime_size(s, d))
    {
        return CountSource::Fixed;
    }
    if (d == TileY)
    {
        return in0 ? CountSource::In0TileY : CountSource::In1TileY;
    }
    return in0 ? CountSource::In0TileX : CountSource::In1TileX;
}

} // namespace llk
