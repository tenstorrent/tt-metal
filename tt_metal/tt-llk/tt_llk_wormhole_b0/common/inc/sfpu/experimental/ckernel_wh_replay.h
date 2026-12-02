// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <utility>

#include "lltt.h"

// Blackhole's ckernel::load_replay_buf for the Wormhole ports of the SDPA experimental LLKs: record `len`
// instructions at `start` (Wormhole has no instruction gathering to suspend around the record).
namespace ckernel
{
#ifndef CKERNEL_WH_LOAD_REPLAY_BUF
#define CKERNEL_WH_LOAD_REPLAY_BUF
using lltt::Exec;
using lltt::NoExec;

template <lltt::ExecBool E = lltt::NoExec, typename Callable, typename... Args>
[[gnu::always_inline, gnu::flatten]] inline void load_replay_buf(std::uint32_t start, std::uint32_t len, Callable &&callable, Args &&...args)
{
    lltt::record<E>(start, len);
    callable(std::forward<Args>(args)...);
}
#endif
} // namespace ckernel
