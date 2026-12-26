// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#ifdef BFP8_UP
constexpr uint32_t expert_up = 55;
constexpr uint32_t expert_up_bytes = 1088;
#else
constexpr uint32_t expert_up = 3;
constexpr uint32_t expert_up_bytes = 2048;
#endif
#ifdef BFP8_DOWN
constexpr uint32_t expert_down_bytes = 1088;
#else
constexpr uint32_t expert_down_bytes = 2048;
#endif

#ifdef SIX_SLICES
constexpr uint32_t union_slices = 6;
#else
constexpr uint32_t union_slices = 8;
#endif
constexpr uint32_t union_width = union_slices * 15;

#ifdef UNION_SHARED
// Thirty workers outside both the four gate projections and the
// (at most) 64 local selectors can start the shared branches early.
constexpr uint32_t shared_worker = 64;
#endif
