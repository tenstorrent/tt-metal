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
