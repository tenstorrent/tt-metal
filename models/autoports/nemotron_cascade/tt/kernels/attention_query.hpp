// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace cascade_query {
#ifdef SPLIT_QUERY
constexpr uint32_t tiles = 8;
#else
constexpr uint32_t tiles = 4;
#endif
constexpr uint32_t stride = tiles * 8 + 8;
}  // namespace cascade_query
