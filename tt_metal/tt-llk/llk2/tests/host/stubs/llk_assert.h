// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// TEST ONLY: LLK_ASSERT for host-only builds (no ebreak): counts failures instead.
#pragma once

inline int llk_assert_failures = 0;

#define LLK_ASSERT(condition, message) ((condition) ? void(0) : void(++llk_assert_failures))
