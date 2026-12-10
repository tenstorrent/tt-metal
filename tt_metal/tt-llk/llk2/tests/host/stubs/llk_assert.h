// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Host stand-in for tt-llk's common/llk_assert.h, for the host-only tests (tensor_views_test.cpp): a failed
// LLK_ASSERT is counted instead of stopping the core, so a test can see that a run-time check reached it.

#pragma once

inline int llk_assert_failures = 0;

#define LLK_ASSERT(condition, message) ((condition) ? void(0) : void(++llk_assert_failures))

// compute_api/deferred.h's always-on trap for an empty (moved-from) deferred handle: counted here too, so the host test
// sees it fire (on the device it stops the core).
inline int llk_deferred_traps = 0;
#define LLK_DEFERRED_EMPTY_TRAP() void(++llk_deferred_traps)
