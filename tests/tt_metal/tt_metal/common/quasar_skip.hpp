// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <gtest/gtest.h>

#include <tt-umd/types/cluster_descriptor_types.hpp>
#include "common/tt_backend_api_types.hpp"
#include "tt_metal/test_utils/env_vars.hpp"

// Skip the current test on Quasar. `reason` is streamed into the skip message, so it must say specifically why the
// test cannot run on Quasar, e.g. that the hardware or API the test is about does not exist there ("it has not
// been ported to Metal 2.0 yet" is not such a reason: port the test instead).
// Use at the top of a test body; GTEST_SKIP returns from the enclosing function.
// This calls get_umd_arch_name(), which creates the default MetalContext: do not use it in a test that opens its own
// MetalEnv.
#define SKIP_ON_QUASAR(reason)                                                                   \
    do {                                                                                         \
        if (tt::get_arch_from_string(tt::test_utils::get_umd_arch_name()) == tt::ARCH::QUASAR) { \
            GTEST_SKIP() << "Skipped on Quasar: " << reason;                                     \
        }                                                                                        \
    } while (0)
