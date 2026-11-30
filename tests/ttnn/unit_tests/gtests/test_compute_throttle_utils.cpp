// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <cstdlib>
#include <map>
#include <optional>
#include <string>

#include "ttnn/operations/compute_throttle_utils.hpp"

namespace {

using ttnn::operations::compute_throttle_utils::throttle_mm_perf;
using ttnn::operations::compute_throttle_utils::ThrottleLevel;

class ScopedUnsetThrottleEnvironment {
public:
    ScopedUnsetThrottleEnvironment() {
        if (const char* value = std::getenv("TT_MM_THROTTLE_PERF"); value != nullptr) {
            original_value_ = value;
        }
        unsetenv("TT_MM_THROTTLE_PERF");
    }

    ~ScopedUnsetThrottleEnvironment() {
        if (original_value_.has_value()) {
            setenv("TT_MM_THROTTLE_PERF", original_value_->c_str(), 1);
        } else {
            unsetenv("TT_MM_THROTTLE_PERF");
        }
    }

    ScopedUnsetThrottleEnvironment(const ScopedUnsetThrottleEnvironment&) = delete;
    ScopedUnsetThrottleEnvironment& operator=(const ScopedUnsetThrottleEnvironment&) = delete;

private:
    std::optional<std::string> original_value_;
};

TEST(ComputeThrottleUtils, Level6IsEnabledOnBlackhole) {
    const ScopedUnsetThrottleEnvironment environment;
    std::map<std::string, std::string> defines;

    throttle_mm_perf(tt::ARCH::BLACKHOLE, 1, defines, ThrottleLevel::LEVEL_6);

    ASSERT_TRUE(defines.contains("MM_THROTTLE"));
    EXPECT_EQ(defines.at("MM_THROTTLE"), "6");
}

TEST(ComputeThrottleUtils, Level6IsRejectedOnWormhole) {
    const ScopedUnsetThrottleEnvironment environment;
    std::map<std::string, std::string> defines{{"MM_THROTTLE", "5"}};

    throttle_mm_perf(tt::ARCH::WORMHOLE_B0, 49, defines, ThrottleLevel::LEVEL_6);

    EXPECT_FALSE(defines.contains("MM_THROTTLE"));
}

}  // namespace
