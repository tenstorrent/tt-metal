// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Compatibility tests for the deprecated fabric Tensix-extension and UDM knobs (FabricTensixConfig, FabricUDMMode).
// They stay for the deprecation window and accept only DISABLED; deleted with them.

#include <gtest/gtest.h>

#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/fabric/fabric_types.hpp>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

namespace tt::tt_fabric {
namespace {

TEST(DeprecatedFabricModes, SetFabricConfigRejectsTensixMux) {
    EXPECT_ANY_THROW(SetFabricConfig(
        FabricConfig::FABRIC_1D,
        FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE,
        std::nullopt,
        FabricTensixConfig::MUX));
}

TEST(DeprecatedFabricModes, SetFabricConfigRejectsTensixUdm) {
    EXPECT_ANY_THROW(SetFabricConfig(
        FabricConfig::FABRIC_2D,
        FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE,
        std::nullopt,
        FabricTensixConfig::UDM,
        FabricUDMMode::ENABLED));
}

TEST(DeprecatedFabricModes, SetFabricConfigRejectsUdmEnabled) {
    EXPECT_ANY_THROW(SetFabricConfig(
        FabricConfig::FABRIC_2D,
        FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE,
        std::nullopt,
        FabricTensixConfig::DISABLED,
        FabricUDMMode::ENABLED));
}

TEST(DeprecatedFabricModes, FabricSettingsDefaultToDisabled) {
    const tt::tt_metal::FabricSettings settings{};
    EXPECT_EQ(settings.fabric_tensix_config, FabricTensixConfig::DISABLED);
    EXPECT_EQ(settings.fabric_udm_mode, FabricUDMMode::DISABLED);
}

}  // namespace
}  // namespace tt::tt_fabric

#pragma GCC diagnostic pop
