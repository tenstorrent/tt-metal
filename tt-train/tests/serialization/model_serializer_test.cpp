// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <vector>

#include "autograd/auto_context.hpp"
#include "models/mlp.hpp"
class MultiLayerPerceptronParametersTest : public ::testing::Test {
protected:
    void SetUp() override {
        ttml::autograd::ctx().open_device();
    }

    void TearDown() override {
        ttml::autograd::ctx().close_device();
    }
};

TEST_F(MultiLayerPerceptronParametersTest, BasicReadWrite) {
    // Original configuration
    ttml::modules::MultiLayerPerceptronParameters original_config;
    original_config.input_features = 16;
    original_config.hidden_features = {32, 64, 32};
    original_config.output_features = 8;

    // Write to YAML
    YAML::Node yaml_node = ttml::models::mlp::write_config(original_config);

    // Read from YAML
    ttml::modules::MultiLayerPerceptronParameters read_config_result = ttml::models::mlp::read_config(yaml_node);

    // Assertions to verify correctness
    EXPECT_EQ(original_config.input_features, read_config_result.input_features);
    EXPECT_EQ(original_config.hidden_features, read_config_result.hidden_features);
    EXPECT_EQ(original_config.output_features, read_config_result.output_features);
}

TEST_F(MultiLayerPerceptronParametersTest, MissingFields) {
    // YAML configuration with missing 'hidden_features'
    YAML::Node yaml_node;
    yaml_node["input_features"] = 16;
    // yaml_node["hidden_features"] is intentionally omitted
    yaml_node["output_features"] = 8;

    EXPECT_THROW(
        {
            ttml::modules::MultiLayerPerceptronParameters read_config_result =
                ttml::models::mlp::read_config(yaml_node);
        },
        YAML::Exception);
}

// Test 3: Handling of Invalid Data Types in YAML Configuration
TEST_F(MultiLayerPerceptronParametersTest, InvalidDataTypes) {
    // YAML configuration with invalid data types
    YAML::Node yaml_node;
    yaml_node["input_features"] = "sixteen";        // Should be uint32_t
    yaml_node["hidden_features"] = "invalid_type";  // Should be std::vector<uint32_t>
    yaml_node["output_features"] = 8;

    EXPECT_THROW(
        {
            ttml::modules::MultiLayerPerceptronParameters read_config_result =
                ttml::models::mlp::read_config(yaml_node);
        },
        YAML::Exception);
}
