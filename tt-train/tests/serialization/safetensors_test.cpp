// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "serialization/safetensors.hpp"

#include <fmt/format.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "autograd/auto_context.hpp"
#include "core/tt_tensor_utils.hpp"
#include "serialization/serialization.hpp"
#include "test_utils/program_cache.hpp"

std::string get_test_data_dir() {
    const char* env_var = std::getenv("TEST_LOCAL_DATA_DIR");
    return (env_var) ? std::string(env_var) : std::string(TEST_DATA_DIR);
}

inline std::vector<float> bytes_to_floats_copy(std::span<const std::byte> bytes) {
    if (bytes.size_bytes() % sizeof(float) != 0) {
        throw std::runtime_error("bytes_to_floats_copy: size not multiple of sizeof(float)");
    }
    const std::size_t n = bytes.size_bytes() / sizeof(float);
    std::vector<float> out(n);
    if (n) {
        std::memcpy(out.data(), bytes.data(), n * sizeof(float));
    }
    return out;
}
// Disabled test because it requires a specific test file to be present.
// It doesn't work in CI for now :(
TEST(SafeTensorsTest, DISABLED_LoadSimpleMlp) {
    const std::unordered_map<std::string, std::vector<float>> test_params = {
        // net.0.weight: shape (4, 2), row-major
        {"net.0.weight", {0.3930f, 0.8285f, 0.8702f, 0.8824f, 0.1990f, -0.8696f, 0.0920f, -0.6256f}},
        // net.0.bias: shape (4,)
        {"net.0.bias", {0.0f, 0.0f, 0.0f, 0.0f}},
        // net.2.weight: shape (4, 4), row-major
        {"net.2.weight",
         {-0.8071f,
          0.7695f,
          0.6585f,
          -0.8639f,
          0.1621f,
          -0.1459f,
          -0.1425f,
          -0.3964f,
          0.3330f,
          -0.5129f,
          0.3175f,
          0.4380f,
          0.6200f,
          0.3238f,
          -0.8571f,
          -0.5618f}},
        // net.2.bias: shape (4,)
        {"net.2.bias", {0.0f, 0.0f, 0.0f, 0.0f}},
        // net.4.weight: shape (8, 4), row-major
        {"net.4.weight",
         {0.3531f,  0.1480f,  -0.5516f, -0.4072f, 0.6652f,  0.4765f,  -0.3083f, -0.1780f, -0.6736f, -0.0127f, -0.5325f,
          -0.5454f, -0.0390f, 0.1062f,  -0.2896f, 0.4196f,  -0.4303f, 0.6416f,  0.4846f,  -0.5963f, -0.1760f, 0.0319f,
          0.1032f,  0.1677f,  0.2775f,  0.0424f,  -0.3450f, 0.3346f,  -0.6783f, -0.4191f, -0.1770f, -0.3444f}},
        // net.4.bias: shape (8,)
        {"net.4.bias", {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}},
    };

    std::filesystem::path path = get_test_data_dir() + "/tiny_mlp.safetensors";

    std::vector<ttml::serialization::SafetensorSerialization::TensorInfo> tensors;
    std::vector<std::vector<float>> tensors_data;

    ttml::serialization::SafetensorSerialization::visit_safetensors_file(
        path,
        [&tensors, &tensors_data](
            const ttml::serialization::SafetensorSerialization::TensorInfo& info, std::span<const std::byte> bytes) {
            tensors.emplace_back(info);
            auto floats = bytes_to_floats_copy(bytes);
            tensors_data.emplace_back(std::move(floats));

            return true;  // Continue visiting
        }

    );
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& info = tensors[i];
        const auto& tensor_data = tensors_data[i];
        fmt::print("Tensor: {}, dtype: {}, shape: {}\n", info.name, info.dtype, info.shape);
        fmt::print("  {} floats\n", tensor_data);
        EXPECT_EQ(tensor_data.size(), info.shape.volume());
        EXPECT_NEAR(tensor_data.size(), test_params.at(info.name).size(), 1e-6);
    }

    ASSERT_EQ(tensors.size(), 6);  // Assuming the MLP has 3 tensors
    EXPECT_EQ(tensors[0].name, "net.0.bias");
    EXPECT_EQ(tensors[1].name, "net.0.weight");
    EXPECT_EQ(tensors[2].name, "net.2.bias");
    EXPECT_EQ(tensors[3].name, "net.2.weight");
    EXPECT_EQ(tensors[4].name, "net.4.bias");
    EXPECT_EQ(tensors[5].name, "net.4.weight");
}

TEST(SafeTensorsTest, F16DecodeSubnormals) {
    // uint16 F16 bit patterns, little-endian, decoded via bytes_to_float_vec.
    const std::vector<uint16_t> halves = {
        0x0000,  // +0
        0x0001,  // smallest subnormal, 2^-24
        0x0200,  // mid subnormal, 2^-15
        0x03FF,  // largest subnormal
        0x0400,  // smallest normal, 2^-14
        0x3C00,  // 1.0
    };
    const std::vector<float> expected = {
        0.0f,
        5.9604645e-08f,
        3.0517578e-05f,
        6.0975552e-05f,
        6.1035156e-05f,
        1.0f,
    };

    std::vector<std::byte> bytes(halves.size() * sizeof(uint16_t));
    std::memcpy(bytes.data(), halves.data(), bytes.size());

    auto out = ttml::serialization::SafetensorSerialization::bytes_to_float_vec(
        std::span<const std::byte>(bytes.data(), bytes.size()), "F16");

    ASSERT_EQ(out.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(out[i], expected[i]);
    }
}

// serialization::assign_from_floats() installs float values in the dtype a tensor is stored in, bf16 or fp32.
class SafetensorsLoaderTest : public ttml::test_utils::DeviceSuiteTest {};

TEST_F(SafetensorsLoaderTest, AssignFromFloatsRejectsNonFloatTensors) {
    auto* device = &ttml::autograd::ctx().get_device();
    auto tensor = ttml::autograd::create_tensor(ttml::core::from_vector<uint32_t, ttnn::DataType::UINT32>(
        std::vector<uint32_t>(32 * 32, 1U), ttnn::Shape({1, 1, 32, 32}), device));
    EXPECT_THAT(
        [&] { ttml::serialization::assign_from_floats(tensor, std::vector<float>(32 * 32, 0.5F)); },
        ::testing::ThrowsMessage<std::invalid_argument>(
            ::testing::HasSubstr("assign_from_floats loads into bf16 or fp32 tensors")));
}
