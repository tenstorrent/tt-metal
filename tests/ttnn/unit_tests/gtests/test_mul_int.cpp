// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/vocabulary/shape.hpp>
#include "ttnn/device.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/creation/creation.hpp"
#include "ttnn/operations/eltwise/binary/binary.hpp"
#include "ttnn/operations/eltwise/unary/unary.hpp"
#include "ttnn/tensor/shape/shape.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/types.hpp"
#include "ttnn/types.hpp"
#include "ttnn_test_fixtures.hpp"

namespace ttnn::operations::unary::test {

namespace mul_int {

constexpr uint32_t kTwoPow31 = 2147483648u;
constexpr uint32_t kUint32Max = 4294967295u;
constexpr size_t kNumElements = 32 * 64;

template <typename T>
ttnn::Tensor make_tensor(ttnn::MeshDevice* device, const std::vector<T>& data, DataType dtype) {
    const ttnn::Shape shape({32, 64});
    const TensorSpec spec(
        shape, tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(Layout::TILE), MemoryConfig{}));
    return Tensor::from_vector(data, spec, device);
}

// Edge values around 2^11, 2^22, 2^23, 2^31 and 2^32, where the kernels split the operands, followed by
// pseudo-random values that set bits in every chunk.
std::vector<uint32_t> make_input_bits() {
    const std::array<uint32_t, 16> edges = {
        0u,
        1u,
        2u,
        2047u,
        2048u,
        4194303u,
        4194304u,
        8388607u,
        8388608u,
        16777217u,
        2147483647u,
        kTwoPow31,
        kTwoPow31 + 1u,
        3000000000u,
        kUint32Max - 1u,
        kUint32Max};
    std::vector<uint32_t> data(kNumElements);
    uint32_t state = 0x12345678u;
    for (size_t i = 0; i < data.size(); ++i) {
        if (i < edges.size()) {
            data[i] = edges[i];
        } else {
            state = state * 1664525u + 1013904223u;
            data[i] = state;
        }
    }
    return data;
}

// Float scalars that no INT32 value equals: fractional, non-finite, or just outside [-2^31, 2^31).
const std::array<float, 6> kInvalidInt32Scalars = {
    2.5f,
    2147483648.0f,
    -2147483904.0f,
    std::numeric_limits<float>::infinity(),
    -std::numeric_limits<float>::infinity(),
    std::numeric_limits<float>::quiet_NaN()};

// Float scalars that no UINT32 value equals: negative, fractional, non-finite, or at or above 2^32.
const std::array<float, 5> kInvalidUint32Scalars = {
    -1.0f, 0.5f, 4294967296.0f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()};

}  // namespace mul_int

class MulUnaryUint32Fixture : public TTNNFixtureWithSuiteDevice<MulUnaryUint32Fixture>,
                              public testing::WithParamInterface<uint32_t> {
protected:
    void SetUp() override {
        if (device_->arch() == tt::ARCH::QUASAR) {
            GTEST_SKIP() << "mul_unary_tile_uint32 is not supported on Quasar.";
        }
    }
};

TEST_P(MulUnaryUint32Fixture, WrapsModulo2Pow32) {
    const uint32_t scalar = GetParam();
    const auto input = mul_int::make_input_bits();
    const auto input_tensor = mul_int::make_tensor(device_, input, DataType::UINT32);

    const auto output = ttnn::mul_sfpu(input_tensor, scalar).cpu().to_vector<uint32_t>();
    const auto output_scalar_first = ttnn::mul_sfpu(scalar, input_tensor).cpu().to_vector<uint32_t>();

    ASSERT_EQ(output.size(), input.size());
    ASSERT_EQ(output_scalar_first, output);
    size_t mismatches = 0;
    for (size_t i = 0; i < input.size(); ++i) {
        const uint32_t expected = input[i] * scalar;
        if (output[i] != expected) {
            if (mismatches < 8) {
                ADD_FAILURE() << "mul_sfpu(" << input[i] << ", " << scalar << ") = " << output[i] << ", expected "
                              << expected << " at index " << i;
            }
            ++mismatches;
        }
    }
    EXPECT_EQ(mismatches, 0u);
}

INSTANTIATE_TEST_SUITE_P(
    MulUnaryUint32Tests,
    MulUnaryUint32Fixture,
    ::testing::Values(
        0u,
        1u,
        2u,
        3u,
        2047u,
        2048u,
        65535u,
        8388609u,
        16777217u,
        mul_int::kTwoPow31,
        3000000000u,
        mul_int::kUint32Max - 1u,
        mul_int::kUint32Max),
    [](const testing::TestParamInfo<uint32_t>& info) { return std::to_string(info.param); });

class MulUnaryInt32Fixture : public TTNNFixtureWithSuiteDevice<MulUnaryInt32Fixture>,
                             public testing::WithParamInterface<int32_t> {
protected:
    void SetUp() override {
        if (device_->arch() == tt::ARCH::QUASAR) {
            GTEST_SKIP() << "mul_unary_tile_int32 is not supported on Quasar.";
        }
    }
};

TEST_P(MulUnaryInt32Fixture, WrapsModulo2Pow32) {
    const int32_t scalar = GetParam();
    const auto input_bits = mul_int::make_input_bits();
    const std::vector<int32_t> input(input_bits.begin(), input_bits.end());

    const auto output =
        ttnn::mul_sfpu(mul_int::make_tensor(device_, input, DataType::INT32), scalar).cpu().to_vector<int32_t>();

    ASSERT_EQ(output.size(), input.size());
    size_t mismatches = 0;
    for (size_t i = 0; i < input.size(); ++i) {
        const auto expected = static_cast<int32_t>(static_cast<uint32_t>(input[i]) * static_cast<uint32_t>(scalar));
        if (output[i] != expected) {
            if (mismatches < 8) {
                ADD_FAILURE() << "mul_sfpu(" << input[i] << ", " << scalar << ") = " << output[i] << ", expected "
                              << expected << " at index " << i;
            }
            ++mismatches;
        }
    }
    EXPECT_EQ(mismatches, 0u);
}

INSTANTIATE_TEST_SUITE_P(
    MulUnaryInt32Tests,
    MulUnaryInt32Fixture,
    ::testing::Values(
        0,
        1,
        -1,
        3,
        -7,
        2048,
        16777217,
        -16777217,
        std::numeric_limits<int32_t>::max(),
        std::numeric_limits<int32_t>::min()),
    [](const testing::TestParamInfo<int32_t>& info) {
        return info.param < 0 ? "neg" + std::to_string(-static_cast<int64_t>(info.param)) : std::to_string(info.param);
    });

class MulUnaryScalarRangeFixture : public TTNNFixtureWithSuiteDevice<MulUnaryScalarRangeFixture> {
protected:
    void SetUp() override {
        if (device_->arch() == tt::ARCH::QUASAR) {
            GTEST_SKIP() << "Integer mul_unary_tile is not supported on Quasar.";
        }
    }
};

TEST_F(MulUnaryScalarRangeFixture, RejectsScalarsOutsideInputDtypeRange) {
    using ::testing::HasSubstr;
    using ::testing::ThrowsMessage;
    constexpr const char* int32_reason = "on INT32 data requires an integer scalar in [-2147483648, 2147483647], got";
    constexpr const char* uint32_reason = "on UINT32 data requires an integer scalar in [0, 4294967295], got";
    const auto int32_tensor =
        mul_int::make_tensor(device_, std::vector<int32_t>(mul_int::kNumElements, 7), DataType::INT32);
    const auto uint32_tensor =
        mul_int::make_tensor(device_, std::vector<uint32_t>(mul_int::kNumElements, 7u), DataType::UINT32);

    for (const float scalar : mul_int::kInvalidInt32Scalars) {
        EXPECT_THAT(
            [&] { ttnn::mul_sfpu(int32_tensor, scalar); }, ThrowsMessage<std::runtime_error>(HasSubstr(int32_reason)))
            << "INT32, scalar " << scalar;
        EXPECT_THAT(
            [&] { ttnn::mul_sfpu(scalar, int32_tensor); }, ThrowsMessage<std::runtime_error>(HasSubstr(int32_reason)))
            << "INT32, scalar first, scalar " << scalar;
    }
    for (const float scalar : mul_int::kInvalidUint32Scalars) {
        EXPECT_THAT(
            [&] { ttnn::mul_sfpu(uint32_tensor, scalar); }, ThrowsMessage<std::runtime_error>(HasSubstr(uint32_reason)))
            << "UINT32, scalar " << scalar;
        EXPECT_THAT(
            [&] { ttnn::mul_sfpu(scalar, uint32_tensor); }, ThrowsMessage<std::runtime_error>(HasSubstr(uint32_reason)))
            << "UINT32, scalar first, scalar " << scalar;
    }

    // Integer scalars outside the input dtype's range.
    EXPECT_THAT(
        [&] { ttnn::mul_sfpu(int32_tensor, 2147483648u); }, ThrowsMessage<std::runtime_error>(HasSubstr(int32_reason)));
    EXPECT_THAT(
        [&] { ttnn::mul_sfpu(uint32_tensor, -1); }, ThrowsMessage<std::runtime_error>(HasSubstr(uint32_reason)));

    // The range ends are accepted, and an integral float scalar is the integer it equals.
    EXPECT_NO_THROW(ttnn::mul_sfpu(int32_tensor, -2147483647 - 1));
    EXPECT_NO_THROW(ttnn::mul_sfpu(uint32_tensor, 4294967295u));
    const auto output = ttnn::mul_sfpu(int32_tensor, -3.0f).cpu().to_vector<int32_t>();
    for (const auto value : output) {
        ASSERT_EQ(value, -21);
    }
}

class MulUnaryScalarCacheFixture : public TTNNFixtureWithSuiteDevice<MulUnaryScalarCacheFixture> {};

// On non-integer dtypes every scalar alternative compiles to the same float kernel, so it must share one program.
TEST_F(MulUnaryScalarCacheFixture, FloatTensorSharesProgramAcrossScalarTypes) {
    auto& device = *device_;
    const auto input_tensor = ttnn::full(ttnn::Shape({32, 64}), 3.0f, DataType::BFLOAT16, ttnn::TILE_LAYOUT, device);
    device.enable_program_cache();
    device.clear_program_cache();

    ttnn::mul_sfpu(input_tensor, 2.0f);
    const auto entries = device.num_program_cache_entries();
    ttnn::mul_sfpu(input_tensor, 2);
    ttnn::mul_sfpu(input_tensor, 2u);
    ttnn::mul_sfpu(2.0f, input_tensor);
    const auto output = ttnn::mul_sfpu(input_tensor, 5).cpu().to_vector<bfloat16>();

    EXPECT_EQ(device.num_program_cache_entries(), entries);
    for (const auto value : output) {
        ASSERT_EQ(static_cast<float>(value), 15.0f);
    }
}

class MulUnaryPostActivationFixture : public TTNNFixtureWithSuiteDevice<MulUnaryPostActivationFixture> {
protected:
    void SetUp() override {
        if (device_->arch() == tt::ARCH::QUASAR) {
            GTEST_SKIP() << "Integer mul_unary_tile is not supported on Quasar.";
        }
    }
};

// A MUL_UNARY_SFPU post activation must get the float kernel wherever DST holds fp32: after int32 division, and after
// a TYPECAST to FLOAT32 in the chain.
TEST_F(MulUnaryPostActivationFixture, UsesFloatKernelOnFp32Dst) {
    std::vector<int32_t> lhs(mul_int::kNumElements);
    for (size_t i = 0; i < lhs.size(); ++i) {
        lhs[i] = static_cast<int32_t>(i % 2001) - 1000;
    }
    const auto lhs_tensor = mul_int::make_tensor(device_, lhs, DataType::INT32);
    const auto rhs_tensor =
        mul_int::make_tensor(device_, std::vector<int32_t>(mul_int::kNumElements, 4), DataType::INT32);
    const std::array<EltwiseUnaryWithParam, 1> mul_two = {EltwiseUnaryWithParam{UnaryOpType::MUL_UNARY_SFPU, 2.0f}};
    const std::array<EltwiseUnaryWithParam, 2> cast_then_mul = {
        EltwiseUnaryWithParam{
            UnaryOpType::TYPECAST, {static_cast<int>(DataType::INT32), static_cast<int>(DataType::FLOAT32)}},
        EltwiseUnaryWithParam{UnaryOpType::MUL_UNARY_SFPU, 2.5f}};

    const auto check = [&](const Tensor& output, auto expected_fn, const char* name) {
        ASSERT_EQ(output.dtype(), DataType::FLOAT32) << name;
        const auto values = output.cpu().to_vector<float>();
        ASSERT_EQ(values.size(), lhs.size()) << name;
        size_t mismatches = 0;
        for (size_t i = 0; i < lhs.size(); ++i) {
            const float expected = expected_fn(lhs[i]);
            if (values[i] != expected) {
                if (mismatches < 8) {
                    ADD_FAILURE() << name << ": got " << values[i] << ", expected " << expected << " for " << lhs[i];
                }
                ++mismatches;
            }
        }
        EXPECT_EQ(mismatches, 0u) << name;
    };
    const auto halve_then_double = [](int32_t x) { return static_cast<float>(x) / 4.0f * 2.0f; };

    check(
        ttnn::divide(lhs_tensor, rhs_tensor, std::nullopt, std::nullopt, std::nullopt, mul_two),
        halve_then_double,
        "divide(int32, int32), dtype unset");
    check(
        ttnn::divide(lhs_tensor, rhs_tensor, DataType::FLOAT32, std::nullopt, std::nullopt, mul_two),
        halve_then_double,
        "divide(int32, int32), dtype=FLOAT32");
    check(
        ttnn::divide(lhs_tensor, 4, DataType::FLOAT32, std::nullopt, std::nullopt, mul_two),
        halve_then_double,
        "divide(int32, 4), dtype=FLOAT32");
    check(
        ttnn::add(lhs_tensor, rhs_tensor, DataType::FLOAT32, std::nullopt, std::nullopt, cast_then_mul),
        [](int32_t x) { return static_cast<float>(x + 4) * 2.5f; },
        "add(int32, int32) with [TYPECAST(INT32->FLOAT32), MUL_UNARY_SFPU 2.5]");
}

// Where DST holds INT32 or UINT32, a MUL_UNARY_SFPU activation runs the integer kernel and wraps mod 2^32. The scalars
// are passed as integers, so 16777217 and UINT32_MAX reach the kernel exactly.
TEST_F(MulUnaryPostActivationFixture, UsesIntegerKernelOnIntegerDst) {
    const auto a_bits = mul_int::make_input_bits();
    const std::vector<uint32_t> b_bits(a_bits.rbegin(), a_bits.rend());
    const std::vector<int32_t> a_int(a_bits.begin(), a_bits.end());
    const std::vector<int32_t> b_int(b_bits.begin(), b_bits.end());
    const auto a_int32 = mul_int::make_tensor(device_, a_int, DataType::INT32);
    const auto b_int32 = mul_int::make_tensor(device_, b_int, DataType::INT32);
    const auto a_uint32 = mul_int::make_tensor(device_, a_bits, DataType::UINT32);
    const auto b_uint32 = mul_int::make_tensor(device_, b_bits, DataType::UINT32);

    const auto check = [&](const Tensor& output, DataType dtype, auto expected_fn, const char* name) {
        ASSERT_EQ(output.dtype(), dtype) << name;
        std::vector<uint32_t> values;
        if (dtype == DataType::INT32) {
            const auto int_values = output.cpu().to_vector<int32_t>();
            values.assign(int_values.begin(), int_values.end());
        } else {
            values = output.cpu().to_vector<uint32_t>();
        }
        ASSERT_EQ(values.size(), a_bits.size()) << name;
        size_t mismatches = 0;
        for (size_t i = 0; i < a_bits.size(); ++i) {
            const uint32_t expected = expected_fn(a_bits[i], b_bits[i]);
            if (values[i] != expected) {
                if (mismatches < 8) {
                    ADD_FAILURE() << name << ": got " << values[i] << ", expected " << expected << " for (" << a_bits[i]
                                  << ", " << b_bits[i] << ")";
                }
                ++mismatches;
            }
        }
        EXPECT_EQ(mismatches, 0u) << name;
    };

    const std::array<EltwiseUnaryWithParam, 1> mul_neg3 = {EltwiseUnaryWithParam{UnaryOpType::MUL_UNARY_SFPU, -3}};
    check(
        ttnn::add(a_int32, b_int32, std::nullopt, std::nullopt, std::nullopt, mul_neg3),
        DataType::INT32,
        [](uint32_t a, uint32_t b) { return (a + b) * static_cast<uint32_t>(-3); },
        "add(int32, int32), post MUL_UNARY_SFPU -3");

    const std::array<EltwiseUnaryWithParam, 1> mul_max = {
        EltwiseUnaryWithParam{UnaryOpType::MUL_UNARY_SFPU, mul_int::kUint32Max}};
    check(
        ttnn::add(a_uint32, b_uint32, std::nullopt, std::nullopt, std::nullopt, mul_max),
        DataType::UINT32,
        [](uint32_t a, uint32_t b) { return (a + b) * mul_int::kUint32Max; },
        "add(uint32, uint32), post MUL_UNARY_SFPU UINT32_MAX");

    // Integer multiply in the binary op and in the lhs activation, in one kernel.
    const std::array<EltwiseUnaryWithParam, 1> mul_big = {
        EltwiseUnaryWithParam{UnaryOpType::MUL_UNARY_SFPU, int32_t{16777217}}};
    check(
        ttnn::multiply(a_int32, b_int32, std::nullopt, std::nullopt, std::nullopt, {}, mul_big),
        DataType::INT32,
        [](uint32_t a, uint32_t b) { return a * 16777217u * b; },
        "multiply(int32, int32), lhs MUL_UNARY_SFPU 16777217");
}

class AlphaIntegerRejectionFixture : public TTNNFixtureWithSuiteDevice<AlphaIntegerRejectionFixture> {};

// addalpha / subalpha apply alpha through MUL_UNARY_SFPU, which accepts integer inputs, so they reject them themselves.
TEST_F(AlphaIntegerRejectionFixture, RejectsNonFloatingPointInputs) {
    using ::testing::HasSubstr;
    using ::testing::ThrowsMessage;
    const auto int32_tensor =
        mul_int::make_tensor(device_, std::vector<int32_t>(mul_int::kNumElements, 7), DataType::INT32);
    const auto uint32_tensor =
        mul_int::make_tensor(device_, std::vector<uint32_t>(mul_int::kNumElements, 7u), DataType::UINT32);
    const auto uint16_tensor =
        mul_int::make_tensor(device_, std::vector<uint16_t>(mul_int::kNumElements, 7), DataType::UINT16);
    const auto uint8_tensor =
        mul_int::make_tensor(device_, std::vector<uint8_t>(mul_int::kNumElements, 7), DataType::UINT8);
    const auto bf16_tensor = ttnn::full(ttnn::Shape({32, 64}), 7.0f, DataType::BFLOAT16, ttnn::TILE_LAYOUT, *device_);

    const std::vector<std::pair<const Tensor*, const Tensor*>> cases = {
        {&int32_tensor, &int32_tensor},
        {&uint32_tensor, &uint32_tensor},
        {&uint16_tensor, &uint16_tensor},
        {&uint8_tensor, &uint8_tensor},
        {&int32_tensor, &bf16_tensor},
        {&bf16_tensor, &int32_tensor}};
    for (const auto& [lhs, rhs] : cases) {
        EXPECT_THAT(
            [&] { ttnn::addalpha(*lhs, *rhs, 3.0f); },
            ThrowsMessage<std::runtime_error>(HasSubstr("addalpha requires floating-point inputs")))
            << lhs->dtype() << ", " << rhs->dtype();
        EXPECT_THAT(
            [&] { ttnn::subalpha(*lhs, *rhs, 3.0f); },
            ThrowsMessage<std::runtime_error>(HasSubstr("subalpha requires floating-point inputs")))
            << lhs->dtype() << ", " << rhs->dtype();
    }

    const auto output = ttnn::addalpha(bf16_tensor, bf16_tensor, 3.0f).cpu().to_vector<bfloat16>();
    for (const auto value : output) {
        ASSERT_EQ(static_cast<float>(value), 28.0f);
    }
}

class AngleConversionIntegerRejectionFixture
    : public TTNNFixtureWithSuiteDevice<AngleConversionIntegerRejectionFixture> {};

// deg2rad / rad2deg multiply by a fractional constant through MUL_UNARY_SFPU, which accepts integer inputs, so they
// reject them themselves rather than fail on a scalar the caller never passed.
TEST_F(AngleConversionIntegerRejectionFixture, RejectsNonFloatingPointInputs) {
    using ::testing::HasSubstr;
    using ::testing::ThrowsMessage;
    const auto int32_tensor =
        mul_int::make_tensor(device_, std::vector<int32_t>(mul_int::kNumElements, 180), DataType::INT32);
    const auto uint32_tensor =
        mul_int::make_tensor(device_, std::vector<uint32_t>(mul_int::kNumElements, 180u), DataType::UINT32);

    for (const Tensor* tensor : {&int32_tensor, &uint32_tensor}) {
        EXPECT_THAT(
            [&] { ttnn::deg2rad(*tensor); },
            ThrowsMessage<std::runtime_error>(HasSubstr("deg2rad requires a floating-point input")))
            << tensor->dtype();
        EXPECT_THAT(
            [&] { ttnn::rad2deg(*tensor); },
            ThrowsMessage<std::runtime_error>(HasSubstr("rad2deg requires a floating-point input")))
            << tensor->dtype();
    }
}

}  // namespace ttnn::operations::unary::test
