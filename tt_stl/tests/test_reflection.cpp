// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <tt_stl/reflection.hpp>
#include <array>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <variant>
#include <vector>

// Define test types in a DIFFERENT namespace to avoid ADL finding the operators
// This is the scenario that triggers the ordering issue
namespace test_types {

// A simple Reflectable struct (uses reflect library)
struct ReflectablePoint {
    int x;
    int y;
};

// A struct with compile-time attributes that contains a Reflectable field
struct ContainerWithReflectable {
    static constexpr auto attribute_names = std::make_tuple("name", "point");
    auto attribute_values() const { return std::make_tuple(name, point); }

    std::string name;
    ReflectablePoint point;
};

// Another Reflectable struct to test nested scenarios
struct ReflectableRect {
    ReflectablePoint top_left;
    ReflectablePoint bottom_right;
};

// Enum for testing enum printing
enum class Color { Red, Green, Blue };

}  // namespace test_types

namespace ttsl::reflection {
namespace {

using test_types::ContainerWithReflectable;
using test_types::ReflectablePoint;
using test_types::ReflectableRect;
using ::testing::HasSubstr;

TEST(ReflectionTest, CPU_PrintReflectableStruct) {
    ReflectablePoint p{10, 20};
    std::stringstream ss;
    ss << p;
    std::string result = ss.str();

    EXPECT_THAT(result, HasSubstr("ReflectablePoint"));
    EXPECT_THAT(result, HasSubstr("x=10"));
    EXPECT_THAT(result, HasSubstr("y=20"));
}

TEST(ReflectionTest, CPU_PrintNestedReflectableStruct) {
    ReflectableRect rect{{1, 2}, {3, 4}};
    std::stringstream ss;
    ss << rect;
    std::string result = ss.str();

    EXPECT_THAT(result, HasSubstr("ReflectableRect"));
    EXPECT_THAT(result, HasSubstr("top_left="));
    EXPECT_THAT(result, HasSubstr("bottom_right="));
}

TEST(ReflectionTest, CPU_PrintStructWithCompileTimeAttributesContainingReflectable) {
    // This test verifies that the template ordering is correct.
    // ContainerWithReflectable uses compile-time attributes (supports_conversion_to_string_v),
    // and contains a ReflectablePoint field that needs the Reflectable operator<<.
    ContainerWithReflectable container{"test", {5, 10}};
    std::stringstream ss;
    ss << container;
    std::string result = ss.str();

    EXPECT_THAT(result, HasSubstr("ContainerWithReflectable"));
    EXPECT_THAT(result, HasSubstr("name=test"));
    EXPECT_THAT(result, HasSubstr("point="));
    // The nested ReflectablePoint should also be printed correctly
    EXPECT_THAT(result, HasSubstr("x=5"));
    EXPECT_THAT(result, HasSubstr("y=10"));
}

TEST(ReflectionTest, CPU_PrintVectorOfReflectable) {
    std::vector<ReflectablePoint> points{{1, 2}, {3, 4}};
    std::stringstream ss;
    ss << points;
    std::string result = ss.str();

    EXPECT_THAT(result, HasSubstr("x=1"));
    EXPECT_THAT(result, HasSubstr("y=2"));
    EXPECT_THAT(result, HasSubstr("x=3"));
    EXPECT_THAT(result, HasSubstr("y=4"));
}

TEST(ReflectionTest, CPU_PrintOptionalReflectable) {
    std::optional<ReflectablePoint> opt_point = ReflectablePoint{7, 8};
    std::stringstream ss;
    ss << opt_point;
    std::string result = ss.str();

    EXPECT_THAT(result, HasSubstr("x=7"));
    EXPECT_THAT(result, HasSubstr("y=8"));
}

TEST(ReflectionTest, CPU_PrintOptionalNullopt) {
    std::optional<ReflectablePoint> opt_point = std::nullopt;
    std::stringstream ss;
    ss << opt_point;
    EXPECT_EQ(ss.str(), "std::nullopt");
}

TEST(ReflectionTest, CPU_FmtFormatReflectable) {
    ReflectablePoint p{42, 99};
    std::string result = fmt::format("{}", p);

    EXPECT_THAT(result, HasSubstr("ReflectablePoint"));
    EXPECT_THAT(result, HasSubstr("x=42"));
    EXPECT_THAT(result, HasSubstr("y=99"));
}

TEST(ReflectionTest, CPU_FmtFormatContainerWithReflectable) {
    ContainerWithReflectable container{"fmt_test", {15, 25}};
    std::string result = fmt::format("{}", container);

    EXPECT_THAT(result, HasSubstr("ContainerWithReflectable"));
    EXPECT_THAT(result, HasSubstr("name=fmt_test"));
    EXPECT_THAT(result, HasSubstr("x=15"));
    EXPECT_THAT(result, HasSubstr("y=25"));
}

// Regression test for issue #48265: from_json_t<std::unordered_map<K, V>> declared its
// operator() return type as std::map<K, V> while returning a std::unordered_map, so any
// instantiation of from_json for an unordered_map failed to compile. Exercising that
// instantiation here guards it (and asserts the declared return type is unordered_map).
TEST(ReflectionTest, CPU_FromJsonUnorderedMapRoundTrip) {
    const std::unordered_map<std::string, int> original{{"a", 1}, {"b", 2}, {"c", 3}};

    const nlohmann::json json_object = ttsl::json::to_json(original);
    const auto restored = ttsl::json::from_json<std::unordered_map<std::string, int>>(json_object);

    static_assert(
        std::is_same_v<decltype(restored), const std::unordered_map<std::string, int>>,
        "from_json for std::unordered_map must return std::unordered_map");
    EXPECT_EQ(restored, original);
}

// The sibling std::map specialization (the correct one the bug was copy-pasted from) still works.
TEST(ReflectionTest, CPU_FromJsonMapRoundTrip) {
    const std::map<std::string, int> original{{"a", 1}, {"b", 2}, {"c", 3}};

    const nlohmann::json json_object = ttsl::json::to_json(original);
    const auto restored = ttsl::json::from_json<std::map<std::string, int>>(json_object);

    static_assert(
        std::is_same_v<decltype(restored), const std::map<std::string, int>>,
        "from_json for std::map must return std::map");
    EXPECT_EQ(restored, original);
}

struct OptionalConfig {
    std::optional<int> block_size = 32;
};

struct NestedConfig {
    OptionalConfig config;
};

TEST(ReflectionTest, CPU_FromJsonUsesOptionalDefault) {
    const auto config = ttsl::json::from_json<OptionalConfig>(nlohmann::json::object());
    EXPECT_EQ(config.block_size, 32);
}

TEST(ReflectionTest, CPU_FromJsonNamesMissingAttribute) {
    EXPECT_THAT(
        [] { (void)ttsl::json::from_json<NestedConfig>(nlohmann::json::object()); },
        ::testing::ThrowsMessage<std::runtime_error>(
            ::testing::HasSubstr("config: [json.exception.out_of_range.403]")));
}

TEST(ReflectionTest, CPU_FromJsonNamesNestedAttribute) {
    const nlohmann::json malformed = {{"config", {{"block_size", "large"}}}};
    EXPECT_THAT(
        [&] { (void)ttsl::json::from_json<NestedConfig>(malformed); },
        ::testing::ThrowsMessage<std::runtime_error>(
            ::testing::HasSubstr("config: block_size: [json.exception.type_error.302]")));
}

TEST(ReflectionTest, CPU_FromJsonVariantRejectsNonObjectValue) {
    using Config = std::variant<OptionalConfig, int>;
    const nlohmann::json malformed = {{"index", 0}, {"value", 5}};
    EXPECT_THAT(
        [&] { (void)ttsl::json::from_json<Config>(malformed); },
        ::testing::ThrowsMessage<std::runtime_error>(
            ::testing::HasSubstr("block_size: [json.exception.type_error.304]")));
}

TEST(ReflectionTest, CPU_FromJsonVariantRejectsMissingKeys) {
    using Config = std::variant<OptionalConfig, int>;
    const nlohmann::json missing_index = {{"value", 5}};
    const nlohmann::json missing_value = {{"index", 0}};
    EXPECT_THROW((void)ttsl::json::from_json<Config>(missing_index), nlohmann::json::out_of_range);
    EXPECT_THROW((void)ttsl::json::from_json<Config>(missing_value), nlohmann::json::out_of_range);
}

template <typename T>
class JsonListTest : public ::testing::Test {};

using JsonListTypes = ::testing::
    Types<std::vector<int>, std::set<int>, ttsl::SmallVector<int, 2>, std::array<int, 2>, std::tuple<int, int>>;
TYPED_TEST_SUITE(JsonListTest, JsonListTypes);

TYPED_TEST(JsonListTest, CPU_FromJsonRejectsNonArrays) {
    const nlohmann::json scalar = 5;
    const nlohmann::json object = {{"first", 1}, {"second", 2}};
    EXPECT_THROW((void)ttsl::json::from_json<TypeParam>(scalar), std::runtime_error);
    EXPECT_THROW((void)ttsl::json::from_json<TypeParam>(object), std::runtime_error);
    EXPECT_THROW((void)ttsl::json::from_json<TypeParam>(nullptr), std::runtime_error);
}

TYPED_TEST(JsonListTest, CPU_FromJsonAcceptsArrays) {
    const auto input = nlohmann::json::array({1, 2});
    EXPECT_EQ(ttsl::json::to_json(ttsl::json::from_json<TypeParam>(input)), input);
}

template <typename T>
class FixedJsonListTest : public ::testing::Test {};

using FixedJsonListTypes = ::testing::Types<std::array<int, 2>, std::tuple<int, int>>;
TYPED_TEST_SUITE(FixedJsonListTest, FixedJsonListTypes);

TYPED_TEST(FixedJsonListTest, CPU_FromJsonRequiresExactLength) {
    const auto short_array = nlohmann::json::array({1});
    const auto long_array = nlohmann::json::array({1, 2, 3});
    EXPECT_THROW((void)ttsl::json::from_json<TypeParam>(short_array), std::runtime_error);
    EXPECT_THROW((void)ttsl::json::from_json<TypeParam>(long_array), std::runtime_error);
}

}  // namespace
}  // namespace ttsl::reflection
