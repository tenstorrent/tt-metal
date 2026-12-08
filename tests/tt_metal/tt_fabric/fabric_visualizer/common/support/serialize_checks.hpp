// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Checks for what the visualizer's serializer (common/fabric_visualizer_serialize.hpp) writes and reads, shared by the
// tests of its generic rules and of the manifest's serializers.

#include <gtest/gtest.h>

#include <exception>
#include <string>
#include <string_view>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_json_reader.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_serialize.hpp"

namespace tt::tt_fabric::visualizer::serialize_checks {

// Compares through dump(), so the expected JSON's key order is checked too.
inline void expect_json(const SerializedJson& actual, std::string_view expected) {
    EXPECT_EQ(actual.dump(), SerializedJson::parse(expected).dump());
}

// `json` read as a T, under the document name "Test".
template <typename T>
T read_back(const SerializedJson& json) {
    return read_json<T>(JsonValueReader(json, "Test"));
}

// Reading what write_json wrote gives the value back.
template <typename T>
void expect_reads_back(const T& value) {
    EXPECT_EQ(read_back<T>(write_json(value)), value) << write_json(value).dump();
}

// Reading `json_text` as a T fails, with a message holding `message`.
template <typename T>
void expect_read_fails_with(std::string_view json_text, std::string_view message) {
    const SerializedJson json = SerializedJson::parse(json_text);
    std::string error;
    try {
        (void)read_back<T>(json);
    } catch (const std::exception& exception) {
        error = exception.what();
    }
    EXPECT_NE(error.find(message), std::string::npos) << "reading " << json_text << " gave: " << error;
}

}  // namespace tt::tt_fabric::visualizer::serialize_checks
