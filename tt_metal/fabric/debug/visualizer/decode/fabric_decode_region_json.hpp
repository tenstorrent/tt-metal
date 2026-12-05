// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// A region's `decoded` in the decoded file: its reads, each element interpreted, put into the region's shape. The
// shape is picked from the manifest, never from the data:
//
//   L1, one element        { at, value }
//   L1, several elements   { at, elements: [ ... ] }
//   L1 of byte             { at, size_bytes, nonzero_bytes }
//   Stream register        { at, raw, ... }: raw is the whole word, then the value under read_mask, by role
//                          (make_stream_count_json, make_erisc_sync_json, or { value })
//   Multi-sampled          its shape above for the full read, and rounds: [ { round, t_ns, value | elements } ]
//   Inactive               { active: false, at, size_bytes, nonzero_bytes }, or for a stream register
//                          { active: false, at, raw }
//   Unread                 { unread: "<code>" }
//
// `at` is where the full read's bytes of the region start in the .bin. A multi-sampled region the full read didn't
// reach has only its rounds.

#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <variant>

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_interpret.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_read.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_stream_registers.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"

namespace tt::tt_fabric::decode {

// The `decoded` of the L1 region `region`, from its values.
template <typename T>
json make_decoded_region_json(
    const RegionValues<T>& values, const manifest::content::L1& region, const ValueContext& context);

// The `decoded` of the stream register `stream_register`, from its values, read against `register_facts`.
template <typename T>
json make_decoded_region_json(
    const RegionValues<T>& values,
    const manifest::content::StreamReg& stream_register,
    const StreamRegisterFacts& register_facts,
    const ValueContext& context);

namespace detail {

// A stream register, as its region's reads are shaped by it.
struct StreamRegisterShape {
    const manifest::content::StreamReg* stream_register = nullptr;
    const StreamRegisterFacts* register_facts = nullptr;
};

// How the manifest says to shape one region's reads.
struct RegionShape {
    // One element is written as `value`, several as `elements`.
    bool one_element = true;
    // Null for an L1 region.
    std::optional<StreamRegisterShape> stream_register;
    // Whether the region has rounds, so `rounds` is written, even when no round read it.
    bool multi_sampled = false;
};

// A stream register's read: `raw`, its whole word, then its value under the read mask by its role. A count or the
// ERISC sync is shown by what it means; any other value, such as the context switch's state, as its type's
// interpreter shows it.
template <typename T>
json make_stream_register_read_json(
    const RegionRead<T>& read, const StreamRegisterShape& shape, const ValueContext& context) {
    json out;
    out["raw"] = read.word.has_value() ? json(*read.word) : json(nullptr);
    if constexpr (std::is_same_v<T, uint32_t>) {
        const uint32_t value = read.elements.at(0);
        if (const auto* stream_role = std::get_if<StreamRole>(&shape.stream_register->role)) {
            out.update(make_stream_count_json(value, *stream_role, *shape.register_facts));
            return out;
        }
        if (shape.stream_register->role ==
            manifest::StreamRegisterRole(manifest::ScratchRole::MULTI_RISC_TEARDOWN_SYNC)) {
            out.update(make_erisc_sync_json(value));
            return out;
        }
    }
    out["value"] = Interpreter<T>::make_json(read.elements.at(0), context);
    return out;
}

// One read's elements, interpreted: `value` or `elements`, or, for a type shown only as a whole region, its keys. A
// stream register's as make_stream_register_read_json shows it.
template <typename T>
json make_read_values_json(const RegionRead<T>& read, const RegionShape& shape, const ValueContext& context) {
    if constexpr (requires { Interpreter<T>::make_region_json(std::span<const T>{}, context); }) {
        return Interpreter<T>::make_region_json(std::span<const T>(read.elements), context);
    } else {
        const auto interpret_element = [&](uint32_t index) {
            ValueContext element_context = context;
            element_context.element_index = index;
            return Interpreter<T>::make_json(read.elements[index], element_context);
        };
        if (shape.stream_register.has_value()) {
            return make_stream_register_read_json(read, *shape.stream_register, context);
        }
        json out;
        if (shape.one_element) {
            out["value"] = interpret_element(0);
            return out;
        }
        json elements = json::array();
        for (uint32_t index = 0; index < read.elements.size(); ++index) {
            elements.push_back(interpret_element(index));
        }
        out["elements"] = std::move(elements);
        return out;
    }
}

// The region's reads, in its shape: the full read's `at` and values, then its rounds.
template <typename T>
json make_reads_json(const RegionReads<T>& reads, const RegionShape& shape, const ValueContext& context) {
    json out = json::object();
    const auto full_read =
        std::ranges::find_if(reads, [](const RegionRead<T>& read) { return !read.round.has_value(); });
    if (full_read != reads.end()) {
        out["at"] = full_read->bin_offset;
        out.update(make_read_values_json(*full_read, shape, context));
    }
    if (shape.multi_sampled) {
        json rounds = json::array();
        for (const RegionRead<T>& read : reads) {
            if (!read.round.has_value()) {
                continue;
            }
            json round;
            round["round"] = *read.round;
            round["t_ns"] = read.t_ns;
            round.update(make_read_values_json(read, shape, context));
            rounds.push_back(std::move(round));
        }
        out["rounds"] = std::move(rounds);
    }
    return out;
}

// An inactive region's `decoded`: its bytes, or its word, as they are.
json make_inactive_region_json(const InactiveRegion& inactive);

// An unread region's `decoded`: why it has no bytes.
json make_unread_region_json(const Unread& unread);

// A region's `decoded`, whatever its values are: its reads in `shape`, its inactive bytes, or why it's unread.
template <typename T>
json make_region_values_json(const RegionValues<T>& values, const RegionShape& shape, const ValueContext& context) {
    return std::visit(
        [&](const auto& alternative) -> json {
            using Alternative = std::remove_cvref_t<decltype(alternative)>;
            if constexpr (std::is_same_v<Alternative, RegionReads<T>>) {
                return make_reads_json(alternative, shape, context);
            } else if constexpr (std::is_same_v<Alternative, InactiveRegion>) {
                return make_inactive_region_json(alternative);
            } else {
                return make_unread_region_json(alternative);
            }
        },
        values);
}

}  // namespace detail

template <typename T>
json make_decoded_region_json(
    const RegionValues<T>& values, const manifest::content::L1& region, const ValueContext& context) {
    return detail::make_region_values_json(
        values,
        detail::RegionShape{.one_element = region.num_elements == 1, .multi_sampled = region.multi_sampled.has_value()},
        context);
}

template <typename T>
json make_decoded_region_json(
    const RegionValues<T>& values,
    const manifest::content::StreamReg& stream_register,
    const StreamRegisterFacts& register_facts,
    const ValueContext& context) {
    return detail::make_region_values_json(
        values,
        detail::RegionShape{
            .one_element = true,
            .stream_register =
                detail::StreamRegisterShape{.stream_register = &stream_register, .register_facts = &register_facts},
            .multi_sampled = stream_register.multi_sampled.has_value()},
        context);
}

}  // namespace tt::tt_fabric::decode
