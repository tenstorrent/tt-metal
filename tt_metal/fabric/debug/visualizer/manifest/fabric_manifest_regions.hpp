// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Walks over the captured bytes the manifest names: every L1 region and stream register of a router, and the L1 areas
// the architecture fixes on every router core. Each comes as the model holds it, typed where the model types it, with
// its path: the JSON pointer below its node in a PER_ROUTER manifest, so a reader of captured bytes and the manifest's
// JSON agree on where each region is. The paths are written by fabric_manifest_paths.hpp, which also reads their parts
// back.

#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>
#include <vector>

#include <enchantum/enchantum.hpp>
#include <fmt/format.h>
#include <reflect>
#include <tt_stl/overloaded.hpp>
#include <tt_stl/reflection.hpp>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_names.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_reflect.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_names.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_paths.hpp"

namespace tt::tt_fabric::manifest {

namespace detail {

// Calls `on_region` for each L1 region and stream register member of each ERISC's typed fields in `fields_by_erisc`,
// with its path below `owner_path` (format_fields_member_region_path).
template <typename Fields, typename OnRegion>
void visit_typed_field_regions(
    std::string_view owner_path, const ByErisc<Fields>& fields_by_erisc, OnRegion& on_region) {
    for (size_t erisc = 0; erisc < fields_by_erisc.size(); ++erisc) {
        for_each_region_member(fields_by_erisc[erisc], [&](std::string_view member, const auto& region) {
            const std::string path = format_fields_member_region_path(owner_path, erisc, member);
            on_region(std::string_view(path), region);
        });
    }
}

// Calls `on_region` for `region` at `path`, when the region exists.
template <typename Region, typename OnRegion>
void visit_optional_region(std::string_view path, const std::optional<Region>& region, OnRegion& on_region) {
    if (region.has_value()) {
        on_region(path, *region);
    }
}

}  // namespace detail

// Calls `on_region(path, region)` for every L1 region and stream register `router` names, in the order the writer
// writes them. `region` is the model's member: an `L1At<T>` or a `StreamReg<T>`, or a `RingBuffer` for a channel's ring
// buffer, whose header type the run picks. A callback taking `const content::L1&` and `const content::StreamReg&` takes
// them all. `path` is the region's JSON pointer below the router's node in a PER_ROUTER manifest, without a leading
// slash, such as "fields/erisc0/edm_status" or "channels/senders/vc0/ch1/ring_buffer". Fields that hold a number, flag
// or enum, or no content, aren't regions and are skipped. A stream register named by several fields comes once per
// field.
template <typename OnRegion>
void for_each_router_region(const Router& router, OnRegion&& on_region) {
    for (const CreditCounterArray array : enchantum::values<CreditCounterArray>) {
        const std::string path = fmt::format(
            "{}/{}", visualizer::get_member_name<&Router::credit_counters>(), visualizer::lower_enum_name(array));
        on_region(std::string_view(path), router.credit_counters.get(array));
    }
    const auto visit_channel = [&]<typename Channel>(const Channel& channel, const RegionPathChannel& where) {
        const std::string channel_path = format_channel_region_path(where);
        detail::visit_optional_region(
            fmt::format("{}/{}", channel_path, visualizer::get_member_name<&Channel::ring_buffer>()),
            channel.ring_buffer,
            on_region);
        detail::visit_typed_field_regions(channel_path, channel.fields, on_region);
    };
    for (uint32_t vc = 0; vc < router.channels.senders.size(); ++vc) {
        for (uint32_t channel = 0; channel < router.channels.senders[vc].size(); ++channel) {
            visit_channel(
                router.channels.senders[vc][channel], {.is_receiver = false, .vc = vc, .channel = channel});
        }
    }
    for (uint32_t vc = 0; vc < router.channels.receivers.size(); ++vc) {
        for (uint32_t channel = 0; channel < router.channels.receivers[vc].size(); ++channel) {
            visit_channel(
                router.channels.receivers[vc][channel], {.is_receiver = true, .vc = vc, .channel = channel});
        }
    }
    for (uint32_t vc = 0; vc < router.intra_chip_downstream_edges.size(); ++vc) {
        for (const DownstreamEdge& edge : router.intra_chip_downstream_edges[vc]) {
            const std::string edge_path = format_edge_region_path({.vc = vc, .number = edge.number.value});
            detail::visit_typed_field_regions(edge_path, edge.fields, on_region);
        }
    }
    detail::visit_typed_field_regions("", router.fields, on_region);
    detail::visit_optional_region(
        visualizer::get_member_name<&Router::leftover_l1>(), router.leftover_l1, on_region);
}

// Calls `on_area(name, area)` for every area the architecture has, in ArchAreas' member order, which is the order the
// writer writes them. `area` is the model's `L1At<T>`. `name` is the area's key in the arch block's l1_areas, its member
// name, such as "heartbeat" or "routing_table". The manifest describes these areas once, but every router core has its
// own copy.
template <typename OnArea>
void for_each_arch_area(const Arch& arch, OnArea&& on_area) {
    reflect::for_each(
        [&](auto index) {
            const std::string_view name = reflect::member_name<index>(arch.l1_areas);
            const auto& area = reflect::get<index>(arch.l1_areas);
            if constexpr (ttsl::is_specialization_v<std::remove_cvref_t<decltype(area)>, std::optional>) {
                detail::visit_optional_region(name, area, on_area);
            } else {
                on_area(name, area);
            }
        },
        arch.l1_areas);
}

}  // namespace tt::tt_fabric::manifest
