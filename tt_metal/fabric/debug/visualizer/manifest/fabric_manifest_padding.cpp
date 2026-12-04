// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_padding.hpp"

#include <array>
#include <set>
#include <string>
#include <type_traits>
#include <variant>

#include <hostdevcommon/fabric_router_stream_tables.h>
#include <tt_stl/assert.hpp>

#include "tt_metal/fabric/builder/fabric_builder_config.hpp"

namespace tt::tt_fabric::manifest {

namespace {

// An indexed argument describe_router's own code reads, outside the source tables, and the kind of part it's fed for.
struct DescribeRouterIndexedArg {
    CompileTimeArg arg;
    FieldsOwner owner;
};

// A router-owned argument indexed by VC is fed once per VC (RouterFieldIndices::vcs).
constexpr auto k_describe_router_indexed_args = std::to_array<DescribeRouterIndexedArg>({
    {CompileTimeArg{"IS_SENDER_CHANNEL_{}_SERVICED", ArgIndex::COMPACT}, FieldsOwner::SENDER_CHANNEL},
    {CompileTimeArg{"SENDER_CH_{}_IS_WORKER_CHANNEL", ArgIndex::COMPACT}, FieldsOwner::SENDER_CHANNEL},
    {CompileTimeArg{"IS_RECEIVER_CHANNEL_{}_SERVICED", ArgIndex::COMPACT}, FieldsOwner::RECEIVER_CHANNEL},
    {CompileTimeArg{"DISABLE_RX_CH{}_FORWARDING", ArgIndex::VC}, FieldsOwner::ROUTER},
    {CompileTimeArg{"VC{}_FABRIC_POSITION_START", ArgIndex::VC}, FieldsOwner::ROUTER},
});

// The router's own parts of `owner`'s kind.
const std::vector<FieldIndex>& get_own_indices(const RouterFieldIndices& indices, FieldsOwner owner) {
    switch (owner) {
        case FieldsOwner::ROUTER: return indices.vcs;
        case FieldsOwner::SENDER_CHANNEL: return indices.senders;
        case FieldsOwner::RECEIVER_CHANNEL: return indices.receivers;
        case FieldsOwner::DOWNSTREAM_EDGE: return indices.edges;
    }
    TT_THROW("Fabric manifest: unknown fields owner {}", static_cast<int>(owner));
}

// Every index the builder feeds an argument of `index`'s kind at, the router's own included: up to the fixed count the
// kernel's table is sized by.
std::vector<FieldIndex> list_fed_indices(ArgIndex index, FieldsOwner owner) {
    std::vector<FieldIndex> fed;
    const auto add_each = [&](uint32_t count, auto make_index) {
        for (uint32_t i = 0; i < count; ++i) {
            fed.push_back(make_index(i));
        }
    };
    switch (index) {
        case ArgIndex::NONE: break;
        case ArgIndex::COMPACT:
            // Every index of the kernel's table: the maximum sender count (the runtime args likewise hold every sender
            // array at it, walk_router_runtime_args) or the maximum receiver count. A narrower router's maximum is
            // below the fabric's, and claiming skips the indices it isn't fed.
            add_each(
                owner == FieldsOwner::SENDER_CHANNEL ? builder_config::num_max_sender_channels
                                                     : builder_config::num_max_receiver_channels,
                [](uint32_t i) { return FieldIndex{.compact = i}; });
            break;
        case ArgIndex::FABRIC_POSITION:
            add_each(
                builder_config::num_max_sender_channels, [](uint32_t i) { return FieldIndex{.fabric_position = i}; });
            break;
        case ArgIndex::VC: add_each(builder_config::MAX_NUM_VCS, [](uint32_t i) { return FieldIndex{.vc = i}; }); break;
        case ArgIndex::VC_AND_EDGE:
            for (uint32_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
                // Edges are numbered from 1.
                for (uint32_t edge = 1; edge <= num_downstream_free_slots_names_per_vc; ++edge) {
                    fed.push_back(FieldIndex{.vc = vc, .edge = edge});
                }
            }
            break;
    }
    return fed;
}

// Calls visit(arg, owner) for every indexed argument the manifest reads: each source table entry's, and each one
// describe_router reads itself.
template <typename Visit>
void for_each_indexed_arg(Visit&& visit) {
    for_each_source_table([&]<typename Fields>(std::type_identity<Fields>) {
        for (const MemberSource& source : SourceTable<Fields>::sources) {
            std::visit([&](const auto& arg) { visit(arg, SourceTable<Fields>::owner); }, source.source);
        }
    });
    for (const DescribeRouterIndexedArg& indexed : k_describe_router_indexed_args) {
        visit(indexed.arg, indexed.owner);
    }
}

// Adds `arg`'s names at the router's own parts of `owner`'s kind to `own_names`.
template <typename Arg>
void add_own_names(
    const Arg& arg, FieldsOwner owner, const RouterFieldIndices& indices, std::set<std::string>& own_names) {
    for (const FieldIndex& own : get_own_indices(indices, owner)) {
        own_names.insert(format_arg_name(arg, own));
    }
}

// Claims `arg`, fed for parts of `owner`'s kind, at every index the builder feeds it at whose name isn't in
// `own_names`.
template <typename Arg>
void claim_padding_arg(RouterArgs& args, const Arg& arg, FieldsOwner owner, const std::set<std::string>& own_names) {
    // parse_runtime_args labels an edge's runtime values only for the edges the downstream mask sets, and marks the
    // teardown slots no edge takes as padding itself. An edge value nothing reads is a mask bit with no edge, so it
    // must fail.
    if constexpr (std::is_same_v<Arg, RuntimeArg>) {
        if (arg.index == ArgIndex::VC_AND_EDGE) {
            return;
        }
    }
    for (const FieldIndex& fed : list_fed_indices(arg.index, owner)) {
        const std::string name = format_arg_name(arg, fed);
        if (own_names.contains(name)) {
            continue;
        }
        if constexpr (std::is_same_v<Arg, RuntimeArg>) {
            args.claim_runtime_padding(name);
        } else {
            args.claim_padding(name);
        }
    }
}

}  // namespace

void claim_router_padding(RouterArgs& args, const RouterFieldIndices& indices) {
    // One argument can be read for parts of more than one kind, such as DISABLE_RX_CH{}_FORWARDING, which the receiver
    // table reads per receiver's VC and describe_router per router VC. A name any of them owns isn't padding.
    std::set<std::string> own_names;
    for_each_indexed_arg([&](const auto& arg, FieldsOwner owner) { add_own_names(arg, owner, indices, own_names); });
    for_each_indexed_arg([&](const auto& arg, FieldsOwner owner) { claim_padding_arg(args, arg, owner, own_names); });
}

}  // namespace tt::tt_fabric::manifest
