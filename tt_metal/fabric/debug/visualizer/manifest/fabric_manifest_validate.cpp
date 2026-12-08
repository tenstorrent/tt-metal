// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_validate.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <enchantum/enchantum.hpp>
#include <reflect>
#include <tt_stl/overloaded.hpp>
#include <tt_stl/reflection.hpp>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_names.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_reflect.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_serialize.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_fields.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_names.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_paths.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_regions.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_serialize.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_type_registry.hpp"

namespace tt::tt_fabric::manifest {
namespace {

// The violations found so far, each at the path the manifest holds its part at.
class Violations {
public:
    template <typename... Args>
    void add(std::string path, fmt::format_string<Args...> format, Args&&... args) {
        violations_.push_back({std::move(path), fmt::format(format, std::forward<Args>(args)...)});
    }

    std::vector<ManifestViolation> take() { return std::move(violations_); }

private:
    std::vector<ManifestViolation> violations_;
};

// A type name this build doesn't register is one decode couldn't read bytes as.
void check_type_name(const std::string& type, const std::string& path, Violations& violations) {
    if (!is_registered_type_name(type)) {
        violations.add(path, "is \"{}\", a type this build doesn't register", type);
    }
}

// A region's type is a registered one, and a region nothing writes can't be multi-sampled: sampling it would say
// nothing.
void check_l1(const content::L1& region, const std::string& path, Violations& violations) {
    check_type_name(region.type, path + "/type", violations);
    if (region.multi_sampled.has_value() && !region.active) {
        violations.add(path + "/active", "is false, but the region is multi_sampled, and nothing writes it");
    }
}

// A stream register's type is a registered one, and a register nothing writes can't be multi-sampled.
void check_stream_reg(const content::StreamReg& stream, const std::string& path, Violations& violations) {
    check_type_name(stream.type, path + "/type", violations);
    if (stream.multi_sampled.has_value() && !stream.active) {
        violations.add(path + "/active", "is false, but the register is multi_sampled, and nothing writes it");
    }
}

// Each ERISC's typed fields: each region and register keeping its own rules.
template <typename Fields>
void check_typed_fields(const ByErisc<Fields>& fields_by_erisc, const std::string& path, Violations& violations) {
    for (size_t erisc = 0; erisc < fields_by_erisc.size(); ++erisc) {
        for_each_region_member(
            fields_by_erisc[erisc],
            ttsl::overloaded{
                [&](std::string_view member, const content::StreamReg& stream) {
                    check_stream_reg(stream, fmt::format("{}/{}/{}", path, erisc_key(erisc), member), violations);
                },
                [&](std::string_view member, const content::L1& region) {
                    check_l1(region, fmt::format("{}/{}/{}", path, erisc_key(erisc), member), violations);
                },
            });
    }
}

// The number of entries a router's per-ERISC and per-VC lists hold: one per ERISC the router runs, and one per VC it
// has. Its VCs are as many as its sender channels' list has; the receivers' and the edges' lists must agree.
struct RouterListSizes {
    size_t num_eriscs = 0;
    size_t num_vcs = 0;
};

template <typename T>
inline constexpr bool is_by_enum_v = false;
template <typename E, typename T>
inline constexpr bool is_by_enum_v<ByEnum<E, T>> = true;

// Checks every ByErisc and ByVc in `value`, the part of a router at `path`, has the router's number of entries, walking
// the part the way the serializer writes it: through every member, element and alternative, so a list added to the
// model anywhere under a router is checked without an edit here. Paths are the JSON pointers the writer gives them.
template <typename T>
void check_list_sizes(const T& value, const RouterListSizes& sizes, const std::string& path, Violations& violations) {
    const auto check_each = [&](const auto& list, const auto& key_of) {
        for (size_t index = 0; index < list.size(); ++index) {
            check_list_sizes(list[index], sizes, path + "/" + key_of(index), violations);
        }
    };
    if constexpr (ttsl::is_specialization_v<T, ByErisc>) {
        if (value.size() != sizes.num_eriscs) {
            violations.add(
                path, "has {} entries, one per ERISC, but the router has {} ERISCs", value.size(), sizes.num_eriscs);
        }
        check_each(value, [](size_t erisc) { return erisc_key(erisc); });
    } else if constexpr (ttsl::is_specialization_v<T, ByVc>) {
        if (value.size() != sizes.num_vcs) {
            violations.add(
                path, "has {} VCs, but the router has {} (as many as channels/senders)", value.size(), sizes.num_vcs);
        }
        check_each(value, [](size_t vc) { return vc_key(vc); });
    } else if constexpr (ttsl::is_specialization_v<T, ByChannel>) {
        check_each(value, [](size_t channel) { return channel_key(channel); });
    } else if constexpr (ttsl::is_specialization_v<T, KeyedList>) {
        using Element = typename T::value_type;
        constexpr std::size_t key_index = visualizer::Serializer<KeyedList<Element>>::k_key_index;
        for (const Element& element : value) {
            const std::string key = KeySpelling<Element>::to_text(reflect::get<key_index>(element).value);
            check_list_sizes(element, sizes, path + "/" + key, violations);
        }
    } else if constexpr (is_by_enum_v<T>) {
        check_each(value.entries, [](size_t index) {
            return visualizer::lower_enum_name(enchantum::values<typename T::enum_type>[index]);
        });
    } else if constexpr (ttsl::is_specialization_v<T, std::optional>) {
        if (value.has_value()) {
            check_list_sizes(*value, sizes, path, violations);
        }
    } else if constexpr (ttsl::is_specialization_v<T, std::vector> || visualizer::is_std_array_v<T>) {
        check_each(value, [](size_t index) { return std::to_string(index); });
    } else if constexpr (ttsl::is_specialization_v<T, std::variant>) {
        std::visit([&](const auto& alternative) { check_list_sizes(alternative, sizes, path, violations); }, value);
    } else if constexpr (visualizer::is_written_whole<T> || std::is_empty_v<T>) {
        // A leaf: it holds no list.
    } else if constexpr (ttsl::concepts::Reflectable<T>) {
        reflect::for_each(
            [&](auto index) {
                if constexpr (!visualizer::is_written_by_list_v<visualizer::member_type_t<index, T>>) {
                    check_list_sizes(
                        reflect::get<index>(value),
                        sizes,
                        path + "/" + std::string(reflect::member_name<index>(value)),
                        violations);
                }
            },
            value);
    } else {
        static_assert(
            ttsl::concepts::always_false_v<T>,
            "check_list_sizes can't walk this type (it is in the instantiation context below): give it a branch");
    }
}

// Every ERISC a channel names is one of the router's.
void check_serviced_by_eriscs(
    const std::vector<uint32_t>& serviced_by_eriscs,
    size_t num_eriscs,
    const std::string& path,
    Violations& violations) {
    for (const uint32_t erisc : serviced_by_eriscs) {
        if (erisc >= num_eriscs) {
            violations.add(
                path + "/serviced_by_eriscs", "names ERISC {}, but the router has {} ERISCs", erisc, num_eriscs);
        }
    }
}

// A region the model may leave null keeps a region's rules when it's there.
template <typename Region>
void check_optional_l1(const std::optional<Region>& region, const std::string& path, Violations& violations) {
    if (region.has_value()) {
        check_l1(*region, path, violations);
    }
}

// Calls f(region) for every L1 region the router describes.
template <typename F>
void for_each_router_l1(const Router& router, F&& f) {
    for (const content::L1& counters : router.credit_counters.entries) {
        f(counters);
    }
    const auto each_typed_region = [&](const auto& fields_by_erisc) {
        for (const auto& fields : fields_by_erisc) {
            for_each_region_member(
                fields,
                ttsl::overloaded{
                    [&](std::string_view /*member*/, const content::L1& region) { f(region); },
                    [](std::string_view /*member*/, const content::StreamReg& /*stream*/) {},
                });
        }
    };
    each_typed_region(router.fields);
    for (const auto& senders : router.channels.senders) {
        for (const auto& sender : senders) {
            if (sender.ring_buffer.has_value()) {
                f(*sender.ring_buffer);
            }
            each_typed_region(sender.fields);
        }
    }
    for (const auto& receivers : router.channels.receivers) {
        for (const auto& receiver : receivers) {
            if (receiver.ring_buffer.has_value()) {
                f(*receiver.ring_buffer);
            }
            each_typed_region(receiver.fields);
        }
    }
    for (const auto& edges : router.intra_chip_downstream_edges) {
        for (const auto& edge : edges) {
            each_typed_region(edge.fields);
        }
    }
    if (router.leftover_l1.has_value()) {
        f(*router.leftover_l1);
    }
}

// A 2D router's live downstreams: each VC's holds real directions, in enum order, each once.
void check_live_downstreams(const Router& router, const std::string& path, Violations& violations) {
    if (!router.live_downstreams.has_value()) {
        return;
    }
    const std::string live_path = path + "/live_downstreams";
    for (const DownstreamArrayVc vc : enchantum::values<DownstreamArrayVc>) {
        const auto& directions = router.live_downstreams->get(vc);
        for (size_t index = 0; index < directions.size(); ++index) {
            const std::string direction_path =
                fmt::format("{}/{}/{}", live_path, visualizer::lower_enum_name(vc), index);
            if (directions[index] >= eth_chan_directions::COUNT) {
                violations.add(
                    direction_path, "is {}, which is not a direction", visualizer::lower_enum_name(directions[index]));
            } else if (index > 0 && directions[index] <= directions[index - 1]) {
                violations.add(direction_path, "is out of order: directions rise in enum order, each once");
            }
        }
    }
}

// An optional value as it's written: the value, or "null".
template <typename T>
std::string format_optional(const std::optional<T>& value) {
    return value.has_value() ? fmt::format("{}", *value) : std::string("null");
}

// Every ERISC that runs a receiver channel is fed the same forwarding VC and intermesh_ingress: each ERISC runs one
// role, so a reader takes the channel's values from any ERISC that runs it.
void check_receiver_eriscs_agree(const ReceiverChannel& receiver, const std::string& path, Violations& violations) {
    std::optional<uint32_t> first_erisc;
    for (const uint32_t erisc : receiver.serviced_by_eriscs) {
        // An ERISC past the per-ERISC lists is flagged by the counts' checks.
        if (erisc >= receiver.forwards_on_vc.size() || erisc >= receiver.fields.size()) {
            continue;
        }
        if (!first_erisc.has_value()) {
            first_erisc = erisc;
            continue;
        }
        if (receiver.forwards_on_vc[erisc] != receiver.forwards_on_vc[*first_erisc]) {
            violations.add(
                fmt::format("{}/forwards_on_vc/{}", path, erisc_key(erisc)),
                "is {}, but {}'s is {}: every ERISC that runs the channel forwards on the same VC",
                format_optional(receiver.forwards_on_vc[erisc]),
                erisc_key(*first_erisc),
                format_optional(receiver.forwards_on_vc[*first_erisc]));
        }
        const std::optional<bool>& intermesh_ingress = receiver.fields[erisc].intermesh_ingress;
        const std::optional<bool>& first_intermesh_ingress = receiver.fields[*first_erisc].intermesh_ingress;
        if (intermesh_ingress != first_intermesh_ingress) {
            violations.add(
                fmt::format("{}/fields/{}/intermesh_ingress", path, erisc_key(erisc)),
                "is {}, but {}'s is {}: every ERISC that runs the channel is fed the same intermesh_ingress",
                format_optional(intermesh_ingress),
                erisc_key(*first_erisc),
                format_optional(first_intermesh_ingress));
        }
    }
}

// No two routers of a chip on one routing plane face the same way, so a reader finds the router that receives from a
// side by the side. A router faces its first ERISC's my_direction.
void check_router_facings(FabricNodeId node, const LocalChip& chip, Violations& violations) {
    std::map<std::pair<routing_plane_id_t, eth_chan_directions>, RouterRef> router_by_facing;
    for (const Router& router : chip.routers) {
        if (router.fields.empty()) {
            continue;  // Flagged by the counts' checks.
        }
        const RouterRef ref{.node = node, .key = router.key.value};
        const eth_chan_directions facing = router.fields[0].my_direction;
        const auto [first, is_new] = router_by_facing.emplace(std::pair{ref.key.routing_plane, facing}, ref);
        if (!is_new) {
            violations.add(
                fmt::format("{}/fields/{}/my_direction", router_node_pointer(ref), erisc_key(0)),
                "is {}, as {}'s is: two routers on routing plane {} face the same way",
                visualizer::lower_enum_name(facing),
                router_path(first->second),
                ref.key.routing_plane);
        }
    }
}

void check_router(const ManifestFacts& facts, FabricNodeId node, const Router& router, Violations& violations) {
    const RouterRef ref{.node = node, .key = router.key.value};
    const std::string path = router_node_pointer(ref);
    const size_t num_eriscs = router.eriscs.size();
    // A sibling is another router on the same chip and routing plane.
    const auto is_sibling = [&](const RouterRef& other) {
        return other.node == node && other.key.routing_plane == router.key.value.routing_plane && other != ref;
    };

    check_list_sizes(router, {.num_eriscs = num_eriscs, .num_vcs = router.channels.senders.size()}, path, violations);

    // A peer on a chip this manifest has ids for is one of that chip's routers.
    if (router.link.peer.has_value()) {
        const Chip* peer_chip = find_chip(facts, router.link.peer->node);
        if (peer_chip == nullptr) {
            violations.add(
                path + "/link/peer", "is {}, a chip this manifest doesn't have", router_path(*router.link.peer));
        } else if (peer_chip->local.has_value() && find_router(facts, *router.link.peer) == nullptr) {
            violations.add(
                path + "/link/peer", "is {}, a router its chip doesn't have", router_path(*router.link.peer));
        }
    }

    // Each ERISC runs on a physical ERISC that soft_reset has a reset mask for.
    const size_t num_reset_masks = facts.arch.core_registers.soft_reset.reset_masks.size();
    for (size_t erisc = 0; erisc < num_eriscs; ++erisc) {
        if (router.eriscs[erisc].physical_erisc >= num_reset_masks) {
            violations.add(
                fmt::format("{}/eriscs/{}/physical_erisc", path, erisc_key(erisc)),
                "is {}, but soft_reset has {} reset masks",
                router.eriscs[erisc].physical_erisc,
                num_reset_masks);
        }
    }

    // A sender channel's credits are its compact index's element of each to_sender array, so those arrays have an
    // element for every sender channel the router has.
    size_t num_sender_channels = 0;
    for (const auto& senders : router.channels.senders) {
        num_sender_channels += senders.size();
    }
    for (const CreditCounterArray array : enchantum::values<CreditCounterArray>) {
        const content::L1& counters = router.credit_counters.get(array);
        const std::string counters_path =
            fmt::format("{}/credit_counters/{}", path, visualizer::lower_enum_name(array));
        check_l1(counters, counters_path, violations);
        if (credit_counter_indexed_by(array) == CreditCounterIndexedBy::OWN_SENDER_CHANNEL &&
            counters.num_elements < num_sender_channels) {
            violations.add(
                counters_path + "/num_elements",
                "is {}, but the router has {} sender channels, one element each",
                counters.num_elements,
                num_sender_channels);
        }
    }

    check_optional_l1(router.leftover_l1, path + "/leftover_l1", violations);

    for (size_t vc = 0; vc < router.channels.senders.size(); ++vc) {
        for (size_t channel = 0; channel < router.channels.senders[vc].size(); ++channel) {
            const SenderChannel& sender = router.channels.senders[vc][channel];
            const std::string sender_path = fmt::format("{}/channels/senders/vc{}/ch{}", path, vc, channel);
            check_serviced_by_eriscs(sender.serviced_by_eriscs, num_eriscs, sender_path, violations);
            // A sibling router producer is a sibling this chip has.
            if (sender.producer.has_value()) {
                if (const auto* sibling = std::get_if<SiblingRouter>(&*sender.producer); sibling != nullptr) {
                    if (!is_sibling(sibling->router)) {
                        violations.add(
                            sender_path + "/producer/router",
                            "is {}, not a sibling: another router on this chip and routing plane",
                            router_path(sibling->router));
                    } else if (find_router(facts, sibling->router) == nullptr) {
                        violations.add(
                            sender_path + "/producer/router",
                            "is {}, a router this chip doesn't have",
                            router_path(sibling->router));
                    }
                }
            }
            check_optional_l1(sender.ring_buffer, sender_path + "/ring_buffer", violations);
            check_typed_fields(sender.fields, sender_path + "/fields", violations);
        }
    }

    for (size_t vc = 0; vc < router.channels.receivers.size(); ++vc) {
        for (size_t channel = 0; channel < router.channels.receivers[vc].size(); ++channel) {
            const ReceiverChannel& receiver = router.channels.receivers[vc][channel];
            const std::string receiver_path = fmt::format("{}/channels/receivers/vc{}/ch{}", path, vc, channel);
            check_serviced_by_eriscs(receiver.serviced_by_eriscs, num_eriscs, receiver_path, violations);
            check_receiver_eriscs_agree(receiver, receiver_path, violations);
            check_optional_l1(receiver.ring_buffer, receiver_path + "/ring_buffer", violations);
            check_typed_fields(receiver.fields, receiver_path + "/fields", violations);
        }
    }

    check_live_downstreams(router, path, violations);

    // Each downstream edge lands on a sender channel, on the edge's VC, of a sibling this chip has.
    for (size_t vc = 0; vc < router.intra_chip_downstream_edges.size(); ++vc) {
        for (const DownstreamEdge& edge : router.intra_chip_downstream_edges[vc]) {
            const std::string edge_path =
                fmt::format("{}/intra_chip_downstream_edges/vc{}/{}", path, vc, edge_key(edge.number.value));
            const SenderChannelRef& landing = edge.downstream_channel;
            const std::string landing_path = edge_path + "/downstream_channel";
            const Router* target = find_router(facts, landing.router);
            if (!is_sibling(landing.router)) {
                violations.add(
                    landing_path,
                    "is {}, not a sibling's: another router on this chip and routing plane",
                    sender_channel_path(landing));
            } else if (landing.vc != vc) {
                violations.add(
                    landing_path, "is {}, on another VC than the edge's, vc{}", sender_channel_path(landing), vc);
            } else if (target == nullptr) {
                violations.add(landing_path, "is {}, a router this chip doesn't have", sender_channel_path(landing));
            } else if (
                landing.vc >= target->channels.senders.size() ||
                landing.channel >= target->channels.senders[landing.vc].size()) {
                violations.add(
                    landing_path, "is {}, a sender channel its router doesn't have", sender_channel_path(landing));
            }
            check_typed_fields(edge.fields, edge_path + "/fields", violations);
        }
    }

    check_typed_fields(router.fields, path + "/fields", violations);
}

// A local chip has a local_sync exactly when it has routers, led by one of them.
void check_local_sync(const ManifestFacts& facts, FabricNodeId node, const LocalChip& chip, Violations& violations) {
    const std::string path = chip_node_pointer(node) + "/local/local_sync";
    if (chip.routers.empty() != !chip.local_sync.has_value()) {
        violations.add(
            path,
            "is {}, but the chip has {}",
            chip.routers.empty() ? "set" : "null",
            chip.routers.empty() ? "no routers" : "routers");
    }
    if (!chip.local_sync.has_value()) {
        return;
    }
    const RouterRef& master = chip.local_sync->master;
    if (!(master.node == node) || find_router(facts, master) == nullptr) {
        violations.add(path + "/master", "is {}, not a router on this chip", router_path(master));
    }
}

// The mesh's credit transport has its VCs in rising order, each below MAX_NUM_VCS, and an entry for every VC a router
// of the mesh has senders on.
void check_credit_transport(const Mesh& mesh, Violations& violations) {
    if (!mesh.credit_transport.has_value()) {
        return;
    }
    const auto& transport = *mesh.credit_transport;
    const std::string path = fmt::format("/meshes/{}/credit_transport", mesh_key(mesh.mesh_id.value));
    for (size_t index = 0; index < transport.size(); ++index) {
        const uint32_t vc = transport[index].vc.value;
        const std::string entry_path = fmt::format("{}/{}", path, vc_key(vc));
        if (vc >= builder_config::MAX_NUM_VCS) {
            violations.add(entry_path, "is not a VC: VCs are below {}", builder_config::MAX_NUM_VCS);
        } else if (index > 0 && vc <= transport[index - 1].vc.value) {
            violations.add(entry_path, "is out of order: VCs rise");
        }
    }

    std::set<uint32_t> vcs_with_senders;
    for (const Chip& chip : mesh.chips) {
        if (!chip.local.has_value()) {
            continue;
        }
        for (const Router& router : chip.local->routers) {
            for (uint32_t vc = 0; vc < router.channels.senders.size(); ++vc) {
                if (!router.channels.senders[vc].empty()) {
                    vcs_with_senders.insert(vc);
                }
            }
        }
    }
    for (const uint32_t vc : vcs_with_senders) {
        const auto has_vc = [vc](const VcCreditTransport& entry) { return entry.vc.value == vc; };
        if (std::ranges::none_of(transport, has_vc)) {
            violations.add(path, "has no entry for vc{}, which a router of the mesh has senders on", vc);
        }
    }
}

// Every range fabric init clears starts a region every router describes.
void check_host_clears(const ManifestFacts& facts, Violations& violations) {
    for (size_t index = 0; index < facts.fabric.host_clears.size(); ++index) {
        const HostClear& clear = facts.fabric.host_clears[index];
        for (const Mesh& mesh : facts.meshes) {
            for (const Chip& chip : mesh.chips) {
                if (!chip.local.has_value()) {
                    continue;
                }
                for (const Router& router : chip.local->routers) {
                    bool starts_a_region = false;
                    for_each_router_l1(router, [&](const content::L1& region) {
                        starts_a_region = starts_a_region || region.address == clear.address;
                    });
                    if (!starts_a_region) {
                        violations.add(
                            fmt::format("/fabric/host_clears/{}", index),
                            "starts at {:#x}, where {} has no region",
                            clear.address,
                            router_path({.node = get_fabric_node_id(mesh, chip), .key = router.key.value}));
                    }
                }
            }
        }
    }
}

// Each arch area keeps a region's rules.
void check_arch_areas(const Arch& arch, Violations& violations) {
    for_each_arch_area(arch, [&](std::string_view name, const content::L1& region) {
        check_l1(region, fmt::format("/arch/l1_areas/{}", name), violations);
    });
}

}  // namespace

std::vector<ManifestViolation> validate_manifest(const ManifestFacts& facts) {
    Violations violations;
    check_type_name(facts.fabric.packet_header, "/fabric/packet_header", violations);
    check_host_clears(facts, violations);
    check_arch_areas(facts.arch, violations);
    for (const Mesh& mesh : facts.meshes) {
        if (mesh.express_routing != mesh.express_axis.has_value()) {
            violations.add(
                fmt::format("/meshes/{}/express_axis", mesh_key(mesh.mesh_id.value)),
                "must be null exactly when express_routing is false");
        }
        check_credit_transport(mesh, violations);
        for (const Chip& chip : mesh.chips) {
            if (!chip.local.has_value()) {
                continue;  // A remote chip has only its place.
            }
            const FabricNodeId node = get_fabric_node_id(mesh, chip);
            check_local_sync(facts, node, *chip.local, violations);
            check_router_facings(node, *chip.local, violations);
            for (const Router& router : chip.local->routers) {
                check_router(facts, node, router, violations);
            }
        }
    }
    return violations.take();
}

}  // namespace tt::tt_fabric::manifest
