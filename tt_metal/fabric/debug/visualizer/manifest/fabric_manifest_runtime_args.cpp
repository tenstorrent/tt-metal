// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_runtime_args.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <enchantum/enchantum.hpp>
#include <fmt/format.h>
#include <hostdevcommon/fabric_common.h>
#include <tt_stl/assert.hpp>

#include "tt_metal/fabric/builder/fabric_builder_config.hpp"
#include "tt_metal/fabric/builder/router_runtime_args.hpp"

namespace tt::tt_fabric::manifest {

namespace {

// A VC's downstream slots, one bit each of its VC<v>_DOWNSTREAM_MASK. Edge e is slot e - 1.
constexpr uint32_t k_downstream_slots_per_vc = num_downstream_free_slots_names_per_vc;

// The walk's label for a message, such as "DOWNSTREAM_BUFFER_BASE (VC1)".
std::string describe_walk_label(RouterRuntimeArgLabel label) {
    return fmt::format("{} (VC{})", enchantum::to_string(label.arg), label.vc);
}

// The walk's visitor in the manifest: reads each word into the storage, as the kernel does, so the walk's own
// conditions (the relay's present flag) see the host's values, and labels each value by the part of the router it
// belongs to. A VC's downstream mask comes first in its block, so its words after it are labelled by edge.
class RuntimeArgLabeller {
public:
    RuntimeArgLabeller(std::span<const uint32_t> words, uint32_t erisc, const RouterShape& shape) :
        words_(words),
        erisc_(erisc),
        downstream_counts_{shape.downstreams_vc0, shape.downstreams_vc1, shape.downstreams_vc2} {}

    template <typename Array>
    void array(RouterRuntimeArgLabel label, Array& values, uint32_t count) {
        TT_FATAL(
            count <= values.size(),
            "Fabric manifest: the router kernel reads {} words of {} on ERISC{}, more than the fabric's maximum of {}",
            count,
            describe_walk_label(label),
            erisc_,
            values.size());
        for (uint32_t k = 0; k < count; ++k) {
            values[k] = take(label);
            label_array_value(label, k, values[k]);
        }
    }
    template <typename T>
    void word(RouterRuntimeArgLabel label, T& value) {
        value = take(label);
        label_word(label, value);
    }

    LabelledRuntimeArgs expect_end() && {
        TT_FATAL(
            position_ == words_.size(),
            "Fabric manifest: the router was given {} runtime arguments on ERISC{}, {} more than the kernel reads (the "
            "last it reads is {}); the host packed for another router shape than the kernel reads from its "
            "compile-time args",
            words_.size(),
            erisc_,
            words_.size() - position_,
            labelled_.words.empty() ? std::string("none") : labelled_.words.back().first);
        return std::move(labelled_);
    }

private:
    uint32_t take(RouterRuntimeArgLabel label) {
        TT_FATAL(
            position_ < words_.size(),
            "Fabric manifest: the router kernel reads runtime argument {} ({}) on ERISC{}, but the router was given "
            "only {} runtime arguments; the host packed for another router shape than the kernel reads from its "
            "compile-time args",
            position_,
            describe_walk_label(label),
            erisc_,
            words_.size());
        return words_[position_++];
    }

    void add(std::string label, uint32_t value) { labelled_.words.emplace_back(std::move(label), value); }

    void label_word(RouterRuntimeArgLabel label, uint32_t value) {
        switch (label.arg) {
            case RouterRuntimeArg::DOWNSTREAM_MASK: record_downstream_edges(label.vc, value); return;
            case RouterRuntimeArg::DOWNSTREAM_NOC_X:
            case RouterRuntimeArg::DOWNSTREAM_NOC_Y: label_packed_noc_word(label, value); return;
            default: add(format_runtime_arg_label(label.arg, label.vc, 0), value); return;
        }
    }

    void label_array_value(RouterRuntimeArgLabel label, uint32_t k, uint32_t value) {
        switch (label.arg) {
            case RouterRuntimeArg::SENDER_CONNECTION_SEMAPHORE:
            case RouterRuntimeArg::SENDER_BUFFER_INDEX_SEMAPHORE:
                add(format_runtime_arg_label(label.arg, 0, k), value);
                return;
            // The kernel reads one word per downstream, in the order of the mask's set bits.
            case RouterRuntimeArg::DOWNSTREAM_BUFFER_BASE:
            case RouterRuntimeArg::DOWNSTREAM_REGISTRATION_ADDR:
            case RouterRuntimeArg::DOWNSTREAM_LOCATION_INFO_ADDR:
            case RouterRuntimeArg::DOWNSTREAM_PRODUCER_CURSOR:
                add(format_runtime_arg_label(label.arg, label.vc, get_downstream_edges(label.vc).at(k)), value);
                return;
            case RouterRuntimeArg::TEARDOWN_SEMAPHORE: label_teardown_semaphore(k, value); return;
            default: TT_THROW("Fabric manifest: the walk visits {} as an array", describe_walk_label(label));
        }
    }

    // Records VC `vc`'s edges from its downstream mask: edge e for each set bit e - 1, in bit order, which is the order
    // the kernel reads the VC's downstream words in.
    void record_downstream_edges(uint32_t vc, uint32_t mask) {
        TT_FATAL(
            (mask >> k_downstream_slots_per_vc) == 0,
            "Fabric manifest: ERISC{} is fed VC{}_DOWNSTREAM_MASK = {:#x}, which sets a slot past a VC's {} downstream "
            "slots",
            erisc_,
            vc,
            mask,
            k_downstream_slots_per_vc);
        std::vector<uint32_t> edges;
        for (uint32_t slot = 0; slot < k_downstream_slots_per_vc; ++slot) {
            if ((mask & (1u << slot)) != 0) {
                edges.push_back(slot + 1);
            }
        }
        TT_FATAL(
            edges.size() == downstream_counts_.at(vc),
            "Fabric manifest: ERISC{} is fed VC{}_DOWNSTREAM_MASK = {:#x}, {} downstreams, but "
            "NUM_DOWNSTREAM_SENDERS_VC{} is {}: the kernel reads one word of each downstream array per downstream",
            erisc_,
            vc,
            mask,
            edges.size(),
            vc,
            downstream_counts_.at(vc));
        edges_by_vc_.at(vc) = std::move(edges);
    }

    const std::vector<uint32_t>& get_downstream_edges(uint32_t vc) const {
        const auto& edges = edges_by_vc_.at(vc);
        TT_FATAL(
            edges.has_value(),
            "Fabric manifest: the walk visits VC{}'s downstream words on ERISC{} before its mask",
            vc,
            erisc_);
        return *edges;
    }

    // A NoC word packs one byte per edge, at its dense index (dense_noc_x in router_downstream.hpp). Each edge's byte
    // is its own value; the bytes past the VC's edges are unused, so they must be 0.
    void label_packed_noc_word(RouterRuntimeArgLabel label, uint32_t word) {
        const std::vector<uint32_t>& edges = get_downstream_edges(label.vc);
        TT_FATAL(
            (uint64_t{word} >> (8 * edges.size())) == 0,
            "Fabric manifest: ERISC{} is fed {} = {:#x}, which has a byte past the VC's {} downstream edges",
            erisc_,
            describe_walk_label(label),
            word,
            edges.size());
        for (uint32_t dense = 0; dense < edges.size(); ++dense) {
            add(format_runtime_arg_label(label.arg, label.vc, edges[dense]), (word >> (8 * dense)) & 0xFF);
        }
    }

    // The teardown semaphores hold each VC's downstreams in turn, VC0's first, each VC's at its NUM_DOWNSTREAM_SENDERS
    // after the earlier VCs' (RuntimeArgs::vc1 and vc2 in router_init.hpp), and by dense index within it. A slot no
    // edge takes is padding: past every VC's downstreams, or a VC's whose downstream block the kernel doesn't read.
    void label_teardown_semaphore(uint32_t slot, uint32_t value) {
        uint32_t first = 0;
        for (uint32_t vc = 0; vc < downstream_counts_.size(); ++vc) {
            if (slot < first + downstream_counts_[vc]) {
                if (edges_by_vc_[vc].has_value()) {
                    const uint32_t edge = edges_by_vc_[vc]->at(slot - first);
                    add(format_runtime_arg_label(RouterRuntimeArg::TEARDOWN_SEMAPHORE, vc, edge), value);
                    return;
                }
                break;
            }
            first += downstream_counts_[vc];
        }
        std::string label = fmt::format("DOWNSTREAM_{}_TEARDOWN_SEMAPHORE_ID", slot);
        labelled_.padding.push_back(label);
        add(std::move(label), value);
    }

    std::span<const uint32_t> words_;
    uint32_t erisc_;
    // Each VC's downstream count (NUM_DOWNSTREAM_SENDERS_VC<v>), and its edges once the walk reads its mask.
    std::array<uint32_t, builder_config::MAX_NUM_VCS> downstream_counts_;
    std::array<std::optional<std::vector<uint32_t>>, builder_config::MAX_NUM_VCS> edges_by_vc_;
    size_t position_ = 0;
    LabelledRuntimeArgs labelled_;
};

}  // namespace

std::string format_runtime_arg_label(RouterRuntimeArg arg, uint32_t vc, uint32_t index) {
    switch (arg) {
        case RouterRuntimeArg::SENDER_CONNECTION_SEMAPHORE:
            return fmt::format("SENDER_CH_{}_CONNECTION_SEMAPHORE_ID", index);
        case RouterRuntimeArg::SENDER_BUFFER_INDEX_SEMAPHORE:
            return fmt::format("SENDER_CH_{}_BUFFER_INDEX_SEMAPHORE_ID", index);
        case RouterRuntimeArg::DOWNSTREAM_MASK: return fmt::format("VC{}_DOWNSTREAM_MASK", vc);
        case RouterRuntimeArg::DOWNSTREAM_BUFFER_BASE:
            return fmt::format("VC{}_DOWNSTREAM_EDGE_{}_BUFFER_BASE", vc, index);
        case RouterRuntimeArg::DOWNSTREAM_NOC_X: return fmt::format("VC{}_DOWNSTREAM_EDGE_{}_NOC_X", vc, index);
        case RouterRuntimeArg::DOWNSTREAM_NOC_Y: return fmt::format("VC{}_DOWNSTREAM_EDGE_{}_NOC_Y", vc, index);
        case RouterRuntimeArg::DOWNSTREAM_REGISTRATION_ADDR:
            return fmt::format("VC{}_DOWNSTREAM_EDGE_{}_REGISTRATION_ADDR", vc, index);
        case RouterRuntimeArg::DOWNSTREAM_LOCATION_INFO_ADDR:
            return fmt::format("VC{}_DOWNSTREAM_EDGE_{}_LOCATION_INFO_ADDR", vc, index);
        case RouterRuntimeArg::DOWNSTREAM_PRODUCER_CURSOR:
            return fmt::format("VC{}_DOWNSTREAM_EDGE_{}_PRODUCER_CURSOR", vc, index);
        case RouterRuntimeArg::TEARDOWN_SEMAPHORE:
            return fmt::format("VC{}_DOWNSTREAM_EDGE_{}_TEARDOWN_SEMAPHORE_ID", vc, index);
        case RouterRuntimeArg::RELAY_PRESENT: return "RELAY_PRESENT";
        case RouterRuntimeArg::RELAY_BUFFER_BASE: return "RELAY_BUFFER_BASE";
        case RouterRuntimeArg::RELAY_NOC_X: return "RELAY_NOC_X";
        case RouterRuntimeArg::RELAY_NOC_Y: return "RELAY_NOC_Y";
        case RouterRuntimeArg::RELAY_REGISTRATION_ADDR: return "RELAY_REGISTRATION_ADDR";
        case RouterRuntimeArg::RELAY_LOCATION_INFO_ADDR: return "RELAY_LOCATION_INFO_ADDR";
        case RouterRuntimeArg::RELAY_FREE_SLOTS_STREAM_ID: return "RELAY_FREE_SLOTS_STREAM_ID";
        case RouterRuntimeArg::RELAY_TEARDOWN_WORD: return "RELAY_TEARDOWN_WORD";
        case RouterRuntimeArg::INTER_DOMAIN_RELAY_BUFFER_BASE: return "INTER_DOMAIN_RELAY_BUFFER_BASE";
        case RouterRuntimeArg::INTER_DOMAIN_RELAY_NOC_X: return "INTER_DOMAIN_RELAY_NOC_X";
        case RouterRuntimeArg::INTER_DOMAIN_RELAY_NOC_Y: return "INTER_DOMAIN_RELAY_NOC_Y";
        case RouterRuntimeArg::INTER_DOMAIN_RELAY_REGISTRATION_ADDR: return "INTER_DOMAIN_RELAY_REGISTRATION_ADDR";
        case RouterRuntimeArg::INTER_DOMAIN_RELAY_LOCATION_INFO_ADDR: return "INTER_DOMAIN_RELAY_LOCATION_INFO_ADDR";
        case RouterRuntimeArg::INTER_DOMAIN_RELAY_TEARDOWN_WORD: return "INTER_DOMAIN_RELAY_TEARDOWN_WORD";
        case RouterRuntimeArg::INTER_DOMAIN_RX_RELAY_NOC_X: return "INTER_DOMAIN_RX_RELAY_NOC_X";
        case RouterRuntimeArg::INTER_DOMAIN_RX_RELAY_NOC_Y: return "INTER_DOMAIN_RX_RELAY_NOC_Y";
        case RouterRuntimeArg::INTER_DOMAIN_RX_RELAY_FIRST_SLOT: return "INTER_DOMAIN_RX_RELAY_FIRST_SLOT";
    }
    TT_THROW("Fabric manifest: unknown router runtime arg {}", static_cast<uint32_t>(arg));
}

RouterShape read_erisc_router_shape(RouterArgs& args, uint32_t erisc) {
    // The same reader the kernel takes its shape from, here through RouterArgs, which claims each arg it reads.
    return read_router_shape(
        [&](std::string_view name) { return args.read_erisc_arg(erisc, name); },
        [&](std::string_view name) { return args.read_optional_erisc_arg(erisc, name).has_value(); });
}

RouterRoles read_erisc_router_roles(RouterArgs& args, uint32_t erisc, const RouterShape& shape) {
    TT_FATAL(
        shape.max_sender_channels <= builder_config::num_max_sender_channels,
        "Fabric manifest: MAX_NUM_SENDER_CHANNELS is {} on ERISC{}, past the fabric's maximum of {}",
        shape.max_sender_channels,
        erisc,
        builder_config::num_max_sender_channels);
    const uint32_t max_receiver_channels = args.read_erisc_arg(erisc, "MAX_NUM_RECEIVER_CHANNELS");
    TT_FATAL(
        max_receiver_channels <= builder_config::num_max_receiver_channels,
        "Fabric manifest: MAX_NUM_RECEIVER_CHANNELS is {} on ERISC{}, past the fabric's maximum of {}",
        max_receiver_channels,
        erisc,
        builder_config::num_max_receiver_channels);

    const auto read_flag = [&](const std::string& name) {
        const uint32_t value = args.read_erisc_arg(erisc, name);
        TT_FATAL(value <= 1, "Fabric manifest: {} is {} on ERISC{}, expected 0 or 1", name, value, erisc);
        return value != 0;
    };
    RouterRoles roles{.sender = false, .receiver = false};
    for (uint32_t i = 0; i < shape.max_sender_channels; ++i) {
        roles.sender |= read_flag(fmt::format("IS_SENDER_CHANNEL_{}_SERVICED", i));
    }
    for (uint32_t i = 0; i < max_receiver_channels; ++i) {
        roles.receiver |= read_flag(fmt::format("IS_RECEIVER_CHANNEL_{}_SERVICED", i));
    }
    return roles;
}

LabelledRuntimeArgs parse_runtime_args(RouterArgs& args, uint32_t erisc) {
    const RouterShape shape = read_erisc_router_shape(args, erisc);
    const RouterRoles roles = read_erisc_router_roles(args, erisc, shape);
    // Storage sized to the fabric's maximums, as the builder's: the labeller fails on a shape past them.
    RouterRuntimeArgValues values{};
    RuntimeArgLabeller labeller(args.get_kernel_inputs_by_erisc()[erisc].runtime_args, erisc, shape);
    walk_router_runtime_args(labeller, values, shape, roles);
    LabelledRuntimeArgs labelled = std::move(labeller).expect_end();
    labelled.roles = roles;
    return labelled;
}

}  // namespace tt::tt_fabric::manifest
