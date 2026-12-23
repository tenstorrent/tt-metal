// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <string_view>

#include "api/compile_time_args.h"
#include "tt_metal/fabric/hw/inc/named_compile_time_args.hpp"

// The names of one block of channel allocations in the named compile-time args. The host emits, for a block whose
// names are given by Names:
//   <num_entries>                                    the number of entries
//   <entry_prefix>{i}_BASE, <entry_prefix>{i}_SLOTS  each entry's first slot address and slot count
//   <sender_prefix>{c}<channel_suffix>               the entry sender channel c uses, for each kernel sender channel
//   <receiver_prefix>{c}<channel_suffix>             the entry receiver channel c uses, for each receiver channel
// (FabricStaticSizedChannelsAllocator::emit_channel_allocations_ct_args, emit_peer_receiver_allocations_ct_args).
struct LocalChannelAllocationNames {
    static constexpr std::string_view num_entries = "LOCAL_ALLOC_NUM_ENTRIES";
    static constexpr std::string_view entry_prefix = "LOCAL_ALLOC_ENTRY_";
    static constexpr std::string_view sender_prefix = "SENDER_CH_";
    static constexpr std::string_view receiver_prefix = "RECEIVER_CH_";
    static constexpr std::string_view channel_suffix = "_ALLOC_ENTRY";
};

// The link peer's receiver channels, which this router's senders write into, one per sender VC
// (REMOTE_RECEIVER_VC_<v>_ALLOC_ENTRY: the "receiver channels" of this block are the sender VCs). No sender channels.
struct RemoteChannelAllocationNames {
    static constexpr std::string_view num_entries = "REMOTE_ALLOC_NUM_ENTRIES";
    static constexpr std::string_view entry_prefix = "REMOTE_ALLOC_ENTRY_";
    static constexpr std::string_view sender_prefix = "REMOTE_SENDER_CH_";
    static constexpr std::string_view receiver_prefix = "REMOTE_RECEIVER_VC_";
    static constexpr std::string_view channel_suffix = "_ALLOC_ENTRY";
};

// One block of channel allocations, read by name. Entry<i> is entry i's base address and slot count; the channel maps
// give each channel's entry.
template <typename Names, size_t NumSenderChannels, size_t NumReceiverChannels>
struct ChannelAllocations {
    static constexpr size_t num_entries = get_named_ct_arg(Names::num_entries);
    static constexpr std::array<size_t, num_entries> base_addresses =
        tt::tt_fabric::named_ct_arg_array<size_t, num_entries>(Names::entry_prefix, "_BASE");
    static constexpr std::array<size_t, num_entries> slot_counts =
        tt::tt_fabric::named_ct_arg_array<size_t, num_entries>(Names::entry_prefix, "_SLOTS");

    template <size_t EntryIdx>
    struct Entry {
        static_assert(EntryIdx < num_entries, "Channel allocation entry index out of range");
        static constexpr size_t base_address = base_addresses[EntryIdx];
        static constexpr size_t num_slots = slot_counts[EntryIdx];
    };

    static constexpr std::array<size_t, NumSenderChannels> sender_channel_to_entry_index =
        tt::tt_fabric::named_ct_arg_array<size_t, NumSenderChannels>(Names::sender_prefix, Names::channel_suffix);
    static constexpr std::array<size_t, NumReceiverChannels> receiver_channel_to_entry_index =
        tt::tt_fabric::named_ct_arg_array<size_t, NumReceiverChannels>(Names::receiver_prefix, Names::channel_suffix);
};
