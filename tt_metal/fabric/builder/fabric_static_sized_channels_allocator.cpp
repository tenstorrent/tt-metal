// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/builder/fabric_static_sized_channels_allocator.hpp"
#include "tt_metal/fabric/builder/fabric_builder_helpers.hpp"
#include "tt_metal/fabric/builder/fabric_slot_allocator.hpp"
#include <tt-logger/tt-logger.hpp>
#include <enchantum/enchantum.hpp>
#include <tt_stl/indestructible.hpp>
#include <tt_stl/assert.hpp>
#include <tt_stl/fmt.hpp>
#include <algorithm>
#include <numeric>

namespace tt::tt_fabric {

size_t FabricStaticSizedChannelsAllocator::get_sender_channel_base_address(size_t vc_id, size_t channel_id) const {
    TT_FATAL(
        vc_id < builder_config::MAX_NUM_VCS, "VC ID {} out of bounds (max {})", vc_id, builder_config::MAX_NUM_VCS);
    TT_FATAL(
        channel_id < sender_channels_base_address[vc_id].size(),
        "Sender channel ID {} out of bounds for VC{}",
        channel_id,
        vc_id);
    return sender_channels_base_address[vc_id][channel_id];
}

size_t FabricStaticSizedChannelsAllocator::get_sender_channel_number_of_slots(size_t vc_id, size_t channel_id) const {
    TT_FATAL(
        vc_id < builder_config::MAX_NUM_VCS, "VC ID {} out of bounds (max {})", vc_id, builder_config::MAX_NUM_VCS);
    TT_FATAL(
        channel_id < sender_channels_num_buffers[vc_id].size(),
        "Sender channel ID {} out of bounds for VC{}",
        channel_id,
        vc_id);
    return sender_channels_num_buffers[vc_id][channel_id];
}

size_t FabricStaticSizedChannelsAllocator::get_receiver_channel_number_of_slots(size_t vc_id, size_t channel_id) const {
    TT_FATAL(
        vc_id < builder_config::MAX_NUM_VCS, "VC ID {} out of bounds (max {})", vc_id, builder_config::MAX_NUM_VCS);
    TT_FATAL(
        channel_id < receiver_channels_num_buffers[vc_id].size(),
        "Receiver channel ID {} out of bounds for VC{}",
        channel_id,
        vc_id);
    return receiver_channels_num_buffers[vc_id][channel_id];
}

size_t FabricStaticSizedChannelsAllocator::get_receiver_channel_base_address(size_t vc_id, size_t channel_id) const {
    TT_FATAL(
        vc_id < builder_config::MAX_NUM_VCS, "VC ID {} out of bounds (max {})", vc_id, builder_config::MAX_NUM_VCS);
    TT_FATAL(
        channel_id < receiver_channels_base_address[vc_id].size(),
        "Receiver channel ID {} out of bounds for VC{}",
        channel_id,
        vc_id);
    return receiver_channels_base_address[vc_id][channel_id];
}

FabricStaticSizedChannelsAllocator::FabricStaticSizedChannelsAllocator(
    tt::tt_fabric::Topology topology,
    const FabricEriscDatamoverOptions& options,
    const std::array<size_t, builder_config::MAX_NUM_VCS>& num_used_sender_channels_per_vc,
    const std::array<size_t, builder_config::MAX_NUM_VCS>& num_used_receiver_channels_per_vc,
    size_t channel_buffer_size_bytes,
    size_t available_channel_buffering_space,
    const std::vector<MemoryRegion>& memory_regions) :
    FabricChannelAllocator(topology, options, memory_regions),
    num_used_sender_channels_per_vc(num_used_sender_channels_per_vc),
    num_used_receiver_channels_per_vc(num_used_receiver_channels_per_vc),
    channel_buffer_size_bytes(channel_buffer_size_bytes),
    available_channel_buffering_space(available_channel_buffering_space) {
    // Compute buffer region start from memory regions
    TT_FATAL(!memory_regions.empty(), "Memory regions must not be empty");
    this->buffer_region_start = memory_regions[0].start_address;

    // Set max_l1_loading_size from memory regions
    this->max_l1_loading_size = memory_regions[0].get_end_address();
    for (const auto& region : memory_regions) {
        this->max_l1_loading_size = std::max(this->max_l1_loading_size, region.get_end_address());
    }

    // Per-VC buffer slot arrays
    std::array<std::array<size_t, builder_config::num_max_sender_channels>, builder_config::MAX_NUM_VCS>
        num_sender_buffer_slots_per_vc = {};
    std::array<std::array<size_t, builder_config::num_max_receiver_channels>, builder_config::MAX_NUM_VCS>
        num_receiver_buffer_slots_per_vc = {};

    bool has_tensix_extension = options.fabric_tensix_config != tt::tt_fabric::FabricTensixConfig::DISABLED;

    configure_buffer_slots_helper(topology, options, num_sender_buffer_slots_per_vc, num_receiver_buffer_slots_per_vc);

    // If VC0 uses PackedChannels (Blackhole 2D, no Tensix extension), convert VC0 channel counts from fixed slots
    // into logical quanta N_q (Q = 128 B) with contiguous overhang G = q_max - 1 quanta, preserving VC1/VC2 verbatim.
    if (is_vc_packed(0) && !has_tensix_extension && options.arch == tt::ARCH::BLACKHOLE) {
        size_t other_vcs_bytes = 0;
        for (size_t vc = 1; vc < builder_config::MAX_NUM_VCS; ++vc) {
            for (size_t i = 0; i < num_used_sender_channels_per_vc[vc]; ++i) {
                other_vcs_bytes += num_sender_buffer_slots_per_vc[vc][i] * channel_buffer_size_bytes;
            }
            for (size_t i = 0; i < num_used_receiver_channels_per_vc[vc]; ++i) {
                other_vcs_bytes += num_receiver_buffer_slots_per_vc[vc][i] * channel_buffer_size_bytes;
            }
        }
        TT_FATAL(
            other_vcs_bytes < available_channel_buffering_space,
            "VC1/VC2 channel bytes ({}) leave no space for packed VC0 (avail {})",
            other_vcs_bytes,
            available_channel_buffering_space);
        const size_t vc0_avail_bytes = available_channel_buffering_space - other_vcs_bytes;
        const size_t q_max = packed_channel_q_max(channel_buffer_size_bytes);
        const size_t overhang_q = packed_channel_overhang_quanta(channel_buffer_size_bytes);
        const size_t total_phys_q = vc0_avail_bytes / PACKED_CHANNEL_QUANTUM_BYTES;

        const size_t n_tx = num_used_sender_channels_per_vc[0];
        const size_t n_rx = num_used_receiver_channels_per_vc[0];
        const uint32_t worker_ch = get_worker_connected_sender_channel();
        const bool has_worker = n_tx > 0 && worker_ch < n_tx;
        const size_t n_fwd = has_worker ? (n_tx - 1) : n_tx;
        const size_t n_ch = n_rx + (has_worker ? 1 : 0) + n_fwd;
        TT_FATAL(n_ch > 0, "PackedChannels VC0 has zero active channels");
        TT_FATAL(
            total_phys_q >= n_rx * (overhang_q + q_max) + n_tx * q_max,
            "Insufficient L1 space ({} B = {} q) for {} packed VC0 channels (q_max={}, rx_overhang={})",
            vc0_avail_bytes,
            total_phys_q,
            n_ch,
            q_max,
            overhang_q);

        // Sender-Only Zero-Overhang Wrap-to-0: sender channels (WRK, FWD) pay 0 overhang and are sized as exact whole
        // multiples of q_max (matching FIXED_SLOT 8 KB depth with 0 wrap waste on max-size streams); only RX0 keeps
        // Modulo-N_q overhang (q_max - 1) so Ethernet TXQ0/RX0 stay sentinel-free and Torus BFC remains 1 * q_max.
        const size_t total_logical_q = total_phys_q - n_rx * overhang_q;
        const size_t fixed_rx = n_rx > 0 ? num_receiver_buffer_slots_per_vc[0][0] : 0;
        const size_t fixed_wrk = has_worker ? num_sender_buffer_slots_per_vc[0][worker_ch] : 0;
        size_t fixed_fwd = 0;
        for (size_t i = 0; i < n_tx; ++i) {
            if (!has_worker || i != worker_ch) {
                fixed_fwd = num_sender_buffer_slots_per_vc[0][i];
                break;
            }
        }
        const size_t fixed_total = n_rx * fixed_rx + (has_worker ? fixed_wrk : 0) + n_fwd * fixed_fwd;
        TT_FATAL(fixed_total > 0, "PackedChannels VC0 fixed baseline has zero slots");

        // Preserve FIXED_SLOT whole-packet depth on RX0 and FWD first (RX0 governs link RTT & Torus BFC; FWD governs
        // multi-hop transit), taking the single RX0 overhang slot out of WRK (which is deeper than RX0/FWD in
        // FIXED_SLOT) and giving any remaining quanta to RX0.
        size_t nq_fwd = n_fwd > 0 ? std::min<size_t>(PACKED_CHANNEL_MAX_LOGICAL_QUANTA, fixed_fwd * q_max) : 0;
        const size_t min_rx_q = n_rx > 0 ? (2 * q_max) : 0;
        const size_t target_rx_q =
            n_rx > 0 ? std::min<size_t>(PACKED_CHANNEL_MAX_LOGICAL_QUANTA, std::max<size_t>(min_rx_q, fixed_rx * q_max))
                     : 0;
        const size_t min_wrk_q = has_worker ? q_max : 0;
        size_t nq_wrk = 0;
        size_t nq_rx = 0;
        if (n_rx == 0) {
            const size_t desired_wrk =
                has_worker ? std::min<size_t>(PACKED_CHANNEL_MAX_LOGICAL_QUANTA, fixed_wrk * q_max) : 0;
            if (desired_wrk + n_fwd * nq_fwd <= total_logical_q) {
                nq_wrk = desired_wrk;
            } else {
                nq_fwd = n_fwd > 0 ? ((total_logical_q * fixed_fwd) / fixed_total / q_max) * q_max : 0;
                nq_wrk = has_worker ? std::min<size_t>(
                                          PACKED_CHANNEL_MAX_LOGICAL_QUANTA,
                                          ((total_logical_q - n_fwd * nq_fwd) / q_max) * q_max)
                                    : 0;
            }
        } else if (n_fwd * nq_fwd + n_rx * target_rx_q + min_wrk_q <= total_logical_q) {
            const size_t rem_for_wrk = total_logical_q - n_fwd * nq_fwd - n_rx * target_rx_q;
            const size_t max_wrk_q =
                has_worker ? std::min<size_t>(PACKED_CHANNEL_MAX_LOGICAL_QUANTA, fixed_wrk * q_max) : 0;
            nq_wrk = has_worker ? std::min<size_t>(max_wrk_q, (rem_for_wrk / q_max) * q_max) : 0;
            nq_rx = std::min<size_t>(
                PACKED_CHANNEL_MAX_LOGICAL_QUANTA, (total_logical_q - n_fwd * nq_fwd - nq_wrk) / n_rx);
        } else {
            // Tight fallback: proportional split with sender channels snapped to whole q_max multiples.
            nq_fwd = n_fwd > 0 ? std::max<size_t>(
                                     q_max,
                                     std::min<size_t>(
                                         PACKED_CHANNEL_MAX_LOGICAL_QUANTA,
                                         ((total_logical_q * fixed_fwd) / fixed_total / q_max) * q_max))
                               : 0;
            nq_rx = std::max<size_t>(
                min_rx_q,
                std::min<size_t>(PACKED_CHANNEL_MAX_LOGICAL_QUANTA, (total_logical_q * fixed_rx) / fixed_total));
            const size_t rem_q = total_logical_q > (n_rx * nq_rx + n_fwd * nq_fwd)
                                     ? (total_logical_q - n_rx * nq_rx - n_fwd * nq_fwd)
                                     : q_max;
            nq_wrk = has_worker ? std::min<size_t>(
                                      PACKED_CHANNEL_MAX_LOGICAL_QUANTA, std::max<size_t>(q_max, (rem_q / q_max) * q_max))
                                : 0;
        }

        for (size_t i = 0; i < n_tx; ++i) {
            num_sender_buffer_slots_per_vc[0][i] = (has_worker && i == worker_ch) ? nq_wrk : nq_fwd;
        }
        for (size_t i = 0; i < n_rx; ++i) {
            num_receiver_buffer_slots_per_vc[0][i] = nq_rx;
        }
        log_debug(
            tt::LogFabric,
            "PackedChannels VC0 sender-zero-overhang allocation (Q=128 B, q_max={}, rx_overhang={} q): rx={} q, "
            "worker={} q, fwd(x{})={} q",
            q_max,
            overhang_q,
            nq_rx,
            nq_wrk,
            n_fwd,
            nq_fwd);
    }

    // Calculate total bytes across all VCs
    size_t total_allocated_bytes = 0;
    for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
        for (size_t i = 0; i < num_used_sender_channels_per_vc[vc]; ++i) {
            total_allocated_bytes += sender_channel_size_bytes_for(vc, num_sender_buffer_slots_per_vc[vc][i]);
        }
        for (size_t i = 0; i < num_used_receiver_channels_per_vc[vc]; ++i) {
            total_allocated_bytes += receiver_channel_size_bytes_for(vc, num_receiver_buffer_slots_per_vc[vc][i]);
        }

        log_trace(tt::LogFabric, "VC{} num_sender_buffer_slots: {}", vc, num_sender_buffer_slots_per_vc[vc]);
        log_trace(tt::LogFabric, "VC{} num_receiver_buffer_slots: {}", vc, num_receiver_buffer_slots_per_vc[vc]);
    }
    TT_FATAL(
        total_allocated_bytes <= available_channel_buffering_space,
        "Total channel size of {} B exceeds available space of {} B",
        total_allocated_bytes,
        available_channel_buffering_space);

    log_trace(tt::LogFabric, "Available channel buffering space: {}", this->available_channel_buffering_space);

    // Set channel sizes and num buffers per VC
    for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
        // set the sender channel sizes and num buffers
        for (uint32_t i = 0; i < num_used_sender_channels_per_vc[vc]; i++) {
            this->sender_channels_size_bytes[vc][i] =
                sender_channel_size_bytes_for(vc, num_sender_buffer_slots_per_vc[vc][i]);
            this->sender_channels_num_buffers[vc][i] = num_sender_buffer_slots_per_vc[vc][i];
        }
        // set the local receiver channel sizes and num buffers
        for (uint32_t i = 0; i < num_used_receiver_channels_per_vc[vc]; i++) {
            this->receiver_channels_size_bytes[vc][i] =
                receiver_channel_size_bytes_for(vc, num_receiver_buffer_slots_per_vc[vc][i]);
            this->receiver_channels_num_buffers[vc][i] = num_receiver_buffer_slots_per_vc[vc][i];
        }
    }

    assign_base_addresses();
    const size_t buffer_addr_end = this->channel_buffers_end_address;

    log_trace(tt::LogFabric, "Available channel buffering space: {}", this->available_channel_buffering_space);

    auto skip_current_sender_channel = [&](uint32_t vc_id, uint32_t idx) -> bool {
        // for fabric with tensix extension, only check the worker channel (VC0 channel 0), other channels are skipped
        uint32_t target_channel = get_worker_connected_sender_channel();
        return !((vc_id == 0 && idx == target_channel) || !has_tensix_extension);
    };

    // Validate sender channels per VC
    for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
        for (uint32_t i = 0; i < num_used_sender_channels_per_vc[vc]; i++) {
            if (!skip_current_sender_channel(vc, i)) {
                TT_FATAL(
                    this->sender_channels_size_bytes[vc][i] > 0,
                    "Internal error when computing `sender_channels_size_bytes[VC{}][{}]` which was computed to be "
                    "size 0",
                    vc,
                    i);
            }
        }
    }

    // Validate receiver channels per VC
    for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
        for (uint32_t i = 0; i < num_used_receiver_channels_per_vc[vc]; i++) {
            TT_FATAL(
                this->receiver_channels_size_bytes[vc][i] > 0,
                "Internal error when computing `receiver_channels_size_bytes[VC{}][{}]` which was computed to be size "
                "0",
                vc,
                i);
        }
    }

    // Validate total size across all VCs
    size_t total_size = 0;
    for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
        total_size += std::accumulate(
            this->sender_channels_size_bytes[vc].begin(),
            this->sender_channels_size_bytes[vc].begin() + num_used_sender_channels_per_vc[vc],
            0ul);
        total_size += std::accumulate(
            this->receiver_channels_size_bytes[vc].begin(),
            this->receiver_channels_size_bytes[vc].begin() + num_used_receiver_channels_per_vc[vc],
            0ul);
    }

    TT_FATAL(
        total_size <= this->available_channel_buffering_space,
        "Internal error when computing channel sizes. Total channel size {} exceeds available space {}",
        total_size,
        this->available_channel_buffering_space);
    TT_FATAL(
        buffer_addr_end <= this->max_l1_loading_size,
        "Internal error - channel buffers spilled past the end of usable L1 region.");
}

FabricStaticSizedChannelsAllocator::FabricStaticSizedChannelsAllocator(
    const FabricStaticSizedChannelsAllocator& reference,
    const std::array<size_t, builder_config::MAX_NUM_VCS>& num_sender_channels_per_vc) :
    FabricStaticSizedChannelsAllocator(reference) {
    for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
        TT_FATAL(
            num_sender_channels_per_vc[vc] <= reference.num_used_sender_channels_per_vc[vc],
            "VC{} has {} sender channels, more than the {} the fabric allocates for",
            vc,
            num_sender_channels_per_vc[vc],
            reference.num_used_sender_channels_per_vc[vc]);
        this->num_used_sender_channels_per_vc[vc] = num_sender_channels_per_vc[vc];
        for (size_t i = num_sender_channels_per_vc[vc]; i < builder_config::num_max_sender_channels; ++i) {
            this->sender_channels_size_bytes[vc][i] = 0;
            this->sender_channels_num_buffers[vc][i] = 0;
            this->sender_channels_base_address[vc][i] = 0;
        }
    }
    assign_base_addresses();
}

namespace {

std::array<size_t, builder_config::MAX_NUM_VCS> sender_counts_of(const RouterChannelLayout& layout) {
    std::array<size_t, builder_config::MAX_NUM_VCS> counts{};
    for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
        counts[vc] = layout.senders[vc].size();
    }
    return counts;
}

}  // namespace

FabricStaticSizedChannelsAllocator::FabricStaticSizedChannelsAllocator(
    const FabricStaticSizedChannelsAllocator& reference, const RouterChannelLayout& layout) :
    FabricStaticSizedChannelsAllocator(reference, sender_counts_of(layout)) {
    size_t end = buffer_region_start;
    const auto place = [&](size_t vc,
                           bool is_sender,
                           const RouterChannelLayout::Channel& channel,
                           size_t& base,
                           size_t& num_buffers,
                           size_t& size) {
        base = channel.base_address;
        num_buffers = channel.num_slots;
        size = is_sender ? sender_channel_size_bytes_for(vc, channel.num_slots)
                         : receiver_channel_size_bytes_for(vc, channel.num_slots);
        end = std::max(end, base + size);
    };
    for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
        TT_FATAL(
            layout.receivers[vc].size() == num_used_receiver_channels_per_vc[vc],
            "Layout has {} VC{} receivers, the fabric {}",
            layout.receivers[vc].size(),
            vc,
            num_used_receiver_channels_per_vc[vc]);
        for (size_t i = 0; i < layout.senders[vc].size(); ++i) {
            place(
                vc,
                true,
                layout.senders[vc][i],
                sender_channels_base_address[vc][i],
                sender_channels_num_buffers[vc][i],
                sender_channels_size_bytes[vc][i]);
        }
        for (size_t i = 0; i < layout.receivers[vc].size(); ++i) {
            place(
                vc,
                false,
                layout.receivers[vc][i],
                receiver_channels_base_address[vc][i],
                receiver_channels_num_buffers[vc][i],
                receiver_channels_size_bytes[vc][i]);
        }
    }
    TT_FATAL(end <= max_l1_loading_size, "Layout spills past the end of usable L1 ({:#x} > {:#x})", end, max_l1_loading_size);
    channel_buffers_end_address = end;
}

RouterChannelLayout FabricStaticSizedChannelsAllocator::get_layout() const {
    RouterChannelLayout layout;
    for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
        for (size_t i = 0; i < num_used_sender_channels_per_vc[vc]; ++i) {
            layout.senders[vc].push_back(
                {static_cast<uint32_t>(sender_channels_base_address[vc][i]),
                 static_cast<uint32_t>(sender_channels_num_buffers[vc][i])});
        }
        for (size_t i = 0; i < num_used_receiver_channels_per_vc[vc]; ++i) {
            layout.receivers[vc].push_back(
                {static_cast<uint32_t>(receiver_channels_base_address[vc][i]),
                 static_cast<uint32_t>(receiver_channels_num_buffers[vc][i])});
        }
    }
    return layout;
}

void FabricStaticSizedChannelsAllocator::assign_base_addresses() {
    // Senders first, then receivers, each in VC order.
    uint32_t sender_buffer_addr = buffer_region_start;
    for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
        for (uint32_t i = 0; i < num_used_sender_channels_per_vc[vc]; i++) {
            this->sender_channels_base_address[vc][i] = sender_buffer_addr;
            sender_buffer_addr += this->sender_channels_size_bytes[vc][i];
            log_trace(
                tt::LogFabric, "VC{} Sender {} channel_start: {}", vc, i, this->sender_channels_base_address[vc][i]);
        }
    }

    uint32_t receiver_buffer_addr = sender_buffer_addr;
    for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
        for (uint32_t i = 0; i < num_used_receiver_channels_per_vc[vc]; i++) {
            this->receiver_channels_base_address[vc][i] = receiver_buffer_addr;
            receiver_buffer_addr += this->receiver_channels_size_bytes[vc][i];
            log_trace(
                tt::LogFabric,
                "VC{} Receiver {} channel_start: {}",
                vc,
                i,
                this->receiver_channels_base_address[vc][i]);
        }
    }
    this->channel_buffers_end_address = receiver_buffer_addr;
}

void FabricStaticSizedChannelsAllocator::configure_buffer_slots_helper(
    Topology topology,
    const FabricEriscDatamoverOptions& options,
    std::array<std::array<size_t, builder_config::num_max_sender_channels>, builder_config::MAX_NUM_VCS>&
        num_sender_buffer_slots_per_vc,
    std::array<std::array<size_t, builder_config::num_max_receiver_channels>, builder_config::MAX_NUM_VCS>&
        num_receiver_buffer_slots_per_vc) {
    // Per-VC buffer slot configuration: {vc0_sender, vc0_receiver, vc1_sender, vc1_receiver, vc2_sender, vc2_receiver}
    struct PerVcBufferSlots {
        size_t vc0_sender_slots;
        size_t vc0_receiver_slots;
        size_t vc1_sender_slots;
        size_t vc1_receiver_slots;
        size_t vc2_sender_slots;
        size_t vc2_receiver_slots;
    };

    // fabric with tensix extension uses different buffer slots options, since only one or two sender channels are
    // used by fabric router, while other sender channels are skipped and have 0 buffer slots.
    // Format: {vc0_sender, vc0_receiver, vc1_sender, vc1_receiver}
    static const std::vector<std::vector<PerVcBufferSlots>> default_with_tensix_buffer_slot_options = {
        // WORMHOLE_B0
        {
            {16, 16, 0, 0, 0, 0},  // Option 1
            {8, 16, 0, 0, 0, 0},   // Option 2
            {8, 8, 0, 0, 0, 0},    // Option 3
            {4, 8, 0, 0, 0, 0},    // Option 4
            {4, 4, 0, 0, 0, 0},    // Option 5: VC0 only, smaller
            {2, 4, 0, 0, 0, 0},    // Option 6: VC0 only, smaller
            {2, 2, 0, 0, 0, 0},    // Option 7: VC0 only, smaller
            {1, 2, 0, 0, 0, 0},    // Option 8: VC0 only, smallest
            {1, 1, 0, 0, 0, 0},    // Option 9: VC0 only, smallest
            {4, 8, 4, 4, 0, 0},    // Option 10: supports VC0+VC1
            {4, 8, 2, 2, 0, 0},    // Option 11: supports VC0+VC1
            {4, 4, 2, 2, 0, 0},    // Option 12: supports VC0+VC1
            {2, 2, 2, 2, 0, 0}     // Option 13: supports VC0+VC1
        },
        // BLACKHOLE
        {
            {32, 32, 0, 0, 0, 0},  // Option 1
            {16, 32, 0, 0, 0, 0},  // Option 2
            {16, 16, 0, 0, 0, 0},  // Option 3
            {8, 16, 0, 0, 0, 0},   // Option 4
            {8, 8, 0, 0, 0, 0},    // Option 5
            {4, 8, 0, 0, 0, 0},    // Option 6
            {4, 4, 0, 0, 0, 0},    // Option 7
            {2, 4, 0, 0, 0, 0},    // Option 8
            {2, 2, 0, 0, 0, 0},    // Option 9
            {1, 2, 0, 0, 0, 0},    // Option 10
            {1, 1, 0, 0, 0, 0},    // Option 11
            {4, 8, 2, 4, 0, 0},    // Option 12: supports VC0+VC1
            {4, 8, 2, 2, 0, 0},    // Option 13: supports VC0+VC1, smaller VC1 receiver
            {2, 4, 2, 2, 0, 0},    // Option 14: supports VC0+VC1, smaller overall
            {2, 4, 1, 1, 0, 0},    // Option 15: supports VC0+VC1, smaller overall
            {2, 2, 1, 1, 0, 0},    // Option 16: supports VC0+VC1, smaller overall
            {1, 1, 1, 1, 0, 0}     // Option 17: supports VC0+VC1, smaller overall

        }};

    auto get_num_buffer_slots = [](Topology topology,
                                   size_t arch_index,
                                   bool vc1_present,
                                   bool vc2_present) -> const std::vector<PerVcBufferSlots>& {
        // Architecture-specific buffer slot configurations per VC, split by active VC count
        // Format: {vc0_sender, vc0_receiver, vc1_sender, vc1_receiver, vc2_sender, vc2_receiver}

        // VC0-only mesh options: vc1 slots = 0, vc2 slots = 0
        static const std::vector<std::vector<PerVcBufferSlots>> vc0_only_mesh_buffer_slot_options = {
            // WORMHOLE_B0
            {
                {7, 11, 0, 0, 0, 0},  // Option 1: VC0 only
                {4, 8, 0, 0, 0, 0},   // Option 2: VC0 only, smaller
                {4, 4, 0, 0, 0, 0},   // Option 3: VC0 only, smaller
                {2, 4, 0, 0, 0, 0},   // Option 4: VC0 only, smaller
                {2, 2, 0, 0, 0, 0},   // Option 5: VC0 only, smaller
                {1, 2, 0, 0, 0, 0},   // Option 6: VC0 only, smallest
                {1, 1, 0, 0, 0, 0}    // Option 7: VC0 only, smallest
            },
            // BLACKHOLE
            {
                {32, 32, 0, 0, 0, 0},  // Option 1: VC0 only
                {16, 32, 0, 0, 0, 0},  // Option 2: VC0 only
                {16, 16, 0, 0, 0, 0},  // Option 3: VC0 only
                {8, 16, 0, 0, 0, 0},   // Option 4: VC0 only
                {8, 8, 0, 0, 0, 0},    // Option 5: VC0 only
                {4, 8, 0, 0, 0, 0},    // Option 6: VC0 only
                {4, 4, 0, 0, 0, 0},    // Option 7: VC0 only, smaller
                {2, 4, 0, 0, 0, 0},    // Option 8: VC0 only, smaller
                {2, 2, 0, 0, 0, 0},    // Option 9: VC0 only, smaller
                {1, 2, 0, 0, 0, 0},    // Option 10: VC0 only, smallest
                {1, 1, 0, 0, 0, 0}     // Option 11: VC0 only, smallest
            }};

        // VC0+VC1 mesh options: vc1 slots > 0, vc2 slots = 0
        static const std::vector<std::vector<PerVcBufferSlots>> vc0_vc1_mesh_buffer_slot_options = {
            // WORMHOLE_B0
            {
                {4, 8, 2, 4, 0, 0},  // Option 1: supports VC0+VC1
                {4, 8, 2, 2, 0, 0},  // Option 2: supports VC0+VC1, smaller VC1 receiver
                {2, 4, 2, 2, 0, 0},  // Option 3: supports VC0+VC1, smaller overall
                {2, 4, 1, 1, 0, 0},  // Option 4: supports VC0+VC1, smaller overall
                {2, 2, 1, 1, 0, 0},  // Option 5: supports VC0+VC1, smaller overall
                {1, 1, 1, 1, 0, 0}   // Option 6: supports VC0+VC1, smallest
            },
            // BLACKHOLE
            {
                {4, 8, 2, 4, 0, 0},  // Option 1: supports VC0+VC1
                {4, 8, 2, 2, 0, 0},  // Option 2: supports VC0+VC1, smaller VC1 receiver
                {2, 4, 2, 2, 0, 0},  // Option 3: supports VC0+VC1, smaller overall
                {2, 4, 1, 1, 0, 0},  // Option 4: supports VC0+VC1, smaller overall
                {2, 2, 1, 1, 0, 0},  // Option 5: supports VC0+VC1, smaller overall
                {1, 1, 1, 1, 0, 0}   // Option 6: supports VC0+VC1, smallest
            }};

        // VC0+VC1+VC2 mesh options: vc2 mirrors vc1 values in each row
        static const std::vector<std::vector<PerVcBufferSlots>> vc0_vc1_vc2_mesh_buffer_slot_options = {
            // WORMHOLE_B0
            {
                {4, 8, 2, 4, 2, 4},  // Option 1: supports VC0+VC1+VC2
                {4, 8, 2, 2, 2, 2},  // Option 2: supports VC0+VC1+VC2, smaller VC1/VC2 receiver
                {2, 4, 2, 2, 2, 2},  // Option 3: supports VC0+VC1+VC2, smaller overall
                {2, 4, 1, 1, 1, 1},  // Option 4: supports VC0+VC1+VC2, smaller overall
                {2, 2, 1, 1, 1, 1},  // Option 5: supports VC0+VC1+VC2, smaller overall
                {1, 1, 1, 1, 1, 1}   // Option 6: supports VC0+VC1+VC2, smallest
            },
            // BLACKHOLE
            {
                {4, 8, 2, 4, 2, 4},  // Option 1: supports VC0+VC1+VC2
                {4, 8, 2, 2, 2, 2},  // Option 2: supports VC0+VC1+VC2, smaller VC1/VC2 receiver
                {2, 4, 2, 2, 2, 2},  // Option 3: supports VC0+VC1+VC2, smaller overall
                {2, 4, 1, 1, 1, 1},  // Option 4: supports VC0+VC1+VC2, smaller overall
                {2, 2, 1, 1, 1, 1},  // Option 5: supports VC0+VC1+VC2, smaller overall
                {1, 1, 1, 1, 1, 1}   // Option 6: supports VC0+VC1+VC2, smallest
            }};

        // VC0+VC2 mesh options (no VC1): vc1 slots = 0, vc2 mirrors vc0-only reduced values
        static const std::vector<std::vector<PerVcBufferSlots>> vc0_vc2_mesh_buffer_slot_options = {
            // WORMHOLE_B0
            {
                {7, 11, 0, 0, 2, 4},  // Option 1: supports VC0+VC2
                {4, 8, 0, 0, 2, 4},   // Option 2: supports VC0+VC2, smaller VC0
                {4, 8, 0, 0, 2, 2},   // Option 3: supports VC0+VC2, smaller VC2 receiver
                {2, 4, 0, 0, 2, 2},   // Option 4: supports VC0+VC2, smaller overall
                {2, 4, 0, 0, 1, 1},   // Option 5: supports VC0+VC2, smaller overall
                {2, 2, 0, 0, 1, 1},   // Option 6: supports VC0+VC2, smaller overall
                {1, 1, 0, 0, 1, 1}    // Option 7: supports VC0+VC2, smallest
            },
            // BLACKHOLE
            {
                {7, 11, 0, 0, 2, 4},  // Option 1: supports VC0+VC2
                {4, 8, 0, 0, 2, 4},   // Option 2: supports VC0+VC2, smaller VC0
                {4, 8, 0, 0, 2, 2},   // Option 3: supports VC0+VC2, smaller VC2 receiver
                {2, 4, 0, 0, 2, 2},   // Option 4: supports VC0+VC2, smaller overall
                {2, 4, 0, 0, 1, 1},   // Option 5: supports VC0+VC2, smaller overall
                {2, 2, 0, 0, 1, 1},   // Option 6: supports VC0+VC2, smaller overall
                {1, 1, 0, 0, 1, 1}    // Option 7: supports VC0+VC2, smallest
            }};

        static const std::vector<std::vector<PerVcBufferSlots>> other_buffer_slot_options = {
            // WORMHOLE_B0
            {{16, 16, 0, 0, 0, 0},  // Only VC0 for non-mesh topologies.
             {8, 16, 0, 0, 0, 0},
             {8, 8, 0, 0, 0, 0},
             {4, 8, 0, 0, 0, 0},
             {4, 4, 0, 0, 0, 0},
             {2, 4, 0, 0, 0, 0},
             {2, 2, 0, 0, 0, 0},
             {1, 2, 0, 0, 0, 0},
             {1, 1, 0, 0, 0, 0}},
            // BLACKHOLE
            {{32, 32, 0, 0, 0, 0},  // Only VC0 for non-mesh topologies.
             {16, 32, 0, 0, 0, 0},
             {16, 16, 0, 0, 0, 0},
             {8, 16, 0, 0, 0, 0},
             {8, 8, 0, 0, 0, 0},
             {4, 8, 0, 0, 0, 0},
             {4, 4, 0, 0, 0, 0},
             {2, 4, 0, 0, 0, 0},
             {2, 2, 0, 0, 0, 0},
             {1, 2, 0, 0, 0, 0},
             {1, 1, 0, 0, 0, 0}}};

        static ttsl::Indestructible<std::vector<std::vector<PerVcBufferSlots>>> vc0_only_mesh_slots(
            vc0_only_mesh_buffer_slot_options);
        static ttsl::Indestructible<std::vector<std::vector<PerVcBufferSlots>>> vc0_vc1_mesh_slots(
            vc0_vc1_mesh_buffer_slot_options);
        static ttsl::Indestructible<std::vector<std::vector<PerVcBufferSlots>>> vc0_vc2_mesh_slots(
            vc0_vc2_mesh_buffer_slot_options);
        static ttsl::Indestructible<std::vector<std::vector<PerVcBufferSlots>>> vc0_vc1_vc2_mesh_slots(
            vc0_vc1_vc2_mesh_buffer_slot_options);
        static ttsl::Indestructible<std::vector<std::vector<PerVcBufferSlots>>> other_slots(other_buffer_slot_options);

        if (topology == Topology::Mesh || topology == Topology::Torus) {
            // Select table based on which VCs are actually active
            if (vc1_present && vc2_present) {
                return vc0_vc1_vc2_mesh_slots.get()[arch_index];
            }
            if (vc2_present) {
                return vc0_vc2_mesh_slots.get()[arch_index];
            }
            if (vc1_present) {
                return vc0_vc1_mesh_slots.get()[arch_index];
            }
            return vc0_only_mesh_slots.get()[arch_index];
        }
        return other_slots.get()[arch_index];
    };

    auto get_optimal_num_slots_per_vc = [this](
                                            auto& buffer_slot_options,
                                            size_t num_vc0_sender_channels,
                                            size_t num_vc0_receiver_channels,
                                            size_t num_vc1_sender_channels,
                                            size_t num_vc1_receiver_channels,
                                            size_t num_vc2_sender_channels,
                                            size_t num_vc2_receiver_channels,
                                            size_t& vc0_sender_buffer_slots,
                                            size_t& vc0_receiver_buffer_slots,
                                            size_t& vc1_sender_buffer_slots,
                                            size_t& vc1_receiver_buffer_slots,
                                            size_t& vc2_sender_buffer_slots,
                                            size_t& vc2_receiver_buffer_slots) {
        bool vc1_needed = (num_vc1_sender_channels > 0) || (num_vc1_receiver_channels > 0);
        bool vc2_needed = (num_vc2_sender_channels > 0) || (num_vc2_receiver_channels > 0);
        bool found_valid_option = false;
        for (auto& option : buffer_slot_options) {
            vc0_sender_buffer_slots = option.vc0_sender_slots;
            vc0_receiver_buffer_slots = option.vc0_receiver_slots;
            vc1_sender_buffer_slots = option.vc1_sender_slots;
            vc1_receiver_buffer_slots = option.vc1_receiver_slots;
            vc2_sender_buffer_slots = option.vc2_sender_slots;
            vc2_receiver_buffer_slots = option.vc2_receiver_slots;
            // skip the VC0 only options if VC1 is needed (either sender or receiver channels)
            if (vc1_needed) {
                // Check if we need VC1 sender channels but this option doesn't provide them
                bool skip_due_to_vc1_sender = (num_vc1_sender_channels > 0) && (vc1_sender_buffer_slots == 0);
                // Check if we need VC1 receiver channels but this option doesn't provide them
                bool skip_due_to_vc1_receiver = (num_vc1_receiver_channels > 0) && (vc1_receiver_buffer_slots == 0);

                if (skip_due_to_vc1_sender || skip_due_to_vc1_receiver) {
                    continue;  // Skip this option - VC1 is needed but this option doesn't support it
                }
            }
            // skip options without VC2 slots if VC2 is needed
            if (vc2_needed) {
                bool skip_due_to_vc2_sender = (num_vc2_sender_channels > 0) && (vc2_sender_buffer_slots == 0);
                bool skip_due_to_vc2_receiver = (num_vc2_receiver_channels > 0) && (vc2_receiver_buffer_slots == 0);

                if (skip_due_to_vc2_sender || skip_due_to_vc2_receiver) {
                    continue;  // Skip this option - VC2 is needed but this option doesn't support it
                }
            }

            // Calculate total slots across all VCs
            auto vc0_total_sender_slots = num_vc0_sender_channels * vc0_sender_buffer_slots;
            auto vc0_total_receiver_slots = num_vc0_receiver_channels * vc0_receiver_buffer_slots;
            auto vc1_total_sender_slots = num_vc1_sender_channels * vc1_sender_buffer_slots;
            auto vc1_total_receiver_slots = num_vc1_receiver_channels * vc1_receiver_buffer_slots;
            auto vc2_total_sender_slots = num_vc2_sender_channels * vc2_sender_buffer_slots;
            auto vc2_total_receiver_slots = num_vc2_receiver_channels * vc2_receiver_buffer_slots;

            auto total_num_bytes = (vc0_total_sender_slots + vc0_total_receiver_slots + vc1_total_sender_slots +
                                    vc1_total_receiver_slots + vc2_total_sender_slots + vc2_total_receiver_slots) *
                                   this->channel_buffer_size_bytes;

            if (total_num_bytes <= this->available_channel_buffering_space) {
                found_valid_option = true;
                break;  // Found a configuration that fits
            }
        }

        // Validate that we found a valid option
        if (!found_valid_option) {
            // Debug: print topology and table info
            log_warning(tt::LogFabric, "  buffer_slot_options.size(): {}", buffer_slot_options.size());
            // Debug: print all options tried
            for (size_t idx = 0; idx < buffer_slot_options.size(); ++idx) {
                auto& opt = buffer_slot_options[idx];
                auto total = (num_vc0_sender_channels * opt.vc0_sender_slots +
                              num_vc0_receiver_channels * opt.vc0_receiver_slots +
                              num_vc1_sender_channels * opt.vc1_sender_slots +
                              num_vc1_receiver_channels * opt.vc1_receiver_slots +
                              num_vc2_sender_channels * opt.vc2_sender_slots +
                              num_vc2_receiver_channels * opt.vc2_receiver_slots) *
                             this->channel_buffer_size_bytes;
                log_warning(
                    tt::LogFabric,
                    "  Option {}: vc0({},{}) vc1({},{}) vc2({},{}) = {} bytes (avail: {}, buf_size: {})",
                    idx,
                    opt.vc0_sender_slots,
                    opt.vc0_receiver_slots,
                    opt.vc1_sender_slots,
                    opt.vc1_receiver_slots,
                    opt.vc2_sender_slots,
                    opt.vc2_receiver_slots,
                    total,
                    this->available_channel_buffering_space,
                    this->channel_buffer_size_bytes);
            }
            TT_THROW(
                "Failed to find suitable buffer slot configuration. VC1 needed: {}, VC2 needed: {}, VC0 channels: {} "
                "senders/{} "
                "receivers, VC1 channels: {} senders/{} receivers, VC2 channels: {} senders/{} receivers, Available "
                "space: {} bytes",
                vc1_needed,
                vc2_needed,
                num_vc0_sender_channels,
                num_vc0_receiver_channels,
                num_vc1_sender_channels,
                num_vc1_receiver_channels,
                num_vc2_sender_channels,
                num_vc2_receiver_channels,
                this->available_channel_buffering_space);
        }

        // Additional validation: ensure VC1/VC2 buffer slots are non-zero if those channels are needed
    };

    // auto axis_index = static_cast<std::size_t>(options.edm_axis);
    auto arch = options.arch;
    size_t arch_index;
    if (arch == tt::ARCH::WORMHOLE_B0) {
        arch_index = 0;
    } else if (arch == tt::ARCH::BLACKHOLE) {
        arch_index = 1;
    } else {
        TT_THROW("Unsupported architecture: {}", enchantum::to_string(arch));
    }

    switch (options.fabric_tensix_config) {
        case tt::tt_fabric::FabricTensixConfig::MUX: {
            // MUX mode: Only VC0 channel 0 is used for worker
            uint32_t target_channel = get_worker_connected_sender_channel();
            size_t vc0_sender_buffer_slots, vc0_receiver_buffer_slots;
            size_t vc1_sender_buffer_slots, vc1_receiver_buffer_slots;
            size_t vc2_sender_buffer_slots, vc2_receiver_buffer_slots;

            // get the optimal buffer slots for MUX mode (per-VC)
            get_optimal_num_slots_per_vc(
                default_with_tensix_buffer_slot_options[arch_index],
                num_used_sender_channels_per_vc[0],
                num_used_receiver_channels_per_vc[0],
                num_used_sender_channels_per_vc[1],
                num_used_receiver_channels_per_vc[1],
                num_used_sender_channels_per_vc[2],
                num_used_receiver_channels_per_vc[2],
                vc0_sender_buffer_slots,
                vc0_receiver_buffer_slots,
                vc1_sender_buffer_slots,
                vc1_receiver_buffer_slots,
                vc2_sender_buffer_slots,
                vc2_receiver_buffer_slots);

            // set buffer slots for VC0 worker channel only
            num_sender_buffer_slots_per_vc[0][target_channel] = vc0_sender_buffer_slots;

            // Fill receiver buffer slots for all VCs
            num_receiver_buffer_slots_per_vc[0].fill(vc0_receiver_buffer_slots);
            num_receiver_buffer_slots_per_vc[1].fill(vc1_receiver_buffer_slots);
            num_receiver_buffer_slots_per_vc[2].fill(vc2_receiver_buffer_slots);
            return;
        }
        default: break;
    }

    // Default case: Configure buffer slots with per-VC options
    size_t vc0_sender_buffer_slots, vc0_receiver_buffer_slots;
    size_t vc1_sender_buffer_slots, vc1_receiver_buffer_slots;
    size_t vc2_sender_buffer_slots, vc2_receiver_buffer_slots;

    // Blackhole routers take their slots from the staged allocator (fabric_slot_allocator.hpp): each channel kind's
    // full-rate depth, scaled to the budget. Wormhole keeps the tier table below: the full-rate depths are the
    // Blackhole router's credit loops.
    if (arch == tt::ARCH::BLACKHOLE) {
        configure_staged_buffer_slots(topology, num_sender_buffer_slots_per_vc, num_receiver_buffer_slots_per_vc);
        return;
    }

    // Determine which VCs are active based on channel usage
    bool vc1_present = (num_used_sender_channels_per_vc[1] > 0 || num_used_receiver_channels_per_vc[1] > 0);
    bool vc2_present = (num_used_sender_channels_per_vc[2] > 0 || num_used_receiver_channels_per_vc[2] > 0);

    // Get optimal buffer slots considering active VCs
    get_optimal_num_slots_per_vc(
        get_num_buffer_slots(topology, arch_index, vc1_present, vc2_present),
        num_used_sender_channels_per_vc[0],
        num_used_receiver_channels_per_vc[0],
        num_used_sender_channels_per_vc[1],
        num_used_receiver_channels_per_vc[1],
        num_used_sender_channels_per_vc[2],
        num_used_receiver_channels_per_vc[2],
        vc0_sender_buffer_slots,
        vc0_receiver_buffer_slots,
        vc1_sender_buffer_slots,
        vc1_receiver_buffer_slots,
        vc2_sender_buffer_slots,
        vc2_receiver_buffer_slots);

    // Apply the buffer slot configuration to each VC
    num_sender_buffer_slots_per_vc[0].fill(vc0_sender_buffer_slots);
    num_receiver_buffer_slots_per_vc[0].fill(vc0_receiver_buffer_slots);

    num_sender_buffer_slots_per_vc[1].fill(vc1_sender_buffer_slots);
    num_receiver_buffer_slots_per_vc[1].fill(vc1_receiver_buffer_slots);

    num_sender_buffer_slots_per_vc[2].fill(vc2_sender_buffer_slots);
    num_receiver_buffer_slots_per_vc[2].fill(vc2_receiver_buffer_slots);

    // The per-VC options give every channel of a VC one depth, which can leave whole packet slots unused. On every
    // topology they are spread evenly over VC0's sender channels, the remainder to the worker channel; receive depths
    // stay unchanged. The forwarding channels keep one depth between them, since an upstream router holds one
    // downstream depth per VC (downstream_sender_channels_num_buffers). All to the worker would leave a mesh router's
    // forwarding channels far shallower than its worker channel, which limits forwarded traffic, and a line's worker
    // channel, deeper than its forwarding channel, would take link share from forwarded traffic.
    if (options.fabric_tensix_config == tt::tt_fabric::FabricTensixConfig::DISABLED) {
        size_t allocated_slots = 0;
        for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
            allocated_slots += std::accumulate(
                num_sender_buffer_slots_per_vc[vc].begin(),
                num_sender_buffer_slots_per_vc[vc].begin() + num_used_sender_channels_per_vc[vc],
                size_t{0});
            allocated_slots += std::accumulate(
                num_receiver_buffer_slots_per_vc[vc].begin(),
                num_receiver_buffer_slots_per_vc[vc].begin() + num_used_receiver_channels_per_vc[vc],
                size_t{0});
        }
        const size_t slot_capacity = available_channel_buffering_space / channel_buffer_size_bytes;
        TT_FATAL(allocated_slots <= slot_capacity, "Fabric channel allocation exceeds its slot capacity");
        const size_t spare_slots = slot_capacity - allocated_slots;
        const uint32_t worker_channel = get_worker_connected_sender_channel();

        size_t worker_spare_slots = spare_slots;
        const size_t vc0_sender_channels = num_used_sender_channels_per_vc[0];
        if (vc0_sender_channels > 1) {
            const size_t per_channel = spare_slots / vc0_sender_channels;
            for (size_t channel = 0; channel < vc0_sender_channels; ++channel) {
                if (channel != worker_channel) {
                    const size_t slots =
                        std::min(num_sender_buffer_slots_per_vc[0][channel] + per_channel, MAX_CHANNEL_BUFFER_SLOTS);
                    num_sender_buffer_slots_per_vc[0][channel] = slots;
                }
            }
            worker_spare_slots = spare_slots - (per_channel * (vc0_sender_channels - 1));
        }
        const size_t requested_worker_slots = num_sender_buffer_slots_per_vc[0][worker_channel] + worker_spare_slots;
        const size_t worker_slots = std::min(requested_worker_slots, MAX_CHANNEL_BUFFER_SLOTS);

        num_sender_buffer_slots_per_vc[0][worker_channel] = worker_slots;
    }
}

void FabricStaticSizedChannelsAllocator::configure_staged_buffer_slots(
    Topology topology,
    std::array<std::array<size_t, builder_config::num_max_sender_channels>, builder_config::MAX_NUM_VCS>&
        num_sender_buffer_slots_per_vc,
    std::array<std::array<size_t, builder_config::num_max_receiver_channels>, builder_config::MAX_NUM_VCS>&
        num_receiver_buffer_slots_per_vc) {
    namespace sa = slot_allocator;
    static_assert(sa::NUM_VCS == builder_config::MAX_NUM_VCS);
    // VC0's worker-connected sender channel is its worker and its other senders forward; VC1's senders all forward;
    // VC2's sender is its worker, unless VC2 forwards.
    sa::RouterShape shape;
    shape.buffer_bytes = this->available_channel_buffering_space;
    shape.slot_bytes = this->channel_buffer_size_bytes;
    shape.is_2d = is_2D_topology(topology);
    const size_t vc0_senders = num_used_sender_channels_per_vc[0];
    shape.vcs[0] = {
        std::min<size_t>(vc0_senders, 1),
        vc0_senders - std::min<size_t>(vc0_senders, 1),
        num_used_receiver_channels_per_vc[0]};
    shape.vcs[1] = {0, num_used_sender_channels_per_vc[1], num_used_receiver_channels_per_vc[1]};
    const size_t vc2_senders = num_used_sender_channels_per_vc[2];
    shape.vcs[2] = options_.vc2_forwards ? sa::RouterShape::Vc{0, vc2_senders, num_used_receiver_channels_per_vc[2]}
                                         : sa::RouterShape::Vc{vc2_senders, 0, num_used_receiver_channels_per_vc[2]};
    // Bubble flow control runs on a ring or torus fabric's rings, on its VCs that have it; every router of the fabric
    // gets the same shape, whichever of its axes are rings.
    for (size_t vc = 0; vc < sa::NUM_VCS; ++vc) {
        shape.vcs[vc].bubble_flow_control =
            builder_config::bubble_flow_control_enabled_on_vc(static_cast<uint32_t>(vc), topology);
    }

    const sa::Allocation allocation = sa::allocate_slots(shape);
    TT_FATAL(
        !allocation.error.has_value(),
        "Fabric channel slots ({} B slots, {} B of channel buffers): {}",
        this->channel_buffer_size_bytes,
        this->available_channel_buffering_space,
        allocation.error.value_or(""));
    // f and f' as in fabric_slot_allocator.hpp: the share of the full-rate depths the slots cover, at most 100%.
    const auto squeeze_pct = [](size_t slots, size_t depths) {
        return depths == 0 ? 100.0 : 100.0 * std::min<double>(1.0, static_cast<double>(slots) / depths);
    };
    log_debug(
        tt::LogFabric,
        "Fabric channel slots: {} slots of {} B for {} slots of full-rate depths (f = {:.1f}%); {} left for the "
        "senders' {} (f' = {:.1f}%)",
        allocation.total_slots,
        this->channel_buffer_size_bytes,
        allocation.all_depths,
        squeeze_pct(allocation.total_slots, allocation.all_depths),
        allocation.sender_slots,
        allocation.sender_depths,
        squeeze_pct(allocation.sender_slots, allocation.sender_depths));

    // VC0's forwarding channels are its sender channels other than the worker-connected one, in channel order.
    const uint32_t worker_channel = get_worker_connected_sender_channel();
    std::vector<size_t> vc0_forwarding_channels;
    for (size_t i = 0; i < vc0_senders; ++i) {
        if (i != worker_channel) {
            vc0_forwarding_channels.push_back(i);
        }
    }
    for (const auto& c : allocation.channels) {
        size_t channel = c.index;
        if (c.kind == sa::ChannelKind::Receiver) {
            num_receiver_buffer_slots_per_vc[c.vc][channel] = c.slots;
        } else {
            if (c.vc == 0) {
                channel = c.kind == sa::ChannelKind::Worker ? worker_channel : vc0_forwarding_channels.at(c.index);
            }
            num_sender_buffer_slots_per_vc[c.vc][channel] = c.slots;
        }
        log_debug(
            tt::LogFabric,
            "Fabric channel slots: VC{} {} channel {}: {} slots (full-rate depth {}, set by stage {})",
            c.vc,
            enchantum::to_string(c.kind),
            channel,
            c.slots,
            sa::full_rate_depth(c.vc, c.kind, shape.is_2d),
            c.stage);
    }
    if (allocation.unused_slots > 0) {
        log_debug(
            tt::LogFabric,
            "Fabric channel slots: {} of {} slots unused (no group of the leftover order takes them in whole steps)",
            allocation.unused_slots,
            allocation.total_slots);
    }
}

void FabricStaticSizedChannelsAllocator::emit_ct_args(std::vector<uint32_t>& ct_args) const {
    // Emit sender channel args for all VCs
    for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
        for (size_t i = 0; i < this->num_used_sender_channels_per_vc[vc]; ++i) {
            ct_args.push_back(static_cast<uint32_t>(this->sender_channels_base_address[vc][i]));
            ct_args.push_back(this->sender_channels_num_buffers[vc][i]);
        }
    }

    // Emit receiver channel args for all VCs
    for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
        for (size_t i = 0; i < this->num_used_receiver_channels_per_vc[vc]; ++i) {
            ct_args.push_back(static_cast<uint32_t>(this->receiver_channels_base_address[vc][i]));
            ct_args.push_back(this->receiver_channels_num_buffers[vc][i]);
        }
    }
}

void FabricStaticSizedChannelsAllocator::emit_channel_allocations_ct_args(
    std::vector<uint32_t>& ct_args, size_t num_sender_channels, size_t num_used_receiver_channels) const {
    const size_t num_senders = get_num_sender_channels();
    const size_t num_receivers = get_num_receiver_channels();
    TT_FATAL(
        num_senders <= num_sender_channels,
        "The kernel has {} sender channels, fewer than the router's {}",
        num_sender_channels,
        num_senders);
    // Kernel positions past the router's own senders are never serviced; they get an empty entry, not a live one.
    const bool needs_empty_entry = num_senders < num_sender_channels;
    const size_t empty_entry = num_senders + num_receivers;

    ct_args.push_back(0xabcd1234);
    ct_args.push_back(static_cast<uint32_t>(num_senders + num_receivers + (needs_empty_entry ? 1 : 0)));
    emit_ct_args(ct_args);
    if (needs_empty_entry) {
        ct_args.push_back(0);
        ct_args.push_back(0);
    }

    // Sender channel-to-entry index: the router's senders are its entries in (VC0, VC1, VC2) order.
    for (size_t i = 0; i < num_sender_channels; ++i) {
        ct_args.push_back(static_cast<uint32_t>(i < num_senders ? i : empty_entry));
    }
    // Receiver channel-to-entry index (receivers start after all sender entries)
    for (size_t i = 0; i < num_used_receiver_channels; ++i) {
        ct_args.push_back(static_cast<uint32_t>(num_senders + i));
    }
}

void emit_peer_receiver_allocations_ct_args(
    std::vector<uint32_t>& ct_args,
    const RouterChannelLayout& peer_layout,
    const FabricStaticSizedChannelsAllocator& local_allocator,
    size_t num_receiver_channels) {
    ct_args.push_back(0xabcd1234);
    ct_args.push_back(static_cast<uint32_t>(local_allocator.get_num_receiver_channels()));
    for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
        const auto& receivers = peer_layout.receivers[vc];
        TT_FATAL(
            receivers.size() == local_allocator.get_num_receiver_channels(vc),
            "The link peer has {} VC{} receiver channels, this router {}",
            receivers.size(),
            vc,
            local_allocator.get_num_receiver_channels(vc));
        for (const auto& receiver : receivers) {
            ct_args.push_back(receiver.base_address);
            ct_args.push_back(receiver.num_slots);
        }
    }
    // Receiver channel-to-entry index (identity)
    for (size_t i = 0; i < num_receiver_channels; ++i) {
        ct_args.push_back(static_cast<uint32_t>(i));
    }
}

};  // namespace tt::tt_fabric
