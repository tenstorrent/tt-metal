// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <internal/fabric/inter_domain.hpp>
#include <array>
#include <vector>

#include <tt-metalium/experimental/fabric/mesh_graph.hpp>
#include "tt_fabric_test_common_types.hpp"  // For SenderCreditInfo

namespace tt::tt_fabric::fabric_tests {

using FlowUid = uint32_t;

struct FlowDescriptor {
    FabricNodeId src_node_id;
    tt::tt_metal::CoreCoord src_logical_core;

    std::vector<FabricNodeId> dst_node_ids;
    tt::tt_metal::CoreCoord dst_logical_core;

    uint32_t link_id = 0;
    uint8_t vc_id = 0;

    ChipSendType chip_send_type;
    NocSendType noc_send_type;
    uint32_t num_packets = 0;
    uint32_t payload_size_bytes = 0;
};

struct SenderMetadataFields {
    SenderMetadataFields(uint32_t num_packets, uint32_t seed, uint32_t payload_buffer_size, bool sfpu_payload) :
        num_packets(num_packets), seed(seed), payload_buffer_size(payload_buffer_size), sfpu_payload(sfpu_payload) {}

    std::vector<uint32_t> get_args() const {
        std::vector<uint32_t> args = {num_packets, seed, payload_buffer_size, sfpu_payload ? 1u : 0u};
        return args;
    }

    uint32_t num_packets;
    uint32_t seed;
    uint32_t payload_buffer_size;
    bool sfpu_payload;  // payloads come from the core's compute engine (tt_fabric_test_payload_gen.cpp)
};

struct ReceiverMetadataFields {
    // TODO: add sender id to these fields
    ReceiverMetadataFields(uint32_t num_packets, uint32_t seed, uint32_t payload_buffer_size, bool sfpu_verify) :
        num_packets(num_packets), seed(seed), payload_buffer_size(payload_buffer_size), sfpu_verify(sfpu_verify) {}

    std::vector<uint32_t> get_args() const {
        std::vector<uint32_t> args = {num_packets, seed, payload_buffer_size, sfpu_verify ? 1u : 0u};
        return args;
    }

    uint32_t num_packets;
    uint32_t seed;
    uint32_t payload_buffer_size;
    bool sfpu_verify;  // payloads are checked on the core's compute engine (tt_fabric_test_payload_verify.cpp)
};

struct ChipUnicastFields1D {
    ChipUnicastFields1D(uint32_t num_hops) : num_hops(num_hops) {}

    std::vector<uint32_t> get_args() const {
        std::vector<uint32_t> args = {num_hops};
        return args;
    }

    uint32_t num_hops;
};

struct ChipUnicastFields2D {
    ChipUnicastFields2D(uint16_t dst_device_id, uint16_t dst_mesh_id) :
        dst_device_id(dst_device_id), dst_mesh_id(dst_mesh_id) {}

    std::vector<uint32_t> get_args() const { return {dst_device_id, dst_mesh_id}; }

    uint16_t dst_device_id;
    uint16_t dst_mesh_id;
};

struct ChipMulticastFields1D {
    static constexpr uint32_t default_mcast_start_hops = 1;

    ChipMulticastFields1D(uint32_t num_hops) : num_hops(num_hops) {}

    void set_mcast_start_hops(uint32_t value) { this->mcast_start_hops = value; }

    std::vector<uint32_t> get_args() const {
        std::vector<uint32_t> args = {mcast_start_hops.value_or(default_mcast_start_hops), num_hops};
        return args;
    }

    std::optional<uint32_t> mcast_start_hops;
    uint32_t num_hops;
};

struct ChipMulticastFields2D {
    ChipMulticastFields2D(
        uint16_t dst_device_id, uint16_t dst_mesh_id, std::unordered_map<RoutingDirection, uint32_t> hops) :
        dst_device_id(dst_device_id), dst_mesh_id(dst_mesh_id) {
        this->num_hops_n = hops[RoutingDirection::N];
        this->num_hops_s = hops[RoutingDirection::S];
        this->num_hops_e = hops[RoutingDirection::E];
        this->num_hops_w = hops[RoutingDirection::W];
    }

    std::vector<uint32_t> get_args() const {
        std::vector<uint32_t> args = {dst_device_id, dst_mesh_id, num_hops_n, num_hops_s, num_hops_e, num_hops_w};
        return args;
    }

    uint16_t dst_device_id;
    uint16_t dst_mesh_id;
    uint16_t num_hops_n;
    uint16_t num_hops_s;
    uint16_t num_hops_e;
    uint16_t num_hops_w;
};

struct NocUnicastWriteFields {
    NocUnicastWriteFields(
        uint32_t payload_size_bytes, uint32_t dst_address, std::optional<uint32_t> dst_noc_encoding = std::nullopt) :
        payload_size_bytes(payload_size_bytes), dst_address(dst_address), dst_noc_encoding(dst_noc_encoding) {}

    template <bool IS_SOURCE>
    std::vector<uint32_t> get_args() const {
        if constexpr (IS_SOURCE) {
            if (!this->dst_noc_encoding.has_value()) {
                log_fatal(tt::LogTest, "dst_noc_encoding must be set for source");
                throw std::runtime_error("Unexpected NocUnicastWriteFields");
            }
        }
        std::vector<uint32_t> args = {payload_size_bytes, dst_address};
        if (dst_noc_encoding.has_value()) {
            args.push_back(dst_noc_encoding.value());
        }
        return args;
    }

    uint32_t payload_size_bytes;
    uint32_t dst_address;
    std::optional<uint32_t> dst_noc_encoding;
};

struct NocUnicastAtomicIncFields {
    static constexpr uint32_t default_atomic_inc_val = 1;

    NocUnicastAtomicIncFields(uint32_t dst_address, std::optional<uint32_t> dst_noc_encoding = std::nullopt) :
        dst_address(dst_address), dst_noc_encoding(dst_noc_encoding) {}

    void set_atomic_inc_val(uint32_t value) { this->atomic_inc_val = value; }
    void set_flush(bool value) { this->flush = value; }

    // The increment's argument word also carries the optional flush override in its top two bits
    // (kFlushSetBit: an override is present, kFlushValueBit: its value); the kernel decodes and masks them.
    static constexpr uint32_t kFlushSetBit = 1u << 31;
    static constexpr uint32_t kFlushValueBit = 1u << 30;

    template <bool IS_SOURCE>
    std::vector<uint32_t> get_args() const {
        if constexpr (IS_SOURCE) {
            if (!this->dst_noc_encoding.has_value()) {
                log_fatal(tt::LogTest, "dst_noc_encoding must be set for source");
                throw std::runtime_error("Unexpected NocUnicastAtomicIncFields");
            }
        }
        uint32_t inc_word = atomic_inc_val.value_or(default_atomic_inc_val);
        if (inc_word & (kFlushSetBit | kFlushValueBit)) {
            log_fatal(tt::LogTest, "atomic_inc_val {} does not fit in 30 bits", inc_word);
            throw std::runtime_error("Unexpected NocUnicastAtomicIncFields");
        }
        if (flush.has_value()) {
            inc_word |= kFlushSetBit | (flush.value() ? kFlushValueBit : 0u);
        }
        std::vector<uint32_t> args = {inc_word, dst_address};
        if (dst_noc_encoding.has_value()) {
            args.push_back(dst_noc_encoding.value());
        }
        return args;
    }

    std::optional<uint32_t> atomic_inc_val;
    std::optional<bool> flush;
    uint32_t dst_address;
    std::optional<uint32_t> dst_noc_encoding;
};

struct NocUnicastWriteAtomicIncFields {
    NocUnicastWriteAtomicIncFields(NocUnicastWriteFields write_fields, NocUnicastAtomicIncFields atomic_inc_fields) :
        write_fields(write_fields), atomic_inc_fields(atomic_inc_fields) {}

    template <bool IS_SOURCE>
    std::vector<uint32_t> get_args() const {
        std::vector<uint32_t> args;
        const auto write_args = write_fields.get_args<IS_SOURCE>();
        const auto atomic_inc_args = atomic_inc_fields.get_args<IS_SOURCE>();
        args.insert(args.end(), write_args.begin(), write_args.end());
        args.insert(args.end(), atomic_inc_args.begin(), atomic_inc_args.end());
        if constexpr (IS_SOURCE) {
            args.push_back(flush ? 1u : 0u);
        }
        return args;
    }

    NocUnicastWriteFields write_fields;
    NocUnicastAtomicIncFields atomic_inc_fields;
    bool flush = false;  // Flush the write before the increment (sender only)
};

struct NocUnicastScatterWriteFields {
    // `chunk_sizes` are in payload order. The chunks are placed in the slot at `target_address` in reverse order
    // (chunk 0 last), so a chunk written to another chunk's address, or the whole payload written to the first
    // address, fails validation.
    NocUnicastScatterWriteFields(
        uint32_t payload_size_bytes,
        uint32_t target_address,
        const std::vector<uint32_t>& chunk_sizes,
        std::optional<uint32_t> dst_noc_encoding = std::nullopt) :
        payload_size_bytes(payload_size_bytes), chunk_sizes(chunk_sizes), dst_noc_encoding(dst_noc_encoding) {
        TT_FATAL(
            chunk_sizes.size() >= NOC_SCATTER_WRITE_MIN_CHUNKS && chunk_sizes.size() <= NOC_SCATTER_WRITE_MAX_CHUNKS,
            "Unsupported scatter write chunk count {}",
            chunk_sizes.size());
        uint32_t chunk_address = target_address + payload_size_bytes;
        for (const uint32_t chunk_size : chunk_sizes) {
            chunk_address -= chunk_size;
            dst_addresses.push_back(chunk_address);
        }
        TT_FATAL(chunk_address == target_address, "Scatter chunk sizes must add up to the payload size");
    }

    template <bool IS_SOURCE>
    std::vector<uint32_t> get_args() const {
        if constexpr (IS_SOURCE) {
            if (!this->dst_noc_encoding.has_value()) {
                log_fatal(tt::LogTest, "dst_noc_encoding must be set for source");
                TT_THROW("dst_noc_encoding must be set for source in NocUnicastScatterWriteFields");
            }
        }

        const auto chunk_count = static_cast<uint32_t>(chunk_sizes.size());
        std::vector<uint32_t> args;
        args.push_back(payload_size_bytes);
        args.push_back(chunk_count);
        for (uint32_t i = 0; i < chunk_count; i++) {
            args.push_back(dst_addresses[i]);
        }
        if (dst_noc_encoding.has_value()) {
            args.push_back(dst_noc_encoding.value());
        }
        // Chunk sizes (all but the last, which is implicit)
        for (uint32_t i = 0; i < (chunk_count - 1); i++) {
            args.push_back(chunk_sizes[i]);
        }

        // Optional trailing semaphore increment (ntype option atomic_inc)
        args.push_back(atomic_inc_fields.has_value() ? 1u : 0u);
        if (atomic_inc_fields.has_value()) {
            const auto atomic_inc_args = atomic_inc_fields->get_args<IS_SOURCE>();
            args.insert(args.end(), atomic_inc_args.begin(), atomic_inc_args.end());
            if constexpr (IS_SOURCE) {
                args.push_back(atomic_inc_flush ? 1u : 0u);
            }
        }

        return args;
    }

    uint32_t payload_size_bytes;
    std::vector<uint32_t> chunk_sizes;
    std::vector<uint32_t> dst_addresses;
    std::optional<uint32_t> dst_noc_encoding;
    std::optional<NocUnicastAtomicIncFields> atomic_inc_fields;
    bool atomic_inc_flush = false;  // Flush the scatter writes before the increment (sender only)
};

// create memory maps

// this also has to consider the memory map which has addresses for synchronization etc

struct TrafficParameters {
    // from TrafficPatternConfig
    ChipSendType chip_send_type;
    NocSendTypeSpec noc_send_type;
    size_t payload_size_bytes;
    size_t num_packets;
    std::optional<uint32_t> atomic_inc_val;
    std::optional<bool> flush;
    std::optional<uint32_t> mcast_start_hops;
    bool enable_flow_control = false;
    std::vector<uint32_t> scatter_chunk_sizes;  // NOC_UNICAST_SCATTER_WRITE: size of each write chunk

    // Global context
    uint32_t seed;
    bool is_2D_routing_enabled;
    tt::tt_metal::distributed::MeshShape mesh_shape;
    tt::tt_fabric::Topology topology;
};

// Delivery metric (D1, experiment 07): a monitored stream segment's receivers stamp each lap's last arrival.
struct DeliveryMonitor {
    uint32_t laps = 0;
    uint32_t inject_cycles = 0;  // calibration only: hold the stamp this long in laps where (lap / inject_block) is odd
    uint32_t inject_block = 1;
};

struct TestTrafficConfig {
    TrafficParameters parameters;
    FabricNodeId src_node_id;
    std::optional<std::vector<FabricNodeId>> dst_node_ids;
    std::optional<std::unordered_map<RoutingDirection, uint32_t>> hops;
    std::optional<tt::tt_metal::CoreCoord> src_logical_core;
    std::optional<tt::tt_metal::CoreCoord> dst_logical_core;
    std::optional<uint32_t> target_address;
    std::optional<uint32_t> atomic_inc_address;
    uint32_t link_id = 0;  // Link ID for multi-link tests
    std::optional<tt::tt_metal::NOC> noc_id;
    uint8_t vc_id = 0;  // VC selection: 0=VC0 (default), 2=VC2
    bool use_vc2() const { return vc_id == 2; }
    bool host_rdma = false;  // The host issues this traffic through the host_rdma service (source: host_rdma)
    std::optional<HostRdmaSchedule> rdma_schedule;  // exp 09: posted on a schedule, by the host or a Tensix core

    // Credit info (copied from pattern if populated by allocator)
    std::optional<SenderCreditInfo> sender_credit_info;
    std::optional<uint32_t> credit_return_batch_size;

    std::optional<DeliveryMonitor> monitor;  // D1: set on a stream's monitored segment

    // exp 14 (two domains, measurement only): Out = a host_rdma flow from this domain into the peer's (stimulus and
    // service here, the receiver there); In = the peer's flow into this domain (only the receiver here).
    XdRole xd_role = XdRole::Local;
    struct PeerReceiver {
        FabricNodeId node{MeshId{0}, 0};  // numbered as the peer domain numbers it
        tt::tt_metal::CoreCoord virtual_core;
        uint32_t target_address = 0;
        uint32_t atomic_inc_address = 0;
        uint32_t ring_bytes = 0;
    };
    std::optional<PeerReceiver> xd_peer_rx;                           // Out
    std::optional<tt::tt_fabric::internal::InterDomainPort> xd_exit;  // Out: the cable it leaves by

    // TODO: add later
    // mode - BW, latency etc
};

// One host RDMA flow as its stimulus core runs it: `num_requests` payloads of `request_bytes`, the first seeded with
// `seed`.
struct TestStimulusFlowConfig {
    uint32_t num_requests = 0;
    uint32_t seed = 0;
    uint32_t request_bytes = 0;
    // exp 09: a scheduled flow; with a Tensix poster the core runs the poster kernel instead of the stimulus kernel.
    std::optional<HostRdmaSchedule> schedule;
    uint32_t flow_uid = 0;  // host-only, for the poster's PLOGT line
};

// Where a stimulus flow lives in its core's L1: the ring its payloads are generated in, and the two pointer words
// (see STIMULUS_FLOW_ARG_WORDS in kernels/tt_fabric_test_pattern.hpp).
struct StimulusFlowLayout {
    uint32_t ring_base = 0;
    uint32_t ring_bytes = 0;
    uint32_t wrptr_addr = 0;
    uint32_t rdptr_addr = 0;
};

struct ReceiverCreditInfo {
    FabricNodeId receiver_node_id;
    FabricNodeId sender_node_id;
    tt::tt_metal::CoreCoord sender_logical_core;
    uint32_t sender_noc_encoding;
    uint32_t credit_return_address;

    // Credit return batching configuration (similar to initial credit capacity)
    // Instead of returning 1 credit per packet, batch them for efficiency
    uint32_t credit_return_batch_size;
    std::optional<std::unordered_map<RoutingDirection, uint32_t>> hops;
};

struct TestTrafficSenderConfig {
    TrafficParameters parameters;
    FabricNodeId src_node_id;
    std::vector<FabricNodeId> dst_node_ids;
    std::optional<std::unordered_map<RoutingDirection, uint32_t>> hops;
    std::optional<FabricNodeId> mcast_start_node_id;
    tt::tt_metal::CoreCoord dst_logical_core;
    size_t target_address;
    std::optional<size_t> atomic_inc_address;
    uint32_t dst_noc_encoding;     // TODO: decide if we should keep it here or not
    uint32_t payload_buffer_size;  // Add payload buffer size field
    uint32_t link_id = 0;          // Link ID for multi-link tests
    std::optional<tt::tt_metal::NOC> noc_id;
    uint8_t vc_id = 0;  // VC selection: 0=VC0 (default), 2=VC2
    bool use_vc2() const { return vc_id == 2; }

    // Credit flow info (when enable_flow_control is true)
    std::optional<SenderCreditInfo> sender_credit_info;

    FlowUid flow_uid = 0;  // Host-only: index into TestContext::flow_descriptors_

    // sfpu_payload: this config's payloads come from the core's compute engine.
    std::vector<uint32_t> get_args(bool is_sync_config = false, bool sfpu_payload = false) const;
};

struct TestTrafficSyncConfig {
    uint32_t sync_val;
    TestTrafficSenderConfig sender_config;
};

struct TestTrafficReceiverConfig {
    TrafficParameters parameters;
    uint32_t sender_id;
    size_t target_address;
    std::optional<size_t> atomic_inc_address;
    uint32_t payload_buffer_size;  // Add payload buffer size field
    uint32_t link_id = 0;          // Link ID derived from corresponding sender

    // Credit flow info (when enable_flow_control is true)
    std::optional<ReceiverCreditInfo> receiver_credit_info;

    FlowUid flow_uid = 0;  // Host-only: index into TestContext::flow_descriptors_

    // Host-only: the packets come from the host_rdma service, and the host paces them on this config's count of
    // checked packets.
    bool host_rdma = false;
    std::optional<DeliveryMonitor> monitor;  // D1: this receiver stamps the flow's lap arrivals

    // sfpu_verify: this config's payloads are checked on the core's compute engine.
    std::vector<uint32_t> get_args(bool sfpu_verify = false) const;
};

inline std::vector<uint32_t> TestTrafficSenderConfig::get_args(bool is_sync_config, bool sfpu_payload) const {
    std::vector<uint32_t> args;
    args.reserve(20);  // Reserve a reasonable upper bound to avoid reallocations

    if (!is_sync_config) {
        const auto metadata = SenderMetadataFields(
            this->parameters.num_packets, this->parameters.seed, this->payload_buffer_size, sfpu_payload);
        const auto metadata_args = metadata.get_args();
        args.insert(args.end(), metadata_args.begin(), metadata_args.end());
    }

    // push chip send type
    if (!is_sync_config) {
        args.push_back(this->parameters.chip_send_type);
    }

    if (this->parameters.is_2D_routing_enabled) {
        if (this->parameters.chip_send_type == ChipSendType::CHIP_UNICAST) {
            TT_FATAL(this->dst_node_ids.size() == 1, "2D unicast should have exactly one destination node.");
            const auto& dst_node_id = this->dst_node_ids[0];
            const auto unicast_fields = ChipUnicastFields2D(dst_node_id.chip_id, *dst_node_id.mesh_id);
            const auto unicast_args = unicast_fields.get_args();
            args.insert(args.end(), unicast_args.begin(), unicast_args.end());
        } else if (this->parameters.chip_send_type == ChipSendType::CHIP_MULTICAST) {
            TT_FATAL(!this->dst_node_ids.empty(), "2D multicast should have at least one destination node.");

            const auto& dst_node_id =
                this->mcast_start_node_id.value_or(this->dst_node_ids[0]);  // Representative destination
            auto adjusted_hops = *(this->hops);

            // chip_id and mesh_id is unused for low latency 2d mesh mcast
            const auto mcast_fields = ChipMulticastFields2D(dst_node_id.chip_id, *dst_node_id.mesh_id, adjusted_hops);
            const auto mcast_args = mcast_fields.get_args();
            args.insert(args.end(), mcast_args.begin(), mcast_args.end());
        } else {
            TT_FATAL(false, "Unsupported chip send type for 2D fabric");
        }
    } else {  // 1D logic
        uint32_t num_hops_1d = 0;
        for (const auto& [_, hops_in_dir] : *(this->hops)) {
            if (hops_in_dir > 0) {
                num_hops_1d = hops_in_dir;
                break;
            }
        }

        if (this->parameters.chip_send_type == ChipSendType::CHIP_UNICAST) {
            const auto chip_unicast_fields = ChipUnicastFields1D(num_hops_1d);
            const auto chip_unicast_args = chip_unicast_fields.get_args();
            args.insert(args.end(), chip_unicast_args.begin(), chip_unicast_args.end());
        } else if (this->parameters.chip_send_type == ChipSendType::CHIP_MULTICAST) {
            auto mcast_fields = ChipMulticastFields1D(num_hops_1d);
            if (this->parameters.mcast_start_hops.has_value()) {
                mcast_fields.set_mcast_start_hops(this->parameters.mcast_start_hops.value());
            }
            const auto mcast_args = mcast_fields.get_args();
            args.insert(args.end(), mcast_args.begin(), mcast_args.end());
        } else {
            TT_FATAL(false, "Unsupported chip send type for 1D fabric");
        }
    }

    // push noc send type
    if (!is_sync_config) {
        args.push_back(this->parameters.noc_send_type.type);
    }

    switch (this->parameters.noc_send_type.type) {
        case NocSendType::NOC_UNICAST_WRITE: {
            const auto unicast_write_fields = NocUnicastWriteFields(
                this->parameters.payload_size_bytes, this->target_address, this->dst_noc_encoding);
            const auto unicast_write_args = unicast_write_fields.get_args<true>();
            args.insert(args.end(), unicast_write_args.begin(), unicast_write_args.end());
        } break;
        case NocSendType::NOC_UNICAST_ATOMIC_INC: {
            auto atomic_inc_fields =
                NocUnicastAtomicIncFields(this->atomic_inc_address.value(), this->dst_noc_encoding);
            if (this->parameters.atomic_inc_val.has_value()) {
                atomic_inc_fields.set_atomic_inc_val(this->parameters.atomic_inc_val.value());
            }
            if (this->parameters.flush.has_value()) {
                atomic_inc_fields.set_flush(this->parameters.flush.value());
            }
            const auto atomic_inc_args = atomic_inc_fields.get_args<true>();
            args.insert(args.end(), atomic_inc_args.begin(), atomic_inc_args.end());
        } break;
        case NocSendType::NOC_FUSED_UNICAST_ATOMIC_INC: {
            const auto write_fields = NocUnicastWriteFields(
                this->parameters.payload_size_bytes, this->target_address, this->dst_noc_encoding);
            auto atomic_inc_fields =
                NocUnicastAtomicIncFields(this->atomic_inc_address.value(), this->dst_noc_encoding);
            if (this->parameters.atomic_inc_val.has_value()) {
                atomic_inc_fields.set_atomic_inc_val(this->parameters.atomic_inc_val.value());
            }
            // The ntype option `flush` is the default; a pattern or stream segment's `flush` overrides it.
            if (this->parameters.flush.has_value()) {
                atomic_inc_fields.set_flush(this->parameters.flush.value());
            }
            auto fused_fields = NocUnicastWriteAtomicIncFields(write_fields, atomic_inc_fields);
            fused_fields.flush = this->parameters.noc_send_type.options_or_default<FusedAtomicIncOptions>().flush;
            const auto fused_args = fused_fields.get_args<true>();
            args.insert(args.end(), fused_args.begin(), fused_args.end());
        } break;
        case NocSendType::NOC_UNICAST_SCATTER_WRITE: {
            const auto options = this->parameters.noc_send_type.options_or_default<ScatterWriteOptions>();
            auto scatter_write_fields = NocUnicastScatterWriteFields(
                this->parameters.payload_size_bytes,
                this->target_address,
                this->parameters.scatter_chunk_sizes,
                this->dst_noc_encoding);
            if (options.atomic_inc) {
                scatter_write_fields.atomic_inc_flush = options.flush;
                scatter_write_fields.atomic_inc_fields =
                    NocUnicastAtomicIncFields(this->atomic_inc_address.value(), this->dst_noc_encoding);
                if (this->parameters.atomic_inc_val.has_value()) {
                    scatter_write_fields.atomic_inc_fields->set_atomic_inc_val(this->parameters.atomic_inc_val.value());
                }
            }
            const auto scatter_write_args = scatter_write_fields.get_args<true>();
            args.insert(args.end(), scatter_write_args.begin(), scatter_write_args.end());
        } break;
        default: TT_FATAL(false, "Unsupported noc send type");
    }

    if (!is_sync_config) {
        bool credit_management_enabled = this->parameters.enable_flow_control;
        args.push_back(credit_management_enabled ? 1u : 0u);  // credit_management_enabled

        // Send sender credit info only if enabled (kernel exits early if disabled)
        if (credit_management_enabled) {
            TT_FATAL(
                sender_credit_info.has_value(), "Sender credit info must be provided when flow control is enabled");
            args.push_back(sender_credit_info->expected_receiver_count);
            args.push_back(sender_credit_info->credit_reception_address_base);
            args.push_back(sender_credit_info->initial_credits);
        }
    }

    return args;
}

inline std::vector<uint32_t> TestTrafficReceiverConfig::get_args(bool sfpu_verify) const {
    std::vector<uint32_t> args;
    args.reserve(10);  // Reserve a reasonable upper bound to avoid reallocations

    const auto metadata = ReceiverMetadataFields(
        this->parameters.num_packets, this->parameters.seed, this->payload_buffer_size, sfpu_verify);
    const auto metadata_args = metadata.get_args();
    args.insert(args.end(), metadata_args.begin(), metadata_args.end());

    // push noc send type
    args.push_back(this->parameters.noc_send_type.type);

    switch (this->parameters.noc_send_type.type) {
        case NocSendType::NOC_UNICAST_WRITE: {
            const auto unicast_write_fields =
                NocUnicastWriteFields(this->parameters.payload_size_bytes, this->target_address);
            const auto unicast_write_args = unicast_write_fields.get_args<false>();
            args.insert(args.end(), unicast_write_args.begin(), unicast_write_args.end());
            break;
        }
        case NocSendType::NOC_UNICAST_ATOMIC_INC: {
            auto atomic_inc_fields = NocUnicastAtomicIncFields(this->atomic_inc_address.value());
            if (this->parameters.atomic_inc_val.has_value()) {
                atomic_inc_fields.set_atomic_inc_val(this->parameters.atomic_inc_val.value());
            }
            if (this->parameters.flush.has_value()) {
                atomic_inc_fields.set_flush(this->parameters.flush.value());
            }
            const auto atomic_inc_args = atomic_inc_fields.get_args<false>();
            args.insert(args.end(), atomic_inc_args.begin(), atomic_inc_args.end());
            break;
        }
        case NocSendType::NOC_FUSED_UNICAST_ATOMIC_INC: {
            const auto write_fields = NocUnicastWriteFields(this->parameters.payload_size_bytes, this->target_address);
            auto atomic_inc_fields = NocUnicastAtomicIncFields(this->atomic_inc_address.value());
            if (this->parameters.atomic_inc_val.has_value()) {
                atomic_inc_fields.set_atomic_inc_val(this->parameters.atomic_inc_val.value());
            }
            if (this->parameters.flush.has_value()) {
                atomic_inc_fields.set_flush(this->parameters.flush.value());
            }
            const auto fused_fields = NocUnicastWriteAtomicIncFields(write_fields, atomic_inc_fields);
            const auto fused_args = fused_fields.get_args<false>();
            args.insert(args.end(), fused_args.begin(), fused_args.end());
            break;
        }
        case NocSendType::NOC_UNICAST_SCATTER_WRITE: {
            auto scatter_write_fields = NocUnicastScatterWriteFields(
                this->parameters.payload_size_bytes, this->target_address, this->parameters.scatter_chunk_sizes);
            if (this->parameters.noc_send_type.options_or_default<ScatterWriteOptions>().atomic_inc) {
                scatter_write_fields.atomic_inc_fields = NocUnicastAtomicIncFields(this->atomic_inc_address.value());
                if (this->parameters.atomic_inc_val.has_value()) {
                    scatter_write_fields.atomic_inc_fields->set_atomic_inc_val(this->parameters.atomic_inc_val.value());
                }
            }
            const auto scatter_write_args = scatter_write_fields.get_args<false>();
            args.insert(args.end(), scatter_write_args.begin(), scatter_write_args.end());
            break;
        }
        default: TT_FATAL(false, "Unsupported noc send type");
    }

    bool has_credit_info = parameters.enable_flow_control;
    args.push_back(has_credit_info ? 1u : 0u);  // credit_info_present flag

    if (has_credit_info) {
        TT_FATAL(
            receiver_credit_info.has_value(), "Receiver credit info must be provided when flow control is enabled");
        // Add chip-level unicast routing info based on fabric type
        if (parameters.is_2D_routing_enabled) {
            const auto& sender_node = receiver_credit_info->sender_node_id;
            const auto unicast_fields =
                ChipUnicastFields2D(sender_node.chip_id, *sender_node.mesh_id);  // Credit destination is the sender.
            const auto unicast_args = unicast_fields.get_args();
            args.insert(args.end(), unicast_args.begin(), unicast_args.end());
        } else {
            TT_FATAL(receiver_credit_info->hops.has_value(), "1D credit return hops must be provided");

            uint32_t num_hops_1d = 0;
            for (const auto& [_, hops_in_dir] : receiver_credit_info->hops.value()) {
                if (hops_in_dir > 0) {
                    num_hops_1d = hops_in_dir;
                    break;
                }
            }
            TT_FATAL(num_hops_1d > 0, "num_hops_1d must be > 0 for credit return");

            const auto unicast_fields = ChipUnicastFields1D(num_hops_1d);
            const auto unicast_args = unicast_fields.get_args();
            args.insert(args.end(), unicast_args.begin(), unicast_args.end());
        }

        // Add NOC-level atomic_inc fields for credit return (always NOC_UNICAST_ATOMIC_INC)
        // Receiver batches credits before returning (configurable batch size)
        auto atomic_inc_fields = NocUnicastAtomicIncFields(
            receiver_credit_info->credit_return_address, receiver_credit_info->sender_noc_encoding);
        atomic_inc_fields.set_atomic_inc_val(receiver_credit_info->credit_return_batch_size);  // Batch credits
        const auto atomic_inc_args = atomic_inc_fields.get_args<true>();  // true = include noc encoding
        args.insert(args.end(), atomic_inc_args.begin(), atomic_inc_args.end());
    }

    return args;
}

}  // namespace tt::tt_fabric::fabric_tests
