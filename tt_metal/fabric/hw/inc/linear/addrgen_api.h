// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "internal/dataflow/dataflow_api_addrgen.h"
#include "api/tensor/tensor_accessor.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_utils.hpp"
#include "tt_metal/fabric/hw/inc/fabric_config.h"

// When NoC Address Translation Tables are enabled, address generation goes through the ATT rather than sharded
// page-to-address translation. ShardedAddrGen is both unused and causes a namespace collision with
// tt::tt_fabric::experimental in this compilation mode, so we disable it.
#ifndef NOC_ATT_ENABLED
#include "ttnn/cpp/ttnn/operations/ccl/kernel_common/sharding_addrgen.hpp"
// ShardedAddrGen is declared under a global experimental namespace. So when you try to use experimental::ShardedAddrGen
// within the tt::tt_fabric namespace it will end up clashing with tt::tt_fabric::experimental namespace
// (which gets brought in in a header somewhere). So my best solution (and AI's) so far is to bring it in at global
// scope with the using which I made really stupid and obvious as to not cause any new name collisions.
template <typename ShardingInfoType>
using _ttnn_operations_experimental_ShardedAddrGen = experimental::ShardedAddrGen<ShardingInfoType>;
#endif

namespace tt::tt_fabric {

// NOTE: These helper functions are located in linear/addrgen_api.h rather than a common location
// to avoid CI issues related to increased interleaved addr gen usage. Relocating these helper
// functions to a more common place is avoided for now.

namespace linear {

// Helper namespace with address generation utilities
namespace addrgen_detail {

template <bool DRAM>
uint32_t get_page_size(const InterleavedAddrGen<DRAM>& s) {
    return s.aligned_page_size;
}

template <bool DRAM>
uint32_t get_page_size(const InterleavedAddrGenFast<DRAM>& s) {
    return s.page_size;
}

#ifndef NOC_ATT_ENABLED
template <typename ShardingInfoType>
uint32_t get_page_size(const _ttnn_operations_experimental_ShardedAddrGen<ShardingInfoType>& d) {
    return d.CONSTANT_ARGS.page_size_jump;
}
#endif

template <typename DSpec>
uint32_t get_page_size(const TensorAccessor<DSpec>& d) {
    return d.page_size;
}

template <typename AddrGenType>
FORCE_INLINE uint64_t get_noc_address(const AddrGenType& d, const uint32_t id, uint32_t offset = 0) {
    uint64_t noc_address = d.get_noc_addr(id, offset, edm_to_local_chip_noc);
#if defined(ARCH_WORMHOLE)
    // We do this for 2 reasons:
    // 1. Wormhole doesn't support virtual coordinates for DRAM cores (and we could be writing to one)
    // 2. We want to write to the best bank for the fabric writer noc, so we'd prefer to get the noc
    // coordinate for that.
    // However, the fabric APIs canonically expect coordinates in "noc0" system, so we need to flip
    // them to noc0
    //
    // A little less efficient, but:
    // a) cleaner
    // b) less blast-radius (more incremental change)
    // c) compiler may see the redundant transformation after inlinine
    auto noc_address_components = get_noc_address_components(noc_address);
    auto noc_addr = safe_get_noc_addr(
        noc_address_components.first.x,
        noc_address_components.first.y,
        noc_address_components.second,
        edm_to_local_chip_noc);
    noc_address = noc_addr;
#endif
    return noc_address;
}

}  // namespace addrgen_detail

// Maximum fabric packet payload size (runtime configuration)
// Used for packetization logic in fabric write functions
// Note: This is now a function call that reads from L1 configuration
#define FABRIC_MAX_PACKET_SIZE (tt::tt_fabric::get_fabric_max_packet_size())

template <typename AddrGenType>
FORCE_INLINE void to_noc_unicast_write(
    uint32_t packet_payload_size,
    volatile PACKET_HEADER_TYPE* pkt_hdr,
    const uint32_t id,
    const AddrGenType& d,
    uint32_t offset = 0) {
    auto noc_address = addrgen_detail::get_noc_address(d, id, offset);
    pkt_hdr->to_noc_unicast_write(NocUnicastCommandHeader{noc_address}, packet_payload_size);
}

template <typename AddrGenType>
FORCE_INLINE void to_noc_unicast_write(
    volatile PACKET_HEADER_TYPE* pkt_hdr, const uint32_t id, const AddrGenType& d, uint32_t offset = 0) {
    auto page_size = addrgen_detail::get_page_size(d);
    to_noc_unicast_write(page_size, pkt_hdr, id, d, offset);
}

// Sparse multicast is a 1D LowLatency-header op. Saturn's PACKET_HEADER_TYPE (SaturnPacketHeader) has no routing
// fields and no sparse multicast, so the helper does not exist on Saturn builds.
#if !(defined(ARCH_QUASAR) && defined(IP_VARIANT_SATURN))
// Resolves num_dests page ids through the shared addrgen into a flat, hop-ordered address list; counts[]
// groups those pages per writing chip (num_chips chips, sum(counts) == num_dests). Valid because the
// destination tensor is replicated with identical layout on every chip, so page id -> noc address is the
// same function everywhere; only the page differs. Pages must be in hop order with each chip's pages
// contiguous (see the setter).
template <typename AddrGenType>
FORCE_INLINE void to_noc_sparse_mcast_write(
    uint32_t packet_payload_size,
    volatile PACKET_HEADER_TYPE* pkt_hdr,
    const uint32_t* ids,
    uint8_t num_dests,
    const uint8_t* counts,
    uint8_t num_chips,
    const AddrGenType& d,
    uint32_t offset = 0) {
    NocSparseMulticastWriteCommandHeader cmd;
    for (uint8_t i = 0; i < num_dests; i++) {
        cmd.noc_address[i] = addrgen_detail::get_noc_address(d, ids[i], offset);
    }
    for (uint8_t i = 0; i < num_chips; i++) {
        cmd.counts[i] = counts[i];
    }
    cmd.num_dests = num_dests;
    cmd.num_chips = num_chips;
    pkt_hdr->to_noc_sparse_mcast_write(cmd, packet_payload_size);
}
#endif  // !(ARCH_QUASAR && IP_VARIANT_SATURN)

template <typename AddrGenType>
FORCE_INLINE void to_noc_fused_unicast_write_atomic_inc(
    uint32_t page_size,
    volatile PACKET_HEADER_TYPE* pkt_hdr,
    const NocUnicastAtomicIncCommandHeader& atomic_inc_spec,
    const uint32_t id,
    const AddrGenType& d,
    uint32_t offset = 0) {
    auto noc_address = addrgen_detail::get_noc_address(d, id, offset);

    pkt_hdr->to_noc_fused_unicast_write_atomic_inc(
        NocUnicastAtomicIncFusedCommandHeader(
            noc_address, atomic_inc_spec.noc_address, atomic_inc_spec.val, atomic_inc_spec.flush),
        page_size);
}

template <typename AddrGenType>
FORCE_INLINE void to_noc_fused_unicast_write_atomic_inc(
    volatile PACKET_HEADER_TYPE* pkt_hdr,
    const NocUnicastAtomicIncCommandHeader& atomic_inc_spec,
    const uint32_t id,
    const AddrGenType& d,
    uint32_t offset = 0) {
    auto page_size = addrgen_detail::get_page_size(d);
    to_noc_fused_unicast_write_atomic_inc(page_size, pkt_hdr, atomic_inc_spec, id, d, offset);
}

template <typename AddrGenType>
FORCE_INLINE void to_noc_unicast_scatter_write(
    uint32_t page_size,
    volatile PACKET_HEADER_TYPE* pkt_hdr,
    const uint32_t id0,
    const uint32_t id1,
    const AddrGenType& d,
    uint32_t offset0 = 0,
    uint32_t offset1 = 0) {
    auto payload_size = page_size * 2;

    auto noc_address0 = addrgen_detail::get_noc_address(d, id0, offset0);
    auto noc_address1 = addrgen_detail::get_noc_address(d, id1, offset1);

    pkt_hdr->to_noc_unicast_scatter_write(
        NocUnicastScatterCommandHeader({noc_address0, noc_address1}, {static_cast<uint16_t>(page_size)}), payload_size);
}

template <typename AddrGenType>
FORCE_INLINE void to_noc_unicast_scatter_write(
    volatile PACKET_HEADER_TYPE* pkt_hdr,
    const uint32_t id0,
    const uint32_t id1,
    const AddrGenType& d,
    uint32_t offset0 = 0,
    uint32_t offset1 = 0) {
    auto page_size = addrgen_detail::get_page_size(d);
    to_noc_unicast_scatter_write(page_size, pkt_hdr, id0, id1, d, offset0, offset1);
}

}  // namespace linear

// Alias to allow mesh code to access addrgen_detail at tt::tt_fabric level
namespace addrgen_detail = linear::addrgen_detail;

}  // namespace tt::tt_fabric
