// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-umd/types/core_coordinates.hpp>
#include <tt-umd/soc_descriptor.hpp>
#include <tt-umd/types/cluster_descriptor_types.hpp>

#include "llrt/tt_target_device.hpp"

namespace tt::umd {
class TTDevice;
}

namespace tt::llrt {
class RunTimeOptions;
}

// The SoC descriptor YAML for `arch`: the simulator's own when it ships one, else the one under the runtime root.
std::string get_soc_description_file(
    const tt::ARCH& arch, tt::TargetDevice target_device, const tt::llrt::RunTimeOptions& rtoptions);

namespace YAML {
class Node;
}

// CMFW's GDDR_MRISC_NOC2AXI_PORT telemetry word for `tt_device`, or nullopt when the entry is absent
// (CMFW older than 19.12) or there is no device to ask.
std::optional<uint32_t> read_mrisc_noc2axi_ports(tt::umd::TTDevice* tt_device);

// The noc2axi port MRISC runs on for GDDR `channel`, decoded from a GDDR_MRISC_NOC2AXI_PORT word.
uint32_t mrisc_port_for_channel(uint32_t mrisc_noc2axi_ports, size_t channel);

// The GDDR controller MPFE port (1..3, for the P1..P3 registers) that Blackhole DRAM subchannel `subchannel` of
// `physical_channel` (device-descriptor numbering, as in dram_view_channels) enters through.
uint32_t blackhole_gddr_mpfe_port(size_t physical_channel, size_t subchannel);

//! SocDescriptor contains information regarding the SOC configuration targeted.
/*!
    Should only contain relevant configuration for SOC
*/
struct metal_SocDescriptor : public tt::umd::SocDescriptor {
public:
    std::vector<size_t> dram_view_channels;
    std::vector<std::vector<tt::tt_metal::CoreCoord>>
        dram_view_worker_cores;                               // per dram view preferred worker endpoints for each noc
    std::vector<std::vector<tt::tt_metal::CoreCoord>> dram_view_eth_cores;  // per dram view preferred eth endpoints for each noc
    std::vector<size_t> dram_view_address_offsets;            // starting address offset
    // Per dram view: whether that GDDR channel has a programmable CCE (Metal DRAM core).
    // Omitted in YAML means false, because existing descriptors predate the key.
    std::vector<bool> dram_view_programmable;

    // Per bank, ordered endpoint translated coordinates. The index is the y of a logical DRAM
    // CoreCoord, and the order is by role so that y means the same thing on every device regardless
    // of DRAM harvesting: index 0 = worker endpoint for NOC 0, index 1 = worker endpoint for NOC 1
    // (when it is a different subchannel), then the bank's remaining subchannels ascending.
    std::vector<std::vector<tt::tt_metal::CoreCoord>> dram_bank_endpoint_coords;

    uint64_t dram_core_size{};
    uint64_t dram_view_size{};

    std::map<tt::tt_metal::CoreCoord, int> logical_eth_core_to_chan_map;

    // On Blackhole, `mrisc_noc2axi_ports` selects the DRAM endpoint table whose NOC0 endpoints sit on
    // the ports MRISC runs on (see blackhole_140_arch.yaml); nullopt keeps the pre-relocation one. On a
    // DRAM-harvested chip whose firmware places MRISC by translated position, views are numbered by
    // translated position, so view k has the same endpoints whichever channel is harvested.
    // `dram_metadata_yaml_path` is the device descriptor YAML the DRAM views are read from; nullopt uses the one
    // `other` was built from.
    metal_SocDescriptor(
        const SocDescriptor& other,
        const tt::BoardType& board_type,
        std::optional<uint32_t> mrisc_noc2axi_ports,
        std::optional<std::string> dram_metadata_yaml_path = std::nullopt,
        std::optional<uint64_t> dram_view_size_limit = std::nullopt);

    const std::string& get_dram_metadata_yaml_path() const { return dram_metadata_yaml_path_; }

    tt::tt_metal::CoreCoord get_preferred_worker_core_for_dram_view(int dram_view, uint8_t noc) const;
    tt::tt_metal::CoreCoord get_preferred_eth_core_for_dram_view(int dram_view, uint8_t noc) const;

    // Bitmask of NOC indices for which `translated_coord` is a DRAM view's preferred endpoint (worker
    // or eth): the NIUs on that core that forward DRAM accesses over AXI, so they must stay in NOC2AXI
    // mode. Bit N is NOC N. DRISC firmware puts every NIU outside this mask into stream mode, where the
    // DRISC can initiate NOC transactions. Argument must be a TRANSLATED (UMD) coord; returns 0 for a
    // core that is no view's endpoint.
    uint8_t get_dram_endpoint_noc_mask(const tt::tt_metal::CoreCoord& translated_coord) const;

    // The DRAM cores Metal may place kernels/firmware on, in the requested coordinate system. This is
    // the single source of truth for "usable DRAM cores": every DRAM loop in Metal (firmware init,
    // launch-message reset, watcher, inspector) should iterate this rather than get_cores(DRAM) so the
    // usable set is defined in one place. On Blackhole it excludes each DRAM view's NOC0 worker
    // endpoint, which is owned by the syseng firmware (CMFW DRAM telemetry, SYS-1419) and runs no
    // DRISC firmware. Hardware without that restriction returns all DRAM cores -- callers never need
    // to special-case it.
    // A LOGICAL request returns Metal logical DRAM coords ({dram_view, dram_bank_endpoint_coords
    // index}, the space get_physical_dram_core_from_logical and CreateKernel(DramConfig) use), not
    // UMD's {channel, raw subchannel}.
    std::vector<tt::tt_metal::CoreCoord> get_metal_dram_cores(tt::CoordSystem coord_system) const;
    // Narrows get_metal_dram_cores to `translated_cores` (TRANSLATED coords): the DRAM cores Metal reserved, where
    // it shares the chip's DRAM cores with another owner. Every core named must be one get_metal_dram_cores returns.
    void restrict_metal_dram_cores(const std::vector<tt::tt_metal::CoreCoord>& translated_cores);
    tt::tt_metal::CoreCoord get_logical_core_for_dram_view(int dram_view) const;
    size_t get_address_offset(int dram_view) const;
    bool is_dram_view_programmable(int dram_view) const;
    bool has_programmable_dram_views() const;
    size_t get_channel_for_dram_view(int dram_view) const;
    size_t get_num_dram_views() const;

    int get_dram_channel_from_logical_core(const tt::tt_metal::CoreCoord& logical_coord) const;

    tt::tt_metal::CoreCoord get_physical_ethernet_core_from_logical(const tt::tt_metal::CoreCoord& logical_coord) const;
    tt::tt_metal::CoreCoord get_logical_ethernet_core_from_physical(const tt::tt_metal::CoreCoord& physical_coord) const;
    // The Keraunos core (HSIO tile and CCE) on Ethernet channel `eth_chan`: the descriptor's keraunos.cores entry at
    // that channel's NOC0 coordinate. Fatal when there is none. The reference lives as long as this descriptor.
    const tt::umd::KeraunosCore& get_keraunos_core_for_channel(uint32_t eth_chan) const;
    // The keraunos.cores entry at NOC0 coordinate `noc0`, or nullptr when the descriptor lists none there.
    const tt::umd::KeraunosCore* find_keraunos_core(const tt_xy_pair& noc0) const;
    tt::tt_metal::CoreCoord get_physical_tensix_core_from_logical(const tt::tt_metal::CoreCoord& logical_coord) const;
    tt::tt_metal::CoreCoord get_physical_dram_core_from_logical(const tt::tt_metal::CoreCoord& logical_coord) const;
    // Blackhole only: the GDDR MPFE port (1..3) of a Metal logical DRAM core ({dram_view, endpoint index}).
    uint32_t get_gddr_mpfe_port(const tt::tt_metal::CoreCoord& dram_logical_core) const;
    // Map a DRAM view + hardware subchannel to the logical CoreCoord used by CreateKernel(DramConfig).
    // logical.y indexes dram_bank_endpoint_coords (ordered by endpoint role), not the raw subchannel id.
    tt::tt_metal::CoreCoord get_logical_dram_core_for_subchannel(int dram_view, int subchannel) const;
    // Same logical space as get_logical_dram_core_for_subchannel, keyed by a TRANSLATED coord. Inverse
    // of get_physical_dram_core_from_logical. A DRAM view is a dram_view_size window of one hardware
    // channel -- what Metal allocates against as a DRAM bank -- so a channel split into several views
    // (Wormhole: two 1 GB views per channel) has one set of NOC endpoints serving all of them. This
    // returns the lowest view reaching the coord; it round-trips, but is not the only answer.
    tt::tt_metal::CoreCoord get_logical_dram_core_from_translated(
        const tt::tt_metal::CoreCoord& translated_coord) const;
    tt::tt_metal::CoreCoord get_physical_dispatch_engine_core_from_logical(const tt::tt_metal::CoreCoord& logical_coord) const;
    uint32_t get_num_dispatch_engine_cores() const;

    tt::tt_metal::CoreCoord get_physical_core_from_logical_core(const tt::tt_metal::CoreCoord& logical_coord, const tt::CoreType& core_type) const;

    tt::tt_metal::CoreCoord get_dram_grid_size() const;
    tt::tt_metal::CoreCoord get_dram_compute_grid_size() const;

    // Number of cores per DRAM bank ceiled to nearest integer
    int profiler_ceiled_core_count_perf_dram_bank = 0;
    std::map<tt::tt_metal::CoreCoord, int32_t> physical_routing_to_profiler_flat_id;

private:
    // Physical DRAM channel (device-descriptor numbering, with harvested-channel gaps) for a dram
    // view. Internal building block for get_channel_for_dram_view, which compacts it to the logical
    // index get_dram_core_for_channel expects; callers want the logical one.
    size_t get_physical_channel_for_dram_view(int dram_view) const;

    // True if `translated_coord` is any DRAM view's NOC0 endpoint (the subchannel a NOC0 DRAM access
    // routes to) -- the syseng-owned endpoint excluded by get_metal_dram_cores on Blackhole. The NOC0
    // bit of get_dram_endpoint_noc_mask, named for its one caller.
    // Argument must be a TRANSLATED (UMD) coord; a metal-logical {view, subchannel} coord never matches.
    bool is_noc0_dram_endpoint(const tt::tt_metal::CoreCoord& translated_coord) const;

    void load_dram_metadata_from_device_descriptor(
        const std::optional<uint32_t>& mrisc_noc2axi_ports, std::optional<uint64_t> dram_view_size_limit);
    // Appends a DRAM view on `channel` (device-descriptor numbering, with harvested-channel gaps) whose
    // address offset and endpoints come from `dram_view`, an entry of dram_views or harvested_dram_views,
    // with the endpoints read from the given keys.
    void add_dram_view(
        size_t channel, const YAML::Node& dram_view, const char* eth_endpoint_key, const char* worker_endpoint_key);
    void generate_logical_eth_coords_mapping();
    void generate_physical_routing_to_profiler_flat_id();

    std::string dram_metadata_yaml_path_;

    // Set by restrict_metal_dram_cores: the only DRAM cores get_metal_dram_cores returns, as TRANSLATED coords.
    std::optional<std::vector<tt::tt_metal::CoreCoord>> reserved_metal_dram_cores_;
};
