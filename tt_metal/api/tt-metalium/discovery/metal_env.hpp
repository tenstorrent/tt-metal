// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tt-metalium/discovery/metal_device_properties.hpp>
#include <tt-metalium/experimental/fabric/fabric_types.hpp>
#include <tt-metalium/discovery/system_mesh.hpp>

namespace tt::tt_metal {

// Configuration for a MetalEnv. The default targets the physical cluster.
//
// Set mock_cluster_desc_path to bind a mock cluster instead: a path, or a bare filename that is searched for in the
// known cluster descriptor directories. nullopt is the physical cluster. An empty path is not a mock cluster.
//
// Only one MetalEnv for the physical cluster may exist at a time due to UMD limitations. There is no limit on the
// number of mock clusters.
struct MetalEnvDescriptor {
    std::optional<std::string> mock_cluster_desc_path = std::nullopt;

    bool is_mock_device() const { return mock_cluster_desc_path.has_value() && !mock_cluster_desc_path->empty(); }
};

enum class ClusterType : std::uint8_t;
class MetalEnvImpl;

// A MetalEnv provides an interface for the runtime environment to access a homogeneous cluster of Tenstorrent devices.
// It exposes several query functions for the hardware capabilities and cluster configuration.
//
// Fabric configuration describes the topology of the devices — how they are interconnected and how traffic is
// routed between them. Set it with configure_fabric() before the first get_system_mesh() or MeshDevice factory
// call bound to this environment; those calls materialize the topology and freeze the configuration. From this
// topology the MetalEnv constructs the system mesh, which virtualizes and partitions the physical hardware for
// placement queries.
//
// Note, MetalEnv is a RAII object. As such, it must outlive every object that uses it (e.g. MeshDevice).
// The MetalEnv should be destroyed before forking to avoid undefined behavior.
class MetalEnv {
public:
    // Construct and initialize a MetalEnv using the provided descriptor.
    explicit MetalEnv(MetalEnvDescriptor descriptor = {});
    ~MetalEnv();

    MetalEnv(const MetalEnv&) = delete;
    MetalEnv& operator=(const MetalEnv&) = delete;
    MetalEnv(MetalEnv&&) = delete;
    MetalEnv& operator=(MetalEnv&&) = delete;

    /// @return The descriptor used to construct this MetalEnv.
    const MetalEnvDescriptor& get_descriptor() const;

    // Configure fabric for this environment. May be called repeatedly (last call wins) until the topology is
    // materialized by get_system_mesh() or a MeshDevice factory call bound to this environment; afterwards it throws.
    // Never calling it leaves fabric disabled. num_routing_planes must be greater than 0 when set; leaving it unset
    // uses every available plane. The configuration applies to every mesh opened in this environment, including one
    // opened after an earlier mesh was closed.
    void configure_fabric(const FabricSettings& fabric);

    /// @return The fabric configuration requested via configure_fabric. Disabled by default. This is the requested
    /// configuration: the runtime may still enable fabric for dispatch on remote devices without changing it.
    const FabricSettings& get_fabric_settings() const;

    /// @return Total number of PCIe devices in this environment.
    uint32_t get_num_pcie_devices() const;

    /// @return Number of available devices in this environment.
    uint32_t get_num_available_devices() const;

    /// @return The type of the cluster this environment is bound to. Unlike GetClusterType(), this never reaches the
    /// process-default context.
    ClusterType get_cluster_type() const;

    /// @return Path to a newly written temporary file containing the serialized cluster descriptor for this
    /// environment. The caller owns the returned file and is responsible for removing it when no longer needed.
    /// Unlike SerializeClusterDescriptor(), this never reaches the process-default context.
    std::string serialize_cluster_descriptor() const;

    /// @return Hardware properties of the devices in this environment. The returned object is a non-owning view
    /// and is valid only while this MetalEnv is alive.
    MetalDeviceProperties get_device_properties() const;

    /// @return The system mesh, lazily initialized.
    /// The system mesh provides a virtualized coordinate system over the physical devices, allowing
    /// MeshDevice instances to map logical coordinates to physical device IDs.
    distributed::SystemMesh& get_system_mesh();

private:
    friend class MetalEnvAccessor;
    std::unique_ptr<MetalEnvImpl> impl_;

    MetalEnvImpl& impl() { return *impl_; }
};

}  // namespace tt::tt_metal
