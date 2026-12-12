// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tt-umd/types/arch.hpp>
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

class MetalEnvImpl;
enum class BufferType;

// Hardware properties of the devices in a MetalEnv, e.g. architecture, memory sizes and alignments.
//
// This is a lightweight, copyable, non-owning view. It is valid only while the MetalEnv it was obtained from is
// alive. Values are read from the environment on each call.
//
// Every entry point (MetalEnv::get_device_properties() and the MeshDevice overloads in mesh_device_properties.hpp)
// returns this view, so a new property is added here, implemented against MetalEnvImpl in metal_env.cpp, and is then
// answered by all of them.
class MetalDeviceProperties {
public:
    // Architecture

    /// @return Architecture of the devices.
    tt::ARCH arch() const;

    /// @return Human-readable name of the architecture of the devices.
    std::string arch_name() const;

    // Node local mem

    /// @return Size in bytes of each Tensix core's node local mem.
    uint32_t node_local_mem_size() const;

    /// @return Maximum usable node local mem size in bytes when the ring-buffer size is 0.
    uint32_t max_worker_node_local_mem_unreserved_size() const;

    /// @return Lowest node local mem address the default worker layout leaves unreserved (past the firmware and the
    /// default kernel config ring). Fabric connection semaphores must sit at or above it.
    uint32_t worker_node_local_mem_default_unreserved_base() const;

    /// @return Required address alignment in bytes for node local mem allocations.
    uint32_t node_local_mem_alignment() const;

    // DRAM

    /// @return Required address alignment in bytes for DRAM allocations.
    uint32_t dram_alignment() const;

    // By buffer type: maps each type to the memory above

    /// @return Required address alignment in bytes for allocations of the given buffer type: the DRAM alignment for
    /// DRAM and TRACE, the node local mem alignment for L1 and L1_SMALL. Throws for other buffer types.
    uint32_t alignment(BufferType buffer_type) const;

    // Kernel limits and constants

    /// @return Maximum number of dataflow buffers per core.
    uint32_t num_dataflow_buffers() const;

    /// @return Representable SFPU epsilon value.
    float sfpu_eps() const;

    /// @return Representable SFPU NaN value.
    float sfpu_nan() const;

    /// @return Representable SFPU Infinity value.
    float sfpu_inf() const;

private:
    const MetalEnvImpl* impl_;

public:
    // Internal use: MetalEnvImpl is not part of the public API, so this can only be called from within tt_metal.
    // Obtain an instance through MetalEnv::get_device_properties().
    explicit MetalDeviceProperties(const MetalEnvImpl& impl) : impl_(&impl) {}
};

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
    // uses every available plane.
    void configure_fabric(const FabricSettings& fabric);

    /// @return The fabric configuration requested via configure_fabric. Disabled by default. This is the requested
    /// configuration: the runtime may still enable fabric for dispatch on remote devices without changing it.
    const FabricSettings& get_fabric_settings() const;

    /// @return Total number of PCIe devices in this environment.
    uint32_t get_num_pcie_devices() const;

    /// @return Number of available devices in this environment.
    uint32_t get_num_available_devices() const;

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
