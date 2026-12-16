// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "fabric_mux_nanobind.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "ttnn-nanobind/export_enum.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"

namespace ttnn::operations::experimental::fabric_mux {
namespace {

std::vector<uint32_t> client_compile_time_args(
    uint32_t num_clients,
    tt::tt_fabric::FabricMuxChannelType channel_type,
    const tt::tt_fabric::FabricMuxConfig& config) {
    std::vector<uint32_t> arguments;
    ttnn::ccl::fabric_mux_connection_ct_args(num_clients, channel_type, config, arguments);
    return arguments;
}

std::vector<uint32_t> client_runtime_args(
    bool connection_valid,
    bool is_termination_master,
    tt::tt_fabric::FabricMuxChannelType channel_type,
    const tt::tt_metal::CoreCoord& mux_virtual_core,
    uint32_t client_index,
    const tt::tt_metal::CoreCoord& client_logical_core,
    const tt::tt_fabric::FabricMuxConfig& config,
    tt::tt_metal::ProgramDescriptor& program_descriptor,
    const tt::tt_metal::CoreCoord& termination_master_virtual_core,
    std::optional<uint32_t> termination_master_semaphore_id) {
    std::vector<uint32_t> arguments;
    ttnn::ccl::fabric_mux_connection_rt_args(
        connection_valid,
        is_termination_master,
        channel_type,
        mux_virtual_core,
        client_index,
        client_logical_core,
        config,
        program_descriptor,
        termination_master_virtual_core,
        arguments,
        termination_master_semaphore_id);
    return arguments;
}

std::vector<uint32_t> client_runtime_args_v2(
    const tt::tt_fabric::FabricMuxV2Config& config,
    const tt::tt_metal::CoreCoord& mux_virtual_core,
    uint8_t logical_channel_id,
    uint32_t flow_control_semaphore_id,
    uint32_t teardown_semaphore_id) {
    std::vector<uint32_t> arguments;
    config.append_client_connection_rt_args(
        mux_virtual_core,
        logical_channel_id,
        tt::tt_fabric::FabricMuxV2Config::ClientSemaphores{
            .flow_control_sem_id = flow_control_semaphore_id, .teardown_sem_id = teardown_semaphore_id},
        arguments);
    return arguments;
}

void add_to_program_v2(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    tt::tt_metal::ProgramDescriptor& program_descriptor,
    const tt::tt_fabric::FabricMuxV2Config& config,
    const tt::tt_metal::CoreCoord& mux_logical_core,
    const tt::tt_fabric::FabricNodeId& source_node_id,
    const tt::tt_fabric::FabricNodeId& destination_node_id,
    uint32_t link_index,
    std::optional<tt::tt_metal::NOC> forwarder_noc) {
    tt::tt_fabric::add_fabric_mux_v2_to_program(
        mesh_device,
        program_descriptor,
        config,
        mux_logical_core,
        source_node_id,
        destination_node_id,
        link_index,
        forwarder_noc.value_or(tt::tt_metal::NOC::RISCV_0_default));
}

void place_in_program_local_l1_v2(
    tt::tt_fabric::FabricMuxV2Config& config,
    tt::tt_metal::ProgramDescriptor& program_descriptor,
    const tt::tt_metal::CoreRangeSet& mux_cores) {
    config.place_in_program_local_l1(program_descriptor, mux_cores);
}

void bind_fabric_mux_v2(nb::module_& experimental_module) {
    auto module = experimental_module.def_submodule(
        "fabric_mux_v2",
        "Experimental program-descriptor configuration for the transient dual-RISC fabric mux (V2): a forwarder on "
        "RISCV_0 and a manager on RISCV_1 of one core, up to 64 logical channels; the mux terminates itself after "
        "its last client closes. Clients use the device-side FabricMuxV2Sender.");

    nb::class_<tt::tt_fabric::FabricMuxV2Config>(
        module, "Config", "Computes the L1 memory map and client arguments of a fabric mux V2.")
        .def(
            nb::init<const tt::tt_metal::distributed::MeshDevice&, uint8_t, uint8_t, size_t, size_t, size_t, uint8_t>(),
            nb::kw_only(),
            nb::arg("mesh_device"),
            nb::arg("num_channels"),
            nb::arg("num_buffers_per_channel"),
            nb::arg("channel_buffer_size_bytes"),
            nb::arg("base_l1_address"),
            nb::arg("usable_l1_end_address") = 0,
            nb::arg("num_header_only_channels") = 0,
            R"doc(
            Configure the mux L1 memory map.

            Args:
                mesh_device: Mesh device whose fabric the mux connects to.
                num_channels: Full-size logical channels (one a client); with the header-only ones at most 64.
                num_buffers_per_channel: Buffers per channel.
                channel_buffer_size_bytes: Bytes per buffer (header and payload), at most the fabric's channel buffer
                    size and L1 aligned.
                base_l1_address: First address of the mux memory map; 0 with place_in_program_local_l1.
                usable_l1_end_address: Exclusive L1 ceiling; 0 selects the physical L1 end.
                num_header_only_channels: Channels after the full-size ones (logical ids num_channels ..) whose
                    buffers hold one packet header each, for clients that send header-only packets.

            Raises:
                RuntimeError: No channels or buffers, a buffer above the fabric's channel buffer size or not L1
                    aligned, more channels than stream registers, or the memory map exceeds the L1 ceiling.
            )doc")
        .def(
            "memory_map_end_address",
            &tt::tt_fabric::FabricMuxV2Config::get_memory_map_end_address,
            R"doc(
            Return the exclusive end address of the mux L1 memory map.

            Returns:
                int: First L1 address after the mux memory map.
            )doc")
        .def(
            "place_in_program_local_l1",
            &place_in_program_local_l1_v2,
            nb::kw_only(),
            nb::arg("program_descriptor"),
            nb::arg("mux_cores"),
            R"doc(
            Place the mux's L1 map in program-local L1: adds a circular buffer holding the map and a semaphore in
            which the mux publishes its address, on mux_cores. The config must be built with base_l1_address 0.
            Call before add_to_program for any of mux_cores, and before client_runtime_args.

            Args:
                program_descriptor: Descriptor that receives the circular buffer and semaphore.
                mux_cores: The mux cores.
            )doc");

    module.def(
        "add_to_program",
        &add_to_program_v2,
        nb::kw_only(),
        nb::arg("mesh_device"),
        nb::arg("program_descriptor"),
        nb::arg("config"),
        nb::arg("mux_logical_core"),
        nb::arg("source_node_id"),
        nb::arg("destination_node_id"),
        nb::arg("link_index"),
        nb::arg("forwarder_noc") = nb::none(),
        R"doc(
        Add the mux's forwarder (RISCV_0) and manager (RISCV_1) kernels on mux_logical_core to the descriptor,
        connected to the fabric router towards destination_node_id on link_index.

        Args:
            mesh_device: Mesh device whose fabric the connection is resolved in.
            program_descriptor: Descriptor that receives the kernels and the fabric connection resources.
            config: Mux configuration.
            mux_logical_core: Logical core hosting the mux.
            source_node_id: Fabric node hosting the mux.
            destination_node_id: Fabric node reached through the selected link.
            link_index: Fabric link to the destination node.
            forwarder_noc: NoC of the forwarder's downstream writes (the manager uses the other); None selects
                RISCV_0_default.
        )doc");

    module.def(
        "client_runtime_args",
        &client_runtime_args_v2,
        nb::kw_only(),
        nb::arg("config"),
        nb::arg("mux_virtual_core"),
        nb::arg("logical_channel_id"),
        nb::arg("flow_control_semaphore_id"),
        nb::arg("teardown_semaphore_id"),
        R"doc(
        Build one client's runtime arguments for FabricMuxV2Sender::build_from_args. With the mux in program-local
        L1, call this after Config.place_in_program_local_l1: the arguments then carry the semaphore the mux
        publishes its L1 base in (built before, the client polls the mux's status at the wrong address and hangs).

        Args:
            config: Mux configuration.
            mux_virtual_core: Virtual coordinates of the mux core.
            logical_channel_id: The client's channel on the mux.
            flow_control_semaphore_id: A semaphore (initial value 0) on the client core for the mux's credits.
            teardown_semaphore_id: A semaphore (initial value 0) on the client core for the close handshake.

        Returns:
            list[int]: The client's runtime arguments (12 words).

        Raises:
            RuntimeError: logical_channel_id is outside the configured channel count.
        )doc");
}

}  // namespace

void bind_fabric_mux(nb::module_& experimental_module) {
    bind_fabric_mux_v2(experimental_module);

    auto fabric_mux_module = experimental_module.def_submodule(
        "fabric_mux", "Experimental program-descriptor configuration for a program-local fabric mux.");

    nb::enum_<tt::tt_fabric::FabricMuxChannelType>(fabric_mux_module, "ChannelType", "Fabric mux channel payload type.")
        .value("FULL_SIZE", tt::tt_fabric::FabricMuxChannelType::FULL_SIZE_CHANNEL)
        .value("HEADER_ONLY", tt::tt_fabric::FabricMuxChannelType::HEADER_ONLY_CHANNEL);

    export_enum<tt::tt_metal::KernelBuildOptLevel>(fabric_mux_module, "KernelBuildOptLevel");

    nb::class_<tt::tt_fabric::FabricMuxConfig>(
        fabric_mux_module, "Config", "Computes the kernel arguments and L1 layout for a program-local fabric mux.")
        .def(
            nb::init<
                const tt::tt_metal::distributed::MeshDevice&,
                uint8_t,
                uint8_t,
                uint8_t,
                uint8_t,
                size_t,
                size_t,
                tt::CoreType,
                size_t>(),
            nb::kw_only(),
            nb::arg("mesh_device"),
            nb::arg("num_full_size_channels"),
            nb::arg("num_header_only_channels"),
            nb::arg("num_buffers_per_full_size_channel"),
            nb::arg("num_buffers_per_header_only_channel"),
            nb::arg("full_size_channel_buffer_size_bytes"),
            nb::arg("base_l1_address"),
            nb::arg("core_type") = nb::cast(tt::CoreType::WORKER),
            nb::arg("usable_l1_end_address") = 0,
            R"doc(
            Configure the mux L1 memory map.

            Args:
                mesh_device: Mesh device whose fabric the mux connects to.
                num_full_size_channels: Number of full-size channels.
                num_header_only_channels: Number of header-only channels.
                num_buffers_per_full_size_channel: Buffers per full-size channel.
                num_buffers_per_header_only_channel: Buffers per header-only channel.
                full_size_channel_buffer_size_bytes: Bytes per full-size buffer.
                base_l1_address: First address of the mux memory map.
                core_type: Core type for the mux; defaults to WORKER.
                usable_l1_end_address: Exclusive L1 ceiling; 0 selects the physical L1 end.

            Raises:
                RuntimeError: No channels are configured, a buffer exceeds the supported size, the core type is
                    unsupported, or the memory map exceeds the L1 ceiling.
            )doc")
        .def(
            "kernel_compile_time_args",
            &tt::tt_fabric::FabricMuxConfig::get_fabric_mux_compile_time_args,
            R"doc(
            Return compile-time arguments for the fabric mux kernel.

            Returns:
                list[int]: Mux kernel compile-time arguments.
            )doc")
        .def(
            "kernel_runtime_args",
            nb::overload_cast<
                const tt::tt_metal::distributed::MeshDevice&,
                const tt::tt_fabric::FabricNodeId&,
                const tt::tt_fabric::FabricNodeId&,
                uint32_t,
                tt::tt_metal::ProgramDescriptor&,
                const tt::tt_metal::CoreCoord&>(
                &tt::tt_fabric::FabricMuxConfig::get_fabric_mux_run_time_args<tt::tt_metal::ProgramDescriptor>,
                nb::const_),
            nb::kw_only(),
            nb::arg("mesh_device"),
            nb::arg("source_node_id"),
            nb::arg("destination_node_id"),
            nb::arg("link_index"),
            nb::arg("program_descriptor"),
            nb::arg("mux_logical_core"),
            R"doc(
            Build mux kernel runtime arguments and append fabric connection resources to the descriptor.

            Args:
                mesh_device: Mesh device whose fabric the connection is resolved in.
                source_node_id: Fabric node hosting the mux.
                destination_node_id: Fabric node reached through the selected link.
                link_index: Fabric link to the destination node.
                program_descriptor: Descriptor that receives the connection resources.
                mux_logical_core: Logical core hosting the mux.

            Returns:
                list[int]: Mux kernel runtime arguments.
            )doc")
        .def(
            "num_channels",
            &tt::tt_fabric::FabricMuxConfig::get_num_channels,
            nb::arg("channel_type"),
            R"doc(
            Return the number of channels of the selected type.

            Args:
                channel_type: FULL_SIZE or HEADER_ONLY.

            Returns:
                int: Channel count.
            )doc")
        .def(
            "num_buffers",
            &tt::tt_fabric::FabricMuxConfig::get_num_buffers,
            nb::arg("channel_type"),
            R"doc(
            Return the number of buffers in each channel of the selected type.

            Args:
                channel_type: FULL_SIZE or HEADER_ONLY.

            Returns:
                int: Buffers per channel.
            )doc")
        .def(
            "buffer_size_bytes",
            &tt::tt_fabric::FabricMuxConfig::get_buffer_size_bytes,
            nb::arg("channel_type"),
            R"doc(
            Return the size of one buffer in a channel of the selected type.

            Args:
                channel_type: FULL_SIZE or HEADER_ONLY.

            Returns:
                int: Buffer size in bytes.
            )doc")
        .def(
            "memory_map_end_address",
            &tt::tt_fabric::FabricMuxConfig::get_memory_map_end_address,
            R"doc(
            Return the exclusive end address of the mux L1 memory map.

            Returns:
                int: First L1 address after the mux memory map.
            )doc");

    fabric_mux_module.def(
        "client_compile_time_args",
        &client_compile_time_args,
        nb::kw_only(),
        nb::arg("num_clients"),
        nb::arg("channel_type"),
        nb::arg("config"),
        R"doc(
        Build compile-time arguments for a fabric mux client kernel.

        Args:
            num_clients: Number of clients sharing the mux direction.
            channel_type: FULL_SIZE or HEADER_ONLY.
            config: Mux configuration.

        Returns:
            list[int]: Client kernel compile-time arguments.
        )doc");

    fabric_mux_module.def(
        "client_runtime_args",
        &client_runtime_args,
        nb::kw_only(),
        nb::arg("connection_valid"),
        nb::arg("is_termination_master"),
        nb::arg("channel_type"),
        nb::arg("mux_virtual_core"),
        nb::arg("client_index"),
        nb::arg("client_logical_core"),
        nb::arg("config"),
        nb::arg("program_descriptor"),
        nb::arg("termination_master_virtual_core"),
        nb::arg("termination_master_semaphore_id") = nb::none(),
        R"doc(
        Build one client's runtime arguments and append its new semaphores to the descriptor.

        Args:
            connection_valid: Whether this client has a mux connection.
            is_termination_master: Whether this client owns termination synchronization.
            channel_type: FULL_SIZE or HEADER_ONLY.
            mux_virtual_core: Virtual coordinates of the mux core.
            client_index: Channel index for this client.
            client_logical_core: Logical coordinates of the client core.
            config: Mux configuration.
            program_descriptor: Descriptor that receives client semaphores.
            termination_master_virtual_core: Virtual coordinates of the termination master.
            termination_master_semaphore_id: Existing termination semaphore ID to reuse, or None to allocate one.

        Returns:
            list[int]: The 17 client kernel runtime arguments.

        Raises:
            RuntimeError: The client index is outside the configured channel count, or the descriptor has no
                available semaphore IDs on the client core.
        )doc");

    fabric_mux_module.def(
        "channel_buffer_size_bytes",
        &tt::tt_fabric::get_tt_fabric_channel_buffer_size_bytes,
        nb::arg("mesh_device"),
        R"doc(
        Return the maximum buffer size for one full-size mux channel.

        Args:
            mesh_device: The mesh device whose fabric is queried.

        Returns:
            int: Maximum buffer size in bytes.
        )doc");
}

}  // namespace ttnn::operations::experimental::fabric_mux
