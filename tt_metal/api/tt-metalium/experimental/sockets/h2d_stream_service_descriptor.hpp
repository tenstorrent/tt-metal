// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/experimental/sockets/h2d_socket.hpp>
#include <tt-metalium/memory/tensor/tensor_types.hpp>
#include <tt-metalium/experimental/distributed_tensor/topology/distributed_tensor_configs.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/vocabulary/shape.hpp>

#include <tt-metalium/experimental/sockets/hd_socket_descriptor.hpp>

namespace tt::tt_metal::distributed {

// Serializable descriptor for cross-process H2DStreamService attachment.
struct H2DStreamServiceDescriptor {
    // v2: INT8 was appended to DataType at ordinal 9, moving INVALID 9->10.
    // global_dtype is serialized as a raw DataType ordinal, so the bump forces a version mismatch (hard error)
    // between old/new processes instead of an old peer decoding ordinal 9 as INVALID rather than INT8.
    // v3: the MX formats were added to DataType at ordinals 10-17, moving INVALID 10->18.
    // dnij port (DS41F-0183, tt-blaze): stamped 2 so OUR deployed tt-d-gen (linked against tt-metal-v41-main, kVersion
    // 2, a hard TT_FATAL on any other value) can attach to this runner's prefill H2D service. Safe for that service
    // only because its global_dtype is UINT32 (ordinal 2 in both enums) and the .fbs / connector state / socket.h are
    // identical; a v2 reader would misread an MX dtype. Revert (to 3) when tt-d-gen is rebuilt on a v3 tt-metal.
    static constexpr uint32_t kVersion = 2;

    // Source-tensor spec snapshot. Limited to ROW_MAJOR / DRAM-interleaved today.
    tt::tt_metal::Shape global_shape;
    DataType global_dtype = DataType::INVALID;

    // Full mesh shape the service was built against; fed to create_mesh_mapper(mesh_shape, mapper_config).
    MeshShape mesh_shape;

    MeshMapperConfig mapper_config;

    // Chunk plan baked at construction; the connector validates it against its derived plan (mismatch is fatal).
    uint32_t socket_page_size = 0;
    uint32_t num_socket_pages = 0;

    // 0 disables the metadata path entirely on the connector.
    uint32_t metadata_size_bytes = 0;

    BufferType socket_buffer_type = BufferType::L1;

    // Shared writer-completion counters for cross-process barrier semantics.
    std::string completion_shm_name;
    uint64_t completion_shm_size = 0;
    uint32_t completion_issued_offset = 0;
    uint32_t completion_completed_offset = 0;
    uint32_t completion_completed_stride = sizeof(uint32_t);

    // One entry per participating mesh coord, passed directly to H2DSocket::connect_from_descriptor.
    std::vector<std::pair<MeshCoordinate, HDSocketDescriptor>> per_coord_entries;

    /**
     * @brief Serialize this descriptor to a flatbuffer file.
     * @param path Output path (typically /dev/shm/tt_h2d_stream_service_<id>.bin).
     */
    void write_to_file(const std::string& path) const;

    /**
     * @brief Wait for a service descriptor file to appear and deserialize it.
     * @param path Full path to the descriptor file.
     * @param timeout_ms Max wait time in milliseconds.
     * @return Populated descriptor. Throws if the version stamp does not match.
     */
    static H2DStreamServiceDescriptor wait_and_read(const std::string& path, uint32_t timeout_ms = 10000);
};

inline std::string descriptor_path_for_service(const std::string& service_id) {
    return fmt::format("/dev/shm/tt_h2d_stream_service_{}.bin", service_id);
}

}  // namespace tt::tt_metal::distributed
