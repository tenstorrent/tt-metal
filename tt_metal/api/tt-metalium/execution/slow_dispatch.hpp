// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <stdint.h>
#include <string>
#include <span>
#include <vector>

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
// UMD: re-exports CoreType (used in SetRuntimeArgs/GetRuntimeArgs default parameter).
#include <tt-umd/types/core_coordinates.hpp>

namespace tt::tt_metal {
class Buffer;
class Program;

namespace detail {

/**
 * Release ownership of the MetalContext singleton instance.
 *
 * The MetalContext is created when a hal function is called or a MeshDevice is created. Only one process
 * can have a MetalContext at any one time. This function destroys the MetalContext instance, releasing all associated
 * resources and allowing another process to create a new MetalContext.
 * All devices must be closed before calling this function.
 *
 * After calling this function, the MetalContext will be re-created on the next access.
 *
 * Return value: void
 */
void ReleaseOwnership();

void ReadShard(Buffer& buffer, uint8_t* host_buffer, const uint32_t& core_id);
/**
 * Copies data from a buffer into a host buffer
 *
 * Return value: void
 *
 * | Argument    | Description                                     | Data type               | Valid range | Required |
 * |-------------|-------------------------------------------------|-------------------------|--------------------------------------------------|----------|
 * | buffer      | Buffer to read data from                        | Buffer &                | | Yes      | |
 * host_buffer | Buffer on host to copy data into                | std::vector<DType> &    | | Yes      | | core_id | ID
 * of core                                      | const uint32_t &        | | Yes      |
 */
template <typename DType>
void ReadShard(Buffer& buffer, std::vector<DType>& host_buffer, const uint32_t& core_id) {
    host_buffer.resize(buffer.page_size() * buffer.shard_spec().num_pages());
    ReadShard(buffer, reinterpret_cast<uint8_t*>(host_buffer.data()), core_id);
}

/**
 * Generate a (unique) per device ID for a program (potentially) running across multiple devices. The generated ID is
 * used by the performance profiler.
 *
 * Return value: uint32_t
 *
 * | Argument             | Description                                                                         |  Data
 * type            | Valid range              | required |
 * |----------------------|-------------------------------------------------------------------------------------|-----------------------|--------------------------|----------|
 * | base_program_id      | ID assigned to a program or an op by the user, for use by the performance profiler  |
 * uint32_t              | 0 - 2^21 - 1             | yes      | | device_id            | The device id this op will be
 * launched on (0 if this op runs on host only)          | uint32_t              | 0 - 2^32 - 1             | yes      |
 * | is_host_fallback_op  | (Optional): Specifies if this op runs entirely on host                              | bool
 * |                          | no       |
 */
// The profiler keeps a lightweight declaration to avoid the full API include.
// NOLINTNEXTLINE(readability-redundant-declaration)
uint32_t EncodePerDeviceProgramID(uint32_t base_program_id, uint32_t device_id, bool is_host_fallback_op = false);

/**
 * Return the name of the architecture present.
 *
 * Return value: std::string
 */
std::string get_platform_architecture_name();

}  // namespace detail
}  // namespace tt::tt_metal
