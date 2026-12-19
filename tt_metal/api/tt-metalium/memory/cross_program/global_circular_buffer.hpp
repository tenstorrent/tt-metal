// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <tuple>
#include <utility>
#include <variant>

#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <vector>

namespace tt::tt_metal {

class Buffer;
class Program;
class IDevice;

namespace distributed {
class MeshCommandQueue;
class MeshDevice;
}  // namespace distributed

namespace experimental {

class GlobalCircularBufferImpl;

class GlobalCircularBuffer {
public:
    explicit GlobalCircularBuffer(GlobalCircularBufferImpl impl);

    // `cq_id` is the id of the command queue used for the config write (cq 0 if not provided), looked up with
    // `device.mesh_command_queue(cq_id)`. Prefer the overload below that takes a MeshCommandQueue&.
    GlobalCircularBuffer(
        distributed::MeshDevice& device,
        const std::vector<std::pair<CoreCoord, CoreRangeSet>>& sender_receiver_core_mapping,
        uint32_t size,
        BufferType buffer_type = BufferType::L1,
        uint8_t cq_id = 0);

    // The buffer is created on `mesh_cq`'s mesh device, and the config write goes through `mesh_cq`.
    GlobalCircularBuffer(
        distributed::MeshCommandQueue& mesh_cq,
        const std::vector<std::pair<CoreCoord, CoreRangeSet>>& sender_receiver_core_mapping,
        uint32_t size,
        BufferType buffer_type = BufferType::L1);

    GlobalCircularBuffer(const GlobalCircularBuffer& other);
    GlobalCircularBuffer& operator=(const GlobalCircularBuffer& other);
    GlobalCircularBuffer(GlobalCircularBuffer&& other) noexcept;
    GlobalCircularBuffer& operator=(GlobalCircularBuffer&& other) noexcept;
    ~GlobalCircularBuffer();

    const Buffer& cb_buffer() const;

    const CoreRangeSet& sender_cores() const;
    const CoreRangeSet& receiver_cores() const;
    DeviceAddr buffer_address() const;
    DeviceAddr config_address() const;
    uint32_t size() const;
    const std::vector<std::pair<CoreCoord, CoreRangeSet>>& sender_receiver_core_mapping() const;

    // Reflection / hashing hooks used by ttnn device-op attribute machinery.
    static constexpr auto attribute_names =
        std::forward_as_tuple("sender_receiver_core_mapping", "size", "buffer_type");
    std::tuple<std::vector<std::pair<CoreCoord, CoreRangeSet>>, uint32_t, BufferType> attribute_values() const;

    GlobalCircularBufferImpl& impl();
    const GlobalCircularBufferImpl& impl() const;

private:
    std::unique_ptr<GlobalCircularBufferImpl> impl_;
};

/**
 * @brief Allocates a global circular buffer in L1 on the device.
 *
 * @param device Mesh device to create the global circular buffer on.
 * @param sender_receiver_core_mapping The mapping of remote sender to remote receiver cores for the circular buffer.
 * @param size Size of the global circular buffer per core in bytes.
 * @param buffer_type Buffer type to store the global circular buffer. Can only be an L1 buffer type.
 * @param cq_id Id of the command queue used for the config write (cq 0 if not provided).
 * @return The allocated global circular buffer.
 */
GlobalCircularBuffer CreateGlobalCircularBuffer(
    distributed::MeshDevice& device,
    const std::vector<std::pair<CoreCoord, CoreRangeSet>>& sender_receiver_core_mapping,
    uint32_t size,
    BufferType buffer_type = BufferType::L1,
    uint8_t cq_id = 0);

/**
 * @brief Same as above, but the buffer is created on `mesh_cq`'s mesh device, and the config write goes through
 * `mesh_cq`.
 */
GlobalCircularBuffer CreateGlobalCircularBuffer(
    distributed::MeshCommandQueue& mesh_cq,
    const std::vector<std::pair<CoreCoord, CoreRangeSet>>& sender_receiver_core_mapping,
    uint32_t size,
    BufferType buffer_type = BufferType::L1);

/**
 * @brief Creates a Circular Buffer in L1 memory of specified cores using the address space of the
 * global circular bufferand adds it to the program.
 *
 * @param program The program to which the buffer will be added.
 * @param core_spec Specifies the cores where the circular buffer will be configured.
 * @param config Configuration for the circular buffer.
 * @param global_circular_buffer Global circular buffer to use the address space and configuration of.
 * @return CBHandle representing the Circular Buffer ID.
 */
CBHandle CreateCircularBuffer(
    Program& program,
    const std::variant<CoreCoord, CoreRange, CoreRangeSet>& core_spec,
    const CircularBufferConfig& config,
    const GlobalCircularBuffer& global_circular_buffer);

/**
 * @brief Updates the address of a dynamic global circular buffer.
 *
 * @param program The program containing the circular buffer.
 * @param cb_handle Handle of the circular buffer.
 * @param global_circular_buffer Dynamically allocated global L1 buffer that shares address space with the circular
 * buffer.
 */
void UpdateDynamicCircularBufferAddress(
    Program& program, CBHandle cb_handle, const GlobalCircularBuffer& global_circular_buffer);

}  // namespace experimental

}  // namespace tt::tt_metal

namespace std {

template <>
struct hash<tt::tt_metal::experimental::GlobalCircularBuffer> {
    std::size_t operator()(const tt::tt_metal::experimental::GlobalCircularBuffer& global_circular_buffer) const;
};

}  // namespace std
