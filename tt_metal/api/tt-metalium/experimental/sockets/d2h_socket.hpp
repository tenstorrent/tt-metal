// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <tt-metalium/experimental/pinned_memory.hpp>
#include <tt-metalium/experimental/sockets/mesh_socket.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <memory>
#include <span>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/mesh/mesh_config.hpp>
#include <vector>

namespace tt::umd {
class IoWindow;
}

namespace tt::tt_metal::experimental::detail {
struct D2HSocketTryReadAccess;
struct D2HSocketEndpointAccess;
}  // namespace tt::tt_metal::experimental::detail

namespace tt::tt_metal::distributed {

class NamedShm;
class PCIeCoreWriter;
struct HDSocketDescriptor;
struct HDSocketConnectorState;

/**
 * @brief A socket for streaming data from a device core to the host.
 *
 * D2HSocket provides a FIFO-based interface for transferring data from a specific
 * core on a Tenstorrent device to the host CPU. The device kernel writes data to
 * the socket, and the host reads it via this interface.
 *
 * The socket uses pinned host memory that is accessible by the device via PCIe NOC
 * writes. The device kernel writes data to the pinned buffer and updates `bytes_sent`
 * to indicate available data. The host reads data and updates `bytes_acked` to signal
 * that buffer space has been freed.
 *
 * Requirements:
 * - vIOMMU must be enabled on the system for pinned memory to be accessible by the device
 * - Page size must be PCIe-aligned
 *
 * Flow Control:
 * - Device kernel calls `socket_reserve_pages()` to wait for buffer space
 * - Device kernel writes data and calls `socket_push_pages()` + `socket_notify_receiver()`
 * - Host calls `read()` which waits for data, copies it, and acknowledges consumption
 *
 * Thread safety:
 * - The FIFO is single-producer/single-consumer: one device producer writes data and one
 *   host consumer reads and acknowledges it.
 * - A D2HSocket instance is not internally synchronized. Calls on the same instance
 *   must not overlap across host threads unless the caller provides external synchronization.
 * - A descriptor attaches another handle to the same FIFO; it does not create an independent
 *   channel. At most one host process may actively read through the owner/connector handles.
 *
 * Usage:
 * @code
 *   // Host side
 *   auto socket = D2HSocket(mesh_device, sender_core, fifo_size);
 *   socket.set_page_size(page_size);
 *   socket.read(data_ptr, num_pages);
 *   socket.barrier();  // Wait for all data to be consumed
 *
 *   // Device kernel side
 *   SocketSenderInterface sender_socket = create_sender_socket_interface(config_addr);
 *   set_sender_socket_page_size(sender_socket, page_size);
 *   socket_reserve_pages(sender_socket, 1);
 *   // Write data to downstream buffer...
 *   socket_push_pages(sender_socket, 1);
 *   socket_notify_receiver(sender_socket);
 * @endcode
 */
class D2HSocket {
public:
    /**
     * @brief Process scope of the socket's host FIFO: sharable across processes, or private to this one.
     *
     * CrossProcess backs the FIFO with a named POSIX shared-memory object (/dev/shm) that this socket can export
     * via export_descriptor() for another process to connect() and read zero-copy. InProcess backs it with a
     * process-private anonymous mmap that cannot be exported.
     */
    enum class ProcessScope { CrossProcess, InProcess };

    /**
     * @brief Constructs a D2HSocket for streaming data from a device core to host.
     *
     * Allocates pinned host memory for the data FIFO and bytes_sent signaling.
     * Creates a configuration buffer on the device that the kernel uses to access
     * socket metadata and downstream (host) buffer addresses.
     *
     * All ranks sharing the mesh must construct the socket to reserve device buffers together.
     * Shared meshes support worker-core endpoints only; claimed service cores are rejected on every rank.
     * Only the rank owning sender_core maps host memory and may read or export the socket.
     * Non-owning ranks may set the page size and query configuration; barrier() is a no-op.
     * Host I/O on a non-owning rank throws. Descriptor connectors retain host I/O access.
     *
     * @param mesh_device The mesh device containing the sender core.
     * @param sender_core The source core coordinate (device + core) that sends data.
     * @param fifo_size Size of the circular FIFO buffer in bytes. Must be PCIe-aligned.
     * @param scope CrossProcess (FIFO sharable across processes) or InProcess (process-private); defaults to
     * CrossProcess.
     *
     * @throws TT_FATAL if pinned memory allocation fails or addresses are invalid.
     */
    D2HSocket(
        const std::shared_ptr<MeshDevice>& mesh_device,
        const MeshCoreCoord& sender_core,
        uint32_t fifo_size,
        ProcessScope scope = ProcessScope::CrossProcess);

    /**
     * @brief Identifies an L1 region on the sender core that the caller has already
     *        reserved for the socket's configuration buffer.
     *
     * Used by callers that own their sender core's L1 layout (e.g. the real-time
     * profiler, which carves its config out of dispatch L1 on the reserved
     * profiler tensix). The region must be at least
     * D2HSocket::required_config_buffer_size(l1_alignment) bytes, L1-aligned, and live for
     * the lifetime of the socket.
     *
     * For any sender_core_type but TENSIX, `sender_core.core_coord` is the core's
     * physical NoC coordinate (such cores have no logical grid).
     */
    struct ExternalConfigBuffer {
        uint32_t address;  // L1 address on the sender core
        HalProgrammableCoreType sender_core_type = HalProgrammableCoreType::TENSIX;
    };

    /**
     * @brief Minimum size in bytes that an ExternalConfigBuffer region must have.
     *
     * Equals sender_socket_md + bytes_acked + sender_downstream_encoding, each
     * rounded up to L1_ALIGNMENT. Callers carving their own L1 region for the
     * socket's configuration buffer should use this to size that region (or
     * static_assert their own constant against it).
     */
    static uint32_t required_config_buffer_size(uint32_t l1_alignment);

    /**
     * Whether this host can use the hugepage D2H fallback (taken when the device lacks
     * 64-bit PCIe addressing and the host has no IOMMU). The fallback relies on x86
     * cache-line flush instructions, so it is only available on x86 hosts.
     */
    static bool hugepage_fallback_supported_on_host();

    /**
     * @brief Constructs a D2HSocket using a caller-provided config buffer address.
     *
     * Skips the user-space MeshBuffer allocation that the standard constructor
     * performs and writes the socket metadata directly to `external_config.address`
     * on the sender core. Intended for callers that need their sender-core L1 to
     * be off-allocator (e.g. cores not present in the L1 bank table).
     *
     * The metadata is written directly, not through a command queue, so earlier writes
     * into the region must complete before construction.
     *
     * Construction is not collective. Only the rank owning sender_core sets up the host
     * side; on other ranks the socket behaves as a non-owning standard socket.
     */
    D2HSocket(
        const std::shared_ptr<MeshDevice>& mesh_device,
        const MeshCoreCoord& sender_core,
        uint32_t fifo_size,
        ExternalConfigBuffer external_config,
        ProcessScope scope = ProcessScope::CrossProcess);

    /**
     * @brief Constructs a D2HSocket for a Tensix sender whose config buffer sits inside an L1 buffer the caller
     *        allocated.
     *
     * Behaves as the ExternalConfigBuffer constructor, with the config buffer at `l1_offset` of `l1_buffer` on
     * sender_core: required_config_buffer_size() bytes there. One buffer can hold sockets on several chips of the
     * mesh, and sockets of either direction side by side on one core at different offsets.
     *
     * `l1_buffer` must be a sharded L1 buffer of `mesh_device` with a shard on sender_core's core, allocated in
     * lockstep or per core; the socket uses its address on sender_core's chip. The socket does not own the buffer: it
     * must stay allocated while the socket or any connector attached to it lives.
     *
     * Construction is not collective, as with ExternalConfigBuffer. Only the rank owning sender_core sets up the host
     * side and resolves the buffer's address on that chip; another rank's socket reports the buffer's address on the
     * first chip that rank drives.
     *
     * @param mesh_device The mesh device containing the sender core; `l1_buffer`'s device.
     * @param sender_core The Tensix core (device + logical core) that sends data.
     * @param fifo_size Size of the circular FIFO buffer in bytes. Must be PCIe-aligned.
     * @param l1_buffer The caller's L1 buffer.
     * @param l1_offset L1-aligned offset of the config buffer in `l1_buffer`'s shard on sender_core.
     * @param scope CrossProcess or InProcess, as for the standard constructor.
     */
    D2HSocket(
        MeshDevice& mesh_device,
        const MeshCoreCoord& sender_core,
        uint32_t fifo_size,
        const MeshBuffer& l1_buffer,
        uint32_t l1_offset = 0,
        ProcessScope scope = ProcessScope::CrossProcess);

    /**
     * @brief Constructs a D2HSocket with an L2CPU sender.
     *
     * Behaves as the standard constructor, with an L2CPU tile as the sender.
     * L2CPU LIM has no allocator in tt-metal, so the config buffer address is
     * caller-supplied rather than allocated here.
     *
     * @param mesh_device The mesh device containing the sender L2CPU.
     * @param sender_l2cpu The sending L2CPU tile. @c core_coord must be the TRANSLATED NOC
     *                     coord of an L2CPU tile on the target device.
     * @param fifo_size Size of the circular FIFO buffer in bytes. Must be PCIe-aligned.
     * @param config_buffer_address LIM address on the sender L2CPU for the socket metadata.
     *                              Must be L1-aligned, at least required_config_buffer_size(l1_alignment)
     *                              bytes, and within the L2CPU's IoWindow.
     */
    D2HSocket(
        MeshDevice& mesh_device, const MeshCoreCoord& sender_l2cpu, uint32_t fifo_size, uint32_t config_buffer_address);

    /**
     * @brief Connects to an existing D2HSocket from another process.
     *
     * Waits for the flatbuffer descriptor exported by the owner, opens the named
     * shared memory, and sets up PCIe write access to the device core via
     * PCIeCoreWriter (bypasses MetalContext). The returned socket is fully
     * functional for read() and barrier() operations.
     *
     * @param socket_id The identifier used when the owner called export_descriptor().
     * @param timeout_ms Max time to wait for the descriptor file (default 10s).
     * @return A connected D2HSocket ready for data transfer.
     */
    static std::unique_ptr<D2HSocket> connect(
        const std::string& socket_id, std::optional<uint32_t> timeout_ms = std::nullopt);

    /**
     * @brief Attaches to an existing D2HSocket from an in-memory descriptor.
     *
     * Used by D2HStreamService::connect to attach every per-coord socket from
     * the embedded service descriptor without a separate file read per socket.
     */
    static std::unique_ptr<D2HSocket> connect_from_descriptor(const HDSocketDescriptor& desc);

    /**
     * @brief Populates an HDSocketDescriptor from the owner-side socket state.
     *
     * Used by D2HStreamService::export_descriptor to embed socket descriptors
     * inline in the service descriptor.
     */
    HDSocketDescriptor populate_descriptor() const;

    /**
     * @brief Exports a descriptor file for cross-process socket attachment.
     *
     * Writes a flatbuffer binary to /dev/shm/ containing all metadata needed for
     * a remote process to connect: shared memory name, buffer layout, device
     * addresses, pre-resolved core coordinates, and PCIe alignment.
     *
     * @param socket_id A user-provided identifier used in the descriptor filename.
     * @return The full path to the written descriptor file.
     */
    std::string export_descriptor(const std::string& socket_id);

    /**
     * @brief Destroys the D2HSocket.
     *
     * Releases pinned memory mappings before freeing the underlying host buffers.
     * This ensures the DMA mappings are properly cleaned up to avoid "File exists"
     * errors when re-pinning memory at the same virtual address.
     * Owner: waits for device acknowledgement, unpins memory, unlinks shared memory,
     * removes descriptor file.
     * Connector: unmaps shared memory via NamedShm destructor.
     */
    ~D2HSocket() noexcept;

    /**
     * @brief Returns the currently configured page size.
     *
     * @return The page size in bytes, or 0 if not yet set.
     */
    uint32_t get_page_size() const { return page_size_; }

    /**
     * @brief Returns the current size of the FIFO in bytes.
     *
     * @return The current size of the FIFO in bytes.
     */
    uint32_t get_fifo_curr_size() const { return fifo_curr_size_; }

    /**
     * @brief Returns the L1 address of the socket configuration buffer on the device.
     *
     * This address should be passed to the device kernel (typically as a compile-time
     * argument) so it can call `create_sender_socket_interface()` to access socket metadata.
     *
     * @return The L1 address of the configuration buffer.
     */
    uint32_t get_config_buffer_address() const { return config_buffer_address_; }

    /**
     * @brief Sets the page size for subsequent read operations.
     *
     * The page size determines the granularity of data transfers. Must be PCIe-aligned
     * and less than or equal to the FIFO size. The read pointer is aligned to the new
     * page size boundary.
     *
     * If alignment causes the read pointer to wrap, this function waits for the device
     * to send enough data to cover the alignment adjustment before returning.
     *
     * @param page_size Page size in bytes. Must be PCIe-aligned.
     *
     * @throws TT_FATAL if page_size is not PCIe-aligned or exceeds FIFO size.
     */
    void set_page_size(uint32_t page_size);

    /**
     * @brief Non-blocking check for available data.
     *
     * Returns true if at least one page of data is available in the FIFO
     * without blocking. Useful for poll-based readers that need to check
     * a shutdown flag between iterations.
     *
     * @param num_bytes_to_check Optional number of bytes to check. If not provided, the default page size is used.
     * @return true if at least the requested number of bytes can be read immediately.
     *
     * @throws TT_FATAL if page_size has not been set.
     */
    bool has_data(std::optional<uint32_t> num_bytes_to_check = std::nullopt);

    /**
     * @brief Reads data pages from the socket FIFO.
     *
     * Blocks until the requested number of pages are available in the FIFO.
     * Copies data from the pinned host buffer to the provided destination buffer.
     * Optionally notifies the device that buffer space has been freed.
     *
     * @param data Pointer to the destination buffer. Must have space for
     *             `num_pages * page_size` bytes.
     * @param num_pages Number of pages to read.
     * @param notify_sender If true (default), updates `bytes_acked` on the device
     *                      to signal that buffer space is available. Set to false
     *                      if batching multiple reads before acknowledging.
     *
     * @throws TT_FATAL if page_size has not been set or num_pages exceeds FIFO capacity.
     */
    void read(void* data, uint32_t num_pages, bool notify_sender = true);

    /**
     * @brief Consumes `num_pages` from the read position; with `notify_sender`, also returns their space to the
     *        device. read() is a copy followed by pop().
     */
    void pop(uint32_t num_pages, bool notify_sender = true);

    /**
     * @brief Blocks until all sent data has been acknowledged.
     *
     * Waits until `bytes_acked` equals `bytes_sent`, indicating the host has
     * consumed all data sent by the device.
     *
     * @param timeout_ms Optional timeout in milliseconds. If specified, the function will throw an exception if the
     * barrier is not met within the timeout.
     */
    void barrier(std::optional<uint32_t> timeout_ms = std::nullopt);

    /**
     * @brief Non-blocking query for the number of pages currently available in the FIFO.
     *
     * @return The number of complete pages that can be read immediately.
     *
     * @throws TT_FATAL if page_size has not been set.
     */
    uint32_t pages_available();

    /**
     * @brief The device's bytes_sent word as it stands now: a monotonic 32-bit count of every byte it has pushed.
     *        Safe to call from any thread.
     */
    uint32_t bytes_sent() const;

    /**
     * @brief The FIFO's data region in host memory, for a reader that decodes pages in place instead of read():
     *        byte N of the stream lives at offset N mod fifo_size. Only the pinned, cache-coherent backing supports
     *        this; the hugepage fallback fatals.
     */
    std::span<std::byte> host_fifo() const;

    /**
     * @brief Discards any currently-available pages WITHOUT reading the data
     *        region.  Rebases the host's bytes_acked counter to the current
     *        bytes_sent value (and notifies the device), which is the correct
     *        operation when the host wants to ignore any pending bytes — e.g.
     *        before initiating a sync handshake.
     *
     * Unlike a sequence of `read()` calls, this does NOT touch the data
     * region (which on Wormhole/Blackhole is mapped through PCIe and may
     * contain undefined values from a prior device run or stale shmem
     * counters).
     *
     * @return The number of pages that were discarded (0 if there was nothing
     *         pending).
     *
     * @throws TT_FATAL if page_size has not been set.
     */
    uint32_t discard_pending_pages();

    std::vector<MeshCoreCoord> get_active_cores() const;

    MeshDevice* get_mesh_device() const;

    /**
     * @brief Returns whether the prior connector process shut down cleanly.
     *
     * On the owner side this is always true (no prior connector existed). On a
     * connector created via connect(), this reflects the clean_shutdown flag
     * left in SHM by the previous process: true if it ran its destructor, false
     * if it exited via crash, _exit, or kill. Useful for warning the operator
     * or deciding whether to call discard_pending_pages() to drop stale data.
     */
    bool had_clean_prior_shutdown() const { return prior_clean_shutdown_; }

    D2HSocket(const D2HSocket&) = delete;
    D2HSocket& operator=(const D2HSocket&) = delete;

private:
    D2HSocket() = default;

    // Mock owner only: redirect the device-produced counter to a host-side stand-in.
    void enable_mock_flow_control(const MeshDevice& mesh_device);

    // Release a blocked mock wait without advertising persistent availability.
    void simulate_device_sent(uint32_t num_bytes) { mock_bytes_sent_ = bytes_acked_ + num_bytes; }

    struct PinnedBufferInfo {
        uint32_t pcie_xy_enc = 0;
        uint32_t addr_lo = 0;
        uint32_t addr_hi = 0;
    };

    PinnedBufferInfo init_host_buffer(
        const std::shared_ptr<MeshDevice>& mesh_device,
        const MeshCoordinateRangeSet& device_range,
        uint32_t pcie_alignment,
        const std::string& shm_name);
    PinnedBufferInfo init_host_buffer_hugepage(const std::shared_ptr<MeshDevice>& mesh_device);
    void init_config_buffer(const std::shared_ptr<MeshDevice>& mesh_device);
    void write_socket_metadata(
        const std::shared_ptr<MeshDevice>& mesh_device,
        const PinnedBufferInfo& data_info,
        const PinnedBufferInfo& bytes_sent_info) const;
    void init_sender_tlb(const std::shared_ptr<MeshDevice>& mesh_device);
    CoreCoord sender_virtual_core(const MeshDevice& mesh_device, ChipId device_id) const;

    void wait_for_bytes(uint32_t num_bytes);
    void read_available(void* data, uint32_t num_bytes, bool notify_sender);
    void pop_bytes(uint32_t num_bytes);
    void notify_sender();

    // Non-blocking read. Returns false if the FIFO does not currently contain `num_pages`.
    // Accessible only via tt::tt_metal::experimental::detail::try_read.
    bool try_read_impl(void* data, uint32_t num_pages, bool notify_sender);

    friend struct tt::tt_metal::experimental::detail::D2HSocketTryReadAccess;
    friend struct tt::tt_metal::experimental::detail::D2HSocketEndpointAccess;

    // Shared host-side init: pins host memory (or hugepage fallback), writes socket metadata
    // into `config_buffer_address_`, and configures the sender-side TLB. The caller must
    // populate `config_buffer_address_` (and own the backing L1 reservation) first.
    void init_common(const std::shared_ptr<MeshDevice>& mesh_device);

    // Owned only by the standard ctor. The external-config ctor leaves this null
    // and points `config_buffer_address_` at caller-owned L1.
    // In HYBRID allocator mode it is a per-core buffer on the sender core, and it is also null on
    // a rank that does not drive the sender device.
    std::shared_ptr<MeshBuffer> config_buffer_ = nullptr;
    MeshCoreCoord sender_core_;
    uint32_t fifo_size_ = 0;
    uint32_t page_size_ = 0;
    uint32_t bytes_acked_ = 0;
    uint32_t bytes_sent_ = 0;
    uint32_t read_ptr_ = 0;
    uint32_t fifo_curr_size_ = 0;
    uint32_t config_buffer_address_ = 0;
    HalProgrammableCoreType sender_core_type_ = HalProgrammableCoreType::TENSIX;
    uint32_t pcie_alignment_ = 0;
    uint32_t bytes_acked_device_offset_ = 0;
    std::unique_ptr<tt::umd::IoWindow> sender_core_window_;
    std::shared_ptr<tt::tt_metal::experimental::PinnedMemory> pinned_memory_ = nullptr;
    std::shared_ptr<uint32_t[]> host_buffer_ = nullptr;
    uint32_t* bytes_sent_ptr_ = nullptr;
    // Host-side device-counter stand-in and its activation flag for mock.
    uint32_t mock_bytes_sent_ = 0;
    bool mock_flow_control_enabled_ = false;
    std::function<void(void*, uint32_t, uint64_t)> pcie_writer_ = nullptr;
    std::unique_ptr<NamedShm> shm_;
    ProcessScope process_scope_ = ProcessScope::CrossProcess;
    std::unique_ptr<PCIeCoreWriter> pcie_writer_instance_;
    MeshDevice* mesh_device_ = nullptr;
    // Resolved once at construction so I/O never reads the mesh view; see validate_host_socket_access.
    bool rank_owns_endpoint_ = true;
    bool is_owner_ = true;
    std::string descriptor_path_;
    bool exported_ = false;
    HDSocketConnectorState* connector_state_ = nullptr;
    uint32_t connector_state_offset_ = 0;
    bool prior_clean_shutdown_ = true;

    bool using_hugepage_ = false;
    uint32_t* hugepage_data_host_ptr_ = nullptr;
    volatile uint32_t* hugepage_bytes_sent_host_ptr_ = nullptr;

    std::optional<DeviceAddr> svc_config_l1_addr_;

    // True when the sender is an L2CPU tile. Selects the L2CPU code paths in
    // init_sender_tlb() / write_socket_metadata() and blocks descriptor export.
    bool is_l2cpu_ = false;
};

}  // namespace tt::tt_metal::distributed
