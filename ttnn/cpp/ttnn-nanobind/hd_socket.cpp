// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "hd_socket.hpp"

#include <cstdint>
#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/string.h>

#include <tt-metalium/experimental/sockets/h2d_socket.hpp>
#include <tt-metalium/experimental/sockets/d2h_socket.hpp>
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/host_buffer/functions.hpp"

namespace ttnn::hd_socket {

void py_module_types(nb::module_& mod) {
    nb::enum_<tt::tt_metal::distributed::H2DMode>(mod, "H2DMode")
        .value(
            "HOST_PUSH",
            tt::tt_metal::distributed::H2DMode::HOST_PUSH,
            "Host pushes data to device via UMD TLB writes.")
        .value(
            "DEVICE_PULL",
            tt::tt_metal::distributed::H2DMode::DEVICE_PULL,
            "Device pulls data from pinned host memory via PCIe NOC reads.");

    nb::class_<tt::tt_metal::distributed::H2DSocket>(mod, "H2DSocket")
        .def(
            nb::init<
                const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>&,
                const tt::tt_metal::distributed::MeshCoreCoord&,
                tt::tt_metal::BufferType,
                uint32_t,
                tt::tt_metal::distributed::H2DMode>(),
            nb::arg("mesh_device"),
            nb::arg("recv_core"),
            nb::arg("buffer_type"),
            nb::arg("fifo_size"),
            nb::arg("h2d_mode"),
            R"doc(
                Construct an H2DSocket for streaming data from host to a device core.

                Args:
                    mesh_device (MeshDevice): The mesh device containing the target core.
                    recv_core (MeshCoreCoord): The target core coordinate to receive data.
                    buffer_type (BufferType): Memory type for the device-side FIFO buffer (L1 or DRAM).
                    fifo_size (int): Size of the circular FIFO buffer in bytes. Must be PCIe-aligned.
                    h2d_mode (H2DMode): Transfer mode: HOST_PUSH or DEVICE_PULL.
            )doc")
        .def(
            nb::init<
                tt::tt_metal::distributed::MeshDevice&,
                const tt::tt_metal::distributed::MeshCoreCoord&,
                uint32_t,
                uint32_t,
                uint32_t,
                tt::tt_metal::distributed::H2DMode>(),
            nb::arg("mesh_device"),
            nb::arg("recv_l2cpu"),
            nb::arg("fifo_size"),
            nb::arg("config_buffer_address"),
            nb::arg("data_fifo_address"),
            nb::arg("h2d_mode") = tt::tt_metal::distributed::H2DMode::HOST_PUSH,
            R"doc(
                Construct an H2DSocket targeting an L2CPU receiver.

                Behaves as the standard constructor, with an L2CPU tile as the receiver.
                L2CPU LIM has no allocator in tt-metal, so the config buffer and data FIFO
                addresses are caller-supplied rather than allocated here.

                Args:
                    mesh_device (MeshDevice): Mesh containing the receiver L2CPU.
                    recv_l2cpu (MeshCoreCoord): The receiving L2CPU tile. ``core_coord`` must
                        be the TRANSLATED NOC coord of an L2CPU tile on the target device.
                    fifo_size (int): Size of the circular FIFO buffer in bytes. Must be
                        PCIe-aligned.
                    config_buffer_address (int): LIM address for the socket metadata.
                    data_fifo_address (int): LIM address for the data FIFO. In HOST_PUSH this
                        is the ring itself and must fit with fifo_size inside the L2CPU's
                        IoWindow; in DEVICE_PULL the ring lives in pinned host memory
                        and this is the base the device computes ring offsets against.
                    h2d_mode (H2DMode, optional): Transfer mode. Defaults to ``HOST_PUSH``.
            )doc")
        .def(
            "__init__",
            [](tt::tt_metal::distributed::H2DSocket* self,
               tt::tt_metal::distributed::MeshDevice& mesh_device,
               const tt::tt_metal::distributed::MeshCoreCoord& recv_core,
               uint32_t fifo_size,
               const ttnn::Tensor& l1_tensor,
               uint32_t l1_offset,
               tt::tt_metal::distributed::H2DMode h2d_mode) {
                new (self) tt::tt_metal::distributed::H2DSocket(
                    mesh_device, recv_core, fifo_size, l1_tensor.mesh_buffer(), l1_offset, h2d_mode);
            },
            nb::arg("mesh_device"),
            nb::arg("recv_core"),
            nb::arg("fifo_size"),
            nb::arg("l1_tensor"),
            nb::arg("l1_offset") = 0,
            nb::arg("h2d_mode") = tt::tt_metal::distributed::H2DMode::HOST_PUSH,
            // The socket keeps the tensor, and so its L1, alive.
            nb::keep_alive<1, 5>(),
            R"doc(
                Construct an H2DSocket for a Tensix receiver inside a device tensor's L1.

                Behaves as the standard constructor, except that the socket takes
                ``H2DSocket.required_l1_size(mesh_device, fifo_size, h2d_mode)`` bytes at ``l1_offset`` of the
                tensor's shard on recv_core: its config buffer at the start and, in HOST_PUSH, its data FIFO at the
                next PCIe-aligned address. Nothing is allocated on the device, so one tensor can hold sockets on
                several chips of the mesh, and sockets of either direction side by side on one core at different
                offsets.

                ``l1_tensor`` must be a sharded L1 tensor on ``mesh_device`` with a shard on recv_core's core,
                allocated in lockstep or per core; ``ttnn.allocate_tensor_on_device`` with a one-core
                ``HEIGHT_SHARDED`` L1 memory config reserves one. The socket holds the tensor; do not deallocate it
                while the socket or any connector attached to it lives.

                The metadata is written directly, not through a command queue, so earlier writes into the tensor
                must complete first: allocate it unwritten, or synchronize the device after writing it.

                All ranks sharing the mesh must construct the socket. Only the rank owning recv_core may write or
                export it. recv_core must be a worker core, not a claimed service core.

                Args:
                    mesh_device (MeshDevice): The mesh device containing the target core.
                    recv_core (MeshCoreCoord): The Tensix core that receives data.
                    fifo_size (int): Size of the circular FIFO buffer in bytes. Must be non-zero and PCIe-aligned.
                    l1_tensor (ttnn.Tensor): The tensor whose L1 holds the socket.
                    l1_offset (int, optional): L1-aligned offset of the socket's region in the tensor's shard.
                        Defaults to 0.
                    h2d_mode (H2DMode, optional): Transfer mode. Defaults to ``HOST_PUSH``.
            )doc")
        .def_static(
            "required_l1_size",
            &tt::tt_metal::distributed::H2DSocket::required_l1_size,
            nb::arg("mesh_device"),
            nb::arg("fifo_size"),
            nb::arg("h2d_mode") = tt::tt_metal::distributed::H2DMode::HOST_PUSH,
            "Bytes an H2DSocket takes in a tensor's L1 shard: the config buffer, then in HOST_PUSH one PCIe "
            "alignment of slack and the FIFO.")
        .def(
            "get_page_size",
            &tt::tt_metal::distributed::H2DSocket::get_page_size,
            R"doc(
                Returns the currently configured page size.
            )doc")
        .def(
            "get_config_buffer_address",
            &tt::tt_metal::distributed::H2DSocket::get_config_buffer_address,
            R"doc(
                Returns the L1 address of the socket configuration buffer on the device.
                This address is passed to the device kernel to access socket metadata.
            )doc")
        .def(
            "set_page_size",
            &tt::tt_metal::distributed::H2DSocket::set_page_size,
            nb::arg("page_size"),
            R"doc(
                Sets the page size for subsequent write operations.

                Args:
                    page_size (int): Page size in bytes. Must be PCIe-aligned.
            )doc")
        .def(
            "write",
            &tt::tt_metal::distributed::H2DSocket::write,
            nb::arg("data"),
            nb::arg("num_pages"),
            nb::call_guard<nb::gil_scoped_release>(),
            R"doc(
                Writes data pages to the socket FIFO.

                Blocks if the FIFO does not have enough space, waiting for the device to
                acknowledge previously written data.

                Args:
                    data (int): Pointer to the source data buffer (as an integer address).
                    num_pages (int): Number of pages to write.
            )doc")
        .def(
            "write_tensor",
            [](tt::tt_metal::distributed::H2DSocket& self, ttnn::Tensor& tensor) {
                TT_FATAL(
                    tensor.storage_type() == ttnn::StorageType::HOST,
                    "write_tensor: tensor must be on host (HostStorage)");

                auto host_buffer = tt::tt_metal::host_buffer::get_host_buffer(tensor);
                auto data_span = host_buffer.view_bytes();
                uint32_t page_size = self.get_page_size();
                TT_FATAL(page_size > 0, "write_tensor: page_size must be set before calling write_tensor");
                TT_FATAL(
                    data_span.size() % page_size == 0,
                    "write_tensor: tensor data size ({}) is not a multiple of page_size ({})",
                    data_span.size(),
                    page_size);
                uint32_t num_writes = data_span.size() / page_size;
                nb::gil_scoped_release release;
                for (uint32_t i = 0; i < num_writes; i++) {
                    self.write(data_span.data() + (i * page_size), 1);
                }
            },
            nb::arg("tensor"),
            R"doc(
                Writes a host tensor's data to the socket FIFO.

                The tensor must be on host (HostStorage). The page size must be set
                via set_page_size() before calling this method. The tensor's data size
                must be an exact multiple of the page size.

                Args:
                    tensor (Tensor): A host-resident tensor whose data will be written to the socket.
            )doc")
        .def(
            "write_tensor",
            [](tt::tt_metal::distributed::H2DSocket& self,
               const nb::ndarray<nb::pytorch, nb::c_contig, nb::device::cpu>& tensor) {
                uint32_t page_size = self.get_page_size();
                TT_FATAL(page_size > 0, "write_tensor: page_size must be set before calling write_tensor");
                size_t nbytes = tensor.nbytes();
                TT_FATAL(
                    nbytes % page_size == 0,
                    "write_tensor: tensor data size ({}) is not a multiple of page_size ({})",
                    nbytes,
                    page_size);
                auto* base = static_cast<std::byte*>(const_cast<void*>(tensor.data()));
                uint32_t num_writes = nbytes / page_size;
                nb::gil_scoped_release release;
                for (uint32_t i = 0; i < num_writes; i++) {
                    self.write(base + (i * page_size), 1);
                }
            },
            nb::arg("tensor"),
            R"doc(
                Writes a (CPU) torch tensor's data to the socket FIFO.

                The torch tensor must reside in CPU memory and be C-contiguous. The page
                size must be set via set_page_size() before calling this method. The
                tensor's total data size in bytes must be an exact multiple of the page
                size.

                Args:
                    tensor (torch.Tensor): A CPU, contiguous torch tensor whose data will be
                        written to the socket.
            )doc")
        .def(
            "barrier",
            &tt::tt_metal::distributed::H2DSocket::barrier,
            nb::arg("timeout_ms") = nb::none(),
            nb::call_guard<nb::gil_scoped_release>(),
            R"doc(
                Blocks until the device has acknowledged all written data.

                Args:
                    timeout_ms (int, optional): Timeout in milliseconds. Throws if not met within timeout.
            )doc")
        .def(
            "get_active_cores",
            &tt::tt_metal::distributed::H2DSocket::get_active_cores,
            R"doc(
                Returns the list of active MeshCoreCoords used by this socket.

                Returns:
                    List[MeshCoreCoord]: The active core coordinates.
            )doc")
        .def(
            "get_mesh_device",
            &tt::tt_metal::distributed::H2DSocket::get_mesh_device,
            R"doc(
                Returns the MeshDevice associated with this socket.

                Returns:
                    MeshDevice: The mesh device this socket is bound to.
            )doc")
        .def(
            "get_h2d_mode",
            &tt::tt_metal::distributed::H2DSocket::get_h2d_mode,
            R"doc(
                Returns the H2D transfer mode of this socket.

                Returns:
                    H2DMode: The transfer mode (HOST_PUSH or DEVICE_PULL).
            )doc")
        .def(
            "export_descriptor",
            &tt::tt_metal::distributed::H2DSocket::export_descriptor,
            nb::arg("socket_id"),
            R"doc(
                Exports a descriptor file for cross-process socket attachment.

                Args:
                    socket_id (str): A user-provided identifier used in the descriptor filename.

                Returns:
                    str: Full filesystem path to the exported descriptor file, typically
                    ``/dev/shm/tt_h2d_<socket_id>.bin``.
            )doc")
        .def_static(
            "connect",
            &tt::tt_metal::distributed::H2DSocket::connect,
            nb::arg("socket_id"),
            nb::arg("timeout_ms") = nb::none(),
            nb::call_guard<nb::gil_scoped_release>(),
            R"doc(
                Connects to an existing H2DSocket from another process.
            )doc");

    nb::class_<tt::tt_metal::distributed::D2HSocket>(mod, "D2HSocket")
        .def(
            "has_data",
            [](tt::tt_metal::distributed::D2HSocket& self) { return self.has_data(); },
            "Whether the host-side FIFO holds at least one unread page.")
        .def(
            "__init__",
            [](tt::tt_metal::distributed::D2HSocket* self,
               const std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& mesh_device,
               const tt::tt_metal::distributed::MeshCoreCoord& sender_core,
               uint32_t fifo_size,
               bool in_process) {
                using ProcessScope = tt::tt_metal::distributed::D2HSocket::ProcessScope;
                new (self) tt::tt_metal::distributed::D2HSocket(
                    mesh_device,
                    sender_core,
                    fifo_size,
                    in_process ? ProcessScope::InProcess : ProcessScope::CrossProcess);
            },
            nb::arg("mesh_device"),
            nb::arg("sender_core"),
            nb::arg("fifo_size"),
            nb::kw_only(),
            nb::arg("in_process") = false,
            R"doc(
                Construct a D2HSocket for streaming data from a device core to host.

                Args:
                    mesh_device (MeshDevice): The mesh device containing the sender core.
                    sender_core (MeshCoreCoord): The source core coordinate that sends data.
                    fifo_size (int): Size of the circular FIFO buffer in bytes. Must be PCIe-aligned.
                    in_process (bool): Back the FIFO with process-private memory instead of named shared
                        memory; no other process can connect to the socket.
            )doc")
        .def(
            nb::init<
                tt::tt_metal::distributed::MeshDevice&,
                const tt::tt_metal::distributed::MeshCoreCoord&,
                uint32_t,
                uint32_t>(),
            nb::arg("mesh_device"),
            nb::arg("sender_l2cpu"),
            nb::arg("fifo_size"),
            nb::arg("config_buffer_address"),
            R"doc(
                Construct a D2HSocket with an L2CPU sender.

                Behaves as the standard constructor, with an L2CPU tile as the sender.
                L2CPU LIM has no allocator in tt-metal, so the config buffer address is
                caller-supplied rather than allocated here.

                Args:
                    mesh_device (MeshDevice): Mesh containing the sender L2CPU.
                    sender_l2cpu (MeshCoreCoord): The sending L2CPU tile. ``core_coord`` must
                        be the TRANSLATED NOC coord of an L2CPU tile on the target device.
                    fifo_size (int): Size of the circular FIFO buffer in bytes. Must be
                        PCIe-aligned.
                    config_buffer_address (int): LIM address for the socket metadata.
            )doc")
        .def(
            "__init__",
            [](tt::tt_metal::distributed::D2HSocket* self,
               tt::tt_metal::distributed::MeshDevice& mesh_device,
               const tt::tt_metal::distributed::MeshCoreCoord& sender_core,
               uint32_t fifo_size,
               const ttnn::Tensor& l1_tensor,
               uint32_t l1_offset) {
                new (self) tt::tt_metal::distributed::D2HSocket(
                    mesh_device, sender_core, fifo_size, l1_tensor.mesh_buffer(), l1_offset);
            },
            nb::arg("mesh_device"),
            nb::arg("sender_core"),
            nb::arg("fifo_size"),
            nb::arg("l1_tensor"),
            nb::arg("l1_offset") = 0,
            // The socket keeps the tensor, and so its L1, alive.
            nb::keep_alive<1, 5>(),
            R"doc(
                Construct a D2HSocket for a Tensix sender whose config buffer sits inside a device tensor's L1.

                Behaves as the standard constructor, except that the config buffer takes
                ``D2HSocket.required_config_buffer_size(ttnn.get_l1_alignment())`` bytes at ``l1_offset`` of the
                tensor's shard on sender_core, so nothing is allocated on the device. One tensor can hold sockets on
                several chips of the mesh, and sockets of either direction side by side on one core at different
                offsets.

                ``l1_tensor`` must be a sharded L1 tensor on ``mesh_device`` with a shard on sender_core's core,
                allocated in lockstep or per core. The socket holds the tensor; do not deallocate it while the socket
                lives.

                The metadata is written directly, not through a command queue, so earlier writes into the tensor
                must complete first: allocate it unwritten, or synchronize the device after writing it.

                Construction is not collective. Only the rank owning sender_core sets up the host side; on other
                ranks the socket behaves as a non-owning socket.

                Args:
                    mesh_device (MeshDevice): The mesh device containing the sender core.
                    sender_core (MeshCoreCoord): The Tensix core that sends data.
                    fifo_size (int): Size of the circular FIFO buffer in bytes. Must be PCIe-aligned.
                    l1_tensor (ttnn.Tensor): The tensor whose L1 holds the config buffer.
                    l1_offset (int, optional): L1-aligned offset of the config buffer in the tensor's shard.
                        Defaults to 0.
            )doc")
        .def_static(
            "required_config_buffer_size",
            &tt::tt_metal::distributed::D2HSocket::required_config_buffer_size,
            nb::arg("l1_alignment"),
            "Bytes a D2HSocket's config buffer takes in a tensor's L1 shard.")
        .def(
            "get_page_size",
            &tt::tt_metal::distributed::D2HSocket::get_page_size,
            R"doc(
                Returns the currently configured page size.
            )doc")
        .def(
            "get_config_buffer_address",
            &tt::tt_metal::distributed::D2HSocket::get_config_buffer_address,
            R"doc(
                Returns the L1 address of the socket configuration buffer on the device.
                This address should be passed to the device kernel so it can create a
                sender socket interface.
            )doc")
        .def(
            "set_page_size",
            &tt::tt_metal::distributed::D2HSocket::set_page_size,
            nb::arg("page_size"),
            R"doc(
                Sets the page size for subsequent read operations.

                Args:
                    page_size (int): Page size in bytes. Must be PCIe-aligned.
            )doc")
        .def(
            "read",
            &tt::tt_metal::distributed::D2HSocket::read,
            nb::arg("data"),
            nb::arg("num_pages"),
            nb::arg("notify_sender") = true,
            nb::call_guard<nb::gil_scoped_release>(),
            R"doc(
                Reads data pages from the socket FIFO.

                Blocks until the requested number of pages are available.

                Args:
                    data (int): Pointer to the destination buffer (as an integer address).
                    num_pages (int): Number of pages to read.
                    notify_sender (bool): If True, updates bytes_acked on the device to signal
                                          that buffer space is available. Default: True.
            )doc")
        .def(
            "read_tensor",
            [](tt::tt_metal::distributed::D2HSocket& self, ttnn::Tensor& tensor, bool notify_sender) {
                TT_FATAL(
                    tensor.storage_type() == ttnn::StorageType::HOST,
                    "read_tensor: tensor must be on host (HostStorage)");

                auto host_buffer = tt::tt_metal::host_buffer::get_host_buffer(tensor);
                auto data_span = host_buffer.view_bytes();
                uint32_t page_size = self.get_page_size();
                TT_FATAL(page_size > 0, "read_tensor: page_size must be set before calling read_tensor");
                TT_FATAL(
                    data_span.size() % page_size == 0,
                    "read_tensor: tensor data size ({}) is not a multiple of page_size ({})",
                    data_span.size(),
                    page_size);
                uint32_t num_pages = data_span.size() / page_size;
                int32_t remaining_bytes_to_read = num_pages * page_size;
                uint32_t bytes_read = 0;
                {
                    nb::gil_scoped_release release;
                    while (remaining_bytes_to_read > 0) {
                        uint32_t num_pages_to_read = 1;
                        self.read(
                            reinterpret_cast<void*>(((uintptr_t)data_span.data()) + bytes_read),
                            num_pages_to_read,
                            notify_sender);
                        bytes_read += num_pages_to_read * page_size;
                        remaining_bytes_to_read -= num_pages_to_read * page_size;
                    }
                }
            },
            nb::arg("tensor"),
            nb::arg("notify_sender") = true,
            R"doc(
                Reads data from the socket FIFO into a host tensor.

                The tensor must be on host (HostStorage) and pre-allocated with the
                correct size. The page size must be set via set_page_size() before
                calling this method. The tensor's data size must be an exact multiple
                of the page size.

                Args:
                    tensor (Tensor): A pre-allocated host-resident tensor to read data into.
                    notify_sender (bool): If True, updates bytes_acked on the device to signal
                                          that buffer space is available. Default: True.
            )doc")
        .def(
            "read_tensor",
            [](tt::tt_metal::distributed::D2HSocket& self,
               const nb::ndarray<nb::pytorch, nb::c_contig, nb::device::cpu>& tensor,
               bool notify_sender) {
                uint32_t page_size = self.get_page_size();
                TT_FATAL(page_size > 0, "read_tensor: page_size must be set before calling read_tensor");
                size_t nbytes = tensor.nbytes();
                TT_FATAL(
                    nbytes % page_size == 0,
                    "read_tensor: tensor data size ({}) is not a multiple of page_size ({})",
                    nbytes,
                    page_size);
                auto* base = static_cast<std::byte*>(const_cast<void*>(tensor.data()));
                uint32_t num_pages = nbytes / page_size;
                int32_t remaining_bytes_to_read = num_pages * page_size;
                uint32_t bytes_read = 0;
                {
                    nb::gil_scoped_release release;
                    while (remaining_bytes_to_read > 0) {
                        uint32_t num_pages_to_read = 1;
                        self.read(reinterpret_cast<void*>(base + bytes_read), num_pages_to_read, notify_sender);
                        bytes_read += num_pages_to_read * page_size;
                        remaining_bytes_to_read -= num_pages_to_read * page_size;
                    }
                }
            },
            nb::arg("tensor"),
            nb::arg("notify_sender") = true,
            R"doc(
                Reads data from the socket FIFO into a (CPU) torch tensor.

                The torch tensor must reside in CPU memory, be C-contiguous, and be
                pre-allocated with the correct size. The page size must be set via
                set_page_size() before calling this method. The tensor's total data
                size in bytes must be an exact multiple of the page size.

                Args:
                    tensor (torch.Tensor): A pre-allocated CPU, contiguous torch tensor to read
                        data into.
                    notify_sender (bool): If True, updates bytes_acked on the device to signal
                                          that buffer space is available. Default: True.
            )doc")
        .def(
            "barrier",
            &tt::tt_metal::distributed::D2HSocket::barrier,
            nb::arg("timeout_ms") = nb::none(),
            nb::call_guard<nb::gil_scoped_release>(),
            R"doc(
                Blocks until all sent data has been acknowledged.

                Args:
                    timeout_ms (int, optional): Timeout in milliseconds. Throws if not met within timeout.
            )doc")
        .def(
            "discard_pending_pages",
            &tt::tt_metal::distributed::D2HSocket::discard_pending_pages,
            R"doc(
                Discards any currently-available pages WITHOUT reading the data region.

                Rebases the host's ``bytes_acked`` counter to the current ``bytes_sent``
                value (and notifies the device), which is the correct operation when
                the host wants to ignore any pending bytes -- e.g. before initiating a
                sync handshake.

                Unlike a sequence of ``read()`` calls, this does NOT touch the data
                region (which on Wormhole/Blackhole is mapped through PCIe and may
                contain undefined values from a prior device run or stale shmem
                counters).

                Returns:
                    int: The number of pages that were discarded (0 if there was
                    nothing pending).
            )doc")
        .def(
            "get_active_cores",
            &tt::tt_metal::distributed::D2HSocket::get_active_cores,
            R"doc(
                Returns the list of active MeshCoreCoords used by this socket.

                Returns:
                    List[MeshCoreCoord]: The active core coordinates.
            )doc")
        .def(
            "get_mesh_device",
            &tt::tt_metal::distributed::D2HSocket::get_mesh_device,
            R"doc(
                Returns the MeshDevice associated with this socket.

                Returns:
                    MeshDevice: The mesh device this socket is bound to.
            )doc")
        .def(
            "export_descriptor",
            &tt::tt_metal::distributed::D2HSocket::export_descriptor,
            nb::arg("socket_id"),
            R"doc(
                Exports a descriptor file for cross-process socket attachment.

                Args:
                    socket_id (str): Identifier used to name the exported descriptor.

                Returns:
                    str: Full filesystem path to the exported descriptor file, typically
                    ``/dev/shm/tt_d2h_<socket_id>.bin``.
            )doc")
        .def_static(
            "connect",
            &tt::tt_metal::distributed::D2HSocket::connect,
            nb::arg("socket_id"),
            nb::arg("timeout_ms") = nb::none(),
            nb::call_guard<nb::gil_scoped_release>(),
            R"doc(
                Connects to an existing D2HSocket from another process.
            )doc");
}

void py_module(nb::module_& /* mod */) {
    // No free functions to bind currently.
    // H2DSocket and D2HSocket are fully bound via py_module_types.
}

}  // namespace ttnn::hd_socket
