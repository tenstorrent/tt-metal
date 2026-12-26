// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Client side of the DRISC data mover service: a client-counted kernel on each of a bank's two DRISC seats, shared by
// up to max_clients_per_seat clients from any processes. The first client launches it, later ones join, and it stops
// when the last one leaves or dies. Needs no metal device: a bare UMD cluster is enough. Needs an IOMMU: without one
// the KMD pins only physically contiguous memory, and each seat pins a 12 KB host buffer that is not.

#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>
#include <utility>

#include <tt-metalium/vocabulary/device_types.hpp>

namespace tt::tt_metal::distributed {
class MeshDevice;
}
// Matches whichever name the UMD in use defines, without including it here. Becomes a plain forward declaration
// of SystemMemoryBuffer once tt-metal moves to that name (tenstorrent/tt-umd#3904).
namespace tt::umd {
class Cluster;
struct CoreCoord;
#if __has_include(<tt-umd/system_memory/system_memory_buffer.hpp>)
class SystemMemoryBuffer;
using SysmemBuffer = SystemMemoryBuffer;
#else
class SysmemBuffer;
#endif
}  // namespace tt::umd

namespace tt::tt_metal::internal::drisc_service {

// Most clients one seat serves at once.
inline constexpr uint32_t max_clients_per_seat = 8;
// Most commands a seat holds in flight for one client; issue() and issue_batch() return nothing past it.
inline constexpr uint32_t queue_capacity = 8;
// Most copies one issue_batch() carries.
inline constexpr uint32_t max_batch_copies = 64;
// CMD_STREAM limits (matched against abi::STREAM_MAX_RECV / abi::STREAM_MAX_LOADS / l1::BOUNCE_BUFFER_SIZE).
inline constexpr uint32_t stream_max_recv = 8;
inline constexpr uint32_t stream_max_loads = 32;
// Largest single CMD_STREAM DMA transaction guaranteed never to wrap-deadlock BounceArena (BOUNCE_BUFFER_SIZE / 2).
inline constexpr uint32_t stream_max_txn_bytes = 48 * 1024;
inline constexpr uint32_t stream_dram_alignment = 64;
// NoCs of a chip; each bank has one seat on each.
inline constexpr uint32_t num_nocs = 2;
// GDDR6 MC MPFE ports per DRAM bank: [0] NoC0 seat, [1] NoC1 seat, [2] ordinary (worker_endpoint[0]).
inline constexpr uint32_t num_mpfe_ports = 3;
// Highest GDDR6 MC MPFE round-robin weight a client may request; 0 is the hardware default.
inline constexpr uint32_t max_mpfe_weight = 7;
// Per-port GDDR6 MC MPFE round-robin weight: [0] NoC0 seat, [1] NoC1 seat, [2] ordinary (worker_endpoint[0]).
using MpfeWeights = std::array<uint32_t, num_mpfe_ports>;

// Host memory on `chip` the service can copy to or from, zeroed. Sets `device_addr` to its IOVA, which Client::host()
// takes for its first byte. Throws when the chip has no sysmem manager or the IOVA lies at or above 1 << 58, which the
// PCIe tile does not pass through.
tt::umd::Cluster& metal_umd_cluster();

// True on Blackhole when tt-metal DRAM programmable cores are not holding exclusive DRISC seat locks.
bool stream_service_available();

// Exact NoC hop count from seat (bank, noc) DRISC tile to translated Tensix worker (w_tr_x, w_tr_y) on `chip`.
// (route_noc: the NoC the seat pushes on, the seat's own by default)
uint32_t seat_noc_hops_to_worker(
    ChipId chip, uint32_t bank, uint32_t noc, uint32_t w_tr_x, uint32_t w_tr_y, uint32_t route_noc = ~0u);

inline constexpr uint32_t stream_max_receivers = 4;

struct StreamMailboxAddrs {
    uint32_t call_addr;
    uint32_t recv_addr;
    uint32_t bell_addr;
    uint32_t bounce_bytes;
};
StreamMailboxAddrs stream_mailbox_addrs();

std::unique_ptr<tt::umd::SysmemBuffer> allocate_host_buffer(
    tt::umd::Cluster& cluster, ChipId chip, size_t size, uint64_t& device_addr);

// Memory a copy reads or writes, on one Client's chip: made by Client::dram(), host() and l1(). Any seat of that Client
// runs a copy between any two.
class Endpoint {
public:
    // The endpoint `offset` bytes further on.
    Endpoint at_offset(uint64_t offset) const { return Endpoint(addr_ + offset, noc_xy_); }

private:
    friend class Client;
    friend class SeatClientImpl;
    Endpoint(uint64_t addr, std::array<uint16_t, num_nocs> noc_xy) : addr_(addr), noc_xy_(noc_xy) {}

    uint64_t addr_;
    std::array<uint16_t, num_nocs> noc_xy_;  // the tile, as a seat on each NoC reaches it
};

// Copies `size` bytes from `src` to `dst`. Both addresses must be 64 B aligned, and on one tile the ranges must not
// overlap.
struct Copy {
    Endpoint src;
    Endpoint dst;
    uint32_t size;
};

// How SeatClient::issue() and issue_batch() write a command and its doorbell into the seat's L1.
// Window, the default: through a write-combining TLB window the seat maps on its first issue and keeps; about 1 us per
// issue instead of 3 us on a host with a TSC clock. Each window holds one of the device's TLBs, which every process on
// the device shares, so a process maps at most max_windows_per_chip per chip, across all its Clients: the first seats
// to issue get them. Seats past that cap, or seats that find no TLB free, issue through Shared.
// Shared: through UMD's per-device register window, holding no TLB of its own.
enum class IssuePath { Shared, Window };
inline constexpr uint32_t max_windows_per_chip = 16;

class SeatClientImpl;

// Bench-branch device-seat helpers (needed by svc_gu).
struct DeviceControlPage {
    uint64_t local_addr = 0;
    uint32_t noc_xy_addr = 0;
};

struct DeviceSeat {
    uint32_t drisc_x = 0, drisc_y = 0;
    uint32_t noc = 0;
    uint32_t slot = 0, gen = 0;
    uint32_t command_queue_addr = 0;
    uint32_t doorbell_addr = 0;
    uint32_t bank_noc_xy_addr = 0;
    uint64_t bank_size = 0;
    uint32_t stream_desc_addr = 0;
    uint32_t stream_ack_base = 0;
    uint32_t stream_loads_addr = 0;
};

tt::umd::Cluster& metal_umd_cluster();
void at_mesh_close(tt::tt_metal::distributed::MeshDevice& mesh_device, std::function<void()> hook);
std::array<std::pair<uint32_t, uint32_t>, num_nocs> bank_seat_noc0_xy(ChipId chip, uint32_t bank);
std::pair<uint32_t, uint32_t> worker_noc0_xy(ChipId chip, uint32_t logical_x, uint32_t logical_y);
// True when client locks and a free client slot can be acquired on both DRISC seats of banks [0, num_banks) on every
// local chip of `mesh_device` (Blackhole MMIO-capable silicon, Watcher disabled, ABI-matching service ELFs present, no
// seat held exclusively or exhausted). Releases every probe lock before returning and never boots or mutates a DRISC.
bool seats_acquirable(tt::tt_metal::distributed::MeshDevice& mesh_device, uint32_t num_banks);

// One client's attachment to the service on one seat, made by a Client. Attaching launches the kernel when none runs;
// destruction detaches. If the process dies first, the KMD detaches on its behalf and the OS drops its seat lock. Not
// copyable or movable. One submitting thread per instance; other threads may call only done_count(), heartbeat(),
// running() and describe_state().
class SeatClient {
public:
    // Drains for up to 2 s, detaches, and waits as long again for the kernel to free the slot, after which nothing the
    // kernel issued for this client is in flight; only then does it unpin its host buffers. Never throws: a failure is
    // logged, and when the slot is not freed the host buffers the kernel may still write stay pinned until the process
    // exits. Call drain() first to get the drain failure as an exception.
    ~SeatClient();

    SeatClient(const SeatClient&) = delete;
    SeatClient& operator=(const SeatClient&) = delete;
    SeatClient(SeatClient&&) = delete;
    SeatClient& operator=(SeatClient&&) = delete;

    // Issues `copy` as one command, and returns its ticket for done(). Returns nothing and does nothing when
    // queue_capacity commands are in flight. A copy whose source and destination both lie in this seat's bank, in 16 B
    // units, runs on the bank's DMA engine instead of the NoC. Throws, issuing nothing, when its size is 0, src or dst
    // is not 64 B aligned, or src and dst overlap on one tile. Endpoints and sizes are otherwise not checked.
    // Commands run concurrently and complete in issue order, with no ordering between their data: drain() between a
    // command and one that reads what it wrote.
    [[nodiscard]] std::optional<uint64_t> issue(const Copy& copy);

    // Issues `copies` as one command, and returns its one ticket. Returns nothing and does nothing when the queue is
    // full. Throws, issuing nothing, when `copies` is empty, longer than max_batch_copies, or holds a copy issue()
    // would reject.
    [[nodiscard]] std::optional<uint64_t> issue_batch(std::span<const Copy> copies);

    // Commands issued and not yet completed (a batch counts once). Submitting thread only, like completed() and done().
    uint32_t in_flight() const;

    // Commands the kernel has completed (a batch counts once), from the control page in host memory. 32-bit, so it
    // wraps.
    uint32_t done_count() const;

    // Commands completed so far (a batch counts once). 64-bit, so it does not wrap.
    uint64_t completed() const;

    // True once the command behind `ticket` has completed. Does not block.
    bool done(uint64_t ticket) const;

    // Spins until in_flight() is 0. Throws on `timeout`, with the counters, the seat's state and heartbeat, and the
    // slot words.
    void drain(std::chrono::milliseconds timeout) const;

    // True while the kernel serves slots, from L1 over PCIe.
    bool running() const;

    // The kernel's slot-scan heartbeat, from the control page in host memory: the kernel refreshes it every few
    // milliseconds while this client is attached, so a value that stops changing means the kernel stopped. 0 until the
    // first publish. Costs no PCIe read and stays readable when the chip hangs.
    uint32_t heartbeat() const;

    // The kernel's MPFE status words from L1 over PCIe (abi::MPFE_STATUS_*, [0] NoC0, [1] NoC1, [2] ordinary).
    // Only the bank's NoC1 (free) seat accesses MC registers; NoC0 seat always reports {0, 0, 0}.
    std::array<uint32_t, num_mpfe_ports> mpfe_status() const;

    // The seat's state, L1 heartbeat, MPFE status and slot words, and the control page's done_count, for error
    // messages.
    std::string describe_state() const;
    std::pair<uint32_t, uint32_t> translated_xy() const;

    // Bench-branch: device-driven seat coordinates and L1 addresses (valid when attached with a device control page).
    DeviceSeat device_seat() const;

private:
    friend class Client;
    friend struct SeatClientAccess;
    explicit SeatClient(std::unique_ptr<SeatClientImpl> impl);

    std::unique_ptr<SeatClientImpl> impl_;
};

// A client of the service on both seats of each of `banks` on one chip. Checks every bank before attaching any seat,
// then attaches in ascending bank order, NoC0 seat before NoC1 seat, so concurrent clients take seats in one order; on
// any failure detaches what it attached and rethrows. Not copyable or movable.
class Client {
public:
    // Loads the service ELFs, runtime/hw/lib/blackhole/drisc_service_noc<noc>.elf, from tt-metal's runtime root, found
    // the way metal finds its own firmware: the package install, TT_METAL_RUNTIME_ROOT, SetRootDir(), or a working
    // directory holding tt_metal/. Throws when no root is found, `banks` is empty or names a bank the chip does not
    // have, an ELF cannot be read or is of another service ABI, or attaching a seat fails: an exclusive owner holds it,
    // its gate stays taken, all max_clients_per_seat slots stay attached, a hung kernel serves other clients, or the
    // kernel does not ack the attach in time (the message carries the seat's state, heartbeat and slot words). The ELFs
    // are built with tt-metal, not by the JIT, so TT_METAL_DISABLE_PRECOMPILED_FW=1 does not rebuild them; the first
    // Client in a process logs a warning when it is set. Every seat issues through `issue_path` and requests
    // `mpfe_weights[noc]` on its own GDDR6 MC MPFE port (0..max_mpfe_weight; effective weight across concurrent
    // clients on a seat is the max). `cluster` must outlive the Client.
    Client(
        tt::umd::Cluster& cluster,
        ChipId chip,
        std::vector<uint32_t> banks,
        IssuePath issue_path = IssuePath::Window,
        MpfeWeights mpfe_weights = {},
        std::function<std::optional<DeviceControlPage>(uint32_t bank, uint32_t noc)> device_page = {});
    ~Client();

    Client(const Client&) = delete;
    Client& operator=(const Client&) = delete;
    Client(Client&&) = delete;
    Client& operator=(Client&&) = delete;

    // The attachment that runs commands on `noc` for `bank`. Throws when `bank` is not one of this client's banks or
    // `noc` is not below num_nocs.
    SeatClient& seat(uint32_t bank, uint32_t noc);

    // Waits until every seat's in_flight() is 0, within `timeout` for all of them together. Throws on timeout as
    // SeatClient::drain() does, naming the first seat still busy.
    void drain(std::chrono::milliseconds timeout) const;
    const std::vector<uint32_t>& banks() const { return banks_; }

    // Byte `offset` of DRAM bank `bank`, any bank of the chip. Throws when the chip has no such bank.
    Endpoint dram(uint32_t bank, uint64_t offset) const;

    // Host memory at `device_addr`: an IOVA pinned for this chip without a NoC mapping, from allocate_host_buffer() or
    // the caller's own pinning. Not checked: it must lie below 1 << 58 and stay pinned until copies using it finish.
    Endpoint host(uint64_t device_addr) const;

    // Byte `addr` of the L1 of Tensix `core`, in the coordinate system `core` names (LOGICAL, NOC0, TRANSLATED, ...).
    // Throws when `core` is not a Tensix, or names no system: UMD's default, LITERAL, cannot be translated.
    Endpoint l1(const tt::umd::CoreCoord& core, uint64_t addr) const;

private:
    tt::umd::Cluster* cluster_;
    ChipId chip_;
    std::vector<uint32_t> banks_;       // ascending, unique
    std::vector<Endpoint> bank_bases_;  // byte 0 of each of the chip's banks
    uint16_t pcie_noc_xy_ = 0;
    std::vector<std::unique_ptr<SeatClient>> seats_;  // [num_nocs * i + noc] serves banks_[i]
};

}  // namespace tt::tt_metal::internal::drisc_service
