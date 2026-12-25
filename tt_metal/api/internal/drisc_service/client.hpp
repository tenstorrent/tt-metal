// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Client side of the DRISC data mover service: a client-counted kernel on each of a bank's two DRISC seats, shared by
// up to max_clients_per_seat clients from any processes. The first client launches it, later ones join, and it stops
// when the last one leaves or dies. Needs no metal device: a bare UMD cluster is enough. A seat the host drives needs
// an IOMMU: without one the KMD pins only physically contiguous memory, and the seat pins a 12 KB host buffer that is
// not.

#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <tt-metalium/vocabulary/device_types.hpp>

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

namespace tt::tt_metal {
class IDevice;
}  // namespace tt::tt_metal

namespace tt::tt_metal::internal::drisc_service {

// Most clients one seat serves at once.
inline constexpr uint32_t max_clients_per_seat = 8;
// Most commands a seat holds in flight for one client; issue() and issue_batch() return nothing past it.
inline constexpr uint32_t queue_capacity = 8;
// Most copies one issue_batch() carries.
inline constexpr uint32_t max_batch_copies = 64;
// Most copies one bank_list_command() runs.
inline constexpr uint32_t max_list_copies = UINT16_MAX;
// CMD_STREAM limits (matched against abi::STREAM_MAX_RECV / l1::BOUNCE_BUFFER_SIZE).
inline constexpr uint32_t stream_max_recv = 8;
// Largest single CMD_STREAM DMA transaction guaranteed never to wrap-deadlock BounceArena (BOUNCE_BUFFER_SIZE / 2).
inline constexpr uint32_t stream_max_txn_bytes = 48 * 1024;
inline constexpr uint32_t stream_dram_alignment = 64;
// NoCs of a chip; each bank has one seat on each.
inline constexpr uint32_t num_nocs = 2;
// The NoC the free-tile seat runs on.
inline constexpr uint32_t free_tile_noc = 1;
// VCs a unicast write may take: 0 to 3, as multicasts hold 4 and up. tt-metal's own unicast writes use 1, so any other
// keeps a client's copies from queueing behind them.
inline constexpr uint32_t num_unicast_vcs = 4;
// GDDR6 MC MPFE ports per DRAM bank, one per tile, indexed by MpfePort.
inline constexpr uint32_t num_mpfe_ports = 3;
enum MpfePort : uint32_t { mpfe_free_tile = 0, mpfe_noc1_endpoint_tile = 1, mpfe_noc0_endpoint_tile = 2 };
// Highest GDDR6 MC MPFE round-robin weight a client may request; 0 is the hardware default.
inline constexpr uint32_t max_mpfe_weight = 7;
// Per-tile GDDR6 MC MPFE round-robin weight, in MpfePort order (main's tensor prefetcher order: free_sender,
// noc1_sender, ordinary).
using MpfeWeights = std::array<uint32_t, num_mpfe_ports>;

// Host memory on `chip` the service can copy to or from, zeroed. Sets `device_addr` to its IOVA, which Client::host()
// takes for its first byte. Throws when the chip has no sysmem manager or the IOVA lies at or above 1 << 58, which the
// PCIe tile does not pass through.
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

// Attaches a seat for an issuer on the device, such as an X280, in place of the host. The issuer writes commands and
// the doorbell at the addresses in the seat's DeviceSeat, and the kernel writes its counts to this page, in the
// issuer's memory. The page is device_page_bytes long; the Client throws unless it is 16 B aligned. Its counts are zero
// by the time the Client is constructed, whatever the page held.
//
// Before the Client is destroyed, stop the issuer and wait until done_count reaches its doorbell, or on a paced seat
// lower run, raise holds and wait for holds_acked. The kernel writes to the page until the detach. The destructor
// can check neither, and a late command would land in a slot another client may hold by then. If the issuer cannot be
// drained, stop it first and then destroy the Client: the kernel drops the unfinished commands. The pipe of a dropped
// stream is no longer usable, as its saved credits don't match what its receivers got: create a new one.
//
// One client per seat may stream at a time: pipe config pages and wait signals share one area of the DRISC's L1.
struct DeviceControlPage {
    uint64_t local_addr = 0;
    uint32_t noc_xy_addr = 0;
    bool paced = false;  // DeviceSeat's run, holds and discard drive it, and it takes no stream
    // Free-tile seats only: write copies on NoC0.
    std::optional<uint32_t> noc0_write_vc = std::nullopt;
};
// Packs a tile's virtual coordinates as noc_xy_addr. Throws when one does not fit noc_coord_bits.
inline constexpr uint32_t noc_coord_bits = 6;
constexpr uint32_t pack_noc_xy(uint32_t x, uint32_t y) {
    if ((x | y) >> noc_coord_bits != 0) {
        throw std::invalid_argument("drisc_service: not a NoC coordinate");
    }
    return (y << noc_coord_bits) | x;
}
inline constexpr uint32_t device_page_bytes = 64;
// Words of the page. done: commands completed or discarded. holds_acked: the last holds the kernel stopped for.
// retired: bytes landed, wrapping; a lower bound that is exact once holds_acked reaches holds.
inline constexpr uint32_t device_page_done_word = 0;
inline constexpr uint32_t device_page_holds_acked_word = 2;
inline constexpr uint32_t device_page_retired_word = 3;

// Where a device issuer reaches its slot. Addresses are in the L1 of DRISC (drisc_x, drisc_y).
//
// On a paced slot, commands run while the run word is positive. One issuer may write it as 1 or 0; several add 1 to
// start and -1 to stop with NoC atomics. To stop, lower run and then raise holds: once holds_acked reaches holds, none
// of this client's copies or list reads is in flight or starts. Wait for that ack before starting again: a start before
// it puts the ack off to the next stop. Other clients of the seat keep copying.
//
// To drop commands before a start, write discard and then raise run. Both orders must hold in the seat's L1: raise the
// second word only once the first has landed, after a barrier, or issue both on the same NoC and static VC.
//
// With several issuers, the slot stops only once every start has its stop: an ack may wait for another core's stop. A
// core that stops the slot for all of them raises holds and waits until holds_acked reaches the value it raised it to.
//
// Command i goes to command_queue_addr + (i % queue_capacity) * sizeof(DeviceCommand), and doorbell counts the commands
// posted: raise it only once the command has landed, and at most queue_capacity past the page's done word, or the
// kernel runs an old command or loses one. A NoC write into L1 needs its source at the same offset within 16 B as its
// destination, and commands are 24 B apart, so an issuer in L1 must keep a command for an odd entry 8 B past a 16 B
// boundary. The kernel checks nothing.
struct DeviceSeat {
    uint32_t drisc_x = 0, drisc_y = 0;
    uint32_t noc = 0;
    uint32_t slot = 0, gen = 0;
    uint32_t command_queue_addr = 0;
    uint32_t doorbell_addr = 0;
    uint32_t bank_noc_xy_addr = 0;
    uint64_t bank_size = 0;
    uint32_t stream_desc_addr = 0;
    uint32_t run_addr = 0;      // signed; copies while positive
    uint32_t holds_addr = 0;    // stops so far
    uint32_t discard_addr = 0;  // commands below this index are dropped
};

// A command's words, for a device seat's queue.
using DeviceCommand = std::array<uint32_t, 6>;
// From `seat`'s bank to Tensix L1, virtual coordinates. Any size: throws when it is 0, an address is not 64 B
// aligned, a coordinate does not fit noc_coord_bits, or the source runs past the bank.
DeviceCommand bank_copy_command(
    const DeviceSeat& seat, uint64_t src_addr, uint32_t dst_x, uint32_t dst_y, uint64_t dst_addr, uint32_t size);
// Runs `count` bank_copy_command()s listed in `seat`'s bank. Throws when count is 0 or above max_list_copies, or the
// list is not 64 B aligned or runs past the bank.
DeviceCommand bank_list_command(const DeviceSeat& seat, uint64_t list_addr, uint32_t count);

// The UMD cluster of `device`'s own metal context.
tt::umd::Cluster& umd_cluster(const IDevice& device);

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
    // is not 64 B aligned, src and dst overlap on one tile, or the seat was attached with a device control page.
    // Endpoints and sizes are otherwise not checked.
    // Commands run concurrently and complete in issue order, with no ordering between their data: drain() between a
    // command and one that reads what it wrote.
    [[nodiscard]] std::optional<uint64_t> issue(const Copy& copy);

    // Issues `copies` as one command, and returns its one ticket. Returns nothing and does nothing when the queue is
    // full. Throws, issuing nothing, when `copies` is empty, longer than max_batch_copies, or holds a copy issue()
    // would reject.
    [[nodiscard]] std::optional<uint64_t> issue_batch(std::span<const Copy> copies);

    // Commands issued and not yet completed (a batch counts once). Submitting thread only, like completed() and done().
    // Always 0 on a seat attached with a device control page.
    uint32_t in_flight() const;

    // Commands the kernel has completed (a batch counts once), from the control page in host memory; 0 on a seat
    // attached with a device control page. 32-bit, so it wraps. When a command counts as completed:
    // abi::ControlPage::done_count.
    uint32_t done_count() const;

    // Commands completed so far (a batch counts once). 64-bit, so it does not wrap.
    uint64_t completed() const;

    // True once the command behind `ticket` has completed. Does not block.
    bool done(uint64_t ticket) const;

    // Spins until in_flight() is 0. Throws on `timeout`, with the counters, the seat's state and heartbeat, and the
    // slot words, and at once on a seat attached with a device control page: only the issuer knows what it issued.
    void drain(std::chrono::milliseconds timeout) const;

    // True while the kernel serves slots, from L1 over PCIe.
    bool running() const;

    // The kernel's slot-scan heartbeat, from the control page in host memory: the kernel refreshes it every few
    // milliseconds while this client is attached, so a value that stops changing means the kernel stopped. 0 until the
    // first publish, and always on a seat attached with a device control page. Costs no PCIe read and stays readable
    // when the chip hangs.
    uint32_t heartbeat() const;

    // The kernel's MPFE status words from L1 over PCIe (abi::MPFE_STATUS_*, in MpfeWeights' tile order).
    // Only the bank's free-tile seat accesses MC registers; the NoC1-endpoint-tile seat always reports {0, 0, 0}.
    std::array<uint32_t, num_mpfe_ports> mpfe_status() const;

    // The seat's state, L1 heartbeat, MPFE status, slot, doorbell and pacing words, and the control page's done_count
    // unless a device holds the page, for error messages.
    std::string describe_state() const;

    // For the issuer of a seat attached with a device control page.
    DeviceSeat device_seat() const;

    // DeviceSeat's run word, over PCIe.
    int32_t run_count() const;

    // What the destructor does, now. True once the kernel freed the slot, so nothing it issued for this client is in
    // flight; false when it may still write to the memory its commands and control page name. Never throws. Afterwards
    // only the destructor and detach() itself, which returns the same again, may be called.
    [[nodiscard]] bool detach();

private:
    friend class Client;
    friend struct SeatClientAccess;
    explicit SeatClient(std::unique_ptr<SeatClientImpl> impl);

    std::unique_ptr<SeatClientImpl> impl_;
};

// A client of the service on both seats of each of `banks` on one chip. Checks every bank before attaching any seat,
// then attaches in ascending bank order, NoC1-endpoint-tile seat before free-tile seat, so concurrent clients take
// seats in one order; on any failure detaches what it attached and rethrows. Not copyable or movable.
class Client {
public:
    // Loads the service ELFs, runtime/hw/lib/blackhole/drisc_service_noc<noc>.elf, from tt-metal's runtime root, found
    // the way metal finds its own firmware: the package install, TT_METAL_RUNTIME_ROOT, SetRootDir(), or a working
    // directory holding tt_metal/. Throws when no root is found, `banks` is empty or names a bank the chip does not
    // have, an ELF cannot be read or is of another service ABI, or attaching a seat fails: an exclusive owner holds it,
    // its gate stays taken, all max_clients_per_seat slots stay attached, a hung kernel serves other clients, or the
    // kernel does not ack the attach in time (the message carries the seat's state, heartbeat and slot words). The ELFs
    // are built with tt-metal, not by the JIT, so TT_METAL_DISABLE_PRECOMPILED_FW=1 does not rebuild them; the first
    // Client in a process logs a warning when it is set. Every seat issues through `issue_path`. The free-tile seat
    // sets each tile's GDDR6 MC MPFE port to `mpfe_weights` (0..max_mpfe_weight). With several clients on a seat, the
    // earliest-attached one that set any weight owns all three; when it leaves, the next one takes over. If the kernel
    // hangs, the weights stay set until the next kernel boots on that seat.
    // `cluster` must outlive the Client.
    Client(
        tt::umd::Cluster& cluster,
        ChipId chip,
        std::vector<uint32_t> banks,
        IssuePath issue_path = IssuePath::Window,
        MpfeWeights mpfe_weights = {},
        const std::function<std::optional<DeviceControlPage>(uint32_t bank, uint32_t noc)>& device_page = {});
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

    // SeatClient::detach() on every seat; true when every kernel freed its slot.
    [[nodiscard]] bool detach();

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
