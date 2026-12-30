// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Host side of the DRISC data mover service behind internal/drisc_service/client.hpp: the seats it runs on and each
// client's attachment to one. The device-side contract is hostdev/drisc_service/abi.hpp.

#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <internal/drisc_service/client.hpp>
#include <tt-metalium/vocabulary/device_types.hpp>
#include <tt-umd/types/core_coordinates.hpp>

#include "hostdev/drisc_service/abi.hpp"
#include "impl/drisc_service/drisc_core.hpp"
#include "impl/drisc_service/seat_lock.hpp"

struct metal_SocDescriptor;

namespace tt::umd {
class Cluster;
}  // namespace tt::umd

namespace tt::llrt {
class RunTimeOptions;
}  // namespace tt::llrt

namespace tt::tt_metal::internal::drisc_service {

// One DRISC the service runs on, and the NoC its kernel drives.
struct Seat {
    ChipId chip;
    uint32_t bank;
    uint32_t noc;
    tt::umd::CoreCoord translated;
    SeatId id;
    uint8_t noc2axi_mask;  // NIUs DRISC firmware leaves in NOC2AXI mode; the kernel never drives these
    // GDDR6 MC MPFE ports (1..3, mirrored on channels 4..7) managed by this seat, in MPFE slot order (free,
    // NoC1-endpoint, NoC0-endpoint tile). Only the NoC1 seat writes MC registers (SYSIP-400); the
    // NoC0 seat carries {0, 0, 0}.
    std::array<uint8_t, num_mpfe_ports> mpfe_ports{};
    uint64_t bank_size;                                          // NoC-addressable bytes of the bank (dram_view_size)
    std::array<uint16_t, abi::BANK_ENDPOINTS> bank_noc_xy_addr;  // every endpoint of the bank, TRANSLATED
    uint32_t bank_endpoint;  // the bank's endpoint for `noc`, packed as abi::noc_xy() packs it
};

// The two seats of DRAM view `bank`, named for the NoC they run on: [0], the NoC0 seat, sits on the bank's
// NoC1-endpoint tile, and [1], the NoC1 seat, on its free tile (dram_sender_logical_cores). Throws when `bank` is not
// one of the chip's DRAM views, whatever dram_sender_logical_cores throws, or when a seat's NoC is one its NIU must
// keep in NOC2AXI mode.
std::array<Seat, num_nocs> bank_seats(
    tt::umd::Cluster& cluster, ChipId chip, const metal_SocDescriptor& soc, uint32_t bank);

// This process's RunTimeOptions, built once: construction reads every TT_METAL_* variable. Its root dir is found the
// way metal finds its own firmware.
const tt::llrt::RunTimeOptions& runtime_options();

// The metal SoC descriptor of `chip`, built from UMD and metal's SoC descriptor YAML without a metal device.
metal_SocDescriptor soc_descriptor(tt::umd::Cluster& cluster, ChipId chip);

// Unmaps pages from map_host_pages().
struct UnmapPages {
    size_t size;
    void operator()(void* va) const noexcept;
};

// What a SeatClient does, documented there. Construction attaches, launching the kernel when none runs; destruction
// detaches. If the process dies first, the KMD detaches on its behalf (ExitWrite) and the OS drops its seat lock.
class SeatClientImpl {
public:
    // Under the seat's gate: takes the client seat lock, then joins the running kernel, or launches `image` (which
    // must suit seat.noc) when the kernel is stopped, or hung while this client holds the seat alone. The kernel
    // shares the seat's bandwidth equally by bytes between its attached clients.
    //
    // Throws, attaching nothing, when an exclusive owner holds the seat, the gate stays taken, all abi::MAX_CLIENTS
    // slots stay attached for abi::ATTACH_TIMEOUT_MS, a hung kernel serves other clients, or the kernel does not ack
    // the attach in time (the message carries the seat's state, heartbeat and slot words). A failed launch leaves the
    // core in reset.
    SeatClientImpl(
        tt::umd::Cluster& cluster,
        const Seat& seat,
        const ll_api::ElfFile& image,
        IssuePath issue_path = IssuePath::Window,
        MpfeWeights mpfe_weights = {},
        std::optional<DeviceControlPage> device_page = std::nullopt);

    ~SeatClientImpl();

    SeatClientImpl(const SeatClientImpl&) = delete;
    SeatClientImpl& operator=(const SeatClientImpl&) = delete;
    SeatClientImpl(SeatClientImpl&&) = delete;
    SeatClientImpl& operator=(SeatClientImpl&&) = delete;

    // True once this seat issues through a window of its own (see IssuePath); false before its first issue.
    bool has_window() const { return window_ != nullptr; }

    // Writes `copy`'s command into the slot's next queue entry and rings its doorbell, as SeatClient::issue()
    // describes.
    [[nodiscard]] std::optional<uint64_t> issue(const Copy& copy);

    // Writes `copies`' commands into the host batch slot of the next queue entry and issues one CMD_BATCH for them, as
    // SeatClient::issue_batch() describes.
    [[nodiscard]] std::optional<uint64_t> issue_batch(std::span<const Copy> copies);

    // Commands issued and not yet completed (a CMD_BATCH counts once). Submitting thread only, like completed() and
    // done().
    uint32_t in_flight() const;

    // Commands the kernel has completed (a CMD_BATCH counts once), from the control page in host memory; 0 on a seat
    // attached with a device control page. 32-bit, so it wraps.
    uint32_t done_count() const;

    // Commands completed so far (a CMD_BATCH counts once). 64-bit, so it does not wrap.
    uint64_t completed() const { return issued_ - in_flight(); }

    // True once the command behind `ticket` has completed. Does not block.
    bool done(uint64_t ticket) const { return completed() >= ticket; }

    // SeatClient::detach().
    bool detach();

    // Spins until in_flight() is 0. Throws at `deadline`, with the counters, the seat's state and heartbeat, and the
    // slot words. Client::drain() passes one deadline to all its seats. Throws at once on a seat attached with a device
    // control page.
    void drain_until(std::chrono::steady_clock::time_point deadline) const;

    // abi::ServiceState, from L1 over PCIe.
    uint32_t state() const;

    // The kernel's slot-scan heartbeat, from the control page in host memory: the kernel publishes it at least every
    // abi::CONTROL_PAGE_HEARTBEAT_TICKS while this client is attached, so a value that stops changing means the kernel
    // stopped. 0 until the first publish, and always on a seat attached with a device control page. Costs no PCIe read
    // and stays readable when the chip hangs, unlike the live counter in L1 (l1_heartbeat()), which the client reads
    // only before attach and in describe_state().
    uint32_t heartbeat() const;

    // abi::MPFE_STATUS_* words [0..2] from L1 over PCIe.
    std::array<uint32_t, num_mpfe_ports> mpfe_status() const;

    // The seat's state, L1 heartbeat, MPFE status and slot words, and the control page's done_count, for error
    // messages.
    std::string describe_state() const;

    // `endpoint` as this seat's commands name it: through the tile's endpoint for the seat's NoC.
    abi::NocEndpoint resolve(const Endpoint& endpoint) const { return {endpoint.addr_, endpoint.noc_xy_[seat_.noc]}; }

    // The command that runs `copy`: CMD_LOCAL within this seat's bank, else CMD_SINGLE. Throws if issue() would reject
    // it.
    abi::KernelCommand prepare(const Copy& copy) const;

    const Seat& seat() const { return seat_; }
    uint32_t slot() const { return slot_; }
    uint32_t gen() const { return gen_; }
    // True when this client booted the kernel rather than joining it.
    bool launched() const { return launched_; }

    DeviceSeat device_seat() const;

    // SeatClient::run_count().
    int32_t run_count() const;

private:
    friend class Client;
    enum class Kernel { Stopped, Running, Hung };
    Kernel classify() const;
    // Throws once detach() ran.
    void check_attached() const;
    void join(const ll_api::ElfFile& image);
    void launch(const ll_api::ElfFile& image, uint32_t slot);
    void request_attach(uint32_t slot);
    // Takes back a request the kernel has not acked, keeping the pages pinned until the kernel cannot write them: it
    // clears the request, writes DETACH, waits for one slot scan, and if that scan attached, for FREED. False when the
    // kernel neither scans nor stops in time, so it may still attach and write them.
    bool withdraw_attach();
    // For a kernel that never confirmed it is done with the control page and batch: keeps them mapped and pinned until
    // the process exits, since an unpinned IOVA can be reused by another buffer before a late write lands.
    void leak_host_buffers();
    bool acked() const;
    std::optional<uint64_t> post(const abi::KernelCommand& command);
    bool in_own_bank(const abi::NocEndpoint& endpoint, uint32_t size) const;
    // The kernel's live heartbeat counter in L1, over PCIe. For when the control page copy has nothing yet (classify(),
    // before attach) or may lag (describe_state()).
    uint32_t l1_heartbeat() const;

    Seat seat_;
    DriscCore core_;
    // Held while attaching and detaching. Declared before lock_ and exit_write_ so that, when the constructor
    // throws, they are released before the gate.
    std::optional<SeatGate> gate_;
    std::optional<SeatLock> lock_;
    // Pinned on exit_write_'s fd, so the KMD sends the detach before unpinning them.
    std::unique_ptr<void, UnmapPages> control_page_memory_;
    std::unique_ptr<void, UnmapPages> batch_memory_;
    uint64_t control_page_device_addr_ = 0;
    uint64_t batch_device_addr_ = 0;
    abi::ControlPage* control_page_ = nullptr;
    abi::KernelCommand* batch_slots_ = nullptr;
    uint32_t pcie_noc_xy_addr_ = 0;
    uint32_t slot_ = 0;
    uint32_t gen_ = 0;
    bool launched_ = false;
    uint64_t issued_ = 0;
    IssuePath issue_path_;
    MpfeWeights mpfe_weights_{};
    std::optional<DeviceControlPage> device_page_;
    bool window_tried_ = false;
    // What detach() returned, once it ran.
    std::optional<bool> detached_;
    // IssuePath::Window's mapping, made on the first post(); null on Shared, past the cap, or when no TLB was free.
    std::unique_ptr<tt::umd::IoWindow> window_;
    // Last, so it fires before the host buffers the kernel writes into are freed. A pointer, so it can be leaked.
    std::unique_ptr<ExitWrite> exit_write_;
};

// Test access to a SeatClient's internals.
struct SeatClientAccess {
    static const SeatClientImpl& impl(const SeatClient& client) { return *client.impl_; }
};
inline const Seat& seat_of(const SeatClient& client) { return SeatClientAccess::impl(client).seat(); }

}  // namespace tt::tt_metal::internal::drisc_service
