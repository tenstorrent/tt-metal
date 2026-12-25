// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Runs the DRISC service on chip 0, or the chip DRISC_SERVICE_TEST_CHIP names, through a bare UMD cluster, as a client
// process would, with no metal device in this process (metal would take the seat locks itself);
// DriscServiceTensixDriven opens one with its DRAM cores off. Copies are checked through UMD's own DRAM reads and
// writes, never through the service, with a pattern unique to each (nonce, bank, address).

#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>

#include <fmt/format.h>
#include <tt_stl/assert.hpp>
#include <tt_stl/cleanup.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/discovery/metal_env.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-umd/system_memory/sysmem_buffer.hpp>
#include <tt-umd/cluster_descriptor.hpp>
#include <tt-umd-workload/cluster.hpp>
#include <tt-umd/driver_atomics.hpp>

#include "hostdev/remote_dfb_config_layout.h"
#include "impl/context/metal_env_accessor.hpp"
#include "impl/drisc_service/drisc_core.hpp"
#include "impl/drisc_service/kernel/l1_layout.hpp"
#include "impl/drisc_service/service.hpp"
#include "internal/tt-1xx/blackhole/noc/noc_parameters.h"
#include "llrt/metal_soc_descriptor.hpp"
#include "llrt/rtoptions.hpp"
#include "llrt/tt_cluster.hpp"
#include "llrt/tt_elffile.hpp"

namespace tt::tt_metal {
namespace {

namespace abi = internal::drisc_service::abi;
using internal::drisc_service::Client;
using internal::drisc_service::Copy;
using internal::drisc_service::device_page_bytes;
using internal::drisc_service::device_page_done_word;
using internal::drisc_service::device_page_holds_acked_word;
using internal::drisc_service::device_page_retired_word;
using internal::drisc_service::DeviceCommand;
using internal::drisc_service::DeviceControlPage;
using internal::drisc_service::DeviceSeat;
using internal::drisc_service::DriscCore;
using internal::drisc_service::free_tile_noc;
using internal::drisc_service::IssuePath;
using internal::drisc_service::max_list_copies;
using internal::drisc_service::max_mpfe_weight;
using internal::drisc_service::MpfeWeights;
using internal::drisc_service::num_nocs;
using internal::drisc_service::pack_noc_xy;
using internal::drisc_service::queue_capacity;
using internal::drisc_service::Seat;
using internal::drisc_service::seat_of;
using internal::drisc_service::SeatClient;
using internal::drisc_service::SeatClientAccess;

const ChipId chip_id = [] {
    const char* chip = std::getenv("DRISC_SERVICE_TEST_CHIP");
    return chip != nullptr ? static_cast<ChipId>(std::atoi(chip)) : ChipId{0};
}();
constexpr uint64_t dram_test_offset = 1ull << 30;
constexpr uint32_t slot_size = 512 * 1024;
constexpr uint32_t dram_slots = 32;  // per bank, per region
constexpr uint64_t region_size = uint64_t{dram_slots} * slot_size;
constexpr uint32_t host_slots = 16;
constexpr uint32_t max_round_commands = 8;
constexpr std::array<uint32_t, 5> edge_sizes = {
    abi::NOC_ALIGNMENT, 4096, abi::CHUNK_SIZE, abi::CHUNK_SIZE + abi::NOC_ALIGNMENT, slot_size};
constexpr uint32_t niu_cfg_noc2axi = 1u << NIU_CFG_0_AXI_SUBORDINATE_ENABLE;

constexpr std::chrono::milliseconds drain_timeout{10000};
constexpr std::chrono::milliseconds stop_timeout{2000};
constexpr std::chrono::milliseconds reply_timeout{2000};
// Long enough for the kernel to run many slot scans.
constexpr std::chrono::milliseconds scan_wait{200};

enum class Op : uint32_t { h2d, d2h, d2d, local };
constexpr std::array<Op, 4> all_ops = {Op::h2d, Op::d2h, Op::d2d, Op::local};

std::string_view op_name(Op op) {
    switch (op) {
        case Op::h2d: return "host->DRAM";
        case Op::d2h: return "DRAM->host";
        case Op::d2d: return "DRAM->DRAM";
        case Op::local: return "local DMA";
    }
    return "?";
}

uint64_t next_nonce() {
    static uint64_t calls = 0;
    const auto now = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    return now ^ (++calls * 0xD1B54A32D192ED03ull) ^ (static_cast<uint64_t>(::getpid()) << 40);
}

uint32_t pattern_word(uint64_t nonce, uint32_t bank, uint64_t dram_addr) {
    const uint64_t word_index = (static_cast<uint64_t>(bank) << 40) | (dram_addr / sizeof(uint32_t));
    const uint64_t mixed = nonce ^ (word_index * 0x9E3779B97F4A7C15ull);
    return static_cast<uint32_t>(mixed ^ (mixed >> 32));
}

void fill_pattern(uint32_t* words, uint32_t size, uint64_t nonce, uint32_t bank, uint64_t dram_addr) {
    for (uint32_t i = 0; i < size / sizeof(uint32_t); i++) {
        words[i] = pattern_word(nonce, bank, dram_addr + i * sizeof(uint32_t));
    }
}

// Empty when `words` hold the pattern, else the first mismatch.
std::string pattern_mismatch(const uint32_t* words, uint32_t size, uint64_t nonce, uint32_t bank, uint64_t dram_addr) {
    for (uint32_t i = 0; i < size / sizeof(uint32_t); i++) {
        const uint32_t expected = pattern_word(nonce, bank, dram_addr + i * sizeof(uint32_t));
        if (words[i] != expected) {
            return fmt::format(
                "size {}, pattern of bank {} DRAM {:#x}: first mismatch at byte {:#x}, got {:#x}, expected {:#x}",
                size,
                bank,
                dram_addr,
                i * sizeof(uint32_t),
                words[i],
                expected);
        }
    }
    return {};
}

// The chip under test through a bare UMD cluster, as a client process opens it.
class Device {
public:
    Device() : umd(tt::umd::ClusterOptions{.num_host_mem_ch_per_mmio_device = 0}) {
        if (umd.get_cluster_description()->get_arch(chip_id) == tt::ARCH::BLACKHOLE) {
            soc.emplace(internal::drisc_service::soc_descriptor(umd, chip_id));
        }
    }

    bool blackhole() const { return soc.has_value(); }
    uint32_t num_banks() const { return static_cast<uint32_t>(soc->get_num_dram_views()); }
    std::array<Seat, NUM_NOCS> seats(uint32_t bank) {
        return internal::drisc_service::bank_seats(umd, chip_id, *soc, bank);
    }
    DriscCore core(const Seat& seat) { return DriscCore(umd, chip_id, seat.translated); }
    uint64_t bank_offset(uint32_t bank) const { return soc->get_address_offset(static_cast<int>(bank)); }

    // `bank` at `addr` through its `noc` endpoint, the one a seat on that NoC must name.
    abi::NocEndpoint dram_endpoint(uint32_t bank, uint64_t addr, uint32_t noc) const {
        const CoreCoord endpoint = soc->get_preferred_worker_core_for_dram_view(static_cast<int>(bank), noc);
        return {bank_offset(bank) + addr, abi::noc_xy(endpoint.x, endpoint.y)};
    }

    void write_dram(uint32_t bank, uint64_t addr, const void* data, uint32_t size) {
        umd.write_to_device(data, size, chip_id, noc0_endpoint(bank), bank_offset(bank) + addr);
    }
    void read_dram(uint32_t bank, uint64_t addr, void* data, uint32_t size) {
        umd.read_from_device(data, chip_id, noc0_endpoint(bank), bank_offset(bank) + addr, size);
    }

    tt::umd::Cluster umd;
    std::optional<metal_SocDescriptor> soc;

private:
    tt::umd::CoreCoord noc0_endpoint(uint32_t bank) const {
        const CoreCoord endpoint = soc->get_preferred_worker_core_for_dram_view(static_cast<int>(bank), 0);
        return {endpoint.x, endpoint.y, tt::CoreType::DRAM, tt::CoordSystem::TRANSLATED};
    }
};

// Host memory the service copies to and from. Declare it before the Client that copies into it.
class HostMemory {
public:
    HostMemory(Device& device, size_t size) :
        buffer_(internal::drisc_service::allocate_host_buffer(device.umd, chip_id, size, device_addr_)) {}
    uint32_t* at(uint64_t offset) { return static_cast<uint32_t*>(buffer_->get_va()) + offset / sizeof(uint32_t); }
    uint64_t device_addr(uint64_t offset) const { return device_addr_ + offset; }

private:
    uint64_t device_addr_ = 0;
    std::unique_ptr<tt::umd::SysmemBuffer> buffer_;
};

// Issues verified copies through one Client, each command in its own DRAM and host slots. Its DRAM lives in region
// `region` of every bank, so clients with distinct regions never touch each other's data.
class Exerciser {
public:
    Exerciser(Device& device, Client& client, uint32_t region, uint64_t seed) :
        device_(device),
        client_(client),
        host_(device, uint64_t{host_slots} * slot_size),
        base_(dram_test_offset + region * region_size),
        rng_(seed),
        next_dram_(device.num_banks(), 0) {}

    // Stages and issues `count` commands of `op` on seat (`bank`, `noc`), one by one or as one batch.
    void start(uint32_t bank, uint32_t noc, Op op, uint32_t count, bool batch) {
        TT_FATAL(count <= max_round_commands, "a round runs at most {} commands", max_round_commands);
        TT_FATAL(started_ == nullptr, "finish() the started round first");
        started_ = &client_.seat(bank, noc);
        started_name_ = fmt::format("{} on bank {} NoC{} ({})", op_name(op), bank, noc, batch ? "batch" : "single");
        std::vector<Copy> copies;
        copies.reserve(count);
        for (uint32_t i = 0; i < count; i++) {
            copies.push_back(stage(op, bank, checks_));
        }
        if (batch) {
            issue_with_room(*started_, [&] { return started_->issue_batch(copies); });
        } else {
            for (const Copy& copy : copies) {
                issue_with_room(*started_, [&] { return started_->issue(copy); });
            }
        }
    }

    // A random round on seat (`bank`, `noc`).
    void start_random(uint32_t bank, uint32_t noc) {
        const Op op = all_ops[below(all_ops.size())];
        const auto count = 1 + static_cast<uint32_t>(below(max_round_commands));
        start(bank, noc, op, count, below(2) == 0);
    }

    // Drains the started round and checks it. Returns the first mismatch, or empty.
    std::string finish() {
        started_->drain(drain_timeout);
        started_ = nullptr;
        std::vector<Check> checks = std::move(checks_);
        checks_.clear();
        for (const Check& check : checks) {
            const std::string mismatch = verify(check);
            if (!mismatch.empty()) {
                return started_name_ + ": " + mismatch;
            }
        }
        return {};
    }

    std::string round(uint32_t bank, uint32_t noc, Op op, uint32_t count, bool batch) {
        start(bank, noc, op, count, batch);
        return finish();
    }

private:
    struct Check {
        bool host;  // the data lands in host memory, at `addr` = host offset; else in DRAM `bank` at `addr`
        uint32_t bank;
        uint64_t addr;
        uint32_t size;
        uint64_t nonce;
        uint32_t key_bank;  // where the source pattern was keyed
        uint64_t key_addr;
    };

    uint64_t below(uint64_t n) { return std::uniform_int_distribution<uint64_t>(0, n - 1)(rng_); }

    uint32_t random_size() {
        if (below(2) == 0) {
            return edge_sizes[below(edge_sizes.size())];
        }
        return static_cast<uint32_t>(abi::NOC_ALIGNMENT * (1 + below(slot_size / abi::NOC_ALIGNMENT)));
    }

    uint64_t next_dram(uint32_t bank) { return base_ + (next_dram_[bank]++ % dram_slots) * uint64_t{slot_size}; }
    uint64_t next_host() { return (next_host_++ % host_slots) * uint64_t{slot_size}; }

    void seed_dram(uint32_t bank, uint64_t addr, uint32_t size, uint64_t nonce) {
        std::vector<uint32_t> words(size / sizeof(uint32_t));
        fill_pattern(words.data(), size, nonce, bank, addr);
        device_.write_dram(bank, addr, words.data(), size);
    }

    // A copy of `op` for a seat of `bank`. Op::local stays in the bank, so the seat runs it on the DMA engine.
    Copy stage(Op op, uint32_t bank, std::vector<Check>& checks) {
        const uint32_t size = random_size();
        const uint64_t nonce = next_nonce();
        switch (op) {
            case Op::h2d: {
                const uint64_t host = next_host();
                const uint64_t addr = next_dram(bank);
                fill_pattern(host_.at(host), size, nonce, bank, addr);
                checks.push_back({false, bank, addr, size, nonce, bank, addr});
                return {client_.host(host_.device_addr(host)), client_.dram(bank, addr), size};
            }
            case Op::d2h: {
                const uint64_t addr = next_dram(bank);
                const uint64_t host = next_host();
                seed_dram(bank, addr, size, nonce);
                std::memset(host_.at(host), 0, size);
                checks.push_back({true, 0, host, size, nonce, bank, addr});
                return {client_.dram(bank, addr), client_.host(host_.device_addr(host)), size};
            }
            case Op::d2d: {
                const uint64_t src_addr = next_dram(bank);
                const auto dst_bank = static_cast<uint32_t>(below(device_.num_banks()));
                const uint64_t dst_addr = next_dram(dst_bank);
                seed_dram(bank, src_addr, size, nonce);
                checks.push_back({false, dst_bank, dst_addr, size, nonce, bank, src_addr});
                return {client_.dram(bank, src_addr), client_.dram(dst_bank, dst_addr), size};
            }
            case Op::local: {
                const uint64_t src_addr = next_dram(bank);
                const uint64_t dst_addr = next_dram(bank);
                seed_dram(bank, src_addr, size, nonce);
                checks.push_back({false, bank, dst_addr, size, nonce, bank, src_addr});
                return {client_.dram(bank, src_addr), client_.dram(bank, dst_addr), size};
            }
        }
        TT_THROW("unknown op {}", static_cast<uint32_t>(op));
    }

    std::string verify(const Check& check) {
        if (check.host) {
            return pattern_mismatch(host_.at(check.addr), check.size, check.nonce, check.key_bank, check.key_addr);
        }
        std::vector<uint32_t> words(check.size / sizeof(uint32_t));
        device_.read_dram(check.bank, check.addr, words.data(), check.size);
        const std::string mismatch =
            pattern_mismatch(words.data(), check.size, check.nonce, check.key_bank, check.key_addr);
        return mismatch.empty() ? mismatch
                                : fmt::format("into bank {} DRAM {:#x}: {}", check.bank, check.addr, mismatch);
    }

    template <typename F>
    static void issue_with_room(const SeatClient& seat, F&& try_issue) {
        const auto deadline = std::chrono::steady_clock::now() + drain_timeout;
        while (!try_issue()) {
            TT_FATAL(
                std::chrono::steady_clock::now() < deadline,
                "the queue stayed full for {} ms with {} in flight",
                drain_timeout.count(),
                seat.in_flight());
        }
    }

    Device& device_;
    Client& client_;
    HostMemory host_;
    uint64_t base_;
    std::mt19937_64 rng_;
    std::vector<uint32_t> next_dram_;
    uint32_t next_host_ = 0;
    SeatClient* started_ = nullptr;
    std::string started_name_;
    std::vector<Check> checks_;
};

template <typename F>
bool wait_until(std::chrono::milliseconds timeout, F&& done) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!done()) {
        if (std::chrono::steady_clock::now() >= deadline) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

// Empty when the seat's kernel stops within stop_timeout and leaves its NIUs as DRISC firmware does.
std::string check_stopped(Device& device, const Seat& seat) {
    const DriscCore core = device.core(seat);
    const auto state = [&] { return core.read_l1_u32(abi::L1CommandBlockLayout::state_addr); };
    if (!wait_until(stop_timeout, [&] { return state() == abi::SERVICE_STOPPED; })) {
        return fmt::format(
            "bank {} NoC{} seat {} did not stop: state {:#x}", seat.bank, seat.noc, seat.translated.str(), state());
    }
    const std::array<uint32_t, NUM_NOCS> cfg = core.read_niu_cfg();
    for (uint32_t niu = 0; niu < cfg.size(); niu++) {
        const bool noc2axi = (cfg[niu] & niu_cfg_noc2axi) != 0;
        if (noc2axi != (((seat.noc2axi_mask >> niu) & 1u) != 0)) {
            return fmt::format(
                "bank {} NoC{} seat {} stopped with NIU{} cfg {:#x}, mask {:#x}",
                seat.bank,
                seat.noc,
                seat.translated.str(),
                niu,
                cfg[niu],
                seat.noc2axi_mask);
        }
    }
    return {};
}

bool heartbeat_moves(const SeatClient& seat) {
    const uint32_t before = seat.heartbeat();
    return wait_until(std::chrono::milliseconds(1000), [&] { return seat.heartbeat() != before; });
}

// Loads the service on `seat` and starts it with `block`, after filling in the header fields the seat decides.
void launch(Device& device, const Seat& seat, abi::L1CommandBlock block) {
    const DriscCore core = device.core(seat);
    ll_api::ElfFile image;
    image.ReadImage(fmt::format(
        "{}runtime/hw/lib/blackhole/drisc_service_noc{}.elf",
        internal::drisc_service::runtime_options().get_root_dir(),
        seat.noc));
    core.load(image);
    block.header.state = abi::SERVICE_BOOTING;
    block.header.bank_size = seat.bank_size;
    std::copy(seat.bank_noc_xy_addr.begin(), seat.bank_noc_xy_addr.end(), block.header.bank_noc_xy_addr);
    block.header.noc2axi_niu_mask = seat.noc2axi_mask;
    std::copy(seat.mpfe_ports.begin(), seat.mpfe_ports.end(), block.header.mpfe_ports);
    core.write_l1(abi::L1CommandBlockLayout::base_addr, &block, sizeof(block));
    core.start();
}

// A pipe from one seat to rings in the L1 of `receivers` Tensix cores, on a Client attached with a device control page.
// The test plays both ends: it issues CMD_STREAMs as an on-device issuer would, and consumes the rings as the
// receivers would, checking every block before returning its credits.
class StreamPipe {
public:
    static constexpr uint64_t l1_base = MEM_L1_SIZE / 4;
    static constexpr uint64_t page_addr = l1_base;  // control page, on receiver 0
    static constexpr uint64_t sent_addr = l1_base + abi::CONTROL_PAGE_SIZE;
    static constexpr uint64_t ring_addr = sent_addr + abi::CONTROL_PAGE_SIZE;
    static constexpr uint32_t dram_bank = 0;
    static constexpr uint32_t dram_region = 4;  // past the regions Exercisers use
    static constexpr uint32_t credit_bytes = 16;

    enum class Layout { contig, streaming, krow, krow_gaps };
    struct Stream {
        Layout layout;
        uint32_t block_bytes;
        uint32_t blocks;
        uint32_t row_bytes = 0;  // KRowMajor: one receiver's part of a row
    };

    // `num_receivers` is what the config page says; at most 8 rings exist.
    StreamPipe(
        Device& device,
        uint32_t noc,
        uint32_t num_receivers,
        uint32_t ring_bytes,
        uint8_t stream_opts = 0,
        bool paced = false) :
        device_(device),
        core_(device.core(device.seats(dram_bank)[noc])),
        ring_bytes_(ring_bytes),
        stream_opts_(stream_opts),
        tensix_(device.soc->get_cores(tt::CoreType::TENSIX, tt::CoordSystem::TRANSLATED)),
        receivers_(std::min(num_receivers, abi::STREAM_MAX_RECV)) {
        const abi::ControlPage empty_page{};
        device_.umd.write_to_device(&empty_page, sizeof(empty_page), chip_id, tensix_[0], page_addr);
        client_.emplace(
            device_.umd,
            chip_id,
            std::vector<uint32_t>{dram_bank},
            IssuePath::Shared,
            MpfeWeights{},
            [&](uint32_t /*bank*/, uint32_t seat_noc) -> std::optional<DeviceControlPage> {
                if (seat_noc != noc) {
                    return std::nullopt;
                }
                return DeviceControlPage{page_addr, abi::noc_xy(tensix_[0].x, tensix_[0].y), paced};
            });
        seat_ = client_->seat(dram_bank, noc).device_seat();
        if (paced) {
            core_.write_l1_u32(seat_.run_addr, 1);
        }

        std::vector<uint32_t> config(config_bytes / sizeof(uint32_t), 0);
        config[REMOTE_DFB_CFG_IS_SENDER] = 1;
        config[REMOTE_DFB_CFG_NUM_RECEIVERS] = num_receivers;
        config[REMOTE_DFB_CFG_FIFO_START] = ring_addr;
        config[REMOTE_DFB_CFG_FIFO_SIZE] = ring_bytes;
        config[PREFETCHER_PIPE_CFG_FIFO_PTR_CHECKPOINT] = ring_addr;
        config[PREFETCHER_PIPE_CFG_NOC_XY_OFFSET] = xy_offset;
        config[PREFETCHER_PIPE_CFG_PAGES_SENT_OFFSET] = local_sent_offset;
        config[PREFETCHER_PIPE_CFG_PAGES_ACKED_OFFSET] = acked_offset;
        config[PREFETCHER_PIPE_CFG_PEER_COUNTER_OFFSET] = static_cast<uint32_t>(sent_addr) - config_addr;
        for (uint32_t r = 0; r < num_receivers; r++) {
            config[xy_offset / sizeof(uint32_t) + 2 * r] = tensix_[r].x;
            config[xy_offset / sizeof(uint32_t) + 2 * r + 1] = tensix_[r].y;
        }
        core_.write_l1(config_addr, config.data(), config_bytes);
        const std::vector<uint32_t> no_credits(abi::STREAM_MAX_RECV * credit_bytes / sizeof(uint32_t), 0);
        const std::vector<uint32_t> poison(ring_bytes / sizeof(uint32_t), 0xDEADBEEF);
        for (uint32_t r = 0; r < receivers_.size(); r++) {
            device_.umd.write_to_device(
                no_credits.data(), no_credits.size() * sizeof(uint32_t), chip_id, tensix_[r], sent_addr);
            device_.umd.write_to_device(poison.data(), ring_bytes, chip_id, tensix_[r], ring_addr);
        }
    }

    // Seeds DRAM for `stream`, issues it, and queues the blocks each receiver must see.
    void issue(const Stream& stream) {
        const auto count = static_cast<uint32_t>(receivers_.size());
        const bool krow = stream.layout == Layout::krow || stream.layout == Layout::krow_gaps;
        // krow_gaps leaves a hole after each row, which keeps the kernel off its contiguous-row path.
        const uint32_t row_stride = (count + (stream.layout == Layout::krow_gaps ? 1 : 0)) * stream.row_bytes;
        const uint32_t rows = krow ? stream.block_bytes / stream.row_bytes : 0;
        const uint32_t slab_bytes = stream.blocks * stream.block_bytes;
        const uint32_t dram_bytes = krow ? stream.blocks * rows * row_stride : count * slab_bytes;
        const uint64_t dram_addr = next_dram_;
        next_dram_ += dram_bytes;
        TT_FATAL(next_dram_ <= dram_test_offset + (dram_region + 1) * region_size, "the stream region is full");
        const uint64_t nonce = next_nonce();
        std::vector<uint32_t> words(dram_bytes / sizeof(uint32_t));
        fill_pattern(words.data(), dram_bytes, nonce, dram_bank, dram_addr);
        device_.write_dram(dram_bank, dram_addr, words.data(), dram_bytes);

        abi::StreamDesc desc{};
        desc.dram_src_base = device_.bank_offset(dram_bank) + dram_addr;
        desc.dram_recv_stride = krow ? row_stride : slab_bytes;
        desc.dram_layer_blocks = config_addr;
        desc.recv_sent_l1_addr = stream.row_bytes;
        desc.block_bytes = stream.block_bytes;
        desc.total_blocks = stream.blocks;
        desc.pipe_flags = abi::STREAM_PIPE_ENABLE;
        if (krow) {
            desc.pipe_flags |= abi::STREAM_PIPE_KROW;
        }
        if (stream.layout == Layout::streaming) {
            desc.pipe_flags |= abi::STREAM_PIPE_STREAMING;
        }
        const uint32_t usable = ring_bytes_ - ring_bytes_ % stream.block_bytes;
        for (uint32_t r = 0; r < count; r++) {
            Receiver& receiver = receivers_[r];
            // The sender first moves its write pointer to a block boundary, and pays for the skipped bytes in credits.
            uint32_t aligned = (receiver.wr + stream.block_bytes - 1) / stream.block_bytes * stream.block_bytes;
            uint32_t skipped = aligned - receiver.wr;
            if (aligned >= usable) {
                aligned = 0;
                skipped = ring_bytes_ - receiver.wr;
            }
            if (stream.block_bytes != applied_block_bytes_ && skipped != 0) {
                receiver.wr = aligned;
                receiver.expected.push_back({skipped / credit_bytes, 0, {}});
            }
            const uint32_t rotation = stream.layout == Layout::streaming ? (r + 1) % stream.blocks : 0;
            desc.recv_noc_xy[r] = static_cast<uint16_t>(rotation);
            for (uint32_t b = 0; b < stream.blocks; b++) {
                Block block{stream.block_bytes / credit_bytes, receiver.wr, {}};
                const uint32_t dram_block = (rotation + b) % stream.blocks;
                if (krow) {
                    for (uint32_t row = 0; row < rows; row++) {
                        const auto first =
                            words.begin() + ((b * rows + row) * row_stride + r * stream.row_bytes) / sizeof(uint32_t);
                        block.words.insert(block.words.end(), first, first + stream.row_bytes / sizeof(uint32_t));
                    }
                } else {
                    const auto first =
                        words.begin() + (r * slab_bytes + dram_block * stream.block_bytes) / sizeof(uint32_t);
                    block.words.assign(first, first + stream.block_bytes / sizeof(uint32_t));
                }
                receiver.wr += stream.block_bytes;
                if (receiver.wr == usable) {
                    receiver.wr = 0;
                    block.units += (ring_bytes_ - usable) / credit_bytes;
                }
                receiver.expected.push_back(std::move(block));
            }
        }
        applied_block_bytes_ = stream.block_bytes;
        issue(desc);
    }

    // Completes once every receiver has returned every credit it was sent.
    void issue_drain() {
        abi::StreamDesc desc{};
        desc.dram_layer_blocks = config_addr;
        desc.pipe_flags = abi::STREAM_PIPE_ENABLE | abi::STREAM_PIPE_DRAIN;
        issue(desc);
    }

    void issue(abi::StreamDesc desc) {
        TT_FATAL(issued_ - done_count() < l1::STREAM_DESC_SLOTS, "every descriptor slot is in use");
        desc.stream_opts = stream_opts_;
        const uint32_t desc_addr = l1::stream_desc_addr(seat_.slot, issued_ % l1::STREAM_DESC_SLOTS);
        core_.write_l1(desc_addr, &desc, sizeof(desc));
        const abi::KernelCommand command{
            .src_addr = desc_addr,
            .dst_addr = 0,
            .size = sizeof(desc),
            .src_noc_xy_addr = 0,
            .dst_noc_xy_addr = static_cast<uint16_t>(abi::CMD_STREAM << abi::CMD_KIND_SHIFT)};
        core_.write_l1(
            seat_.command_queue_addr + (issued_ % abi::CLIENT_QUEUE_CAPACITY) * sizeof(command),
            &command,
            sizeof(command));
        tt_driver_atomics::sfence();
        core_.write_l1_u32(seat_.doorbell_addr, ++issued_);
    }

    // One pass over the receivers: checks each block whose credits have arrived and, if `ack`, returns its credits.
    // Returns the first mismatch, or empty.
    std::string consume(bool ack = true) {
        for (uint32_t r = 0; r < receivers_.size(); r++) {
            Receiver& receiver = receivers_[r];
            const uint32_t sent_units = sent(r);
            while (receiver.next < receiver.expected.size()) {
                const Block& block = receiver.expected[receiver.next];
                if (sent_units - receiver.received < block.units) {
                    break;
                }
                std::vector<uint32_t> landed(block.words.size());
                if (!landed.empty()) {
                    device_.umd.read_from_device(
                        landed.data(),
                        chip_id,
                        tensix_[r],
                        ring_addr + block.ring_offset,
                        landed.size() * sizeof(uint32_t));
                }
                const auto [got, want] = std::mismatch(landed.begin(), landed.end(), block.words.begin());
                if (got != landed.end()) {
                    return fmt::format(
                        "receiver {} item {} at ring {:#x}: byte {:#x} is {:#x}, expected {:#x}",
                        r,
                        receiver.next,
                        block.ring_offset,
                        (got - landed.begin()) * sizeof(uint32_t),
                        *got,
                        *want);
                }
                receiver.received += block.units;
                receiver.next++;
                if (ack) {
                    core_.write_l1_u32(config_addr + acked_offset + r * credit_bytes, receiver.received);
                }
            }
        }
        return {};
    }

    // Consumes until every issued command has completed, then checks no receiver was sent too much or too little.
    std::string finish() {
        std::string problem;
        const bool done = wait_until(drain_timeout, [&] {
            problem = consume();
            return !problem.empty() || (done_count() == issued_ && all_consumed());
        });
        if (!problem.empty()) {
            return problem;
        }
        if (!done) {
            return fmt::format("done_count {} of {}: {}", done_count(), issued_, describe_state());
        }
        for (uint32_t r = 0; r < receivers_.size(); r++) {
            if (sent(r) != receivers_[r].received) {
                return fmt::format("receiver {} was sent {} units, expected {}", r, sent(r), receivers_[r].received);
            }
        }
        return {};
    }

    uint32_t done_count() const {
        abi::ControlPage page{};
        device_.umd.read_from_device(&page, chip_id, tensix_[0], page_addr, sizeof(page));
        return page.done_count;
    }
    uint32_t sent(uint32_t r) const {
        uint32_t units = 0;
        device_.umd.read_from_device(&units, chip_id, tensix_[r], sent_addr + r * credit_bytes, sizeof(units));
        return units;
    }
    uint32_t refused() const { return core_.read_l1_u32(abi::L1CommandBlockLayout::stream_refused_addr); }
    uint32_t slot() const { return seat_.slot; }
    std::string describe_state() { return client_->seat(dram_bank, seat_.noc).describe_state(); }
    void detach() { client_.reset(); }

    static constexpr uint32_t config_addr = l1::TP_SENDER_STATE_START;

private:
    // Config page: header, receiver coords, then the sent and acked counters, each with room for 16 receivers.
    static constexpr uint32_t xy_offset = 64;
    static constexpr uint32_t local_sent_offset = 256;
    static constexpr uint32_t acked_offset = 512;
    static constexpr uint32_t config_bytes = 768;
    static_assert(config_bytes <= l1::TP_SENDER_STATE_SIZE);
    static_assert(PREFETCHER_PIPE_CONFIG_HEADER_WORDS * sizeof(uint32_t) <= xy_offset);

    // A credit the receiver must see, and the block it publishes; no words for a skipped stretch of the ring.
    struct Block {
        uint32_t units;
        uint32_t ring_offset;
        std::vector<uint32_t> words;
    };
    struct Receiver {
        uint32_t wr = 0;        // ring offset of the next block issued
        uint32_t received = 0;  // units
        size_t next = 0;        // in `expected`
        std::vector<Block> expected;
    };

    bool all_consumed() const {
        return std::all_of(
            receivers_.begin(), receivers_.end(), [](const Receiver& r) { return r.next == r.expected.size(); });
    }

    Device& device_;
    DriscCore core_;
    uint32_t ring_bytes_;
    uint8_t stream_opts_;
    std::vector<tt::umd::CoreCoord> tensix_;
    std::vector<Receiver> receivers_;
    std::optional<Client> client_;
    internal::drisc_service::DeviceSeat seat_;
    uint32_t issued_ = 0;
    uint32_t applied_block_bytes_ = 0;
    uint64_t next_dram_ = dram_test_offset + dram_region * region_size;
};

// The ways a stream leaves a bank: each seat over its own NoC, and the free-tile seat over NoC0.
struct StreamRoute {
    uint32_t noc;
    uint8_t stream_opts;
};
constexpr std::array<StreamRoute, 3> stream_routes = {{{0, 0}, {1, 0}, {1, abi::STREAM_OPT_NOC0}}};

// ---- Tests ---------------------------------------------------------------------------------------------------------

class DriscService : public ::testing::Test {
protected:
    static void SetUpTestSuite() { device_ = std::make_unique<Device>(); }
    static void TearDownTestSuite() { device_.reset(); }
    void SetUp() override {
        if (!device_->blackhole()) {
            GTEST_SKIP() << "The DRISC service is Blackhole-only";
        }
    }

    static Device& device() { return *device_; }
    static uint32_t last_bank() { return device().num_banks() - 1; }
    static std::vector<uint32_t> all_banks() {
        std::vector<uint32_t> banks(device().num_banks());
        std::iota(banks.begin(), banks.end(), 0);
        return banks;
    }
    // Client is neither copyable nor movable, so tests hold it in an optional and reset() it to detach.
    static void attach(
        std::optional<Client>& client, std::vector<uint32_t> banks, IssuePath issue_path = IssuePath::Window) {
        client.emplace(device().umd, chip_id, std::move(banks), issue_path);
    }

    static void expect_all_stopped(const std::vector<uint32_t>& banks) {
        for (const uint32_t bank : banks) {
            for (const Seat& seat : device().seats(bank)) {
                const std::string problem = check_stopped(device(), seat);
                EXPECT_TRUE(problem.empty()) << problem;
            }
        }
    }

private:
    static inline std::unique_ptr<Device> device_;
};

// With no client, the kernel boots, sets its NIU modes, stamps its build block, scans its slots and stops. Both NIUs
// start in NOC2AXI mode, so the mode check fails unless the kernel set them.
TEST_F(DriscService, KernelWithNoClientBootsAndStops) {
    for (const Seat& seat : device().seats(0)) {
        const std::optional<internal::drisc_service::SeatLock> lock =
            internal::drisc_service::SeatLock::try_acquire_client(seat.id);
        ASSERT_TRUE(lock.has_value() && lock->sole()) << "bank 0's NoC" << seat.noc << " seat is in use";
        const DriscCore core = device().core(seat);
        core.force_stop();
        const std::array<uint32_t, NUM_NOCS> cfg = core.read_niu_cfg();
        for (uint32_t niu = 0; niu < cfg.size(); niu++) {
            const uint32_t noc2axi = cfg[niu] | niu_cfg_noc2axi;
            device().umd.write_to_device_reg(
                &noc2axi, sizeof(noc2axi), chip_id, seat.translated, NOC_CFG(NIU_CFG_0) + niu * NOC_INSTANCE_OFFSET);
        }
        launch(device(), seat, {});
        const std::string problem = check_stopped(device(), seat);
        EXPECT_TRUE(problem.empty()) << problem;
        abi::KernelBuildBlock build{};
        core.read_l1(abi::L1CommandBlockLayout::build_addr, &build, sizeof(build));
        EXPECT_EQ(build.magic, abi::BUILD_BLOCK_MAGIC) << "NoC" << seat.noc;
        EXPECT_EQ(build.abi_version, abi::ABI_VERSION) << "NoC" << seat.noc;
        EXPECT_GT(core.read_l1_u32(abi::L1CommandBlockLayout::heartbeat_addr), 0u)
            << "NoC" << seat.noc << " never scanned its slots";
        for (uint32_t p = 0; p < abi::MPFE_NUM_PORTS; p++) {
            const uint32_t status = core.read_l1_u32(abi::L1CommandBlockLayout::mpfe_status_addr(p));
            if (seat.noc == 0) {
                EXPECT_EQ(status, 0u) << "NoC1-endpoint-tile seat must not access MC registers (port idx " << p << ")";
            } else {
                EXPECT_EQ((status >> abi::MPFE_STATUS_PORT_SHIFT) & abi::MPFE_STATUS_PORT_MASK, seat.mpfe_ports[p])
                    << "free-tile seat port idx " << p << " mpfe_status=" << std::hex << status;
                EXPECT_EQ(status & abi::MPFE_STATUS_MISMATCH_BIT, 0u)
                    << "free-tile seat port idx " << p << " mpfe_status=" << std::hex << status;
                EXPECT_NE(status & abi::MPFE_STATUS_WRITTEN_BIT, 0u)
                    << "free-tile seat boot should reset the MC register (port idx " << p << ")";
                EXPECT_EQ((status >> abi::MPFE_STATUS_EXPECTED_SHIFT) & abi::MPFE_STATUS_EXPECTED_MASK, 0u);
                EXPECT_EQ(status & abi::MPFE_STATUS_OBSERVED_MASK, 0u);
            }
        }
    }
}

// A client written against the ABI alone. It attaches at launch, has a CMD_LOCAL, a CMD_SINGLE and three CMD_BATCHes
// served, reads their completions from a control page in Tensix L1 rather than pinned host memory, and detaches.
// Each batch list is longer than two of the kernel's 8-entry window halves and ends in a partial one, so the kernel
// pulls it in three pieces and reuses its pull TRIDs.
TEST_F(DriscService, KernelServesSlotCommands) {
    const Seat seat = device().seats(0)[0];
    const std::optional<internal::drisc_service::SeatLock> lock =
        internal::drisc_service::SeatLock::try_acquire_client(seat.id);
    ASSERT_TRUE(lock.has_value() && lock->sole()) << "bank 0's NoC1-endpoint-tile seat is in use";
    const DriscCore core = device().core(seat);
    core.force_stop();

    constexpr uint32_t bytes = 64 * 1024 + 48;  // several kernel chunks, and not a whole number of them
    constexpr uint64_t src_offset = 0;
    constexpr uint64_t local_dst_offset = 1024 * 1024;
    const CoreCoord view_endpoint = device().soc->get_preferred_worker_core_for_dram_view(seat.bank, 0);
    const tt::umd::CoreCoord bank{view_endpoint.x, view_endpoint.y, tt::CoreType::DRAM, tt::CoordSystem::TRANSLATED};
    const tt::umd::CoreCoord tensix = device().soc->get_cores(tt::CoreType::TENSIX, tt::CoordSystem::TRANSLATED).at(0);
    const uint32_t tensix_xy = abi::noc_xy(tensix.x, tensix.y);
    constexpr uint64_t page_addr = MEM_L1_SIZE / 2;
    constexpr uint64_t single_dst_addr = page_addr + abi::CONTROL_PAGE_SIZE;
    constexpr uint32_t batches = 3;
    constexpr uint32_t batch_entries = 17;
    constexpr uint32_t batch_copies = batches * batch_entries;
    constexpr uint32_t entry_bytes = 256;
    constexpr uint32_t batch_bytes = batch_copies * entry_bytes;
    constexpr uint64_t batch_src_offset = 2 * 1024 * 1024;
    constexpr uint64_t batch_local_dst_offset = 3 * 1024 * 1024;
    constexpr uint64_t batch_lists_addr = single_dst_addr + 128 * 1024;
    constexpr uint64_t batch_single_dst_addr = batch_lists_addr + batches * abi::BATCH_SLOT_SIZE;
    static_assert(single_dst_addr + bytes <= batch_lists_addr);
    static_assert(batch_lists_addr % abi::NOC_ALIGNMENT == 0);

    std::vector<uint8_t> pattern(bytes);
    for (uint32_t i = 0; i < bytes; i++) {
        pattern[i] = static_cast<uint8_t>(i * 7 + 1);
    }
    const std::vector<uint8_t> zeros(bytes);
    const abi::ControlPage empty_page{};
    device().umd.write_to_device(pattern.data(), bytes, chip_id, bank, src_offset);
    device().umd.write_to_device(zeros.data(), bytes, chip_id, bank, local_dst_offset);
    device().umd.write_to_device(zeros.data(), bytes, chip_id, tensix, single_dst_addr);
    device().umd.write_to_device(&empty_page, sizeof(empty_page), chip_id, tensix, page_addr);

    std::vector<uint32_t> batch_pattern(batch_bytes / sizeof(uint32_t));
    for (uint32_t i = 0; i < batch_pattern.size(); i++) {
        batch_pattern[i] = i * 2654435761u;
    }
    const std::vector<uint8_t> batch_zeros(batch_bytes);
    device().umd.write_to_device(batch_pattern.data(), batch_bytes, chip_id, bank, batch_src_offset);
    device().umd.write_to_device(batch_zeros.data(), batch_bytes, chip_id, bank, batch_local_dst_offset);
    device().umd.write_to_device(batch_zeros.data(), batch_bytes, chip_id, tensix, batch_single_dst_addr);
    // Every third entry is a CMD_LOCAL; the rest copy to Tensix L1.
    const auto is_local = [](uint32_t i) { return i % 3 == 2; };
    std::vector<abi::KernelCommand> lists(batch_copies);
    for (uint32_t i = 0; i < batch_copies; i++) {
        const uint64_t offset = uint64_t{i} * entry_bytes;
        lists[i] = is_local(i) ? abi::make_local_command(
                                     batch_src_offset + offset, batch_local_dst_offset + offset, entry_bytes)
                               : abi::make_single_command(
                                     abi::NocEndpoint{batch_src_offset + offset, seat.bank_noc_xy_addr[0]},
                                     abi::NocEndpoint{batch_single_dst_addr + offset, tensix_xy},
                                     entry_bytes);
    }

    constexpr uint32_t slot = 0;
    constexpr uint32_t gen = 1;
    abi::L1CommandBlock block{};
    block.slots[slot].control_page = abi::NocEndpoint{page_addr, tensix_xy};
    block.slots[slot].request = abi::slot_word(abi::SLOT_ATTACH, gen);
    launch(device(), seat, block);
    const auto ack = [&] { return core.read_l1_u32(abi::L1CommandBlockLayout::ack_addr(slot)); };
    ASSERT_TRUE(wait_until(reply_timeout, [&] { return ack() == abi::slot_word(abi::SLOT_ATTACH, gen); }))
        << "not attached: ack " << ack();

    std::vector<abi::KernelCommand> commands{
        abi::make_local_command(src_offset, local_dst_offset, bytes),
        abi::make_single_command(
            abi::NocEndpoint{src_offset, seat.bank_noc_xy_addr[0]},
            abi::NocEndpoint{single_dst_addr, tensix_xy},
            bytes),
    };
    for (uint32_t b = 0; b < batches; b++) {
        const uint64_t list_addr = batch_lists_addr + b * abi::BATCH_SLOT_SIZE;
        device().umd.write_to_device(
            &lists[b * batch_entries], batch_entries * sizeof(abi::KernelCommand), chip_id, tensix, list_addr);
        commands.push_back(abi::make_batch_command(abi::NocEndpoint{list_addr, tensix_xy}, batch_entries));
    }
    core.write_l1(
        abi::L1CommandBlockLayout::command_queue_addr(slot),
        commands.data(),
        commands.size() * sizeof(abi::KernelCommand));
    const uint32_t doorbell = static_cast<uint32_t>(commands.size());
    core.write_l1(abi::L1CommandBlockLayout::doorbell_addr(slot), &doorbell, sizeof(doorbell));
    const auto done_count = [&] {
        abi::ControlPage page{};
        device().umd.read_from_device(&page, chip_id, tensix, page_addr, sizeof(page));
        return page.done_count;
    };
    EXPECT_TRUE(wait_until(reply_timeout, [&] { return done_count() == doorbell; }))
        << "done_count " << done_count() << " of " << doorbell;

    std::vector<uint8_t> local_dst(bytes);
    device().umd.read_from_device(local_dst.data(), chip_id, bank, local_dst_offset, bytes);
    EXPECT_EQ(local_dst, pattern) << "CMD_LOCAL";
    std::vector<uint8_t> single_dst(bytes);
    device().umd.read_from_device(single_dst.data(), chip_id, tensix, single_dst_addr, bytes);
    EXPECT_EQ(single_dst, pattern) << "CMD_SINGLE";
    std::vector<uint32_t> batch_local_dst(batch_pattern.size());
    device().umd.read_from_device(batch_local_dst.data(), chip_id, bank, batch_local_dst_offset, batch_bytes);
    std::vector<uint32_t> batch_single_dst(batch_pattern.size());
    device().umd.read_from_device(batch_single_dst.data(), chip_id, tensix, batch_single_dst_addr, batch_bytes);
    constexpr uint32_t entry_words = entry_bytes / sizeof(uint32_t);
    for (uint32_t i = 0; i < batch_copies; i++) {
        const auto first = static_cast<std::ptrdiff_t>(i) * entry_words;
        const std::vector<uint32_t>& dst = is_local(i) ? batch_local_dst : batch_single_dst;
        EXPECT_TRUE(std::equal(dst.begin() + first, dst.begin() + first + entry_words, batch_pattern.begin() + first))
            << "batch " << i / batch_entries << " entry " << i % batch_entries;
    }
    const auto free_pull_trids = [&] { return core.read_l1_u32(abi::L1CommandBlockLayout::free_pull_trid_count_addr); };
    EXPECT_TRUE(wait_until(reply_timeout, [&] { return free_pull_trids() == abi::PULL_TRIDS; }))
        << free_pull_trids() << " of " << abi::PULL_TRIDS << " pull TRIDs free";

    const uint32_t detach = abi::slot_word(abi::SLOT_DETACH, gen);
    core.write_l1(abi::L1CommandBlockLayout::exit_mailbox_addr(slot), &detach, sizeof(detach));
    EXPECT_TRUE(wait_until(reply_timeout, [&] { return ack() == abi::slot_word(abi::SLOT_FREED, gen); }))
        << "not freed: ack " << ack();
    const std::string problem = check_stopped(device(), seat);
    EXPECT_TRUE(problem.empty()) << problem;
}

// A request whose client has already written DETACH, as when a client dies while the kernel boots, is never attached:
// the kernel writes neither its ack nor its control page, and stops.
TEST_F(DriscService, KernelSkipsAttachAlreadyDetached) {
    const Seat seat = device().seats(0)[0];
    const std::optional<internal::drisc_service::SeatLock> lock =
        internal::drisc_service::SeatLock::try_acquire_client(seat.id);
    ASSERT_TRUE(lock.has_value() && lock->sole()) << "bank 0's NoC1-endpoint-tile seat is in use";
    const DriscCore core = device().core(seat);
    core.force_stop();

    const tt::umd::CoreCoord tensix = device().soc->get_cores(tt::CoreType::TENSIX, tt::CoordSystem::TRANSLATED).at(0);
    constexpr uint64_t page_addr = MEM_L1_SIZE / 2;
    constexpr uint32_t poison = 0xA5A5A5A5;
    abi::ControlPage page{.done_count = poison, .heartbeat = poison};
    device().umd.write_to_device(&page, sizeof(page), chip_id, tensix, page_addr);

    constexpr uint32_t slot = 0;
    constexpr uint32_t gen = 1;
    abi::L1CommandBlock block{};
    block.slots[slot].control_page = abi::NocEndpoint{page_addr, abi::noc_xy(tensix.x, tensix.y)};
    block.slots[slot].request = abi::slot_word(abi::SLOT_ATTACH, gen);
    block.slots[slot].exit_mailbox = abi::slot_word(abi::SLOT_DETACH, gen);
    launch(device(), seat, block);

    const std::string problem = check_stopped(device(), seat);
    EXPECT_TRUE(problem.empty()) << problem;
    EXPECT_EQ(core.read_l1_u32(abi::L1CommandBlockLayout::ack_addr(slot)), 0u)
        << "the kernel answered a request whose client had left";
    device().umd.read_from_device(&page, chip_id, tensix, page_addr, sizeof(page));
    EXPECT_EQ(page.done_count, poison) << "the kernel published to the control page of a client that had left";
    EXPECT_EQ(page.heartbeat, poison) << "the kernel published to the control page of a client that had left";
}

// Every seat copies in every direction, and names its bank as the SoC descriptor does.
TEST_F(DriscService, CopiesOnBothSeatsOfTwoBanks) {
    std::optional<Client> client;
    attach(client, {0, last_bank()});
    Exerciser exerciser(device(), *client, 0, 1);
    for (const uint32_t bank : client->banks()) {
        for (uint32_t noc = 0; noc < num_nocs; noc++) {
            const abi::NocEndpoint expected = device().dram_endpoint(bank, dram_test_offset, noc);
            const abi::NocEndpoint named =
                SeatClientAccess::impl(client->seat(bank, noc)).resolve(client->dram(bank, dram_test_offset));
            EXPECT_EQ(named.local_addr, expected.local_addr) << "bank " << bank << " NoC" << noc;
            EXPECT_EQ(named.noc_xy_addr, expected.noc_xy_addr) << "bank " << bank << " NoC" << noc;
            for (const Op op : all_ops) {
                for (const bool batch : {false, true}) {
                    const std::string mismatch = exerciser.round(bank, noc, op, max_round_commands, batch);
                    EXPECT_TRUE(mismatch.empty()) << mismatch;
                }
            }
        }
    }
    client.reset();
    expect_all_stopped({0, last_bank()});
}

// One DRAM->host copy issued on every seat of two banks, none drained on its own. Waiting with client.drain(), or on
// each seat's ticket with done(), returns only once every copy has landed.
TEST_F(DriscService, ClientDrainWaitsForEverySeat) {
    constexpr uint32_t copy_size = 1 << 20;
    const std::vector<uint32_t> banks{0, last_bank()};
    HostMemory host(device(), 2 * banks.size() * copy_size);
    std::optional<Client> client;
    attach(client, banks);
    const auto src = [](uint32_t noc) { return dram_test_offset + noc * copy_size; };
    for (const bool by_ticket : {false, true}) {
        SCOPED_TRACE(by_ticket ? "each seat's ticket" : "client drain");
        std::vector<uint64_t> nonces;
        std::vector<uint64_t> tickets;
        for (const uint32_t bank : client->banks()) {
            for (uint32_t noc = 0; noc < num_nocs; noc++) {
                const uint64_t nonce = next_nonce();
                std::vector<uint32_t> words(copy_size / sizeof(uint32_t));
                fill_pattern(words.data(), copy_size, nonce, bank, src(noc));
                device().write_dram(bank, src(noc), words.data(), copy_size);
                const std::optional<uint64_t> ticket = client->seat(bank, noc).issue(
                    {client->dram(bank, src(noc)),
                     client->host(host.device_addr(nonces.size() * copy_size)),
                     copy_size});
                ASSERT_TRUE(ticket) << "bank " << bank << " NoC" << noc;
                tickets.push_back(*ticket);
                nonces.push_back(nonce);
            }
        }
        if (by_ticket) {
            const auto deadline = std::chrono::steady_clock::now() + drain_timeout;
            uint32_t index = 0;
            for (const uint32_t bank : client->banks()) {
                for (uint32_t noc = 0; noc < num_nocs; noc++, index++) {
                    while (!client->seat(bank, noc).done(tickets[index])) {
                        ASSERT_LT(std::chrono::steady_clock::now(), deadline)
                            << "bank " << bank << " NoC" << noc << " ticket " << tickets[index] << " not done";
                    }
                }
            }
        } else {
            client->drain(drain_timeout);
        }
        uint32_t index = 0;
        for (const uint32_t bank : client->banks()) {
            for (uint32_t noc = 0; noc < num_nocs; noc++, index++) {
                EXPECT_EQ(client->seat(bank, noc).in_flight(), 0u);
                EXPECT_EQ(pattern_mismatch(host.at(index * copy_size), copy_size, nonces[index], bank, src(noc)), "");
            }
        }
    }
    client.reset();
    expect_all_stopped({0, last_bank()});
}

TEST_F(DriscService, SecondClientJoinsAndOutlivesTheFirst) {
    std::optional<Client> first;
    std::optional<Client> second;
    attach(first, {0});
    attach(second, {0});
    for (uint32_t noc = 0; noc < num_nocs; noc++) {
        EXPECT_TRUE(SeatClientAccess::impl(first->seat(0, noc)).launched())
            << "NoC" << noc << ": the first client did not launch the kernel";
        EXPECT_FALSE(SeatClientAccess::impl(second->seat(0, noc)).launched())
            << "NoC" << noc << ": a second client relaunched the kernel";
        EXPECT_NE(
            SeatClientAccess::impl(second->seat(0, noc)).slot(), SeatClientAccess::impl(first->seat(0, noc)).slot())
            << "NoC" << noc;
    }
    EXPECT_TRUE(first->detach());
    EXPECT_TRUE(first->detach()) << "a second detach differs";
    first.reset();
    Exerciser exerciser(device(), *second, 0, 2);
    for (uint32_t noc = 0; noc < num_nocs; noc++) {
        EXPECT_TRUE(second->seat(0, noc).running()) << "NoC" << noc;
        for (const Op op : all_ops) {
            const std::string mismatch = exerciser.round(0, noc, op, 4, false);
            EXPECT_TRUE(mismatch.empty()) << mismatch;
        }
    }
    second.reset();
    expect_all_stopped({0});
}

TEST_F(DriscService, NinthClientIsRefused) {
    std::vector<std::optional<Client>> clients(abi::MAX_CLIENTS);
    for (auto& client : clients) {
        attach(client, {0});
    }
    std::optional<Client> ninth;
    try {
        attach(ninth, {0});
        ADD_FAILURE() << "a ninth client attached to a seat with " << abi::MAX_CLIENTS << " clients";
    } catch (const std::exception& e) {
        EXPECT_NE(std::string_view(e.what()).find("client slots"), std::string_view::npos) << e.what();
    }
    Exerciser exerciser(device(), *clients.back(), 0, 3);
    for (uint32_t noc = 0; noc < num_nocs; noc++) {
        const std::string mismatch = exerciser.round(0, noc, Op::local, 4, true);
        EXPECT_TRUE(mismatch.empty()) << "after the refusal: " << mismatch;
    }
    ninth.reset();
    clients.clear();
    expect_all_stopped({0});
}

TEST_F(DriscService, StaleDetachIsIgnored) {
    std::optional<Client> client;
    attach(client, {0});
    const SeatClient& seat = client->seat(0, 0);
    const DriscCore core = device().core(seat_of(seat));
    const uint32_t stale_gen =
        SeatClientAccess::impl(seat).gen() == abi::SLOT_GEN_MASK ? 1 : SeatClientAccess::impl(seat).gen() + 1;
    core.write_l1_u32(
        abi::L1CommandBlockLayout::exit_mailbox_addr(SeatClientAccess::impl(seat).slot()),
        abi::slot_word(abi::SLOT_DETACH, stale_gen));
    std::this_thread::sleep_for(scan_wait);
    EXPECT_EQ(
        core.read_l1_u32(abi::L1CommandBlockLayout::ack_addr(SeatClientAccess::impl(seat).slot())),
        abi::slot_word(abi::SLOT_ATTACH, SeatClientAccess::impl(seat).gen()))
        << "a DETACH of another generation detached the slot";
    EXPECT_TRUE(seat.running());
    Exerciser exerciser(device(), *client, 0, 4);
    const std::string mismatch = exerciser.round(0, 0, Op::d2h, 4, false);
    EXPECT_TRUE(mismatch.empty()) << mismatch;
    client.reset();
    expect_all_stopped({0});
}

// A detach holds the seat's gate until the KMD's own DETACH is sent, so no client takes the freed slot before then.
TEST_F(DriscService, DetachWaitsForTheSeatGate) {
    std::optional<Client> client;
    attach(client, {0});
    const SeatClient& seat = client->seat(0, 0);
    const DriscCore core = device().core(seat_of(seat));
    const uint32_t ack_addr = abi::L1CommandBlockLayout::ack_addr(SeatClientAccess::impl(seat).slot());
    const uint32_t attached = abi::slot_word(abi::SLOT_ATTACH, SeatClientAccess::impl(seat).gen());
    std::optional<internal::drisc_service::SeatGate> gate(
        std::in_place, seat_of(seat).id, std::chrono::milliseconds(1000));
    std::thread detach([&] { client.reset(); });
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    EXPECT_EQ(core.read_l1_u32(ack_addr), attached) << "the client detached without taking the seat's gate";
    gate.reset();
    detach.join();
    EXPECT_NE(core.read_l1_u32(ack_addr), attached) << "the slot was not freed once the gate was free";
    expect_all_stopped({0});
}

// A seat metal holds refuses a client, and a client refused its last seat detaches the seats it already took, so their
// kernels stop.
TEST_F(DriscService, RefusedClientReleasesItsOtherSeats) {
    const Seat seat = device().seats(last_bank())[1];
    const std::optional<internal::drisc_service::SeatLock> metal =
        internal::drisc_service::SeatLock::try_acquire_exclusive(seat.id);
    ASSERT_TRUE(metal.has_value()) << "something else holds the last bank's free-tile seat";
    std::optional<Client> client;
    try {
        attach(client, {0, last_bank()});
        ADD_FAILURE() << "a client attached to a seat metal holds";
    } catch (const std::exception& e) {
        EXPECT_NE(std::string_view(e.what()).find("held exclusively"), std::string_view::npos) << e.what();
    }
    expect_all_stopped({0});
    const std::string problem = check_stopped(device(), device().seats(last_bank())[0]);
    EXPECT_TRUE(problem.empty()) << problem;
}

// Bad arguments throw and change nothing. A bank past the chip's last one fails the client before any seat attaches;
// seat() rejects a bank the client did not attach and a NoC other than 0 or 1; dram() rejects a bank the chip does not
// have, and l1() a core that is not a Tensix. issue() and issue_batch() refuse what the kernel would run wrongly,
// issuing nothing, and the queue stays usable.
// A seat that has not run the service since the last reset holds no service state, so the refused client is checked by
// comparing state words, not by expecting STOPPED.
TEST_F(DriscService, RejectsBadArguments) {
    const auto states = [] {
        std::vector<uint32_t> words;
        for (const uint32_t bank : all_banks()) {
            for (const Seat& seat : device().seats(bank)) {
                words.push_back(device().core(seat).read_l1_u32(abi::L1CommandBlockLayout::state_addr));
            }
        }
        return words;
    };
    const std::vector<uint32_t> before = states();
    std::optional<Client> client;
    EXPECT_THROW(client.emplace(device().umd, chip_id, std::vector<uint32_t>{0, device().num_banks()}), std::exception);
    EXPECT_THROW(
        client.emplace(
            device().umd, chip_id, std::vector<uint32_t>{0}, IssuePath::Window, MpfeWeights{max_mpfe_weight + 1, 0, 0}),
        std::exception);
    EXPECT_THROW(
        client.emplace(
            device().umd, chip_id, std::vector<uint32_t>{0}, IssuePath::Window, MpfeWeights{0, max_mpfe_weight + 1, 0}),
        std::exception);
    EXPECT_THROW(
        client.emplace(
            device().umd, chip_id, std::vector<uint32_t>{0}, IssuePath::Window, MpfeWeights{0, 0, max_mpfe_weight + 1}),
        std::exception);
    EXPECT_FALSE(client.has_value());
    EXPECT_EQ(states(), before) << "a refused client changed a seat's state";
    attach(client, {0});
    EXPECT_THROW(client->seat(last_bank(), 0), std::exception);
    EXPECT_THROW(client->seat(0, 2), std::exception);

    SeatClient& seat = client->seat(0, 0);
    // Far enough apart that only the check named by each case below can reject it.
    const Copy valid{client->dram(0, dram_test_offset), client->dram(0, dram_test_offset + 2 * slot_size), slot_size};
    const auto with = [&](auto change) {
        Copy copy = valid;
        change(copy);
        return copy;
    };
    const auto expect_rejected = [](auto issue, std::string_view reason, const std::string& what) {
        try {
            (void)issue();
            ADD_FAILURE() << what << " was accepted";
        } catch (const std::exception& e) {
            EXPECT_NE(std::string_view(e.what()).find(reason), std::string_view::npos)
                << what << " was rejected for another reason: " << e.what();
        }
    };
    const tt::umd::CoreCoord tensix = device().soc->get_cores(tt::CoreType::TENSIX, tt::CoordSystem::TRANSLATED).at(0);
    const std::vector<std::tuple<std::string, std::string_view, Copy>> invalid = {
        {"size 0", "size is 0", with([](auto& c) { c.size = 0; })},
        {"misaligned src", "B aligned", with([](auto& c) { c.src = c.src.at_offset(16); })},
        {"misaligned dst", "B aligned", with([](auto& c) { c.dst = c.dst.at_offset(16); })},
        {"overlap in the bank", "overlap", with([](auto& c) { c.dst = c.src.at_offset(64); })},
        {"overlap in L1", "overlap", Copy{client->l1(tensix, 64 * 1024), client->l1(tensix, 64 * 1024 + 64), 4096}},
    };
    for (const auto& [what, reason, copy] : invalid) {
        expect_rejected([&] { return seat.issue(copy); }, reason, what);
        expect_rejected([&] { return seat.issue_batch(std::array{valid, copy}); }, reason, "batch with " + what);
    }
    EXPECT_ANY_THROW((void)seat.issue_batch({})) << "empty batch";
    const std::vector<Copy> too_long(abi::BATCH_MAX_COMMANDS + 1, valid);
    EXPECT_ANY_THROW((void)seat.issue_batch(too_long)) << abi::BATCH_MAX_COMMANDS + 1 << " copies";
    EXPECT_EQ(seat.in_flight(), 0u) << "a rejected copy was issued";

    EXPECT_ANY_THROW((void)client->dram(device().num_banks(), 0)) << "a bank past the chip's last";
    const tt::umd::CoreCoord dram = device().soc->get_cores(tt::CoreType::DRAM, tt::CoordSystem::TRANSLATED).at(0);
    EXPECT_ANY_THROW((void)client->l1(dram, 0)) << "the L1 of a DRAM core";

    Exerciser exerciser(device(), *client, 0, 8);
    const std::string mismatch = exerciser.round(0, 0, Op::h2d, 4, true);
    EXPECT_TRUE(mismatch.empty()) << "after the rejections: " << mismatch;
    client.reset();
    expect_all_stopped({0});
}

// A copy within the seat's bank runs on its DMA engine; one off the 16 B grid, or into another bank, runs over the NoC.
// Each lands.
TEST_F(DriscService, SameBankCopyRunsAsLocal) {
    std::optional<Client> client;
    attach(client, {0});
    SeatClient& seat = client->seat(0, 0);
    constexpr uint32_t size = 64 * 1024;
    const uint64_t src = dram_test_offset;
    const uint64_t dst = dram_test_offset + slot_size;
    std::vector<uint32_t> payload((size + 16) / sizeof(uint32_t));
    for (uint32_t i = 0; i < payload.size(); i++) {
        payload[i] = 0x5A5A0000u ^ i;
    }
    device().write_dram(0, src, payload.data(), size + 16);
    struct Case {
        const char* what;
        uint32_t dst_bank;
        uint32_t size;
        abi::CommandKind kind;
    };
    for (const Case& c :
         {Case{"same bank", 0, size, abi::CMD_LOCAL},
          Case{"same bank off the 16 B grid", 0, size + 8, abi::CMD_SINGLE},
          Case{"another bank", 1, size, abi::CMD_SINGLE}}) {
        const Copy copy{client->dram(0, src), client->dram(c.dst_bank, dst), c.size};
        EXPECT_EQ(abi::command_kind(SeatClientAccess::impl(seat).prepare(copy)), c.kind) << c.what;
        for (const bool batched : {false, true}) {
            const std::vector<uint32_t> zeros(payload.size(), 0);
            device().write_dram(c.dst_bank, dst, zeros.data(), size + 16);
            ASSERT_TRUE(batched ? seat.issue_batch(std::array{copy}) : seat.issue(copy));
            seat.drain(drain_timeout);
            std::vector<uint32_t> landed(c.size / sizeof(uint32_t));
            device().read_dram(c.dst_bank, dst, landed.data(), c.size);
            EXPECT_TRUE(std::equal(landed.begin(), landed.end(), payload.begin()))
                << c.what << ", " << (batched ? "batched" : "single");
        }
    }
    client.reset();
    expect_all_stopped({0});
}

// A copy into a Tensix named in logical coordinates lands where UMD puts that logical core, from either seat. A core
// left in UMD's default LITERAL system is refused.
TEST_F(DriscService, L1EndpointTakesLogicalCoords) {
    std::optional<Client> client;
    attach(client, {0});
    // The grid's last logical Tensix, whose logical and translated coordinates differ.
    const tt::umd::CoreCoord logical = device().soc->get_cores(tt::CoreType::TENSIX, tt::CoordSystem::LOGICAL).back();
    const tt::umd::CoreCoord translated = device().soc->translate_coord_to(logical, tt::CoordSystem::TRANSLATED);
    ASSERT_FALSE(logical.x == translated.x && logical.y == translated.y)
        << "the test needs a core whose coordinate systems differ";
    constexpr uint32_t size = 4096;
    constexpr uint64_t l1_addr = MEM_L1_SIZE / 2;
    std::vector<uint32_t> payload(size / sizeof(uint32_t));
    for (uint32_t i = 0; i < payload.size(); i++) {
        payload[i] = 0x11C0FFEEu ^ i;
    }
    device().write_dram(0, dram_test_offset, payload.data(), size);
    for (uint32_t noc = 0; noc < num_nocs; noc++) {
        const std::vector<uint32_t> zeros(payload.size(), 0);
        device().umd.write_to_device(zeros.data(), size, chip_id, logical, l1_addr);
        SeatClient& seat = client->seat(0, noc);
        ASSERT_TRUE(seat.issue({client->dram(0, dram_test_offset), client->l1(logical, l1_addr), size}));
        seat.drain(drain_timeout);
        std::vector<uint32_t> landed(payload.size());
        device().umd.read_from_device(landed.data(), chip_id, logical, l1_addr, size);
        EXPECT_EQ(landed, payload) << "NoC" << noc;
    }
    EXPECT_ANY_THROW((void)client->l1(tt::umd::CoreCoord(logical.x, logical.y, tt::CoreType::TENSIX), l1_addr))
        << "a core with no coordinate system";
    client.reset();
    expect_all_stopped({0});
}

// The control page carries the heartbeat often enough for a host watchdog, and done_count() follows completed().
TEST_F(DriscService, ControlPageCarriesHeartbeatAndDoneCount) {
    std::optional<Client> client;
    attach(client, {0});
    SeatClient& seat = client->seat(0, 0);
    using clock = std::chrono::steady_clock;
    uint32_t last = seat.heartbeat();
    uint32_t changes = 0;
    auto last_change = clock::now();
    auto longest = clock::duration::zero();
    for (const auto end = last_change + std::chrono::seconds(1); clock::now() < end;) {
        if (const uint32_t value = seat.heartbeat(); value != last) {
            const auto now = clock::now();
            longest = std::max(longest, now - last_change);
            last_change = now;
            last = value;
            changes++;
        }
    }
    longest = std::max(longest, clock::now() - last_change);
    EXPECT_GT(changes, 10u) << "the control page heartbeat barely moved in 1 s";
    EXPECT_LT(longest, std::chrono::milliseconds(50))
        << "the control page heartbeat stood still for "
        << std::chrono::duration_cast<std::chrono::milliseconds>(longest).count() << " ms";

    Exerciser exerciser(device(), *client, 1, 9);
    for (uint32_t i = 0; i < 4; i++) {
        ASSERT_EQ(exerciser.round(0, 0, Op::local, 4, true), "");
    }
    EXPECT_EQ(seat.done_count(), 4u) << "one batch per round";
    EXPECT_EQ(seat.done_count(), static_cast<uint32_t>(seat.completed()));
}

// A seat's NIUs keep whatever mode they were left in, such as NOC2AXI on both after a chip reset before any tt-metal
// open: the kernel sets the seat's layout when it boots.
TEST_F(DriscService, KernelSetsNiuModesAtBoot) {
    for (const Seat& seat : device().seats(0)) {
        const std::array<uint32_t, NUM_NOCS> cfg = device().core(seat).read_niu_cfg();
        for (uint32_t niu = 0; niu < cfg.size(); niu++) {
            const uint32_t noc2axi = cfg[niu] | niu_cfg_noc2axi;
            device().umd.write_to_device_reg(
                &noc2axi, sizeof(noc2axi), chip_id, seat.translated, NOC_CFG(NIU_CFG_0) + niu * NOC_INSTANCE_OFFSET);
        }
    }
    std::optional<Client> client;
    attach(client, {0});
    Exerciser exerciser(device(), *client, 1, 11);
    for (uint32_t noc = 0; noc < num_nocs; noc++) {
        EXPECT_EQ(exerciser.round(0, noc, Op::d2h, 4, true), "") << "NoC" << noc;
    }
    client.reset();
    expect_all_stopped({0});
}

// A kernel that stops beating while it serves a client is not relaunched under it by a joining client, and is
// relaunched by the next client that holds the seat alone.
TEST_F(DriscService, HungKernelIsRelaunchedOnlyBySoleClient) {
    std::optional<Client> first;
    attach(first, {0});
    const Seat seat = seat_of(first->seat(0, 0));
    device().core(seat).force_stop();
    ASSERT_TRUE(first->seat(0, 0).running()) << "the forced stop changed the kernel's state word";
    ASSERT_FALSE(heartbeat_moves(first->seat(0, 0))) << "the kernel kept running through a forced stop";

    std::optional<Client> joiner;
    try {
        attach(joiner, {0});
        ADD_FAILURE() << "a client joined a hung kernel that serves another client";
    } catch (const std::exception& e) {
        EXPECT_NE(std::string_view(e.what()).find("and serves other clients"), std::string_view::npos) << e.what();
    }
    // Its slot is never freed, so this logs and leaks the client's host buffers.
    EXPECT_FALSE(first->detach());
    first.reset();

    std::optional<Client> sole;
    attach(sole, {0});
    EXPECT_TRUE(SeatClientAccess::impl(sole->seat(0, 0)).launched())
        << "the sole client did not relaunch the hung kernel";
    EXPECT_TRUE(sole->seat(0, 0).running());
    EXPECT_TRUE(heartbeat_moves(sole->seat(0, 0))) << "the relaunched kernel is not running";
    Exerciser exerciser(device(), *sole, 0, 9);
    for (const Op op : all_ops) {
        const std::string mismatch = exerciser.round(0, 0, op, 4, false);
        EXPECT_TRUE(mismatch.empty()) << "after the relaunch: " << mismatch;
    }
    sole.reset();
    expect_all_stopped({0});
}

// issue() and issue_batch() return consecutive tickets (a batch takes one), a full queue refuses the next command
// without issuing it, and done() turns true for each, without blocking, once it completes.
TEST_F(DriscService, Tickets) {
    std::optional<Client> client;
    attach(client, {0});
    SeatClient& seat = client->seat(0, 0);
    constexpr uint32_t big = 64 << 20;
    const Copy slow{client->dram(0, 3ull << 30), client->dram(0, (3ull << 30) + big), big};
    std::vector<uint64_t> tickets;
    for (uint32_t i = 0; i + 1 < abi::CLIENT_QUEUE_CAPACITY; i++) {
        const std::optional<uint64_t> ticket = seat.issue(slow);
        ASSERT_TRUE(ticket) << "command " << i << " found the queue full";
        tickets.push_back(*ticket);
    }
    const std::optional<uint64_t> batch_ticket = seat.issue_batch(std::array{slow, slow});
    ASSERT_TRUE(batch_ticket) << "the batch found the queue full";
    tickets.push_back(*batch_ticket);
    EXPECT_FALSE(seat.issue(slow)) << "the queue took more than " << abi::CLIENT_QUEUE_CAPACITY << " commands";
    EXPECT_EQ(seat.in_flight(), abi::CLIENT_QUEUE_CAPACITY);
    for (size_t i = 1; i < tickets.size(); i++) {
        EXPECT_EQ(tickets[i], tickets[0] + i) << "ticket " << i;
    }
    EXPECT_FALSE(seat.done(tickets.back())) << "the last of 9 x 64 MB copies was done right after issue";
    const auto deadline = std::chrono::steady_clock::now() + drain_timeout;
    for (const uint64_t ticket : tickets) {
        while (!seat.done(ticket)) {
            ASSERT_LT(std::chrono::steady_clock::now(), deadline)
                << "ticket " << ticket << " not done; completed " << seat.completed();
        }
    }
    EXPECT_EQ(seat.completed(), tickets.back());
    EXPECT_EQ(seat.in_flight(), 0u);
}

// A DETACH with commands in flight frees the slot only once the kernel is done with them, and after that the kernel
// never writes the client's host memory again: the window in which the KMD unpins a dead client's pages.
TEST_F(DriscService, DetachWithWorkInFlight) {
    HostMemory host(device(), slot_size);
    std::memset(host.at(0), 0xA5, slot_size);
    std::optional<Client> client;
    attach(client, {0});
    SeatClient& seat = client->seat(0, 0);
    constexpr uint32_t big = 64 << 20;
    ASSERT_TRUE(seat.issue({client->dram(0, 3ull << 30), client->dram(0, (3ull << 30) + big), big}));
    ASSERT_TRUE(seat.issue({client->dram(0, dram_test_offset), client->host(host.device_addr(0)), slot_size}));

    const DriscCore core = device().core(seat_of(seat));
    core.write_l1_u32(
        abi::L1CommandBlockLayout::exit_mailbox_addr(SeatClientAccess::impl(seat).slot()),
        abi::slot_word(abi::SLOT_DETACH, SeatClientAccess::impl(seat).gen()));
    const uint32_t freed = abi::slot_word(abi::SLOT_FREED, SeatClientAccess::impl(seat).gen());
    const auto ack = [&] {
        return core.read_l1_u32(abi::L1CommandBlockLayout::ack_addr(SeatClientAccess::impl(seat).slot()));
    };
    ASSERT_TRUE(wait_until(std::chrono::milliseconds(abi::DETACH_TIMEOUT_MS), [&] { return ack() == freed; }))
        << "ack " << ack() << ", want " << freed;
    const std::vector<uint32_t> at_free(host.at(0), host.at(0) + slot_size / sizeof(uint32_t));
    const uint32_t in_flight_at_free = seat.in_flight();
    const uint32_t heartbeat_at_free = seat.heartbeat();
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    EXPECT_TRUE(std::equal(at_free.begin(), at_free.end(), host.at(0))) << "the kernel wrote host memory after freeing";
    EXPECT_EQ(seat.in_flight(), in_flight_at_free) << "the kernel published a done_count after freeing";
    EXPECT_EQ(seat.heartbeat(), heartbeat_at_free) << "the kernel published a heartbeat after freeing";
    // Drains in vain for abi::DETACH_TIMEOUT_MS, as its done_count stays behind, then finds the slot already freed.
    client.reset();
    expect_all_stopped({0});
}

// Three clients run random verified rounds (singles, batches, local DMA) on one seat at the same time.
TEST_F(DriscService, SharedSeatKeepsEveryByte) {
    constexpr uint32_t num_clients = 3;
    constexpr uint32_t rounds = 24;
    std::array<std::optional<Client>, num_clients> clients;
    std::array<std::optional<Exerciser>, num_clients> exercisers;
    for (uint32_t i = 0; i < num_clients; i++) {
        attach(clients[i], {0});
        exercisers[i].emplace(device(), *clients[i], 1 + i, 20 + i);
    }
    for (uint32_t r = 0; r < rounds; r++) {
        for (auto& exerciser : exercisers) {
            exerciser->start_random(0, r % 2);
        }
        for (uint32_t i = 0; i < num_clients; i++) {
            const std::string mismatch = exercisers[i]->finish();
            EXPECT_TRUE(mismatch.empty()) << "round " << r << ", client " << i << ": " << mismatch;
        }
    }
    for (auto& client : clients) {
        client.reset();
    }
    expect_all_stopped({0});
}

// Each page carries its own client's count.
TEST_F(DriscService, SharedSeatPublishesEachClientsOwnCount) {
    constexpr uint32_t num_clients = 2;
    constexpr uint32_t copies = 100000;
    constexpr uint32_t head_start = 1000;
    constexpr std::array<uint32_t, num_clients> sizes = {abi::CHUNK_SIZE, 4096};
    for (uint32_t noc = 0; noc < NUM_NOCS; noc++) {
        HostMemory host(device(), num_clients * slot_size);
        std::array<std::optional<Client>, num_clients> clients;
        std::array<uint32_t, num_clients> issued{};
        std::array<uint32_t, num_clients> seen{};
        const auto step = [&](uint32_t i) {
            SeatClient& seat = clients[i]->seat(0, noc);
            const Copy copy{
                clients[i]->dram(0, dram_test_offset), clients[i]->host(host.device_addr(i * slot_size)), sizes[i]};
            issued[i] += seat.issue(copy).has_value() ? 1 : 0;
            const uint32_t done = seat.done_count();
            const bool own = done >= seen[i] && done <= issued[i];
            EXPECT_TRUE(own) << "NoC" << noc << " client " << i << ": done_count " << done << " after " << seen[i]
                             << ", with " << issued[i] << " issued";
            seen[i] = done;
            return own;
        };
        for (auto& client : clients) {
            attach(client, {0});
        }
        // Unequal counts, so a swapped page shows.
        while (issued[0] < head_start) {
            ASSERT_TRUE(step(0));
        }
        while (issued[1] < copies) {
            ASSERT_TRUE(step(0));
            ASSERT_TRUE(step(1));
        }
        for (auto& client : clients) {
            client->drain(drain_timeout);
        }
    }
}

// A client on IssuePath::Shared maps no window, and runs random verified rounds on both seats of two banks.
TEST_F(DriscService, SharedIssueKeepsEveryByte) {
    std::optional<Client> client;
    attach(client, {0, last_bank()}, IssuePath::Shared);
    Exerciser exerciser(device(), *client, 1, 40);
    for (uint32_t r = 0; r < 24; r++) {
        const std::string mismatch = exerciser.round(
            r % 2 == 0 ? 0 : last_bank(), (r / 2) % 2, all_ops[r % all_ops.size()], max_round_commands, r % 3 == 0);
        EXPECT_TRUE(mismatch.empty()) << "round " << r << ": " << mismatch;
    }
    for (const uint32_t bank : client->banks()) {
        for (uint32_t noc = 0; noc < num_nocs; noc++) {
            EXPECT_FALSE(SeatClientAccess::impl(client->seat(bank, noc)).has_window())
                << "bank " << bank << " NoC" << noc;
        }
    }
    client.reset();
    expect_all_stopped({0, last_bank()});
}

// A process maps windows for the first max_windows_per_chip seats that issue on a chip, and the rest issue through
// UMD's shared window: a client on every bank, then a second client on bank 0 past the cap. Every seat copies every
// byte right.
TEST_F(DriscService, WindowsAreCappedPerChip) {
    std::optional<Client> client;
    attach(client, all_banks());
    Exerciser exerciser(device(), *client, 1, 40);
    uint32_t windows = 0;
    for (const uint32_t bank : all_banks()) {
        for (uint32_t noc = 0; noc < num_nocs; noc++) {
            const std::string mismatch = exerciser.round(
                bank, noc, all_ops[(num_nocs * bank + noc) % all_ops.size()], max_round_commands, noc == 1);
            EXPECT_TRUE(mismatch.empty()) << "bank " << bank << " NoC" << noc << ": " << mismatch;
            windows += SeatClientAccess::impl(client->seat(bank, noc)).has_window() ? 1 : 0;
        }
    }
    std::optional<Client> second;
    attach(second, {0});
    Exerciser second_exerciser(device(), *second, 2, 41);
    for (uint32_t noc = 0; noc < num_nocs; noc++) {
        const std::string mismatch = second_exerciser.round(0, noc, all_ops[noc], max_round_commands, noc == 1);
        EXPECT_TRUE(mismatch.empty()) << "second client NoC" << noc << ": " << mismatch;
        windows += SeatClientAccess::impl(second->seat(0, noc)).has_window() ? 1 : 0;
    }
    EXPECT_EQ(windows, std::min(num_nocs * (device().num_banks() + 1), internal::drisc_service::max_windows_per_chip));
    second.reset();
    client.reset();
    expect_all_stopped(all_banks());
}

// With every slot carving batches, clients detached through their exit mailbox (as a dead client's KMD exit write
// does) are freed with batch entries left to carve and window pulls possibly in flight, the kernel never writes their
// host memory after that, and the client that stays gets every byte right, before and after.
TEST_F(DriscService, DetachMidBatch) {
    constexpr uint32_t victims = abi::MAX_CLIENTS - 1;
    // The 512 KiB entries keep every victim busy for milliseconds, so none finishes before its detach.
    constexpr uint32_t host_span = 1024 * 1024;
    constexpr std::array<uint32_t, 4> entry_sizes = {
        abi::NOC_ALIGNMENT, 4096, abi::CHUNK_SIZE + abi::NOC_ALIGNMENT, slot_size};
    std::optional<Client> survivor;
    attach(survivor, {0});
    Exerciser exerciser(device(), *survivor, 1, 30);
    std::vector<std::unique_ptr<HostMemory>> hosts;
    std::array<std::optional<Client>, victims> victim;
    for (uint32_t v = 0; v < victims; v++) {
        hosts.push_back(std::make_unique<HostMemory>(device(), host_span));
        attach(victim[v], {0});
    }

    const uint64_t dram = dram_test_offset + 4 * region_size;
    for (uint32_t v = 0; v < victims; v++) {
        SeatClient& seat = victim[v]->seat(0, 0);
        std::memset(hosts[v]->at(0), 0, host_span);
        std::vector<Copy> batch;
        batch.reserve(abi::BATCH_MAX_COMMANDS);
        for (uint32_t i = 0; i < abi::BATCH_MAX_COMMANDS; i++) {
            batch.push_back(
                {victim[v]->dram(0, dram + uint64_t{i % 8} * (host_span / 2)),
                 victim[v]->host(hosts[v]->device_addr(uint64_t{i % 2} * (host_span / 2))),
                 entry_sizes[i % entry_sizes.size()]});
        }
        for (uint32_t b = 0; b < abi::CLIENT_QUEUE_CAPACITY; b++) {
            ASSERT_TRUE(seat.issue_batch(batch)) << "victim " << v << " batch " << b;
        }
    }
    exerciser.start(0, 0, Op::d2h, max_round_commands, true);

    const DriscCore core = device().core(seat_of(survivor->seat(0, 0)));
    std::mt19937 rng(31);
    for (uint32_t v = 0; v < victims; v++) {
        const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(rng() % 50);
        while (std::chrono::steady_clock::now() < until) {
        }
        const SeatClient& seat = victim[v]->seat(0, 0);
        core.write_l1_u32(
            abi::L1CommandBlockLayout::exit_mailbox_addr(SeatClientAccess::impl(seat).slot()),
            abi::slot_word(abi::SLOT_DETACH, SeatClientAccess::impl(seat).gen()));
    }
    std::vector<std::vector<uint32_t>> at_free;
    std::vector<uint32_t> in_flight_at_free;
    for (uint32_t v = 0; v < victims; v++) {
        const SeatClient& seat = victim[v]->seat(0, 0);
        const uint32_t freed = abi::slot_word(abi::SLOT_FREED, SeatClientAccess::impl(seat).gen());
        const auto ack = [&] {
            return core.read_l1_u32(abi::L1CommandBlockLayout::ack_addr(SeatClientAccess::impl(seat).slot()));
        };
        ASSERT_TRUE(wait_until(std::chrono::milliseconds(abi::DETACH_TIMEOUT_MS), [&] { return ack() == freed; }))
            << "victim " << v << ": ack " << ack() << ", want " << freed;
        at_free.emplace_back(hosts[v]->at(0), hosts[v]->at(0) + host_span / sizeof(uint32_t));
        in_flight_at_free.push_back(seat.in_flight());
        EXPECT_GT(in_flight_at_free.back(), 0u) << "victim " << v << " finished before its detach";
    }
    const std::string mismatch = exerciser.finish();
    EXPECT_TRUE(mismatch.empty()) << "across the detaches: " << mismatch;
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    for (uint32_t v = 0; v < victims; v++) {
        EXPECT_TRUE(std::equal(at_free[v].begin(), at_free[v].end(), hosts[v]->at(0)))
            << "the kernel wrote victim " << v << "'s host memory after freeing it";
        EXPECT_EQ(victim[v]->seat(0, 0).in_flight(), in_flight_at_free[v])
            << "the kernel published a done_count for victim " << v << " after freeing it";
    }
    for (uint32_t r = 0; r < 2 * abi::MAX_CLIENTS; r++) {
        const std::string after = exerciser.round(0, 0, all_ops[r % all_ops.size()], max_round_commands, true);
        EXPECT_TRUE(after.empty()) << "after the detaches, round " << r << ": " << after;
    }
    const auto free_pull_trids = [&] { return core.read_l1_u32(abi::L1CommandBlockLayout::free_pull_trid_count_addr); };
    EXPECT_TRUE(wait_until(
        std::chrono::milliseconds(abi::ALIVE_PROBE_MS), [&] { return free_pull_trids() == abi::PULL_TRIDS; }))
        << "free pull TRIDs " << free_pull_trids() << " of " << abi::PULL_TRIDS;
    // Each drains in vain for abi::DETACH_TIMEOUT_MS, then finds its slot already freed.
    for (auto& v : victim) {
        v.reset();
    }
    survivor.reset();
    expect_all_stopped({0});
}

// Single-writer per bank (SYSIP-400): only the free-tile seat accesses MC registers, for all 3 tiles of the bank.
// Verifies: (1) the NoC1-endpoint-tile seat never touches MC registers; (2) a {0, 0, 0}-only session leaves
// every port at 0; (3) main's default {0, 1, 5} applies on attach, combines as max with concurrent {3, 2, 4} on bank 0
// and bank 4 (mirrored), steps down on detach, and restores all 3 ports to 0 before SERVICE_STOPPED across all 8 banks;
// (4) boot resets ports left non-zero by a forced stop.
TEST_F(DriscService, MpfeWeightLifecycle) {
    using MpfeStatus = std::array<uint32_t, internal::drisc_service::num_mpfe_ports>;
    const auto expect_mpfe = [](uint32_t status, uint8_t port, uint32_t weight, const std::string& step) {
        EXPECT_EQ((status >> abi::MPFE_STATUS_PORT_SHIFT) & abi::MPFE_STATUS_PORT_MASK, port)
            << step << " mpfe_status=" << std::hex << status;
        EXPECT_EQ(status & abi::MPFE_STATUS_MISMATCH_BIT, 0u) << step << " mpfe_status=" << std::hex << status;
        EXPECT_NE(status & abi::MPFE_STATUS_WRITTEN_BIT, 0u) << step << " mpfe_status=" << std::hex << status;
        EXPECT_EQ((status >> abi::MPFE_STATUS_EXPECTED_SHIFT) & abi::MPFE_STATUS_EXPECTED_MASK, weight)
            << step << " mpfe_status=" << std::hex << status;
        EXPECT_EQ(status & abi::MPFE_STATUS_OBSERVED_MASK, weight) << step << " mpfe_status=" << std::hex << status;
    };
    const auto read_status = [&](const Seat& seat) -> MpfeStatus {
        const DriscCore core = device().core(seat);
        return {
            core.read_l1_u32(abi::L1CommandBlockLayout::mpfe_status_addr(0)),
            core.read_l1_u32(abi::L1CommandBlockLayout::mpfe_status_addr(1)),
            core.read_l1_u32(abi::L1CommandBlockLayout::mpfe_status_addr(2))};
    };

    const std::vector<uint32_t> banks = all_banks();
    for (const uint32_t bank : banks) {
        const auto seats = device().seats(bank);
        EXPECT_EQ(seats[0].mpfe_ports, (std::array<uint8_t, 3>{0, 0, 0}));
        // The free-tile seat's 3 ports must be a permutation of {1, 2, 3}.
        EXPECT_EQ(
            (1u << seats[1].mpfe_ports[0]) | (1u << seats[1].mpfe_ports[1]) | (1u << seats[1].mpfe_ports[2]),
            (1u << 1) | (1u << 2) | (1u << 3))
            << "bank " << bank;
    }

    // Phase 1: {0, 0, 0}-only session across all 8 banks: the NoC1-endpoint-tile seat makes no MC access and the
    // free-tile seat leaves every port at 0.
    {
        Client zero(device().umd, chip_id, banks, IssuePath::Window, MpfeWeights{0, 0, 0});
        for (const uint32_t bank : banks) {
            const auto seats = device().seats(bank);
            EXPECT_EQ(zero.seat(bank, 0).mpfe_status(), (MpfeStatus{0u, 0u, 0u}))
                << "zero attach b" << bank << " NoC1-endpoint-tile seat";
            const auto st1 = zero.seat(bank, 1).mpfe_status();
            for (uint32_t p = 0; p < internal::drisc_service::num_mpfe_ports; ++p) {
                expect_mpfe(st1[p], seats[1].mpfe_ports[p], 0, fmt::format("zero attach b{} port{}", bank, p));
            }
        }
    }
    expect_all_stopped(banks);
    for (const uint32_t bank : banks) {
        const auto seats = device().seats(bank);
        EXPECT_EQ(read_status(seats[0]), (MpfeStatus{0u, 0u, 0u}))
            << "zero post-STOPPED b" << bank << " NoC1-endpoint-tile seat";
        const auto st1 = read_status(seats[1]);
        for (uint32_t p = 0; p < internal::drisc_service::num_mpfe_ports; ++p) {
            expect_mpfe(st1[p], seats[1].mpfe_ports[p], 0, fmt::format("zero post-STOPPED b{} port{}", bank, p));
        }
    }

    // Phase 2: {0, 0, 0} on bank 0 and the mirrored bank (last_bank()), then {0, 1, 5} across all 8 banks, then
    // {3, 2, 4} on those two banks. The earliest client that set a weight owns the seat's weights; a {0, 0, 0} client
    // never does.
    const uint32_t mirrored_bank = last_bank();
    const std::vector<uint32_t> second_banks =
        (mirrored_bank != 0) ? std::vector<uint32_t>{0, mirrored_bank} : std::vector<uint32_t>{0};
    std::optional<Client> unweighted;
    unweighted.emplace(device().umd, chip_id, second_banks, IssuePath::Window, MpfeWeights{0, 0, 0});
    std::optional<Client> first;
    first.emplace(device().umd, chip_id, banks, IssuePath::Window, MpfeWeights{0, 1, 5});
    for (const uint32_t bank : banks) {
        const auto seats = device().seats(bank);
        EXPECT_EQ(first->seat(bank, 0).mpfe_status(), (MpfeStatus{0u, 0u, 0u}))
            << "attach b" << bank << " NoC1-endpoint-tile seat";
        const auto st1 = first->seat(bank, 1).mpfe_status();
        expect_mpfe(st1[0], seats[1].mpfe_ports[0], 0, fmt::format("attach b{} port0", bank));
        expect_mpfe(st1[1], seats[1].mpfe_ports[1], 1, fmt::format("attach b{} port1", bank));
        expect_mpfe(st1[2], seats[1].mpfe_ports[2], 5, fmt::format("attach b{} port2", bank));
    }

    std::optional<Client> second;
    second.emplace(device().umd, chip_id, second_banks, IssuePath::Window, MpfeWeights{3, 2, 4});
    for (const uint32_t bank : second_banks) {
        const auto seats = device().seats(bank);
        EXPECT_EQ(second->seat(bank, 0).mpfe_status(), (MpfeStatus{0u, 0u, 0u}))
            << "second attach b" << bank << " NoC1-endpoint-tile seat";
        const auto st1 = second->seat(bank, 1).mpfe_status();
        expect_mpfe(st1[0], seats[1].mpfe_ports[0], 0, fmt::format("second attach b{} port0", bank));
        expect_mpfe(st1[1], seats[1].mpfe_ports[1], 1, fmt::format("second attach b{} port1", bank));
        expect_mpfe(st1[2], seats[1].mpfe_ports[2], 5, fmt::format("second attach b{} port2", bank));
    }

    first.reset();
    for (const uint32_t bank : second_banks) {
        const auto seats = device().seats(bank);
        const auto st1 = second->seat(bank, 1).mpfe_status();
        expect_mpfe(st1[0], seats[1].mpfe_ports[0], 3, fmt::format("after first detach b{} port0", bank));
        expect_mpfe(st1[1], seats[1].mpfe_ports[1], 2, fmt::format("after first detach b{} port1", bank));
        expect_mpfe(st1[2], seats[1].mpfe_ports[2], 4, fmt::format("after first detach b{} port2", bank));
    }

    second.reset();
    for (const uint32_t bank : second_banks) {
        const auto seats = device().seats(bank);
        const auto st1 = unweighted->seat(bank, 1).mpfe_status();
        for (uint32_t p = 0; p < internal::drisc_service::num_mpfe_ports; ++p) {
            expect_mpfe(st1[p], seats[1].mpfe_ports[p], 0, fmt::format("after second detach b{} port{}", bank, p));
        }
    }

    unweighted.reset();
    expect_all_stopped(banks);
    std::string final_line = "MpfeWeightLifecycle post-SERVICE_STOPPED free-tile seat mpfe_status (p0,p1,p2):";
    for (const uint32_t bank : banks) {
        const auto seats = device().seats(bank);
        EXPECT_EQ(read_status(seats[0]), (MpfeStatus{0u, 0u, 0u}))
            << "post-STOPPED b" << bank << " NoC1-endpoint-tile seat";
        const auto st1 = read_status(seats[1]);
        expect_mpfe(st1[0], seats[1].mpfe_ports[0], 0, fmt::format("post-STOPPED b{} port0", bank));
        expect_mpfe(st1[1], seats[1].mpfe_ports[1], 0, fmt::format("post-STOPPED b{} port1", bank));
        expect_mpfe(st1[2], seats[1].mpfe_ports[2], 0, fmt::format("post-STOPPED b{} port2", bank));
        final_line += fmt::format(" b{}=({:#x},{:#x},{:#x})", bank, st1[0], st1[1], st1[2]);
    }
    log_info(tt::LogMetal, "{}", final_line);

    // Phase 3: Leave non-zero weights on all 3 ports by force-stopping mid-session, then verify a fresh {0, 0, 0} boot
    // resets them to 0.
    const auto bank0_seats = device().seats(0);
    {
        Client dirty(device().umd, chip_id, std::vector<uint32_t>{0}, IssuePath::Window, MpfeWeights{2, 1, 5});
        const auto st1 = dirty.seat(0, 1).mpfe_status();
        expect_mpfe(st1[0], bank0_seats[1].mpfe_ports[0], 2, "dirty attach b0 port0");
        expect_mpfe(st1[1], bank0_seats[1].mpfe_ports[1], 1, "dirty attach b0 port1");
        expect_mpfe(st1[2], bank0_seats[1].mpfe_ports[2], 5, "dirty attach b0 port2");
        device().core(bank0_seats[0]).force_stop();
        device().core(bank0_seats[1]).force_stop();
    }
    {
        Client clean(device().umd, chip_id, std::vector<uint32_t>{0}, IssuePath::Window, MpfeWeights{0, 0, 0});
        EXPECT_EQ(clean.seat(0, 0).mpfe_status(), (MpfeStatus{0u, 0u, 0u}))
            << "clean relaunch b0 NoC1-endpoint-tile seat";
        const auto st1 = clean.seat(0, 1).mpfe_status();
        expect_mpfe(st1[0], bank0_seats[1].mpfe_ports[0], 0, "clean relaunch b0 port0");
        expect_mpfe(st1[1], bank0_seats[1].mpfe_ports[1], 0, "clean relaunch b0 port1");
        expect_mpfe(st1[2], bank0_seats[1].mpfe_ports[2], 0, "clean relaunch b0 port2");
    }
    expect_all_stopped({0});
    const auto st1 = read_status(bank0_seats[1]);
    expect_mpfe(st1[0], bank0_seats[1].mpfe_ports[0], 0, "clean post-STOPPED b0 port0");
    expect_mpfe(st1[1], bank0_seats[1].mpfe_ports[1], 0, "clean post-STOPPED b0 port1");
    expect_mpfe(st1[2], bank0_seats[1].mpfe_ports[2], 0, "clean post-STOPPED b0 port2");
}

// A seat attached with a device control page refuses host issues and drains: the device owns its queue and doorbell.
TEST_F(DriscService, DevicePageSeatRefusesHostIssue) {
    const tt::umd::CoreCoord tensix = device().soc->get_cores(tt::CoreType::TENSIX, tt::CoordSystem::TRANSLATED).at(0);
    constexpr uint64_t page_addr = MEM_L1_SIZE / 2;
    Client client(
        device().umd,
        chip_id,
        std::vector<uint32_t>{0},
        IssuePath::Shared,
        MpfeWeights{},
        [&](uint32_t /*bank*/, uint32_t noc) -> std::optional<DeviceControlPage> {
            return DeviceControlPage{page_addr + noc * abi::CONTROL_PAGE_SIZE, abi::noc_xy(tensix.x, tensix.y)};
        });
    for (uint32_t noc = 0; noc < 2; ++noc) {
        SeatClient& seat = client.seat(0, noc);
        const Copy copy{.src = client.dram(0, 0), .dst = client.dram(0, 4096), .size = 64};
        EXPECT_ANY_THROW(std::ignore = seat.issue(copy)) << "noc=" << noc;
        EXPECT_ANY_THROW(std::ignore = seat.issue_batch(std::span<const Copy>(&copy, 1))) << "noc=" << noc;
        EXPECT_EQ(seat.in_flight(), 0u) << "noc=" << noc;
        EXPECT_ANY_THROW(seat.drain(drain_timeout)) << "noc=" << noc;
    }
    EXPECT_ANY_THROW(client.drain(drain_timeout));
}

// Only the NoC1 seat writes on NoC0, and only on a unicast VC.
TEST_F(DriscService, RejectsBadNoc0WriteVc) {
    const tt::umd::CoreCoord tensix = device().soc->get_cores(tt::CoreType::TENSIX, tt::CoordSystem::TRANSLATED).at(0);
    constexpr uint64_t page_addr = MEM_L1_SIZE / 2;
    constexpr uint32_t first_multicast_vc = 4;
    for (const auto& [vc_noc, vc] : {std::pair{0u, 0u}, std::pair{free_tile_noc, first_multicast_vc}}) {
        const auto page = [&](uint32_t /*bank*/, uint32_t noc) -> std::optional<DeviceControlPage> {
            DeviceControlPage page{page_addr + noc * abi::CONTROL_PAGE_SIZE, abi::noc_xy(tensix.x, tensix.y)};
            if (noc == vc_noc) {
                page.noc0_write_vc = vc;
            }
            return page;
        };
        EXPECT_ANY_THROW(
            Client(device().umd, chip_id, std::vector<uint32_t>{0}, IssuePath::Shared, MpfeWeights{}, page))
            << "noc=" << vc_noc << " vc=" << vc;
    }
}

// Every layout reaches 1 and 8 receivers intact, through rings that hold a few blocks and wrap many times. The ring is
// not a whole number of blocks, and the second stream changes the block size, so both kinds of skipped credit occur.
TEST_F(DriscService, StreamsReachEveryReceiver) {
    using Layout = StreamPipe::Layout;
    struct Case {
        const char* name;
        uint32_t ring_bytes;
        std::array<StreamPipe::Stream, 2> streams;
    };
    const std::array<Case, 7> cases = {{
        {"contig", 20 * 1024 + 64, {{{Layout::contig, 4096, 40}, {Layout::contig, 6144, 20}}}},
        {"contig, block split into chunks",
         100 * 1024,
         {{{Layout::contig, 40 * 1024, 7}, {Layout::contig, 48 * 1024, 5}}}},
        {"contig, largest block",
         abi::STREAM_MAX_BLOCK_BYTES,
         {{{Layout::contig, abi::STREAM_MAX_BLOCK_BYTES, 1}, {Layout::contig, 512 * 1024, 1}}}},
        {"streaming", 20 * 1024 + 64, {{{Layout::streaming, 4096, 40}, {Layout::streaming, 6144, 20}}}},
        {"row-major", 20 * 1024 + 64, {{{Layout::krow, 4096, 40, 1024}, {Layout::krow, 6144, 20, 512}}}},
        {"row-major, row split across chunks",
         100 * 1024,
         {{{Layout::krow, 32 * 1024, 7, 8192}, {Layout::krow, 24 * 1024, 7, 8192}}}},
        {"row-major with gaps", 20 * 1024 + 64, {{{Layout::krow_gaps, 4096, 40, 1024}, {Layout::krow, 6144, 20, 512}}}},
    }};
    for (const StreamRoute& route : stream_routes) {
        for (const uint32_t receivers : {1u, abi::STREAM_MAX_RECV}) {
            for (const Case& c : cases) {
                SCOPED_TRACE(fmt::format(
                    "{}, {} receivers, NoC{} seat, opts {}", c.name, receivers, route.noc, route.stream_opts));
                StreamPipe pipe(device(), route.noc, receivers, c.ring_bytes, route.stream_opts);
                for (const StreamPipe::Stream& stream : c.streams) {
                    pipe.issue(stream);
                }
                pipe.issue_drain();
                const std::string problem = pipe.finish();
                EXPECT_TRUE(problem.empty()) << problem;
            }
        }
    }
    expect_all_stopped({StreamPipe::dram_bank});
}

// A stream sends no more than its receivers have room for, and completes only once it has sent everything.
TEST_F(DriscService, StreamWaitsForCredits) {
    constexpr uint32_t block_bytes = 4096;
    constexpr uint32_t ring_blocks = 4;
    for (const StreamRoute& route : stream_routes) {
        for (const StreamPipe::Layout layout : {StreamPipe::Layout::contig, StreamPipe::Layout::krow}) {
            SCOPED_TRACE(fmt::format("NoC{} seat, opts {}, layout {}", route.noc, route.stream_opts, int(layout)));
            StreamPipe pipe(device(), route.noc, abi::STREAM_MAX_RECV, ring_blocks * block_bytes, route.stream_opts);
            pipe.issue({layout, block_bytes, 3 * ring_blocks, 1024});
            std::this_thread::sleep_for(scan_wait);
            for (uint32_t r = 0; r < abi::STREAM_MAX_RECV; r++) {
                EXPECT_EQ(pipe.sent(r), ring_blocks * block_bytes / StreamPipe::credit_bytes) << "receiver " << r;
            }
            EXPECT_EQ(pipe.done_count(), 0u);
            const std::string problem = pipe.finish();
            EXPECT_TRUE(problem.empty()) << problem;
        }
    }
}

// A stream and another client's copies share a seat: both keep every byte, and copies finish while the stream is
// blocked on its receivers.
TEST_F(DriscService, StreamSharesSeatWithCopies) {
    for (const StreamRoute& route : stream_routes) {
        for (const StreamPipe::Layout layout : {StreamPipe::Layout::contig, StreamPipe::Layout::krow}) {
            SCOPED_TRACE(fmt::format("NoC{} seat, opts {}, layout {}", route.noc, route.stream_opts, int(layout)));
            std::optional<Client> client;
            attach(client, {StreamPipe::dram_bank});
            Exerciser copies(device(), *client, 0, 0x57EA + route.noc);
            StreamPipe pipe(device(), route.noc, abi::STREAM_MAX_RECV, 36 * 1024, route.stream_opts);
            pipe.issue({layout, 8192, 60, 1024});
            for (uint32_t round = 0; round < 12; round++) {
                copies.start_random(StreamPipe::dram_bank, route.noc);
                const std::string stream_problem = pipe.consume();
                ASSERT_TRUE(stream_problem.empty()) << "round " << round << ": " << stream_problem;
                const std::string copy_problem = copies.finish();
                ASSERT_TRUE(copy_problem.empty()) << "round " << round << ": " << copy_problem;
            }
            const std::string problem = pipe.finish();
            EXPECT_TRUE(problem.empty()) << problem;
        }
    }
    expect_all_stopped({StreamPipe::dram_bank});
}

// A client that detaches mid-stream frees its slot, nothing reaches the receivers afterwards, another client of the
// seat is unaffected, and a new stream works on the reused slot.
TEST_F(DriscService, DetachMidStream) {
    for (const StreamRoute& route : stream_routes) {
        for (const StreamPipe::Layout layout : {StreamPipe::Layout::contig, StreamPipe::Layout::krow}) {
            SCOPED_TRACE(fmt::format("NoC{} seat, opts {}, layout {}", route.noc, route.stream_opts, int(layout)));
            std::optional<Client> client;
            attach(client, {StreamPipe::dram_bank});
            Exerciser copies(device(), *client, 0, 0xDE7A + route.noc);
            uint32_t slot = 0;
            {
                StreamPipe pipe(device(), route.noc, abi::STREAM_MAX_RECV, 36 * 1024, route.stream_opts);
                slot = pipe.slot();
                pipe.issue({layout, 8192, 200, 1024});
                for (uint32_t pass = 0; pass < 3; pass++) {
                    const std::string problem = pipe.consume();
                    ASSERT_TRUE(problem.empty()) << problem;
                }
                ASSERT_EQ(pipe.done_count(), 0u) << "the stream finished before the detach";
                pipe.detach();
                std::array<uint32_t, abi::STREAM_MAX_RECV> sent{};
                for (uint32_t r = 0; r < sent.size(); r++) {
                    sent[r] = pipe.sent(r);
                }
                std::this_thread::sleep_for(scan_wait);
                for (uint32_t r = 0; r < sent.size(); r++) {
                    EXPECT_EQ(pipe.sent(r), sent[r]) << "receiver " << r << " got credits after the slot was freed";
                }
            }
            const std::string copy_problem = copies.round(StreamPipe::dram_bank, route.noc, Op::d2h, 8, false);
            EXPECT_TRUE(copy_problem.empty()) << copy_problem;
            StreamPipe pipe(device(), route.noc, abi::STREAM_MAX_RECV, 36 * 1024, route.stream_opts);
            EXPECT_EQ(pipe.slot(), slot);
            pipe.issue({layout, 8192, 12, 1024});
            const std::string problem = pipe.finish();
            EXPECT_TRUE(problem.empty()) << problem;
        }
    }
    expect_all_stopped({StreamPipe::dram_bank});
}

// The kernel refuses a malformed stream, or any on a paced slot: it says why, sends nothing, keeps serving another
// client of the seat, and frees the slot at detach.
TEST_F(DriscService, MalformedStreamIsRefused) {
    constexpr uint32_t ring_bytes = 16 * 1024;
    abi::StreamDesc good{};
    good.dram_src_base = device().bank_offset(StreamPipe::dram_bank) + dram_test_offset;
    good.dram_recv_stride = 4096;
    good.dram_layer_blocks = StreamPipe::config_addr;
    good.block_bytes = 4096;
    good.total_blocks = 2;
    good.pipe_flags = abi::STREAM_PIPE_ENABLE;
    const auto with = [&](auto&& change) {
        abi::StreamDesc desc = good;
        change(desc);
        return desc;
    };
    const auto krow = [&](uint32_t row_bytes) {
        return with([&](abi::StreamDesc& d) {
            d.pipe_flags |= abi::STREAM_PIPE_KROW;
            d.recv_sent_l1_addr = row_bytes;
        });
    };
    struct Case {
        const char* name;
        uint32_t receivers;
        abi::StreamDesc desc;
        abi::StreamRefusal reason;
        uint32_t ring = ring_bytes;
        bool paced = false;
    };
    const std::vector<Case> cases = {
        {"no flags", 1, with([](abi::StreamDesc& d) { d.pipe_flags = 0; }), abi::STREAM_REFUSED_FLAGS},
        {"no receivers", 0, good, abi::STREAM_REFUSED_RECEIVERS},
        {"nine receivers", abi::STREAM_MAX_RECV + 1, good, abi::STREAM_REFUSED_RECEIVERS},
        {"drain of nine receivers",
         abi::STREAM_MAX_RECV + 1,
         with([](abi::StreamDesc& d) { d.pipe_flags |= abi::STREAM_PIPE_DRAIN; }),
         abi::STREAM_REFUSED_RECEIVERS},
        {"block larger than the ring",
         1,
         with([](abi::StreamDesc& d) { d.block_bytes = ring_bytes + 4096; }),
         abi::STREAM_REFUSED_BLOCK_BYTES},
        {"block above the largest",
         1,
         with([](abi::StreamDesc& d) { d.block_bytes = abi::STREAM_MAX_BLOCK_BYTES + 16 * 1024; }),
         abi::STREAM_REFUSED_BLOCK_BYTES,
         abi::STREAM_MAX_BLOCK_BYTES + 64 * 1024},
        {"unaligned block",
         1,
         with([](abi::StreamDesc& d) { d.block_bytes = 4096 + 8; }),
         abi::STREAM_REFUSED_BLOCK_BYTES},
        {"too many blocks",
         1,
         with([](abi::StreamDesc& d) { d.total_blocks = abi::STREAM_MAX_BLOCKS + 1; }),
         abi::STREAM_REFUSED_BLOCK_COUNT},
        {"no row bytes", 1, krow(0), abi::STREAM_REFUSED_ROW_BYTES},
        {"rows do not fill the block", 1, krow(3072), abi::STREAM_REFUSED_ROW_BYTES},
        {"paced slot", 1, good, abi::STREAM_REFUSED_PACED, ring_bytes, true},
        // Last: without the check this one hangs the kernel.
        {"empty block", 1, with([](abi::StreamDesc& d) { d.block_bytes = 0; }), abi::STREAM_REFUSED_BLOCK_BYTES},
    };
    for (uint32_t noc = 0; noc < num_nocs; noc++) {
        for (const Case& c : cases) {
            SCOPED_TRACE(fmt::format("{}, NoC{} seat", c.name, noc));
            std::optional<Client> client;
            attach(client, {StreamPipe::dram_bank});
            Exerciser copies(device(), *client, 0, 0xBAD + noc);
            StreamPipe pipe(device(), noc, c.receivers, c.ring, 0, c.paced);
            EXPECT_EQ(pipe.refused(), 0u);
            pipe.issue(c.desc);
            const uint32_t expected = (pipe.slot() << abi::STREAM_REFUSED_SLOT_SHIFT) | c.reason;
            EXPECT_TRUE(wait_until(scan_wait, [&] { return pipe.refused() == expected; }))
                << "stream_refused " << pipe.refused() << ", expected " << expected;
            for (uint32_t r = 0; r < std::min(c.receivers, abi::STREAM_MAX_RECV); r++) {
                EXPECT_EQ(pipe.sent(r), 0u) << "receiver " << r;
            }
            EXPECT_EQ(pipe.done_count(), 0u);
            const std::string problem = copies.round(StreamPipe::dram_bank, noc, Op::d2h, 8, false);
            ASSERT_TRUE(problem.empty()) << problem;
        }
    }
    expect_all_stopped({StreamPipe::dram_bank});
}

// Tensix-driven seats: start, stop, discard and long lists.
class DriscServiceDeviceDriven : public DriscService, public ::testing::WithParamInterface<std::optional<uint32_t>> {};
INSTANTIATE_TEST_SUITE_P(
    SeatNocAndNoc0, DriscServiceDeviceDriven, ::testing::Values(std::nullopt, std::optional(0u), std::optional(2u)));

TEST_P(DriscServiceDeviceDriven, StartsStopsDiscardsAndRunsLongLists) {
    constexpr uint32_t bank = 0;
    constexpr uint32_t noc = 1;
    constexpr uint64_t page_addr = MEM_L1_SIZE / 2;
    constexpr uint64_t dst_addr = page_addr + num_nocs * device_page_bytes;
    constexpr uint32_t short_entries = 8;
    constexpr uint32_t short_bytes = 4 * 1024;
    constexpr uint32_t short_total = short_entries * short_bytes;
    // Copies one range over and over: about half a second, so a stop right after a start always lands inside it.
    constexpr uint32_t long_entries = max_list_copies;
    constexpr uint32_t long_bytes = 20 * abi::CHUNK_SIZE;
    constexpr uint64_t long_total = uint64_t{long_entries} * long_bytes;
    constexpr uint64_t long_src = dram_test_offset + short_total;
    // Entries of two packets, each with its own source and destination.
    constexpr uint32_t resumed_entries = 40;
    constexpr uint32_t resumed_bytes = NOC_MAX_BURST_SIZE + 1024;
    constexpr uint32_t resumed_total = resumed_entries * resumed_bytes;
    static_assert(dst_addr + resumed_total <= MEM_L1_SIZE);
    constexpr uint64_t resumed_src = long_src + long_bytes;
    constexpr uint64_t short_list_addr = resumed_src + resumed_total;
    constexpr uint64_t resumed_list_addr = short_list_addr + short_entries * sizeof(DeviceCommand);
    constexpr uint64_t long_list_addr = resumed_list_addr + resumed_entries * sizeof(DeviceCommand);
    constexpr std::chrono::milliseconds quiet{20};
    constexpr std::chrono::milliseconds long_list_timeout = 10 * reply_timeout;

    const tt::umd::CoreCoord tensix = device().soc->get_cores(tt::CoreType::TENSIX, tt::CoordSystem::TRANSLATED).at(0);
    const auto read_tensix = [&](void* data, uint64_t addr, uint32_t size) {
        device().umd.read_from_device(data, chip_id, tensix, addr, size);
    };
    const auto clear_tensix = [&](uint64_t addr, uint32_t size) {
        const std::vector<uint8_t> zeros(size);
        device().umd.write_to_device(zeros.data(), size, chip_id, tensix, addr);
    };
    clear_tensix(page_addr, num_nocs * device_page_bytes);
    clear_tensix(dst_addr, short_total);

    Client client(device().umd, chip_id, {bank}, IssuePath::Shared, {}, [&](uint32_t, uint32_t seat_noc) {
        return DeviceControlPage{
            .local_addr = page_addr + seat_noc * device_page_bytes,
            .noc_xy_addr = abi::noc_xy(tensix.x, tensix.y),
            .paced = true,
            .noc0_write_vc = seat_noc == noc ? GetParam() : std::nullopt};
    });
    SeatClient& seat = client.seat(bank, noc);
    const DeviceSeat slot = seat.device_seat();
    EXPECT_ANY_THROW((void)seat.issue({client.dram(bank, 0), client.l1(tensix, dst_addr), short_bytes}));

    // Entry i copies `stride` * i bytes further on.
    const uint64_t bank_base = device().bank_offset(bank);
    const auto list = [&](uint64_t src, uint32_t entries, uint32_t bytes, uint32_t stride) {
        std::vector<DeviceCommand> commands;
        commands.reserve(entries);
        for (uint32_t i = 0; i < entries; i++) {
            commands.push_back(bank_copy_command(
                slot,
                bank_base + src + uint64_t{i} * stride,
                tensix.x,
                tensix.y,
                dst_addr + uint64_t{i} * stride,
                bytes));
        }
        return commands;
    };
    const uint64_t nonce = next_nonce();
    std::vector<uint32_t> words(short_total / sizeof(uint32_t));
    fill_pattern(words.data(), short_total, nonce, bank, dram_test_offset);
    device().write_dram(bank, dram_test_offset, words.data(), short_total);
    const std::vector<DeviceCommand> short_list = list(dram_test_offset, short_entries, short_bytes, short_bytes);
    const std::vector<DeviceCommand> long_list = list(long_src, long_entries, long_bytes, 0);
    device().write_dram(bank, short_list_addr, short_list.data(), short_entries * sizeof(DeviceCommand));
    device().write_dram(bank, long_list_addr, long_list.data(), long_entries * sizeof(DeviceCommand));
    const DeviceCommand run_short = bank_list_command(slot, bank_base + short_list_addr, short_entries);
    const DeviceCommand run_long = bank_list_command(slot, bank_base + long_list_addr, long_entries);

    const DriscCore core = device().core(seat_of(seat));
    uint32_t posted = 0;
    const auto post = [&](const DeviceCommand& command) {
        core.write_l1(
            slot.command_queue_addr + (posted % queue_capacity) * sizeof(command), command.data(), sizeof(command));
        core.write_l1_u32(slot.doorbell_addr, ++posted);
    };
    const auto page = [&](uint32_t word) {
        uint32_t value = 0;
        read_tensix(&value, page_addr + noc * device_page_bytes + word * sizeof(uint32_t), sizeof(value));
        return value;
    };
    const auto done = [&](uint32_t count, std::chrono::milliseconds timeout = reply_timeout) {
        return wait_until(timeout, [&] { return page(device_page_done_word) == count; });
    };
    uint32_t holds = 0;
    const auto start = [&] { core.write_l1_u32(slot.run_addr, 1); };
    const auto stop = [&] {
        core.write_l1_u32(slot.run_addr, 0);
        core.write_l1_u32(slot.holds_addr, ++holds);
        return wait_until(reply_timeout, [&] { return page(device_page_holds_acked_word) == holds; });
    };
    const auto landed = [&] { return page(device_page_retired_word); };
    const auto niu_count = [&](uint32_t niu, uint32_t counter) {
        uint32_t value = 0;
        device().umd.read_from_device_reg(
            &value, chip_id, seat_of(seat).translated, NOC_STATUS(counter) + niu * NOC_INSTANCE_OFFSET, sizeof(value));
        return value;
    };
    const auto list_reads = [&] { return niu_count(noc, NIU_MST_RD_REQ_SENT); };
    const auto check_short = [&] {
        read_tensix(words.data(), dst_addr, short_total);
        EXPECT_EQ(pattern_mismatch(words.data(), short_total, nonce, bank, dram_test_offset), "");
    };

    const uint32_t reads_at_attach = list_reads();
    post(run_short);
    std::this_thread::sleep_for(quiet);
    ASSERT_TRUE(stop()) << seat.describe_state();
    EXPECT_EQ(list_reads(), reads_at_attach) << "read a list before a start";
    EXPECT_EQ(page(device_page_done_word), 0u);
    read_tensix(words.data(), dst_addr, short_total);
    EXPECT_TRUE(std::ranges::all_of(words, [](uint32_t w) { return w == 0; })) << "copied before a start";
    EXPECT_EQ(landed(), 0u);

    const uint32_t noc0_writes = niu_count(0, NIU_MST_NONPOSTED_WR_REQ_SENT);
    start();
    EXPECT_EQ(seat.run_count(), 1);
    ASSERT_TRUE(done(posted)) << seat.describe_state();
    check_short();
    EXPECT_EQ(landed(), short_total);
    static_assert(short_bytes <= NOC_MAX_BURST_SIZE, "one packet per entry");
    EXPECT_EQ(niu_count(0, NIU_MST_NONPOSTED_WR_REQ_SENT) - noc0_writes, GetParam().has_value() ? short_entries : 0u);

    // Stop part way: the acked stop leaves nothing in flight, so what landed is exact and stays.
    ASSERT_TRUE(stop()) << seat.describe_state();
    post(run_long);
    ASSERT_TRUE(wait_until(reply_timeout, [&] {
        start();
        return stop() && landed() != short_total;
    })) << seat.describe_state();
    const uint32_t stopped_at = landed();
    const uint32_t reads_at_stop = list_reads();
    EXPECT_EQ(page(device_page_done_word), posted - 1);
    EXPECT_TRUE(wait_until(reply_timeout, [&] {
        return core.read_l1_u32(abi::L1CommandBlockLayout::free_pull_trid_count_addr) == abi::PULL_TRIDS;
    })) << "a list read outlived its hold";
    std::this_thread::sleep_for(quiet);
    EXPECT_EQ(landed(), stopped_at) << "copied after a stop";
    EXPECT_EQ(list_reads(), reads_at_stop) << "read a list after a stop";

    core.write_l1_u32(slot.discard_addr, posted);
    ASSERT_TRUE(done(posted)) << seat.describe_state();
    start();
    ASSERT_TRUE(stop()) << seat.describe_state();
    EXPECT_EQ(landed(), stopped_at) << "copied a discarded list";

    clear_tensix(dst_addr, short_total);
    post(run_short);
    start();
    ASSERT_TRUE(done(posted)) << seat.describe_state();
    check_short();
    EXPECT_EQ(landed(), stopped_at + short_total);

    post(run_long);
    ASSERT_TRUE(done(posted, long_list_timeout)) << seat.describe_state();
    EXPECT_EQ(landed(), static_cast<uint32_t>(stopped_at + short_total + long_total));

    // Stopped and restarted until it ends, a list copies every entry once. A pass the host stops too late runs again.
    ASSERT_TRUE(stop()) << seat.describe_state();
    std::vector<uint32_t> resumed_words(resumed_total / sizeof(uint32_t));
    fill_pattern(resumed_words.data(), resumed_total, nonce, bank, resumed_src);
    device().write_dram(bank, resumed_src, resumed_words.data(), resumed_total);
    const std::vector<DeviceCommand> resumed_list = list(resumed_src, resumed_entries, resumed_bytes, resumed_bytes);
    device().write_dram(bank, resumed_list_addr, resumed_list.data(), resumed_entries * sizeof(DeviceCommand));
    ASSERT_TRUE(wait_until(reply_timeout, [&] {
        clear_tensix(dst_addr, resumed_total);
        const uint32_t landed_at_list = landed();
        post(bank_list_command(slot, bank_base + resumed_list_addr, resumed_entries));
        uint32_t partial_stops = 0;
        bool stopped = true;
        const auto deadline = std::chrono::steady_clock::now() + long_list_timeout;
        while (stopped && page(device_page_done_word) != posted && std::chrono::steady_clock::now() < deadline) {
            start();
            stopped = stop();
            const uint32_t copied = landed() - landed_at_list;
            partial_stops += copied != 0 && copied != resumed_total;
        }
        EXPECT_EQ(landed() - landed_at_list, resumed_total);
        return partial_stops > 1;
    })) << seat.describe_state();
    read_tensix(resumed_words.data(), dst_addr, resumed_total);
    EXPECT_EQ(pattern_mismatch(resumed_words.data(), resumed_total, nonce, bank, resumed_src), "");

    // A discard right before a start, while a list runs, and ahead of the doorbell drops only what it covers.
    ASSERT_TRUE(stop()) << seat.describe_state();
    clear_tensix(dst_addr, short_total);
    uint32_t landed_so_far = landed();
    post(run_long);
    post(run_short);
    core.write_l1_u32(slot.discard_addr, posted - 1);
    start();
    ASSERT_TRUE(done(posted)) << seat.describe_state();
    check_short();
    EXPECT_EQ(landed(), landed_so_far + short_total) << "copied a list discarded before the start";

    post(run_long);
    ASSERT_TRUE(wait_until(reply_timeout, [&] { return landed() != landed_so_far + short_total; }))
        << seat.describe_state();
    core.write_l1_u32(slot.discard_addr, posted);
    ASSERT_TRUE(done(posted)) << seat.describe_state();
    ASSERT_TRUE(stop()) << seat.describe_state();
    landed_so_far = landed();
    core.write_l1_u32(slot.discard_addr, posted + 1);
    post(run_long);
    start();
    ASSERT_TRUE(done(posted)) << seat.describe_state();
    EXPECT_EQ(landed(), landed_so_far) << "copied a list discarded before it was posted";

    // The same on a running slot, for more than one command.
    const DeviceCommand copy_one =
        bank_copy_command(slot, bank_base + dram_test_offset, tensix.x, tensix.y, dst_addr, short_bytes);
    core.write_l1_u32(slot.discard_addr, posted + 2);
    post(copy_one);
    post(copy_one);
    ASSERT_TRUE(done(posted)) << seat.describe_state();
    ASSERT_TRUE(stop()) << seat.describe_state();
    EXPECT_EQ(landed(), landed_so_far) << "copied a command discarded before it was posted to a running slot";

    // Two starts and one stop leave the slot running, and a stop before its start leaves it stopped.
    const auto add_to_run = [&](int32_t steps) {
        core.write_l1_u32(slot.run_addr, static_cast<uint32_t>(seat.run_count() + steps));
    };
    clear_tensix(dst_addr, short_total);
    add_to_run(2);
    add_to_run(-1);
    post(run_short);
    ASSERT_TRUE(done(posted)) << seat.describe_state();
    check_short();
    add_to_run(-2);
    post(run_long);
    const uint32_t landed_before = landed();
    add_to_run(1);
    std::this_thread::sleep_for(quiet);
    EXPECT_EQ(landed(), landed_before) << "copied after a stop and its start";

    // A client on the host copies through the same seat, whether the slot is running, stopping or stopped.
    std::optional<Client> neighbour;
    attach(neighbour, {bank});
    Exerciser exerciser(device(), *neighbour, 1, 41);
    for (uint32_t r = 0; r < 2 * all_ops.size(); r++) {
        const bool running = r % 2 == 0;
        if (running) {
            start();
        }
        exerciser.start(bank, noc, all_ops[r / 2], max_round_commands, /*batch=*/true);
        if (running) {
            ASSERT_TRUE(stop()) << seat.describe_state();
        }
        const uint32_t stopped = landed();
        const std::string mismatch = exerciser.finish();
        EXPECT_TRUE(mismatch.empty()) << "round " << r << ": " << mismatch;
        EXPECT_EQ(landed(), stopped) << "copied after a stop beside another client";
    }
    EXPECT_NE(landed(), landed_before) << "copied nothing while running";

    // A second paced client's starts and stops are its own.
    {
        constexpr uint64_t peer_page_addr = dst_addr + short_total;
        const std::vector<uint32_t> old_counts(num_nocs * device_page_bytes / sizeof(uint32_t), ~0u);
        device().umd.write_to_device(old_counts.data(), num_nocs * device_page_bytes, chip_id, tensix, peer_page_addr);
        Client peer(device().umd, chip_id, {bank}, IssuePath::Shared, {}, [&](uint32_t, uint32_t seat_noc) {
            return DeviceControlPage{
                .local_addr = peer_page_addr + seat_noc * device_page_bytes,
                .noc_xy_addr = pack_noc_xy(tensix.x, tensix.y),
                .paced = true};
        });
        const DeviceSeat peer_slot = peer.seat(bank, noc).device_seat();
        const auto peer_page = [&](uint32_t word) {
            uint32_t value = 0;
            read_tensix(&value, peer_page_addr + noc * device_page_bytes + word * sizeof(uint32_t), sizeof(value));
            return value;
        };
        for (const uint32_t word : {device_page_done_word, device_page_holds_acked_word, device_page_retired_word}) {
            EXPECT_EQ(peer_page(word), 0u) << "word " << word << " outlived the page's earlier client";
        }
        core.write_l1(peer_slot.command_queue_addr, run_short.data(), sizeof(run_short));
        core.write_l1_u32(peer_slot.doorbell_addr, 1);
        core.write_l1_u32(slot.discard_addr, posted);
        post(run_short);
        start();
        ASSERT_TRUE(done(posted)) << seat.describe_state();
        ASSERT_TRUE(stop()) << seat.describe_state();
        EXPECT_EQ(peer_page(device_page_done_word), 0u) << "one client's start ran the other's list";

        const uint32_t landed_alone = landed();
        post(run_short);
        core.write_l1_u32(peer_slot.run_addr, 1);
        ASSERT_TRUE(wait_until(reply_timeout, [&] { return peer_page(device_page_done_word) == 1; }))
            << peer.seat(bank, noc).describe_state();
        core.write_l1_u32(peer_slot.run_addr, 0);
        core.write_l1_u32(peer_slot.holds_addr, 1);
        ASSERT_TRUE(wait_until(reply_timeout, [&] { return peer_page(device_page_holds_acked_word) == 1; }))
            << peer.seat(bank, noc).describe_state();
        EXPECT_EQ(peer_page(device_page_retired_word), short_total);
        EXPECT_EQ(landed(), landed_alone) << "the other client's start ran a stopped slot";
        EXPECT_EQ(page(device_page_done_word), posted - 1);
    }

    // Only addresses need alignment.
    {
        constexpr uint32_t odd_bytes = abi::NOC_ALIGNMENT + 16;
        core.write_l1_u32(slot.discard_addr, posted);
        ASSERT_TRUE(done(posted)) << seat.describe_state();
        clear_tensix(dst_addr, short_total);
        const uint32_t landed_even = landed();
        post(bank_copy_command(slot, bank_base + dram_test_offset, tensix.x, tensix.y, dst_addr, odd_bytes));
        start();
        ASSERT_TRUE(done(posted)) << seat.describe_state();
        ASSERT_TRUE(stop()) << seat.describe_state();
        read_tensix(words.data(), dst_addr, 2 * odd_bytes);
        EXPECT_EQ(pattern_mismatch(words.data(), odd_bytes, nonce, bank, dram_test_offset), "");
        EXPECT_TRUE(std::all_of(
            words.begin() + odd_bytes / sizeof(uint32_t),
            words.begin() + 2 * odd_bytes / sizeof(uint32_t),
            [](uint32_t w) { return w == 0; }))
            << "wrote past the copy";
        EXPECT_EQ(landed(), landed_even + odd_bytes);
    }

    // A coordinate the kernel would take wrongly, then one byte range or list entry too many for the bank.
    EXPECT_ANY_THROW((void)bank_copy_command(slot, bank_base, 1u << 6, tensix.y, dst_addr, abi::NOC_ALIGNMENT));
    EXPECT_ANY_THROW((void)bank_copy_command(
        slot, slot.bank_size - abi::NOC_ALIGNMENT, tensix.x, tensix.y, dst_addr, 2 * abi::NOC_ALIGNMENT));
    const uint64_t last_list_addr = slot.bank_size - abi::NOC_ALIGNMENT;
    EXPECT_NO_THROW((void)bank_list_command(slot, last_list_addr, abi::NOC_ALIGNMENT / sizeof(DeviceCommand)));
    EXPECT_ANY_THROW((void)bank_list_command(slot, last_list_addr, abi::NOC_ALIGNMENT / sizeof(DeviceCommand) + 1));

    // Detached while its list runs, the client writes nothing more to its destination or page.
    const uint32_t landed_before_detach = landed();
    post(run_long);
    start();
    ASSERT_TRUE(wait_until(reply_timeout, [&] { return landed() != landed_before_detach; })) << seat.describe_state();
    ASSERT_TRUE(seat.detach());
    EXPECT_EQ(page(device_page_done_word), posted - 1) << "the list ended before the detach";
    clear_tensix(page_addr + noc * device_page_bytes, device_page_bytes);
    clear_tensix(dst_addr, long_bytes);
    std::this_thread::sleep_for(scan_wait);
    std::vector<uint32_t> detached_words(long_bytes / sizeof(uint32_t));
    read_tensix(detached_words.data(), dst_addr, long_bytes);
    EXPECT_TRUE(std::ranges::all_of(detached_words, [](uint32_t w) { return w == 0; })) << "copied after the detach";
    for (uint32_t word = 0; word < device_page_bytes / sizeof(uint32_t); word++) {
        EXPECT_EQ(page(word), 0u) << "wrote word " << word << " of the page after the detach";
    }
}

// A data movement kernel drives a paced slot of each seat, with the chip open as a metal device beside the service.
TEST(DriscServiceTensixDriven, KernelStartsWaitsAndStops) {
    // Leaves every DRISC to the service.
    constexpr const char* dram_cores_var = "TT_METAL_ENABLE_BLACKHOLE_DRAM_PROGRAMMABLE_CORES";
    const char* const dram_cores = std::getenv(dram_cores_var);
    const std::optional<std::string> saved = dram_cores ? std::optional<std::string>(dram_cores) : std::nullopt;
    setenv(dram_cores_var, "0", /*overwrite=*/1);
    const auto restore = ttsl::make_cleanup([&] {
        if (saved.has_value()) {
            setenv(dram_cores_var, saved->c_str(), /*overwrite=*/1);
        } else {
            unsetenv(dram_cores_var);
        }
    });

    MetalEnv env;
    const auto& cluster = MetalEnvAccessor(env).impl().get_cluster();
    if (cluster.arch() != tt::ARCH::BLACKHOLE) {
        GTEST_SKIP() << "The DRISC service is Blackhole-only";
    }
    const std::shared_ptr<distributed::MeshDevice> mesh = distributed::MeshDevice::open_unit_mesh(env, chip_id);
    tt::umd::Cluster& umd = *cluster.get_driver();
    const metal_SocDescriptor soc = internal::drisc_service::soc_descriptor(umd, chip_id);

    constexpr uint32_t bank = 0;
    // Wraps the queue, so commands land at every entry.
    constexpr uint32_t num_commands = queue_capacity + 1;
    constexpr uint32_t copy_bytes = 16 * 1024;
    constexpr uint32_t bytes = num_commands * copy_bytes;
    constexpr CoreCoord logical{0, 0};
    const CoreCoord tensix = mesh->worker_core_from_logical_core(logical);
    const tt::umd::CoreCoord tensix_core{tensix.x, tensix.y, tt::CoreType::TENSIX, tt::CoordSystem::TRANSLATED};
    const auto l1_base =
        static_cast<uint32_t>(align(mesh->allocator()->get_base_allocator_addr(HalMemType::L1), device_page_bytes));
    const auto page_addr = [&](uint32_t noc) { return l1_base + noc * device_page_bytes; };
    const uint32_t commands_addr = page_addr(num_nocs);
    const uint32_t dst_addr =
        static_cast<uint32_t>(align(commands_addr + num_commands * sizeof(DeviceCommand), device_page_bytes));
    const std::vector<uint32_t> zeros((dst_addr + bytes - l1_base) / sizeof(uint32_t));
    umd.write_to_device(zeros.data(), dst_addr + bytes - l1_base, chip_id, tensix_core, l1_base);

    Client client(umd, chip_id, {bank}, IssuePath::Shared, {}, [&](uint32_t, uint32_t noc) {
        return DeviceControlPage{
            .local_addr = page_addr(noc), .noc_xy_addr = pack_noc_xy(tensix.x, tensix.y), .paced = true};
    });
    const uint64_t src_addr = soc.get_address_offset(bank) + dram_test_offset;
    const CoreCoord dram = soc.get_preferred_worker_core_for_dram_view(bank, 0);
    const tt::umd::CoreCoord dram_core{dram.x, dram.y, tt::CoreType::DRAM, tt::CoordSystem::TRANSLATED};
    std::vector<uint32_t> words(bytes / sizeof(uint32_t));
    for (uint32_t noc = 0; noc < num_nocs; noc++) {
        const uint64_t nonce = next_nonce();
        fill_pattern(words.data(), bytes, nonce, bank, dram_test_offset);
        umd.write_to_device(words.data(), bytes, chip_id, dram_core, src_addr);

        const DeviceSeat seat = client.seat(bank, noc).device_seat();
        std::array<DeviceCommand, num_commands> commands{};
        for (uint32_t i = 0; i < num_commands; i++) {
            const uint32_t offset = i * copy_bytes;
            commands[i] = bank_copy_command(seat, src_addr + offset, tensix.x, tensix.y, dst_addr + offset, copy_bytes);
        }
        umd.write_to_device(commands.data(), sizeof(commands), chip_id, tensix_core, commands_addr);

        Program program = CreateProgram();
        CreateKernel(
            program,
            "tests/tt_metal/tt_metal/test_kernels/dataflow/drisc_service_issuer.cpp",
            logical,
            DataMovementConfig{
                .processor = DataMovementProcessor::RISCV_0,
                .noc = noc == 0 ? NOC::NOC_0 : NOC::NOC_1,
                .compile_args = {
                    seat.drisc_x,
                    seat.drisc_y,
                    seat.command_queue_addr,
                    seat.doorbell_addr,
                    seat.run_addr,
                    seat.holds_addr,
                    commands_addr,
                    static_cast<uint32_t>(sizeof(DeviceCommand)),
                    page_addr(noc) + device_page_done_word * static_cast<uint32_t>(sizeof(uint32_t)),
                    page_addr(noc) + device_page_holds_acked_word * static_cast<uint32_t>(sizeof(uint32_t)),
                    num_commands,
                    queue_capacity,
                    seat.discard_addr}});
        distributed::MeshWorkload workload;
        workload.add_program(distributed::MeshCoordinateRange(mesh->shape()), std::move(program));
        distributed::EnqueueMeshWorkload(mesh->mesh_command_queue(), workload, /*blocking=*/true);

        umd.read_from_device(words.data(), chip_id, tensix_core, dst_addr, bytes);
        EXPECT_EQ(pattern_mismatch(words.data(), bytes, nonce, bank, dram_test_offset), "") << "NoC" << noc;
        uint32_t landed = 0;
        umd.read_from_device(
            &landed,
            chip_id,
            tensix_core,
            page_addr(noc) + device_page_retired_word * sizeof(uint32_t),
            sizeof(landed));
        EXPECT_EQ(landed, bytes) << "copied the discarded command, NoC" << noc;
        EXPECT_EQ(client.seat(bank, noc).run_count(), 0) << "NoC" << noc;
    }
}

}  // namespace
}  // namespace tt::tt_metal
