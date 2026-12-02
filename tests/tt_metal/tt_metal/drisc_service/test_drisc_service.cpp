// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Runs the DRISC service on chip 0, or the chip DRISC_SERVICE_TEST_CHIP names, through a bare UMD cluster, as a client
// process would, with no metal device in this process (metal would take the seat locks itself). Copies are checked
// through UMD's own DRAM reads and writes, never through the service, with a pattern unique to each (nonce, bank,
// address). The cross-process tests re-run this binary as DriscServiceChild.Run.

#include <gtest/gtest.h>
#include <spawn.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>

#include <fmt/format.h>
#include <tt_stl/assert.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-umd/system_memory/sysmem_buffer.hpp>
#include <tt-umd/cluster_descriptor.hpp>
#include <tt-umd-workload/cluster.hpp>

#include "impl/context/metal_context.hpp"
#include "impl/drisc_service/drisc_core.hpp"
#include "impl/drisc_service/service.hpp"
#include "internal/tt-1xx/blackhole/noc/noc_parameters.h"
#include "llrt/hal.hpp"
#include "llrt/metal_soc_descriptor.hpp"
#include "llrt/rtoptions.hpp"
#include "llrt/tt_elffile.hpp"

namespace tt::tt_metal {
namespace {

namespace abi = internal::drisc_service::abi;
using internal::drisc_service::Client;
using internal::drisc_service::Copy;
using internal::drisc_service::DriscCore;
using internal::drisc_service::IssuePath;
using internal::drisc_service::num_nocs;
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
constexpr std::chrono::seconds child_timeout{180};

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

    std::string random_round() {
        const auto& banks = client_.banks();
        start_random(banks[below(banks.size())], static_cast<uint32_t>(below(2)));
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
    core.write_l1(abi::L1CommandBlockLayout::base_addr, &block, sizeof(block));
    core.start();
}

// ---- Child processes -----------------------------------------------------------------------------------------------

std::string child_out_path() {
    static uint32_t calls = 0;
    return (std::filesystem::temp_directory_path() / fmt::format("drisc_service_child_{}_{}", ::getpid(), ++calls))
        .string();
}

pid_t spawn_child(const std::string& role, const std::string& out, std::vector<std::string> env) {
    env.push_back("DRISC_SERVICE_CHILD_ROLE=" + role);
    env.push_back("DRISC_SERVICE_CHILD_OUT=" + out);
    for (char** var = environ; *var != nullptr; var++) {
        const std::string_view entry(*var);
        // The parent's gtest output, filter and sharding settings would clobber its XML report or skip Run.
        if (entry.starts_with("GTEST_") || entry.starts_with("XML_OUTPUT_FILE=")) {
            continue;
        }
        env.emplace_back(entry);
    }
    std::vector<char*> envp;
    envp.reserve(env.size() + 1);
    for (auto& var : env) {
        envp.push_back(var.data());
    }
    envp.push_back(nullptr);
    std::string exe = std::filesystem::read_symlink("/proc/self/exe").string();
    std::string filter = "--gtest_filter=DriscServiceChild.Run";
    std::array<char*, 3> argv = {exe.data(), filter.data(), nullptr};
    pid_t pid = 0;
    const int rc = ::posix_spawn(&pid, exe.c_str(), nullptr, nullptr, argv.data(), envp.data());
    TT_FATAL(rc == 0, "posix_spawn {} failed ({})", exe, std::strerror(rc));
    return pid;
}

// Kills and reaps the child when it goes out of scope still running.
class ChildGuard {
public:
    explicit ChildGuard(pid_t pid) : pid_(pid) {}
    ~ChildGuard() {
        if (::waitpid(pid_, nullptr, WNOHANG) == 0) {
            ::kill(pid_, SIGKILL);
            ::waitpid(pid_, nullptr, 0);
        }
    }
    ChildGuard(const ChildGuard&) = delete;
    ChildGuard& operator=(const ChildGuard&) = delete;

private:
    pid_t pid_;
};

int exit_code(int status) { return WIFEXITED(status) ? WEXITSTATUS(status) : -WTERMSIG(status); }

// The child's exit code, or -(signal) when a signal ended it. Kills it and throws when it runs past child_timeout.
int wait_child(pid_t pid) {
    const auto deadline = std::chrono::steady_clock::now() + child_timeout;
    int status = 0;
    while (true) {
        const pid_t done = ::waitpid(pid, &status, WNOHANG);
        TT_FATAL(done >= 0, "waitpid {} failed ({})", pid, std::strerror(errno));
        if (done == pid) {
            return exit_code(status);
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            ::kill(pid, SIGKILL);
            ::waitpid(pid, nullptr, 0);
            TT_THROW("child {} ran past {} s and was killed", pid, child_timeout.count());
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}

std::optional<std::string> take_report(const std::string& path) {
    if (!std::filesystem::exists(path)) {
        return std::nullopt;
    }
    std::ifstream in(path);
    std::string report((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    in.close();
    std::filesystem::remove(path);
    return report;
}

// The first report of a child that keeps running after writing it. Nullopt when the child exits first or `timeout`
// passes.
std::optional<std::string> wait_for_report(pid_t pid, const std::string& path, std::chrono::seconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
        if (std::filesystem::exists(path)) {
            std::ifstream in(path);
            return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        }
        if (::waitpid(pid, nullptr, WNOHANG) == pid) {
            return std::nullopt;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return std::nullopt;
}

void write_report(const std::string& text) {
    const std::string path = std::getenv("DRISC_SERVICE_CHILD_OUT");
    {
        std::ofstream out(path + ".tmp");
        out << text;
    }
    std::filesystem::rename(path + ".tmp", path);
}

std::string child_env(const char* name) {
    const char* value = std::getenv(name);
    TT_FATAL(value != nullptr, "the child needs {}", name);
    return value;
}

// One "seat <bank> <noc> <slot> <gen>" line per seat.
std::string describe_attachments(Client& client) {
    std::string seats;
    for (const uint32_t bank : client.banks()) {
        for (uint32_t noc = 0; noc < num_nocs; noc++) {
            const SeatClient& seat = client.seat(bank, noc);
            seats += fmt::format(
                "seat {} {} {} {}\n",
                bank,
                noc,
                SeatClientAccess::impl(seat).slot(),
                SeatClientAccess::impl(seat).gen());
        }
    }
    return seats;
}

// client: attaches to DRISC_SERVICE_CHILD_BANKS ("0 3 5") and runs DRISC_SERVICE_CHILD_ROUNDS random rounds in DRAM
// region DRISC_SERVICE_CHILD_REGION, then ends as DRISC_SERVICE_CHILD_END says:
//   abort: std::abort().  exit: _exit(3), skipping every destructor.  loop: ignores the round count, runs until killed.
// Reports "ready\n" + its attachments once attached, or "error: <what>" (exit 1) on any failure, a data mismatch
// included.
void run_client_child() {
    const rlimit no_core{0, 0};
    ::setrlimit(RLIMIT_CORE, &no_core);
    std::vector<uint32_t> banks;
    std::istringstream bank_list(child_env("DRISC_SERVICE_CHILD_BANKS"));
    for (uint32_t bank = 0; bank_list >> bank;) {
        banks.push_back(bank);
    }
    const auto region = static_cast<uint32_t>(std::stoul(child_env("DRISC_SERVICE_CHILD_REGION")));
    const uint64_t rounds = std::stoull(child_env("DRISC_SERVICE_CHILD_ROUNDS"));
    const std::string end = child_env("DRISC_SERVICE_CHILD_END");
    try {
        Device device;
        Client client(device.umd, chip_id, banks);
        write_report("ready\n" + describe_attachments(client));
        Exerciser exerciser(device, client, region, next_nonce());
        for (uint64_t i = 0; end == "loop" || i < rounds; i++) {
            const std::string mismatch = exerciser.random_round();
            if (!mismatch.empty()) {
                write_report("error: " + mismatch);
                std::_Exit(1);
            }
        }
        if (end == "abort") {
            std::abort();
        }
        std::_Exit(3);
    } catch (const std::exception& e) {
        write_report(fmt::format("error: {}", e.what()));
        std::_Exit(1);
    }
}

// metal_cycle: opens and closes a unit mesh on chip 0, then reports whether its DRAM programmable cores were on
// ("1" or "0"), or "error: <what>" when the open throws.
void run_metal_cycle_child() {
    std::shared_ptr<distributed::MeshDevice> mesh;
    try {
        mesh = distributed::MeshDevice::create_unit_mesh(chip_id);
    } catch (const std::exception& e) {
        write_report(fmt::format("error: {}", e.what()));
        return;
    }
    const bool dram_cores = MetalContext::instance().hal().has_programmable_core_type(HalProgrammableCoreType::DRAM);
    mesh->close();
    write_report(dram_cores ? "1" : "0");
}

TEST(DriscServiceChild, Run) {
    const char* role = std::getenv("DRISC_SERVICE_CHILD_ROLE");
    if (role == nullptr) {
        GTEST_SKIP() << "Runs only as the child of a cross-process DRISC service test";
    }
    if (std::string_view(role) == "client") {
        run_client_child();
    } else {
        ASSERT_EQ(std::string_view(role), "metal_cycle");
        run_metal_cycle_child();
    }
}

struct Attachment {
    uint32_t bank;
    uint32_t noc;
    uint32_t slot;
    uint32_t gen;
};

std::vector<Attachment> parse_attachments(const std::string& report) {
    std::vector<Attachment> attachments;
    std::istringstream in(report);
    for (std::string line; std::getline(in, line);) {
        std::istringstream words(line);
        std::string tag;
        Attachment a{};
        if (words >> tag >> a.bank >> a.noc >> a.slot >> a.gen && tag == "seat") {
            attachments.push_back(a);
        }
    }
    return attachments;
}

std::string metal_cycle(std::vector<std::string> env = {}) {
    const std::string out = child_out_path();
    const pid_t pid = spawn_child("metal_cycle", out, std::move(env));
    const int code = wait_child(pid);
    const auto report = take_report(out);
    TT_FATAL(report.has_value(), "the metal open/close child wrote no report (exit code {})", code);
    return *report;
}

std::vector<std::string> client_child_env(
    const std::vector<uint32_t>& banks, uint32_t region, uint64_t rounds, const std::string& end) {
    std::string bank_list;
    for (const uint32_t bank : banks) {
        bank_list += fmt::format("{} ", bank);
    }
    return {
        "DRISC_SERVICE_CHILD_BANKS=" + bank_list,
        fmt::format("DRISC_SERVICE_CHILD_REGION={}", region),
        fmt::format("DRISC_SERVICE_CHILD_ROUNDS={}", rounds),
        "DRISC_SERVICE_CHILD_END=" + end};
}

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
    ASSERT_TRUE(lock.has_value() && lock->sole()) << "bank 0's NoC0 seat is in use";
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
    ASSERT_TRUE(lock.has_value() && lock->sole()) << "bank 0's NoC0 seat is in use";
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

// A small command from one client completes within latency_limit while another client's 64 MiB batch or single
// command runs on the same seat, rather than waiting for it to finish.
TEST_F(DriscService, SmallCommandIsNotHeldBehindAnotherClientsLargeOne) {
    constexpr uint32_t bulk_entry = 1 << 20;
    constexpr uint32_t bulk_size = abi::BATCH_MAX_COMMANDS * bulk_entry;
    constexpr uint32_t small_size = 64 * 1024;
    constexpr auto bulk_head_start = std::chrono::microseconds(300);
    constexpr auto latency_limit = std::chrono::microseconds(50);
    constexpr uint32_t trials = 8;
    std::optional<Client> bulk_client;
    std::optional<Client> small_client;
    attach(bulk_client, {0});
    attach(small_client, {0});
    SeatClient& bulk = bulk_client->seat(0, 0);
    SeatClient& small = small_client->seat(0, 0);
    HostMemory host(device(), small_size);
    const uint64_t bulk_src = dram_test_offset;
    const uint64_t bulk_dst = bulk_src + bulk_size;
    const uint64_t small_src = bulk_dst + bulk_size;
    std::vector<Copy> bulk_batch;
    bulk_batch.reserve(abi::BATCH_MAX_COMMANDS);
    for (uint32_t i = 0; i < abi::BATCH_MAX_COMMANDS; i++) {
        bulk_batch.push_back(
            {bulk_client->dram(0, bulk_src + i * bulk_entry),
             bulk_client->dram(0, bulk_dst + i * bulk_entry),
             bulk_entry});
    }
    const Copy bulk_single{bulk_client->dram(0, bulk_src), bulk_client->dram(0, bulk_dst), bulk_size};

    // Seeds the small command's source with a fresh pattern and returns its nonce.
    const auto stage_small = [&] {
        const uint64_t nonce = next_nonce();
        std::vector<uint32_t> words(small_size / sizeof(uint32_t));
        fill_pattern(words.data(), small_size, nonce, 0, small_src);
        device().write_dram(0, small_src, words.data(), small_size);
        std::memset(host.at(0), 0, small_size);
        return nonce;
    };
    // Issue-to-done time of the staged DRAM->host copy on `small`, checked.
    const auto small_latency = [&](uint64_t nonce) {
        const Copy copy{small_client->dram(0, small_src), small_client->host(host.device_addr(0)), small_size};
        const auto start = std::chrono::steady_clock::now();
        EXPECT_TRUE(small.issue(copy));
        small.drain(drain_timeout);
        const auto latency = std::chrono::steady_clock::now() - start;
        EXPECT_EQ(pattern_mismatch(host.at(0), small_size, nonce, 0, small_src), "");
        return std::chrono::duration_cast<std::chrono::microseconds>(latency);
    };
    const auto median = [](std::vector<std::chrono::microseconds> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };

    // Also keeps the small command clear of the posted writes that seed its source.
    const auto wait_head_start = [&] {
        const auto end = std::chrono::steady_clock::now() + bulk_head_start;
        while (std::chrono::steady_clock::now() < end) {
        }
    };

    std::vector<std::chrono::microseconds> alone;
    for (uint32_t trial = 0; trial < trials; trial++) {
        const uint64_t nonce = stage_small();
        wait_head_start();
        alone.push_back(small_latency(nonce));
    }
    for (const bool batch : {true, false}) {
        SCOPED_TRACE(batch ? "behind a batch" : "behind a single command");
        std::vector<std::chrono::microseconds> behind;
        for (uint32_t trial = 0; trial < trials; trial++) {
            const uint64_t nonce = stage_small();
            ASSERT_TRUE(batch ? bulk.issue_batch(bulk_batch) : bulk.issue(bulk_single));
            wait_head_start();
            ASSERT_GT(bulk.in_flight(), 0u) << "the bulk command finished before the small one was issued";
            behind.push_back(small_latency(nonce));
            bulk.drain(drain_timeout);
        }
        fmt::print(
            "{} MiB {}: small command alone {} us, behind it {} us (medians of {})\n",
            bulk_size >> 20,
            batch ? "batch" : "single",
            median(alone).count(),
            median(behind).count(),
            trials);
        EXPECT_LT(median(behind), latency_limit);
    }
    small_client.reset();
    bulk_client.reset();
    expect_all_stopped({0});
}

// Clients that keep one seat's queues full share its bytes equally, whatever their command sizes, and together keep the
// seat's bandwidth to within 5%.
TEST_F(DriscService, SharesSeatBandwidthEqually) {
    constexpr auto warmup = std::chrono::milliseconds(5);
    constexpr auto interval = std::chrono::milliseconds(50);
    constexpr uint64_t batch_bytes = 4 << 20;
    struct Mix {
        std::vector<double> shares;  // of the bytes the seat copied, per client
        double gbps;
    };
    // One client per entry of `command_sizes` on seat (bank 0, NoC0), each keeping its queue full of batches of DRAM
    // copies of that size in the bank. Batches, so that the host's per-issue cost cannot leave a queue empty; of
    // batch_bytes each, so that every client's progress is counted in the same small steps.
    const auto measure = [&](const std::vector<uint32_t>& command_sizes) {
        const size_t n = command_sizes.size();
        std::vector<std::optional<Client>> clients(n);
        std::vector<std::vector<Copy>> batches;
        uint64_t src = dram_test_offset;
        for (size_t i = 0; i < n; i++) {
            attach(clients[i], {0});
            TT_FATAL(batch_bytes % command_sizes[i] == 0, "a batch holds whole commands");
            batches.emplace_back(
                batch_bytes / command_sizes[i],
                Copy{clients[i]->dram(0, src), clients[i]->dram(0, src + command_sizes[i]), command_sizes[i]});
            src += 2 * command_sizes[i];
        }
        std::vector<uint64_t> issued(n);
        const auto keep_full_until = [&](std::chrono::steady_clock::time_point end) {
            while (std::chrono::steady_clock::now() < end) {
                for (size_t i = 0; i < n; i++) {
                    for (uint32_t k = 0;
                         k < abi::CLIENT_QUEUE_CAPACITY && clients[i]->seat(0, 0).issue_batch(batches[i]);
                         k++) {
                        issued[i]++;
                    }
                }
            }
        };
        const auto completed_bytes = [&] {
            std::vector<uint64_t> bytes;
            bytes.reserve(n);
            for (size_t i = 0; i < n; i++) {
                bytes.push_back((issued[i] - clients[i]->seat(0, 0).in_flight()) * batch_bytes);
            }
            return bytes;
        };
        keep_full_until(std::chrono::steady_clock::now() + warmup);
        const std::vector<uint64_t> before = completed_bytes();
        const auto start = std::chrono::steady_clock::now();
        keep_full_until(start + interval);
        const std::vector<uint64_t> after = completed_bytes();
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        Mix mix{};
        uint64_t total = 0;
        for (size_t i = 0; i < n; i++) {
            total += after[i] - before[i];
        }
        for (size_t i = 0; i < n; i++) {
            mix.shares.push_back(double(after[i] - before[i]) / total);
        }
        mix.gbps = double(total) / seconds / 1e9;
        for (std::optional<Client>& client : clients) {
            client->seat(0, 0).drain(drain_timeout);
            client.reset();
        }
        return mix;
    };
    const auto expect_equal_shares = [](const Mix& mix, const char* what) {
        const double fair = 1.0 / mix.shares.size();
        for (size_t i = 0; i < mix.shares.size(); i++) {
            EXPECT_NEAR(mix.shares[i], fair, 0.05 * fair) << what << ", client " << i;
        }
    };

    constexpr uint32_t large = 1 << 20;
    constexpr uint32_t small = 64 << 10;
    const double alone = measure({large}).gbps;
    fmt::print("1 client: {:.2f} GB/s\n", alone);

    const Mix two = measure({large, large});
    fmt::print("2 clients: {:.3f} / {:.3f} of {:.2f} GB/s\n", two.shares[0], two.shares[1], two.gbps);
    expect_equal_shares(two, "2 clients");
    EXPECT_GT(two.gbps, 0.95 * alone);

    const Mix three = measure({large, large, large});
    fmt::print(
        "3 clients: {:.3f} / {:.3f} / {:.3f} of {:.2f} GB/s\n",
        three.shares[0],
        three.shares[1],
        three.shares[2],
        three.gbps);
    expect_equal_shares(three, "3 clients");
    EXPECT_GT(three.gbps, 0.95 * alone);

    // Turns are bytes, not commands: 64 KiB commands get as many bytes as 1 MiB ones. A 64 KiB command ends in a short
    // chunk, so its turns would run past CHUNK_SIZE unless the piece after that chunk is cut to fit.
    const Mix sizes = measure({large, small});
    fmt::print(
        "1 MiB + 64 KiB commands: {:.3f} / {:.3f} of {:.2f} GB/s\n", sizes.shares[0], sizes.shares[1], sizes.gbps);
    expect_equal_shares(sizes, "1 MiB + 64 KiB commands");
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
    ASSERT_TRUE(metal.has_value()) << "something else holds the last bank's NoC1 seat";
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

// Another process opens and closes metal while a client holds bank 0. Metal must turn its DRAM programmable cores off
// rather than take the seats, refuse to open when they are forced on, and leave the client's kernels running.
TEST_F(DriscService, MetalElsewhereLeavesClientsRunning) {
    ASSERT_EQ(metal_cycle(), "1") << "metal turned its DRAM programmable cores off with no client attached, so the "
                                     "checks below would pass without any seat lock";
    std::optional<Client> client;
    attach(client, {0});
    EXPECT_EQ(metal_cycle(), "0") << "metal enabled its DRAM programmable cores while a client held a seat";
    const std::string forced = metal_cycle({"TT_METAL_ENABLE_BLACKHOLE_DRAM_PROGRAMMABLE_CORES=1"});
    EXPECT_TRUE(forced.starts_with("error:") && forced.find("holds the seat of") != std::string::npos)
        << "metal opened with its DRAM programmable cores forced on while a client held a seat: " << forced;
    Exerciser exerciser(device(), *client, 0, 5);
    for (uint32_t noc = 0; noc < num_nocs; noc++) {
        EXPECT_TRUE(client->seat(0, noc).running()) << "NoC" << noc;
        EXPECT_TRUE(heartbeat_moves(client->seat(0, noc))) << "NoC" << noc;
        const std::string mismatch = exerciser.round(0, noc, Op::h2d, 4, true);
        EXPECT_TRUE(mismatch.empty()) << mismatch;
    }
    client.reset();
    expect_all_stopped({0});
}

// A client child dies (SIGKILL mid-copy, abort, or _exit) while this process's client shares its seats: the KMD's exit
// write must free the dead child's slots, and this client must keep working. Then a child dies as the sole client: its
// kernels must stop.
class DriscServiceDeadClient : public DriscService, public ::testing::WithParamInterface<std::string> {};

TEST_P(DriscServiceDeadClient, IsDetached) {
    const std::string& end = GetParam();
    for (const bool shared : {true, false}) {
        SCOPED_TRACE(shared ? "shared seats" : "sole client");
        std::optional<Client> mine;
        if (shared) {
            attach(mine, {0});
        }
        const std::string out = child_out_path();
        const pid_t pid = spawn_child("client", out, client_child_env({0}, 1, 20, end));
        const ChildGuard guard(pid);
        const auto ready = wait_for_report(pid, out, child_timeout);
        ASSERT_TRUE(ready.has_value() && ready->starts_with("ready")) << "the child did not attach";
        const std::vector<Attachment> attachments = parse_attachments(*ready);
        ASSERT_EQ(attachments.size(), 2u) << *ready;
        if (end == "loop") {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            ASSERT_EQ(::kill(pid, SIGKILL), 0);
        }
        const int code = wait_child(pid);
        int want = -SIGKILL;
        if (end == "exit") {
            want = 3;
        } else if (end == "abort") {
            want = -SIGABRT;
        }
        const std::string last = take_report(out).value_or("");
        EXPECT_EQ(code, want) << last;

        const std::array<Seat, 2> seats = device().seats(0);
        for (const Attachment& a : attachments) {
            const DriscCore core = device().core(seats[a.noc]);
            const auto ack = [&] { return core.read_l1_u32(abi::L1CommandBlockLayout::ack_addr(a.slot)); };
            const uint32_t freed = abi::slot_word(abi::SLOT_FREED, a.gen);
            EXPECT_TRUE(wait_until(std::chrono::milliseconds(abi::DETACH_TIMEOUT_MS), [&] { return ack() == freed; }))
                << "NoC" << a.noc << " slot " << a.slot << ": ack " << ack() << ", want " << freed;
        }
        if (shared) {
            Exerciser exerciser(device(), *mine, 0, 6);
            for (uint32_t noc = 0; noc < num_nocs; noc++) {
                EXPECT_TRUE(mine->seat(0, noc).running()) << "NoC" << noc;
                const std::string mismatch = exerciser.round(0, noc, Op::d2d, 4, true);
                EXPECT_TRUE(mismatch.empty()) << mismatch;
            }
        }
        mine.reset();
        expect_all_stopped({0});
    }
}

INSTANTIATE_TEST_SUITE_P(
    Ends, DriscServiceDeadClient, ::testing::Values("loop", "abort", "exit"), [](const auto& info) {
        return info.param == "loop" ? std::string("Sigkill") : info.param;
    });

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

// A full queue refuses the next command without issuing it. Host copies of sizes off the 64 B grid write exactly
// their bytes: the guard bands on both sides of the destination keep their sentinel.
TEST_F(DriscService, QueueFullAndOddSizes) {
    std::optional<Client> client;
    attach(client, {0});
    SeatClient& seat = client->seat(0, 0);
    constexpr uint32_t big = 64 << 20;
    const Copy slow{client->dram(0, 3ull << 30), client->dram(0, (3ull << 30) + big), big};
    for (uint32_t i = 0; i < abi::CLIENT_QUEUE_CAPACITY; i++) {
        ASSERT_TRUE(seat.issue(slow)) << "command " << i << " found the queue full";
    }
    EXPECT_FALSE(seat.issue(slow)) << "the queue took more than " << abi::CLIENT_QUEUE_CAPACITY << " commands";
    EXPECT_EQ(seat.in_flight(), abi::CLIENT_QUEUE_CAPACITY);
    seat.drain(drain_timeout);
    EXPECT_EQ(seat.in_flight(), 0u);

    constexpr uint32_t chunk = abi::CHUNK_SIZE;
    constexpr uint32_t guard = 64;
    constexpr std::array<uint32_t, 6> odd_sizes = {1, 63, 65, chunk - 16, chunk + 16, 3 * chunk + 1};
    constexpr uint8_t sentinel = 0xA5;
    const auto round_up = [](uint32_t size) { return (size + 63) / 64 * 64; };
    HostMemory host(device(), 2 * guard + round_up(odd_sizes.back()));
    auto* host_bytes = reinterpret_cast<uint8_t*>(host.at(0));
    std::mt19937 rng(10);
    const uint64_t dram = dram_test_offset;
    const auto random_payload = [&](uint32_t size) {
        std::vector<uint8_t> payload(round_up(size));
        std::generate(payload.begin(), payload.end(), [&] { return static_cast<uint8_t>(rng()); });
        return payload;
    };
    const auto expect_guarded =
        [&](const std::vector<uint8_t>& landed, const std::vector<uint8_t>& payload, uint32_t size) {
            std::vector<uint8_t> expected(landed.size(), sentinel);
            std::copy_n(payload.begin(), size, expected.begin() + guard);
            const auto diff = std::mismatch(landed.begin(), landed.end(), expected.begin());
            EXPECT_TRUE(diff.first == landed.end())
                << "byte " << (diff.first - landed.begin()) << " of the span (payload at " << guard << "): got "
                << static_cast<uint32_t>(*diff.first) << ", expected " << static_cast<uint32_t>(*diff.second);
        };
    for (uint32_t noc = 0; noc < num_nocs; noc++) {
        SeatClient& on = client->seat(0, noc);
        for (const uint32_t size : odd_sizes) {
            for (const bool to_host : {false, true}) {
                SCOPED_TRACE(fmt::format("NoC{} {} B {}", noc, size, to_host ? "DRAM->host" : "host->DRAM"));
                const uint32_t span = 2 * guard + round_up(size);
                const std::vector<uint8_t> payload = random_payload(size);
                std::vector<uint8_t> landed(span, sentinel);
                if (to_host) {
                    device().write_dram(0, dram, payload.data(), round_up(size));
                    std::memset(host_bytes, sentinel, span);
                } else {
                    std::memcpy(host_bytes, payload.data(), payload.size());
                    device().write_dram(0, dram, landed.data(), span);
                }
                const Copy copy = to_host
                                      ? Copy{client->dram(0, dram), client->host(host.device_addr(guard)), size}
                                      : Copy{client->host(host.device_addr(0)), client->dram(0, dram + guard), size};
                ASSERT_TRUE(on.issue(copy));
                on.drain(drain_timeout);
                if (to_host) {
                    std::memcpy(landed.data(), host_bytes, span);
                } else {
                    device().read_dram(0, dram, landed.data(), span);
                }
                expect_guarded(landed, payload, size);
            }
        }
    }

    // CMD_LOCAL sizes on the 16 B grid but off the 64 B one.
    constexpr std::array<uint32_t, 6> local_sizes = {16, 48, 80, chunk - 16, chunk + 16, 3 * chunk + 16};
    const uint64_t local_dst = dram + slot_size;
    for (uint32_t noc = 0; noc < num_nocs; noc++) {
        for (const uint32_t size : local_sizes) {
            SCOPED_TRACE(fmt::format("NoC{} {} B DRAM->DRAM local", noc, size));
            const uint32_t span = 2 * guard + round_up(size);
            const std::vector<uint8_t> payload = random_payload(size);
            std::vector<uint8_t> landed(span, sentinel);
            device().write_dram(0, dram, payload.data(), payload.size());
            device().write_dram(0, local_dst, landed.data(), span);
            ASSERT_TRUE(client->seat(0, noc).issue({client->dram(0, dram), client->dram(0, local_dst + guard), size}));
            client->seat(0, noc).drain(drain_timeout);
            device().read_dram(0, local_dst, landed.data(), span);
            expect_guarded(landed, payload, size);
        }
    }
    client.reset();
    expect_all_stopped({0});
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

}  // namespace
}  // namespace tt::tt_metal
