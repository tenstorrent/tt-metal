// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Host side of the X280 -> host D2H socket, with no tt-metal, UMD or HAL dependency.
// It talks to the kernel driver through tt-kmd-lib only.
//
// This copies what tt_metal/distributed/d2h_socket.cpp and pinned_memory.cpp do for an L2CPU
// sender on Blackhole (64-bit PCIe addressing):
//   1. mmap one buffer laid out as [FIFO (fifo_size)][bytes_sent (4 bytes)] and pin it.
//   2. Give the device the IOVA of the buffer (not the NOC address; that is only for 36-bit parts).
//   3. Write the sender config block into the X280's LIM through a 2 MiB window.
//   4. Poll bytes_sent in host memory, copy pages out, then write bytes_acked into the config block.
//
// Differences from Metal, on purpose:
//   - fifo_size must be a multiple of page_size, so the "tail wrap" accounting is not needed.
//   - No NUMA binding and no connector shared-memory state (performance and cross-process only).
//   - The tile coordinates are constants, not read from a SOC descriptor.

#include <tt-kmd-lib/tt_kmd_lib.h>

#include <dirent.h>
#include <emmintrin.h>
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>

namespace kmd_d2h {

// X280 LIM, as seen from the NOC. Same values as x280_address_map.h (X280_LIM_BASE and the heartbeat offset).
constexpr uint64_t kLimBase = 0x08000000ULL;
constexpr uint64_t kWindowSize = TT_TLB_SIZE_2M;
constexpr uint64_t kHeartbeatAddr = kLimBase + 0x00131C00ULL;
constexpr uint64_t kHeartbeatMagic = 0x544C4D5F414C4956ULL;  // "TLM_ALIV"

// The PCIe tile's translated NOC coordinate on Blackhole: pcie_translated_coordinate_start_x/y in UMD's
// blackhole_implementation.hpp. It only holds for the first PCIe tile.
constexpr uint32_t kPcieTranslatedX = 19;
constexpr uint32_t kPcieTranslatedY = 24;

// Blackhole's NOC_XY_ENCODING(x, y): the y coordinate sits above 6 node-id bits. The firmware decodes it
// with x = enc & 0x3F and y = (enc >> 6) & 0x3F.
constexpr uint32_t pcie_xy_encoding(uint32_t x, uint32_t y) { return (y << 6) | x; }

// The sender config block the firmware reads (D2HSocketConfig in telemetry_firmware_socket.c). This is
// Metal's sender_socket_md (28 bytes) padded to 32, then bytes_acked padded to 16, then the 12-byte
// encoding padded to 16, with 16-byte L1 alignment.
struct SenderConfig {
    uint32_t bytes_sent;
    uint32_t num_downstreams;
    uint32_t write_ptr;
    uint32_t bytes_sent_addr_lo;
    uint32_t fifo_addr_lo;
    uint32_t fifo_size;
    uint32_t is_d2h;
    uint32_t pad0;
    uint32_t bytes_acked;
    uint32_t pad1[3];
    uint32_t bytes_sent_addr_hi;
    uint32_t fifo_addr_hi;
    uint32_t pcie_xy_enc;
    uint32_t pad2;
};
static_assert(sizeof(SenderConfig) == 64, "config block size");
static_assert(offsetof(SenderConfig, is_d2h) == 24, "is_d2h offset");
static_assert(offsetof(SenderConfig, bytes_acked) == 32, "bytes_acked offset");
static_assert(offsetof(SenderConfig, bytes_sent_addr_hi) == 48, "encoding offset");

struct Heartbeat {
    uint64_t magic;
    uint64_t counter;
};

struct Options {
    // -1 means use the lowest-numbered device under /dev/tenstorrent.
    int device_index = -1;
    // The X280 tile. For L2CPU tiles the translated and NOC0 coordinates are the same. (8,3) is the
    // first of (8,3) (8,5) (8,7) (8,9); a harvested part can leave a different first tile.
    uint32_t x280_x = 8;
    uint32_t x280_y = 3;
    uint64_t config_addr = 0x08133000ULL;
    uint32_t page_size = 64;
    uint32_t fifo_size = 64 * 1000;
};

// The lowest N for which /dev/tenstorrent/N exists, or -1 if there is none.
inline int find_first_device() {
    DIR* dir = opendir("/dev/tenstorrent");
    if (dir == nullptr) {
        return -1;
    }
    int lowest = -1;
    while (const dirent* entry = readdir(dir)) {
        char* end = nullptr;
        const long value = std::strtol(entry->d_name, &end, 10);
        if (end != entry->d_name && *end == '\0' && value >= 0 && (lowest < 0 || value < lowest)) {
            lowest = static_cast<int>(value);
        }
    }
    closedir(dir);
    return lowest;
}

// Reads X280_TILE_X, X280_TILE_Y and TT_DEVICE_INDEX if they are set. Missing or bad values keep the defaults.
inline Options options_from_environment() {
    Options options;
    auto read_env = [](const char* name, uint32_t& out) {
        const char* text = std::getenv(name);
        if (text == nullptr) {
            return;
        }
        char* end = nullptr;
        unsigned long value = std::strtoul(text, &end, 0);
        if (end != text && *end == '\0') {
            out = static_cast<uint32_t>(value);
        }
    };
    uint32_t device = 0;
    if (const char* text = std::getenv("TT_DEVICE_INDEX"); text != nullptr) {
        read_env("TT_DEVICE_INDEX", device);
        options.device_index = static_cast<int>(device);
    }
    read_env("X280_TILE_X", options.x280_x);
    read_env("X280_TILE_Y", options.x280_y);
    return options;
}

class Receiver {
public:
    explicit Receiver(const Options& options) : options_(options) {
        if (options_.page_size == 0 || options_.fifo_size % options_.page_size != 0) {
            throw std::invalid_argument("fifo_size must be a non-zero multiple of page_size");
        }
        if (options_.config_addr < kLimBase || options_.config_addr + sizeof(SenderConfig) > kLimBase + kWindowSize) {
            throw std::invalid_argument("config block must lie inside the 2 MiB LIM window");
        }

        try {
            open_device();
            allocate_and_pin_buffer();
            map_x280_window();
            write_config_block();
        } catch (...) {
            release();
            throw;
        }
    }

    ~Receiver() { release(); }

    Receiver(const Receiver&) = delete;
    Receiver& operator=(const Receiver&) = delete;

    int device_index() const { return options_.device_index; }
    uint32_t page_size() const { return options_.page_size; }
    uint32_t fifo_size() const { return options_.fifo_size; }
    uint64_t fifo_iova() const { return fifo_iova_; }

    // Whole pages the firmware has written and we have not read yet.
    uint32_t pages_available() {
        return (load_bytes_sent() - bytes_acked_) / options_.page_size;
    }

    // Blocks until num_pages are available, copies them out and acks them.
    void read(void* data, uint32_t num_pages) {
        const uint32_t num_bytes = num_pages * options_.page_size;
        if (num_bytes > options_.fifo_size) {
            throw std::invalid_argument("cannot read more pages than the FIFO holds");
        }
        while (load_bytes_sent() - bytes_acked_ < num_bytes) {
            std::this_thread::yield();
        }

        // A multi-page read can straddle the end of the FIFO. A single page never does, because
        // fifo_size is a multiple of page_size.
        uint32_t head_bytes = num_bytes;
        if (read_ptr_ + num_bytes > options_.fifo_size) {
            head_bytes = options_.fifo_size - read_ptr_;
        }
        const uint32_t tail_bytes = num_bytes - head_bytes;
        std::memcpy(data, buffer_ + read_ptr_, head_bytes);
        if (tail_bytes > 0) {
            std::memcpy(static_cast<uint8_t*>(data) + head_bytes, buffer_, tail_bytes);
        }

        read_ptr_ = (read_ptr_ + num_bytes) % options_.fifo_size;
        bytes_acked_ += num_bytes;
        send_ack();
    }

    // The firmware's heartbeat, or nothing if the magic is not there (no firmware, or it is not running).
    std::optional<Heartbeat> read_heartbeat() {
        Heartbeat beat;
        beat.magic = read_lim_u64(kHeartbeatAddr);
        if (beat.magic != kHeartbeatMagic) {
            return std::nullopt;
        }
        beat.counter = read_lim_u64(kHeartbeatAddr + 8);
        return beat;
    }

private:
    void open_device() {
        if (options_.device_index < 0) {
            options_.device_index = find_first_device();
            if (options_.device_index < 0) {
                throw std::runtime_error("no devices under /dev/tenstorrent");
            }
        }
        const std::string path = "/dev/tenstorrent/" + std::to_string(options_.device_index);
        int rc = tt_device_open(path.c_str(), &device_, 0);
        if (rc != 0) {
            device_ = nullptr;
            fail("tt_device_open(" + path + ")", rc);
        }

        uint64_t arch = 0;
        rc = tt_device_get_attr(device_, TT_DEVICE_ATTR_CHIP_ARCH, &arch);
        if (rc != 0) {
            fail("tt_device_get_attr(CHIP_ARCH)", rc);
        }
        if (arch != TT_DEVICE_ARCH_BLACKHOLE) {
            throw std::runtime_error("this receiver only supports Blackhole");
        }
    }

    void allocate_and_pin_buffer() {
        // [FIFO][bytes_sent], rounded up to whole pages for the pin.
        const size_t os_page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        const size_t used = static_cast<size_t>(options_.fifo_size) + sizeof(uint32_t);
        alloc_size_ = (used + os_page - 1) / os_page * os_page;

        void* mapped = mmap(nullptr, alloc_size_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mapped == MAP_FAILED) {
            throw std::runtime_error(std::string("mmap for the FIFO failed: ") + std::strerror(errno));
        }
        buffer_ = static_cast<uint8_t*>(mapped);
        // Metal does both of these before pinning for a non-Tensix sender. The huge page hint is cheap;
        // NUMA binding is skipped here.
        madvise(buffer_, alloc_size_, MADV_HUGEPAGE);
        std::memset(buffer_, 0, alloc_size_);

        // Pins with a NOC mapping, like UMD does. With no IOMMU this fails, and we say so.
        uint64_t iova = 0;
        uint64_t noc_addr = 0;
        const int rc = tt_pin_pages(device_, buffer_, alloc_size_, TT_DMA_FLAG_NOC, &iova, &noc_addr);
        if (rc != 0) {
            fail("tt_pin_pages (is the IOMMU on?)", rc);
        }
        pinned_ = true;
        fifo_iova_ = iova;
    }

    void map_x280_window() {
        int rc = tt_tlb_alloc(device_, kWindowSize, TT_MMIO_CACHE_MODE_WC, &tlb_);
        if (rc != 0) {
            tlb_ = nullptr;
            fail("tt_tlb_alloc", rc);
        }

        tt_noc_addr_config_t config;
        std::memset(&config, 0, sizeof(config));
        config.addr = kLimBase;  // must be a multiple of the window size; 0x08000000 is
        config.x_end = static_cast<uint16_t>(options_.x280_x);
        config.y_end = static_cast<uint16_t>(options_.x280_y);
        config.noc = 0;
        config.ordering = TT_NOC_ORDERING_STRICT;
        rc = tt_tlb_map(device_, tlb_, &config);
        if (rc != 0) {
            fail("tt_tlb_map", rc);
        }

        void* mmio = nullptr;
        rc = tt_tlb_get_mmio(tlb_, &mmio);
        if (rc != 0) {
            fail("tt_tlb_get_mmio", rc);
        }
        window_ = static_cast<volatile uint8_t*>(mmio);
    }

    // Written in the order that keeps the firmware from acting on half a block:
    //   - everything except is_d2h and bytes_sent first,
    //   - then is_d2h,
    //   - bytes_sent = 0 last. The firmware reconnects as soon as it sees a bytes_sent that is not
    //     the value it last wrote, so that store is what says "the block is ready".
    // Metal writes the whole blob in one ascending write_block; this only adds fences between groups.
    void write_config_block() {
        SenderConfig config;
        std::memset(&config, 0, sizeof(config));
        const uint64_t bytes_sent_iova = fifo_iova_ + options_.fifo_size;
        config.bytes_sent = 0;
        config.num_downstreams = 1;
        config.write_ptr = 0;
        config.bytes_sent_addr_lo = static_cast<uint32_t>(bytes_sent_iova & 0xFFFFFFFFULL);
        config.fifo_addr_lo = static_cast<uint32_t>(fifo_iova_ & 0xFFFFFFFFULL);
        config.fifo_size = options_.fifo_size;
        config.is_d2h = 1;
        config.bytes_sent_addr_hi = static_cast<uint32_t>(bytes_sent_iova >> 32);
        config.fifo_addr_hi = static_cast<uint32_t>(fifo_iova_ >> 32);
        config.pcie_xy_enc = pcie_xy_encoding(kPcieTranslatedX, kPcieTranslatedY);

        const uint32_t base = static_cast<uint32_t>(options_.config_addr - kLimBase);
        auto store = [&](size_t offset, uint32_t value) {
            *reinterpret_cast<volatile uint32_t*>(window_ + base + offset) = value;
        };

        // Clear bytes_acked so a restart does not inherit the last host's ack.
        store(offsetof(SenderConfig, bytes_acked), 0);
        store(offsetof(SenderConfig, num_downstreams), config.num_downstreams);
        store(offsetof(SenderConfig, write_ptr), config.write_ptr);
        store(offsetof(SenderConfig, bytes_sent_addr_lo), config.bytes_sent_addr_lo);
        store(offsetof(SenderConfig, fifo_addr_lo), config.fifo_addr_lo);
        store(offsetof(SenderConfig, fifo_size), config.fifo_size);
        store(offsetof(SenderConfig, bytes_sent_addr_hi), config.bytes_sent_addr_hi);
        store(offsetof(SenderConfig, fifo_addr_hi), config.fifo_addr_hi);
        store(offsetof(SenderConfig, pcie_xy_enc), config.pcie_xy_enc);
        _mm_sfence();
        store(offsetof(SenderConfig, is_d2h), config.is_d2h);
        _mm_sfence();
        store(offsetof(SenderConfig, bytes_sent), config.bytes_sent);
        _mm_sfence();
    }

    uint32_t load_bytes_sent() {
        _mm_mfence();
        auto* location = reinterpret_cast<uint32_t*>(buffer_ + options_.fifo_size);
        return std::atomic_ref<uint32_t>(*location).load(std::memory_order_acquire);
    }

    // Same as D2HSocket::notify_sender: a 32-bit store of bytes_acked into the config block, then sfence.
    void send_ack() {
        const uint64_t offset = options_.config_addr - kLimBase + offsetof(SenderConfig, bytes_acked);
        *reinterpret_cast<volatile uint32_t*>(window_ + offset) = bytes_acked_;
        _mm_sfence();
    }

    uint64_t read_lim_u64(uint64_t addr) {
        return *reinterpret_cast<volatile uint64_t*>(window_ + (addr - kLimBase));
    }

    [[noreturn]] void fail(const std::string& what, int rc) {
        throw std::runtime_error(what + " failed: " + std::strerror(rc < 0 ? -rc : rc));
    }

    void release() {
        if (tlb_ != nullptr) {
            tt_tlb_free(device_, tlb_);
            tlb_ = nullptr;
        }
        window_ = nullptr;
        if (pinned_) {
            tt_unpin_pages(device_, buffer_, alloc_size_);
            pinned_ = false;
        }
        if (buffer_ != nullptr) {
            munmap(buffer_, alloc_size_);
            buffer_ = nullptr;
        }
        if (device_ != nullptr) {
            tt_device_close(device_);
            device_ = nullptr;
        }
    }

    Options options_;
    tt_device_t* device_ = nullptr;
    tt_tlb_t* tlb_ = nullptr;
    volatile uint8_t* window_ = nullptr;
    uint8_t* buffer_ = nullptr;
    size_t alloc_size_ = 0;
    bool pinned_ = false;
    uint64_t fifo_iova_ = 0;
    uint32_t read_ptr_ = 0;
    uint32_t bytes_acked_ = 0;
};

}  // namespace kmd_d2h
