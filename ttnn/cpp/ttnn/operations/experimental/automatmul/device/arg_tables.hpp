// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Argument tables (port of _dispatch.py: Launcher conversion + ArgArena). A kernel's per-core runtime args move into a
// persistent per-device L1 table row (same address on every core, each core its own row); the kernel source is wrapped
// so amm_args_init() (kernels/amm_args.h) points rta_l1_base at the row and applies the io-address fixups from the
// common args [.., row address, io0, io1, io2]. A launch then carries no per-core args: no per-(core, kernel) host work
// and no per-core runtime-arg writes in dispatch (DESIGN.md 2.16: 1-8 us device time at small M).

#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#if __has_include(<tt-metalium/memory/buffer/mesh_buffer.hpp>)  // tt-metal main (the old path warns there)
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#else
#include <tt-metalium/mesh_buffer.hpp>
#endif
#if __has_include(<tt-metalium/workload/legacy/program_descriptors.hpp>)  // tt-metal main (the old path warns there)
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#else
#include <tt-metalium/program_descriptors.hpp>
#endif

#include "automatmul_device_operation_types.hpp"
#include "automatmul_weight_layout.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::prim::automatmul::argtab {

using Rows = std::map<Core, std::vector<uint32_t>>;
// Places a table (content-keyed) and returns its L1 address, or nullopt when the store cannot take it (the kernel then
// keeps per-core runtime args).
using Placer = std::function<std::optional<uint32_t>(const Rows&)>;

// A per-core runtime arg the builder marked as an io address (io: 0 activation, 1 weight, 2 output).
struct AddrSlot {
    uint32_t kernel = 0;
    Core core;
    uint32_t index = 0;
    uint32_t io = 0;
};

struct Converted {
    std::vector<CommonSlot> common_slots;  // [row, io0, io1, io2] tails of the wrapped kernels (io slots only)
    std::vector<CoreSlot> core_slots;      // kernels left on per-core args
};

// The wrapper source of a kernel file (byte-identical to _dispatch.wrapper_source).
std::string wrapper_source(const std::string& path, uint32_t crta_base, const std::string& args_h);
// A kernel with a plain `void kernel_main()` (no NAMESPACE / MAIN wrapper) can be wrapped (_dispatch._wrappable).
bool wrappable(const std::string& path);

// What the conversions did in this process (tests / benches: a kernel left with per-core args costs device dispatch
// time, so a silent fallback must be visible).
struct ConvertStats {
    uint64_t converted = 0;         // kernels moved to a table
    uint64_t kept_unwrappable = 0;  // kernels with per-core args whose source cannot be wrapped
    uint64_t kept_store = 0;        // kernels left with per-core args because the store refused (full / N13)
};
ConvertStats convert_stats();

// Convert `pd` in place (_dispatch.Launcher.__init__). slots: the builder's io-address args; weights: (io, extent)
// ranges searched by value for weight-address args.
Converted convert(
    tt::tt_metal::ProgramDescriptor& pd,
    const std::vector<AddrSlot>& slots,
    const std::vector<uint32_t>& addrs,
    const std::vector<std::pair<uint32_t, uint32_t>>& weights,
    const Placer& place,
    const std::string& args_h,
    const std::function<bool(const std::string&)>& is_wrappable = wrappable);

// _dispatch.MeshLauncher's conversion of per-die programs (same kernels / CBs / semaphores, per-core args differing):
// each kernel's per-core args into one per-die table (place_per_die) when every die's copy has the same signature;
// then, if no kernel kept per-core args and the dies' descriptors are identical, they launch as one SPMD program.
struct MeshConverted {
    std::vector<CommonSlot> common_slots;                // the same on every die
    std::vector<std::vector<CoreSlot>> core_slots;       // per die
    bool spmd = false;
};
using PerDiePlacer = std::function<std::optional<uint32_t>(const std::map<uint32_t, Rows>&)>;
MeshConverted convert_mesh(
    std::vector<tt::tt_metal::ProgramDescriptor>& dies,
    const std::vector<AddrSlot>& slots,
    const std::vector<uint32_t>& addrs,
    const std::vector<std::pair<uint32_t, uint32_t>>& weights,
    const PerDiePlacer& place,
    const std::string& args_h,
    bool enabled = true,
    const std::function<bool(const std::string&)>& is_wrappable = wrappable);

// USE (DESIGN §2.40): true while a trace is being captured on the device's current command queue (tt-metal's
// MeshCommandQueue::trace_id()). tt-metal refuses every new program (and every buffer write) during a capture, so an
// automatmul call signature first seen inside a capture cannot run there.
bool capturing(tt::tt_metal::distributed::MeshDevice* device);
// throws std::invalid_argument (Python ValueError) naming the warm-up when capturing(device)
void refuse_in_capture(tt::tt_metal::distributed::MeshDevice* device, const char* what);
// USE: incremented by every Store::release(): the native launch hash carries it (when nonzero), so no cached program
// that holds a released table address is ever launched again
uint64_t release_epoch();

// The per-device table store (_dispatch.ArgArena): L1 HEIGHT_SHARDED chunks over the whole grid, content-keyed tables,
// first chunk 16 KB per core (X7, DESIGN §2.18 N13: made at the first prepare / wrap on the device, while L1 is
// normally empty, so it sits at the top of L1 and does not have to grow under the caller's tensors), doubling, capped
// at 64 KB per core; freed only by release() (USE).
class Store {
public:
    static Store& of(tt::tt_metal::distributed::MeshDevice* device);
    // USE: free the device's store (its chunks and tables) and bump release_epoch(). Refused (std::invalid_argument)
    // during a trace capture and while fused-collective tables are placed (their cached launches hold the addresses).
    // Traces captured before must be released by the caller first. -> bytes per core freed
    static uint32_t release(tt::tt_metal::distributed::MeshDevice* device);
    std::optional<uint32_t> place(const Rows& rows);
    // X2 (the fused collectives): one table at one address, each die (row-major mesh index) its own rows; dies not
    // listed get nothing (_dispatch.ArgArena.place(per_die=...))
    std::optional<uint32_t> place_per_die(const std::map<uint32_t, Rows>& per_die);
    uint32_t bytes_per_core() const;
    uint32_t used_bytes_per_core() const;
    size_t chunks() const { return chunks_.size(); }
    uint32_t refused_n13() const { return refused_n13_; }
    uint32_t refused_full() const { return refused_full_; }
    bool broken() const { return broken_; }
    // USE: table writes (one blocking chunk write per new table) and their host time (ns); the largest store held
    uint64_t writes() const { return writes_; }
    uint64_t write_ns() const { return write_ns_; }
    uint32_t max_bytes_per_core() const { return max_bytes_; }
    // at least kb KB per core now (call while L1 is empty: the store then sits at the top of L1); the fused
    // collectives' weights ask ARENA_CCL_KB (32)
    void reserve(uint32_t kb = 16);

private:
    explicit Store(tt::tt_metal::distributed::MeshDevice* device);
    struct Chunk {
        uint32_t words = 0;
        uint32_t used = 0;
        uint32_t addr = 0;
        std::vector<std::vector<uint32_t>> host;  // [dies][cores][words]
    };
    Chunk* chunk_for(uint32_t need);
    Chunk* alloc(uint32_t words);
    void write(Chunk& c);
    tt::tt_metal::distributed::MeshDevice* device_;
    int device_id_ = 0;  // MeshDevice::id(): unique per opened device (the pointer is reused after a close)
    uint32_t gx_ = 0, gy_ = 0, nd_ = 1;
    std::vector<std::unique_ptr<Chunk>> chunks_;
    std::vector<std::shared_ptr<tt::tt_metal::distributed::MeshBuffer>> buffers_;
    std::map<std::vector<uint32_t>, uint32_t> tables_;  // content key -> address
    bool broken_ = false;
    uint32_t refused_n13_ = 0, refused_full_ = 0;
    uint64_t writes_ = 0, write_ns_ = 0;
    uint32_t max_bytes_ = 0;
    uint32_t per_die_tables_ = 0;  // place_per_die tables (the fused collectives)
    bool warned_ = false;          // the one-time refusal warning
    void warn_refused(const char* why);
};

}  // namespace ttnn::experimental::prim::automatmul::argtab
