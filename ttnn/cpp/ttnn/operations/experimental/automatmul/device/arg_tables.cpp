// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "arg_tables.hpp"
#include "amm_debug.hpp"

#include <atomic>
#include <chrono>
#include <stdexcept>

#include <algorithm>
#include <fstream>
#include <mutex>
#include <regex>
#include <set>
#include <sstream>
#include <unordered_map>

#if __has_include(<tt-metalium/memory/buffer/buffer.hpp>)  // tt-metal main (the old path warns there)
#include <tt-metalium/memory/buffer/buffer.hpp>
#else
#include <tt-metalium/buffer.hpp>
#endif
#if __has_include(<tt-metalium/execution/distributed.hpp>)  // tt-metal main (the old path warns there)
#include <tt-metalium/execution/distributed.hpp>
#else
#include <tt-metalium/distributed.hpp>
#endif
#if __has_include(<tt-metalium/memory/buffer/mesh_buffer.hpp>)  // tt-metal main (the old path warns there)
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#else
#include <tt-metalium/mesh_buffer.hpp>
#endif
#if __has_include(<tt-metalium/mesh/mesh_device.hpp>)  // tt-metal main (the old path warns there)
#include <tt-metalium/mesh/mesh_device.hpp>
#else
#include <tt-metalium/mesh_device.hpp>
#endif
#if __has_include(<tt-metalium/execution/mesh_command_queue.hpp>)  // tt-metal main (the old path warns there)
#include <tt-metalium/execution/mesh_command_queue.hpp>
#else
#include <tt-metalium/mesh_command_queue.hpp>
#endif
#include <tt-logger/tt-logger.hpp>
#include "ttnn/core.hpp"
#include <tt_stl/assert.hpp>

namespace ttnn::experimental::prim::automatmul::argtab {

using namespace tt::tt_metal;

namespace {
constexpr uint32_t IO_BITS = 16;
constexpr uint32_t ARENA_WORDS0 = 16 * 256;     // 16 KB per core (ARENA_KB0)
constexpr uint32_t ARENA_MAX_WORDS = 64 * 256;  // 64 KB per core (ARENA_MAX_KB)
}  // namespace

std::string wrapper_source(const std::string& path, uint32_t crta_base, const std::string& args_h) {
    std::ostringstream s;
    s << "// automatmul arg-table wrapper of " << path << "\n"
      << "#define AMM_CRTA_BASE " << crta_base << "\n"
      << "#define kernel_main amm_wrapped_kernel_main\n"
      << "#include \"" << path << "\"\n"
      << "#undef kernel_main\n"
      << "#include \"" << args_h << "\"\n"
      << "void kernel_main() {\n    amm_args_init();\n    amm_wrapped_kernel_main();\n}\n";
    return s.str();
}

bool wrappable(const std::string& path) {
    static std::mutex mu;
    static std::unordered_map<std::string, bool> cache;
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(path);
    if (it != cache.end()) {
        return it->second;
    }
    bool ok = false;
    std::ifstream f(path);
    if (f) {
        std::stringstream ss;
        ss << f.rdbuf();
        const std::string src = ss.str();
        static const std::regex main_re(R"(\bvoid\s+kernel_main\s*\(\s*\))");
        static const std::regex def_re(R"(#\s*define\s+kernel_main\b)");
        ok = std::regex_search(src, main_re) && src.find("namespace NAMESPACE") == std::string::npos;
        if (std::regex_search(src, def_re) && src.find("push_macro(\"kernel_main\")") == std::string::npos) {
            ok = false;
        }
    }
    cache[path] = ok;
    return ok;
}

namespace {
std::atomic<uint64_t> g_converted{0}, g_kept_unwrappable{0}, g_kept_store{0};
}  // namespace

ConvertStats convert_stats() { return ConvertStats{g_converted.load(), g_kept_unwrappable.load(), g_kept_store.load()}; }

Converted convert(
    ProgramDescriptor& pd,
    const std::vector<AddrSlot>& slots,
    const std::vector<uint32_t>& addrs,
    const std::vector<std::pair<uint32_t, uint32_t>>& weights,
    const Placer& place,
    const std::string& args_h,
    const std::function<bool(const std::string&)>& is_wrappable) {
    Converted out;
    std::vector<std::tuple<uint32_t, uint32_t, uint64_t>> ranges;  // io, lo, hi
    for (const auto& [j, ext] : weights) {
        ranges.emplace_back(j, addrs[j], uint64_t(addrs[j]) + ext);
    }
    for (uint32_t ki = 0; ki < pd.kernels.size(); ++ki) {
        auto& kd = pd.kernels[ki];
        std::map<Core, std::vector<uint32_t>> given;
        for (const auto& [c, v] : kd.runtime_args) {
            given[{static_cast<uint32_t>(c.x), static_cast<uint32_t>(c.y)}] = v;
        }
        std::vector<Core> cores;
        for (const auto& r : kd.core_ranges.ranges()) {
            for (auto y = r.start_coord.y; y <= r.end_coord.y; ++y) {
                for (auto x = r.start_coord.x; x <= r.end_coord.x; ++x) {
                    cores.emplace_back(static_cast<uint32_t>(x), static_cast<uint32_t>(y));
                }
            }
        }
        std::map<Core, std::vector<uint32_t>> args;
        bool any = false;
        for (const auto& c : cores) {
            auto it = given.find(c);
            args[c] = it != given.end() ? it->second : std::vector<uint32_t>{};
            any = any || !args[c].empty();
        }
        if (!any) {
            continue;
        }
        std::map<Core, std::vector<std::pair<uint32_t, uint32_t>>> by_core;  // (index, io)
        for (const auto& s : slots) {
            if (s.kernel == ki) {
                by_core[s.core].emplace_back(s.index, s.io);
            }
        }
        auto keep_per_core = [&]() {
            for (const auto& [c, lst] : by_core) {
                for (const auto& [i, j] : lst) {
                    out.core_slots.push_back(CoreSlot{
                        .kernel = ki, .core = CoreCoord{c.first, c.second}, .index = i, .io = j,
                        .offset = args.at(c)[i] - addrs[j]});
                }
            }
        };
        const std::string src = kd.kernel_source;
        const bool conv =
            kd.source_type == KernelDescriptor::SourceType::FILE_PATH && is_wrappable(src);
        if (!conv) {
            ++g_kept_unwrappable;
            keep_per_core();
            continue;
        }
        Rows rows;
        size_t width = 0;
        for (const auto& [c, v] : args) {
            std::map<uint32_t, uint32_t> fix;
            auto bc = by_core.find(c);
            if (bc != by_core.end()) {
                for (const auto& [i, j] : bc->second) {
                    fix[i] = j;
                }
            }
            for (uint32_t i = 0; i < v.size(); ++i) {
                if (fix.contains(i)) {
                    continue;
                }
                for (const auto& [j, lo, hi] : ranges) {
                    if (lo <= v[i] && v[i] < hi) {
                        fix[i] = j;
                        break;
                    }
                }
            }
            std::vector<uint32_t> row{static_cast<uint32_t>(fix.size())};
            for (const auto& [i, j] : fix) {
                row.push_back(i | (j << IO_BITS));
                row.push_back(v[i] - addrs[j]);
            }
            row.insert(row.end(), v.begin(), v.end());
            width = std::max(width, row.size());
            rows[c] = std::move(row);
        }
        for (auto& [c, r] : rows) {
            r.resize(width, 0);
        }
        const auto row_addr = place(rows);
        if (!row_addr.has_value()) {  // the store is full: this kernel keeps per-core args
            ++g_kept_store;
            keep_per_core();
            continue;
        }
        ++g_converted;
        std::vector<uint32_t> pre(kd.common_runtime_args.begin(), kd.common_runtime_args.end());
        kd.kernel_source = wrapper_source(src, pre.size(), args_h);
        kd.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
        kd.runtime_args.clear();
        const uint32_t base = pre.size();
        pre.push_back(*row_addr);
        pre.insert(pre.end(), addrs.begin(), addrs.end());
        kd.common_runtime_args.assign(pre.begin(), pre.end());
        for (uint32_t j = 0; j < addrs.size(); ++j) {
            out.common_slots.push_back(CommonSlot{.kernel = ki, .index = base + 1 + j, .io = j, .offset = 0});
        }
    }
    return out;
}

// ------------------------------------------------------------------------------------------------ per-die programs
namespace {
bool same_kd(const KernelDescriptor& a, const KernelDescriptor& b) {  // _dispatch._kd_sig
    return a.kernel_source == b.kernel_source && a.source_type == b.source_type &&
           std::vector<uint32_t>(a.compile_time_args.begin(), a.compile_time_args.end()) ==
               std::vector<uint32_t>(b.compile_time_args.begin(), b.compile_time_args.end()) &&
           a.defines == b.defines && a.named_compile_time_args == b.named_compile_time_args &&
           std::vector<uint32_t>(a.common_runtime_args.begin(), a.common_runtime_args.end()) ==
               std::vector<uint32_t>(b.common_runtime_args.begin(), b.common_runtime_args.end()) &&
           a.core_ranges == b.core_ranges;
}

bool same_pd(const ProgramDescriptor& a, const ProgramDescriptor& b) {  // _dispatch._pd_sig
    if (a.kernels.size() != b.kernels.size() || a.cbs.size() != b.cbs.size() ||
        a.semaphores.size() != b.semaphores.size()) {
        return false;
    }
    for (size_t i = 0; i < a.kernels.size(); ++i) {
        if (!same_kd(a.kernels[i], b.kernels[i])) {
            return false;
        }
    }
    for (size_t i = 0; i < a.cbs.size(); ++i) {
        const auto &x = a.cbs[i], &y = b.cbs[i];
        if (x.total_size != y.total_size || !(x.core_ranges == y.core_ranges) ||
            x.format_descriptors.size() != y.format_descriptors.size()) {
            return false;
        }
        for (size_t j = 0; j < x.format_descriptors.size(); ++j) {
            if (x.format_descriptors[j].buffer_index != y.format_descriptors[j].buffer_index ||
                x.format_descriptors[j].page_size != y.format_descriptors[j].page_size) {
                return false;
            }
        }
    }
    for (size_t i = 0; i < a.semaphores.size(); ++i) {
        const auto &x = a.semaphores[i], &y = b.semaphores[i];
        if (x.id != y.id || !(x.core_ranges == y.core_ranges) || x.initial_value != y.initial_value) {
            return false;
        }
    }
    return true;
}
}  // namespace

MeshConverted convert_mesh(
    std::vector<ProgramDescriptor>& dies,
    const std::vector<AddrSlot>& slots,
    const std::vector<uint32_t>& addrs,
    const std::vector<std::pair<uint32_t, uint32_t>>& weights,
    const PerDiePlacer& place,
    const std::string& args_h,
    bool enabled,
    const std::function<bool(const std::string&)>& is_wrappable) {
    MeshConverted out;
    out.core_slots.resize(dies.size());
    TT_FATAL(!dies.empty(), "automatmul: no per-die programs");
    const size_t nk = dies[0].kernels.size();
    for (const auto& pd : dies) {
        TT_FATAL(pd.kernels.size() == nk, "automatmul: per-die programs with different kernel lists");
    }
    std::vector<std::tuple<uint32_t, uint32_t, uint64_t>> ranges;
    for (const auto& [j, ext] : weights) {
        ranges.emplace_back(j, addrs[j], uint64_t(addrs[j]) + ext);
    }
    std::map<uint32_t, std::map<Core, std::vector<std::pair<uint32_t, uint32_t>>>> by_k;
    for (const auto& s : slots) {
        by_k[s.kernel][s.core].emplace_back(s.index, s.io);
    }
    for (uint32_t ki = 0; ki < nk; ++ki) {
        std::map<uint32_t, Rows> per_die;
        bool any = false;
        for (uint32_t d = 0; d < dies.size(); ++d) {
            auto& kd = dies[d].kernels[ki];
            std::map<Core, std::vector<uint32_t>> given;
            for (const auto& [c, v] : kd.runtime_args) {
                given[{uint32_t(c.x), uint32_t(c.y)}] = v;
            }
            Rows rows;
            for (const auto& r : kd.core_ranges.ranges()) {
                for (auto y = r.start_coord.y; y <= r.end_coord.y; ++y) {
                    for (auto x = r.start_coord.x; x <= r.end_coord.x; ++x) {
                        const Core c{uint32_t(x), uint32_t(y)};
                        auto it = given.find(c);
                        const std::vector<uint32_t> v = it != given.end() ? it->second : std::vector<uint32_t>{};
                        any = any || !v.empty();
                        std::map<uint32_t, uint32_t> fix;
                        auto bk = by_k.find(ki);
                        if (bk != by_k.end()) {
                            auto bc = bk->second.find(c);
                            if (bc != bk->second.end()) {
                                for (const auto& [i, j] : bc->second) {
                                    fix[i] = j;
                                }
                            }
                        }
                        for (uint32_t i = 0; i < v.size(); ++i) {
                            if (fix.contains(i)) {
                                continue;
                            }
                            for (const auto& [j, lo, hi] : ranges) {
                                if (lo <= v[i] && v[i] < hi) {
                                    fix[i] = j;
                                    break;
                                }
                            }
                        }
                        std::vector<uint32_t> row{uint32_t(fix.size())};
                        for (const auto& [i, j] : fix) {
                            row.push_back(i | (j << IO_BITS));
                            row.push_back(v[i] - addrs[j]);
                        }
                        row.insert(row.end(), v.begin(), v.end());
                        rows[c] = std::move(row);
                    }
                }
            }
            per_die[d] = std::move(rows);
        }
        if (!any) {
            continue;
        }
        bool conv = enabled;
        for (uint32_t d = 0; d < dies.size() && conv; ++d) {
            const auto& kd = dies[d].kernels[ki];
            conv = kd.source_type == KernelDescriptor::SourceType::FILE_PATH && same_kd(kd, dies[0].kernels[ki]);
        }
        conv = conv && is_wrappable(dies[0].kernels[ki].kernel_source);
        std::optional<uint32_t> row_addr;
        if (conv) {
            size_t width = 0;
            for (const auto& [d, rows] : per_die) {
                for (const auto& [c, r] : rows) {
                    width = std::max(width, r.size());
                }
            }
            for (auto& [d, rows] : per_die) {
                for (auto& [c, r] : rows) {
                    r.resize(width, 0);
                }
            }
            row_addr = place(per_die);
        }
        if (!row_addr) {
            ++(conv ? g_kept_store : g_kept_unwrappable);
            auto bk = by_k.find(ki);
            if (bk != by_k.end()) {
                for (uint32_t d = 0; d < dies.size(); ++d) {
                    auto& kd = dies[d].kernels[ki];
                    for (const auto& [c, lst] : bk->second) {
                        for (const auto& [i, j] : lst) {
                            uint32_t val = 0;
                            for (const auto& [cc, v] : kd.runtime_args) {
                                if (cc.x == c.first && cc.y == c.second) {
                                    val = v.at(i);
                                }
                            }
                            out.core_slots[d].push_back(CoreSlot{
                                .kernel = ki, .core = CoreCoord{c.first, c.second}, .index = i, .io = j,
                                .offset = val - addrs[j]});
                        }
                    }
                }
            }
            continue;
        }
        ++g_converted;
        const std::string src = dies[0].kernels[ki].kernel_source;
        std::vector<uint32_t> pre(dies[0].kernels[ki].common_runtime_args.begin(),
                                  dies[0].kernels[ki].common_runtime_args.end());
        const uint32_t base = pre.size();
        std::vector<uint32_t> crt = pre;
        crt.push_back(*row_addr);
        crt.insert(crt.end(), addrs.begin(), addrs.end());
        for (auto& pd : dies) {
            auto& kd = pd.kernels[ki];
            kd.kernel_source = wrapper_source(src, base, args_h);
            kd.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            kd.runtime_args.clear();
            kd.common_runtime_args.assign(crt.begin(), crt.end());
        }
        for (uint32_t j = 0; j < addrs.size(); ++j) {
            out.common_slots.push_back(CommonSlot{.kernel = ki, .index = base + 1 + j, .io = j, .offset = 0});
        }
    }
    bool none_kept = true;
    for (const auto& v : out.core_slots) {
        none_kept = none_kept && v.empty();
    }
    bool same = true;
    for (size_t d = 1; d < dies.size(); ++d) {
        same = same && same_pd(dies[d], dies[0]);
    }
    out.spmd = none_kept && same;
    return out;
}

// ------------------------------------------------------------------------------------------------ trace capture
bool capturing(tt::tt_metal::distributed::MeshDevice* device) {
    // the queue ttnn dispatches this op to, and the one the store writes through (they differ only when a caller
    // selected another queue for ttnn)
    try {
        return ttnn::core::current_mesh_command_queue(*device).trace_id().has_value() ||
               device->mesh_command_queue().trace_id().has_value();
    } catch (const std::exception&) {
        return false;
    }
}

void refuse_in_capture(tt::tt_metal::distributed::MeshDevice* device, const char* what) {
    if (capturing(device)) {
        throw std::invalid_argument(
            std::string("automatmul: trace capture: ") + what +
            ": this call signature was not warmed up before the capture. tt-metal cannot build, load or write "
            "anything for a new program while a trace is captured (ttnn.linear neither): run the call once before "
            "begin_trace_capture, or warm its signatures with ttnn.experimental.automatmul.warmup(w, Ms, ...)");
    }
}

namespace {
std::atomic<uint64_t> g_release_epoch{0};
}  // namespace

uint64_t release_epoch() { return g_release_epoch.load(); }

// ------------------------------------------------------------------------------------------------ the store
namespace {
std::mutex g_mu;
// never destroyed: at process exit the stores' devices are closed (their buffers must not be freed after that)
using StoreMap = std::unordered_map<const tt::tt_metal::distributed::MeshDevice*, std::unique_ptr<Store>>;
StoreMap& g_stores = *new StoreMap();
}  // namespace

Store& Store::of(tt::tt_metal::distributed::MeshDevice* device) {
    std::lock_guard<std::mutex> lock(g_mu);
    auto& s = g_stores[device];
    // a device closed and another opened at the same address (pytest's per-test device): the old store's buffers are
    // gone with the old device; keep the old object alive (never freed) and start a new store
    if (s && s->device_id_ != device->id()) {
        static auto& retired = *new std::vector<std::unique_ptr<Store>>();
        retired.push_back(std::move(s));
    }
    if (!s) {
        s.reset(new Store(device));
    }
    return *s;
}

uint32_t Store::release(tt::tt_metal::distributed::MeshDevice* device) {
    refuse_in_capture(device, "release()");
    std::lock_guard<std::mutex> lock(g_mu);
    auto it = g_stores.find(device);
    if (it == g_stores.end() || !it->second || it->second->device_id_ != device->id()) {
        return 0;
    }
    Store& s = *it->second;
    if (s.per_die_tables_ > 0) {
        throw std::invalid_argument(
            "automatmul: release(): fused-collective weights (all_gather_matmul / matmul_reduce_scatter) hold "
            "tables in this device's store and their cached launches keep the addresses; release is not available "
            "on a device that ran a fused collective");
    }
    const uint32_t freed = s.bytes_per_core();
    // programs already enqueued may still read their tables: let them finish before the L1 is handed back
    tt::tt_metal::distributed::Finish(ttnn::core::current_mesh_command_queue(*device));
    tt::tt_metal::distributed::Finish(device->mesh_command_queue());
    g_release_epoch.fetch_add(1);
    g_stores.erase(it);  // (the buffers are freed with the store; the next call makes a new one)
    return freed;
}

void Store::warn_refused(const char* why) {
    if (warned_) {
        return;
    }
    warned_ = true;
    log_warning(tt::LogOp,
                "automatmul: an argument table was not placed ({}); its kernels keep per-core runtime args, which "
                "costs device time in traced replays. Size the store before the model's L1 tensors exist with "
                "ttnn.experimental.automatmul.reserve(device, kb) (store: {} KB per core held, {} KB used)",
                why, bytes_per_core() / 1024, used_bytes_per_core() / 1024);
}

Store::Store(tt::tt_metal::distributed::MeshDevice* device) : device_(device), device_id_(device->id()) {
    const auto g = device->compute_with_storage_grid_size();
    gx_ = g.x;
    gy_ = g.y;
    nd_ = std::max<uint32_t>(1, device->num_devices());
}

void Store::reserve(uint32_t kb) {
    // _dispatch.reserve: hold at least kb KB per core now (capped at ARENA_MAX_KB)
    const uint32_t want = std::min(kb * 256, ARENA_MAX_WORDS) / 64 * 64;
    uint32_t have = 0;
    for (const auto& c : chunks_) {
        have += c->words;
    }
    if (want > have) {
        alloc(chunks_.empty() ? want : want - have);
    }
}

Store::Chunk* Store::chunk_for(uint32_t need) {
    for (auto& c : chunks_) {
        if (c->used + need <= c->words) {
            return c.get();
        }
    }
    uint32_t have = 0;
    for (const auto& c : chunks_) {
        have += c->words;
    }
    uint32_t words = std::max(chunks_.empty() ? ARENA_WORDS0 : have, (need + 63) / 64 * 64);
    if (have + words > ARENA_MAX_WORDS) {
        words = (ARENA_MAX_WORDS - have) / 64 * 64;
        if (need > words || words == 0) {
            ++refused_full_;
            warn_refused("the store is at its 64 KB per core cap");
            return nullptr;
        }
    }
    return alloc(words);
}

Store::Chunk* Store::alloc(uint32_t words) {
    if (broken_) {
        return nullptr;
    }
    const uint32_t ncores = gx_ * gy_;
    const auto low_before = device_->lowest_occupied_compute_l1_address();
    CoreRangeSet grid(CoreRange(CoreCoord{0, 0}, CoreCoord{gx_ - 1, gy_ - 1}));
    ShardSpecBuffer shard(grid, {1, 1}, ShardOrientation::ROW_MAJOR, {1, 1}, {ncores, 1});
    tt::tt_metal::distributed::DeviceLocalBufferConfig local{
        .page_size = words * 4,
        .buffer_type = BufferType::L1,
        .sharding_args = BufferShardingArgs(shard, TensorMemoryLayout::HEIGHT_SHARDED)};
    tt::tt_metal::distributed::ReplicatedBufferConfig global{.size = uint64_t(ncores) * words * 4};
    std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> buf;
    try {
        buf = tt::tt_metal::distributed::MeshBuffer::create(global, local, device_);
    } catch (const std::exception&) {
        broken_ = true;  // no table store on this device: every kernel keeps per-core args
        return nullptr;
    }
    const uint32_t addr = static_cast<uint32_t>(buf->address());
    // N13: L1 is allocated top-down; a growth chunk made while the caller holds L1 tensors lands below them and would
    // keep that much of every later program's CB region: refuse it (the kernel keeps per-core args). The first chunk
    // is always kept, as _dispatch.ArgArena does: refusing it leaves no store at all and a later one lands no higher
    // (r5: with the Python op's store made first, refusing the first chunk silently left every C++ kernel with per-core
    // args, +3 us of traced device time per BANDS call).
    if (!chunks_.empty() && low_before.has_value() && addr < *low_before) {
        bool mine = false;
        for (const auto& c : chunks_) {
            mine = mine || c->addr == *low_before;
        }
        if (!mine) {
            ++refused_n13_;
            warn_refused("a growth chunk would land below the caller's L1 tensors (N13)");
            return nullptr;  // (buf released here)
        }
    }
    auto c = std::make_unique<Chunk>(
        Chunk{words, 0, addr, std::vector<std::vector<uint32_t>>(nd_, std::vector<uint32_t>(size_t(ncores) * words, 0))});
    buffers_.push_back(buf);
    chunks_.push_back(std::move(c));
    max_bytes_ = std::max(max_bytes_, bytes_per_core());
    return chunks_.back().get();
}

void Store::write(Chunk& c) {
    // USE: a new table means a new program; inside a trace capture tt-metal refuses the write (and the program)
    refuse_in_capture(device_, "argument-table write");
    const auto t0 = std::chrono::steady_clock::now();
    ++writes_;
    struct Timed {
        uint64_t& ns;
        std::chrono::steady_clock::time_point t0;
        ~Timed() {
            ns += uint64_t(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
        }
    } timed{write_ns_, t0};
    std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> buf;
    for (const auto& b : buffers_) {
        if (static_cast<uint32_t>(b->address()) == c.addr) {
            buf = b;
        }
    }
    TT_FATAL(buf, "automatmul: table chunk without a buffer");
    bool same = true;
    for (uint32_t d = 1; d < c.host.size(); ++d) {
        same = same && c.host[d] == c.host[0];
    }
    if (same) {
        tt::tt_metal::distributed::EnqueueWriteMeshBuffer(device_->mesh_command_queue(), buf, c.host[0], true);
        return;
    }
    // per-die tables: each die its own rows (row-major mesh order)
    const auto& shape = device_->shape();
    const uint32_t cols = shape.dims() > 1 ? shape[shape.dims() - 1] : 1;
    for (uint32_t d = 0; d < c.host.size(); ++d) {
        const tt::tt_metal::distributed::MeshCoordinate coord =
            shape.dims() > 1 ? tt::tt_metal::distributed::MeshCoordinate(d / cols, d % cols)
                             : tt::tt_metal::distributed::MeshCoordinate(d);
        tt::tt_metal::distributed::WriteShard(device_->mesh_command_queue(), buf, c.host[d], coord, true);
    }
}

namespace {
// debug hook ARGTAB=alt: every other table placement refused (the kernel keeps per-core args), so tables and per-core
// args mix in one program (test_automatmul_ccl::test_ccl_per_core_args "mixed")
bool refused_alt() {
    static std::atomic<uint64_t> n{0};
    return debug::get("ARGTAB") == std::optional<std::string>("alt") && (++n % 2) == 1;
}
}  // namespace

std::optional<uint32_t> Store::place(const Rows& rows) {
    if (refused_alt()) {
        return std::nullopt;
    }
    std::vector<uint32_t> key;
    for (const auto& [c, r] : rows) {
        key.push_back(c.first);
        key.push_back(c.second);
        key.push_back(r.size());
        key.insert(key.end(), r.begin(), r.end());
    }
    auto it = tables_.find(key);
    if (it != tables_.end()) {
        return it->second;
    }
    uint32_t width = 0;
    for (const auto& [c, r] : rows) {
        width = std::max<uint32_t>(width, r.size());
    }
    width = (width + 3) / 4 * 4;  // 16 B aligned tables
    Chunk* c = chunk_for(width);
    if (c == nullptr) {
        return std::nullopt;
    }
    const uint32_t off = c->used;
    for (auto& h : c->host) {
        for (const auto& [core, r] : rows) {
            const size_t i = size_t(core.second) * gx_ + core.first;
            std::copy(r.begin(), r.end(), h.begin() + i * c->words + off);
        }
    }
    c->used += width;
    write(*c);
    const uint32_t addr = c->addr + 4 * off;
    tables_[key] = addr;
    return addr;
}

std::optional<uint32_t> Store::place_per_die(const std::map<uint32_t, Rows>& per_die) {
    if (refused_alt()) {
        return std::nullopt;
    }
    std::vector<uint32_t> key{0xD1E5D1E5u};  // never a shared table's key (those start with a core's x)
    for (const auto& [d, rows] : per_die) {
        key.push_back(d);
        key.push_back(rows.size());
        for (const auto& [c, r] : rows) {
            key.push_back(c.first);
            key.push_back(c.second);
            key.push_back(r.size());
            key.insert(key.end(), r.begin(), r.end());
        }
    }
    auto it = tables_.find(key);
    if (it != tables_.end()) {
        return it->second;
    }
    uint32_t width = 0;
    for (const auto& [d, rows] : per_die) {
        TT_FATAL(d < nd_, "automatmul: per-die table for die {} of {}", d, nd_);
        for (const auto& [c, r] : rows) {
            width = std::max<uint32_t>(width, r.size());
        }
    }
    width = (width + 3) / 4 * 4;
    Chunk* c = chunk_for(width);
    if (c == nullptr) {
        return std::nullopt;
    }
    ++per_die_tables_;
    const uint32_t off = c->used;
    for (const auto& [d, rows] : per_die) {
        for (const auto& [core, r] : rows) {
            const size_t i = size_t(core.second) * gx_ + core.first;
            std::copy(r.begin(), r.end(), c->host[d].begin() + i * c->words + off);
        }
    }
    c->used += width;
    write(*c);
    const uint32_t addr = c->addr + 4 * off;
    tables_[key] = addr;
    return addr;
}

uint32_t Store::bytes_per_core() const {
    uint32_t b = 0;
    for (const auto& c : chunks_) {
        b += 4 * c->words;
    }
    return b;
}

uint32_t Store::used_bytes_per_core() const {
    uint32_t b = 0;
    for (const auto& c : chunks_) {
        b += 4 * c->used;
    }
    return b;
}

}  // namespace ttnn::experimental::prim::automatmul::argtab
