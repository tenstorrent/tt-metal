// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "noc_run.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <future>
#include <iterator>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <thread>
#include <utility>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>

#include "didt_report.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/kernels/kernel.hpp"
#include "llrt/tt_cluster.hpp"
#include "noc_test_endpoints.hpp"
#include "vf_sweep.hpp"

namespace tt::tt_metal::noc_integrity {
namespace {

using Clock = std::chrono::steady_clock;

// NOC_TEST_WAIT_S as a duration a wait can take (at most 1e9 s)
Clock::duration wait_duration(double seconds) {
    const double s = std::isnan(seconds) ? 1e9 : std::clamp(seconds, 0.0, 1e9);
    return std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(s));
}

// A core's L1 as detail::ReadFromDeviceL1 reads it: an L1 barrier on the chip, then the read
std::vector<uint32_t> read_l1(ChipId chip, const CoreCoord& virtual_core, uint64_t addr, uint32_t bytes) {
    const auto& cluster = MetalContext::instance().get_cluster();
    cluster.l1_barrier(chip);
    return cluster.read_core<uint32_t>(chip, virtual_core, addr, bytes);
}

// The first line of an exception's text
std::string first_line(const std::exception& e) {
    const std::string_view what = e.what();
    return what.empty() ? std::string("exception") : std::string(what.substr(0, what.find_first_of("\r\n")));
}

// A launch's wait that ran out of time
class WaitTimeout : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Thrown in a chip's wait thread once the main thread has given up on its read
struct Abandoned {};

// Held while lines of a chip's failure are logged, so that the lines of chips that fail at once do not interleave
std::mutex report_mutex;

void log_block(const std::vector<std::string>& lines) {
    const std::lock_guard lock(report_mutex);
    for (const std::string& line : lines) {
        log_error(tt::LogTest, "{}", line);
    }
}

// _exit skips the sweep's release, so first name the VF sweep point that wedged and release the forced AICLK and VDD,
// so the chips are left at the firmware's clock and voltage. At most RELEASE_S: a chip that no longer answers must not
// keep the process from exiting.
void release_vf_forces(didt::VfSweep* sweep) {
    if (sweep == nullptr || sweep->released()) {
        return;
    }
    if (const auto point = sweep->current_point()) {
        log_error(
            tt::LogTest,
            "NOC integrity: wedged at VF sweep step {}/{}: AICLK {} MHz, VDD +{} mV",
            sweep->steps_started(),
            sweep->num_steps(),
            point->mhz,
            point->offset_mv);
    }
    auto released = std::make_shared<std::promise<void>>();
    std::future<void> done = released->get_future();
    std::thread([sweep, released] {
        sweep->release();
        released->set_value();
    }).detach();
    if (done.wait_for(std::chrono::seconds(RELEASE_S)) != std::future_status::ready) {
        log_error(
            tt::LogTest, "NOC integrity: releasing the VF sweep's AICLK and VDD did not finish within {} s", RELEASE_S);
    }
}

// Logs that chips are wedged, flushes the logs and exits without closing the mesh: the wedged chips' kernels never
// finish, and closing the mesh would wait for them forever. The lines before name the chips; the didt runner reads them
// as a HANG on them.
[[noreturn]] void exit_wedged(const std::vector<ChipId>& chips, didt::VfSweep* sweep) {
    release_vf_forces(sweep);
    std::vector<std::string> names;
    names.reserve(chips.size());
    for (const ChipId chip : chips) {
        names.push_back(didt::chip_name(chip));
    }
    log_error(
        tt::LogTest,
        "NOC integrity: exiting (rc {}) without closing the mesh: {} {} wedged and closing would wait on {} forever; "
        "reset the boards before the next run",
        EXIT_WEDGED,
        names.empty() ? std::string("an unknown chip") : fmt::format("{}", fmt::join(names, ", ")),
        names.size() > 1 ? "are" : "is",
        names.size() > 1 ? "them" : "it");
    tt::LoggerRegistry::instance().get(tt::LogTest)->flush();
    std::fflush(stdout);
    std::fflush(stderr);
    std::_Exit(EXIT_WEDGED);
}

// A slice the host multicasts (from_host_multicast), in the kernel's six kinds: walking ones and zeroes, checkerboard
// and its inverse, address, PRBS (std::mt19937, seeded per chip, group, pass, NOC and pattern)
std::vector<uint32_t> host_pattern(uint32_t pattern, uint32_t iteration, uint64_t addr, uint32_t words, uint32_t seed) {
    std::vector<uint32_t> v(words);
    std::mt19937 prbs(seed);
    for (uint32_t i = 0; i < words; i++) {
        switch (pattern) {
            case NOC_PATTERN_WALKING_ONES: v[i] = 1u << ((i + iteration) % 32); break;
            case NOC_PATTERN_WALKING_ZEROES: v[i] = ~(1u << ((i + iteration) % 32)); break;
            case NOC_PATTERN_CHECKERBOARD: v[i] = i % 2 == 0 ? 0xAAAAAAAAu : 0x55555555u; break;
            case NOC_PATTERN_CHECKERBOARD_INV: v[i] = i % 2 == 0 ? 0x55555555u : 0xAAAAAAAAu; break;
            case NOC_PATTERN_ADDRESS:
                v[i] = static_cast<uint32_t>(addr / 4 + i + uint64_t{iteration} * 0x01010101u);
                break;
            default: v[i] = static_cast<uint32_t>(prbs()); break;
        }
    }
    return v;
}

bool is_progress_state(uint32_t state) {
    return state == NOC_STATE_RUNNING || state == NOC_STATE_DONE || state == NOC_STATE_ABORTED;
}

}  // namespace

// One chip's wait for a launch, run on its own thread
struct ChipWait {
    ChipWait(ChipId chip, std::vector<std::pair<size_t, uint32_t>> pending) : chip(chip), pending(std::move(pending)) {}

    const ChipId chip;
    const std::vector<std::pair<size_t, uint32_t>> pending;  // (source index, records in the launch)
    std::thread thread;

    std::mutex mutex;
    // Guarded by mutex
    std::optional<size_t> reading;  // the source whose host read is in progress
    Clock::time_point read_start;
    bool abandoned = false;  // the main thread gave up on the read and named the chip
    bool finished = false;
    bool reported = false;  // the chip's "timed out|failed" line is in lines
    size_t num_pending = 0;
    std::optional<size_t> failed_read;  // when reported: the source whose read failed, if one did
    // The chip's failure lines, logged together once complete (log_block), or by the main thread with its own if it
    // gives up on a read first
    std::vector<std::string> lines;

    // The thread's results, read once it has finished
    std::vector<std::pair<PairKey, Record>> latched;
    std::optional<std::string> aborted;  // its first source that stopped on a barrier timeout
    std::optional<std::string> failure;  // why the chip did not finish the launch
};

NocRun::NocRun(std::shared_ptr<distributed::MeshDevice> mesh, Case test_case) :
    mesh_(std::move(mesh)), plan_(make_plan(*mesh_, read_settings(test_case))), report_(plan_) {
    // A launch's worst case: every destination of its largest batch timing out once per pattern pass
    uint32_t largest = 0;
    bool any = false;
    for (const auto& windows : plan_.windows) {
        for (const Window& w : windows) {
            largest = std::max(largest, w.size);
            any = true;
        }
    }
    largest = any ? largest : MAX_DESTS;
    wait_s_ = read_wait_s().value_or(
        static_cast<double>(int64_t{largest} * plan_.p.iterations * plan_.p.timeout_ms) / 1000 + 30);
    const std::vector<uint32_t> pass_nocs = plan_.pass_nocs();
    programs_.resize(plan_.p.rounds.size());
    for (size_t b = 0; b < plan_.p.rounds.size(); b++) {
        for (uint32_t noc = 0; noc < 2; noc++) {
            const bool starts = std::find(pass_nocs.begin(), pass_nocs.end(), noc) != pass_nocs.end();
            programs_[b][noc].resize(plan_.num_waves);
            for (uint32_t wave = 0; wave < plan_.num_waves; wave++) {
                for (uint32_t batch = 0; batch < plan_.windows[noc].size(); batch++) {
                    // The back-to-back round runs the sweeps and fan-outs again, not the hop chains
                    const bool hops = plan_.windows[noc][batch].label.starts_with("hops");
                    const Round& round = plan_.p.rounds[b];
                    programs_[b][noc][wave].push_back(
                        starts && !(round.back_to_back && hops)
                            ? make_workload(plan_.launch_nocs(noc), wave, batch, round)
                            : nullptr);
                }
            }
        }
    }
}

std::vector<uint32_t> NocRun::compile_args(
    const CoreLayout& layout, uint32_t noc, uint32_t batch, ChipId chip, const Round& round) const {
    const Settings& p = plan_.p;
    const bool inject = p.inject_txn != NOC_INJECT_ANY && (p.inject_chip == -1 || p.inject_chip == chip);
    return {
        static_cast<uint32_t>(layout.progress[noc]),
        static_cast<uint32_t>(
            layout.results + (uint64_t{noc} * plan_.max_dests + plan_.windows[noc][batch].offset) * RECORD_BYTES),
        static_cast<uint32_t>(layout.src[noc]),
        static_cast<uint32_t>(layout.readback[noc]),
        static_cast<uint32_t>(p.slice_size),
        static_cast<uint32_t>(p.iterations),
        static_cast<uint32_t>(p.timeout_ms),
        static_cast<uint32_t>(p.packet_size),
        static_cast<uint32_t>(round.burst),
        plan_.txn_mask,
        inject ? static_cast<uint32_t>(p.inject_txn) : uint32_t{NOC_INJECT_ANY},
        static_cast<uint32_t>(p.inject_xy[0]),
        static_cast<uint32_t>(p.inject_xy[1]),
        plan_.mcast ? 1u : 0u,
        plan_.mcast_sync | (round.back_to_back ? uint32_t{NOC_MCAST_SYNC_BACK_TO_BACK} : 0u),
    };
}

std::unique_ptr<distributed::MeshWorkload> NocRun::make_workload(
    const std::vector<uint32_t>& nocs, uint32_t wave, uint32_t batch, const Round& round) const {
    auto workload = std::make_unique<distributed::MeshWorkload>();
    bool empty = true;
    for (const ChipPlan& chip : plan_.chips) {
        // One kernel per NOC (and Ethernet mode, active or idle), in the order the sources show them; both NOCs at
        // once: a kernel per NOC on each core, on that NOC's processor
        struct Group {
            uint32_t noc = 0;
            bool active = false;
            std::vector<size_t> sources;
        };
        std::vector<Group> groups;
        for (const uint32_t noc : nocs) {
            for (const auto& [i, n] : plan_.batch_sources(chip, noc, wave, batch)) {
                const bool active = chip.sources[i].active;
                auto group = std::find_if(
                    groups.begin(), groups.end(), [&](const Group& g) { return g.noc == noc && g.active == active; });
                if (group == groups.end()) {
                    groups.push_back({noc, active, {}});
                    group = std::prev(groups.end());
                }
                group->sources.push_back(i);
            }
        }
        if (groups.empty()) {
            continue;
        }
        empty = false;
        Program program = CreateProgram(*mesh_);
        for (const auto& [noc, active, indices] : groups) {
            const Window& window = plan_.windows[noc][batch];
            std::vector<CoreRange> cores;
            cores.reserve(indices.size());
            for (const size_t i : indices) {
                cores.emplace_back(chip.sources[i].logical, chip.sources[i].logical);
            }
            KernelHandle kernel = 0;
            if (chip.sources[indices.front()].kind == "eth") {
                const auto [processor, kernel_noc] = plan_.eth_risc_noc(active, noc);
                kernel = CreateKernel(
                    program,
                    KERNEL,
                    CoreRangeSet(std::move(cores)),
                    EthernetConfig{
                        .eth_mode = active ? Eth::SENDER : Eth::IDLE,
                        .noc = kernel_noc != 0 ? NOC::NOC_1 : NOC::NOC_0,
                        .processor = processor != 0 ? DataMovementProcessor::RISCV_1 : DataMovementProcessor::RISCV_0,
                        .compile_args = compile_args(plan_.eth_layout, noc, batch, chip.id, round),
                    });
            } else {  // a Tensix core: NOC0's kernel on BRISC, NOC1's on NCRISC
                kernel = CreateKernel(
                    program,
                    KERNEL,
                    CoreRangeSet(std::move(cores)),
                    DataMovementConfig{
                        .processor = noc != 0 ? DataMovementProcessor::RISCV_1 : DataMovementProcessor::RISCV_0,
                        .noc = noc != 0 ? NOC::RISCV_1_default : NOC::RISCV_0_default,
                        .compile_args = compile_args(plan_.tensix_layout, noc, batch, chip.id, round),
                    });
            }
            for (const size_t i : indices) {
                const Source& s = chip.sources[i];
                const size_t end = std::min<size_t>(window.offset + window.size, s.targets[noc].size());
                std::vector<uint32_t> args = {
                    0x9E3779B9u ^ (static_cast<uint32_t>(chip.id) << 24) ^ (s.slot << 8) ^ noc,
                    static_cast<uint32_t>(end - window.offset)};
                for (size_t k = window.offset; k < end; k++) {
                    const std::vector<uint32_t> words = s.targets[noc][k].dest->words(s.targets[noc][k].addr);
                    args.insert(args.end(), words.begin(), words.end());
                }
                args.insert(args.end(), chip.golden.begin(), chip.golden.end());
                SetRuntimeArgs(program, kernel, s.logical, args);
            }
        }
        workload->add_program(distributed::MeshCoordinateRange(chip.coord), std::move(program));
    }
    if (empty) {
        return nullptr;
    }
    return workload;
}

void NocRun::clear_results() {
    distributed::Finish(mesh_->mesh_command_queue(0));
    // Only the records each source uses, per NOC: a source that writes only to the Ethernet cores and the next core in
    // its row has a few of them. The host keeps its own records.
    const auto& cluster = MetalContext::instance().get_cluster();
    for (const ChipPlan& chip : plan_.chips) {
        for (const Source& s : chip.sources) {
            if (s.kind == "pcie") {
                continue;
            }
            for (uint32_t noc = 0; noc < 2; noc++) {
                const std::vector<uint32_t> stale(s.targets[noc].size() * RECORD_WORDS, STATUS_STALE);
                if (!stale.empty()) {
                    cluster.write_core(
                        chip.id,
                        s.virtual_core,
                        stale,
                        plan_.layout(s).results + uint64_t{noc} * plan_.max_dests * RECORD_BYTES);
                }
            }
        }
    }
}

void NocRun::run_pass() {
    clear_results();
    if (plan_.p.dry_run) {  // self-check: launch nothing, every pair must fail
        return;
    }
    passes_++;
    if (plan_.host_mcast) {
        run_host_pass();
        return;
    }
    for (size_t b = 0; b < programs_.size(); b++) {
        round_ = b;
        if (b > 0) {
            clear_results();  // this round's launches reuse the records: a kernel that never starts cannot pass
        }
        run_launches();
    }
}

void NocRun::run_host_pass() {
    const Settings& p = plan_.p;
    const auto slice = static_cast<uint32_t>(p.slice_size);
    const uint32_t words = slice / 4;
    const std::vector<uint32_t> poison(words + 4, NOC_MCAST_POISON);
    const auto& cluster = MetalContext::instance().get_cluster();
    for (const uint32_t noc : p.pcie_nocs) {
        for (const ChipPlan& chip : plan_.chips) {
            const std::vector<Target>& dests = chip.sources.front().targets[noc];
            std::vector<Record> records(dests.size(), Record{NOC_STATUS_DONE});
            const bool inject = p.inject_txn == PCIE_TXN && (p.inject_chip == -1 || p.inject_chip == chip.id);
            for (size_t g = 0; g < dests.size();) {
                size_t end = g + 1;
                while (end < dests.size() && (dests[end].dest->flags & NOC_MCAST_FIRST) == 0) {
                    end++;
                }
                const Target& first = dests[g];
                const auto& r = first.dest->lrect;
                const CoreCoord start(r[0], r[1]);
                const CoreCoord stop(r[2], r[3]);
                for (uint32_t it = 0; it < p.iterations; it++) {
                    for (uint32_t pattern = 0; pattern < NOC_PATTERN_COUNT; pattern++) {
                        const uint32_t seed = 0x9E3779B9u ^ (static_cast<uint32_t>(chip.id) << 24) ^
                                              (static_cast<uint32_t>(g) << 12) ^ (it << 8) ^ (noc << 4) ^ pattern;
                        const std::vector<uint32_t> data = host_pattern(pattern, it, first.addr, words, seed);
                        flag_seq_++;
                        for (size_t k = g; k < end; k++) {
                            const Dest& d = *dests[k].dest;
                            if ((d.flags & NOC_MCAST_LEAK) != 0) {
                                cluster.write_core(chip.id, CoreCoord(d.x, d.y), poison, dests[k].addr);
                            }
                        }
                        noc_test::host_multicast_write(
                            *mesh_, chip.coord, start, stop, first.addr, data, static_cast<uint8_t>(noc));
                        noc_test::host_multicast_write(
                            *mesh_,
                            chip.coord,
                            start,
                            stop,
                            first.addr + slice,
                            {flag_seq_},
                            static_cast<uint8_t>(noc));
                        for (size_t k = g; k < end; k++) {
                            const Dest& d = *dests[k].dest;
                            std::vector<uint32_t> got =
                                cluster.read_core<uint32_t>(chip.id, CoreCoord(d.x, d.y), dests[k].addr, slice + 16);
                            if (inject && (p.inject_xy[0] == NOC_INJECT_ANY || p.inject_xy[0] == d.x) &&
                                (p.inject_xy[1] == NOC_INJECT_ANY || p.inject_xy[1] == d.y)) {
                                got.at(0) ^= 1;  // test-only fault, in the data and in the flag
                                got.at(words) ^= 1;
                            }
                            const bool leak = (d.flags & NOC_MCAST_LEAK) != 0;
                            Record& rec = records[k];
                            uint32_t bad = 0;
                            for (uint32_t j = 0; j <= words; j++) {
                                const uint32_t sent = j < words ? data[j] : flag_seq_;
                                const uint32_t want = leak ? NOC_MCAST_POISON : sent;
                                if (got.at(j) == want) {
                                    continue;
                                }
                                if (bad == 0 && rec[NOC_RESULT_MISMATCHES] == 0) {
                                    rec[NOC_RESULT_FIRST_OFFSET] = j * 4;
                                    rec[NOC_RESULT_EXPECTED] = want;
                                    rec[NOC_RESULT_ACTUAL] = got[j];
                                    rec[NOC_RESULT_PATTERN] = pattern;
                                    rec[NOC_RESULT_ITERATION] = it;
                                    rec[NOC_RESULT_TXN] = PCIE_TXN;
                                }
                                bad++;
                            }
                            if (bad > 0) {
                                rec[NOC_RESULT_MISMATCHES] += bad;
                                rec[NOC_RESULT_TXN_MASK] |= 1u << PCIE_TXN;
                            }
                            rec[NOC_RESULT_TRANSFERS]++;
                        }
                    }
                }
                g = end;
            }
            for (size_t k = 0; k < records.size(); k++) {
                const PairKey key{chip.id, 0, noc, k};
                const auto kept = latched_.find(key);
                if (kept == latched_.end() || is_clean(kept->second)) {
                    latched_[key] = records[k];
                }
            }
        }
    }
}

template <typename Read>
std::map<size_t, std::string> NocRun::l1_ecc_halts(
    const ChipPlan& chip, const std::vector<size_t>& sources, Read read) const {
    std::vector<size_t> tensix;
    for (const size_t i : sources) {
        if (chip.sources[i].kind == "tensix") {
            tensix.push_back(i);
        }
    }
    std::map<size_t, std::string> halts;
    if (tensix.empty()) {
        return halts;
    }
    std::optional<uint64_t> addr;
    {
        const std::lock_guard lock(halt_addr_mutex_);
        addr = l1_ecc_halt_addr_;
    }
    if (!addr) {
        // The progress word the kernel writes it to, read from a Tensix source of this chip that has run: those not
        // among these first (they finished this launch), at most 4, stopping at the first read that fails
        std::vector<size_t> candidates;
        for (const bool among : {false, true}) {
            for (size_t i = 0; i < chip.sources.size() && candidates.size() < 4; i++) {
                const bool listed = std::find(tensix.begin(), tensix.end(), i) != tensix.end();
                if (chip.sources[i].kind == "tensix" && listed == among) {
                    candidates.push_back(i);
                }
            }
        }
        for (const size_t i : candidates) {
            std::vector<uint32_t> progress;
            try {
                progress = read(i, plan_.layout(chip.sources[i]).progress[0], NOC_PROGRESS_WORDS * sizeof(uint32_t));
            } catch (const std::exception&) {
                break;
            }
            const uint32_t at = progress.at(NOC_PROGRESS_L1_ECC_HALT);
            if (is_progress_state(progress.at(NOC_PROGRESS_STATE)) && 0 < at && at < plan_.tensix_layout.progress[0] &&
                at % 4 == 0) {
                addr = at;
                const std::lock_guard lock(halt_addr_mutex_);
                l1_ecc_halt_addr_ = at;
                break;
            }
        }
    }
    for (const size_t i : addr ? tensix : std::vector<size_t>{}) {
        std::vector<uint32_t> record;
        try {
            record = read(i, *addr, L1_ECC_HALT_WORDS * sizeof(uint32_t));
        } catch (const std::exception&) {
            break;
        }
        if (auto text = l1_ecc_halt_str(record)) {
            halts.emplace(i, std::move(*text));
        }
    }
    return halts;
}

std::string NocRun::where(const std::vector<uint32_t>& nocs, uint32_t wave, uint32_t batch) const {
    const std::string w = plan_.where(passes_, nocs, wave, batch);
    return plan_.p.rounds.size() > 1 ? fmt::format("{} {}", w, round_name(plan_.p, round_)) : w;
}

void NocRun::run_launches() {
    for (const uint32_t noc : plan_.pass_nocs()) {
        const std::vector<uint32_t> nocs = plan_.launch_nocs(noc);
        for (uint32_t wave = 0; wave < plan_.num_waves; wave++) {
            for (uint32_t batch = 0; batch < plan_.windows[noc].size(); batch++) {
                distributed::MeshWorkload* workload = programs_[round_][noc][wave][batch].get();
                if (workload == nullptr) {
                    continue;
                }
                log_debug(
                    tt::LogTest,
                    "NOC integrity: launch pass {} noc {} wave {} batch {}{}",
                    passes_,
                    fmt::join(nocs, "+"),
                    wave,
                    batch,
                    round_label().empty() ? std::string() : " " + round_label());
                launch(*workload, nocs, wave, batch);
                for (const uint32_t n : nocs) {
                    wait_launch(n, wave, batch);
                }
                if (wedged_.empty()) {
                    continue;
                }
                // Every chip that did not finish the launch is named: end now, as a wedged chip never finishes
                std::vector<ChipId> chips;
                for (const ChipId d : plan_.device_ids) {
                    if (wedged_.contains(d)) {
                        chips.push_back(d);
                    }
                }
                if (plan_.p.exit_on_hang) {
                    exit_wedged(chips, vf_sweep_);
                }
                throw std::runtime_error(wedged_.at(chips.front()));  // the wait's error
            }
        }
    }
}

void NocRun::synchronize() { distributed::Finish(mesh_->mesh_command_queue(0)); }

void NocRun::launch(
    distributed::MeshWorkload& workload, const std::vector<uint32_t>& nocs, uint32_t wave, uint32_t batch) {
    // In slow dispatch the enqueue waits for every chip to take the launch, so a chip whose earlier kernels never
    // finished blocks it forever, before any wait of ours runs: past the wait limit the watchdog names that chip
    std::mutex mutex;
    std::condition_variable returned;
    bool done = false;
    std::thread watchdog([&] {
        std::unique_lock lock(mutex);
        if (!returned.wait_for(lock, wait_duration(wait_s_), [&] { return done; })) {
            lock.unlock();
            launch_blocked(nocs, wave, batch);
        }
    });
    const auto stop_watchdog = [&] {
        {
            const std::lock_guard lock(mutex);
            done = true;
        }
        returned.notify_all();
        watchdog.join();
    };
    try {
        distributed::EnqueueMeshWorkload(mesh_->mesh_command_queue(0), workload, false);
    } catch (...) {
        stop_watchdog();
        throw;
    }
    stop_watchdog();
}

void NocRun::launch_blocked(const std::vector<uint32_t>& nocs, uint32_t wave, uint32_t batch) const {
    const std::string where = this->where(nocs, wave, batch);
    // A chip with a source that aborted on a timeout earlier is what blocks the launch: name it first
    std::optional<ChipId> stuck;
    for (const ChipId d : plan_.device_ids) {
        if (aborted_.contains(d)) {
            stuck = d;
            break;
        }
    }
    // Else the first chip whose sources never started the launch
    bool unreadable = false;
    for (size_t k = 0; !stuck && k < plan_.device_ids.size(); k++) {
        const ChipId d = plan_.device_ids[k];
        const ChipPlan& chip = plan_.chip(d);
        try {
            for (const uint32_t noc : nocs) {
                const auto sources = plan_.batch_sources(chip, noc, wave, batch);
                if (sources.empty()) {
                    continue;
                }
                const Source& s = chip.sources[sources.front().first];
                if (read_l1(d, s.virtual_core, plan_.results_addr(s, noc, batch), 4).at(0) == STATUS_STALE) {
                    stuck = d;
                }
            }
        } catch (const std::exception&) {
            stuck = d;  // a read that fails names the chip as well
            unreadable = true;
        }
    }
    if (!stuck) {
        // Which chip blocks is not known: name the last one
        log_error(
            tt::LogTest, "NOC integrity: launch {} did not return after {:g} s; every chip started it", where, wait_s_);
        stuck = plan_.device_ids.back();
    }
    const auto aborted = aborted_.find(*stuck);
    log_error(
        tt::LogTest,
        "NOC integrity: {} timed out {}: the launch did not return after {:g} s, {}",
        didt::chip_name(*stuck),
        where,
        wait_s_,
        aborted != aborted_.end()
            ? fmt::format("after src {} on this chip stopped on a barrier timeout", aborted->second)
            : std::string("and this chip's sources never started it"));
    // A Tensix core halted on an L1 ECC error never finishes its kernel, and then blocks the next launch
    const ChipPlan& chip = plan_.chip(*stuck);
    std::map<size_t, std::string> halts;
    if (!unreadable) {
        std::vector<size_t> all(chip.sources.size());
        std::iota(all.begin(), all.end(), size_t{0});
        halts = l1_ecc_halts(chip, all, [&](size_t i, uint64_t addr, uint32_t bytes) {
            return read_l1(*stuck, chip.sources[i].virtual_core, addr, bytes);
        });
    }
    std::vector<std::string> halted;
    for (const auto& [i, text] : halts) {
        log_error(
            tt::LogTest, "NOC hang: {} src {}: its BRISC is {}", didt::chip_name(*stuck), chip.sources[i].name, text);
        halted.push_back(chip.sources[i].name);
    }
    log_error(
        tt::LogTest,
        "{}",
        wedged_line(
            plan_,
            *stuck,
            nocs,
            wave,
            batch,
            passes_,
            round_label(),
            "the launch never reached it" + l1_ecc_halt_note(halted)));
    exit_wedged({*stuck}, vf_sweep_);
}

void NocRun::wait_launch(uint32_t noc, uint32_t wave, uint32_t batch) {
    const std::string where = this->where({noc}, wave, batch);
    std::vector<std::shared_ptr<ChipWait>> waits;
    for (const ChipId d : plan_.device_ids) {
        if (wedged_.contains(d)) {
            continue;  // named by the launch's wait on the other NOC
        }
        log_debug(tt::LogTest, "NOC integrity: waiting on {} {}", didt::chip_name(d), where);
        auto pending = plan_.batch_sources(plan_.chip(d), noc, wave, batch);
        if (!pending.empty()) {
            waits.push_back(std::make_shared<ChipWait>(d, std::move(pending)));
        }
    }
    // A thread per chip: every chip that hangs in the launch is named, its lines together, and a host read that never
    // returns blocks only its own chip
    for (const auto& w : waits) {
        w->thread = std::thread([this, w, noc, wave, batch] { wait_chip(*w, noc, wave, batch); });
    }
    const Clock::duration limit = wait_duration(wait_s_);
    for (bool waiting = true; waiting;) {
        waiting = false;
        for (const auto& w : waits) {
            std::optional<size_t> stuck;
            bool reported = false;
            size_t num_pending = 0;
            std::optional<size_t> failed_read;
            std::vector<std::string> lines;  // what the chip's thread has of its failure lines
            {
                const std::lock_guard lock(w->mutex);
                if (w->finished || w->abandoned) {
                    continue;
                }
                if (!w->reading || Clock::now() - w->read_start <= limit) {
                    waiting = true;
                    continue;
                }
                w->abandoned = true;
                stuck = w->reading;
                reported = w->reported;
                num_pending = w->num_pending;
                failed_read = reported ? w->failed_read : w->reading;
                lines.swap(w->lines);
            }
            // A host read that has not returned after the wait limit
            const ChipPlan& chip = plan_.chip(w->chip);
            const Source& s = chip.sources[*stuck];
            const std::string head = hang_head(plan_, w->chip, s, noc, batch);
            const std::string what = fmt::format("host read did not return after {:g} s", wait_s_);
            if (!reported) {
                lines.push_back(fmt::format(
                    "NOC integrity: {} timed out {}: {} (reading src {})",
                    didt::chip_name(w->chip),
                    where,
                    what,
                    s.name));
                lines.push_back(fmt::format("{}: its host read failed, progress unknown", head));
            } else {
                lines.push_back(fmt::format("{}: progress unreadable: {}", head, what));
            }
            lines.push_back(wedged_line(
                plan_,
                w->chip,
                {noc},
                wave,
                batch,
                passes_,
                round_label(),
                fmt::format(
                    "{} source(s) did not finish{}",
                    num_pending,
                    failed_read ? fmt::format("; host read of src {} failed", chip.sources[*failed_read].name)
                                : std::string())));
            log_block(lines);
            wedged_.try_emplace(w->chip, what);
        }
        if (waiting) {
            // Every launch waits at least this long: 1 ms, as each chip's own poll, not 10 (from_tensix_multicast runs
            // 37 launches a pass; at 10 ms its 20 passes took 7.5 s longer than in Python)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    for (const auto& w : waits) {
        if (w->abandoned) {
            w->thread.detach();
            continue;
        }
        w->thread.join();
        // A failing record is kept over later clean ones, so a pass that is not a check cannot hide a failure
        for (const auto& [key, record] : w->latched) {
            const auto kept = latched_.find(key);
            if (kept == latched_.end() || is_clean(kept->second)) {
                latched_[key] = record;
            }
            if (!is_clean(record)) {
                latched_rounds_[key].insert(static_cast<int64_t>(round_));
            }
        }
        if (w->aborted) {
            aborted_.try_emplace(w->chip, *w->aborted);
        }
        if (w->failure) {
            wedged_.try_emplace(w->chip, *w->failure);
        }
    }
}

void NocRun::wait_chip(ChipWait& w, uint32_t noc, uint32_t wave, uint32_t batch) const {
    const ChipPlan& chip = plan_.chip(w.chip);
    const uint32_t first = plan_.windows[noc][batch].offset;
    // A host read the main thread can give up on: past the wait limit it names this chip, and the thread then ends
    // without a word
    const auto read = [&](size_t i, uint64_t addr, uint32_t bytes) {
        {
            const std::lock_guard lock(w.mutex);
            w.reading = i;
            w.read_start = Clock::now();
        }
        std::vector<uint32_t> words;
        try {
            words = read_l1(w.chip, chip.sources[i].virtual_core, addr, bytes);
        } catch (...) {
            const std::lock_guard lock(w.mutex);
            w.reading.reset();
            if (w.abandoned) {
                throw Abandoned{};
            }
            throw;
        }
        const std::lock_guard lock(w.mutex);
        w.reading.reset();
        if (w.abandoned) {
            throw Abandoned{};
        }
        return words;
    };

    // Each source's records of the launch are polled until it has finished: none still STATUS_STALE (not started) and
    // none not run (the kernel marks each record not run first, then done or timed out), or a barrier timeout (the
    // kernel then aborts, leaving its later records not run)
    std::vector<std::pair<size_t, uint32_t>> pending = w.pending;
    std::map<size_t, bool> started;  // source -> whether it has started the launch, from its last read
    std::optional<size_t> reading;
    const Clock::time_point deadline = Clock::now() + wait_duration(wait_s_);
    try {
        try {
            while (!pending.empty()) {
                {
                    const std::lock_guard lock(w.mutex);
                    w.num_pending = pending.size();
                }
                std::vector<std::pair<size_t, uint32_t>> still;
                for (const auto& [i, n] : pending) {
                    reading = i;
                    const std::vector<uint32_t> words =
                        read(i, plan_.results_addr(chip.sources[i], noc, batch), n * RECORD_BYTES);
                    reading.reset();
                    bool stale = false;
                    bool unfinished = false;
                    bool aborted = false;
                    for (uint32_t k = 0; k < n; k++) {
                        const uint32_t status = words.at(k * RECORD_WORDS);
                        stale = stale || status == STATUS_STALE;
                        unfinished = unfinished || status == STATUS_STALE || status == NOC_STATUS_NOT_RUN;
                        aborted = aborted || status == NOC_STATUS_WRITE_TIMEOUT || status == NOC_STATUS_READ_TIMEOUT;
                    }
                    started[i] = !stale;
                    if (!aborted && unfinished) {
                        still.emplace_back(i, n);
                        continue;
                    }
                    const Source& s = chip.sources[i];
                    bool logged = false;
                    for (uint32_t k = 0; k < n; k++) {
                        Record record;
                        std::copy_n(words.begin() + k * RECORD_WORDS, RECORD_WORDS, record.begin());
                        w.latched.emplace_back(PairKey{w.chip, i, noc, size_t{first} + k}, record);
                        // A source that stopped on a barrier timeout is logged now: a NOC transfer it left outstanding
                        // can keep its core from finishing, and then the next launch never returns
                        const uint32_t status = record[NOC_RESULT_STATUS];
                        if (!logged && (status == NOC_STATUS_WRITE_TIMEOUT || status == NOC_STATUS_READ_TIMEOUT)) {
                            log_block({pair_line(plan_, w.chip, s, s.targets[noc][first + k], noc, record)});
                            if (!w.aborted) {
                                w.aborted = s.name;
                            }
                            logged = true;
                        }
                    }
                }
                pending = std::move(still);
                if (!pending.empty() && Clock::now() > deadline) {
                    throw WaitTimeout(fmt::format(
                        "{} source(s) not finished after {:g} s, first {}",
                        pending.size(),
                        wait_s_,
                        chip.sources[pending.front().first].name));
                }
                if (!pending.empty()) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            }
        } catch (const std::exception& e) {
            std::string what = e.what();
            std::string lower = what;
            std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            const bool timed_out =
                dynamic_cast<const WaitTimeout*>(&e) != nullptr || lower.find("timeout") != std::string::npos;
            std::string text = first_line(e);
            if (reading) {
                text += fmt::format(" (reading src {})", chip.sources[*reading].name);
            }
            const auto add = [&](std::string line) {
                const std::lock_guard lock(w.mutex);
                w.lines.push_back(std::move(line));
            };
            {
                const std::lock_guard lock(w.mutex);
                w.lines.push_back(fmt::format(
                    "NOC integrity: {} {} {}: {}",
                    didt::chip_name(w.chip),
                    timed_out ? "timed out" : "failed",
                    where({noc}, wave, batch),
                    text));
                w.reported = true;
                w.num_pending = pending.size();
                w.failed_read = reading;
            }
            // One "NOC hang" line per source that did not finish: where it stopped, from its progress words, or that it
            // never started, and for a Tensix source whose BRISC tt-metal's L1 ECC handler halted, what its halt record
            // says. Stops at the first read that fails: a wedged NOC fails every read of the chip.
            std::map<size_t, std::string> halts;
            if (!reading) {
                std::vector<size_t> stuck;
                stuck.reserve(pending.size());
                for (const auto& [i, n] : pending) {
                    stuck.push_back(i);
                }
                halts = l1_ecc_halts(chip, stuck, read);
            }
            std::vector<std::string> halted;
            halted.reserve(halts.size());
            for (const auto& [i, text] : halts) {
                halted.push_back(chip.sources[i].name);
            }
            for (const auto& [i, n] : pending) {
                const Source& s = chip.sources[i];
                const std::string head = hang_head(plan_, w.chip, s, noc, batch);
                const auto halt = halts.find(i);
                const std::string note = halt == halts.end() ? "" : fmt::format("; its BRISC is {}", halt->second);
                if (reading == i) {
                    add(fmt::format("{}: its host read failed, progress unknown", head));
                    break;
                }
                if (const auto it = started.find(i); it == started.end() || !it->second) {
                    add(fmt::format("{}: never started (its results of this launch were never written){}", head, note));
                    continue;
                }
                std::vector<uint32_t> progress;
                try {
                    progress = read(
                        i, plan_.layout(s).progress[noc], static_cast<uint32_t>(NOC_PROGRESS_WORDS * sizeof(uint32_t)));
                } catch (const std::exception& unreadable) {
                    add(fmt::format("{}: progress unreadable: {}", head, first_line(unreadable)));
                    break;
                }
                add(fmt::format("{}: {}{}", head, stuck_text(plan_, s, noc, batch, progress), note));
            }
            add(wedged_line(
                plan_,
                w.chip,
                {noc},
                wave,
                batch,
                passes_,
                round_label(),
                fmt::format(
                    "{} source(s) did not finish{}{}",
                    pending.size(),
                    reading ? fmt::format("; host read of src {} failed", chip.sources[*reading].name) : std::string(),
                    l1_ecc_halt_note(halted))));
            std::vector<std::string> lines;
            {
                const std::lock_guard lock(w.mutex);
                lines.swap(w.lines);
            }
            log_block(lines);
            w.failure = std::move(what);
        }
    } catch (const Abandoned&) {
        return;  // the main thread named the chip
    }
    const std::lock_guard lock(w.mutex);
    w.finished = true;
}

std::vector<std::vector<uint32_t>> NocRun::read_outputs() {
    static const Record clean = {NOC_STATUS_DONE};  // what an ignored (unused-channel) pair is compared as
    std::vector<std::vector<uint32_t>> outputs;
    for (const ChipId d : plan_.device_ids) {
        const ChipPlan& chip = plan_.chip(d);
        std::vector<uint32_t> words;
        for (size_t i = 0; i < chip.sources.size(); i++) {
            const Source& s = chip.sources[i];
            std::optional<std::vector<uint32_t>> fresh;  // a record no launch left (a dry run) is read from L1
            for (uint32_t noc = 0; noc < 2; noc++) {
                for (size_t k = 0; k < s.targets[noc].size(); k++) {
                    Record record;
                    if (const auto kept = latched_.find({d, i, noc, k}); kept != latched_.end()) {
                        record = kept->second;
                    } else {
                        if (!fresh) {
                            fresh =
                                read_l1(d, s.virtual_core, plan_.layout(s).results, 2 * plan_.max_dests * RECORD_BYTES);
                        }
                        std::copy_n(
                            fresh->begin() + (uint64_t{noc} * plan_.max_dests + k) * RECORD_WORDS,
                            RECORD_WORDS,
                            record.begin());
                    }
                    const Target& t = s.targets[noc][k];
                    if (plan_.unused(s, *t.dest)) {
                        if (!is_clean(record)) {
                            log_warning(
                                tt::LogTest, "{} [unused channel]", pair_line(plan_, d, s, t, noc, record, false));
                        }
                        record = clean;
                    }
                    words.insert(words.end(), record.begin(), record.end());
                }
            }
        }
        outputs.push_back(std::move(words));
    }
    latched_.clear();
    check_rounds_ = std::exchange(latched_rounds_, {});
    return outputs;
}

}  // namespace tt::tt_metal::noc_integrity
