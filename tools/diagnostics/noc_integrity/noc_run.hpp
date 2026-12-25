// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>

#include "noc_plan.hpp"
#include "noc_report.hpp"

namespace tt::tt_metal::didt {
class VfSweep;
}  // namespace tt::tt_metal::didt

// One run of a case on the mesh, in OpTestBase's terms (run_device_operation, read_outputs, output_failures): its
// kernels, launches, per-chip waits, launch watchdog and wedge exit; or, from_host_multicast, the host's multicasts.
namespace tt::tt_metal::noc_integrity {

struct ChipWait;

class NocRun {
public:
    // Reads the settings, plans the case and creates its kernels
    NocRun(std::shared_ptr<distributed::MeshDevice> mesh, Case test_case);
    NocRun(const NocRun&) = delete;
    NocRun& operator=(const NocRun&) = delete;

    const std::vector<ChipId>& device_ids() const { return plan_.device_ids; }

    // One pass (run_device_operation): every source's records reset to STATUS_STALE, then each launch, NOC0 then NOC1
    // (both at once where the plan runs them together), waited for chip by chip. Every chip that does not finish a
    // launch is named, then the process exits with EXIT_WEDGED (NOC_TEST_EXIT_ON_HANG=0: throws instead).
    // from_host_multicast: the host's multicasts and read-backs instead (run_host_pass).
    void run_pass();
    // OpTestBase synchronizes every device after a pass
    void synchronize();
    // Each device's records of both NOCs since the last check, in device_ids() order; pairs on unused channels are
    // logged as warnings and returned clean
    std::vector<std::vector<uint32_t>> read_outputs();
    std::vector<bool> output_failures(const std::vector<std::vector<uint32_t>>& outputs) {
        return report_.output_failures(outputs, passes_, plan_.p.rounds.size() > 1 ? &check_rounds_ : nullptr);
    }
    void log_link_report() const { report_.log_link_report(); }
    // The VF sweep a wedge exit names its point of and releases first (none: no sweep)
    void set_vf_sweep(didt::VfSweep* sweep) { vf_sweep_ = sweep; }

private:
    // The kernels of one launch on nocs, a program per chip with work in it (none: no chip has any)
    std::unique_ptr<distributed::MeshWorkload> make_workload(
        const std::vector<uint32_t>& nocs, uint32_t wave, uint32_t batch, const Round& round) const;
    std::vector<uint32_t> compile_args(
        const CoreLayout& layout, uint32_t noc, uint32_t batch, ChipId chip, const Round& round) const;
    // Every launch of the pass in the current round, NOC0 then NOC1
    void run_launches();
    // plan_.where, then the round of the launches running now when the case runs more than one
    std::string where(const std::vector<uint32_t>& nocs, uint32_t wave, uint32_t batch) const;
    // The round of the launches running now when the case runs more than one, else "" (wedged_line leaves it out)
    std::string round_label() const { return plan_.p.rounds.size() > 1 ? round_name(plan_.p, round_) : std::string(); }
    void clear_results();
    // from_host_multicast's pass: per NOC, chip and group, the leak cores poisoned, each pattern multicast from the
    // host through the PCIe tile as a slice and a 4-byte flag, every core read back over the host's unicast path and
    // compared, one record per core, latched as a kernel's would be
    void run_host_pass();
    // {source index: what its L1 ECC halt record says} for the Tensix sources among these whose BRISC tt-metal's L1
    // ECC handler halted: an L1 defect, where the core then never finishes a launch. Empty off Blackhole and before
    // any Tensix source of the chip has run. read(source index, address, bytes) may throw: the first read that fails
    // ends the search.
    template <typename Read>
    std::map<size_t, std::string> l1_ecc_halts(
        const ChipPlan& chip, const std::vector<size_t>& sources, Read read) const;
    // Enqueues the launch under a watchdog: past wait_s_ it names the chip the launch never reached and exits
    void launch(distributed::MeshWorkload& workload, const std::vector<uint32_t>& nocs, uint32_t wave, uint32_t batch);
    [[noreturn]] void launch_blocked(const std::vector<uint32_t>& nocs, uint32_t wave, uint32_t batch) const;
    // Waits for every chip's sources of the launch, a thread per chip, and latches their records
    void wait_launch(uint32_t noc, uint32_t wave, uint32_t batch);
    void wait_chip(ChipWait& w, uint32_t noc, uint32_t wave, uint32_t batch) const;

    std::shared_ptr<distributed::MeshDevice> mesh_;
    Plan plan_;
    Report report_;
    double wait_s_ = 0;  // NOC_TEST_WAIT_S: how long a launch, and a chip's wait for it, may take
    // [round][noc][wave][batch]: each launch's kernels, built once per round and enqueued every pass (none: no work in
    // that batch, or NOC1 when both NOCs run together, whose kernels are in the NOC0 launch)
    std::vector<std::array<std::vector<std::vector<std::unique_ptr<distributed::MeshWorkload>>>, 2>> programs_;
    size_t round_ = 0;  // index in plan_.p.rounds of the launches running now
    int64_t passes_ = 0;
    std::map<PairKey, Record> latched_;  // records since the last check; a failing one is kept over later clean ones
    std::map<PairKey, std::set<int64_t>> latched_rounds_;  // since the last check: the rounds each pair failed in
    std::map<PairKey, std::set<int64_t>> check_rounds_;    // latched_rounds_ as the last read_outputs left them
    std::map<ChipId, std::string> aborted_;  // device -> its first source that stopped on a barrier timeout
    std::map<ChipId, std::string> wedged_;   // device -> why it did not finish the launch
    didt::VfSweep* vf_sweep_ = nullptr;
    uint32_t flag_seq_ = 0;  // from_host_multicast: the last 4-byte flag value the host multicast
    // Where tt-metal's L1 ECC halt record is on a Tensix core, once a Tensix source has reported it in its progress
    // block (the chip threads of a wait share it)
    mutable std::mutex halt_addr_mutex_;
    mutable std::optional<uint64_t> l1_ecc_halt_addr_;
};

}  // namespace tt::tt_metal::noc_integrity
