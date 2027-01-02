// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#include "harness/bringup_env.hpp"

#include <gtest/gtest.h>

#include <cstdlib>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <string_view>
#include <system_error>

#include <tt-umd/simulation/simulator_paths.hpp>
#include <tt-umd/soc_arch_descriptor.hpp>
#include <tt-umd/types/arch.hpp>

#include "bringup_layout.h"
#include "harness/bringup_io.hpp"
#include "harness/bringup_reset.hpp"
#include "llrt/hal/tt-2xx/quasar/qa_emulator_models.hpp"

namespace quasar_bringup {

namespace {

std::string getenv_str(const char* name) {
    const char* value = std::getenv(name);
    return value == nullptr ? std::string{} : std::string{value};
}

bool path_exists(const std::filesystem::path& path) {
    std::error_code error;
    return std::filesystem::exists(path, error);
}

SimTarget decide_target() {
    SimTarget target;
    std::string path = getenv_str("TT_METAL_SIMULATOR");
    if (path.empty()) {
        target.skip = "TT_METAL_SIMULATOR is not set: the Quasar bring-up harness runs only on a Quasar simulator";
        return target;
    }
    while (path.size() > 1 && path.back() == '/') {
        path.pop_back();
    }
    target.path = path;
    target.name = std::filesystem::path(path).filename().string();

    if (!path_exists(path)) {
        target.skip = fmt::format("TT_METAL_SIMULATOR={} does not exist", path);
        return target;
    }
    const std::string sdesc = tt::umd::get_simulator_soc_descriptor_path(path);
    if (!path_exists(sdesc)) {
        target.skip = fmt::format("no SoC descriptor at {}", sdesc);
        return target;
    }
    try {
        const tt::umd::SocArchDescriptor desc(sdesc);
        if (desc.get_arch() != tt::ARCH::QUASAR) {
            target.skip = fmt::format("the simulator is not Quasar ({})", sdesc);
            return target;
        }
        const auto variant = desc.get_ip_variant();
        if (variant.has_value() && *variant != tt::IpVariant::GRENDEL) {
            target.skip = fmt::format("the descriptor names a non-Grendel IP variant ({})", sdesc);
            return target;
        }
    } catch (const std::exception& e) {
        target.skip = fmt::format("cannot read the SoC descriptor {}: {}", sdesc, e.what());
        return target;
    }
    if (path_exists(tt::umd::get_simulator_artifacts_dir(path) / "ip_layout.yaml")) {
        target.skip = "the simulator is a multi-device layout (ip_layout.yaml)";
        return target;
    }

    // Allowlist: ttsim, the aether Quasar images, qsr.s1.
    if (std::filesystem::path(path).extension() == ".so") {
        target.backend = Backend::TTSIM;
    } else if (tt::tt_metal::quasar_emu::find_model(target.name) != nullptr) {
        target.backend = Backend::AETHER;
    } else if (target.name.starts_with("emu-qsr-s1")) {
        target.backend = Backend::QSR_S1;
    } else {
        target.skip = fmt::format("simulator {} is not on the bring-up allowlist", target.name);
        return target;
    }

    const std::string att = getenv_str("TT_UMD_NOC_ATT");
    if (target.backend == Backend::AETHER && std::getenv("TT_UMD_NOC_ATT") != nullptr) {
        target.skip = "TT_UMD_NOC_ATT must be unset on the aether images";
    } else if (target.backend == Backend::QSR_S1 && att != "grendel_qsr1") {
        target.skip = "TT_UMD_NOC_ATT must be grendel_qsr1 on qsr.s1";
    }
    if (!target.skip.empty()) {
        target.backend = Backend::NONE;
    }
    return target;
}

struct ScopeRule {
    std::string_view test;  // a trailing '*' matches any rest of the name
    Backend backend;        // Backend::NONE matches every back-end (a NONE target never reaches scope_skip)
    std::string_view reason;
};

constexpr std::string_view S_SCOPE = "S:scope: qsr.s1 is used only for L1.3, L6.8 and L10.1";
constexpr std::string_view S_QSR = "S:qsr: not a qsr.s1 item";
constexpr std::string_view S_ATT = "S:att: only qsr.s1 runs with the NOC ATT on";

// The first matching rule wins.
constexpr ScopeRule SCOPE_RULES[] = {
    {"L1_3_SmuRead", Backend::TTSIM, "blocked: no SMU read path on ttsim (qsr.s1 reads the SMU at its SMN address)"},
    {"L1_3_SmuRead",
     Backend::AETHER,
     "blocked: no SMU read path on the aether images (qsr.s1 reads the SMU at its SMN address)"},
    {"L2_1_NodeIdMap", Backend::QSR_S1, S_SCOPE},
    {"L2_2_WriteAllReadAll", Backend::QSR_S1, S_SCOPE},
    {"L2_3_PartialWords", Backend::QSR_S1, S_SCOPE},
    {"L2_4_WalkingAddress", Backend::QSR_S1, S_SCOPE},
    {"L2_5_DramProbe", Backend::QSR_S1, S_SCOPE},
    {"L2_5b_DramPastBacking", Backend::QSR_S1, S_SCOPE},
    {"L2_5b_DramPastBacking", Backend::TTSIM, "S: ttsim backs the whole dram_bank_size, so nothing lies past it"},
    {"L2_6a_LoadDmStubOneNode", Backend::QSR_S1, S_QSR},
    {"L2_6_LoadAndCheck", Backend::QSR_S1, S_QSR},
    {"L3_0_CanaryDm0", Backend::QSR_S1, S_QSR},
    {"L3_1_StartOneDm_*", Backend::QSR_S1, S_QSR},
    {"L3_2_HoldAndRestart_*", Backend::QSR_S1, S_QSR},
    {"L3_3_AllDmsTogether", Backend::QSR_S1, S_QSR},
    {"L4_0_Guard", Backend::QSR_S1, S_QSR},
    {"L4_1_OneTrisc_*", Backend::QSR_S1, S_QSR},
    {"L4_1_OneTrisc_Default_*",
     Backend::TTSIM,
     "S: ttsim stops on a TRISC release with its PC override bit clear: \"UnimplementedFunctionality: "
     "riscv_debug_regs_wr32: trisc_reset_pc_override=0x0\""},
    {"L4_3_AllTriscs", Backend::QSR_S1, S_QSR},
    {"L5_1_FullNode", Backend::QSR_S1, S_QSR},
    {"L5_2_EveryNode", Backend::QSR_S1, S_QSR},
    {"L5_3_CoreSeesOwnNode", Backend::QSR_S1, S_QSR},
    {"L5_4_L1Atomics", Backend::QSR_S1, S_QSR},
    {"L5_5_PortConsistency", Backend::QSR_S1, S_QSR},
    {"L5_6_DmStartsTriscs", Backend::QSR_S1, S_QSR},
    {"L5_7_RoccSmoke_*", Backend::QSR_S1, S_QSR},
    {"L5_8_ClockGating", Backend::QSR_S1, S_QSR},
    {"L6_1_Self", Backend::QSR_S1, S_QSR},
    {"L6_2_Neighbour", Backend::QSR_S1, S_QSR},
    {"L6_3_Dram", Backend::QSR_S1, S_QSR},
    {"L6_4_De", Backend::QSR_S1, S_QSR},
    {"L6_5_Matrix", Backend::QSR_S1, S_QSR},
    {"L6_6_Multicast2x1", Backend::QSR_S1, S_QSR},
    {"L6_7_NocAtomic", Backend::QSR_S1, S_QSR},
    {"L6_8_AttAddressing", Backend::TTSIM, S_ATT},
    {"L6_8_AttAddressing", Backend::AETHER, S_ATT},
};

bool rule_matches(const ScopeRule& rule, Backend backend, std::string_view test_name) {
    if (rule.backend != Backend::NONE && rule.backend != backend) {
        return false;
    }
    if (rule.test.ends_with('*')) {
        return test_name.starts_with(rule.test.substr(0, rule.test.size() - 1));
    }
    return rule.test == test_name;
}

std::unique_ptr<Harness> g_harness;
std::string g_open_error;
bool g_closed = false;

// Closes the cluster once, after the last test.
class HarnessEnvironment : public ::testing::Environment {
public:
    void TearDown() override { Harness::destroy(); }
};

[[maybe_unused]] ::testing::Environment* const g_environment =
    ::testing::AddGlobalTestEnvironment(new HarnessEnvironment);

}  // namespace

const char* backend_name(Backend backend) {
    switch (backend) {
        case Backend::TTSIM: return "ttsim";
        case Backend::AETHER: return "aether emulator";
        case Backend::QSR_S1: return "qsr.s1 emulator";
        case Backend::NONE: break;
    }
    return "none";
}

const SimTarget& sim_target() {
    static const SimTarget target = decide_target();
    return target;
}

std::string scope_skip(const std::string& test_name) {
    const Backend backend = sim_target().backend;
    for (const ScopeRule& rule : SCOPE_RULES) {
        if (rule_matches(rule, backend, test_name)) {
            return std::string(rule.reason);
        }
    }
    // Opt-in: an access past the DRAM backing may end an emulator session, so the test is also registered last.
    if (test_name == "L2_5b_DramPastBacking" && getenv_str("QUASAR_BRINGUP_DRAM_PAST_BACKING") != "1") {
        return "opt-in: set QUASAR_BRINGUP_DRAM_PAST_BACKING=1 to probe past the DRAM backing";
    }
    return {};
}

SingleDmNodes single_dm_nodes(const Harness& h) {
    SingleDmNodes nodes;
    const bool dispatch_image = sim_target().name == "emu-quasar-2x3_DISPATCH";
    for (const CoreCoord& node : h.tensix()) {
        if (dispatch_image && !(node.x == 0 && node.y == 1)) {
            nodes.blocked.push_back(node);
        } else {
            nodes.run.push_back(node);
        }
    }
    if (!nodes.blocked.empty()) {
        nodes.blocked_reason =
            "blocked: a per-DM command for this node moves a DE DM on 2x3_DISPATCH; "
            "the plain 2x3 image covers (1,1)";
    }
    return nodes;
}

Harness& Harness::get() {
    if (g_harness) {
        return *g_harness;
    }
    if (!g_open_error.empty()) {
        throw std::runtime_error("the cluster failed to open earlier in this process: " + g_open_error);
    }
    if (g_closed) {
        throw std::logic_error("Harness::get() after the cluster was closed: one Cluster per process");
    }
    const SimTarget& target = sim_target();
    if (!target.skip.empty()) {
        throw std::logic_error("Harness::get() on a skipped back-end: " + target.skip);
    }
    try {
        g_harness.reset(new Harness(target));
    } catch (const std::exception& e) {
        g_open_error = e.what();
        throw;
    }
    return *g_harness;
}

void Harness::destroy() {
    g_closed = true;
    if (g_harness) {
        log_line("closing the cluster");
        g_harness.reset();
    }
}

Harness::Harness(const SimTarget& target) : backend_(target.backend) {
    log_line("opening a tt-umd Cluster on {} ({})", target.path, backend_name(backend_));
    cluster_ = std::make_unique<tt::umd::Cluster>(tt::umd::ClusterOptions{
        .chip_type = tt::umd::ChipType::SIMULATION,
        .num_host_mem_ch_per_mmio_device = 0,
        .target_devices = {0},
        .simulator_directory = target.path,
    });
    const tt::umd::SocDescriptor& desc = soc();
    tensix_ = desc.get_cores(tt::CoreType::TENSIX, tt::CoordSystem::NOC0);
    dram_ = desc.get_cores(tt::CoreType::DRAM, tt::CoordSystem::NOC0);
    de_ = desc.get_cores(tt::CoreType::DISPATCH, tt::CoordSystem::NOC0);
    if (tensix_.empty()) {
        throw std::runtime_error("the SoC descriptor lists no Tensix node");
    }
    set_known_state();
}

Harness::~Harness() = default;

const tt::umd::SocDescriptor& Harness::soc() const { return cluster_->get_soc_descriptor(0); }

// Park every DM's start address, then hold every DM. On ttsim also hold every TRISC with SOFT_RESET_0.
void Harness::set_known_state() {
    tt::umd::Cluster& c = *cluster_;
    const CoreCoord& node0 = n0();
    if (backend_ == Backend::QSR_S1) {
        log_line("qsr.s1: hold all DMs (chip-wide) before anything else");
        hold_all_dms(c, node0);
    }
    log_line("writing the park word at L1[0] of {} Tensix node(s)", tensix_.size());
    for (const CoreCoord& node : tensix_) {
        write32(c, node, BRINGUP_STUB_A, BRINGUP_PARK_WORD);
    }
    if (backend_ == Backend::AETHER) {
        log_line("writing the park word at L1[0] of {} DE node(s)", de_.size());
        for (const CoreCoord& node : de_) {
            write32(c, node, BRINGUP_STUB_A, BRINGUP_PARK_WORD);
        }
    }
    if (backend_ == Backend::TTSIM) {
        // Writes do not clock ttsim, so every TRISC is held before the first read.
        log_line("ttsim: writing SOFT_RESET_0 = {:#x} on every engine of every node", BRINGUP_SOFT_RESET_0_TRISC_MASK);
        for (const CoreCoord& node : tensix_) {
            for (uint32_t engine = 0; engine < BRINGUP_NUM_ENGINES; engine++) {
                soft_reset0(c, node, engine, BRINGUP_SOFT_RESET_0_TRISC_MASK);
            }
        }
        log_line("ttsim: first read: tile reset register of N0 {} (8 bytes)", xy(node0));
        open_state_.tile_reset_initial = read64_ttsim_tile_reset(c, node0);
        log_line("ttsim: N0 tile reset initial = {:#018x}", *open_state_.tile_reset_initial);
        log_line("ttsim: holding all DMs on every node");
        for (const CoreCoord& node : tensix_) {
            hold_all_dms(c, node);
        }
        open_state_.tile_reset_after_hold = read64_ttsim_tile_reset(c, node0);
        log_line("ttsim: N0 tile reset after hold = {:#018x}", *open_state_.tile_reset_after_hold);
        log_line("ttsim: reading back SOFT_RESET_0 of N0");
        for (uint32_t engine = 0; engine < BRINGUP_NUM_ENGINES; engine++) {
            open_state_.soft_reset0_after_write.push_back(
                read32(c, node0, BRINGUP_SOFT_RESET_0 + (engine * BRINGUP_ENGINE_STRIDE)));
        }
    } else if (backend_ == Backend::AETHER) {
        log_line("emulator: hold all DMs (chip-wide)");
        hold_all_dms(c, node0);
    }
    log_line("known state set");
}

}  // namespace quasar_bringup
