// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <fmt/format.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <tt-umd-workload/cluster.hpp>
#include <tt-umd/soc_descriptor.hpp>
#include <tt-umd/types/core_coordinates.hpp>

namespace quasar_bringup {

using tt::umd::CoreCoord;

enum class Backend { NONE, TTSIM, AETHER, QSR_S1 };

const char* backend_name(Backend backend);

// What TT_METAL_SIMULATOR names. Decided once per process from the environment and the
// descriptor file only; it never opens a cluster or loads the simulator.
struct SimTarget {
    Backend backend = Backend::NONE;
    std::string path;  // TT_METAL_SIMULATOR without trailing '/'
    std::string name;  // its last path component
    std::string skip;  // non-empty: every test skips with this reason
};

const SimTarget& sim_target();

// Per-test scope on this back-end; empty when the test runs.
std::string scope_skip(const std::string& test_name);

inline std::string xy(const CoreCoord& core) { return fmt::format("({},{})", core.x, core.y); }

// One line to stdout, flushed, so the last line names whatever stopped the simulator.
template <typename... Args>
void log_line(fmt::format_string<Args...> format, Args&&... args) {
    fmt::print("[bringup] {}\n", fmt::format(format, std::forward<Args>(args)...));
    std::fflush(stdout);
}

// Runs fn on every way out of the scope. It may run during unwinding, so a throw from fn is logged and fails the
// test (ADD_FAILURE does not throw), but is not rethrown.
template <typename Fn>
class OnScopeExit {
public:
    explicit OnScopeExit(Fn fn) : fn_(std::move(fn)) {}
    ~OnScopeExit() {
        try {
            fn_();
        } catch (const std::exception& e) {
            log_line("scope-exit step failed: {}", e.what());
            ADD_FAILURE() << "scope-exit step failed: " << e.what();
        } catch (...) {
            log_line("scope-exit step failed");
            ADD_FAILURE() << "scope-exit step failed";
        }
    }
    OnScopeExit(const OnScopeExit&) = delete;
    OnScopeExit& operator=(const OnScopeExit&) = delete;
    OnScopeExit(OnScopeExit&&) = delete;
    OnScopeExit& operator=(OnScopeExit&&) = delete;

private:
    Fn fn_;
};

// Values read while the harness set the known state (ttsim only), reported by L1_1.
struct OpenState {
    std::optional<uint64_t> tile_reset_initial;     // N0 0x030179B0 before any hold
    std::optional<uint64_t> tile_reset_after_hold;  // N0 0x030179B0 after hold_all_dms
    std::vector<uint32_t> soft_reset0_after_write;  // N0 SOFT_RESET_0 per engine, after writing 0x7800
};

// The one tt-umd Cluster of this process. Opened by the first test that does not skip, never reopened,
// and destroyed by the global test environment.
class Harness {
public:
    static Harness& get();
    static void destroy();

    Harness(const Harness&) = delete;
    Harness& operator=(const Harness&) = delete;
    Harness(Harness&&) = delete;
    Harness& operator=(Harness&&) = delete;
    ~Harness();

    tt::umd::Cluster& cluster() { return *cluster_; }
    const tt::umd::SocDescriptor& soc() const;
    Backend backend() const { return backend_; }
    bool is_ttsim() const { return backend_ == Backend::TTSIM; }

    const std::vector<CoreCoord>& tensix() const { return tensix_; }
    const std::vector<CoreCoord>& dram() const { return dram_; }
    const std::vector<CoreCoord>& de() const { return de_; }
    // The first Tensix node in the descriptor.
    const CoreCoord& n0() const { return tensix_.at(0); }

    const OpenState& open_state() const { return open_state_; }

private:
    explicit Harness(const SimTarget& target);
    void set_known_state();

    Backend backend_;
    std::unique_ptr<tt::umd::Cluster> cluster_;
    std::vector<CoreCoord> tensix_;
    std::vector<CoreCoord> dram_;
    std::vector<CoreCoord> de_;
    OpenState open_state_;
};

// Tensix nodes where one DM can be released alone, and the others with the reason they cannot.
struct SingleDmNodes {
    std::vector<CoreCoord> run;
    std::vector<CoreCoord> blocked;
    std::string blocked_reason;
};

// Every Tensix node, except on emu-quasar-2x3_DISPATCH: there a per-DM command for (1,1) moves a DE DM instead,
// so only (0,1) runs. Plain emu-quasar-2x3 runs both nodes.
SingleDmNodes single_dm_nodes(const Harness& h);

}  // namespace quasar_bringup
