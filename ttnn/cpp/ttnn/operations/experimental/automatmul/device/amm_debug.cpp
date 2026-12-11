// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "amm_debug.hpp"

#include <atomic>
#include <mutex>
#include <stdexcept>

namespace ttnn::experimental::prim::automatmul::debug {

namespace {
std::mutex g_mu;
std::map<std::string, std::string> g_hooks;
std::string g_key;
std::atomic<uint32_t> g_act_fast{4};
std::atomic<bool> g_act_rows{true};
std::atomic<uint64_t> g_gen{0};
}  // namespace

void set(const std::map<std::string, std::string>& hooks) {
    uint32_t fast = 4;
    if (auto it = hooks.find("ACT_FAST"); it != hooks.end()) {
        fast = static_cast<uint32_t>(std::stoul(it->second));
        if (fast != 0 && fast != 3 && fast != 4) {
            throw std::invalid_argument("debug hook ACT_FAST=" + it->second +
                                        ": forms 0, 3 and 4 only (1 / 2 were removed, DESIGN.md 3)");
        }
    }
    const auto r = hooks.find("ACT_ROWS");
    std::string k;
    for (const auto& [n, v] : hooks) {
        k += (k.empty() ? "" : ",") + n + "=" + v;
    }
    std::lock_guard<std::mutex> lock(g_mu);
    g_hooks = hooks;
    g_key = std::move(k);
    g_act_fast.store(fast, std::memory_order_relaxed);
    g_act_rows.store(r == hooks.end() || r->second != "0", std::memory_order_relaxed);
    g_gen.fetch_add(1, std::memory_order_release);
}

std::map<std::string, std::string> all() {
    std::lock_guard<std::mutex> lock(g_mu);
    return g_hooks;
}

std::optional<std::string> get(const std::string& name) {
    std::lock_guard<std::mutex> lock(g_mu);
    auto it = g_hooks.find(name);
    if (it == g_hooks.end()) {
        return std::nullopt;
    }
    return it->second;
}

std::string get_or(const std::string& name, const std::string& fallback) { return get(name).value_or(fallback); }

std::string key() {
    std::lock_guard<std::mutex> lock(g_mu);
    return g_key;
}

uint32_t act_fast_form() { return g_act_fast.load(std::memory_order_relaxed); }
bool act_rows() { return g_act_rows.load(std::memory_order_relaxed); }
uint64_t generation() { return g_gen.load(std::memory_order_acquire); }

}  // namespace ttnn::experimental::prim::automatmul::debug
