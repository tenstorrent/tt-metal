// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "noc_report.hpp"

#include <algorithm>
#include <bit>
#include <set>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <tt-logger/tt-logger.hpp>

#include "didt_report.hpp"

namespace tt::tt_metal::noc_integrity {
namespace {

constexpr uint32_t MAX_LOGGED_FAILURES = 40;
constexpr size_t MAX_SUMMARY_ENTRIES = 16;  // per recurring source/destination, and endpoints per chip and NOC

// The VC a transaction type writes on: 0-3 for unicast, the broadcast VC 4 or 5 for multicast
uint32_t txn_vc(uint32_t txn) {
    return (txn & NOC_TXN_MCAST) != 0 ? NOC_MCAST_VC + (txn & NOC_TXN_MCAST_VC5) : txn & NOC_TXN_VC_MASK;
}

bool is_timeout(uint32_t status) { return status == NOC_STATUS_WRITE_TIMEOUT || status == NOC_STATUS_READ_TIMEOUT; }

std::string status_name(uint32_t status) {
    switch (status) {
        case NOC_STATUS_NOT_RUN: return "not run";
        case NOC_STATUS_DONE: return "done";
        case NOC_STATUS_WRITE_TIMEOUT: return "write timeout";
        case NOC_STATUS_READ_TIMEOUT: return "read timeout";
        case NOC_STATUS_HANG: return "hang";
        case STATUS_STALE: return "kernel never ran";
        default: return fmt::format("status {}", status);
    }
}

// The data patterns, then a record's pattern for multicast atomic increments
const char* pattern_name(uint32_t pattern) { return noc_pattern_name(pattern % (NOC_PATTERN_ATOMIC + 1)); }

// Keys in the order first seen, each with its values: a Python dict of lists
struct Groups {
    std::vector<std::pair<std::string, std::vector<std::string>>> items;
    std::map<std::string, size_t> index;

    void add(const std::string& key, const std::string& value) {
        const auto [it, inserted] = index.try_emplace(key, items.size());
        if (inserted) {
            items.emplace_back(key, std::vector<std::string>{});
        }
        items[it->second].second.push_back(value);
    }
    size_t count(const std::string& key) const { return items[index.at(key)].second.size(); }
    // Those with more than one value, most first
    std::vector<const std::pair<std::string, std::vector<std::string>>*> recurring() const {
        std::vector<const std::pair<std::string, std::vector<std::string>>*> out;
        for (const auto& item : items) {
            if (item.second.size() > 1) {
                out.push_back(&item);
            }
        }
        std::stable_sort(
            out.begin(), out.end(), [](const auto* a, const auto* b) { return a->second.size() > b->second.size(); });
        return out;
    }
};

// The first MAX_SUMMARY_ENTRIES items, indented, then how many more there are
void add_listed(std::vector<std::string>& lines, const std::vector<std::string>& items, std::string_view indent) {
    for (size_t k = 0; k < std::min(items.size(), MAX_SUMMARY_ENTRIES); k++) {
        lines.push_back(fmt::format("{}{}", indent, items[k]));
    }
    if (items.size() > MAX_SUMMARY_ENTRIES) {
        lines.push_back(fmt::format("{}... and {} more", indent, items.size() - MAX_SUMMARY_ENTRIES));
    }
}

// The kind of a destination in the link report: tensix, eth, gddr-endpoint (a DRAM bank through its channel's endpoint
// for the NOC), gddr-niu (another GDDR NIU), pcie, arc, x280, or tensix-mcast for the cores a multicast reached
std::string dst_kind(const Dest& d) {
    if (d.kind == "mcast") {
        return "tensix-mcast";
    }
    if (d.kind == "dram") {
        return d.x == NOC_DEST_DRAM_BANK ? "gddr-endpoint" : "gddr-niu";
    }
    return d.kind;
}

// from_host_multicast's one transaction type has a name of its own (set_host_txn_name)
bool host_txn_named = false;

}  // namespace

void set_host_txn_name(bool host) { host_txn_named = host; }

std::string txn_str(uint32_t txn, int64_t packet_size) {
    if (host_txn_named && txn == PCIE_TXN) {
        return "host multicast through the PCIe tile";
    }
    const bool mcast = (txn & NOC_TXN_MCAST) != 0;
    return fmt::format(
        "{}vc {}, {}{}{} B",
        mcast ? "mcast " : "",
        txn_vc(txn),
        mcast && (txn & NOC_TXN_LOOPBACK) != 0 ? "loopback, " : "",
        (txn & NOC_TXN_LINKED) != 0 ? "linked, " : "",
        (txn & NOC_TXN_SMALL) != 0 ? static_cast<int64_t>(NOC_SMALL_PACKET) : packet_size);
}

std::string txns_str(uint32_t mask, uint32_t run_mask, int64_t packet_size) {
    const int run = std::popcount(run_mask);
    if (mask == run_mask && run > 1) {
        return fmt::format("all {}", run);
    }
    std::vector<std::string> names;
    for (uint32_t t = 0; t < NUM_ANY_TXNS; t++) {
        if ((mask & (1u << t)) != 0) {
            names.push_back(txn_str(t, packet_size));
        }
    }
    return fmt::format("{}", fmt::join(names, "; "));
}

std::string txn_signature(uint32_t mask, uint32_t run_mask, int64_t packet_size) {
    mask &= run_mask;
    const int run = std::popcount(run_mask);
    const int failed = std::popcount(mask);
    if (mask == 0) {
        return "no type recorded";  // only records that name none: not run, never started
    }
    if (run == 1) {
        return fmt::format("{}, the only type run", txn_str(std::bit_width(mask) - 1, packet_size));
    }
    if (mask == run_mask) {
        return fmt::format("all {} run", run);
    }
    std::set<uint32_t> vcs;
    std::set<bool> linked;
    std::set<bool> small;
    std::set<bool> loopback;
    bool all_mcast = true;
    for (uint32_t t = 0; t < NUM_ANY_TXNS; t++) {
        if ((mask & (1u << t)) == 0) {
            continue;
        }
        vcs.insert(txn_vc(t));
        linked.insert((t & NOC_TXN_LINKED) != 0);
        small.insert((t & NOC_TXN_SMALL) != 0);
        loopback.insert((t & NOC_TXN_LOOPBACK) != 0);
        all_mcast = all_mcast && (t & NOC_TXN_MCAST) != 0;
    }
    std::vector<std::string> shared;
    if (vcs.size() == 1) {
        shared.push_back(fmt::format("vc {}", *vcs.begin()));
    }
    if (linked.size() == 1) {
        shared.emplace_back(*linked.begin() ? "linked" : "unlinked");
    }
    if (small.size() == 1) {
        shared.push_back(fmt::format("{} B", *small.begin() ? static_cast<int64_t>(NOC_SMALL_PACKET) : packet_size));
    }
    if (all_mcast && loopback.size() == 1) {
        shared.emplace_back(*loopback.begin() ? "loopback" : "no loopback");
    }
    if (!shared.empty()) {
        return fmt::format("{} only ({} of {} run)", fmt::join(shared, ", "), failed, run);
    }
    return fmt::format("{} of {} run: {}", failed, run, txns_str(mask, run_mask, packet_size));
}

uint32_t record_types(const Record& record) {
    // Only a done or timed-out record names any: one not run, or still holding the stale words of a kernel that never
    // started, has no words of the kernel's
    const uint32_t status = record[NOC_RESULT_STATUS];
    if (status != NOC_STATUS_DONE && !is_timeout(status)) {
        return 0;
    }
    if (record[NOC_RESULT_TXN_MASK] != 0) {
        return record[NOC_RESULT_TXN_MASK];
    }
    return 1u << (record[NOC_RESULT_TXN] % NUM_ANY_TXNS);
}

bool is_clean(const Record& record) {
    return record[NOC_RESULT_STATUS] == NOC_STATUS_DONE && record[NOC_RESULT_MISMATCHES] == 0;
}

std::string describe(const Plan& plan, const Record& record) {
    const int64_t packet = plan.p.packet_size;
    const std::string at = fmt::format(
        "{}, {}, iteration {}",
        pattern_name(record[NOC_RESULT_PATTERN]),
        txn_str(record[NOC_RESULT_TXN] % NUM_ANY_TXNS, packet),
        record[NOC_RESULT_ITERATION]);
    const std::string failing =
        record[NOC_RESULT_TXN_MASK] != 0
            ? fmt::format(
                  "; failing transaction types: {}", txns_str(record[NOC_RESULT_TXN_MASK], plan.txn_mask, packet))
            : "";
    // A multicast slot holds its 4-byte flag right after the slice and its atomic counter after that
    const uint32_t first = record[NOC_RESULT_FIRST_OFFSET];
    std::string where = fmt::format("+{:#x}", first);
    if (plan.mcast_sync != 0 && first == plan.p.slice_size) {
        where = fmt::format("the 4-byte flag (+{:#x})", first);
    } else if (plan.mcast_sync != 0 && first == plan.p.slice_size + int64_t{NOC_MCAST_COUNTER_OFFSET}) {
        where = fmt::format(
            "the atomic counter (+{:#x}, {} increments sent)", first, static_cast<uint32_t>(NOC_MCAST_ATOMIC_INCS));
    }
    const uint32_t status = record[NOC_RESULT_STATUS];
    if (status == NOC_STATUS_DONE) {
        return fmt::format(
            "{} words in {} transfers, first at {}, expected {:#010x}, got {:#010x} ({}){}",
            record[NOC_RESULT_MISMATCHES],
            record[NOC_RESULT_TRANSFERS],
            where,
            record[NOC_RESULT_EXPECTED],
            record[NOC_RESULT_ACTUAL],
            at,
            failing);
    }
    if (is_timeout(status)) {
        return fmt::format("{} ({}){}", status_name(status), at, failing);
    }
    return status_name(status);
}

std::optional<std::string> l1_ecc_halt_str(const std::vector<uint32_t>& record) {
    const uint32_t reason = record.at(0);
    const uint32_t counts = record.at(2);
    const uint32_t banks_lo = record.at(3);
    const uint32_t banks_hi = record.at(4);
    const uint32_t program = record.at(5);
    std::string cause;
    if (reason == L1_ECC_HALT_UNEXPECTED) {
        cause = "an unexpected IRQ 3";
    } else if (reason != L1_ECC_HALT_DBE) {
        return std::nullopt;
    } else {
        const uint32_t lo = (banks_lo >> 12) & 0xFFFF;
        const uint32_t hi = (banks_hi >> 12) & 0xFFFF;
        std::string where = "unknown location";
        if ((banks_lo >> 31) != 0 && (lo | hi) != 0) {
            const int bank = lo != 0 ? std::countr_zero(lo) : 16 + std::countr_zero(hi);
            const uint32_t row = banks_lo & 0xFFF;
            where = fmt::format("bank {} row {} (L1 {:#x})", bank, row, (row * 32 + bank) * 16);
        }
        cause = fmt::format("an L1 double-bit error at {}", where);
    }
    return fmt::format(
        "halted on {} (program {}, L1 DBE count {}, L1 SBE count {})",
        cause,
        program,
        counts & 0x3F,
        (counts >> 7) & 0xFF);
}

std::string l1_ecc_halt_note(const std::vector<std::string>& halted) {
    return halted.empty() ? std::string() : fmt::format("; L1 ECC halt on src {}", fmt::join(halted, ", "));
}

std::string pair_line(
    const Plan& plan, ChipId chip, const Source& s, const Target& t, uint32_t noc, const Record& record, bool via) {
    return fmt::format(
        "NOC {}: {} src {} -> dst {}{} @{:#x} {}: {}",
        record[NOC_RESULT_STATUS] == NOC_STATUS_DONE ? "mismatch" : "failure",
        didt::chip_name(chip),
        s.name,
        t.dest->label,
        via ? t.dest->via : "",
        t.addr,
        plan.noc_label(s, noc),
        describe(plan, record));
}

std::string hang_head(const Plan& plan, ChipId chip, const Source& s, uint32_t noc, uint32_t batch) {
    return fmt::format("NOC hang: {} src {} noc {} {}", didt::chip_name(chip), s.name, noc, plan.batch_str(noc, batch));
}

std::string stuck_text(
    const Plan& plan, const Source& s, uint32_t noc, uint32_t batch, const std::vector<uint32_t>& progress) {
    const uint32_t d = progress.at(NOC_PROGRESS_DEST);
    const uint32_t state = progress.at(NOC_PROGRESS_STATE);
    const Window& window = plan.windows[noc][batch];
    const uint64_t d_idx = uint64_t{window.offset} + d;
    const std::vector<Target>& dests = s.targets[noc];
    const std::string dest = d < window.size && d_idx < dests.size()
                                 ? fmt::format("dst {} @{:#x}", dests[d_idx].dest->label, dests[d_idx].addr)
                                 : fmt::format("destination {} of the batch (out of range)", d);
    std::string state_name;
    switch (state) {
        case NOC_STATE_RUNNING: state_name = "running"; break;
        case NOC_STATE_DONE: state_name = "done"; break;
        case NOC_STATE_ABORTED: state_name = "aborted"; break;
        default: state_name = fmt::format("{:#x}", state); break;
    }
    return fmt::format(
        "source stopped making progress at {} ({}, {}, iteration {}, heartbeat {}, state {}); its later destinations "
        "in this batch did not run",
        dest,
        pattern_name(progress.at(NOC_PROGRESS_PATTERN)),
        txn_str(progress.at(NOC_PROGRESS_TXN) % NUM_ANY_TXNS, plan.p.packet_size),
        progress.at(NOC_PROGRESS_ITERATION),
        progress.at(NOC_PROGRESS_HEARTBEAT),
        state_name);
}

std::string wedged_line(
    const Plan& plan,
    ChipId chip,
    const std::vector<uint32_t>& nocs,
    uint32_t wave,
    uint32_t batch,
    int64_t passes,
    std::string_view round,
    std::string_view what) {
    return fmt::format(
        "NOC FAILURE SUMMARY: wedged chips: {} noc {} {}{} (pass {}{}): {}",
        didt::chip_name(chip),
        fmt::join(nocs, "+"),
        plan.num_waves > 1 ? fmt::format("wave {}/{} ", wave + 1, plan.num_waves) : "",
        plan.batch_str(nocs.front(), batch),
        passes,
        round.empty() ? std::string() : fmt::format(", {}", round),
        what);
}

std::vector<bool> Report::output_failures(
    const std::vector<std::vector<uint32_t>>& outputs,
    int64_t passes,
    const std::map<PairKey, std::set<int64_t>>* rounds) {
    std::vector<bool> bad;
    uint32_t logged = 0;
    Pairs pairs;  // (device, NOC) -> failing (source, destination) pairs, unused channels left out
    for (size_t o = 0; o < plan_.device_ids.size(); o++) {
        const ChipId device = plan_.device_ids[o];
        const ChipPlan& chip = plan_.chip(device);
        const std::vector<uint32_t>& words = outputs.at(o);
        bool failed = false;
        size_t at = 0;
        for (size_t i = 0; i < chip.sources.size(); i++) {
            const Source& s = chip.sources[i];
            for (uint32_t noc = 0; noc < 2; noc++) {
                for (size_t k = 0; k < s.targets[noc].size(); k++, at += RECORD_WORDS) {
                    Record record;
                    std::copy_n(words.begin() + at, RECORD_WORDS, record.begin());
                    if (is_clean(record)) {
                        continue;
                    }
                    failed = true;
                    const Target& t = s.targets[noc][k];
                    pairs[{device, noc}].emplace_back(s.name, t.dest->label + t.dest->via);
                    const PairKey key{device, i, noc, k};
                    run_failures_[key] |= record_types(record);
                    std::string at_round;  // the rounds the pair failed in, for a case that runs more than one
                    if (rounds != nullptr && rounds->contains(key)) {
                        const std::set<int64_t>& failed_in = rounds->at(key);
                        run_rounds_[key].insert(failed_in.begin(), failed_in.end());
                        at_round = rounds_suffix(plan_.p, failed_in);
                    }
                    if (logged < MAX_LOGGED_FAILURES) {
                        logged++;
                        log_error(tt::LogTest, "{}{}", pair_line(plan_, device, s, t, noc, record), at_round);
                    }
                }
            }
        }
        bad.push_back(failed);
    }
    if (logged >= MAX_LOGGED_FAILURES) {
        log_error(
            tt::LogTest, "NOC integrity: only the first {} failures are listed; see the summary", MAX_LOGGED_FAILURES);
    }
    log_failure_summary(pairs, passes);
    return bad;
}

void Report::log_failure_summary(const Pairs& pairs, int64_t passes) const {
    // Grouped like the old C++ test's: a source failing to several destinations points at the source's path, a
    // destination failing from several sources at its own path, and the rest are isolated pairs
    if (pairs.empty()) {
        return;
    }
    std::vector<std::string> lines = {fmt::format("NOC FAILURE SUMMARY (pass {}):", passes)};
    for (const auto& [key, failing] : pairs) {
        const auto& [device, noc] = key;
        Groups by_src;
        Groups by_dst;
        for (const auto& [s, d] : failing) {
            by_src.add(s, d);
            by_dst.add(d, s);
        }
        lines.push_back(
            fmt::format(
                "{} noc {}: {} failing pair(s), {} source(s), {} destination(s)",
                didt::chip_name(device),
                noc,
                failing.size(),
                by_src.items.size(),
                by_dst.items.size()));
        if (const auto sources = by_src.recurring(); !sources.empty()) {
            lines.emplace_back("  Recurring sources (one source -> many destinations: suspect the source's path):");
            for (const auto* item : sources) {
                lines.push_back(fmt::format("    src {} -> {} destinations", item->first, item->second.size()));
                std::vector<std::string> listed;
                listed.reserve(item->second.size());
                for (const auto& d : item->second) {
                    listed.push_back(fmt::format("dst {}", d));
                }
                add_listed(lines, listed, "        ");
            }
        }
        if (const auto dests = by_dst.recurring(); !dests.empty()) {
            lines.emplace_back(
                "  Recurring destinations (many sources -> one destination: suspect the destination's path):");
            for (const auto* item : dests) {
                lines.push_back(fmt::format("    dst {} <- {} sources", item->first, item->second.size()));
                std::vector<std::string> listed;
                listed.reserve(item->second.size());
                for (const auto& s : item->second) {
                    listed.push_back(fmt::format("src {}", s));
                }
                add_listed(lines, listed, "        ");
            }
        }
        std::vector<std::string> isolated;
        for (const auto& [s, d] : failing) {
            if (by_src.count(s) == 1 && by_dst.count(d) == 1) {
                isolated.push_back(fmt::format("src {} -> dst {}", s, d));
            }
        }
        if (!isolated.empty()) {
            lines.emplace_back("  Isolated pairs:");
            add_listed(lines, isolated, "    ");
        }
    }
    log_error(tt::LogTest, "{}", fmt::join(lines, "\n"));
}

void Report::log_link_report() const {
    // Every pair that failed at any check of the run, counted per chip and NOC its kernel ran on, against every pair
    // that ran there; its k/n tells a fault on every pair (the tile's NOC interface) from one on some routes only
    if (run_failures_.empty()) {
        return;
    }
    struct Count {
        uint32_t k = 0;      // failing pairs
        uint32_t n = 0;      // pairs
        uint32_t types = 0;  // OR of the failing records' transaction types
        std::set<int64_t> rounds;  // the rounds its failing pairs failed in (cases that run more than one)
    };
    using Endpoint = std::pair<std::string, std::string>;  // ("dst" or "src", label)
    const int64_t packet = plan_.p.packet_size;
    const auto tail = [&](const Count& c) {
        std::string only;  // a case that runs several rounds says when its failures came in one round only
        if (plan_.p.rounds.size() > 1 && c.rounds.size() == 1) {
            only = fmt::format(", {} only", round_name(plan_.p, static_cast<size_t>(*c.rounds.begin())));
        }
        return fmt::format(
            "{}/{} pairs fail; types {:#06x}: {}{}",
            c.k,
            c.n,
            c.types,
            txn_signature(c.types, plan_.txn_mask, packet),
            only);
    };
    std::vector<std::string> lines;
    for (const ChipId device : plan_.device_ids) {
        const ChipPlan& chip = plan_.chip(device);
        // kernel NOC -> the kind scopes ("all", "dst <kind>", "src <kind>", "shape <name>") and the endpoints
        std::map<uint32_t, std::pair<std::map<std::string, Count>, std::map<Endpoint, Count>>> per_noc;
        for (size_t i = 0; i < chip.sources.size(); i++) {
            const Source& s = chip.sources[i];
            for (uint32_t noc = 0; noc < 2; noc++) {
                auto& [kinds, endpoints] = per_noc[plan_.kernel_noc(s, noc)];
                for (size_t k = 0; k < s.targets[noc].size(); k++) {
                    const Dest& d = *s.targets[noc][k].dest;
                    if (plan_.unused(s, d)) {
                        continue;
                    }
                    const auto failure = run_failures_.find({device, i, noc, k});
                    const auto add = [&](Count& c) {
                        c.n++;
                        if (failure != run_failures_.end()) {
                            c.k++;
                            c.types |= failure->second;
                            if (const auto b = run_rounds_.find(failure->first); b != run_rounds_.end()) {
                                c.rounds.insert(b->second.begin(), b->second.end());
                            }
                        }
                    };
                    add(kinds["all"]);
                    add(kinds["dst " + dst_kind(d)]);
                    add(kinds["src " + s.kind]);
                    add(endpoints[{"dst", d.label}]);
                    add(endpoints[{"src", s.name}]);
                    if (d.kind == "mcast") {
                        add(kinds["shape " + d.shape]);
                    }
                }
            }
        }
        for (const auto& [kernel_noc, scopes] : per_noc) {
            const auto& [kinds, endpoints] = scopes;
            const auto all = kinds.find("all");
            if (all == kinds.end() || all->second.k == 0) {
                continue;
            }
            const std::string head = fmt::format("NOC link report: {} NOC{}", didt::chip_name(device), kernel_noc);
            // "all", then the destination kinds, then the source kinds
            std::vector<std::string> names;
            for (const auto& [name, count] : kinds) {
                if (name != "all") {
                    names.push_back(name);
                }
            }
            std::sort(names.begin(), names.end(), [](const std::string& a, const std::string& b) {
                const bool a_dst = a[0] == 'd';
                const bool b_dst = b[0] == 'd';
                return a_dst != b_dst ? a_dst : a < b;
            });
            names.insert(names.begin(), "all");
            for (const auto& name : names) {
                if (const Count& c = kinds.at(name); c.k != 0) {
                    lines.push_back(fmt::format("{} {}: {}", head, name, tail(c)));
                }
            }
            if (all->second.k == all->second.n) {
                continue;  // every pair failed: no endpoint stands out
            }
            // Behind two or more failures, most failing first (then the higher share)
            std::vector<std::pair<const Endpoint*, const Count*>> failing;
            for (const auto& [endpoint, count] : endpoints) {
                if (count.k >= 2) {
                    failing.emplace_back(&endpoint, &count);
                }
            }
            std::sort(failing.begin(), failing.end(), [](const auto& a, const auto& b) {
                if (a.second->k != b.second->k) {
                    return a.second->k > b.second->k;
                }
                if (a.second->n != b.second->n) {
                    return a.second->n < b.second->n;
                }
                const bool a_src = a.first->first != "dst";
                const bool b_src = b.first->first != "dst";
                return a_src != b_src ? b_src : a.first->second < b.first->second;
            });
            for (size_t e = 0; e < std::min(failing.size(), MAX_SUMMARY_ENTRIES); e++) {
                const auto& [endpoint, count] = failing[e];
                lines.push_back(
                    fmt::format("{} endpoint {} {}: {}", head, endpoint->first, endpoint->second, tail(*count)));
            }
            if (failing.size() > MAX_SUMMARY_ENTRIES) {
                lines.push_back(
                    fmt::format(
                        "{} endpoints: {} fail on 2 or more pairs, the first {} listed",
                        head,
                        failing.size(),
                        MAX_SUMMARY_ENTRIES));
            }
        }
    }
    log_error(tt::LogTest, "{}", fmt::join(lines, "\n"));
}

}  // namespace tt::tt_metal::noc_integrity
