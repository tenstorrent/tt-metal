// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "noc_plan.hpp"

// What the NOC integrity screen logs about its result records: the pair, failure and hang lines, NOC FAILURE SUMMARY
// and the end-of-run NOC link report. The didt runner parses some of them (tests/didt/runner/noc_hang.py,
// noc_report.py): change them together.
namespace tt::tt_metal::noc_integrity {

// from_host_multicast's records carry one transaction type, PCIE_TXN, which txn_str then names "host multicast through
// the PCIe tile"; read_settings sets it for the case that runs (false: the kernel's types only)
void set_host_txn_name(bool host);
// A transaction type, e.g. "vc 3, linked, 64 B"
std::string txn_str(uint32_t txn, int64_t packet_size);
// Every transaction type in mask, e.g. "all 16" (all that ran) or "vc 0, 2048 B; vc 0, linked, 2048 B"
std::string txns_str(uint32_t mask, uint32_t run_mask, int64_t packet_size);
// The failing types of mask in words: "all 16 run", what every failing type shares ("vc 2 only"), the one type the
// case runs, or the list
std::string txn_signature(uint32_t mask, uint32_t run_mask, int64_t packet_size);
// The transaction types a failing record names: its failing-types mask, else the type a barrier timed out on
uint32_t record_types(const Record& record);
bool is_clean(const Record& record);
// A record in words, e.g. "3 words in 6 transfers, first at +0x40, expected 0x..., got 0x... (PRBS, vc 2, 2048 B,
// iteration 0)"
std::string describe(const Plan& plan, const Record& record);

// What tt-metal's L1 ECC halt record (L1_ECC_HALT_WORDS words) says, in tt-metal's words
// (tt_metal/impl/debug/l1_ecc_halt.cpp), e.g. "halted on an L1 double-bit error at bank 31 row 2631 (L1 0x148ff0)
// (program 6, L1 DBE count 1, L1 SBE count 9)", or none when the core has not halted. Like tt-metal, assumes the
// default L1 bank interleave (16 B words, 32 banks).
std::optional<std::string> l1_ecc_halt_str(const std::vector<uint32_t>& record);
// The wedged-chips summary's note on sources halted on an L1 ECC error: "; L1 ECC halt on src <s>, <s>", or ""
std::string l1_ecc_halt_note(const std::vector<std::string>& halted);

// "NOC mismatch|failure: <chip> src <s> -> dst <d>[<via>] @<addr> <noc>: <record>"
std::string pair_line(
    const Plan& plan,
    ChipId chip,
    const Source& s,
    const Target& t,
    uint32_t noc,
    const Record& record,
    bool via = true);
// "NOC hang: <chip> src <s> noc <n> batch <b>/<n>[ (<label>)]", which every hang line of a source starts with
std::string hang_head(const Plan& plan, ChipId chip, const Source& s, uint32_t noc, uint32_t batch);
// Where a source that did not finish stopped, from its progress words
std::string stuck_text(
    const Plan& plan, const Source& s, uint32_t noc, uint32_t batch, const std::vector<uint32_t>& progress);
// "NOC FAILURE SUMMARY: wedged chips: <chip> noc <n>[+<n>] [wave <w>/<W> ]batch <b>/<n> (pass <p>[, <round>]):
// <what>"; an empty round (a case that runs one) leaves it out
std::string wedged_line(
    const Plan& plan,
    ChipId chip,
    const std::vector<uint32_t>& nocs,
    uint32_t wave,
    uint32_t batch,
    int64_t passes,
    std::string_view round,
    std::string_view what);

// (device, source index, pass NOC, destination index): a pair
using PairKey = std::tuple<ChipId, size_t, uint32_t, size_t>;

// Judges every check's records (output_failures) and keeps what failed for the end-of-run link report
class Report {
public:
    explicit Report(const Plan& plan) : plan_(plan) {}

    // outputs: each device's records in plan.device_ids order (read_outputs). Logs the failing pairs, at most the
    // first MAX_LOGGED_FAILURES, then NOC FAILURE SUMMARY; returns per device whether any pair failed.
    // rounds: the rounds (indices into plan.p.rounds) each pair failed in, for a case that runs more than one (its
    // failure lines name them).
    std::vector<bool> output_failures(
        const std::vector<std::vector<uint32_t>>& outputs,
        int64_t passes,
        const std::map<PairKey, std::set<int64_t>>* rounds = nullptr);
    // The "NOC link report" lines: every pair that failed at any check, per chip and the NOC its kernel ran on
    void log_link_report() const;

private:
    using Pairs = std::map<std::pair<ChipId, uint32_t>, std::vector<std::pair<std::string, std::string>>>;
    void log_failure_summary(const Pairs& pairs, int64_t passes) const;

    const Plan& plan_;
    std::map<PairKey, uint32_t> run_failures_;         // every pair that failed at a check -> OR of its failing types
    std::map<PairKey, std::set<int64_t>> run_rounds_;  // and the rounds it failed in (cases that run more than one)
};

}  // namespace tt::tt_metal::noc_integrity
