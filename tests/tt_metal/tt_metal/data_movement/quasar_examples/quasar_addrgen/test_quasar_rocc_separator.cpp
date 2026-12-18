// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Device-free (mock Quasar) checks of the instruction stream the Quasar DM build emits around the overlay's address
// generator (AIHWE-6506). Kernels and firmware are JIT-compiled with the real build flags and never run; the checker
// reads the ELF's disassembly (sfpi objdump) and reports where the AIHWE-6506 workaround (tt-metal #59836) is missing.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include <fmt/format.h>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "mesh_dispatch_fixture.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/kernels/kernel.hpp"
#include "impl/program/program_impl.hpp"
#include "jit_build/build_env_manager.hpp"
#include "jit_build/jit_build_utils.hpp"
#include "llrt/get_platform_architecture.hpp"
#include "llrt/rtoptions.hpp"

namespace tt::tt_metal::rocc_separator {

// The workaround, from tt-metal #59836, as -mtt-fix-qsrrocc (sfpi 8.3.0 and 8.5.0) applies it to builtins; inline asm
// gets nothing from the compiler, so these rules are what catches it:
//   1. A value-returning address generator instruction (peek, pop, pop_x, pop_both, rd_reg, either generator) needs a
//      RoCC no-op after the most recent of: a function entry, a call return, or an address generator instruction
//      other than a push (write, reset, reset_counters or a value-returning one, either generator), or a
//      value-returning instruction of another RoCC unit (command buffers, simple command buffer, MISC): those fill
//      the same response FIFO. Pushes and the other units' instructions that return nothing neither require nor
//      provide the no-op. The compiler does not place a no-op for the other units' reads; the code checked here has
//      none in front of an address generator read.
//   2. A RoCC no-op between a push (src, dest or both, with or without pop_x) to address generator N and the next
//      instruction to address generator N. The other generator or a command buffer instruction may follow a push.
//   3. A call or a return is presumed to run a value-returning address generator instruction, so no push may be
//      outstanding across one.
// At a join the check requires the no-op if any path needs it. The compiler also places no-ops at joins and loop heads
// where no path needs one; those are accepted.
// Separator (RoCC no-op): the no-result GET_VC_SPACE (tt.rocc.nop), whether the compiler or the source put it there.
//
// Encoding (rocc_instructions.hpp, xcustom_test.hpp): RoCC instructions use the custom-0..3 major opcodes;
// funct3 = {xd, xs1, xs2}. Address generator instructions are custom-1 with funct7 < 64: funct7[5] selects the
// generator, funct7[4:0] the operation (27 push dest, 28 push src, 29 push both). The separator is custom-0,
// funct7[5:0] = 62, xd = 0.

constexpr uint32_t kCustom0 = 0x0B;
constexpr uint32_t kCustom1 = 0x2B;
constexpr uint32_t kCustom2 = 0x5B;
constexpr uint32_t kCustom3 = 0x7B;

uint32_t opcode(uint32_t w) { return w & 0x7F; }
uint32_t rd_of(uint32_t w) { return (w >> 7) & 0x1F; }
uint32_t rs1_of(uint32_t w) { return (w >> 15) & 0x1F; }
uint32_t funct3_of(uint32_t w) { return (w >> 12) & 0x7; }
uint32_t funct7_of(uint32_t w) { return w >> 25; }

bool is_rocc(uint32_t w) {
    const uint32_t op = opcode(w);
    return op == kCustom0 || op == kCustom1 || op == kCustom2 || op == kCustom3;
}
bool rocc_returns_value(uint32_t w) { return is_rocc(w) && (funct3_of(w) & 0b100) != 0; }
bool is_addrgen(uint32_t w) { return opcode(w) == kCustom1 && funct7_of(w) < 64; }
uint32_t addrgen_id(uint32_t w) { return (funct7_of(w) >> 5) & 1; }
bool is_addrgen_push(uint32_t w) {
    const uint32_t op = funct7_of(w) & 0x1F;
    return is_addrgen(w) && op >= 27 && op <= 29;
}
bool is_separator(uint32_t w) {
    return opcode(w) == kCustom0 && (funct7_of(w) & 0x3F) == 62 && (funct3_of(w) & 0b100) == 0;
}

struct Insn {
    uint64_t addr;
    uint32_t word;
    bool compressed;
    std::string text;
};

struct Function {
    std::string name;
    uint64_t start;
    uint64_t end;
};

struct Disassembly {
    std::vector<Insn> insns;  // address order
    std::vector<Function> functions;
    std::set<uint64_t> symbols;  // every symbol address, local labels included
};

std::string trim(const std::string& s) {
    const auto b = s.find_first_not_of(" \t");
    const auto e = s.find_last_not_of(" \t");
    return b == std::string::npos ? std::string{} : s.substr(b, e - b + 1);
}

std::string objdump_path() {
    const std::string root = MetalContext::instance().rtoptions().get_root_dir();
    for (const std::string& sfpi_root : {root + "runtime/sfpi", std::string("/opt/tenstorrent/sfpi")}) {
        const auto path = sfpi_root + "/compiler/bin/riscv-tt-elf-objdump";
        if (std::filesystem::exists(path)) {
            return path;
        }
    }
    return {};
}

// `objdump -d -t`: the symbol table gives function bounds and label addresses, -d the instructions with their raw
// encodings, which the rules are decided on (mnemonics are kept for the messages).
std::optional<Disassembly> disassemble(const std::string& elf, std::string& error) {
    const std::string objdump = objdump_path();
    if (objdump.empty()) {
        error = "sfpi objdump not found";
        return std::nullopt;
    }
    const std::string out = elf + ".rocc_separator.dis";
    std::filesystem::remove(out);
    if (!tt::jit_build::utils::exec_command({objdump, "-d", "-t", elf}, "", out)) {
        error = "objdump failed on " + elf + " (output in " + out + ")";
        return std::nullopt;
    }
    std::ifstream in(out);
    Disassembly d;
    std::string line;
    while (std::getline(in, line)) {
        // Symbol table: "<addr16> <7 flag chars> <section>\t<size16> <name>"
        if (line.size() > 26 && line[16] == ' ' && line.find('\t') != std::string::npos &&
            line.find(':') == std::string::npos) {
            const uint64_t addr = std::stoull(line.substr(0, 16), nullptr, 16);
            const std::string flags = line.substr(17, 7);
            std::istringstream rest(line.substr(line.find('\t') + 1));
            std::string size_str, name;
            rest >> size_str;
            std::string tok;
            while (rest >> tok) {
                name = tok;
            }
            d.symbols.insert(addr);
            if (flags.find('F') != std::string::npos) {
                d.functions.push_back({name, addr, addr + std::stoull(size_str, nullptr, 16)});
            }
            continue;
        }
        // Instruction: "  <addr>:\t<raw>\t<mnemonic>\t<operands>"
        const auto colon = line.find(":\t");
        if (colon == std::string::npos || line.empty() || line[0] != ' ') {
            continue;
        }
        const auto raw_end = line.find('\t', colon + 2);
        if (raw_end == std::string::npos) {
            continue;
        }
        const std::string raw = trim(line.substr(colon + 2, raw_end - colon - 2));
        if (raw.empty() || raw.find(' ') != std::string::npos) {
            continue;
        }
        std::string text = trim(line.substr(raw_end + 1));
        std::replace(text.begin(), text.end(), '\t', ' ');
        d.insns.push_back(
            {std::stoull(trim(line.substr(0, colon)), nullptr, 16),
             static_cast<uint32_t>(std::stoul(raw, nullptr, 16)),
             raw.size() == 4,
             text});
    }
    std::sort(d.insns.begin(), d.insns.end(), [](const Insn& a, const Insn& b) { return a.addr < b.addr; });
    std::sort(
        d.functions.begin(), d.functions.end(), [](const Function& a, const Function& b) { return a.start < b.start; });
    return d;
}

// What may precede an instruction, over every path the check follows to it.
struct State {
    bool reached = false;
    bool unseen_setter = false;  // rule 1 needs a separator because of an entry, a call return or unreached code
    std::set<uint64_t> setters;  // per path, the latest instruction that makes rule 1 need a separator
    std::set<uint64_t> other_reads;  // value-returning instructions of other RoCC units since the last separator
    bool unknown_push[2] = {false, false};
    std::set<uint64_t> pushes[2];  // addresses of pushes not yet separated, per address generator

    static State top() {
        State s;
        s.reached = true;
        s.unseen_setter = true;
        s.unknown_push[0] = s.unknown_push[1] = true;
        return s;
    }
    bool merge(const State& o) {
        const State before = *this;
        reached = true;
        unseen_setter |= o.unseen_setter;
        setters.insert(o.setters.begin(), o.setters.end());
        other_reads.insert(o.other_reads.begin(), o.other_reads.end());
        for (int g = 0; g < 2; ++g) {
            unknown_push[g] |= o.unknown_push[g];
            pushes[g].insert(o.pushes[g].begin(), o.pushes[g].end());
        }
        return !before.reached || before.unseen_setter != unseen_setter || before.setters != setters ||
               before.other_reads != other_reads || before.unknown_push[0] != unknown_push[0] ||
               before.unknown_push[1] != unknown_push[1] || before.pushes[0] != pushes[0] ||
               before.pushes[1] != pushes[1];
    }
};

State transfer(const Insn& insn, State s) {
    if (insn.compressed || !is_rocc(insn.word)) {
        return s;
    }
    if (is_separator(insn.word)) {
        return State{.reached = true};
    }
    if (!is_addrgen(insn.word)) {
        if (rocc_returns_value(insn.word)) {
            s.other_reads.insert(insn.addr);
        }
        return s;
    }
    if (is_addrgen_push(insn.word)) {
        s.pushes[addrgen_id(insn.word)].insert(insn.addr);
    } else {
        s.unseen_setter = false;
        s.setters = {insn.addr};
    }
    return s;
}

int64_t sext(uint64_t v, int bits) { return static_cast<int64_t>(v << (64 - bits)) >> (64 - bits); }

struct Report {
    std::vector<std::string> violations;
    std::map<std::string, int> addrgen_per_function;  // address generator instructions seen, per function
    int rocc = 0;
    int compressed = 0;
};

// Control flow, per function (instructions outside every function symbol form one group per gap):
//  - Direct branches and jumps (B-type, JAL with rd = x0) inside the function are followed; the state at a join is
//    the union over its predecessors, iterated to a fixed point, so loops and back edges are covered.
//  - Calls and returns are boundaries the check does not cross; each side is held to a contract, the one the compiler
//    keeps. An entry or a call return sets rule 1, so the first value-returning address generator instruction after
//    one needs a separator. A push must not be outstanding at a call, a return or a
//    jump out of the function (reported there), so entry and call return start with no push outstanding. An
//    indirect tail call (JALR x0 through a register other than ra) is not checked as a boundary.
//  - An indirect jump (JALR with rd = x0 that is not a return) carries its state to every label in the function,
//    since its targets (e.g. a jump table) are unknown. An instruction no followed path reaches starts from "anything
//    may be outstanding".
// What the check cannot see: control flow outside the ELF (interrupts, traps, the firmware/kernel hand-off), compressed
// instructions (the DM build emits none; any found in an ELF with RoCC instructions are reported), and the timing that
// makes the hardware drop or keep an instruction: the rules are applied by instruction order alone.
void check_group(
    const std::string& elf,
    const std::string& name,
    const std::vector<Insn>& insns,
    const std::set<uint64_t>& symbols,
    Report& report) {
    if (insns.empty()) {
        return;
    }
    std::map<uint64_t, size_t> index;
    std::map<uint64_t, std::string> text;
    for (size_t i = 0; i < insns.size(); ++i) {
        index[insns[i].addr] = i;
        text[insns[i].addr] = insns[i].text;
    }

    enum class Exit { None, Call, Leave, Indirect };
    struct Edges {
        std::vector<size_t> next;
        Exit exit = Exit::None;
    };
    std::vector<Edges> edges(insns.size());
    for (size_t i = 0; i < insns.size(); ++i) {
        const Insn& insn = insns[i];
        const uint32_t w = insn.word;
        const bool has_next = i + 1 < insns.size();
        if (insn.compressed) {
            ++report.compressed;
            if (has_next) {
                edges[i].next.push_back(i + 1);
            }
            continue;
        }
        if (is_rocc(w)) {
            ++report.rocc;
        }
        switch (opcode(w)) {
            case 0x63: {
                const uint64_t imm = (((w >> 31) & 1) << 12) | (((w >> 7) & 1) << 11) | (((w >> 25) & 0x3F) << 5) |
                                     (((w >> 8) & 0xF) << 1);
                if (auto it = index.find(insn.addr + sext(imm, 13)); it != index.end()) {
                    edges[i].next.push_back(it->second);
                } else {
                    edges[i].exit = Exit::Leave;
                }
                if (has_next) {
                    edges[i].next.push_back(i + 1);
                }
                break;
            }
            case 0x6F: {
                const uint64_t imm = (((w >> 31) & 1) << 20) | (((w >> 12) & 0xFF) << 12) | (((w >> 20) & 1) << 11) |
                                     (((w >> 21) & 0x3FF) << 1);
                const auto it = index.find(insn.addr + sext(imm, 21));
                if (rd_of(w) != 0) {
                    edges[i].exit = Exit::Call;
                    if (has_next) {
                        edges[i].next.push_back(i + 1);
                    }
                } else if (it != index.end()) {
                    edges[i].next.push_back(it->second);
                } else {
                    edges[i].exit = Exit::Leave;
                }
                break;
            }
            case 0x67:
                if (rd_of(w) != 0) {
                    edges[i].exit = Exit::Call;
                    if (has_next) {
                        edges[i].next.push_back(i + 1);
                    }
                } else {
                    edges[i].exit = rs1_of(w) == 1 ? Exit::Leave : Exit::Indirect;
                }
                break;
            default:
                if (has_next) {
                    edges[i].next.push_back(i + 1);
                }
        }
    }
    std::vector<size_t> labels;
    for (size_t i = 0; i < insns.size(); ++i) {
        if (symbols.contains(insns[i].addr)) {
            labels.push_back(i);
        }
    }

    std::vector<State> in(insns.size());
    std::vector<size_t> work;
    auto seed = [&](size_t i, const State& s) {
        if (in[i].merge(s)) {
            work.push_back(i);
        }
    };
    State boundary{.reached = true};
    boundary.unseen_setter = true;
    seed(0, boundary);
    for (;;) {
        while (!work.empty()) {
            const size_t i = work.back();
            work.pop_back();
            State out = transfer(insns[i], in[i]);
            if (edges[i].exit == Exit::Call) {
                out = boundary;
            }
            for (size_t n : edges[i].next) {
                seed(n, out);
            }
            if (edges[i].exit == Exit::Indirect) {
                for (size_t n : labels) {
                    seed(n, out);
                }
            }
        }
        const auto unreached = std::find_if(in.begin(), in.end(), [](const State& s) { return !s.reached; });
        if (unreached == in.end()) {
            break;
        }
        seed(static_cast<size_t>(unreached - in.begin()), State::top());
    }

    auto where = [&](uint64_t addr) { return fmt::format("0x{:x} {}", addr, text[addr]); };
    // The earlier instruction to name: the nearest one before `at`, else (reached over a back edge) the last.
    auto nearest = [](const std::vector<uint64_t>& addrs, uint64_t at) {
        uint64_t best = 0;
        for (uint64_t a : addrs) {
            if (a < at && a > best) {
                best = a;
            }
        }
        return best != 0 ? best : *std::max_element(addrs.begin(), addrs.end());
    };
    const std::string unseen = "(function entry, call return or code no followed path reaches)";
    for (size_t i = 0; i < insns.size(); ++i) {
        const Insn& insn = insns[i];
        if (insn.compressed) {
            continue;
        }
        const State& s = in[i];
        if (is_addrgen(insn.word)) {
            ++report.addrgen_per_function[name];
            // Rule 1.
            if (rocc_returns_value(insn.word) && (s.unseen_setter || !s.setters.empty())) {
                const std::string first =
                    s.setters.empty() ? unseen : where(nearest({s.setters.begin(), s.setters.end()}, insn.addr));
                report.violations.push_back(fmt::format(
                    "{}: {}: {} -> {}: value-returning address generator instruction with no RoCC no-op "
                    "(tt.rocc.nop) since the previous non-push address generator instruction, entry or call",
                    elf,
                    name,
                    first,
                    where(insn.addr)));
            }
            // Rule 1, other RoCC units: their value-returning instructions fill the same response FIFO.
            if (rocc_returns_value(insn.word) && !s.other_reads.empty()) {
                report.violations.push_back(fmt::format(
                    "{}: {}: {} -> {}: value-returning address generator instruction with no RoCC no-op "
                    "(tt.rocc.nop) since a value-returning instruction of another RoCC unit",
                    elf,
                    name,
                    where(nearest({s.other_reads.begin(), s.other_reads.end()}, insn.addr)),
                    where(insn.addr)));
            }
            // Rule 2.
            const uint32_t g = addrgen_id(insn.word);
            if (s.unknown_push[g] || !s.pushes[g].empty()) {
                const std::string first =
                    s.pushes[g].empty() ? unseen : where(nearest({s.pushes[g].begin(), s.pushes[g].end()}, insn.addr));
                report.violations.push_back(fmt::format(
                    "{}: {}: {} -> {}: instruction to address generator {} follows a push to it with no separator",
                    elf,
                    name,
                    first,
                    where(insn.addr),
                    g));
            }
        }
        // Rule 3: the code on the other side of a call, a return or a jump out of the function starts as if no push
        // were outstanding.
        if (edges[i].exit != Exit::None && edges[i].exit != Exit::Indirect) {
            for (uint32_t g = 0; g < 2; ++g) {
                if (s.unknown_push[g] || !s.pushes[g].empty()) {
                    const std::string first = s.pushes[g].empty()
                                                  ? unseen
                                                  : where(nearest({s.pushes[g].begin(), s.pushes[g].end()}, insn.addr));
                    report.violations.push_back(fmt::format(
                        "{}: {}: {} -> {}: a push to address generator {} is outstanding at a call, return or jump "
                        "out of the function, with no separator",
                        elf,
                        name,
                        first,
                        where(insn.addr),
                        g));
                }
            }
        }
    }
}

std::optional<Report> check_elf(const std::string& elf, std::string& error) {
    const auto d = disassemble(elf, error);
    if (!d) {
        return std::nullopt;
    }
    Report report;
    const auto has_rocc = [](const Insn& i) { return !i.compressed && is_rocc(i.word); };
    if (std::none_of(d->insns.begin(), d->insns.end(), has_rocc)) {
        return report;  // no RoCC instruction (e.g. TRISC firmware): nothing the rules apply to
    }
    size_t f = 0;
    std::vector<Insn> group;
    std::string group_name;
    auto flush = [&]() {
        check_group(elf, group_name, group, d->symbols, report);
        group.clear();
    };
    for (const Insn& insn : d->insns) {
        while (f < d->functions.size() && d->functions[f].end <= insn.addr) {
            ++f;
        }
        const bool inside = f < d->functions.size() && d->functions[f].start <= insn.addr;
        const std::string name = inside ? d->functions[f].name : "<outside any function>";
        const bool boundary = inside && insn.addr == d->functions[f].start;
        if (name != group_name || boundary || (!group.empty() && insn.addr != group.back().addr + 4)) {
            flush();
            group_name = name;
        }
        group.push_back(insn);
    }
    flush();
    return report;
}

std::vector<std::string> elfs_under(const std::filesystem::path& root) {
    std::vector<std::string> elfs;
    if (!std::filesystem::exists(root)) {
        return elfs;
    }
    for (const auto& entry : std::filesystem::recursive_directory_iterator(root)) {
        const std::string p = entry.path().string();
        if (entry.is_regular_file() && p.ends_with(".elf") && !p.ends_with(".xip.elf")) {
            elfs.push_back(p);
        }
    }
    std::sort(elfs.begin(), elfs.end());
    return elfs;
}

// ATT map for the builds here: with it the DM build compiles the TensorAccessor address generator path, and the
// firmware resets the address generators. Fixed when a context is created, so it is set before one is.
constexpr const char* kAttMap = "quasar_aether_2x3";

// Sets (or, with no value, clears) an environment variable and puts the old value back. restore() without a set()
// leaves the variable alone.
class ScopedEnv {
public:
    explicit ScopedEnv(const char* name) : name_(name) {}
    void set(const char* value) {
        if (const char* v = std::getenv(name_)) {
            saved_ = v;
        }
        set_ = true;
        if (value) {
            setenv(name_, value, 1);
        } else {
            unsetenv(name_);
        }
    }
    void restore() {
        if (!set_) {
            return;
        }
        set_ = false;
        if (saved_) {
            setenv(name_, saved_->c_str(), 1);
        } else {
            unsetenv(name_);
        }
        saved_.reset();
    }

private:
    const char* name_;
    std::optional<std::string> saved_;
    bool set_ = false;
};

// ttsim only: an emulator (a directory, not a .so) would be held for a compile-only run.
bool quasar_ttsim_target() {
    const char* path = std::getenv("TT_METAL_SIMULATOR");
    return path != nullptr && std::filesystem::path(path).extension() == ".so" &&
           get_simulator_architecture(path) == tt::ARCH::QUASAR;
}

Report check(const std::string& elf) {
    std::string error;
    auto report = check_elf(elf, error);
    EXPECT_TRUE(report.has_value()) << error;
    if (!report) {
        return {};
    }
    if (report->rocc > 0) {
        EXPECT_EQ(report->compressed, 0) << elf << ": compressed instructions, which the check does not decode";
    }
    return *report;
}

// Fails the test for every violation; returns the number of address generator instructions seen.
int expect_no_violations(const std::vector<std::string>& elfs, const std::string& what) {
    int addrgen = 0;
    for (const auto& elf : elfs) {
        const Report report = check(elf);
        for (const auto& [function, count] : report.addrgen_per_function) {
            addrgen += count;
        }
        for (const auto& v : report.violations) {
            ADD_FAILURE() << what << ": " << v;
        }
    }
    return addrgen;
}

const JitBuildEnv& build_env(const distributed::MeshDevice& mesh_device) {
    return MetalContext::instance().build_env_manager().get_device_build_env(mesh_device.build_id()).build_env;
}

// Kernels are built through the regular Program compile, which a mock Quasar device skips, so this suite needs Quasar
// ttsim (TT_METAL_SIMULATOR); it compiles and never runs a kernel. Lives in a named namespace: gtest TEST_F
// classes derive from it with external linkage, which an anonymous namespace breaks in a unity build.
class QuasarRoccSeparatorFixture : public MeshDispatchFixture {
protected:
    static inline bool skip_ = false;
    static inline ScopedEnv att_{"TT_METAL_NOC_ATT"};

    static void SetUpTestSuite() {
        skip_ = !quasar_ttsim_target();
        if (skip_) {
            return;
        }
        if (!MetalContext::instance_exists()) {
            att_.set(kAttMap);
        }
        MeshDispatchFixture::SetUpTestSuite();
    }
    static void TearDownTestSuite() {
        if (!skip_) {
            MeshDispatchFixture::TearDownTestSuite();
            att_.restore();
        }
    }
    void SetUp() override {
        if (skip_) {
            GTEST_SKIP() << "instruction-stream check: needs Quasar ttsim (TT_METAL_SIMULATOR) to compile kernels";
        }
        MeshDispatchFixture::SetUp();
    }
    void TearDown() override {
        if (!skip_) {
            MeshDispatchFixture::TearDown();
        }
    }

    // JIT-compiles one DM kernel (never dispatched) and returns its ELFs.
    std::vector<std::string> compile_dm_kernel(
        const std::string& source,
        const KernelSpec::CompileTimeArgs& compile_time_args = {},
        const std::vector<std::string>& runtime_args = {},
        const std::map<std::string, std::string>& defines = {}) {
        const auto& mesh_device = devices_.at(0);
        const KernelSpecName name{"rocc_separator"};
        KernelSpec spec{
            .unique_id = name,
            .source = source,
            .num_threads = 1,
            .compile_time_args = compile_time_args,
            .hw_config = DataMovementHardwareConfig{},
        };
        spec.runtime_arg_schema.runtime_arg_names = runtime_args;
        for (const auto& [define, value] : defines) {
            spec.compiler_options.defines[define] = value;
        }
        ProgramSpec program_spec{
            .name = "rocc_separator",
            .kernels = {spec},
            .work_units = {WorkUnitSpec{.name = "main", .kernels = {name}, .target_nodes = NodeCoord{CoreCoord{0, 0}}}},
        };
        Program program(*mesh_device, program_spec);
        program.impl().compile(mesh_device->impl().get_devices()[0]);
        const auto kernel = program.impl().get_kernel_by_spec_name("rocc_separator");
        const auto elfs = elfs_under(
            std::filesystem::path(build_env(*mesh_device).get_out_kernel_root_path()) / kernel->get_full_kernel_name());
        EXPECT_FALSE(elfs.empty()) << "no ELF built for " << source;
        return elfs;
    }
};

// Firmware is built straight from the build environment, which needs no device: a mock Quasar with the ATT map and no
// simulator, the configuration in which the DM firmware resets the address generators (a simulator build compiles
// that out).
class MockQuasarFirmwareRoccSeparatorFixture : public MeshDispatchFixture {
protected:
    static inline ScopedEnv att_{"TT_METAL_NOC_ATT"};
    static inline ScopedEnv simulator_{"TT_METAL_SIMULATOR"};
    static void SetUpTestSuite() {
        att_.set(kAttMap);
        simulator_.set(nullptr);
        experimental::configure_mock_mode(tt::ARCH::QUASAR, 1);
        MeshDispatchFixture::SetUpTestSuite();
    }
    static void TearDownTestSuite() {
        MeshDispatchFixture::TearDownTestSuite();
        experimental::disable_mock_mode();
        simulator_.restore();
        att_.restore();
    }
};

constexpr auto kHelperKernel =
    "tests/tt_metal/tt_metal/data_movement/quasar_examples/quasar_addrgen/kernels/addrgen_rocc_separator.cpp";
constexpr auto kSequencerKernel =
    "tests/tt_metal/tt_metal/data_movement/quasar_examples/quasar_addrgen/kernels/addrgen_rocc_separator_sequencer.cpp";
constexpr auto kAddrgenKernels = "tests/tt_metal/tt_metal/data_movement/quasar_examples/quasar_addrgen/kernels/";
constexpr auto kIm2colKernels = "tests/tt_metal/tt_metal/data_movement/quasar_examples/quasar_im2col/kernels/";
constexpr auto kIdmaKernel =
    "tests/tt_metal/tt_metal/data_movement/quasar_examples/quasar_idma/kernels/idma_1d_strided_example.cpp";

const KernelSpec::CompileTimeArgs kStrideArgs = {{"src_stride_en", 1}, {"dst_stride_en", 1}, {"num_of_addresses", 10}};

// AIHWE-6506: the overlay can drop a RoCC address generator command; the workaround puts a RoCC no-op before a
// value-returning address generator instruction that follows another non-push one, an entry or a call, and between a
// push and the next instruction to the same address generator.
// Checks that every overlay address generator helper, in the sequences the bug concerns, compiles with the
// separators the rules require.
TEST_F(QuasarRoccSeparatorFixture, AddrgenHelpersHaveRoccSeparatorsAihwe6506) {
    const std::vector<std::string> sequences = {
        "seq_peek_src_then_peek_dest",
        "seq_pop_results_unused",
        "seq_pop_both_then_pop_src",
        "seq_peek_then_push_dest",
        "seq_pop_then_push_both",
        "seq_peek_then_other_generator",
        "seq_cmdbuf_read_then_push",
        "seq_read_reg_back_to_back",
        "seq_save_position_src_then_pop",
        "seq_save_position_dest_then_restore",
        "seq_setup_banking",
        "seq_push_src_then_pop_src",
        "seq_push_dest_then_peek_dest",
        "seq_push_src_then_write_reg",
        "seq_push_dest_then_reset_counters",
        "seq_push_both_then_pop_dest",
        "seq_push_both_pop_x_then_push_src",
        "seq_push_other_generator_between",
        "seq_push_both_issue_loop",
        "seq_push_src_issue_loop",
        "seq_peek_pop_loop",
        "seq_setup_all",
    };
    for (const auto& elf : compile_dm_kernel(kHelperKernel)) {
        const Report report = check(elf);
        for (const auto& seq : sequences) {
            const auto it = report.addrgen_per_function.find(seq);
            EXPECT_GT(it == report.addrgen_per_function.end() ? 0 : it->second, 0)
                << elf << ": " << seq << " has no address generator instruction";
        }
        for (const auto& v : report.violations) {
            ADD_FAILURE() << v;
        }
    }
}

// AIHWE-6506: the overlay can drop a RoCC address generator command; the workaround puts a RoCC no-op before a
// value-returning address generator instruction that follows another non-push one, an entry or a call, and between a
// push and the next instruction to the same address generator.
// Checks the kernels in the tree that drive the address generator directly (data-movement examples and probes).
TEST_F(QuasarRoccSeparatorFixture, AddrgenExampleKernelsHaveRoccSeparatorsAihwe6506) {
    const std::string addrgen = kAddrgenKernels;
    const std::string im2col = kIm2colKernels;
    for (const auto* kernel : {
             "addrgen_1d_example.cpp",
             "addrgen_2d_example.cpp",
             "addrgen_face_example.cpp",
             "addrgen_interleaved_example.cpp",
         }) {
        EXPECT_GT(expect_no_violations(compile_dm_kernel(addrgen + kernel, kStrideArgs), kernel), 0) << kernel;
    }
    for (const auto* kernel : {"addrgen_im2col_example.cpp", "addrgen_im2col_dilation1_example.cpp"}) {
        EXPECT_GT(expect_no_violations(compile_dm_kernel(im2col + kernel, {{"num_of_addresses", 16}}), kernel), 0)
            << kernel;
    }
    EXPECT_GT(
        expect_no_violations(
            compile_dm_kernel(kIdmaKernel, {{"src_addr", 0x10000}, {"dst_addr", 0x20000}}),
            "idma_1d_strided_example.cpp"),
        0);
    for (const uint32_t dest_side : {0u, 1u}) {
        EXPECT_GT(
            expect_no_violations(
                compile_dm_kernel(
                    addrgen + "addrgen_loop_probe.cpp",
                    {{"bank_order", 1},
                     {"num_banks", 4},
                     {"bank_base", 0},
                     {"bank_start", 1},
                     {"inner_start", 0},
                     {"outer_start", 0},
                     {"use_outer", 1},
                     {"pop_amount", 2},
                     {"plain_pop", 0},
                     {"spill_after", 3},
                     {"spill_dirty", 1},
                     {"dest_side", dest_side}},
                    {"report_addr"}),
                "addrgen_loop_probe.cpp"),
            0);
    }
}

// AIHWE-6506: the overlay can drop a RoCC address generator command; the workaround puts a RoCC no-op before a
// value-returning address generator instruction that follows another non-push one, an entry or a call, and between a
// push and the next instruction to the same address generator.
// Negative control: the inline-asm peek/pop loop of addrgen_1d_example.cpp has no separators; the checker must say so.
TEST_F(QuasarRoccSeparatorFixture, InlineAsmBackToBackIsReportedAihwe6506) {
    const auto elfs = compile_dm_kernel(
        std::string(kAddrgenKernels) + "addrgen_1d_example.cpp", kStrideArgs, {}, {{"AIHWE_6506_BACK_TO_BACK", "1"}});
    const std::set<std::string> expected = {
        "tt.rocc.addrgen_peek_src",
        "tt.rocc.addrgen_peek_dest",
        "tt.rocc.addrgen_pop_x_src",
        "tt.rocc.addrgen_pop_x_dest",
    };
    std::set<std::string> reported;
    for (const auto& elf : elfs) {
        for (const auto& v : check(elf).violations) {
            std::cout << "negative control: " << v << std::endl;
            // "<elf>: <function>: <earlier> -> 0x<addr> <mnemonic> <operands>: <message>"
            const auto arrow = v.find(" -> ");
            ASSERT_NE(arrow, std::string::npos) << v;
            std::istringstream victim(v.substr(arrow + 4));
            std::string addr, mnemonic;
            victim >> addr >> mnemonic;
            EXPECT_TRUE(expected.count(mnemonic)) << "unexpected report: " << v;
            reported.insert(mnemonic);
        }
    }
    // None of the four has the RoCC no-op that must precede a value-returning address generator instruction.
    EXPECT_EQ(reported, expected) << "the checker did not report exactly the unseparated inline-asm instructions";
}

// AIHWE-6506: the overlay can drop a RoCC address generator command; the workaround puts a RoCC no-op before a
// value-returning address generator instruction that follows another non-push one, an entry or a call, and between a
// push and the next instruction to the same address generator.
// Checks the TensorAccessor address generator sequencer, which only an ATT build compiles.
TEST_F(QuasarRoccSeparatorFixture, AddrgenSequencerHasRoccSeparatorsAihwe6506) {
    if (!MetalContext::instance().rtoptions().get_noc_att_map().has_value()) {
        GTEST_SKIP() << "sequencer check: needs an ATT build (TT_METAL_NOC_ATT); this process created its "
                        "context without one";
    }
    EXPECT_GT(expect_no_violations(compile_dm_kernel(kSequencerKernel), "sequencer"), 0)
        << "the sequencer kernel has no address generator instruction";
}

// AIHWE-6506: the overlay can drop a RoCC address generator command; the workaround puts a RoCC no-op before a
// value-returning address generator instruction that follows another non-push one, an entry or a call, and between a
// push and the next instruction to the same address generator.
// Checks that the DM firmware, built as for silicon, has a separator wherever one of those sequences occurs.
TEST_F(MockQuasarFirmwareRoccSeparatorFixture, FirmwareHasRoccSeparatorsAihwe6506) {
    if (MetalContext::instance().hal().get_arch() != tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar-only check";
    }
    const auto& mesh_device = *devices_.at(0);
    ASSERT_TRUE(MetalContext::instance().rtoptions().get_noc_att_map().has_value())
        << "the ATT map did not reach the build";
    MetalContext::instance().build_env_manager().build_firmware(mesh_device.build_id(), /*ignore_precompiled=*/true);
    const std::string root = build_env(mesh_device).get_out_firmware_root_path();
    const auto elfs = elfs_under(root);
    ASSERT_FALSE(elfs.empty()) << "no firmware ELF under " << root;
    EXPECT_GT(expect_no_violations(elfs, "firmware"), 0)
        << "no address generator instruction in the firmware: the DM address generator reset is not covered";
}

uint32_t rocc_word(uint32_t op, uint32_t funct7, uint32_t funct3, uint32_t rd = 0, uint32_t rs1 = 0, uint32_t rs2 = 0) {
    return funct7 << 25 | rs2 << 20 | rs1 << 15 | funct3 << 12 | rd << 7 | op;
}
uint32_t ag_peek_src(uint32_t g) { return rocc_word(kCustom1, g * 32 + 31, 0b100, 10); }
uint32_t ag_pop_x_dest(uint32_t g) { return rocc_word(kCustom1, g * 32 + 30, 0b110, 10, 11); }
uint32_t ag_push_src(uint32_t g) { return rocc_word(kCustom1, g * 32 + 28, 0b000); }
uint32_t ag_push_src_pop_x(uint32_t g) { return rocc_word(kCustom1, g * 32 + 28, 0b010, 0, 11); }
uint32_t ag_reset(uint32_t g) { return rocc_word(kCustom1, g * 32 + 26, 0b000); }
uint32_t ag_reset_counters(uint32_t g) { return rocc_word(kCustom1, g * 32 + 26, 0b010); }
uint32_t ag_wr_reg(uint32_t g, uint32_t reg) { return rocc_word(kCustom1, g * 32 + reg, 0b010, 0, 11); }
uint32_t ag_rd_reg(uint32_t g, uint32_t reg) { return rocc_word(kCustom1, g * 32 + reg, 0b100, 10); }
const uint32_t kRoccNop = rocc_word(kCustom0, 62, 0b000);
const uint32_t kGetVcSpace = rocc_word(kCustom0, 62, 0b100, 10);  // same funct7 as the no-op, but returns a value
const uint32_t kCmdbufRead = rocc_word(kCustom0, 61, 0b100, 10);  // CMDBUF_WR_SENT
const uint32_t kCmdbufWrite = rocc_word(kCustom0, 3, 0b010, 0, 11);
const uint32_t kCmdbufIssue = rocc_word(kCustom0, 63, 0b000);
const uint32_t kSimpleCmdbufRead = rocc_word(kCustom1, 64 + 3, 0b100, 10);
const uint32_t kLlkRead = rocc_word(kCustom2, 32 + 3, 0b110, 10, 11);
const uint32_t kAddA0 = 0x00a50533;  // add a0, a0, a0: uses the previous read's result
const uint32_t kRet = 0x00008067;
const uint32_t kCallRa = 0x000000ef;     // jal ra, 0
const uint32_t kJumpPlus8 = 0x0080006f;  // jal zero, +8
uint32_t bne_a0_zero(int32_t offset) {
    const uint32_t imm = static_cast<uint32_t>(offset);
    return ((imm >> 12) & 1) << 31 | ((imm >> 5) & 0x3F) << 25 | 10 << 15 | 1 << 12 | ((imm >> 1) & 0xF) << 8 |
           ((imm >> 11) & 1) << 7 | 0x63;
}

// Runs the checker on `words` as one function at address 0; returns the addresses of the reported instructions.
std::set<uint64_t> reported_victims(const std::vector<uint32_t>& words) {
    std::vector<Insn> insns;
    insns.reserve(words.size());
    for (size_t i = 0; i < words.size(); ++i) {
        insns.push_back({4 * i, words[i], false, fmt::format("i{}", i)});
    }
    Report report;
    check_group("synthetic", "f", insns, {0}, report);
    std::set<uint64_t> victims;
    for (const auto& v : report.violations) {
        const auto arrow = v.find(" -> 0x");
        EXPECT_NE(arrow, std::string::npos) << v;
        if (arrow != std::string::npos) {
            victims.insert(std::stoull(v.substr(arrow + 4), nullptr, 16));
        }
    }
    return victims;
}

// Pins the checker to the rules above in both directions, with no device or compiler. Each case names the
// instruction indexes that must be reported, and nothing else may be.
TEST(RoccSeparatorChecker, NarrowRuleAihwe6506) {
    struct Case {
        const char* name;
        std::vector<uint32_t> words;
        std::set<uint64_t> victims;  // instruction indexes
    };
    const std::vector<Case> cases = {
        // Reported.
        {"peek at entry", {ag_peek_src(0)}, {0}},
        {"cmdbuf read, peek at entry", {kCmdbufRead, ag_peek_src(0)}, {1}},
        {"push other generator, peek at entry", {ag_push_src(1), ag_peek_src(0)}, {1}},
        {"nop, peek, peek", {kRoccNop, ag_peek_src(0), ag_peek_src(0)}, {2}},
        {"nop, peek, peek other generator", {kRoccNop, ag_peek_src(0), ag_peek_src(1)}, {2}},
        {"nop, rd_reg, cmdbuf read, pop_x", {kRoccNop, ag_rd_reg(0, 3), kCmdbufRead, ag_pop_x_dest(0)}, {3}},
        {"nop, peek, result used, pop_x", {kRoccNop, ag_peek_src(0), kAddA0, ag_pop_x_dest(0)}, {3}},
        {"nop, wr_reg, peek", {kRoccNop, ag_wr_reg(0, 3), ag_peek_src(0)}, {2}},
        {"nop, wr_reg other generator, peek", {kRoccNop, ag_wr_reg(1, 3), ag_peek_src(0)}, {2}},
        {"nop, reset other generator, peek", {kRoccNop, ag_reset(1), ag_peek_src(0)}, {2}},
        {"nop, reset_counters, peek", {kRoccNop, ag_reset_counters(0), ag_peek_src(0)}, {2}},
        {"nop, wr_reg, cmdbuf read, push other generator, peek",
         {kRoccNop, ag_wr_reg(0, 3), kCmdbufRead, ag_push_src(1), ag_peek_src(0), kRoccNop, kRet},
         {4}},
        {"call, peek", {kCallRa, ag_peek_src(0)}, {1}},
        {"call, push, peek other generator", {kCallRa, ag_push_src(0), ag_peek_src(1), kRoccNop, kRet}, {2}},
        {"join: wr_reg on one path, issue on the other, then peek",
         {kRoccNop, bne_a0_zero(12), ag_wr_reg(0, 3), kJumpPlus8, kCmdbufIssue, ag_peek_src(0)},
         {5}},
        {"loop: issue, peek, back edge", {kRoccNop, kCmdbufIssue, ag_peek_src(0), bne_a0_zero(-8), kRet}, {2}},
        {"push, wr_reg same generator", {ag_push_src(0), ag_wr_reg(0, 3)}, {1}},
        {"push, issue, push same generator", {ag_push_src(0), kCmdbufIssue, ag_push_src(0)}, {2}},
        {"push, ret", {ag_push_src(0), kRet}, {1}},
        {"push, call", {ag_push_src(0), kCallRa}, {1}},
        {"loop: push, issue, back edge", {ag_push_src(0), kCmdbufIssue, bne_a0_zero(-8), kRoccNop, kRet}, {0}},
        // A value-returning instruction of another RoCC unit, then an address generator read.
        {"nop, cmdbuf read, peek", {kRoccNop, kCmdbufRead, ag_peek_src(0)}, {2}},
        {"nop, cmdbuf read, cmdbuf read, peek", {kRoccNop, kCmdbufRead, kCmdbufRead, ag_peek_src(0)}, {3}},
        {"nop, get_vc_space, peek", {kRoccNop, kGetVcSpace, ag_peek_src(0)}, {2}},
        {"nop, simple cmdbuf read, peek", {kRoccNop, kSimpleCmdbufRead, ag_peek_src(0)}, {2}},
        {"nop, MISC read, peek", {kRoccNop, kLlkRead, ag_peek_src(0)}, {2}},
        {"join: issue on one path, cmdbuf read on the other, then peek",
         {kRoccNop, bne_a0_zero(12), kCmdbufIssue, kJumpPlus8, kCmdbufRead, ag_peek_src(0)},
         {5}},
        // Not reported.
        {"nop, peek, nop, peek", {kRoccNop, ag_peek_src(0), kRoccNop, ag_peek_src(0)}, {}},
        {"nop, peek, wr_reg", {kRoccNop, ag_peek_src(0), ag_wr_reg(0, 3)}, {}},
        {"nop, peek, reset", {kRoccNop, ag_peek_src(0), ag_reset(0)}, {}},
        {"nop, issue, rd_reg", {kRoccNop, kCmdbufIssue, ag_rd_reg(1, 5)}, {}},
        {"nop, cmdbuf write, peek", {kRoccNop, kCmdbufWrite, ag_peek_src(0)}, {}},
        {"nop, cmdbuf read, nop, peek", {kRoccNop, kCmdbufRead, kRoccNop, ag_peek_src(0)}, {}},
        {"nop, push 1, pop 0", {kRoccNop, ag_push_src(1), ag_pop_x_dest(0), kRoccNop, kRet}, {}},
        {"nop, push_pop_x 1, peek 0", {kRoccNop, ag_push_src_pop_x(1), ag_peek_src(0), kRoccNop, kRet}, {}},
        {"nop, push 0, peek 1", {kRoccNop, ag_push_src(0), ag_peek_src(1), kRoccNop, kRet}, {}},
        {"nop, push 0, nop, push 1, pop 0",
         {kRoccNop, ag_push_src(0), kRoccNop, ag_push_src(1), ag_pop_x_dest(0), kRoccNop, kRet},
         {}},
        {"nop, cmdbuf read, push, nop, ret", {kRoccNop, kCmdbufRead, ag_push_src(0), kRoccNop, kRet}, {}},
        {"push, push other generator, nop, ret", {ag_push_src(0), ag_push_src(1), kRoccNop, kRet}, {}},
        {"push, issue, nop, ret", {ag_push_src(0), kCmdbufIssue, kRoccNop, kRet}, {}},
        {"call, wr_reg", {kCallRa, ag_wr_reg(0, 3)}, {}},
        {"call, nop, peek", {kCallRa, kRoccNop, ag_peek_src(0)}, {}},
        {"peek, call", {kRoccNop, ag_peek_src(0), kCallRa}, {}},
        {"write, reset, push at entry", {ag_wr_reg(0, 3), ag_reset(1), ag_push_src(1), kRoccNop, kRet}, {}},
        {"loop: peek, nop, back edge", {kRoccNop, ag_peek_src(0), kRoccNop, bne_a0_zero(-8), kRet}, {}},
        {"loop with a nop at its head", {kRoccNop, ag_push_src(0), kCmdbufIssue, bne_a0_zero(-12), kRoccNop, kRet}, {}},
    };
    for (const auto& c : cases) {
        std::set<uint64_t> expected;
        for (uint64_t i : c.victims) {
            expected.insert(4 * i);
        }
        EXPECT_EQ(reported_victims(c.words), expected) << c.name;
    }
}

}  // namespace tt::tt_metal::rocc_separator
