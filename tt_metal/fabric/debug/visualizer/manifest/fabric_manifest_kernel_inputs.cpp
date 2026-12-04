// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_kernel_inputs.hpp"

#include <filesystem>
#include <map>
#include <numeric>
#include <string>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <tt_stl/assert.hpp>

#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_fields.hpp"

namespace tt::tt_fabric::manifest {

namespace {

std::string describe_reader(const std::source_location& reader) {
    return fmt::format("{}:{}", std::filesystem::path(reader.file_name()).filename().string(), reader.line());
}

}  // namespace

RouterArgs::RouterArgs(std::span<const KernelInputs> kernel_inputs_by_erisc) :
    kernel_inputs_by_erisc_(kernel_inputs_by_erisc),
    all_eriscs_(kernel_inputs_by_erisc.size()),
    claimed_args_by_erisc_(kernel_inputs_by_erisc.size()),
    claimed_defines_by_erisc_(kernel_inputs_by_erisc.size()),
    runtime_args_by_erisc_(kernel_inputs_by_erisc.size()),
    claimed_runtime_args_by_erisc_(kernel_inputs_by_erisc.size()) {
    TT_FATAL(!kernel_inputs_by_erisc_.empty(), "Fabric manifest: a router has no kernel inputs to read");
    std::iota(all_eriscs_.begin(), all_eriscs_.end(), 0);
}

uint32_t RouterArgs::num_eriscs() const { return static_cast<uint32_t>(kernel_inputs_by_erisc_.size()); }

void RouterArgs::check_erisc(uint32_t erisc, std::string_view name, std::source_location reader) const {
    TT_FATAL(
        erisc < num_eriscs(),
        "Fabric manifest: {} reads {} from ERISC{}, but the router has {} ERISCs",
        describe_reader(reader),
        name,
        erisc,
        num_eriscs());
}

uint32_t RouterArgs::read_erisc_arg(uint32_t erisc, std::string_view name, std::source_location reader) {
    check_erisc(erisc, name, reader);
    const auto& named_args = kernel_inputs_by_erisc_[erisc].named_compile_args;
    const auto arg = named_args.find(std::string(name));
    TT_FATAL(
        arg != named_args.end(),
        "Fabric manifest: {} reads {}, but ERISC{} wasn't given it",
        describe_reader(reader),
        name,
        erisc);
    claimed_args_by_erisc_[erisc].emplace(name);
    return arg->second;
}

std::optional<uint32_t> RouterArgs::read_optional_erisc_arg(
    uint32_t erisc, std::string_view name, std::source_location reader) {
    check_erisc(erisc, name, reader);
    const auto& named_args = kernel_inputs_by_erisc_[erisc].named_compile_args;
    const auto arg = named_args.find(std::string(name));
    if (arg == named_args.end()) {
        return std::nullopt;
    }
    claimed_args_by_erisc_[erisc].emplace(name);
    return arg->second;
}

std::optional<uint32_t> RouterArgs::read_gated_erisc_arg(
    uint32_t erisc, std::string_view name, const ArgGate& gate, std::source_location reader) {
    check_erisc(erisc, name, reader);
    const auto& named_args = kernel_inputs_by_erisc_[erisc].named_compile_args;
    const auto arg = named_args.find(std::string(name));
    const bool fed = arg != named_args.end();
    TT_FATAL(
        fed == gate.on,
        "Fabric manifest: {} reads {}, which the builder feeds only when {} is on, but on ERISC{} {} is {} and {} {} "
        "fed",
        describe_reader(reader),
        name,
        gate.name,
        erisc,
        gate.name,
        gate.on ? "on" : "off",
        name,
        fed ? "is" : "isn't");
    if (!fed) {
        return std::nullopt;
    }
    claimed_args_by_erisc_[erisc].emplace(name);
    return arg->second;
}

// Reads `name` from each of `eriscs`, which must all have the same value.
uint32_t RouterArgs::read_arg_shared_by(
    const std::vector<uint32_t>& eriscs, std::string_view name, std::source_location reader) {
    const uint32_t value = read_erisc_arg(eriscs.front(), name, reader);
    for (const uint32_t erisc : eriscs) {
        const uint32_t erisc_value = read_erisc_arg(erisc, name, reader);
        TT_FATAL(
            erisc_value == value,
            "Fabric manifest: {} reads {} as one value, but ERISC{} has {} and ERISC{} has {}",
            describe_reader(reader),
            name,
            eriscs.front(),
            value,
            erisc,
            erisc_value);
    }
    return value;
}

uint32_t RouterArgs::read_router_arg(std::string_view name, std::source_location reader) {
    return read_arg_shared_by(all_eriscs_, name, reader);
}

std::vector<uint32_t> RouterArgs::find_eriscs_with_flag(std::string_view flag_name, std::source_location reader) {
    std::vector<uint32_t> eriscs;
    for (const uint32_t erisc : all_eriscs_) {
        if (read_erisc_arg(erisc, flag_name, reader) != 0) {
            eriscs.push_back(erisc);
        }
    }
    return eriscs;
}

std::vector<uint32_t> RouterArgs::find_eriscs_servicing_sender(uint32_t sender_index, std::source_location reader) {
    return find_eriscs_with_flag(fmt::format("IS_SENDER_CHANNEL_{}_SERVICED", sender_index), reader);
}

std::vector<uint32_t> RouterArgs::find_eriscs_servicing_receiver(uint32_t receiver_index, std::source_location reader) {
    return find_eriscs_with_flag(fmt::format("IS_RECEIVER_CHANNEL_{}_SERVICED", receiver_index), reader);
}

tt::tt_metal::NOC RouterArgs::read_erisc_noc(uint32_t erisc) const {
    TT_FATAL(
        erisc < num_eriscs(),
        "Fabric manifest: reads ERISC{}'s NoC, but the router has {} ERISCs",
        erisc,
        num_eriscs());
    return kernel_inputs_by_erisc_[erisc].noc;
}

void RouterArgs::label_runtime_args(
    uint32_t erisc,
    std::vector<std::pair<std::string, uint32_t>> labelled_words,
    const std::vector<std::string>& padding) {
    TT_FATAL(
        erisc < num_eriscs(),
        "Fabric manifest: labels ERISC{}'s runtime args, but the router has {} ERISCs",
        erisc,
        num_eriscs());
    TT_FATAL(
        !runtime_args_by_erisc_[erisc].has_value(),
        "Fabric manifest: ERISC{}'s runtime args are labelled twice",
        erisc);
    auto& by_label = runtime_args_by_erisc_[erisc].emplace();
    for (auto& [label, word] : labelled_words) {
        const auto [it, inserted] = by_label.emplace(std::move(label), word);
        TT_FATAL(inserted, "Fabric manifest: two of ERISC{}'s runtime args are labelled {}", erisc, it->first);
    }
    for (const std::string& label : padding) {
        TT_FATAL(
            by_label.contains(label),
            "Fabric manifest: ERISC{}'s runtime arg {} is padding, but no value has that label",
            erisc,
            label);
        claimed_runtime_args_by_erisc_[erisc].emplace(label);
    }
}

uint32_t RouterArgs::read_runtime_arg(uint32_t erisc, std::string_view label, std::source_location reader) {
    check_erisc(erisc, label, reader);
    TT_FATAL(
        runtime_args_by_erisc_[erisc].has_value(),
        "Fabric manifest: {} reads runtime arg {} from ERISC{}, whose runtime args aren't labelled yet",
        describe_reader(reader),
        label,
        erisc);
    const auto& by_label = *runtime_args_by_erisc_[erisc];
    const auto word = by_label.find(label);
    TT_FATAL(
        word != by_label.end(),
        "Fabric manifest: {} reads runtime arg {}, which the kernel doesn't read on ERISC{} (parse_runtime_args)",
        describe_reader(reader),
        label,
        erisc);
    claimed_runtime_args_by_erisc_[erisc].emplace(label);
    return word->second;
}

bool RouterArgs::has_define(std::string_view name, std::source_location reader) {
    const std::string define(name);
    const bool defined = kernel_inputs_by_erisc_.front().defines.contains(define);
    for (const uint32_t erisc : all_eriscs_) {
        TT_FATAL(
            kernel_inputs_by_erisc_[erisc].defines.contains(define) == defined,
            "Fabric manifest: {} checks the define {}, but ERISC0 {} it and ERISC{} {}",
            describe_reader(reader),
            name,
            defined ? "has" : "doesn't have",
            erisc,
            defined ? "doesn't" : "does");
        if (defined) {
            claimed_defines_by_erisc_[erisc].emplace(name);
        }
    }
    return defined;
}

void RouterArgs::claim_padding(std::string_view name) {
    for (const uint32_t erisc : all_eriscs_) {
        if (kernel_inputs_by_erisc_[erisc].named_compile_args.contains(std::string(name))) {
            claimed_args_by_erisc_[erisc].emplace(name);
        }
    }
}

void RouterArgs::claim_runtime_padding(std::string_view label) {
    for (const uint32_t erisc : all_eriscs_) {
        if (runtime_args_by_erisc_[erisc].has_value() && runtime_args_by_erisc_[erisc]->contains(label)) {
            claimed_runtime_args_by_erisc_[erisc].emplace(label);
        }
    }
}

void RouterArgs::fail_on_unclaimed() const {
    // Each offending input's description, and the ERISCs it was fed to.
    std::map<std::string, std::vector<uint32_t>> unread;
    std::map<std::string, std::vector<uint32_t>> read_though_unrecorded;
    const auto account = [&](std::string description, bool claimed, bool unrecorded, uint32_t erisc) {
        if (!claimed && !unrecorded) {
            unread[std::move(description)].push_back(erisc);
        } else if (claimed && unrecorded) {
            read_though_unrecorded[std::move(description)].push_back(erisc);
        }
    };
    for (const uint32_t erisc : all_eriscs_) {
        const KernelInputs& inputs = kernel_inputs_by_erisc_[erisc];
        for (const auto& [name, value] : inputs.named_compile_args) {
            account(
                fmt::format("argument {} = {}", name, value),
                claimed_args_by_erisc_[erisc].contains(name),
                is_unrecorded_arg(name),
                erisc);
        }
        for (const auto& [name, value] : inputs.defines) {
            account(
                fmt::format("define {}", name),
                claimed_defines_by_erisc_[erisc].contains(name),
                is_unrecorded_define(name),
                erisc);
        }
        TT_FATAL(
            inputs.runtime_args.empty() || runtime_args_by_erisc_[erisc].has_value(),
            "Fabric manifest: ERISC{} was given {} runtime args, which describe_router didn't label "
            "(parse_runtime_args)",
            erisc,
            inputs.runtime_args.size());
        if (runtime_args_by_erisc_[erisc].has_value()) {
            for (const auto& [label, word] : *runtime_args_by_erisc_[erisc]) {
                account(
                    fmt::format("runtime argument {} = {}", label, word),
                    claimed_runtime_args_by_erisc_[erisc].contains(label),
                    is_unrecorded_runtime_arg(label),
                    erisc);
            }
        }
    }
    if (unread.empty() && read_though_unrecorded.empty()) {
        return;
    }
    std::string lines;
    const auto append = [&](const auto& inputs, std::string_view problem) {
        for (const auto& [description, eriscs] : inputs) {
            lines += fmt::format("\n  {}, fed to ERISC {}: {}", description, fmt::join(eriscs, ", "), problem);
        }
    };
    append(
        unread,
        "the manifest doesn't read it; add a source table entry or read it in describe_router, or add it to "
        "k_unrecorded_compile_time_args, k_unrecorded_defines or k_unrecorded_runtime_args with a reason");
    append(read_though_unrecorded, "the manifest reads it, so take it off the unrecorded lists");
    TT_THROW(
        "Fabric manifest: the router's kernel inputs don't match what the manifest reads "
        "(fabric_manifest_fields.hpp):{}",
        lines);
}

}  // namespace tt::tt_fabric::manifest
