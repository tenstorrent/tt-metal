// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <source_location>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "tt_metal/fabric/fabric_router_builder.hpp"

namespace tt::tt_fabric::manifest {

// The input that decides whether the builder feeds a gated argument, and whether it is on for the ERISC being read.
struct ArgGate {
    std::string_view name;
    bool on = false;
};

// Reads a router's kernel inputs by name, and claims each input it reads. Once describe_router has read what it
// uses, fail_on_unclaimed fails for every compile-time argument and define the router was fed that nothing read and
// k_unrecorded_compile_time_args or k_unrecorded_defines doesn't list (fabric_manifest_fields.hpp). A read fails when
// the arg is missing, or when the ERISCs it reads from were given different values. The error names the code that read
// it.
//
// Channels are indexed flat across VCs, as RouterVcShape::flat_sender_id and flat_receiver_id number them.
class RouterArgs {
public:
    explicit RouterArgs(std::span<const KernelInputs> kernel_inputs_by_erisc);

    // An arg every ERISC was given, with the same value.
    uint32_t read_router_arg(std::string_view name, std::source_location reader = std::source_location::current());
    uint32_t read_erisc_arg(
        uint32_t erisc, std::string_view name, std::source_location reader = std::source_location::current());
    // An arg the kernel reads only when fed (has_named_ct_arg, NAMED_CT_ARG_OR): its value when fed, and empty when
    // not. Use it only where the kernel's own read is optional; otherwise a missing arg is a host bug, which
    // read_erisc_arg and read_gated_erisc_arg catch.
    std::optional<uint32_t> read_optional_erisc_arg(
        uint32_t erisc, std::string_view name, std::source_location reader = std::source_location::current());
    // An arg the builder feeds only when `gate` is on: its value then, and empty when the gate is off. Fails when the
    // gate is on and the ERISC wasn't given it, or off and it was.
    std::optional<uint32_t> read_gated_erisc_arg(
        uint32_t erisc,
        std::string_view name,
        const ArgGate& gate,
        std::source_location reader = std::source_location::current());

    // The ERISCs the builder assigned a channel to (IS_SENDER_CHANNEL_<i>_SERVICED, IS_RECEIVER_CHANNEL_<i>_SERVICED).
    std::vector<uint32_t> find_eriscs_servicing_sender(
        uint32_t sender_index, std::source_location reader = std::source_location::current());
    std::vector<uint32_t> find_eriscs_servicing_receiver(
        uint32_t receiver_index, std::source_location reader = std::source_location::current());

    tt::tt_metal::NOC read_erisc_noc(uint32_t erisc) const;
    // Gives ERISC `erisc`'s runtime argument values their labels (parse_runtime_args), and claims those in `padding`,
    // which belong to no part of the router. Runtime arguments are read by label once labelled.
    void label_runtime_args(
        uint32_t erisc,
        std::vector<std::pair<std::string, uint32_t>> labelled_words,
        const std::vector<std::string>& padding = {});
    // The runtime argument value labelled `label` on ERISC `erisc`.
    uint32_t read_runtime_arg(
        uint32_t erisc, std::string_view label, std::source_location reader = std::source_location::current());

    // Whether the router was built with `name` defined. Fails when ERISCs differ.
    bool has_define(std::string_view name, std::source_location reader = std::source_location::current());
    uint32_t num_eriscs() const;
    std::span<const KernelInputs> get_kernel_inputs_by_erisc() const { return kernel_inputs_by_erisc_; }

    // Claims `name` on every ERISC fed it, without reading it: an argument the builder feeds for a channel, VC or edge
    // the router doesn't have, since it feeds them up to the fabric's maximum counts.
    void claim_padding(std::string_view name);
    // The same for a runtime argument word, by its label.
    void claim_runtime_padding(std::string_view label);

    // Fails, naming each one, for every compile-time argument, define and runtime argument word fed to the router that
    // nothing read and the unrecorded lists don't name, or that something read though the unrecorded lists name it.
    // Fails too for an ERISC given runtime arguments that weren't labelled.
    void fail_on_unclaimed() const;

private:
    uint32_t read_arg_shared_by(
        const std::vector<uint32_t>& eriscs, std::string_view name, std::source_location reader);
    std::vector<uint32_t> find_eriscs_with_flag(std::string_view flag_name, std::source_location reader);
    void check_erisc(uint32_t erisc, std::string_view name, std::source_location reader) const;

    std::span<const KernelInputs> kernel_inputs_by_erisc_;
    std::vector<uint32_t> all_eriscs_;
    // The compile-time arguments and defines read so far, per ERISC.
    std::vector<std::set<std::string, std::less<>>> claimed_args_by_erisc_;
    std::vector<std::set<std::string, std::less<>>> claimed_defines_by_erisc_;
    // Each ERISC's runtime argument words by label, once labelled, and the labels read so far.
    std::vector<std::optional<std::map<std::string, uint32_t, std::less<>>>> runtime_args_by_erisc_;
    std::vector<std::set<std::string, std::less<>>> claimed_runtime_args_by_erisc_;
};

}  // namespace tt::tt_fabric::manifest
