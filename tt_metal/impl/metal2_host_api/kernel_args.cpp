// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/workload/run_args/kernel_args.hpp>

#include <algorithm>
#include <limits>
#include <utility>

#include <tt_stl/assert.hpp>

namespace tt::tt_metal {

// ============================================================================
// ArgLayout
// ============================================================================

ArgLayout::Section ArgLayout::lay_out_section(
    const Group<std::string>& scalar_names,
    const Group<ArgType>& scalar_types,
    const Group<KernelSpec::RuntimeArgSchema::ArrayArgDecl>& arrays) {
    TT_FATAL(
        scalar_types.empty() || scalar_types.size() == scalar_names.size(),
        "A runtime arg schema lists {} types for {} scalar args; give one type per scalar, or none for all U32.",
        scalar_types.size(),
        scalar_names.size());
    Section section;
    section.covered = true;
    section.args.reserve(scalar_names.size() + arrays.size());
    uint32_t word = 0;
    for (std::size_t i = 0; i < scalar_names.size(); ++i) {
        const ArgType type = scalar_types.empty() ? ArgType::U32 : scalar_types[i];
        const uint32_t words = arg_type_words(type);
        section.args.push_back(Arg{.name = scalar_names[i], .type = type, .word_offset = word, .words = words});
        word += words;
    }
    for (const auto& array : arrays) {
        section.args.push_back(
            Arg{.name = array.name, .type = ArgType::U32, .word_offset = word, .words = array.size, .is_array = true});
        word += array.size;
    }
    section.words = word;
    return section;
}

ArgLayout ArgLayout::from_schema(const KernelSpec::RuntimeArgSchema& schema) {
    ArgLayout layout;
    layout.per_node_ = lay_out_section(schema.runtime_arg_names, schema.runtime_arg_types, schema.runtime_array_args);
    layout.common_ = lay_out_section(
        schema.common_runtime_arg_names, schema.common_runtime_arg_types, schema.common_runtime_array_args);
    return layout;
}

ArgLayout ArgLayout::per_node_only(const KernelSpec::RuntimeArgSchema& schema) {
    ArgLayout layout = from_schema(schema);
    layout.common_ = Section{};
    return layout;
}

ArgLayout ArgLayout::common_only(const KernelSpec::RuntimeArgSchema& schema) {
    ArgLayout layout = from_schema(schema);
    layout.per_node_ = Section{};
    return layout;
}

const ArgLayout::Arg& ArgLayout::find_scalar(
    const Section& section, std::string_view name, ArgType type, const char* kind) {
    const auto it = std::find_if(
        section.args.begin(), section.args.end(), [&](const Arg& a) { return !a.is_array && a.name == name; });
    TT_FATAL(it != section.args.end(), "No {} arg '{}' in this layout.", kind, name);
    TT_FATAL(
        it->type == type,
        "The {} arg '{}' is declared {}, but is used as {}.",
        kind,
        name,
        arg_type_name(it->type),
        arg_type_name(type));
    return *it;
}

const ArgLayout::Arg& ArgLayout::find_array(const Section& section, std::string_view name, const char* kind) {
    const auto it = std::find_if(
        section.args.begin(), section.args.end(), [&](const Arg& a) { return a.is_array && a.name == name; });
    TT_FATAL(it != section.args.end(), "No {} array arg '{}' in this layout.", kind, name);
    return *it;
}

RtaArrayId ArgLayout::rta_array(std::string_view name) const {
    const Arg& arg = find_array(per_node_, name, "runtime");
    return RtaArrayId{.word_offset = arg.word_offset, .size = arg.words};
}

CrtaArrayId ArgLayout::crta_array(std::string_view name) const {
    const Arg& arg = find_array(common_, name, "common runtime");
    return CrtaArrayId{.word_offset = arg.word_offset, .size = arg.words};
}

std::string_view ArgLayout::name_at(const Section& section, uint32_t word) {
    for (const Arg& arg : section.args) {
        if (word >= arg.word_offset && word < arg.word_offset + arg.words) {
            return arg.name;
        }
    }
    return "<unknown>";
}

// ============================================================================
// KernelArgs
// ============================================================================

KernelArgs::KernelArgs(std::shared_ptr<const ArgLayout> layout, const NodeRangeSet& nodes) :
    layout_(std::move(layout)) {
    TT_FATAL(layout_ != nullptr, "KernelArgs needs an ArgLayout.");
    rta_width_ = layout_->per_node().words;
    crta_width_ = layout_->common().words;

    nodes_ = node_range_to_nodes(nodes, std::nullopt, /*row_wise=*/true);
    if (!nodes_.empty()) {
        uint32_t min_x = std::numeric_limits<uint32_t>::max();
        uint32_t min_y = std::numeric_limits<uint32_t>::max();
        uint32_t max_x = 0;
        uint32_t max_y = 0;
        for (const auto& n : nodes_) {
            min_x = std::min<uint32_t>(min_x, n.x);
            min_y = std::min<uint32_t>(min_y, n.y);
            max_x = std::max<uint32_t>(max_x, n.x);
            max_y = std::max<uint32_t>(max_y, n.y);
        }
        origin_ = CoreCoord{min_x, min_y};
        bbox_width_ = max_x - min_x + 1;
        bbox_height_ = max_y - min_y + 1;
        index_table_.assign(static_cast<std::size_t>(bbox_width_) * bbox_height_, -1);
        for (std::size_t i = 0; i < nodes_.size(); ++i) {
            const auto& n = nodes_[i];
            index_table_[((n.y - min_y) * bbox_width_) + (n.x - min_x)] = static_cast<int32_t>(i);
        }
    }
    rta_words_.assign(nodes_.size() * rta_width_, 0u);
    rta_written_.assign(nodes_.size() * rta_width_, 0u);
    rta_dirty_.assign(nodes_.size(), 0u);
    crta_words_.assign(crta_width_, 0u);
    crta_written_.assign(crta_width_, 0u);
}

NodeIndex KernelArgs::index_of(const NodeCoord& node) const {
    const bool in_box = node.x >= origin_.x && node.y >= origin_.y && node.x - origin_.x < bbox_width_ &&
                        node.y - origin_.y < bbox_height_;
    const int32_t index = in_box ? index_table_[((node.y - origin_.y) * bbox_width_) + (node.x - origin_.x)] : -1;
    TT_FATAL(index >= 0, "Node {} is not one of this KernelArgs' nodes.", node.str());
    return NodeIndex{static_cast<uint32_t>(index)};
}

void KernelArgs::set(NodeIndex node, RtaArrayId id, std::span<const uint32_t> values) {
    TT_FATAL(values.size() == id.size, "Array arg takes {} elements, but {} were given.", id.size, values.size());
    uint32_t* buffer = rta_words_.data() + (static_cast<std::size_t>(node.value) * rta_width_);
    std::copy(values.begin(), values.end(), buffer + id.word_offset);
    mark_rta(node, id.word_offset, id.size);
}

void KernelArgs::set(CrtaArrayId id, std::span<const uint32_t> values) {
    TT_FATAL(values.size() == id.size, "Array arg takes {} elements, but {} were given.", id.size, values.size());
    std::copy(values.begin(), values.end(), crta_words_.data() + id.word_offset);
    mark_crta(id.word_offset, id.size);
}

void KernelArgs::clear_dirty() {
    std::fill(rta_dirty_.begin(), rta_dirty_.end(), 0u);
    crta_dirty_ = false;
}

std::optional<uint32_t> KernelArgs::first_unwritten_rta_word(NodeIndex node) const {
    const uint8_t* written = rta_written_.data() + (static_cast<std::size_t>(node.value) * rta_width_);
    for (uint32_t w = 0; w < rta_width_; ++w) {
        if (written[w] == 0) {
            return w;
        }
    }
    return std::nullopt;
}

std::optional<uint32_t> KernelArgs::first_unwritten_crta_word() const {
    for (uint32_t w = 0; w < crta_width_; ++w) {
        if (crta_written_[w] == 0) {
            return w;
        }
    }
    return std::nullopt;
}

}  // namespace tt::tt_metal
