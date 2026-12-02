// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include <tt-metalium/vocabulary/node_coord.hpp>
#include <tt-metalium/workload/specification/arg_type.hpp>
#include <tt-metalium/workload/specification/kernel_spec.hpp>
#include <tt_stl/assert.hpp>

namespace tt::tt_metal {

// ============================================================================
//  Typed arg buffers (PROTOTYPE)
// ============================================================================
//
// A kernel's named runtime args live in one arg buffer per node (the per-node section) and one common
// arg buffer (the common section), each laid out word for word as the kernel reads it. ArgLayout says
// where each named arg sits; arg IDs are typed offsets into an arg buffer; KernelArgs holds the
// buffers and is written through IDs:
//
//   const auto layout = std::make_shared<const ArgLayout>(ArgLayout::from_schema(spec.runtime_arg_schema));
//   const auto num_pages = layout->rta<uint32_t>("num_pages");   // resolved once
//   KernelArgs args(layout, nodes);
//   for (const auto& core : cores) {
//       args.set(core, num_pages, n);                             // a store at a fixed offset
//   }
//   kernel_run_args.args = std::move(args);
//
// Program::set_program_run_args / update_program_run_args copy each node's arg buffer into the
// kernel's dispatch buffer with one memcpy. See ArgSchema (arg_schema.hpp) for compile-time IDs.
// ============================================================================

// Typed handles to one named arg: its offset, in words, in the arg buffer of its section.
template <typename T>
struct RtaId {
    static_assert(is_arg_type_v<T>, "Unsupported argument type");
    uint32_t word_offset = 0;
};
template <typename T>
struct CrtaId {
    static_assert(is_arg_type_v<T>, "Unsupported argument type");
    uint32_t word_offset = 0;
};
// Array args (uint32_t elements).
struct RtaArrayId {
    uint32_t word_offset = 0;
    uint32_t size = 0;
};
struct CrtaArrayId {
    uint32_t word_offset = 0;
    uint32_t size = 0;
};

// Where each named arg of a kernel sits in its arg buffers. Built once per kernel, from its schema.
class ArgLayout {
public:
    struct Arg {
        std::string name;
        ArgType type = ArgType::U32;
        uint32_t word_offset = 0;
        uint32_t words = 1;  // words the arg takes
        bool is_array = false;
    };
    struct Section {
        // Whether this layout covers the section. A layout may cover only the per-node section, so that
        // a kernel can set its common args by name (or vice versa).
        bool covered = false;
        std::vector<Arg> args;  // scalars in schema order, then arrays in schema order
        uint32_t words = 0;     // size of the section's arg buffer
    };

    // Lays out one section: the scalars in order (each takes arg_type_words(type) words), then the
    // arrays in order (one word per element). This is the single placement used by kernel codegen
    // (kernel_args_generated.h), program lowering and the host.
    static Section lay_out_section(
        const Group<std::string>& scalar_names,
        const Group<ArgType>& scalar_types,  // empty = all U32
        const Group<KernelSpec::RuntimeArgSchema::ArrayArgDecl>& arrays);

    // Both sections of a kernel's schema.
    static ArgLayout from_schema(const KernelSpec::RuntimeArgSchema& schema);
    // Only one section; the other is left to the name-keyed path.
    static ArgLayout per_node_only(const KernelSpec::RuntimeArgSchema& schema);
    static ArgLayout common_only(const KernelSpec::RuntimeArgSchema& schema);

    const Section& per_node() const { return per_node_; }
    const Section& common() const { return common_; }

    // Name -> ID. Fails if the name is not in the section or its declared type is not T.
    template <typename T>
    RtaId<T> rta(std::string_view name) const {
        return RtaId<T>{find_scalar(per_node_, name, arg_type_of<T>(), "runtime").word_offset};
    }
    template <typename T>
    CrtaId<T> crta(std::string_view name) const {
        return CrtaId<T>{find_scalar(common_, name, arg_type_of<T>(), "common runtime").word_offset};
    }
    RtaArrayId rta_array(std::string_view name) const;
    CrtaArrayId crta_array(std::string_view name) const;

    // The arg at a word of a section's arg buffer (for error messages).
    std::string_view per_node_name_at(uint32_t word) const { return name_at(per_node_, word); }
    std::string_view common_name_at(uint32_t word) const { return name_at(common_, word); }

private:
    static const Arg& find_scalar(const Section& section, std::string_view name, ArgType type, const char* kind);
    static const Arg& find_array(const Section& section, std::string_view name, const char* kind);
    static std::string_view name_at(const Section& section, uint32_t word);

    Section per_node_;
    Section common_;
};

// A node's position in a KernelArgs, for hot loops: resolve once with index_of, then set by index.
struct NodeIndex {
    uint32_t value = 0;
};

// The run-time args of one kernel: one arg buffer per node and one common arg buffer, written through
// arg IDs, in any order. Buffers start zeroed. Each node remembers whether it was written since the
// last clear_dirty(), and which words were ever written (for validation).
class KernelArgs {
public:
    // `nodes`: the nodes this KernelArgs holds arg buffers for (normally every node the kernel runs on).
    KernelArgs(std::shared_ptr<const ArgLayout> layout, const NodeRangeSet& nodes);

    const ArgLayout& layout() const { return *layout_; }
    const std::shared_ptr<const ArgLayout>& layout_ptr() const { return layout_; }

    // Nodes, in the order of their NodeIndex.
    std::size_t num_nodes() const { return nodes_.size(); }
    const NodeCoord& node(NodeIndex index) const { return nodes_[index.value]; }
    const std::vector<NodeCoord>& nodes() const { return nodes_; }
    // Fails if the node is not one of this KernelArgs' nodes. An array index, no hashing.
    NodeIndex index_of(const NodeCoord& node) const;

    // ---- Per-node args ----
    template <typename T>
    void set(NodeIndex node, RtaId<T> id, std::type_identity_t<T> value) {
        write(rta_words_.data() + (static_cast<std::size_t>(node.value) * rta_width_), id.word_offset, value);
        mark_rta(node, id.word_offset, arg_type_words(arg_type_of<T>()));
    }
    template <typename T>
    void set(const NodeCoord& node, RtaId<T> id, std::type_identity_t<T> value) {
        set(index_of(node), id, value);
    }
    void set(NodeIndex node, RtaArrayId id, std::span<const uint32_t> values);
    void set(const NodeCoord& node, RtaArrayId id, std::span<const uint32_t> values) {
        set(index_of(node), id, values);
    }

    // ---- Common args ----
    template <typename T>
    void set(CrtaId<T> id, std::type_identity_t<T> value) {
        write(crta_words_.data(), id.word_offset, value);
        mark_crta(id.word_offset, arg_type_words(arg_type_of<T>()));
    }
    void set(CrtaArrayId id, std::span<const uint32_t> values);

    // ---- Read side (used by Program to apply the args) ----
    std::span<const uint32_t> rta_words(NodeIndex node) const {
        return {rta_words_.data() + (static_cast<std::size_t>(node.value) * rta_width_), rta_width_};
    }
    std::span<const uint32_t> crta_words() const { return crta_words_; }
    bool rta_dirty(NodeIndex node) const { return rta_dirty_[node.value] != 0; }
    bool crta_dirty() const { return crta_dirty_; }
    void clear_dirty();
    // The first word of a node's (or the common) arg buffer never written, if any (for validation).
    std::optional<uint32_t> first_unwritten_rta_word(NodeIndex node) const;
    std::optional<uint32_t> first_unwritten_crta_word() const;

private:
    template <typename T>
    static void write(uint32_t* buffer, uint32_t word_offset, T value) {
        std::memcpy(buffer + word_offset, &value, sizeof(T));  // 8-byte types: low word first
    }
    void mark_rta(NodeIndex node, uint32_t word_offset, uint32_t words) {
        TT_ASSERT(word_offset + words <= rta_width_, "RtaId out of range for this KernelArgs' layout");
        rta_dirty_[node.value] = 1;
        uint8_t* written = rta_written_.data() + (static_cast<std::size_t>(node.value) * rta_width_);
        for (uint32_t w = 0; w < words; ++w) {
            written[word_offset + w] = 1;
        }
    }
    void mark_crta(uint32_t word_offset, uint32_t words) {
        TT_ASSERT(word_offset + words <= crta_width_, "CrtaId out of range for this KernelArgs' layout");
        crta_dirty_ = true;
        for (uint32_t w = 0; w < words; ++w) {
            crta_written_[word_offset + w] = 1;
        }
    }

    std::shared_ptr<const ArgLayout> layout_;
    uint32_t rta_width_ = 0;
    uint32_t crta_width_ = 0;

    std::vector<NodeCoord> nodes_;
    // (x, y) -> NodeIndex over the nodes' bounding box; -1 where there is no node.
    CoreCoord origin_{0, 0};
    uint32_t bbox_width_ = 0;
    uint32_t bbox_height_ = 0;
    std::vector<int32_t> index_table_;

    std::vector<uint32_t> rta_words_;   // num_nodes * rta_width_
    std::vector<uint8_t> rta_written_;  // num_nodes * rta_width_
    std::vector<uint8_t> rta_dirty_;    // num_nodes
    std::vector<uint32_t> crta_words_;
    std::vector<uint8_t> crta_written_;
    bool crta_dirty_ = false;
};

}  // namespace tt::tt_metal
