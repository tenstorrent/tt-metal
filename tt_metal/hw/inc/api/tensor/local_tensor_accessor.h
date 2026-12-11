// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <tuple>

#include "api/core_local_mem.h"
#include "api/dataflow/buf_rw_note.h"
#include "api/debug/assert.h"
#include "api/tensor/tensor_accessor_args.h"
#include "api/tensor/tensor_binding_token.h"
#include "internal/tensor/lta_layout.h"
#include "llk_assert.h"

// Forward declared from dataflow_api.h / compute/common.h
template <typename T>
T get_arg_val(int arg_idx);

// Forward declared from api/dataflow/noc.h, which defines it for DM kernels only.
template <typename T>
struct noc_traits_t;

/**
 * @brief A minimal accessor for a tensor's node-local L1 region.
 * LocalTensorAccessor is the local-only counterpart to TensorAccessor.
 * Unlike TensorAccessor, it can be used on both data movement and compute kernels.
 *
 * "Node-local L1 region" is the part of the tensor that lives in this node's SRAM.
 *  - For a sharded tensor, this is the local shard.
 *  - For an interleaved tensor (in SRAM/L1), this is the contiguous local memory region
 *    storing tensor data for this node (in physical layout-dictated order).
 *
 * To construct a LocalTensorAccessor:
 *  - Metal 2.0: use the token name your host code declared on the kernel's tensor binding
 *  - Legacy: construct from a raw L1 base address
 * @code
 *   // T is the element type of the local region, chosen by the kernel author.
 *   LocalTensorAccessor<T> a(tensor::my_host_declared_accessor_name); // Metal 2.0
 *   LocalTensorAccessor<T> b(l1_base_address);                        // legacy
 *   auto& elem = a[0];                                                // read or write
 * @endcode
 *
 * Notes:
 *  - LocalTensorAccessor replaces the legacy "pinned CB as L1 pointer" pattern.
 *  - The current API is deliberately minimal; more features will be added as use cases arise.
 *  - When the region's size is known at compile time, operator[], scoped_lock(), operand() and NoC transfers are
 *    bounds-checked against it with ASSERT (see api/debug/assert.h for when it's activated).
 *    The size is known for an L1 tensor bound through a Metal 2.0 token, unless its TensorParameter sets
 *    dynamic_tensor_shape. local_mem() is never bounds-checked.
 *
 * Template parameters:
 * @tparam T  Element type stored in the local region.
 */
template <typename T>
class LocalTensorAccessor {
public:
    // Construct from a Metal 2.0 binding token, from the host-declared accessor name.
    // (tensor::<accessor_name> constant is in the generated, auto-included kernel_bindings_generated.h.)
    // e.g.
    // LocalTensorAccessor<T> my_local_accessor(tensor::my_host_declared_accessor_name);
    //
    template <uint32_t CTA_OFFSET, uint32_t ADDR_CRTA_OFFSET>
    [[nodiscard]] explicit LocalTensorAccessor(
        tensor_accessor::TensorBindingToken<CTA_OFFSET, ADDR_CRTA_OFFSET> token) noexcept :
        // The region's L1 base address is stored in the CRTA at the token-supplied offset.
        // The region's size and page size are compile-time values of the token.
        LocalTensorAccessor(
            get_common_arg_val<uint32_t>(ADDR_CRTA_OFFSET / sizeof(uint32_t)),
            token.region_size_bytes_,
            tensor_accessor::TensorBindingToken<CTA_OFFSET, ADDR_CRTA_OFFSET>::args_t::AlignedPageSize) {
        // LocalTensorAccessor is legal only for tensors stored in L1 (SRAM) node-local memory.
        // Hard error if TensorBindingToken represents a DRAM tensor.
        static_assert(
            !tensor_accessor::TensorBindingToken<CTA_OFFSET, ADDR_CRTA_OFFSET>::args_t::is_dram,
            "LocalTensorAccessor requires an L1-resident tensor, but this binding token is for a DRAM "
            "tensor. A DRAM tensor has no node-local L1 region; use TensorAccessor instead.");
        // ADDR_CRTA_OFFSET is a byte offset; dividing recovers the word index
        static_assert(
            ADDR_CRTA_OFFSET % sizeof(uint32_t) == 0, "TensorBindingToken: ADDR_CRTA_OFFSET must be 4-byte aligned");
        // Op-to-op R/W inference: this hands the kernel the tensor's local memory (CPU loads/stores, LLK operands, raw
        // NoC addresses), none of which carries the binding. Note it as both read and written; the slot is the binding
        // id a TensorAccessor built from the same token uses.
        tt_buf_rw::note_read_write<ADDR_CRTA_OFFSET>();
#if defined(ENABLE_LLK_ASSERT)
        // Any runtime accessor fields follow the base-address word, as for a TensorAccessor built from the token.
        init_page_check<TensorAccessorArgs<CTA_OFFSET, ADDR_CRTA_OFFSET / sizeof(uint32_t) + 1>>(
            token.page_check_rta_offset_, tensor_accessor::detail::read_page_check_word(token));
#endif
    }

    // Construct from a Metal 2.0 per-node binding token.
    template <uint32_t CTA_OFFSET, uint32_t ADDR_RTA_OFFSET>
    [[nodiscard]] explicit LocalTensorAccessor(
        tensor_accessor::PerNodeTensorBindingToken<CTA_OFFSET, ADDR_RTA_OFFSET> token) noexcept :
        LocalTensorAccessor(
            get_arg_val<uint32_t>(ADDR_RTA_OFFSET / sizeof(uint32_t)),
            token.region_size_bytes_,
            tensor_accessor::PerNodeTensorBindingToken<CTA_OFFSET, ADDR_RTA_OFFSET>::args_t::AlignedPageSize) {
        static_assert(
            !tensor_accessor::PerNodeTensorBindingToken<CTA_OFFSET, ADDR_RTA_OFFSET>::args_t::is_dram,
            "LocalTensorAccessor requires an L1-resident tensor, but this binding token is for a DRAM "
            "tensor. A DRAM tensor has no node-local L1 region; use TensorAccessor instead.");
        static_assert(
            ADDR_RTA_OFFSET % sizeof(uint32_t) == 0,
            "PerNodeTensorBindingToken: ADDR_RTA_OFFSET must be 4-byte aligned");
        // Op-to-op R/W inference keys a binding by its one address, which a per-node tensor doesn't have.
        // The accesses can't be attributed, so give up on the kernel rather than miss one.
        tt_buf_rw::note_opaque();
#if defined(ENABLE_LLK_ASSERT)
        init_page_check<typename tensor_accessor::PerNodeTensorBindingToken<CTA_OFFSET, ADDR_RTA_OFFSET>::args_t>(
            token.page_check_rta_offset_, tensor_accessor::detail::read_page_check_word(token));
#endif
    }

    // Construct from the "binding not present" token.
    // Meant to be used with `get_token_if_present` to make the token-not-exist branch compile.
    // This will never be run in runtime & NullTensorBindingToken is not constructible.
    [[nodiscard]] explicit LocalTensorAccessor(const tensor_accessor::NullTensorBindingToken&) noexcept :
        LocalTensorAccessor(uint32_t{0}) {}

    // Legacy constructor: from a raw node-local L1 base address (a byte address).
    // (Typically a legacy Buffer's address passed into the kernel as a CRTA.)
    // The region's size is not known, so size(), size_in_bytes() and num_pages() must not be called.
    [[nodiscard]] explicit LocalTensorAccessor(uint32_t bank_base_address) noexcept :
        LocalTensorAccessor(bank_base_address, tensor_accessor::kNoRegionSize, 0) {}

    /** @brief Access the element at the given index (read or write).
     *
     * Watcher validates the addresses in debug builds.
     * When the region's size is known, the element is bounds-checked with ASSERT.
     * In LLK debug mode, LLK_ASSERT checks that the element is in a page that holds tensor data.
     *
     * @param index Element index into the local region.
     * @return Reference to the element at the given index.
     */
    [[nodiscard]] T& operator[](uint32_t index) const {
        ASSERT(holds_elements(index, 1));
#if defined(ENABLE_LLK_ASSERT)
        LLK_ASSERT(
            holds_tensor_data_at(index * sizeof(T)), "LocalTensorAccessor element is in a page with no tensor data");
#endif
        return mem_[index];
    }

    /** @brief The number of T elements in this node's allocated region.
     *
     * Precondition: the region's size is known (see the class notes); checked with ASSERT.
     */
    [[nodiscard]] uint32_t size() const noexcept {
        // sizeof(T) is size_t (64-bit on Gen2); narrow explicitly to uint32_t (always safe).
        return static_cast<uint32_t>(size_in_bytes() / sizeof(T));
    }

    /** @brief The number of bytes in this node's allocated region (the same on every node).
     *
     * This is the space the allocator reserves for the tensor in every bank.
     * Precondition: the region's size is known (see the class notes); checked with ASSERT.
     */
    [[nodiscard]] uint32_t size_in_bytes() const noexcept {
        ASSERT(has_size());
        return size_in_bytes_;
    }

    /** @brief The number of pages in this node's allocated region (the same on every node).
     *
     * Some of these pages can be padding: an interleaved bank can hold one page fewer than others,
     * and a partial shard is padded to the full shard shape.
     * Precondition: the region's size is known (see the class notes); checked with ASSERT.
     */
    [[nodiscard]] uint32_t num_pages() const noexcept {
        const uint32_t region_size_bytes = size_in_bytes();
        ASSERT(aligned_page_size_ != 0);
        return region_size_bytes / aligned_page_size_;
    }

#if defined(COMPILE_FOR_TRISC)
    // Returns the LLKOperand pointing to the base address of the local tensor accessor
    // Functionalities meant to be used with LLKOperand for LLK 2.0
    //
    // Parameters:
    // - Operand: The LLKOperand type to return. (hint: use LLKOperandFrom<tensor::token>)
    //
    // When the region's size is known, ASSERTs that the region holds at least one tile of Operand.
    // In LLK debug mode, the operand carries the region's page layout, so that LLK ops check each tile they touch.
    template <typename Operand>
    [[nodiscard]] Operand operand() const noexcept {
        // tile_stride_words is in 16-byte L1 words.
        ASSERT(!has_size() || tile_stride_words(Operand::descriptor) * 16 <= size_in_bytes_);
        const uint32_t l1_address = (static_cast<uint32_t>(local_mem::detail::AddressAccess::address(mem_)) >> 4) - 1;
#if defined(ENABLE_LLK_ASSERT)
        if (checks_pages_) {
            return Operand{l1_address, page_layout_, aligned_page_size_};
        }
#endif
        return Operand{l1_address};
    }
#endif

    /** @brief Lock num_elements elements starting at element `offset`.
     *
     * When the region's size is known, the locked elements are bounds-checked with ASSERT.
     *
     * @param offset       Index of the first element to lock.
     * @param num_elements Number of T elements to lock.
     */
    [[nodiscard]] auto scoped_lock(uint32_t offset, uint32_t num_elements) const {
        ASSERT(holds_elements(offset, num_elements));
        return (mem_ + offset).scoped_lock(num_elements);
    }

    /** @brief The underlying typed L1 view, for callers wanting the full CoreLocalMem<T> surface
     * (pointer arithmetic, comparisons, ...).
     *
     * For element access, prefer operator[] within a scoped_lock() scope. Use this only when you
     * need the underlying handle (e.g. pointer arithmetic, or a helper's CoreLocalMem overload).
     */
    // Returned by value: CoreLocalMem<T> is trivially copyable and pointer-sized.
    [[nodiscard]] CoreLocalMem<T> local_mem() const noexcept { return mem_; }

private:
    friend struct ::noc_traits_t<LocalTensorAccessor>;

    // Construct from a raw node-local L1 base address, the region's size in bytes (tensor_accessor::kNoRegionSize
    // when not known) and the size of one aligned page in bytes.
    [[nodiscard]] LocalTensorAccessor(
        uint32_t bank_base_address, uint32_t region_size_bytes, uint32_t aligned_page_size) noexcept :
        mem_(static_cast<uintptr_t>(bank_base_address)),
        size_in_bytes_(region_size_bytes),
        aligned_page_size_(aligned_page_size) {
        ASSERT(bank_base_address % alignof(T) == 0);
    }

    // Returns true if the region's size is known.
    [[nodiscard]] bool has_size() const noexcept { return size_in_bytes_ != tensor_accessor::kNoRegionSize; }

    // Returns true if the region's size is not known, or the elements [offset, offset + num_elements) lie inside it.
    [[nodiscard]] bool holds_elements(uint32_t offset, uint32_t num_elements) const noexcept {
        if (!has_size()) {
            return true;
        }
        const uint32_t num_region_elements = size();
        return num_elements <= num_region_elements && offset <= num_region_elements - num_elements;
    }

#if defined(ENABLE_LLK_ASSERT)
    // Turns on the page check of the tensor described by `Args`, given the binding token's page check word offset and
    // this node's page check word: its bank index for a sharded tensor, and the number of its local pages that hold
    // data for an interleaved tensor. Leaves it off when the token has no page check word, or the page size is not
    // known.
    template <typename Args>
    void init_page_check(uint32_t page_check_rta_offset, uint32_t page_check_word) noexcept {
        if (page_check_rta_offset == tensor_accessor::kNoPageCheckRtaOffset || aligned_page_size_ == 0) {
            return;
        }
        if constexpr (Args::is_sharded) {
            page_layout_ = make_lta_layout<Args>(page_check_word);
        } else {
            page_layout_ = tensor_accessor::LtaLayout{.is_interleaved = true, .num_valid_pages = page_check_word};
        }
        checks_pages_ = true;
    }

    // Returns the page layout of the sharded tensor described by `Args` in the L1 region of the node with bank
    // `bank_index`.
    template <typename Args>
    static tensor_accessor::LtaLayout make_lta_layout(uint32_t bank_index) noexcept {
        const Args args{};
        tensor_accessor::LtaLayout layout{
            .rank = args.get_rank(),
            .num_banks = args.get_num_banks(),
            .bank_index = bank_index,
            .is_shard_contiguous = args.resolve_shard_contiguous(),
        };
        for (uint32_t i = 0; i < layout.rank; ++i) {
            if constexpr (Args::tensor_shape_is_crta) {
                layout.tensor_shape_in_pages[i] = get_common_arg_val<uint32_t>(args.tensor_shape_crta_offset() + i);
            } else {
                layout.tensor_shape_in_pages[i] = kernel_compile_time_args[Args::TensorShapeCTAOffset + i];
            }
            if constexpr (Args::shard_shape_is_crta) {
                layout.shard_shape_in_pages[i] = get_common_arg_val<uint32_t>(args.shard_shape_crta_offset() + i);
            } else {
                layout.shard_shape_in_pages[i] = kernel_compile_time_args[Args::ShardShapeCTAOffset + i];
            }
        }
        return layout;
    }

    // Returns true if the page check is off, or the byte at `byte_offset` in the region is in a page that holds
    // tensor data.
    [[nodiscard]] bool holds_tensor_data_at(uint32_t byte_offset) const noexcept {
        return !checks_pages_ || tensor_accessor::is_local_page_valid(page_layout_, byte_offset / aligned_page_size_);
    }
#endif

    CoreLocalMem<T> mem_;
    uint32_t size_in_bytes_;      // tensor_accessor::kNoRegionSize when not known
    uint32_t aligned_page_size_;  // 0 when not known
#if defined(ENABLE_LLK_ASSERT)
    // Invariant: when checks_pages_ is set, page_layout_ is the layout of the tensor's pages in this node's region.
    bool checks_pages_ = false;
    tensor_accessor::LtaLayout page_layout_{};
#endif
};

// A LocalTensorAccessor names this node's L1 region of a tensor, so it can be either endpoint of a NoC transaction (DM
// kernels only): see internal/local_mem/noc_traits.h.
#include "internal/local_mem/noc_traits.h"

/**
 * @brief Map a tensor sequence (tuple of TensorBindingToken) to an array of LocalTensorAccessor.
 *
 * A tuple of TensorBindingTokens is obtained from a TensorBindingSequence: host codegen emits
 * `tensor::<sequence_name>` as `std::tuple` of the named binding tokens. This helper
 * maps that sequence into a std::array of LocalTensorAccessors, one per token, in the same order.
 * LocalTensorAccessor is only templated on the element type T, so all entries share one type.
 *
 * All tokens must refer to L1-resident tensors; a DRAM token fails at compile time. For DRAM or
 * NOC address generation, use make_tensor_accessors instead (DM kernels only).
 *
 * Usage:
 *   auto local_accessors = make_local_tensor_accessors<uint32_t>(tensor::inputs);
 *   auto& acc = local_accessors[i];  // i-th LocalTensorAccessor in the sequence
 *   auto& elem = acc[0];            // element in that accessor's local L1 region
 *
 * @tparam T Element type stored in each local region.
 * @param tokens constexpr tuple of TensorBindingTokens from a TensorBindingSequence
 *               (tensor::<sequence_name>).
 * @return std::array<LocalTensorAccessor<T>, N>, one per token, in sequence order.
 */
template <typename T, typename... Tokens>
std::array<LocalTensorAccessor<T>, sizeof...(Tokens)> make_local_tensor_accessors(const std::tuple<Tokens...>& tokens) {
    return std::apply(
        [](const auto&... toks) {
            return std::array<LocalTensorAccessor<T>, sizeof...(Tokens)>{LocalTensorAccessor<T>(toks)...};
        },
        tokens);
}
