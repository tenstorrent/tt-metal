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
#include "api/bounds_check_policy.h"
#include "api/access_validity.h"
#include "api/offset.h"
#include "api/tensor/tensor_accessor_args.h"
#include "api/tensor/tensor_binding_token.h"
#include "internal/tensor/lta_layout_args.h"

// Forward declared from dataflow_api.h / compute/common.h
template <typename T>
T get_arg_val(int arg_idx);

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
 *   LocalTensorAccessor<T> a(tensor::my_host_declared_accessor_name);                         // Metal 2.0
 *   LocalTensorAccessor<T> c(tensor::my_host_declared_accessor_name, BoundsCheckPolicy::Off); // no bounds check
 *   LocalTensorAccessor<T> b(l1_base_address);                                                // legacy
 *   auto& elem = a[0];                                                                        // read or write
 * @endcode
 *
 * Notes:
 *  - LocalTensorAccessor replaces the legacy "pinned CB as L1 pointer" pattern.
 *  - The current API is deliberately minimal; more features will be added as use cases arise.
 *  - In LLK debug mode, an accessor on an L1 tensor bound through a Metal 2.0 token knows which of its pages hold
 *    tensor data (not padding, not unused bank space). operator[], scoped_lock() and NoC transfers then check with
 *    ASSERT (see api/debug/assert.h for when it's activated) that they touch only those pages, and LLK ops check the
 *    same for the tiles of an operand that operand() makes. check_memory_access() reports the same check for any range.
 *    local_mem() is never checked.
 *  - Construct with BoundsCheckPolicy::Off (see api/bounds_check_policy.h) to turn off every check of the accessor
 *    and of the LLK operands it makes.
 *
 * Template parameters:
 * @tparam T  Element type stored in the local region.
 */
template <typename T>
class LocalTensorAccessor {
public:
    // Construct from a Metal 2.0 binding token, from the host-declared accessor name, with the bounds check
    // `bounds_check_policy` (see api/bounds_check_policy.h).
    // (tensor::<accessor_name> constant is in the generated, auto-included kernel_bindings_generated.h.)
    // e.g.
    // LocalTensorAccessor<T> my_local_accessor(tensor::my_host_declared_accessor_name);
    //
    template <uint32_t CTA_OFFSET, uint32_t ADDR_CRTA_OFFSET>
    [[nodiscard]] explicit LocalTensorAccessor(
        tensor_accessor::TensorBindingToken<CTA_OFFSET, ADDR_CRTA_OFFSET> token,
        BoundsCheckPolicy bounds_check_policy = BoundsCheckPolicy::Default) noexcept :
        // The region's L1 base address is stored in the CRTA at the token-supplied offset.
        // Delegates to the legacy constructor, which takes a raw L1 base address.
        LocalTensorAccessor(get_common_arg_val<uint32_t>(ADDR_CRTA_OFFSET / sizeof(uint32_t))) {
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
            bounds_check_policy, token.page_check_rta_offset_, tensor_accessor::detail::read_page_check_word(token));
#else
        (void)token;
        (void)bounds_check_policy;
#endif
    }

    // Construct from a Metal 2.0 per-node binding token, with the bounds check `bounds_check_policy`.
    template <uint32_t CTA_OFFSET, uint32_t ADDR_RTA_OFFSET>
    [[nodiscard]] explicit LocalTensorAccessor(
        tensor_accessor::PerNodeTensorBindingToken<CTA_OFFSET, ADDR_RTA_OFFSET> token,
        BoundsCheckPolicy bounds_check_policy = BoundsCheckPolicy::Default) noexcept :
        LocalTensorAccessor(get_arg_val<uint32_t>(ADDR_RTA_OFFSET / sizeof(uint32_t))) {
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
            bounds_check_policy, token.page_check_rta_offset_, tensor_accessor::detail::read_page_check_word(token));
#else
        (void)token;
        (void)bounds_check_policy;
#endif
    }

    // Construct from the "binding not present" token.
    // Meant to be used with `get_token_if_present` to make the token-not-exist branch compile.
    // This will never be run in runtime & NullTensorBindingToken is not constructible.
    [[nodiscard]] explicit LocalTensorAccessor(
        const tensor_accessor::NullTensorBindingToken&,
        BoundsCheckPolicy /*bounds_check_policy*/ = BoundsCheckPolicy::Default) noexcept :
        LocalTensorAccessor(uint32_t{0}) {}

    // Legacy constructor: from a raw node-local L1 base address (a byte address).
    // (Typically a legacy Buffer's address passed into the kernel as a CRTA.)
    // The accessor does not know which of its pages hold tensor data, so accesses through it are not checked.
    [[nodiscard]] explicit LocalTensorAccessor(uint32_t bank_base_address) noexcept :
        mem_(static_cast<uintptr_t>(bank_base_address)) {
        ASSERT(bank_base_address % alignof(T) == 0);
    }

    /** @brief Access the element at the given index (read or write).
     *
     * Watcher validates the addresses in debug builds.
     * In LLK debug mode, the element is checked with ASSERT to be in a page that holds tensor data, unless the
     * accessor was made with BoundsCheckPolicy::Off.
     *
     * @param index Element index into the local region.
     * @return Reference to the element at the given index.
     */
    [[nodiscard]] T& operator[](uint32_t index) const {
        ASSERT(check_memory_access(*this, ElementOffset{index}) != AccessValidity::Invalid);
        return mem_[index];
    }

    /** @brief Whether the `extent` elements at element `offset` of `accessor` are in pages that hold tensor data, as
     * operator[] and scoped_lock() check in LLK debug mode.
     *
     * Found by argument-dependent lookup: call it unqualified, as check_memory_access(accessor, ElementOffset{i}).
     * Returns Unknown outside LLK debug mode, when the accessor was made with BoundsCheckPolicy::Off, and when the
     * accessor does not know which of its pages hold tensor data (for example, it was made from a raw L1 address).
     * Unlike operator[], it does not assert.
     *
     * @param accessor The accessor.
     * @param offset   Index of the first element of the range.
     * @param extent   Number of elements in the range. An empty range is Valid when the accessor is checked.
     */
    [[nodiscard]] friend AccessValidity check_memory_access(
        const LocalTensorAccessor& accessor, ElementOffset offset, uint32_t extent = 1) noexcept {
        // sizeof(T) is size_t (64-bit on Gen2); narrow explicitly to uint32_t (always safe).
        constexpr uint64_t kElementBytes = static_cast<uint32_t>(sizeof(T));
        return accessor.check_bytes(offset.num_elements * kElementBytes, extent * kElementBytes);
    }

    /** @brief Whether the `extent` bytes at byte `offset` of `accessor`'s region are in pages that hold tensor data, as
     * NoC transfers check in LLK debug mode.
     *
     * Same as the ElementOffset overload, in bytes.
     */
    [[nodiscard]] friend AccessValidity check_memory_access(
        const LocalTensorAccessor& accessor, ByteOffset offset, uint32_t extent = 1) noexcept {
        return accessor.check_bytes(offset.num_bytes, extent);
    }

#if defined(COMPILE_FOR_TRISC)
    // Returns the LLKOperand that starts `offset` tiles of Operand after the base address of the local tensor accessor
    // Functionalities meant to be used with LLKOperand for LLK 2.0
    //
    // Parameters:
    // - Operand: The LLKOperand type to return. (hint: use LLKOperandFrom<tensor::token>)
    // - offset: Where the operand starts in the region; LLK ops index tiles from there. (default: the region's base)
    //
    // In LLK debug mode, LLK ops check that each tile they touch is in pages that hold tensor data, unless the
    // accessor was made with BoundsCheckPolicy::Off.
    template <typename Operand>
    [[nodiscard]] Operand operand(TileOffset offset = TileOffset{0}) const noexcept {
        // tile_stride_words is in 16-byte L1 words.
        const uint32_t tile_bytes = tile_stride_words(Operand::descriptor) * 16;
        return operand_at<Operand>(offset.num_tiles * tile_bytes);
    }
#endif

    /** @brief Lock num_elements elements starting at element `offset`.
     *
     * In LLK debug mode, the locked elements are checked with ASSERT to be in pages that hold tensor data, unless
     * the accessor was made with BoundsCheckPolicy::Off.
     *
     * @param offset       Index of the first element to lock.
     * @param num_elements Number of T elements to lock.
     */
    [[nodiscard]] auto scoped_lock(uint32_t offset, uint32_t num_elements) const {
        ASSERT(check_memory_access(*this, ElementOffset{offset}, num_elements) != AccessValidity::Invalid);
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
#if defined(COMPILE_FOR_TRISC)
    // Returns the LLKOperand of type Operand that starts `offset_bytes` bytes after the region's base. In LLK debug
    // mode, it carries the accessor's page check.
    // Precondition: `offset_bytes` is a multiple of 16 (one L1 word).
    template <typename Operand>
    [[nodiscard]] Operand operand_at(uint32_t offset_bytes) const noexcept {
        const uint32_t base_address = static_cast<uint32_t>(local_mem::detail::AddressAccess::address(mem_));
        const uint32_t l1_address = ((base_address + offset_bytes) >> 4) - 1;
#if defined(ENABLE_LLK_ASSERT)
        if (checks_pages_) {
            return Operand{l1_address, typename Operand::LtaPages{page_layout_, aligned_page_size_, offset_bytes}};
        }
        return Operand{l1_address, typename Operand::UncheckedPages{}};
#else
        return Operand{l1_address};
#endif
    }
#endif

#if defined(ENABLE_LLK_ASSERT)
    // Turns on the page check of the tensor described by `Args`, given the binding token's page check word offset and
    // this node's page check word: its bank index for a sharded tensor, and the number of its local pages that hold
    // data for an interleaved tensor. Leaves it off when `bounds_check_policy` is BoundsCheckPolicy::Off, the token has
    // no page check word, or the page size is not known.
    template <typename Args>
    void init_page_check(
        BoundsCheckPolicy bounds_check_policy, uint32_t page_check_rta_offset, uint32_t page_check_word) noexcept {
        // A value outside BoundsCheckPolicy is BoundsCheckPolicy::Default.
        if (bounds_check_policy == BoundsCheckPolicy::Off ||
            page_check_rta_offset == tensor_accessor::kNoPageCheckRtaOffset || Args::AlignedPageSize == 0) {
            return;
        }
        if constexpr (Args::is_sharded) {
            page_layout_ = tensor_accessor::make_sharded_lta_layout(
                tensor_accessor::shard_geometry<Args>(), /*bank_index=*/page_check_word);
        } else {
            page_layout_ = tensor_accessor::make_interleaved_lta_layout(/*num_valid_pages=*/page_check_word);
        }
        aligned_page_size_ = Args::AlignedPageSize;
        checks_pages_ = true;
    }
#endif

    // Returns whether every page that the `num_bytes` bytes at `byte_offset` in the region touch holds tensor data, or
    // Unknown when the page check is off (always outside LLK debug mode). An empty range is Valid.
    [[nodiscard]] AccessValidity check_bytes(uint64_t byte_offset, uint64_t num_bytes) const noexcept {
#if defined(ENABLE_LLK_ASSERT)
        if (!checks_pages_) {
            return AccessValidity::Unknown;
        }
        return tensor_accessor::check_local_bytes(page_layout_, aligned_page_size_, byte_offset, num_bytes);
#else
        (void)byte_offset;
        (void)num_bytes;
        return AccessValidity::Unknown;
#endif
    }

    CoreLocalMem<T> mem_;
#if defined(ENABLE_LLK_ASSERT)
    // Invariant: when checks_pages_ is set, page_layout_ is the layout of the tensor's pages in this node's region,
    // and aligned_page_size_ is the size of one page in bytes.
    bool checks_pages_ = false;
    uint32_t aligned_page_size_ = 0;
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
 *   auto unchecked_accessors = make_local_tensor_accessors<uint32_t>(tensor::inputs, BoundsCheckPolicy::Off);
 *   auto& acc = local_accessors[i];  // i-th LocalTensorAccessor in the sequence
 *   auto& elem = acc[0];            // element in that accessor's local L1 region
 *
 * @tparam T Element type stored in each local region.
 * @param tokens constexpr tuple of TensorBindingTokens from a TensorBindingSequence
 *               (tensor::<sequence_name>).
 * @param bounds_check_policy The bounds check of every accessor (see api/bounds_check_policy.h).
 * @return std::array<LocalTensorAccessor<T>, N>, one per token, in sequence order.
 */
template <typename T, typename... Tokens>
std::array<LocalTensorAccessor<T>, sizeof...(Tokens)> make_local_tensor_accessors(
    const std::tuple<Tokens...>& tokens, BoundsCheckPolicy bounds_check_policy = BoundsCheckPolicy::Default) {
    return std::apply(
        [bounds_check_policy](const auto&... toks) {
            return std::array<LocalTensorAccessor<T>, sizeof...(Tokens)>{
                LocalTensorAccessor<T>(toks, bounds_check_policy)...};
        },
        tokens);
}
