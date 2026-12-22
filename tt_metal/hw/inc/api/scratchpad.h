// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "api/core_local_mem.h"
#include "api/debug/assert.h"
#include "api/bounds_check_policy.h"
#include "api/access_validity.h"
#include "api/offset.h"
#include "api/scratchpad_binding_token.h"
#include "experimental/kernel_args.h"
#include "internal/local_mem/region_check.h"

/**
 * @brief Kernel-side typed span over a Program-scope scratchpad.
 *
 * A Scratchpad is the device-side counterpart to the host ScratchpadSpec: it provides indexed
 * access to the scratchpad region reserved in per-node SRAM ("L1") for the duration of a Program.
 *
 * Construct one from the binding token your host code declared on the kernel's scratchpad binding:
 * @code
 *   // Host code declares the accessor name "my_scratchpad_name" for this kernel.
 *   // In the kernel:
 *   Scratchpad<int32_t> my_pad(scratch::my_scratchpad_name);
 *   Scratchpad<int32_t> unchecked_pad(scratch::my_scratchpad_name, BoundsCheckPolicy::Off);  // no bounds check
 * @endcode
 *
 * The region is provided as raw, uninitialized memory, with no synchronization of read/write
 * across threads. Avoiding undefined-behavior access is the user's responsibility; typical kinds
 * of undefined behavior access here include:
 * 1. Reading uninitialized data.
 * 2. Data races across threads in multi-threaded kernels.
 * 3. Data races across pipeline stages (Unpack/Math/Pack) in compute kernels.
 * 4. Data races across kernels when ScratchpadSpec::advanced_options.allow_instance_multi_binding is enabled.
 *
 * Indexed access via operator[], scoped_lock(), operand() and the bytes a NoC transfer moves are bounds-checked against
 * the scratchpad's size with ASSERT (see api/debug/assert.h for when it's activated). In LLK debug mode, LLK ops check
 * that the tiles of an operand that operand() makes are inside the scratchpad. check_memory_access() reports the same
 * check for any range.
 * Construct with BoundsCheckPolicy::Off (see api/bounds_check_policy.h) to turn off all of these checks.
 *
 * @tparam T Element type the region is viewed as.
 * @see scratchpad_spec.hpp (host-side ScratchpadSpec)
 */
template <typename T>
class Scratchpad {
public:
    using element_type = T;
    using value_type = std::remove_cv_t<T>;
    using size_type = uint32_t;

    // Use CoreLocalMem as pointer type as Scratchpad will always be in CoreLocal memory space (SRAM).
    using pointer = CoreLocalMem<T>;
    using const_pointer = CoreLocalMem<const T>;
    using reference = T&;
    using const_reference = const T&;

    // Metal 2.0 ctor: Create a Scratchpad from its binding token, with the bounds check `bounds_check_policy`.
    [[nodiscard]] explicit Scratchpad(
        const ScratchpadBindingToken& token,
        BoundsCheckPolicy bounds_check_policy = BoundsCheckPolicy::Default) noexcept :
        Scratchpad(
            pointer{get_common_arg_val<uint32_t>(token.crta_offset_)},
            token.size_in_bytes_,
            static_cast<DataFormat>(token.llk_metadata_.format),
            bounds_check_policy) {}

    /** @brief Get the element at the given index
     *
     * The index is bounds-checked with ASSERT (see api/debug/assert.h for when it's activated), unless the scratchpad
     * was made with BoundsCheckPolicy::Off.
     *
     * @param index The index of the element to get
     * @return Reference to the element at the given index
     */
    [[nodiscard]] reference operator[](uint32_t index) const {
        ASSERT(check_memory_access(*this, ElementOffset{index}) != AccessValidity::Invalid);
        return *(start_addr_ + index);
    }

    /** @brief Whether the `extent` elements at element `offset` are inside `scratchpad`, as operator[] and
     * scoped_lock() check.
     *
     * Found by argument-dependent lookup: call it unqualified, as check_memory_access(scratchpad, ElementOffset{i}).
     * Returns Unknown when the scratchpad was made with BoundsCheckPolicy::Off. Unlike operator[], it does not assert.
     *
     * @param scratchpad The scratchpad.
     * @param offset     Index of the first element of the range.
     * @param extent     Number of elements in the range. An empty range is Valid when the scratchpad is checked.
     */
    [[nodiscard]] friend AccessValidity check_memory_access(
        const Scratchpad& scratchpad, ElementOffset offset, uint32_t extent = 1) noexcept {
        return scratchpad.check_range(offset.num_elements, extent, scratchpad.size());
    }

    /** @brief Whether the `extent` bytes at byte `offset` are inside `scratchpad`, as NoC transfers check.
     *
     * Same as the ElementOffset overload, in bytes.
     */
    [[nodiscard]] friend AccessValidity check_memory_access(
        const Scratchpad& scratchpad, ByteOffset offset, uint32_t extent = 1) noexcept {
        return scratchpad.check_range(offset.num_bytes, extent, scratchpad.size_in_bytes());
    }

    /** @brief Get the size of this scratchpad in number of T elements
     *
     * @return Number of T-sized elements in this scratchpad.
     */
    [[nodiscard]] size_type size() const noexcept {
        // sizeof(T) is size_t (64-bit on Gen2); narrow explicitly to size_type (always safe).
        return static_cast<size_type>(size_in_bytes() / sizeof(T));
    }

    /** @brief Get the size of this scratchpad in number of bytes.
     *
     * Equals ScratchpadSpec::size_per_node from the host spec.
     *
     * @return size of the scratchpad in bytes.
     */
    [[nodiscard]] size_type size_in_bytes() const noexcept {
        // Addresses are uintptr_t (64-bit on Gen2); narrow explicitly (always safe).
        return static_cast<size_type>(
            local_mem::detail::AddressAccess::address(sentinel_addr_) -
            local_mem::detail::AddressAccess::address(start_addr_));
    }

    /** @brief Get the LLK data format configured for this scratchpad.
     *
     * Returns DataFormat::Invalid when the host ScratchpadSpec did not provide data format metadata.
     */
    [[nodiscard]] constexpr DataFormat get_dataformat() const noexcept { return data_format_; }

#if defined(COMPILE_FOR_TRISC)
    // Returns the LLKOperand that starts `offset` tiles of Operand after the base address of the scratchpad
    // Functionalities meant to be used with LLKOperand for LLK 2.0
    //
    // Parameters:
    // - Operand: The LLKOperand type to return. (hint: use LLKOperandFrom<scratchpad::token>)
    // - offset: Where the operand starts in the scratchpad; LLK ops index tiles from there. (default: the base)
    //
    // In LLK debug mode, LLK ops check that each tile they touch is inside the scratchpad, unless the scratchpad was
    // made with BoundsCheckPolicy::Off.
    template <typename Operand>
    [[nodiscard]] Operand operand(TileOffset offset = TileOffset{0}) const noexcept {
        // tile_stride_words is in 16-byte L1 words.
        const uint32_t tile_bytes = tile_stride_words(Operand::descriptor) * 16;
        return operand_at<Operand>(offset.num_tiles * tile_bytes);
    }
#endif

    // begin/end pair to enable range-based-for over the entire scratchpad region.
    // NOTE: This does not support standard-library algorithms that require a conforming iterator:
    //       `CoreLocalMem<T>` does not satisfy the named iterator requirements.
    using iterator = pointer;
    [[nodiscard]] iterator begin() const noexcept { return start_addr_; }
    [[nodiscard]] iterator end() const noexcept { return sentinel_addr_; }

    /** @brief The underlying typed L1 view, for callers wanting the full CoreLocalMem<T> surface
     * (pointer arithmetic, comparisons, ...).
     *
     * For element access, prefer operator[] (bounds-checked) within a scoped_lock() scope. Reach
     * for this only when you need the underlying handle (e.g. pointer arithmetic, or a helper's CoreLocalMem
     * overload).
     */
    // Returned by value: CoreLocalMem<T> is trivially copyable and pointer-sized (matches begin()/end()).
    [[nodiscard]] pointer local_mem() const noexcept { return start_addr_; }

    /** @brief Lock num_elements elements starting at element `offset`.
     *
     * The locked elements are bounds-checked with ASSERT, unless the scratchpad was made with BoundsCheckPolicy::Off.
     *
     * @param offset       Index of the first element to lock.
     * @param num_elements Number of T elements to lock.
     */
    [[nodiscard]] auto scoped_lock(uint32_t offset, uint32_t num_elements) const {
        ASSERT(check_memory_access(*this, ElementOffset{offset}, num_elements) != AccessValidity::Invalid);
        return (start_addr_ + offset).scoped_lock(num_elements);
    }

private:
    // Returns true unless the scratchpad was made with BoundsCheckPolicy::Off. A value outside BoundsCheckPolicy
    // checks bounds.
    [[nodiscard]] bool checks_bounds() const noexcept { return bounds_check_policy_ != BoundsCheckPolicy::Off; }

    // Returns whether the `count` units at unit `offset` lie inside a scratchpad of `size` units, or Unknown when the
    // scratchpad was made with BoundsCheckPolicy::Off. An empty range is Valid.
    [[nodiscard]] AccessValidity check_range(uint32_t offset, uint32_t count, uint32_t size) const noexcept {
        if (!checks_bounds()) {
            return AccessValidity::Unknown;
        }
        return local_mem::detail::check_region_range(offset, count, size);
    }

#if defined(COMPILE_FOR_TRISC)
    // Returns the LLKOperand of type Operand that starts `offset_bytes` bytes after the scratchpad's base, with the
    // scratchpad's bounds check.
    // Precondition: `offset_bytes` is a multiple of 16 (one L1 word).
    template <typename Operand>
    [[nodiscard]] Operand operand_at(uint32_t offset_bytes) const noexcept {
        const uint32_t base_address = static_cast<uint32_t>(local_mem::detail::AddressAccess::address(start_addr_));
        const uint32_t l1_address = ((base_address + offset_bytes) >> 4) - 1;
#if defined(ENABLE_LLK_ASSERT)
        if (!checks_bounds()) {
            return Operand{l1_address, typename Operand::UncheckedPages{}};
        }
        // An operand that starts past the end holds no bytes, so LLK ops fail the check on each of its tiles.
        const uint32_t remaining_bytes = offset_bytes <= size_in_bytes() ? size_in_bytes() - offset_bytes : 0;
        return Operand{l1_address, typename Operand::RegionBytes{remaining_bytes}};
#else
        return Operand{l1_address};
#endif
    }
#endif

    // Create a Scratchpad from an SRAM (L1) base address, size in bytes, data format and bounds check.
    // This ctor is private because a Scratchpad represents an allocated SRAM (L1) region.
    // A user may NOT construct a Scratchpad from an arbitrary address/size. (Use CoreLocalMem for that use case.)
    [[nodiscard]] Scratchpad(
        pointer base_addr,
        size_type size_in_bytes,
        DataFormat data_format,
        BoundsCheckPolicy bounds_check_policy) noexcept :
        start_addr_(base_addr),
        sentinel_addr_(pointer{local_mem::detail::AddressAccess::address(base_addr) + uintptr_t{size_in_bytes}}),
        data_format_(data_format),
        bounds_check_policy_(bounds_check_policy) {
        ASSERT(local_mem::detail::AddressAccess::address(base_addr) % alignof(T) == 0);
        ASSERT(size_in_bytes % sizeof(T) == 0);
    }

    // constexpr note:
    // The following members could be `constexpr` if `CoreLocalMem<T>` supported constexpr
    // construction/copy and constexpr address access:
    //   - Scratchpad(pointer, size_type, DataFormat, BoundsCheckPolicy)
    //   - size(), size_in_bytes()
    //   - local_mem()
    //   - begin(), end()
    // They are currently runtime-only because `CoreLocalMem<T>` does not provide constexpr support
    // for those operations.

    // Invariant:
    // - `start_addr_` and `sentinel_addr_` are always aligned to the alignment of T.
    // - `sentinel_addr_` - `start_addr_` is always a multiple of sizeof(T).
    //
    // Note:
    // sentinel_addr_ could be omitted in class layout if we inject the size information as a template parameter.
    pointer start_addr_, sentinel_addr_;
    DataFormat data_format_;
    BoundsCheckPolicy bounds_check_policy_;
};

// A scratchpad is a node-local SRAM (L1) allocation, so it can be either endpoint of a NoC transaction (DM kernels
// only): see internal/local_mem/noc_traits.h.
#include "internal/local_mem/noc_traits.h"
