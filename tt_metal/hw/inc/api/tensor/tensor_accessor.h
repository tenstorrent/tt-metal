// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <type_traits>
#include "api/tensor/tensor_accessor_args.h"
#include "api/tensor/tensor_binding_token.h"
#include "internal/tensor/array_wrapper.h"
#include "internal/tensor/dspec.h"
#include "api/dataflow/buf_rw_note.h"
#include "internal/tensor/transfer_noc_addr.h"
#include "internal/tensor/helpers.h"
#include "api/tensor/shard_pages_address_iterator.h"
#include "api/tensor/pages_address_iterator.h"
#include "api/compile_time_args.h"
#include "api/kernel_thread_globals.h"
#include "internal/dataflow/bank_address.h"

#if defined(KERNEL_BUILD) || defined(FW_BUILD)
#include "internal/dataflow/dataflow_api_addrgen.h"
#include "noc_address_backend.h"
#endif

// NOLINTBEGIN(misc-unused-parameters)

// Forward declared from dataflow_api.h
template <typename T>
T get_arg_val(int arg_idx);

namespace tensor_accessor {

// DSpec of an accessor built from an absent tensor binding (see NullTensorBindingToken).
//
// This is a dummy DSpec only meant to allow instantiation of a TensorAccessor from a NullTensorBindingToken.
// The details of these fields should not be accessed at runtime.
using NullDSpec = DistributionSpec<
    /* RankCT */ 1,
    /* NumBanksCT */ 1,
    /* TensorShapeWrapper */ ArrayStaticWrapperU32<1>,
    /* ShardShapeWrapper */ ArrayStaticWrapperU32<1>,
    /* BankCoordsWrapper */ ArrayStaticWrapperU16<0>,
    /* IsInterleaved */ false,
    /* IsDram */ false,
    /* IsShardContiguous */ false>;

// The NoC address of local_address in DRAM bank bank_id. The bank's offset from interleaved_addr_gen::get_bank_offset
// is added before the address is encoded: added to an encoded address, a negative offset or a sum past the bank would
// reach the bits above the bank-relative address.
#if defined(KERNEL_BUILD) || defined(FW_BUILD)
inline uint64_t get_dram_bank_noc_addr(uint32_t bank_id, bank_address_t local_address, uint8_t noc) {
    // TODO: Should interleaved_addr_gen:: functions moved into common helper?
    uint32_t bank_offset_index = interleaved_addr_gen::get_bank_offset_index<true>(bank_id);
    uint32_t bank_index = interleaved_addr_gen::get_bank_index<true>(bank_id, bank_offset_index);
    bank_address_t bank_offset = interleaved_addr_gen::get_bank_offset<true>(bank_index);
    return noc_address_backend::bank_address<true>(bank_index, bank_offset + local_address, noc);
}
#endif
}  // namespace tensor_accessor

/**
 * @brief Accessor that encapsulates the logic for accessing tensors pages.
 *
 * The TensorAccessor provides efficient access to pages in a tensor by:
 * 1. Computing which bank contains a given page
 * 2. Calculating the offset within that bank
 * 3. Providing NOC address computation and async operations
 *
 * @tparam DSpec        DistributionSpec type.
 */
template <typename DSpecT>
struct TensorAccessor {
    using DSpec = DSpecT;
    static constexpr bool is_dram = DSpec::is_dram;

private:
    // DSpec can be static or dynamic, so we use a conditional instance
    using StaticDspec = tensor_accessor::detail::ConditionalStaticInstance<DSpec, DSpec::is_static>;
    [[no_unique_address]] tensor_accessor::detail::ConditionalField<!DSpec::is_static, DSpec> dspec_instance;

    [[no_unique_address]] mutable tensor_accessor::detail::
        ConditionalField<!DSpec::has_static_rank, uint32_t[tensor_accessor::MAX_RANK]> _page_coord;

public:
    /// A page size passed by the kernel is the size of each page transfer (see get_aligned_page_size() and
    /// get_bank_page_stride()).
    template <typename DSpec_ = DSpec, std::enable_if_t<std::is_same_v<std::decay_t<DSpec_>, DSpec>, int> = 0>
    constexpr explicit TensorAccessor(
        DSpec_&& dspec, const size_t bank_base_address_in, const uint32_t page_size_in = 0) :
        dspec_instance(std::forward<DSpec_>(dspec)),
        bank_base_address(bank_base_address_in),
        page_size(page_size_in),
        bank_page_stride(align_to_bank(page_size_in)) {}

    template <typename DSpec_ = DSpec, std::enable_if_t<DSpec_::is_static, int> = 0>
    TensorAccessor(const size_t bank_base_address_in = 0, uint32_t page_size_in = 0) :
        bank_base_address(bank_base_address_in),
        page_size(page_size_in),
        bank_page_stride(align_to_bank(page_size_in)) {}

    template <std::size_t CTA_OFFSET, std::size_t CRTA_OFFSET>
    TensorAccessor(
        const TensorAccessorArgs<CTA_OFFSET, CRTA_OFFSET>& args,
        const size_t bank_base_address_in,
        const uint32_t page_size_in = TensorAccessorArgs<CTA_OFFSET, CRTA_OFFSET>::AlignedPageSize) :
        dspec_instance(args),
        bank_base_address(bank_base_address_in),
        page_size(page_size_in),
        bank_page_stride(align_to_bank(page_size_in)) {}

    // Construct TensorAccessor directly from a Metal 2.0 binding token.
    // The token instance is emitted by host codegen into kernel_bindings_generated.h,
    // based on the information in the user's host code (ProgramSpec).
    // Delegates to the legacy TensorAccessorArgs ctor.
    //
    // The binding's CRTA section is laid out as: [base_address_word, optional runtime
    // accessor fields...]. The runtime accessor fields (used when the TensorParameter
    // opts into a dynamic field like dynamic_tensor_shape) start at the word immediately
    // following the address slot, so the TAA's CRTA_OFFSET is ADDR_CRTA_OFFSET/sizeof(u32)+1.
    template <uint32_t CTA_OFFSET, uint32_t ADDR_CRTA_OFFSET>
    TensorAccessor(tensor_accessor::TensorBindingToken<CTA_OFFSET, ADDR_CRTA_OFFSET>) :
        TensorAccessor(
            TensorAccessorArgs<CTA_OFFSET, ADDR_CRTA_OFFSET / sizeof(uint32_t) + 1>{},
            static_cast<size_t>(get_common_arg_val<uint32_t>(ADDR_CRTA_OFFSET / sizeof(uint32_t)))) {
        // ADDR_CRTA_OFFSET is the byte offset of the binding's base-address word. Host codegen
        // produces it as `crta_word_index * sizeof(uint32_t)`, so it is word-aligned by
        // construction. The conversions to a CRTA word index (`/sizeof(uint32_t)`) silently
        // truncate otherwise — catch any future codegen change that violates the invariant.
        static_assert(
            ADDR_CRTA_OFFSET % sizeof(uint32_t) == 0, "TensorBindingToken: ADDR_CRTA_OFFSET must be 4-byte aligned");
    }

    // Construct from the "binding not present" token.
    // Meant to be used with `get_token_if_present` to make the token-not-exist branch compile.
    // Will not attempt to read any CTAs.
    // This will never be run in runtime & NullTensorBindingToken is not constructible.
    explicit TensorAccessor(const tensor_accessor::NullTensorBindingToken&) : TensorAccessor(size_t{0}, uint32_t{0}) {}

    // Exists only to turn a "no matching constructor" error into an actionable one.
    template <uint32_t CTA_OFFSET, uint32_t ADDR_RTA_OFFSET>
    explicit TensorAccessor(tensor_accessor::PerNodeTensorBindingToken<CTA_OFFSET, ADDR_RTA_OFFSET>) :
        TensorAccessor(size_t{0}, uint32_t{0}) {
        static_assert(
            !std::is_same_v<DSpec, DSpec>,
            "A per-node tensor binding cannot build a TensorAccessor: each node knows only its own address. "
            "Use LocalTensorAccessor instead.");
    }

    constexpr const auto& dspec() const {
        if constexpr (DSpec::is_static) {
            return StaticDspec::instance;
        } else {
            return dspec_instance.value;
        }
    }

    constexpr auto& dspec() {
        if constexpr (DSpec::is_static) {
            return StaticDspec::instance;
        } else {
            return dspec_instance.value;
        }
    }

    /// The size of one page transfer: the page size the kernel passed, or the buffer's aligned page size by default.
    /// Despite the name, a size passed by the kernel can be unaligned; step through a bank by get_bank_page_stride().
    FORCE_INLINE
    const uint32_t get_aligned_page_size() const { return page_size; }

    /// Distance between consecutive pages in a bank: the page size rounded up to the allocator alignment. Equal to
    /// get_aligned_page_size() unless the kernel passed an unaligned page size, such as a ROW_MAJOR row.
    FORCE_INLINE
    uint32_t get_bank_page_stride() const { return bank_page_stride; }

    // Op-to-op R/W inference: the public address getters hand the kernel a raw address, which it can then use with any
    // NoC call (noc_async_read/write, a UnicastEndpoint, ...) or none, so the access can't be attributed later. Each
    // notes the tensor as both read and written (api/dataflow/buf_rw_note.h). The library's own transfer paths use the
    // un-noted transfer_* members instead (private; reached through internal/tensor/transfer_noc_addr.h), since each
    // path notes its exact access itself. NOC APIs
    FORCE_INLINE
    std::uint64_t get_noc_addr(const uint32_t page_id, const uint32_t offset = 0, uint8_t noc = noc_index) const {
        tt_buf_rw::note_read_write<DSpec::binding_id>();
        return transfer_noc_addr(page_id, offset, noc);
    }

    template <typename ArrType, std::enable_if_t<tensor_accessor::detail::has_subscript_operator_v<ArrType>, int> = 0>
    FORCE_INLINE std::uint64_t get_noc_addr(
        const ArrType page_coord, const uint32_t offset = 0, uint8_t noc = noc_index) const {
        tt_buf_rw::note_read_write<DSpec::binding_id>();
        return get_noc_addr(get_bank_and_offset(page_coord), offset, noc);
    }

    // Contiguity APIs (host twins on BufferDistributionSpec)
    // Page-id step between the pages of a run; depends only on shapes. 1 unless the shard is one page
    // wide in the trailing dims, then the product of those tensor dims (tensor {4,6}, shard {4,1}: 6).
    FORCE_INLINE
    uint32_t contiguous_page_stride() const { return dspec().tensor_strides()[contiguous_page_dim()]; }

    // Number of pages from page_id (inclusive) contiguous in memory: page ids page_id + k * contiguous_page_stride()
    // at get_noc_addr(page_id) + k * get_aligned_page_size(). A run stops at a shard edge, even if the next shard
    // follows in the same bank, and at the tensor edge. Use shard_pages() to cover a whole shard. If the page size is
    // not aligned, pages are get_bank_page_stride() apart instead, so every run is 1 page.
    FORCE_INLINE
    uint32_t num_contiguous_pages(uint32_t page_id) const {
        return num_contiguous_pages(page_id, dspec().tensor_volume());
    }

    // As above, but the run also stops before end_page_id, an exclusive page id (not a count).
    uint32_t num_contiguous_pages(uint32_t page_id, uint32_t end_page_id) const {
        ASSERT(page_id < end_page_id);
        ASSERT(end_page_id <= dspec().tensor_volume());
        if (page_size != bank_page_stride) {
            return 1;
        }

        const int d = contiguous_page_dim();
        const uint32_t stride = dspec().tensor_strides()[d];

        // The shard is one page wide after d, so the walk starts at d. Dividing by stride drops the dims after d;
        // skip it when d is the last dim (stride 1), so runtime shapes don't pay for a divide.
        uint32_t coords = (d == static_cast<int>(dspec().rank()) - 1) ? page_id : page_id / stride;

        uint32_t run = 1;
        uint32_t block = 1;  // run entries per step of dim i
        for (int i = d; i >= 0; --i) {
            const uint32_t extent = dspec().tensor_shape()[i];
            const uint32_t shard_extent = dspec().shard_shape()[i];
            const uint32_t page_coord = coords % extent;
            coords /= extent;

            const uint32_t to_shard_edge = shard_extent - page_coord % shard_extent;
            const uint32_t to_tensor_edge = extent - page_coord;
            run += ((to_shard_edge < to_tensor_edge ? to_shard_edge : to_tensor_edge) - 1) * block;

            // Carry outward only if the shard covers this dim exactly.
            if (shard_extent != extent) {
                break;
            }
            block *= extent;
        }

        // end_page_id is in page ids, the run steps by stride.
        const uint32_t room = (end_page_id - page_id - 1) / stride + 1;
        return run < room ? run : room;
    }

    // Shard NOC APIs
    FORCE_INLINE
    std::uint64_t get_shard_noc_addr(
        const uint32_t shard_id, const uint32_t offset = 0, uint8_t noc = noc_index) const {
        tt_buf_rw::note_read_write<DSpec::binding_id>();
        return transfer_shard_noc_addr(shard_id, offset, noc);
    }

    template <typename ArrType, std::enable_if_t<tensor_accessor::detail::has_subscript_operator_v<ArrType>, int> = 0>
    FORCE_INLINE std::uint64_t get_shard_noc_addr(
        const ArrType shard_coord, const uint32_t offset = 0, uint8_t noc = noc_index) const {
        uint32_t shard_id = 0;
        for (uint32_t i = 0; i < dspec().rank(); ++i) {
            // Check that shard_coord is within bounds
            ASSERT(shard_coord[i] < dspec().shard_grid()[i]);
            shard_id += shard_coord[i] * dspec().shard_grid_strides()[i];
        }
        return get_shard_noc_addr(shard_id, offset, noc);
    }

    // Helpers
    struct PageMapping {
        size_t bank_id;
        size_t bank_page_offset;
    };

    PageMapping get_bank_and_offset(uint32_t page_id) const {
        // Check that page_id is within bounds
        ASSERT(page_id < dspec().tensor_volume());
        if (dspec().rank() >= 4) {
            return get_bank_and_offset_from_page_id(page_id);
        }

        // Calculate the page coordinate in the tensor
        typename DSpec::Shape page_coord;
        if constexpr (!DSpec::has_static_rank) {
            // If rank is not known at compile time, we need to use the _page_coord buffer for span
            page_coord = typename DSpec::Shape(_page_coord.value, dspec().rank());
        }
        for (int i = dspec().rank() - 1; i >= 0; --i) {
            page_coord[i] = page_id % dspec().tensor_shape()[i];
            page_id /= dspec().tensor_shape()[i];
        }
        return get_bank_and_offset(page_coord);
    }

    template <typename ArrType, std::enable_if_t<tensor_accessor::detail::has_subscript_operator_v<ArrType>, int> = 0>
    PageMapping get_bank_and_offset(const ArrType page_coord) const {
        // Flattened shard id is used to compute the bank id and shard id within a bank
        // - First, get the shard coordinate with page_coord[i] / dspec.shard_shape[i]
        // - Then, multiply by the shard grid strides and accumulate
        // - Repeat for all dims
        // Page offset within shard refers to the offset within the shard the page belongs to
        // - First, get the page coordinate within the shard with page_coord[i] % dspec.shard_shape[i]
        // - Then, multiple by the shard strides and accumulate
        // - Repeat for all dims
        // Final page offset within the bank is simply: bank_shard_id * shard_volume + page_offset_within_shard

        size_t flattened_shard_id = 0;
        size_t page_offset_within_shard = 0;
        for (size_t i = 0; i < dspec().rank(); ++i) {
            // Check that page_coord is within bounds
            ASSERT(page_coord[i] < dspec().tensor_shape()[i]);
            flattened_shard_id += (page_coord[i] / dspec().shard_shape()[i]) * dspec().shard_grid_strides()[i];
            page_offset_within_shard += (page_coord[i] % dspec().shard_shape()[i]) * dspec().shard_strides()[i];
        }

        const auto bank_shard = shard_to_bank(flattened_shard_id);
        uint32_t bank_page_offset = (bank_shard.shard_in_bank * dspec().shard_volume()) + page_offset_within_shard;

        return {bank_shard.bank_id, bank_page_offset};
    }

    // Locality APIs
    FORCE_INLINE
    bool is_local_bank(uint32_t virtual_x, uint32_t virtual_y, uint8_t noc = noc_index) const {
        return noc_address_backend::is_local_coordinate(virtual_x, virtual_y, noc);
    }

    FORCE_INLINE
    bool is_local_addr(const uint64_t noc_addr, uint8_t noc = noc_index) const {
        return noc_address_backend::is_local(noc_addr, noc);
    }

    FORCE_INLINE
    bool is_local_page(const uint32_t page_id, uint8_t noc = noc_index) const {
        auto page_mapping = get_bank_and_offset(page_id);
        const auto& packed_xy_coords = dspec().packed_xy_coords();
        auto bank_x = get_bank_x(packed_xy_coords[page_mapping.bank_id]);
        auto bank_y = get_bank_y(packed_xy_coords[page_mapping.bank_id]);
        return is_local_bank(bank_x, bank_y, noc);
    }

    FORCE_INLINE
    bool is_local_shard(const uint32_t shard_id, uint8_t noc = noc_index) const {
        uint32_t bank_id = shard_to_bank(shard_id).bank_id;

        const auto& packed_xy_coords = dspec().packed_xy_coords();
        auto bank_x = get_bank_x(packed_xy_coords[bank_id]);
        auto bank_y = get_bank_y(packed_xy_coords[bank_id]);
        return is_local_bank(bank_x, bank_y, noc);
    }

    // Returns a proxy for shard pages iterator
    tensor_accessor::ShardPages<TensorAccessor> shard_pages(
        uint32_t shard_id,
        uint32_t start_page_offset = 0,
        uint32_t end_page_offset = 0,
        uint8_t noc = noc_index) const {
        static_assert(DSpec::has_static_rank, "ShardPages is only supported for static rank");
        uint32_t actual_end_page_offset = (end_page_offset == 0) ? dspec().shard_volume() : end_page_offset;
        return tensor_accessor::ShardPages<TensorAccessor>(
            *this, shard_id, start_page_offset, actual_end_page_offset, noc);
    }

    // Returns a proxy for pages iterator (iterates over all pages in the tensor)
    tensor_accessor::Pages<TensorAccessor> pages(
        uint32_t start_page_id = 0, uint32_t end_page_id = 0, uint8_t noc = noc_index) const {
        uint32_t actual_end_page_id = (end_page_id == 0) ? dspec().tensor_volume() : end_page_id;
        return tensor_accessor::Pages<TensorAccessor>(*this, start_page_id, actual_end_page_id, 1, noc);
    }

    // Returns a proxy that iterates over the pages owned by the calling DM (strided iteration).
    // Each DM thread i (0..N-1) visits pages i, i+N, i+2N, ...
    tensor_accessor::Pages<TensorAccessor> strided_pages(uint8_t noc = noc_index) const {
        const uint32_t tid = get_my_thread_id();
        const uint32_t num_threads = get_num_threads();
        return tensor_accessor::Pages<TensorAccessor>(
            *this, tid, dspec().tensor_volume(), num_threads, noc);
    }

    // Returns a range of ShardPages, one per shard owned by the calling DM (whole-shard granularity).
    // The calling DM owns shards i, i+N, i+2N, ..., where N = get_num_threads().
    // Each yielded ShardPages covers all pages within its assigned shard.
    tensor_accessor::StridedShardPages<TensorAccessor> strided_shard_pages(uint8_t noc = noc_index) const {
        static_assert(DSpec::has_static_rank, "strided_shard_pages is only supported for static rank");
        const uint32_t tensor_volume = dspec().tensor_volume();
        const uint32_t shard_volume = dspec().shard_volume();
        const uint32_t num_threads = get_num_threads();
        const uint32_t tid = get_my_thread_id();
        ASSERT(shard_volume > 0);
        // ShardPagesAddressIterator skips padded slots beyond tensor bounds, so ceiling division is safe.
        const uint32_t total_shards = (tensor_volume + shard_volume - 1) / shard_volume;
        return tensor_accessor::StridedShardPages<TensorAccessor>(
            *this, tid, total_shards, num_threads, noc);
    }

private:
    static constexpr uint32_t align_to_bank(const uint32_t size) {
#if defined(KERNEL_BUILD) || defined(FW_BUILD)
        return align_power_of_2(size, interleaved_addr_gen::get_allocator_alignment<is_dram>());
#else
        // Host builds use the accessor's page mapping only; they have no allocator alignment.
        return size;
#endif
    }

    const bank_address_t bank_base_address = 0;
    const uint32_t page_size = 0;
    // Computed once, so that page addressing costs the same as with an aligned page size.
    const uint32_t bank_page_stride = 0;

    // get_noc_addr / get_shard_noc_addr without the note, for the library's transfer paths (see get_noc_addr).
    FORCE_INLINE
    std::uint64_t transfer_noc_addr(const uint32_t page_id, const uint32_t offset, uint8_t noc) const {
        return get_noc_addr(get_bank_and_offset(page_id), offset, noc);
    }

    FORCE_INLINE
    std::uint64_t transfer_shard_noc_addr(const uint32_t shard_id, const uint32_t offset, uint8_t noc) const {
        const auto bank_shard = shard_to_bank(shard_id);
        PageMapping page_mapping{
            .bank_id = bank_shard.bank_id,
            .bank_page_offset = bank_shard.shard_in_bank * dspec().shard_volume(),
        };
        return get_noc_addr(page_mapping, offset, noc);
    }
    // NOC APIs
    FORCE_INLINE
    std::uint64_t get_noc_addr(
        const PageMapping page_mapping, const uint32_t offset = 0, uint8_t noc = noc_index) const {
        const auto& packed_xy_coords = dspec().packed_xy_coords();
        auto bank_x = get_bank_x(packed_xy_coords[page_mapping.bank_id]);
        if constexpr (DSpec::is_dram) {
            return tensor_accessor::get_dram_bank_noc_addr(
                bank_x, bank_base_address + (page_mapping.bank_page_offset * bank_page_stride) + offset, noc);
        } else {
            auto bank_y = get_bank_y(packed_xy_coords[page_mapping.bank_id]);
            return noc_address_backend::worker_address(bank_x, bank_y, 0, noc) + bank_base_address +
                   (page_mapping.bank_page_offset * bank_page_stride) + offset;
        }
    }

    struct BankShard {
        size_t bank_id = 0;
        size_t shard_in_bank = 0;  // index of the shard within its bank
    };

    // Round-robin spreads consecutive shards across banks; shard-contiguous (CONTIGUOUS_1D) packs shards_per_bank
    // consecutive shards into one bank before advancing.
    FORCE_INLINE BankShard shard_contiguous_mapping(size_t flattened_shard_id) const {
        const size_t shards_per_bank = dspec().num_shards() / dspec().num_banks();
        return {flattened_shard_id / shards_per_bank, flattened_shard_id % shards_per_bank};
    }
    FORCE_INLINE BankShard round_robin_mapping(size_t flattened_shard_id) const {
        return {flattened_shard_id % dspec().num_banks(), flattened_shard_id / dspec().num_banks()};
    }

    // Maps a flattened shard id to its bank and its slot within that bank, honoring the distribution
    // strategy. When num_banks is compile-time, the strategy is too (DSpec::is_shard_contiguous) and the branch is
    // resolved at compile time, keeping these accessors byte-identical to round-robin-only builds. When
    // num_banks is runtime, the shard-contiguous flag rides in the runtime num_banks word and is read per dispatch.
    // NOTE: keep the nested `if constexpr` rather than a single `resolve_shard_contiguous() ? ...` ternary --
    // the ternary would ODR-use (instantiate) both mappings even for static round-robin accessors, losing
    // that byte-identical guarantee.
    FORCE_INLINE BankShard shard_to_bank(size_t flattened_shard_id) const {
        if constexpr (DSpec::has_static_num_banks) {
            if constexpr (DSpec::is_shard_contiguous) {
                return shard_contiguous_mapping(flattened_shard_id);
            } else {
                return round_robin_mapping(flattened_shard_id);
            }
        } else {
            return dspec().resolve_shard_contiguous() ? shard_contiguous_mapping(flattened_shard_id)
                                                      : round_robin_mapping(flattened_shard_id);
        }
    }

    PageMapping get_bank_and_offset_from_page_id(uint32_t page_id) const {
        size_t flattened_shard_id = 0;
        size_t page_offset_within_shard = 0;
        for (int i = dspec().rank() - 1; i >= 0; --i) {
            // Check that page_coord is within bounds
            uint32_t page_coord = page_id % dspec().tensor_shape()[i];
            ASSERT(page_coord < dspec().tensor_shape()[i]);
            page_id /= dspec().tensor_shape()[i];
            flattened_shard_id += (page_coord / dspec().shard_shape()[i]) * dspec().shard_grid_strides()[i];
            page_offset_within_shard += (page_coord % dspec().shard_shape()[i]) * dspec().shard_strides()[i];
        }

        const auto bank_shard = shard_to_bank(flattened_shard_id);
        size_t bank_page_offset = (bank_shard.shard_in_bank * dspec().shard_volume()) + page_offset_within_shard;

        return {bank_shard.bank_id, bank_page_offset};
    }

    // Innermost dim the shard spans more than one page of (the last dim if none); runs walk this dim.
    FORCE_INLINE
    int contiguous_page_dim() const {
        const int rank = static_cast<int>(dspec().rank());
        ASSERT(rank > 0);
        for (int i = rank - 1; i >= 0; --i) {
            if (dspec().shard_shape()[i] > 1) {
                return i;
            }
        }
        return rank - 1;
    }

    FORCE_INLINE
    uint16_t get_bank_x(uint16_t packed_xy_coord) const { return (packed_xy_coord >> 8) & 0xFF; }

    FORCE_INLINE
    uint16_t get_bank_y(uint16_t packed_xy_coord) const { return packed_xy_coord & 0xFF; }

public:
    friend class tensor_accessor::ShardPagesAddressIterator<TensorAccessor>;
    friend class tensor_accessor::StridedShardPagesIterator<TensorAccessor>;
    friend class tensor_accessor::PagesAddressIteratorInterleaved<TensorAccessor>;
    friend struct tensor_accessor::detail::TransferAccess;
};

#if defined(KERNEL_BUILD) || defined(FW_BUILD)
template <
    uint32_t RankCT,
    uint32_t NumBanksCT,
    typename TensorShapeWrapper,
    typename ShardShapeWrapper,
    typename BankCoordsWrapper,
    bool IsDram,
    uint32_t BindingId,
    uint32_t PageSizeCT>
struct TensorAccessor<tensor_accessor::DistributionSpec<
    RankCT,
    NumBanksCT,
    TensorShapeWrapper,
    ShardShapeWrapper,
    BankCoordsWrapper,
    /* IsInterleaved */ true,
    IsDram,
    /* IsShardContiguous */ false,
    BindingId,
    PageSizeCT>> : public InterleavedAddrGen<IsDram> {
    using DSpec = tensor_accessor::DistributionSpec<
        RankCT,
        NumBanksCT,
        TensorShapeWrapper,
        ShardShapeWrapper,
        BankCoordsWrapper,
        /* IsInterleaved */ true,
        IsDram,
        /* IsShardContiguous */ false,
        BindingId,
        PageSizeCT>;

    // Read the page size from `args`, not from a default-constructed TensorAccessorArgs: `args` may have been given its
    // common runtime arg offset at runtime, which a default-constructed one doesn't know.
    template <std::size_t CTA_OFFSET, std::size_t CRTA_OFFSET>
    TensorAccessor(const TensorAccessorArgs<CTA_OFFSET, CRTA_OFFSET>& args, const bank_address_t bank_base_address_in) :
        InterleavedAddrGen<IsDram>(
            {.bank_base_address = bank_base_address_in, .page_size = args.get_aligned_page_size()}),
        aligned_page_size(args.get_aligned_page_size()) {
        static_assert(
            PageSizeCT == 0 || PageSizeCT == TensorAccessorArgs<CTA_OFFSET, CRTA_OFFSET>::PageSizeCT,
            "The accessor type's compile-time page size must be these args' page size");
    }

    template <std::size_t CTA_OFFSET, std::size_t CRTA_OFFSET>
    TensorAccessor(
        const TensorAccessorArgs<CTA_OFFSET, CRTA_OFFSET>& /*args*/,
        const bank_address_t bank_base_address_in,
        const uint32_t page_size_in) :
        InterleavedAddrGen<IsDram>({.bank_base_address = bank_base_address_in, .page_size = page_size_in}),
        aligned_page_size(page_size_in) {
        static_assert(
            PageSizeCT == 0,
            "This accessor type has its page size fixed at compile time (it was deduced from a binding token); "
            "deduce the type from (args, address, page_size) to pass a page size");
    }

    // Construct TensorAccessor directly from a Metal 2.0 binding token.
    // (See the sharded specialization for the binding's CRTA section layout and the alignment rationale.)
    template <uint32_t CTA_OFFSET, uint32_t ADDR_CRTA_OFFSET>
    TensorAccessor(tensor_accessor::TensorBindingToken<CTA_OFFSET, ADDR_CRTA_OFFSET>) :
        TensorAccessor(
            // TensorAccessorArgs: Create the args object from the token's CTA offset and CRTA offset.
            //   (But, add 1 to the token's CRTA offset to jump over the base address slot)
            TensorAccessorArgs<CTA_OFFSET, 1 + (ADDR_CRTA_OFFSET / sizeof(uint32_t))>{},
            // Bank base address: Get the base address from the front of the token's CRTA section.
            static_cast<uint32_t>(get_common_arg_val<uint32_t>(ADDR_CRTA_OFFSET / sizeof(uint32_t)))) {
        static_assert(
            ADDR_CRTA_OFFSET % sizeof(uint32_t) == 0, "TensorBindingToken: ADDR_CRTA_OFFSET must be 4-byte aligned");
    }

    template <typename DSpec_ = DSpec, std::enable_if_t<std::is_same_v<std::decay_t<DSpec_>, DSpec>, int> = 0>
    constexpr explicit TensorAccessor(
        DSpec_&& dspec, const size_t bank_base_address_in, const uint32_t page_size_in = 0) :
        InterleavedAddrGen<IsDram>(
            {.bank_base_address = static_cast<bank_address_t>(bank_base_address_in),
             .page_size = PageSizeCT != 0 ? PageSizeCT : page_size_in}),
        aligned_page_size(PageSizeCT != 0 ? PageSizeCT : page_size_in) {
        // A compile-time page size wins. A caller that reuses an accessor's type at another base address passes that
        // accessor's page size, which must be the same.
        ASSERT(PageSizeCT == 0 || page_size_in == 0 || page_size_in == PageSizeCT);
    }

    FORCE_INLINE
    const uint32_t get_aligned_page_size() const {
        if constexpr (PageSizeCT != 0) {
            return PageSizeCT;
        } else {
            return aligned_page_size;
        }
    }

    /// Distance between consecutive pages in a bank: the page size rounded up to the allocator alignment, as
    /// InterleavedAddrGen addresses them. Equal to get_aligned_page_size() unless the kernel passed an unaligned page
    /// size, such as a ROW_MAJOR row.
    FORCE_INLINE
    uint32_t get_bank_page_stride() const { return InterleavedAddrGen<IsDram>::aligned_page_size; }

    // Op-to-op R/W inference: the public address getters hand the kernel a raw address, which it can then use with any
    // NoC call (noc_async_read/write, a UnicastEndpoint, ...) or none, so the access can't be attributed later. Each
    // notes the tensor as both read and written (api/dataflow/buf_rw_note.h). The library's own transfer paths use the
    // un-noted transfer_* members instead (private; reached through internal/tensor/transfer_noc_addr.h), since each
    // path notes its exact access itself. These hide InterleavedAddrGen's get_noc_addr, which raw kernels also use
    // directly.
    FORCE_INLINE
    std::uint64_t get_noc_addr(const uint32_t id, const uint32_t offset = 0, uint8_t noc = noc_index) const {
        tt_buf_rw::note_read_write<BindingId>();
        return transfer_noc_addr(id, offset, noc);
    }

    // Contiguity APIs
    // Pages round-robin across banks, so within a bank every num_banks'th page id is contiguous.
    FORCE_INLINE
    uint32_t contiguous_page_stride() const { return IsDram ? NUM_DRAM_BANKS : NUM_L1_BANKS; }

    // As for the sharded accessor, but end_page_id is required and is the only run bound.
    // Bank pages sit get_bank_page_stride() apart; if the ctor's page size is not aligned, they are not
    // get_aligned_page_size() apart, so every run is 1 page.
    FORCE_INLINE
    uint32_t num_contiguous_pages(uint32_t page_id, uint32_t end_page_id) const {
        ASSERT(page_id < end_page_id);
        if (aligned_page_size != get_bank_page_stride()) {
            return 1;
        }
        const uint32_t stride = contiguous_page_stride();
        return (end_page_id - page_id - 1) / stride + 1;
    }

    // Locality APIs
    FORCE_INLINE
    bool is_local_bank(uint32_t virtual_x, uint32_t virtual_y, uint8_t noc = noc_index) const {
        static_assert(
            tensor_accessor::detail::always_false_v<TensorAccessor>,
            "TensorAccessor::is_local_bank is not supported by the interleaved tensor accessor");
        return false;
    }

    FORCE_INLINE
    bool is_local_addr(const uint64_t noc_addr, uint8_t noc = noc_index) const {
        static_assert(
            tensor_accessor::detail::always_false_v<TensorAccessor>,
            "TensorAccessor::is_local_addr is not supported by the interleaved tensor accessor");
        return false;
    }

    FORCE_INLINE
    bool is_local_page(const uint32_t page_id, uint8_t noc = noc_index) const {
        static_assert(
            tensor_accessor::detail::always_false_v<TensorAccessor>,
            "TensorAccessor::is_local_page is not supported by the interleaved tensor accessor");
        return false;
    }

    FORCE_INLINE
    bool is_local_shard(const uint32_t shard_id, uint8_t noc = noc_index) const {
        static_assert(
            tensor_accessor::detail::always_false_v<TensorAccessor>,
            "TensorAccessor::is_local_shard is not supported by the interleaved tensor accessor");
        return false;
    }

    // Returns a proxy for shard pages iterator
    tensor_accessor::ShardPages<TensorAccessor> shard_pages(
        uint32_t shard_id,
        uint32_t start_page_offset = 0,
        uint32_t end_page_offset = 0,
        uint8_t noc = noc_index) const {
        static_assert(
            tensor_accessor::detail::always_false_v<TensorAccessor>,
            "TensorAccessor::shard_pages is not supported by the interleaved tensor accessor");
        return {};
    }

    // Returns a proxy for pages iterator (iterates over all pages in the tensor)
    // For interleaved tensors, start_page_id and end_page_id must be provided since the accessor doesn't know tensor
    // volume
    tensor_accessor::Pages<TensorAccessor> pages(
        uint32_t start_page_id, uint32_t end_page_id, uint8_t noc = noc_index) const {
        return tensor_accessor::Pages<TensorAccessor>(*this, start_page_id, end_page_id, 1, noc);
    }

    // Returns a proxy that iterates over the pages owned by the calling DM (strided iteration).
    // Each DM thread i (0..N-1) visits pages i, i+N, i+2N, ...
    tensor_accessor::Pages<TensorAccessor> strided_pages(
        uint32_t total_pages, uint8_t noc = noc_index) const {
        uint32_t tid = get_my_thread_id();
        uint32_t num_threads = get_num_threads();
        return tensor_accessor::Pages<TensorAccessor>(*this, tid, total_pages, num_threads, noc);
    }

    tensor_accessor::StridedShardPages<TensorAccessor> strided_shard_pages(uint8_t noc = noc_index) const {
        static_assert(
            tensor_accessor::detail::always_false_v<TensorAccessor>,
            "TensorAccessor::strided_shard_pages is not supported by the interleaved tensor accessor");
        return {};
    }

private:
    const uint32_t aligned_page_size = 0;

    // get_noc_addr without the note, for the library's transfer paths (see get_noc_addr). With a compile-time page
    // size, the address comes from a local InterleavedAddrGen whose page size the compiler sees, so the page offset
    // is a shift (or a few) rather than a multiply by a page size reloaded from memory, and accessors of one page size
    // share it for the same page id.
    FORCE_INLINE
    std::uint64_t transfer_noc_addr(const uint32_t id, const uint32_t offset, uint8_t noc) const {
        if constexpr (PageSizeCT != 0) {
            const InterleavedAddrGen<IsDram> addrgen{
                .bank_base_address = this->bank_base_address, .page_size = PageSizeCT};
            return addrgen.get_noc_addr(id, offset, noc);
        } else {
            return InterleavedAddrGen<IsDram>::get_noc_addr(id, offset, noc);
        }
    }

    friend struct tensor_accessor::detail::TransferAccess;
};
#endif

template <std::size_t CTA_OFFSET, std::size_t CRTA_OFFSET>
TensorAccessor(const TensorAccessorArgs<CTA_OFFSET, CRTA_OFFSET>& args, size_t)
    -> TensorAccessor<tensor_accessor::DistributionSpec<
        /* RankCT */ TensorAccessorArgs<CTA_OFFSET, CRTA_OFFSET>::RankCT,
        /* NumBanksCT */ TensorAccessorArgs<CTA_OFFSET, CRTA_OFFSET>::NumBanksCT,
        /* TensorShapeWrapper */
        typename tensor_accessor::ArrayWrapperTypeSelectorU32<
            !TensorAccessorArgs<CTA_OFFSET, CRTA_OFFSET>::tensor_shape_is_crta,
            TensorAccessorArgs<CTA_OFFSET, CRTA_OFFSET>::TensorShapeCTAOffset,
            TensorAccessorArgs<CTA_OFFSET, CRTA_OFFSET>::RankCT>::type,
        /* ShardShapeWrapper */
        typename tensor_accessor::ArrayWrapperTypeSelectorU32<
            !TensorAccessorArgs<CTA_OFFSET, CRTA_OFFSET>::shard_shape_is_crta,
            TensorAccessorArgs<CTA_OFFSET, CRTA_OFFSET>::ShardShapeCTAOffset,
            TensorAccessorArgs<CTA_OFFSET, CRTA_OFFSET>::RankCT>::type,
        /* BankCoordsWrapper */
        typename tensor_accessor::ArrayWrapperTypeSelectorPackedU16<
            !TensorAccessorArgs<CTA_OFFSET, CRTA_OFFSET>::bank_coords_is_crta,
            TensorAccessorArgs<CTA_OFFSET, CRTA_OFFSET>::BankCoordsCTAOffset,
            TensorAccessorArgs<CTA_OFFSET, CRTA_OFFSET>::NumBanksCT>::type,
        /* IsInterleaved */ !TensorAccessorArgs<CTA_OFFSET, CRTA_OFFSET>::is_sharded,
        /* IsDram */ TensorAccessorArgs<CTA_OFFSET, CRTA_OFFSET>::is_dram,
        /* IsShardContiguous */ TensorAccessorArgs<CTA_OFFSET, CRTA_OFFSET>::is_shard_contiguous>>;

// CTAD deduction guide for the Metal 2.0 binding-token ctor.
// Mirrors the (args, size_t) guide above. The token's ADDR_CRTA_OFFSET marks the
// binding's base-address slot; any runtime accessor fields start at the next word,
// so the TAA's CRTA_OFFSET is ADDR_CRTA_OFFSET/sizeof(u32)+1.
template <uint32_t CTA_OFFSET, uint32_t ADDR_CRTA_OFFSET>
TensorAccessor(tensor_accessor::TensorBindingToken<CTA_OFFSET, ADDR_CRTA_OFFSET>)
    -> TensorAccessor<tensor_accessor::DistributionSpec<
        /* RankCT */ TensorAccessorArgs<CTA_OFFSET, ADDR_CRTA_OFFSET / sizeof(uint32_t) + 1>::RankCT,
        /* NumBanksCT */ TensorAccessorArgs<CTA_OFFSET, ADDR_CRTA_OFFSET / sizeof(uint32_t) + 1>::NumBanksCT,
        /* TensorShapeWrapper */
        typename tensor_accessor::ArrayWrapperTypeSelectorU32<
            !TensorAccessorArgs<CTA_OFFSET, ADDR_CRTA_OFFSET / sizeof(uint32_t) + 1>::tensor_shape_is_crta,
            TensorAccessorArgs<CTA_OFFSET, ADDR_CRTA_OFFSET / sizeof(uint32_t) + 1>::TensorShapeCTAOffset,
            TensorAccessorArgs<CTA_OFFSET, ADDR_CRTA_OFFSET / sizeof(uint32_t) + 1>::RankCT>::type,
        /* ShardShapeWrapper */
        typename tensor_accessor::ArrayWrapperTypeSelectorU32<
            !TensorAccessorArgs<CTA_OFFSET, ADDR_CRTA_OFFSET / sizeof(uint32_t) + 1>::shard_shape_is_crta,
            TensorAccessorArgs<CTA_OFFSET, ADDR_CRTA_OFFSET / sizeof(uint32_t) + 1>::ShardShapeCTAOffset,
            TensorAccessorArgs<CTA_OFFSET, ADDR_CRTA_OFFSET / sizeof(uint32_t) + 1>::RankCT>::type,
        /* BankCoordsWrapper */
        typename tensor_accessor::ArrayWrapperTypeSelectorPackedU16<
            !TensorAccessorArgs<CTA_OFFSET, ADDR_CRTA_OFFSET / sizeof(uint32_t) + 1>::bank_coords_is_crta,
            TensorAccessorArgs<CTA_OFFSET, ADDR_CRTA_OFFSET / sizeof(uint32_t) + 1>::BankCoordsCTAOffset,
            TensorAccessorArgs<CTA_OFFSET, ADDR_CRTA_OFFSET / sizeof(uint32_t) + 1>::NumBanksCT>::type,
        /* IsInterleaved */ !TensorAccessorArgs<CTA_OFFSET, ADDR_CRTA_OFFSET / sizeof(uint32_t) + 1>::is_sharded,
        /* IsDram */ TensorAccessorArgs<CTA_OFFSET, ADDR_CRTA_OFFSET / sizeof(uint32_t) + 1>::is_dram,
        /* IsShardContiguous */
        TensorAccessorArgs<CTA_OFFSET, ADDR_CRTA_OFFSET / sizeof(uint32_t) + 1>::is_shard_contiguous,
        /* BindingId (op-to-op R/W inference): the token's ADDR_CRTA_OFFSET -- the byte offset of this
           binding's base-address word in the CRTA -- identifies the binding, threaded into the type so it
           survives to the NoC call site (see api/dataflow/buf_rw_note.h). The host resolves it straight to
           the bound buffer: the runtime wrote that buffer's address into this very CRTA word at enqueue. */
        ADDR_CRTA_OFFSET,
        /* PageSizeCT: the page size is the args' own */
        TensorAccessorArgs<CTA_OFFSET, ADDR_CRTA_OFFSET / sizeof(uint32_t) + 1>::PageSizeCT>>;

TensorAccessor(const tensor_accessor::NullTensorBindingToken&) -> TensorAccessor<tensor_accessor::NullDSpec>;

// Lets the static_assert in the matching ctor fire: without a guide, deduction fails first with an
// opaque "no matching function" error. NullDSpec is arbitrary; the ctor never compiles.
template <uint32_t CTA_OFFSET, uint32_t ADDR_RTA_OFFSET>
TensorAccessor(tensor_accessor::PerNodeTensorBindingToken<CTA_OFFSET, ADDR_RTA_OFFSET>)
    -> TensorAccessor<tensor_accessor::NullDSpec>;

template <std::size_t CTA_OFFSET, std::size_t CRTA_OFFSET>
TensorAccessor(const TensorAccessorArgs<CTA_OFFSET, CRTA_OFFSET>& args, size_t, uint32_t)
    -> TensorAccessor<tensor_accessor::DistributionSpec<
        /* RankCT */ TensorAccessorArgs<CTA_OFFSET, CRTA_OFFSET>::RankCT,
        /* NumBanksCT */ TensorAccessorArgs<CTA_OFFSET, CRTA_OFFSET>::NumBanksCT,
        /* TensorShapeWrapper */
        typename tensor_accessor::ArrayWrapperTypeSelectorU32<
            !TensorAccessorArgs<CTA_OFFSET, CRTA_OFFSET>::tensor_shape_is_crta,
            TensorAccessorArgs<CTA_OFFSET, CRTA_OFFSET>::TensorShapeCTAOffset,
            TensorAccessorArgs<CTA_OFFSET, CRTA_OFFSET>::RankCT>::type,
        /* ShardShapeWrapper */
        typename tensor_accessor::ArrayWrapperTypeSelectorU32<
            !TensorAccessorArgs<CTA_OFFSET, CRTA_OFFSET>::shard_shape_is_crta,
            TensorAccessorArgs<CTA_OFFSET, CRTA_OFFSET>::ShardShapeCTAOffset,
            TensorAccessorArgs<CTA_OFFSET, CRTA_OFFSET>::RankCT>::type,
        /* BankCoordsWrapper */
        typename tensor_accessor::ArrayWrapperTypeSelectorPackedU16<
            !TensorAccessorArgs<CTA_OFFSET, CRTA_OFFSET>::bank_coords_is_crta,
            TensorAccessorArgs<CTA_OFFSET, CRTA_OFFSET>::BankCoordsCTAOffset,
            TensorAccessorArgs<CTA_OFFSET, CRTA_OFFSET>::NumBanksCT>::type,
        /* IsInterleaved */ !TensorAccessorArgs<CTA_OFFSET, CRTA_OFFSET>::is_sharded,
        /* IsDram */ TensorAccessorArgs<CTA_OFFSET, CRTA_OFFSET>::is_dram,
        /* IsShardContiguous */ TensorAccessorArgs<CTA_OFFSET, CRTA_OFFSET>::is_shard_contiguous>>;

template <
    uint32_t RankCT,
    uint32_t NumBanksCT,
    typename TensorShapeWrapper,
    typename ShardShapeWrapper,
    typename BankCoordsWrapper,
    bool IsInterleaved,
    bool IsDram,
    bool IsShardContiguous>
TensorAccessor(
    tensor_accessor::DistributionSpec<
        RankCT,
        NumBanksCT,
        TensorShapeWrapper,
        ShardShapeWrapper,
        BankCoordsWrapper,
        IsInterleaved,
        IsDram,
        IsShardContiguous>,
    size_t,
    uint32_t)
    -> TensorAccessor<tensor_accessor::DistributionSpec<
        RankCT,
        NumBanksCT,
        TensorShapeWrapper,
        ShardShapeWrapper,
        BankCoordsWrapper,
        IsInterleaved,
        IsDram,
        IsShardContiguous>>;

namespace tensor_accessor::detail {
template <typename... Args, uint32_t... Indexes>
auto make_tensor_accessor_tuple(
    const std::tuple<Args...>& args, uint32_t address_rt_arg_index_start, std::integer_sequence<uint32_t, Indexes...>) {
    return std::make_tuple(
        TensorAccessor(std::get<Indexes>(args), get_arg_val<uint32_t>(address_rt_arg_index_start + Indexes))...);
}
}  // namespace tensor_accessor::detail

template <typename... Args>
auto make_tensor_accessor_tuple(const std::tuple<Args...>& args, uint32_t address_rt_arg_index_start) {
    return tensor_accessor::detail::make_tensor_accessor_tuple(
        args, address_rt_arg_index_start, std::make_integer_sequence<uint32_t, sizeof...(Args)>());
}

/**
 * @brief Map a tensor sequence (tuple of TensorBindingToken) to a tuple of TensorAccessor.
 *
 * A tuple of TensorBindingTokens is obtained from a TensorBindingSequence: host codegen emits
 * `tensor::<sequence_name>` as `std::tuple` of the named binding tokens. This helper
 * maps that sequence into a std::tuple of TensorAccessors, one per token, in the same order.
 *
 * Usage (typed tuple — compile-time index):
 *   auto accessor_tuple = make_tensor_accessors(tensor::inputs);
 *   noc.async_read(std::get<0>(accessor_tuple), ...);
 *
 * Usage (type-erased array — runtime index):
 *   auto accessor_tuple = make_tensor_accessors(tensor::inputs);
 *   auto accessor_array = make_abstract_tensor_accessor_wrappers(accessor_tuple);
 *   noc.async_read(accessor_array[i], ...);
 *
 * @param tokens constexpr tuple of TensorBindingTokens from a TensorBindingSequence
 *               (tensor::<sequence_name>).
 * @return std::tuple<TensorAccessor<...>, ...>, one per token, in sequence order.
 */
template <typename... Tokens>
auto make_tensor_accessors(const std::tuple<Tokens...>& tokens) {
    return std::apply([](const auto&... toks) { return std::make_tuple(TensorAccessor(toks)...); }, tokens);
}

/**
 * @brief AbstractTensorAccessorWrapper provides a unified interface over templated tensor accessors.
 *
 * The wrapper allows to use and iterate over different kinds of tensor accessors in a unified way.
 */
class AbstractTensorAccessorWrapper {
public:
    AbstractTensorAccessorWrapper() = default;

    template <typename Accessor>
    AbstractTensorAccessorWrapper(const Accessor& accessor) :
        accessor_ptr(&accessor),
        get_noc_addr_fn([](const void* accessor, uint32_t page_idx, uint32_t offset, uint8_t noc) {
            return static_cast<const Accessor*>(accessor)->get_noc_addr(page_idx, offset, noc);
        }),
        generated_noc_addr_fn(
            [](const void* accessor, bool write, bool may_push, uint32_t page_idx, uint32_t offset, uint8_t noc) {
                using tensor_accessor::detail::generated_noc_addr;
                using tensor_accessor::detail::TransferDir;
                const auto& a = *static_cast<const Accessor*>(accessor);
                if (write) {
                    return may_push ? generated_noc_addr<TransferDir::Write, true>(a, page_idx, offset, noc)
                                    : generated_noc_addr<TransferDir::Write>(a, page_idx, offset, noc);
                }
                return may_push ? generated_noc_addr<TransferDir::Read, true>(a, page_idx, offset, noc)
                                : generated_noc_addr<TransferDir::Read>(a, page_idx, offset, noc);
            }) {
        // Op-to-op R/W inference: past this point the accessor's type is erased, so a NoC transfer through the wrapper
        // can't name its tensor, and the wrapper can't tell which the kernel will do.
        tt_buf_rw::note_read_write<tt_buf_rw::binding_of<Accessor>>();
    }

    uint64_t get_noc_addr(uint32_t page_idx, uint32_t offset = 0, uint8_t noc = noc_index) const {
        return get_noc_addr_fn(accessor_ptr, page_idx, offset, noc);
    }

private:
    // The NoC traits' generated address for the wrapped accessor (tensor_accessor::detail::generated_noc_addr).
    template <tensor_accessor::detail::TransferDir Dir, bool MayPush>
    friend uint64_t tensor_accessor::detail::generated_noc_addr(
        const AbstractTensorAccessorWrapper& wrapper, uint32_t page_id, uint32_t offset, uint8_t noc);

    using GetNocAddrFn = uint64_t (*)(const void*, uint32_t, uint32_t, uint8_t);
    using GeneratedNocAddrFn = uint64_t (*)(const void*, bool, bool, uint32_t, uint32_t, uint8_t);

    const void* accessor_ptr = nullptr;
    GetNocAddrFn get_noc_addr_fn = nullptr;
    GeneratedNocAddrFn generated_noc_addr_fn = nullptr;
};

namespace tensor_accessor::detail {
template <typename... Accessors, uint32_t... Indexes>
auto make_abstract_tensor_accessor_wrappers(
    const std::tuple<Accessors...>& accessors, std::integer_sequence<uint32_t, Indexes...>)
    -> std::array<AbstractTensorAccessorWrapper, sizeof...(Accessors)> {
    return {AbstractTensorAccessorWrapper(std::get<Indexes>(accessors))...};
}
}  // namespace tensor_accessor::detail

// Wraps a tuple of templated tensor accessors into an array of AbstractTensorAccessorWrapper,
// allowing for easy iteration and runtime dispatch.
//
// CAUTION: each wrapper stores a pointer into `accessors`. The tuple must outlive the returned
// array; do not pass a temporary from make_tensor_accessors(...) straight through.
template <typename... Accessors>
auto make_abstract_tensor_accessor_wrappers(const std::tuple<Accessors...>& accessors) {
    return tensor_accessor::detail::make_abstract_tensor_accessor_wrappers(
        accessors, std::make_integer_sequence<uint32_t, sizeof...(Accessors)>());
}

// Adapters for experimental NoC APIs
template <typename Accessor>
struct PageView {
    const Accessor& accessor;
    explicit PageView(const Accessor& acc) : accessor(acc) {}

    uint64_t get_noc_addr(uint32_t page_id, uint32_t offset, uint8_t noc) const {
        return accessor.get_noc_addr(page_id, offset, noc);
    }
};

template <typename T>
struct noc_traits_t;
template <typename Accessor>
struct ShardView;

namespace tensor_accessor::detail {
// ShardView<Accessor>::ResolvedShard (see there). Only ShardView makes one and only the NoC traits read it.
template <typename Accessor>
class ShardEndpoint {
    friend struct ShardView<Accessor>;
    friend struct ::noc_traits_t<ShardEndpoint>;
    ShardEndpoint(uint64_t noc_addr, uint8_t noc) : noc_addr_(noc_addr), noc_(noc) {}
    uint64_t noc_addr_;
    uint8_t noc_;
};
}  // namespace tensor_accessor::detail

// Addresses a sharded tensor by shard: `{.shard_id, .offset_bytes}` names a byte range inside shard shard_id, which may
// be part of a page or span pages (a shard is contiguous on its core). For kernels built around shard ownership
// (gathering from or scattering to the shards' cores); kernels that work in pages address the tensor by page id.
template <typename Accessor>
struct ShardView {
    const Accessor& accessor;
    explicit ShardView(const Accessor& acc) : accessor(acc) {}

    bool is_local_shard(uint32_t shard_id, uint8_t noc) const { return accessor.is_local_shard(shard_id, noc); }
    uint64_t get_noc_addr(uint32_t shard_id, uint32_t offset, uint8_t noc) const {
        return accessor.get_shard_noc_addr(shard_id, offset, noc);
    }

    // The shard's resolved NoC address, looked up once. Transfers take `{.offset_bytes}` into the shard.
    // A kernel that moves many pieces of one shard pays the shard lookup once per shard instead of once per transfer.
    // Valid only on the NoC it was looked up for.
    using ResolvedShard = tensor_accessor::detail::ShardEndpoint<Accessor>;
    // The lookup is in software: it runs once per shard, so there is nothing for the address generator to walk.
    ResolvedShard shard(uint32_t shard_id, uint8_t noc) const {
        return ResolvedShard(tensor_accessor::detail::TransferAccess::shard(accessor, shard_id, 0, noc), noc);
    }
};

// Addresses the tensor by allocator bank: `{.bank_id, .offset_bytes}` names offset_bytes into the tensor's region of
// bank bank_id (an L1 bank's worker core, or a DRAM bank; the tensor's memory type picks which). Use it where the
// kernel already works in banks (e.g. a host-computed bank id per transfer) rather than pages or shards.
template <typename Accessor>
struct BankView {
    const Accessor& accessor;
    explicit BankView(const Accessor& acc) : accessor(acc) {}
};
// NOLINTEND(misc-unused-parameters)
