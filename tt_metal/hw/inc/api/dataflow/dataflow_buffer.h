// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Arch-specific interface includes
#ifdef ARCH_QUASAR
#include "internal/tt-2xx/dataflow_buffer/dataflow_buffer_interface.h"
#include "internal/tt-2xx/dataflow_buffer/dataflow_buffer_init.h"  // For g_dfb_interface extern declaration

#ifndef COMPILE_FOR_TRISC
#include "internal/tt-2xx/quasar/overlay/llk_intf_api.hpp"
#endif
#else  // tt-1xx
#include "internal/circular_buffer_interface.h"
#endif

// PrefetcherPipe-relay checkpoint align, called from the RelayDFBBindingToken constructor on
// TRISC (unpack/pack). DM aligns in PrefetcherPipe::bind_relay().
#if defined(COMPILE_FOR_TRISC) && !defined(UCK_CHLKC_MATH) && !defined(UCK_CHLKC_ISOLATE_SFPU)
#include "internal/prefetcher_pipe_init.h"
#endif

#ifndef COMPILE_FOR_TRISC
#include "api/dataflow/noc.h"
#include "internal/profiler/noc_debugging_profiler.hpp"

#ifdef ARCH_QUASAR
template <dfb::AccessPattern Pap, dfb::AccessPattern Cap>
struct noc_traits_t<DataflowBuffer<Pap, Cap>>;
#else
template <>
struct noc_traits_t<DataflowBuffer>;
#endif
template <typename DFB>
struct DataflowBufferReadView;
#endif

#include "api/dataflow/dfb_binding_token.h"
#include "api/dataflow/dfb_access.h"
#include "api/debug/assert.h"
#include "api/debug/waypoint.h"
#include "api/lock.h"
#include "api/core_local_mem.h"
#include <type_traits>

namespace experimental {
class PrefetcherPipe;
}

#if __has_include("chlkc_descriptors.h")
#include "chlkc_descriptors.h"
#define DFB_DESCRIPTORS_DEFINED
#endif

// RAII scoped lock returned by DataflowBuffer::scoped_write_lock()/scoped_read_lock(). get_ptr() returns
// the write pointer for a write-lock and the read pointer for a read-lock, wrapped in a CoreLocalMem object.
// The CoreLocalMem object is mutable for a write-lock, const for a read-lock.
template <bool IsWrite, typename ReleaseFunc>
class DfbScopedLock {
public:
    inline __attribute__((always_inline)) DfbScopedLock(uint32_t pointer, ReleaseFunc release) :
        pointer_(pointer), release_(release) {}
    inline __attribute__((always_inline)) ~DfbScopedLock() { release_(); }

    DfbScopedLock(const DfbScopedLock&) = delete;
    DfbScopedLock(DfbScopedLock&&) = delete;
    DfbScopedLock& operator=(const DfbScopedLock&) = delete;
    DfbScopedLock& operator=(DfbScopedLock&&) = delete;

    template <typename T = uint32_t>
    [[nodiscard]] inline __attribute__((always_inline)) CoreLocalMem<std::conditional_t<IsWrite, T, const T>> get_ptr()
        const {
        return CoreLocalMem<std::conditional_t<IsWrite, T, const T>>(pointer_);
    }

private:
    uint32_t pointer_;
    ReleaseFunc release_;
};

template <bool IsWrite, typename ReleaseFunc>
[[nodiscard]] inline __attribute__((always_inline)) DfbScopedLock<IsWrite, ReleaseFunc> make_dfb_scoped_lock(
    uint32_t pointer, ReleaseFunc release) {
    return DfbScopedLock<IsWrite, ReleaseFunc>(pointer, release);
}

// UNPACK, PACK and, on Quasar, the isolate-SFPU thread have a DFB interface. On MATH a
// DataflowBuffer is just an id and the sync calls do nothing.
#if defined(COMPILE_FOR_TRISC) && defined(UCK_CHLKC_MATH)
#define DFB_IS_COMPUTE_MATH 1
#else
#define DFB_IS_COMPUTE_MATH 0
#endif

DFB_TEMPLATE_DECL
class DataflowBuffer {
#ifdef ARCH_QUASAR
    // Compile-time facts about the pattern pair. UNKNOWN (built from a raw id) reads them at
    // runtime instead and only supports rings with no BLOCKED side.
    static constexpr bool pattern_known = Pap != dfb::AccessPattern::UNKNOWN && Cap != dfb::AccessPattern::UNKNOWN;
    static constexpr bool producer_blocked = Pap == dfb::AccessPattern::BLOCKED;
    static constexpr bool consumer_blocked = Cap == dfb::AccessPattern::BLOCKED;
    // Split: one whole-block op is shared by all of this side's counters.
    static constexpr bool producer_split = producer_blocked && Cap == dfb::AccessPattern::STRIDED;
    static constexpr bool consumer_split = Pap == dfb::AccessPattern::STRIDED && consumer_blocked;
    // With a BLOCKED side every op must be exactly one whole block.
    static constexpr bool share_strict = producer_blocked || consumer_blocked;
#endif

public:
#ifdef ARCH_QUASAR
    using DFBInterface = LocalDFBInterface;
#else
    using DFBInterface = LocalCBInterface;
#endif

    // Preferred constructor for Metal 2.0 / ProgramSpec kernels.
    // Pass the named binding constant from kernel_bindings_generated.h:
    //   DataflowBuffer dfb(my_dfb_name);
#ifdef ARCH_QUASAR
    // The token carries the pattern pair: DataflowBuffer dfb(dfb::out) deduces it.
    DataflowBuffer(DFBBindingToken<Pap, Cap> token) : DataflowBuffer(static_cast<uint16_t>(token)) {
        store_node_ranges(token.node_ranges(), token.num_node_ranges());
    }
    // DataflowBuffer<> (UNKNOWN) accepts any token, e.g. std::optional<DataflowBuffer<>>::emplace(token).
    template <
        dfb::AccessPattern TokPap,
        dfb::AccessPattern TokCap,
        bool Agnostic = !pattern_known,
        std::enable_if_t<Agnostic, int> = 0>
    DataflowBuffer(DFBBindingToken<TokPap, TokCap> token) : DataflowBuffer(static_cast<uint16_t>(token)) {
        store_node_ranges(token.node_ranges(), token.num_node_ranges());
    }
    // A known pair rejects any other pair's token (otherwise it would silently convert to an id).
    template <
        dfb::AccessPattern TokPap,
        dfb::AccessPattern TokCap,
        bool Known = pattern_known,
        std::enable_if_t<Known && !(TokPap == Pap && TokCap == Cap), int> = 0>
    DataflowBuffer(DFBBindingToken<TokPap, TokCap>) = delete;
#else
    template <dfb::AccessPattern TokPap, dfb::AccessPattern TokCap>
    DataflowBuffer(DFBBindingToken<TokPap, TokCap> token) : DataflowBuffer(static_cast<uint16_t>(token)) {
        store_node_ranges(token.node_ranges(), token.num_node_ranges());
    }
#endif

    // Relay local DFB (CrossNode / PrefetcherPipe bridge to compute). Same runtime object;
    // the token type is how the host marks the binding as a relay at compile time.
    // For PrefetcherPipe relays on TRISC, construction snaps the borrowed local iface to the
    // durable checkpoint via a launch-msg slot lookup keyed by token.prefetcher_pipe_id()
#ifdef ARCH_QUASAR
    DataflowBuffer(RelayDFBBindingToken<Pap, Cap> token) : DataflowBuffer(static_cast<uint16_t>(token)) {
        align_relay_to_prefetcher_pipe(token);
    }
    // DataflowBuffer<> (UNKNOWN) accepts any relay token.
    template <
        dfb::AccessPattern TokPap,
        dfb::AccessPattern TokCap,
        bool Agnostic = !pattern_known,
        std::enable_if_t<Agnostic, int> = 0>
    DataflowBuffer(RelayDFBBindingToken<TokPap, TokCap> token) : DataflowBuffer(static_cast<uint16_t>(token)) {
        align_relay_to_prefetcher_pipe(token);
    }
    // A known pair rejects any other pair's relay token.
    template <
        dfb::AccessPattern TokPap,
        dfb::AccessPattern TokCap,
        bool Known = pattern_known,
        std::enable_if_t<Known && !(TokPap == Pap && TokCap == Cap), int> = 0>
    DataflowBuffer(RelayDFBBindingToken<TokPap, TokCap>) = delete;
#else
    template <dfb::AccessPattern TokPap, dfb::AccessPattern TokCap>
    DataflowBuffer(RelayDFBBindingToken<TokPap, TokCap> token) : DataflowBuffer(static_cast<uint16_t>(token)) {
        align_relay_to_prefetcher_pipe(token);
    }
#endif

    // Low-level constructor: prefer DFBBindingToken / RelayDFBBindingToken for new kernel code.
    DataflowBuffer(uint16_t logical_dfb_id);

    uint16_t get_id() const { return logical_dfb_id_; }

    // Returns the size of each entry in the DFB
    uint32_t get_entry_size() const;
    uint32_t get_stride_size() const;
    // Returns the total number of entries that can be stored in the DFB
    uint32_t get_total_num_entries() const;
    // Total L1 backing for the global ring (num_entries * entry_size), in bytes.
    uint32_t get_total_size_bytes() const;

    // --- Quasar (tt-2xx) depth / L1 extent queries ---------------------------------
    //
    // A logical DFB on Quasar may use multiple hardware tile counters (TCs) on one RISC
    // (round-robin via tc_idx over tc_slots[0..num_tcs_to_rr-1]). Each TC has its own
    // base_addr and ring extent (limit on DM; ring_size on TRISC). These getters expose
    // three measurement scopes; see also DFB L1 layout diagrams (STRIDED vs ALL).
    //
    //  (1) get_total_*     — entire DFB: num_entries credits, num_entries * entry_size L1.
    //
    //  (2) get_local_*     — active TC only (tc_slots[tc_idx]):
    //        get_local_num_entries()  HW credit depth (buf_capacity) for this TC.
    //        get_local_size_bytes()   linear address interval [base, limit) / ring_size
    //                                 for this TC alone.
    //
    //      local_size_bytes is ONE contiguous L1 interval, but the entries *owned* by this
    //      TC are often NOT adjacent inside it — tile counters can have discontiguous L1:
    //
    //      STRIDED (e.g. 4Sx1S: stride_in_entries = num_producers):
    //        Global ring is interleaved: physical slot (e, p) = e*P + p.
    //        Each TC walks its column with stride_size (= entry_size * P):
    //
    //          L1:  [P0@e0][P1@e0][P2@e0][P3@e0][P0@e1][P1@e1]...
    //          TC0:  ^              ^              ^         (every P-th entry)
    //
    //        TC0's [base0, limit0) spans the full linear ring byte length, but its owned
    //        tiles sit P-1 foreign slots apart — discontiguous within that interval.
    //
    //      ALL (e.g. 4Sx1A: stride_in_entries = 1):
    //        Each TC owns a contiguous block of capacity entries; bases step by
    //        capacity * entry_size:
    //
    //          L1:  [ TC0: cap entries ][ TC1: cap entries ][ TC2: ... ][ TC3: ... ]
    //
    //        Here each TC's owned tiles ARE contiguous within its local interval.
    //
    //  (3) get_ring_span_* — bounding box across ALL TC slots on this RISC:
    //        Contiguous L1 from tc_slots[0].base through the end of the last TC ring
    //        (limit[last] - base[0] on DM; base[last] + ring_size[last] - base[0] on TRISC).
    //        get_ring_span_num_entries() = ring_span_bytes / entry_size (address slots in
    //        that bounding interval, not per-TC owned entry count).
    //
    //        ring_span is the minimal contiguous L1 interval covering every TC window.
    //        In STRIDED layouts TC bases are staggered by entry_size with overlapping
    //        windows; in ALL layouts TC blocks are disjoint and packed. Neither layout
    //        guarantees that every byte in ring_span belongs to one TC's owned entries
    //        (STRIDED: foreign interleaved slots; ALL: only the active TC's block is
    //        "yours" at a given time during round-robin).
    //
    // On tt-1xx (WH/BH) there is no per-TC view; all four getters alias get_total_*.
    uint32_t get_local_num_entries() const;
    uint32_t get_local_size_bytes() const;
    uint32_t get_ring_span_bytes() const;
    uint32_t get_ring_span_num_entries() const;

    // Tiles per op on this side: the block when this side is BLOCKED, block / stride when only the
    // other side is, else 1. With a BLOCKED side every reserve/push/wait/pop must pass this count.
    // MATH returns 1 here, so compute kernels keep the dest handshake per tile, not per share.
    // On tt-1xx (WH/BH) every op moves one contiguous entry, so all four return 1.
    uint16_t get_producer_share() const;
    uint16_t get_consumer_share() const;
    // Spacing between the entries of one op (1 = contiguous). Only a STRIDED side facing BLOCKED
    // consumers/producers has a stride > 1. copy_tile / pack_tile apply it to their tile index
    // themselves (llk_unpack_A / llk_pack); DM NoC transfers (offset_bytes) multiply by it, and so do
    // raw L1 reads except on a bank-major ring (see get_read_ptr).
    uint16_t get_producer_stride_tiles() const;
    uint16_t get_consumer_stride_tiles() const;

    // Explicit sync APIs
    void reserve_back(uint16_t num_entries) { reserve_back_impl(num_entries); }
    void push_back(uint16_t num_entries) { push_back_impl(num_entries); }
    void wait_front(uint16_t num_entries) { wait_front_impl(num_entries); }
    void pop_front(uint16_t num_entries) { pop_front_impl(num_entries); }
    // Explicit sync APIs end

#if defined(ARCH_QUASAR) && !defined(COMPILE_FOR_TRISC)
    // Test-only free helpers (defined in internal/tt-2xx/dataflow_buffer_test_helpers.h,
    // NOT part of the public DFB API). Granted friend access to advance the
    // implicit-sync shadow state alongside the HW counter. See that header for
    // semantics + usage rules.
    template <dfb::AccessPattern P, dfb::AccessPattern C>
    friend void preload_posted_counter(DataflowBuffer<P, C>&, uint16_t);
    template <dfb::AccessPattern P, dfb::AccessPattern C>
    friend void preload_acked_counter(DataflowBuffer<P, C>&, uint16_t);
    template <dfb::AccessPattern P, dfb::AccessPattern C>
    friend void preload_posted_cursor(DataflowBuffer<P, C>&, uint16_t);
    template <dfb::AccessPattern P, dfb::AccessPattern C>
    friend void preload_acked_cursor(DataflowBuffer<P, C>&, uint16_t);
    template <dfb::AccessPattern P, dfb::AccessPattern C>
    friend void preload_counters_lockstep(DataflowBuffer<P, C>&, uint16_t);
#endif

#ifndef COMPILE_FOR_TRISC
#ifndef ARCH_QUASAR
    bool pages_reservable_at_back(int32_t num_pages) const;
    bool pages_available_at_front(int32_t num_pages) const;
#endif
#endif

#ifdef DFB_DESCRIPTORS_DEFINED
    // JIT descriptor values from chlkc_descriptors.h (indexed by logical_dfb_id_).
    // PACK TRISC uses pack_* arrays; UNPACK/MATH TRISC and DM use unpack_*.
    constexpr uint32_t get_tile_size() const {
#if defined(UCK_CHLKC_PACK)
        return pack_tile_size[logical_dfb_id_];
#else
        return unpack_tile_size[logical_dfb_id_];
#endif
    }

    constexpr uint32_t get_tile_r_dim() const {
#if defined(UCK_CHLKC_PACK)
        return pack_tile_r_dim[logical_dfb_id_];
#else
        return unpack_tile_r_dim[logical_dfb_id_];
#endif
    }

    constexpr uint32_t get_tile_c_dim() const {
#if defined(UCK_CHLKC_PACK)
        return pack_tile_c_dim[logical_dfb_id_];
#else
        return unpack_tile_c_dim[logical_dfb_id_];
#endif
    }

    constexpr uint32_t get_tile_hw() const { return get_tile_r_dim() * get_tile_c_dim(); }

    constexpr uint32_t get_tile_num_faces() const {
#if defined(UCK_CHLKC_PACK)
        return pack_tile_num_faces[logical_dfb_id_];
#else
        return unpack_tile_num_faces[logical_dfb_id_];
#endif
    }

    constexpr uint32_t get_face_r_dim() const {
#if defined(UCK_CHLKC_PACK)
        return pack_tile_face_r_dim[logical_dfb_id_];
#else
        return unpack_tile_face_r_dim[logical_dfb_id_];
#endif
    }

    constexpr uint32_t get_partial_face() const {
#if defined(UCK_CHLKC_PACK)
        return pack_partial_face[logical_dfb_id_];
#else
        return unpack_partial_face[logical_dfb_id_];
#endif
    }

    constexpr uint32_t get_narrow_tile() const {
#if defined(UCK_CHLKC_PACK)
        return pack_narrow_tile[logical_dfb_id_];
#else
        return unpack_narrow_tile[logical_dfb_id_];
#endif
    }

    constexpr uint32_t get_num_faces_r_dim() const {
#if defined(UCK_CHLKC_PACK)
        return pack_num_faces_r_dim[logical_dfb_id_];
#else
        return unpack_num_faces_r_dim[logical_dfb_id_];
#endif
    }

    constexpr uint32_t get_num_faces_c_dim() const {
#if defined(UCK_CHLKC_PACK)
        return pack_num_faces_c_dim[logical_dfb_id_];
#else
        return unpack_num_faces_c_dim[logical_dfb_id_];
#endif
    }

    constexpr DataFormat get_dataformat() const {
#if defined(UCK_CHLKC_PACK)
        return static_cast<DataFormat>(pack_dst_format[logical_dfb_id_]);
#else
        return static_cast<DataFormat>(unpack_src_format[logical_dfb_id_]);
#endif
    }

#if !defined(UCK_CHLKC_PACK)
    constexpr DataFormat get_unpack_dst_format() const {
        return static_cast<DataFormat>(unpack_dst_format[logical_dfb_id_]);
    }
#endif

// pack_* format arrays are only emitted for PACK TRISC and DM (see genfiles.cpp).
#if defined(UCK_CHLKC_PACK) || (!defined(UCK_CHLKC_MATH) && !defined(UCK_CHLKC_UNPACK))
    constexpr DataFormat get_pack_src_format() const {
        return static_cast<DataFormat>(pack_src_format[logical_dfb_id_]);
    }
#endif

#if !defined(UCK_CHLKC_MATH) && !defined(UCK_CHLKC_UNPACK)
    constexpr DataFormat get_pack_dst_format() const {
        return static_cast<DataFormat>(pack_dst_format[logical_dfb_id_]);
    }
#endif

#endif  // DFB_DESCRIPTORS_DEFINED

#ifdef COMPILE_FOR_TRISC
    uint32_t get_tile_address(uint32_t tile_index);

    // Reads one scalar element from a tile at specified tile_index. element_offset is an index into the tile as a T[]
    // array from its L1 base address (not a byte offset); each step is sizeof(T) bytes
    // (default T=uint32_t → 4-byte words).
    // Values are mailbox-broadcast to all TRISC threads as a zero-extended uint32_t; MATH/PACK cast back to T.
    template <typename T = uint32_t>
    T read_tile_value(uint32_t tile_index, uint32_t element_offset);
#endif

    // Deprecated no-op: on Quasar firmware finishes every DFB once the kernel returns; on WH/BH there is
    // nothing to drain.
    void finish() {}

#ifndef COMPILE_FOR_TRISC
    // Waits for writes out of this DFB to land. On Quasar firmware already does this for implicit-sync
    // writes at kernel exit; kernels barrier their own explicit writes.
    // On WH/BH this should not be used if the read into/write out of the DFB uses transaction ids because the
    // transaction ids are not tracked. Instead, use noc.async_write_barrier<NocOptions::TXN_ID>({.trid = trid})
    void write_barrier(const Noc& noc) const { write_barrier_impl(noc); }
#endif

    // Peek current FIFO cursors (byte address / arch units). Use for local entry data access —
    // prefer holding a scoped_write_lock/scoped_read_lock when poking L1. Prefer noc.h for Class 1
    // transfers (pass the DFB).
    // On Quasar DM, this returns the uncached alias temporarily until we figure out a long term
    // cache strategy.
    // On a bank-major BLOCKED ring on Quasar only the cursor's entry is at this address; a compute kernel
    // reads the other entries of an op through get_tile_address and writes them with pack_tile.
    uint32_t get_write_ptr() const { return get_write_ptr_impl() + L1_UNCACHED_OFFSET; }
    uint32_t get_read_ptr() const { return get_read_ptr_impl() + L1_UNCACHED_OFFSET; }

#if defined(COMPILE_FOR_TRISC) && defined(ARCH_QUASAR) && (defined(UCK_CHLKC_UNPACK) || defined(UCK_CHLKC_PACK))
    // Quasar operand at this hart's current cursor (read cursor on unpack, write cursor on pack), in tile units.
    // The cursor counts DFB entries; an entry may hold several tiles (e.g. one tilize block), so scale by tiles per
    // entry.
    template <typename Operand>
    [[nodiscard]] Operand operand_at_cursor() const {
        static_assert(Operand::tile_words != 0, "DataflowBuffer operand: this format has no L1 tile size");
        const auto& dfb = local_dfb_interface_;
#ifdef UCK_CHLKC_UNPACK
        std::uint32_t tile_idx = dfb.tc_slots[dfb.tc_idx].rd_entry_idx;
#else
        std::uint32_t tile_idx = dfb.tc_slots[dfb.tc_idx].wr_entry_idx;
#endif
        const std::uint32_t tiles_per_entry = dfb.entry_size / Operand::tile_words;
        ASSERT(tiles_per_entry != 0 && tiles_per_entry * Operand::tile_words == dfb.entry_size);
        // A stride of several multi-tile entries is not one tile step: only contiguous rings may hold more.
        ASSERT(tiles_per_entry == 1 || dfb.stride_size_tiles == 1);
        tile_idx *= tiles_per_entry;
        ASSERT(tile_idx <= 0xFFFF);  // LLKOperand::entry_idx is 16 bits
        return Operand{dfb.tc_slots[0].base_addr, tile_idx, dfb.stride_size_tiles};
    }
#endif

#ifdef COMPILE_FOR_TRISC
    // Returns the LLKOperand pointing to the front (reading address) of the DFB
    // Functionalities meant to be used with LLKOperand for LLK 2.0
    // Take the operand after wait_front(n) and before pop_front(): it names the waited entries.
    // Quasar: {ring base (one buffer descriptor covers the ring), current read tile, stride in tiles}, no -1.
    //
    // Parameters:
    // - Operand: The LLKOperand type to return. (hint: use LLKOperandFrom<dfb::token>)
    template <typename Operand>
    [[nodiscard]] Operand front() const {
#ifdef ARCH_QUASAR
#ifdef UCK_CHLKC_UNPACK
        return operand_at_cursor<Operand>();
#else
        // The 2.0 ops read the front on the unpack TRISC only. The SFPU thread can also own a DFB end; its case gets
        // added with the first SFPU-thread 2.0 op.
        return Operand{0};
#endif
#elif DFB_IS_COMPUTE_MATH
        return Operand{0};
#else
        return Operand{(get_read_ptr_impl() >> (4 - cb_addr_shift)) - 1};
#endif
    }

    // Returns the LLKOperand pointing to the back (writing address) of the DFB
    // Functionalities meant to be used with LLKOperand for LLK 2.0
    // Take the operand after reserve_back(n) and before push_back(): it names the reserved entries.
    // Quasar: {ring base (one buffer descriptor covers the ring), current write tile, stride in tiles}, no -1.
    //
    // Parameters:
    // - Operand: The LLKOperand type to return. (hint: use LLKOperandFrom<dfb::token>)
    template <typename Operand>
    [[nodiscard]] Operand back() const {
#ifdef ARCH_QUASAR
#ifdef UCK_CHLKC_PACK
        return operand_at_cursor<Operand>();
#else
        // The 2.0 ops write the back on the pack TRISC only. The SFPU thread can also own a DFB end; its case gets
        // added with the first SFPU-thread 2.0 op.
        return Operand{0};
#endif
#elif DFB_IS_COMPUTE_MATH
        return Operand{0};
#else
        return Operand{(get_write_ptr_impl() >> (4 - cb_addr_shift)) - 1};
#endif
    }
#endif

#ifndef ARCH_QUASAR
    // WH/BH only — mutate FIFO cursor state (rewind / jump / hold-wr style surgery).
    // Not for peeks: use get_*_ptr. Not declared on Quasar (redesign Classes 2–5).
    void evil_set_write_ptr(uint32_t addr);
    void evil_set_read_ptr(uint32_t addr);
#endif

    // Lock num_entries entries starting at the write_ptr (scoped_write_lock) or read_ptr (scoped_read_lock).
    // Both:
    //   - Flag any NOC write into the locked entries as WRITE_TO_LOCKED_DFB.
    //   - On Quasar, invalidate the L2 cache range on acquire.
    // In addition, scoped_write_lock also flushes on release.
    //
    // get_ptr() hands out the UNCACHED alias on Quasar DM, matching get_write_ptr()/get_read_ptr(), so
    // CPU accesses through the lock reach TL1 directly.
    [[nodiscard]] auto scoped_write_lock(uint16_t num_entries = 1) {
        const ScopedLockRegion region = lock_acquire_impl<true>(num_entries);
        return make_dfb_scoped_lock<true>(region.start + L1_UNCACHED_OFFSET, [this, region, num_entries]() {
            lock_release_impl<true>(region, num_entries);
        });
    }
    [[nodiscard]] auto scoped_read_lock(uint16_t num_entries = 1) {
        const ScopedLockRegion region = lock_acquire_impl<false>(num_entries);
        return make_dfb_scoped_lock<false>(region.start + L1_UNCACHED_OFFSET, [this, region, num_entries]() {
            lock_release_impl<false>(region, num_entries);
        });
    }

private:
    void reserve_back_impl(uint16_t num_entries);
    void push_back_impl(uint16_t num_entries);
    void wait_front_impl(uint16_t num_entries);
    void pop_front_impl(uint16_t num_entries);
    uint32_t get_write_ptr_impl() const;
    uint32_t get_read_ptr_impl() const;
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_TRISC) && !DFB_IS_COMPUTE_MATH
    // DFB_TRISC_ROLE_* bits: the kernel's compile-time table when it has this DFB, else the runtime mask.
    uint8_t trisc_roles() const;
#endif

    // On a TRISC, set this thread's counters to the PrefetcherPipe's saved position.
    template <dfb::AccessPattern TokPap, dfb::AccessPattern TokCap>
    void align_relay_to_prefetcher_pipe([[maybe_unused]] RelayDFBBindingToken<TokPap, TokCap> token) {
#if defined(COMPILE_FOR_TRISC) && !defined(UCK_CHLKC_MATH) && !defined(UCK_CHLKC_ISOLATE_SFPU)
        if (token.prefetcher_pipe_id() != RelayDFBBindingToken<TokPap, TokCap>::NO_PREFETCHER_PIPE) {
            ::experimental::align_local_dfb_to_prefetcher_pipe_slot(
                logical_dfb_id_, token.prefetcher_pipe_id(), get_consumer_share());
        }
#endif
    }

#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
    static constexpr uint32_t L1_UNCACHED_OFFSET = MEM_L1_UNCACHED_BASE;
#else
    static constexpr uint32_t L1_UNCACHED_OFFSET = 0;
#endif

    // NOC APIs do not accept uncached addresses, but this is private so not exposed to kernels.
    uint32_t get_noc_write_addr() const { return get_write_ptr_impl(); }
    uint32_t get_noc_read_addr() const { return get_read_ptr_impl(); }
    // L1 address of the entry at page-order address `addr`.
    uint32_t entry_addr(uint32_t addr) const;

#ifndef COMPILE_FOR_TRISC
    friend struct noc_traits_t<DFB_CLASS>;
    friend struct noc_traits_t<DataflowBufferReadView<DFB_CLASS>>;

    void write_barrier_impl(const Noc& noc) const;
#ifdef ARCH_QUASAR
    void write_barrier_impl(uint8_t noc_id) const;
#endif
#endif

    struct ScopedLockRegion {
        uint32_t start;  // first locked address = the write/read pointer at acquire
        uint32_t base;   // wrap base  (Quasar tc_slot base; WH/BH ring base)
        uint32_t limit;  // wrap limit (Quasar tc_slot limit; WH/BH fifo_limit)
    };
    template <bool is_write>
    ScopedLockRegion lock_acquire_impl(uint16_t num_entries);
    template <bool is_write>
    void lock_release_impl(ScopedLockRegion region, uint16_t num_entries);

#ifdef ARCH_QUASAR
#ifndef COMPILE_FOR_TRISC
    friend class Noc;  // grants Noc::async_read/write access to prepare_*/commit_*
    // PrefetcherPipe::pop_front waits on relay consumer acks by calling wait_relay_consumer_caught_up
    friend class experimental::PrefetcherPipe;

    uint32_t prepare_implicit_read(uint32_t num_tiles);
    void commit_implicit_read(uint32_t num_tiles);

    uint32_t prepare_implicit_write(uint32_t num_tiles);
    void commit_implicit_write(uint32_t num_tiles);

    // Relay handoff (pipe-private): spin until consumer acked has caught producer posted
    // on every RR TC this object owns. After push_back(N) in the relay loop, the
    // outstanding gap is those N entries.
    void wait_relay_consumer_caught_up() const;
#endif  // !COMPILE_FOR_TRISC
#endif  // ARCH_QUASAR

    constexpr uint32_t address_units_to_bytes(uint32_t units) const { return units << cb_addr_shift; }

    uint16_t logical_dfb_id_;

    // Watcher: the nodes this DFB exists on, for checking multicasts into it. Only a DFB built from a binding token
    // knows them; one built from a bare id is not checked.
#if defined(DEBUG_SANITIZE_NOC_ENABLED)
    const DebugNodeRange* node_ranges_ = nullptr;
    uint32_t num_node_ranges_ = 0;
#endif
    void store_node_ranges(
        [[maybe_unused]] const DebugNodeRange* node_ranges, [[maybe_unused]] uint32_t num_node_ranges) {
#if defined(DEBUG_SANITIZE_NOC_ENABLED)
        node_ranges_ = node_ranges;
        num_node_ranges_ = num_node_ranges;
#endif
    }

#if defined(ARCH_QUASAR) && !DFB_IS_COMPUTE_MATH
    uint16_t stride_tiles_cache_ = 1;
    uint16_t peer_share_cache_ = 1;
#endif
#ifdef ARCH_QUASAR
    // The stride the host serialized for this hart, in entries.
    uint16_t wire_stride_tiles() const;
    template <bool IsProducer>
    uint16_t side_share() const;
    template <bool IsProducer>
    uint16_t side_stride_tiles() const;
#if !defined(COMPILE_FOR_TRISC)
    // ALL consumers: a DM producer posts every op to all of its counters. Compile-time except
    // for UNKNOWN, which reads the wire flag.
    bool producer_broadcast() const;
#endif
#endif

#if !DFB_IS_COMPUTE_MATH
    DFBInterface& local_dfb_interface_;
#endif

#if defined(ARCH_QUASAR) && !defined(COMPILE_FOR_TRISC)
    // Implicit-sync progress is kept per DFB per hart, not per object, so every copy and temporary built
    // from this id advances the same count (see DFBImplicitProgress).
    DFBImplicitProgress& implicit_progress() const { return g_dfb_progress[logical_dfb_id_]; }
#endif
};

#ifndef COMPILE_FOR_TRISC

#ifdef ARCH_QUASAR
template <dfb::AccessPattern Pap, dfb::AccessPattern Cap>
struct noc_traits_t<DataflowBuffer<Pap, Cap>> {
#else
template <>
struct noc_traits_t<DataflowBuffer> {
#endif

    // Alias the struct defined in noc.h so that noc_traits_t<DataflowBuffer>::src/dst_args_type
    // stays consistent with the DFB-specific Noc overload signatures.
    using src_args_type = DataflowBufferArgs;
    using dst_args_type = DataflowBufferArgs;

    struct dst_args_mcast_type {
        uint32_t noc_x_start{};
        uint32_t noc_y_start{};
        uint32_t noc_x_end{};
        uint32_t noc_y_end{};
        uint32_t offset_bytes{};
    };
    template <Noc::AddressType address_type>
    static auto src_addr(const DFB_CLASS& src, const Noc&, const src_args_type& args) {
        static_assert(
            address_type == Noc::AddressType::LOCAL_L1,
            "DataflowBuffer without mcast range can only be used as L1 source");
        // Use cached addresses for NOC APIs
        return src.get_noc_read_addr() + args.offset_bytes;
    }
    template <Noc::AddressType address_type>
    static auto dst_addr(const DFB_CLASS& dst, const Noc& noc, const dst_args_type& args) {
        static_assert(
            address_type == Noc::AddressType::LOCAL_L1,
            "DataflowBuffer without mcast range can only be used as L1 destination");
        // Use cached addresses for NOC APIs
        return dst.get_noc_write_addr() + args.offset_bytes;
    }
    template <Noc::AddressType address_type>
    static auto dst_addr_mcast(const DFB_CLASS& dst, const Noc& noc, const dst_args_mcast_type& args) {
        static_assert(
            address_type == Noc::AddressType::NOC, "DataflowBuffer with mcast range cannot be used as L1 destination");
        // Use cached addresses for NOC APIs
        return multicast_addr(noc, args, dst.get_noc_write_addr());
    }
    // The rectangle's multicast address for local_addr, offset_bytes past it; shared with the read-pointer view.
    static uint64_t multicast_addr(const Noc& noc, const dst_args_mcast_type& args, uint32_t local_addr) {
        return ::get_noc_multicast_addr(
            args.noc_x_start,
            args.noc_y_start,
            args.noc_x_end,
            args.noc_y_end,
            local_addr + args.offset_bytes,
            noc.get_noc_id());
    }
    // The nodes the DFB exists on, which Noc::async_write_multicast checks the rectangle against with Watcher.
    static DebugMulticastNodeSet multicast_node_set([[maybe_unused]] const DFB_CLASS& dst) {
#if defined(DEBUG_SANITIZE_NOC_ENABLED)
        return {.ranges = dst.node_ranges_, .num_ranges = dst.num_node_ranges_};
#else
        return {};
#endif
    }
};

// A DataflowBuffer as a multicast destination at its read pointer rather than its write pointer, for a block the
// receivers hold where the sender's read pointer is: read_ptr_view(dfb).
template <typename DFB>
struct DataflowBufferReadView {
    const DFB& dfb;
};

template <typename DFB>
constexpr DataflowBufferReadView<DFB> read_ptr_view(const DFB& dfb) {
    return {dfb};
}

template <typename DFB>
struct noc_traits_t<DataflowBufferReadView<DFB>> {
    using dst_args_mcast_type = typename noc_traits_t<DFB>::dst_args_mcast_type;

    template <Noc::AddressType address_type>
    static auto dst_addr_mcast(
        const DataflowBufferReadView<DFB>& dst, const Noc& noc, const dst_args_mcast_type& args) {
        static_assert(
            address_type == Noc::AddressType::NOC, "DataflowBuffer with mcast range cannot be used as L1 destination");
        // Use cached addresses for NOC APIs
        return noc_traits_t<DFB>::multicast_addr(noc, args, dst.dfb.get_noc_read_addr());
    }
    // The address is the DFB's, so it is checked against the DFB's nodes.
    static DebugMulticastNodeSet multicast_node_set(const DataflowBufferReadView<DFB>& dst) {
        return noc_traits_t<DFB>::multicast_node_set(dst.dfb);
    }
};

#ifdef ARCH_QUASAR
template <dfb::AccessPattern Pap, dfb::AccessPattern Cap>
inline constexpr bool noc_zero_l1_endpoint_v<DataflowBuffer<Pap, Cap>> = true;
#else
template <>
inline constexpr bool noc_zero_l1_endpoint_v<DataflowBuffer> = true;
#endif

#endif

// Arch-specific _impl bodies for DataflowBuffer member functions
#ifdef ARCH_QUASAR
#include "internal/tt-2xx/dataflow_buffer.inl"
#else
#include "internal/tt-1xx/dataflow_buffer.inl"
#endif

#ifndef COMPILE_FOR_TRISC
#ifdef ARCH_QUASAR
#include "internal/tt-2xx/noc_zero_l1.inl"
#else
#include "internal/tt-1xx/noc_zero_l1.inl"
#endif
#include "internal/noc_zero_dram.inl"
#endif
