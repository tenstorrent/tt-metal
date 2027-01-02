// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#if defined(COMPILE_FOR_TRISC) && !defined(ARCH_QUASAR)
#error "GlobalSemaphore is only available to data-movement kernels, and to compute kernels on Quasar"
#endif

#include <cstdint>

#include "api/dataflow/global_semaphore_binding_token.h"

#if defined(COMPILE_FOR_TRISC)

#include "api/compute/common.h"
#include "api/compute/experimental/cluster_semaphore.h"

/**
 * @brief GlobalSemaphore in a Quasar compute kernel: the local methods of the data-movement class below, with
 * the same names. No NoC, multicast or fabric methods.
 *
 * Construct it from the generated binding token:
 *   GlobalSemaphore ready(global_sem::ready);
 * It is this node's copy of the semaphore: one L1 word that the node's data-movement cores and compute
 * threads all reach.
 *
 * How each side updates the word:
 *  - compute threads: a RISC-V atomic add (up(), and the subtract of down()).
 *  - data-movement cores: a NoC atomic increment.
 * A count shared by both sides relies on those two being atomic against each other on an L1 word, as the
 * Quasar watcher assert claim does (api/debug/assert.h).
 *
 * Contract:
 *  - Any number of producers call up(). One consumer (a single thread on the node) calls down().
 *  - Every thread of every NEO runs kernel_main: select the one consumer thread in the kernel.
 *  - up() and down() are available on the UNPACK and PACK threads only. Both first wait until this thread's
 *    own engine work has finished (for PACK, including its L1 writes). So up() publishes data that is in
 *    L1, and down() releases a slot after the read of it finished.
 *  - wait_min(), wait(), value(), set() and address() work on every compute thread, the math thread and the
 *    SFPU thread included.
 *  - The waits block the calling RISC; the engine instructions it issues afterwards run after the wait.
 *  - set() is a plain store and wait() can miss a value that changes quickly. Use them only while nothing
 *    else is changing the semaphore.
 */
class GlobalSemaphore {
    // up() and down() need this thread's engine-done wait, which only the UNPACK and PACK threads have.
#if defined(TRISC_UNPACK) || defined(TRISC_PACK)
    static constexpr bool kEngineThread = true;
#else
    static constexpr bool kEngineThread = false;
#endif

public:
    /**
     * @brief Binds this node's copy of the GlobalSemaphore behind a generated token.
     * @param token global_sem::<accessor_name>, from the kernel's GlobalSemaphoreBinding.
     */
    explicit ALWI GlobalSemaphore(const GlobalSemaphoreBindingToken& token) :
        l1_addr_(get_common_arg_val<std::uint32_t>(token.crta_offset_)) {}

    /**
     * @brief Adds v atomically, after this thread's engine work has finished. UNPACK and PACK threads only.
     * @param v The amount to add.
     */
    template <bool engine_thread = kEngineThread>
    ALWI void up(std::uint32_t v = 1) {
        add_after_engine_done<engine_thread>(v);
    }

    /**
     * @brief Waits until the value is at least v, then subtracts v atomically, after this thread's engine
     * work has finished. UNPACK and PACK threads only. Only one thread may call down() on a given semaphore.
     * @param v The amount to take.
     */
    template <bool engine_thread = kEngineThread>
    ALWI void down(std::uint32_t v = 1) {
        wait_min(v);
        add_after_engine_done<engine_thread>(0u - v);
    }

    /**
     * @brief Waits until the value is at least v. Does not change it.
     * @param v The minimum value to wait for.
     */
    ALWI void wait_min(std::uint32_t v) const {
        WAYPOINT("NSMW");
        while (value() < v) {
        }
        WAYPOINT("NSMD");
    }

    /**
     * @brief Reads the current value from L1, so it can be polled.
     * @return The value. Any L1 read this thread has cached is dropped first.
     */
    ALWI std::uint32_t value() const {
        invalidate_l1_cache();
        return *word();
    }

    /**
     * @brief Advanced: waits until the value equals v exactly. Does not change it.
     * @param v The value to wait for.
     */
    ALWI void wait(std::uint32_t v) const {
        WAYPOINT("NSW");
        while (value() != v) {
        }
        WAYPOINT("NSD");
    }

    /**
     * @brief Advanced: writes v. Not atomic.
     * @param v The value to write.
     */
    ALWI void set(std::uint32_t v) { *word() = v; }

    /**
     * @brief Advanced: the semaphore's L1 address, the host's GlobalSemaphore::address().
     * @return The address, the same on every node the semaphore was created on.
     */
    ALWI std::uint32_t address() const { return l1_addr_; }

private:
    ALWI volatile tt_l1_ptr std::uint32_t* word() const {
        return reinterpret_cast<volatile tt_l1_ptr std::uint32_t*>(l1_addr_);
    }

    template <bool engine_thread>
    ALWI void add_after_engine_done(std::uint32_t v) {
        static_assert(
            engine_thread, "GlobalSemaphore::up() and down() are available on the UNPACK and PACK threads only");
#if defined(TRISC_UNPACK) || defined(TRISC_PACK)
        ckernel::ClusterSemaphore::wait_engine_done();
        __atomic_fetch_add(word(), v, __ATOMIC_SEQ_CST);
#endif
    }

    std::uint32_t l1_addr_;
};

#else  // data-movement kernels

#include <type_traits>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/semaphore_dm_impl.h"
#include "internal/risc_attribs.h"

// The runtime defines ROUTING_MODE in kernels built with fabric enabled. FABRIC_2D selects mesh addressing,
// otherwise line addressing is used. Quasar has no fabric yet.
#if defined(ROUTING_MODE) && !defined(ARCH_QUASAR)
#define GLOBAL_SEMAPHORE_FABRIC 1
#endif

#if defined(GLOBAL_SEMAPHORE_FABRIC)
#if defined(FABRIC_2D)
#include "tt_metal/fabric/hw/inc/mesh/api.h"
#else
#include "tt_metal/fabric/hw/inc/linear/api.h"
#endif
#include "tt_metal/fabric/hw/inc/noc_addr.h"

namespace global_semaphore_detail {
template <typename T>
inline constexpr bool is_fabric_sender_v = tt::tt_fabric::common::experimental::is_edm_sender_v<T> ||
                                           tt::tt_fabric::common::experimental::is_mux_sender_v<T> ||
                                           tt::tt_fabric::common::experimental::is_fabric_mux_v2_sender_v<T>;

#if defined(FABRIC_2D)
namespace fabric_api = tt::tt_fabric::mesh::experimental;
#else
namespace fabric_api = tt::tt_fabric::linear::experimental;
#endif
}  // namespace global_semaphore_detail
#endif

/**
 * @brief A semaphore that kernels can share across programs and chips.
 *
 * Construct it from the generated binding token in Metal 2.0 kernels, and from the semaphore's L1 address in
 * other kernels:
 *   GlobalSemaphore a(global_sem::my_sem);               // Metal 2.0
 *   GlobalSemaphore b(get_common_arg_val<uint32_t>(0));  // Non-Metal-2.0 only
 * The address is the same on every core and chip the semaphore was created on, so the remote calls only need
 * the destination core.
 *
 * Use it as a counter. Producers call up(), on this core, another core, or another chip. One consumer (a single
 * thread on one core) calls down() or wait_min(). up() and down() are atomic, so increments that arrive at the
 * same time are not lost.
 *
 * Advanced: set() and wait() are plain stores and loads. set() can overwrite an increment that is still in
 * flight, and wait() can miss a value that changes quickly. Only use them when nothing else is changing the
 * semaphore at the same time, and don't mix them with down() on the same semaphore.
 *
 * The fabric calls (to other chips) are available in kernels built with fabric enabled, on Wormhole and Blackhole.
 */
class GlobalSemaphore {
public:
    // Metal 2.0: from the generated binding token, global_sem::<accessor_name>.
    explicit FORCE_INLINE GlobalSemaphore(const GlobalSemaphoreBindingToken& token) :
        l1_addr_(get_common_arg_val<uint32_t>(token.crta_offset_)) {}

    // Non-Metal-2.0: from the semaphore's L1 address (the host's GlobalSemaphore::address(), passed as a
    // runtime arg). Metal 2.0 kernels must use the binding token and never pass the address.
    explicit FORCE_INLINE GlobalSemaphore(uint32_t l1_addr) : l1_addr_(l1_addr) {}

    // ---- This core's copy ----

    // Adds v atomically.
    FORCE_INLINE void up(uint32_t v = 1) { semaphore_detail::up<CORE_TYPE>(l1_addr_, SCOPE, v); }

    // Waits until the value is at least v, then subtracts v atomically. On Quasar, only one thread may call
    // down() on a given semaphore.
    FORCE_INLINE void down(uint32_t v = 1) {
#if defined(ARCH_QUASAR)
        // The Quasar program-semaphore down() takes a lock in the program's semaphore region, which does not
        // cover this address. With a single consumer, waiting then decrementing atomically is enough.
        wait_min(v);
        noc_semaphore_inc(::get_noc_addr(l1_addr_), 0u - v);
        noc_async_atomic_barrier();
#else
        semaphore_detail::down<CORE_TYPE>(l1_addr_, SCOPE, v);
#endif
    }

    // Waits until the value is at least v.
    FORCE_INLINE void wait_min(uint32_t v) const { semaphore_detail::wait_min<CORE_TYPE>(l1_addr_, SCOPE, v); }

    // Reads the current value from L1 (not cached), so it can be polled.
    FORCE_INLINE uint32_t value() const { return semaphore_detail::load(l1_addr_, SCOPE); }

    // Advanced: waits until the value equals v exactly.
    FORCE_INLINE void wait(uint32_t v) const { semaphore_detail::wait<CORE_TYPE>(l1_addr_, SCOPE, v); }

    // Advanced: writes v. Not atomic.
    FORCE_INLINE void set(uint32_t v) { semaphore_detail::set<CORE_TYPE>(l1_addr_, SCOPE, v); }

    // Advanced: the semaphore's L1 address (the host's GlobalSemaphore::address()), the same on every core and chip.
    // An escape hatch, only for interop with fabric APIs that take the address (packet headers, CCL helpers) and for
    // existing kernels ported to Metal 2.0 that use it directly. Avoid it otherwise: use the methods of this class.
    FORCE_INLINE uint32_t address() const { return l1_addr_; }

    // ---- Another core on the same chip (NoC) ----

    template <bool posted = false>
    FORCE_INLINE void up(
        const Noc& noc, uint32_t noc_x, uint32_t noc_y, uint32_t v = 1, uint8_t vc = NOC_UNICAST_WRITE_VC) {
        const uint64_t dst = ::get_noc_addr(noc_x, noc_y, l1_addr_, noc.get_noc_id());
        noc_semaphore_inc<posted>(dst, v, noc.get_noc_id(), vc);
    }

    // ---- A rectangle of cores on the same chip (NoC multicast) ----

    // Copies this core's value to every core in the rectangle, so call set() first.
    // Pass NocOptions::MCAST_INCL_SRC if this core is in the rectangle.
    template <NocOptions opts = NocOptions::DEFAULT>
    FORCE_INLINE void set_multicast(
        const Noc& noc,
        uint32_t x_start,
        uint32_t y_start,
        uint32_t x_end,
        uint32_t y_end,
        uint32_t num_dests,
        bool linked = false) {
        semaphore_detail::set_multicast<opts>(l1_addr_, noc, x_start, y_start, x_end, y_end, num_dests, linked);
    }

    FORCE_INLINE void inc_multicast(
        const Noc& noc,
        uint32_t x_start,
        uint32_t y_start,
        uint32_t x_end,
        uint32_t y_end,
        uint32_t v,
        uint32_t num_dests) {
        semaphore_detail::inc_multicast(l1_addr_, noc, x_start, y_start, x_end, y_end, v, num_dests);
    }

#if defined(GLOBAL_SEMAPHORE_FABRIC)
    // ---- Another chip (fabric) ----

    // Destination chips: hop counts on a 1D line or ring, device and mesh ids on a 2D mesh.
#if defined(FABRIC_2D)
    struct ToChip {
        uint8_t dst_dev_id;
        uint16_t dst_mesh_id;
    };
    struct ToChips {
        uint8_t dst_dev_id;
        uint16_t dst_mesh_id;
        uint8_t e;
        uint8_t w;
        uint8_t n;
        uint8_t s;
    };
#else
    struct ToChip {
        uint8_t num_hops;
    };
    struct ToChips {
        uint8_t start_distance;
        uint8_t range;
    };
#endif

private:
    template <typename T>
    static constexpr bool is_chip_target_v = std::is_same_v<T, ToChip> || std::is_same_v<T, ToChips>;

public:
    // Like the NoC up(), but for core (noc_x, noc_y) on another chip. Pass ToChip for one chip or ToChips for
    // several. noc_x and noc_y are coordinates on `noc`.

    template <
        typename FabricSender,
        typename ChipTarget,
        typename =
            std::enable_if_t<global_semaphore_detail::is_fabric_sender_v<FabricSender> && is_chip_target_v<ChipTarget>>>
    FORCE_INLINE void up(
        FabricSender& sender,
        volatile PACKET_HEADER_TYPE* hdr,
        ChipTarget chip,
        const Noc& noc,
        uint32_t noc_x,
        uint32_t noc_y,
        uint32_t v = 1,
        bool flush = true) {
        const tt::tt_fabric::NocUnicastAtomicIncCommandHeader cmd{fabric_noc_addr(noc_x, noc_y, noc), v, flush};
#if defined(FABRIC_2D)
        if constexpr (std::is_same_v<ChipTarget, ToChip>) {
            tt::tt_fabric::mesh::experimental::fabric_unicast_noc_unicast_atomic_inc(
                &sender, hdr, chip.dst_dev_id, chip.dst_mesh_id, cmd);
        } else {
            tt::tt_fabric::mesh::experimental::fabric_multicast_noc_unicast_atomic_inc(
                &sender, hdr, chip.dst_dev_id, chip.dst_mesh_id, mcast_range(chip), cmd);
        }
#else
        if constexpr (std::is_same_v<ChipTarget, ToChip>) {
            tt::tt_fabric::linear::experimental::fabric_unicast_noc_unicast_atomic_inc(
                &sender, hdr, cmd, chip.num_hops);
        } else {
            tt::tt_fabric::linear::experimental::fabric_multicast_noc_unicast_atomic_inc(
                &sender, hdr, cmd, chip.start_distance, chip.range);
        }
#endif
    }

#if defined(FABRIC_2D)
    // Sends on every connection in a route; each connection already knows its destination chip.
    FORCE_INLINE void up(
        tt::tt_fabric::RoutingPlaneConnectionManager& mgr,
        uint8_t route_id,
        const Noc& noc,
        uint32_t noc_x,
        uint32_t noc_y,
        uint32_t v = 1,
        bool flush = true) {
        tt::tt_fabric::mesh::experimental::fabric_unicast_noc_unicast_atomic_inc(
            mgr,
            route_id,
            tt::tt_fabric::NocUnicastAtomicIncCommandHeader{fabric_noc_addr(noc_x, noc_y, noc), v, flush});
    }
#else
    // Sends on every connection in a route; num_hops[i] is the hop count for connection i.
    FORCE_INLINE void up(
        tt::tt_fabric::RoutingPlaneConnectionManager& mgr,
        uint8_t route_id,
        uint8_t* num_hops,
        const Noc& noc,
        uint32_t noc_x,
        uint32_t noc_y,
        uint32_t v = 1,
        bool flush = true) {
        tt::tt_fabric::linear::experimental::fabric_unicast_noc_unicast_atomic_inc(
            mgr,
            route_id,
            tt::tt_fabric::NocUnicastAtomicIncCommandHeader{fabric_noc_addr(noc_x, noc_y, noc), v, flush},
            num_hops);
    }
#endif

    // Writes size_bytes from src to dst on the target chip, then increments the semaphore on core (noc_x, noc_y)
    // there, in one packet. The data lands before the increment. src and dst take the same types and args as
    // Noc::async_write (for example a CoreLocalMem or Scratchpad as src).
    template <
        typename FabricSender,
        typename ChipTarget,
        typename Src,
        typename Dst,
        typename =
            std::enable_if_t<global_semaphore_detail::is_fabric_sender_v<FabricSender> && is_chip_target_v<ChipTarget>>>
    FORCE_INLINE void write_and_up(
        FabricSender& sender,
        volatile PACKET_HEADER_TYPE* hdr,
        ChipTarget chip,
        const Noc& noc,
        const Src& src,
        const typename noc_traits_t<Src>::src_args_type& src_args,
        const Dst& dst,
        const typename noc_traits_t<Dst>::dst_args_type& dst_args,
        uint32_t size_bytes,
        uint32_t noc_x,
        uint32_t noc_y,
        uint32_t v = 1,
        bool flush = true) {
        const auto src_l1_addr =
            static_cast<uint32_t>(noc_traits_t<Src>::template src_addr<Noc::AddressType::LOCAL_L1>(src, noc, src_args));
        const uint64_t payload_noc_addr =
            noc_traits_t<Dst>::template dst_addr<Noc::AddressType::NOC>(dst, noc, dst_args);
        const tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader cmd{
            payload_noc_addr, fabric_noc_addr(noc_x, noc_y, noc), v, flush};
#if defined(FABRIC_2D)
        if constexpr (std::is_same_v<ChipTarget, ToChip>) {
            tt::tt_fabric::mesh::experimental::fabric_unicast_noc_fused_unicast_with_atomic_inc(
                &sender, hdr, chip.dst_dev_id, chip.dst_mesh_id, src_l1_addr, size_bytes, cmd);
        } else {
            tt::tt_fabric::mesh::experimental::fabric_multicast_noc_fused_unicast_with_atomic_inc(
                &sender, hdr, chip.dst_dev_id, chip.dst_mesh_id, mcast_range(chip), src_l1_addr, size_bytes, cmd);
        }
#else
        if constexpr (std::is_same_v<ChipTarget, ToChip>) {
            tt::tt_fabric::linear::experimental::fabric_unicast_noc_fused_unicast_with_atomic_inc(
                &sender, hdr, src_l1_addr, size_bytes, cmd, chip.num_hops);
        } else {
            tt::tt_fabric::linear::experimental::fabric_multicast_noc_fused_unicast_with_atomic_inc(
                &sender, hdr, src_l1_addr, size_bytes, cmd, chip.start_distance, chip.range);
        }
#endif
    }

    // For loops that signal many times: fill the packet header once here, then send it with up_with_state().
    template <typename ChipTarget, typename = std::enable_if_t<is_chip_target_v<ChipTarget>>>
    FORCE_INLINE void up_set_state(
        volatile PACKET_HEADER_TYPE* hdr,
        ChipTarget chip,
        const Noc& noc,
        uint32_t noc_x,
        uint32_t noc_y,
        uint32_t v = 1,
        bool flush = true) {
        constexpr auto mask = UnicastAtomicIncUpdateMask::All;
        const tt::tt_fabric::NocUnicastAtomicIncCommandHeader cmd{fabric_noc_addr(noc_x, noc_y, noc), v, flush};
#if defined(FABRIC_2D)
        if constexpr (std::is_same_v<ChipTarget, ToChip>) {
            tt::tt_fabric::mesh::experimental::fabric_unicast_noc_unicast_atomic_inc_set_state<mask>(
                hdr, chip.dst_dev_id, chip.dst_mesh_id, cmd);
        } else {
            tt::tt_fabric::mesh::experimental::fabric_multicast_noc_unicast_atomic_inc_set_state<mask>(
                hdr, chip.dst_dev_id, chip.dst_mesh_id, mcast_range(chip), cmd);
        }
#else
        if constexpr (std::is_same_v<ChipTarget, ToChip>) {
            tt::tt_fabric::linear::experimental::fabric_unicast_noc_unicast_atomic_inc_set_state<mask>(
                hdr, chip.num_hops, cmd);
        } else {
            tt::tt_fabric::linear::experimental::fabric_multicast_noc_unicast_atomic_inc_set_state<mask>(
                hdr, chip.start_distance, chip.range, cmd);
        }
#endif
    }

    // Submits a header prepared by up_set_state(). Pass the same ChipTarget given to up_set_state():
    // up_with_state<ToChips>(sender, hdr) after a multicast set-state.
    template <
        typename ChipTarget = ToChip,
        typename FabricSender,
        typename =
            std::enable_if_t<is_chip_target_v<ChipTarget> && global_semaphore_detail::is_fabric_sender_v<FabricSender>>>
    FORCE_INLINE void up_with_state(FabricSender& sender, volatile PACKET_HEADER_TYPE* hdr) {
        if constexpr (std::is_same_v<ChipTarget, ToChip>) {
            global_semaphore_detail::fabric_api::fabric_unicast_noc_unicast_atomic_inc_with_state<
                UnicastAtomicIncUpdateMask::None>(&sender, hdr);
        } else {
            global_semaphore_detail::fabric_api::fabric_multicast_noc_unicast_atomic_inc_with_state<
                UnicastAtomicIncUpdateMask::None>(&sender, hdr);
        }
    }

    // Same, but changes the target core on each send.
    template <
        typename ChipTarget = ToChip,
        typename FabricSender,
        typename =
            std::enable_if_t<is_chip_target_v<ChipTarget> && global_semaphore_detail::is_fabric_sender_v<FabricSender>>>
    FORCE_INLINE void up_with_state(
        FabricSender& sender, volatile PACKET_HEADER_TYPE* hdr, const Noc& noc, uint32_t noc_x, uint32_t noc_y) {
        const tt::tt_fabric::NocUnicastAtomicIncCommandHeader cmd{fabric_noc_addr(noc_x, noc_y, noc), 0};
        if constexpr (std::is_same_v<ChipTarget, ToChip>) {
            global_semaphore_detail::fabric_api::fabric_unicast_noc_unicast_atomic_inc_with_state<
                UnicastAtomicIncUpdateMask::DstAddr>(&sender, hdr, cmd);
        } else {
            global_semaphore_detail::fabric_api::fabric_multicast_noc_unicast_atomic_inc_with_state<
                UnicastAtomicIncUpdateMask::DstAddr>(&sender, hdr, cmd);
        }
    }
#endif

private:
    static constexpr ProgrammableCoreType CORE_TYPE = ProgrammableCoreType::TENSIX;
    static constexpr SemScope SCOPE = SemScope::EXTERNAL;

#if defined(GLOBAL_SEMAPHORE_FABRIC)
#if defined(FABRIC_2D)
    static FORCE_INLINE tt::tt_fabric::mesh::experimental::MeshMcastRange mcast_range(const ToChips& chip) {
        return tt::tt_fabric::mesh::experimental::MeshMcastRange{chip.e, chip.w, chip.n, chip.s};
    }
#endif
    FORCE_INLINE uint64_t fabric_noc_addr(uint32_t noc_x, uint32_t noc_y, const Noc& noc) const {
        return safe_get_noc_addr(noc_x, noc_y, l1_addr_, noc.get_noc_id());
    }
#endif
    uint32_t l1_addr_;
};

#endif  // COMPILE_FOR_TRISC
