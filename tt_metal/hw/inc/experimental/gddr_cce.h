// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdint.h>
#include "dev_mem_map.h"
#include "hostdev/dram_cce_spa_routes.h"
#include "internal/risc_attribs.h"

#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DRISC)

namespace experimental {

inline __attribute__((always_inline)) volatile tt_l1_ptr DramCceSpaRoutes* dram_cce_spa_routes() {
    return reinterpret_cast<volatile tt_l1_ptr DramCceSpaRoutes*>(MEM_DRISC_SPA_ROUTES_BASE);
}

// The host writes each core's route table, so the destination instance alone selects the D2D port.
inline __attribute__((always_inline)) uint64_t gddr_cce_address(uint32_t dram_chiplet_index, uint64_t offset) {
    if (dram_chiplet_index >= DRAM_CCE_SPA_ROUTES_MAX_INSTANCES) {
        __builtin_trap();
    }
    volatile tt_l1_ptr DramCceSpaRoutes* routes = dram_cce_spa_routes();
    const uint32_t port = routes->gddr_d2d[dram_chiplet_index];
    return routes->gddr_d2d_base[port] + static_cast<uint64_t>(dram_chiplet_index) * routes->gddr_instance_stride +
           offset;
}

inline __attribute__((always_inline)) void gddr_cce_read(
    uint32_t dram_chiplet_index, uint64_t offset, uint32_t l1_address, uint32_t num_words) {
    const volatile uint32_t* src =
        reinterpret_cast<volatile const uint32_t*>(gddr_cce_address(dram_chiplet_index, offset));
    volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_address);
    for (uint32_t i = 0; i < num_words; i++) {
        dst[i] = src[i];
    }
}

inline __attribute__((always_inline)) void gddr_cce_write(
    uint32_t dram_chiplet_index, uint64_t offset, uint32_t l1_address, uint32_t num_words) {
    const volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile const tt_l1_ptr uint32_t*>(l1_address);
    volatile uint32_t* dst = reinterpret_cast<volatile uint32_t*>(gddr_cce_address(dram_chiplet_index, offset));
    for (uint32_t i = 0; i < num_words; i++) {
        dst[i] = src[i];
    }
}

inline __attribute__((always_inline)) uint64_t dram_cce_sram_address(uint32_t dram_cce_index, uint64_t offset) {
    volatile tt_l1_ptr DramCceSpaRoutes* routes = dram_cce_spa_routes();
    return routes->sram_spa_base + static_cast<uint64_t>(dram_cce_index) * routes->sram_tile_stride + offset;
}

// Peripheral I/O chiplet HSIO tile `hsio`, CCE `eth_cce` SRAM at `offset` (a CCE-relative offset, as the Peripheral I/O
// chiplet host and HAL use). DRAM chiplet 1 reaches it over its D2D link and DRAM chiplet 0 through DRAM chiplet 1.
// Valid only on a package with a Peripheral I/O chiplet.
inline __attribute__((always_inline)) uint64_t
ether_chiplet_hsio_sram_address(uint32_t hsio, uint32_t eth_cce, uint64_t offset) {
    volatile tt_l1_ptr DramCceSpaRoutes* routes = dram_cce_spa_routes();
    return routes->ether_chiplet_sram_base + static_cast<uint64_t>(hsio) * routes->ether_chiplet_tile_stride +
           static_cast<uint64_t>(eth_cce) * routes->eth_cce_sram_size + offset;
}

inline __attribute__((always_inline)) void ether_chiplet_hsio_sram_write_uint32(
    uint32_t hsio, uint32_t eth_cce, uint64_t offset, uint32_t value) {
    *reinterpret_cast<volatile uint32_t*>(ether_chiplet_hsio_sram_address(hsio, eth_cce, offset)) = value;
}

inline __attribute__((always_inline)) uint32_t
ether_chiplet_hsio_sram_read_uint32(uint32_t hsio, uint32_t eth_cce, uint64_t offset) {
    return *reinterpret_cast<volatile uint32_t*>(ether_chiplet_hsio_sram_address(hsio, eth_cce, offset));
}

inline __attribute__((always_inline)) void dram_cce_sram_write_uint32(
    uint32_t dram_cce_index, uint64_t offset, uint32_t value) {
    *reinterpret_cast<volatile uint32_t*>(dram_cce_sram_address(dram_cce_index, offset)) = value;
}

inline __attribute__((always_inline)) void dram_cce_sram_write(
    uint32_t dram_cce_index, uint64_t offset, uint32_t l1_address, uint32_t num_words) {
    const volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile const tt_l1_ptr uint32_t*>(l1_address);
    volatile uint32_t* dst = reinterpret_cast<volatile uint32_t*>(dram_cce_sram_address(dram_cce_index, offset));
    for (uint32_t i = 0; i < num_words; i++) {
        dst[i] = src[i];
    }
}

}  // namespace experimental

#endif
