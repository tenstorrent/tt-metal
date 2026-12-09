// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stddef.h>
#include <stdint.h>

// SPA routes for one Peripheral I/O chiplet ethernet core (one HSIO tile, both CCEs). The host writes it at
// MEM_IERISC_SPA_ROUTES_BASE during idle-ethernet firmware load, from the descriptor's ether_chiplet and
// dram_chiplet_channels blocks, so device code holds no package constants.
//
// HSIO SRAM:             hsio_sram_base + hsio * hsio_tile_stride + eth_cce * eth_cce_sram_size
// DRAM chiplet CCE SRAM: dram_cce_sram_base + global_dram_cce * dram_cce_sram_stride   (Peripheral I/O chiplet
//                        D2D BAR1)
// DRAM chiplet GDDR:     dram_chiplet_gddr_base[dram_chiplet]                         (through this package's D2D)
inline constexpr uint32_t ETH_CCE_SPA_ROUTES_MAX_DRAM_CHIPLETS = 4;

struct EthCceSpaRoutes {
    uint64_t hsio_sram_base;
    uint64_t hsio_tile_stride;
    uint64_t eth_cce_sram_size;
    uint64_t dram_cce_sram_base;
    uint64_t dram_cce_sram_stride;
    uint64_t dram_chiplet_gddr_base[ETH_CCE_SPA_ROUTES_MAX_DRAM_CHIPLETS];
    uint32_t hsio;               // this core's HSIO tile
    uint32_t num_hsio;           // HSIO tiles with a programmed window
    uint32_t num_dram_chiplets;  // valid dram_chiplet_gddr_base entries
    uint32_t reserved;
};

static_assert(sizeof(EthCceSpaRoutes) == 88);
