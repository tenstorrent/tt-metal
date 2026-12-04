/*
 * SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
 *
 * SPDX-License-Identifier: Apache-2.0
 */

// Lists every trained Ethernet port on every /dev/tenstorrent/N and the peer it trained against,
// read from the base firmware's boot results. Uses the ethdump.c thin driver.
#define main ethdump_main
#include "ethdump.c"
#undef main

int main(void) {
  for (int d = 0; d < 64; ++d) {
    char name[24];
    sprintf(name, "/dev/tenstorrent/%d", d);
    if (access(name, F_OK) != 0) break;
    bh_pcie_device_t* device = open_bh_pcie_device(name);
    for (unsigned x = 1; x <= 16; ++x) {
      if (x == 8 || x == 9) continue;
      set_tlb_xy(device, x, 1);
      uint32_t endpoint_id = tlb_read_u32(device, NIU_ADDR(0) + NOC_ENDPOINT_ID_OFFSET);
      if (!is_endpoint_id_ethernet(endpoint_id)) continue;
      if (tlb_read_u32(device, NIU_ADDR(0) + NIU_CFG_0_OFFSET) & NIU_CFG_0_HARVESTED) continue;
      volatile uint32_t* br = (volatile uint32_t*)set_tlb_addr(device, ETH_BOOT_RESULTS_ADDR);
      if (br[1] != 1) continue;
      uint32_t local = br[240], remote = br[248];
      printf("dev%d x=%-2u E%-2u loc=%u board=%x%08x mac=%06x:%06x -> remote loc=%u eth=%u board=%x%08x mac=%06x:%06x\n",
        d, x, (unsigned)(endpoint_id & 0xff), (local >> 8) & 0xff, br[241], br[242], br[243], br[244],
        (remote >> 8) & 0xff, (remote >> 16) & 0xff, br[249], br[250], br[251], br[252]);
    }
    close_bh_pcie_device(device);
  }
  return 0;
}
