/*
 * SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
 *
 * SPDX-License-Identifier: Apache-2.0
 */

// Host-side setup and counters for the X280 raw-Ethernet TX benchmark
// (tt_metal/fabric/experimental/x280/tests/device/test_x280_eth_raw_tx_hw.cpp), built on the
// ethdump.c thin driver. <dev> is the /dev/tenstorrent index; <x> is the Ethernet tile's NoC0 X.
//
//   ethraw tx-setup <dev> <x>                    quiet TT-link keepalives on all TXQs, program TX header entry 9
//   ethraw rx-setup <dev> <x>                    RXQ2 raw + wrapping ring at RING_ADDR, classifier sends everything to RXQ2
//   ethraw stats <dev> <x>                       TXQ2 / RXQ2 counters
//   ethraw dump-rx <dev> <x> <n>                 print the first n frames in the RX ring
//   ethraw host-tx <dev> <x> <bytes> <count>     host-driven TXQ2 baseline over PCIe
#define main ethdump_main
#include "ethdump.c"
#undef main

#define RING_ADDR 0x40000u
#define RING_SIZE 0x20000u
#define TX_BUF_ADDR 0x40000u
#define TXHDR_ID 9u
#define ETHERTYPE_SPIKE 0x88B5u

#define ETH_TXQ_STATUS_OFFSET 0x08
#define ETH_TXQ_MAX_PKT_SIZE_BYTES_OFFSET 0x0C
#define ETH_TXQ_TRANSFER_CNT_OFFSET 0x30
#define ETH_TXQ_PKT_START_CNT_OFFSET 0x34
#define ETH_TXQ_PKT_END_CNT_OFFSET 0x3C
#define ETH_TXQ_WORD_CNT_OFFSET 0x40
#define ETH_RXQ_BYTE_CNT_OFFSET 0x04
#define ETH_RXQ_WORD_CNT_OFFSET 0x14
#define ETH_RXQ_PKT_START_CNT_OFFSET 0x24
#define ETH_RXQ_PKT_END_CNT_OFFSET 0x28

static void select_tile(bh_pcie_device_t* device, unsigned x) {
  set_ethernet_x(device, x);
  volatile uint32_t* br = (volatile uint32_t*)set_tlb_addr(device, ETH_BOOT_RESULTS_ADDR);
  if (br[1] != 1) FATAL("port at x=%u is not up (status %u)", x, (unsigned)br[1]);
}

static void tx_setup(bh_pcie_device_t* device) {
  for (uint32_t q = 0; q < 3; ++q) {
    tlb_write_u32(device, TXQ_ADDR(q) + ETH_TXQ_CTRL_OFFSET, 8u);
    tlb_write_u32(device, TXQ_ADDR(q) + ETH_TXQ_REMOTE_SEQ_TIMEOUT_OFFSET, ~0u);
  }
  uint32_t hdr = TXPKT_CFG_ADDR(TXHDR_ID);
  tlb_write_u32(device, hdr + TXPKT_CFG_INSERT_CTL_OFFSET, 0);
  for (uint32_t i = TXPKT_CFG_MAC_SA_OFFSET; i < TXPKT_CFG_MAC_SA_OFFSET + 0x10; i += 4) {
    tlb_write_u32(device, hdr + i, tlb_read_u32(device, TXPKT_CFG_ADDR(0) + i));
  }
  tlb_write_u32(device, hdr + TXPKT_CFG_USE_ETHERTYPE_OFFSET, (ETHERTYPE_SPIKE << 16) | 1u);
  printf("tx-setup done; TXQ2 max packet size %u bytes\n",
    (unsigned)tlb_read_u32(device, TXQ_ADDR(2) + ETH_TXQ_MAX_PKT_SIZE_BYTES_OFFSET));
}

static void rx_setup(bh_pcie_device_t* device) {
  tlb_write_u32(device, RXCLASS_OVERRIDE_DECISION_ADDR, RXCLASS_OVERRIDE_DECISION_DROP);
  uint32_t rxq = RXQ_ADDR(2);
  tlb_write_u32(device, rxq + ETH_RXQ_CTRL_OFFSET, 4u); // raw RX mode, ring wraps (nobody consumes it)
  tlb_write_u32(device, rxq + ETH_RXQ_BUF_START_WORD_ADDR_OFFSET, RING_ADDR >> 4);
  tlb_write_u32(device, rxq + ETH_RXQ_BUF_SIZE_WORDS_OFFSET, RING_SIZE >> 4);
  tlb_write_u32(device, rxq + ETH_RXQ_HDR_CTRL_OFFSET, 0);
  tlb_write_u32(device, rxq + ETH_RXQ_BUF_PTR_OFFSET, 0);
  tlb_write_u32(device, RXCLASS_TCAM_FLUSH, 1);
  tlb_write_u32(device, RXCLASS_USER_DEFINED_ETHERTYPE_ADDR(0), 0xFFFF0800);
  tlb_write_u32(device, RXCLASS_USER_DEFINED_ETHERTYPE_ADDR(1), 0xFFFF86DD);
  tlb_write_u32(device, RXCLASS_MAC_RX_ROUTING_ADDR, RXCLASS_MAC_RX_ROUTING_FROM_ACTIONS);
  tlb_write_u32(device, RXCLASS_NO_MATCH_ACTIONS_ADDR, RXCLASS_NO_MATCH_ACTIONS_PREPEND_HW_METADATA + RXCLASS_NO_MATCH_ACTIONS_TO_RXQ(2));
  tlb_write_u32(device, RXCLASS_OVERRIDE_DECISION_ADDR, RXCLASS_OVERRIDE_DECISION_ACCEPT);
  printf("rx-setup done; ring 0x%x..0x%x\n", RING_ADDR, RING_ADDR + RING_SIZE);
}

static void stats(bh_pcie_device_t* device) {
  uint32_t t = TXQ_ADDR(2), r = RXQ_ADDR(2);
  printf("TXQ2 transfer=%u pkt_start=%u pkt_end=%u words=%u status=0x%x\n",
    (unsigned)tlb_read_u32(device, t + ETH_TXQ_TRANSFER_CNT_OFFSET),
    (unsigned)tlb_read_u32(device, t + ETH_TXQ_PKT_START_CNT_OFFSET),
    (unsigned)tlb_read_u32(device, t + ETH_TXQ_PKT_END_CNT_OFFSET),
    (unsigned)tlb_read_u32(device, t + ETH_TXQ_WORD_CNT_OFFSET),
    (unsigned)tlb_read_u32(device, t + ETH_TXQ_STATUS_OFFSET));
  printf("RXQ2 pkt_start=%u pkt_end=%u bytes=%u words=%u drops=%u buf_ptr=0x%x\n",
    (unsigned)tlb_read_u32(device, r + ETH_RXQ_PKT_START_CNT_OFFSET),
    (unsigned)tlb_read_u32(device, r + ETH_RXQ_PKT_END_CNT_OFFSET),
    (unsigned)tlb_read_u32(device, r + ETH_RXQ_BYTE_CNT_OFFSET),
    (unsigned)tlb_read_u32(device, r + ETH_RXQ_WORD_CNT_OFFSET),
    (unsigned)tlb_read_u32(device, r + ETH_RXQ_PACKET_DROP_CNT_OFFSET),
    (unsigned)tlb_read_u32(device, r + ETH_RXQ_BUF_PTR_OFFSET));
}

static void dump_rx(bh_pcie_device_t* device, unsigned n) {
  uint32_t off = 0;
  for (unsigned i = 0; i < n && off + 4 <= RING_SIZE; ++i) {
    uint32_t info = __builtin_bswap32(tlb_read_u32(device, RING_ADDR + off));
    uint32_t len = info & 0x3fff;
    printf("frame %u @0x%05x len=%u:", i, off, len);
    for (uint32_t b = 0; b < len && b < 48; b += 4) {
      printf(" %08x", __builtin_bswap32(tlb_read_u32(device, RING_ADDR + off + 4 + b)));
    }
    printf("\n");
    off += 4 + len;
  }
}

static void host_tx(bh_pcie_device_t* device, uint32_t bytes, uint32_t count) {
  uint32_t t = TXQ_ADDR(2);
  for (uint32_t b = 0; b < bytes; b += 4) tlb_write_u32(device, TX_BUF_ADDR + b, 0xC0DE0000u + b);
  tlb_write_u32(device, t + ETH_TXQ_TRANSFER_START_ADDR_OFFSET, TX_BUF_ADDR);
  tlb_write_u32(device, t + ETH_TXQ_TRANSFER_SIZE_BYTES_OFFSET, bytes);
  tlb_write_u32(device, t + ETH_TXQ_TXPKT_CFG_SEL_SW_OFFSET, TXHDR_ID);
  uint64_t start = host_nanos64();
  for (uint32_t i = 0; i < count; ++i) {
    while (tlb_read_u32(device, t + ETH_TXQ_STATUS_OFFSET) & (1u << 16)) {}
    tlb_write_u32(device, t + ETH_TXQ_CMD_OFFSET, 1);
  }
  uint64_t ns = host_nanos64() - start;
  printf("host-tx: %u frames of %u bytes in %.3f ms = %.3f Mframes/s\n", count, bytes, ns / 1e6, count * 1e3 / ns);
}

int main(int argc, const char** argv) {
  if (argc < 4) FATAL("usage: ethraw tx-setup|rx-setup|stats|dump-rx|host-tx <dev> <x> [args]");
  bh_pcie_device_t* device = open_bh_pcie_device(argv[2]);
  select_tile(device, (unsigned)atoi(argv[3]));
  if (!strcmp(argv[1], "tx-setup")) tx_setup(device);
  else if (!strcmp(argv[1], "rx-setup")) rx_setup(device);
  else if (!strcmp(argv[1], "stats")) stats(device);
  else if (!strcmp(argv[1], "dump-rx") && argc > 4) dump_rx(device, (unsigned)atoi(argv[4]));
  else if (!strcmp(argv[1], "host-tx") && argc > 5) host_tx(device, (uint32_t)atoi(argv[4]), (uint32_t)atoi(argv[5]));
  else FATAL("unknown command %s", argv[1]);
  close_bh_pcie_device(device);
  return 0;
}
