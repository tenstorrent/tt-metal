<!-- SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Raw-mode Ethernet tools (Blackhole)

Small host tools for putting a Blackhole Ethernet tile's TX/RX queue #2 into raw
(non-TT-link) mode, probing which ports are trained to which peer, and reading
the queue counters. They talk to tt-kmd directly through the thin driver in
`ethdump.c` and need neither tt_metal nor UMD. They exist to drive the X280
raw-TX benchmark (`tt_metal/fabric/experimental/x280/tests/device/test_x280_eth_raw_tx_hw.cpp`),
but work on their own.

`ethdump.c` is a verbatim copy of the sample in
[tt-isa-documentation](https://github.com/tenstorrent/tt-isa-documentation/tree/main/BlackholeA0/EthernetTile/Samples/ethdump);
the other two tools include it for its driver and register definitions.

## Build

```bash
gcc -O2 -Wno-unused-function ethprobe.c -o ethprobe
gcc -O2 -Wno-unused-function ethraw.c -o ethraw
gcc -O2 ethdump.c -o ethdump
```

## Tools

- `ethprobe` lists every trained port on every `/dev/tenstorrent/N` and the
  board, ASIC location and Ethernet id of its peer.
- `ethraw tx-setup <dev> <x>` turns off TT-link keepalives on all three TX
  queues and programs TX header table entry 9 (MAC addresses copied from entry
  0, ethertype `0x88B5`).
- `ethraw rx-setup <dev> <x>` puts RX queue 2 in raw mode with a wrapping ring
  at L1 `0x40000` (128 KiB) and makes the classifier send every frame there with
  a length prefix.
- `ethraw stats <dev> <x>` prints TX queue 2 and RX queue 2 counters. The packet
  and word counters are not reset by setup; use deltas.
- `ethraw dump-rx <dev> <x> <n>` prints the first `n` frames in the RX ring.
- `ethraw host-tx <dev> <x> <bytes> <count>` sends frames from the host over
  PCIe, as a baseline.

`<dev>` is the `/dev/tenstorrent` index (PCIe order, not the UMD chip id) and
`<x>` is the Ethernet tile's NoC0 X coordinate, both as `ethprobe` prints them.

## Caveats

- Setup takes the link out of TT-link mode: anything using it (fabric, Metal
  Ethernet kernels) breaks until an ASIC reset.
- Reset both ends of a link together. On a p300 a reset of one chip leaves its
  on-board links to the sibling chip down; use `tt-smi -r 0,1`, not `tt-smi -r 0`.
- The ring and TX buffers at L1 `0x40000` are above Metal's Ethernet firmware
  region and below the system-firmware area, but would collide with Ethernet
  kernels that use unreserved L1.

## Example: X280 raw-TX benchmark on a p300c

```bash
./ethraw tx-setup 0 11 && ./ethraw rx-setup 1 2    # chip 0 E11 -> chip 1 E2, on-board link
./ethraw tx-setup 0 6  && ./ethraw rx-setup 1 15   # chip 0 E10 -> chip 1 E3, for a second hart
TT_VISIBLE_DEVICES=0,1 TT_METAL_RUNTIME_ROOT=$PWD X280_ALLOW_ETH_RAW_TX=1 ETB_HARTS=1,3 \
    build/test/tt_metal/x280/x280_eth_raw_tx_bench
env -u TT_VISIBLE_DEVICES tt-smi -r 0,1            # back to TT-link
```
