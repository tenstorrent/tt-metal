# Device Access & UMD Layer

## Role & Boundary

This layer (`fabric_capture_umd`, implemented in `fabric_capture_umd.{hpp,cpp}`) is the **only** part of `capture/` that links against or includes `tt-umd`. It sits behind two narrow seams defined in `fabric_capture_device.hpp`:

- **`collect_umd_cluster_facts`** — translates UMD's discovered topology (`ClusterDescriptor` and per-chip `SocDescriptor`) into plain `ClusterFacts`: the host `cluster_id`, every opened chip's reader ID, `asic_id`, architecture, and translated Ethernet core per channel, plus any Ethernet cores topology discovery skipped due to stalled firmware heartbeats.
- **`UmdDeviceReader`** — implements `DeviceReader` on top of an owned `tt::umd::Cluster`, serving read-only L1 (`read_l1`) and 32-bit register (`read_register`) reads addressed by UMD chip ID and translated Ethernet core coordinates.

Everything in `fabric_capture_core` (planning, target matching, sampling, storage, and loading) operates exclusively on `ClusterFacts` and `DeviceReader`, keeping core capture logic testable without hardware.

---

## Policies & Invariants

- **Strict UMD containment:** No UMD cluster or descriptor types may cross into `fabric_capture_core`. All hardware discovery facts are normalized into `ClusterFacts` at this boundary.
- **Strictly read-only cluster lifecycle:** `UmdDeviceReader` constructs its own `tt::umd::Cluster` (sharing nothing with any workload process) and **never calls `start_device` or `close_device`**. UMD only tears down devices that `start_device` opened, so destruction resets nothing and writes nothing to any chip.
- **Authentic chip unique IDs required:** Construction fails immediately if UMD cannot vouch that chip unique IDs were read from hardware (`has_authentic_chip_unique_ids`). Matching against manifest `asic_id` values must never fall back to synthetic IDs or device indices.
- **Zero host hugepages:** The cluster is always opened with zero host memory channels per MMIO device so capture neither competes with a live workload's hugepages nor hits corrupted remote DMA paths.
- **Translated coordinates everywhere:** Both discovery facts and `DeviceReader` calls use `CoordSystem::TRANSLATED` Ethernet core coordinates, matching the manifest's `virtual_core` coordinates.
- **Host identity alignment:** If `TT_METAL_CLUSTER_ID` is passed, it is forwarded into UMD discovery options so the capture record names the host consistently with the manifest.

---

## Extending or Swapping This Layer

To support an alternative device backend (for example, raw `TTDevice` handles, an external debug transport, or a test double):

1. Produce a `ClusterFacts` struct containing the host `cluster_id`, each reachable chip's `asic_id`, architecture, and per-channel translated Ethernet cores, plus any discovery-skipped cores.
2. Implement `DeviceReader` (`read_l1` and `read_register`), throwing an exception with a descriptive message on read failure so `capture/` records the error and stops further reads on that core.
3. Pass both into `capture_rank` without modifying `fabric_capture_core`.

---

## Vetted Constraints

On **Wormhole**, non-MMIO (remote) chips are accessed over Ethernet through an MMIO gateway chip, where base firmware on the gateway's Ethernet core services the request. On **Blackhole**, every galaxy chip is MMIO, so the remote-gateway constraints below do not apply.

1. **No hugepages (corrupted Wormhole remote reads > 1 KB):** With UMD's default hugepage mapping enabled, remote reads larger than 1 KB return through host DRAM in 32 KB blocks; on a Wormhole T3K running fabric routers, alternating large reads came back corrupted while 4-byte reads and zero-hugepage reads were clean. Setting `num_host_mem_ch_per_mmio_device = 0` forces 1 KB transfers through the gateway Ethernet core's L1 buffer. UMD logs a one-time performance warning per remote chip (`Large transfer to remote chip without system memory setup. Performance will be degraded.`); this is expected and affects speed only, not correctness.
2. **Stalled Ethernet heartbeats during discovery:** UMD discovery waits briefly for each Wormhole Ethernet core's base-firmware heartbeat (`0xABCD...`) to advance, which only happens when the fabric router yields the core. A busy or hung router starves base firmware, causing default discovery to throw `EthFirmwareHeartbeatError` before capture can read anything. Capture sets `eth_fw_heartbeat_failure = IGNORE` so discovery records those cores as health errors (captured into `ClusterFacts`) and continues discovering the cluster. A remote chip reachable *only* through stalled cores would go undiscovered. Blackhole does not check Ethernet heartbeats during discovery, so Blackhole chips never report discovery-skipped cores; capture's timed rounds detect stalled routers on both architectures.
3. **Gateway channel selection for Wormhole remote reads:** Because a gateway Ethernet core's base firmware only services remote reads when its router yields, UMD's default choice (the gateway's first active Ethernet channel) can sit behind a busy router (~270 ms vs. ~280 µs for three 4-byte reads on an idle channel, turning a ~4 s T3K capture into ~5.5 minutes). On construction, `UmdDeviceReader` probes each candidate gateway channel for every remote chip (direct links first, else all active gateway channels) with a few small reads and pins remote reads to the fastest answering channel, falling back to UMD's defaults if none respond. If every link to a remote chip is busy, capture picks the least slow link.
4. **Base-firmware heartbeat visibility in Wormhole captures:** Whenever a Wormhole router yields its core (either because it is idle or because it is forwarding UMD remote reads, including capture's own), its heartbeat word reads as base firmware's `0xABCD...` signature rather than the router's heartbeat. Downstream decode accounts for this when evaluating router activity.
5. **Cluster open latency:** Constructing `tt::umd::Cluster` takes ~30 s on a Wormhole T3K before local chips finish opening (outside topology discovery itself). This is an observed UMD startup cost rather than a capture-side bottleneck.
