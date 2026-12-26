# L1 ledger: line_all_gather

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|---|---|---|---|---|---|---|---|---|
| c_0 `chunks` (port cores) | 2 * group * run_pages | group * run_pages (one batch being sent while the next fills) | {group position: streams → 1 entry at a time, shard pages: streams → group chunks, tile row: streams} | input dtype tile (bf16 2048 / bf8b 1088 / fp32 4096 B): moved, never unpacked | port reader (NCRISC) | port sender (BRISC) | whole program | the only CB on the core; 2x live set = double buffering (reader fills while sender flushes) |
| c_0 `chunks` (copy cores) | 2 * group * run_pages | group * run_pages | {shard pages: streams → group chunks, tile row: streams} | input dtype tile | copy reader (NCRISC) | copy writer (BRISC) | whole program | separate core from the ports (a copy on the sending core competes with its sends, blackhole-fabric rule 8) |

Symbol table:
- `run_pages` = max(1, max_payload // page) (max_payload = `get_tt_fabric_max_payload_size_bytes()`, 14,400 B here:
  13 / 7 / 3 pages) — bounded by the fabric payload.
- `group` = max(1, min(8, CB_BYTES // (2 * run_pages * page))), CB_BYTES = 112 KiB: 4 at every dtype here.
- Footprint per core: 2 * group * run_pages * page <= CB_BYTES = 114,688 B, plus 12 packet headers x 144 B (pool) and 2
  global semaphores (16 B each) on port cores. Independent of the shard size (streamed): no OOM at any shape.

Data-movement budget (perf-focus case, per chip): input 2.30 MB read 2x (one per direction's port) + 1x (copy) =
6.9 MB; relays read back (G-2 relayed shards per direction on middle chips) ≤ 4.6 MB; output written 9.2 MB (6.9 MB by
the routers, 2.3 MB by the copy cores). Ethernet: end hop 6.9 MB = (G-1) S, the line minimum.
Cheapest-traffic split considered: multicast (no relay read-back, input read 1x per direction): ties on the binding
Ethernet cut (opgraph 157 vs 157 us), deferred (op_design.md regime table).
