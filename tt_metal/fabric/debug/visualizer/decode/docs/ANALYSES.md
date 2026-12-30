# Analyses & Dynamic Runtime Domain Model

## Role & Boundary

This layer turns typed region reads and static manifest facts into **dynamic runtime conclusions** — everything that requires combining multiple reads, cross-checking ERISC configuration masks, or correlating multiple routers — and assembles the rank's typed `DecodedFile`.

Single-router analyses run inside `decode_router` on one `RouterCapture`. Cross-router analyses run afterward in `decode_rank` on `RankCapture`. Both emit closed-set `Finding`s and attach typed results directly to `DecodedRankData`, which `make_decoded_file` packages alongside the untouched static `ManifestFacts`.

### Dynamic Fabric Domain Model

Whereas [`manifest/docs/MODEL.md`](../../manifest/docs/MODEL.md) defines the **static** topology and L1/register layout from init, `DecodedFile` captures the **dynamic runtime model** layered onto those same paths:

```mermaid
flowchart TD
    file["DecodedFile<br/>(header, field_categories, manifest, decoded)"]
    file --> header["DecodedFileHeader<br/>(provenance digests, capture metadata, RankCoverage)"]
    file --> static["ManifestFacts<br/>(untouched static model)"]
    file --> rank["DecodedRankData"]

    rank --> findings["Finding[]<br/>(code, severity, origin, paths, message)"]
    rank --> chip["ChipAnalysis (by chip path)"]
    rank --> router["DecodedRouterData (by router path)"]

    chip --> rcopies["RoutingTableCopyAnalysis[]<br/>(deduplicated ChipRoutingTable copies)"]

    router --> regions["DecodedRegion maps<br/>(router regions & arch areas)"]
    router --> ranal["RouterAnalysis<br/>(coverage, activity, 2D directions, routing copy index)"]
    router --> eriscs["Per-ERISC conclusions<br/>(handshakes, code profiling timers, written telemetry)"]
    router --> sender["SenderChannelAnalysis[vc][ch]<br/>(uncredited_at_peer, slot states)"]
    router --> receiver["ReceiverChannelAnalysis[vc][ch]<br/>(slot states)"]
    router --> slots["HeaderSlotsAnalysis (by ring buffer path)<br/>(written flag & traced packet paths)"]
```

- **Per-router runtime state (`DecodedRouterData`)** keeps every decoded region/arch area alongside single-router conclusions (`RouterAnalysis`, ERISC handshakes/timers/telemetry, channel slot states, and ring-buffer `HeaderSlotsAnalysis`) plus rank-populated slots (`routing_table` copy index and per-sender-channel `uncredited_at_peer`).
- **Per-chip shared state (`ChipAnalysis`)** deduplicates the chip-wide `routing_l1_info_t` across all routers on a chip so identical tables are decoded and stored once per chip rather than repeated per router.
- **Rank-wide findings (`Finding[]`)** collect every capture and decode diagnostic in deterministic order: pairing findings, then each router's findings, then rank-analysis findings.

---

### Router-Level Analyses (`decode_router`)

- **Coverage (`CaptureCoverage`):** Tracks router read status (`complete`, `partial`, `not_read`), unread reason, and per-router decoded/inactive/unread region counts. Aggregated into `RankCoverage`, which together with `error`-severity findings determines exit status `0` vs. `1`.
- **2D Directions:** For each VC in 2D fabrics (null in 1D), compares physically connected siblings (`intra_chip_downstream_edges`) against forwarding masks (`live_downstreams`), recording `connected_not_live` and `live_not_connected` as `info` findings (both occur legitimately, e.g. non-turning routers or corner chips, though routing to a `live_not_connected` direction would block).
- **Handshakes:** Checks whether each ERISC's full-read handshake reached the kernel's completion magic.
- **Code Profiling Timers:** Maps each ERISC's `code_profiling_timers` bitmask onto the elements of its `code_profiling` region (derived purely from the manifest, even if the router wasn't read).
- **Written Telemetry Statistics:** Determines from each ERISC's `telemetry_enabled` and `telemetry_stats_mask` which bandwidth and per-ERISC statistics the kernel actually updates (also used by activity classification).
- **Header Slots & Path Tracing:** Marks which ring-buffer slots were ever written (non-zero header bytes) and traces each written packet's route through `MeshGeometry`. Dedicated subsystem doc: [PACKET_PATH.md](PACKET_PATH.md).
- **Channel Slot States (`analyze_slot_states`):** When the router was built with `TT_METAL_FABRIC_ENABLE_CHANNEL_PROGRESS_LOG=1` and its ERISC has reached `STARTED`, pairs each channel's compact-indexed `channel_progress_log` record with its count register (`free_slots` on senders, `pkts_sent` on receivers) to classify every ring-buffer slot as pending (`written_not_sent` / `arrived_not_sent_on`), held (`sent_awaiting_credit` / `sent_on_awaiting_credit`), or `free` (or records a `SlotsUnknownReason`). If read skew or inconsistent counts push pending + held past ring depth, overlapping slots carry both states and emit `slot_counts_over_depth`; an out-of-range cursor emits `progress_log_next_slot_outside_ring`.

#### Activity

Determines whether a router was making progress during capture across all reads (multi-sample rounds followed by the full read) of two arch areas: the **loop heartbeat** word (filtering out base-firmware writes via the manifest's `HeartbeatProtocol` magic mask) and **telemetry TX/RX heartbeats** (restricted to statistics each ERISC actually writes, and ignored if the telemetry layout version differs):

```mermaid
flowchart TD
    reads(["Heartbeat reads<br/>(rounds + full)"]) --> magic{"≥2 reads, none<br/>with router magic?"}
    magic -- "Yes" --> nl1["not_looping"]
    magic -- "No" --> enough{"≥2 router-magic<br/>reads?"}
    enough -- "No" --> unk["unknown"]
    enough -- "Yes" --> moved{"Loop count<br/>changed?"}
    moved -- "No" --> nl2["not_looping"]
    moved -- "Yes" --> stopped{"Any written telemetry<br/>heartbeat static?"}
    stopped -- "Yes" --> stuck["stuck (hang case)"]
    stopped -- "No" --> all{"Any written, and<br/>all moved?"}
    all -- "Yes" --> running["running (L1 may be torn)"]
    all -- "No" --> looping["looping"]
```

---

### Rank-Level Analyses (`decode_rank`)

#### Routing Tables

Reads every router's full `routing_l1_info_t`, skips the router-local `state_manager` prefix, and groups each chip's routers by byte-identical chip table copies. Emits findings when copies on one chip differ (`warning`), when a copy's mesh/device identity disagrees with the manifest (`error`), when a 2D shape is invalid (`error`) or disagrees with the manifest (`warning`), or when chips in the same mesh have differing 2D action vectors or 1D path tables (`warning`). Decodes each unique copy once into `ChipRoutingTable`.

#### Uncredited at Peer

For every sender channel fed by an intra-chip sibling router (not via the tensix mux), estimates how many packets have been sent over Ethernet whose credits have not yet returned to the producer:

```mermaid
flowchart LR
    prod["Producer sibling<br/>(edge free_slots)"] -- "packets" --> cons["Consumer sender channel<br/>(channel free_slots)"]
    cons -- "over Ethernet" --> peer(["Peer receiver"])
    peer -. "credits" .-> prod
```

Computes `(depth - producer_edge_count) - (depth - channel_count)` from full reads when both counts are in range, recording `read_apart_ns`. Because the two registers are read sequentially on potentially live routers, transient skew can yield a negative result — recorded as an `info` finding rather than an error.

---

### Findings (`FindingCode`)

Findings live in `decoded.findings` as `FindingRecord`s (`code`, `severity`, `origin`, `paths`, `message`). `Finding` itself holds only `code`, `paths`, and `message`; `Serializer<Finding>` looks up `severity` (`error`, `warning`, `info`) and `origin` (`capture`, `decode`) from `FindingCode` at serialization time so they can never disagree with the code.

---

## Policies & Invariants

- **Independent, typed reads:** Every analysis reads its own inputs via `read_region` / `find_full_read` (and `RankCapture::find_router` for sibling routers). No analysis parses JSON or consumes another analysis's output struct.
- **Strict router vs. rank boundary:** Anything computable from one router's capture and the manifest belongs in `decode_router`; anything reading two or more routers belongs in `decode_rank`.
- **Non-aborting diagnostics:** Analyses record `Finding`s and optional/partial results; they never throw on bad hardware state.
- **Single typed contract:** `make_decoded_file` builds the single `DecodedFile` struct tree serialized by `make_decoded_json` and exported by `emit_decoded_ts` ([`common/docs/SERIALIZE.md`](../../common/docs/SERIALIZE.md)), guaranteeing JSON output and TypeScript declarations cannot drift.

---

## Extending This Layer

- **Single-value formatting or bit decoding:** Does not belong here — add a `Serializer<T>` or `Interpreter<T>` in [INTERPRET.md](INTERPRET.md).
- **New single-router analysis:** Implement a typed function taking `RouterCapture` (and `ManifestFacts` / `RankContext` if needed), call it from `decode_router`, and add its result struct to `DecodedRouterData`.
- **New cross-router analysis:** Implement a function taking `RankCapture` (and `ManifestFacts` + `std::vector<Finding>&`), call it from `decode_rank`, and attach its result to `DecodedRankData` (chip or router map).
- **New diagnostic:** Add an enumerator to `FindingCode` and map its severity and origin in `get_finding_severity` / `get_finding_origin` (`fabric_decode_findings.cpp`).
