# Analyses

What decode works out beyond each value's meaning. A router analysis needs only one router's capture and manifest
entry, so the router stage (boundary 5 in decode's [README](../README.md)) runs it. A rank analysis needs several
routers, so it runs after every router is decoded, on the whole rank's capture (boundary 6).

```mermaid
flowchart LR
    subgraph router_stage ["Router stage, per router"]
        coverage["coverage"]
        activity["judge_router_activity"]
        directions["find_router_directions"]
        handshakes["analyze_handshakes"]
        timers["find_enabled_code_profiling_timers"]
        telemetry["find_written_telemetry_statistics"]
        header_slots["analyze_header_slots"]
    end
    subgraph rank_analyses ["Rank analyses, once per rank"]
        routing["analyze_routing_tables"]
        uncredited["analyze_uncredited_at_peer"]
    end
    router_capture(["RouterCapture"]) --> router_stage
    rank_capture(["RankCapture"]) --> rank_analyses
    router_stage --> router_analysis(["router's analysis:<br/>capture, activity, directions;<br/>handshake, code_profiling,<br/>fabric_telemetry and<br/>ring_buffer regions' analysis"])
    rank_analyses --> rank_results(["router's routing_table,<br/>chip's routing,<br/>sender channel's uncredited_at_peer"])
```

Every analysis reads its inputs itself, with typed read, from the capture it's given. None depends on another's
results, and none reads JSON. An analysis that finds a problem adds a finding; it never stops decode.

## Router analyses

### Coverage

A router's `analysis.capture` says how much of it capture read: its read status, why it isn't complete, and how many
of its regions were decoded, inactive or unread. The router stage counts each region as it walks. Coverage sets the
exit status: decode exits 0 only when every router is `complete`, no region is unread, and no finding is an error.

### Activity

Whether a router was moving during the capture, and if its main loop ran, whether it made progress. It's judged from
two arch areas, across every read of them, each round's and then the full read's:

- **the loop heartbeat word** (`l1_areas/heartbeat`), which the router's main loop counts up. Base firmware writes the
same word with its own magic, so only a word whose bits under `magic_mask` are the router's magic counts;
- **the telemetry heartbeats** (`l1_areas/fabric_telemetry`): each ERISC's TX and RX heartbeats, where the ERISC
writes them, as its `telemetry_enabled` and `telemetry_stats_mask` fields say.

A heartbeat has moved when any two of its reads differ.

```mermaid
flowchart TD
    start(["the router's reads"]) --> mine{"two or more reads,<br/>none with the router's magic?"}
    mine -- "yes" --> not_looping_1["not_looping"]
    mine -- "no" --> enough{"two or more reads<br/>with the router's magic?"}
    enough -- "no" --> unknown["unknown"]
    enough -- "yes" --> loop{"loop heartbeat moved?"}
    loop -- "no" --> not_looping_2["not_looping"]
    loop -- "yes" --> stopped{"a written telemetry<br/>heartbeat didn't move?"}
    stopped -- "yes" --> stuck["stuck"]
    stopped -- "no" --> all{"any written, and<br/>all of them moved?"}
    all -- "yes" --> running["running"]
    all -- "no" --> looping["looping"]
```

| Verdict | Means |
| --- | --- |
| `running` | The loop and every telemetry heartbeat the router writes moved: moving packets, or idle. Its L1 may be torn, since it changed while capture read it |
| `stuck` | The loop moved, but a telemetry heartbeat didn't: a side has work it can't do. The hang case. Its L1 is consistent, and `stopped` lists the heartbeats that didn't move |
| `looping` | The loop moved, and no telemetry heartbeat says more: running and stuck can't be told apart |
| `not_looping` | The loop heartbeat didn't move, or no read of it was the router's: it never started, is stuck outside its main loop, or exited |
| `unknown` | Too few reads of the loop heartbeat to tell |

A telemetry block of another version than this build's has another layout, so its heartbeats count as not written.
`analysis.activity` lists every read of each heartbeat, whether it moved, then the verdict and the heartbeats that
`stopped`. Each read of the loop heartbeat has its `word`, whether the router wrote it (`written_by_router`), and its
iteration `count`, null when the router didn't write it. A telemetry heartbeat that isn't written has no reads, and
`moved` is null. A router capture read nothing of has no activity, and one whose full read failed has one from its
rounds.

### Directions

In 2D, each VC of a router has two sets of directions:

- **connected:** the siblings it has a downstream edge to (`intra_chip_downstream_edges`);
- **live:** the directions it forwards packets to (`live_downstreams`).

`analysis.directions` lists both per VC, and the two differences: `connected_not_live` and `live_not_connected`. Both
happen on a correct fabric, so their findings are info, not errors. An east or west router that can't turn is
connected to siblings it never forwards to. A corner chip's router may forward to a direction it has no sibling for,
which a correct route never asks for, but a packet routed there blocks. In 1D, directions are null.

### Handshakes

Whether each ERISC's handshake with its peer completed: its `handshake_info_t`'s `local_value` is
`MAGIC_HANDSHAKE_VALUE`, which the peer writes (`is_handshake_complete`). It's a conclusion about one region, so it's
placed on that region's node, `fields/erisc<n>/handshake`, as its `analysis`: `{ complete }`. The region's `decoded`
keeps the handshake's members as read. An ERISC whose handshake region capture didn't read in full has no `analysis`.

### Code profiling timers

Which code profiling timers each ERISC has on. Element `i` of an ERISC's `code_profiling` region is timer bit `i`, and
the timer is on where the bit is set in the ERISC's `code_profiling_timers` field. The region's `analysis` is
`{ enabled }`, one flag per element, beside its `decoded` timers. It comes from the manifest alone, so every ERISC with
a `code_profiling` region has it, read or not.

### Telemetry statistics

Which of the `FabricTelemetry`'s dynamic statistics the router writes. An ERISC writes a statistic when its
`telemetry_enabled` field is set and the statistic's bit is in its `telemetry_stats_mask` (`writes_telemetry_statistic`);
the kernel leaves every other statistic as it was. The `l1_areas/fabric_telemetry` node's `analysis` is
`{ written: { bandwidth, erisc: [{ router_state, tx_heartbeat, rx_heartbeat }] } }`, in `dynamic_info`'s shape: the
bandwidth counts are the router's, written when any ERISC writes `BANDWIDTH`, and each ERISC's entry is its own. The
area's `decoded` shows every statistic as read. Activity reads the same rule for the heartbeats. It comes from the
manifest alone, so every router has it.

### Header slots

Whether each ring buffer slot was ever written, and where its packet's route goes. A slot is written when some byte of
its header isn't zero, since routers zero every header at startup (`is_slot_written`). A written slot's path is the
hops its route takes from the receiver that reads it next, walked through the rank's `MeshGeometry`
(`trace_header_path`, in [PACKET_PATH.md](PACKET_PATH.md)). Each ring buffer node's `analysis` is
`{ slots: [{ written, path }] }`, beside its `decoded` headers, which show every slot as read. A ring buffer capture
didn't read in full has no `analysis`.

## Rank analyses

### Routing tables

Every router core has its own copy of its chip's routing table (`l1_areas/routing_table`, a `routing_l1_info_t`).
`analyze_routing_tables` reads each router's copy from its full read, and groups each chip's routers by the copy's
bytes, so the chip's table is written once.

```mermaid
flowchart LR
    e0(["E0's table"]) --> group{"same bytes,<br/>past state_manager?"}
    w0(["W0's table"]) --> group
    n0(["N0's table"]) --> group
    group --> copy0(["copy 0: E0, W0"])
    group --> copy1(["copy 1: N0"])
```

The comparison skips `state_manager`, which is each router's own state, and the router stage shows it with the
router's regions. Everything past it is the chip's.

| Finding | When |
| --- | --- |
| `routing_table_copies_differ` | A chip's routers hold more than one copy. One per chip |
| `routing_table_identity_mismatch` | A copy's mesh id, device id or, in 2D, coordinates aren't the manifest chip's |
| `routing_table_shape_mismatch` | 2D: a copy's mesh shape isn't the manifest mesh's |
| `routing_table_shape_invalid` | 2D: a copy's mesh shape can't be a 2D route table's, so its action vectors and trees aren't shown |
| `routing_table_mesh_members_differ` | Chips of one mesh whose 2D action vectors or 1D path table differ from the mesh's first chip's. One per mesh |

A chip's `analysis.routing` lists its copies: the routers that hold each, the router whose read is shown, where its
bytes are in the `.bin`, and the table. Each router's `analysis.routing_table` says which copy is its own. A router
with no full read of its table is in no copy.

### Uncredited at peer

A sender channel fed by a sibling router on the same chip has a producer, which keeps an edge into it. Both routers
keep a free slots count for the channel, and the difference says how many packets the channel has sent over Ethernet
whose credits haven't come back to the producer yet: still in the peer's receiver, or their credits still on the wire.

```mermaid
flowchart LR
    subgraph producer ["producer, such as Z0"]
        edge["edge into the channel<br/>free_slots"]
    end
    subgraph consumer ["consumer, such as E0"]
        channel["sender channel<br/>free_slots"]
    end
    edge -- "packets" --> channel
    channel -- "over Ethernet" --> peer(["peer's receiver"])
    peer -.->|credits back| edge
```

With `depth`, the channel's slots:

- the producer's uncredited slots are `depth - edge count`;
- the channel's unsent packets are `depth - channel count`;
- `uncredited_at_peer` is the first less the second.

Each sender channel's `analysis.uncredited_at_peer` is `{ value, producer_edge, producer_uncredited, unsent,
read_apart_ns }`, or null when:

- the channel isn't fed by a sibling on this rank, or the edge goes through the tensix mux;
- the channel has no slots;
- either register has no full read, or a count above the depth.

Capture reads the two registers at different times, `read_apart_ns` apart. On routers that are still moving the value
can be off, even negative, which is an `uncredited_at_peer_negative` finding naming both registers. It's info, not an
error: the registers were read while they moved.

## Adding an analysis

| It needs | Where it goes |
| --- | --- |
| One value | Not an analysis: the value's interpreter (see [INTERPRET.md](INTERPRET.md)) |
| One router's values | The router stage, in `decode_router`, with its result on `DecodedRouter` |
| Several routers' values | A rank analysis: a function of the facts and the `RankCapture`, called from `decode_rank` after the routers, with its result on `DecodedRank` and placed by `make_decoded_json` |

A rank analysis reads its routers' regions with typed read, and finds another router with `RankCapture::find_router`.
It never reads a `DecodedRouter`, so the router stage carries nothing for it.
