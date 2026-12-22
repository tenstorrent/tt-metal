# Packet Headers, Mesh Geometry & Path Tracing

## Role & Boundary

This subsystem decodes packet headers stored in router ring-buffer slots into typed commands and routes (`PacketHeaderView`, via `fabric_decode_packet_header.{hpp,cpp}`) and traces where each written packet's route leads across the fabric (`HeaderSlotsAnalysis`, via `fabric_decode_packet_path.{hpp,cpp}` and `MeshGeometry`).

```mermaid
flowchart LR
    hdr(["Packet header<br/>(ring buffer slot)"]) --> cmd["decode_noc_command<br/>decode_1d_route / decode_2d_route"]
    cmd --> view(["PacketHeaderView<br/>(region decoded value)"])
    hdr --> written["is_slot_written"]
    hdr --> trace["trace_header_path<br/>(analyze_header_slots)"]
    slot(["SlotLocation<br/>(router, channel)"]) --> trace
    geom(["MeshGeometry<br/>(built once per rank)"]) --> trace
    written --> analysis(["HeaderSlotsAnalysis<br/>(written, PathNode[])"])
    trace --> analysis
```

### Packet Header Interpretation (`PacketHeaderView`)

Each ring-buffer slot is interpreted from the kernel's raw packet header into a `PacketHeaderView` containing shared header metadata, an optional decoded `NocCommand`, and a decoded `PacketRoute`. These are semantic decoded representations built from the kernel's untagged `NocCommandFields` union and bit-packed route buffers — not raw duplicates of kernel header structs (see [INTERPRET.md](INTERPRET.md#decode-types-vs-kernel-types)):

- **`NocCommand`** (`decode_noc_command`): Dispatches on `noc_send_type` using the kernel's command union and splits 64-bit NOC addresses into `{ x, y, address }` using the manifest's `NocAddressLayout` (covering unicast, inline, atomic inc, fused, scatter, sparse multicast, and rectangular multicast commands).
- **`PacketRoute`**:
  - **`Route1d`** (`read_1d_hop_actions`, `decode_1d_route`): Walks the low hop-action field of the routing word and refills from extension words up to and including the first non-forwarding action.
  - **`Route2d`** (`split_2d_route_maps`, `decode_2d_route`): Splits the route buffer into the Y map (one byte per mesh row) and X map (one byte per column), expands each action byte into its set `Routing2DCodec::ActionBit`s (preserving reserved bits so nothing is hidden), and attaches the destination chip and optional planar multicast hop counts.

Routers zero-initialize ring-buffer headers at startup. Unwritten (all-zero) slots still decode into `PacketHeaderView` as read; `is_slot_written` distinguishes written slots from unwritten ones inside `HeaderSlotsAnalysis`.

### Mesh Geometry (`MeshGeometry`)

Built once per rank from `ManifestFacts` (`RankContext`) to supply geometric lookups that the manifest does not store directly:

- Per-mesh 2D grid shape, torus wrap axes, express axis, 1D wrap-around corner detection, and chip-to-coordinate maps (`find_next_chip`, `find_neighbor_directions`, `find_chip_coord`).
- Local receiving routers indexed by `(chip, routing_plane, facing)` (`find_receiving_router`), relying on `validate_manifest`'s guarantees that router facing is unique per chip/plane and that all ERISCs on a receiver agree on `forwards_on_vc` and `intermesh_ingress`.

### Path Tracing (`analyze_header_slots`, `trace_header_path`)

For every ring buffer with a full capture read, `analyze_header_slots` traces every written slot into a parent-linked list of `PathNode`s — a linear chain in 1D and 2D unicast, or a breadth-first tree in 2D multicast. An all-to-all header has no route, so its path is empty. Each node is either a **`Hop`** (where a router evaluates the route, carrying chip, optional local router/VC, map read, action, and `delivers` flag) or a **`Stop`** (where a branch terminates before any router reads it):

- **Starting node:** A **receiver** slot starts at its own router on the slot's VC. A **sender** slot starts by following the router's link to the far-end receiver on the same VC (or immediately emits a `leaves_mesh` stop if the link is intermesh).
- **Following links:** Planar steps advance through `MeshGeometry::find_next_chip` onto the opposite facing; if the next chip belongs to another rank, `router` and `vc` become null while the geometric walk continues across the mesh. Z hops follow the local Z router's manifest peer (stopping with `unknown_chip` if that Z router is off-rank or unpeered, or `leaves_mesh` if intermesh). Once a hop has no local router, downstream VCs remain null; otherwise each child inherits the parent receiver's `forwards_on_vc`.
- **1D vs. 2D hop evaluation:**
  - **1D (`trace_1d_path`):** Hop `i` consumes action `i` and exits straight through the opposite side — or turns the corner on a 2-neighbor wrap-around mesh (`find_1d_exit_direction`).
  - **2D (`trace_2d_path`):** Each hop selects Y vs. X map via `read_2d_action` matching the router's codec (intermesh ingress reads Y first; E/W routers and X-express Z routers read X; all others read Y and fall back to X when Y is empty). Each set direction bit spawns a BFS child (lowest bit first), and revisiting a `(chip, facing)` pair terminates that branch with `loops`.

| `PathEnd` | Node kind | Meaning |
| --- | --- | --- |
| `delivered` | `Hop` | Action delivers locally and forwards nowhere. |
| `no_action` | `Hop` | Empty action (1D noop or 2D byte with no direction/local bits). |
| `off_mesh` | `Stop` | Step goes past a non-wrapping mesh edge (no chip). |
| `unknown_chip` | `Stop` | Z hop whose Z router is not on this rank or has no peer (no chip). |
| `loops` | `Stop` | 2D branch revisits an already-reached `(chip, facing)`. |
| `leaves_mesh` | `Stop` | Crosses an intermesh link, where the far side rewrites the route map (chip is link peer). |

---

## Policies & Invariants

- **Decodes the route as written — never simulates router state:** Path tracing intentionally ignores router `live_downstreams`, disabled forwarding, and exit checks. Keeping the path pure lets downstream UI overlay each hop's router state beside the traced path so routing-vs-router mismatches stand out immediately.
- **Kernel-aligned decoding:** Header commands, 1D word shifting, and 2D codec selection mirror the router kernel's own structs and bit layouts, protected by compile-time `static_assert`s on `Routing2DCodec::ActionBit`, `ACTION_ETH_MASK`, and `mcast_params`.
- **Guaranteed termination and fault tolerance:** Walks always terminate (finite hop actions in 1D; finite `(chip, facing)` cycle detection in 2D), and corrupted header fields (out-of-range scatter/sparse counts, reserved action bits, unknown `noc_send_type`, non-canonical flush bytes) are safely clamped or preserved without throwing.

---

## Extending This Layer

- **New parameterized 1D or 2D header type:** Register it in `manifest::PacketHeaderTypes` ([`manifest/docs/MODEL.md`](../../manifest/docs/MODEL.md)); the templated `Interpreter` and `trace_header_path` overloads handle any `LowLatencyPacketHeaderT<N>` or `HybridMeshPacketHeaderT<N>` automatically.
- **New `NocSendType`:** Add a command struct to `NocCommand` (`fabric_decode_packet_header.hpp`) and handle it in `decode_noc_command`.
- **New `Routing2DCodec::ActionBit`:** Caught at compile time by `trace_2d_path`'s `static_assert`; update 2D hop expansion accordingly.
