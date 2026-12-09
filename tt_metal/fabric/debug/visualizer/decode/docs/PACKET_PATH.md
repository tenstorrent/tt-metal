# Packet paths

How decode shows a packet waiting in a ring buffer slot: what it does where it delivers, the route its header holds,
and the hops that route takes from the router that reads it next. The packet header interpreters write the command and
the route, as each slot's `decoded` (see [INTERPRET.md](INTERPRET.md)). The path is a conclusion across routers, so
it's the ring buffer's analysis, written by `analyze_header_slots` in the router stage and walked through
`MeshGeometry`, which the rank builds once.

```mermaid
flowchart LR
    header(["packet header<br/>one slot"]) --> command["make_noc_command_json"]
    header --> route["1D: read_1d_hop_actions<br/>2D: split_2d_route_maps"]
    route --> path["trace_header_path"]
    location(["SlotLocation<br/>router, slot's channel"]) --> path
    geometry(["MeshGeometry"]) --> path
    command --> decoded(["slot's decoded:<br/>command, route"])
    route --> decoded
    header --> written["is_slot_written"]
    written --> analysis(["ring buffer's analysis:<br/>slots: written, path"])
    path --> analysis
```

## The slot

| Key | What it is |
| --- | --- |
| `payload_size_bytes`, `noc_send_type`, `src_ch_id` | The members every header type shares |
| `command` | What the packet does where it delivers: the command member the router reads for its `noc_send_type`, with each NOC address split into `{ x, y, address }` by the manifest's NOC address layout |
| `route` | The route as the header holds it |

Each part reads the header the way the router kernel does, through the kernel's own types and helpers. A slot no
packet was ever written to is all zero, since routers zero every header at startup; its `decoded` shows the zeros as
read.

## The ring buffer's analysis

Each ring buffer that capture read in full has an `analysis` on its node: `{ slots }`, one per slot, in slot order.

| Key | What it is |
| --- | --- |
| `written` | Whether a packet was ever written to the slot: some byte of its header isn't zero (`is_slot_written`) |
| `path` | The nodes the slot's route reaches. Null for a slot never written |

## The route

**1D** (`LowLatencyPacketHeaderT`): a list of hop actions. Each router reads the low field of the routing word and
shifts it out before forwarding; when the word runs out, the next extension word refills it. `read_1d_hop_actions`
reads them in that order, up to and including the first action that doesn't forward. The route is
`{ actions: [...] }`, each action by name.

**2D** (`HybridMeshPacketHeaderT`): a route buffer holding two maps, the Y map with one action byte per row of the
mesh, then the X map with one per column. Each action byte has a bit per direction (east, west, north, south, z) and a
local delivery bit, the enumerators of `Routing2DCodec::ActionBit`, and two reserved bits. The route is
`{ y, x, dst, mcast }`: both maps' bytes as their set bits by name, such as `["action_east", "action_local_deliver"]`,
with a reserved bit as its value; the destination chip (for a multicast, the chip the map was built from); and the hops
in each direction, or null for a unicast.

## Mesh geometry

`MeshGeometry` holds what a walk needs that the model doesn't give directly, built once per rank from the manifest:

- each mesh's grid: its shape, which axes wrap, its express axis, and the chip at each coordinate;
- each chip's coordinate;
- the router of this rank that receives from each side of a chip, on each routing plane: the router facing that
side.

| Function | Gives |
| --- | --- |
| `find_next_chip(chip, direction)` | The chip one coordinate step that way: north is y - 1, south y + 1, east x + 1, west x - 1, wrapping on a torus axis. Null past an edge that doesn't wrap, and for Z |
| `find_receiving_router(chip, plane, facing)` | The `RouterRef` of the router that receives what arrives from that side. Null when it isn't on this rank |
| `find_neighbor_directions(chip)` | The cardinal directions from a chip that reach another chip of its mesh |
| `find_chip_coord`, `find_chip_at`, `find_mesh` | The grid's lookups |

Everything else about a router, the walk reads from the model through `manifest::find_router`: its facing (its first
ERISC's `my_direction`), its link's peer and edge capability, and each receiver channel's `forwards_on_vc` and
`intermesh_ingress`. The manifest's validator checks that every ERISC of a receiver agrees on those two, and that no
two routers of a chip and plane face the same way, so the walk reads the first ERISC's and trusts the lookup.

## The path

A path is a list of nodes. Each node but the first links to its parent, so it's a chain in 1D and for a 2D unicast,
and a tree for a 2D multicast. A node is a hop or a stop, written with its `kind`.

A **hop** (`"kind": "hop"`) is where a router reads the route:

| Key | What it is |
| --- | --- |
| `chip` | The chip the hop is on |
| `router` | The router whose receiver reads the hop. Null when the chip is another rank's |
| `vc` | That receiver's VC. Null once the walk has passed a hop with no router |
| `from` | `{ parent, via }`: the node this one came from, and the direction that node sent it in. Null on the first node |
| `reads` | 2D only: which map the hop's action byte came from, `y` or `x`. Null in 1D |
| `action` | What the hop reads: a 1D hop action by name, or a 2D byte as its set bits by name |
| `delivers` | Whether the action writes to the chip |
| `end` | `delivered` or `no_action` when the action sends the packet nowhere; null when the branch goes on |

A **stop** (`"kind": "stop"`) is where a branch ends before anything reads it:

| Key | What it is |
| --- | --- |
| `chip` | The chip the branch reaches. Null past the edge of a mesh, and past a Z link decode can't follow |
| `from` | As a hop's. Null on the first node: a sender slot whose link leaves the mesh |
| `end` | Why the branch ends |

### The first node

The path starts at the router that reads the slot's route next, found from the slot's channel. Every ring buffer is a
channel's, and `analyze_header_slots` fails if one isn't:

```mermaid
flowchart TD
    slot(["slot's channel"]) --> kind{"receiver or sender?"}
    kind -- "receiver" --> own["its own router, on the slot's VC"]
    kind -- "sender" --> intermesh{"link leaves the mesh?"}
    intermesh -- "yes" --> leaves["stop: leaves_mesh"]
    intermesh -- "no" --> far["follow the router's link:<br/>the receiver at the far end, same VC"]
```

A receiver slot's packet arrived here and is read by this router. A sender slot's packet is about to be sent, so it's
read next by the router at the far end of this router's link.

### Following a link

Each forward follows one link out of a chip:

```mermaid
flowchart TD
    forward(["send in a direction from a chip"]) --> z{"direction is Z?"}
    z -- "no" --> next{"find_next_chip"}
    next -- "none" --> off["stop: off_mesh"]
    next -- "a chip" --> hop["hop on that chip, facing the opposite way,<br/>read by find_receiving_router"]
    z -- "yes" --> z_router{"chip's Z router on this rank,<br/>with a peer?"}
    z_router -- "no" --> unknown["stop: unknown_chip"]
    z_router -- "yes" --> edge{"intermesh link?"}
    edge -- "yes" --> leaves["stop: leaves_mesh, at the peer's chip"]
    edge -- "no" --> z_hop["hop on the peer's chip, facing Z"]
```

Hops are placed by mesh coordinate, so every hop has a chip, on this rank or not. A hop whose chip is another rank's
has no `router` and no `vc`, and the walk goes on through the geometry.

The `vc` of each hop after the first is the VC its parent's receiver forwards on (`forwards_on_vc`). Once a hop has no
router, its children's VC is unknown.

### The 1D walk

Node `i` reads hop action `i`. A forward leaves the chip straight through, by the side opposite the one it arrived on.
On a mesh that wraps around, the fabric wires together the two routers of every chip with exactly two neighbors, so a
forward arriving from one leaves toward the other and turns the corner (`find_1d_exit_direction`). The chain ends at
the first action that doesn't forward.

### The 2D walk

Each hop reads one action byte, from the Y map at its chip's row or the X map at its column, as the router's codec
picks it:

- an intermesh ingress receiver reads Y first;
- otherwise a router facing east or west reads X, and so does one facing Z on a mesh whose express axis is X;
- any other reads Y first, and falls back to X when its Y byte is empty.

Each direction bit set in the byte adds a child, lowest bit first, and the walk goes breadth first. The node list is
the walk's queue, so it's in the order hops are reached. A hop reaching a chip and side the path already reached is
a `loops` stop, so a bad route can't walk forever.

### Why a branch ends

| `end` | When |
| --- | --- |
| `delivered` | A hop: the action delivers to the chip and sends the packet nowhere |
| `no_action` | A hop: the action is empty, a 2D byte with no direction or local bit, or a 1D noop |
| `off_mesh` | A stop past the edge of a mesh that doesn't wrap that way. It has no chip |
| `unknown_chip` | A stop past a Z link decode can't follow: the chip's Z router isn't on this rank, or has no peer |
| `loops` | 2D: a stop at a chip and side the path already reached |
| `leaves_mesh` | A stop past an intermesh link, whose far side rewrites the map as the packet lands. Its chip is the link's peer |

Every other `end` is a stop's. A stop reads nothing, but the visualizer still draws the arrow toward it.

## What the path doesn't model

The path decodes the route as written. It doesn't model the routers: a hop's live mask, whether forwarding is
disabled, and the exit check are left for the visualizer to show beside the hop, through the hop's `router`. So a
path can go where a router would refuse to send the packet, and that difference is what the visualizer shows.
