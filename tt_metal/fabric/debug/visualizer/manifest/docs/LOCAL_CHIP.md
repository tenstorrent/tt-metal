# Local chip

`describe_local_chip` (`fabric_manifest_describe_chip.hpp`) describes the local part of a chip this rank opened: its
routers, and the facts that need all of them or the whole chip. `FabricBuilder::publish_manifest_chip` calls it at
build time, once per local chip, right after `create_kernels`, while the chip's builders still exist
([BUILDER_HOOKS.md](BUILDER_HOOKS.md)), and publishes what it returns. The chip it makes is finished: nothing edits
it after it's published, and describe only places it in its mesh at write time ([DESCRIBE.md](DESCRIBE.md)).

The line between this step and `describe_router` ([DESCRIBE_ROUTER.md](DESCRIBE_ROUTER.md)) is scope. `describe_router`
makes one whole `Router` from that router's own builder. This step holds only what no single router can know: the
routers' order, that their keys are unique, which sibling feeds each sender channel, and how the chip's routers sync.

## Inputs

| Input | From | Lives until write time? |
| --- | --- | --- |
| `FabricManifestContext` | `get_fabric_manifest_context(fabric_context_)`: ControlPlane, the cluster, `FabricContext` (the HAL, the packet header) and `FabricBuilderContext` (the stream assignment, the router config, `PublishedChips`) | Yes |
| The chip's fabric node | `FabricBuilder::get_local_fabric_node_id()` | No |
| The chip's router builders | `FabricBuilder::get_routers()`, by Ethernet channel | No |
| The chip's routing facts | `FabricBuilder::get_chip_facts()`: each direction's edge capability | No |
| The chip-wide kernel values | `FabricBuilder::kernel_creation_context()`: the master router's channel, the router count and the router channel mask | No |

`FabricManifestContext` (`fabric_manifest_describe.hpp`) is what every describe function reads beyond the builders.
It exists before fabric builds and when the manifest is written, so build-time and write-time functions both take it.
It holds references only, and `get_fabric_manifest_context` fails unless fabric's routers have been built.

## Steps

`describe_local_chip` runs, in order:

1. **Describe each router.** Each router builder's `describe_for_manifest(chip_facts, manifest_context)` runs
`describe_router` on it and returns a whole `Router`.
2. **Order the routers** by Ethernet channel.
3. **Check the keys** (`check_router_keys_unique`). No two routers share a key: a key is the router's direction and
routing plane, which ControlPlane gives each channel once.
4. **Set sibling producers** (`describe_sibling_producers`), below.
5. **Describe the local sync** (`describe_local_sync`), below.
6. **Make the `LocalChip`**: its `z_port_role` (`z_role_of` over the chip's edge capabilities), its `local_sync` and
its routers.
Then `publish_manifest_chip` publishes it to `PublishedChips`.

The chip's place (`chip_id`, `mesh_coord`, `host_rank`) and its `LocalChip`'s ids (`physical_chip_id`, `asic_id`) are
left for describe, which fills the place for every chip, local or remote, and the ids for each local one.

## Sibling producers

A sender channel's producer is who writes into it. `describe_router` sets the producers it can see from the router
itself: the local worker, or the router's tensix mux. A sender channel a sibling router feeds is the other end of that
sibling's downstream edge, so it's set here, once every router exists.

Each router's downstream edges already name the sibling's sender channel they land on, as a `SenderChannelRef`
([DESCRIBE_ROUTER.md](DESCRIBE_ROUTER.md)). For each edge, `set_producer_from_edge` gives that channel the edge's router
as its producer, a `SiblingRouter`. An edge that ends at the sibling's tensix mux sets no producer: the mux, not the sender
channel, takes the traffic. So the chip's connections are read once, by `describe_router`, and producers and edges can't
disagree. The tests' hand-built facts set producers through `set_producer_from_edge` too.

It fails when an edge lands on a router the chip doesn't have, past that router's sender channels, or on a channel
that already has a producer: a second edge, or the local worker or tensix mux. Each would leave a producer the
manifest can't state.

## Local sync

At startup, the chip's routers sync through their `local_sync` words: each notifies the master router, which then
notifies them all. `describe_local_sync` describes that from the values every router's kernel was fed
(`KernelCreationContext`):

| Member | From |
| --- | --- |
| `master` | The router on `master_router_chan`, as a `RouterRef` to it on this chip. Fails when no router is on that channel |
| `num_routers` | `num_local_fabric_routers` |
| `router_channels_mask` | `router_channels_mask`: bit N set for the router on Ethernet channel N |

## PublishedChips

`PublishedChips` (`fabric_manifest_describe_chip.hpp`) holds each local chip's finished `LocalChip`, by physical
chip id, from build time until the manifest is written. `FabricBuilderContext` owns it, since it outlives each
`FabricBuilder`.

- `publish` fails when a chip is published twice, when its id is out of range, or when the chip has a different
number of routers than its builder initialized (`FabricBuilderContext::get_num_fabric_initialized_routers`), so a
manifest never silently misses a router.
- `get` fails for a chip that wasn't published. Describe checks `has` first: a local chip that built no routers
published nothing, and gets an empty `LocalChip`.

## Adding a chip fact

1. Add the member to `LocalChip` (`fabric_manifest_model.hpp`), with a comment saying what it holds and when it's
null. A fact about the chip's place, which remote chips have too, goes on `Chip`.
2. If one router knows it, it belongs on the `Router`, in `describe_router`. If it needs several routers or the whole
chip, fill it here, from the `FabricBuilder` or the routers already described. If it's about the chip's place and not
what it built, fill it in describe.
3. Write and read it ([SERDE.md](SERDE.md)), and add its key to [FORMAT.md](FORMAT.md).
