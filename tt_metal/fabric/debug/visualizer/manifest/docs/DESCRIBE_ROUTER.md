# Describe router

`describe_router` (`fabric_manifest_describe_router.cpp`) describes one router, whole, while its builder still exists.
Each chip's `FabricBuilder` runs it on every router as it describes the chip ([LOCAL_CHIP.md](LOCAL_CHIP.md)), through
the router builder's `describe_for_manifest` ([BUILDER_HOOKS.md](BUILDER_HOOKS.md)). It returns a `manifest::Router`
with every member filled except one: which sibling feeds each sender channel, which needs the chip's other routers and
is set by `describe_local_chip`.

Most of a router is values its kernel was fed, read through the source tables ([FIELD_TABLES.md](FIELD_TABLES.md)).
This doc covers the rest: the facts that take logic, where each comes from, and the checks that come with them.

## Inputs

`describe_router` reads from one context, `RouterDescribeContext`, which holds references to its sources and copies
nothing out of them:

| Member | What it is | What `describe_router` reads from it |
| --- | --- | --- |
| `router` | The router's `ComputeMeshRouterBuilder` | Its chip, channel and location; its VC shape; the chip's `ConnectionRegistry`; its `FabricEriscDatamoverBuilder` (which sender channels the tensix mux carries, the trimming profile, the end of what it places in L1) |
| `chip_facts` | The chip's `ChipRoutingFacts` | The edge capability of each direction out of the chip |
| `manifest_context` | `FabricManifestContext` | ControlPlane (routing planes, link peers), the cluster (cores), `FabricContext` (the HAL, the packet header) and `FabricBuilderContext` (the stream assignment) |
| `args` | A `RouterArgs` over the router's `KernelInputs` | Every value the kernel was fed, by name. It claims each input it reads |

The router's builder and the chip facts live only while fabric builds. `FabricManifestContext` lives until the
manifest is written ([LOCAL_CHIP.md](LOCAL_CHIP.md)). `RouterArgs` is made for the one router and dropped after it.

### Where values come from

`describe_router` takes each value from the source closest to the kernel:

1. **The kernel's arguments**, wherever one carries the value. Values the builder gives every ERISC alike are read once
per router: each VC's sender count (checked against the builder's VC shape), whether 2D routing is on, which sender channels are worker channels, the credit
counter bases, the slot size, each VC's start in the free-slots stream table, where VC1's teardown semaphores start,
and the live downstreams' inputs. Values that can differ by ERISC are read and recorded per ERISC: every field, which
ERISCs run each channel, and a receiver's `forwards_on_vc`.
2. **The builder**, where no argument carries it: the receivers per VC, the trimming profile, which sender channels the
tensix mux carries, the connections it recorded, and the end of what it placed in L1.
3. **ControlPlane and the cluster**, for the router's place in the fabric: its routing plane, its cores and its link.

`RouterArgs` reads the kernel's arguments:

| Reader | Reads | Used for |
| --- | --- | --- |
| `read_router_arg` | An argument every ERISC is given, which they must agree on | The values read once per router |
| `read_erisc_arg` | One ERISC's argument | Every field, and each of the router's VCs' forwarding and VC2 crossover |
| `read_gated_erisc_arg` | One ERISC's argument that the builder feeds only when a gate is on | A field whose source has an `emitted_when` |
| `find_eriscs_servicing_sender`, `_receiver` | Each ERISC's `IS_*_CHANNEL_<c>_SERVICED` | Who runs each channel |
| `has_define` | A define every ERISC shares | VC gates, VC0 crossover |
| `read_runtime_arg` | One ERISC's runtime argument word, by the label `parse_runtime_args` gave it | Runtime-argument fields |
| `claim_padding`, `claim_runtime_padding` | Nothing: they claim an argument or runtime word fed for a channel, VC or edge the router doesn't have | The padding past the router's own indices |

`RouterArgs` fails when an argument is missing, when a gated one is fed against its gate, or when ERISCs disagree on one
read once per router. Each read claims the input, and `fail_on_unclaimed` fails for any input fed to the router that
nothing claimed and the unrecorded lists don't name ([FIELD_TABLES.md](FIELD_TABLES.md)). So `describe_router` reads
each of the router's per-VC flags once per router, whether or not a channel needs it.

## Steps

`describe_for_manifest` runs, in order:

1. **Label the runtime arguments** (`parse_runtime_args`), each ERISC's, with the walk the kernel reads them with
([FIELD_TABLES.md](FIELD_TABLES.md)).
2. **Shape**, from the arguments and the VC shape. Everything per channel is indexed over it.
3. **Indices**: one `FieldIndex` per VC and channel (`RouterFieldIndices`), the numbers its arguments' `{}` take.
4. **Channels**, VC by VC: each sender, then each receiver, read at its `FieldIndex`.
5. **Downstream edges**, VC by VC, each making its own `FieldIndex` and adding it to `RouterFieldIndices`.
6. **Padding**: claim the indexed arguments and sender channel runtime words the builder feeds at any index that isn't
one of the router's own parts in `RouterFieldIndices`, up to the count it feeds them to,
and the allocation entry each of the kernel's `NUM_SENDER_CHANNELS` sender positions past the router's channels points
at (`SENDER_CH_<p>_ALLOC_ENTRY`; the builder points them at an empty entry).
7. **The router's fields and ERISCs**, per ERISC.
8. **Key, placement, link, credit counters, live downstreams and leftover L1.**
9. **Check the kernel inputs** (`fail_on_unclaimed`): every argument, define and runtime word fed to the router was
read, claimed as padding, or listed as left out ([FIELD_TABLES.md](FIELD_TABLES.md)).

The sections below follow the `Router`'s members in the model's order ([MODEL.md](MODEL.md)).

## Key and placement

`key` names the router on its chip, and `placement` says where it runs:

| Member | From |
| --- | --- |
| `key.direction` | The direction the builder built the router facing |
| `key.routing_plane` | `control_plane.get_routing_plane_id(node, eth_chan)` |
| `placement.eth_chan` | The builder's location |
| `placement.logical_core` | The cluster's SoC descriptor, `get_eth_core_for_channel` |
| `placement.virtual_core` | `cluster.get_virtual_coordinate_from_logical_coordinates` |

The key, such as `E0`, is the router's direction and routing plane: a chip with two E links has `E0` and `E1`.

## Link

`link` describes the Ethernet link the router runs over, and the router on its other end:

| Member | From |
| --- | --- |
| `edge_capability` | The chip facts' capability for the direction the router faces. A router facing a direction with no capability fails `describe_router` |
| `peer` | `control_plane.try_get_connected_mesh_chip_chan_ids` gives the chip and channel on the link's other end. The peer is the router on that channel: one of the routing planes the peer chip has in that direction (`get_active_fabric_eth_routing_planes_in_direction`), which is where `FabricBuilder` builds routers. Null when the link connects to nothing, or to a channel trimmed from the peer's routing planes. A peer can be on another chip, mesh or MPI rank |
| `cross_host` | `control_plane.is_cross_host_eth_link`: the peer chip belongs to another MPI rank, which may run on the same host |
| `wrap` | Whether the link closes a torus axis, below |
| `dispatch_link` | The builder's location |

**Wrap.** A link wraps when the peer is in the same mesh, the link runs east-west or north-south along an axis the
mesh's torus wraps (`describe_mesh_torus`), and the two chips are at opposite ends of that axis: their coordinates
along it differ by its length minus one. On a 1x4 ring, chip 0's W router links to chip 3's E router; the coordinates
differ by 3, so the link wraps, while chip 0's link to chip 1 differs by 1 and doesn't. Fabric records no such flag, so
this definition is the manifest's own, built only from the lookups above.

## Shape

| Member | From |
| --- | --- |
| `num_active_eriscs` | `NUM_ACTIVE_ERISCS` |
| `channel_trimming_overrides_applied` | Whether the builder applied a channel trimming profile to the router |
| `has_tensix_extension` | `FABRIC_TENSIX_EXTENSION_MUX_MODE`: the router's tensix mux carries its VC0 senders other than the worker channel. False on a dispatch link, even in mux mode |

Whether VC0 runs bubble flow control is a field, `vc0_bubble_flow_control`, so it's recorded per ERISC.

## Channels

The router's VCs and the channels on each come from the builder's VC shape (`RouterVcShape`); the manifest stores no
separate counts. The kernel is given only its sender channels per VC and its total receivers, so describe checks each
`ACTUAL_VC<v>_SENDER_CHANNELS` against the VC shape's sender count and fails on a difference.

Channels are listed by VC and by channel within the VC. Each also has the indices the kernel uses:

- **Compact index**: the channel's index over this router's own counts, VC by VC (VC0's senders, then VC1's, and so
on), as the builder numbers it (`RouterVcShape::flat_sender_id`, `flat_receiver_id`). Most per-channel arguments are
indexed by it, as are the credit counter arrays.
- **Fabric position** (senders only): the channel's index in the fabric's free-slots stream table, which is laid out
for the fabric's maximum counts. VC0 starts at 0, and each other VC at `VC<v>_FABRIC_POSITION_START`.

**Status** (`status`): `active` when an ERISC runs the channel's step. Otherwise the reason, checked in the order the
builder applies them:

1. `vc_not_serviced`: the kernel doesn't run the VC on this router. VC0 always runs, VC1 only under
`FABRIC_2D_VC1_SERVICED`, and VC2 only under `FABRIC_2D_VC2_SERVICED`.
2. `mux`: the tensix mux carries the channel's traffic (the builder's `is_sender_channel_carried_by_mux`): in mux mode
the router runs only its worker channel.
3. `trimmed`: the applied channel trimming profile turned it off (a sender it doesn't use, or a receiver whose data it
doesn't forward).

A channel no ERISC runs, for none of these reasons, fails `describe_router`: the manifest would otherwise call a broken
channel idle.

**Serviced by** (`serviced_by_eriscs`): the ids of the ERISCs whose `IS_SENDER_CHANNEL_<c>_SERVICED` or
`IS_RECEIVER_CHANNEL_<c>_SERVICED` is set, where `<c>` is the compact index. Empty when the kernel doesn't run the VC.

**Ring buffer** (`ring_buffer`): the channel's packet slots, each `CHANNEL_BUFFER_SIZE` bytes, read as the kernel's
`ChannelAllocations` reads them: the channel's entry (`SENDER_CH_<c>_ALLOC_ENTRY` or `RECEIVER_CH_<c>_ALLOC_ENTRY`,
by compact index), then that entry's `LOCAL_ALLOC_ENTRY_<i>_BASE` and `_SLOTS`. Registered as the run's packet header
type (`visit_packet_header_type` over the packet header config), one element per slot: each slot's header is typed, and
the payload after it is raw. Null when the channel has no slots.

### Senders

**Producer** (`producer`): what feeds the channel. `describe_router` sets the producers the router itself shows: a
worker channel (`SENDER_CH_<c>_IS_WORKER_CHANNEL`) is fed by the local worker, or on VC0 of a router with a tensix
extension by the tensix mux. A channel a sibling feeds is set by `describe_local_chip`, from that sibling's downstream
edge ([LOCAL_CHIP.md](LOCAL_CHIP.md)). Otherwise null.

**First-level ack** (`first_level_ack`, a field): whether the channel takes first-level acks, from
`ENABLE_FIRST_LEVEL_ACK_VC<v>`. VC0's follows deadlock avoidance, and VC1's and VC2's are always 0 (the host rejects
first-level acks on them). The channel's credits are its compact index's element of the router's `to_sender_completion`
counter array, and of `to_sender_ack` when the flag is set: the router takes every VC's credits through L1 counters, and
`router_sender.hpp` `static_assert`s it. The stream registers the builder also names (`TO_SENDER_<c>_PKTS_COMPLETED_ID`,
`TO_SENDER_<c>_PKTS_ACKED_ID`) and `VC<v>_USES_COUNTER_CREDITS` are left out for that reason. The mesh's
`credit_transport` records the builder's plan ([DESCRIBE.md](DESCRIBE.md)).

### Receivers

**Forwards on** (`forwards_on_vc`): per ERISC, the VC whose downstream edges that ERISC gives the receiver's step.
Null on an ERISC that doesn't run the step, or where the VC's forwarding is off (`DISABLE_RX_CH<v>_FORWARDING`, which
the builder sets for VC0 on a speedy router and for VC2 always): the channel only delivers. Otherwise
`receiver_channel_forwards_on_vc` (`fabric_common.h`), which the kernel calls too: VC1 where the VC crosses over to it,
else its own. VC0 crosses over under `FABRIC_2D_VC0_CROSSOVER_TO_VC1`, VC2 under `VC2_CROSSOVER_TO_VC1`, and VC1 never.

**Peer receiver slots** (`peer_receiver_slots`): per ERISC, the slots of the link peer's receiver channel at the same
compact index, which this router's senders on its VC write into over Ethernet. Read as the kernel's
`RemoteReceiverChannel` reads them (`router_sender.hpp`): the channel's entry, `REMOTE_RECEIVER_CH_<c>_ALLOC_ENTRY`,
then that entry's `REMOTE_ALLOC_ENTRY_<i>_BASE` and `_SLOTS`. The builder copies them from the peer's channel layout,
one entry per receiver channel, so none is padding. Plain numbers: the slots are in the peer's L1, and the peer's own
manifest records them as its receiver's `ring_buffer`.

## Downstream edges

`intra_chip_downstream_edges` lists the router's persistent connections to its siblings' sender channels, on the same
chip and routing plane, by VC. They're the chip's `ConnectionRegistry` records whose source is this router, as
`establish_connections_to_router` recorded them, so each edge says what the builder chose.

| Member | From |
| --- | --- |
| `edge` | The kernel's `EDGE_<n>`. In 2D, the sibling's direction's compact index among this router's other directions, plus one (`get_receiver_channel_compact_index`, which the adapter uses too). In 1D there's one edge, `1` |
| `downstream_channel` | The sender channel the edge lands on, as a `SenderChannelRef`: the sibling (the connection's chip and direction, and ControlPlane's routing plane for the sibling's channel), the edge's VC, and the channel within it |
| `through_tensix_mux` | Whether the connection ends at the sibling's tensix mux rather than its ERISC |
| `fields` | The edge's free-slots stream, its teardown semaphore, and its downstream wiring: where the router is told the landing channel is (its ring buffer, its router's NoC coordinates, its connection semaphore and its conn_info). Each runtime value is read by the edge's VC and number, which `parse_runtime_args` labels it by ([FIELD_TABLES.md](FIELD_TABLES.md)) |

Edges are sorted by `edge`. The kernel never forwards on VC2, so VC2 has no edges. Two edges in one slot fail
`describe_router`. So does an edge on a VC whose `VC<v>_DOWNSTREAM_MASK` doesn't set its slot, or whose downstream block
the kernel doesn't read: the edge's runtime values have no label. A set bit with no edge leaves its values unread, which
the unclaimed check fails.

## Live downstreams

`live_downstreams` is, for VC0 and VC1, the directions the router forwards packets to: what the kernel's
`live_downstreams<VC>()` (`router_downstream.hpp`) computes at compile time. Both call
`Routing2DCodec::live_downstreams` (`fabric_common.h`) with the same arguments, read once per router: `MY_DIRECTION`,
the VC's `VC<v>_DOWNSTREAM_EDM_SIZE`, `IS_INTERMESH_ROUTER` and `IS_INTRAMESH_ROUTER_ON_EDGE`. The rule is shared
rather than copied.

`live_downstreams` returns a mask of action bits; `describe_router` keeps each VC's as the directions whose bits it
sets, in enum order. A VC whose downstream array is empty
(the builder gives VC1 size 0 on a router with no VC1 receiver) has none. Null in 1D, where a packet's route says only
whether to forward, to the router's one downstream.

## Credit counters

`credit_counters` is the router's four L1 arrays of `uint32_t` credit counters, at the bases the kernel is given
(`TO_SENDER_REMOTE_ACK_COUNTERS_BASE_ADDR` and the other three). The kernel sends each pair to the peer in one packet,
so it relies on the arrays being back to back and the same size, and the size comes from that spacing. Each holds one
counter per sender channel, by compact index: the `to_sender` arrays count this router's own sender channels, and the
`receiver` arrays the peer's, as `credit_counter_indexed_by` says. Each array is one region.

The arrays are active when any of the router's ERISCs is fed `VC<n>_USES_COUNTER_CREDITS` (`uses_credit_counters`):
the same arguments the kernel's `any_vc_uses_counter_credits` reads, so the manifest and the kernel decide it from the
builder's credit transport plan.

## ERISCs and the router's fields

`eriscs` has one entry per RISC the kernel runs on, in RISC order, from its `KernelInputs`:

| Member | From |
| --- | --- |
| `processor` | The processor the kernel was created on |
| `physical_erisc` | The HAL's `get_active_eth_physical_erisc`: the processor's index, except in Blackhole single-ERISC mode, where base firmware keeps ERISC0 and the one processor runs on ERISC1. It indexes the `soft_reset` reset masks in `arch.core_registers` |
| `opt_level` | What `create_kernel` passed to `CreateKernel` (the builder's `get_kernel_opt_level`): `o3`, or `os` where the router has both VC1 and VC2 and wouldn't fit in code space at O3 |

`fields` is a `RouterFields` on each ERISC, filled from its source table.

## Leftover L1

`leftover_l1` is the L1 from the end of what the router places (the ERISC builder's `get_allocated_l1_end_address`) to
the end of the L1 the router may load into (`max_l1_loading_size`), as `std::byte`, or null when nothing is left. With
the streaming profiler on, `LinkSyncL1` sits above `max_l1_loading_size`, so it isn't leftover. It's never active,
since nothing is placed there; capture still reads its bytes, so a stray write shows.

## Fields and regions

The router's, each channel's and each edge's fields come from the source tables, one fields struct per
ERISC ([FIELD_TABLES.md](FIELD_TABLES.md) says how an entry fills a member). `describe_router` also registers regions where
no single argument gives the location: ring buffers, the credit counter arrays and leftover L1
([TYPE_REGISTRY.md](TYPE_REGISTRY.md)).

**Active.** Every L1 region says whether anything writes it on this run ([FORMAT.md](FORMAT.md)). An `L1At` member
follows its entry's `active_when` gate. Of `describe_router`'s own regions, ring buffers are always active, the credit counter
arrays as above, and leftover L1 never.

**Stream registers.** Each `StreamReg` member's entry names its role. `describe_router` resolves the role for the channel or
edge, checks the stream id the kernel is fed against the stream assignment, and describes the register
(`describe_stream_register`):

| Role | The id must be | Active when |
| --- | --- | --- |
| `sender_free_slots` | `StreamAssignment::id(role, vc, channel)`, the channel within its VC, or the unused id exactly when `has` is false | Always |
| `vc2_sender_free_slots` (a VC2 sender channel's `free_slots`) | VC2's pinned id (`StreamRegAssignments::IncrementOnWrite`) | Always |
| `receiver_pkts_sent` | `id(role, receiver channel, 0)`, by the receiver channel's compact index | Always |
| `downstream_free_slots` | `id(role, vc, edge - 1)`, the edge's compact index | Always |
| `multi_risc_teardown_sync` | Its pinned id (`StreamRegAssignments::Scratch`) | `NUM_ACTIVE_ERISCS` > 1: `sync_erisc` writes it only between two ERISCs |
| `eth_retrain_link_sync` | Its pinned id | Any ERISC has `ENABLE_CONTEXT_SWITCH`: the master sets it, and the other ERISC acks it |

The register's address is, from the HAL, the stream's space-available register for a count and its remote-source
register for a scratch role. Its `read_mask` is the role's (`get_stream_register_read_mask`).

## Checks

Each fails `describe_router`, and so fabric init, with a message starting `Fabric manifest:`:

| Check | Fails when |
| --- | --- |
| Every kernel input is accounted for | A compile-time argument or define fed to the router is neither read, claimed as padding, nor listed as left out; or it's read and listed as left out |
| `RouterArgs` reads what was fed | An argument is missing; a gated argument is fed against its gate; ERISCs disagree on a value read once per router |
| A stream register is where the stream assignment put it | A field's stream id isn't the one its role's assignment gives |
| A channel off is off for a reason | No ERISC runs a channel, and the VC is run, it isn't carried by the mux, and it isn't trimmed |
| One edge per slot | Two edges on a VC land in one slot |
| The downstream mask is the edges | An edge reads a runtime value its VC's `VC<v>_DOWNSTREAM_MASK` didn't label, or a value the mask labelled goes unread; and labelling fails for a mask whose set bits aren't `NUM_DOWNSTREAM_SENDERS_VC<v>`, or a NoC word with bytes past its edges |
| The router has a link | The direction it faces has no edge capability |
| Regions are whole arrays | An array's size isn't a whole number of its elements |
| The connections were recorded | The chip has no `ConnectionRegistry` |

What `describe_router` doesn't check is fabric's wiring against itself, such as two routers on a link naming each other.
That's fabric's to test. The rules the finished manifest keeps are `validate_manifest`'s ([MODEL.md](MODEL.md)).

## Rules the manifest copies

A few facts are decided by a rule in the kernel or the builder that no argument or builder accessor carries. `describe_router` copies each rule; if fabric changes one, update the code here too. Only the channel status has a check.

| Rule | Where fabric decides it |
| --- | --- |
| A channel's status reason, in the builder's order: the VC isn't run, then mux, then trimmed | The kernel's VC gate, `is_vc_configured` (`fabric_erisc_router_ct_args.hpp`, from `FABRIC_2D_VC<v>_SERVICED`); `FabricEriscDatamoverBuilder`'s constructor, which applies mux servicing before `apply_channel_trimming_overrides` |
| Which VCs the kernel runs: VC0 always, VC1 under `FABRIC_2D_VC1_SERVICED`, VC2 under `FABRIC_2D_VC2_SERVICED` | `is_vc_configured` (`fabric_erisc_router_ct_args.hpp`), which `runs_vc` (`router_common.hpp`) combines with each receiver channel's serviced flag |
| Which input says each VC's receiver crosses over to VC1: `FABRIC_2D_VC0_CROSSOVER_TO_VC1` for VC0, `VC2_CROSSOVER_TO_VC1` for VC2, nothing for VC1 | `is_vc_crossover_to_vc1` (`fabric_erisc_router_ct_args.hpp`) |
| VC0's senders start at position 0 in the free-slots stream table; VC1's and VC2's at `VC<v>_FABRIC_POSITION_START` | `fabric_position_for_compact_sender` (`fabric_erisc_router_ct_args.hpp`) |
| A worker channel's producer: the local worker, or on VC0 the tensix mux when the router has a tensix extension | The mux kernel's connection to the router's worker channel, which the tensix builder sets up (`FabricTensixDatamoverMuxBuilder`) |
| An edge's slot: the sibling's direction's compact index among this router's other directions | `get_receiver_channel_compact_index`, which the adapter's `add_downstream_connection` uses too |
| An edge's wiring words, which `parse_runtime_args` labels by edge: its rank among the VC's edges (the mask's set bits), and its NoC coordinates one byte each of the VC's `NOC_X` and `NOC_Y` words | `init_downstreams` and `dense_noc_x` (`router_downstream.hpp`) |
| An edge's teardown semaphore, which `parse_runtime_args` labels by edge: its rank among its VC's edges, after the earlier VCs' `NUM_DOWNSTREAM_SENDERS_VC<v>` | `RuntimeArgs::vc1()` and `vc2()` (`router_init.hpp`), each edge indexing its VC's by its dense index (`router_downstream.hpp`) |
| The four credit counter arrays are back to back and the same size | `num_words_consumed_per_counter` in `FabricEriscDatamoverConfig`'s constructor (`erisc_datamover_builder.cpp`), which nothing exposes |

## Adding a fact about a router

1. Add the member to the model ([MODEL.md](MODEL.md)) where it sits, with a comment saying what it holds and when it's
null.
2. Fill it in the function for its block, from `RouterDescribeContext`: an argument that carries it first, then the
builder's accessor, then ControlPlane or the cluster. Copy a rule only when none of them has it, and add a row to
"Rules the manifest copies". If it needs another router on the chip, fill it in `describe_local_chip` instead.
3. If it reads an argument or define, take it off the unrecorded lists. If the argument is indexed by channel, VC or
edge, read it for every one of the router's own, not only where a channel needs it, and add it to
`k_describe_router_indexed_args` (`fabric_manifest_padding.cpp`). If it's a region, register it with its type ([TYPE_REGISTRY.md](TYPE_REGISTRY.md)).
4. Write and read it ([SERDE.md](SERDE.md)), and add its key to [FORMAT.md](FORMAT.md).
5. Describe it here, with the check that keeps it honest, if any.
