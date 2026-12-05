# Model

The model (`fabric_manifest_model.hpp`) is the manifest as C++ structs, and can be thought of as the "mental model" that we keep in terms of describing the fabric as a whole. One `ManifestFacts` is one rank's manifest.
Every stage of manifest generation either fills part of it or reads it:

```
 router builders ──► describe_local_chip ──► PublishedChips ──┐
                     (describe_router each)                   ▼
 ControlPlane, cluster, HAL ─────────────────────────► describe_manifest
                                                              │
                                                              ▼
                                                        ManifestFacts ◄── validate_manifest
                                                              │
                                                        writer, reader
                                                              ▼
                                                            JSON
```

The JSON follows the model block for block: the writer turns each struct into an object, keys each list by its
elements' names (`M<mesh>`, `C<chip>`, a router's key, `vc<v>`, `ch<c>`, `erisc<r>`), and writes each reference as a
path. The reader turns it back ([SERDE.md](SERDE.md)). So this doc covers the model's structure: its tree, which stage
fills each block, how its parts refer to each other, and the rules it keeps. What each key means is in
[FORMAT.md](FORMAT.md), and the comments on each member in `fabric_manifest_model.hpp` say the same for the C++.

## The tree

```
ManifestFacts
├── run: RunInfo                     this process and its build
├── fabric: FabricInfo               the fabric's settings, and what fabric derived from them
├── arch: Arch                       what the architecture fixes on every router core
└── meshes: Mesh[]                   every mesh in the mesh graph, by mesh id
    └── chips: Chip[]                every chip in the mesh, local or remote
        ├── place                    chip_id (its key), mesh_coord, host_rank
        └── local: LocalChip         null for a remote chip
            ├── ids                  physical_chip_id, asic_id
            ├── z_port_role, local_sync
            └── routers: Router[]    by Ethernet channel
                ├── key              direction and routing plane, which name the router on its chip
                ├── placement        eth_chan, cores
                ├── link: EthLink    edge capability, peer, cross_host, wrap, dispatch_link
                ├── shape            VC, channel and ERISC counts
                ├── credit_counters  the L1 credit counter arrays
                ├── channels         senders and receivers, by VC then channel
                ├── intra_chip_downstream_edges   by VC, keyed by edge
                ├── live_downstreams 2D only
                ├── fields           the router's fields, per ERISC
                ├── eriscs           the RISCs the kernel runs on
                └── leftover_l1
```

The envelope, the keys before the facts that say how to read them ([FORMAT.md](FORMAT.md)), isn't in the model. The
writer makes `vocabulary` from `k_vocabulary_lists`, `field_categories` from the source tables, and `field_sets` by
sharing the fields blocks the model holds ([SERDE.md](SERDE.md)).

## Who fills each block

Each block is filled by one stage, from the sources that stage reads:

| Block | Filled by | When |
| --- | --- | --- |
| A `Router`, whole, except its sender channels' sibling producers | `describe_router` ([DESCRIBE_ROUTER.md](DESCRIBE_ROUTER.md)) | At build time, per router |
| A sender channel's sibling `producer` | `describe_local_chip` ([LOCAL_CHIP.md](LOCAL_CHIP.md)), from the chip's routers' downstream edges | At build time, per chip |
| A `LocalChip`'s `z_port_role`, `local_sync` and `routers` | `describe_local_chip` | At build time, per chip |
| A chip's place, and its `LocalChip`'s ids | `describe_chip` ([DESCRIBE.md](DESCRIBE.md)) | At write time |
| A `Mesh`, except its chips' local part | `describe_mesh` | At write time |
| `run`, `fabric`, `arch` | `describe_run`, `describe_fabric`, `describe_arch` | At write time |

A chip's `LocalChip` (`z_port_role`, `local_sync`, `routers`) is finished at build time and kept in `PublishedChips`
until the manifest is written. `describe_chip` copies it into the chip and adds its ids, so nothing edits a block after
the stage that fills it.

## Conventions

- **Null means "isn't there"; empty means "there are none".** A `std::optional` member is null where the thing doesn't
exist or doesn't apply, and the member's comment says when: a link with no peer, a channel with no slots, another
host's mesh's credit transport, a remote chip's `local`. A field's content is null when the builder didn't allocate what it describes.
- **Remote chips hold only their place.** A chip this rank didn't open has its `chip_id`, `mesh_coord` and
`host_rank`, and its `local` is null. Its own rank's manifest holds the rest. A chip's `FabricNodeId` is its mesh's id
and its `chip_id` (`get_fabric_node_id`).
- **Indexed vectors.** Channels are a `ByVc<ByChannel<...>>`, indexed by VC then channel, as many as the builder's VC
shape has, and edges a `ByVc<KeyedList<DownstreamEdge>>`, each VC's ordered by edge. Each has one entry per VC the router
has.
A `ByErisc<T>` (`eriscs`, a receiver's `forwards_on_vc` and `peer_receiver_slots`, every
`fields`) is indexed by ERISC id, one entry for each of the router's `eriscs`, because the builder gives each ERISC its
own compile-time arguments.
A channel's `serviced_by_eriscs` lists ERISC ids. `live_downstreams` is a `ByEnum` over `DownstreamArrayVc`, not a
`ByVc`: it always has VC0 and VC1, the VCs with a downstream array, whatever VCs the router has.
- **Keyed lists.** The meshes are a `KeyedList<Mesh>`, keyed by each mesh's `Key<MeshId>`; a mesh's chips a
`KeyedList<Chip>`, keyed by each chip's `Key<LogicalChipId>`; a local chip's routers a `KeyedList<Router>`, keyed by
each router's `Key<RouterKey>`; and a mesh's credit transport a `KeyedList<VcCreditTransport>`, keyed by VC. No two
in any of them share a key.
- **Fields.** A router's, channel's and downstream edge's fields are the values its kernel is fed. Each ERISC's are a
typed struct, `RouterFields`, `SenderChannelFields`, `ReceiverChannelFields` or `DownstreamEdgeFields`, with one member
per value: an `L1At<T>` region, a `StreamReg<T>` register, a number, a flag or an enum. Each struct's source table
([FIELD_TABLES.md](FIELD_TABLES.md)) says which input fills each member.
- **Regions and stream registers name a registered type.** Each is made for a C++ type `T` and takes
`get_manifest_type_name<T>()`, which compiles only for a registered type: a `content::L1` through
`register_l1_region<T>`, and a fields struct's `L1At<T>` or `StreamReg<T>` member through its `T`. So every type name in the model is one decode has
([TYPE_REGISTRY.md](TYPE_REGISTRY.md)).
- **Enums are the build's own.** Members hold fabric's enums, such as `eth_chan_directions` or `Topology`, not
strings. The writer spells them in lower case, and the
vocabulary lists every spelling of each label key's enum.

## References

Parts of the model that refer to another router hold a reference to it rather than a copy:

| Reference | Names | Used by |
| --- | --- | --- |
| `RouterRef` | A router on any chip: its `FabricNodeId` and `RouterKey` (direction and routing plane) | A link's `peer`, `local_sync.master`, a `SiblingRouter` producer's `router` |
| `SenderChannelRef` | A sender channel on any router: its `RouterRef`, its VC and its index within the VC | A downstream edge's `downstream_channel` |

`SenderChannelProducer` is who writes into a sender channel: the chip's worker (`Worker`), the router's tensix
mux (`TensixMux`), or a sibling (`SiblingRouter`, holding the sibling's `RouterRef`).

`find_mesh`, `find_chip` and `find_router` look a part up in the facts, and return null when the
manifest doesn't have it, such as a `RouterRef` to a router on a remote chip. In the JSON a reference is written as a
path, such as `M0/C7/E0` ([FORMAT.md](FORMAT.md)); `fabric_manifest_paths.hpp` writes and parses each kind. It also
writes the paths of a router's regions, and reads back the channel, edge and ERISC each names ([TYPE_REGISTRY.md](TYPE_REGISTRY.md),
"How decode uses it").

## Tables in the model

A few facts the writer, reader and validators all need are tables in the model header, so they're stated once:

| Table | Says |
| --- | --- |
| `credit_counter_indexed_by` | Whether each credit counter array's elements are indexed by this router's sender channels or the peer's. `L1CreditCounters` is a `ByEnum` of regions over `CreditCounterArray` |
| `k_vocabulary_lists` | Every label key's list of names, such as `channel_status`. The writer writes the `vocabulary` block from it |
| `get_stream_register_read_mask`, `get_scratch_stream_id` | The bits a stream register's role reads, and the stream a scratch role is pinned to |

## Rules the model keeps

`validate_manifest` (`fabric_manifest_validate.hpp`) checks the rules a manifest sets for itself, the ones a reader of
the facts relies on, and returns every one the facts break, each at the JSON pointer of the part that breaks it. The
reader runs it on what it reads, and every device fixture runs it on what it wrote.

- **References resolve.** A peer on a chip the manifest has ids for is one of that chip's routers. A router producer
and a downstream edge's landing router are siblings: other routers on the same chip and routing plane, which the chip
has. An edge lands on a sender channel the sibling has, on the edge's VC. A local chip's `local_sync` master is one of
its routers.
- **Counts line up.** Every `ByErisc` under a router has one entry per ERISC, and every `ByVc` one per VC, as many as
`channels.senders` has. A generic walk over the router checks every such list, wherever it sits. Each `to_sender`
credit counter array has an element for every sender channel, and every ERISC a channel's `serviced_by_eriscs` names
is one of the router's.
Each ERISC runs on a physical ERISC the soft reset register has a mask for.
- **Derived values follow their definitions.**
  - A type name is one this build registers.
  - A multi-sampled region or register is active.
  - Every VC a router has senders on has a credit transport entry. A mesh's credit transport VCs rise, each below
  `MAX_NUM_VCS`.
  - A 2D router's `live_downstreams` are real directions in enum order, each once.
  - A local chip has a `local_sync` exactly when it has routers.
  - Every ERISC that runs a receiver channel is fed the same `forwards_on_vc` and `intermesh_ingress`, so a reader
  takes the channel's values from any of them.
  - No two routers of a chip on one routing plane face the same way (their first ERISC's `my_direction`), so a reader
  finds the router that receives from a side by the side.
  - Every range fabric init clears starts a region every router describes.

Whether a region or register is `active` is `describe_router`'s and `describe_arch`'s to decide, from the inputs only
they see; `validate_manifest` doesn't work it out again from other facts.

A rule about how fabric behaves, such as two routers on a link naming each other, isn't the model's. It's fabric's to
test. The JSON's structure is the reader's to check ([SERDE.md](SERDE.md)).

## Changing the model

1. Add the member where it sits, with a comment saying what it holds and when it's null.
2. Fill it in the stage that fills its block (the table above), from the object that already knows it.
3. Write and read it ([SERDE.md](SERDE.md)), and add its key to [FORMAT.md](FORMAT.md).
4. Add a label key's list to `k_vocabulary_lists`, and a rule a reader relies on to `validate_manifest`.
