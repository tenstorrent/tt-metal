# Describe

Describe fills the manifest at write time, when `write_fabric_manifest` runs after the routers are launched
([BUILDER_HOOKS.md](BUILDER_HOOKS.md)). By then the builders are gone, but each local chip's routers were described whole at build time and kept in `PublishedChips`
([LOCAL_CHIP.md](LOCAL_CHIP.md)). What's left needs every chip or the whole run. `describe_manifest`
(`fabric_manifest_describe.hpp`) returns the whole `ManifestFacts` from these functions, each returning its block whole:

```
describe_manifest(FabricManifestContext, run_id) -> ManifestFacts      fabric_manifest_describe.cpp
├── describe_run
├── describe_fabric
├── describe_arch
└── describe_meshes                                                     fabric_manifest_describe_topology.cpp
    └── describe_mesh -> Mesh
        ├── describe_mesh_torus, describe_express_axis
        ├── describe_credit_transport
        └── describe_chip -> Chip
```

| Function | Fills | Reads |
| --- | --- | --- |
| `describe_run` | `run` | The run id, the MPI context, the physical system descriptor, the clock, the build's version header |
| `describe_fabric` | `fabric` | ControlPlane, `FabricContext`, `FabricBuilderContext`, the Metal environment |
| `describe_arch` | `arch` | The HAL (including its NOC address layout), UMD, and fabric's heartbeat constants |
| `describe_meshes`, `describe_mesh` | `meshes`, each `Mesh` | The mesh graph, ControlPlane, the builder context's credit transport plan |
| `describe_chip` | Each `Chip` | ControlPlane for its place and ids; `PublishedChips` for a local chip's local part |

Each takes `FabricManifestContext` (ControlPlane, the cluster, `FabricContext` and `FabricBuilderContext`), the same
context the build-time steps take, and reads each fact from the object that already knows it, through that object's
own accessor. It works out nothing fabric has already decided, so it can't drift from what fabric did.

## Writing a manifest

`write_fabric_manifest` (`fabric_manifest.hpp`) is what fabric init calls. It:

1. **Agrees on the run id.** Rank 0 makes it, the UTC time and 8 random hex digits, and broadcasts it over the
current world, which is this fabric's ranks (a job tt-run splits into sub-contexts has a fabric, and so a run, per
sub-context). Every rank of the fabric must call `write_fabric_manifest`.
2. **Names the file** by this rank's place in the whole job, in the run's folder:
`<logs_dir>/generated/fabric_debug/runs/<run_id>/fabric_manifest_rank_<rank + 1>_of_<world_size>.json` (the path
helpers are in `common/fabric_visualizer_files.hpp`).
3. **Describes the facts.** `get_fabric_manifest_context` gets the context, and fails unless fabric's routers have been
built. `describe_manifest` describes `ManifestFacts` from it and the run id.
4. **Makes the JSON** with `make_manifest_json` ([SERDE.md](SERDE.md)).
5. **Writes the file** compactly, under a temporary name, `<path>.tmp.<pid>`, then renames it into place, so a reader
never sees a partial file. On a failure it removes the temporary file.

Any failure is rethrown as `Failed to write fabric manifest <path> (unset TT_METAL_FABRIC_GENERATE_MANIFEST to skip)`,
followed by the message starting with `Fabric manifest:` that says what went wrong.

## Run

`run` describes this process and the build it runs:

| Key | From |
| --- | --- |
| `run_id` | `write_fabric_manifest`: rank 0 makes it and broadcasts it (above) |
| `mpi_rank`, `world_size` | `DistributedContext::get_world_context()`: this process and how many there are in the whole job, not just its sub-context |
| `subcontext` | `get_current_world()` when tt-run split the job (`subcontext_id()` has a value): the sub-context's id, and this process's rank in it and its size |
| `host_name` | `PhysicalSystemDescriptor::my_host_name()`: the name discovery gave this host, the cluster descriptor's cluster id. On a mock cluster without one, it's the mock descriptor's file name |
| `written_at` | The time the manifest was written, in UTC, as ISO 8601 |
| `build.git_sha`, `build.git_sha_short`, `build.git_dirty` | The commit tt-metal was built from, and whether tracked files had uncommitted changes |
| `build.version`, `build.build_type` | The version string and the CMake build type, such as `Release` |

**Build identity.** Every `build` value comes from the version header CMake refreshes on every build
(`cmake/version.cmake`). With uncommitted changes, the SHA doesn't say exactly what code ran. `git_sha` is empty when
the source tree is neither a git checkout nor a `git archive` export. The one file that reads the header,
`common/fabric_visualizer_build_identity.cpp`, is its own library (`fabric_visualizer_build_identity`, which capture
links too), so a new commit recompiles only that file.

## Fabric

`fabric.config` is what the run asked for: the settings fabric was configured with, `SetFabricConfig`'s arguments.

| Key | From |
| --- | --- |
| `fabric_config`, `reliability_mode`, `tensix_config`, `udm_mode`, `fabric_manager` | ControlPlane |
| `router_config.max_packet_payload_size_bytes` | ControlPlane's router config. Null when the run didn't override the default |
| `num_routing_planes` | The Metal environment (below) |

**Routing planes.** `num_routing_planes` is the most routing planes fabric opens per link, or null when it opens every
available one. The environment keeps the largest count any `SetFabricConfig` call asked for, and stores "no limit" as
the `uint8_t` maximum, which the manifest writes as null. It's the limit that was asked for: a link with fewer
Ethernet cores than the limit opens only as many as it has. The routers in `meshes` show what each link got.

The rest of `fabric` is what FabricContext derived from the settings:

| Key | From |
| --- | --- |
| `topology` | The fabric topology |
| `is_2d_routing` | Whether 2D routing is on |
| `packet_header` | The registered name ([TYPE_REGISTRY.md](TYPE_REGISTRY.md)) of the header type `visit_packet_header_type` (`packet_header_types.hpp`) picks for FabricContext's `get_packet_header_config()` (the routing mode and its 1D extension words or 2D route buffer size), such as `HybridMeshPacketHeaderT<36>` |
| `packet_header_size_bytes` | The bytes a packet's header takes (`get_fabric_packet_header_size_bytes()`): the type's size, plus the `UDMControlFields` that follow it in UDM mode |
| `max_payload_size_bytes`, `channel_buffer_size_bytes` | The payload and channel buffer sizes |
| `routing_2d_route_buffer_size` | 2D routing only: the packet header's route buffer size |
| `routing_1d_extension_words` | 1D routing only: the packet header's extension words |
| `multi_txq` | Whether senders and receivers transmit on separate Ethernet TX queues (`FabricEriscDatamoverConfig::multi_txq_enabled`) |
| `host_clears` | What fabric init zeroes in every router's L1 before launch (`configure_fabric_cores`): each address on `get_fabric_router_addresses_to_clear()`, with the bytes of the zero buffer it writes there, `router_buffer_clear_size_words` words |
| `intermesh_vc` | `FabricBuilderContext::get_intermesh_vc_config()`: the inter-mesh VC mode (`disabled`, `edge_only`, `full_mesh` or `full_mesh_with_pass_through`), whether routers need VC1 and VC2, and whether `TT_METAL_FABRIC_DISABLE_INTERMESH_VC` put inter-mesh traffic on VC0 |

## Arch

`arch` describes what the architecture fixes on every router core, stated once since it's the same on all of them.

**L1** (`arch.l1`): the HAL's `BASE` area on an active Ethernet core, its address and size. On Wormhole that stops 32
bytes short of the core's 256 KB, which UMD keeps for its L1 barrier.

**L1 areas** (`arch.l1_areas`). `ArchAreas` holds one typed region per area, an `L1At<T>` with the type the area holds.
The areas every architecture has are plain members; the rest are optional, and null when the architecture doesn't have
them. `describe_arch_areas(hal)` fills every member, and a `static_assert` on the struct's member count fails the build
until a new member is described there. The writer, the reader and `for_each_arch_area` (`fabric_manifest_regions.hpp`)
reflect over the struct, so they need no edit. Each area's location comes from the HAL or fabric (TYPE_REGISTRY.md's
"Where regions are registered"):

| Area | From |
| --- | --- |
| `heartbeat` | The word the router writes its heartbeat to, as a `uint32_t` (`describe_heartbeat_word`). On Blackhole it's base firmware's own heartbeat word, which the router writes over while it runs. The address is picked by arch, copying the kernel's `heartbeat_addr` (`router_common.hpp`), since no input carries it |
| `fabric_telemetry` | The HAL's `FABRIC_TELEMETRY` area, as a `FabricTelemetry`. `arch.fabric_telemetry_version` is `FABRIC_TELEMETRY_VERSION` (`fabric_telemetry_msgs.h`), which layout of the struct it holds |
| `routing_table` | The HAL's `ROUTING_TABLE` area, as a `routing_l1_info_t` |
| `eth_fw_mailbox` | The HAL's `ETH_FW_MAILBOX` area, as `uint32_t`s. Null where the HAL has no Ethernet firmware mailbox |
| `base_fw_port_status`, `base_fw_train_status`, `base_fw_retrain_count`, `base_fw_rx_link_up`, `base_fw_postcode` | The words base firmware keeps about its Ethernet link, each a `uint32_t` at the address the HAL gives among its Ethernet firmware mailbox values. Null where the HAL gives none, as on Wormhole |

A HAL area (`describe_hal_l1_area<T>`) must hold a whole number of its type, and that number is its `num_elements`.

**Heartbeat protocol** (`arch.heartbeat_protocol`): how the router writes its heartbeat word, from `fabric_common.h`'s constants
(`describe_heartbeat_protocol`). The word is `magic | iteration count`, written every `period_iters` main-loop
iterations, and `magic_mask` picks out the magic.

**Multi-sampled areas.** Describe marks two areas for capture to read in each of its rounds as well as in its full read
(`mark_multi_sampled`, in `describe_arch_areas`), each with its role ([FORMAT.md](FORMAT.md), "Shapes that repeat"):

| Area | Role | Why |
| --- | --- | --- |
| `heartbeat` | `loop_heartbeat` | The router writes it every `period_iters` passes of its loop, whether or not its channels move, so it moving says the loop runs |
| `fabric_telemetry` | `fabric_telemetry` | Each ERISC's TX and RX heartbeats (`round_end_impl` in `router_telemetry.hpp`) move while that side makes progress or has nothing to do, and stop when it's stuck, which tells a stuck router from one that's running |

The whole telemetry area is marked, on every router, whatever each ERISC's telemetry options are. It's one small read
a round, and it keeps the manifest from deciding which ERISC writes which heartbeat: an ERISC writes a statistic only
with its `telemetry_enabled` field set and the statistic's bit in its `telemetry_stats_mask`, and which side's
heartbeat it writes depends on the loop it runs. Decode reads those fields to say which heartbeats tick. The rounds
also catch each ERISC's router state and the bandwidth counts as they change.

No region the builder allocates is marked.

**Arch areas are always written.** An arch area is one whose place the architecture fixes *and* that every router core
writes: the heartbeat word (the router kernel, and base firmware on Blackhole), the telemetry area (the router's
prologue, `init_telemetry_block`, zeroes it and writes its static info whatever its telemetry options), the routing
table (the host), and the base firmware words. So an arch area is always `active`. A region only some routers write is described on the router instead, where `active` can say so
([DESCRIBE_ROUTER.md](DESCRIBE_ROUTER.md)).

`arch` doesn't describe stream registers. Each stream register the manifest names carries its own address, from the
HAL, and read mask, from its role ([DESCRIBE_ROUTER.md](DESCRIBE_ROUTER.md)).

**Core registers** (`arch.core_registers`): `soft_reset`, `wall_clock_low` and `wall_clock_high`, each a 32-bit word at
its HAL address. `CoreRegisters` declares them in read order, which the JSON keeps: reading the low word latches the
high word. `soft_reset.reset_masks` is UMD's reset bit for each of the HAL's physical ERISCs on the Ethernet core,
one on Wormhole and two on Blackhole, whether or not the ERISC mode runs a processor on it. A router's ERISCs say which
physical ERISC each runs on ([DESCRIBE_ROUTER.md](DESCRIBE_ROUTER.md)).

## Meshes

`describe_meshes` describes every mesh in the mesh graph, in mesh id order, whether or not this rank has chips in it:

| Member | From |
| --- | --- |
| The meshes | `mesh_graph.get_all_mesh_ids()`, sorted |
| `shape` | `mesh_graph.get_mesh_shape()` |
| `torus` | `describe_mesh_torus`, from `mesh_graph.get_intra_mesh_connectivity()`: the mesh graph connects each mesh from its own fabric type, and gives the corner chip (0, 0) an N edge only when the mesh wraps rows and a W edge only when it wraps columns |
| `express_routing` | `control_plane.express_routing_enabled()` |
| `express_axis` | `control_plane.ring_for_direction(mesh_id, RoutingDirection::Z)->axis_dim`, where 0 is Y and 1 is X, on a mesh with express routing: the same read `FabricContext` makes for `FABRIC_EXPRESS_AXIS` |
| `credit_transport` | Meshes on this host only (`get_local_mesh_id_bindings()`), below; null on another host's |
| `chips` | `mesh_graph.get_chip_ids()`, in order, each described by `describe_chip` |

**Credit transport.** For each VC some router in the fabric has senders on (the builder context's
`get_max_sender_channels_per_vc()`), how the senders' credits travel (`describe_credit_transport`). `backing` is
`l1_counter` when they travel in L1 counters, and `stream_register` otherwise. It's the builder's own decision: the
credit transport plan the builder context made for the mesh (`CreditTransportPlan`), one flag per VC. The router takes
every VC's credits through L1 counters (`router_sender.hpp` `static_assert`s it), so every VC with senders is
`l1_counter`, and a sender channel's credits point into the counter arrays ([DESCRIBE_ROUTER.md](DESCRIBE_ROUTER.md)).

## Chips

Every chip in the mesh graph is described, local or not, so a reader can draw the whole fabric and see where each
host's part ends:

| Member | From |
| --- | --- |
| `chip_id` | Its chip id in the mesh |
| `mesh_coord` | `mesh_graph.chip_to_coordinate()` |
| `host_rank` | `mesh_graph.get_host_rank_for_chip()`: the host rank of its mesh that owns it, for local and remote chips alike |
| `local.physical_chip_id` | `control_plane.try_get_physical_chip_id_from_fabric_node_id()`: a chip this process opened has one, which makes it local |
| `local.asic_id` | `control_plane.get_asic_id_from_fabric_node_id()` |
| `local.z_port_role`, `local.local_sync`, `local.routers` | The chip's published `LocalChip` (`PublishedChips::get`) |

- **A local chip** starts from the `LocalChip` its `FabricBuilder` published, and gets its place and ids. A local chip
that built no routers published nothing, and gets an empty `LocalChip`: no routers, and `local_sync` null.
- **A remote chip** belongs to another process. This rank knows only its place in the mesh and the host rank that owns
it, so its `local` is null. Its own rank's manifest describes it in full. In a mesh split across
hosts, the remote chips are the other host ranks' share.

## Adding a fact

1. Add the member to the model ([MODEL.md](MODEL.md)): `RunInfo`, `FabricInfo`, `FabricSettings` or `Arch` for a fact
stated once, `Mesh` for a mesh fact, `Chip` for a chip's place, `LocalChip` for a local chip's ids.
2. Read it in the block's `describe_*` here, from the object that already knows it. If it's an L1 area, register it
with its type ([TYPE_REGISTRY.md](TYPE_REGISTRY.md)). A fact about what a chip built goes in `describe_local_chip`
instead ([LOCAL_CHIP.md](LOCAL_CHIP.md)), and one about a router in `describe_router`
([DESCRIBE_ROUTER.md](DESCRIBE_ROUTER.md)).
3. Write and read it ([SERDE.md](SERDE.md)), and add its key to [FORMAT.md](FORMAT.md).
4. Describe it here.
