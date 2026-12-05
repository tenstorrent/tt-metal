# Manifest format

This is the reference for the manifest's JSON: every block and key, the shapes that repeat throughout, and the terms
the rest of the docs use. Readers depend on it and on `manifest_version`. The other docs say how each value is worked
out.

## Glossary

| Term | Meaning |
| --- | --- |
| Mesh | A logical grid of chips, defined by the mesh graph descriptor. A fabric can have several, joined by inter-mesh links |
| Chip | One device in a mesh, named by its mesh and its chip id in that mesh. Keyed `C<chip id>` |
| Host rank | Which part of a mesh a host owns. A mesh can be split across hosts, each owning a block of it |
| MPI rank | The process. There's normally one per host rank, and each writes its own manifest |
| Local chip | A chip this process opened. Only local chips list their routers. Every other chip is remote |
| Router | The fabric kernel on one Ethernet core of a chip, moving packets over that core's link |
| Direction | Which way a router's link faces: `E`, `W`, `N`, `S`, or `Z` (out of the mesh's plane) |
| Routing plane | One of the parallel sets of routers a chip has per direction. A link's routers are on the same plane |
| Key | A router's name in its chip: its direction and routing plane, such as `E0` |
| Path | A router's name in the fabric: `M<mesh>/C<chip>/<key>`, such as `M0/C7/E0` |
| Peer | The router on the other end of a router's Ethernet link, usually on another chip |
| Sibling | Another router on the same chip and routing plane, facing a different direction |
| ERISC | One of the Ethernet core's RISC processors. A router's kernel runs on one or two of them |
| Physical ERISC | Which ERISC on the core a processor actually runs on, which can differ from the processor's index |
| VC | Virtual channel: an independent class of traffic through a router, each with its own channels |
| Sender channel | Where a producer (a worker, the tensix mux, or a sibling router) hands the router packets to send over the link |
| Receiver channel | Where packets arriving over the link land, before the router forwards them to a sibling or delivers them |
| Worker channel | The sender channel of a VC that a local worker or the tensix mux feeds, rather than a sibling |
| Downstream edge | A router's persistent connection to one of its siblings' sender channels, which its receiver forwards packets on |
| Live direction | A direction a 2D router forwards packets to on a VC. It ignores a packet's request for any other |
| Ring buffer | A channel's packet slots in L1, each one channel buffer in size |
| Credits | How a sender channel learns its packets were received (`acked`) or done with (`completed`) |
| Credit counter | An L1 word counting one sender channel's credits, when credits travel in L1 rather than stream registers |
| Stream register | One of the Ethernet core's hardware stream registers, which fabric uses as counters and scratch |
| Region | Router state the manifest describes: an L1 region, or a stream register. It says where the bytes are and the type they hold |
| Multi-sampled | A region capture reads in each of its rounds, as well as once in its full read. Its role says what its change across the rounds means |
| Active | Whether anything writes an L1 region on this run. An inactive region is allocated, but its bytes are whatever the L1 held |
| Type name | A registered C++ type's name, such as `EDMStatus`, which decode maps back to the type ([TYPE_REGISTRY.md](TYPE_REGISTRY.md)) |
| Field | One value a router's kernel was fed, keyed by name ([FIELD_TABLES.md](FIELD_TABLES.md)) |
| Envelope | The keys before the facts, `manifest_version`, `file_kind`, `vocabulary`, `field_categories` and `field_sets`, which say how to read the facts that follow (Overview) |
| Field set | One distinct fields block, which every router, channel or edge with those same fields names by its id, such as `F0` |
| Tensix mux | A tensix core that carries VC0 traffic for a router's non-worker sender channels, in mux mode |
| Channel trimming | A profile that turns off channels a workload doesn't use |
| Bubble flow control | Deadlock avoidance on VC0, which adds first-level acks |
| Express routing | Extra links between non-adjacent chips of a mesh |
| Wrap link | A link that closes a torus axis, joining the chips at its two ends |

## Overview

```
{
  "manifest_version": 1,
  "file_kind": "fabric_manifest",
  "vocabulary": { <list name>: [ <name>, ... ] },
  "field_categories": { router | sender_channel | receiver_channel | downstream_edge: { <member>: <category> } },
  "field_sets": { "F<n>": { erisc<r>: { ... } } },
  "run":        { run_id, mpi_rank, world_size, subcontext: { id, rank, size } | null, host_name, written_at,
                  build: { git_sha, git_sha_short, version, build_type, git_dirty } },
  "fabric":     { config: { ... }, topology, is_2d_routing, packet_header, ... },
  "arch":       { name, l1: { address, size_bytes }, l1_areas: { ... }, heartbeat_protocol: { ... }, core_registers: { ... }, fabric_telemetry_version, noc_address: { local_bits, node_id_bits } },
  "meshes": {
    "M<mesh>": {
      shape, torus, express_routing, express_axis, credit_transport,
      "chips": {
        "C<chip>": {
          mesh_coord, host_rank,
          "local": {
            physical_chip_id, asic_id, z_port_role, local_sync,
            "routers": {
              "<key>": {
                placement, link, shape, credit_counters,
                channels: { senders: { vc<v>: { ch<c>: { ..., fields: "F<n>" } } }, receivers: { ... } },
                intra_chip_downstream_edges: { vc<v>: { edge<n>: { ..., fields: "F<n>" } } },
                live_downstreams: { vc0: [ <direction>, ... ], vc1: [ ... ] } | null,
                fields: "F<n>", eriscs: { erisc<r>: { ... } }, leftover_l1
              }
            }
          } | null
        }
      }
    }
  }
}
```

The file has two parts: the envelope, then the facts.

The **envelope** is the keys before the facts. They say how to read the file, not what the run was:

- `manifest_version` is `1`, and changes when readers can't take the shape as it is.
- `file_kind` is always `"fabric_manifest"`, naming which of the visualizer's files this is.
- `vocabulary` lists every name each label key can hold, so a reader knows them without a copy of the C++ enums.
- `field_categories` gives each field's category, by the fields it's in (`router`, `sender_channel`,
  `receiver_channel`, `downstream_edge`) and then by its name. A field's category is the same wherever it's written,
  so it's written once here rather than in every fields block.
- `field_sets` holds each distinct fields block once, which the facts name by id. It's a way of writing the facts more
  compactly, not more facts: a file without it, with every block written in full (the per-router layout), says the
  same thing.

The build fixes the first four; `field_sets` follows the fields the facts hold. A reader checks `file_kind` and
`manifest_version` before anything else, and swaps each `field_sets` id back for its block before reading the facts.

The **facts** are the rest, `run`, `fabric`, `arch` and `meshes`: what this run was and the fabric it built. They're
the manifest model's `ManifestFacts`, one key per member in its order ([MODEL.md](MODEL.md)).

The file is written compactly, on one line.

## Shapes that repeat

**L1 region**: `{ address, num_elements, element_size, type, multi_sampled, active }`. `num_elements` elements of
`type`, `element_size` bytes apart from `address`. Element `i` holds a `type` in its first `sizeof(type)` bytes, at
`address + i * element_size`; the rest of the element, if `element_size` is larger, isn't typed. Whether fabric init
zeroes part of a region before launch is `fabric.host_clears`.

```json
{ "address": 88960, "num_elements": 12, "element_size": 4, "type": "unsigned int", "multi_sampled": null,
  "active": true }
```

**Stream register**: `{ stream_id, address, role, read_mask, type, multi_sampled, active }`. One word at `address`,
in stream `stream_id`'s registers.

- `role` is what the register is to the router: a `stream_role` name for an increment-on-write count the builder's
  stream assignment placed (`sender_free_slots`, `receiver_pkts_sent`, `downstream_free_slots`, ...), or a
  `scratch_role` name for a scratch register it pins (`multi_risc_teardown_sync`, `eth_retrain_link_sync`). Both lists
  are in `vocabulary`. A count is the stream's space-available register; a scratch register is its remote-source
  register.
- `read_mask` is the bits of the word the router reads. The value is the word under the mask, read as `type`; bits
  outside it can hold other state the router doesn't read. A count's mask is `stream_count_mask` (2047), the ERISC
  sync's `k_erisc_sync_mask` (8191), and the context switch's the whole word (`fabric_common.h`).
- `active` is false when nothing writes the register in this run: the ERISC sync on a router with one ERISC, and the
  context switch on a router where no ERISC context switches. Its word is then whatever the register held. A
  multi-sampled register is always active.

```json
{ "stream_id": 7, "address": 4290016420, "role": "sender_free_slots", "read_mask": 2047, "type": "unsigned int",
  "multi_sampled": null, "active": true }
```

**Multi-sampled**: a region's or stream register's `multi_sampled`. Capture reads every region once, in its full read.
`null` means that's all; otherwise capture also reads the region in each of its rounds, before the full read, and the
value is the region's role (`multi_sample_role`), which says what its change across the rounds means:

| Role | The region | What its change says |
| --- | --- | --- |
| `loop_heartbeat` | Written every pass of the router's loop, stuck or not | Moving: the loop runs. Stopped: it doesn't |
| `fabric_telemetry` | The fabric telemetry area: each ERISC's TX and RX heartbeats and router state, and the bandwidth counts | A heartbeat moves while its side makes progress or has nothing to do, and stops when it's stuck. Which an ERISC writes is its `telemetry_enabled` and `telemetry_stats_mask` fields |

A multi-sampled region is always active.

How many rounds capture reads, and how far apart, is capture's choice, not the manifest's. Only the arch areas
`heartbeat` and `fabric_telemetry` are multi-sampled now; stream registers carry the key so one can be marked with no
change to the format.

**Active**: an L1 region's `active`. A region can go unwritten on a run in three ways, each said where the writer's
configuration lives:

| Case | Example | What the manifest says |
| --- | --- | --- |
| Not allocated | Code profiling results with profiling off (address 0) | The field is `null` |
| Allocated, never written | Blackhole's perf telemetry buffer with bandwidth telemetry off; leftover L1 | `"active": false` |
| Written, some members skipped | The telemetry area, where each ERISC writes only the statistics its telemetry options name | Nothing: the router's fields say what's written, and decode reads them |

An inactive region's bytes are still captured, so something writing it unexpectedly still shows. An arch area is always
active (`arch`, below). A stream register has no `active`.

**Type name**: the `type` of a region or stream register, or `fabric.packet_header`. It's a registered C++ type's name
without its namespaces, as the build that wrote the manifest spells it: `EDMStatus`, `HybridMeshPacketHeaderT<36>`,
`unsigned int` for `uint32_t`, `byte` for `std::byte`. Decode, built from the same commit, maps the name back to the
type and reads the bytes into it. The manifest doesn't describe a type's members ([TYPE_REGISTRY.md](TYPE_REGISTRY.md)).

**Fields**: a fields block is keyed by ERISC (`erisc<r>`), and each ERISC's entry holds that ERISC's fields, as the
builder gave its compile-time arguments. ERISCs can differ, and nothing in the manifest checks that they agree. Most
routers, channels and edges have the same fields as many others, so each distinct block is written once, in
`field_sets`, and a router's, channel's or edge's `fields` is the id of its block there.

**Field**: one member of an ERISC's fields, keyed by its name. Each ERISC's entry has every member of its source table
([FIELD_TABLES.md](FIELD_TABLES.md)), in table order, each holding its value directly: an L1 region's keys, a stream
register's keys, a number, a boolean, or an enumerator's name in lower case. A field is `null` when the builder didn't
allocate what it describes (it fed the kernel address 0, or the unused stream id), or doesn't feed it in this
configuration, such as a 2D-only field on 1D. [FIELDS.md](FIELDS.md) lists every field.

**Paths.** Wherever the manifest refers to a router, or to something in one, it writes a path:

- `link.peer`, `local_sync.master` and a sibling `producer`'s `router` are router paths, such as `M0/C1/W1`.
- A downstream edge's `downstream_channel` is a channel's path, such as `M0/C0/S1/channels/senders/vc0/ch1`.

## vocabulary

Every name each label can hold, so a reader knows all of a label's values without the C++ enums. Each list is named for
what the label is:

| List | Holds the names of |
| --- | --- |
| `arch` | `arch.name` |
| `fabric_config`, `reliability_mode`, `tensix_config`, `udm_mode`, `fabric_manager_mode` | `fabric.config`'s settings |
| `fabric_topology` | `fabric.topology` |
| `credit_backing` | A mesh's `credit_transport` |
| `z_port_role` | A chip's `z_port_role` |
| `edge_capability` | A link's `edge_capability` |
| `field_category` | A category in `field_categories` |
| `channel_status` | A channel's `status` |
| `erisc_processor` | An ERISC's `processor` |
| `kernel_opt_level` | An ERISC's `opt_level` |
| `intermesh_vc_mode` | `fabric.intermesh_vc.mode` |
| `multi_sample_role` | A region's or stream register's `multi_sampled` |
| `eth_chan_direction` | A router's `my_direction` field |
| `noc_cmd_buf` | A channel's NoC command buffer fields, such as `forward_data_cmd_buf` |

## field_categories

Each field's category, the group it belongs to: what it's for, so a reader can group a router's fields. Keyed by the
fields it's in, then by the field's name, with every field of each:

```json
"field_categories": {
  "router": { "edm_status": "lifecycle", "termination_signal": "lifecycle", ..., "my_direction": "kernel_params" },
  "sender_channel": { "is_injection_channel": "flow_control", "free_slots": "flow_control", ... },
  "receiver_channel": { ... },
  "downstream_edge": { "free_slots": "flow_control", "teardown_sem": "control_info",
                       "landing_ring_buffer_base": "control_info", ... }
}
```

The categories are the `field_category` list in `vocabulary`; [FIELD_TABLES.md](FIELD_TABLES.md) says what each is for.

## field_sets

Each distinct fields block, keyed `F<n>` in the order the writer first wrote it. Every `fields` in `meshes` is one of
these ids, and every block here is named by at least one. To read a router's, channel's or edge's fields, look its
`fields` id up here.

```json
"field_sets": {
  "F0": { "erisc0": { "is_injection_channel": false, "free_slots": { "stream_id": 22, ... },
                      "producer_credit_return_cmd_buf": "wr_reg_cmd_buf",
                      "conn_info": { "address": 98528, "num_elements": 1, "element_size": 64, ... }, ... },
          "erisc1": { ... } },
  "F1": { "erisc0": { "free_slots": { "stream_id": 7, "address": 4290016420, "role": "downstream_free_slots", ... },
                      "teardown_sem": { "address": 99680, "num_elements": 1, "element_size": 4, ... },
                      "landing_ring_buffer_base": 167936, "landing_noc_x": 25, "landing_noc_y": 16,
                      "landing_connection": 98304, "landing_conn_info": 98368 } },
  ...
}
```

## run

| Key | Value |
| --- | --- |
| `run_id` | The fabric run: the UTC time and 8 hex digits, such as `20261105T221500Z-1a2b3c4d`. Every rank of the fabric has the same one, and it names the folder the manifest is in |
| `mpi_rank`, `world_size` | This process's MPI rank in the whole job, and the job's number of processes |
| `subcontext` | Null unless tt-run splits the job into sub-contexts (`-M`, or a rank bindings mapping), each its own fabric: `id`, and this process's `rank` within the sub-context and its `size`. Mesh and chip names are per sub-context, so files are joined within one sub-context |
| `host_name` | The host this process runs on: the cluster id UMD stamps on the cluster descriptor, which is `TT_METAL_CLUSTER_ID` when set and otherwise the OS hostname |
| `written_at` | When the manifest was written, in UTC, as ISO 8601 |
| `build.git_sha` | The commit tt-metal was built from. Empty outside a git checkout or `git archive` export |
| `build.git_sha_short` | The short form of `git_sha` |
| `build.version`, `build.build_type` | The tt-metal version string, and the CMake build type, such as `Release` |
| `build.git_dirty` | Whether tracked files had uncommitted changes, in which case the SHA doesn't say exactly what ran |

## fabric

| Key | Value |
| --- | --- |
| `config.fabric_config`, `config.reliability_mode`, `config.tensix_config`, `config.udm_mode`, `config.fabric_manager` | The settings fabric was configured with |
| `config.num_routing_planes` | The most routing planes fabric opens per link, or null for every available one |
| `config.router_config.max_packet_payload_size_bytes` | The payload size override, or null for the default |
| `topology` | The fabric topology, such as `mesh` |
| `is_2d_routing` | Whether 2D routing is on |
| `packet_header` | The type name of the packet header the run's routers use, such as `HybridMeshPacketHeaderT<36>`. Each ring buffer slot starts with one |
| `packet_header_size_bytes` | The bytes the header takes in a slot: the type's size, plus `UDMControlFields` in UDM mode, so the payload starts this far into the slot |
| `max_payload_size_bytes`, `channel_buffer_size_bytes` | Payload and channel buffer sizes |
| `routing_2d_route_buffer_size` | 2D routing: the packet header's route buffer size. Null in 1D |
| `routing_1d_extension_words` | 1D routing: the packet header's extension words. Null in 2D |
| `multi_txq` | Whether senders and receivers transmit on separate Ethernet TX queues |
| `host_clears` | What fabric init zeroes in every router's L1 before launch: `[{ address, size_bytes }]`, each the bytes it writes at that address |
| `intermesh_vc` | `{ mode, requires_vc1, requires_vc2, intermesh_vc_disabled }`: the inter-mesh VC mode (`intermesh_vc_mode`), which decides whether routers have VC1 and VC2 senders |

[DESCRIBE.md](DESCRIBE.md) says where each comes from.

## arch

| Key | Value |
| --- | --- |
| `name` | The architecture, such as `wormhole_b0` |
| `l1` | The whole L1 of the Ethernet core a router runs on: `size_bytes` bytes from `address`. Every L1 region the manifest names lies inside it |
| `l1_areas` | L1 regions the architecture fixes on every router core, keyed by their member names in `ArchAreas`, in its order: `heartbeat` (multi-sampled as `loop_heartbeat`), `fabric_telemetry` (multi-sampled as `fabric_telemetry`), `routing_table`, `eth_fw_mailbox`, and base firmware's link status words `base_fw_port_status`, `base_fw_train_status`, `base_fw_retrain_count`, `base_fw_rx_link_up` and `base_fw_postcode`. `heartbeat`, `fabric_telemetry` and `routing_table` are on every architecture; any other area the architecture doesn't have is null. Every router core writes each area, so each is `active` |
| `heartbeat_protocol` | How the router kernel writes its heartbeat word (`l1_areas.heartbeat`): `{ magic, magic_mask, period_iters }`, the word being `magic \| iteration count`, written every `period_iters` main-loop iterations |
| `core_registers` | Each register keyed by its name, in read order: `soft_reset: { address, reset_masks }`, `reset_masks` holding each physical ERISC's reset bit, then `wall_clock_low: { address }` and `wall_clock_high: { address }`. Every core register is a 32-bit word. Reading the low wall clock word latches the high word |
| `fabric_telemetry_version` | `FABRIC_TELEMETRY_VERSION`: which layout of `FabricTelemetry` the `fabric_telemetry` area holds |
| `noc_address` | How a NOC address splits into a core's NOC coordinates and an address on it, the inverse of `NOC_XY_ADDR`: `{ local_bits, node_id_bits }`. `y` is at bit `local_bits + node_id_bits`, `x` at bit `local_bits`, and the address on the core takes the low `local_bits`. Wormhole and Blackhole both have `{ 36, 6 }` |

## meshes

### Mesh

`meshes.M<mesh>`, by mesh id.

| Key | Value |
| --- | --- |
| `shape` | The mesh's extent in each dimension |
| `torus` | `{ y, x }`, whether each axis wraps, as the mesh graph connects the mesh. |
| `express_routing` | Whether the mesh has express routing |
| `express_axis` | The axis the express links run along, `"y"` or `"x"`: the router's `FABRIC_EXPRESS_AXIS`. `null` when `express_routing` is false |
| `credit_transport` | For each VC some router has senders on, in VC order, `vc<v>: { backing }`. `backing` is `stream_register` or `l1_counter`. Null on a mesh on another host |
| `chips` | Every chip in the mesh, by chip id |

### Chip

`chips.C<chip>`. Every chip in the mesh graph is listed, local or not.

| Key | Value |
| --- | --- |
| `mesh_coord` | The chip's coordinates in its mesh |
| `host_rank` | Which host rank of its mesh owns the chip, local or remote. A mesh can be split across hosts (its `host_topology`), each host rank owning part of its chips. Null when the mesh graph doesn't say |
| `local` | What only the rank that drives the chip knows, below. Null for a remote chip, which its own rank's manifest describes |

`chips.C<chip>.local`. A local chip that built no routers has one too, with no routers.

| Key | Value |
| --- | --- |
| `physical_chip_id` | This process's id for the chip |
| `asic_id` | The chip's hardware id, as `0x` and 16 hex digits, since it exceeds what JSON numbers represent exactly |
| `z_port_role` | The chip's role on the Z axis, or `none` |
| `local_sync` | `master` (the router that leads the chip's startup sync), `num_routers`, and `router_channels_mask` (bit N set for the router on Ethernet channel N). Null when the chip has no routers |
| `routers` | The chip's routers, by key |

[DESCRIBE.md](DESCRIBE.md) covers how each chip is placed, and [LOCAL_CHIP.md](LOCAL_CHIP.md) how a local chip's
routers are described.

### Router

`local.routers.<key>`.

| Key | Value |
| --- | --- |
| `placement` | Where the router runs: `eth_chan`, and that channel's `logical_core` and `virtual_core`, each `{"x": x, "y": y}`. The router's mesh and chip are in its path, and its direction and routing plane in its key |
| `link` | `edge_capability`, `peer` (a router path, or null when the link reaches no active router), `cross_host` (true when the peer chip belongs to another MPI rank, which may run on the same host), `wrap` and `dispatch_link` |
| `shape` | `num_active_eriscs`, `channel_trimming_overrides_applied` and `has_tensix_extension` (the router's tensix mux carries its VC0 senders other than the worker channel) |
| `credit_counters` | The four L1 credit counter arrays, `to_sender_ack`, `to_sender_completion`, `receiver_ack` and `receiver_completion`, each an L1 region. Each element is one sender channel's, by its compact index: this router's for the `to_sender` arrays, the peer's for the `receiver` arrays |
| `channels` | `senders` and `receivers`, each keyed `vc<v>` then `ch<c>`. Every VC the router has is there, `{}` for one with no channels of that kind |
| `intra_chip_downstream_edges` | Keyed `vc<v>` then `edge<n>`. Every VC the router has is there, `{}` for one with no edges |
| `live_downstreams` | Null in 1D. In 2D, `vc0` and `vc1`: the router's live directions on each, such as `["west"]`, in enum order (`east`, `west`, `north`, `south`, `z`). A VC whose downstream array is empty (its `vc<v>_downstream_edm_size` field is 0) has `[]`. "Live downstreams" below says how they relate to the edges |
| `fields` | The id of the router's fields in `field_sets` |
| `eriscs` | Keyed `erisc<r>`, in ERISC id order: each with its `processor`, `physical_erisc` and `opt_level` (the level its kernel was compiled at, `o3` or `os`) |
| `leftover_l1` | The L1 from the end of what the router places to the end of the L1 the router may load into, as `byte`, or null when there is none |

### Channels

Both kinds of channel have:

| Key | Value |
| --- | --- |
| `status` | `active`, or why no ERISC runs it: `vc_not_serviced`, `mux` or `trimmed` |
| `serviced_by_eriscs` | The ids of the ERISCs that run it, such as `[0, 1]` |
| `ring_buffer` | Its packet slots, one element per slot (`element_size` is the slot size), typed as the run's packet header: each slot starts with one, and the payload after it is untyped. Null when it has none |
| `fields` | The id of its fields in `field_sets` |

A sender channel also has:

| Key | Value |
| --- | --- |
| `producer` | What feeds it: `"worker"`, `"tensix_mux"`, `{"kind": "sibling_router", "router": <router path>}`, or null |

A receiver channel also has:

| Key | Value |
| --- | --- |
| `forwards_on_vc` | Keyed `erisc<r>`: the VC whose downstream edges that ERISC gives the step, as its number, or null when that ERISC doesn't run the step or forwards to no sibling |
| `peer_receiver_slots` | Keyed `erisc<r>`: `{ base_address, num_slots }`, the slots of the link peer's receiver channel at the same index, as that ERISC is told them. Numbers, not a region: the slots are in the peer's L1 |

[DESCRIBE_ROUTER.md](DESCRIBE_ROUTER.md) covers how each is worked out.

### Downstream edges

| Key | Value |
| --- | --- |
| `downstream_channel` | The path of the sibling's sender channel the edge lands on |
| `through_tensix_mux` | Whether the edge lands at the sibling's tensix mux rather than the sibling itself |
| `fields` | The id of the edge's fields in `field_sets`: its free-slots stream (`free_slots`), its teardown semaphore (`teardown_sem`), and where the router is told the landing channel is (`landing_ring_buffer_base`, `landing_noc_x`, `landing_noc_y`, `landing_connection`, `landing_conn_info`: plain numbers, since the addresses are in the landing router's L1) |

`edge<n>` is the kernel's `EDGE_<n>`.

### Live downstreams

A 2D router forwards a packet only to the directions that both the packet's action and the router's
`live_downstreams` name, and ignores the action's other bits. The router computes its live directions at compile time
from its fields, and the manifest records what the same function (`Routing2DCodec::live_downstreams`) gives for them:

- Every entry of the VC's downstream array is live: entry `n - 1` is the direction `edge<n>` names. The array has
  `vc<v>_downstream_edm_size` entries, which the builder sets to one past the highest entry it connected, and at
  least 1.
- Except that an E/W-facing router never forwards onto N/S unless it can turn: its `intermesh_router` field is set (a
  landing decodes Y first) or its `intramesh_edge` field is (an exit may leave in any direction). `live_downstreams` takes
  both fields and decides this itself. Inside a mesh a
  packet travels Y first, so it never turns from X onto Y.

So the live directions and the edges differ both ways. On the 2D T3K mock, `M0/C1/E0` has edges to W and S, and only
`west` is live: the S edge is never used. `M0/C0/E0`, on a corner chip, has an edge to S only, so its VC0 array has
three entries (W, N, S); N and S are trimmed, and `west` is live with no edge behind it. A correct route never asks
for it.

## Excerpt

One router from a Blackhole 2D mock manifest, trimmed and indented:

```json
"E1": {
  "placement": { "eth_chan": 5, "logical_core": { "x": 0, "y": 5 }, "virtual_core": { "x": 25, "y": 25 } },
  "link": { "edge_capability": "intramesh_cardinal", "peer": "M0/C1/W1", "cross_host": false, "wrap": false,
            "dispatch_link": false },
  "shape": { "num_active_eriscs": 2, "channel_trimming_overrides_applied": false, "has_tensix_extension": false },
  "credit_counters": {
    "to_sender_ack": { "address": 88960, "num_elements": 12, "element_size": 4, "type": "unsigned int", ... },
    ...
  },
  "channels": {
    "senders": { "vc0": { "ch0": {
      "status": "active", "serviced_by_eriscs": [0], "producer": "worker",
      "ring_buffer": { "address": 90912, "num_elements": 17, "element_size": 4448, "type": "HybridMeshPacketHeaderT<36>" },
      "fields": "F0"
    }, ... } },
    "receivers": { "vc0": { "ch0": {
      "status": "active", "serviced_by_eriscs": [1], "forwards_on_vc": { "erisc0": null, "erisc1": 0 }, ...
    } } }
  },
  "intra_chip_downstream_edges": { "vc0": { "edge3": {
    "downstream_channel": "M0/C0/S1/channels/senders/vc0/ch1", "through_tensix_mux": false, "fields": "F2"
  }, ... } },
  "live_downstreams": { "vc0": ["west"], "vc1": [] },
  "fields": "F3",
  "eriscs": { "erisc0": { "processor": "riscv_0", "physical_erisc": 0, "opt_level": "o3" },
              "erisc1": { "processor": "riscv_1", "physical_erisc": 1, "opt_level": "o3" } },
  "leftover_l1": { "address": 451200, "num_elements": 4064, "element_size": 1, "type": "byte" },
  ...
}
```

And two of the blocks it names, from the same manifest's `field_sets`:

```json
"F2": {
  "erisc0": { "free_slots": { "stream_id": 7, "address": 4290016420, "role": "sender_free_slots", "read_mask": 2047,
                              "type": "unsigned int", "multi_sampled": null, "active": true }, ... },
  "erisc1": { ... }
},
"F3": {
  "erisc0": { "local_handshake_master": false, "vc0_bubble_flow_control": false, ... },
  "erisc1": { ... }
}
```
