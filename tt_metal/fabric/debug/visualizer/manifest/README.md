# Fabric manifest

## Purpose

When a fabric run hangs or misbehaves, the useful questions are about the routers: which ones exist and how they
connect, what each router kernel was configured with, and what each router is doing right now. Answering them takes
two things: a snapshot of each router's state, and a map that says where that state lives and what it holds. The
fabric manifest is the map.

The fabric build writes the manifest itself, from the same builder objects and compile-time arguments that configured
the routers, so it describes exactly what ran.

## Where it fits

The manifest is the first stage of the fabric visualizer's pipeline. Each later stage reads it:

| Stage      | Runs                            | What it takes from the manifest                                                                                     |
| ---------- | ------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| Manifest   | Once per rank, at fabric init   | Nothing: it writes the manifest from the builders                                                                   |
| Capture    | Once per rank, on the rank's host | Which cores to read (each router's chip and Ethernet channel), the L1 range on each, and the address of every register it reads |
| Decode     | Once per rank, on the run's build | Each L1 region's and stream register's type name, which it maps back to the C++ type, and the facts it reads values against: channels, credits, fields |
| Join       | Once per run                    | Each router's path and its link peer, which may be on another rank's chip                                           |
| Visualizer | Once per run                    | The meshes, chips and routers, and each router's channels, fields and L1 regions                                    |

Capture reads bytes and interprets nothing. Decode turns them into values using the manifest, and runs on the same
build as the run, so a name the manifest writes is a type decode has.

## What it is

One JSON file per MPI rank, written at fabric init. It describes every mesh and chip in the fabric. Chips this rank
opened (its local chips) also list their routers. The top level blocks are described below.

| Block        | What it holds                                                                                                             |
| ------------ | ------------------------------------------------------------------------------------------------------------------------- |
| `vocabulary` | Every value each label can hold, such as every channel status                                                             |
| `field_categories` | Each field's category, such as `lifecycle` or `flow_control`, by the fields it's in and its name                    |
| `field_sets` | Each distinct fields block once. Routers, channels and edges name theirs by id, since most share the same fields          |
| `run`        | This process and build: host name, MPI rank, world size, when the file was written, and the commit                        |
| `fabric`     | The fabric settings the run asked for (`config`), and what fabric derived from them: topology, routing mode, packet header type, packet sizes |
| `arch`       | What the architecture fixes on every router core: its L1 range, L1 areas such as telemetry and the routing table, and core registers |
| `meshes`     | Each mesh's shape, its chips, and each local chip's routers: their links, channels, credits, fields and L1 regions        |

State on a router core is described by where its bytes are and the C++ type they hold, named by the type registry.

An **L1 region** is `num_elements` elements of `type`, `element_size` bytes apart from `address`. Each element holds a
`type` in its first `sizeof(T)`bytes. The rest of the element, if any, isn't typed, and is left as raw bytes. For
example, a sender channel's `conn_info` field is one struct:

```json
"conn_info": {
  "address": 98528,
  "num_elements": 1,
  "element_size": 64,
  "type": "EDMChannelWorkerLocationInfo"
}
```

and its ring buffer is fourteen slots, each starting with the run's packet header:

```json
"ring_buffer": { "address": 100256, "num_elements": 14, "element_size": 4448, "type": "HybridMeshPacketHeaderT<36>" }
```

A **stream register** is a word at `address`, with a `role` saying what it is to the router. Its value is the word
under `read_mask`, the bits the router reads, and holds a `type`:

```json
"free_slots": {
  "stream_id": 15,
  "address": 4290048256,
  "role": "sender_free_slots",
  "read_mask": 2047,
  "type": "unsigned int",
  "multi_sampled": null,
  "active": true
}
```

A type name is the C++ type's name without its namespaces, as the build spells it. The manifest doesn't describe a
type's members: decode gets the type back from its name and reads the bytes into it.

[docs/FORMAT.md](docs/FORMAT.md) describes every block and key, and has a glossary of the terms used here. Readers
depend on its shapes and on `manifest_version`.

## Using it

Set `TT_METAL_FABRIC_GENERATE_MANIFEST=1`. Each MPI rank writes:

`<logs_dir>/generated/fabric_debug/runs/<run_id>/fabric_manifest_rank_<rank + 1>_of_<world_size>.json`

Each fabric init is a run with its own folder. Rank 0 makes the run id, the UTC time and 8 random hex digits such as
`20261105T221500Z-1a2b3c4d`, and broadcasts it to the fabric's other ranks, so a run's manifests share one folder name
on every host. Run ids sort by time, so the newest run is the last folder by name. Old runs' folders stay until the
user removes them.

The rank and size are the whole job's (`MPI_COMM_WORLD`), even when tt-run splits the job into sub-contexts, so every
rank's file has its own name.

`logs_dir` is `TT_METAL_LOGS_PATH`, or the working directory when that isn't set.

- The file is written after the routers are compiled and launched, and before the host waits for router sync, so a
run that hangs during bring-up still leaves a manifest. A file on disk doesn't mean the routers reached sync.
- It's written compactly, on one line, to a temporary name and renamed into place, so a reader never sees a partial
file.
- Mock clusters (`TT_METAL_MOCK_CLUSTER_DESC_PATH`) write manifests without hardware.
- When the manifest code can't describe what fabric built, fabric init fails with `Failed to write fabric manifest ...`
  and a message starting with `Fabric manifest:` that names what to update (see "Changing fabric" below).

## How it's built

Most of what the manifest records exists only while fabric builds: the builder objects are destroyed once each chip's
fabric program compiles. So each local chip is described whole at build time, straight from its live builders, and kept.
At write time, the rest is described from what outlives the build, and the whole manifest is written out:

```
builders ──► describe local chips ──► PublishedChips ──► describe manifest ──► ManifestFacts ──► JSON
              (build time)                                (write time)
```

Each model block is made by one `describe_*` function that returns it whole, and the call tree follows the model. A
function may name any router, but writes only the block it returns.

```
 BUILD TIME   per local chip, after create_kernels, while the builders exist
 ─────────────────────────────────────────────────────────────────────────────
 builder hooks: each router records its KernelInputs; the chip records its router connections

 FabricBuilder::publish_manifest_chip
 └── describe_local_chip -> LocalChip                     fabric_manifest_describe_chip
     ├── describe_router -> Router, per router            fabric_manifest_describe_router
     │     its builder, its kernel inputs (through the source tables), ControlPlane, the cluster
     ├── check_router_keys_unique
     ├── describe_sibling_producers                       what needs all of the chip's routers
     └── describe_local_sync
 ──► PublishedChips: the finished chip, kept in FabricBuilderContext past the build

 WRITE TIME   per rank, write_fabric_manifest, after launch and before router sync
 ─────────────────────────────────────────────────────────────────────────────
 describe_manifest -> ManifestFacts                       fabric_manifest_describe
 ├── describe_run, describe_fabric, describe_arch
 └── describe_meshes -> describe_mesh -> describe_chip    fabric_manifest_describe_topology
       place and ids from ControlPlane; a local chip's local part from PublishedChips
 ──► make_manifest_json -> fabric_manifest_rank_<r>_of_<n>.json   fabric_manifest
```

Every stage fills or reads one model, `ManifestFacts` ([docs/MODEL.md](docs/MODEL.md)). Both times read the same
`FabricManifestContext` beyond the builders: ControlPlane, the cluster, `FabricContext` and `FabricBuilderContext`.

### The files

| File | Holds |
| --- | --- |
| `fabric_manifest_model.hpp` | The model, `ManifestFacts` down to `Field` |
| `fabric_manifest_describe_chip.{hpp,cpp}` | `describe_local_chip`, sibling producers, local sync, `PublishedChips`. Fabric includes it |
| `fabric_manifest_describe_router.{hpp,cpp}` | `describe_router` and its parts, including filling fields from the source tables |
| `fabric_manifest_fields.hpp` | The source tables, and the lists that account for every kernel input |
| `fabric_manifest_kernel_inputs.{hpp,cpp}` | `RouterArgs`: a router's kernel inputs, read by name |
| `fabric_manifest_describe.{hpp,cpp}` | `FabricManifestContext`, `describe_manifest`, `describe_run`, `describe_fabric`, `describe_arch` |
| `fabric_manifest_describe_topology.cpp` | `describe_meshes` down to `describe_chip` |
| `fabric_manifest.{hpp,cpp}` | `write_fabric_manifest`, and the writer and reader: `make_manifest_json`, `parse_manifest_json` |
| `fabric_manifest_serialize.hpp` | The walker that writes and reads most blocks |
| `fabric_manifest_validate.{hpp,cpp}` | `validate_manifest`: the rules the manifest keeps |
| `fabric_manifest_names.hpp`, `fabric_manifest_paths.{hpp,cpp}` | Keys and paths: `M0`, `C7`, `E0`, `M0/C7/E0` |
| `fabric_manifest_type_registry.hpp` | The types the manifest may name, and the name each goes by |
| `fabric_manifest_regions.hpp` | Walks every L1 region and stream register the manifest names, with its JSON path |

### The docs

Read [docs/MODEL.md](docs/MODEL.md) first: every other doc says how part of it is filled, written or named.

| Doc | Covers |
| --- | --- |
| **The model** | |
| [docs/MODEL.md](docs/MODEL.md) | `ManifestFacts`: its tree, which stage fills each block, references, and the rules `validate_manifest` keeps |
| **Build time** | |
| [docs/BUILDER_HOOKS.md](docs/BUILDER_HOOKS.md) | Fabric's side: what fabric records, when each hook runs, the accessors the manifest reads, the footprint |
| [docs/LOCAL_CHIP.md](docs/LOCAL_CHIP.md) | `describe_local_chip`: the chip from its routers, sibling producers, local sync, `PublishedChips` |
| [docs/DESCRIBE_ROUTER.md](docs/DESCRIBE_ROUTER.md) | One router, whole: where each member comes from, and the checks |
| [docs/FIELD_TABLES.md](docs/FIELD_TABLES.md) | How a value the kernel is fed becomes a field, and how every kernel input is accounted for |
| **Write time** | |
| [docs/DESCRIBE.md](docs/DESCRIBE.md) | `write_fabric_manifest` and `describe_manifest`: the run id, the run, fabric, arch, meshes and chips, and the file |
| [docs/SERDE.md](docs/SERDE.md) | The model to JSON and back: the walker, where meaning goes, the hand-written envelope, fields layouts, strict reading |
| **Reference** | |
| [docs/FORMAT.md](docs/FORMAT.md) | Every block and key of the JSON, and a glossary |
| [docs/FIELDS.md](docs/FIELDS.md) | Every field, generated from the source tables |
| [docs/TYPE_REGISTRY.md](docs/TYPE_REGISTRY.md) | Every type the manifest may name, and the name each goes by |

## How it stays correct

The manifest is only useful if it matches what ran. A few checks keep it that way, and each fails loudly rather than
writing a wrong manifest:

- **Every kernel input is accounted for.** Every compile-time argument and define fed to a router kernel is read
by a source table or `describe_router`, or listed as left out with a reason. A new argument fails fabric init until it
is.
- **Every type the manifest names is one decode can read.** Regions and stream registers are made only for registered
types, so naming any other type fails the build. The registry also checks at compile time that every name is
distinct, that each type can be rebuilt from its bytes, that every packet header type fabric can pick is registered,
and that a stream register's type fits in its word, with an enum's every value under its role's read mask.
- **Every stream register is where the stream assignment put it.** `describe_router` checks each stream register field's
stream id against the builder's `StreamAssignment` for the field's role, so a register the kernel reads elsewhere fails
fabric init.
- **A chip publishes every router its builder initialized**, so a manifest never silently misses a router.
- **No two routers on a chip share a key**, so every router has its own path.
- **The manifest keeps its own rules.** `validate_manifest` checks that references resolve, per-ERISC and
per-VC lists line up and derived values follow their definitions, on every fixture's manifest and on every manifest the reader reads.
- **Serde round trips.** Each manifest fixture reads the manifest back and writes it again, in both fields layouts, and
the two must match. The reader is strict, so a key either side has that the other doesn't fails even when its value is
a default.
- **The file is all or nothing.** It's written to a temporary name and renamed into place, and a failure fails fabric
init.

## Changing fabric

A fabric change the manifest doesn't account for fails with a message starting with `Fabric manifest:`, or the build
fails, naming what to update:

| Change | What fails | What to edit |
| --- | --- | --- |
| New compile-time argument or define | `describe_router`: "the router's kernel inputs don't match what the manifest reads", listing "... the manifest doesn't read it" | A member and its source table entry in `fabric_manifest_fields.hpp` or a read in `describe_router`, or an entry with a reason in `k_unrecorded_compile_time_args` or `k_unrecorded_defines` |
| A new per-channel, per-VC or per-edge argument `describe_router` reads itself | The same, for the channels, VCs or edges the router doesn't have | Add it to `k_describe_router_indexed_args` (`fabric_manifest_padding.cpp`) so the padding past the router's own is claimed |
| An argument fed only in some configs | `RouterArgs`: "... reads ..., which the builder feeds only when ... is on" | The entry's `emitted_when` |
| Removed argument | `RouterArgs`: "... reads ..., but ERISC<n> wasn't given it" | Delete its table entry or the read. An unrecorded entry for it is not detected; delete it by hand |
| New runtime argument word | `describe_router`: "the router was given ... runtime arguments on ERISC<n>, ... more than the kernel reads" | Its line in `parse_runtime_args` (`fabric_manifest_runtime_args.cpp`), then a `RuntimeArg` field or an entry in `k_unrecorded_runtime_args` |
| `describe_router` code reads an argument listed as unrecorded | `describe_router`: "... the manifest reads it, so take it off the unrecorded lists" | Take it off `k_unrecorded_compile_time_args` or `k_unrecorded_defines` |
| A new type in L1 or a stream register | The build: "The manifest names only registered types" | Add it to `RegisteredTypes` in `fabric_manifest_type_registry.hpp` |
| A stream register moved to another role's stream, or a new role in a source table | `describe_router`: "field ... is fed stream id ..., but the stream assignment gives its role ... stream id ...", or "no source table describes a ... stream register" | The entry's role in `fabric_manifest_fields.hpp`, or `get_assigned_stream_id` in `describe_router` |
| A new packet header template | The build: "A packet header type fabric can pick isn't in PacketHeaderTypes" | `PacketHeaderTypes` in `fabric_manifest_type_registry.hpp` |
| A registered template whose argument equals its default | The build: "A registered type's name lost a template argument that equals its default" | A `manifest_type_name` specialization next to the existing two |
| Two registered types with one name in different namespaces | The build: "Two registered types have the same name without their namespaces" | A `manifest_type_name` specialization for one of them |
| New label key (a key whose value is one of a fixed set of names) | Nothing | A list in `k_vocabulary_lists` (`fabric_manifest_model.hpp`) |
| New computed fact | Nothing; the build, if no walker rule covers the member's type | The model member, and the `describe_*` that returns its block: `describe_router` for a router, `describe_local_chip` for a chip's local part, `describe_chip`, `describe_mesh` or `describe_manifest`'s others for the rest ([docs/MODEL.md](docs/MODEL.md), "Who fills each block"). The walker writes and reads it. Then [docs/FORMAT.md](docs/FORMAT.md) and that stage's doc |
| A change to the JSON's shape | Nothing; the build, if no walker rule covers a new type | The model's types, or a wrapper type with its `ManifestSerializer` for a new shape ([docs/SERDE.md](docs/SERDE.md), "Where meaning goes"), and [docs/FORMAT.md](docs/FORMAT.md) |
| A source table or unrecorded list change | `ManifestDocs.UpToDate` | Regenerate [docs/FIELDS.md](docs/FIELDS.md) ([docs/FIELD_TABLES.md](docs/FIELD_TABLES.md) says how) |

## Testing

- `tests/scripts/run_fabric_manifest_tests.sh` runs everything that needs no fabric hardware: the device-free unit
tests (`fabric_manifest_unit_tests`), the manifest fixtures on several mock clusters (1D and 2D, Wormhole and Blackhole, one mesh split across two
ranks, torus galaxies, the tensix mux, VC2, channel trimming's capture and profile, and four Blackhole galaxies as
express meshes on four ranks), and the rank check on each run's manifests.
- The tests are laid out under `tests/tt_metal/tt_fabric/fabric_manifest/`: `unit/` holds the device-free tests, built
as `fabric_manifest_unit_tests`; `device/` holds the manifest fixtures, in `fabric_unit_tests`; and `support/` holds
what both use: the hand-built facts, and the device-free checks, which the unit tests run on those facts and every
fixture runs on what it wrote.
- Each manifest fixture runs every check as its own test, named by the check, e.g. `Manifest2DFixture.Checks/RouterLink`.
A new device-free check goes in `device_free_manifest_checks` (`support/manifest_checks.cpp`), and a new live check in
`k_live_checks` (`device/test_manifest_fixtures.cpp`); every fixture then runs it.
- The tests check the manifest, not fabric. A live check compares what the manifest says with its source: ControlPlane,
the HAL, the builder or the run options. A rule the manifest sets for itself, such as a reference resolving, goes in
`validate_manifest` (`fabric_manifest_validate.hpp`), which the `Valid` check runs on every fixture's manifest and
`ManifestValidators.*` runs on the hand-built facts. A rule about how fabric behaves, such as two routers on a link
naming each other, is fabric's to test.
- The manifest fixtures (`Manifest*Fixture`) are named outside hardware CI's fabric filters, so CI runs them only on
mock clusters. On hardware they run by name, for example `fabric_unit_tests --gtest_filter='Manifest2DFixture.*'`.
- `tests/tt_metal/tt_fabric/fabric_manifest/check_manifest_ranks.py` checks that one run's per-rank manifests fit
together: every chip is local in exactly one rank, and a router whose peer is on another rank's chip names a router
that rank wrote, which names it back:
  ```bash
  python3 tests/tt_metal/tt_fabric/fabric_manifest/check_manifest_ranks.py generated/fabric
  ```

## Limits and future work

**Only the manifest is built.**

Capture, decode, join and the visualizer are designed around the manifest but not built yet. "Where it fits" above
says what each takes from it.

**UDM isn't described.**

A UDM run (`fabric.config.udm_mode`) writes a manifest, but leaves out what UDM adds:

- The tensix mux and relay cores, and their L1.
- A receiver's path into its relay, and which routers have a relay.
- The `UDMControlFields` that follow each packet's header. `fabric.packet_header` names the header type before them.

The VC0 worker channel's `producer` can also be wrong: it reads `"worker"` even where a tensix mux feeds the channel.

Covering UDM needs a UDM mock fixture for test coverage, the relay path as one more of a receiver's outputs (with the
three UDM arguments [docs/FIELDS.md](docs/FIELDS.md) lists as not yet described becoming fields), a per-router relay
flag, and the tensix mux and relay cores.
