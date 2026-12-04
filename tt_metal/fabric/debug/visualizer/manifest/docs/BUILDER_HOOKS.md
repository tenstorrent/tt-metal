# Builder hooks

Most of what the manifest records is known only to fabric's builder objects, and only while fabric builds. This doc is
fabric's side of manifest generation: what fabric records for the manifest, when the manifest reads it, and how little
that costs fabric. What the manifest does with it is in [LOCAL_CHIP.md](LOCAL_CHIP.md) and
[DESCRIBE_ROUTER.md](DESCRIBE_ROUTER.md).

## Why the manifest needs hooks

Two things about how fabric builds its routers shape the hooks:

- **The builders don't outlive the build.** Each chip's `FabricBuilder` and its router builders are destroyed once the
chip's fabric program compiles. So each local chip is described, whole, before then.
- **The kernel's arguments are never stored.** Each router builder computes its kernel's defines and named
compile-time arguments in `create_kernel` and passes them straight to `CreateKernel`. Those arguments are the closest
record of what each router was configured with, so the builder keeps a copy.

## When each hook runs

```
FabricFirmwareInitializer::init                          (fabric_firmware_initializer.cpp)
├── build_fabric_programs
│   ├── per chip: build_fabric_routers                    (fabric_init.cpp)
│   │   ├── FabricBuilder::create_routers                 makes the chip's ConnectionRegistry (manifest on)
│   │   ├── FabricBuilder::connect_routers                each connection to a sibling is recorded in it
│   │   └── FabricBuilder::choose_master_router
│   ├── exchange router channel layouts across ranks
│   └── per chip: compile_fabric_program                  (fabric_init.cpp)
│       ├── FabricBuilder::create_kernels                 each router's create_kernel records its KernelInputs
│       ├── FabricBuilder::publish_manifest_chip          manifest on: describe_local_chip describes the chip from
│       │                                                 its live builders; it's published to PublishedChips
│       └── compile the program                           the builders are destroyed after this
│       configure_fabric                                  the routers are launched
└── write_fabric_manifest                                 manifest on: describes the rest and writes the file
FabricFirmwareInitializer::configure
└── wait_for_fabric_router_sync
```

The manifest is written before the host waits for router sync, so a run that hangs during bring-up still leaves one. On
a mock device, init builds and compiles fabric without launching it, then writes the manifest the same way.

`TT_METAL_FABRIC_GENERATE_MANIFEST` sets `RunTimeOptions::get_generate_fabric_manifest()`, which gates the
`ConnectionRegistry`, `publish_manifest_chip` and `write_fabric_manifest`.

## What fabric records

| Record | Where | What it holds |
| --- | --- | --- |
| `KernelInputs`, one per RISC | Defined in `fabric_router_builder.hpp`; filled by `ComputeMeshRouterBuilder::create_kernel` into `kernel_inputs_by_erisc_` | What each RISC's kernel was created with: its processor, NoC, opt level, positional and named compile-time arguments, defines and runtime arguments. The defines are read back from the `Kernel` after `CreateKernel`, so they include the fabric-wide ones `CreateEthernetKernel` adds |
| `ConnectionRegistry`, one per chip | Made by `FabricBuilder::create_routers` when the manifest is on, and shared with each router builder; `ComputeMeshRouterBuilder::establish_connections_to_router` records into it | Each connection a router makes to a sibling's sender channel: the VC, the sibling's channel and direction, the sender channel it lands on, and whether it ends at the sibling's tensix mux |
| `PublishedChips` | Held by `FabricBuilderContext` (`get_manifest_chips()`), which lives in `FabricContext` and so outlives the builders | Each local chip's finished local part, by physical chip id, until the manifest is written |

## The hooks

| Hook | Where | What it does |
| --- | --- | --- |
| `FabricBuilder::publish_manifest_chip()` | `fabric_builder.cpp`, called from `compile_fabric_program` right after `create_kernels` | Describes the chip from its live builders and publishes it ([LOCAL_CHIP.md](LOCAL_CHIP.md)) |
| `FabricRouterBuilder::describe_for_manifest(chip_facts, manifest_context)` | Pure virtual in `fabric_router_builder.hpp`; `ComputeMeshRouterBuilder` implements it | Describes one router: `ComputeMeshRouterBuilder` hands itself to `describe_router` ([DESCRIBE_ROUTER.md](DESCRIBE_ROUTER.md)) |
| `write_fabric_manifest` | Called from `FabricFirmwareInitializer::init`; defined in `fabric_manifest.cpp` | Describes the run, the fabric, the architecture and the meshes, places each chip, and writes this rank's file ([DESCRIBE.md](DESCRIBE.md)) |

## What the manifest reads from the builders

The manifest reads the builders through const accessors, while they're alive:

| Builder | Accessor | What the manifest reads |
| --- | --- | --- |
| `FabricBuilder` | `kernel_creation_context()` | The chip-wide values every router's kernel was given: the master router's channel, the router count and the router channel mask |
| `FabricBuilder` | `get_local_fabric_node_id()`, `get_routers()`, `get_chip_facts()` | Its chip, its router builders by Ethernet channel, and each direction's edge capability |
| `ComputeMeshRouterBuilder` | `get_local_fabric_node_id()`, `get_eth_channel()`, `get_location()` | Its chip, its Ethernet channel, the direction it faces, and whether its link is a dispatch link |
| `ComputeMeshRouterBuilder` | `get_vc_shape()` | Its VCs and the channels each has |
| `ComputeMeshRouterBuilder` | `get_kernel_inputs_by_erisc()` | The `KernelInputs` `create_kernel` recorded |
| `ComputeMeshRouterBuilder` | `get_connection_registry()` | The chip's connections, of which `describe_router` keeps this router's |
| `ComputeMeshRouterBuilder` | `get_erisc_builder()` | The `FabricEriscDatamoverBuilder`: which sender channels the tensix mux carries, its trimming profile, and the end of what it places in L1 |

Everything else the manifest reads lives past the build, in `FabricManifestContext`: ControlPlane, the cluster,
`FabricContext` and `FabricBuilderContext` ([LOCAL_CHIP.md](LOCAL_CHIP.md)).

## Keeping the footprint small

- **Fabric's headers include no manifest headers.** `fabric_router_builder.hpp` forward-declares `manifest::Router`
and `manifest::FabricManifestContext`; `fabric_builder_context.hpp` forward-declares `manifest::PublishedChips` and
holds it through a `unique_ptr`; `KernelInputs` is plain builder data. Only three fabric `.cpp` files include
manifest headers: `compute_mesh_router_builder.cpp`, `fabric_builder.cpp` and `fabric_builder_context.cpp`, plus
`fabric_firmware_initializer.cpp`, which calls `write_fabric_manifest`. A change to the manifest doesn't recompile the
code that includes fabric's headers.
- **The manifest reads; it doesn't reach in.** It reads the builders through const accessors, needs no friend access,  
and changes nothing on them.
- **With the option off, almost nothing runs.** Every router still records its `KernelInputs`, a copy of arguments it
already computed, and the builder context holds an empty `PublishedChips`. There's no `ConnectionRegistry`, and
nothing is described or written.

## Checks at the hooks

- `publish_manifest_chip` fails when the chip has no `ConnectionRegistry`, which would mean the manifest was turned on
after the routers were made.
- `PublishedChips::publish` fails when a chip is published twice, when its id is out of range, or when it publishes a
different number of routers than its builder initialized
(`FabricBuilderContext::get_num_fabric_initialized_routers`).
- `describe_for_manifest` must run after `create_kernel`, once connections are wired and each RISC's compile-time
arguments are final. `publish_manifest_chip` is called right after `create_kernels` for that reason.

## Adding a router builder type

A new `FabricRouterBuilder` subclass has to:

1. Implement `describe_for_manifest`. It's pure virtual, so the build fails until it does.
2. Record each RISC's `KernelInputs` in `create_kernel`, as it calls `CreateKernel`.
3. Hand itself to `describe_router`, which assumes an ERISC datamover router, or describe its router another way.
