# Fabric Manifest

The manifest subsystem captures a complete static description of a fabric run during fabric initialization and writes it to JSON. It records the topology, chip/router placement, L1 memory regions, stream registers, and device C++ types for every router owned by the rank—giving downstream debug stages an authoritative map of *where* router state lives on device and *what type* each region holds.

---

## Usage

Enable manifest generation when launching a workload:

```bash
export TT_METAL_FABRIC_GENERATE_MANIFEST=1
```

During fabric initialization, rank 0 generates a shared `<run_id>` (`<UTC>-<8 hex>`) and broadcasts it to all ranks in the current distributed world. Each rank atomically writes its own manifest to:

```text
<logs_dir>/generated/fabric_debug/runs/<run_id>/
  fabric_manifest_rank_<mpi_rank + 1>_of_<world_size>.json
```

`<logs_dir>` is `TT_METAL_LOGS_PATH` (or the working directory if unset). A job split into sub-contexts produces one run folder per sub-context.

### Programmatic Entry Points

- **Write (fabric init):** `write_fabric_manifest` (`fabric_manifest.hpp`)
- **JSON round-trip:** `make_manifest_json` / `parse_manifest_json` (`fabric_manifest.hpp`)
- **Region traversal:** `for_each_router_region` / `for_each_arch_area` (`fabric_manifest_regions.hpp`)

---

## Architecture & Layers

The manifest subsystem is split into four layers. Fact collection happens in **two phases** because per-router builders only live during kernel creation, whereas run-wide and cross-chip assembly happens after fabric compilation completes.

```mermaid
flowchart TD
    subgraph FabricInit["Fabric Init (External Hooks)"]
        B["Build-time hook<br/>per local chip, right after kernel creation"]
        W["Write-time hook<br/>once per rank, after fabric compilation"]
    end

    subgraph KI["Kernel Inputs & Field Tables"]
        RT["RT-arg layout replay<br/>labels positional RT args"]
        RA["RouterArgs + SourceTable<br/>reads & claims CT/RT args & defines"]
        PAD["Padding & unclaimed check<br/>enforces exhaustive accounting"]
        RT --> RA --> PAD
    end

    subgraph DESC["Description (Two-Phase)"]
        DR["Build-Time<br/>describe_router() → describe_local_chip()<br/>publishes each local chip"]
        DM["Write-Time<br/>describe_manifest()<br/>assembles run, fabric, arch & meshes"]
        DR -- "PublishedChips" --> DM
    end

    subgraph MODEL["Model & Type Registry"]
        MOD["ManifestFacts<br/>L1At<T>, StreamReg<T>, RingBuffer"]
        REG["RegisteredTypes<br/>compile-time device type contract"]
        WALK["Paths & Region Walkers<br/>for_each_router_region / for_each_arch_area"]
        REG --> MOD --> WALK
    end

    subgraph SERDE["Serialization & Validation"]
        SER["make_manifest_json() / parse_manifest_json()<br/>Wire Serializers + BuildIdentity check"]
        VAL["validate_manifest()<br/>self-consistency invariants"]
        SER <--> VAL
    end

    FILE[("fabric_manifest_rank_*.json")]

    B --> DR
    DR <--> RA
    W --> DM
    DM --> MOD
    MOD <--> SER
    SER <--> FILE
```

### Layer Breakdown

| Layer                            | Responsibility                                                                                                                                                                                         | Key Files                                                                                                                                                             | Layer Doc                                               |
| -------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------- |
| **Description (Two-Phase)**      | Populates `ManifestFacts`: build-time hooks describe each rank-local chip's routers into `PublishedChips` while builders are alive; write-time assembly fills run, fabric, arch, and mesh-graph facts. | `fabric_manifest_describe_router.{hpp,cpp}`, `fabric_manifest_describe_chip.{hpp,cpp}`, `fabric_manifest_describe.{hpp,cpp}`, `fabric_manifest_describe_topology.cpp` | [DESCRIBE.md](docs/DESCRIBE.md)                         |
| **Kernel Inputs & Field Tables** | Declaratively maps typed field members to router CT args, defines, and labelled RT args; enforces exhaustive claiming so no active kernel input goes silently undescribed.                             | `fabric_manifest_fields.hpp`, `fabric_manifest_kernel_inputs.{hpp,cpp}`, `fabric_manifest_runtime_args.{hpp,cpp}`, `fabric_manifest_padding.{hpp,cpp}`                | [KERNEL_INPUTS.md](docs/KERNEL_INPUTS.md)               |
| **Model & Type Registry**        | Defines the `ManifestFacts` C++ schema, typed device region wrappers (`L1At<T>`, `StreamReg<T>`, `RingBuffer`), the compile-time `RegisteredTypes` contract, canonical paths, and region walkers.      | `fabric_manifest_model.hpp`, `fabric_manifest_type_registry.hpp`, `fabric_manifest_names.hpp`, `fabric_manifest_paths.{hpp,cpp}`, `fabric_manifest_regions.hpp`       | [MODEL.md](docs/MODEL.md)                               |
| **Serialization & Validation**   | Marshals `ManifestFacts` to/from strict JSON (via `common/`'s Wire-type serializer), gates reads on `manifest_version` and `BuildIdentity`, and enforces manifest self-consistency invariants.         | `fabric_manifest.{hpp,cpp}`, `fabric_manifest_serialize.hpp`, `fabric_manifest_validate.{hpp,cpp}`                                                                    | [SERDE_AND_VALIDATION.md](docs/SERDE_AND_VALIDATION.md) |

---

## What a Manifest Contains

A manifest normalizes raw fabric-init state (kernel arguments, short-lived builders, HAL constants, and control-plane graphs) into a single static domain model (`ManifestFacts`): global run, fabric, and architecture context alongside a spatial mesh → chip → router wiring graph with typed L1 and stream-register locations. See [MODEL.md](docs/MODEL.md) for the full domain model and region contracts.

---

## Cross-Cutting Policies

Layer-local rules live in their respective layer docs; these three invariants span the whole subsystem:

1. **Kernel inputs are the source of truth.** Router behavior and device locations are extracted from what the kernel was actually fed, with exhaustive claiming so no active input is silently missed (see [KERNEL_INPUTS.md](docs/KERNEL_INPUTS.md) and [DESCRIBE.md](docs/DESCRIBE.md)).
2. **Real, registered device types and canonical walks.** Every readable region uses a trivially copyable type in `RegisteredTypes`, and downstream stages discover regions solely through `for_each_router_region` and `for_each_arch_area` (see [MODEL.md](docs/MODEL.md)).
3. **Same-build, strict round-trip contract.** Manifests are only consumed by the exact same build (`BuildIdentity`), with strict key/version checks and self-consistency validation on load (see [SERDE_AND_VALIDATION.md](docs/SERDE_AND_VALIDATION.md)).
