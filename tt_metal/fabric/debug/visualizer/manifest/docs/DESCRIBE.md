# Description Layer (Two-Phase)

This layer populates `ManifestFacts` from live fabric state during initialization. It sits between fabric init and the data model, using the Kernel Inputs layer to extract router configuration and handing a finished `ManifestFacts` tree to Serialization.

**Key files:** `fabric_manifest_describe_router.{hpp,cpp}`, `fabric_manifest_describe_chip.{hpp,cpp}`, `fabric_manifest_describe.{hpp,cpp}`, `fabric_manifest_describe_topology.cpp`.

---

## Role & Boundary

Fact collection cannot happen in a single pass because of object lifetimes during fabric initialization:

- **Per-router builders are short-lived.** Each local chip's builder records intra-chip wiring and feeds exact compile-time arguments, defines, and runtime arguments into each ERISC kernel. Once program compilation completes for that chip, the builders are destroyed.
- **Run-wide and mesh-wide state is only complete later.** Once all local chips are compiled and configured, rank 0 broadcasts a shared `run_id`, and the control plane and fabric context hold the full run, architecture, and mesh-graph view.

The Description layer bridges this lifetime gap with `PublishedChips` (stored on the builder context so it outlives individual chip builders), splitting collection into **Build Time** and **Write Time**:

```mermaid
flowchart TD
    subgraph P1["Phase 1: Build Time (per local chip, right after kernel creation)"]
        DR["describe_router() — once per router<br/>Extracts identity, channel structure & device memory map<br/>via RouterArgs + SourceTable; enforces exhaustive claiming"]
        DC["describe_local_chip() — once per chip<br/>Resolves cross-router & chip-wide facts"]
        DR --> DC
    end

    PUB[("PublishedChips<br/>(keyed by physical chip ID)")]
    DC -- "publish" --> PUB

    subgraph P2["Phase 2: Write Time (once per rank, after fabric compilation)"]
        DM["describe_manifest()"]
        RUN["Run<br/>process, rank & build identity"]
        FAB["Fabric<br/>fabric config & routing setup"]
        ARCH["Arch<br/>HAL & UMD hardware layout"]
        MESH["Meshes & Chips<br/>mesh topology + local PublishedChips"]
        DM --> RUN & FAB & ARCH & MESH
    end

    PUB -- "lookup for local chips" --> MESH
    MF(["ManifestFacts"])
    RUN & FAB & ARCH & MESH --> MF
```

### Phase 1: Build Time (Per Local Chip)

Immediately after kernels are created for a local chip, fabric init triggers chip publication (only when `TT_METAL_FABRIC_GENERATE_MANIFEST` is enabled). Two steps run while the builders are still alive:

1. **Per-router description (`describe_router`)** turns one router's builder state and kernel inputs into a self-contained `Router`:
   - Wraps the router's kernel inputs in `RouterArgs` and replays the kernel's own runtime-argument walk to turn positional RT-arg words into named labels.
   - Populates three broad categories of router state:
     - **Identity & link context:** where the router runs (physical/logical core and Ethernet channel) and how its link connects to its peer.
     - **Topology & channel structure:** active ERISCs, sender/receiver channels and servicing, intra-chip downstream wiring, and forwarding behavior.
     - **Device memory & register map:** L1 regions (ring buffers, counters, unallocated L1) and per-ERISC typed fields filled automatically from `SourceTable`.
   - Claims unused sender allocations and builder padding, then enforces that every active kernel input has been accounted for—failing manifest generation immediately if anything was missed.
2. **Per-chip assembly (`describe_local_chip`)** combines all routers on the chip to resolve facts no single router knows on its own:
   - Orders routers consistently and verifies router keys are unique on the chip.
   - Derives cross-router relationships (such as inverting intra-chip downstream edges into sibling channel producers) and chip-wide coordination state (local sync and chip-level port role).
   - Stores the finished `LocalChip` in `PublishedChips`, verifying that every initialized router is accounted for and each chip is published at most once.

### Phase 2: Write Time (Once Per Rank)

Once fabric compilation and configuration finish, `write_fabric_manifest` invokes `describe_manifest` to assemble the complete `ManifestFacts` by combining live host sources with the build-time `PublishedChips` (see [MODEL.md](MODEL.md) for what each section models):

- **Run:** pulled from the distributed context (job-wide world and any sub-context), the physical system descriptor, and compile-time build identity.
- **Fabric:** pulled from the control plane, fabric context, and builder context.
- **Arch:** pulled from the HAL and UMD architecture tables (marking architecture-fixed regions that capture must multi-sample).
- **Meshes & Chips:** walked from the mesh graph in deterministic mesh order; host-local meshes query credit transport from the builder context, and local chips pull their pre-built `LocalChip` from `PublishedChips` and attach physical/ASIC IDs from the control plane.

---

## Policies & Invariants

- **Respect the phase boundary.** Anything requiring live router builders, recorded intra-chip connections, or kernel inputs must be extracted at **build time** and stored in `PublishedChips`. Anything derivable from the control plane, fabric context, or HAL belongs at **write time**.
- **Read kernel behavior from kernel inputs, not host assumptions.** Describe what a router runs from `RouterArgs` (the actual CT args, defines, and RT args fed to the kernel). Where builder metadata is also consulted, cross-check it against the kernel's inputs and fail loudly on disagreement.
- **Keep single-router and cross-router logic separate.** `describe_router` inspects only one router; any fact relating multiple routers on a chip (sibling producers, local sync master resolution, unique router keys) belongs in `describe_local_chip`.
- **Enforce the per-rank locality boundary.** Every rank describes mesh-graph placement for all meshes and chips, but populates local chip and router details only for chips physically owned by that rank. Never synthesize router details for remote ranks.
- **Zero cost when manifest generation is off.** All fabric-init hooks must remain gated on `TT_METAL_FABRIC_GENERATE_MANIFEST`.
- **No serialization or post-hoc validation here.** This layer constructs typed `ManifestFacts` structs only. JSON formatting belongs in Serialization; whole-manifest self-consistency checks on reload belong in `validate_manifest`.

---

## Extending This Layer

- **New per-router, per-channel, or per-edge kernel input (the common case):** Add the member to the appropriate fields struct in the Model and its entry to `SourceTable`. Router description reads, converts, and claims it automatically—no changes needed in `describe_router`.
- **New structural router fact (combining multiple args or builder metadata):** Add the field to the Model and compute it in `describe_router`, reading kernel inputs through `RouterArgs` so they are claimed. If the builder feeds padded slots for unused parts, update padding claims in the Kernel Inputs layer (see [KERNEL_INPUTS.md](KERNEL_INPUTS.md)).
- **New chip-wide or cross-router fact:**
  - If it needs router builders or correlates sibling routers → populate it in `describe_local_chip`.
  - If it comes purely from the control plane or mesh graph → populate it in write-time topology description (`fabric_manifest_describe_topology.cpp`).
- **New fabric-wide or architecture-wide fact:** Populate it in write-time description (`fabric_manifest_describe.cpp`). Architecture-fixed L1 areas are compile-time checked for completeness, so adding a new area requires an explicit initializer.

---

## Vetted Constraints

- **Intra-chip connection recording is manifest-gated.** The chip builder only records its connection registry when `TT_METAL_FABRIC_GENERATE_MANIFEST` is enabled. `describe_router` relies on it to map intra-chip downstream edges to target sender channels while cross-checking every edge against the kernel's RT-arg downstream mask.
- **Local chips with zero routers.** A local chip that initializes no fabric routers never publishes a `LocalChip` at build time. Write-time chip description handles this by starting from an empty `LocalChip` when none was published, then attaching physical and ASIC chip IDs uniformly for all local chips.
- **Job-wide rank vs. sub-context rank.** `tt-run` can split one MPI job into sub-contexts where each sub-context runs its own fabric and restarts ranks at 0. Write-time run description records the job-wide MPI rank and world size separately from any sub-context rank so every rank's manifest remains uniquely identified in the world.
