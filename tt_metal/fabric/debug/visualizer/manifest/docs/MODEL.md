# Model & Type Registry Layer

This layer is the single source of truth for the manifest's data schema, the device C++ types it is allowed to name, and how regions are addressed and traversed. Every other layer in `manifest/`—as well as downstream stages—builds on these definitions.

**Key files:** `fabric_manifest_model.hpp`, `fabric_manifest_type_registry.hpp`, `fabric_manifest_names.hpp`, `fabric_manifest_paths.{hpp,cpp}`, `fabric_manifest_regions.hpp`.

---

## Role & Boundary

The Model & Type Registry layer has three closely coupled responsibilities:

1. **Define the schema (`ManifestFacts`):** Plain, reflectable C++ structs, enums, and sum types (`std::variant`) representing the entire manifest. Because serialization and downstream type generation reflect directly over these types, the code model *is* the schema—there is no parallel schema file to keep in sync.
2. **Constrain and bridge device types (`RegisteredTypes`):** A single compile-time list of every C++ type that the manifest can name for a captured L1 region or stream register. At write time, region wrappers refuse any unregistered type; at decode time, downstream stages map a type name back to the real type to interpret raw captured bytes.
3. **Provide canonical addressing and region traversal:** Reversible path formatters/parsers for cross-references (routers, channels, regions) and canonical walkers (`for_each_router_region`, `for_each_arch_area`) so every producer and consumer agrees on which regions exist, where they live, and in what order they appear.

```mermaid
flowchart TD
    subgraph REG["Type Registry"]
        RT["RegisteredTypes<br/>(scalars, raw bytes, device enums,<br/>device structs &amp; PacketHeaderTypes)"]
        CHK["Compile-time guards<br/>trivially copyable · unique names ·<br/>explicit template args"]
        RT --- CHK
    end

    subgraph MOD["Data Model"]
        WRAP["Typed Region Wrappers<br/>L1At&lt;T&gt; · StreamReg&lt;T&gt; · RingBuffer"]
        MF["ManifestFacts<br/>(run, fabric, arch, meshes → chips → routers)"]
        WRAP --> MF
    end

    subgraph ADDR["Paths &amp; Region Walkers"]
        PATH["Canonical Paths<br/>router, channel &amp; region paths<br/>(bound to struct member names)"]
        WALK["for_each_router_region()<br/>for_each_arch_area()"]
        PATH --> WALK
    end

    RT -- "get_manifest_type_name&lt;T&gt;()" --> WRAP
    MF --> WALK

    DESC["Description Layer"] -- "populates" --> MF
    MF <--> SERDE["Serialization &amp; Validation"]
    WALK -- "typed regions + paths" --> DOWN["Downstream Stages"]
    RT -- "visit_registered_type()" --> DOWN
```

### Static Fabric Domain Model

`ManifestFacts` normalizes raw host and kernel init state into a coherent static model of how the fabric is built—divided into **global context** (shared across the rank) and a **spatial & wiring graph** (meshes down to individual routers and channels):

```mermaid
flowchart TD
    MF["ManifestFacts"]

    subgraph GLOBAL["Global Context"]
        RUN["Run<br/>process, rank &amp; build identity"]
        FAB["Fabric<br/>routing mode, packet sizing, credit transport &amp; init setup"]
        ARCH["Arch<br/>hardware L1 bounds, fixed areas &amp; core registers"]
    end

    subgraph GRAPH["Spatial &amp; Wiring Graph"]
        MESH["Mesh<br/>grid geometry, torus wraps &amp; express axis"]
        CHIP["Chip<br/>mesh placement &amp; rank ownership"]
        LCHIP["LocalChip (rank-owned only)<br/>physical/ASIC identity, local sync &amp; Z-port role"]
        RTR["Router<br/>direction + routing plane on an Eth core"]

        LINK["Peer Link<br/>off-chip link to peer router"]
        ERISC["ERISCs<br/>active RISCs &amp; per-ERISC router fields"]
        VC["Router VCs (vcs[])<br/>per-VC fields &amp; 2D live downstreams"]
        SND["Sender Channels<br/>producer + ring buffer + per-ERISC fields"]
        RCV["Receiver Channels<br/>forwarding VC + ring buffer + per-ERISC fields"]
        EDGE["Intra-Chip Downstream Edges<br/>target sibling sender / mux + per-ERISC fields"]
        CRED["L1 Credit Counters<br/>ack &amp; completion counter arrays"]

        MESH --> CHIP --> LCHIP --> RTR
        RTR --> LINK & ERISC & VC & CRED
        VC --> SND & RCV & EDGE
        EDGE -. "forwards into sibling sender" .-> SND
    end

    MF --> RUN & FAB & ARCH & MESH
```

- **Global context (`run`, `fabric`, `arch`):** Captures who wrote the manifest and under what build, how the fabric run was configured (routing mode, packet header and buffer sizing, host init clears), and the architecture-fixed hardware map (Ethernet core L1 bounds, HAL-fixed L1 areas such as heartbeat/telemetry/routing tables, and core registers).
- **Spatial hierarchy (`meshes → chips → local → routers`):** Every mesh and chip in the mesh graph is placed spatially, while only chips owned by this rank carry a `LocalChip` with physical/ASIC identity, chip-wide sync, and built routers.
- **Router wiring & dataflow:** Each router runs on an Ethernet core with one off-chip peer link and one or more ERISCs. Traffic enters a **sender channel** (fed by a local worker, a tensix mux, or a sibling router) to travel over Ethernet to the peer's **receiver channel**; on arrival, a receiver delivers locally or forwards through an **intra-chip downstream edge** onto a sibling router's sender channel. Flow control rides either stream registers or **L1 credit counter** arrays depending on the fabric's credit transport plan.

### Typed Region Wrappers

Any device location that downstream stages will capture and decode is modeled with one of three region wrappers rather than a bare integer address:

- **`L1At<T>`:** An L1 memory region holding one or more elements of registered type `T`, carrying address, element count, element size, whether the region is active in this run, and any multi-sampling role.
- **`StreamReg<T>`:** A stream register holding a masked word of registered type `T`, carrying stream ID, register address, role, read mask, active flag, and any multi-sampling role.
- **`RingBuffer`:** A channel's packet ring buffer whose slot header type is selected at runtime per fabric configuration (constrained to `PacketHeaderTypes`).

Bare integer addresses are reserved for remote-chip or sibling targets (such as peer receiver slots or landing channel addresses) that are informational pointers rather than regions read from the current router's L1.

### Paths & Region Walkers

Cross-references (for example, a router path like `M0/C7/E0` or a sender channel path) and per-router region paths are generated and parsed by a single set of helpers whose fixed segments are pulled from the model's struct member names via reflection. Downstream stages discover every readable region via `for_each_router_region` and `for_each_arch_area` instead of hand-traversing structs, guaranteeing consistent paths and iteration order across the pipeline.

---

## Policies & Invariants

- **The C++ model is the schema.** Model types must be plain reflectable structs, enums, or `std::variant` sum types (use variants for mutually exclusive states; reserve `std::optional` for genuinely nullable fields). Do not introduce raw JSON strings or parallel schema descriptions.
- **Wrap every local readable region with a real registered type.** Never represent a readable L1 region or stream register as a raw address or an untyped blob when a fabric C++ type exists. Always obtain type names through `get_manifest_type_name`—never hand-write type name strings.
- **Keep `RegisteredTypes` strictly trivially copyable and self-verifying.** Every registered type must be trivially copyable so downstream stages can safely reconstruct values from captured bytes, with a unique short name and no elided template defaults.
- **Typed fields structs must wrap regions in `std::optional`.** Inside per-ERISC fields structs, every region member must be `std::optional<L1At<T>>` or `std::optional<StreamReg<T>>` (empty when unallocated). Compile-time checks reject unwrapped or untyped regions so region walkers cannot silently skip them.
- **Use the canonical region walkers and reversible paths.** Any consumer walking a router's or architecture's regions must go through `for_each_router_region` / `for_each_arch_area`. Every path formatter must maintain an exact inverse parser, with fixed segments derived from model member names.
- **Stay pure data.** This layer must not depend on fabric builders, kernel-input extraction, UMD, or file I/O.

---

## Extending This Layer

- **Adding a packet header type:** Add its type and configuration to the catalog in `packet_header_types.hpp`. For a header stored in router ring buffer slots, add the entry to `ROUTER_RING_BUFFER_PACKET_HEADER_TYPES`. That entry joins `PacketHeaderTypes` and `RegisteredTypes` and needs a packet header interpreter and a path decoder. For a header outside router ring buffers, append the entry when defining `PACKET_HEADER_TYPES`. All catalog entries can be named in `FabricInfo`.
- **Supporting a new device C++ type:** Add `T` to `RegisteredTypes` in `fabric_manifest_type_registry.hpp`. Compile-time checks immediately validate trivial copyability and name uniqueness. If `T` is a template instantiation whose argument equals its default, add an explicit type-name specialization alongside the existing ones.
- **Adding a new per-ERISC field:** Add the member to the appropriate fields struct in `fabric_manifest_model.hpp` (using `std::optional<L1At<T>>` / `std::optional<StreamReg<T>>` for device regions, or a scalar/flag/enum for parameters) and add its matching entry to `SourceTable` (see [KERNEL_INPUTS.md](KERNEL_INPUTS.md)).
- **Adding a new structural field or topology property:** Add the member to the relevant struct in `fabric_manifest_model.hpp`. Reflection propagates it to serialization automatically; if it introduces a new readable region outside per-ERISC fields or architecture areas, add it to `for_each_router_region`.
- **Adding a new architecture-fixed L1 area:** Add an `L1At<T>` (or `std::optional<L1At<T>>`) member to the architecture L1 areas struct. `for_each_arch_area` picks it up automatically via reflection, and the Description layer's completeness check will require an initializer.

---

## Vetted Constraints

- **`RingBuffer` carries its packet header type at runtime.** Unlike `L1At<T>`, a ring buffer's header type depends on the fabric run's routing configuration rather than being fixed at compile time. `RingBuffer` stores the registered header name dynamically while enforcing at construction and deserialization that the type belongs to `PacketHeaderTypes`.
- **Explicit names for default template arguments.** Compilers drop template arguments that match their defaults when forming short type names (producing names containing `<>`). The type registry rejects `<>` at compile time and requires explicit type-name specializations for those instantiations so names stay unambiguous even if defaults later change.
