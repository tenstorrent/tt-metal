# fabric_connections_spec invariant tests

Local invariants of `FabricConnectionsSpec` (`fabric_connections_spec.hpp`).
Rules that need the kernels that bind a spec, or every spec of the Program, are structural and live in
`../program_spec/`.

## Listed invariants

`FabricConnectionsSpec` as declared in `fabric_connections_spec.hpp`, with every field and only its invariants.

```cpp
struct FabricConnectionsSpec {
    // Invariant:
    // - On a 2nd-gen architecture, the fabric uses flat addressing.

    FabricConnectionsSpecName unique_id;

    // Invariant:
    // - Must not be empty.
    // - Must not name a target more than once.
    // - Fabric1DTargets: each direction is N, E, S, W or Z, and the fabric is in a 1D mode.
    // - Fabric1DTargets: on each device that the Program runs on, each direction has a fabric neighbour.
    // - Fabric2DTargets: the fabric is in a 2D mode.
    // - With flat addressing: Fabric2DTargets on a 2D fabric.
    // - On a fabric with routers, on each device, the targets resolve to different directions.
    std::variant<Fabric1DTargets, Fabric2DTargets> targets;

    // Invariant:
    // - Must not be empty.
    // - On a fabric with routers, on each device, each node's link exists in each resolved direction.
    //   With flat addressing, the link index is ignored.
    Table<NodeCoord, uint32_t> links;
};
```

## Known gaps

- Fabric 2D: two peers whose first hops share a direction are not tested here.
- Flat addressing: no mock cluster has a fabric with flat addressing, so the 2nd-gen accept path and the flat-addressing
  rules are not tested here.
